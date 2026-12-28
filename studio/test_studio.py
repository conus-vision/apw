"""Offline unit tests. No GPU, checkpoint, private cache or network required."""
import itertools
import os
import struct
import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import patch

import numpy as np

from . import engine, formats
from .planner import (DEFAULT, DOMAINS, FFN_BYTES, GROUPS, HERE, PACKET_OVERHEAD,
                      SIZES, SOURCE_BYTES, allocate, plan, plan_alternatives, read)
from .server import Jobs


class Planning(unittest.TestCase):
    def test_bad_inputs(self):
        for raw in [[], {"path": ".."}, {"weights": [0]*3}, {"weights": [3, 2, False]},
                    {"weights": [3, 0]}, {"weights": [4, 0, 0]}, {"vram_mb": 0},
                    {"format": "other"}, {"max_lost": 5, "tests": 4}, {"tests": 33},
                    {"saving": 23}, {"saving": 0}, {"saving": 1.5}, {"vram_mb": 4000}]:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                plan(raw)

    def test_dp_matches_brute_force(self):
        costs = np.array([[0, 1, 5], [0, 2, 3], [0, 1, 7], [0, 6, 7]])
        def saving(bits):
            return sum((144-SIZES[k])//2 for k in bits)
        def error(bits):
            return sum(costs[i, 4-k] for i,k in enumerate(bits))
        all_options = list(itertools.product(SIZES, repeat=4))
        for goal in range(121):
            bits = allocate(costs, goal)
            self.assertGreaterEqual(saving(bits), goal)
            self.assertEqual(error(bits), min(error(b) for b in all_options if saving(b) >= goal))
        q3_options = list(itertools.product((3, 4), repeat=4))
        for goal in range(69):
            bits = allocate(costs, goal, min_bits=3)
            self.assertNotIn(2, bits)
            self.assertGreaterEqual(saving(bits), goal)
            self.assertEqual(error(bits), min(error(b) for b in q3_options if saving(b) >= goal))

    def test_min_bits_guardrail_and_warnings(self):
        low = plan({"saving": 1})
        self.assertGreater(low["counts"]["2"], 0)
        self.assertTrue(any("Q2_K" in w for w in low["warnings"]))
        safe = plan({"saving": 1, "min_bits": 3})
        self.assertEqual(safe["counts"]["2"], 0)
        self.assertFalse(any("Q2_K" in w for w in safe["warnings"]))
        alts = plan_alternatives({"saving": 8})
        self.assertIsNotNone(alts["q3_only"])
        self.assertEqual(alts["q3_only"]["counts"]["2"], 0)
        self.assertGreater(alts["mixed"]["counts"]["2"], 0)
        self.assertIsNone(plan_alternatives({"saving": 20})["q3_only"])

    def test_sizes_priorities_and_reproducibility(self):
        self.assertEqual(plan({}), plan(DEFAULT))
        for target in range(1, 23):
            p = plan({"saving": target})
            saved = sum(GROUPS*(144-SIZES[b]) for b in p["bits"].values())
            self.assertEqual(SOURCE_BYTES-p["output_bytes"], saved)
            self.assertGreaterEqual(p["saving_pct"], target)
            self.assertEqual(sum(p["counts"].values()), 80)
            a = plan({"saving": target, "format": "apw"})
            self.assertEqual(a["output_bytes"], FFN_BYTES-a["raw_saving"]+80*PACKET_OVERHEAD)
            self.assertLessEqual(a["raw_saving"], GROUPS*60*80)
        choices = {tuple(plan({"weights": w})["bits"].values())
                   for w in [[3,0,0], [0,3,0], [0,0,3], [3,3,0]]}
        self.assertEqual(len(choices), 4)
        for fmt in ("apw","gguf"):
            self.assertLessEqual(plan({"format": fmt, "vram_mb":5000})["estimated_vram"], 5e9)

    def test_wrong_calibration(self):
        cat = read(HERE / "catalog.json")
        cat["source_sha256"] = "invalid"
        with self.assertRaises(ValueError):
            plan({}, cat)

    def test_group_cutoff(self):
        for goal in [1, 34, 35, 94, 120]:
            a = np.array([1,5], np.float32)
            b = np.array([9,1], np.float32)
            levels = formats.group_levels(a,b,goal,lambda: None)
            self.assertGreaterEqual(sum(144-SIZES[int(k)+1] for k in levels),goal)
            self.assertNotEqual(levels[1],2)
            if goal == 34:
                self.assertEqual(list(levels),[2,3])

    def test_native_packet_decodes_to_original_group_bytes(self):
        rng = np.random.default_rng(4)
        ids = rng.integers(1,4,256,dtype=np.uint8)
        arrays = {b-1:rng.integers(256,size=(256,size),dtype=np.uint8) for b,size in SIZES.items()}
        data = formats.packet(ids,4096,16,arrays)
        header = formats.HEADER.unpack_from(data)
        self.assertEqual(header[:5],(b"LVRAM01\0",1,4096,16,256))
        self.assertEqual(header[24],len(data))
        self.assertEqual(len(data)%256,0)
        maps,ranks,payload = header[17],header[18],header[21]
        for i in range(len(ids)):
            kind = (data[maps+i//4] >> (2*(i%4))) & 3
            self.assertEqual(kind,ids[i])
            rank = struct.unpack_from("<I",data,ranks+(i//32)*16+kind*4)[0]
            rank += int((ids[(i//32)*32:i] == kind).sum())
            size = SIZES[kind+1]
            pos = payload + header[13+kind] + rank*size
            self.assertEqual(data[pos:pos+size],arrays[kind][i].tobytes())


class Checks(unittest.TestCase):
    def test_paired_losses_do_not_cancel(self):
        qs = engine.questions(2)
        expected = {q["id"]:q["choices"]["ABCD".index(q["answer"])] for q in qs}
        before = dict(peak=5100000000,answers=dict(expected))
        after = dict(peak=5000000001,answers=dict(expected))
        before["answers"][qs[0]["id"]] = "wrong"
        after["answers"][qs[1]["id"]] = "wrong"
        after["answers"][qs[-1]["id"]] = "wrong"
        cfg = dict(DEFAULT,tests=2,vram_mb=5000)
        check = engine.compare(cfg,qs,before,after)
        self.assertEqual(check["reasons"],[DOMAINS[0],"vram"])
        self.assertEqual(check["domains"][0]["gained"],1)
        self.assertEqual(check["domains"][0]["lost"],1)
        self.assertEqual(check["domains"][2]["lost"],1)
        self.assertFalse(engine.compare(dict(cfg,max_lost=1,vram_mb=None),qs,before,after)["reasons"])
        with self.assertRaises(ValueError):
            engine.compare(cfg,qs[:-1],before,after)

    def test_run_rejects_incomplete_and_inactive_packets(self):
        sample = dict(local_used=1,dxgi_status=0,sidecar_tensors=0,sidecar_resident=0)
        r = dict(status="completed",loaded=sample,warmed=sample,runs=[dict(id="a",memory=sample,text="x")])
        self.assertEqual(engine.validate_run(r,["a"],0)["answers"],{"a":"x"})
        for ids,size in [(["a","b"],0),(["a"],50)]:
            with self.assertRaises(RuntimeError):
                engine.validate_run(r,ids,size)

    def test_cancel_and_bad_digest_never_infer(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model = root / "original"
            model.write_bytes(b"original")
            with (patch.object(engine,"RUNS",root),patch.object(engine,"MODEL",model),
                  patch.object(engine,"missing",return_value=None),
                  patch.object(engine,"run_model") as runner):
                stop = Event()
                stop.set()
                self.assertEqual(engine.build({},cancel=stop)["status"],"cancelled")
                result = engine.build({})
                self.assertEqual(result["status"],"error")
                self.assertIn("checksum",result["error"])
                runner.assert_not_called()
                self.assertEqual(model.read_bytes(),b"original")

    def test_one_job_only(self):
        jobs = Jobs()
        jobs.state.update(id="x",busy=True)
        with self.assertRaises(ValueError):
            jobs.api("/start",{})
        jobs.api("/cancel",{"id":"y"})
        self.assertFalse(jobs.stop.is_set())
        self.assertTrue(jobs.api("/cancel",{"id":"x"})["cancelling"])

    @unittest.skipUnless(os.name == "nt", "The CUDA runtime targets Windows")
    def test_gpu_slot(self):
        with tempfile.TemporaryDirectory() as td, patch.object(engine, "RUNS", Path(td)):
            with engine.gpu_slot():
                with self.assertRaises(RuntimeError), engine.gpu_slot():
                    self.fail("Two builds acquired the same GPU slot")
            with engine.gpu_slot():
                pass


if __name__ == "__main__":
    unittest.main()
