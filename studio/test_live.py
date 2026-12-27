"""Model discovery, calibration routing and mixed-precision file tests, all offline."""
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import live, models
from .planner import HERE, SOURCE_BYTES


def fixture(path, arch="llama", split=1, typ=12):
    def string(x):
        return struct.pack("<Q",len(x))+x.encode()
    data = bytearray(struct.pack("<4sIQQ",b"GGUF",3,5,2))
    data += string("general.architecture")+struct.pack("<I",8)+string(arch)
    data += string("split.count")+struct.pack("<IH",2,split)
    width = models.WIDTH[typ]*64
    for i in range(4):
        data += string(f"blk.{i}.ffn_gate.weight")+struct.pack("<IQQIQ",2,256,64,typ,i*width)
    data += string("final.weight")+struct.pack("<IQIQ",1,8,0,width*4)
    data += bytes(-len(data)%32)
    path.write_bytes(data+b"m"*width*4+b"z"*32)


class Live(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.model=self.root/"tiny.gguf"
        fixture(self.model)
        self.info=models.layout(self.model)
        self.lib={"tiny":(self.model,self.info,dict(name="test",maximum=22,apw=False,issue=None))}
        self.cfg=dict(model="tiny",subjects={"sql":3,"statistics":2},saving=8)

    def test_domains(self):
        self.assertEqual(len(live.SUBJECTS),57)
        self.assertEqual(len({s["example"] for s in live.SUBJECTS.values()}),57)
        cfg=dict(subjects={k:2 for k in live.SUBJECTS},tests=4,example="Task example")
        examples,items=live.workload(cfg)
        self.assertEqual(len(items),228)
        self.assertEqual(len({q["id"] for q in items}),228)
        self.assertTrue(all(q["expected"]!=q["other"] for q in items))
        self.assertEqual(examples[-1]["text"],cfg["example"])
        self.assertEqual(examples[-1]["weight"],114)

    def test_broken_files_and_splits(self):
        for args in [dict(arch="unsupported"),dict(split=2)]:
            fixture(self.model,**args)
            self.assertIsNone(models.inspect(self.model)[0])
        self.model.write_bytes(b"GGUF")
        self.assertIsNone(models.inspect(self.model)[0])

    def test_discover_files_and_cloud_manifests(self):
        manifest=self.root/"manifests/a/b/model/tag"
        manifest.parent.mkdir(parents=True)
        store=self.root/"blobs"
        store.mkdir()
        with patch.object(models,"FOLDER",self.root),patch.object(models,"STORE",self.root):
            manifest.write_text('{"layers":null}')
            self.assertTrue(any(r[0]==self.model for r in models.discover().values()))
            key="d"*64
            (store/("sha256-"+key)).write_bytes(b"GGUF")
            manifest.write_text(json.dumps(dict(layers=[dict(mediaType="application/vnd.ollama.image.model",
                                                            digest="sha256:"+key)])))
            self.assertEqual(models.discover()[key][1],"model:tag")

    def test_settings_and_budget(self):
        p=live.prepare(self.cfg,self.lib)
        self.assertEqual(p["eligible"],4)
        self.assertEqual(p["config"]["tests"],4)
        self.assertEqual(p["mode"],"live")
        for fields in [dict(model="../tiny.gguf"),dict(format="apw"),dict(tests=5),dict(subjects={}),
                       dict(subjects={"mystery":1}),dict(subjects={"sql":True}),dict(example="z"*1001),
                       dict(subjects={"sql":0}),dict(path="/other")]:
            with self.subTest(fields=fields),self.assertRaises(ValueError):
                live.prepare(dict(self.cfg,**fields),self.lib)

    def test_fixed_and_live_routing(self):
        self.lib["llama31"]=(models.MODEL,self.info,dict(name="test",maximum=22,apw=True,issue=None))
        cfg=dict(model="llama31",subjects={"arithmetic":1})
        fixed=live.prepare(cfg,self.lib)
        self.assertEqual(fixed["original_bytes"],SOURCE_BYTES)
        self.assertEqual(fixed["config"]["weights"],[0,1,0])
        self.assertEqual(live.prepare(dict(cfg,example="Custom"),self.lib)["mode"],"live")

    def test_new_tensor_sizes_and_unchanged_tail(self):
        (self.root/"blocks").mkdir()
        for typ in (1,8,12,13):
            fixture(self.model,typ=typ)
            info=models.layout(self.model)
            self.lib["tiny"]=(self.model,info,self.lib["tiny"][2])
            p=live.prepare(self.cfg,self.lib)
            costs={t["name"]:[0,1,3] for t in info["matrices"]}
            selection=live.assign(p,info,dict(costs=costs))
            original=self.model.read_bytes()
            for i,r in enumerate(info["matrices"]):
                b=selection[r["name"]]
                if b:
                    (self.root/"blocks"/f"{i}.bin").write_bytes(bytes([i+1])*64*live.SIZES[b])
            path,artifact=live.write_gguf(self.root,self.model,info,p,lambda:None)
            self.assertEqual(self.model.read_bytes(),original)
            self.assertEqual(path.read_bytes()[-32:],b"z"*32)
            self.assertLessEqual(artifact["bytes"],len(original)*.92)
            self.assertEqual(artifact["bytes"],p["output_bytes"])
            path.unlink()

    def test_pair_losses_and_packet_checks(self):
        p=live.prepare(self.cfg,self.lib)
        cfg=p["config"]
        _,q=live.workload(cfg)
        baseline=dict(peak=1234,margins={x["id"]:1 for x in q},packets=0,packet_bytes=0)
        trial=dict(baseline,margins={**baseline["margins"],"sql_0":-1})
        self.assertEqual(live.compare(cfg,q,baseline,trial)["reasons"],["sql"])
        with self.assertRaises(ValueError):
            live.compare(cfg,q,baseline,trial,10)
        with self.assertRaises(ValueError):
            live.compare(cfg,q,baseline,dict(trial,margins={}))

    def test_english_controls(self):
        for name in ("index.html","app.js"):
            self.assertNotRegex((HERE/name).read_text("utf8"),r"[\u0400-\u04ff]")
