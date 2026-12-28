"""CLI for an agent running on the same computer as APW Studio."""
import argparse
import http.client
import json
import re
import sys

from . import live
from .planner import HERE, RUNS, read


class Session:
    def __init__(self):
        info = read(RUNS/".studio.json")
        self.port = int(info["port"])
        html = self.send("/",None)
        token = re.search(r'<meta name="studio" content="([0-9a-f]{48})">',html)
        if not token:
            raise ValueError("Open APW Studio first")
        self.token = token[1]

    def send(self,path,body):
        conn = http.client.HTTPConnection("127.0.0.1",self.port,timeout=25)
        try:
            if body is None:
                conn.request("GET","/")
                return conn.getresponse().read(100000).decode()
            conn.request("POST",path,json.dumps(body),headers={"Origin":f"http://127.0.0.1:{self.port}",
                         "Content-Type":"application/json","X-Studio":self.token})
            response=conn.getresponse()
            data=json.loads(response.read())
            if response.status!=200:
                raise ValueError(data.get("error","Studio rejected the request"))
            return data
        finally:
            conn.close()


def summarize(report):
    result={k:report.get(k) for k in ("status","model_name","config","mode","domains","reasons",
                                     "before_vram","after_vram","path","error","warnings")}
    result["config"]={k:v for k,v in (report.get("config") or {}).items() if k!="example"}
    if report.get("domains"):
        result["saved_mb"]=round((report["before_vram"]-report["after_vram"])/1e6,2)
        result["lost_ids"]=[r["id"] for r in report["details"] if r["was_correct"] and not r["correct"]]
        result["weak_baselines"]=[r["domain"] for r in report["domains"] if r["weight"] and not r["before"]]
        result["mode"]=report.get("mode","packaged")
        warnings=list(result.get("warnings") or [])
        if result["mode"]=="live":
            warnings.append("Live calibration uses short examples and elementary two-choice probes; verify on real tasks.")
        counts=(report.get("artifact") or {}).get("counts") or {}
        if counts.get("2",0):
            warnings.append(f"Artifact assigns {counts['2']} matrices/groups to Q2_K.")
        if warnings:
            result["warnings"]=warnings
        result["next_step"]=("Reduce compression and retest without relaxing loss limits."
            if set(report["reasons"])-{"vram"} else "Try a smaller model or increase compression."
            if report["reasons"] else "Validate on independent tasks before relying on this candidate.")
    return result


def configure(args,library,base):
    from .planner import DOMAINS
    cfg=dict(base or {})
    if "weights" in cfg:
        cfg["subjects"]={k:w for k,w in zip(DOMAINS,cfg.pop("weights")) if w}
    cfg.setdefault("model","llama31")
    if args.model:
        hits=[k for k,(_,_,m) in library.items() if args.model in (k,m["name"])]
        if len(hits)!=1:
            raise ValueError("Use an unambiguous model ID from studio list")
        cfg["model"]=hits[0]
    if args.preset:
        cfg["subjects"]=next(p["subjects"] for p in read(HERE/"presets.json") if p["id"]==args.preset)
    if args.subjects:
        cfg["subjects"]={s.partition("=")[0]:int(s.partition("=")[2] or 3) for s in args.subjects}
    cfg.setdefault("subjects",dict(programming=3,arithmetic=3))
    if args.model or args.preset or args.subjects or args.example is not None:
        cfg.pop("tests",None)
    for name in ("tests","format","max_lost","example","saving","vram_mb","min_bits"):
        if getattr(args,name) is not None:
            cfg[name]=getattr(args,name)
    if args.no_limit:
        cfg["vram_mb"]=None
    if args.saving is None and args.vram_mb:
        cfg["saving"]=1  # The planner will meet the memory target with the smallest required savings.
    result=live.preview(cfg,library)
    return result


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    commands=cli.add_subparsers(dest="command",required=True)
    for name in ["current","presets","history","status"]:
        commands.add_parser(name)
    commands.add_parser("build").add_argument("--version",type=int,required=True)
    commands.add_parser("analyze").add_argument("run",nargs="?",default="latest")
    for name in ["suggest","apply"]:
        p=commands.add_parser(name)
        p.add_argument("--model")
        targets=p.add_mutually_exclusive_group()
        targets.add_argument("--preset",choices=[r["id"] for r in read(HERE/"presets.json")])
        targets.add_argument("--subjects",nargs="+")
        p.add_argument("--format",choices=["gguf","apw"])
        p.add_argument("--example")
        for field in ["saving","tests","max-lost","vram-mb"]:
            p.add_argument("--"+field,type=int)
        p.add_argument("--min-bits",type=int,choices=[2,3])
        p.add_argument("--no-limit",action="store_true")
        if name=="apply":
            p.add_argument("--version",type=int,required=True)
    a=cli.parse_args()
    cmd=a.command
    if cmd=="presets":
        return read(HERE/"presets.json")
    if cmd in ("history","analyze"):
        from .server import history
        reports=history()
        if cmd=="history":
            return [dict(run=k,**summarize(v)) for k,v in reports.items()]
        name=next(iter(reports),None) if a.run=="latest" else a.run
        if name not in reports:
            raise ValueError("Choose a completed run from history")
        return dict(run=name,**summarize(reports[name]))
    if cmd=="suggest":
        return configure(a,live.inventory(),{})
    session=Session()
    state=session.send("/sync",{})
    if cmd=="current":
        return state
    if cmd=="status":
        job=session.send("/state",{})
        if job.get("report"):
            job["report"]=summarize(job["report"])
        return job
    if state["version"]!=a.version or state["busy"]:
        raise ValueError("Busy or stale settings. Read current before proceeding.")
    if cmd=="build":
        return session.send("/start-current",dict(version=a.version))
    session.send("/library",{})
    p=configure(a,live.inventory(),state["config"])
    ack=session.send("/apply",dict(config=p["config"],version=a.version))
    return dict(draft=ack,preview=p)


if __name__=="__main__":
    try:
        print(json.dumps(main(),indent=2))
    except (ValueError, OSError, KeyError, http.client.HTTPException) as exc:
        sys.exit(str(exc))
