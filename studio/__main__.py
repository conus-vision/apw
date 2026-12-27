import argparse
import json
import sys
from threading import Event

from . import live
from .engine import ask
from .planner import DEFAULT


def main():
    parser = argparse.ArgumentParser(description="Build and test domain-aware GGUF and APW models locally.")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("list")
    web = sub.add_parser("serve")
    web.add_argument("--no-browser", action="store_true")
    chat = sub.add_parser("ask")
    chat.add_argument("directory")
    chat.add_argument("prompt")
    for action in ("plan", "build"):
        cmd = sub.add_parser(action)
        cmd.add_argument("--model", help="Local model ID or exact name from studio list")
        cmd.add_argument("--subjects", nargs="+", metavar="TOPIC=WEIGHT")
        cmd.add_argument("--example", default="")
        cmd.add_argument("--format", choices=["apw", "gguf"], default=DEFAULT["format"])
        cmd.add_argument("--weights", type=int, nargs=3, metavar=("PYTHON", "MATH", "FACTS"),
                         default=DEFAULT["weights"])
        for key in ("saving", "tests", "vram_mb", "max_lost"):
            cmd.add_argument("--" + key.replace("_", "-"), type=int, default=None if key=="tests" else DEFAULT[key])
    args = vars(parser.parse_args())
    command = args.pop("command")
    if command in (None, "serve"):
        from .server import serve
        serve(**args)
    elif command == "ask":
        print(ask(**args))
    else:
        library = live.inventory()
        if command=="list":
            print(json.dumps(live.choices(library),indent=2))
            return
        model, subjects, example = args.pop("model"), args.pop("subjects"), args.pop("example")
        if args["tests"] is None:
            args.pop("tests")
        if model or subjects or example:
            if not subjects:
                parser.error("Use --subjects with the model, for example --subjects sql=3 statistics=2")
            if args["weights"] is not DEFAULT["weights"]:
                parser.error("Choose either --weights or --subjects")
            args.pop("weights")
            key = model or "llama31"
            if key not in library:
                matches = [k for k,(_,_,m) in library.items() if m["name"]==key]
                if len(matches)!=1:
                    parser.error("Choose a model ID or name from studio list")
                key = matches[0]
            args.update(model=key,subjects={s.partition("=")[0]:int(s.partition("=")[2] or 3)
                                            for s in subjects}, example=example)
        if command=="plan":
            print(json.dumps(live.prepare(args,library), indent=2))
            return
        def progress(stage, pct):
            if stage != progress.last:
                print(stage, flush=True, file=sys.stderr)
                progress.last = stage
        progress.last = None
        result = live.build(args,library,progress,Event())
        result.pop("details", None)
        print(json.dumps(result, indent=2))
        return {"passed": 0, "rejected": 2, "cancelled": 3}.get(result["status"], 1)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, RuntimeError) as exc:
        sys.exit(str(exc))
