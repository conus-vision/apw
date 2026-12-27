"""Loopback-only control surface. No supplied paths or commands are executed."""
import json
import secrets
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import live, engine
from .planner import DEFAULT, HERE, RUNS, read


def history():
    reports = {}
    for path in sorted(RUNS.glob("*/report.json"), reverse=True):
        if not path.resolve().is_relative_to(RUNS) or path.stat().st_size > 1_000_000:
            continue
        try:
            data = read(path)
            if data["status"] in ("passed", "rejected"):
                reports[path.parent.name] = data
        except (ValueError, OSError, KeyError, TypeError):
            continue
        if len(reports) >= 20:
            break
    return reports


class Jobs:
    def __init__(self):
        self.lock = threading.Lock()
        self.state = {"stage": "idle", "busy": False}
        self.stop = threading.Event()
        self.worker = None
        self.library = {}
        self.draft = None
        self.version = 0

    def api(self, path, raw):
        if path == "/library":
            with self.lock:
                if not self.library or (raw.get("refresh") and not self.state["busy"]):
                    self.library = live.inventory()
                return dict(live.choices(self.library),presets=read(HERE/"presets.json"))
        if path in ("/apply","/sync","/snapshot"):
            with self.lock:
                if path != "/sync":
                    if self.state["busy"]:
                        raise ValueError("A build is already running")
                    if raw.get("version") != self.version:
                        raise ValueError("Settings changed. Read the current settings before editing.")
                    checked = live.prepare(raw["config"],self.library)
                    self.draft = checked["config"]
                    self.version += 1
                return dict(version=self.version,config=self.draft,job=self.state.get("id"),
                            busy=self.state["busy"],stage=self.state["stage"])
        if path == "/history":
            return [{"id": key, "config": r["config"], "status": r["status"]}
                    for key, r in history().items()]
        if path == "/report":
            item = history().get(str(raw.get("id")))
            if not item:
                raise ValueError("Missing report")
            return item
        if path == "/plan":
            return live.preview(raw, self.library)
        with self.lock:
            if path in ("/start","/start-current"):
                if self.state["busy"]:
                    raise ValueError("A build is already running")
                if path == "/start-current":
                    if not self.draft or raw.get("version")!=self.version:
                        raise ValueError("Read current settings and specify the matching version")
                    raw = self.draft
                checked = live.preview(raw, self.library)
                if checked["missing"]:
                    raise ValueError("Required file missing: "+checked["missing"])
                config = checked["config"]
                self.stop.clear()
                self.state = dict(stage="queued", percent=0, busy=True, config=config,
                                  id=secrets.token_hex(8))
                self.worker = threading.Thread(target=self.execute, args=(config,))
                self.worker.start()
            elif path == "/cancel":
                if self.state["busy"] and raw.get("id") == self.state["id"]:
                    self.stop.set()
            elif path != "/state":
                raise ValueError("Unknown operation")
            return dict(self.state, cancelling=self.stop.is_set() and self.state["busy"])

    def execute(self, config):
        def progress(stage, pct):
            with self.lock:
                self.state.update(stage=stage, percent=pct)
        try:
            report = live.build(config, self.library, progress, self.stop)
        except Exception as exc:
            report = dict(status="error", error=str(exc))
        with self.lock:
            self.state.update(stage=report["status"], busy=False, percent=100, report=report)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, body, mime="application/json", code=200):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                         "frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        assets = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
                  "/style.css": ("style.css", "text/css"), "/silver.css": ("silver.css","text/css")}
        if self.headers.get("Host") != self.server.host or self.path not in assets:
            return self.send_error(404)
        file, mime = assets[self.path]
        content = (HERE / file).read_bytes()
        if file == "index.html":
            content = content.replace(b"__NONCE__", self.server.nonce.encode())
        self.send(content, mime)

    def do_POST(self):
        if (self.headers.get("Host") != self.server.host
                or self.headers.get("Origin") != "http://" + self.server.host
                or self.headers.get("X-Studio") != self.server.nonce
                or self.headers.get_content_type() != "application/json"):
            return self.send_error(403)
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= 16384:
                raise ValueError("Invalid request size")
            body = json.loads(self.rfile.read(n))
            if not isinstance(body, dict):
                raise ValueError("Expected a JSON object")
            if self.path == "/defaults":
                return self.send(DEFAULT)
            data = self.server.jobs.api(self.path, body)
        except (ValueError, KeyError, OSError, RecursionError) as exc:
            return self.send({"error": str(exc)}, code=400)
        self.send(data)


def create_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.host = "127.0.0.1:" + str(server.server_port)
    server.nonce = secrets.token_hex(24)
    server.jobs = Jobs()
    return server


def serve(no_browser=False):
    with create_server() as server:
        RUNS.mkdir(parents=True,exist_ok=True)
        pointer = RUNS/".studio.json"
        engine.save(pointer,dict(port=server.server_port))
        url = "http://" + server.host + "/"
        print(f"APW Studio   {url}\nKeep this window open. Press Ctrl+C to exit.", flush=True)
        if not no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            server.jobs.stop.set()
            if server.jobs.worker:
                server.jobs.worker.join()
        finally:
            if pointer.is_file() and read(pointer).get("port")==server.server_port:
                pointer.unlink(missing_ok=True)
