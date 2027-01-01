"""
Tiny HTTP API for the puppet container (Puppeteer: skeleton + skin prediction and video-guided animation).
One job at a time; each job runs as its own process (puppet_job.py) so GPU memory is fully returned afterwards.
Same protocol as the singer and rig containers.

Files are exchanged through the shared /puppet folder (mounted in media-mcp too): media-mcp writes the inputs
into /puppet/work/<id>/ and reads the outputs from there.

POST   /jobs           {"id", "kind": rig|animate, ...spec}  -> 202 (409 if busy)
GET    /status/<id>    -> status.json written by the job ({"state", "progress", "error", "result"})
POST   /cancel/<id>    -> SIGTERM to the running job
DELETE /job/<id>       -> remove its work folder (not while running)
GET    /health         -> {"ok", "busy", "models": {...}, "puppeteer": commit}
"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import puppet_job                     # only for its checkpoint list (the jobs run as their own processes)

ROOT = Path(os.environ.get("PUPPET_DIR", "/puppet"))
WORK = ROOT / "work"
PORT = int(os.environ.get("PORT", "8199"))
PUP = Path(os.environ.get("PUPPETEER_DIR", "/opt/puppeteer"))
KINDS = ("rig", "animate")
ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_lock = threading.Lock()
_busy: dict = {"id": None, "proc": None}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def read_status(jid: str):
    p = WORK / jid / "status.json"
    try:
        return json.loads(p.read_text()) if p.is_file() else None
    except json.JSONDecodeError:
        return {"state": "starting"}


def write_status(jid: str, **fields):
    p = WORK / jid / "status.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    st = read_status(jid) or {}
    st.update(fields, updated=time.time())
    tmp = p.with_name(f"status.api-{threading.get_ident()}.tmp")   # the job process uses its own temp name
    tmp.write_text(json.dumps(st))
    tmp.replace(p)


def run(jid: str):
    d = WORK / jid
    try:
        logf = open(d / "job.log", "a")
    except OSError as exc:
        with _lock:
            _busy.update(id=None, proc=None)
        log(jid, "could not start:", exc)
        write_status(jid, state="failed", error=f"could not write the job's log: {exc}")
        return
    try:
        try:
            with _lock:
                proc = subprocess.Popen([sys.executable, str(Path(__file__).with_name("puppet_job.py")), str(d)],
                                        stdout=logf, stderr=subprocess.STDOUT, cwd=str(d))
                _busy["proc"] = proc
        except OSError as exc:
            write_status(jid, state="failed", error=f"could not start the puppet job: {exc}")
            return
        if (read_status(jid) or {}).get("cancel_requested"):     # cancelled before the process existed
            proc.send_signal(signal.SIGTERM)
        rc = proc.wait()
        st = read_status(jid) or {}
        if st.get("state") not in ("done", "failed", "cancelled"):
            if st.get("cancel_requested"):
                write_status(jid, state="cancelled", progress="cancelled")
            else:
                tail = (d / "job.log").read_text(errors="replace")[-600:]
                write_status(jid, state="failed", error=f"puppet job exited with {rc}: {tail}")
        elif st.get("cancel_requested") and st.get("state") != "done":
            write_status(jid, state="cancelled", progress="cancelled")
        log(jid, "finished:", (read_status(jid) or {}).get("state"))
    finally:
        logf.close()
        with _lock:
            _busy.update(id=None, proc=None)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send_json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def jid(self, prefix):
        j = self.path[len(prefix):].split("?")[0]
        return j if ID_RE.match(j) else None

    def do_GET(self):
        if self.path == "/health":
            with _lock:
                busy = _busy["id"]
            commit = (PUP / "PUPPETEER_COMMIT").read_text().strip() if (PUP / "PUPPETEER_COMMIT").is_file() else "?"
            return self.send_json(200, {"ok": True, "busy": busy, "puppeteer": commit,
                                        "models": puppet_job.checkpoints_present(),
                                        "note": "models download on the first jobs (about 9.5 GB)"})
        if self.path.startswith("/status/"):
            j = self.jid("/status/")
            st = read_status(j) if j else None
            return self.send_json(200, st) if st else self.send_json(404, {"error": "unknown job"})
        self.send_json(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0) or 0)
        raw = self.rfile.read(length) if length else b"{}"
        if self.path == "/jobs":
            try:
                spec = json.loads(raw)
                j = spec["id"]
                assert ID_RE.match(j) and spec.get("kind") in KINDS
            except Exception:  # noqa: BLE001
                return self.send_json(400, {"error": "need id and kind (rig or animate)"})
            existing = read_status(j)
            if existing and existing.get("state") not in ("failed", "cancelled"):
                return self.send_json(200, existing)
            with _lock:
                if _busy["id"]:
                    return self.send_json(409, {"error": "busy", "busy": _busy["id"]})
                _busy["id"] = j
            try:
                d = WORK / j
                d.mkdir(parents=True, exist_ok=True)
                (d / "spec.json").write_text(json.dumps(spec))
                (d / "status.json").unlink(missing_ok=True)
                write_status(j, state="queued", progress="queued", kind=spec["kind"])
                threading.Thread(target=run, args=(j,), daemon=True).start()
            except Exception as exc:  # noqa: BLE001      5.74.0: a full disk here left the service "busy" until a restart
                with _lock:
                    if _busy["id"] == j:
                        _busy.update(id=None, proc=None)
                log(j, "could not start:", exc)
                return self.send_json(500, {"error": f"could not start the job: {exc}"[:300]})
            log(j, "started", spec["kind"])
            return self.send_json(202, read_status(j))
        if self.path.startswith("/cancel/"):
            j = self.jid("/cancel/")
            st = read_status(j) if j else None
            if not st:
                return self.send_json(404, {"error": "unknown job"})
            if st.get("state") in ("done", "failed", "cancelled"):
                return self.send_json(200, {"cancelled": False, "state": st.get("state")})
            write_status(j, cancel_requested=True)
            with _lock:
                proc = _busy["proc"] if _busy["id"] == j else None
            if proc:
                proc.send_signal(signal.SIGTERM)
            else:
                write_status(j, state="cancelled", progress="cancelled")
            return self.send_json(200, {"cancelled": True})
        self.send_json(404, {"error": "not found"})

    def do_DELETE(self):
        if self.path.startswith("/job/"):
            j = self.jid("/job/")
            with _lock:
                running = _busy["id"] == j
            if j and not running:
                shutil.rmtree(WORK / j, ignore_errors=True)
                return self.send_json(200, {"deleted": True})
            return self.send_json(409, {"error": "running or unknown"})
        self.send_json(404, {"error": "not found"})


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    for p in WORK.glob("*/status.json"):     # a job that was mid-run when the container stopped can't be resumed
        try:
            st = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        if st.get("state") not in ("done", "failed", "cancelled"):
            write_status(p.parent.name, state="failed", error="interrupted: the puppet service restarted")
    log(f"puppet api on :{PORT}, work in {WORK}, models in {ROOT / 'ckpt'}")
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
