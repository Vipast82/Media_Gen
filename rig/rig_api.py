"""
Tiny HTTP API for the rig container (UniRig skeleton + skin prediction, Blender clean-up and format conversion).
One job at a time; each job runs as its own process (rig_job.py) so GPU memory is fully returned afterwards.
Same protocol as the singer container.

Files are exchanged through the shared /rig folder (mounted in media-mcp too): media-mcp writes the inputs
into /rig/work/<id>/ and reads the outputs from there.

POST   /jobs           {"id", "kind": rig|convert|animate|vehicle|template|finish|clips|assembly, ...spec}  -> 202 (409 if busy)
GET    /status/<id>    -> status.json written by the job ({"state", "progress", "error", "result"})
POST   /cancel/<id>    -> SIGTERM to the running job
DELETE /job/<id>       -> remove its work folder (not while running)
GET    /health         -> {"ok", "busy", "models": {...}, "unirig": commit, "blender": version}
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

ROOT = Path(os.environ.get("RIG_DIR", "/rig"))
WORK = ROOT / "work"
MODELS = ROOT / "models"
PORT = int(os.environ.get("PORT", "8198"))
UNIRIG_DIR = Path(os.environ.get("UNIRIG_DIR", "/opt/unirig"))
HF_HOME = Path(os.environ.get("HF_HOME", "/rig/hf-cache"))
KINDS = ("rig", "convert", "animate", "vehicle", "template", "finish", "clips", "assembly", "faceviews")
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
                proc = subprocess.Popen([sys.executable, str(Path(__file__).with_name("rig_job.py")), str(d)],
                                        stdout=logf, stderr=subprocess.STDOUT, cwd=str(UNIRIG_DIR))
                _busy["proc"] = proc
        except OSError as exc:
            write_status(jid, state="failed", error=f"could not start the rig job: {exc}")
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
                write_status(jid, state="failed", error=f"rig job exited with {rc}: {tail}")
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
            commit = (UNIRIG_DIR / "UNIRIG_COMMIT").read_text().strip() if (UNIRIG_DIR / "UNIRIG_COMMIT").is_file() else "?"
            hub = HF_HOME / "hub" / "models--VAST-AI--UniRig" / "snapshots"
            have = {p.relative_to(p.parents[2]).as_posix() for p in hub.glob("*/*/*/model.ckpt")} if hub.is_dir() else set()
            models = {"skeleton (UniRig, 1.4 GB)": any("skeleton/" in h for h in have),
                      "skin weights (UniRig)": any(h.startswith("skin/") for h in have)}
            blender = (UNIRIG_DIR / "BLENDER_VERSION").read_text().strip() if (UNIRIG_DIR / "BLENDER_VERSION").is_file() else "?"
            return self.send_json(200, {"ok": True, "busy": busy, "unirig": commit, "blender": blender, "models": models,
                                        "template": (Path(__file__).parent / "rig_template.py").is_file(),
                                        "finish": True, "clips": True, "assembly": (Path(__file__).parent / "rig_assembly.py").is_file(),
                                        "faceviews": (Path(__file__).parent / "rig_faceviews.py").is_file(),
                                        "note": "models download on the first rig job (about 2 GB)"})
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
                return self.send_json(400, {"error": "need id and kind (rig, convert, animate, vehicle, template, finish, clips or assembly)"})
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
    MODELS.mkdir(parents=True, exist_ok=True)
    for p in WORK.glob("*/status.json"):     # a job that was mid-run when the container stopped can't be resumed
        try:
            st = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        if st.get("state") not in ("done", "failed", "cancelled"):
            write_status(p.parent.name, state="failed", error="interrupted: the rig service restarted")
    log(f"rig api on :{PORT}, work in {WORK}, models in {HF_HOME}")
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
