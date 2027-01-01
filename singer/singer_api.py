"""
Tiny HTTP API for the singer container (SoulX-Singer: stem separation, song analysis, parody / cover singing).
One job at a time; each job runs as its own process (singer_job.py) so GPU memory is fully returned afterwards.
Score jobs (5.62.4) go to one long-lived scoring process instead, which keeps the judge models loaded and is stopped
after SCORE_KEEP_SECONDS (default 900) without a score job, so its RAM is given back.

Files are exchanged through the shared /singer folder (mounted in media-mcp too): media-mcp writes the inputs
into /singer/work/<id>/ and reads the outputs from there.

POST   /jobs           {"id", "kind": analyze|separate|sing|score, ...spec}  -> 202 (409 if busy)
GET    /status/<id>    -> status.json written by the job ({"state", "progress", "error", "result"})
POST   /cancel/<id>    -> SIGTERM to the running job
DELETE /job/<id>       -> remove its work folder (not while running)
GET    /health         -> {"ok", "busy", "models": {...}, "soulx": commit}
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

ROOT = Path(os.environ.get("SINGER_DIR", "/singer"))
WORK = ROOT / "work"
MODELS = ROOT / "models"
PORT = int(os.environ.get("PORT", "8197"))
SOULX_DIR = Path(os.environ.get("SOULX_DIR", "/opt/soulx"))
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


SCORE_KEEP_SECONDS = int(os.environ.get("SCORE_KEEP_SECONDS", "900"))
# 5.63.0: the longest one score job may take (media-mcp stops waiting after 900 s). A judge model that hung kept the
# service busy with that job for ever, so every later job was answered "busy". 0 = no limit, as before.
SCORE_JOB_SECONDS = int(os.environ.get("SCORE_JOB_SECONDS", "1200") or 0)
_scorer: dict = {"proc": None, "last": 0.0, "log": None}


def _scorer_proc():
    """The long-lived scoring process (singer_job.py --serve-score), started on first use or after it stopped."""
    p = _scorer["proc"]
    if p is None or p.poll() is not None:
        if _scorer["log"]:
            _scorer["log"].close()
        _scorer["log"] = open(WORK / "scorer.log", "a")
        p = subprocess.Popen([sys.executable, str(Path(__file__).with_name("singer_job.py")), "--serve-score"],
                             stdin=subprocess.PIPE, stdout=_scorer["log"], stderr=subprocess.STDOUT,
                             cwd=str(SOULX_DIR), text=True)
        _scorer["proc"] = p
    return p


def _scorer_reaper():
    while True:
        time.sleep(30)
        with _lock:
            p, busy = _scorer["proc"], _busy["id"]
            if (p is not None and p.poll() is None and not busy
                    and time.time() - _scorer["last"] > SCORE_KEEP_SECONDS):
                p.terminate()
                _scorer["proc"] = None
                log("scorer", f"stopped after {SCORE_KEEP_SECONDS} s idle (RAM given back)")


def run_score(jid: str):
    """A score job on the long-lived scorer; status.json is written by the scorer as by a job process."""
    try:
        with _lock:
            p = _scorer_proc()
            _busy["proc"] = p
        if (read_status(jid) or {}).get("cancel_requested"):
            write_status(jid, state="cancelled", progress="cancelled")
            return
        p.stdin.write(str(WORK / jid) + "\n")
        p.stdin.flush()
        t0 = time.time()
        limit = SCORE_JOB_SECONDS
        try:                                  # 5.65.0: a long job (splitting a whole song) may ask for more, to 2 hours
            asked = float(json.loads((WORK / jid / "spec.json").read_text()).get("limit_seconds") or 0)
            limit = max(limit, min(7200.0, asked)) if limit > 0 else limit
        except (OSError, ValueError, TypeError):
            pass
        while True:
            st = read_status(jid) or {}
            if st.get("state") in ("done", "failed", "cancelled"):
                break
            if limit > 0 and time.time() - t0 > limit and p.poll() is None:
                with _lock:               # the scorer is stuck in this job: stop it; the next job starts a new one
                    p.terminate()
                    _scorer["proc"] = None
                write_status(jid, state="failed", error=f"the audio judges did not finish within {limit:.0f} s; "
                                                        "the scoring process was stopped")
                break
            if p.poll() is not None:
                if st.get("cancel_requested"):
                    write_status(jid, state="cancelled", progress="cancelled")
                else:
                    tail = (WORK / "scorer.log").read_text(errors="replace")[-600:]
                    write_status(jid, state="failed", error=f"the scoring process exited: {tail}")
                break
            time.sleep(0.1)
        log(jid, "finished:", (read_status(jid) or {}).get("state"))
    except (OSError, BrokenPipeError) as exc:
        write_status(jid, state="failed", error=f"could not reach the scoring process: {exc}")
    finally:
        with _lock:
            _scorer["last"] = time.time()
            _busy.update(id=None, proc=None)


def run(jid: str):
    d = WORK / jid
    try:
        kind = json.loads((d / "spec.json").read_text()).get("kind")
    except (OSError, json.JSONDecodeError):
        kind = None
    if kind == "score" and SCORE_KEEP_SECONDS > 0:
        return run_score(jid)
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
                proc = subprocess.Popen([sys.executable, str(Path(__file__).with_name("singer_job.py")), str(d)],
                                        stdout=logf, stderr=subprocess.STDOUT, cwd=str(SOULX_DIR))
                _busy["proc"] = proc
        except OSError as exc:
            write_status(jid, state="failed", error=f"could not start the singer job: {exc}")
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
                write_status(jid, state="failed", error=f"singer job exited with {rc}: {tail}")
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
            commit = (SOULX_DIR / "SOULX_COMMIT").read_text().strip() if (SOULX_DIR / "SOULX_COMMIT").is_file() else "?"
            models = {"preprocess": (MODELS / "SoulX-Singer-Preprocess" / ".ok-rmvpe.pt").is_file(),
                      "parody (SVS)": (MODELS / "SoulX-Singer" / ".ok-model.pt").is_file(),
                      "cover (SVC)": (MODELS / "SoulX-Singer" / ".ok-model-svc.pt").is_file()}
            return self.send_json(200, {"ok": True, "busy": busy, "soulx": commit, "models": models})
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
                assert ID_RE.match(j) and spec.get("kind") in ("analyze", "separate", "sing", "score")
            except Exception:  # noqa: BLE001
                return self.send_json(400, {"error": "need id and kind (analyze, separate, sing or score)"})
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
    link = SOULX_DIR / "pretrained_models"
    if not link.exists():
        try:
            link.symlink_to(MODELS)
        except OSError as exc:
            log("could not link pretrained_models:", exc)
    for p in WORK.glob("*/status.json"):     # a job that was mid-run when the container stopped can't be resumed
        try:
            st = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        if st.get("state") not in ("done", "failed", "cancelled"):
            write_status(p.parent.name, state="failed", error="interrupted: the singer service restarted")
    threading.Thread(target=_scorer_reaper, daemon=True).start()
    log(f"singer api on :{PORT}, work in {WORK}, models in {MODELS}")
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
