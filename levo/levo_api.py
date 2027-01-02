"""
Tiny HTTP API around LeVo2.cpp (levo-cli -> tokens, levo-render -> 48 kHz stereo WAV). One song at a time.

POST /generate   {"id", "lyrics", "prompt", "duration", "seed", "steps", "cfg", "lm"}  -> 202 (409 if busy)
GET  /status/ID  -> {"state": queued|downloading|tokens|render|done|failed|cancelled, "progress", "error"}
GET  /file/ID    -> the WAV
POST /cancel/ID  -> stops the running stage (SIGTERM; LeVo2.cpp exits cleanly between steps)
DELETE /job/ID   -> removes the work folder
GET  /health     -> {"ok", "busy", "models", "commit"}

Models come from huggingface.co/ckadirt/LeVo2-GGUF and are downloaded on first use, checked against their
.sha256 sidecars. Personal use only (LeVo 2 weights: research/academic/education licence).
"""
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(os.environ.get("LEVO_DIR", "/levo"))
MODELS = ROOT / "models"
WORK = ROOT / "work"
BIN = Path(os.environ.get("LEVO_BIN", "/opt/levo/bin"))
HF = os.environ.get("LEVO_HF_REPO", "https://huggingface.co/ckadirt/LeVo2-GGUF/resolve/main")
LM_FILES = {
    "large": os.environ.get("LEVO_LM_LARGE", "LeVo2-v2-large-Q8_0.gguf"),
    "medium": os.environ.get("LEVO_LM_MEDIUM", "LeVo2-v2-medium-F16.gguf"),
}
FLOW_FILE = os.environ.get("LEVO_FLOW", "LeVo2-v2-flow-F32.gguf")
VAE_FILE = os.environ.get("LEVO_VAE", "LeVo2-v2-vae-F16.gguf")
PORT = int(os.environ.get("PORT", "8191"))
ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

_lock = threading.Lock()
_busy = {"id": None, "proc": None}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def status_path(jid):
    return WORK / jid / "status.json"


def read_status(jid):
    p = status_path(jid)
    return json.loads(p.read_text()) if p.is_file() else None


def write_status(jid, **fields):
    p = status_path(jid)
    p.parent.mkdir(parents=True, exist_ok=True)
    st = read_status(jid) or {}
    st.update(fields, updated=time.time())
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(st))
    tmp.replace(p)
    return st


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_model(name, jid=None):
    """Download a GGUF (and its .sha256 sidecar) once; verify the hash."""
    MODELS.mkdir(parents=True, exist_ok=True)
    target = MODELS / name
    if target.is_file():
        return target
    if jid:
        write_status(jid, state="downloading", progress=f"downloading {name} (first use only)")
    log("downloading", name)
    side = MODELS / (name + ".sha256")
    urllib.request.urlretrieve(f"{HF}/{name}.sha256", side)
    expected = side.read_text().split()[0].strip().lower()
    part = MODELS / (name + ".part")
    subprocess.run(["curl", "-L", "--fail", "--retry", "3", "-C", "-", "-o", str(part), f"{HF}/{name}"], check=True)
    got = sha256(part)
    if got != expected:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"{name}: SHA-256 mismatch (got {got[:12]}, expected {expected[:12]})")
    part.replace(target)
    return target


def run_stage(jid, state, cmd):
    if (read_status(jid) or {}).get("state") == "cancelled":
        raise InterruptedError()
    write_status(jid, state=state, progress=f"{state} started")
    log(jid, state, " ".join(cmd))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    with _lock:
        _busy["proc"] = proc
    last = ""
    for line in proc.stdout:
        line = line.strip()
        if line:
            last = line
            write_status(jid, progress=f"{state}: {line[-240:]}")
    rc = proc.wait()
    with _lock:
        _busy["proc"] = None
    if (read_status(jid) or {}).get("state") == "cancelled" or rc == 130:
        raise InterruptedError()
    if rc != 0:
        raise RuntimeError(f"{Path(cmd[0]).name} exited with {rc}: {last[-400:]}")


def worker(jid, req):
    d = WORK / jid
    try:
        lm = ensure_model(LM_FILES[req.get("lm", "large")], jid)
        flow = ensure_model(FLOW_FILE, jid)
        vae = ensure_model(VAE_FILE, jid)
        (d / "lyrics.txt").write_text(req["lyrics"], encoding="utf-8")
        seed = str(int(req.get("seed", 1234)))
        run_stage(jid, "tokens", [
            str(BIN / "levo-cli"), "--model", str(lm), "--lyrics", str(d / "lyrics.txt"),
            "--prompt", req.get("prompt") or "pop", "--duration", str(float(req["duration"])),
            "--output", str(d / "tokens.npy"), "--backend", "cuda", "--seed", seed,
            "--progress", "plain", "--progress-interval", "5"])
        run_stage(jid, "render", [
            str(BIN / "levo-render"), str(d / "tokens.npy"), "--flow-model", str(flow), "--vae-model", str(vae),
            "--output", str(d / "song.wav"), "--backend", "cuda", "--steps", str(int(req.get("steps", 50))),
            "--cfg", str(float(req.get("cfg", 1.5))), "--seed", seed, "--progress", "plain", "--progress-interval", "5"])
        write_status(jid, state="done", progress="done", file="song.wav")
        log(jid, "done")
    except InterruptedError:
        write_status(jid, state="cancelled", progress="cancelled")
        log(jid, "cancelled")
    except Exception as exc:  # noqa: BLE001
        write_status(jid, state="failed", error=str(exc)[:800])
        log(jid, "failed:", exc)
    finally:
        with _lock:
            _busy["id"] = None
            _busy["proc"] = None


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

    def job_id(self, prefix):
        jid = self.path[len(prefix):].split("?")[0]
        return jid if ID_RE.match(jid) else None

    def do_GET(self):
        if self.path == "/health":
            with _lock:
                busy = _busy["id"]
            commit = Path("/opt/levo/LEVO_COMMIT").read_text().strip() if Path("/opt/levo/LEVO_COMMIT").is_file() else "?"
            files = list(LM_FILES.values()) + [FLOW_FILE, VAE_FILE]
            return self.send_json(200, {"ok": True, "busy": busy, "commit": commit,
                                        "models": {f: (MODELS / f).is_file() for f in files}})
        if self.path.startswith("/status/"):
            jid = self.job_id("/status/")
            st = read_status(jid) if jid else None
            return self.send_json(200, st) if st else self.send_json(404, {"error": "unknown job"})
        if self.path.startswith("/file/"):
            jid = self.job_id("/file/")
            f = WORK / jid / "song.wav" if jid else None
            if not f or not f.is_file():
                return self.send_json(404, {"error": "no file"})
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(f.stat().st_size))
            self.end_headers()
            with open(f, "rb") as fh:
                shutil.copyfileobj(fh, self.wfile)
            return
        self.send_json(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0) or 0)
        raw = self.rfile.read(length) if length else b"{}"
        if self.path == "/generate":
            try:
                req = json.loads(raw)
                jid = req["id"]
                assert ID_RE.match(jid)
                assert req.get("lyrics") and float(req["duration"]) > 0
                assert req.get("lm", "large") in LM_FILES
            except Exception:  # noqa: BLE001
                return self.send_json(400, {"error": "need id, lyrics, duration (and lm large|medium)"})
            existing = read_status(jid)
            if existing:
                return self.send_json(200, existing)
            with _lock:
                if _busy["id"]:
                    return self.send_json(409, {"error": "busy", "busy": _busy["id"]})
                _busy["id"] = jid
            try:
                write_status(jid, state="queued", progress="queued", request={k: v for k, v in req.items() if k != "lyrics"})
                threading.Thread(target=worker, args=(jid, req), daemon=True).start()
            except Exception as exc:  # noqa: BLE001      5.74.0: a full disk here left the service "busy" until a restart
                with _lock:
                    if _busy["id"] == jid:
                        _busy.update(id=None, proc=None)
                log(jid, "could not start:", exc)
                return self.send_json(500, {"error": f"could not start the job: {exc}"[:300]})
            return self.send_json(202, read_status(jid))
        if self.path.startswith("/cancel/"):
            jid = self.job_id("/cancel/")
            if not jid or not read_status(jid):
                return self.send_json(404, {"error": "unknown job"})
            write_status(jid, state="cancelled", progress="cancelled")
            with _lock:
                proc = _busy["proc"] if _busy["id"] == jid else None
            if proc:
                proc.send_signal(signal.SIGTERM)
            return self.send_json(200, {"cancelled": True})
        self.send_json(404, {"error": "not found"})

    def do_DELETE(self):
        if self.path.startswith("/job/"):
            jid = self.job_id("/job/")
            with _lock:
                running = _busy["id"] == jid
            if jid and not running:
                shutil.rmtree(WORK / jid, ignore_errors=True)
                return self.send_json(200, {"deleted": True})
            return self.send_json(409, {"error": "running or unknown"})
        self.send_json(404, {"error": "not found"})


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    for p in WORK.glob("*/status.json"):   # anything mid-run when the container stopped can't be resumed
        st = json.loads(p.read_text())
        if st.get("state") in ("queued", "downloading", "tokens", "render"):
            write_status(p.parent.name, state="failed", error="interrupted: the LeVo service restarted")
    log(f"levo api on :{PORT}, models in {MODELS}")
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
