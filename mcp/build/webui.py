"""
Web console for media-mcp: a single-page app at / (and /ui) plus a JSON API at /api/*.

Create (every MCP tool, through the same validation as chat), jobs (live queue, history, cancel, retry, delete),
files (browse, preview, download, delete), uploads, voices, ComfyUI input cleanup, job statistics, service health
and container logs. Optional password: set GUI_PASSWORD. The MCP endpoint, /upload and /files are not affected.

server.py calls register(<server module>) at import time; everything here reads the server's own job store.
"""
from __future__ import annotations

import asyncio
import copy
import functools
import hashlib
import hmac
from glob import escape as glob_escape
import json
import logging
import os
import platform
import random
import re
import sys
import secrets
import shutil
import statistics
import struct
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import httpx
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, PlainTextResponse, Response

UI_DIR = Path(os.environ.get("UI_DIR", Path(__file__).parent / "ui"))


def _console_password(own: str, token: str, is_open: str) -> tuple:
    """(the console's password, whether that is the MCP token)"""
    as_token = not own and bool(token.strip()) and is_open.strip().lower() not in ("1", "true", "yes", "on")
    return (token.strip() if as_token else own), as_token


# 5.63.0: MCP_TOKEN guards /mcp only. With a token and no console password, POST /api/tools/<tool> still ran every
# tool for anyone who could reach the port, so the token kept nobody out. In that setup the console now asks for the
# MCP token as its password (set GUI_PASSWORD to give the console a password of its own), and a script may send it as
# "Authorization: Bearer <token>". CONSOLE_OPEN=1 keeps the console open on purpose, as it was.
GUI_PASSWORD, TOKEN_AS_PASSWORD = _console_password(os.environ.get("GUI_PASSWORD", ""), os.environ.get("MCP_TOKEN", ""),
                                                    os.environ.get("CONSOLE_OPEN", ""))
COMFY_INPUT_DIR = Path(os.environ.get("COMFY_INPUT_DIR", "/comfy-input"))
DOCKER_SOCK = os.environ.get("DOCKER_SOCK", "/var/run/docker.sock")
LOG_CONTAINERS = [c.strip() for c in os.environ.get("LOG_CONTAINERS", "media-mcp,media-comfyui,media-levo").split(",") if c.strip()]
RESTART_CONTAINERS = [c.strip() for c in os.environ.get("RESTART_CONTAINERS", "media-comfyui,media-levo").split(",") if c.strip()]
SELF_CONTAINER = os.environ.get("SELF_CONTAINER", "media-mcp")
COMFY_HOST_DIR = os.environ.get("COMFY_HOST_DIR", "").rstrip("/")
COMFY_UI_URL = os.environ.get("COMFY_UI_URL", "").rstrip("/")     # where people open ComfyUI in a browser (a link only)
COOKIE = "mg_console"
SESSION_DAYS = 30
JOB_ID_RE = re.compile(r"^[0-9a-f]{12}$")
SAFE_NAME = re.compile(r"^[A-Za-z0-9._-]{1,200}$")
HIDDEN_SUFFIXES = (".json", ".tmp", ".work.wav", ".norm.wav", ".trim.flac", ".part", "_contact.jpg", "_candidates.jpg", "_prompt.txt", "_unbranded.mp4",
                   "_branding.mp4")
EXT_KIND = {
    **{e: "image" for e in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif")},
    **{e: "audio" for e in (".flac", ".wav", ".mp3", ".ogg", ".m4a", ".opus", ".aac")},
    **{e: "video" for e in (".mp4", ".webm", ".mov", ".mkv")},
    ".glb": "model", ".fbx": "model", ".obj": "model", ".stl": "model", ".3mf": "model",
    **{e: "document" for e in (".txt", ".md", ".pdf", ".docx", ".html", ".htm")},
}


class ApiError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def _epoch(ts: Optional[str]) -> Optional[float]:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts).timestamp()
    except ValueError:
        return None


def _kind_of(path: Path) -> str:
    return EXT_KIND.get(path.suffix.lower(), "other")


class _QuietPolls(logging.Filter):
    """Drop the log lines produced by the console's own polling (health probes, GET /api/*), so the log viewer
    shows job activity instead of a wall of status checks."""
    PROBES = re.compile(r'(GET (\S+)?/(system_stats|object_info/\S+|health|queue|models) )|("GET /api/\S* HTTP/1\.\d" 200)')

    def filter(self, record):
        try:
            return not self.PROBES.search(record.getMessage())
        except Exception:  # noqa: BLE001
            return True


def _clean_error(msg: str) -> str:
    """Turn pydantic's multi-line validation report into 'field: problem' lines."""
    msg = re.sub(r"^Error executing tool \w+: ", "", msg)
    if "validation error" not in msg:
        return msg
    lines = msg.splitlines()[1:]
    out, field = [], None
    for ln in lines:
        if ln.startswith("    For further"):
            continue
        if not ln.startswith(" "):
            field = ln.strip()
        else:
            out.append(f"{field}: {re.sub(r' \[type=.*$', '', ln.strip())}")
    return "; ".join(out) or msg


def register(S) -> None:  # noqa: C901 - one closure over the server module keeps this file self-contained
    mcp = S.mcp
    for name in ("httpx", "uvicorn.access"):
        logging.getLogger(name).addFilter(_QuietPolls())
    out_root = S.OUTPUT_ROOT

    # Private libraries (private.py). Each request gets a view: "locked" = private libraries this browser may not
    # open (a PIN is set and it hasn't been entered), "listed" = the private library that is selected in the sidebar.
    # Lists (jobs, files, stats) leave private libraries out unless listed; opening one of their jobs or files
    # directly works whenever they aren't locked.
    import contextvars
    _view: "contextvars.ContextVar[Optional[dict]]" = contextvars.ContextVar("mg_view", default=None)

    def _priv():
        import private
        return private

    def _vw() -> dict:
        v = _view.get()
        return v if v is not None else {"locked": S.private_names(), "listed": set()}

    class _LiveLibraries:
        """The libraries this request lists (they can change while the server runs)."""
        def __iter__(self):
            v = _vw()
            return iter([l["name"] for l in S.libraries() if l["type"] != "private" or l["name"] in v["listed"]])

        def __contains__(self, name):
            return name in S.library_names() and name not in _vw()["locked"]

        def allowed(self):
            return [n for n in S.library_names() if n not in _vw()["locked"]]

    libraries = _LiveLibraries()

    # ------------------------------------------------------------ auth
    secret_path = S.STATE_DIR / "ui_secret"

    def _secret() -> bytes:
        try:
            raw = secret_path.read_bytes()
            if len(raw) >= 32:
                return raw
        except OSError:
            pass
        raw = secrets.token_bytes(32)
        try:
            secret_path.parent.mkdir(parents=True, exist_ok=True)
            secret_path.write_bytes(raw)
        except OSError:
            pass
        return raw

    def _key() -> bytes:
        return hashlib.sha256(_secret() + GUI_PASSWORD.encode()).digest()   # changing the password logs everyone out

    def _token() -> str:
        exp = str(int(time.time()) + SESSION_DAYS * 86400)
        return exp + "." + hmac.new(_key(), exp.encode(), hashlib.sha256).hexdigest()

    def _authed(request: Request) -> bool:
        if not GUI_PASSWORD:
            return True
        if TOKEN_AS_PASSWORD:          # 5.63.0: a script sends the MCP token as it does to /mcp (no login, no cookie)
            auth = request.headers.get("authorization", "")
            given = auth[7:].strip() if auth[:7].lower() == "bearer " else request.headers.get("x-api-key", "")
            if given and hmac.compare_digest(given.encode(), GUI_PASSWORD.encode()):
                return True
        tok = request.cookies.get(COOKIE, "")
        exp, _, sig = tok.partition(".")
        if not (exp.isascii() and exp.isdigit()) or int(exp) < time.time():
            return False
        good = hmac.new(_key(), exp.encode(), hashlib.sha256).hexdigest()
        return hmac.compare_digest(sig, good)

    _login_fail: dict[str, list[float]] = {}
    COOKIE_P = "mg_private"

    def _pkey() -> bytes:
        return hashlib.sha256(_secret() + b"private" + _priv().pin_fingerprint().encode()).digest()

    def _ptoken() -> str:
        exp = str(int(time.time()) + 12 * 3600)
        return exp + "." + hmac.new(_pkey(), exp.encode(), hashlib.sha256).hexdigest()

    def _unlocked(request: Request) -> bool:
        """May this browser open private libraries? Always when no PIN is set."""
        try:
            if not _priv().pin_set():
                return True
        except ImportError:
            return False
        exp, _, sig = request.cookies.get(COOKIE_P, "").partition(".")
        if not (exp.isascii() and exp.isdigit()) or int(exp) < time.time():
            return False
        return hmac.compare_digest(sig, hmac.new(_pkey(), exp.encode(), hashlib.sha256).hexdigest())

    def _enter_view(request: Request):
        priv = S.private_names()
        if not priv:
            return None
        ok = _unlocked(request)
        sel = request.headers.get("x-mg-view", "") or request.query_params.get("library", "")
        return (_view.set({"locked": set() if ok else priv, "listed": ({sel} & priv) if ok else set()}),
                S.PRIVATE_OK.set(ok), S.PRIVATE_LOCKED.set(not ok))

    # DNS-rebinding guard: a hostile web page can point its own domain at this server and then call the API as if it
    # were same-origin. Accept only IP-address hosts, localhost, the PUBLIC_BASE_URL host and names listed in UI_HOSTS.
    from urllib.parse import urlparse
    import ipaddress
    def _ok_names(base: str, ui_hosts: str, allowed: str) -> set:
        names = {"localhost", (urlparse(base).hostname or "").lower()}
        names |= {h.strip().lower() for h in ui_hosts.split(",") if h.strip()}
        if allowed.strip() not in ("", "*", "off"):
            names |= {h.split(":")[0].strip().lower() for h in allowed.split(",") if h.strip()}
        return names

    def _host_ok(hostport: str, names: Optional[set] = None) -> bool:
        host = (urlparse("//" + (hostport or "")).hostname or "").lower()
        if not host:
            return False
        if host in (names or _ok_names(S.PUBLIC_BASE_URL, os.environ.get("UI_HOSTS", ""), os.environ.get("ALLOWED_HOSTS", "*"))):
            return True
        try:
            ipaddress.ip_address(host)
            return True
        except ValueError:
            return False

    S.HOST_GATE["fn"] = _host_ok          # 5.63.0: /files and /upload ask it too when ALLOWED_HOSTS is a list
    if TOKEN_AS_PASSWORD:
        S.log.info("MCP_TOKEN is set and GUI_PASSWORD is not: the console asks for the MCP token as its password")

    def api(path: str, methods=("GET",), auth: bool = True):
        """Register a JSON API route. Mutating calls need the X-MG header (a cross-site page can't send it)."""
        def deco(fn):
            async def handler(request: Request):
                if not _host_ok(request.headers.get("host", "")):
                    return JSONResponse({"error": "unknown host name; add it to UI_HOSTS"}, status_code=403)
                origin = request.headers.get("origin")
                if request.method not in ("GET", "HEAD") and origin and origin != "null" and \
                        urlparse(origin).netloc.lower() != request.headers.get("host", "").lower():
                    return JSONResponse({"error": "cross-origin request refused"}, status_code=403)
                if auth and not _authed(request):
                    return JSONResponse({"error": "login required"}, status_code=401)
                if request.method not in ("GET", "HEAD") and request.headers.get("x-mg") != "1":
                    return JSONResponse({"error": "missing X-MG header"}, status_code=403)
                tokens = _enter_view(request) if auth else None
                try:
                    res = await fn(request)
                except ApiError as exc:
                    return JSONResponse({"error": str(exc)}, status_code=exc.status)
                except Exception as exc:  # noqa: BLE001
                    S.log.exception("web console %s failed", path)
                    return JSONResponse({"error": f"the server hit an error ({type(exc).__name__}); details are in the "
                                                  "media-mcp log"}, status_code=500)
                finally:
                    if tokens:
                        _view.reset(tokens[0])
                        S.PRIVATE_OK.reset(tokens[1])
                        S.PRIVATE_LOCKED.reset(tokens[2])
                resp = res if isinstance(res, Response) else JSONResponse(res)
                if isinstance(resp, JSONResponse):
                    resp.headers["Cache-Control"] = "no-store"
                return resp
            mcp.custom_route(path, methods=list(methods))(handler)
            return fn
        return deco

    async def _json(request: Request) -> dict:
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            raise ApiError("the request body must be JSON")
        if not isinstance(body, dict):
            raise ApiError("the request body must be a JSON object")
        return body

    def _thread(fn, *args, **kwargs):
        return asyncio.to_thread(fn, *args, **kwargs)

    # ------------------------------------------------------------ static UI
    async def ui_index(request: Request):
        f = UI_DIR / "index.html"
        if not f.is_file():
            return PlainTextResponse("web console files are missing (ui/index.html)", status_code=500)
        return FileResponse(f, headers={"Cache-Control": "no-cache"})

    # the console is the site's front page (http://<host>/); /ui keeps working for old bookmarks
    mcp.custom_route("/", methods=["GET"])(ui_index)
    mcp.custom_route("/ui", methods=["GET"])(ui_index)
    mcp.custom_route("/ui/", methods=["GET"])(ui_index)

    async def ui_viewer(request: Request):
        """The 3D viewer script (model-viewer 4.0.0, Apache-2.0), served from the image so it works offline."""
        f = Path(S.__file__).with_name("vendor") / "model-viewer.min.js"
        if not f.is_file():
            return PlainTextResponse("model-viewer is missing", status_code=404)
        return FileResponse(f, media_type="text/javascript", headers={"Cache-Control": "public, max-age=604800"})

    mcp.custom_route("/ui/model-viewer.min.js", methods=["GET"])(ui_viewer)

    UI_FONTS = ("archivo-latin-wdth-normal.woff2", "archivo-latin-ext-wdth-normal.woff2")

    async def ui_font(request: Request):
        """The console's typeface (Archivo variable, SIL OFL 1.1: ui/fonts/OFL.txt), served from the image so the page
        loads nothing from outside. Only the two files the page names are served."""
        name = request.path_params["name"]
        f = UI_DIR / "fonts" / name
        if name not in UI_FONTS or not f.is_file():
            return PlainTextResponse("no such font", status_code=404)
        return FileResponse(f, media_type="font/woff2", headers={"Cache-Control": "public, max-age=31536000, immutable"})

    mcp.custom_route("/ui/fonts/{name}", methods=["GET"])(ui_font)

    @api("/api/session", auth=False)
    async def session(request: Request):
        ok = _authed(request)
        return {"auth_required": bool(GUI_PASSWORD), "ok": ok, "version": S.SERVER_VERSION,
                # where ComfyUI's folder is on the host, only so the console's setup hints can show real paths
                "host_comfy_dir": COMFY_HOST_DIR if ok else ""}

    # 5.63.0: TRUSTED_PROXY = the reverse proxy's address(es) or network(s), comma-separated. When set, X-Real-IP is
    # believed only from there. Unset keeps the old rule (believed from any private address), which a LAN client can
    # use to pose as a new client for every try; the overall limit on wrong passwords below is what holds then.
    @functools.lru_cache(maxsize=4)
    def _proxies(text: str) -> tuple:
        out = []
        for net in text.split(","):
            if net.strip():
                try:
                    out.append(ipaddress.ip_network(net.strip(), strict=False))
                except ValueError:
                    S.log.warning("TRUSTED_PROXY: %r is not an address or network; ignored", net.strip())
        return tuple(out)

    def _login_max_hour() -> int:                                          # wrong passwords an hour, all clients; 0 = no limit
        return int(os.environ.get("LOGIN_MAX_HOUR", "60") or 0)

    def _client_key(request: Request) -> str:
        """Who is asking, for the wrong-password limits: behind the reverse proxy every request comes from the proxy's
        address, so the proxy's X-Real-IP (which it sets itself) is used when the direct peer is the proxy
        (TRUSTED_PROXY) or, with no TRUSTED_PROXY set, a private address."""
        peer = request.client.host if request.client else "?"
        real = (request.headers.get("x-real-ip") or "").strip()
        _trusted_proxy = _proxies(os.environ.get("TRUSTED_PROXY", ""))
        try:
            addr = ipaddress.ip_address(peer)
            if real and (any(addr in n for n in _trusted_proxy) if _trusted_proxy else not addr.is_global):
                return str(ipaddress.ip_address(real))      # 5.63.0: an address only, never free text as a table key
        except ValueError:
            pass
        return peer

    def _prune_fails() -> None:
        """5.63.0: forget clients whose last wrong try is older than the longest window (the table grew for ever)."""
        cut = time.time() - 3600
        for k in [k for k, v in _login_fail.items() if not v or v[-1] < cut]:
            _login_fail.pop(k, None)

    def _pin_guard(request: Request) -> str:
        """PIN tries: 8 per 5 minutes per client and 40 per hour in all (a 4-digit PIN otherwise falls in minutes)."""
        key = "p:" + _client_key(request)
        recent = [t for t in _login_fail.get(key, []) if t > time.time() - 300]
        everyone = [t for t in _login_fail.get("p:*", []) if t > time.time() - 3600]
        if len(recent) >= 8 or len(everyone) >= 40:
            raise ApiError("too many wrong PINs; wait a few minutes", 429)
        return key

    def _pin_failed(key: str) -> None:
        now_ = time.time()
        _login_fail[key] = [t for t in _login_fail.get(key, []) if t > now_ - 300] + [now_]
        _login_fail["p:*"] = [t for t in _login_fail.get("p:*", []) if t > now_ - 3600] + [now_]
        _prune_fails()

    @api("/api/login", methods=("POST",), auth=False)
    async def login(request: Request):
        body = await _json(request)
        await _check_password(request, body.get("password", ""), 401)
        return _signed_in({"ok": True}) if GUI_PASSWORD else {"ok": True}

    def _signed_in(data: dict) -> JSONResponse:
        resp = JSONResponse(data)
        resp.set_cookie(COOKIE, _token(), max_age=SESSION_DAYS * 86400, httponly=True, samesite="strict")
        return resp

    async def _check_password(request: Request, given: Any, status: int) -> None:
        """Raise unless this is the console's password (nothing to check when there is none). Wrong tries are counted."""
        ip = _client_key(request)
        recent = [t for t in _login_fail.get(ip, []) if t > time.time() - 300]
        if len(recent) >= 8:
            raise ApiError("too many wrong passwords; wait 5 minutes", 429)
        everyone = [t for t in _login_fail.get("l:*", []) if t > time.time() - 3600]
        if _login_max_hour() > 0 and len(everyone) >= _login_max_hour():
            # 5.63.0: an overall limit, as the PIN has: a new X-Real-IP per try got past the per-client one
            raise ApiError("too many wrong passwords from all clients in the last hour; wait, or restart media-mcp "
                           "to clear the count", 429)
        if not GUI_PASSWORD:
            return
        if not hmac.compare_digest(str(given or "").encode(), GUI_PASSWORD.encode()):
            _login_fail[ip] = recent + [time.time()]
            _login_fail["l:*"] = everyone + [time.time()]
            _prune_fails()
            await asyncio.sleep(1)
            raise ApiError("wrong password", status)
        _login_fail.pop(ip, None)

    @api("/api/logout", methods=("POST",), auth=False)
    async def logout(request: Request):
        resp = JSONResponse({"ok": True})
        resp.delete_cookie(COOKIE)
        return resp

    # ------------------------------------------------------------ job helpers
    def _rel(url: Any) -> Any:
        if isinstance(url, str) and "/files/" in url:
            return "/files/" + url.split("/files/", 1)[1]
        return url

    def _all_file_urls(obj: Any) -> list[str]:
        found: list[str] = []
        if isinstance(obj, dict):
            for v in obj.values():
                found += _all_file_urls(v)
        elif isinstance(obj, list):
            for v in obj:
                found += _all_file_urls(v)
        elif isinstance(obj, str) and "/files/" in obj and len(obj) < 1000:
            found.append(_rel(obj))
        return list(dict.fromkeys(found))

    def _timing(j: dict) -> dict:
        c, s, f = _epoch(j.get("created")), _epoch(j.get("started")), _epoch(j.get("finished"))
        nowt = time.time()
        wait = ((s or f or nowt) - c) if c else None    # queued jobs: still waiting; never started: until it ended
        run = None
        if s:
            run = (f or nowt) - s
        return {"wait_s": round(wait, 1) if wait is not None and wait >= 0 else None,
                "run_s": round(run, 1) if run is not None and run >= 0 else None}

    def _thumb(j: dict) -> Optional[dict]:
        th = _thumb_pick(j)
        if th:
            p = S._url_to_path(th["url"])
            if not p or not p.is_file():     # its files were deleted from the Files page
                return None
        return th

    def _thumb_pick(j: dict) -> Optional[dict]:
        files = j.get("files") or {}
        for key in ("png", "preview_png", "picture_png", "mp4"):      # 3D jobs: their drawn preview or source picture
            if isinstance(files.get(key), str):
                return {"kind": "video" if key == "mp4" else "image", "url": _rel(files[key])}
        for key in ("mp3", "ogg", "flac", "scene_mp3", "scene_ogg"):
            if isinstance(files.get(key), str):
                return {"kind": "audio", "url": _rel(files[key])}
        for u in _all_file_urls(files):
            k = _kind_of(Path(u))
            if k != "other":
                return {"kind": k, "url": u}
        return None

    def _summary(j: dict) -> dict:
        p = j.get("params") or {}
        text = ""
        for key in ("prompt", "caption", "text", "style", "concept", "script", "lyrics"):
            if isinstance(p.get(key), str) and p[key].strip():
                text = p[key].strip()
                break
        if not text and isinstance(p.get("lines"), list) and p["lines"]:
            text = str(p["lines"][0].get("text", ""))
        out = {k: j.get(k) for k in ("id", "tool", "model", "library", "name", "status", "created", "started",
                                     "finished", "progress", "step_progress", "kind")}
        out.update(_timing(j))
        out["error"] = (j.get("error") or "")[:300] or None
        out["warning"] = j.get("warning")
        out["verdict"], out["failed_checks"] = j.get("verdict"), j.get("failed_checks")
        out["prompt"] = text[:240]
        out["seed"] = p.get("seed")
        out["thumb"] = _thumb(j)
        out["file_count"] = len(_all_file_urls(j.get("files") or {}))
        out["retry_of"] = j.get("retry_of")
        out["parent"] = j.get("parent")
        out["steps"] = len(j.get("children") or [])
        out["project"] = j.get("project")
        out["checks"] = (j.get("checks") or {}).get("summary")
        if j["status"] in ("queued", "running"):         # 5.63.0: the lists show the estimate without a read per job
            out["eta"], out["eta_text"] = j.get("eta"), j.get("eta_text")
        if j["status"] == "queued":
            out["position"] = S._position(j["id"])
        return out

    def _deep(jobs: list[dict]) -> list[dict]:
        """Copies of job records that are safe to read while the workers go on changing the originals."""
        try:
            return json.loads(json.dumps(jobs))
        except (RuntimeError, ValueError):         # a job changed mid-copy: take the slow, consistent path
            with S._lock:      # (a private job's placeholder stays the placeholder: never the record behind it)
                return [json.loads(json.dumps(j if j.get("hidden") else S._jobs.get(j["id"], j))) for j in jobs]

    def _jobs_snapshot(deep: bool = True) -> list[dict]:
        """Every job this request may list. Jobs of a private library that isn't the selected one are left out; while
        they wait or run they show as a nameless placeholder, so the queue and the GPU's state still add up.
        deep=False (5.63.0): the records' own fields only (status, tool, library, dates), for filtering and counting;
        what they hold (params, files, notes) is still the live job's, so pass the few that are shown through _deep().
        The full copy of every record on each poll took 0.35 s with 8,000 stored jobs."""
        priv = S.private_names()
        with S._lock:                          # only a shallow copy under the lock; the deep copy runs outside it
            jobs = [dict(j) for j in S._jobs.values()]
        if deep:
            try:
                jobs = json.loads(json.dumps(jobs))
            except (RuntimeError, ValueError):         # a job changed mid-copy: take the slow, consistent path
                with S._lock:
                    jobs = [json.loads(json.dumps(j)) for j in S._jobs.values()]
        if not priv:
            return jobs
        listed = _vw()["listed"]
        out = []
        for j in jobs:
            if j.get("library") not in priv or j.get("library") in listed:
                out.append(j)
            elif j["status"] in ("queued", "running") and not j.get("parent"):
                out.append({"id": j["id"], "tool": "private_job", "workflow": j.get("workflow"), "kind": j.get("kind"),
                            "library": None, "name": "Private job", "model": "", "params": {}, "files": {},
                            "status": j["status"], "created": j["created"], "started": j.get("started"),
                            "seq": j.get("seq", 0), "error": None, "hidden": True})
        return out

    def _job_or_404(jid: str) -> dict:
        if not JOB_ID_RE.match(jid or ""):
            raise ApiError("not a job id", 404)
        j = S._get(jid)
        if not j or j.get("library") in _vw()["locked"]:
            raise ApiError(f"no job {jid}", 404)
        return j

    def _sidecars(p: Path) -> list[Path]:
        """JSON sidecars that may describe this file: name.json, and base.json for dialogue files base_line01 / base_scene."""
        out = [p.with_suffix(".json")]
        base = re.sub(r"_(line\d+|scene)$", "", p.stem)
        if base != p.stem:
            out.append(p.with_name(base + ".json"))
        return out

    def _sidecar_owner(side: Path) -> Optional[str]:
        try:
            return json.loads(side.read_text()).get("job_id")
        except (OSError, json.JSONDecodeError, AttributeError):
            return None

    def _media_left(side: Path) -> bool:
        """Is any media file still described by this sidecar?"""
        stem = side.stem
        for q in side.parent.glob(glob_escape(stem) + "*"):
            if q == side or q.suffix == ".json" or q.name.endswith(HIDDEN_SUFFIXES):
                continue
            rest = q.name[len(stem):]
            if rest.startswith(".") or re.match(r"^_(line\d+|scene)\.", rest):
                return True
        return False

    def _inside_library(path: Path) -> bool:
        try:
            rp = path.resolve()
        except OSError:
            return False
        return any(rp.is_relative_to((out_root / lib).resolve()) and rp != (out_root / lib).resolve()
                   for lib in libraries.allowed())

    # ------------------------------------------------------------ overview + jobs
    _health_cache: dict = {"t": 0.0, "data": None}

    async def _health_summary(force: bool = False) -> dict:
        if force or not _health_cache["data"] or time.time() - _health_cache["t"] > 15:
            info, healthy = await S.health_info()
            _health_cache.update(t=time.time(), data={"healthy": healthy, **info})
        return _health_cache["data"]

    def _overview_jobs() -> dict:
        # 5.63.0: off the event loop (it ran in the handler and held up MCP calls, file serving and /health for as
        # long as the copy took), and only the jobs that are shown are copied in full
        jobs = _jobs_snapshot(deep=False)
        counts = {s: 0 for s in ("queued", "running", "done", "failed", "cancelled")}
        for j in jobs:
            counts[j["status"]] = counts.get(j["status"], 0) + 1
        active = sorted((j for j in jobs if j["status"] in ("queued", "running")),
                        key=lambda j: (j["status"] != "running", j["created"], j.get("seq", 0)))
        day_ago = time.time() - 86400
        last24 = [j for j in jobs if (_epoch(j.get("created")) or 0) > day_ago]
        recent = sorted((j for j in jobs if j["status"] == "done" and not j.get("parent")),
                        key=lambda j: j.get("finished") or "", reverse=True)[:12]
        return {"counts": counts, "last24": {s: sum(1 for j in last24 if j["status"] == s) for s in counts},
                "active": [_summary(j) for j in _deep(active)], "recent": [_summary(j) for j in _deep(recent)]}

    @api("/api/overview")
    async def overview(request: Request):
        part = await _thread(_overview_jobs)
        try:
            hs = await asyncio.wait_for(_health_summary(), timeout=6)
        except Exception as exc:  # noqa: BLE001
            hs = {"healthy": False, "error": str(exc)}
        return {
            "version": S.SERVER_VERSION, "paused": S.QUEUE_PAUSED.is_set(), "counts": part["counts"],
            "quality": S.quality_for(),
            "last24": part["last24"],
            "active": part["active"], "recent": part["recent"],
            "health": {k: hs.get(k) for k in ("healthy", "comfyui", "levo", "voice_nodes", "3d_models", "prompt_llm", "error")},
            "max_queue": S.MAX_QUEUE, "worker_alive": any(t.name == "job-worker" and t.is_alive() for t in threading.enumerate()),
        }

    @api("/api/jobs")
    async def jobs_list(request: Request):
        q = request.query_params
        status, tool, lib = q.get("status", ""), q.get("tool", ""), q.get("library", "")
        text = q.get("q", "").strip().lower()
        try:
            limit = max(1, min(int(q.get("limit", 50)), 500))
            offset = max(0, int(q.get("offset", 0)))
        except ValueError:
            raise ApiError("limit and offset must be numbers")
        project, steps = q.get("project"), q.get("steps", "") in ("1", "true")

        def listing() -> dict:
            # 5.63.0: in a thread, one snapshot instead of two (the second was only for the tool names), and a full
            # copy only of the page that is shown (and of everything when a text search reads the params)
            jobs = _jobs_snapshot(deep=bool(text))
            tools = sorted({j["tool"] for j in jobs})
            if status:
                wanted = set(status.split(","))
                jobs = [j for j in jobs if j["status"] in wanted]
            if tool:
                jobs = [j for j in jobs if j["tool"] == tool]
            if lib:
                jobs = [j for j in jobs if j.get("library") == lib]
            if project:
                jobs = [j for j in jobs if j.get("project") == project]
            if text:
                jobs = [j for j in jobs if text in json.dumps({k: j.get(k) for k in ("id", "name", "model", "tool", "params", "error")}).lower()]
            if not steps:                                  # steps of a pipeline job are shown on its own page
                jobs = [j for j in jobs if not j.get("parent")]
            jobs.sort(key=lambda j: j["created"], reverse=True)
            page = jobs[offset:offset + limit]
            return {"total": len(jobs), "offset": offset,
                    "jobs": [_summary(j) for j in (page if text else _deep(page))], "tools": tools}
        return await _thread(listing)

    @api("/api/jobs/{jid}")
    async def job_detail(request: Request):
        j = _job_or_404(request.path_params["jid"])
        files = []
        for u in _all_file_urls(j.get("files") or {}) + [u for u in _all_file_urls(j.get("lines") or []) if u]:
            p = S._url_to_path(u)
            exists = bool(p and p.is_file())
            files.append({"url": u, "name": Path(u).name, "kind": _kind_of(Path(u)), "exists": exists,
                          "size": p.stat().st_size if exists else None})
        files = list({f["url"]: f for f in files}.values())
        clean = copy.deepcopy(j)
        for k in ("files",):
            clean[k] = {kk: _rel(v) for kk, v in (clean.get(k) or {}).items()}
        kids = [S._get(c) for c in j.get("children") or []]
        par = S._get(j["parent"]) if j.get("parent") else None
        return {"job": clean, "summary": _summary(j), "files": files,
                "retries": [x["id"] for x in _jobs_snapshot(deep=False) if x.get("retry_of") == j["id"]],
                "steps": [_summary(k) for k in kids if k],
                "parent": {"id": par["id"], "name": par["name"], "tool": par["tool"], "status": par["status"]} if par else None}

    @api("/api/jobs/{jid}/cancel", methods=("POST",))
    async def job_cancel(request: Request):
        j = _job_or_404(request.path_params["jid"])
        msg = await _thread(S.media_cancel_job, j["id"])
        return {"ok": True, "message": msg}

    def _paths_in(obj: Any) -> list[str]:
        roots = (str(S.STATE_DIR), str(out_root))
        if isinstance(obj, dict):
            return [x for v in obj.values() for x in _paths_in(v)]
        if isinstance(obj, list):
            return [x for v in obj for x in _paths_in(v)]
        if isinstance(obj, str) and obj.startswith(roots):
            return [obj]
        return []

    def _retry(jid: str, new_seed: bool) -> str:
        j = _job_or_404(jid)
        if j["status"] in ("queued", "running"):
            raise ApiError("the job is still queued or running")
        if j["workflow"] == "transcribe":
            raise ApiError("voice transcripts can't be retried; register the voice again instead")
        params = copy.deepcopy(j["params"])
        missing = [str(v) for v in _paths_in(params.get("inputs")) if not Path(v).exists()]
        if missing:
            raise ApiError("an input of this job is gone (deleted upload, voice or result): " + ", ".join(Path(m).name for m in missing[:3]))
        if new_seed and "seed" in params:
            params["seed"] = random.randint(0, 2**31 - 1)
        fin = getattr(S, "finisher", None)
        keep_project = j.get("project") if fin and fin.project(j.get("project")) else None
        token = S.PROJECT_CTX.set(keep_project)
        try:
            nid = S._enqueue(tool=j["tool"], workflow=j["workflow"], kind=j["kind"], library=j["library"],
                             name=j["name"], params=params, model_label=j["model"])
        except ValueError as exc:
            raise ApiError(str(exc))
        finally:
            S.PROJECT_CTX.reset(token)
        S._update(nid, retry_of=j["id"])
        if (not new_seed and j["status"] in ("failed", "cancelled") and isinstance(j.get("prod"), dict)
                and j["workflow"] in CARRY_WORKFLOWS):
            _carry_steps(j, nid)
        return nid

    # runners whose steps depend only on the job's params and seed (clone_video and duet: 5.46.4)
    CARRY_WORKFLOWS = ("it_long", "foley", "clone_video", "duet")

    def _carry_steps(old: dict, nid: str) -> None:
        """A retry with the same seed continues where the failed run stopped (5.45.2): the finished steps (windows,
        passes, shots) move to the new job, whose runner skips them. Only steps whose files still exist move."""
        keep, moved = {}, []
        for key, cid in old["prod"].items():
            c = S._get(cid) if isinstance(cid, str) else None
            if not c or c.get("status") != "done" or c.get("parent") not in (None, old["id"]):
                continue
            files = list(c.get("frames") or []) + ([c["audio_file"]] if c.get("audio_file") else [])
            for url in (c.get("files") or {}).values():      # whole child jobs (shots, stems, upscales): 5.46.4
                fp = S._url_to_path(url) if isinstance(url, str) else None
                files.append(str(fp) if fp else "/nonexistent")
            if any(not Path(f).is_file() for f in files):
                continue
            keep[key] = cid
            moved.append(cid)
        if not keep:
            return
        with S._lock:
            o = S._jobs.get(old["id"])
            if o:
                o["prod"] = {k: v for k, v in (o.get("prod") or {}).items() if k not in keep}
                o["children"] = [c for c in o.get("children") or [] if c not in moved]
            for cid in moved:
                if cid in S._jobs:
                    S._jobs[cid]["parent"] = nid
        S._update(old["id"])
        for cid in moved:
            S._update(cid)
        n = S._get(nid) or {}
        S._update(nid, prod={**(n.get("prod") or {}), **keep}, children=list(n.get("children") or []) + moved,
                  carried_steps=len(moved))

    @api("/api/jobs/{jid}/retry", methods=("POST",))
    async def job_retry(request: Request):
        body = await _json(request)
        nid = _retry(request.path_params["jid"], bool(body.get("new_seed")))
        return {"ok": True, "job_id": nid}

    def _delete_job(jid: str, with_files: bool) -> dict:
        j = _job_or_404(jid)
        if j["status"] in ("queued", "running") or j["id"] in (S.CURRENT_JOB.get("id"), S.CURRENT_JOB.get("light"), S.CURRENT_JOB.get("long")):
            raise ApiError("the job is still queued or running (a cancelled job stops at its next step); try again shortly")
        removed = 0
        import libtrash                                       # 5.57: deletes go to the library trash (7 days)
        tg = libtrash.Group("job", f"{j.get('name') or j['id']} ({j.get('tool')}, job {j['id']})", j.get("library"))

        def own_files(rec: dict) -> int:
            n = 0
            for u in _all_file_urls(rec.get("files") or {}):    # only its own outputs, never URLs quoted in a prompt
                p = S._url_to_path(u)
                if not p or not _inside_library(p):
                    continue
                sides = [side for side in _sidecars(p)
                         if side.is_file() and _sidecar_owner(side) in (rec["id"], None)]
                if p.is_file() and tg.move(p):
                    n += 1
                for side in sides:
                    if side.is_file() and not _media_left(side):
                        tg.move(side)
                # the folders a pipeline keeps beside its result: <name>_<id>/ (shots) and <name>_<id>_parts/
                for folder in (p.with_suffix(""), p.parent / f"{rec.get('name')}_{rec['id'][:8]}_parts"):
                    if folder.is_dir() and rec["id"][:8] in folder.name and _inside_library(folder):
                        n += sum(1 for _ in folder.rglob("*") if _.is_file())
                        tg.move(folder)
            return n

        # 5.57.2: a pipeline's steps (and their own steps) are its work too: their files go with it. Before, only the
        # records went, and a deleted presenter left its LongCat take in the library.
        steps, todo = [], list(j.get("children") or [])
        while todo:
            cid = todo.pop()
            child = S._get(cid)
            if child is None or cid in steps:
                continue
            steps.append(cid)
            todo += list(child.get("children") or [])
        if with_files:
            removed += own_files(j)
            for cid in steps:
                child = S._get(cid)
                if child and child.get("status") not in ("queued", "running"):
                    removed += own_files(child)
        if with_files and j.get("library") and re.fullmatch(r"[\w.-]+", j.get("name") or ""):
            # a failed or cancelled pipeline has no result file, but may have left its shots / parts folders
            for folder in (S.OUTPUT_ROOT / j["library"]).glob(f"*/{j['name']}_{j['id'][:8]}*"):
                if folder.is_dir() and _inside_library(folder):
                    removed += sum(1 for _ in folder.rglob("*") if _.is_file())
                    tg.move(folder)
        if j.get("workflow") == "singer" and S.SINGER_URL:     # its working folder in the singer container
            try:
                httpx.delete(f"{S.SINGER_URL}/job/{j['id']}", timeout=20)
            except Exception:  # noqa: BLE001
                pass
        with S._lock:
            for cid in steps:                                 # its pipeline steps are records of their own
                child = S._jobs.pop(cid, None)
                if child is not None:
                    tg.keep_job(child)
                    S._job_file(cid).unlink(missing_ok=True)
            S._jobs.pop(j["id"], None)
        tg.keep_job(j)
        S._job_file(j["id"]).unlink(missing_ok=True)
        g = tg.commit()
        return {"ok": True, "files_removed": removed, "trash": g["id"] if g else None}

    @api("/api/jobs/{jid}", methods=("DELETE",))
    async def job_delete(request: Request):
        with_files = request.query_params.get("files", "1") != "0"
        return await _thread(_delete_job, request.path_params["jid"], with_files)

    @api("/api/jobs/bulk", methods=("POST",))
    async def jobs_bulk(request: Request):
        body = await _json(request)
        ids, action = body.get("ids") or [], body.get("action")
        if not isinstance(ids, list) or not ids or len(ids) > 500:
            raise ApiError("ids must be a list of 1-500 job ids")
        results = {}
        for jid in ids:
            try:
                if action == "cancel":
                    msg = await _thread(S.media_cancel_job, str(jid))
                    results[jid] = msg if msg.endswith("cancelled.") else f"error: {msg}"
                elif action == "delete":
                    results[jid] = (await _thread(_delete_job, str(jid), bool(body.get("files", True))))["ok"]
                elif action == "retry":
                    results[jid] = _retry(str(jid), bool(body.get("new_seed")))
                else:
                    raise ApiError("action must be cancel, delete or retry")
            except ApiError as exc:
                if str(exc).startswith("action must"):
                    raise
                results[jid] = f"error: {exc}"
        return {"ok": True, "results": results}

    @api("/api/queue/pause", methods=("POST",))
    async def queue_pause(request: Request):
        body = await _json(request)
        if body.get("paused"):
            S.QUEUE_PAUSED.set()
        else:
            S.QUEUE_PAUSED.clear()
        S.log.info("queue %s from the web console", "paused" if S.QUEUE_PAUSED.is_set() else "resumed")
        return {"ok": True, "paused": S.QUEUE_PAUSED.is_set()}

    # ------------------------------------------------------------ tools (create)
    _tools_cache: dict = {}

    @api("/api/tools")
    async def tools_list(request: Request):
        if not _tools_cache:
            tools = await mcp.list_tools()
            full = getattr(sys.modules.get("mcp_compat"), "FULL_DOCS", {}), getattr(sys.modules.get("mcp_compat"), "FULL_SCHEMAS", {})
            # the console's forms read the original help text and Optional (anyOf) schema
            own = getattr(sys.modules.get("private"), "CONSOLE_DOC", {})     # the private tools' listing for chat is shorter
            _tools_cache["tools"] = [{"name": t.name, "description": own.get(t.name) or t.description or "",
                                      "schema": full[1].get(t.name, t.inputSchema)} for t in tools]
        tools = _tools_cache["tools"]
        if not _unlocked(request):
            # 5.63.0: the private tools' forms list the saved presets by name; not for a browser without the PIN
            ptools = getattr(sys.modules.get("private"), "PRIVATE_TOOLS", ())
            tools = [_no_presets(t) if t["name"] in ptools else t for t in tools]
        return {"tools": tools, "libraries": _libs_for_view(), "public_base_url": S.PUBLIC_BASE_URL}

    def _no_presets(tool: dict) -> dict:
        t = json.loads(json.dumps(tool))
        for prop in ((t.get("schema") or {}).get("properties") or {}).values():
            if isinstance(prop, dict) and "x-presets" in prop:
                prop["x-presets"] = []
        return t

    def _libs_for_view() -> list[dict]:
        """All libraries; a locked private one shows only its name."""
        locked = _vw()["locked"]
        return [({"name": l["name"], "type": "private", "locked": True, "protected": False} if l["name"] in locked else l)
                for l in S.libraries()]

    def _content_text(res: Any) -> str:
        if isinstance(res, tuple):
            res = res[0]
        if isinstance(res, dict):
            return json.dumps(res)
        parts = []
        for c in res or []:
            parts.append(getattr(c, "text", "") or "")
        return "\n".join(parts)

    @api("/api/tools/{name}", methods=("POST",))
    async def tool_call(request: Request):
        name = request.path_params["name"]
        body = await _json(request)
        args = body.get("args", {})
        if not isinstance(args, dict):
            raise ApiError("args must be an object")
        known = {t.name for t in await mcp.list_tools()}
        if name not in known:
            raise ApiError(f"unknown tool {name}", 404)
        try:
            res = await mcp.call_tool(name, args)
        except Exception as exc:  # noqa: BLE001  (ToolError: validation or the tool's own ValueError)
            raise ApiError(_clean_error(str(exc)))
        text = _content_text(res)
        if text.startswith("Error executing tool"):
            raise ApiError(_clean_error(text))
        S.log.info("web console ran %s", name)
        return {"ok": True, "text": text, "job_ids": list(dict.fromkeys(re.findall(r"job_id: ([0-9a-f]{12})", text)))}

    @api("/api/refs")
    async def refs(request: Request):
        """Things a media field can point at: recent finished jobs and uploads, filtered by kind."""
        kind = request.query_params.get("kind", "")
        jobs = sorted((j for j in _jobs_snapshot(deep=False) if j["status"] == "done"), key=lambda j: j.get("finished") or "", reverse=True)
        items = []
        for j in jobs:
            urls = _all_file_urls(dict(j.get("files") or {}))
            kinds = {_kind_of(Path(u)) for u in urls}
            if kind and kind not in kinds:
                continue
            th = _thumb(j)
            items.append({"ref": j["id"], "label": j["name"], "tool": j["tool"], "library": j.get("library"),
                          "kinds": sorted(kinds - {"other"}), "thumb": th, "when": j.get("finished")})
            if len(items) >= 60:
                break
        ups = await _thread(_uploads_list)
        if kind:
            ups = [u for u in ups if u["kind"] == kind]
        return {"jobs": items, "uploads": ups[:60]}

    # ------------------------------------------------------------ thumbnails
    thumb_dir = S.STATE_DIR / "thumbs"

    def _thumb_source(u: str) -> Optional[Path]:
        if u.startswith("upload:"):
            name = Path(u[7:]).name
            return S.UPLOAD_DIR / name if SAFE_NAME.match(name) else None
        p = S._url_to_path(u)
        if p and S._path_library(p) in _vw()["locked"]:
            return None
        return p

    def _make_thumb(src: Path) -> Optional[Path]:
        st = src.stat()
        key = hashlib.sha1(f"{src}:{st.st_mtime_ns}:{st.st_size}".encode()).hexdigest()[:24]
        return _thumb_in(_thumb_home(src), src, key)

    def _thumb_home(src: Path) -> Path:
        """Previews of a private library's files are kept apart, so they go when the library does."""
        lib = S._path_library(src)
        if not (lib and S.is_private(lib)):
            try:
                lib = src.resolve().relative_to((S.STATE_DIR / "private").resolve()).parts[0]
            except (ValueError, IndexError, OSError):
                lib = None
        return thumb_dir / f"private_{lib}" if lib else thumb_dir

    def _thumb_in(thumb_dir: Path, src: Path, key: str) -> Optional[Path]:
        thumb_dir.mkdir(parents=True, exist_ok=True)
        for ext in (".webp", ".jpg"):
            if (thumb_dir / (key + ext)).is_file():
                return thumb_dir / (key + ext)
        video = _kind_of(src) == "video"
        vf = "scale='min(420,iw)':-2"
        for ext, codec in ((".webp", ["-c:v", "libwebp", "-quality", "72"]), (".jpg", ["-q:v", "4"])):
            out = thumb_dir / (key + ext)
            tmp = thumb_dir / (key + ".tmp" + ext)
            for seek in ((["-ss", "0.6"] if video else []), []):
                res = S._ffmpeg("-y", "-loglevel", "error", *seek, "-i", str(src), "-frames:v", "1", "-vf", vf, *codec, str(tmp), timeout=60)
                if res.returncode == 0 and tmp.is_file() and tmp.stat().st_size > 0:
                    tmp.replace(out)
                    return out
                if not video:
                    break
            tmp.unlink(missing_ok=True)
        return None

    # 5.51: GLB cards show a rendered still. Rendering takes seconds (a headless browser), so it runs in one background
    # thread, one model at a time; until it is ready the request answers 404 and the card keeps its cube icon.
    model_thumbs: dict = {"busy": set(), "lock": threading.Lock(), "failed": set()}

    def _model_thumb(src: Path) -> Optional[Path]:
        st = src.stat()
        key = hashlib.sha1(f"{src}:{st.st_mtime_ns}:{st.st_size}:3d".encode()).hexdigest()[:24]
        home = _thumb_home(src)
        out = home / (key + ".png")
        if out.is_file():
            return out
        mt = getattr(S, "mesh_tools", None)
        if not mt or key in model_thumbs["failed"]:
            return None
        with model_thumbs["lock"]:
            if key in model_thumbs["busy"] or len(model_thumbs["busy"]) >= 40:
                return None
            model_thumbs["busy"].add(key)

        work = S.STATE_DIR / "work" / f"thumb3d_{key}"
        tmp = home / (key + ".tmp.png")

        def run():
            try:
                home.mkdir(parents=True, exist_ok=True)
                with _render_one:
                    res = mt.thumbnail(src, work, tmp, size=420, bg="#121417")
                if res and tmp.is_file():
                    tmp.replace(out)
                else:
                    model_thumbs["failed"].add(key)
            except Exception as exc:  # noqa: BLE001     a preview must never break the console
                model_thumbs["failed"].add(key)
                S.log.warning("3D card preview of %s failed: %s", src.name, exc)
            finally:
                shutil.rmtree(work, ignore_errors=True)
                tmp.unlink(missing_ok=True)
                with model_thumbs["lock"]:
                    model_thumbs["busy"].discard(key)

        threading.Thread(target=run, daemon=True, name="thumb3d").start()
        return None

    _render_one = threading.Lock()
    _view_one = threading.Lock()

    def _view_glb(src: Path) -> Optional[Path]:
        st = src.stat()
        out = _thumb_home(src) / (hashlib.sha1(f"{src}:{st.st_mtime_ns}:{st.st_size}:view".encode()).hexdigest()[:24] + ".glb")
        with _view_one:                                    # one conversion at a time; the second to ask finds it made
            if not out.is_file():
                out.parent.mkdir(parents=True, exist_ok=True)
                tmp = out.with_suffix(".tmp.glb")
                try:
                    import print3d
                    print3d.view_glb(src, tmp)
                    tmp.replace(out)
                finally:
                    tmp.unlink(missing_ok=True)
        return out

    @api("/api/view3d")
    async def view3d(request: Request):
        """5.70.2: a .3mf, .stl or .obj as a GLB for the console's 3D viewer, made once and kept with the previews."""
        src = _thumb_source(request.query_params.get("u", ""))
        if not src or not src.is_file() or src.suffix.lower() not in (".3mf", ".stl", ".obj"):
            raise ApiError("not found", 404)
        if src.stat().st_size > 200_000_000:
            raise ApiError("this file is too large to show here; open it in the slicer")
        try:
            out = await _thread(_view_glb, src)
        except Exception as exc:  # noqa: BLE001
            S.log.info("3D view of %s failed: %s", src.name, exc)
            raise ApiError(f"this file could not be shown: {str(exc)[:160]}")
        priv = S.is_private(S._path_library(src)) if src.is_relative_to(S.OUTPUT_ROOT) else False
        return FileResponse(out, media_type="model/gltf-binary", headers={"Cache-Control": "private, no-store" if priv else "private, max-age=86400"})

    @api("/api/thumb")
    async def thumb(request: Request):
        """Small preview of an image or the first frame of a video, made once with ffmpeg and cached in /state/thumbs.
        A GLB gets a rendered still (made in the background the first time it is asked for)."""
        src = _thumb_source(request.query_params.get("u", ""))
        if src and src.is_file() and src.suffix.lower() == ".glb":
            out = await _thread(_model_thumb, src)
            if not out:
                raise ApiError("preview not ready", 404)
            priv = S.is_private(S._path_library(src)) if src.is_relative_to(S.OUTPUT_ROOT) else False
            return FileResponse(out, headers={"Cache-Control": "private, no-store" if priv else "private, max-age=604800"})
        if not src or not src.is_file() or _kind_of(src) not in ("image", "video"):
            raise ApiError("not found", 404)
        out = await _thread(_make_thumb, src)
        priv = S.is_private(S._path_library(src)) if src.is_relative_to(S.OUTPUT_ROOT) else False
        cache = {"Cache-Control": "private, no-store" if priv else "private, max-age=604800"}
        if not out:
            if _kind_of(src) == "image":
                return FileResponse(src, headers=S.safe_file_headers(src, cache))
            raise ApiError("no preview", 404)
        return FileResponse(out, headers=cache)

    # ------------------------------------------------------------ files
    def _sidecar_job(path: Path) -> Optional[str]:
        for cand in (*_sidecars(path), path.parent.with_suffix(".json")):
            try:
                if cand.is_file():
                    return json.loads(cand.read_text()).get("job_id")
            except (OSError, json.JSONDecodeError):
                pass
        return None

    def _project_paths(name: str) -> set:
        urls = set()
        for j in _jobs_snapshot():
            if j.get("project") == name and not j.get("parent"):
                urls.update(_all_file_urls(j.get("files") or {}))
        return {u.split("/files/", 1)[-1] for u in urls}

    def _files_list(lib: str, typ: str, text: str, limit: int, parts: bool = False, project: str = "") -> dict:
        only = _project_paths(project) if project else None
        roots = []
        for l in ([lib] if lib else libraries):
            base = out_root / l
            if not base.is_dir():
                continue
            for d in sorted(base.iterdir()):
                if d.is_dir() and (not typ or d.name == typ):
                    roots.append((l, d))
        items = []
        for l, d in roots:
            for p in d.rglob("*"):
                if not p.is_file() or p.name.endswith(HIDDEN_SUFFIXES) or p.name.startswith("."):
                    continue
                rel = p.relative_to(out_root).as_posix()
                if only is not None and rel not in only:
                    continue
                if text and text not in rel.lower():
                    continue
                if not parts and p.parent != d:          # shots, keyframes and _parts folders: the pieces of a result
                    continue
                st = p.stat()
                items.append({"path": rel, "url": "/files/" + rel, "name": p.name, "library": l, "type": d.name,
                              "folder": p.parent.name if p.parent != d else None, "size": st.st_size,
                              "mtime": st.st_mtime, "kind": _kind_of(p)})
        items.sort(key=lambda x: x["mtime"], reverse=True)
        total = len(items)
        items = items[:limit]
        for it in items:
            it["job_id"] = _sidecar_job(out_root / it["path"])
        types = sorted({d.name for l in libraries if (out_root / l).is_dir() for d in (out_root / l).iterdir() if d.is_dir()})
        return {"total": total, "files": items, "types": types, "total_bytes": sum(i["size"] for i in items)}

    @api("/api/files")
    async def files_list(request: Request):
        q = request.query_params
        lib = q.get("library", "")
        if lib and lib not in libraries:
            raise ApiError("unknown library")
        try:
            limit = max(1, min(int(q.get("limit", 300)), 3000))
        except ValueError:
            raise ApiError("limit must be a number")
        return await _thread(_files_list, lib, q.get("type", ""), q.get("q", "").strip().lower(), limit,
                             q.get("parts", "") in ("1", "true"), q.get("project", ""))

    def _delete_files(paths: list) -> dict:
        import libtrash                                       # 5.57: into the library trash (7 days)
        removed, errors = 0, []
        tg = libtrash.Group("files", f"{len(paths)} file(s)" if len(paths) != 1 else str(paths[0]))
        for rel in paths:
            p = out_root / str(rel)
            if ".." in Path(str(rel)).parts or not _inside_library(p):
                errors.append(f"{rel}: outside the libraries")
                continue
            if p.is_dir():
                if len(Path(str(rel)).parts) < 3:     # a library's type folder (personal/image) is never deleted whole
                    errors.append(f"{rel}: a whole type folder can't be deleted here")
                    continue
                removed += sum(1 for _ in p.rglob("*") if _.is_file())
                tg.move(p)
            elif p.is_file():
                sides = [side for side in _sidecars(p) if side.is_file()]
                tg.move(p)
                removed += 1
                for side in sides:
                    if side.is_file() and not _media_left(side):
                        tg.move(side)
            else:
                errors.append(f"{rel}: not found")
        g = tg.commit()
        return {"ok": not errors, "removed": removed, "errors": errors, "trash": g["id"] if g else None}

    # 5.63.0: the trash follows the PIN like the job list does. A browser that has not entered it sees no group of a
    # private library (the label is the deleted job's name, the files are its paths) and cannot restore or empty one.
    @api("/api/library/trash")
    async def library_trash(request: Request):
        import libtrash
        return await _thread(libtrash.list_groups, set(_vw()["locked"]))

    @api("/api/library/trash/restore", methods=("POST",))
    async def library_trash_restore(request: Request):
        import libtrash
        body = await _json(request)
        ids = body.get("ids") or []
        if not isinstance(ids, list) or not ids:
            raise ApiError("ids must be a list of trash groups")
        locked = set(_vw()["locked"])
        return await _thread(lambda: libtrash.restore([str(x) for x in ids][:500], locked))

    @api("/api/library/trash/empty", methods=("POST",))
    async def library_trash_empty(request: Request):
        import libtrash
        body = await _json(request)
        ids = body.get("ids")
        if ids is not None and not isinstance(ids, list):
            raise ApiError("ids must be a list, or left out to empty the whole trash")
        locked = set(_vw()["locked"])
        return await _thread(lambda: libtrash.empty([str(x) for x in ids] if ids is not None else None, locked))

    # ---------------------------------------------------------------- 5.60: golden-set bench and compare page
    @api("/api/bench/cases")
    async def bench_cases(request: Request):
        import bench
        return {"cases": [{"id": c["id"], "tool": c["tool"], "slow": bool(c.get("slow"))} for c in bench.GOLDEN]}

    @api("/api/bench/run", methods=("POST",))
    async def bench_run(request: Request):
        import bench
        body = await _json(request)
        ids = body.get("cases")
        if ids is not None and not isinstance(ids, list):
            raise ApiError("cases must be a list of case ids")
        chosen = bench.cases(bool(body.get("include_slow")), [str(x) for x in ids] if ids else None)
        if not chosen:
            raise ApiError("no cases chosen")
        rec = await _thread(lambda: bench.new_run(chosen))
        calls = bench.plan_calls(chosen, rec["id"])
        await _thread(lambda: bench.queue_run(rec["id"], calls))
        queued = await _thread(bench.feed_once)          # 5.61.1: the rest follow as the queue has room
        S.log.info("bench run %s: %d of %d jobs queued, the rest wait", rec["id"], queued, len(calls))
        return {"ok": True, "run": rec["id"], "queued": queued, "planned": rec["planned"]}

    @api("/api/bench/runs")
    async def bench_runs(request: Request):
        import bench
        return {"runs": await _thread(bench.runs)}

    @api("/api/compare/next")
    async def compare_next(request: Request):
        import bench
        pair = await _thread(bench.next_pair)
        if isinstance(pair, dict):            # 5.61.1: same-origin /files/ paths (the LAN http:// address is blocked
            for k in ("left", "right"):       # as mixed content on the https console domain)
                pair[k] = _rel(pair.get(k))
        return {"pair": pair}

    @api("/api/compare/vote", methods=("POST",))
    async def compare_vote(request: Request):
        import bench
        body = await _json(request)
        try:
            rec = await _thread(lambda: bench.vote(str(body.get("pair") or ""), bool(body.get("flip")),
                                                   str(body.get("pick") or "")))
        except ValueError as exc:
            raise ApiError(str(exc))
        return {"ok": True, "picked": rec["picked"], "type": rec["type"]}

    @api("/api/compare/stats")
    async def compare_stats(request: Request):
        import bench
        return await _thread(bench.stats)

    @api("/api/files/delete", methods=("POST",))
    async def files_delete(request: Request):
        body = await _json(request)
        paths = body.get("paths") or []
        if not isinstance(paths, list) or not paths or len(paths) > 1000:
            raise ApiError("paths must be a list of 1-1000 library paths")
        return await _thread(_delete_files, paths)

    # ------------------------------------------------------------ uploads
    def _active_text() -> str:
        """What the waiting and running jobs use. 5.74.0: private ones and pipeline steps too, which _jobs_snapshot hides
        from a browser without the PIN, so a file of theirs could be deleted under them."""
        with S._lock:
            return json.dumps([j.get("params") for j in S._jobs.values() if j["status"] in ("queued", "running")])

    def _uploads_list() -> list[dict]:
        d = S.UPLOAD_DIR
        if not d.is_dir():
            return []
        active = _active_text()
        items = []
        idx = S._upload_index()
        for p in d.iterdir():
            if not p.is_file() or re.match(r"^[0-9a-f]{12}_.*padded", p.name):
                continue
            if p.name.startswith(("brand-", "mcp_ltx25_blank", "mv_")):     # brand kit assets and internal files
                continue
            st = p.stat()
            rec = idx.get(p.name) or {}
            items.append({"name": p.name, "ref": f"upload:{p.name}", "kind": _kind_of(p), "size": st.st_size,
                          "mtime": st.st_mtime, "url": f"/api/uploads/file/{p.name}", "in_use": p.name in active,
                          "label": rec.get("name") or p.name[9:], "text": (rec.get("text") or "")[:300]})
        items.sort(key=lambda x: x["mtime"], reverse=True)
        return items

    @api("/api/uploads")
    async def uploads(request: Request):
        items = await _thread(_uploads_list)
        return {"uploads": items, "total_bytes": sum(i["size"] for i in items), "max_mb": S.MAX_UPLOAD_MB}

    @api("/api/uploads/file/{name}")
    async def upload_file(request: Request):
        name = request.path_params["name"]
        p = S.UPLOAD_DIR / name
        if not SAFE_NAME.match(name) or not p.is_file():
            raise ApiError("not found", 404)
        return FileResponse(p, headers=S.safe_file_headers(p))

    @api("/api/resolve")
    async def resolve_ref(request: Request):
        """A media reference (job_id, upload:, link) -> a URL the console can show (the mask painter's picture)."""
        q = request.query_params
        kind = q.get("kind") or "image"
        if kind not in S.MEDIA_EXT:
            raise ApiError("unknown kind")
        if (q.get("ref") or "").strip().lower().startswith(("http://", "https://", "data:")):
            raise ApiError("only job ids, upload: and library references can be shown here")      # a GET downloads nothing
        try:
            path = Path(await _thread(S._media, q.get("ref") or "", kind, "ref"))
        except ValueError as exc:
            raise ApiError(str(exc))
        if path.parent == S.UPLOAD_DIR:
            return {"url": "/api/uploads/file/" + path.name, "name": path.name}
        try:
            return {"url": "/files/" + path.relative_to(S.OUTPUT_ROOT).as_posix(), "name": path.name}
        except ValueError:
            raise ApiError("that file can't be shown here", 404)

    @api("/api/uploads/delete", methods=("POST",))
    async def uploads_delete(request: Request):
        body = await _json(request)
        names = body.get("names") or []
        if not isinstance(names, list) or not names:
            raise ApiError("names must be a list")
        active = _active_text()
        removed, errors = 0, []
        for n in names:
            p = S.UPLOAD_DIR / str(n)
            if not SAFE_NAME.match(str(n)) or not p.is_file():
                errors.append(f"{n}: not found")
            elif str(n) in active:
                errors.append(f"{n}: used by a queued or running job")
            else:
                p.unlink()
                removed += 1
        return {"ok": not errors, "removed": removed, "errors": errors}

    # ------------------------------------------------------------ ComfyUI input folder
    def _comfy_inputs() -> list[Path]:
        if not COMFY_INPUT_DIR.is_dir():
            return []
        return [p for p in COMFY_INPUT_DIR.iterdir() if p.is_file() and p.name.startswith("mcp_")]

    @api("/api/comfy-input")
    async def comfy_input(request: Request):
        files = await _thread(_comfy_inputs)
        return {"available": COMFY_INPUT_DIR.is_dir(), "dir": str(COMFY_INPUT_DIR), "count": len(files),
                "bytes": sum(p.stat().st_size for p in files),
                "oldest": min((p.stat().st_mtime for p in files), default=None)}

    @api("/api/comfy-input/clean", methods=("POST",))
    async def comfy_input_clean(request: Request):
        body = await _json(request)
        try:
            hours = float(body.get("older_than_hours", 24))
        except (TypeError, ValueError):
            raise ApiError("older_than_hours must be a number")
        if not COMFY_INPUT_DIR.is_dir():
            raise ApiError(f"{COMFY_INPUT_DIR} is not mounted in this container (see the YAML)")
        with S._lock:
            active_ids = [j["id"] for j in S._jobs.values() if j["status"] in ("queued", "running")]

        def clean():
            removed, freed = 0, 0
            cutoff = time.time() - hours * 3600
            for p in _comfy_inputs():
                if any(a in p.name for a in active_ids) or p.stat().st_mtime > cutoff:
                    continue
                freed += p.stat().st_size
                p.unlink()
                removed += 1
            return {"ok": True, "removed": removed, "freed_bytes": freed}
        return await _thread(clean)

    # ------------------------------------------------------------ playthrough review page
    # review_playthrough writes its outputs into one folder (issues.json, the report, the frames and clips); the page
    # reads issues.json, saves the user's edits (the report, tasks and bundle are written again) and re-analyses with
    # changed settings (reuse_job: the transcript and the probe are kept, only the later stages run again)
    PT_SETTINGS = ("glossary", "markers", "notes", "game", "build", "language", "mic_track", "game_track", "audio_offset",
                   "lookback_seconds", "after_seconds", "clip_seconds", "frames_per_issue", "max_burst_frames",
                   "burst_mode", "slowmo", "vision", "read_text", "whisper_model", "name", "project")

    def _pt_job(jid: str) -> dict:
        j = _job_or_404(jid)
        if j.get("tool") != "review_playthrough":
            raise ApiError("not a playthrough review", 404)
        return j

    def _pt_dir(j: dict) -> Path:
        u = (j.get("files") or {}).get("issues_json")
        p = S._url_to_path(u) if isinstance(u, str) else None
        if not p or not Path(p).is_file():
            raise ApiError("this review has no issues.json (it isn't finished, or its files were deleted)", 404)
        return Path(p).parent

    @api("/api/playthrough/{jid}")
    async def playthrough_get(request: Request):
        j = _pt_job(request.path_params["jid"])
        files = {k: _rel(v) for k, v in (j.get("files") or {}).items()}
        out = {"job": _summary(j), "status": j["status"], "files": files, "params": j.get("params") or {},
               "notes": j.get("notes") or [], "warning": j.get("warning"), "llm": bool(S._llm_ready()),
               "vision": str(S.vision_status() if hasattr(S, "vision_status") else "")}
        if j["status"] == "done" and files.get("issues_json"):
            import pt_report
            d = _pt_dir(j)
            out["data"] = await _thread(pt_report.load, d)
            out["base"] = files["issues_json"].rsplit("/", 1)[0] + "/"
        return out

    @api("/api/playthrough/{jid}/save", methods=("POST",))
    async def playthrough_save(request: Request):
        import pt_report
        j = _pt_job(request.path_params["jid"])
        if j["status"] != "done":
            raise ApiError("the review isn't finished")
        body = await _json(request)
        edits = {k: body.get(k) or [] for k in ("issues", "deleted", "merged", "split", "accepted_auto")}
        if len(json.dumps(edits)) > 2_000_000:
            raise ApiError("the edits are too large")
        d = _pt_dir(j)
        names = await _thread(pt_report.save_edits, d, edits)
        doc = await _thread(pt_report.load, d)
        base = (j.get("files") or {}).get("issues_json", "").rsplit("/", 1)[0]
        urls = dict(j.get("files") or {})
        urls.update({k: f"{base}/{v}" for k, v in names.items()})
        meta = dict(doc.get("meta") or {}, reviewed_by_user=True)
        notes = pt_report.summary_notes(meta, doc.get("issues") or [], doc.get("auto") or [], (), urls)
        S._update(j["id"], files=urls, notes=notes, reviewed_by_user=True)
        S.log.info("playthrough %s: edits saved", j["id"])
        return {"ok": True, "files": {k: _rel(v) for k, v in urls.items()}, "data": doc,
                "base": _rel(base) + "/"}

    @api("/api/playthrough/{jid}/reanalyse", methods=("POST",))
    async def playthrough_reanalyse(request: Request):
        j = _pt_job(request.path_params["jid"])
        body = await _json(request)
        given = body.get("args") or {}
        if not isinstance(given, dict):
            raise ApiError("args must be an object")
        p = j.get("params") or {}
        args = {k: v for k, v in p.items() if k in PT_SETTINGS and v not in (None, "")}
        args.update({k: v for k, v in given.items() if k in PT_SETTINGS})
        args = {k: v for k, v in args.items() if v not in (None, "")}
        args["media"] = p.get("media_ref") or (p.get("inputs") or {}).get("media") or j["id"]
        args["library"] = j.get("library")
        args["reuse_job"] = j["id"]
        try:
            res = await mcp.call_tool("review_playthrough", args)
        except Exception as exc:  # noqa: BLE001  (ToolError: validation or the tool's own ValueError)
            raise ApiError(_clean_error(str(exc)))
        text = _content_text(res)
        if text.startswith("Error executing tool"):
            raise ApiError(_clean_error(text))
        S.log.info("web console re-analysed playthrough %s", j["id"])
        return {"ok": True, "text": text, "job_ids": list(dict.fromkeys(re.findall(r"job_id: ([0-9a-f]{12})", text)))}

    # ------------------------------------------------------------ parody studio
    drafts_dir = S.STATE_DIR / "parody_drafts"

    def _analysis_job(jid: str) -> dict:
        j = _job_or_404(jid)
        if j.get("tool") != "analyze_song":
            raise ApiError("not a song analysis", 404)
        return j

    @api("/api/parody/{jid}")
    async def parody_get(request: Request):
        j = _analysis_job(request.path_params["jid"])
        draft = {}
        f = drafts_dir / f"{j['id']}.json"
        if f.is_file():
            try:
                draft = json.loads(f.read_text())
            except json.JSONDecodeError:
                draft = {}
        files = {k: _rel(v) for k, v in (j.get("files") or {}).items()}
        renders = [_summary(x) for x in sorted(_jobs_snapshot(), key=lambda x: x["created"], reverse=True)
                   if x.get("tool") == "generate_parody_song" and (x.get("params") or {}).get("analysis") == j["id"]][:20]
        return {"job": _summary(j), "status": j["status"], "analysis": j.get("analysis"), "files": files,
                "draft": draft, "renders": renders, "llm": bool(S._llm_ready())}

    @api("/api/parody/{jid}/draft", methods=("POST",))
    async def parody_save(request: Request):
        j = _analysis_job(request.path_params["jid"])
        body = await _json(request)
        keep = {k: body.get(k) for k in ("lines", "topic", "style", "voice", "mode", "pitch_shift", "section", "options")}
        raw = json.dumps(keep)
        if len(raw) > 200_000:
            raise ApiError("the draft is too large")
        drafts_dir.mkdir(parents=True, exist_ok=True)
        tmp = drafts_dir / f"{j['id']}.tmp"
        tmp.write_text(raw)
        tmp.replace(drafts_dir / f"{j['id']}.json")
        return {"ok": True, "saved": time.time()}

    def _suggest(lines: list[dict], topic: str, style: str, only: Optional[list[int]]) -> dict:
        todo = [ln for ln in lines if not only or ln["n"] in only]
        sheet = "\n".join(f'{ln["n"]} | {ln["syllables"]} syllables | {ln["text"]}' for ln in todo)
        system = ("You write parody song lyrics that are sung on an existing melody. For every numbered line you get "
                  "its syllable count and the words sung there now. Write a NEW line for each number about the new "
                  "topic, with EXACTLY the same number of syllables (stress on the same beats when you can), keeping "
                  "the rhyme pattern of the line endings. Do not reuse the original lines. Answer with JSON only: "
                  '{"lines": {"<number>": "<new line>", ...}}')
        user = f"New topic: {topic}\n" + (f"Style / tone: {style}\n" if style else "") + f"Lines:\n{sheet}"
        try:
            text = S.llm_chat([{"role": "system", "content": system}, {"role": "user", "content": user}], 6000, 0.8, 180)
        except httpx.HTTPError as exc:
            raise ApiError(f"could not reach the language model at {S.PROMPT_LLM_URL} ({type(exc).__name__}); is it running?", 502)
        except RuntimeError as exc:
            raise ApiError(str(exc), 502)
        m = re.search(r"\{.*\}", text, flags=re.S)
        if not m:
            raise ApiError("the language model did not return the lines as JSON; try again", 502)
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            raise ApiError("the language model returned broken JSON; try again", 502)
        got = data.get("lines", data)
        wanted = {ln["n"] for ln in todo}
        out = {}
        for k, v in got.items():
            if str(k).isdigit() and int(k) in wanted and isinstance(v, str) and v.strip():
                out[int(k)] = v.strip()[:300]
        return {"lines": out, "missing": sorted(wanted - set(out))}

    @api("/api/parody/{jid}/suggest", methods=("POST",))
    async def parody_suggest(request: Request):
        j = _analysis_job(request.path_params["jid"])
        if not S._llm_ready():
            raise ApiError("no language model is set up: see Settings, Language model")
        body = await _json(request)
        topic = str(body.get("topic", "")).strip()
        if not topic:
            raise ApiError("describe the new topic first")
        lines = (j.get("analysis") or {}).get("lines") or []
        only = [int(x) for x in body.get("only") or [] if str(x).isdigit()] or None
        return await _thread(_suggest, lines, topic[:500], str(body.get("style", ""))[:300], only)

    # ------------------------------------------------------------ voices
    def _voices() -> list[dict]:
        out = []
        for lib in libraries:
            for p in sorted((S.VOICE_DIR / lib).glob("*.json")):
                try:
                    r = json.loads(p.read_text())
                except (OSError, json.JSONDecodeError):
                    continue
                r["library"] = lib
                r["audio_url"] = f"/api/voices/{lib}/{r.get('key', p.stem)}/audio"
                r.pop("audio", None)
                out.append(r)
        return out

    # ------------------------------------------------------------ libraries
    def _lib_stats(name: str) -> dict:
        d = out_root / name
        files = size = 0
        if d.is_dir():
            for f in d.rglob("*"):
                if f.is_file() and not f.name.endswith(".json"):
                    files += 1
                    try:
                        size += f.stat().st_size
                    except OSError:
                        pass
        with S._lock:
            jobs = [dict(status=j["status"]) for j in S._jobs.values() if j.get("library") == name]
        return {"files": files, "bytes": size, "jobs": len(jobs),
                "active": sum(1 for j in jobs if j["status"] in ("queued", "running")),
                "voices": len(list((S.VOICE_DIR / name).glob("*.json"))) if (S.VOICE_DIR / name).is_dir() else 0}

    @api("/api/libraries")
    async def libraries_list(request: Request):
        libs = _libs_for_view()
        stats = await _thread(lambda: {l["name"]: _lib_stats(l["name"]) for l in libs if not l.get("locked")})
        return {"libraries": [dict(l, **stats.get(l["name"], {})) for l in libs],
                "commercial_limits": bool(getattr(S, "COMMERCIAL_LIMITS", True))}

    @api("/api/libraries", methods=("POST",))
    async def libraries_create(request: Request):
        body = await _json(request)
        try:
            rec = await _thread(S.create_library, str(body.get("name") or ""), str(body.get("type") or ""),
                                str(body.get("description") or ""))
        except ValueError as exc:
            raise ApiError(str(exc))
        _tools_cache.clear()
        return {"ok": True, "library": rec}

    @api("/api/libraries/{name}", methods=("PATCH",))
    async def libraries_update(request: Request):
        body = await _json(request)
        if request.path_params["name"] in _vw()["locked"]:
            raise ApiError("enter the PIN for private libraries first", 403)
        try:
            rec = await _thread(S.update_library, request.path_params["name"], body.get("description"), body.get("type"))
        except ValueError as exc:
            raise ApiError(str(exc))
        _tools_cache.clear()
        return {"ok": True, "library": rec}

    @api("/api/libraries/{name}", methods=("DELETE",))
    async def libraries_delete(request: Request):
        name = request.path_params["name"]
        body = await _json(request)
        if body.get("confirm") != name:
            raise ApiError("type the library's name to confirm")
        if name in _vw()["locked"]:
            raise ApiError("enter the PIN for private libraries first", 403)
        try:
            removed = await _thread(S.delete_library, name, bool(body.get("delete_files")))
        except ValueError as exc:
            raise ApiError(str(exc))
        _tools_cache.clear()
        return {"ok": True, "removed": removed}

    # ------------------------------------------------------------ private libraries (private.py)
    def _private_lib(name: str) -> str:
        if not name or name not in S.private_names(removed=False) or name in _vw()["locked"]:
            raise ApiError("not a private library you can open", 404)
        return name

    @api("/api/private")
    async def private_status(request: Request):
        try:
            pin = _priv().pin_set()
        except ImportError:
            raise ApiError("private libraries are not available on this server", 404)
        return {"pin": pin, "unlocked": _unlocked(request), "libraries": sorted(S.private_names(removed=False)),
                "consent": _priv().CONSENT_TEXT, "chat": _priv().chat_on()}

    def _need_open(request: Request) -> None:
        if not _unlocked(request):
            raise ApiError("enter the PIN for private libraries first", 403)

    @api("/api/private/chat", methods=("POST",))
    async def private_chat_set(request: Request):
        """Switch chat (MCP) access to private libraries on or off."""
        _need_open(request)
        body = await _json(request)
        res = await _thread(_priv().set_chat, body.get("on") is True)
        _tools_cache.clear()
        return {"ok": True, **res}

    @api("/api/private/presets")
    async def private_presets(request: Request):
        _need_open(request)
        return {"presets": await _thread(_priv().presets), "styles": _priv().PROMPT_STYLES,
                "defaults": {k: {"steps": v[0], "cfg": v[1], "sampler": v[2], "scheduler": v[3]} for k, v in _priv().ENGINE_DEFAULTS.items()}}

    @api("/api/private/presets/suggest")
    async def private_presets_suggest(request: Request):
        _need_open(request)
        return {"suggestions": await _thread(_priv().suggest_presets)}

    @api("/api/private/presets", methods=("POST",))
    async def private_preset_save(request: Request):
        _need_open(request)
        body = await _json(request)
        try:
            rec = await _thread(_priv().save_preset, body)
        except ValueError as exc:
            raise ApiError(str(exc))
        _tools_cache.clear()
        return {"ok": True, "preset": rec}

    @api("/api/private/presets/{name}", methods=("DELETE",))
    async def private_preset_delete(request: Request):
        _need_open(request)
        try:
            res = await _thread(_priv().delete_preset, request.path_params["name"])
        except ValueError as exc:
            raise ApiError(str(exc), 404)
        _tools_cache.clear()
        return res

    @api("/api/private/unlock", methods=("POST",))
    async def private_unlock(request: Request):
        ip = _pin_guard(request)
        body = await _json(request)
        if not await _thread(_priv().check_pin, str(body.get("pin", ""))):
            _pin_failed(ip)
            await asyncio.sleep(1)
            raise ApiError("wrong PIN", 401)
        _login_fail.pop(ip, None)
        resp = JSONResponse({"ok": True})
        resp.set_cookie(COOKIE_P, _ptoken(), max_age=12 * 3600, httponly=True, samesite="strict")
        return resp

    @api("/api/private/lock", methods=("POST",))
    async def private_lock(request: Request):
        resp = JSONResponse({"ok": True})
        resp.delete_cookie(COOKIE_P)
        return resp

    @api("/api/private/pin", methods=("POST",))
    async def private_pin(request: Request):
        """Set, change or remove the PIN (body: new, current). Changing it locks every browser again."""
        body = await _json(request)
        key = _pin_guard(request)
        try:
            res = await _thread(_priv().change_pin, body.get("new"), body.get("current"))
        except ValueError as exc:
            _pin_failed(key)
            await asyncio.sleep(1)
            raise ApiError(str(exc))
        resp = JSONResponse({"ok": True, **res})
        if res["pin"]:
            resp.set_cookie(COOKIE_P, _ptoken(), max_age=12 * 3600, httponly=True, samesite="strict")
        else:
            resp.delete_cookie(COOKIE_P)
        return resp

    @api("/api/private/options")
    async def private_options(request: Request):
        _need_open(request)
        lib = request.query_params.get("library", "")
        return await _thread(_priv().options, _private_lib(lib) if lib else None)

    @api("/api/private/refs", methods=("POST",))
    async def private_ref_add(request: Request):
        """Save a reference picture: {library, name, confirmed: true, data (base64 or data: URL), filename}, or
        source = a job id / upload: reference instead of data."""
        import base64
        body = await _json(request)
        lib = _private_lib(str(body.get("library") or ""))
        ctype, fname = str(body.get("type") or ""), str(body.get("filename") or "")
        if body.get("source"):
            try:
                src = Path(await _thread(S._media, str(body["source"]), "image", "source"))
            except ValueError as exc:
                raise ApiError(str(exc))
            data, fname = src.read_bytes(), fname or src.name
        else:
            raw = str(body.get("data") or "")
            if raw.startswith("data:"):
                head, _, raw = raw.partition(",")
                ctype = ctype or head[5:].split(";")[0]
            try:
                data = base64.b64decode(raw, validate=False)
            except Exception:  # noqa: BLE001
                raise ApiError("the picture data is not valid base64")
        try:
            rec = await _thread(_priv().save_ref, lib, str(body.get("name") or ""), data, fname, ctype,
                                body.get("confirmed") is True)
        except ValueError as exc:
            raise ApiError(str(exc))
        S.log.info("private library %s: a reference was saved", lib)
        return {"ok": True, "reference": rec}

    @api("/api/private/refs/{lib}/{key}", methods=("DELETE",))
    async def private_ref_delete(request: Request):
        lib = _private_lib(request.path_params["lib"])
        try:
            return await _thread(_priv().delete_ref, lib, request.path_params["key"])
        except ValueError as exc:
            raise ApiError(str(exc), 404)

    @api("/api/private/refs/{lib}/{key}/image")
    async def private_ref_image(request: Request):
        f = _priv().ref_path(_private_lib(request.path_params["lib"]), request.path_params["key"])
        if not f:
            raise ApiError("not found", 404)
        if request.query_params.get("thumb"):
            out = await _thread(_make_thumb, f)
            if out:
                return FileResponse(out, headers={"Cache-Control": "private, no-store"})
        return FileResponse(f, headers={"Cache-Control": "private, no-store"})

    # a private library's files: only for a browser that passes the console's own checks
    S.PRIVATE_FILE_GATE["fn"] = lambda request: (_host_ok(request.headers.get("host", "")) and _authed(request)
                                                 and _unlocked(request))

    # ------------------------------------------------------------ characters
    def _story():
        import story
        return story

    @api("/api/characters")
    async def characters_list(request: Request):
        lib = request.query_params.get("library") or None
        if lib and lib not in libraries:
            raise ApiError("unknown library")
        chars = await _thread(_story().list_characters, lib)
        chars = [c for c in chars if c.get("library") in libraries]
        for c in chars:
            c["has_image"] = bool(c.get("image")) and Path(c["image"]).is_file()
            c["has_body_image"] = bool(c.get("body_image")) and Path(c["body_image"]).is_file()
            c.pop("image", None)
            c.pop("body_image", None)
        return {"characters": chars}

    @api("/api/characters", methods=("POST",))
    async def characters_save(request: Request):
        body = await _json(request)
        try:
            rec = await _thread(_story().save_character, str(body.get("library") or ""), str(body.get("name") or ""),
                                str(body.get("description") or ""), body.get("image") or None,
                                body.get("voice") if body.get("voice") is not None else None,
                                body.get("voice_description"), body.get("body_image") or None,
                                body.get("real_person"), body.get("likeness_consent"))
        except ValueError as exc:
            raise ApiError(str(exc))
        rec.pop("image", None)
        rec.pop("body_image", None)
        return {"ok": True, "character": rec}

    def _char_path(request: Request) -> tuple[str, str]:
        lib, key = request.path_params["lib"], request.path_params["key"]
        if lib not in libraries or not SAFE_NAME.match(key):
            raise ApiError("not found", 404)
        return lib, key

    @api("/api/characters/{lib}/{key}/image")
    async def character_image(request: Request):
        lib, key = _char_path(request)
        rec = _story().load_character(lib, key)
        if not rec or not rec.get("image") or not Path(rec["image"]).is_file():
            raise ApiError("no picture", 404)
        return FileResponse(rec["image"])

    @api("/api/characters/{lib}/{key}", methods=("DELETE",))
    async def character_delete(request: Request):
        lib, key = _char_path(request)
        if not await _thread(_story().delete_character, lib, key):
            raise ApiError("not found", 404)
        return {"ok": True}

    @api("/api/voices")
    async def voices(request: Request):
        return {"voices": await _thread(_voices)}

    def _voice_paths(request: Request) -> tuple[Path, Path]:
        lib, key = request.path_params["lib"], request.path_params["key"]
        if lib not in libraries or not SAFE_NAME.match(key):
            raise ApiError("not found", 404)
        return S.VOICE_DIR / lib / f"{key}.json", S.VOICE_DIR / lib / f"{key}.wav"

    @api("/api/voices/{lib}/{key}/audio")
    async def voice_audio(request: Request):
        _, wav = _voice_paths(request)
        if not wav.is_file():
            raise ApiError("no clip", 404)
        return FileResponse(wav)

    @api("/api/voices/{lib}/{key}", methods=("DELETE",))
    async def voice_delete(request: Request):
        rec, wav = _voice_paths(request)
        if not rec.is_file():
            raise ApiError("not found", 404)
        if str(wav) in _active_text():
            raise ApiError("a queued or running job uses this voice; delete it after that job ends")
        rec.unlink()
        wav.unlink(missing_ok=True)
        return {"ok": True}

    # ------------------------------------------------------------ stats
    def _pct(vals: list[float], q: float) -> Optional[float]:
        if not vals:
            return None
        vals = sorted(vals)
        k = (len(vals) - 1) * q
        lo, hi = int(k), min(int(k) + 1, len(vals) - 1)
        return round(vals[lo] + (vals[hi] - vals[lo]) * (k - lo), 1)

    def _stats(days: int) -> dict:
        cutoff = time.time() - days * 86400
        jobs = [j for j in _jobs_snapshot() if (_epoch(j.get("created")) or 0) >= cutoff]
        records = []
        for j in jobs:
            t = _timing(j)
            records.append({"id": j["id"], "tool": j["tool"], "model": j["model"], "library": j.get("library"),
                            "status": j["status"], "created": j["created"], **t})

        def group(key: str) -> list[dict]:
            groups: dict[str, list[dict]] = {}
            for r in records:
                groups.setdefault(r[key], []).append(r)
            rows = []
            for name, rs in groups.items():
                done = [r for r in rs if r["status"] == "done"]
                runs = [r["run_s"] for r in done if r["run_s"] is not None]
                waits = [r["wait_s"] for r in rs if r["wait_s"] is not None and r["status"] != "queued"]
                finished = [r for r in rs if r["status"] in ("done", "failed")]
                rows.append({
                    "name": name, "jobs": len(rs), "done": len(done),
                    "failed": sum(1 for r in rs if r["status"] == "failed"),
                    "cancelled": sum(1 for r in rs if r["status"] == "cancelled"),
                    "fail_rate": round(sum(1 for r in finished if r["status"] == "failed") / len(finished), 3) if finished else None,
                    "run_median_s": round(statistics.median(runs), 1) if runs else None,
                    "run_p90_s": _pct(runs, 0.9), "run_mean_s": round(statistics.fmean(runs), 1) if runs else None,
                    "wait_median_s": round(statistics.median(waits), 1) if waits else None,
                    "gpu_hours": round(sum(runs) / 3600, 2),
                })
            rows.sort(key=lambda r: r["jobs"], reverse=True)
            return rows

        errors: dict[str, int] = {}
        for j in jobs:
            if j["status"] == "failed" and j.get("error"):
                key = re.sub(r"[0-9a-f]{8,}", "…", j["error"])[:140]
                errors[key] = errors.get(key, 0) + 1
        runs_all = [r["run_s"] for r in records if r["status"] == "done" and r["run_s"] is not None]
        return {
            "days": days, "records": records, "by_tool": group("tool"), "by_model": group("model"),
            "top_errors": sorted(({"error": k, "count": v} for k, v in errors.items()), key=lambda x: -x["count"])[:8],
            "totals": {"jobs": len(records), "done": sum(1 for r in records if r["status"] == "done"),
                       "failed": sum(1 for r in records if r["status"] == "failed"),
                       "gpu_hours": round(sum(runs_all) / 3600, 2)},
        }

    @api("/api/stats")
    async def stats(request: Request):
        try:
            days = max(1, min(int(request.query_params.get("days", 30)), 3650))
        except ValueError:
            raise ApiError("days must be a number")
        return await _thread(_stats, days)

    # ------------------------------------------------------------ health
    async def _probe_get(url: str, timeout: float = 5, headers: Optional[dict] = None) -> tuple[Optional[httpx.Response], Optional[float], Optional[str]]:
        t0 = time.time()
        try:
            async with httpx.AsyncClient(timeout=timeout) as c:
                r = await c.get(url, headers=headers or {})
            return r, round((time.time() - t0) * 1000), None
        except Exception as exc:  # noqa: BLE001
            return None, None, str(exc)[:200]

    def _disk(path: Path) -> Optional[dict]:
        try:
            u = shutil.disk_usage(path)
            return {"path": str(path), "total": u.total, "used": u.used, "free": u.free}
        except OSError:
            return None

    def _dir_size(path: Path) -> int:
        total = 0
        try:
            for p in path.rglob("*"):
                if p.is_file():
                    total += p.stat().st_size
        except OSError:
            pass
        return total

    _size_cache: dict = {"t": 0.0, "data": {}}

    def _library_sizes() -> dict:
        if time.time() - _size_cache["t"] > 300:
            _size_cache.update(t=time.time(), data={
                **{lib: _dir_size(out_root / lib) for lib in libraries},
                "uploads": _dir_size(S.UPLOAD_DIR)})
        return _size_cache["data"]

    def _host_memory() -> dict:
        """RAM of the machine (a container sees the host's /proc/meminfo) and the ZFS cache when it is readable."""
        out: dict = {}
        try:
            mi = {}
            for line in Path("/proc/meminfo").read_text().splitlines():
                k, _, v = line.partition(":")
                mi[k] = int(v.split()[0]) * 1024
            out = {"total": mi.get("MemTotal"), "available": mi.get("MemAvailable"), "shared": mi.get("Shmem"),
                   "locked": mi.get("Mlocked")}
        except (OSError, ValueError, IndexError):
            return {}
        try:
            arc = {}
            for line in Path("/proc/spl/kstat/zfs/arcstats").read_text().splitlines():
                parts = line.split()
                if len(parts) == 3 and parts[0] in ("size", "c_max", "c_min"):
                    arc[parts[0]] = int(parts[2])
            if arc:
                out["zfs_cache"] = arc
        except (OSError, ValueError):
            pass
        return out

    @api("/api/health")
    async def health_full(request: Request):
        base = await _health_summary(force=True)
        comfy: dict = {}
        r, ms, err = await _probe_get(f"{S.COMFY_URL}/system_stats")
        if r is not None and r.status_code == 200:
            d = r.json()
            comfy = {"latency_ms": ms, "system": d.get("system", {}), "devices": d.get("devices", [])}
        else:
            comfy = {"error": err or (f"HTTP {r.status_code}" if r is not None else "unreachable")}
        r, _, _ = await _probe_get(f"{S.COMFY_URL}/queue")
        if r is not None and r.status_code == 200:
            d = r.json()
            comfy["queue_running"] = len(d.get("queue_running", []))
            comfy["queue_pending"] = len(d.get("queue_pending", []))
        levo: dict = {"configured": bool(S.LEVO_URL)}
        if S.LEVO_URL:
            r, ms, err = await _probe_get(f"{S.LEVO_URL}/health")
            levo.update(r.json() if r is not None and r.status_code == 200 else {"error": err or "unreachable"})
            levo["latency_ms"] = ms
        singer: dict = {"configured": bool(S.SINGER_URL)}
        if S.SINGER_URL:
            r, ms, err = await _probe_get(f"{S.SINGER_URL}/health")
            singer.update(r.json() if r is not None and r.status_code == 200 else {"error": err or "unreachable"})
            singer["latency_ms"] = ms
        rig_url = getattr(S.mesh_tools, "RIG_URL", "") if getattr(S, "mesh_tools", None) else ""
        rig: dict = {"configured": bool(rig_url)}
        if rig_url:
            r, ms, err = await _probe_get(f"{rig_url}/health")
            rig.update(r.json() if r is not None and r.status_code == 200 else {"error": err or "unreachable"})
            rig["latency_ms"] = ms
        pup_url = getattr(S.animate3d, "PUPPET_URL", "") if getattr(S, "animate3d", None) else ""
        puppet: dict = {"configured": bool(pup_url)}
        if pup_url:
            r, ms, err = await _probe_get(f"{pup_url}/health")
            puppet.update(r.json() if r is not None and r.status_code == 200 else {"error": err or "unreachable"})
            puppet["latency_ms"] = ms
        sl_url = getattr(S.print3d, "SLICER_URL", "") if getattr(S, "print3d", None) else ""
        slicer: dict = {"configured": bool(sl_url)}
        if sl_url:
            r, ms, err = await _probe_get(f"{sl_url}/health")
            slicer.update(r.json() if r is not None and r.status_code == 200 else {"error": err or "unreachable"})
            slicer["latency_ms"] = ms
        tg, see = S.llm_target(), S.llm_target(pictures=True)["model"]
        llm: dict = {"configured": bool(tg["url"]), "url": tg["url"], "model": tg["model"],
                     "vision_model": see if see != tg["model"] else "", "last": dict(S.LLM_LAST)}
        if tg["url"]:
            r, ms, err = await _probe_get(f"{tg['url']}/models", headers=S.llm_headers(tg["key"]))   # same key the rewrites use
            llm["key_set"] = bool(tg["key"])
            llm["latency_ms"] = ms
            if r is not None and r.status_code == 200:
                try:
                    ids = [m.get("id") for m in r.json().get("data", [])]
                except Exception:  # noqa: BLE001
                    ids = []
                llm["models"] = ids[:20]
                llm["model_listed"] = tg["model"] in ids and see in ids
            else:
                llm["error"] = err or (f"HTTP {r.status_code}" if r is not None else "unreachable")
                if r is not None and r.status_code in (401, 403):
                    llm["error"] += (": the key was refused; change it under Settings, Language model" if tg["key"]
                                     else ": it wants a key; set one under Settings, Language model")
        disks = [d for d in (_disk(out_root), _disk(S.STATE_DIR), _disk(COMFY_INPUT_DIR) if COMFY_INPUT_DIR.is_dir() else None) if d]
        seen, uniq = set(), []
        for d in disks:
            key = (d["total"], d["used"])
            if key not in seen:
                seen.add(key)
                uniq.append(d)
        containers = await _thread(_containers)
        import importlib.metadata as md
        try:
            mcp_version = md.version("mcp")
        except md.PackageNotFoundError:
            mcp_version = "?"
        return {
            "summary": base, "comfyui": comfy, "levo": levo, "singer": singer, "rig": rig, "puppet": puppet, "slicer": slicer, "prompt_llm": llm, "disks": uniq,
            "memory": _host_memory(),
            "library_bytes": await _thread(_library_sizes), "containers": containers,
            "server": {"version": S.SERVER_VERSION, "python": platform.python_version(), "mcp": mcp_version,
                       "uptime_s": round(time.time() - S.STARTED_AT), "paused": S.QUEUE_PAUSED.is_set(),
                       "worker_alive": any(t.name == "job-worker" and t.is_alive() for t in threading.enumerate()),
                       "jobs_stored": len(S._jobs), "max_queue": S.MAX_QUEUE, "job_timeout_s": S.JOB_TIMEOUT,
                       "public_base_url": S.PUBLIC_BASE_URL, "comfy_url": S.COMFY_URL, "levo_url": S.LEVO_URL,
                       "password": bool(GUI_PASSWORD), "comfy_input_dir": str(COMFY_INPUT_DIR) if COMFY_INPUT_DIR.is_dir() else None,
                       "docker": Path(DOCKER_SOCK).exists()},
        }

    # ------------------------------------------------------------ connect: client setup + live MCP self-test
    def _first_sentence(desc: Optional[str]) -> str:
        para = " ".join((desc or "").split("\n\n")[0].split())
        m = re.search(r"^(.+?[.!?])(\s|$)", para)
        text = m.group(1) if m else para
        return text if len(text) <= 160 else text[:157].rsplit(" ", 1)[0] + "..."

    async def _mcp_selftest(url: str, timeout: float = 12) -> dict:
        """Connect to our own MCP endpoint the way a chat client does: initialize, list the tools, call a read-only tool."""
        from mcp import ClientSession
        from mcp.client.streamable_http import streamablehttp_client
        t0 = time.time()
        out: dict = {"url": url}
        try:
            async def run():
                async with streamablehttp_client(url, timeout=timeout) as (r, w, _):
                    async with ClientSession(r, w) as sess:
                        init = await sess.initialize()
                        out["protocol"] = init.protocolVersion
                        out["server"] = f"{init.serverInfo.name} {init.serverInfo.version}"
                        out["instructions"] = bool(init.instructions)
                        tools = (await sess.list_tools()).tools
                        out["tools"] = [{"name": t.name, "summary": _first_sentence(t.description),
                                         "params": len((t.inputSchema or {}).get("properties", {})),
                                         "read_only": bool(t.annotations and t.annotations.readOnlyHint)} for t in tools]
                        size = sum(len(json.dumps({"name": t.name, "description": t.description,
                                                   "parameters": t.inputSchema})) for t in tools)
                        out["schema_tokens"] = size // 4
                        res = await sess.call_tool("media_list_jobs", {"limit": 1})
                        out["call_ok"] = not res.isError
            await asyncio.wait_for(run(), timeout=timeout + 3)
            out["ok"] = bool(out.get("call_ok"))
        except Exception as exc:  # noqa: BLE001
            msg = str(exc) or type(exc).__name__
            sub = getattr(exc, "exceptions", None)            # anyio ExceptionGroup from the client task group
            if sub:
                msg = "; ".join(str(e) or type(e).__name__ for e in sub)[:300]
            out.update(ok=False, error=msg[:300])
        out["ms"] = round((time.time() - t0) * 1000)
        return out

    # ------------------------------------------------------------ workflow check (wfcheck.py)
    def _wfcheck():
        mod = sys.modules.get("wfcheck")
        if mod is None:
            raise ApiError("the workflow check is not available (wfcheck.py not loaded)", 503)
        return mod

    @api("/api/wfcheck")
    async def wfcheck_get(request: Request):
        w = _wfcheck()
        return {**w.last(), "running": bool(w._STATE.get("running"))}

    @api("/api/wfcheck/run", methods=("POST",))
    async def wfcheck_run(request: Request):
        w = _wfcheck()
        if w._STATE.get("running"):
            raise ApiError("a workflow check is already running", 409)
        res = await _thread(w.run, "checked from the console")
        if "error" in res:
            raise ApiError(f"the check could not reach ComfyUI: {res['error']}", 502)
        return {**res, "running": False}

    # ------------------------------------------------------------ completion notices (insight.py)
    def _insight():
        mod = sys.modules.get("insight")
        if mod is None:
            raise ApiError("completion notices are not available (insight.py not loaded)", 503)
        return mod

    @api("/api/notify")
    async def notify_get(request: Request):
        return _insight().notify_public()

    @api("/api/notify", methods=("POST",))
    async def notify_save(request: Request):
        body = await _json(request)
        # 5.63.0: what private jobs say in a notice, and where notices go while they say it, needs the PIN: without
        # it a console session could switch private_details on (or point the address elsewhere while it is on) and
        # read every private job's name, error text and file links from its own webhook.
        cur = _insight().notify_settings()
        if not _unlocked(request):
            if "private_details" in body and bool(body["private_details"]) != bool(cur.get("private_details")):
                raise ApiError("enter the PIN for private libraries first (details of private jobs in notices)", 403)
            moved = [k for k in ("ntfy_url", "webhook_url") if k in body and str(body[k] or "").strip() != str(cur.get(k) or "")]
            if cur.get("private_details") and moved:
                raise ApiError("enter the PIN for private libraries first: notices carry the details of private jobs, "
                               "so their address can only be changed with the PIN", 403)
        try:
            return _insight().save_notify(body)
        except ValueError as exc:
            raise ApiError(str(exc))

    @api("/api/notify/test", methods=("POST",))
    async def notify_test(request: Request):
        errors = await _thread(_insight().send_test)
        return {"ok": not errors, "errors": errors}

    @api("/api/connect")
    async def connect_info(request: Request):
        from urllib.parse import urlparse
        base = S.PUBLIC_BASE_URL
        local = await _mcp_selftest(f"http://127.0.0.1:{S.PORT}/mcp")
        public = await _mcp_selftest(f"{base}/mcp", timeout=8) if urlparse(base).hostname not in ("127.0.0.1", "localhost") else None
        allowed = os.environ.get("ALLOWED_HOSTS", "*").strip() or "*"
        warnings = []
        host = (urlparse(base).hostname or "").lower()
        if host in ("localhost", "127.0.0.1", "0.0.0.0", ""):
            warnings.append("PUBLIC_BASE_URL points at this container itself, so download links won't open anywhere else. "
                            "Set it to the address clients use, e.g. http://<server-ip>:8190.")
        if public and not public.get("ok"):
            warnings.append(f"The server could not reach itself at {base}/mcp ({public.get('error', 'failed')}). Clients that use "
                            "this address may fail too; check PUBLIC_BASE_URL and the app's port mapping.")
        if allowed not in ("*", "off"):
            warnings.append(f"ALLOWED_HOSTS limits which Host names may call /mcp ({allowed}). Every address a client uses "
                            "(IP, domain, with port) has to be in it, or that client gets 'Invalid Host header'.")
        if local.get("schema_tokens", 0) > 18000:
            warnings.append("The tool list is large for a local model; give chats only the tools they need.")
        settings = {
            "MCP endpoint (streamable HTTP)": f"{base}/mcp", "MCP endpoint (SSE, older clients)": f"{base}/sse",
            "Upload page": f"{base}/upload", "Download links": f"{base}/files/...",
            "PUBLIC_BASE_URL": base, "ALLOWED_HOSTS": allowed, "UI_HOSTS": os.environ.get("UI_HOSTS", "") or "(none)",
            "Console password": "on" if GUI_PASSWORD else "off",
            "MCP authentication": ("token" if os.environ.get("MCP_TOKEN", "").strip()
                                   else "none (LAN only; protect it at the network or proxy)"),
            "Queue": f"one job at a time, up to {S.MAX_QUEUE} waiting", "ComfyUI run timeout": f"{S.JOB_TIMEOUT} s",
            "Video length": (f"one clip up to {S.LTX_MAX_SECONDS:g} s (VIDEO_MAX_SECONDS, 5-20); longer, up to "
                             f"{S.LONG_MAX_SECONDS:g} s, as joined clips of at most {S.LONG_SEGMENT_SECONDS:g} s"),
            "Prompt LLM": f"{S.PROMPT_LLM_MODEL or '(none)'} at {S.PROMPT_LLM_URL or '(not set)'}, key {'set' if S.PROMPT_LLM_KEY else 'not set'}",
            "ComfyUI": S.COMFY_URL, "LeVo 2": S.LEVO_URL or "(not set)", "Singer": S.SINGER_URL or "(not set)",
            "Rig (UniRig + Blender)": (getattr(S.mesh_tools, "RIG_URL", "") if getattr(S, "mesh_tools", None) else "")
                                      or "(not set)",
            "Puppet (Puppeteer)": (getattr(S.animate3d, "PUPPET_URL", "") if getattr(S, "animate3d", None) else "")
                                  or "(not set)",
            "Slicer (3D prints)": (getattr(S.print3d, "SLICER_URL", "") if getattr(S, "print3d", None) else "") or "(not set)",
            "Release ComfyUI RAM when idle": (f"after {S.COMFY_IDLE_FREE_SECONDS // 60} min" if S.COMFY_IDLE_FREE_SECONDS
                                              else "off (COMFY_IDLE_FREE_SECONDS=0)"),
        }
        return {"base": base, "mcp_url": f"{base}/mcp", "sse_url": f"{base}/sse", "upload_url": f"{base}/upload",
                "version": S.SERVER_VERSION, "local": local, "public": public, "warnings": warnings, "settings": settings}

    @api("/api/comfy/free", methods=("POST",))
    async def comfy_free(request: Request):
        running = [j for j in _jobs_snapshot() if j["status"] == "running"]
        if running:
            raise ApiError(f"job {running[0]['id']} is running; freeing memory now would slow or break it")
        async with httpx.AsyncClient(timeout=30) as c:
            r = await c.post(f"{S.COMFY_URL}/free", json={"unload_models": True, "free_memory": True})
        if r.status_code != 200:
            raise ApiError(f"ComfyUI answered HTTP {r.status_code}")
        return {"ok": True}

    @api("/api/comfy/release", methods=("POST",))
    async def comfy_release(request: Request):
        """5.62.2: Free GPU memory and hand ComfyUI's system RAM back too (its pinned-host cache and heap), through
        ComfyUI-MediaGen's /mediagen/release_ram; an older ComfyUI image without it gets a plain /free."""
        running = [j for j in _jobs_snapshot() if j["status"] == "running"]
        if running:
            raise ApiError(f"job {running[0]['id']} is running; releasing memory now would slow or break it")
        async with httpx.AsyncClient(timeout=60) as c:
            r = await c.post(f"{S.COMFY_URL}/mediagen/release_ram")
            if r.status_code == 404:
                r2 = await c.post(f"{S.COMFY_URL}/free", json={"unload_models": True, "free_memory": True})
                if r2.status_code != 200:
                    raise ApiError(f"ComfyUI answered HTTP {r2.status_code}")
                return {"ok": True, "old_image": True,
                        "message": "ComfyUI unloaded its models; its image predates the RAM release "
                                   "(deploy the comfyui image to hand system RAM back too)"}
        if r.status_code == 409:
            raise ApiError("ComfyUI is running a prompt; try again when it is idle")
        if r.status_code != 200:
            raise ApiError(f"ComfyUI answered HTTP {r.status_code}")
        rep = r.json() or {}
        b, a = rep.get("rss_before_gb", -1), rep.get("rss_after_gb", -1)
        rep["message"] = (f"ComfyUI released its models; its memory went from {b:.1f} to {a:.1f} GB"
                          if b >= 0 and a >= 0 else "ComfyUI released its models and RAM")
        return rep

    # ------------------------------------------------------------ docker (logs, state, restart)
    def _docker(method: str, path: str, timeout: float = 15, **kw) -> httpx.Response:
        if not Path(DOCKER_SOCK).exists():
            raise ApiError("other containers' logs and restarts are not available here; use TrueNAS Apps > media-gen", 503)
        transport = httpx.HTTPTransport(uds=DOCKER_SOCK)
        with httpx.Client(transport=transport, base_url="http://docker", timeout=timeout) as c:
            return c.request(method, path, **kw)

    def _containers() -> list[dict]:
        if not Path(DOCKER_SOCK).exists():
            return []
        try:
            r = _docker("GET", "/containers/json", params={"all": "1"})
            out = []
            for c in r.json():
                names = [n.lstrip("/") for n in c.get("Names", [])]
                name = next((n for n in names if n in LOG_CONTAINERS), None)
                if name:
                    out.append({"name": name, "state": c.get("State"), "status": c.get("Status"),
                                "image": c.get("Image"), "can_restart": name in RESTART_CONTAINERS})
            return sorted(out, key=lambda x: LOG_CONTAINERS.index(x["name"]))
        except ApiError:
            raise
        except Exception as exc:  # noqa: BLE001
            return [{"name": "docker", "state": "error", "status": str(exc)[:200]}]

    def _demux(raw: bytes) -> str:
        """Docker log stream: 8-byte frame headers when the container has no TTY, plain text otherwise."""
        if len(raw) >= 8 and raw[0] in (0, 1, 2) and raw[1:4] == b"\x00\x00\x00":
            out, i = [], 0
            while i + 8 <= len(raw):
                size = struct.unpack(">I", raw[i + 4:i + 8])[0]
                out.append(raw[i + 8:i + 8 + size])
                i += 8 + size
            raw = b"".join(out)
        return raw.decode("utf-8", errors="replace")

    @api("/api/logs")
    async def logs(request: Request):
        q = request.query_params
        name = q.get("container", SELF_CONTAINER)
        try:
            tail = max(10, min(int(q.get("tail", 400)), 5000))
        except ValueError:
            raise ApiError("tail must be a number")
        if name not in LOG_CONTAINERS:
            raise ApiError(f"only these containers can be read: {', '.join(LOG_CONTAINERS)}", 403)
        docker_ok = Path(DOCKER_SOCK).exists()
        if name == SELF_CONTAINER and not docker_ok:
            lines = list(S.LOG_BUFFER)[-tail:]
            return {"container": name, "source": "memory", "lines": lines, "containers": LOG_CONTAINERS, "docker": False}

        def fetch():
            r = _docker("GET", f"/containers/{name}/logs",
                        params={"stdout": "1", "stderr": "1", "tail": str(tail), "timestamps": "1"}, timeout=20)
            if r.status_code == 404:
                raise ApiError(f"container {name} not found", 404)
            if r.status_code != 200:
                raise ApiError(f"Docker answered HTTP {r.status_code}", 502)
            return _demux(r.content).splitlines()
        lines = await _thread(fetch)
        return {"container": name, "source": "docker", "lines": lines[-tail:], "containers": LOG_CONTAINERS, "docker": True}

    # ------------------------------------------------------------ projects, brand kits, quality checks (finish.py)
    def _fin():
        f = getattr(S, "finisher", None)
        if f is None:
            raise ApiError("finish.py isn't loaded in this build", 404)
        return f

    async def _fcall(fn):
        f = _fin()
        try:
            return await _thread(fn)
        except (f.FinishError, ValueError) as exc:
            raise ApiError(str(exc))

    def _brand_out(b: dict) -> dict:
        b = copy.deepcopy(b)
        for key in ("logo", "intro", "outro"):
            if b.get(key) and b[key].get("file"):
                b[key]["ref"] = "upload:" + b[key]["file"]
                b[key]["url"] = f"/api/uploads/file/{b[key]['file']}"
        return b

    @api("/api/projects", methods=("GET", "POST"))
    async def projects_api(request: Request):
        f = _fin()
        if request.method == "POST":
            body = await _json(request)
            await _fcall(lambda: f.create_project(str(body.get("name", "")), str(body.get("title") or ""),
                                                 str(body.get("library") or "personal"), body.get("brand") or None,
                                                 str(body.get("description") or "")))
        stats = await _thread(f.project_stats)
        out = []
        for p in f.projects():
            out.append({**p, **stats.get(p["name"], {"jobs": 0, "done": 0, "active": 0, "last": None})})
        return {"projects": out, "brands": [_brand_out(b) for b in f.brands()]}

    @api("/api/projects/{name}", methods=("GET", "PATCH", "DELETE"))
    async def project_api(request: Request):
        f = _fin()
        name = request.path_params["name"]
        if request.method == "DELETE":
            return await _fcall(lambda: f.delete_project(name))
        if request.method == "PATCH":
            body = await _json(request)
            return await _fcall(lambda: f.update_project(name, **{k: body[k] for k in ("title", "description", "brand", "library") if k in body}))
        p = f.project(name)
        if not p:
            raise ApiError("no such project", 404)
        jobs = [j for j in _jobs_snapshot(deep=False) if j.get("project") == name and not j.get("parent")]
        jobs.sort(key=lambda j: j["created"], reverse=True)
        b = f.get_brand(p.get("brand"))
        return {"project": p, "brand": _brand_out(b) if b else None, "jobs": [_summary(j) for j in _deep(jobs[:200])],
                "total": len(jobs)}

    @api("/api/brands", methods=("GET", "POST"))
    async def brands_api(request: Request):
        f = _fin()
        if request.method == "POST":
            body = await _json(request)
            b = await _fcall(lambda: f.save_brand(str(body.get("name", "")), body, create=True))
            return _brand_out(b)
        return {"brands": [_brand_out(b) for b in f.brands()], "fonts": f.FONTS, "caption_fonts": f.CAPTION_FONTS,
                "caption_styles": f.CAPTION_STYLES, "positions": f.POSITIONS}

    @api("/api/brands/{name}", methods=("PATCH", "DELETE"))
    async def brand_api(request: Request):
        f = _fin()
        name = request.path_params["name"]
        if request.method == "DELETE":
            return await _fcall(lambda: f.delete_brand(name))
        body = await _json(request)
        b = await _fcall(lambda: f.save_brand(name, body, create=False))
        return _brand_out(b)

    @api("/api/jobs/{jid}/checks", methods=("POST",))
    async def job_checks(request: Request):
        f = _fin()
        jid = _job_or_404(request.path_params["jid"])["id"]
        return await _fcall(lambda: f.rerun_checks(jid))

    # ------------------------------------------------------------ ComfyUI models and access tokens (models.py)
    def _mm():
        mm = sys.modules.get("models")
        if mm is None:
            raise ApiError("models.py isn't loaded in this build", 404)
        return mm

    async def _mcall(fn, *a, **kw):
        mm = _mm()
        try:
            return await _thread(lambda: fn(mm)(*a, **kw))
        except mm.ModelError as exc:
            raise ApiError(str(exc))
        except httpx.HTTPError as exc:
            raise ApiError(f"couldn't reach the site: {type(exc).__name__}", 502)

    @api("/api/models")
    async def models_overview(request: Request):
        mm = _mm()
        data = {"disk": mm.disk(), "folders": mm.folders(), "downloads": mm.list_downloads(),
                "tokens": mm.tokens_status(), "comfy_ui_url": COMFY_UI_URL}
        if mm.available():
            data["installed"] = (await _mcall(lambda m: m.installed))["folders"]
        return data

    @api("/api/models/downloads")
    async def models_downloads(request: Request):
        mm = _mm()
        return {"downloads": mm.list_downloads(), "disk": mm.disk()}

    def _req():
        rq = sys.modules.get("requirements")
        if rq is None or rq.M is None:
            raise ApiError("model checks aren't available in this build (models folder not connected?)", 404)
        return rq

    @api("/api/requirements", methods=("POST",))
    async def requirements_status(request: Request):
        """What a tool needs for the settings in its form: {known, ready, files, optional, downloading, ...}."""
        body = await _json(request)
        rq = _req()
        tool = str(body.get("tool") or "")
        args = body.get("args") if isinstance(body.get("args"), dict) else {}
        if _req_shut(rq, request, tool):
            return {"known": False}
        return await _thread(lambda: rq.status(tool, args))

    def _req_shut(rq, request: Request, tool: str) -> bool:
        """5.63.0: a private tool's model list is its preset's files; a browser without the PIN gets none of it."""
        return tool in getattr(rq, "PRIVATE_TOOLS", ()) and not _unlocked(request)

    @api("/api/requirements/download", methods=("POST",))
    async def requirements_download(request: Request):
        """Queue the missing files of a tool (and the optional ones when asked)."""
        body = await _json(request)
        rq = _req()
        tool = str(body.get("tool") or "")
        args = body.get("args") if isinstance(body.get("args"), dict) else {}
        st = {"known": False} if _req_shut(rq, request, tool) else await _thread(lambda: rq.status(tool, args))
        if not st.get("known"):
            raise ApiError("this tool needs no model files")
        want = [e for e in st["files"] + (st["optional"] if body.get("optional") else [])
                if not e["installed"] and e.get("url") and (e.get("download") or {}).get("status") not in ("queued", "downloading", "checking")]
        out, errors = [], []
        mm = _mm()
        for e in want:
            dl = e.get("download") or {}
            try:
                if dl.get("status") in ("failed", "cancelled"):
                    out.append(await _thread(lambda d=dl["id"]: mm.retry_download(d)))
                elif e.get("redo"):                      # downloaded once, deleted since: run that download again
                    out.append(await _thread(lambda d=e["redo"]: mm.retry_download(d)))
                elif e["file"] in rq.SOURCES:
                    out.append(await _thread(lambda e=e: rq.queue_download(e["file"])))
                else:
                    out.append(await _thread(lambda e=e: mm.add_download(e["url"], e["folder"], e["file"])))
            except mm.ModelError as exc:
                errors.append(f"{e['file']}: {exc}")
        if not out and errors:
            raise ApiError("; ".join(errors))
        return {"queued": [o["id"] for o in out], "errors": errors}

    @api("/api/models/usage")
    async def models_usage(request: Request):
        rq = _req()
        try:
            # 5.63.0: a browser without the PIN is told that a private preset uses a file, not the preset's name
            return await _thread(rq.usage_report, not _unlocked(request))
        except Exception as exc:  # noqa: BLE001
            raise ApiError(str(exc))

    @api("/api/models/cleanup", methods=("POST",))
    async def models_cleanup(request: Request):
        body = await _json(request)
        paths = body.get("files") if isinstance(body.get("files"), list) else []
        if not paths or len(paths) > 500:
            raise ApiError("pick 1-500 files")
        rq = _req()
        return await _thread(lambda: rq.cleanup([str(x) for x in paths]))

    # ------------------------------------------------------------ settings (5.67.0, livesettings.py)
    live = S.livesettings

    @api("/api/settings")
    async def settings_get(request: Request):
        return {**live.listing(), "password_on": bool(GUI_PASSWORD), "llm_last": dict(S.LLM_LAST)}

    @api("/api/settings", methods=("POST",))
    async def settings_set(request: Request):
        """{"changes": {name: value, or null for what the app's YAML says}, "password": for the Access group}"""
        body = await _json(request)
        ch = body.get("changes")
        if not isinstance(ch, dict) or not ch:
            raise ApiError("nothing to change")
        info = {k: live.LIVE.get(k) or {} for k in ch}
        # as for notices (5.63.0): private jobs' prompts and pictures go to these addresses
        if any(d.get("private") for d in info.values()) and not _unlocked(request):
            raise ApiError("enter the PIN for private libraries first: their prompts and pictures go to this address", 403)
        if any(d.get("idle") for d in info.values()) and any(S.CURRENT_JOB.values()):
            raise ApiError("a job is running and uses these addresses; change them when it has finished", 409)
        guarded = any(d.get("group") == "access" for d in info.values())
        if guarded:
            await _check_password(request, body.get("password"), 403)
        if set(ch) & {"PUBLIC_BASE_URL", "UI_HOSTS", "ALLOWED_HOSTS"}:
            def will(name: str) -> str:
                if name not in ch:
                    return live.current(name) or ""
                return live.clean(name, ch[name]) if ch[name] is not None else live._yaml.get(name) or live.LIVE[name]["default"]
            try:
                names = _ok_names(will("PUBLIC_BASE_URL"), will("UI_HOSTS"), will("ALLOWED_HOSTS"))
            except ValueError as exc:
                raise ApiError(str(exc))
            if not _host_ok(request.headers.get("host", ""), names):
                raise ApiError("this would lock you out: the console would no longer answer on the name you are using now. "
                               "Add it to \"More host names for the console\" first", 409)
        try:
            changed = await _thread(live.change, ch)
        except ValueError as exc:
            raise ApiError(str(exc))
        except OSError as exc:
            raise ApiError(f"nothing was changed: the state folder could not be written ({type(exc).__name__})", 500)
        _tools_cache.clear()
        _health_cache["t"] = 0
        out = {"changed": changed, **live.listing(), "password_on": bool(GUI_PASSWORD), "llm_last": dict(S.LLM_LAST)}
        # a new password signs every browser out; not the one that has just set it
        return _signed_in(out) if guarded and GUI_PASSWORD else out

    def _llm_asked(body: dict) -> dict:
        """The address, key and models to try: what the page holds, saved or not. The saved key only ever goes to the
        address it was saved for."""
        now = S.llm_target()
        try:
            url = live.clean("PROMPT_LLM_URL", body.get("url") if body.get("url") is not None else now["url"])
            key = live.clean("PROMPT_LLM_KEY", body.get("key") or "")
        except ValueError as exc:
            raise ApiError(str(exc))
        if not url:
            raise ApiError("enter the address first")
        if not key and live.origin(url) == live.origin(now["url"]):
            key = now["key"]
        text = str(body.get("model") or "").strip()
        return {"url": url, "key": key, "text": text, "pictures": str(body.get("vision_model") or "").strip() or text}

    @api("/api/settings/llm/models", methods=("POST",))
    async def settings_llm_models(request: Request):
        t = _llm_asked(await _json(request))
        r, ms, err = await _probe_get(f"{t['url']}/models", headers=S.llm_headers(t["key"]))
        if r is None:
            raise ApiError(f"{t['url']} does not answer ({err})", 502)
        if r.status_code in (401, 403):
            raise ApiError("the key was refused" if t["key"] else "it wants a key", 502)
        try:
            rows = r.json()["data"] if r.status_code == 200 else None
            rows = [m for m in rows if isinstance(m, dict) and m.get("id")]
        except (ValueError, KeyError, TypeError):
            rows = None
        if rows is None:
            raise ApiError(f"{t['url']} gives no list of models (HTTP {r.status_code}); is the address right?", 502)
        out = []
        for m in rows[:500]:
            arch, own = m.get("architecture"), m.get("foundry")
            own = own if isinstance(own, dict) else {}
            sees = arch.get("input_modalities") if isinstance(arch, dict) else None
            if isinstance(m.get("capabilities"), dict) and m["capabilities"].get("embedding"):
                continue
            out.append({"id": str(m["id"])[:200], "pictures": True if isinstance(sees, list) and "image" in sees else
                        # a flexible persona lists text only until its router knows which model will look
                        None if not isinstance(sees, list) or own.get("routing") == "flexible" else False,
                        "description": str(own.get("description") or "")[:300], "served_model": str(own.get("served_model") or "")[:200],
                        "routing": str(own.get("routing") or "")[:20]})
        return {"url": t["url"], "models": out, "foundry": any(isinstance(m.get("foundry"), dict) for m in rows)}

    @api("/api/settings/llm/test", methods=("POST",))
    async def settings_llm_test(request: Request):
        """One short written answer and one look at a test picture, from the address and models on the page."""
        t = _llm_asked(await _json(request))
        if not t["text"]:
            raise ApiError("pick a model first")

        def run() -> dict:
            tg = {"url": t["url"], "key": t["key"], "timeout": 60, "model": t["text"]}
            t0 = time.time()
            try:
                got = S._llm_json("Answer only with JSON: {\"word\": \"<the word the user names>\"}", "The word is anvil.", 200, 0.0,
                                  timeout=60, target=tg)
                good = "anvil" in str(got).lower()
                text = {"ok": good, "says": f"answers in {time.time() - t0:.0f} s" if good else f"answers, but not what was asked ({str(got)[:80]})"}
            except httpx.HTTPError as exc:
                text = {"ok": False, "says": f"could not be reached ({type(exc).__name__})"}
            except Exception as exc:  # noqa: BLE001
                text = {"ok": False, "says": str(exc)[:300]}
            pics = S.vision_test({**tg, "timeout": 120, "model": t["pictures"]})
            return {"text": text, "pictures": {"ok": pics.startswith("ok"), "says": pics}}
        return await _thread(run)

    @api("/api/prefs")
    async def prefs_get(request: Request):
        """5.51: the server-side defaults a live A/B can change (bgm quality, segment engine, Direct3D version...)."""
        return {"prefs": S.prefs(), "allowed": {k: list(v) for k, v in S.PREFS_ALLOWED.items()}}

    @api("/api/prefs", methods=("POST",))
    async def prefs_set(request: Request):
        body = await _json(request)
        try:
            return {"prefs": await _thread(lambda: S.set_prefs({str(k): str(v) for k, v in body.items()}))}
        except ValueError as exc:
            raise ApiError(str(exc))

    @api("/api/models/trash/restore", methods=("POST",))
    async def models_trash_restore(request: Request):
        body = await _json(request)
        ids = body.get("ids") if isinstance(body.get("ids"), list) else []
        return await _thread(lambda: _req().trash_restore([str(x) for x in ids][:500]))

    @api("/api/models/trash/empty", methods=("POST",))
    async def models_trash_empty(request: Request):
        body = await _json(request)
        ids = body.get("ids")
        if ids is not None and not isinstance(ids, list):
            raise ApiError("ids must be a list, or left out to empty the whole trash")
        rq = _req()
        try:
            return await _thread(lambda: rq.trash_empty([str(x) for x in ids] if ids is not None else None))
        except Exception as exc:  # noqa: BLE001
            raise ApiError(str(exc))

    @api("/api/models/updates")
    async def models_updates(request: Request):
        return _req().updates_report()

    @api("/api/models/updates/check", methods=("POST",))
    async def models_updates_check(request: Request):
        rq = _req()
        try:
            return await _thread(lambda: rq.check_updates(refresh=True))
        except RuntimeError as exc:
            raise ApiError(str(exc))

    @api("/api/models/updates/install", methods=("POST",))
    async def models_updates_install(request: Request):
        body = await _json(request)
        rq = _req()
        names = body.get("files") if isinstance(body.get("files"), list) else None
        if names is None:
            names = [f["file"] for f in rq.updates_report()["files"] if f["state"] == "update"]
        return await _thread(lambda: rq.start_update([str(n) for n in names][:60]))

    @api("/api/models/updates/newer", methods=("POST",))
    async def models_updates_newer(request: Request):
        body = await _json(request)
        names = body.get("files") if isinstance(body.get("files"), list) else []
        return await _thread(lambda: _req().get_newer_versions([str(n) for n in names][:60]))

    @api("/api/models/updates/verify", methods=("POST",))
    async def models_updates_verify(request: Request):
        return await _thread(lambda: _req().verify())

    @api("/api/models/updates/auto", methods=("POST",))
    async def models_updates_auto(request: Request):
        body = await _json(request)
        return _req().set_auto(bool(body.get("auto")))

    @api("/api/mesh3d/status")
    async def mesh3d_status(request: Request):
        m3 = sys.modules.get("mesh3d")
        if m3 is None:
            raise ApiError("mesh3d.py isn't loaded in this build", 404)
        model = request.query_params.get("model") or "trellis2"
        if model not in ("trellis2", "pixal3d", "pixal3d_mv"):
            raise ApiError("model must be trellis2, pixal3d or pixal3d_mv")
        refiner = request.query_params.get("refiner") or "hi3d"
        if refiner not in ("hi3d", "direct3d", "none"):
            raise ApiError("refiner must be hi3d, direct3d or none")
        detail = request.query_params.get("detail") or "1024"
        return await _thread(lambda: m3.status(model, True, refiner, detail if detail in m3.PASSES else "1024"))

    @api("/api/models/describe", methods=("POST",))
    async def models_describe(request: Request):
        body = await _json(request)
        return await _mcall(lambda m: m.describe, str(body.get("link", "")))

    @api("/api/models/download", methods=("POST",))
    async def models_download(request: Request):
        body = await _json(request)
        items = body.get("items") if isinstance(body.get("items"), list) else [body]
        if not items or len(items) > 50:
            raise ApiError("pick 1-50 files")
        out, errors = [], []
        for it in items:
            try:
                out.append(await _mcall(lambda m: m.add_download, str(it.get("link", "")), str(it.get("folder") or ""),
                                        it.get("filename") or None, it.get("sha256") or None,
                                        int(it["size"]) if str(it.get("size") or "").isdigit() else None,
                                        str(it.get("subfolder") or "")))
            except ApiError as exc:
                errors.append(f"{it.get('filename') or it.get('link')}: {exc}")
        if not out and errors:
            raise ApiError("; ".join(errors))
        return {"queued": out, "errors": errors}

    @api("/api/models/downloads/{did}/cancel", methods=("POST",))
    async def models_dl_cancel(request: Request):
        return await _mcall(lambda m: m.cancel_download, request.path_params["did"])

    @api("/api/models/downloads/{did}/retry", methods=("POST",))
    async def models_dl_retry(request: Request):
        return await _mcall(lambda m: m.retry_download, request.path_params["did"])

    @api("/api/models/downloads/{did}", methods=("DELETE",))
    async def models_dl_remove(request: Request):
        return await _mcall(lambda m: m.remove_download, request.path_params["did"])

    @api("/api/models/downloads/clear", methods=("POST",))
    async def models_dl_clear(request: Request):
        return await _mcall(lambda m: m.clear_downloads)

    @api("/api/models/file", methods=("DELETE",))
    async def models_delete(request: Request):
        body = await _json(request)
        rel = str(body.get("path", ""))
        if body.get("confirm") != rel.rsplit("/", 1)[-1]:
            raise ApiError("type the file name to confirm")
        return await _mcall(lambda m: m.delete_file, rel)

    @api("/api/models/templates")
    async def models_templates(request: Request):
        return {"templates": await _mcall(lambda m: m.templates)}

    @api("/api/models/templates/{name}")
    async def models_template(request: Request):
        return await _mcall(lambda m: m.template_models, request.path_params["name"])

    @api("/api/tokens")
    async def tokens_list(request: Request):
        return {"tokens": _mm().tokens_status()}

    @api("/api/tokens/{kind}", methods=("PUT", "POST", "DELETE"))
    async def tokens_edit(request: Request):
        kind = request.path_params["kind"]
        if request.method == "DELETE":
            return await _mcall(lambda m: m.remove_token, kind)
        body = await _json(request)
        if body.get("test"):
            return await _mcall(lambda m: m.test_token, kind)
        return await _mcall(lambda m: m.set_token, kind, str(body.get("value", "")))

    @api("/api/containers/{name}/restart", methods=("POST",))
    async def container_restart(request: Request):
        name = request.path_params["name"]
        if name not in RESTART_CONTAINERS:
            raise ApiError(f"only these containers can be restarted here: {', '.join(RESTART_CONTAINERS) or 'none'}", 403)
        running = [j for j in _jobs_snapshot() if j["status"] == "running"]
        body = await _json(request)
        if running and not body.get("force"):
            raise ApiError(f"job {running[0]['id']} is running; restarting {name} would fail it", 409)
        r = await _thread(_docker, "POST", f"/containers/{name}/restart", 90, params={"t": "10"})
        if r.status_code not in (200, 204):
            raise ApiError(f"Docker answered HTTP {r.status_code}: {r.text[:200]}", 502)
        S.log.info("container %s restarted from the web console", name)
        _health_cache["t"] = 0
        return {"ok": True}
