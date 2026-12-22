"""
ComfyUI model manager for the media-gen console: list the model files ComfyUI has, download new ones from Hugging Face,
Civitai or any https link straight into ComfyUI's model folders (resumable, checked, one at a time, beside the GPU queue),
look up the models a ComfyUI template needs, and keep the access tokens those downloads use.

Needs ComfyUI's models folder mounted into media-mcp (COMFY_MODELS_DIR, default /comfy-models). No Docker access.
Tokens live in STATE_DIR/secrets/tokens.json (mode 600) and are never sent back to the browser or written to logs.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import quote, unquote, urlparse

import httpx

log = logging.getLogger("media-mcp.models")

MODELS_DIR = Path(os.environ.get("COMFY_MODELS_DIR", "/comfy-models"))
MODEL_EXT = (".safetensors", ".sft", ".gguf", ".ckpt", ".pt", ".pth", ".bin", ".onnx", ".pkl", ".npz", ".json", ".yaml",
             ".model", ".txt", ".tar", ".zip")
WEIGHT_EXT = (".safetensors", ".sft", ".gguf", ".ckpt", ".pt", ".pth", ".bin", ".onnx")
UNSAFE_EXT = (".ckpt", ".pt", ".pth", ".bin", ".pkl")
KNOWN_FOLDERS = ["checkpoints", "diffusion_models", "unet", "text_encoders", "clip", "clip_vision", "vae", "loras",
                 "latent_upscale_models", "upscale_models", "controlnet", "model_patches", "audio_encoders",
                 "style_models", "embeddings", "hypernetworks", "photomaker", "gligen", "sams", "ultralytics",
                 "vae_approx", "diffusers", "tts", "background_removal", "geometry_estimation"]
SKIP_DIRS = {".cache", ".git", "__pycache__", ".locks", ".huggingface"}
FREE_MARGIN = 2 * 1024 ** 3
HF = "https://huggingface.co"
UA = {"User-Agent": "media-gen-console/1.0"}

S = None                      # server module, set by init()
_lock = threading.RLock()
_wake = threading.Event()
_items: list[dict] = []       # download records, newest last
_cancel: set[str] = set()
_worker: Optional[threading.Thread] = None


# ================================================================== helpers
def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ModelError(Exception):
    pass


def available() -> bool:
    return MODELS_DIR.is_dir()


def _require():
    if not available():
        raise ModelError(f"ComfyUI's models folder isn't mounted at {MODELS_DIR}. Add the volume "
                         "<ComfyUI folder on the host>/ComfyUI/models:/comfy-models to media-mcp in the app YAML.")


def safe_rel(rel: str) -> str:
    """A relative path inside the models folder: no absolute paths, no .., no hidden parts."""
    rel = (rel or "").replace("\\", "/").strip().strip("/")
    parts = [p for p in rel.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." or p.startswith(".") for p in parts) or len(rel) > 300:
        raise ModelError(f"not a valid path inside the models folder: {rel!r}")
    if any(not re.fullmatch(r"[\w.+\-\[\]() ,=@]+", p) for p in parts):
        raise ModelError(f"unsupported characters in {rel!r}")
    return "/".join(parts)


def _abs(rel: str) -> Path:
    """safe_rel() already rules out .. and absolute paths; a model folder may itself be a link to another disk, so
    the path is not resolved, but the file itself must not be a link."""
    p = MODELS_DIR / safe_rel(rel)
    if p.is_symlink():
        raise ModelError("that path is a link, not a file")
    return p


def disk() -> dict:
    if not available():
        return {"mounted": False, "path": str(MODELS_DIR)}
    u = shutil.disk_usage(MODELS_DIR)
    return {"mounted": True, "path": str(MODELS_DIR), "total": u.total, "used": u.used, "free": u.free}


def folders() -> list[str]:
    have = sorted(p.name for p in MODELS_DIR.iterdir() if p.is_dir() and p.name not in SKIP_DIRS
                  and not p.name.startswith(".")) if available() else []
    return have + [f for f in KNOWN_FOLDERS if f not in have]


def installed() -> dict:
    """Every model file under the models folder, grouped by top-level folder (depth <= 5)."""
    _require()
    groups: dict[str, list] = {}
    root = MODELS_DIR.resolve()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        rel_dir = Path(dirpath).relative_to(root)
        if len(rel_dir.parts) >= 5:
            dirnames[:] = []
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        for fn in filenames:
            if fn.startswith("."):
                continue
            low = fn.lower()
            partial = low.endswith(".part")
            if not partial and not low.endswith(WEIGHT_EXT):
                continue
            p = Path(dirpath) / fn
            try:
                st = p.stat()
            except OSError:
                continue
            rel = str(p.relative_to(root)).replace(os.sep, "/")
            top = rel.split("/", 1)[0] if "/" in rel else "(top level)"
            groups.setdefault(top, []).append({"path": rel, "name": fn, "size": st.st_size,
                                               "modified": datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat(timespec="seconds"),
                                               "partial": partial})
    out = []
    for name in sorted(groups):
        files = sorted(groups[name], key=lambda f: f["path"].lower())
        out.append({"folder": name, "files": files, "bytes": sum(f["size"] for f in files)})
    return {"folders": out, "disk": disk()}


def delete_file(rel: str) -> dict:
    _require()
    p = _abs(rel)
    if not p.is_file():
        raise ModelError(f"{rel} not found")
    with _lock:
        if any(i["dest"] == safe_rel(rel) and i["status"] in ("queued", "downloading", "checking") for i in _items):
            raise ModelError("that file is being downloaded; cancel the download first")
    size = p.stat().st_size
    p.unlink()
    log.info("model file deleted from the console: %s (%d bytes)", rel, size)
    return {"deleted": rel, "bytes": size}


# ================================================================== tokens
def _tok_file() -> Path:
    d = S.STATE_DIR / "secrets"
    d.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(d, 0o700)
    except OSError:
        pass
    return d / "tokens.json"


def _tokens() -> dict:
    try:
        return json.loads(_tok_file().read_text())
    except (OSError, ValueError):
        return {}


def _save_tokens(t: dict):
    f = _tok_file()
    tmp = f.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        json.dump(t, fh)
    os.replace(tmp, f)


def token(kind: str) -> Optional[str]:
    env = {"hf": "HF_TOKEN", "civitai": "CIVITAI_TOKEN"}[kind]
    return (_tokens().get(kind) or {}).get("value") or os.environ.get(env) or None


TOKEN_INFO = {
    "hf": {"label": "Hugging Face", "where": "https://huggingface.co/settings/tokens",
           "hint": "A Read token is enough. It lets downloads use models you have accepted the licence for (gated models such as LTX-2.5)."},
    "civitai": {"label": "Civitai", "where": "https://civitai.com/user/account",
                "hint": "An API key from Account settings. Needed for most Civitai downloads."},
}


def tokens_status() -> list:
    t = _tokens()
    out = []
    for kind, info in TOKEN_INFO.items():
        rec = t.get(kind) or {}
        val = rec.get("value")
        env = {"hf": "HF_TOKEN", "civitai": "CIVITAI_TOKEN"}[kind]
        out.append({"kind": kind, **info, "set": bool(val), "from_env": bool(not val and os.environ.get(env)),
                    "hint_end": ("…" + val[-4:]) if val else None, "account": rec.get("account"),
                    "checked": rec.get("checked"), "check_ok": rec.get("check_ok"), "check_msg": rec.get("check_msg")})
    return out


def _check_token(kind: str, value: str) -> tuple[bool, str, Optional[str]]:
    try:
        if kind == "hf":
            r = httpx.get(f"{HF}/api/whoami-v2", headers={**UA, "Authorization": f"Bearer {value}"}, timeout=20)
            if r.status_code == 200:
                d = r.json()
                role = ((d.get("auth") or {}).get("accessToken") or {}).get("role")
                return True, f"works{f' ({role} token)' if role else ''}", d.get("name")
            return False, "Hugging Face refused this token (HTTP %d)" % r.status_code, None
        r = httpx.get("https://civitai.com/api/v1/me", headers={**UA, "Authorization": f"Bearer {value}"}, timeout=20)
        if r.status_code == 200:
            d = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
            return True, "works", d.get("username")
        return False, "Civitai refused this key (HTTP %d)" % r.status_code, None
    except httpx.HTTPError as exc:
        return False, f"couldn't reach the site to check: {type(exc).__name__}", None


def set_token(kind: str, value: str) -> dict:
    if kind not in TOKEN_INFO:
        raise ModelError("unknown token type")
    value = (value or "").strip()
    if not value or len(value) > 400 or any(c.isspace() for c in value):
        raise ModelError("paste the token on its own, without spaces")
    if kind == "hf" and not value.startswith("hf_"):
        raise ModelError("Hugging Face tokens start with hf_")
    ok, msg, account = _check_token(kind, value)
    if not ok and "refused" in msg:
        raise ModelError(msg + "; nothing was saved")
    with _lock:
        t = _tokens()
        t[kind] = {"value": value, "account": account, "checked": _now(), "check_ok": ok, "check_msg": msg,
                   "saved": _now()}
        _save_tokens(t)
    log.info("%s token saved from the console", TOKEN_INFO[kind]["label"])
    return next(x for x in tokens_status() if x["kind"] == kind)


def test_token(kind: str) -> dict:
    with _lock:
        t = _tokens()
        rec = t.get(kind)
        if not rec or not rec.get("value"):
            raise ModelError("no token saved")
        ok, msg, account = _check_token(kind, rec["value"])
        rec.update(checked=_now(), check_ok=ok, check_msg=msg, account=account or rec.get("account"))
        _save_tokens(t)
    return next(x for x in tokens_status() if x["kind"] == kind)


def remove_token(kind: str) -> dict:
    with _lock:
        t = _tokens()
        t.pop(kind, None)
        _save_tokens(t)
    log.info("%s token removed from the console", TOKEN_INFO.get(kind, {}).get("label", kind))
    return {"ok": True}


# ================================================================== sources
HF_FILE = re.compile(r"^https?://(?:www\.)?huggingface\.co/(?P<repo>[\w.\-]+/[\w.\-]+)/(?:resolve|blob)/(?P<rev>[^/]+)/(?P<path>.+?)(?:\?.*)?$")
HF_REPO = re.compile(r"^(?:https?://(?:www\.)?huggingface\.co/)?(?P<repo>[\w.\-]+/[\w.\-]+)/?(?:tree/(?P<rev>[^/]+)/?(?P<sub>.*))?$")
CIVITAI = re.compile(r"^https?://(?:www\.)?civitai\.(?:com|red)/(?:api/download/models/(?P<vid>\d+)|models/(?P<mid>\d+)(?:/[^?]*)?(?:\?modelVersionId=(?P<vid2>\d+))?)")


def parse_source(text: str) -> dict:
    """A link or name -> {kind: hf_file | hf_repo | civitai | url, ...}."""
    s = (text or "").strip()
    if not s:
        raise ModelError("paste a link")
    m = HF_FILE.match(s)
    if m:
        return {"kind": "hf_file", "repo": m["repo"], "rev": unquote(m["rev"]), "path": unquote(m["path"])}
    m = CIVITAI.match(s)
    if m:
        return {"kind": "civitai", "version": m["vid"] or m["vid2"], "model": m["mid"]}
    m = HF_REPO.match(s)
    if m and ("huggingface.co" in s or re.fullmatch(r"[\w.\-]+/[\w.\-]+", s)):
        return {"kind": "hf_repo", "repo": m["repo"], "rev": m["rev"] or "main", "sub": (m["sub"] or "").strip("/")}
    u = urlparse(s)
    if u.scheme == "https" and u.netloc:
        return {"kind": "url", "url": s}
    if u.scheme == "http":
        raise ModelError("only https links are downloaded")
    raise ModelError("not a link this can download: use a Hugging Face file or repo link, a Civitai model link, or an https link")


def _hf_headers() -> dict:
    t = token("hf")
    return {**UA, **({"Authorization": f"Bearer {t}"} if t else {})}


def hf_repo_info(repo: str) -> dict:
    r = httpx.get(f"{HF}/api/models/{repo}", headers=_hf_headers(), timeout=20)
    if r.status_code in (401, 404):
        raise ModelError(f"{repo} not found on Hugging Face (or it's private and the token can't see it)")
    r.raise_for_status()
    d = r.json()
    return {"repo": repo, "gated": d.get("gated") or False, "license": (d.get("cardData") or {}).get("license"),
            "url": f"{HF}/{repo}"}


def hf_tree(repo: str, rev: str = "main", sub: str = "") -> dict:
    """Every file in a Hugging Face repo with its size and sha256 (paged)."""
    files, url = [], f"{HF}/api/models/{repo}/tree/{quote(rev, safe='')}" + (f"/{quote(sub)}" if sub else "")
    params = {"recursive": "true", "expand": "false"}
    with httpx.Client(headers=_hf_headers(), timeout=30, follow_redirects=True) as c:
        for _ in range(50):
            r = c.get(url, params=params)
            if r.status_code in (401, 403, 404):
                raise ModelError(f"can't list {repo}: HTTP {r.status_code}. Check the name, or add a Hugging Face token for private repos.")
            r.raise_for_status()
            for e in r.json():
                if e.get("type") != "file":
                    continue
                lfs = e.get("lfs") or {}
                files.append({"path": e["path"], "size": lfs.get("size") or e.get("size") or 0,
                              "sha256": lfs.get("oid") if re.fullmatch(r"[0-9a-f]{64}", lfs.get("oid") or "") else None})
            nxt = r.links.get("next", {}).get("url")
            if not nxt:
                break
            url, params = nxt, None
    info = {}
    try:
        info = hf_repo_info(repo)
    except Exception:  # noqa: BLE001
        pass
    have = _installed_names()
    for f in files:
        f["weights"] = f["path"].lower().endswith(WEIGHT_EXT)
        f["folder"] = guess_folder(f["path"])
        f["installed"] = Path(f["path"]).name in have
    return {"repo": repo, "rev": rev, "files": files, **{k: v for k, v in info.items() if k != "repo"}}


def _installed_names() -> set:
    if not available():
        return set()
    out = set()
    for dirpath, dirnames, filenames in os.walk(MODELS_DIR, followlinks=True):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        out.update(filenames)
    return out


def guess_folder(path: str) -> Optional[str]:
    """Hugging Face repos made for ComfyUI keep files under the folder they belong in (diffusion_models/x.safetensors)."""
    parts = path.replace("\\", "/").split("/")
    for p in parts[:-1]:
        if p in KNOWN_FOLDERS or (available() and (MODELS_DIR / p).is_dir() and p not in SKIP_DIRS):
            return p
    name = parts[-1].lower()
    for key, folder in (("vae", "vae"), ("lora", "loras"), ("upscal", "upscale_models"), ("text_enc", "text_encoders"),
                        ("t5", "text_encoders"), ("clip", "text_encoders"), ("controlnet", "controlnet"),
                        ("gguf", "unet"), ("transformer", "diffusion_models"), ("unet", "diffusion_models")):
        if key in name:
            return folder
    return None


def civitai_resolve(version: Optional[str], model: Optional[str]) -> dict:
    h = {**UA, **({"Authorization": f"Bearer {token('civitai')}"} if token("civitai") else {})}
    if not version and model:
        r = httpx.get(f"https://civitai.com/api/v1/models/{model}", headers=h, timeout=20)
        r.raise_for_status()
        vs = r.json().get("modelVersions") or []
        if not vs:
            raise ModelError("that Civitai model has no versions to download")
        version = str(vs[0]["id"])
    r = httpx.get(f"https://civitai.com/api/v1/model-versions/{version}", headers=h, timeout=20)
    if r.status_code == 404:
        raise ModelError("Civitai model version not found")
    r.raise_for_status()
    d = r.json()
    files = d.get("files") or []
    f = next((x for x in files if x.get("primary")), files[0] if files else None)
    if not f:
        raise ModelError("that Civitai version has no files")
    kind = (d.get("model") or {}).get("type", "")
    folder = {"Checkpoint": "checkpoints", "LORA": "loras", "LoCon": "loras", "DoRA": "loras", "TextualInversion": "embeddings",
              "VAE": "vae", "Controlnet": "controlnet", "Upscaler": "upscale_models"}.get(kind)
    if kind == "Checkpoint" and re.match(r"(?i)\s*(wan video|krea)", str(d.get("baseModel") or "")):
        folder = "diffusion_models"       # Civitai files these under checkpoints, but they are loaded as diffusion models
    return {"url": f"https://civitai.com/api/download/models/{version}", "filename": f.get("name"),
            "size": int((f.get("sizeKB") or 0) * 1024), "sha256": ((f.get("hashes") or {}).get("SHA256") or "").lower() or None,
            "folder": folder, "title": f"{(d.get('model') or {}).get('name', '')} {d.get('name', '')}".strip()}


def describe(text: str) -> dict:
    """What a pasted link would download, before anything starts."""
    src = parse_source(text)
    if src["kind"] == "hf_repo":
        return {"source": src, "tree": hf_tree(src["repo"], src["rev"], src["sub"])}
    if src["kind"] == "hf_file":
        size = sha = None
        try:
            r = httpx.head(f"{HF}/{src['repo']}/resolve/{quote(src['rev'], safe='')}/{quote(src['path'])}",
                           headers=_hf_headers(), timeout=20, follow_redirects=False)
            if r.status_code in (401, 403):
                gated = ""
                try:
                    gated = " It's a gated model: accept its licence on the model page with your account, then add a token." \
                        if hf_repo_info(src["repo"]).get("gated") else ""
                except Exception:  # noqa: BLE001
                    pass
                return {"source": src, "file": {"filename": Path(src["path"]).name, "folder": guess_folder(src["path"])},
                        "blocked": f"Hugging Face says no access (HTTP {r.status_code}).{gated}",
                        "repo_url": f"{HF}/{src['repo']}"}
            if r.status_code == 404:
                raise ModelError("that file isn't in the repo")
            size = int(r.headers.get("x-linked-size") or r.headers.get("content-length") or 0) or None
            etag = (r.headers.get("x-linked-etag") or "").strip('"')
            sha = etag if re.fullmatch(r"[0-9a-f]{64}", etag or "") else None
        except httpx.HTTPError as exc:
            raise ModelError(f"couldn't reach Hugging Face: {type(exc).__name__}")
        name = Path(src["path"]).name
        return {"source": src, "file": {"filename": name, "size": size, "sha256": sha, "folder": guess_folder(src["path"]),
                                        "installed": name in _installed_names()}}
    if src["kind"] == "civitai":
        try:
            c = civitai_resolve(src.get("version"), src.get("model"))
        except httpx.HTTPError as exc:
            raise ModelError(f"couldn't reach Civitai: {type(exc).__name__}")
        return {"source": {**src, "url": c["url"]}, "file": {**c, "installed": c["filename"] in _installed_names()}}
    name = Path(urlparse(src["url"]).path).name or "download.bin"
    return {"source": src, "file": {"filename": unquote(name), "folder": guess_folder(name)}}


# ================================================================== templates
def _comfy_get(path: str, timeout: float = 20):
    return httpx.get(f"{S.COMFY_URL}{path}", timeout=timeout)


def templates() -> list:
    """ComfyUI's bundled workflow templates (name, title, category)."""
    r = _comfy_get("/templates/index.json")
    if r.status_code != 200:
        raise ModelError(f"ComfyUI didn't return its template list (HTTP {r.status_code})")
    out = []
    for cat in r.json():
        for t in cat.get("templates", []):
            if t.get("name") and not t["name"].startswith("api_"):     # api_* = paid hosted models, nothing to download
                out.append({"name": t["name"], "title": t.get("title") or t["name"], "category": cat.get("title") or "",
                            "description": (t.get("description") or "")[:240], "api": bool(t.get("openSource") is False)})
    return out


def _walk_models(wf: dict) -> list:
    nodes = list(wf.get("nodes") or [])
    for sg in (wf.get("definitions") or {}).get("subgraphs") or []:
        nodes += sg.get("nodes") or []
    seen, out = set(), []
    for n in nodes:
        for m in (n.get("properties") or {}).get("models") or []:
            key = (m.get("name"), m.get("directory"))
            if m.get("name") and key not in seen:
                seen.add(key)
                out.append({"name": m["name"], "url": m.get("url"), "folder": m.get("directory")})
    return out


def template_models(name: str) -> dict:
    if not re.fullmatch(r"[\w.\-]{1,120}", name or ""):
        raise ModelError("bad template name")
    r = _comfy_get(f"/templates/{name}.json")
    if r.status_code != 200:
        raise ModelError(f"ComfyUI has no template {name}")
    models = _walk_models(r.json())
    have = _installed_paths()
    trees: dict = {}
    for m in models:
        hf = HF_FILE.match(m["url"] or "")
        if hf and hf["repo"] not in trees:
            try:
                trees[hf["repo"]] = {f["path"]: f for f in hf_tree(hf["repo"], hf["rev"])["files"]}
            except Exception:  # noqa: BLE001
                trees[hf["repo"]] = {}
        if hf:
            f = trees[hf["repo"]].get(unquote(hf["path"]))
            if f:
                m["size"], m["sha256"] = f["size"], f["sha256"]
    for m in models:
        m["installed"] = f"{m['folder']}/{m['name']}" in have or m["name"] in have["_names"]
        m.setdefault("size", None)
        if m["url"]:
            hf = HF_FILE.match(m["url"])
            if hf and not m["installed"]:
                try:
                    h = httpx.head(m["url"].split("?")[0], headers=_hf_headers(), timeout=15)
                    if h.status_code in (401, 403):
                        m["blocked"] = f"needs access: accept the licence at {HF}/{hf['repo']} and add a Hugging Face token"
                except httpx.HTTPError:
                    pass
    return {"template": name, "models": models}


def _installed_paths() -> dict:
    out: dict = {"_names": set()}
    if not available():
        return out
    root = MODELS_DIR.resolve()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        for fn in filenames:
            rel = str((Path(dirpath) / fn).relative_to(root)).replace(os.sep, "/")
            out[rel] = True
            out["_names"].add(fn)
    return out


# ================================================================== downloads
def _dl_file() -> Path:
    return S.STATE_DIR / "downloads.json"


def _persist():
    # 5.63.0: the write and the rename are under the lock too. The download thread (every 5 s) and the console's
    # actions wrote the same downloads.tmp at once; the loser's rename raised FileNotFoundError, which marked a
    # running download failed ("couldn't write the file") or answered the console with HTTP 500.
    with _lock:
        data = json.dumps(_items[-200:], indent=1)
        tmp = _dl_file().with_suffix(".tmp")
        tmp.write_text(data)
        tmp.replace(_dl_file())


def list_downloads() -> list:
    """Newest first. A finished download whose file is gone (deleted since) is marked missing: it can be fetched again."""
    with _lock:
        items = [dict(i) for i in reversed(_items)]
    if available():
        for i in items:
            if i["status"] == "done":
                try:
                    i["missing"] = not _abs(i["dest"]).exists()
                except ModelError:
                    i["missing"] = False
    return items


def add_download(link: str, folder: str, filename: Optional[str] = None, sha256: Optional[str] = None,
                 size: Optional[int] = None, subfolder: str = "", replace: bool = False) -> dict:
    """Queue a download. replace=True fetches a newer copy of an installed file: it is written beside the old one
    and swapped in only after it is complete and its checksum matches, so a failed update leaves the old file."""
    _require()
    src = parse_source(link)
    if src["kind"] == "hf_repo":
        raise ModelError("that's a whole repo: pick the files to download from the list")
    title = None
    source = None
    if src["kind"] == "hf_file":
        source = {"repo": src["repo"], "path": src["path"], "rev": src["rev"]}
        url = f"{HF}/{src['repo']}/resolve/{quote(src['rev'], safe='')}/{quote(src['path'])}"
        filename = filename or Path(src["path"]).name
        auth = "hf"
        if not sha256 or not size:
            try:
                h = httpx.head(url, headers=_hf_headers(), timeout=20)
                for _ in range(3):              # a renamed repo answers 307 to its new name (still on huggingface.co)
                    loc = h.headers.get("location", "")
                    if h.status_code not in (301, 307, 308) or not loc:
                        break
                    url = loc if loc.startswith("http") else HF + loc
                    h = httpx.head(url, headers=_hf_headers(), timeout=20)
            except httpx.HTTPError as exc:
                raise ModelError(f"couldn't reach Hugging Face: {type(exc).__name__}")
            if h.status_code in (401, 403):
                raise ModelError(f"no access to {src['repo']}: accept its licence on {HF}/{src['repo']} with your "
                                 "account, then add a Hugging Face token under Tokens")
            if h.status_code == 404:
                raise ModelError(f"{src['path']} isn't in {src['repo']}")
            size = size or int(h.headers.get("x-linked-size") or h.headers.get("content-length") or 0) or None
            sha256 = sha256 or (h.headers.get("x-linked-etag") or "").strip('"')
    elif src["kind"] == "civitai":
        c = civitai_resolve(src.get("version"), src.get("model"))
        url, filename = c["url"], filename or c["filename"]
        sha256, size, title = sha256 or c["sha256"], size or c["size"], c["title"]
        auth = "civitai"
    else:
        url = src["url"]
        filename = filename or unquote(Path(urlparse(url).path).name)
        auth = None
    if not filename:
        raise ModelError("no file name; type one")
    if not re.fullmatch(r"[\w.+\-\[\]() ,=@]{1,200}", filename) or filename.startswith("."):
        raise ModelError(f"unsupported file name {filename!r}")
    folder = safe_rel(folder or "")
    dest = safe_rel("/".join(x for x in (folder, safe_rel(subfolder) if subfolder else "", filename) if x))
    with _lock:
        for i in _items:
            if i["dest"] == dest and i["status"] in ("queued", "downloading", "checking"):
                raise ModelError(f"{dest} is already being downloaded")
    if _abs(dest).exists() and not replace:
        raise ModelError(f"{dest} is already installed; delete it first to download it again")
    if replace and not _abs(dest).exists():
        replace = False
    if replace and not (sha256 and re.fullmatch(r"[0-9a-fA-F]{64}", sha256)):
        raise ModelError(f"no checksum for the new copy of {filename}: it won't replace a working file without one")
    if size:
        free = shutil.disk_usage(MODELS_DIR).free
        if size > free - FREE_MARGIN:
            raise ModelError(f"not enough space: needs {size / 1e9:.1f} GB, {free / 1e9:.1f} GB free")
    item = {"id": uuid.uuid4().hex[:10], "url": url, "auth": auth, "dest": dest, "filename": filename,
            "title": title or filename, "size": size or None, "done": 0,
            "sha256": sha256.lower() if re.fullmatch(r"[0-9a-fA-F]{64}", sha256 or "") else None,
            "status": "queued", "error": None, "created": _now(), "started": None, "finished": None, "speed": None,
            "source": source, "replace": bool(replace),
            "warning": "This file type can contain code. Prefer .safetensors when the model offers it."
            if filename.lower().endswith(UNSAFE_EXT) else None}
    with _lock:
        _items.append(item)
    _persist()
    _wake.set()
    log.info("model download queued: %s -> %s", item["title"], dest)
    return dict(item)


def cancel_download(did: str) -> dict:
    with _lock:
        it = next((i for i in _items if i["id"] == did), None)
        if not it:
            raise ModelError("download not found")
        if it["status"] == "queued":
            it.update(status="cancelled", finished=_now())
        elif it["status"] in ("downloading", "checking"):
            _cancel.add(did)
        else:
            raise ModelError(f"download is already {it['status']}")
    _persist()
    return dict(it)


def retry_download(did: str) -> dict:
    with _lock:
        it = next((i for i in _items if i["id"] == did), None)
        gone = bool(it) and it["status"] == "done" and not _abs(it["dest"]).exists()
        if not it or (it["status"] not in ("failed", "cancelled") and not gone):
            raise ModelError("only a failed, cancelled or since-deleted download can be fetched again")
        if gone:                                        # finished once, file deleted since: fetch it again from the start
            it.update(done=0, replace=False, started=None)
        it.update(status="queued", error=None, finished=None)
    _persist()
    _wake.set()
    return dict(it)


def _drop_partial(it) -> int:
    """Delete what a stopped download left behind. Returns the bytes freed."""
    if it["status"] not in ("failed", "cancelled"):
        return 0
    try:
        part = _part(it)
        size = part.stat().st_size if part.is_file() else 0
        part.unlink(missing_ok=True)
        return size
    except (OSError, ModelError):
        return 0


def clear_downloads() -> dict:
    """Empty the list of everything that is not running or waiting. Stopped downloads lose their partial files too:
    without their entry there is nothing left to continue them from."""
    with _lock:
        keep = [i for i in _items if i["status"] in ("queued", "downloading", "checking")]
        gone = [i for i in _items if i not in keep]
        freed = sum(_drop_partial(i) for i in gone)
        _items[:] = keep
    _persist()
    return {"cleared": len(gone), "freed": freed}


def remove_download(did: str) -> dict:
    """Take one finished, failed or cancelled download off the list. A stopped one's partial file is deleted;
    a finished one's file stays (delete that under Installed)."""
    with _lock:
        it = next((i for i in _items if i["id"] == did), None)
        if not it:
            raise ModelError("download not found")
        if it["status"] in ("queued", "downloading", "checking"):
            raise ModelError("stop the download first")
        freed = _drop_partial(it)
        _items.remove(it)
    _persist()
    return {"removed": did, "freed": freed}


def _part(it) -> Path:
    return _abs(it["dest"] + ".part")


def _headers_for(it) -> dict:
    h = dict(UA)
    tok = token(it["auth"]) if it["auth"] else None
    if tok:
        h["Authorization"] = f"Bearer {tok}"
    return h


def _fail(it, msg):
    with _lock:
        it.update(status="failed", error=msg, finished=_now(), speed=None)
    log.warning("model download failed: %s: %s", it["dest"], msg)


def _run(it):
    dest, part = _abs(it["dest"]), _part(it)
    dest.parent.mkdir(parents=True, exist_ok=True)
    have = part.stat().st_size if part.exists() else 0
    headers = _headers_for(it)
    if have:
        headers["Range"] = f"bytes={have}-"
    with _lock:
        it.update(status="downloading", started=it["started"] or _now(), done=have, error=None)
    t0, last_t, last_b = time.time(), time.time(), have
    with httpx.Client(timeout=httpx.Timeout(60, read=120), follow_redirects=True) as c:
        # httpx drops the Authorization header when a redirect leaves the site (the CDN never sees the token)
        with c.stream("GET", it["url"], headers=headers) as r:
            if r.status_code in (401, 403):
                hint = {"hf": " Accept the model's licence on its Hugging Face page and add a Hugging Face token under Tokens.",
                        "civitai": " Add a Civitai API key under Tokens."}.get(it["auth"], "")
                return _fail(it, f"access refused (HTTP {r.status_code}).{hint}")
            if r.status_code == 416 and have:
                pass                                   # already complete
            elif r.status_code not in (200, 206):
                return _fail(it, f"the site answered HTTP {r.status_code}")
            else:
                if have and r.status_code == 200:
                    have = 0                           # no resume support: start over
                total = r.headers.get("content-range", "").rpartition("/")[2]
                total = int(total) if total.isdigit() else (int(r.headers.get("content-length") or 0) + have) or None
                with _lock:
                    it["size"] = total or it["size"]
                    if total and not have:
                        free = shutil.disk_usage(MODELS_DIR).free
                        if total > free - FREE_MARGIN:
                            raise ModelError(f"not enough space: needs {total / 1e9:.1f} GB, {free / 1e9:.1f} GB free")
                with open(part, "ab" if have else "wb") as fh:
                    for chunk in r.iter_bytes(1 << 20):
                        if it["id"] in _cancel:
                            with _lock:
                                _cancel.discard(it["id"])
                                it.update(status="cancelled", finished=_now(), speed=None)
                            log.info("model download cancelled: %s (partial file kept for resume)", it["dest"])
                            return
                        fh.write(chunk)
                        have += len(chunk)
                        now = time.time()
                        if now - last_t >= 1:
                            with _lock:
                                it.update(done=have, speed=int((have - last_b) / (now - last_t)))
                            last_t, last_b = now, have
                        if now - t0 > 5:
                            t0 = now
                            _persist()
    size = part.stat().st_size
    if it["size"] and size != it["size"]:
        return _fail(it, f"download ended early ({size} of {it['size']} bytes); press retry to continue")
    if it["sha256"]:
        with _lock:
            it.update(status="checking", done=size, speed=None)
        h = hashlib.sha256()
        with open(part, "rb") as fh:
            for chunk in iter(lambda: fh.read(8 << 20), b""):
                if it["id"] in _cancel:
                    with _lock:
                        _cancel.discard(it["id"])
                        it.update(status="cancelled", finished=_now())
                    return
                h.update(chunk)
        if h.hexdigest() != it["sha256"]:
            part.unlink(missing_ok=True)
            return _fail(it, "the file didn't match its checksum and was removed; press retry")
    os.replace(part, dest)
    with _lock:
        it.update(status="done", done=size, size=size, finished=_now(), speed=None)
    _record_source(it, size)
    log.info("model %s: %s (%.2f GB)", "updated" if it.get("replace") else "downloaded", it["dest"], size / 1e9)
    if it.get("replace"):
        hook = getattr(sys.modules.get("requirements"), "on_replaced", None)
        if hook:
            try:
                hook(it["dest"])
            except Exception:  # noqa: BLE001
                log.exception("after-update step failed for %s", it["dest"])


# ================================================================== where installed files came from
_src_lock = threading.Lock()


def _src_file() -> Path:
    return S.STATE_DIR / "model_sources.json"


def source_records() -> dict:
    """dest -> {repo, path, sha256, size, at} for files this console downloaded (used by the update check)."""
    try:
        return json.loads(_src_file().read_text())
    except (OSError, ValueError):
        return {}


def _record_source(it, size: int) -> None:
    with _src_lock:
        recs = source_records()
        recs[it["dest"]] = {"url": it["url"], "source": it.get("source"), "sha256": it.get("sha256"), "size": size,
                            "at": _now()}
        tmp = _src_file().with_suffix(".tmp")
        tmp.write_text(json.dumps(recs, indent=1))
        tmp.replace(_src_file())


def _loop():
    while True:
        _wake.wait(5)
        _wake.clear()
        while True:
            with _lock:
                it = next((i for i in _items if i["status"] == "queued"), None)
            if not it:
                break
            try:
                _run(it)
            except ModelError as exc:
                _fail(it, str(exc))
            except httpx.HTTPError as exc:
                _fail(it, f"connection problem: {type(exc).__name__}; press retry to continue where it stopped")
            except OSError as exc:
                _fail(it, f"couldn't write the file: {exc.strerror or exc}")
            except Exception as exc:  # noqa: BLE001
                log.exception("model download crashed")
                _fail(it, f"{type(exc).__name__}: {exc}")
            _persist()


def init(server) -> None:
    """Load the download list (unfinished downloads resume) and start the download worker."""
    global S, _worker
    S = server
    try:
        data = json.loads(_dl_file().read_text())
    except (OSError, ValueError):
        data = []
    for i in data:
        if i.get("status") in ("downloading", "checking"):
            i["status"] = "queued"
    with _lock:
        _items[:] = data
    if _worker is None:
        _worker = threading.Thread(target=_loop, name="model-downloads", daemon=True)
        _worker.start()
    if any(i["status"] == "queued" for i in data):
        _wake.set()
