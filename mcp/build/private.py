"""
Private libraries: a third library type for work that stays in the console, and two console-only tools that run the
image and video models you install yourself.

What "private" means here
  * the library, its jobs and its files are never listed or reachable over MCP (chat clients don't know it exists)
  * the console leaves its jobs and files out of every list unless it is the selected library
  * an optional PIN locks all private libraries: without it the console shows that they exist and nothing else, and
    /files refuses their files. The PIN is an access lock in this server, not encryption: the files are ordinary
    files in the output folder on disk.
  * prompts go to the model as written (no rewriting by the prompt LLM unless asked for)

Tools (console only unless chat access is switched on, see below)
  private_image  an SDXL-class checkpoint (any .safetensors in ComfyUI's checkpoints folder), Chroma or Anima, with
                 LoRAs, and optionally a reference picture (image-to-image)
  private_video  a fine-tune of LTX-2.5 picked by file name, on the server's LTX-2.5 graph (picture + sound),
                 text-to-video or image-to-video

Reference pictures
  The private tools take pictures from two places only: results made in a private library, and the library's saved
  references. A reference is added on the console's References page with a confirmation that it shows the user or an
  adult who agreed to this use; the confirmation is stored with the file. Raw uploads and links are not accepted.

Presets
  A preset is a named model with its settings (engine, file, LoRAs, steps, CFG, sampler, scheduler, quality tags,
  negative prompt) and a line saying what it is good at. Picking one fills everything in. Over MCP the preset is the
  only model choice a chat model gets: it picks by the descriptions.

Chat access (off by default)
  A switch on the console's Private page. While it is on, MCP clients see the private libraries, their jobs and the
  two private tools like any other, and /files serves their files to anyone with the link, as for other libraries.
  The console keeps leaving them out of its lists unless selected, and a PIN keeps locking the console's own pages.

State
  STATE_DIR/secrets/private_pin.json     PBKDF2 hash of the PIN (mode 600)
  STATE_DIR/private/settings.json        {"chat": true|false}
  STATE_DIR/private/presets.json         the presets
  STATE_DIR/private/<library>/refs/      <key>.<ext> + <key>.json per saved reference
"""
from __future__ import annotations

import hashlib
import hmac
import sys
import json
import logging
import math
import os
import re
import secrets
import shutil
import time
from pathlib import Path
from typing import Literal, Optional

log = logging.getLogger("media-mcp.private")

S = None                                   # the server module
PRIVATE_TOOLS = ("private_image", "private_video")
WEIGHTS = (".safetensors", ".sft", ".gguf", ".ckpt")
SAMPLERS = ("euler", "euler_ancestral", "er_sde", "dpmpp_2m", "dpmpp_2m_sde", "dpmpp_2m_sde_gpu", "dpmpp_sde",
            "dpmpp_3m_sde", "ddim", "uni_pc", "res_multistep", "lcm")
SCHEDULERS = ("normal", "karras", "simple", "sgm_uniform", "beta", "exponential", "ddim_uniform")
ENGINE_DEFAULTS = {
    # steps, cfg, sampler, scheduler, size multiple
    "checkpoint": (28, 5.5, "euler_ancestral", "normal", 64),
    "chroma": (26, 3.8, "euler", "beta", 16),
    "anima": (30, 4.0, "er_sde", "simple", 16),
}
ENGINE_TITLES = {"checkpoint": "Checkpoint", "chroma": "Chroma", "anima": "Anima"}
# over MCP a chat model picks a preset; the settings a preset carries are left out of the listing
MCP_KEEP = {
    "private_image": ("prompt", "library", "preset", "negative_prompt", "reference", "aspect_ratio", "variations", "seed", "name"),
    "private_video": ("prompt", "library", "preset", "image", "duration_seconds", "resolution", "seed", "name"),
}
CONSENT_TEXT = "This picture shows me, or an adult who has agreed to this use."
REF_MAX_MB = 30
PIN_ITERATIONS = 200_000


# ================================================================== PIN
def _pin_file() -> Path:
    return S.STATE_DIR / "secrets" / "private_pin.json"


def _pin_rec() -> Optional[dict]:
    try:
        rec = json.loads(_pin_file().read_text())
        return rec if rec.get("hash") and rec.get("salt") else None
    except (OSError, json.JSONDecodeError, AttributeError):
        return None


def pin_set() -> bool:
    return _pin_rec() is not None


def pin_fingerprint() -> str:
    """Changes whenever the PIN does (the console signs its unlock cookie with it, so a new PIN locks everyone out)."""
    rec = _pin_rec()
    return rec["hash"] if rec else ""


def _hash(pin: str, salt: bytes, iterations: int) -> str:
    return hashlib.pbkdf2_hmac("sha256", pin.encode(), salt, iterations).hex()


def check_pin(pin: str) -> bool:
    rec = _pin_rec()
    if not rec:
        return True
    good = _hash(str(pin or ""), bytes.fromhex(rec["salt"]), int(rec.get("iterations") or PIN_ITERATIONS))
    return hmac.compare_digest(good, rec["hash"])


def change_pin(new: Optional[str], current: Optional[str] = None) -> dict:
    """Set, change or (new empty) remove the PIN. Changing or removing needs the current one."""
    if pin_set() and not check_pin(current or ""):
        raise ValueError("the current PIN is wrong")
    new = (new or "").strip()
    f = _pin_file()
    if not new:
        f.unlink(missing_ok=True)
        return {"pin": False}
    if not 4 <= len(new) <= 64:
        raise ValueError("the PIN must be 4 to 64 characters")
    salt = secrets.token_bytes(16)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps({"salt": salt.hex(), "iterations": PIN_ITERATIONS, "hash": _hash(new, salt, PIN_ITERATIONS)}))
    os.chmod(tmp, 0o600)
    tmp.replace(f)
    return {"pin": True}


# ================================================================== chat access
def _settings_file() -> Path:
    return S.STATE_DIR / "private" / "settings.json"


_settings_cache: dict = {"t": 0.0, "v": {}}


def settings() -> dict:
    if time.time() - _settings_cache["t"] > 3:
        try:
            v = json.loads(_settings_file().read_text())
        except (OSError, json.JSONDecodeError):
            v = {}
        _settings_cache.update(t=time.time(), v=v if isinstance(v, dict) else {})
    return _settings_cache["v"]


def chat_on() -> bool:
    return bool(settings().get("chat"))


def set_chat(on: bool) -> dict:
    cur = dict(settings(), chat=bool(on))
    f = _settings_file()
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(cur))
    _settings_cache.update(t=time.time(), v=cur)
    refresh_listing()
    log.info("private libraries: chat access %s", "on" if on else "off")
    return {"chat": bool(on)}


# ================================================================== presets
PRESET_KINDS = ("image", "video")
PROMPT_STYLES = {"tags": "write comma-separated tags", "sentences": "write a plain description", "either": "tags or sentences"}


def _presets_file() -> Path:
    return S.STATE_DIR / "private" / "presets.json"


def presets(kind: Optional[str] = None) -> list[dict]:
    try:
        items = json.loads(_presets_file().read_text())
    except (OSError, json.JSONDecodeError):
        items = []
    items = [p for p in items if isinstance(p, dict) and p.get("name")]
    return [p for p in items if kind is None or p.get("kind") == kind]


def preset(name: str, kind: Optional[str] = None) -> Optional[dict]:
    key = (name or "").strip().lower()
    return next((p for p in presets(kind) if p["name"] == key), None)


def _num(rec: dict, key: str, lo: float, hi: float, whole: bool = False):
    v = rec.get(key)
    if v in (None, ""):
        return None
    v = S._check_range(key, v, lo, hi)
    return int(v) if whole else round(v, 2)


def save_preset(rec: dict) -> dict:
    """Create or replace a preset (rec['name'] is the key)."""
    name = (str(rec.get("name") or "")).strip().lower()
    if not re.fullmatch(r"[a-z][a-z0-9_-]{1,31}", name):
        raise ValueError("preset names are 2-32 characters: lower-case letters, digits, - and _, starting with a letter")
    kind = rec.get("kind") or "image"
    if kind not in PRESET_KINDS:
        raise ValueError('kind must be "image" or "video"')
    model = str(rec.get("model") or "").strip()
    if not model:
        raise ValueError("a preset needs its model file")
    out = {"name": name, "kind": kind, "model": model,
           "description": str(rec.get("description") or "").strip()[:200],
           "negative": str(rec.get("negative") or "").strip()[:2000] or None,
           "text_encoder": str(rec.get("text_encoder") or "").strip() or None,
           "cfg": _num(rec, "cfg", 0, 20)}
    if kind == "image":
        engine = rec.get("engine") or "checkpoint"
        if engine not in ENGINE_DEFAULTS:
            raise ValueError("engine must be one of: " + ", ".join(ENGINE_DEFAULTS))
        style = rec.get("prompt_style") or "either"
        if style not in PROMPT_STYLES:
            raise ValueError("prompt_style must be tags, sentences or either")
        loras = rec.get("loras") or []
        if isinstance(loras, str):
            loras = [x.strip() for x in re.split(r"[\n,]", loras) if x.strip()]
        loras = [f"{n}:{st:g}" for n, st in _loras(loras, model_files("loras"))]   # checked, with full file names
        aspect = str(rec.get("aspect_ratio") or "").strip() or None
        if aspect and aspect not in S.ASPECTS:
            raise ValueError(f"aspect_ratio must be one of: {', '.join(S.ASPECTS)}")
        for k in ("sampler", "scheduler"):
            if rec.get(k) and not re.fullmatch(r"[a-z0-9_]{2,40}", str(rec[k]).strip()):
                raise ValueError(f"{k} is a ComfyUI name such as euler_ancestral or karras")
        out.update(engine=engine, prompt_style=style, loras=[str(x).strip() for x in loras][:8],
                   prefix=str(rec.get("prefix") or "").strip()[:300] or None,
                   steps=_num(rec, "steps", 1, 80, True), sampler=str(rec.get("sampler") or "").strip() or None,
                   scheduler=str(rec.get("scheduler") or "").strip() or None,
                   clip_skip=_num(rec, "clip_skip", 1, 3, True), v_prediction=bool(rec.get("v_prediction")),
                   vae=str(rec.get("vae") or "").strip() or None, aspect_ratio=aspect,
                   megapixels=_num(rec, "megapixels", 0.5, 2.0))
    else:
        out["cfg"] = _num(rec, "cfg", 1, 5)
    out = {k: v for k, v in out.items() if v not in (None, "", [])}
    out["updated"] = S.now()
    items = [p for p in presets() if p["name"] != name]
    if rec.get("default"):                         # one default per kind: used when a call names no preset and no model
        out["default"] = True
        for p in items:
            if p.get("kind") == kind:
                p.pop("default", None)
    items.append(out)
    if len(items) > 40:
        raise ValueError("at most 40 presets")
    f = _presets_file()
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(sorted(items, key=lambda p: (p["kind"], p["name"])), indent=1))
    tmp.replace(f)
    refresh_listing()
    return out


def delete_preset(name: str) -> dict:
    items = presets()
    if not any(p["name"] == name for p in items):
        raise ValueError("no such preset")
    _presets_file().write_text(json.dumps([p for p in items if p["name"] != name], indent=1))
    refresh_listing()
    return {"ok": True}


# Starting settings for model families, recognised by file name (first match wins). They are the makers' published
# defaults; every suggestion can be edited before and after it is saved.
_TAG_NEG = "worst quality, low quality, lowres, bad anatomy, bad hands, signature, watermark"
CHECKPOINT_HINTS = (
    (("noob",), "noobai", "anime and illustration (NoobAI), tag prompts",
     dict(prompt_style="tags", steps=28, cfg=5.5, sampler="euler_ancestral", scheduler="normal",
          prefix="masterpiece, best quality, newest, absurdres, highres",
          negative="worst quality, old, early, low quality, lowres, signature, username, logo, bad hands, mutated hands")),
    (("illustrious", "ilxl", "waiillustrious", "wai-"), "illustrious", "anime and illustration (Illustrious), tag prompts",
     dict(prompt_style="tags", steps=28, cfg=5.5, sampler="euler_ancestral", scheduler="normal",
          prefix="masterpiece, best quality, amazing quality", negative=_TAG_NEG)),
    (("pony",), "pony", "stylised characters (Pony), tag prompts",
     dict(prompt_style="tags", steps=25, cfg=6, sampler="euler_ancestral", scheduler="normal", clip_skip=2,
          prefix="score_9, score_8_up, score_7_up", negative="score_6, score_5, score_4, " + _TAG_NEG)),
    (("biglove", "big_love", "big-love"), "photo", "realistic photos of people",
     dict(prompt_style="either", steps=8, cfg=1, sampler="lcm", scheduler="exponential", clip_skip=2,
          aspect_ratio="2:3", megapixels=1.5, _lora="dmd2")),
    (("cyberrealistic",), "cyber", "realistic photos, plain sentences (CyberRealistic)",
     dict(prompt_style="sentences", steps=30, cfg=4, sampler="dpmpp_2m_sde", scheduler="karras")),
    (("juggernaut",), "juggernaut", "realistic and cinematic pictures, plain sentences (Juggernaut)",
     dict(prompt_style="sentences", steps=32, cfg=4.5, sampler="dpmpp_2m_sde", scheduler="karras")),
    (("realvis",), "realvis", "realistic portraits, plain sentences (RealVisXL)",
     dict(prompt_style="sentences", steps=30, cfg=4.5, sampler="dpmpp_2m_sde", scheduler="karras")),
    (("epicrealism",), "epicrealism", "natural-looking photos, plain sentences (epiCRealism)",
     dict(prompt_style="sentences", steps=28, cfg=5, sampler="dpmpp_2m_sde", scheduler="karras")),
)


def suggest_presets() -> list[dict]:
    """Presets proposed for the installed model files that don't have one yet (nothing is saved here)."""
    have = presets()
    used_models = {p["model"] for p in have}
    names = {p["name"] for p in have}
    out: list[dict] = []

    def add(base: str, rec: dict) -> None:
        name, n = base, 2
        while name in names:
            name, n = f"{base}{n}", n + 1
        names.add(name)
        out.append({"name": name, **rec})

    loras = model_files("loras")
    for f in model_files("checkpoints"):
        if f in used_models:
            continue
        low = Path(f).stem.lower().replace(" ", "")
        hit = next((h for h in CHECKPOINT_HINTS if any(k in low for k in h[0])), None)
        if hit:
            rec = dict(hit[3])
            want = rec.pop("_lora", None)
            note = ""
            if want:
                lora = next((x for x in loras if want in x.lower()), None)
                if lora:
                    rec["loras"] = [f"{lora}:1"]
                else:
                    note = f"This model's fast settings need the {want.upper()} LoRA, which isn't in models/loras yet."
            if "vpred" in low or "v-pred" in low or "v_pred" in low:
                rec["v_prediction"] = True
            add(hit[1], {"kind": "image", "engine": "checkpoint", "model": f, "description": hit[2], **rec, **({"note": note} if note else {})})
        else:
            add(S.slug(Path(f).stem, "model")[:20].strip("_") or "model",
                {"kind": "image", "engine": "checkpoint", "model": f, "description": f"{Path(f).stem} (say what it is for)",
                 "note": "Not a file name I recognise: engine defaults. Check the model's page for its settings."})
    for f in model_files("diffusion_models", "unet"):
        if f in used_models:
            continue
        low = Path(f).name.lower()
        if "anima" in low:
            turbo = "turbo" in low
            add("anime_fast" if turbo else "anime", {
                "kind": "image", "engine": "anima", "model": f, "prompt_style": "tags",
                "description": "anime and illustration (Anima" + (" Turbo, fast)" if turbo else ")") + ", tag prompts",
                "prefix": "masterpiece, best quality", "negative": "worst quality, low quality, blurry, jpeg artifacts",
                **(dict(steps=10, cfg=1, sampler="euler", scheduler="simple") if turbo else {})})
        elif "chroma" in low:
            add("chroma", {"kind": "image", "engine": "chroma", "model": f, "prompt_style": "sentences",
                           "description": "any style or photo from a plain description (Chroma)"})
    stock = ""
    try:
        stock = json.loads((S.WORKFLOW_DIR / S.LTX25_FILE).read_text())["398:387"]["inputs"]["clip_name"]
    except Exception:  # noqa: BLE001
        pass
    encoders = [e for e in model_files("text_encoders", "clip") if "gemma" in e.lower() and "ltx" in e.lower() and Path(e).name != stock]
    for f in ltx_finetunes():
        if f in used_models:
            continue
        rec = {"kind": "video", "model": f, "description": "video with sound, text or a start picture", "cfg": 1}
        if len(encoders) == 1:
            rec["text_encoder"] = encoders[0]
        add("clip", rec)
    return out


def _use_preset(name: Optional[str], kind: str, model_given: bool) -> dict:
    """The preset a call runs with: the named one, or (when neither a preset nor a model was given) the first one."""
    if name:
        p = preset(name, kind)
        if not p:
            have = ", ".join(x["name"] for x in presets(kind)) or "none saved yet"
            raise ValueError(f"preset: no {kind} preset called {name} (presets: {have})")
        return p
    if not model_given:
        have = presets(kind)
        if have:
            return next((p for p in have if p.get("default")), have[0])
    return {}


def refresh_listing() -> None:
    """Bring what the tool listings say up to date: the preset choices, and what MCP clients may see."""
    mc = sys.modules.get("mcp_compat")
    if mc is None or S is None:
        return
    try:
        mc.set_libraries(S)
    except Exception as exc:  # noqa: BLE001
        log.warning("could not refresh the tool listing: %s", exc)
        return
    priv = sorted(S.private_names())
    for tool in S.mcp._tool_manager.list_tools():
        if tool.name not in PRIVATE_TOOLS:
            continue
        kind = "image" if tool.name == "private_image" else "video"
        ps = presets(kind)
        names = [p["name"] for p in ps]
        text = "; ".join(f'"{p["name"]}": {p.get("description") or p["model"]}'
                         + (f' ({PROMPT_STYLES[p.get("prompt_style", "either")]})' if kind == "image" else "") for p in ps)
        full = mc.FULL_SCHEMAS.get(tool.name, {}).get("properties", {})
        if "preset" in full:
            full["preset"] = {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None, "x-presets": names,
                              "description": "A saved model with its settings. " + (text or "None saved yet: add them on the Private page.")}
        if "library" in full:
            full["library"]["x-libraries"] = priv
        props = (tool.parameters or {}).get("properties", {})
        for k in [k for k in props if k not in MCP_KEEP[tool.name]]:
            props.pop(k)
        if "preset" in props:
            props["preset"] = {"type": "string", "description": text or "None saved yet (the user adds presets in the console)."}
            if names:
                props["preset"]["enum"] = names
        if "library" in props:
            props["library"] = {"type": "string", **({"enum": priv} if priv else {})}
        for key, short in (("prompt", None), ("variations", "1-4."), ("seed", None), ("name", None), ("duration_seconds", "2-10."),
                           ("resolution", None), ("negative_prompt", None),
                           ("reference", "Start picture: ref:<name> or a private-library job id."),
                           ("image", "First frame: ref:<name> or a private-library job id."),
                           ("aspect_ratio", "1:1, 2:3 (default), 3:2, 9:16, 16:9...")):
            if key in props:
                props[key].pop("description", None)
                if short:
                    props[key]["description"] = short
        tool.description = MCP_DOC[tool.name]


# ================================================================== installed model files
def _models_dir() -> Optional[Path]:
    mm = getattr(S, "model_manager", None)
    d = getattr(mm, "MODELS_DIR", None) if mm else Path(os.environ.get("COMFY_MODELS_DIR", "/comfy-models"))
    return d if d and Path(d).is_dir() else None


def model_files(*folders: str) -> list[str]:
    """Weight files in ComfyUI's model folders, named the way ComfyUI's loaders list them (sub/dir/file.ext)."""
    root = _models_dir()
    out: set[str] = set()
    if not root:
        return []
    for folder in folders:
        base = root / folder
        if not base.is_dir():
            continue
        for d, dirs, files in os.walk(base, followlinks=True):
            dirs[:] = [x for x in dirs if not x.startswith(".") and x != "__pycache__"]
            for n in files:
                if n.lower().endswith(WEIGHTS):
                    out.add((Path(d) / n).relative_to(base).as_posix())
    return sorted(out, key=str.lower)


def _pick(label: str, want: Optional[str], have: list[str], what: str, folder: str) -> str:
    """The installed file the user means: exact name, or a unique match without folder / extension / case."""
    want = (want or "").strip()
    if not _models_dir():                         # models folder not mounted: trust the name, ComfyUI will check it
        if not want:
            raise ValueError(f"{label} is required: the file name of {what} in ComfyUI's {folder} folder")
        return want
    if not want:
        if len(have) == 1:
            return have[0]
        if not have:
            raise ValueError(f"no {what} is installed. Put one in ComfyUI's models/{folder} folder (the console's "
                             f"Models page can download it).")
        raise ValueError(f"{label} is required. Installed: {', '.join(have[:30])}")
    if want in have:
        return want
    key = Path(want).stem.lower()
    hits = [h for h in have if Path(h).stem.lower() == key or h.lower() == want.lower()]
    if len(hits) != 1:
        hits = [h for h in have if key in h.lower()]
    if len(hits) == 1:
        return hits[0]
    if hits:
        raise ValueError(f"{label}: '{want}' matches several files: {', '.join(hits[:10])}")
    raise ValueError(f"{label}: '{want}' is not in ComfyUI's models/{folder} folder. Installed: {', '.join(have[:30]) or 'nothing'}")


def ltx_finetunes() -> list[str]:
    """LTX model files that are not the stock ones the built-in engines load."""
    return [f for f in model_files("diffusion_models", "unet")
            if "ltx" in f.lower() and not Path(f).name.startswith(("ltx-2.5", "ltx-2.3"))]


# ================================================================== saved references
def _refs_dir(library: str) -> Path:
    return S.STATE_DIR / "private" / library / "refs"


def list_refs(library: str) -> list[dict]:
    out = []
    d = _refs_dir(library)
    if d.is_dir():
        for meta in sorted(d.glob("*.json")):
            try:
                rec = json.loads(meta.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            f = d / str(rec.get("file") or "")
            if f.is_file():
                out.append({"key": meta.stem, "name": rec.get("name") or meta.stem, "ref": f"ref:{meta.stem}",
                            "added": rec.get("added"), "size": f.stat().st_size, "library": library})
    return out


def ref_path(library: str, key: str) -> Optional[Path]:
    if not re.fullmatch(r"[a-z0-9_]{1,40}", key or ""):
        return None
    try:
        rec = json.loads((_refs_dir(library) / f"{key}.json").read_text())
    except (OSError, json.JSONDecodeError):
        return None
    f = _refs_dir(library) / str(rec.get("file") or "")
    return f if f.is_file() else None


def save_ref(library: str, name: str, data: bytes, filename: str = "", content_type: str = "", confirmed: bool = False) -> dict:
    if not S.is_private(library):
        raise ValueError("references belong to a private library")
    if not confirmed:
        raise ValueError("tick the confirmation first: " + CONSENT_TEXT)
    if not data:
        raise ValueError("the file is empty")
    if len(data) > REF_MAX_MB * 1024 * 1024:
        raise ValueError(f"reference pictures can be at most {REF_MAX_MB} MB")
    ext = S._ext_for("image", filename or "ref.png", content_type)
    if Path(filename or "").suffix.lower() not in S.MEDIA_EXT["image"] and not (content_type or "").startswith("image/"):
        raise ValueError("a reference must be a picture (png, jpg, webp)")
    d = _refs_dir(library)
    d.mkdir(parents=True, exist_ok=True)
    base = S.slug(name or Path(filename or "reference").stem, "reference")[:32]
    key, n = base, 2
    while (d / f"{key}.json").exists():
        key, n = f"{base}_{n}", n + 1
    f = d / f"{key}{ext}"
    f.write_bytes(data)
    info = S._probe(f)
    if not info.get("width"):
        f.unlink(missing_ok=True)
        raise ValueError("that file could not be read as a picture")
    rec = {"name": (name or key).strip()[:60], "file": f.name, "added": S.now(), "confirmed": CONSENT_TEXT,
           "size": [info.get("width"), info.get("height")]}
    (d / f"{key}.json").write_text(json.dumps(rec, indent=1))
    return {"key": key, "ref": f"ref:{key}", **rec}


def delete_ref(library: str, key: str) -> dict:
    f = ref_path(library, key)
    if not f:
        raise ValueError("no such reference")
    f.unlink(missing_ok=True)
    (_refs_dir(library) / f"{key}.json").unlink(missing_ok=True)
    return {"ok": True}


def forget_library(library: str) -> None:
    shutil.rmtree(S.STATE_DIR / "private" / library, ignore_errors=True)


def _reference(ref: Optional[str], library: str, label: str) -> str:
    """A reference picture for a private tool: 'ref:<key>' (saved reference of this library) or a finished job made
    in a private library. Anything else has to be added as a reference first."""
    ref = (ref or "").strip()
    if ref.startswith("ref:"):
        f = ref_path(library, ref[4:].strip().lower())
        if not f:
            names = ", ".join(r["ref"] for r in list_refs(library)) or "none yet"
            raise ValueError(f"{label}: no saved reference {ref} in {library} (saved: {names})")
        return str(f)
    m = re.fullmatch(r"([0-9a-f]{12})(?:#(\d+))?", ref)
    if m:
        job = S._get(m[1])
        if not job or not S.is_private(job.get("library")):
            raise ValueError(f"{label}: {m[1]} is not a job from a private library. Results from other libraries, "
                             "uploads and links are added on the References page first.")
        return S._media(ref, "image", label)
    raise ValueError(f"{label}: use a saved reference (ref:name, from the References page) or the id of a job made "
                     "in a private library.")


# ================================================================== graphs
def _size(aspect: str, megapixels: float, multiple: int) -> tuple[int, int]:
    a, b = (float(x) for x in aspect.split(":"))
    h = math.sqrt(megapixels * 1_000_000 / (a / b))
    w = h * a / b
    return max(multiple * 4, round(w / multiple) * multiple), max(multiple * 4, round(h / multiple) * multiple)


def _fit(width: int, height: int, megapixels: float, multiple: int) -> tuple[int, int]:
    scale = math.sqrt(megapixels * 1_000_000 / max(1, width * height))
    return (max(multiple * 4, round(width * scale / multiple) * multiple),
            max(multiple * 4, round(height * scale / multiple) * multiple))


def build_private_image(p: dict, prefix: str, names: dict) -> dict:
    g: dict = {}
    if p["engine"] == "chroma":
        gguf = p["model"].lower().endswith(".gguf")
        g["1"] = ({"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": p["model"]}} if gguf else
                  {"class_type": "UNETLoader", "inputs": {"unet_name": p["model"], "weight_dtype": "default"}})
        te = p["text_encoder"]
        g["2"] = ({"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": te, "type": "chroma"}} if te.lower().endswith(".gguf") else
                  {"class_type": "CLIPLoader", "inputs": {"clip_name": te, "type": "chroma", "device": "default"}})
        g["3"] = {"class_type": "T5TokenizerOptions", "inputs": {"clip": ["2", 0], "min_padding": 1, "min_length": 0}}
        g["4"] = {"class_type": "VAELoader", "inputs": {"vae_name": p["vae"]}}
        model, clip, vae = ["1", 0], ["3", 0], ["4", 0]
        for i, (name, strength) in enumerate(p.get("loras") or []):
            nid = f"1{i}"
            g[nid] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": model, "lora_name": name, "strength_model": strength}}
            model = [nid, 0]
        g["20"] = {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": model, "shift": 1.0}}
        model = ["20", 0]
        empty = "EmptySD3LatentImage"
    elif p["engine"] == "anima":
        # CircleStone / Comfy Org's own graph: UNETLoader + the small Qwen text encoder + the Qwen-Image VAE
        gguf = p["model"].lower().endswith(".gguf")
        g["1"] = ({"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": p["model"]}} if gguf else
                  {"class_type": "UNETLoader", "inputs": {"unet_name": p["model"], "weight_dtype": "default"}})
        g["2"] = {"class_type": "CLIPLoader", "inputs": {"clip_name": p["text_encoder"], "type": "stable_diffusion", "device": "default"}}
        g["4"] = {"class_type": "VAELoader", "inputs": {"vae_name": p["vae"]}}
        model, clip, vae = ["1", 0], ["2", 0], ["4", 0]
        for i, (name, strength) in enumerate(p.get("loras") or []):
            nid = f"1{i}"
            g[nid] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": model, "lora_name": name, "strength_model": strength}}
            model = [nid, 0]
        empty = "EmptyLatentImage"
    else:
        g["1"] = {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": p["model"]}}
        model, clip, vae = ["1", 0], ["1", 1], ["1", 2]
        if p.get("vae"):
            g["4"] = {"class_type": "VAELoader", "inputs": {"vae_name": p["vae"]}}
            vae = ["4", 0]
        for i, (name, strength) in enumerate(p.get("loras") or []):
            nid = f"1{i}"
            g[nid] = {"class_type": "LoraLoader", "inputs": {"model": model, "clip": clip, "lora_name": name,
                                                              "strength_model": strength, "strength_clip": strength}}
            model, clip = [nid, 0], [nid, 1]
        if p.get("v_prediction"):
            g["20"] = {"class_type": "ModelSamplingDiscrete", "inputs": {"model": model, "sampling": "v_prediction", "zsnr": True}}
            model = ["20", 0]
        if p.get("clip_skip"):
            g["21"] = {"class_type": "CLIPSetLastLayer", "inputs": {"clip": clip, "stop_at_clip_layer": -int(p["clip_skip"])}}
            clip = ["21", 0]
        empty = "EmptyLatentImage"
    g["30"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": clip, "text": p["prompt"]}}
    g["31"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": clip, "text": p.get("negative") or ""}}
    if names.get("reference"):
        g["40"] = {"class_type": "LoadImage", "inputs": {"image": names["reference"]}}
        g["41"] = {"class_type": "ImageScale", "inputs": {"image": ["40", 0], "upscale_method": "lanczos",
                                                          "width": int(p["width"]), "height": int(p["height"]), "crop": "center"}}
        g["42"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["41", 0], "vae": vae}}
        latent, denoise = ["42", 0], float(p.get("change") or 0.6)
    else:
        g["40"] = {"class_type": empty, "inputs": {"width": int(p["width"]), "height": int(p["height"]), "batch_size": 1}}
        latent, denoise = ["40", 0], 1.0
    g["50"] = {"class_type": "KSampler", "inputs": {
        "model": model, "seed": int(p["seed"]), "steps": int(p["steps"]), "cfg": float(p["cfg"]),
        "sampler_name": p["sampler"], "scheduler": p["scheduler"], "positive": ["30", 0], "negative": ["31", 0],
        "latent_image": latent, "denoise": denoise}}
    g["60"] = {"class_type": "VAEDecode", "inputs": {"samples": ["50", 0], "vae": vae}}
    g["9"] = {"class_type": "SaveImage", "inputs": {"images": ["60", 0], "filename_prefix": prefix}}
    return g


# ================================================================== options for the console's forms
def options(library: Optional[str] = None) -> dict:
    recent = []
    if library and S.is_private(library):
        with S._lock:
            jobs = [j for j in S._jobs.values() if j.get("library") == library and j.get("status") == "done"
                    and j.get("kind") == "image" and not j.get("parent")]
        for j in sorted(jobs, key=lambda j: j.get("finished") or "", reverse=True)[:40]:
            recent.append({"ref": j["id"], "name": j.get("name"), "finished": j.get("finished"),
                           "url": (j.get("files") or {}).get("png")})
    return {
        "mounted": _models_dir() is not None,
        "checkpoints": model_files("checkpoints"),
        "loras": model_files("loras"),
        "diffusion_models": model_files("diffusion_models", "unet"),
        "ltx": ltx_finetunes(),
        "text_encoders": model_files("text_encoders", "clip"),
        "vae": model_files("vae"),
        "ltx25": S.ltx25_installed(),
        "samplers": list(SAMPLERS), "schedulers": list(SCHEDULERS),
        "defaults": {k: {"steps": v[0], "cfg": v[1], "sampler": v[2], "scheduler": v[3]} for k, v in ENGINE_DEFAULTS.items()},
        "refs": list_refs(library) if library and S.is_private(library) else [],
        "recent": recent,
        "consent": CONSENT_TEXT,
        "presets": presets(),
        "engines": [{"key": k, "title": ENGINE_TITLES[k]} for k in ENGINE_DEFAULTS],
        "chat": chat_on(),
    }


# ================================================================== tools
DOC_IMAGE = """Make a picture with a model you installed yourself: an SDXL-class checkpoint (anime or photo styles, with
LoRAs), Chroma or Anima. Private libraries only. The prompt goes to the model as written, after the preset's quality tags.

prompt: what to draw. Checkpoints trained on tags (Illustrious, NoobAI, Pony) and Anima want comma-separated tags;
  Chroma and photo checkpoints take plain sentences.
library: a private library.
preset: a saved model with its settings (Private page). It fills in everything below that is left empty.
engine: "checkpoint" (one .safetensors file from ComfyUI's checkpoints folder), "chroma" (Chroma from
  diffusion_models, with a T5 text encoder and the FLUX VAE) or "anima" (Anima from diffusion_models, with its
  qwen_3_06b text encoder and the Qwen-Image VAE).
model: the model file. Can be left empty with a preset, or when only one is installed.
negative_prompt: what to avoid.
loras: LoRA files to apply, one per entry, as "file name" or "file name:strength" (strength 0-2, default 1).
reference: a picture to start from (image-to-image): "ref:name" for a saved reference, or the id of a job made in a
  private library. The result keeps the reference's shape.
reference_change: 0.1-1.0 (default 0.6): how far the result may move from the reference. 0.3 keeps most of it,
  0.8 keeps only the rough composition.
aspect_ratio: "1:1", "2:3", "3:2", "3:4", "4:3", "9:16", "16:9", "21:9" (ignored with a reference).
megapixels: 0.5-2.0 (default 1.0). SDXL-class checkpoints are trained at about 1.
steps: sampling steps (default 28 for checkpoints, 26 for Chroma, 30 for Anima).
cfg: prompt strength (default 5.5 for checkpoints, 3.8 for Chroma, 4 for Anima).
sampler, scheduler: ComfyUI sampler and scheduler names (defaults: euler_ancestral / normal, Chroma euler / beta,
  Anima er_sde / simple).
clip_skip: 1-3, checkpoints only. Most anime checkpoints ask for 2. Empty = the checkpoint's own default.
v_prediction: turn on for a v-prediction checkpoint that renders grey or washed out without it.
text_encoder, vae: Chroma and Anima: the text encoder and VAE files (found automatically when left empty).
  Checkpoints: an optional VAE to use instead of the built-in one.
variations: 1-4 versions with different seeds.
seed, name: optional."""

DOC_VIDEO = """Make a video clip with sound using an LTX-2.5 fine-tune you installed yourself. It runs on the server's
LTX-2.5 graph with the model file swapped. Private libraries only. The prompt goes to the model exactly as written
unless enhance_prompt is on.

prompt: the action, camera and sound in one flowing paragraph, present tense. Dialogue in quotes is spoken.
library: a private library.
preset: a saved model with its settings (Private page). It fills in what is left empty below.
model: the fine-tune's file in ComfyUI's diffusion_models folder. Can be left empty with a preset, or when only one
  is installed.
text_encoder: the text encoder file to use with it (empty = the stock LTX-2.5 encoder). Use the one the model's
  page lists, if it lists one.
image: the first frame (image-to-video): "ref:name" for a saved reference, or the id of a job made in a private
  library. Empty = text-to-video.
duration_seconds: 2-10 (default 5).
resolution: "720p" (1280x704, default), "720p_vertical", "square" (960x960), "480p", "480p_vertical".
fps: 24 (default) or 25.
cfg: 1-5 (default 1). Above 1 follows the prompt harder and takes about twice as long.
negative_prompt: what to avoid (only has an effect when cfg is above 1).
enhance_prompt: let the server's prompt LLM expand the prompt first (default off; it may reword or refuse).
variations: 1-4 versions with different seeds.
seed, name: optional."""


MCP_DOC = {
    "private_image": "Picture from one of the user's own models, saved in a private library. Use it when they ask for "
                     "a private-library picture or name a preset. Write the prompt in the preset's style; it reaches "
                     "the model as written.\n\nQueues a job (media_check_job for the result).",
    "private_video": "Video clip with sound from the user's own video model, saved in a private library. prompt: action, "
                     "camera and sound in one paragraph; dialogue in quotes is spoken.\n\n"
                     "Queues a job (media_check_job for the result).",
}


def _private_library(library: str) -> str:
    lib = S._check_library(library)
    if not S.is_private(lib):
        names = sorted(S.private_names())
        raise ValueError("this tool only works in a private library" + (f" ({', '.join(names)})" if names else
                         ": create one on the Libraries page (type private)"))
    return lib


def _loras(loras, have: list[str]) -> list[list]:
    if isinstance(loras, str):
        loras = [x for x in re.split(r"[\n,]", loras) if x.strip()]
    out = []
    for item in loras or []:
        name, strength = str(item).strip(), 1.0
        m = re.fullmatch(r"(.+?)\s*:\s*(-?\d+(?:\.\d+)?)", name)
        if m:
            name, strength = m[1].strip(), float(m[2])
        if not name:
            continue
        if not -2 <= strength <= 2:
            raise ValueError(f"loras: strength of {name} must be between -2 and 2")
        out.append([_pick("loras", name, have, "that LoRA", "loras"), round(strength, 3)])
    if len(out) > 8:
        raise ValueError("at most 8 LoRAs")
    return out


def register(server) -> None:
    global S
    S = server
    mcp = S.mcp

    @mcp.tool(description=DOC_IMAGE)
    def private_image(
        prompt: str,
        library: str,
        preset: Optional[str] = None,
        engine: Optional[Literal["checkpoint", "chroma", "anima"]] = None,
        model: Optional[str] = None,
        negative_prompt: Optional[str] = None,
        loras: Optional[list[str]] = None,
        reference: Optional[str] = None,
        reference_change: float = 0.6,
        aspect_ratio: Optional[str] = None,
        megapixels: Optional[float] = None,
        steps: Optional[int] = None,
        cfg: Optional[float] = None,
        sampler: Optional[str] = None,
        scheduler: Optional[str] = None,
        clip_skip: Optional[int] = None,
        v_prediction: Optional[bool] = None,
        text_encoder: Optional[str] = None,
        vae: Optional[str] = None,
        variations: int = 1,
        seed: Optional[int] = None,
        name: Optional[str] = None,
    ) -> str:
        lib = _private_library(library)
        prompt = S._check_text("prompt", prompt, 6000)
        P = _use_preset(preset, "image", bool(model))
        if P and not preset and engine and P.get("engine") != engine:
            P = {}                                  # an engine was asked for by name: the default preset isn't for it
        pick = lambda given, key, default=None: given if given not in (None, "") else P.get(key, default)   # noqa: E731
        engine = pick(engine, "engine", "checkpoint")
        if engine not in ENGINE_DEFAULTS:
            raise ValueError("engine must be one of: " + ", ".join(ENGINE_DEFAULTS))
        d_steps, d_cfg, d_sampler, d_sched, multiple = ENGINE_DEFAULTS[engine]
        model = pick(model, "model") if P.get("engine", engine) == engine else model
        aspect_ratio = pick(aspect_ratio, "aspect_ratio", "2:3")
        if aspect_ratio not in S.ASPECTS:
            raise ValueError(f"aspect_ratio must be one of: {', '.join(S.ASPECTS)}")
        mp = round(S._check_range("megapixels", pick(megapixels, "megapixels", 1.0), 0.5, 2.0), 2)
        prefix = (P.get("prefix") or "").strip()
        if prefix and not prompt.lower().startswith(prefix.lower().rstrip(", ")):
            prompt = prefix.rstrip(", ") + ", " + prompt
        params = {
            "engine": engine, "prompt": prompt,
            "negative": S._check_text("negative_prompt", pick(negative_prompt, "negative", "") or "", 3000, required=False) or None,
            "steps": int(S._check_range("steps", pick(steps, "steps", d_steps), 1, 80)),
            "cfg": round(S._check_range("cfg", pick(cfg, "cfg", d_cfg), 0, 20), 2),
            "sampler": str(pick(sampler, "sampler", d_sampler)).strip(), "scheduler": str(pick(scheduler, "scheduler", d_sched)).strip(),
            "seed": S._seed(seed),
        }
        if P:
            params["preset"] = P["name"]
        if not re.fullmatch(r"[a-z0-9_]{2,40}", params["sampler"]) or not re.fullmatch(r"[a-z0-9_]{2,40}", params["scheduler"]):
            raise ValueError("sampler and scheduler are ComfyUI names such as euler_ancestral and karras")
        text_encoder, vae = pick(text_encoder, "text_encoder"), pick(vae, "vae")
        lora_list = loras if loras is not None else P.get("loras")
        if engine in ("chroma", "anima"):
            word, enc_word, enc_what, vae_names, vae_what = {
                "chroma": ("chroma", "t5", "T5-XXL text encoder (for example t5xxl_fp8_e4m3fn_scaled.safetensors)",
                           ("ae.safetensors", "ae.sft"), "FLUX VAE (ae.safetensors)"),
                "anima": ("anima", "qwen_3_06b", "Anima text encoder (qwen_3_06b_base.safetensors)",
                          ("qwen_image_vae.safetensors",), "Qwen-Image VAE (qwen_image_vae.safetensors)"),
            }[engine]
            dm = model_files("diffusion_models", "unet")
            params["model"] = _pick("model", model, [f for f in dm if word in f.lower()] if not model else dm,
                                    f"{ENGINE_TITLES[engine]} model", "diffusion_models")
            encs = model_files("text_encoders", "clip")
            params["text_encoder"] = _pick("text_encoder", text_encoder, [f for f in encs if enc_word in f.lower()] if not text_encoder else encs,
                                           enc_what, "text_encoders")
            vaes = model_files("vae")
            params["vae"] = _pick("vae", vae, [f for f in vaes if Path(f).name.lower() in vae_names] if not vae else vaes,
                                  vae_what, "vae")
            params["loras"] = _loras(lora_list, model_files("loras"))
        else:
            params["model"] = _pick("model", model, model_files("checkpoints"), "checkpoint", "checkpoints")
            if vae:
                params["vae"] = _pick("vae", vae, model_files("vae"), "that VAE", "vae")
            skip = pick(clip_skip, "clip_skip")
            if skip is not None:
                params["clip_skip"] = int(S._check_range("clip_skip", skip, 1, 3))
            params["v_prediction"] = bool(pick(v_prediction, "v_prediction", False))
            params["loras"] = _loras(lora_list, model_files("loras"))
        label = (f"{P['name']}: " if P else "") + f"{ENGINE_TITLES[engine]} ({Path(params['model']).stem})"
        if params["loras"]:
            label += f" + {len(params['loras'])} LoRA"
        if reference:
            local = _reference(reference, lib, "reference")
            info = S._probe(local)
            if not info.get("width"):
                raise ValueError("reference: could not read the picture's size")
            params["width"], params["height"] = _fit(int(info["width"]), int(info["height"]), mp, multiple)
            params["change"] = round(S._check_range("reference_change", reference_change, 0.1, 1.0), 2)
            params["inputs"] = {"reference": local}
            label += ", from a reference"
        else:
            params["width"], params["height"] = _size(aspect_ratio, mp, multiple)
        return S.submit(tool="private_image", workflow="private_image", kind="image", library=lib,
                        name=S.slug(name or prompt[len(prefix):] or prompt, "image"), params=params, model_label=label,
                        variations=variations, eta="about 20-90 seconds per picture (longer the first time a model loads)")

    @mcp.tool(description=DOC_VIDEO)
    def private_video(
        prompt: str,
        library: str,
        preset: Optional[str] = None,
        model: Optional[str] = None,
        text_encoder: Optional[str] = None,
        image: Optional[str] = None,
        duration_seconds: float = 5.0,
        resolution: Literal["720p", "720p_vertical", "square", "480p", "480p_vertical"] = "720p",
        fps: int = 24,
        cfg: Optional[float] = None,
        negative_prompt: Optional[str] = None,
        enhance_prompt: bool = False,
        variations: int = 1,
        seed: Optional[int] = None,
        name: Optional[str] = None,
    ) -> str:
        lib = _private_library(library)
        prompt = S._check_text("prompt", prompt, 6000)
        if not S.ltx25_installed():
            raise ValueError(f"the LTX-2.5 graph isn't set up on this server (workflow {S.LTX25_FILE} missing)")
        P = _use_preset(preset, "video", bool(model))
        pick = lambda given, key, default=None: given if given not in (None, "") else P.get(key, default)   # noqa: E731
        duration = round(S._check_range("duration_seconds", duration_seconds, 2.0, S.LTX_MAX_SECONDS), 2)
        if resolution not in S.VIDEO_SIZES:
            raise ValueError(f"resolution must be one of: {', '.join(S.VIDEO_SIZES)}")
        if int(fps) not in (24, 25):
            raise ValueError("fps must be 24 or 25")
        cfg = round(S._check_range("cfg", pick(cfg, "cfg", 1.0), 1.0, 5.0), 2)
        model, text_encoder = pick(model, "model"), pick(text_encoder, "text_encoder")
        ltx_model = _pick("model", model, ltx_finetunes() if not model else model_files("diffusion_models", "unet"),
                          "LTX-2.5 fine-tune", "diffusion_models")
        inputs = {}
        if image:
            inputs["image"] = _reference(image, lib, "image")
        mode = "i2v" if image else "t2v"
        params = {"mode": mode, "prompt": prompt, "duration": duration, "resolution": resolution, "fps": int(fps),
                  "enhance": bool(enhance_prompt) and S._llm_ready(),
                  "negative": S._check_text("negative_prompt", pick(negative_prompt, "negative", "") or "", 2000, required=False) or None,
                  "seed": S._seed(seed), "inputs": inputs, "engine": "ltx2.5", "ltx_model": ltx_model}
        if P:
            params["preset"] = P["name"]
        if text_encoder:
            params["ltx_text_encoder"] = _pick("text_encoder", text_encoder, model_files("text_encoders", "clip"),
                                               "that text encoder", "text_encoders")
        if cfg > 1:
            params["ltx_cfg"] = cfg
        label = (f"{P['name']}: " if P else "") + f"LTX-2.5 fine-tune ({Path(ltx_model).stem}) " + ("image to video" if image else "text to video")
        return S.submit(tool="private_video", workflow="ltx", kind="video", library=lib,
                        name=S.slug(name or prompt, "video"), params=params, model_label=label, variations=variations,
                        eta="a few minutes per clip (longer the first time the model loads)")

    S.BUILDERS["private_image"] = build_private_image
    # the MCP tool list shows the private tools only while chat access is on (the console lists tools itself)
    async def public_tools():
        return [t for t in await mcp.list_tools() if chat_on() or t.name not in PRIVATE_TOOLS]
    mcp._mcp_server.list_tools()(public_tools)
    log.info("private libraries: %s; chat access %s", ", ".join(sorted(S.private_names())) or "none yet", "on" if chat_on() else "off")
