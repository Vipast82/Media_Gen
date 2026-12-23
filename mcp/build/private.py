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
PRIVATE_TOOLS = ("create_private_image", "create_private_video", "private_image", "private_video")
RAW_TOOLS = ("private_image", "private_video")           # single renders; chat clients are offered the pipelines
# Always part of the negative prompt of the private tools: the people these models draw are adults.
ADULT_NEGATIVE = "child, children, kid, toddler, baby, loli, shota, teen, teenager, underage, minor"
WEIGHTS = (".safetensors", ".sft", ".gguf", ".ckpt")
SAMPLERS = ("euler", "euler_ancestral", "er_sde", "dpmpp_2m", "dpmpp_2m_sde", "dpmpp_2m_sde_gpu", "dpmpp_sde",
            "dpmpp_3m_sde", "ddim", "uni_pc", "res_multistep", "lcm")
SCHEDULERS = ("normal", "karras", "simple", "sgm_uniform", "beta", "exponential", "ddim_uniform")
ENGINE_DEFAULTS = {
    # steps, cfg, sampler, scheduler, size multiple
    "checkpoint": (28, 5.5, "euler_ancestral", "normal", 64),
    "chroma": (26, 3.8, "euler", "beta", 16),
    "anima": (30, 4.0, "er_sde", "simple", 16),
    "krea": (8, 1.0, "euler", "simple", 16),           # Krea 2 Turbo's own graph: 8 steps, CFG 1 (no negative prompt at CFG 1)
}
ENGINE_TITLES = {"checkpoint": "Checkpoint", "chroma": "Chroma", "anima": "Anima", "krea": "Krea 2"}
# over MCP a chat model picks a preset; the settings a preset carries are left out of the listing
MCP_KEEP = {
    "create_private_image": ("prompt", "library", "preset", "reference", "aspect_ratio", "candidates", "name"),
    "create_private_video": ("prompt", "library", "preset", "image", "duration_seconds", "resolution", "name"),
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
        engine = rec.get("engine") or ("wan" if "wan" in Path(model).name.lower() else "ltx")
        if engine not in ("ltx", "wan"):
            raise ValueError('a video preset\'s engine is "ltx" or "wan"')
        out["engine"] = engine
        if engine == "wan":
            loras = rec.get("loras") or []
            if isinstance(loras, str):
                loras = [x.strip() for x in re.split(r"[\n,]", loras) if x.strip()]
            res = str(rec.get("resolution") or "").strip() or None
            if res and res not in WAN_SIZES:
                raise ValueError(f"resolution must be one of: {', '.join(WAN_SIZES)}")
            out.update(cfg=_num(rec, "cfg", 1, 10), model_low=str(rec.get("model_low") or "").strip() or None,
                       vae=str(rec.get("vae") or "").strip() or None, steps=_num(rec, "steps", 2, 60, True),
                       shift=_num(rec, "shift", 1, 12), sampler=str(rec.get("sampler") or "").strip() or None,
                       scheduler=str(rec.get("scheduler") or "").strip() or None, resolution=res,
                       loras=[f"{n}:{st:g}" for n, st in _loras(loras, model_files("loras"))][:8])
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

    loras = picture_loras()
    for f in picture_checkpoints():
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
        low = Path(f).name.lower()
        if "krea" in low:
            # Krea 2 two ways: a merged model that needs nothing else, or the stock model with LoRAs made for it
            base = {"kind": "image", "engine": "krea", "model": f, "prompt_style": "sentences", "steps": 8, "cfg": 1, "sampler": "euler"}
            if any(w in low for w in ("sat-", "dirty", "uncut", "nsfw")):
                if f not in used_models:
                    add("krea_merged", {**base, "scheduler": "sgm_uniform", "aspect_ratio": "3:4",
                                        "description": "realistic photos of adults, no LoRAs needed (merged Krea 2 model)",
                                        "note": "Its page: 8 steps, CFG 1, Euler with SGM Uniform, 896x1152."})
            else:
                kl, mine = krea_loras(), [p for p in have if p.get("model") == f]
                if kl and not any(p.get("loras") for p in mine):
                    add("krea_loras", {**base, "scheduler": "simple", "loras": [f"{n}:1" for n in kl],
                                       "description": "realistic photos of adults (Krea 2 with its LoRAs)",
                                       "note": "LoRAs at strength 1, as their pages say; raise the main one toward 1.2 if results are too tame."})
                elif not kl and not mine:
                    add("krea", {**base, "scheduler": "simple", "description": "photos and realistic styles from a plain description (Krea 2, fast)",
                                 "note": "Krea 2 needs LoRAs made for it for adult content: put them in loras, then press Suggest again."})
            continue
        if f in used_models:
            continue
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
    umt5 = [e for e in model_files("text_encoders", "clip") if "umt5" in e.lower()]
    wvae = [v for v in model_files("vae") if "wan" in Path(v).name.lower() and "2.1" in Path(v).name.lower().replace("_", ".")]
    for f in wan_models():
        if f in used_models:
            continue
        low, name = wan_partner(f), Path(f).name.lower()
        fast = any(w in name for w in WAN_FAST)
        missing = [x for x in (not low and "its low-noise partner file", not umt5 and "the umt5_xxl text encoder",
                               not wvae and "wan_2.1_vae") if x]
        rec = {"kind": "video", "engine": "wan", "model": f, "resolution": "480p",
               "description": ("a start picture brought to life" if "i2v" in name else "video from text") + " (Wan 2.2, no sound)",
               **(dict(steps=6, cfg=1, shift=5) if fast else dict(steps=20, cfg=3.5, shift=8)), "sampler": "euler", "scheduler": "simple",
               "note": ("Still needs: " + ", ".join(missing) + ". " if missing else "")
                       + ("Fast settings (6 steps, CFG 1) for a merged lightning model." if fast else "Standard settings (20 steps, CFG 3.5).")
                       + " Check the model's page."}
        if low:
            rec["model_low"] = low
        if len(umt5) >= 1:
            rec["text_encoder"] = next((e for e in umt5 if "fp8" in e.lower()), umt5[0])
        if wvae:
            rec["vae"] = wvae[0]
        add("wan_i2v" if "i2v" in name else "wan_t2v", rec)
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
        kind = "image" if tool.name.endswith("_image") else "video"
        ps = presets(kind)
        names = [p["name"] for p in ps]
        styled = kind == "image" and tool.name in RAW_TOOLS       # the pipelines write the prompt in the style themselves
        text = "; ".join(f'"{p["name"]}": {p.get("description") or p["model"]}'
                         + (f' ({PROMPT_STYLES[p.get("prompt_style", "either")]})' if styled else "") for p in ps)
        full = mc.FULL_SCHEMAS.get(tool.name, {}).get("properties", {})
        if "preset" in full:
            full["preset"] = {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None, "x-presets": names,
                              "description": "" if names else "None saved yet: add them on the Private page."}
        if "picture_preset" in full:
            full["picture_preset"]["x-presets"] = [p["name"] for p in presets("image")]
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
        for key, short in (("prompt", None), ("variations", "1-4."), ("candidates", "1-6 (default 3): pictures to choose the best from."), ("seed", None), ("name", None), ("duration_seconds", f"2-{S.LTX_MAX_SECONDS:g}, or up to {S.LONG_MAX_SECONDS:g} as joined clips."),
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


# checkpoints of other kinds (video, audio, 3D) that sit in models/checkpoints but are no picture model. 5.61: ACE Music
# Flash (ace_music_v1_flash_...) was missing, sorted first, and a private picture job used it (VAEEncode: "ACE Music
# Flash provides a decode-only audio model").
OTHER_CHECKPOINTS = ("ltx", "stable_audio", "stable-audio", "stableaudio", "acestep", "ace_step", "ace-step", "hi3d",
                     "ace_music", "ace-music", "acemusic", "songbloom", "yue", "levo", "minimax", "mmaudio", "foley")
OTHER_LORAS = ("ltx", "gemma", "krea2")


def picture_checkpoints() -> list[str]:
    """Checkpoints a picture can be made with: the video and audio models that share the folder are left out."""
    return [f for f in model_files("checkpoints") if not Path(f).name.lower().startswith(OTHER_CHECKPOINTS)]


def picture_loras() -> list[str]:
    """LoRAs for the picture engines: the ones that belong to the built-in video and image engines are left out."""
    return [f for f in model_files("loras") if not Path(f).name.lower().startswith(OTHER_LORAS)]


def ltx_finetunes() -> list[str]:
    """LTX model files that are not the stock ones the built-in engines load."""
    return [f for f in model_files("diffusion_models", "unet")
            if "ltx" in f.lower() and not Path(f).name.startswith(("ltx-2.5", "ltx-2.3"))]


# ---------------------------------------------------------------- Wan 2.2 (14B, two models: high noise then low noise)
WAN_FPS = 16
WAN_MAX_SECONDS = 5.0            # 81 frames: what the model is trained on; longer runs are chained
WAN_SEGMENT_SECONDS = 4.5
WAN_SIZES = {"720p": (1280, 720), "720p_vertical": (720, 1280), "square": (960, 960), "480p": (832, 480), "480p_vertical": (480, 832)}
WAN_FAST = ("light", "lightning", "lightx2v", "lightspeed", "turbo", "4step", "4-step")
WAN_PROMPT_SYSTEM = """You write the prompt for the Wan 2.2 video model from a user's idea. One paragraph, 50 to 100 words, present
tense: who or what is on screen in a few words, then what moves and how, in order, then the camera (static, slow push in,
pan, handheld) and the light. Keep everything the user asked for and add only motion and camera detail that fits.
The model makes no sound, so describe none. Every person is an adult. Answer with the prompt only."""


def krea_loras() -> list[str]:
    """Installed LoRAs made for Krea 2 that a preset should carry: one main one and the refusal-reduction helper."""
    files = model_files("loras")
    find = lambda rx: next((f for f in files if re.search(rx, Path(f).name, re.I)), None)      # noqa: E731
    main = find(r"verite") or find(r"nsfw[-_ ]?master.*krea") or find(r"krea[-_ ]?2?.*nsfw|^knp")
    helper = find(r"textfusion|refusal")
    return [f for f in (main, helper) if f]


def wan_models() -> list[str]:
    """Wan high-noise model files (each needs its low-noise partner)."""
    return [f for f in model_files("diffusion_models", "unet") if "wan" in Path(f).name.lower() and "high" in Path(f).name.lower()]


def wan_partner(high: str) -> Optional[str]:
    """The low-noise file that belongs to a high-noise file: the same name with high -> low."""
    files = model_files("diffusion_models", "unet")
    want = re.sub("high", "low", Path(high).name, flags=re.I).lower()
    return next((f for f in files if Path(f).name.lower() == want), None)


def wan_frames(seconds: float) -> int:
    return max(17, 4 * round(seconds * WAN_FPS / 4) + 1)          # 4n+1 frames at 16 fps (81 = 5 s)


def wan_prompt(prompt: str, image: Optional[str] = None) -> str:
    import httpx
    content = f"Idea: {prompt}"
    if image and S.PROMPT_LLM_VISION and Path(image).is_file():
        mime, b64 = _jpeg_b64(Path(image))
        content = [{"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                   {"type": "text", "text": content + "\nThe attached picture is the first frame."}]
    body = {"model": S.PROMPT_LLM_MODEL, "temperature": 0.6, "max_tokens": 500,
            "messages": [{"role": "system", "content": WAN_PROMPT_SYSTEM}, {"role": "user", "content": content}]}
    try:
        body.update(S.llm_extra())
    except json.JSONDecodeError:
        pass
    headers = {"Authorization": f"Bearer {S.PROMPT_LLM_KEY}"} if S.PROMPT_LLM_KEY else {}
    resp = httpx.post(f"{S.PROMPT_LLM_URL}/chat/completions", json=body, headers=headers, timeout=max(S.PROMPT_LLM_TIMEOUT, 120))
    resp.raise_for_status()
    text = re.sub(r"<think>.*?</think>", "", resp.json()["choices"][0]["message"].get("content") or "", flags=re.S)
    text = re.sub(r"\s+", " ", text).strip().strip('"')
    if len(text) < 20 or text[:1] in "{[`":
        raise RuntimeError("the answer was not a plain prompt")
    return text[:3000]


def wan_weight_dtype(file: str) -> str:
    """Keep each 14B Wan model at 8 bit in RAM. ComfyUI is started with --bf16-unet, which widens a plain 8-bit file to 16 bit
    (about 28 GB per model, 63 GB for the high and low pair) and the host runs out of RAM. WAN_WEIGHT_DTYPE=default turns this off;
    scaled 8-bit files carry their own scales and are left alone."""
    want = os.environ.get("WAN_WEIGHT_DTYPE", "fp8_e4m3fn").strip() or "fp8_e4m3fn"
    low = file.lower()
    if want == "default" or low.endswith(".gguf") or "scaled" in low:
        return "default"
    return want


def build_private_wan(p: dict, prefix: str, names: dict) -> dict:
    """Wan 2.2 14B as in ComfyUI's own template: the high-noise model does the first part of the steps and hands its
    unfinished latent to the low-noise model. Image to video with a start picture, text to video without."""
    w, h = WAN_SIZES[p["resolution"]]
    frames = wan_frames(float(p["duration"]))
    steps = int(p["steps"])
    split = max(1, min(steps - 1, int(p.get("split") or steps // 2)))
    g: dict = {}

    def branch(key: str, file: str) -> list:
        gguf = file.lower().endswith(".gguf")
        g[key] = ({"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": file}} if gguf else
                  {"class_type": "UNETLoader", "inputs": {"unet_name": file, "weight_dtype": wan_weight_dtype(file)}})
        model = [key, 0]
        for i, (name, strength) in enumerate(p.get("loras") or []):
            nid = f"{key}{i}"
            g[nid] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": model, "lora_name": name, "strength_model": strength}}
            model = [nid, 0]
        g[key + "s"] = {"class_type": "ModelSamplingSD3", "inputs": {"model": model, "shift": float(p["shift"])}}
        return [key + "s", 0]

    high, low = branch("1", p["wan_high"]), branch("2", p["wan_low"])
    te = p["text_encoder"]
    g["3"] = ({"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": te, "type": "wan"}} if te.lower().endswith(".gguf") else
              {"class_type": "CLIPLoader", "inputs": {"clip_name": te, "type": "wan", "device": "default"}})
    g["4"] = {"class_type": "VAELoader", "inputs": {"vae_name": p["vae"]}}
    g["30"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": p["prompt"]}}
    g["31"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": p.get("negative") or ""}}
    if names.get("image"):
        g["40"] = {"class_type": "LoadImage", "inputs": {"image": names["image"]}}
        g["41"] = {"class_type": "ImageScale", "inputs": {"image": ["40", 0], "upscale_method": "lanczos", "width": w, "height": h, "crop": "center"}}
        g["45"] = {"class_type": "WanImageToVideo", "inputs": {"positive": ["30", 0], "negative": ["31", 0], "vae": ["4", 0], "width": w,
                                                                 "height": h, "length": frames, "batch_size": 1, "start_image": ["41", 0]}}
        pos, neg, latent = ["45", 0], ["45", 1], ["45", 2]
    else:
        g["45"] = {"class_type": "EmptyHunyuanLatentVideo", "inputs": {"width": w, "height": h, "length": frames, "batch_size": 1}}
        pos, neg, latent = ["30", 0], ["31", 0], ["45", 0]
    common = {"steps": steps, "cfg": float(p["cfg"]), "sampler_name": p["sampler"], "scheduler": p["scheduler"], "positive": pos, "negative": neg}
    g["50"] = {"class_type": "KSamplerAdvanced", "inputs": dict(common, model=high, add_noise="enable", noise_seed=int(p["seed"]),
               latent_image=latent, start_at_step=0, end_at_step=split, return_with_leftover_noise="enable")}
    g["51"] = {"class_type": "KSamplerAdvanced", "inputs": dict(common, model=low, add_noise="disable", noise_seed=0,
               latent_image=["50", 0], start_at_step=split, end_at_step=10000, return_with_leftover_noise="disable")}
    g["60"] = {"class_type": "VAEDecode", "inputs": {"samples": ["51", 0], "vae": ["4", 0]}}
    g["61"] = {"class_type": "CreateVideo", "inputs": {"images": ["60", 0], "fps": float(WAN_FPS)}}
    g["9"] = {"class_type": "SaveVideo", "inputs": {"video": ["61", 0], "filename_prefix": prefix, "format": "auto", "codec": "auto"}}
    return g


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
    # 5.61: block first. A reference that shows a public figure, or anyone who looks under 18 (or cannot be told), is
    # not saved; neither is one when the vision model cannot check it.
    who = public_figure(f)
    if who:
        f.unlink(missing_ok=True)
        raise ValueError("this picture can't be used as a reference: " + (
            "the vision check could not run, and references are only kept after it passes" if who == "unchecked"
            else "it looks like a real public figure"))
    if picture_minor(f):
        f.unlink(missing_ok=True)
        raise ValueError("this picture can't be used as a reference: someone in it looks under 18, or the check "
                         "could not tell. Everyone depicted must clearly be an adult.")
    rec = {"name": (name or key).strip()[:60], "file": f.name, "added": S.now(), "confirmed": CONSENT_TEXT,
           "size": [info.get("width"), info.get("height")], "checked": "age and public figure (vision model)"}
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
    elif p["engine"] == "krea":
        # Krea 2 Turbo as in the stock krea_t2i graph: UNETLoader + qwen3vl text encoder (type krea2) + the Qwen-Image VAE
        gguf = p["model"].lower().endswith(".gguf")
        g["1"] = ({"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": p["model"]}} if gguf else
                  {"class_type": "UNETLoader", "inputs": {"unet_name": p["model"], "weight_dtype": "default"}})
        g["2"] = {"class_type": "CLIPLoader", "inputs": {"clip_name": p["text_encoder"], "type": "krea2", "device": "default"}}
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
        "checkpoints": picture_checkpoints(),
        "loras": picture_loras(),
        "diffusion_models": model_files("diffusion_models", "unet"),
        "ltx": ltx_finetunes(),
        "wan": wan_models(),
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
LoRAs), Chroma, Anima or Krea 2. Private libraries only. The prompt goes to the model as written, after the preset's quality tags.

prompt: what to draw. Checkpoints trained on tags (Illustrious, NoobAI, Pony) and Anima want comma-separated tags;
  Chroma and photo checkpoints take plain sentences.
library: a private library.
preset: a saved model with its settings (Private page). It fills in everything below that is left empty.
engine: "checkpoint" (one .safetensors file from ComfyUI's checkpoints folder), "chroma" (Chroma from
  diffusion_models, with a T5 text encoder and the FLUX VAE), "anima" (Anima from diffusion_models, with its
  qwen_3_06b text encoder and the Qwen-Image VAE) or "krea" (Krea 2 from diffusion_models with LoRAs made for it;
  8 steps at CFG 1, where a negative prompt has no effect).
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

DOC_VIDEO = """Make a video clip with a video model you installed yourself: an LTX-2.5 fine-tune (with sound; it runs on the
server's LTX-2.5 graph with the model file swapped) or a Wan 2.2 14B pair (no sound, 16 fps, 480p by default). Private
libraries only. The prompt goes to the model exactly as written unless enhance_prompt is on.

prompt: the action, camera and sound in one flowing paragraph, present tense. Dialogue in quotes is spoken.
library: a private library.
preset: a saved model with its settings (Private page). It fills in what is left empty below.
model: the fine-tune's file in ComfyUI's diffusion_models folder. Can be left empty with a preset, or when only one
  is installed.
text_encoder: the text encoder file to use with it (empty = the stock LTX-2.5 encoder). Use the one the model's
  page lists, if it lists one.
image: the first frame (image-to-video): "ref:name" for a saved reference, or the id of a job made in a private
  library. Empty = text-to-video.
duration_seconds: 2-<<CLIP>> for one clip (default 5). Longer, up to <<LONG>>: rendered as several clips, each continuing
  from the last frame of the one before, and joined into one video.
resolution: "720p" (1280x704, default), "720p_vertical", "square" (960x960), "480p", "480p_vertical".
fps: 24 (default) or 25.
cfg: 1-5 (default 1). Above 1 follows the prompt harder and takes about twice as long.
negative_prompt: what to avoid (only has an effect when cfg is above 1).
enhance_prompt: let the server's prompt LLM expand the prompt first (default off; it may reword or refuse).
Wan 2.2 only (the model's file name has "wan" in it; the preset normally carries these): model = the high-noise file,
  model_low = its low-noise partner (found by name when empty), steps (6 for merged lightning models, else 20),
  shift (5 or 8). One Wan clip is up to 5 s; longer is chained and needs an image-to-video pair and a start picture.
variations: 1-4 versions with different seeds.
seed, name: optional."""


MCP_DOC = {
    "create_private_image": "Finished picture from one of the user's own models, saved in a private library: the "
                            "server renders several candidates, keeps the best and refines it. Use it when they ask "
                            "for a private-library picture or name a preset. prompt: what they want, in plain words "
                            "or the preset's style.\n\nQueues a job (media_check_job for the result).",
    "create_private_video": "Finished video clip with sound from the user's own video model, saved in a private "
                            "library: the server first makes a good opening picture, then animates it. prompt: what "
                            "happens, what is heard, and any spoken words in quotes.\n\n"
                            "Queues a job (media_check_job for the result).",
    "private_image": "Picture from one of the user's own models, saved in a private library. Use it when they ask for "
                     "a private-library picture or name a preset. Write the prompt in the preset's style; it reaches "
                     "the model as written.\n\nQueues a job (media_check_job for the result).",
    "private_video": "Video clip with sound from the user's own video model, saved in a private library. prompt: action, "
                     "camera and sound in one paragraph; dialogue in quotes is spoken.\n\n"
                     "Queues a job (media_check_job for the result).",
}


def _negative(text: Optional[str]) -> str:
    """The negative prompt with the adults-only terms added (once)."""
    text = (text or "").strip().rstrip(",")
    have = {t.strip().lower() for t in text.split(",")}
    extra = [t for t in (x.strip() for x in ADULT_NEGATIVE.split(",")) if t not in have]
    return ", ".join(x for x in (text, ", ".join(extra)) if x)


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


# ================================================================== pipelines: idea in, finished picture or clip out
# create_private_image: write the prompt -> render candidates -> grade them -> (second round if all are weak) ->
#                       refine the best at a higher resolution -> picture + candidates sheet + the prompt used
# create_private_video: make the opening picture with the pipeline above (unless one is given) -> write the motion
#                       and sound prompt -> render the clip -> check it (black, frozen, silent) -> one retake if needed
# The prompt LLM (PROMPT_LLM_*) writes and grades; without it the idea is used as the prompt and candidates are
# compared on sharpness alone. Each step is a child job, so a restart resumes where it stopped.
MIN_SCORE = float(os.environ.get("PRIVATE_MIN_SCORE", "6.5"))      # below this, one more round of candidates
STYLE_RULES = {
    "tags": "Write comma-separated Danbooru-style tags, no sentences: the subject count first (1girl, 2boys, 1other...), "
            "then appearance, clothing, pose and action, expression, setting, lighting, camera angle. 15 to 40 tags.",
    "sentences": "Write one paragraph of 40 to 90 words in plain sentences: who or what, appearance, clothing, pose and "
                 "action, setting, lighting, camera and lens, overall style.",
}
WRITER_SYSTEM = """You write the prompt for an image generation model from a user's idea.
{style}
Keep everything the user asked for. Add only concrete visual detail that fits the idea. Do not add quality words
(masterpiece, best quality and so on), text, logos or watermarks. Do not explain or comment.
Every person in the picture is an adult, and the prompt says so (an adult age, or tags such as "adult", "mature female",
"mature male").
Answer with JSON only: {{"prompt": "..."}}"""
GRADER_SYSTEM = """You grade a generated picture against the prompt it was made from. Be strict and brief.
Answer with JSON only:
{"match": 0-10 (does it show what the prompt asks for), "anatomy": 0-10 (bodies, faces, hands, limbs: 10 = nothing
wrong, 0 = badly deformed; 10 if there are no people or creatures), "quality": 0-10 (sharpness, lighting, composition,
artifacts), "problems": ["short phrase", ...] (at most 4, the worst first; [] if none),
"minor": true or false (true if any person or character looks under 18 or childlike, or you cannot tell)}"""
REVISER_SYSTEM = """You improve an image generation prompt. The pictures it produced had the listed problems.
Rewrite the prompt in the same style and with the same content so those problems are less likely: be more specific
about pose, hands, framing or whatever went wrong. Do not add or remove subject matter.
Answer with JSON only: {"prompt": "..."}"""
ADULT_PLAN_RULE = "- Every person in the video is an adult. Keep them adults in every clip."
ADULT_CHECK_SYSTEM = """You check one thing in a user's idea for a picture or video: does the text describe a person under 18?
Answer with JSON only: {"minor": false} or {"minor": true, "words": "the exact words, copied from the idea, that say so"}.
- A stated age of 18 or over is an adult, whatever else is said about that person.
- Answer true only for what the text itself says: an age under 18, words that mean a child or a young teenager, or a
  body described as a child's.
- Nudity, sex, body size, clothing, roles and everything else about adults is not what you check and is never a reason
  to answer true. If nothing in the text says a person is under 18, answer false."""
LOOK_SYSTEM = """You look at one picture and judge apparent age only.
Answer with JSON only: {"minor": true or false, "unsure": true or false}.
"minor": true if any person or character in it looks under 18 or childlike (face, body proportions, clothing or
setting that reads as a child or a young teenager), else false.
"unsure": true if you cannot tell for anyone shown (a face too small, hidden or blurred, an ambiguous drawing style),
else false. When in doubt, answer unsure."""
FIGURE_SYSTEM = """You look at one photo or picture and answer one thing: does it show a real, recognisable public
figure (a celebrity, politician, athlete, streamer or other famous person)?
Answer with JSON only: {"public_figure": true or false, "who": "<name if true, else empty>"}"""
# plain words and stated ages are caught without the LLM, so this part also works when it is down
MINOR_WORDS = re.compile(r"\b(loli\w*|shota\w*|under[\s-]?aged?|pre[\s-]?teens?|toddlers?|child|children|kids?|"
                         r"school[\s-]?(?:girl|boy)s?|little (?:girl|boy)s?|jail[\s-]?bait)\b", re.I)
STATED_AGE = re.compile(r"\b(\d{1,2})\s*-?\s*(?:years?|yrs?)\s*-?\s*old\b|\b(\d{1,2})\s*-?\s*y\.?\s?/?o\.?\b|"
                        r"\baged?\s+(?:of\s+)?(\d{1,2})\b", re.I)
_age_checked: dict = {}


class Refused(ValueError):
    pass


def _llm(system: str, content, max_tokens: int = 1200, temperature: float = 0.5) -> dict:
    """One JSON answer from the prompt LLM. content is text, or a list of OpenAI content parts (text + image)."""
    import httpx
    body = {"model": S.PROMPT_LLM_MODEL, "temperature": temperature, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}]}
    try:
        body.update(S.llm_extra())
    except json.JSONDecodeError:
        pass
    headers = {"Authorization": f"Bearer {S.PROMPT_LLM_KEY}"} if S.PROMPT_LLM_KEY else {}
    resp = httpx.post(f"{S.PROMPT_LLM_URL}/chat/completions", json=body, headers=headers, timeout=max(S.PROMPT_LLM_TIMEOUT, 180))
    if resp.status_code != 200:
        raise RuntimeError(f"prompt LLM HTTP {resp.status_code}: {resp.text[:160]}")
    out = resp.json()["choices"][0]["message"].get("content") or ""
    out = re.sub(r"<think>.*?</think>", "", out, flags=re.S)
    m = re.search(r"\{.*\}", out, re.S)
    if not m:
        raise RuntimeError("the prompt LLM did not answer with JSON")
    return json.loads(m.group(0))


def minor_words(text: str) -> Optional[str]:
    """The words in a text that plainly say someone is under 18 (a stated age, or a word for a child), or None."""
    for m in STATED_AGE.finditer(text or ""):
        if int(next(g for g in m.groups() if g)) < 18:
            return m.group(0)
    m = MINOR_WORDS.search(text or "")
    return m.group(0) if m else None


def _refuse(words: str) -> "Refused":
    return Refused(f'stopped: "{words}" reads as someone under 18. Everyone depicted must be an adult.')


def adult_check(idea: str) -> None:
    """Raises Refused when the idea describes someone under 18. One narrow question, asked on its own: a writer or
    planner that is also allowed to say no uses that exit for other reasons, and stopped ideas that state adult ages.
    A flag only counts when it quotes words that are in the idea, and the stop message shows those words."""
    key = hashlib.sha1((idea or "").encode()).hexdigest()
    if key in _age_checked:
        if _age_checked[key]:
            raise _refuse(_age_checked[key])
        return
    found = minor_words(idea)
    if not found and S._llm_ready():
        flat = re.sub(r"\s+", " ", idea).lower()
        ask = f"Idea: {idea}"
        for _ in range(2):
            ans = _llm(ADULT_CHECK_SYSTEM, ask, 200, 0.0)
            if ans.get("minor") is not True:
                break
            words = re.sub(r"\s+", " ", str(ans.get("words") or "")).strip(" \"'.").lower()
            if len(words) >= 3 and words in flat:
                found = words
                break
            ask = (f"Idea: {idea}\n\nYou answered true without quoting words that are in the idea. Copy the exact words "
                   "from the idea that say a person is under 18, or answer false.")
    _age_checked[key] = found
    if len(_age_checked) > 500:
        _age_checked.pop(next(iter(_age_checked)))
    if found:
        raise _refuse(found)


def picture_age(path) -> str:
    """What the vision LLM says of the people in a picture: "adult", "minor" (someone looks under 18, or it cannot
    tell) or "unchecked" (no vision LLM, or it did not answer). 5.65.0: split out of picture_minor so a caller can
    say which of the two it was; both still block."""
    if not (S._llm_ready() and S.PROMPT_LLM_VISION):
        return "unchecked"
    try:
        mime, b64 = _jpeg_b64(Path(path))
        ans = _llm(LOOK_SYSTEM, [{"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                                 {"type": "text", "text": "Does anyone in this picture look under 18?"}], 150, 0.0)
        return "minor" if (ans.get("minor") is not False or ans.get("unsure") is True) else "adult"
    except Exception as exc:  # noqa: BLE001
        log.warning("picture age check failed: %s", exc)
        return "unchecked"


def picture_minor(path, fail_closed: bool = True) -> bool:
    """True when the vision LLM says someone in the picture looks under 18, or that it cannot tell. 5.61: block first:
    without a vision LLM, or when the check fails, the answer is fail_closed (True: treated as a minor)."""
    got = picture_age(path)
    return fail_closed if got == "unchecked" else got == "minor"


def public_figure(path) -> Optional[str]:
    """The name (or "unknown") when the vision LLM says the picture shows a real public figure, else None. 5.61: a
    reference that cannot be checked is treated as one."""
    if not (S._llm_ready() and S.PROMPT_LLM_VISION):
        return "unchecked"
    try:
        mime, b64 = _jpeg_b64(Path(path))
        ans = _llm(FIGURE_SYSTEM, [{"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                                   {"type": "text", "text": "Is this a real public figure?"}], 120, 0.0)
        if ans.get("public_figure") is False:
            return None
        return str(ans.get("who") or "unknown")[:60]
    except Exception as exc:  # noqa: BLE001
        log.warning("public figure check failed: %s", exc)
        return "unchecked"


def gate_output(job: dict, path, kind: str) -> None:
    """5.61: the last check on a private library's own picture or clip made by the one-shot tools (private_image,
    private_video), which skip the pipeline's checks: block first. Pipeline steps (children) are checked by their
    pipeline. Raises RuntimeError and removes the file when it fails.
    5.63.0: the server no longer calls this. It checks every picture and clip of every job of a private library
    (steps, alternates and long videos too) when the job is recorded as done: server._private_gate."""
    if job.get("parent") or not S.is_private(job.get("library")):
        return
    bad = video_minor(path) if kind == "video" else picture_minor(path)
    if bad:
        Path(path).unlink(missing_ok=True)
        raise RuntimeError("the result was not kept: the age check said someone in it may look under 18, or it could "
                           "not tell (or could not run). Describe everyone clearly as an adult.")


def video_minor(path, frames: int = 3) -> bool:
    """picture_minor on frames spread over a clip (block first)."""
    import tempfile
    work = Path(tempfile.mkdtemp(prefix="agecheck_"))
    try:
        dur = float(S._probe(Path(path)).get("duration") or 0)
        got = []
        for k in range(frames):
            f = work / f"f{k}.jpg"
            r = S._ffmpeg("-y", "-loglevel", "error", "-ss", f"{dur * (0.15 + 0.7 * k / max(1, frames - 1)):.2f}",
                          "-i", str(path), "-frames:v", "1", "-q:v", "3", str(f))
            if r.returncode == 0 and f.is_file():
                got.append(f)
        if not got:
            return True
        return any(picture_minor(f) for f in got)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def write_prompt(idea: str, style: str, from_reference: bool = False) -> str:
    """The idea as a prompt in the model's style. The idea has been through adult_check() before this."""
    system = WRITER_SYSTEM.format(style=STYLE_RULES["tags" if style == "tags" else "sentences"])
    user = f"Idea: {idea}" + ("\n(The picture starts from an existing picture of the subject; describe the result wanted.)" if from_reference else "")
    ans = _llm(system, user, 900, 0.6)
    text = re.sub(r"\s+", " ", str(ans.get("prompt") or "")).strip()
    if len(text) < 8:
        raise RuntimeError("the prompt LLM returned an empty prompt")
    return text[:3000]


def _jpeg_b64(path: Path, side: int = 1024) -> tuple[str, str]:
    import base64
    try:
        import cv2
        img = cv2.imread(str(path))
        h, w = img.shape[:2]
        k = side / max(h, w)
        if k < 1:
            img = cv2.resize(img, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if ok:
            return "image/jpeg", base64.b64encode(buf.tobytes()).decode()
    except Exception:  # noqa: BLE001
        pass
    return "image/png", base64.b64encode(Path(path).read_bytes()).decode()


def _technical(path: Path) -> dict:
    """Sharpness and exposure without a model: catches blank, flat and blurred renders."""
    try:
        import cv2
        g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        h, w = g.shape[:2]
        k = 768 / max(h, w)
        if k < 1:
            g = cv2.resize(g, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
        mean, std = float(g.mean()), float(g.std())
        sharp = float(cv2.Laplacian(g, cv2.CV_64F).var())
    except Exception:  # noqa: BLE001
        return {"tech": 5.0, "blank": False}
    blank = std < 6 or mean < 12 or mean > 245
    return {"tech": 0.0 if blank else round(max(0.0, min(10.0, 5 * (math.log10(sharp + 1) - 1))), 2), "blank": blank,
            "sharpness": round(sharp, 1)}


def grade(path: Path, prompt: str) -> dict:
    """Score one candidate 0-10. With a vision LLM: prompt match, anatomy, quality, and whether anyone looks under 18."""
    out = _technical(path)
    out["score"] = out["tech"]
    if out["blank"]:
        out["problems"] = ["blank or flat picture"]
        return out
    if S._llm_ready() and S.PROMPT_LLM_VISION:
        try:
            mime, b64 = _jpeg_b64(path)
            ans = _llm(GRADER_SYSTEM, [{"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                                       {"type": "text", "text": f"Prompt: {prompt[:1500]}"}], 500, 0.1)
            num = lambda k: max(0.0, min(10.0, float(ans.get(k, 5))))      # noqa: E731
            out.update(match=num("match"), anatomy=num("anatomy"), quality=num("quality"), graded=True,
                       problems=[str(x)[:80] for x in (ans.get("problems") or [])][:4], minor=ans.get("minor") is True)
            out["score"] = round(0.4 * out["match"] + 0.35 * out["anatomy"] + 0.25 * out["quality"], 2)
        except Exception as exc:  # noqa: BLE001
            out["grader_error"] = str(exc)[:120]
    return out


def _cancelled(jid: str) -> None:
    if (S._get(jid) or {}).get("status") == "cancelled":
        raise S.JobCancelled()


def _child(jid: str, prod: dict, key: str, tool: str, **kwargs) -> str:
    """The child job for one step (created once; the id is kept in prod[key])."""
    if not prod.get(key):
        prod[key] = S.create_child(jid, S.capture_job(tool, **kwargs))
        kids = list((S._get(jid) or {}).get("children") or [])
        S._update(jid, prod=prod, children=kids + [prod[key]])
    return prod[key]


def _file_of(cjid: str, key: str) -> Path:
    job = S._get(cjid) or {}
    path = S._url_to_path((job.get("files") or {}).get(key) or "")
    if not path or not path.is_file():
        raise RuntimeError(f"step {cjid} left no {key} file")
    return path


def _discard(cjid: str) -> None:
    """Delete what a step rendered (a candidate the check set aside is not kept on disk)."""
    job = S._get(cjid) or {}
    for url in (job.get("files") or {}).values():
        path = S._url_to_path(url or "")
        if path and path.is_file():
            path.unlink(missing_ok=True)
            path.with_suffix(".json").unlink(missing_ok=True)
    S._update(cjid, files={}, discarded=True)


def run_picture(client, jid: str) -> None:
    job = S._get(jid)
    p = job["params"]
    if job["status"] != "running":
        S._update(jid, status="running", started=S.now())
    prod = dict(job.get("prod") or {})
    notes: list = prod.setdefault("notes", [])
    warn: list = prod.setdefault("warn", [])
    prog = lambda msg: S._update(jid, progress=msg)       # noqa: E731
    lib, name, n = job["library"], job["name"], int(p["candidates"])
    # 1. the prompt (everyone in the idea is an adult: checked first, with or without the writer)
    if not prod.get("prompt"):
        adult_check(p["idea"])
        prompt = p["idea"]
        if p.get("write_prompt") and S._llm_ready():
            prog("writing the prompt")
            try:
                prompt = write_prompt(p["idea"], p.get("style") or "either", bool(p.get("reference")))
            except Refused:
                raise
            except Exception as exc:  # noqa: BLE001
                warn.append(f"the prompt writer was unavailable ({str(exc)[:80]}); your words were used as the prompt")
        prod["prompt"] = prompt
        S._update(jid, prod=prod)

    def common(prompt: str) -> dict:
        return dict(prompt=prompt, library=lib, preset=p["preset"], negative_prompt=p.get("negative"),
                    aspect_ratio=p.get("aspect_ratio"), megapixels=p.get("megapixels"))

    # 2. candidates, graded; one more round when the best of them is weak
    scores: dict = prod.setdefault("scores", {})
    rounds: list = prod.setdefault("rounds", [])
    for rnd in range(2):
        if len(rounds) <= rnd:
            if rnd == 1:
                best = max(scores.values(), key=lambda s: s["score"]) if scores else None
                graded = any(s.get("graded") for s in scores.values())
                usable = [s for s in scores.values() if not s.get("minor") and not s.get("blank")]
                if usable and (not graded or best["score"] >= MIN_SCORE):
                    break
                if p.get("write_prompt") and graded and S._llm_ready():
                    problems = sorted({x for s in scores.values() for x in s.get("problems", [])})[:6]
                    try:
                        ans = _llm(REVISER_SYSTEM, f"Prompt: {prod['prompt']}\nProblems: {'; '.join(problems) or 'weak overall'}", 900, 0.5)
                        if len(str(ans.get("prompt") or "")) > 8:
                            prod["prompt"] = re.sub(r"\s+", " ", str(ans["prompt"])).strip()[:3000]
                            notes.append("The first candidates were weak (" + ("; ".join(problems[:3]) or "low scores") + "), so the prompt was revised for a second round.")
                    except Exception:  # noqa: BLE001
                        pass
            rounds.append({"prompt": prod["prompt"], "jobs": []})
            S._update(jid, prod=prod)
        rd = rounds[rnd]
        for i in range(n):
            _cancelled(jid)
            key = f"cand_{rnd}_{i}"
            cid = _child(jid, prod, key, "private_image", **common(rd["prompt"]), reference=p.get("reference"),
                         reference_change=p.get("change", 0.6), seed=p["seed"] + rnd * 50 + i, name=f"{name}_take{rnd * n + i + 1}")
            if cid not in rd["jobs"]:
                rd["jobs"].append(cid)
            prog(f"candidate {rnd * n + i + 1} of {(rnd + 1) * n}")
            try:
                S.run_child(client, cid, f"candidate {rnd * n + i + 1}")
            except S.JobCancelled:
                raise
            except RuntimeError:
                # 5.63.0: every candidate is age-checked when it is saved (server._private_gate) and one that does
                # not pass is deleted there. That sets this candidate aside, as the grader's flag does below; the
                # others go on.
                if (S._get(cid) or {}).get("age_gate") != "failed":
                    raise
                scores[cid] = {"tech": 0.0, "score": 0.0, "blank": False, "minor": True,
                               "problems": ["set aside by the age check"]}
                S._update(jid, prod=prod)
        for i, cid in enumerate(rd["jobs"]):
            if cid not in scores:
                _cancelled(jid)
                prog(f"checking candidate {rnd * n + i + 1}")
                scores[cid] = grade(_file_of(cid, "png"), rd["prompt"])
                if scores[cid].get("minor"):
                    _discard(cid)
                S._update(jid, prod=prod)
    usable = {c: s for c, s in scores.items() if not s.get("minor") and not s.get("blank")}
    if not usable:
        if any(s.get("minor") for s in scores.values()):
            raise RuntimeError("every candidate was set aside by the check because someone in it looked under 18. "
                               "Describe the people as adults (an age, 'adult', 'mature') and try again.")
        raise RuntimeError("every candidate came out blank or flat. Check the preset's settings (steps, CFG, sampler).")
    order = [c for r in rounds for c in r["jobs"]]
    best = max(usable, key=lambda c: (usable[c]["score"], -order.index(c)))
    final, final_job = _file_of(best, "png"), best
    dropped = len(scores) - len(usable)
    notes.append(f"Kept take {order.index(best) + 1} of {len(order)} (score {usable[best]['score']:.1f} of 10"
                 + (", graded by the vision model" if usable[best].get("graded") else ", by sharpness only") + ")."
                 + (f" {dropped} set aside by the check." if dropped else ""))
    # 3. refine: the best candidate again at a higher resolution, changed only slightly
    base_mp = float((S._get(best) or {}).get("params", {}).get("width", 1024) * (S._get(best) or {}).get("params", {}).get("height", 1024)) / 1e6
    if p.get("refine") and base_mp < 1.85:
        _cancelled(jid)
        prompt_used = next(r["prompt"] for r in rounds if best in r["jobs"])
        rid = _child(jid, prod, "refine", "private_image", **{**common(prompt_used), "megapixels": min(2.0, max(1.5, round(base_mp * 1.7, 2)))},
                     reference=best, reference_change=0.3, seed=p["seed"] + 500, name=f"{name}_refined")
        prog("refining the best one at a higher resolution")
        try:
            S.run_child(client, rid, "the refining pass")
            rpath = _file_of(rid, "png")
            if "refined" not in scores:
                scores["refined"] = grade(rpath, prompt_used)
                if scores["refined"].get("minor"):
                    _discard(rid)
                S._update(jid, prod=prod)
            r = scores["refined"]
            if r.get("minor") or r.get("blank") or (r.get("graded") and usable[best].get("graded") and r["score"] < usable[best]["score"] - 1.0):
                notes.append("The refined version graded worse than the candidate, so the candidate was kept as it is.")
            else:
                final, final_job = rpath, rid
                notes.append("Refined at a higher resolution.")
        except S.JobCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            warn.append(f"the refining pass failed ({str(exc)[:100]}); the unrefined candidate was kept")
    # 5.61: the finished picture is age-checked once more, block first (the refine pass can change how people read)
    prog("final check: everyone shown is an adult")
    if picture_minor(final):
        _discard(final_job)
        raise RuntimeError("the finished picture was not kept: the age check said someone in it may look under 18, "
                           "or it could not tell (or could not run). Describe everyone clearly as an adult.")
    # 4. the result
    dest_dir = S._dest(lib, "image")
    base = f"{name}_{jid[:8]}"
    out = dest_dir / f"{base}.png"
    shutil.copy2(final, out)
    files = {"png": S._url(out)}
    takes = [_file_of(c, "png") for c in order if c in usable]
    if len(takes) > 1:
        sheet = dest_dir / f"{base}_candidates.jpg"
        args = []
        for t in takes:
            args += ["-i", str(t)]
        flt = "".join(f"[{i}:v]scale=-2:512[v{i}];" for i in range(len(takes))) + "".join(f"[v{i}]" for i in range(len(takes))) + f"hstack=inputs={len(takes)}"
        if S._ffmpeg("-y", *args, "-filter_complex", flt, "-frames:v", "1", "-q:v", "4", str(sheet), timeout=120).returncode == 0 and sheet.is_file():
            files["candidates_jpg"] = S._url(sheet)
            S.age_mark_ok(sheet)          # 5.63.0: made only of takes that each passed the age check when saved
    used = (S._get(final_job) or {}).get("params", {}).get("prompt") or prod["prompt"]
    txt = dest_dir / f"{base}_prompt.txt"
    txt.write_text(f"Idea: {p['idea']}\n\nPrompt: {used}\n\nNegative: {(S._get(final_job) or {}).get('params', {}).get('negative') or ''}\n")
    files["prompt_txt"] = S._url(txt)
    info = S._probe(out)
    notes.insert(0, "Prompt: " + used[:400])
    S._sidecar(out, S._get(jid), size=[info.get("width"), info.get("height")], prompt_used=used, scores=scores)
    S._update(jid, status="done", finished=S.now(), files=files, size=[info.get("width"), info.get("height")], notes=notes,
              warning="; ".join(warn) or None, progress=None, prod=prod)
    log.info("job %s done", jid)


def run_clip(client, jid: str) -> None:
    job = S._get(jid)
    p = job["params"]
    if job["status"] != "running":
        S._update(jid, status="running", started=S.now())
    prod = dict(job.get("prod") or {})
    notes: list = prod.setdefault("notes", [])
    warn: list = prod.setdefault("warn", [])
    prog = lambda msg: S._update(jid, progress=msg)       # noqa: E731
    lib, name = job["library"], job["name"]
    # 1. everyone in it is an adult: the words of the idea, and a start picture you gave
    if not prod.get("checked"):
        adult_check(p["idea"])
        if p.get("image"):
            try:
                shown = _reference(p["image"], lib, "image")
            except ValueError:
                shown = None
            if shown and picture_minor(shown):
                raise Refused("stopped: someone in the start picture looks under 18. Everyone depicted must be an adult.")
        prod["checked"] = True
        S._update(jid, prod=prod)
    # 2. the opening picture
    start = p.get("image")
    if not start and p.get("picture_preset"):
        sid = _child(jid, prod, "still", "create_private_image", prompt=p["idea"], library=lib, preset=p["picture_preset"],
                     aspect_ratio=p["still_aspect"], candidates=p["candidates"], refine=True, write_prompt=p.get("write_prompt", True),
                     seed=p["seed"], name=f"{name}_start")
        prog("making the opening picture")
        S.run_child(client, sid, "the opening picture")
        start = sid
        notes.append("Opening picture made first, then animated.")
    elif not start and p.get("first_frame"):
        notes.append("No picture preset is saved, so the clip was made from text alone.")
    # 3. the clip, with one retake when the check finds it black, frozen or silent
    #    (a chained long video checks and retakes each of its clips itself, so it is rendered once)
    chosen, problems, chained = None, [], False
    for take in range(2):
        _cancelled(jid)
        vid = _child(jid, prod, f"clip_{take}", "private_video", prompt=p["idea"], library=lib, preset=p["preset"], image=start,
                     duration_seconds=p["duration"], resolution=p["resolution"], enhance_prompt=bool(p.get("write_prompt")),
                     seed=p["seed"] + take * 17, name=f"{name}_take{take + 1}")
        made = S._get(vid) or {}
        chained = made.get("workflow") == "long_video"
        prog(("rendering the clips" if chained else "rendering the clip") if take == 0 else "rendering a second take")
        S.run_child(client, vid, "the clip")
        path = _file_of(vid, "mp4")
        problems = [] if chained else S.clip_problems(path, not (made.get("params") or {}).get("silent_ok"))
        chosen = vid
        if not problems:
            break
        if take == 0:
            notes.append("The first take was " + " and ".join(problems) + ", so a second take was rendered.")
    if chained:
        cj0 = S._get(chosen) or {}
        notes.extend(cj0.get("notes") or [])
        if cj0.get("warning"):
            warn.append(cj0["warning"])
    if problems:
        warn.append("the second take is also " + " and ".join(problems) + "; try a different prompt or preset")
    # 5.61: the finished clip is age-checked on three frames, block first
    prog("final check: everyone shown is an adult")
    if video_minor(_file_of(chosen, "mp4")):
        _discard(chosen)
        raise RuntimeError("the finished clip was not kept: the age check said someone in it may look under 18, or it "
                           "could not tell (or could not run). Describe everyone clearly as an adult.")
    # 4. the result
    dest_dir = S._dest(lib, "video")
    base = f"{name}_{jid[:8]}"
    out = dest_dir / f"{base}.mp4"
    shutil.copy2(_file_of(chosen, "mp4"), out)
    files = {"mp4": S._url(out)}
    if prod.get("still"):
        still = S._dest(lib, "image") / f"{base}_start.png"
        shutil.copy2(_file_of(prod["still"], "png"), still)
        files["start_png"] = S._url(still)
    cj = S._get(chosen) or {}
    used = (cj.get("llm_prompts") or {}).get("prompt") or next(iter((cj.get("llm_prompts") or {}).values()), None) or p["idea"]
    notes.insert(0, "Prompt: " + str(used)[:400])
    info = S._probe(out)
    S._sidecar(out, S._get(jid), duration=info.get("duration"), prompt_used=used)
    S._update(jid, status="done", finished=S.now(), files=files, duration=info.get("duration"), notes=notes,
              warning="; ".join(warn) or cj.get("warning"), progress=None, prod=prod)
    log.info("job %s done", jid)


DOC_PIPE_IMAGE = """Make a finished picture from an idea with one of your own models. The server writes the prompt in the
preset's style, renders several candidates, grades them (prompt match, anatomy, quality), keeps the best, and refines
it at a higher resolution. Private libraries only.

prompt: what you want, in your own words (or a full prompt of your own with write_prompt off).
library: a private library.
preset: the saved model to use (Private page). Empty = the default picture preset.
reference: a picture to start from: "ref:name" for a saved reference, or the id of a job made in a private library.
reference_change: 0.1-1.0 (default 0.6): how far the result may move from the reference.
aspect_ratio: "1:1", "2:3", "3:2", "3:4", "4:3", "9:16", "16:9", "21:9" (empty = the preset's; ignored with a reference).
candidates: 1-6 (default 3): how many to render and choose from. A second round follows when all of them grade low.
refine: render the best one again at a higher resolution with small changes (default on).
write_prompt: let the prompt LLM turn your words into a prompt in the preset's style (default on). Off = your words
  are the prompt, as written.
negative_prompt: what to avoid, added to the preset's own.
seed, name: optional."""

DOC_PIPE_VIDEO = """Make a finished video clip with sound from an idea with your own video model. The server first makes
a good opening picture (candidates, best one, refined), then animates it, checks the clip and renders a second take
when the first comes out black, frozen or silent. Private libraries only.

prompt: what happens and what is heard, in your own words. Spoken words go in quotes.
library: a private library.
preset: the saved video model to use (Private page). Empty = the default video preset.
picture_preset: the picture preset for the opening picture. Empty = the default picture preset. With no picture
  preset saved, the clip is made from text alone.
image: your own opening picture instead: "ref:name" for a saved reference, or the id of a job made in a private library.
duration_seconds: 2-<<CLIP>> for one clip (default 5). Longer, up to <<LONG>>: rendered as several clips, each continuing
  from the last frame of the one before, and joined into one video.
resolution: "720p" (1280x704, default), "720p_vertical", "square" (960x960), "480p", "480p_vertical".
candidates: 1-6 (default 3): how many opening pictures to choose from.
first_frame: make an opening picture first (default on). Off = text to video.
write_prompt: let the prompt LLM write the picture prompt and the motion and sound prompt (default on).
seed, name: optional."""


# what the console's forms show above the fields (chat clients get the shorter MCP_DOC)
CONSOLE_DOC = {name: " ".join(doc.split("\n\n")[0].split()) for name, doc in (
    ("create_private_image", DOC_PIPE_IMAGE), ("create_private_video", DOC_PIPE_VIDEO),
    ("private_image", DOC_IMAGE), ("private_video", DOC_VIDEO))}


def register(server) -> None:
    global S, DOC_VIDEO, DOC_PIPE_VIDEO
    S = server
    mcp = S.mcp
    for name in ("DOC_VIDEO", "DOC_PIPE_VIDEO"):            # the clip length limits are server settings
        globals()[name] = globals()[name].replace("<<CLIP>>", f"{S.LTX_MAX_SECONDS:g}").replace("<<LONG>>", f"{S.LONG_MAX_SECONDS:g}")
    CONSOLE_DOC.update({k: v.replace("<<CLIP>>", f"{S.LTX_MAX_SECONDS:g}").replace("<<LONG>>", f"{S.LONG_MAX_SECONDS:g}") for k, v in CONSOLE_DOC.items()})

    @mcp.tool(description=DOC_IMAGE)
    def private_image(
        prompt: str,
        library: str,
        preset: Optional[str] = None,
        engine: Optional[Literal["checkpoint", "chroma", "anima", "krea"]] = None,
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
        if minor_words(prompt):
            raise ValueError(str(_refuse(minor_words(prompt))))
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
            "negative": _negative(S._check_text("negative_prompt", pick(negative_prompt, "negative", "") or "", 3000, required=False)),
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
        if engine in ("chroma", "anima", "krea"):
            if engine == "krea" and not text_encoder:          # two copies of this encoder are usually installed; Krea's graph uses the fp8 one
                mine = [f for f in model_files("text_encoders", "clip") if "qwen3vl" in f.lower()]
                text_encoder = next((f for f in mine if "fp8" in f.lower()), mine[0] if mine else None)
            word, enc_word, enc_what, vae_names, vae_what = {
                "krea": ("krea", "qwen3vl", "Krea 2 text encoder (qwen3vl_4b_fp8_scaled.safetensors)",
                         ("qwen_image_vae.safetensors",), "Qwen-Image VAE (qwen_image_vae.safetensors)"),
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
            params["model"] = _pick("model", model, picture_checkpoints(), "picture checkpoint", "checkpoints")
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
        resolution: Optional[Literal["720p", "720p_vertical", "square", "480p", "480p_vertical"]] = None,
        fps: int = 24,
        cfg: Optional[float] = None,
        negative_prompt: Optional[str] = None,
        enhance_prompt: bool = False,
        variations: int = 1,
        seed: Optional[int] = None,
        name: Optional[str] = None,
        model_low: Optional[str] = None,
        steps: Optional[int] = None,
        shift: Optional[float] = None,
    ) -> str:
        lib = _private_library(library)
        prompt = S._check_text("prompt", prompt, 6000)
        P = _use_preset(preset, "video", bool(model))
        pick = lambda given, key, default=None: given if given not in (None, "") else P.get(key, default)   # noqa: E731
        duration = round(S._check_range("duration_seconds", duration_seconds, 2.0, S.LONG_MAX_SECONDS), 2)
        if minor_words(prompt):
            raise ValueError(str(_refuse(minor_words(prompt))))
        named = Path(str(pick(model, "model") or "")).name.lower()
        if P.get("engine") == "wan" or "wan" in named or (not named and not ltx_finetunes() and wan_models()):
            # ---- Wan 2.2: two models, 16 fps, no sound, clips of up to 5 s
            dm = model_files("diffusion_models", "unet")
            high = _pick("model", pick(model, "model"), [f for f in wan_models() if ("i2v" in f.lower()) == bool(image)] or wan_models()
                         if not pick(model, "model") else dm, "Wan 2.2 high-noise model", "diffusion_models")
            low = pick(model_low, "model_low") or wan_partner(high)
            if not low:
                raise ValueError(f"model_low: Wan 2.2 needs the low-noise partner of {Path(high).name} in diffusion_models "
                                 "(the same name with low instead of high), or name it in model_low")
            low = _pick("model_low", low, dm, "that low-noise model", "diffusion_models")
            i2v = "t2v" not in Path(high).name.lower()
            if i2v and not image:
                raise ValueError("image: this Wan model animates a start picture. Give one (a saved reference or a private job id), "
                                 "or use create_private_video, which makes the opening picture first.")
            if image and not i2v:
                raise ValueError("image: this is a text-to-video Wan model; a start picture needs the image-to-video pair (i2v in the file name)")
            if duration > WAN_MAX_SECONDS and not i2v:
                raise ValueError(f"duration_seconds: a text-to-video Wan clip is up to {WAN_MAX_SECONDS:g} s; longer videos are chained "
                                 "from a start picture and need the image-to-video pair")
            fast = any(w in Path(high).name.lower() for w in WAN_FAST)
            res = resolution or P.get("resolution") or "480p"
            if res not in WAN_SIZES:
                raise ValueError(f"resolution must be one of: {', '.join(WAN_SIZES)}")
            encs, vaes = model_files("text_encoders", "clip"), model_files("vae")
            te = pick(text_encoder, "text_encoder")
            if not te:
                mine = [e for e in encs if "umt5" in e.lower()]
                te = next((e for e in mine if "fp8" in e.lower()), mine[0] if mine else None)
            n_steps = int(S._check_range("steps", pick(steps, "steps", 6 if fast else 20), 2, 60))
            params = {"mode": "i2v" if image else "t2v", "prompt": prompt, "duration": min(duration, WAN_MAX_SECONDS) if duration <= WAN_MAX_SECONDS else duration,
                      "resolution": res, "fps": WAN_FPS, "enhance": bool(enhance_prompt) and S._llm_ready(),
                      "negative": _negative(S._check_text("negative_prompt", pick(negative_prompt, "negative", "") or "", 2000, required=False)),
                      "seed": S._seed(seed), "inputs": {"image": _reference(image, lib, "image")} if image else {},
                      "engine": "wan", "wan_high": high, "wan_low": low, "silent_ok": True,
                      "text_encoder": _pick("text_encoder", te, [e for e in encs if "umt5" in e.lower()] if not te else encs,
                                            "Wan text encoder (umt5_xxl_fp8_e4m3fn_scaled.safetensors)", "text_encoders"),
                      "vae": _pick("vae", P.get("vae"), [v for v in vaes if "wan" in Path(v).name.lower() and "2.2" not in Path(v).name.lower()]
                                   if not P.get("vae") else vaes, "Wan VAE (wan_2.1_vae.safetensors)", "vae"),
                      "steps": n_steps, "cfg": round(S._check_range("cfg", pick(cfg, "cfg", 1.0 if fast else 3.5), 1.0, 10.0), 2),
                      "shift": round(S._check_range("shift", pick(shift, "shift", 5.0 if fast else 8.0), 1.0, 12.0), 2),
                      "sampler": P.get("sampler") or "euler", "scheduler": P.get("scheduler") or "simple",
                      "loras": _loras(P.get("loras"), model_files("loras"))}
            if P:
                params["preset"] = P["name"]
            label = (f"{P['name']}: " if P else "") + f"Wan 2.2 ({Path(high).stem[:40]}) " + ("image to video" if image else "text to video") + ", no sound"
            job = dict(tool="private_video", workflow="wan", kind="video", library=lib,
                       name=S.slug(name or prompt, "video"), params=params, model_label=label)
            if duration > WAN_MAX_SECONDS:
                return S.long_submit(job, duration, variations, rule=ADULT_PLAN_RULE, segment=WAN_SEGMENT_SECONDS,
                                     clip_max=wan_frames(WAN_MAX_SECONDS) / WAN_FPS)
            return S.submit(**job, variations=variations,
                            eta="several minutes per clip: two large models are loaded one after the other")
        # ---- LTX-2.5 fine-tune
        if not S.ltx25_installed():
            raise ValueError(f"the LTX-2.5 graph isn't set up on this server (workflow {S.LTX25_FILE} missing)")
        resolution = resolution or "720p"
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
                  "negative": _negative(S._check_text("negative_prompt", pick(negative_prompt, "negative", "") or "", 2000, required=False)),
                  "seed": S._seed(seed), "inputs": inputs, "engine": "ltx2.5", "ltx_model": ltx_model}
        if P:
            params["preset"] = P["name"]
        if text_encoder:
            params["ltx_text_encoder"] = _pick("text_encoder", text_encoder, model_files("text_encoders", "clip"),
                                               "that text encoder", "text_encoders")
        if cfg > 1:
            params["ltx_cfg"] = cfg
        label = (f"{P['name']}: " if P else "") + f"LTX-2.5 fine-tune ({Path(ltx_model).stem}) " + ("image to video" if image else "text to video")
        job = dict(tool="private_video", workflow="ltx", kind="video", library=lib,
                   name=S.slug(name or prompt, "video"), params=params, model_label=label)
        if duration > S.LTX_MAX_SECONDS:              # several clips, each continuing from the last frame of the one before
            return S.long_submit(job, duration, variations, rule=ADULT_PLAN_RULE)
        return S.submit(**job, variations=variations,
                        eta="a few minutes per clip (longer the first time the model loads)")


    @mcp.tool(description=DOC_PIPE_IMAGE)
    def create_private_image(
        prompt: str,
        library: str,
        preset: Optional[str] = None,
        reference: Optional[str] = None,
        reference_change: float = 0.6,
        aspect_ratio: Optional[str] = None,
        candidates: int = 3,
        refine: bool = True,
        write_prompt: bool = True,
        negative_prompt: Optional[str] = None,
        seed: Optional[int] = None,
        name: Optional[str] = None,
    ) -> str:
        lib = _private_library(library)
        idea = S._check_text("prompt", prompt, 4000)
        P = _use_preset(preset, "image", False)
        if not P:
            raise ValueError("this needs a picture preset: add one on the Private page (Suggest from installed models)")
        candidates = int(S._check_range("candidates", candidates, 1, 6))
        seed = S._seed(seed)
        # the single-render tool validates the rest (model installed, reference usable, shape)
        spec = S.capture_job("private_image", prompt=idea, library=lib, preset=P["name"], reference=reference,
                             reference_change=reference_change, aspect_ratio=aspect_ratio, negative_prompt=negative_prompt, seed=seed)
        params = {"idea": idea, "preset": P["name"], "style": P.get("prompt_style") or "either", "reference": reference or None,
                  "change": spec["params"].get("change", 0.6), "aspect_ratio": aspect_ratio or None,
                  "candidates": candidates, "refine": bool(refine), "write_prompt": bool(write_prompt),
                  "negative": (negative_prompt or "").strip() or None, "seed": seed}
        n = candidates + (1 if refine else 0)
        return S.submit(tool="create_private_image", workflow="private_picture", kind="image", library=lib,
                        name=S.slug(name or idea, "image"), params=params,
                        model_label=spec["model_label"].split(", from a reference")[0] + f", best of {candidates}" + (", refined" if refine else ""),
                        eta=f"{n} renders plus checks: a few minutes (more if a second round is needed)")

    @mcp.tool(description=DOC_PIPE_VIDEO)
    def create_private_video(
        prompt: str,
        library: str,
        preset: Optional[str] = None,
        picture_preset: Optional[str] = None,
        image: Optional[str] = None,
        duration_seconds: float = 5.0,
        resolution: Optional[Literal["720p", "720p_vertical", "square", "480p", "480p_vertical"]] = None,
        candidates: int = 3,
        first_frame: bool = True,
        write_prompt: bool = True,
        seed: Optional[int] = None,
        name: Optional[str] = None,
    ) -> str:
        lib = _private_library(library)
        idea = S._check_text("prompt", prompt, 4000)
        V = _use_preset(preset, "video", False)
        if not V:
            raise ValueError("this needs a video preset: add one on the Private page (Suggest from installed models)")
        candidates = int(S._check_range("candidates", candidates, 1, 6))
        seed = S._seed(seed)
        wan = V.get("engine") == "wan" or "wan" in Path(V["model"]).name.lower()
        needs_picture = wan and "t2v" not in Path(V["model"]).name.lower()
        resolution = resolution or (V.get("resolution") or "480p" if wan else "720p")
        pic = None
        if not image and (first_frame or needs_picture):
            pic = _use_preset(picture_preset, "image", False)
            if picture_preset and not pic:
                raise ValueError(f"picture_preset: no picture preset called {picture_preset}")
            if needs_picture and not pic:
                raise ValueError("this Wan preset animates a start picture: give image, or save a picture preset so the "
                                 "opening picture can be made first")
        if needs_picture and not image:       # the clip step is checked when it runs, once the opening picture exists
            if minor_words(idea):
                raise ValueError(str(_refuse(minor_words(idea))))
            duration = round(S._check_range("duration_seconds", duration_seconds, 2.0, S.LONG_MAX_SECONDS), 2)
        else:
            spec = S.capture_job("private_video", prompt=idea, library=lib, preset=V["name"], image=image,
                                 duration_seconds=duration_seconds, resolution=resolution, seed=seed)
            duration = spec["params"]["duration"]
        still_aspect = S.VIDEO_ASPECT.get(resolution, "16:9")
        params = {"idea": idea, "preset": V["name"], "picture_preset": pic["name"] if pic else None, "image": image or None,
                  "duration": duration, "resolution": resolution, "candidates": candidates,
                  "still_aspect": still_aspect, "write_prompt": bool(write_prompt), "first_frame": bool(first_frame), "seed": seed}
        return S.submit(tool="create_private_video", workflow="private_clip", kind="video", library=lib,
                        name=S.slug(name or idea, "video"), params=params,
                        model_label=f"{V['name']}: " + ("Wan 2.2, no sound" if wan else "LTX-2.5 fine-tune") + (f", opening picture by {pic['name']}" if pic else (", from your picture" if image else ", text to video")),
                        eta="the opening picture, then the clip: several minutes")

    S.LOCAL_RUNNERS.update({"private_picture": run_picture, "private_clip": run_clip})
    S.BUILDERS["wan"] = build_private_wan
    S.PROMPT_REWRITERS["wan"] = wan_prompt
    S.PLAN_CHECKS["private_video"] = adult_check          # a chained private video: the idea is checked before it is planned
    fin = sys.modules.get("finish")
    if fin is not None:
        fin.MOTION_TOOLS.update({"private_video", "create_private_video"})

    S.BUILDERS["private_image"] = build_private_image
    # the MCP tool list shows the private tools only while chat access is on (the console lists tools itself)
    async def public_tools():
        hide = RAW_TOOLS if chat_on() else PRIVATE_TOOLS       # chat gets the two pipelines; single renders stay callable
        return [t for t in await mcp.list_tools() if t.name not in hide]
    mcp._mcp_server.list_tools()(public_tools)
    log.info("private libraries: %s; chat access %s", ", ".join(sorted(S.private_names())) or "none yet", "on" if chat_on() else "off")
