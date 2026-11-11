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

Tools (console only; they are not in the MCP tool list and an MCP call to them is refused)
  private_image  an SDXL-class checkpoint (any .safetensors in ComfyUI's checkpoints folder) or Chroma, with LoRAs,
                 and optionally a reference picture (image-to-image)
  private_video  a fine-tune of LTX-2.5 picked by file name, on the server's LTX-2.5 graph (picture + sound),
                 text-to-video or image-to-video

Reference pictures
  The private tools take pictures from two places only: results made in a private library, and the library's saved
  references. A reference is added on the console's References page with a confirmation that it shows the user or an
  adult who agreed to this use; the confirmation is stored with the file. Raw uploads and links are not accepted.

State
  STATE_DIR/secrets/private_pin.json     PBKDF2 hash of the PIN (mode 600)
  STATE_DIR/private/<library>/refs/      <key>.<ext> + <key>.json per saved reference
"""
from __future__ import annotations

import hashlib
import hmac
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
SAMPLERS = ("euler", "euler_ancestral", "dpmpp_2m", "dpmpp_2m_sde", "dpmpp_sde", "dpmpp_3m_sde", "ddim", "uni_pc",
            "res_multistep", "lcm")
SCHEDULERS = ("normal", "karras", "simple", "sgm_uniform", "beta", "exponential", "ddim_uniform")
ENGINE_DEFAULTS = {
    # steps, cfg, sampler, scheduler, size multiple
    "checkpoint": (28, 5.5, "euler_ancestral", "normal", 64),
    "chroma": (26, 3.8, "euler", "beta", 16),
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
    }


# ================================================================== tools
DOC_IMAGE = """Make a picture with a model you installed yourself: an SDXL-class checkpoint (anime or photo styles, with
LoRAs) or Chroma. Console only, private libraries only. The prompt goes to the model exactly as written.

prompt: what to draw. Checkpoints trained on tags (Illustrious, NoobAI, Pony) want comma-separated tags and their
  quality tags; Chroma and photo checkpoints take plain sentences.
library: a private library.
engine: "checkpoint" (one .safetensors file from ComfyUI's checkpoints folder) or "chroma" (Chroma from
  diffusion_models, with a T5 text encoder and the FLUX VAE).
model: the model file. Can be left empty when only one is installed.
negative_prompt: what to avoid.
loras: LoRA files to apply, one per entry, as "file name" or "file name:strength" (strength 0-2, default 1).
reference: a picture to start from (image-to-image): "ref:name" for a saved reference, or the id of a job made in a
  private library. The result keeps the reference's shape.
reference_change: 0.1-1.0 (default 0.6): how far the result may move from the reference. 0.3 keeps most of it,
  0.8 keeps only the rough composition.
aspect_ratio: "1:1", "2:3", "3:2", "3:4", "4:3", "9:16", "16:9", "21:9" (ignored with a reference).
megapixels: 0.5-2.0 (default 1.0). SDXL-class checkpoints are trained at about 1.
steps: sampling steps (default 28 for checkpoints, 26 for Chroma).
cfg: prompt strength (default 5.5 for checkpoints, 3.8 for Chroma).
sampler, scheduler: ComfyUI sampler and scheduler names (defaults: euler_ancestral / normal, Chroma euler / beta).
clip_skip: 1-3, checkpoints only. Most anime checkpoints ask for 2. Empty = the checkpoint's own default.
v_prediction: turn on for a v-prediction checkpoint that renders grey or washed out without it.
text_encoder, vae: Chroma: the T5 encoder and VAE files (found automatically when left empty). Checkpoints: an
  optional VAE to use instead of the built-in one.
variations: 1-4 versions with different seeds.
seed, name: optional."""

DOC_VIDEO = """Make a video clip with sound using an LTX-2.5 fine-tune you installed yourself. It runs on the server's
LTX-2.5 graph with the model file swapped. Console only, private libraries only. The prompt goes to the model exactly
as written unless enhance_prompt is on.

prompt: the action, camera and sound in one flowing paragraph, present tense. Dialogue in quotes is spoken.
library: a private library.
model: the fine-tune's file in ComfyUI's diffusion_models folder. Can be left empty when only one is installed.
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
        engine: Literal["checkpoint", "chroma"] = "checkpoint",
        model: Optional[str] = None,
        negative_prompt: Optional[str] = None,
        loras: Optional[list[str]] = None,
        reference: Optional[str] = None,
        reference_change: float = 0.6,
        aspect_ratio: str = "2:3",
        megapixels: float = 1.0,
        steps: Optional[int] = None,
        cfg: Optional[float] = None,
        sampler: Optional[str] = None,
        scheduler: Optional[str] = None,
        clip_skip: Optional[int] = None,
        v_prediction: bool = False,
        text_encoder: Optional[str] = None,
        vae: Optional[str] = None,
        variations: int = 1,
        seed: Optional[int] = None,
        name: Optional[str] = None,
    ) -> str:
        lib = _private_library(library)
        prompt = S._check_text("prompt", prompt, 6000)
        if engine not in ENGINE_DEFAULTS:
            raise ValueError('engine must be "checkpoint" or "chroma"')
        d_steps, d_cfg, d_sampler, d_sched, multiple = ENGINE_DEFAULTS[engine]
        if aspect_ratio not in S.ASPECTS:
            raise ValueError(f"aspect_ratio must be one of: {', '.join(S.ASPECTS)}")
        mp = round(S._check_range("megapixels", megapixels, 0.5, 2.0), 2)
        params = {
            "engine": engine, "prompt": prompt,
            "negative": S._check_text("negative_prompt", negative_prompt or "", 3000, required=False) or None,
            "steps": int(S._check_range("steps", d_steps if steps is None else steps, 1, 80)),
            "cfg": round(S._check_range("cfg", d_cfg if cfg is None else cfg, 0, 20), 2),
            "sampler": (sampler or d_sampler).strip(), "scheduler": (scheduler or d_sched).strip(),
            "seed": S._seed(seed),
        }
        if not re.fullmatch(r"[a-z0-9_]{2,40}", params["sampler"]) or not re.fullmatch(r"[a-z0-9_]{2,40}", params["scheduler"]):
            raise ValueError("sampler and scheduler are ComfyUI names such as euler_ancestral and karras")
        if engine == "chroma":
            params["model"] = _pick("model", model, [f for f in model_files("diffusion_models", "unet") if "chroma" in f.lower()]
                                    if not model else model_files("diffusion_models", "unet"), "Chroma model", "diffusion_models")
            encs = model_files("text_encoders", "clip")
            params["text_encoder"] = _pick("text_encoder", text_encoder, [f for f in encs if "t5" in f.lower()] if not text_encoder else encs,
                                           "T5-XXL text encoder (for example t5xxl_fp8_e4m3fn_scaled.safetensors)", "text_encoders")
            vaes = model_files("vae")
            params["vae"] = _pick("vae", vae, [f for f in vaes if Path(f).name.lower() in ("ae.safetensors", "ae.sft")] if not vae else vaes,
                                  "FLUX VAE (ae.safetensors)", "vae")
            params["loras"] = _loras(loras, model_files("loras"))
            label = "Chroma (" + Path(params["model"]).stem + ")"
        else:
            params["model"] = _pick("model", model, model_files("checkpoints"), "checkpoint", "checkpoints")
            if vae:
                params["vae"] = _pick("vae", vae, model_files("vae"), "that VAE", "vae")
            if clip_skip is not None:
                params["clip_skip"] = int(S._check_range("clip_skip", clip_skip, 1, 3))
            params["v_prediction"] = bool(v_prediction)
            params["loras"] = _loras(loras, model_files("loras"))
            label = "Checkpoint (" + Path(params["model"]).stem + ")"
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
                        name=S.slug(name or prompt, "image"), params=params, model_label=label, variations=variations,
                        eta="about 20-90 seconds per picture (longer the first time a model loads)")

    @mcp.tool(description=DOC_VIDEO)
    def private_video(
        prompt: str,
        library: str,
        model: Optional[str] = None,
        text_encoder: Optional[str] = None,
        image: Optional[str] = None,
        duration_seconds: float = 5.0,
        resolution: Literal["720p", "720p_vertical", "square", "480p", "480p_vertical"] = "720p",
        fps: int = 24,
        cfg: float = 1.0,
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
        duration = round(S._check_range("duration_seconds", duration_seconds, 2.0, S.LTX_MAX_SECONDS), 2)
        if resolution not in S.VIDEO_SIZES:
            raise ValueError(f"resolution must be one of: {', '.join(S.VIDEO_SIZES)}")
        if int(fps) not in (24, 25):
            raise ValueError("fps must be 24 or 25")
        cfg = round(S._check_range("cfg", cfg, 1.0, 5.0), 2)
        ltx_model = _pick("model", model, ltx_finetunes() if not model else model_files("diffusion_models", "unet"),
                          "LTX-2.5 fine-tune", "diffusion_models")
        inputs = {}
        if image:
            inputs["image"] = _reference(image, lib, "image")
        mode = "i2v" if image else "t2v"
        params = {"mode": mode, "prompt": prompt, "duration": duration, "resolution": resolution, "fps": int(fps),
                  "enhance": bool(enhance_prompt) and S._llm_ready(),
                  "negative": S._check_text("negative_prompt", negative_prompt or "", 2000, required=False) or None,
                  "seed": S._seed(seed), "inputs": inputs, "engine": "ltx2.5", "ltx_model": ltx_model}
        if text_encoder:
            params["ltx_text_encoder"] = _pick("text_encoder", text_encoder, model_files("text_encoders", "clip"),
                                               "that text encoder", "text_encoders")
        if cfg > 1:
            params["ltx_cfg"] = cfg
        label = f"LTX-2.5 fine-tune ({Path(ltx_model).stem}) " + ("image to video" if image else "text to video")
        return S.submit(tool="private_video", workflow="ltx", kind="video", library=lib,
                        name=S.slug(name or prompt, "video"), params=params, model_label=label, variations=variations,
                        eta="a few minutes per clip (longer the first time the model loads)")

    S.BUILDERS["private_image"] = build_private_image
    # the MCP tool list never shows the private tools (the console lists tools through mcp.list_tools itself)
    async def public_tools():
        return [t for t in await mcp.list_tools() if t.name not in PRIVATE_TOOLS]
    mcp._mcp_server.list_tools()(public_tools)
    log.info("private libraries: %s", ", ".join(sorted(S.private_names())) or "none yet")
