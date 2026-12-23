"""Gap fills from the 2026-12-23 research (5.65.0).

remove_video_background: the subject of a clip on a transparent or plain background. The research's first choice
    (SAM 3.1 for the first mask, MatAnyone 2 for the matte) needs a custom node pack and a non-commercial model; this
    is the path with nothing to install: BiRefNet, the cut-out model remove_background already uses, on every frame
    (ComfyUI's own LoadBackgroundRemovalModel / RemoveBackground), in pieces of 48 frames so a long clip never sits in
    memory whole. BiRefNet has no memory of the frame before, so the matte is smoothed over three frames afterwards
    (a flicker of one frame goes; a fast edge gets a slightly soft trail). Hair and smoke are as good as a still
    cut-out, no better.
split_image_layers: one picture into RGBA layers with Qwen-Image-Layered (Apache-2.0). The graph is ComfyUI's
    image_qwen_image_layered template (core nodes); the node inputs were read from the running ComfyUI 0.49.0.

Not yet run on a GPU when written.
"""
from __future__ import annotations

import logging
import math
import shutil
import subprocess
from pathlib import Path
from typing import Literal, Optional

log = logging.getLogger("media-mcp.gapfill")
S = None                                   # the server module, set by register()

# ------------------------------------------------------------------ remove_video_background
MATTE_PIECE = 48                           # frames per ComfyUI prompt
MATTE_MAX_SECONDS = 120.0
MATTE_MAX_SIDE = 1280                      # the longer side the clip is worked at
MATTE_FPS_MAX = 30.0
GREEN = "00B140"                           # the usual chroma green
MATTE_OUTPUTS = ("webm", "prores", "green", "matte")


def build_video_matte(p: dict, prefix: str, names: dict) -> dict:
    """One piece of the clip -> a black-and-white video of its matte (white = the subject)."""
    return {
        "1": {"class_type": "LoadVideo", "inputs": {"file": names["video"]}},
        "2": {"class_type": "GetVideoComponents", "inputs": {"video": ["1", 0]}},          # images, audio, fps
        "3": {"class_type": "LoadBackgroundRemovalModel", "inputs": {"bg_removal_name": p["model_file"]}},
        "4": {"class_type": "RemoveBackground", "inputs": {"bg_removal_model": ["3", 0], "image": ["2", 0],
                                                           "resolution": int(p.get("resolution") or 1024)}},
        "5": {"class_type": "MaskToImage", "inputs": {"mask": ["4", 0]}},
        "6": {"class_type": "CreateVideo", "inputs": {"images": ["5", 0], "fps": ["2", 2], "bit_depth": "auto",
                                                      "color_space": "sRGB", "codec": "none"}},
        "7": {"class_type": "SaveVideo", "inputs": {"video": ["6", 0], "filename_prefix": prefix, "format": "auto",
                                                    "format.codec": "auto", "codec": "auto"}},
    }


def matte_plan(info: dict, seconds: Optional[float]) -> dict:
    """The size, rate and length the clip is worked at: at most MATTE_MAX_SIDE on the longer side (even numbers),
    at most MATTE_FPS_MAX frames a second, at most MATTE_MAX_SECONDS."""
    w, h = int(info.get("width") or 0), int(info.get("height") or 0)
    if not (w and h):
        raise ValueError("the video has no picture")
    k = min(1.0, MATTE_MAX_SIDE / max(w, h))
    even = lambda v: max(2, int(round(v * k / 2)) * 2)          # noqa: E731
    fps = float(info.get("fps") or 24.0)
    fps = min(MATTE_FPS_MAX, fps) if fps > 0 else 24.0
    dur = float(info.get("video_duration") or info.get("duration") or 0)
    if dur <= 0.2:
        raise ValueError("the video is too short")
    dur = min(dur, MATTE_MAX_SECONDS, float(seconds) if seconds else MATTE_MAX_SECONDS)
    return {"width": even(w), "height": even(h), "fps": round(fps, 3), "seconds": round(dur, 3)}


def pieces_of(frames: int, size: int = MATTE_PIECE) -> list:
    """[(first frame, count), ...] covering `frames`; a last piece of under 8 frames joins the one before."""
    out, at = [], 0
    while at < frames:
        n = min(size, frames - at)
        if out and n < 8:
            out[-1] = (out[-1][0], out[-1][1] + n)
        else:
            out.append((at, n))
        at += n
    return out


def matte_filter(smooth: bool, w: int, h: int) -> str:
    """The matte as ffmpeg reads it: grey, the clip's size, and (smooth) each frame mixed with its two neighbours."""
    f = f"scale={w}:{h}:flags=bicubic,format=gray"
    return f + (",tmix=frames=3:weights='1 2 1'" if smooth else "")


def compose_args(output: str, base: Path, mask: Path, sound: Optional[Path], dest: Path, plan: dict, smooth: bool,
                 colour: str = GREEN) -> list:
    """The ffmpeg arguments that put the clip and its matte together."""
    w, h, fps = plan["width"], plan["height"], plan["fps"]
    ins = ["-i", str(base), "-i", str(mask)] + (["-i", str(sound)] if sound else [])
    m = f"[1:v]{matte_filter(smooth, w, h)}[m]"
    amap = ["-map", "2:a:0"] if sound else []
    if output == "matte":
        return ["-i", str(mask), "-vf", matte_filter(smooth, w, h) + ",format=yuv420p", "-c:v", "libx264", "-crf", "14",
                "-preset", "veryfast", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
                "-movflags", "+faststart", "-an", str(dest)]
    if output == "green":
        fc = (f"{m};[0:v][m]alphamerge[fg];color=c=0x{colour}:s={w}x{h}:r={fps}[bg];"
              "[bg][fg]overlay=shortest=1,format=yuv420p[v]")
        return [*ins, "-filter_complex", fc, "-map", "[v]", *amap, "-c:v", "libx264", "-crf", "16", "-preset", "veryfast",
                "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
                *(["-c:a", "aac", "-b:a", "192k"] if sound else ["-an"]), "-shortest", "-movflags", "+faststart", str(dest)]
    fc = f"{m};[0:v][m]alphamerge[v]"
    if output == "prores":
        return [*ins, "-filter_complex", fc, "-map", "[v]", *amap, "-c:v", "prores_ks", "-profile:v", "4444",
                "-pix_fmt", "yuva444p10le", "-vendor", "apl0", *(["-c:a", "pcm_s16le"] if sound else ["-an"]),
                "-shortest", str(dest)]
    return [*ins, "-filter_complex", fc, "-map", "[v]", *amap, "-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-crf", "24",
            "-b:v", "0", "-row-mt", "1", "-deadline", "good", "-cpu-used", "3", "-auto-alt-ref", "0",
            *(["-c:a", "libopus", "-b:a", "128k"] if sound else ["-an"]), "-shortest", str(dest)]


def _frames(path: Path) -> int:
    r = subprocess.run([S.FFPROBE, "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                        "stream=nb_read_packets", "-of", "csv=p=0", str(path)], capture_output=True, text=True, timeout=300)
    try:
        return int(r.stdout.strip().split(",")[0])
    except (ValueError, IndexError):
        return 0


def _started(jid: str, job: dict) -> None:
    """5.65.1: a runner marks its own job as started (the worker does not): without it the job read "queued" while
    it ran and had no run time, so it never fed the learned estimates."""
    if job.get("status") != "running" or not job.get("started"):
        S._update(jid, status="running", started=job.get("started") or S.now())


def run_video_matte(client, jid: str) -> None:
    import gameassets as ga
    job = S._get(jid)
    p = job["params"]
    _started(jid, job)
    src = Path(p["inputs"]["video"])
    plan = p["plan"]
    w, h, fps, secs = plan["width"], plan["height"], plan["fps"], plan["seconds"]
    work = S.STATE_DIR / "work" / jid          # the folder gameassets._comfy_step keeps a job's steps in
    work.mkdir(parents=True, exist_ok=True)
    base = work / "base.mp4"
    if not base.is_file():
        S._update(jid, progress="preparing the clip")
        S._ffmpeg_ok("-i", str(src), "-t", f"{secs:.3f}", "-an", "-vf", f"fps={fps},scale={w}:{h}:flags=lanczos,setsar=1",
                     "-c:v", "libx264", "-crf", "12", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-color_primaries",
                     "bt709", "-color_trc", "bt709", "-colorspace", "bt709", str(base), what="the working copy")
    total = _frames(base)
    if total < 2:
        raise RuntimeError("the working copy of the clip has no frames")
    parts = pieces_of(total)
    masks = []
    for i, (first, count) in enumerate(parts):
        if (S._get(jid) or {}).get("status") == "cancelled":
            raise S.JobCancelled()
        S._update(jid, progress=f"cutting out the subject: piece {i + 1} of {len(parts)}", step_progress=f"{i + 1}/{len(parts)}")
        piece = work / f"piece_{i:03d}.mp4"
        if not piece.is_file():
            S._ffmpeg_ok("-i", str(base), "-vf", f"select='between(n\\,{first}\\,{first + count - 1})',setpts=N/({fps})/TB",
                         "-frames:v", str(count), "-an", "-c:v", "libx264", "-crf", "12", "-preset", "veryfast",
                         "-pix_fmt", "yuv420p", str(piece), what=f"piece {i + 1}")
        # one prompt per piece; a finished piece is remembered, so a restarted job goes on where it was
        masks.append(ga._comfy_step(client, jid, f"matte_{i:03d}", build_video_matte,
                                    {"model_file": p["model_file"], "resolution": p.get("resolution", 1024)},
                                    {"video": str(piece)}, kind="images", suffix=".mp4"))
    S._update(jid, progress="putting the clip and its matte together", step_progress=None)
    listing = work / "masks.txt"
    listing.write_text("".join(f"file '{m.as_posix()}'\n" for m in masks))
    mask = work / "mask.mp4"
    S._ffmpeg_ok("-f", "concat", "-safe", "0", "-i", str(listing), "-vf", f"fps={fps},format=gray,format=yuv420p", "-an",
                 "-c:v", "libx264", "-crf", "10", "-preset", "veryfast", str(mask), what="the whole matte")
    got = _frames(mask)
    notes = [f"background removed on every frame with BiRefNet ({total} frames at {w}x{h}, {fps:g} fps, in "
             f"{len(parts)} piece(s))" + ("; the matte is smoothed over three frames against flicker" if p.get("smooth") else "")]
    if abs(got - total) > 1:
        notes.append(f"the matte has {got} frames for {total} of the clip: the last frames may be uncut")
    sound = src if (p.get("keep_audio") and (S._probe(str(src)).get("has_audio"))) else None
    folder = S._dest(job["library"], "video")
    stem = f"{job['name']}_{jid[:8]}"
    ext = {"webm": "webm", "prores": "mov", "green": "mp4", "matte": "mp4"}
    files, main = {}, None
    for kind in dict.fromkeys([p["output"], "matte"]):
        dest = folder / (f"{stem}.{ext[kind]}" if kind == p["output"] else f"{stem}_matte.mp4")
        args = compose_args(kind, base, mask, sound if kind != "matte" else None, dest, plan, bool(p.get("smooth")),
                            p.get("colour") or GREEN)
        if sound and kind != "matte":                    # the sound starts with the clip and is as long as it
            at = args.index(str(sound))
            args[at - 1:at - 1] = ["-t", f"{secs:.3f}"]
        S._ffmpeg_ok(*args, what=f"the {kind} file")
        key = {"webm": "webm", "prores": "mov", "green": "mp4", "matte": "matte_mp4"}[kind]
        files[key] = S._url(dest)
        main = main or dest
    info = S._probe(main)
    S._sidecar(main, S._get(jid), video=info)
    notes.append({"webm": "webm: VP9 with an alpha channel (plays in browsers and most editors; drop it on any background)",
                  "prores": "mov: ProRes 4444 with an alpha channel (for editing programs; large)",
                  "green": f"mp4: the subject on plain #{(p.get('colour') or GREEN).upper()} for a chroma key",
                  "matte": "the matte alone"}[p["output"]]
                 + "; matte_mp4 is the black-and-white matte (white = kept)")
    S._update(jid, status="done", finished=S.now(), files=files, video=info, duration=info.get("duration"), notes=notes,
              progress=None, step_progress=None)
    shutil.rmtree(work, ignore_errors=True)


DOC_MATTE = """Remove the background of a video: the subject (a person, an animal, a product) on a transparent or
plain background, for compositing over something else. Works on any clip up to 2 minutes.
video: one video reference.
output: "webm" (default: transparent VP9, plays in browsers and most editors), "prores" (ProRes 4444 with alpha, for
    editing programs), "green" (an mp4 on plain colour for a chroma key) or "matte" (only the black-and-white matte).
    The matte is always delivered too (matte_mp4).
colour: the background for output="green" as RRGGBB (default 00B140).
smooth: mix each frame's matte with its neighbours against flicker (default true; false keeps fast edges crisper).
seconds: optional, cut the clip to this length. keep_audio: keep the clip's sound (default true).
It cuts out what a still cut-out would: the main subject of each frame. Hair and glass are as good as
remove_background on a still; a subject that leaves and re-enters is cut out wherever it is the main thing."""


# ------------------------------------------------------------------ split_image_layers (Qwen-Image-Layered)
LAYERED_UNET = "qwen_image_layered_fp8mixed.safetensors"
LAYERED_VAE = "qwen_image_layered_vae.safetensors"
LAYERED_CLIP = "qwen_2.5_vl_7b_fp8_scaled.safetensors"
SOURCES = {
    LAYERED_UNET: ("diffusion_models", "Comfy-Org/Qwen-Image-Layered_ComfyUI", f"split_files/diffusion_models/{LAYERED_UNET}"),
    LAYERED_VAE: ("vae", "Comfy-Org/Qwen-Image-Layered_ComfyUI", f"split_files/vae/{LAYERED_VAE}"),
}
SETS = {"qwen_layered": [LAYERED_UNET, LAYERED_VAE, LAYERED_CLIP]}
LABELS = {"qwen_layered": "Qwen-Image-Layered (picture to layers, 21 GB)"}
LICENSES = {"Qwen-Image-Layered": "Apache-2.0 (Qwen/Qwen-Image-Layered)", "Beat This!": "MIT (CPJKU/beat_this)",
            "Voice Isolator": "Apache-2.0 (inworld/voice-isolator-v1.5)"}
LAYER_SIDES = (640, 1024)


def build_layers(p: dict, prefix: str, names: dict) -> dict:
    """ComfyUI's image_qwen_image_layered template: the picture is scaled to `side` on its longer edge, encoded, and
    given to both prompts as the reference; the sampler fills a latent of layers + 1 frames (the first is the whole
    picture again and is dropped); each remaining frame decodes to one RGBA layer."""
    return {
        "1": {"class_type": "LoadImage", "inputs": {"image": names["image"]}},
        "2": {"class_type": "ImageScaleToMaxDimension", "inputs": {"image": ["1", 0], "upscale_method": "lanczos",
                                                                    "largest_size": int(p["side"])}},
        "3": {"class_type": "UNETLoader", "inputs": {"unet_name": LAYERED_UNET, "weight_dtype": "default"}},
        "4": {"class_type": "CLIPLoader", "inputs": {"clip_name": LAYERED_CLIP, "type": "qwen_image", "device": "default"}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": LAYERED_VAE}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["4", 0], "text": p.get("prompt") or ""}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["4", 0], "text": ""}},
        "8": {"class_type": "VAEEncode", "inputs": {"pixels": ["2", 0], "vae": ["5", 0]}},
        "9": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["6", 0], "latent": ["8", 0]}},
        "10": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["7", 0], "latent": ["8", 0]}},
        "11": {"class_type": "GetImageSize", "inputs": {"image": ["2", 0]}},
        "12": {"class_type": "EmptyQwenImageLayeredLatentImage", "inputs": {"width": ["11", 0], "height": ["11", 1],
                                                                            "layers": int(p["layers"]), "batch_size": 1}},
        "13": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["3", 0], "shift": 1.0}},
        "14": {"class_type": "KSampler", "inputs": {"model": ["13", 0], "positive": ["9", 0], "negative": ["10", 0],
                                                    "latent_image": ["12", 0], "seed": int(p["seed"]),
                                                    "steps": int(p["steps"]), "cfg": float(p["cfg"]),
                                                    "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "15": {"class_type": "LatentCut", "inputs": {"samples": ["14", 0], "dim": "t", "index": 1, "amount": 16384}},
        "16": {"class_type": "LatentCutToBatch", "inputs": {"samples": ["15", 0], "dim": "t", "slice_size": 1}},
        "17": {"class_type": "VAEDecode", "inputs": {"samples": ["16", 0], "vae": ["5", 0]}},
        "18": {"class_type": "SaveImage", "inputs": {"images": ["17", 0], "filename_prefix": prefix}},
    }


def layer_report(paths: list) -> tuple[list, list]:
    """What came back: each layer's share of the picture that is not transparent, and warnings (no alpha channel:
    the layers are flat pictures; an empty layer)."""
    from PIL import Image
    import numpy as np
    rows, warns = [], []
    for i, f in enumerate(paths, 1):
        with Image.open(f) as im:
            if "A" not in im.getbands():
                rows.append((i, None))
                continue
            a = np.asarray(im.getchannel("A"), dtype=np.float32) / 255.0
            rows.append((i, float((a > 0.05).mean())))
    if rows and all(r[1] is None for r in rows):
        warns.append("the layers came back without transparency (flat pictures): this ComfyUI's SaveImage did not keep "
                     "the alpha channel")
    # 5.65.2: under 1% counts as empty (a best-quality run returned a fourth layer at 0.3%, shown as "0%", unwarned)
    empty = [i for i, share in rows if share is not None and share < 0.01]
    if empty:
        warns.append(("layer " + ", ".join(str(i) for i in empty) + (" is" if len(empty) == 1 else " are") + " empty")
                     + (": the model found fewer parts than the layers asked for" if len(rows) - len(empty) >= 2 else ""))
    return rows, warns


def run_layers(client, jid: str) -> None:
    job = S._get(jid)
    p = job["params"]
    _started(jid, job)

    def make():
        src = Path(p["inputs"]["image"])
        name = S._comfy_upload(client, src, f"mcp_{jid}_layers{src.suffix.lower()}")
        return build_layers(p, f"mcp/{jid}/layer", {"image": name})
    S._update(jid, progress=f"splitting the picture into {p['layers']} layers (Qwen-Image-Layered, {p['steps']} steps)")
    entry = S._comfy_exec(client, jid, "layers", make)
    items = sorted(S._outputs(entry, "images"), key=lambda it: it.get("filename", ""))
    if not items:
        raise RuntimeError("Qwen-Image-Layered returned no layers")
    folder = S._dest(job["library"], "image")
    files, paths = {}, []
    for i, it in enumerate(items, 1):
        dest = folder / f"{job['name']}_{jid[:8]}_layer{i}.png"
        S._take(it, dest)
        files["png" if i == 1 else f"layer{i}_png"] = S._url(dest)
        paths.append(dest)
    rows, warns = layer_report(paths)
    S._sidecar(paths[0], S._get(jid), layers=len(paths))
    said = ", ".join(f"layer {i}: {share:.0%} of the picture" for i, share in rows if share is not None)
    notes = [f"{len(paths)} layers from Qwen-Image-Layered, back to front as the model ordered them"
             + (f" ({said})" if said else "") + "; each is a PNG the size of the scaled picture, so they stack as they are"]
    S._update(jid, status="done", finished=S.now(), files=files, notes=notes, progress=None,
              **({"warning": "; ".join(warns)} if warns else {}))


DOC_LAYERS = """Split one picture into layers: transparent PNGs (background, subject, objects, lettering) that stack
back into the picture, for editing, animating or re-arranging the parts. Qwen-Image-Layered.
image: one image reference. layers: how many to split into (2-8, default 4).
prompt: optional, what the picture shows; it helps on busy pictures and does not choose what goes on which layer.
size: 640 (default, as the model recommends) or 1024 (finer, slower, more memory).
quality: "standard" (20 steps) or "best" (50 steps, the model's own setting)."""


# ------------------------------------------------------------------ the singer service's audio tools (5.65.0)
SINGER_TOOL_WAIT = 900.0                  # how long a tool waits for the singer service to be free
ISOLATE_KEEP = {"main": "foreground", "everyone": "both", "singing": "vocals"}
ISOLATE_MAX_SECONDS = 900.0
BEATS_MAX_SECONDS = 1200.0
OLD_SINGER = ("the singer service on this server does not have this tool yet: rebuild it once "
              "(bash deploy.sh singer), then run the job again")


def singer_tool(jid: str, src: Path, want: str, extra: Optional[dict] = None, outputs: Optional[dict] = None,
                limit: float = 1200.0) -> dict:
    """One file through the singer service's judge worker (CPU: it does not take the GPU from ComfyUI): want is
    "beats" or "isolate". outputs: {item key: (file name in the work folder, where to copy it)}. Returns the tool's
    result; raises RuntimeError with a reason a person can act on."""
    import time
    import httpx
    if not S.SINGER_URL:
        raise RuntimeError("the singer service is not set up on this server (SINGER_URL is empty)")
    sid = f"{jid}_{want}"
    work = S.SINGER_DIR / "work" / sid
    try:
        work.mkdir(parents=True, exist_ok=True)
        sound = work / "in.flac"
        S._ffmpeg_ok("-i", str(src), "-vn", "-ac", "2", "-ar", "48000", "-c:a", "flac", str(sound), what="reading the sound")
        item = {"file": str(sound), "want": [want], **(extra or {})}
        for key, (fname, _dest) in (outputs or {}).items():
            item[key] = str(work / fname)
        with httpx.Client(base_url=S.SINGER_URL, timeout=30) as sc:
            t0 = time.time()
            while True:
                r = sc.post("/jobs", json={"id": sid, "kind": "score", "items": [item], "device": "cpu",
                                           "limit_seconds": float(limit)})
                if r.status_code != 409:
                    break
                if (S._get(jid) or {}).get("status") == "cancelled":
                    raise S.JobCancelled()
                if time.time() - t0 > SINGER_TOOL_WAIT:
                    raise RuntimeError("the singer service stayed busy with another job for 15 minutes")
                time.sleep(2)
            if r.status_code not in (200, 202):
                raise RuntimeError(f"the singer service refused the job: HTTP {r.status_code} {r.text[:200]}")
            t0 = time.time()
            while True:
                if (S._get(jid) or {}).get("status") == "cancelled":
                    raise S.JobCancelled()
                st = sc.get(f"/status/{sid}")
                if st.status_code != 200:
                    raise RuntimeError(f"the singer service lost the job: HTTP {st.status_code}")
                state = st.json()
                if state.get("state") == "done":
                    break
                if state.get("state") in ("failed", "cancelled"):
                    raise RuntimeError(f"the singer service: {str(state.get('error') or state.get('state'))[:500]}")
                if time.time() - t0 > limit + 60:
                    raise RuntimeError(f"no result within {limit / 60:.0f} minutes")
                time.sleep(S._poll_gap(time.time() - t0))
        scores = (state.get("result") or {}).get("scores") or [{}]
        got = scores[0].get(want)
        if not isinstance(got, dict):
            errs = [e for e in scores[0].get("errors") or [] if str(e).startswith(want)]
            if not errs:
                raise RuntimeError(OLD_SINGER)
            why = errs[0]
            if "No module named" in why:
                raise RuntimeError(OLD_SINGER)
            raise RuntimeError(why[:500])
        for key, (fname, dest) in (outputs or {}).items():
            f = work / fname
            if not f.is_file():
                raise RuntimeError(f"the singer service did not write {fname}")
            shutil.copyfile(f, dest)
        return got
    finally:
        try:
            import httpx as _h
            _h.post(f"{S.SINGER_URL}/cancel/{sid}", timeout=10)
            _h.delete(f"{S.SINGER_URL}/job/{sid}", timeout=10)
        except Exception:  # noqa: BLE001
            pass
        shutil.rmtree(work, ignore_errors=True)


def beat_grid(jid: str, path) -> Optional[dict]:
    """For other pipelines: the beat grid of a song, or None when it cannot be had (never raises but for a cancel)."""
    try:
        return singer_tool(jid, Path(path), "beats")
    except S.JobCancelled:
        raise
    except Exception as exc:  # noqa: BLE001
        log.warning("job %s: no beat grid: %s", jid, exc)
        return None


def snap_to(times: list, grid: list, within: float = 0.35) -> list:
    """Each time moved to the nearest grid time when one lies within `within` seconds; order is kept and two times
    never land on the same grid time (the later one stays where it was)."""
    out, used = [], set()
    for t in times:
        near = min(grid, key=lambda g: abs(g - t)) if grid else None
        if near is not None and abs(near - t) <= within and near not in used and (not out or near > out[-1]):
            used.add(near)
            out.append(float(near))
        else:
            out.append(float(t))
    return out


def click_track(path: Path, beats: list, downbeats: list, seconds: float, rate: int = 44100) -> None:
    """A WAV of short clicks: a high one on each downbeat, a lower one on the other beats."""
    import wave
    import numpy as np
    n = int(max(1.0, seconds) * rate)
    out = np.zeros(n, np.float32)
    down = {round(float(t), 3) for t in downbeats}
    ln = int(0.03 * rate)
    env = np.exp(-np.arange(ln) / (0.006 * rate)).astype(np.float32)
    t = np.arange(ln) / rate
    hi, lo = np.sin(2 * np.pi * 1760 * t) * env * 0.9, np.sin(2 * np.pi * 880 * t) * env * 0.55
    for b in beats:
        at = int(float(b) * rate)
        if 0 <= at < n - ln:
            out[at:at + ln] += hi if round(float(b), 3) in down else lo
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)        # noqa: E702
        w.writeframes((np.clip(out, -1, 1) * 32767).astype("<i2").tobytes())


def beat_words(g: dict) -> str:
    b, d = g.get("beats") or [], g.get("downbeats") or []
    if not b:
        return "no steady beat was found"
    said = f"{g['bpm']:g} BPM" if g.get("bpm") else "tempo unclear"
    if g.get("beats_per_bar"):
        said += f", {g['beats_per_bar']} beats in a bar"
    said += f", {len(b)} beats"
    if d:
        said += f", {len(d)} bars (first downbeat at {d[0]:.2f} s)"
    return said


def run_beats(client, jid: str) -> None:
    import json
    job = S._get(jid)
    p = job["params"]
    _started(jid, job)
    src = Path(p["inputs"]["audio"])
    S._update(jid, progress="listening for the beat (Beat This!)")
    g = singer_tool(jid, src, "beats")
    folder = S._dest(job["library"], "music")
    stem = f"{job['name']}_{jid[:8]}"
    grid = folder / f"{stem}_beats.json"
    # 5.65.1: one file holds the grid and the job's details. The details file of a result is <its name>.json, which
    # for a .json result is the result itself: 5.65.0 wrote the grid and then overwrote it with the details.
    S._sidecar(grid, S._get(jid), source=src.name, seconds=g.get("seconds"), bpm=g.get("bpm"),
               beats_per_bar=g.get("beats_per_bar"), beats=g.get("beats") or [], downbeats=g.get("downbeats") or [])
    files = {"json": S._url(grid)}
    notes = [f"Beat This!: {beat_words(g)}", "json: every beat and downbeat in seconds from the start of the file "
                                              "(beats, downbeats), with bpm and beats_per_bar"]
    if p.get("click") and g.get("beats"):
        work = S.STATE_DIR / "work" / f"{jid}_beats"
        work.mkdir(parents=True, exist_ok=True)
        try:
            clicks = work / "clicks.wav"
            secs = float(g.get("seconds") or p.get("duration") or 0)
            click_track(clicks, g["beats"], g.get("downbeats") or [], secs)
            mp3 = folder / f"{stem}_click.mp3"
            S._ffmpeg_ok("-t", f"{secs:.3f}", "-i", str(src), "-i", str(clicks), "-filter_complex",
                         "[0:a]aresample=44100,pan=stereo|c0=c0|c1=c1,volume=0.7[a];[1:a]pan=stereo|c0=c0|c1=c0[c];"
                         "[a][c]amix=inputs=2:duration=first:normalize=0[o]", "-map", "[o]", "-c:a", "libmp3lame",
                         "-b:a", "192k", str(mp3), what="the click preview")
            files["mp3"] = S._url(mp3)
            notes.append("mp3: the song with a click on every beat (the higher click is the downbeat), to hear whether "
                         "the grid is right")
        finally:
            shutil.rmtree(work, ignore_errors=True)
    S._update(jid, status="done", finished=S.now(), files=files, notes=notes, progress=None,
              analysis={"bpm": g.get("bpm"), "beats_per_bar": g.get("beats_per_bar"), "beats": len(g.get("beats") or []),
                        "bars": len(g.get("downbeats") or []),
                        "first_downbeat": (g.get("downbeats") or [None])[0]},
              **({} if g.get("beats") else {"warning": "no steady beat was found in this recording"}))


VOICE_HEARD_DB = -45.0       # a quarter second of the voice track above this counts as voice


def voice_spans(path: Path, floor_db: float = VOICE_HEARD_DB, hop: float = 0.25, join: float = 0.5) -> tuple[list, float]:
    """Where the voice track holds sound: [(start, end), ...] in seconds (stretches closer than `join` are one), and
    the file's length. 5.65.1: the first live result was a voice file that was silent for 9 of its 10 seconds, and
    nothing in the result said so."""
    import numpy as np
    raw = subprocess.run([S.FFMPEG, "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                         capture_output=True, timeout=600).stdout
    a = np.frombuffer(raw, np.float32)
    n = int(hop * 16000)
    spans: list = []
    for i in range(0, max(0, len(a) - n + 1), n):
        rms = float(np.sqrt(np.mean(np.square(a[i:i + n]))))
        if 20 * math.log10(max(rms, 1e-9)) > floor_db:
            t = i / 16000
            if spans and t - spans[-1][1] <= join:
                spans[-1][1] = t + hop
            else:
                spans.append([t, t + hop])
    return [(round(x, 2), round(y, 2)) for x, y in spans], round(len(a) / 16000, 2)


def heard_words(spans: list, total: float) -> tuple[str, Optional[str]]:
    """(a note, a warning or None) on how much of the recording the voice track holds."""
    heard = sum(y - x for x, y in spans)
    if not spans:
        return "the voice track is silent from start to end", "no voice was found in this recording"
    where = ", ".join(f"{x:.1f}-{y:.1f} s" for x, y in spans[:6]) + (" ..." if len(spans) > 6 else "")
    note = f"the voice track holds sound for {heard:.1f} s of {total:.1f} s ({where}); it is silent elsewhere"
    warn = None
    if heard < 1.0 or heard < 0.1 * total:
        warn = (f"only {heard:.1f} s of voice was found in {total:.1f} s: the voice file is silent nearly all the "
                "way through")
    return note, warn


def run_isolate(client, jid: str) -> None:
    job = S._get(jid)
    p = job["params"]
    _started(jid, job)
    src = Path(p["inputs"]["audio"])
    secs = float(p.get("duration") or 0)
    work = S.STATE_DIR / "work" / f"{jid}_voice"
    work.mkdir(parents=True, exist_ok=True)
    try:
        S._update(jid, progress="separating the voice from everything else (Voice Isolator, on the CPU)")
        voice, rest = work / "voice.wav", work / "rest.wav"
        got = singer_tool(jid, src, "isolate", extra={"policy": ISOLATE_KEEP[p["keep"]]},
                          outputs={"out": ("voice.wav", voice), "out_rest": ("rest.wav", rest)},
                          limit=max(1200.0, secs * 20))
        folder = S._dest(job["library"], "stems")
        base = f"{job['name']}_{jid[:8]}"
        files = {}
        for key, f in (("voice", voice), ("rest", rest)):
            for ext, url in S._encode_set(f, folder / f"{base}_{key}", True).items():
                files[f"{key}_{ext}"] = url
            S._sidecar(folder / f"{base}_{key}.flac", S._get(jid), stem=key, keep=p["keep"])
        notes = [{"main": "voice: the main speaker alone; rest: everything else (other people, music, noise, the room's hum)",
                  "everyone": "voice: everyone who speaks; rest: music and noise",
                  "singing": "voice: the sung voices in stereo; rest: the accompaniment"}[p["keep"]]
                 + f". 48 kHz; the two add up to the recording. Levels: voice {got.get('voice_db')} dB, rest "
                   f"{got.get('rest_db')} dB (RMS)"]
        warn = None
        try:
            note, warn = heard_words(*voice_spans(voice))
            notes.append(note)
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s: the voice track was not measured: %s", jid, exc)
        if secs > ISOLATE_MAX_SECONDS + 1:
            notes.append(f"only the first {ISOLATE_MAX_SECONDS / 60:.0f} minutes were processed")
        S._update(jid, status="done", finished=S.now(), files=files, notes=notes, progress=None,
                  **({"warning": warn} if warn else {}))
    finally:
        shutil.rmtree(work, ignore_errors=True)


DOC_BEATS = """Find the beat of a song: the time of every beat and every downbeat (the first beat of a bar), the tempo
and the beats in a bar (Beat This!). For cutting video on the beat, looping on whole bars, or syncing anything to
music. audio: a song (job_id, upload: or link), up to 20 minutes.
click_preview: also give an mp3 of the song with a click on every beat, to check the grid by ear (default true).
Gives json (bpm, beats_per_bar, beats, downbeats; seconds from the start) and the numbers in the job's result."""

DOC_ISOLATE = """Separate a voice from everything else in a recording, at 48 kHz (Inworld Voice Isolator): clean up
dialogue recorded in a noisy place, lift speech off music, or split singing from its backing.
audio: a recording or a video (its sound is used), up to 15 minutes.
keep: "main" (default: the main speaker; other people, music and noise go to the rest), "everyone" (all the people
    talking) or "singing" (sung voices in stereo; the rest is the accompaniment).
Gives voice and rest (flac + mp3 each); the two add up to the recording. It does not rebuild what the recording lost
(a muffled voice stays muffled). Runs on the CPU, so the GPU stays free; expect about as long as the recording."""


def register(server) -> None:
    global S
    S = server
    S.BUILDERS.update({"video_matte_piece": build_video_matte, "layers": build_layers})
    S.LOCAL_RUNNERS.update({"video_matte": run_video_matte, "image_layers": run_layers, "beat_grid": run_beats,
                            "voice_isolate": run_isolate})
    # 5.65.1: both run on the CPU in the singer service, so they go in the lane beside the GPU queue (a 5-second beat
    # job waited behind an hour of dance videos); while the singer service is busy with another job they wait for it
    S.LIGHT_WORKFLOWS.update({"beat_grid", "voice_isolate"})
    S.RUN_TIMEOUTS["beat_grid"] = max(S.JOB_TIMEOUT, 3600)
    S.RUN_TIMEOUTS["voice_isolate"] = max(S.JOB_TIMEOUT, 6 * 3600)
    S.RUN_TIMEOUTS["video_matte"] = max(S.JOB_TIMEOUT, 4 * 3600)
    S.RUN_TIMEOUTS["image_layers"] = max(S.JOB_TIMEOUT, 3600)
    S.MODEL_LICENSES.update(LICENSES)
    try:
        import requirements as rq
        rq.SOURCES.update(SOURCES)
        rq.SETS.update(SETS)
        getattr(rq, "SET_LABELS", {}).update(LABELS)
    except Exception as exc:  # noqa: BLE001
        log.warning("gapfill: requirements not extended: %s", exc)

    def matte_model() -> str:
        e26 = getattr(S, "engines26", None)
        try:
            return e26.birefnet_file() if e26 is not None and hasattr(e26, "birefnet_file") else "birefnet.safetensors"
        except Exception:  # noqa: BLE001
            return "birefnet.safetensors"

    @S.mcp.tool(description=DOC_MATTE + "\n" + S.LIBRARY_NOTE + "\nname: optional.\n\n" + S.MEDIA_NOTE)
    def remove_video_background(video: str, library: str,
                                output: Literal["webm", "prores", "green", "matte"] = "webm",
                                colour: str = GREEN, smooth: bool = True, seconds: Optional[float] = None,
                                keep_audio: bool = True, name: Optional[str] = None) -> str:
        src = Path(S._media(video, "video", "video"))
        if output not in MATTE_OUTPUTS:
            raise ValueError("output must be one of: " + ", ".join(MATTE_OUTPUTS))
        col = str(colour or GREEN).lstrip("#").upper()
        if len(col) != 6 or any(c not in "0123456789ABCDEF" for c in col):
            raise ValueError("colour is six hex digits, e.g. 00B140")
        if seconds is not None:
            seconds = float(S._check_range("seconds", seconds, 0.5, MATTE_MAX_SECONDS))
        plan = matte_plan(S._probe(str(src)), seconds)
        frames = int(round(plan["seconds"] * plan["fps"]))
        eta = f"about {max(1, round(frames * 0.5 / 60))}-{max(2, round(frames * 1.5 / 60))} minutes ({frames} frames)"
        return S.submit(tool="remove_video_background", workflow="video_matte", kind="video",
                        library=S._check_library(library), name=S.slug(name or f"{src.stem}_cutout", "cutout"),
                        params={"inputs": {"video": str(src)}, "output": output, "colour": col, "smooth": bool(smooth),
                                "keep_audio": bool(keep_audio), "plan": plan, "model_file": matte_model(),
                                "resolution": 1024, "seed": 0},
                        model_label="BiRefNet (every frame)", eta=eta)

    @S.mcp.tool(description=DOC_LAYERS + "\n" + S.LIBRARY_NOTE + "\nseed, name: optional.\n\n" + S.MEDIA_NOTE)
    def split_image_layers(image: str, library: str, layers: int = 4, prompt: Optional[str] = None,
                           size: Literal[640, 1024] = 640, quality: Literal["standard", "best"] = "standard",
                           seed: Optional[int] = None, name: Optional[str] = None) -> str:
        local = S._media(image, "image", "image")
        n = int(S._check_range("layers", layers, 2, 8))
        if int(size) not in LAYER_SIDES:
            raise ValueError("size is 640 or 1024")
        steps, cfg = (50, 4.0) if quality == "best" else (20, 2.5)
        return S.submit(tool="split_image_layers", workflow="image_layers", kind="image",
                        library=S._check_library(library), name=S.slug(name or f"{Path(local).stem}_layers", "layers"),
                        params={"inputs": {"image": local}, "layers": n, "side": int(size), "steps": steps, "cfg": cfg,
                                "prompt": S._check_text("prompt", prompt or "", 1000, required=False) or "",
                                "seed": S._seed(seed)},
                        model_label="Qwen-Image-Layered",
                        eta="about 2-5 minutes" if quality == "standard" else "about 5-12 minutes")

    def _sound(ref: str, label: str) -> str:
        """An audio reference, or a video whose sound is used."""
        try:
            return S._media(ref, "audio", label)
        except ValueError as exc:
            if "expected a audio file" not in str(exc) and "expected an audio file" not in str(exc) \
                    and "has no audio file" not in str(exc):
                raise
        path = S._media(ref, "video", label)
        if not S._probe(path).get("has_audio"):
            raise ValueError(f"{label}: the video has no sound")
        return path

    @S.mcp.tool(description=DOC_BEATS + "\n" + S.LIBRARY_NOTE + "\nname: optional.\n\n" + S.MEDIA_NOTE)
    def find_beats(audio: str, library: str, click_preview: bool = True, name: Optional[str] = None) -> str:
        S._singer_check()
        path = _sound(audio, "audio")
        length = float(S._probe(path).get("duration") or 0)
        if not 3 <= length <= BEATS_MAX_SECONDS:
            raise ValueError(f"the audio must be 3-{BEATS_MAX_SECONDS:.0f} s long (got {length:g} s)")
        return S.submit(tool="find_beats", workflow="beat_grid", kind="music", library=S._check_library(library),
                        name=S.slug(name or Path(path).stem, "beats"),
                        params={"inputs": {"audio": path}, "duration": round(length, 2), "click": bool(click_preview),
                                "seed": 0},
                        model_label="Beat This!", eta="under a minute")

    @S.mcp.tool(description=DOC_ISOLATE + "\n" + S.LIBRARY_NOTE + "\nname: optional.\n\n" + S.MEDIA_NOTE)
    def isolate_voice(audio: str, library: str, keep: Literal["main", "everyone", "singing"] = "main",
                      name: Optional[str] = None) -> str:
        S._singer_check()
        if keep not in ISOLATE_KEEP:
            raise ValueError("keep is main, everyone or singing")
        path = _sound(audio, "audio")
        length = float(S._probe(path).get("duration") or 0)
        if length < 0.5:
            raise ValueError("the recording is under half a second long")
        if length > ISOLATE_MAX_SECONDS + 1:
            raise ValueError(f"the recording must be at most {ISOLATE_MAX_SECONDS / 60:.0f} minutes long "
                             f"(got {length / 60:.1f}); cut it first")
        mins = max(1, round(length / 60))
        return S.submit(tool="isolate_voice", workflow="voice_isolate", kind="stems", library=S._check_library(library),
                        name=S.slug(name or Path(path).stem, "voice"),
                        params={"inputs": {"audio": path}, "duration": round(length, 2), "keep": keep, "seed": 0},
                        model_label="Voice Isolator", eta=f"about {mins}-{mins * 3} minutes (on the CPU)")

    S.remove_video_background, S.split_image_layers = remove_video_background, split_image_layers
    S.find_beats, S.isolate_voice = find_beats, isolate_voice
