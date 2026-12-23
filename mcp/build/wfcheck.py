"""Workflow check (v5.27): build every built-in ComfyUI graph with sample settings and check it against the running
ComfyUI's node definitions (/object_info), without running anything.

For each graph: every node class exists (else a node pack is missing or a node was renamed), every required input is
there, every typed value fits (combo choices, number ranges, dynamic-combo options and their sub-inputs), and every
link points at an existing node and output of a compatible type. A combo value that names a model file which isn't
installed is a warning ("model missing", which the Models page installs), not an error.

Runs on demand (console button, POST /api/wfcheck), and by itself after media-mcp starts and whenever ComfyUI reports a
different version than the last check: an update that breaks a graph shows up on the Health page and in media_status
before a job fails. The result is kept in state/wfcheck.json."""
from __future__ import annotations

import json
import logging
import math
import struct
import threading
import time
import wave
import zlib
from pathlib import Path

import httpx

S = None
log = logging.getLogger("media-mcp")
MODEL_EXT = (".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf", ".onnx", ".sft")
_LOCK = threading.Lock()
_STATE: dict = {"running": False}


def _file() -> Path:
    return S.STATE_DIR / "wfcheck.json"


def last() -> dict:
    try:
        return json.loads(_file().read_text())
    except (OSError, json.JSONDecodeError):
        return {}


# ------------------------------------------------------------------ sample inputs
def _png(path: Path, w: int = 64, h: int = 64) -> None:
    row = b"\x00" + bytes([120, 140, 160] * w)
    data = zlib.compress(row * h)
    def chunk(tag, body):
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", data) + chunk(b"IEND", b""))


def _wav(path: Path, seconds: float = 4.0) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        n = int(16000 * seconds)
        w.writeframes(b"".join(struct.pack("<h", int(3000 * math.sin(i / 8.0))) for i in range(n)))


def _samples() -> dict:
    """Small sample files in the upload folder (made once): what the sample tool calls point at."""
    S.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    img = S.UPLOAD_DIR / "wfcheck_image.png"
    if not img.is_file():
        _png(img, 512, 512)
    out["image"] = f"upload:{img.name}"
    aud = S.UPLOAD_DIR / "wfcheck_audio.wav"
    if not aud.is_file():
        _wav(aud, 6.0)
    out["audio"] = f"upload:{aud.name}"
    vid = S.UPLOAD_DIR / "wfcheck_video.mp4"
    if not vid.is_file():
        S._ffmpeg_ok("-f", "lavfi", "-i", "testsrc2=size=320x240:rate=24:duration=3", "-f", "lavfi", "-i",
                     "sine=frequency=330:duration=3", "-shortest", "-c:v", "libx264", "-preset", "ultrafast",
                     "-pix_fmt", "yuv420p", "-c:a", "aac", str(vid), what="the check's sample video")
    out["video"] = f"upload:{vid.name}"
    return out


def cases(m: dict) -> list[tuple[str, str, dict]]:
    """(label, tool, arguments) for every built-in graph. Private presets are the user's own and are left out."""
    lib, per = "game", "personal"
    return [
        ("song (ACE-Step turbo)", "generate_music", dict(caption="upbeat pop", lyrics="[verse]\nla la la", duration_seconds=30, library=lib, engine="ace")),
        ("song (ACE-Step high)", "generate_music", dict(caption="upbeat pop", lyrics="[verse]\nla la la", duration_seconds=30, quality="high", library=lib, engine="ace")),
        ("background music (Stable Audio)", "generate_bgm", dict(prompt="calm piano", duration_seconds=20, library=lib)),
        ("sound effect (Stable Audio Small)", "generate_sfx", dict(prompt="door creak", duration_seconds=3, model="small", library=lib)),
        ("sound effect (Stable Audio Medium)", "generate_sfx", dict(prompt="door creak", duration_seconds=3, model="medium", library=lib)),
        ("picture (FLUX 3 Klein)", "generate_image", dict(prompt="a red fox", library=lib)),
        ("picture, cut out (Klein + BiRefNet)", "generate_image", dict(prompt="a red fox", transparent_background=True, library=lib)),
        ("picture (Krea 2)", "generate_image", dict(prompt="a red fox", model="krea", library=lib)),
        ("picture, style reference (Krea 2)", "generate_image", dict(prompt="a red fox", style_reference=m["image"], library=lib)),
        ("edit (Klein, 2 pictures)", "edit_image", dict(prompt="put the first in the second", images=[m["image"], m["image"]], library=lib)),
        ("remove background (BiRefNet)", "remove_background", dict(image=m["image"], library=lib)),
        ("upscale picture (SeedVR2 7B)", "upscale_image", dict(image=m["image"], library=lib)),
        ("upscale picture (SeedVR2 3B)", "upscale_image", dict(image=m["image"], model="3b", library=lib)),
        ("smooth video (FILM)", "interpolate_video", dict(video=m["video"], library=per)),
        ("video from text", "generate_video", dict(prompt="a fox runs", duration_seconds=5, library=per)),
        ("video from text (LTX-2.3)", "generate_video", dict(prompt="a fox runs", duration_seconds=5, engine="ltx2.3", library=per)),
        ("video from a picture", "generate_video", dict(prompt="a fox runs", image=m["image"], duration_seconds=5, library=per)),
        ("lip-sync (LTX-2.3)", "generate_video", dict(prompt="a fox sings", image=m["image"], audio=m["audio"], duration_seconds=5, library=per)),
        ("speech (VoxCPM2)", "generate_speech", dict(text="Hello there.", voice_description="calm voice", library=lib)),
        ("speech, cloned (VoxCPM2)", "generate_speech", dict(text="Hello there.", voice=m["audio"], library=lib)),
        ("speech (Breeze)", "generate_speech", dict(text="Hello there.", engine="breeze", voice_description="calm voice", library=per)),
        ("3D model (TRELLIS.2 + Hi3D)", "generate_3d_model", dict(image=m["image"], library=lib)),
        ("3D model (Pixal3D)", "generate_3d_model", dict(image=m["image"], model="pixal3d", library=lib)),
        ("picture (Qwen-Image 2.1 Turbo)", "generate_image", dict(prompt="a red fox", model="qwen", library=lib)),
        ("picture (Qwen-Image 2.1)", "generate_image", dict(prompt="a red fox", model="qwen_hq", library=lib)),
        ("edit (Qwen-Image 2.1, 3 pictures)", "edit_image", dict(prompt="put the first in the second", model="qwen",
                                                              images=[m["image"]] * 3, library=lib)),
        ("song (MiniMax Music 3)", "generate_music", dict(caption="upbeat pop", lyrics="[verse]\nla la la", duration_seconds=30,
                                                         engine="minimax", library=lib)),
        ("song (YuE2)", "generate_music", dict(caption="English, female vocal, pop", lyrics="[verse]\nla la la",
                                              duration_seconds=30, engine="yue2", library=lib)),
        ("song cover (YuE2 Music Cover)", "generate_music", dict(caption="English, male vocal, jazz", lyrics="[verse]\nla la",
                                                                duration_seconds=30, engine="yue2", cover_of=m["audio"],
                                                                library=lib)),
    ]


def _direct(m: dict) -> list[tuple[str, str, dict, dict]]:
    """Graphs built inside pipelines: (label, builder, params, input names)."""
    out = [("speech transcript (Whisper)", "transcribe", {"inputs": {"audio": "x"}, "seed": 0}, {"audio": "wfcheck_audio.wav"})]
    m3 = __import__("sys").modules.get("mesh3d")
    if m3 is not None:                  # several views: framed in media-mcp, so the graph is built directly
        chosen, _ = m3.pick_files("pixal3d_mv", True)
        files = {r: chosen.get(r) or m3.FILES[r][1][0] for r in m3.roles("pixal3d_mv", True)}
        out.append(("3D model from several views (Pixal3D multi-view + Hi3D)", "mesh3d",
                    {"model": "pixal3d_mv", "files": files, "seed": 1, "detail": "1024", "game_faces": 20000,
                     "texture": True, "texture_size": 1024, "keep_detail": True, "shape_resolution": 1024, "steps": 25},
                    {"image": "wfcheck_image.png", "view_left": "wfcheck_image.png", "view_back": "wfcheck_image.png"}))
        chosen, _ = m3.pick_files("pixal3d_mv", True, "direct3d")
        files = {r: chosen.get(r) or m3.FILES[r][1][0] for r in m3.roles("pixal3d_mv", True, "direct3d")}
        out.append(("3D model from several views (Pixal3D multi-view + Direct3D-V3)", "mesh3d_d3d",
                    {"model": "pixal3d_mv", "refiner": "direct3d", "files": files, "seed": 1, "detail": "1024",
                     "game_faces": 20000, "texture": True, "texture_size": 1024, "keep_detail": True,
                     "shape_resolution": 1024, "steps": 25},
                    {"image": "wfcheck_image.png", "view_left": "wfcheck_image.png", "view_back": "wfcheck_image.png",
                     "view_right": "wfcheck_image.png"}))
    ga = __import__("sys").modules.get("gameassets")
    if ga is not None:
        out += [("masked repaint (Klein: textures, paint_image)", "klein_inpaint", {"prompt": "stone", "seed": 1, "denoise": 0.55},
                 {"image": "wfcheck_image.png", "mask": "wfcheck_image.png"}),
                ("turnaround view (Qwen-Image-Edit 2511)", "qwen_angle", {"prompt": "<sks> back view eye-level shot medium shot", "seed": 1},
                 {"image": "wfcheck_image.png"}),
                ("upscale video (SeedVR2 3B)", "seedvr2_video", {"multiplier": 2.0, "seed": 1}, {"video": "wfcheck_video.mp4"})]
        if "relayvsr_video" in S.BUILDERS:
            out += [("upscale video (RelayVSR 2x)", "relayvsr_video", {"scale": 2, "seed": 1}, {"video": "wfcheck_video.mp4"}),
                    ("upscale video (RelayVSR 4x)", "relayvsr_video", {"scale": 4, "seed": 1}, {"video": "wfcheck_video.mp4"})]
    if "ideogram" in S.BUILDERS:          # engines26: Ideogram 4.6 (ComfyUI 0.48+), InfiniteTalk windows
        out += [("picture (Ideogram 4.6)", "ideogram", {"prompt": "a poster that says HELLO", "aspect": "2:3",
                                                        "megapixels": 1.0, "seed": 1, "enhance": True}, {}),
                ("edit (Ideogram 4.6)", "ideogram", {"prompt": "make it night", "seed": 1, "enhance": True},
                 {"image0": "wfcheck_image.png"}),
                ("performance window (InfiniteTalk)", "infinitetalk", {"prompt": "she sings", "length": 81, "seed": 1},
                 {"image": "wfcheck_image.png", "audio": "wfcheck_audio.wav",
                  **{f"prev{i}": "wfcheck_image.png" for i in range(9)}})]
    if "hvf" in S.BUILDERS and m3 is not None:      # engines27 (5.45.0): new voices, foley, built-in Direct3D-V3
        ref = {"voice_wf": "wfcheck_audio.wav"}
        line = {"text": "(warm) Hello there. [Laughter]", "voice_key": "voice_wf", "transcript": "Hello."}
        sp = {"quality": "standard", "cfg": 2.0, "seed": 1, "inputs": {}}
        out += [("speech (Ming-3.0)", "speech", dict(sp, engine="ming", lines=[{"text": "Hello there.",
                                                                                "description": "calm voice"}]), {}),
                ("speech, cloned (Ming-3.0 tiny)", "speech", dict(sp, engine="ming", quality="high", lines=[line]), ref),
                ("speech, cloned (Drama 3)", "speech", dict(sp, engine="drama", lines=[line]), ref),
                ("speech, cloned without transcript (Drama 3 + Qwen3-ASR)", "speech",
                 dict(sp, engine="drama", lines=[dict(line, transcript=None)]), ref),
                ("sound from video (HunyuanVideo-Foley)", "hvf", {"length": 5.0, "seed": 1, "prompt": "rain"},
                 {"video": "wfcheck_video.mp4"})]
        chosen, _ = m3.pick_files("pixal3d_mv", True)
        files = {r: chosen.get(r) or m3.FILES[r][1][0] for r in m3.roles("pixal3d_mv", True)}
        out.append(("3D model from several views (Pixal3D multi-view + Direct3D-V3 built-in)", "mesh3d",
                    {"model": "pixal3d_mv", "refiner": "direct3d_native", "files": files, "seed": 1, "detail": "1024",
                     "game_faces": 20000, "texture": True, "texture_size": 1024, "keep_detail": True,
                     "shape_resolution": 1024, "steps": 25},
                    {"image": "wfcheck_image.png", "view_left": "wfcheck_image.png", "view_back": "wfcheck_image.png",
                     "view_right": "wfcheck_image.png"}))
        # 5.47.0: the game mesh by LATO.2, the clay render for the refiner, fdg guidance, adaptive unwrap
        chosen, _ = m3.pick_files("trellis2", True, "direct3d_native")
        files = {r: chosen.get(r) or m3.FILES[r][1][0] for r in m3.roles("trellis2", True, "direct3d_native")}
        out.append(("3D model: clay render, Direct3D-V3 fdg, LATO.2 game mesh", "mesh3d",
                    {"model": "trellis2", "refiner": "direct3d_native", "files": files, "seed": 1, "detail": "1024",
                     "game_faces": 20000, "texture": True, "texture_size": 1024, "keep_detail": True,
                     "shape_resolution": 1024, "steps": 25, "clean_mesh": True, "game_mesh": "lato2",
                     "clay_use": "refiner", "d3d_guidance": "fdg", "d3d_guidance_node": True, "refine_strength": 0.8,
                     "unwrap_method": "adaptive", "clean_resolution": 1024},
                    {"image": "wfcheck_image.png", "clay_image": "wfcheck_image.png"}))
        # 5.62.0: Direct3D-V3 1.1 on the built-in nodes with its own recipe (int8 stages, CFGOverride + lcm), 1536,
        # the clean-up at 1536 and a 2M-face bake source
        out.append(("3D model: Direct3D-V3 1.1 int8 at 1536, clean-up at 1536", "mesh3d",
                    {"model": "trellis2", "refiner": "direct3d_native", "files": files, "seed": 1, "detail": "1536",
                     "game_faces": 20000, "texture": True, "texture_size": 1024, "keep_detail": True,
                     "shape_resolution": 1024, "steps": 25, "clean_mesh": True, "d3d_version": "1.1",
                     "d3d_precision": "int8", "d3d_guidance": "auto", "clean_resolution": "auto"},
                    {"image": "wfcheck_image.png"}))
        out.append(("3D model: shape from the clay render, colours from the picture", "mesh3d",
                    {"model": "trellis2", "refiner": "none", "files": files, "seed": 1, "detail": "1024",
                     "game_faces": 20000, "texture": True, "texture_size": 1024, "keep_detail": False,
                     "shape_resolution": 1024, "steps": 25, "clean_mesh": True, "clay_use": "shape"},
                    {"image": "wfcheck_image.png", "clay_image": "wfcheck_image.png"}))
    if "assembly_segment" in S.BUILDERS:  # 5.48.0: create_3d_assembly part segmentation
        out.append(("3D parts: P3-SAM segmentation + X-Part", "assembly_segment", {"seed": 1, "xpart": True},
                    {"model": "wfcheck_model.glb"}))
    if "ace_flash" in S.BUILDERS:         # engines28 (5.49.0, ComfyUI 0.49)
        out += [("song (ACE-Music V1 Flash)", "ace_flash", {"caption": "warm indie pop, piano, 96 BPM",
                                                            "lyrics": "[Verse]\nHello there", "sung": True,
                                                            "duration": 30.0, "seed": 1}, {}),
                ("cut-out with a soft matte (RMBG 3.0)", "rmbg3", {"seed": 1}, {"image": "wfcheck_image.png"}),
                ("mask from a text query (WeVisOne-VL)", "wevis_segment", {"query": "the person", "seed": 0},
                 {"image": "wfcheck_image.png"}),
                ("object removal (LTX-2.3 + Obscura Remova)", "remove_object",
                 {"object": "the cup", "size": "landscape", "frames": 49, "strength": 2.0, "keep_audio": False,
                  "has_audio": False, "seed": 1}, {"video": "wfcheck_video.mp4"})]
    if "skintokens" in S.BUILDERS:        # 5.47.0: rig_3d_model method="skintokens"
        out.append(("rig (SkinTokens)", "skintokens", {"seed": 1}, {"model": "wfcheck_model.glb"}))
    if "animate2" in S.BUILDERS:          # bodymotion (5.46.0): dance and whole-body singing
        img, vid, aud = "wfcheck_image.png", "wfcheck_video.mp4", "wfcheck_audio.wav"
        out += [("dance window, copied moves (Wan Animate 2)", "animate2",
                 {"prompt": "a man dancing", "length": 77, "width": 480, "height": 832, "seed": 1},
                 {"image": img, "pose": vid, "prev": img}),
                ("dance to music (Wan Dancer)", "dancer",
                 {"width": 480, "height": 832, "seconds": 10, "style": "street", "energy": "medium", "seed": 1},
                 {"image": img, "audio": aud}),
                ("whole-body singing (Wan 2.2 S2V)", "s2v",
                 {"prompt": "she sings", "width": 480, "height": 832, "seconds": 10, "seed": 1},
                 {"image": img, "audio": aud, "soundtrack": aud})]
    if "ultratex" in S.BUILDERS:          # optional UltraTex paint stage (ultratex.py)
        mesh = {"mesh": "wfcheck_model.glb"}
        out += [("UltraTex front silhouette", "ultratex_frame", {}, mesh),
                ("UltraTex paint (FLUX.2 Klein base 9B)", "ultratex", {"texture_size": 2048},
                 {**mesh, "reference": "wfcheck_image.png", "reference_mask": "wfcheck_image.png"}),
                ("UltraTex paint with the 45-degree second pass", "ultratex", {"texture_size": 2048, "pass2": True},
                 {**mesh, "reference": "wfcheck_image.png", "reference_mask": "wfcheck_image.png"})]
    return out


# optional engines that need a newer ComfyUI than the one many installs keep: missing nodes there are not a breakage
# optional engines that need add-on nodes media-gen installs separately (comfyui/addons/install.sh)
ADDON_ONLY = {"mesh3d_d3d": "needs the Direct3D-V3 add-ons in ComfyUI (comfyui/addons/install.sh in the media-gen "
                            "package); generate_3d_model refines with Hi3D until then"}
# the same, by label, for graphs whose builder is shared with a core engine (engines27, 5.45.0)
ADDON_LABELS = {
    "speech (Ming-3.0)": "needs the ComfyUI-Ming node pack (comfyui/addons/install.sh, 5.45.0)",
    "speech, cloned (Ming-3.0 tiny)": "needs the ComfyUI-Ming node pack (comfyui/addons/install.sh, 5.45.0)",
    "speech, cloned (Drama 3)": "needs the ComfyUI-Drama3 node pack (comfyui/addons/install.sh, 5.45.0)",
    "speech, cloned without transcript (Drama 3 + Qwen3-ASR)": "needs the ComfyUI-Drama3 node pack "
                                                               "(comfyui/addons/install.sh, 5.45.0)",
    "sound from video (HunyuanVideo-Foley)": "needs the ComfyUI-HunyuanVideo-Foley node pack "
                                             "(comfyui/addons/install.sh, 5.45.0)",
    "3D model: clay render, Direct3D-V3 fdg, LATO.2 game mesh": "needs the LATO.2 node pack and the 5.47.0 "
                                                                "ComfyUI-MediaGen nodes (comfyui/addons/install.sh); "
                                                                "the game mesh is decimated until then",
    "rig (SkinTokens)": "needs the ComfyUI-SkinTokens node pack (comfyui/addons/install.sh, 5.47.0)",
    "3D parts: P3-SAM segmentation + X-Part": "needs the Hunyuan3D-Part and GeometryPack node packs "
                                              "(comfyui/addons/install.sh, 5.48.0); create_3d_assembly cuts parts by "
                                              "their place until then",
}
NEWER_LABELS = {"3D model from several views (Pixal3D multi-view + Direct3D-V3 built-in)":
                "needs ComfyUI 0.48 or later (built-in Direct3D-V3 nodes)"}
NEWER_ONLY = {"relayvsr_video": "needs a newer ComfyUI (0.46 or later has the RelayVSR nodes); upscale_video uses "
                                "SeedVR2 until then",
              "ultratex": "needs ComfyUI 0.46 or later (built-in UltraTex nodes); generate_3d_model paints with Hi3D "
                          "until then",
              "ultratex_frame": "needs ComfyUI 0.46 or later (Render Mesh); only used by the UltraTex paint",
              "ideogram": "needs ComfyUI 0.48 or later (Ideogram 4.6 nodes); generate_image refuses model "
                          "\"ideogram\" until then",
              "ace_flash": "needs ComfyUI 0.49 or later (ACE-Music Flash nodes); generate_music refuses engine "
                           "\"ace_flash\" until then",
              "rmbg3": "needs ComfyUI 0.49 for these 5.49 graphs; remove_background refuses engine \"rmbg3\" until then",
              "wevis_segment": "needs ComfyUI 0.49 for these 5.49 graphs; segment_image refuses until then",
              "remove_object": "needs ComfyUI 0.49 or later (IC-LoRA parameters on LTX Add Guide); "
                               "remove_object_from_video refuses until then"}


# ------------------------------------------------------------------ validation against /object_info
def _spec(info: dict) -> tuple[dict, dict]:
    inp = info.get("input") or {}
    return dict(inp.get("required") or {}), dict(inp.get("optional") or {})


def _type_name(t) -> str:
    return t if isinstance(t, str) else "COMBO"


def _compatible(out_type: str, in_type, in_opts: dict) -> bool:
    if out_type.startswith("COMFY_MATCHTYPE"):          # a pass-through output: its type is whatever came in
        return True
    if isinstance(in_type, list):                         # an old-style combo fed by a primitive / string node
        return out_type in ("COMBO", "STRING", "*") or out_type.startswith("COMFY_")
    if "*" in (out_type, in_type) or in_type == out_type:
        return True
    if in_type.startswith("COMFY_") or out_type.startswith("COMFY_"):      # match-types, dynamic and autogrow inputs
        allowed = str(((in_opts or {}).get("template") or {}).get("allowed_types") or "*").split(",")
        return "*" in allowed or out_type in allowed or out_type.startswith("COMFY_")
    if "," in in_type:
        return out_type in in_type.split(",")
    if in_type == "COMBO" or out_type == "COMBO":
        return True
    return False


def _check_value(name: str, kind, opts: dict, value, problems: list, models: list, nid: str, cls: str) -> None:
    where = f"{cls} (node {nid}) input '{name}'"
    if isinstance(kind, list) or kind == "COMBO":
        choices = kind if isinstance(kind, list) else (opts or {}).get("options") or []
        if choices and value not in choices and not (opts or {}).get("multiselect"):
            if isinstance(value, str) and value.lower().endswith(MODEL_EXT):
                models.append(f"{value} ({cls})")
            elif not (isinstance(value, str) and ("upload" in (opts or {}) or (opts or {}).get("image_upload")
                                                  or (opts or {}).get("video_upload") or (opts or {}).get("audio_upload")
                                                  or (opts or {}).get("file_upload")
                                                  or name in ("image", "file", "audio", "video"))):
                problems.append(f"{where}: '{str(value)[:60]}' is not one of its choices")
        return
    if kind in ("INT", "FLOAT"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            problems.append(f"{where}: expects a number, got {type(value).__name__}")
            return
        lo, hi = (opts or {}).get("min"), (opts or {}).get("max")
        if lo is not None and value < lo or hi is not None and value > hi:
            problems.append(f"{where}: {value} is outside {lo}..{hi}")
    elif kind == "BOOLEAN" and not isinstance(value, bool):
        problems.append(f"{where}: expects true/false")
    elif kind == "STRING" and not isinstance(value, str):
        problems.append(f"{where}: expects text")


def validate(graph: dict, oi: dict) -> dict:
    problems, missing_nodes, models = [], [], []
    for nid, node in graph.items():
        cls = node.get("class_type")
        info = oi.get(cls)
        if info is None:
            missing_nodes.append(cls)
            continue
        req, opt = _spec(info)
        inputs = node.get("inputs") or {}

        def link(name, val, kind, opts):
            sinfo = oi.get(graph[str(val[0])].get("class_type"))
            if sinfo is None:
                return                                                # reported as a missing node already
            outs = sinfo.get("output") or []
            if val[1] >= len(outs):
                problems.append(f"{cls} (node {nid}) input '{name}': node {val[0]} has no output {val[1]}")
                return
            ot = _type_name(outs[val[1]])
            if not _compatible(ot, kind, opts):
                problems.append(f"{cls} (node {nid}) input '{name}': gets {ot} from node {val[0]}, expects {kind}")

        def check_input(name, spec, required):
            kind = spec[0] if isinstance(spec, (list, tuple)) and spec else spec
            opts = spec[1] if isinstance(spec, (list, tuple)) and len(spec) > 1 and isinstance(spec[1], dict) else {}
            if isinstance(kind, str) and kind == "COMFY_AUTOGROW_V3":
                tpl = opts.get("template") or {}
                kids = [k for k in inputs if k.startswith(name + ".")]
                if len(kids) < int(tpl.get("min") or 0) and required:
                    problems.append(f"{cls} (node {nid}): '{name}' needs at least {tpl.get('min')} input(s), has {len(kids)}")
                child = next(iter(((tpl.get("input") or {}).get("required") or {}).values()), None)
                for k in kids:
                    v = inputs[k]
                    if child and isinstance(v, list) and len(v) == 2 and isinstance(v[1], int) and str(v[0]) in graph:
                        link(k, v, child[0], child[1] if len(child) > 1 else {})
                    elif child:
                        _check_value(k, child[0], child[1] if len(child) > 1 else {}, v, problems, models, nid, cls)
                return
            if isinstance(kind, str) and kind.startswith("COMFY_DYNAMICGROUP"):
                return
            if name not in inputs:
                if required and not opts.get("socketless") and not opts.get("lazy") is True:   # 0.48: defaults count too
                    problems.append(f"{cls} (node {nid}): required input '{name}' is missing")
                return
            val = inputs[name]
            if isinstance(kind, str) and kind == "COMFY_DYNAMICCOMBO_V3":
                key = val[0] if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str) and val[0] not in graph else val
                choices = {o.get("key"): o for o in opts.get("options") or []}
                if isinstance(key, str) and choices and key not in choices:
                    problems.append(f"{cls} (node {nid}) input '{name}': '{key}' is not one of {sorted(choices)}")
                elif isinstance(key, str) and key in choices:
                    sreq = (choices[key].get("inputs") or {}).get("required") or {}
                    for sub, sspec in sreq.items():
                        full = f"{name}.{sub}"
                        if full not in inputs:
                            sopts = sspec[1] if len(sspec) > 1 and isinstance(sspec[1], dict) else {}
                            if "default" not in sopts:
                                problems.append(f"{cls} (node {nid}): '{full}' is missing for {name} '{key}'")
                        elif not (isinstance(inputs[full], list) and len(inputs[full]) == 2 and str(inputs[full][0]) in graph):
                            _check_value(full, sspec[0], sspec[1] if len(sspec) > 1 else {}, inputs[full], problems, models, nid, cls)
                return
            if isinstance(val, list) and len(val) == 2 and isinstance(val[1], int) and str(val[0]) in graph:
                link(name, val, kind, opts)
                return
            if isinstance(val, list) and len(val) == 2 and isinstance(val[1], int):
                problems.append(f"{cls} (node {nid}) input '{name}': links to node {val[0]}, which is not in the graph")
                return
            _check_value(name, kind, opts, val, problems, models, nid, cls)

        for name, spec in req.items():
            check_input(name, spec, True)
        for name, spec in opt.items():
            if name in inputs:
                check_input(name, spec, False)
    has_output = any((oi.get(n.get("class_type")) or {}).get("output_node") for n in graph.values())
    if not has_output and not missing_nodes:
        problems.append("the graph has no output node")
    status = "error" if problems or missing_nodes else "warn" if models else "ok"
    return {"status": status, "problems": problems[:20], "missing_nodes": sorted(set(missing_nodes)),
            "missing_models": sorted(set(models))[:20], "nodes": len(graph)}


def _check(graph: dict, oi: dict) -> dict:
    """Validate the graph media-mcp would send: with the MediaGenFreeVRAM steps when ComfyUI has that node and
    FREE_BEFORE_DECODE is on, and with the quality settings of polish.py (the same rules as the submit in server.py)."""
    pol = getattr(S, "polish", None)
    notes = pol.polish(graph, lambda c: c in oi) if pol is not None else []
    fv = getattr(S, "freevram", None)
    added = 0
    if fv is not None and fv.enabled() and fv.NODE in oi:
        added = fv.add_free_vram(graph)
        if getattr(fv, "sampling_enabled", lambda: False)():
            added += fv.add_free_before_sampling(graph)
    out = validate(graph, oi)
    if added:
        out["free_vram_steps"] = added
    if notes:
        out["quality"] = notes
    return out


# ------------------------------------------------------------------ the run
def run(reason: str = "requested") -> dict:
    if not _LOCK.acquire(blocking=False):
        return {"running": True}
    _STATE["running"] = True
    try:
        c = httpx.Client(base_url=S.COMFY_URL, timeout=120)
        try:
            ver = (c.get("/system_stats").json().get("system") or {}).get("comfyui_version")
            oi = c.get("/object_info").json()
        finally:
            c.close()
        m = _samples()
        results = []
        S._CAPTURE.wfcheck = True
        for label, tool, kwargs in cases(m):
            try:
                job = S.capture_job(tool, **kwargs)
            except ValueError as exc:
                results.append({"label": label, "tool": tool, "status": "skipped", "why": str(exc)[:240]})
                continue
            wf = job["workflow"]
            if wf not in S.BUILDERS:
                results.append({"label": label, "tool": tool, "status": "skipped", "why": f"no ComfyUI graph ({wf})"})
                continue
            names = {k: f"wfcheck_{k}{Path(v).suffix.lower()}" for k, v in (job["params"].get("inputs") or {}).items()}
            if wf == "ltx":
                names["blank"] = "wfcheck_image.png"
            try:
                g = S.BUILDERS[wf](job["params"], "mcp/wfcheck/x", names)
            except Exception as exc:  # noqa: BLE001
                results.append({"label": label, "tool": tool, "workflow": wf, "status": "error",
                                "problems": [f"the graph could not be built: {str(exc)[:200]}"]})
                continue
            results.append({"label": label, "tool": tool, "workflow": wf, **_check(g, oi)})
        for label, builder, params, names in _direct(m):
            try:
                g = S.BUILDERS[builder](params, "mcp/wfcheck/x", names)
            except Exception as exc:  # noqa: BLE001
                results.append({"label": label, "workflow": builder, "status": "error",
                                "problems": [f"the graph could not be built: {str(exc)[:200]}"]})
                continue
            r = {"label": label, "workflow": builder, **_check(g, oi)}
            newer = NEWER_ONLY.get(builder) or NEWER_LABELS.get(label)
            addon = ADDON_ONLY.get(builder) or ADDON_LABELS.get(label)
            if newer and r["status"] == "error" and r.get("missing_nodes"):
                # an optional engine whose nodes this ComfyUI doesn't have yet; a choice an older node lacks (RenderMesh
                # mode 'world normal' on 0.42) is part of the same "needs a newer ComfyUI", so it doesn't make it broken
                r["status"] = "newer"
                r["why"] = newer
            if (addon and r["status"] == "error" and r.get("missing_nodes") and not r.get("problems")):
                r["status"] = "addon"                 # an optional engine whose add-on nodes aren't installed
                r["why"] = addon
            results.append(r)
        count = {k: sum(1 for r in results if r["status"] == k) for k in ("ok", "warn", "error", "skipped", "newer", "addon")}
        out = {"comfyui_version": ver, "checked": S.now(), "reason": reason, "results": results, "count": count,
               "nodes_known": len(oi)}
        # keep the last ComfyUI version change in view: a later check (a restart, the console button) would otherwise
        # replace "ComfyUI changed from X to Y" with a less useful reason
        prev = last() or {}
        if reason.startswith("ComfyUI changed from"):
            out["comfyui_changed"] = {"text": reason, "at": out["checked"]}
        elif prev.get("comfyui_changed") and prev.get("comfyui_version") == ver:
            out["comfyui_changed"] = prev["comfyui_changed"]
        elif prev.get("comfyui_version") and ver and prev.get("comfyui_version") != ver:
            out["comfyui_changed"] = {"text": f"ComfyUI changed from {prev['comfyui_version']} to {ver}",
                                      "at": out["checked"]}
            out["reason"] = out["comfyui_changed"]["text"]
        _file().write_text(json.dumps(out, indent=1))
        log.info("workflow check against ComfyUI %s (%s): %s", ver, reason, count)
        return out
    except Exception as exc:  # noqa: BLE001
        log.warning("workflow check failed: %s", exc)
        return {"error": str(exc)[:300]}
    finally:
        S._CAPTURE.wfcheck = False
        _STATE["running"] = False
        _LOCK.release()


def summary() -> str:
    d = last()
    if not d:
        return "Workflow check: not run yet."
    c = d.get("count") or {}
    bad = [r for r in d.get("results") or [] if r["status"] == "error"]
    line = (f"Workflow check against ComfyUI {d.get('comfyui_version')} ({d.get('checked', '')[:16].replace('T', ' ')}): "
            f"{c.get('ok', 0)} ok, {c.get('warn', 0)} with models missing, {c.get('error', 0)} broken, "
            f"{c.get('skipped', 0)} not installed")
    if c.get("newer"):
        names = {"relayvsr_video": "RelayVSR", "ideogram": "Ideogram 4.6"}
        waiting = sorted({names.get(r.get("workflow"), "UltraTex")
                          for r in d.get("results") or [] if r["status"] == "newer"})
        line += f", {c['newer']} waiting for a newer ComfyUI ({', '.join(waiting)})"
    ch = d.get("comfyui_changed") or {}
    if ch.get("text"):
        line += f" (last version change: {ch['text'].replace('ComfyUI changed from ', '')}, {str(ch.get('at', ''))[:10]})"
    if bad:
        line += ". Broken: " + "; ".join(f"{r['label']}: " + "; ".join((r.get('missing_nodes') and
                                                                         [f"missing nodes {', '.join(r['missing_nodes'])}"]) or r.get("problems") or [])[:160]
                                         for r in bad[:4])
    return line


def watch() -> None:
    """After start, and whenever ComfyUI's version changes, check the graphs (once ComfyUI answers)."""
    time.sleep(45)
    seen = (last() or {}).get("comfyui_version")
    first = True
    while True:
        try:
            ver = (httpx.get(f"{S.COMFY_URL}/system_stats", timeout=10).json().get("system") or {}).get("comfyui_version")
        except Exception:  # noqa: BLE001
            ver = None
        if ver and (first or ver != seen):
            reason = "media-mcp started" if first and ver == seen else (f"ComfyUI changed from {seen} to {ver}" if seen else "first check")
            res = run(reason)
            if "error" not in res:
                seen, first = ver, False
        time.sleep(600)


def register(server) -> None:
    global S
    S = server
    threading.Thread(target=watch, name="wfcheck", daemon=True).start()
