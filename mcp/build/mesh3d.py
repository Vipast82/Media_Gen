"""3D models from one picture, all inside ComfyUI.

Pipeline (after PixelArtistry's "Image to Hi3D" workflow and ComfyUI's own TRELLIS.2 / Pixal3D template):
  picture -> BiRefNet cut-out -> TRELLIS.2 (or Pixal3D) coarse shape 512 -> 1024 -> remesh twice (solid, fill 20)
  -> Hi3D refinement passes 512 -> 1024 (-> 1536) = the detailed mesh
  -> game version: decimated to a face budget, UV-unwrapped, colours / metal / roughness baked from TRELLIS.2's texture
     voxels, normal map and ambient occlusion baked from the Hi3D mesh, one textured GLB.

TRELLIS.2, Pixal3D, MoGe, remesh, decimate, unwrap and the bakes are core ComfyUI nodes (0.42+). Hi3D needs AeroX's
custom nodes (github.com/Aero-Ex/Aero-Ex-ComfyUI-Hi3D, no extra Python packages). Outputs are GLB files.

Refiners (5.28.19): Hi3D 1.0 sees the front picture only. Direct3D-V3 (DreamTech, MIT; INT8 weights by MostAadTech)
takes the front and, for a sheet or separate views, the back and side drawings too: each surface patch follows the
view that faces it, so the back and sides are refined from the drawings instead of guessed. It needs
visualbruno's ComfyUI-Direct3D-V3 nodes and media-gen's helper node (comfyui/addons/install.sh), its stage weights in
models/direct3d_v3/Direct3D-V3-INT8/ and Meta's DINOv3 ViT-H+ encoder (a gated download) in its image_encoder folder.
refiner="auto" uses it for sheets and views when it is installed; a Direct3D-V3 run that fails is redone with Hi3D.
"""
from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Literal, Optional, Union

import httpx
import numpy as np
from PIL import Image

log = logging.getLogger("media-mcp.mesh3d")
S = None            # server module, set by register()

HF = "https://huggingface.co"
# role -> (folder, [accepted files, preferred first], file to download if none is there, repo, size GB)
FILES = {
    "birefnet": ("background_removal", ["birefnet_v2_dis5k_bf16.safetensors", "birefnet.safetensors"], "Comfy-Org/BiRefNet-v2",
                 "background_removal/birefnet_v2_dis5k_bf16.safetensors", 0.62),     # 5.49: v2 first (v1 still read if it is all there is)
    "trellis2": ("diffusion_models", ["trellis_2_bf16.safetensors", "trellis_2_int8_convrot.safetensors"],
                 "Comfy-Org/TRELLIS.2", "diffusion_models/trellis_2_int8_convrot.safetensors", 5.25),
    "pixal3d": ("diffusion_models", ["pixal3d_bf16.safetensors", "pixal3d_int8_convrot.safetensors"],
                "Comfy-Org/Pixal3D", "diffusion_models/pixal3d_int8_convrot.safetensors", 5.58),
    "pixal3d_mv": ("diffusion_models", ["pixal3d_multiview_bf16.safetensors", "pixal3d_multiview_int8_convrot.safetensors"],
                   "Comfy-Org/Pixal3D", "diffusion_models/pixal3d_multiview_int8_convrot.safetensors", 5.58),
    "dino3": ("clip_vision", ["dino_v3_L_naf_fp32.safetensors", "dino_v3_vit_l.safetensors"],
              "Comfy-Org/Pixal3D", "clip_vision/dino_v3_L_naf_fp32.safetensors", 1.22),
    "shape_vae": ("vae", ["trellis_2_shape_vae_bf16.safetensors"], "Comfy-Org/TRELLIS.2", "vae/trellis_2_shape_vae_bf16.safetensors", 1.10),
    "texture_vae": ("vae", ["trellis_2_texture_vae_bf16.safetensors"], "Comfy-Org/TRELLIS.2", "vae/trellis_2_texture_vae_bf16.safetensors", 0.95),
    "moge": ("geometry_estimation", ["moge_2_vitl_normal_fp16.safetensors"], "Comfy-Org/MoGe",
             "geometry_estimation/moge_2_vitl_normal_fp16.safetensors", 0.66),
    "hi3d": ("checkpoints", ["hi3d_v1.safetensors", "hi3d_v1_int8.safetensors"], "Aero-Ex/ComfyUI-Hi3D",
             "checkpoints/hi3d_v1.safetensors", 7.73),
    "dinov2": ("clip_vision", ["dinov2-large.safetensors"], "Aero-Ex/ComfyUI-Hi3D", "clip_vision/dinov2-large.safetensors", 1.22),
    "clip_l": ("clip_vision", ["clip-vit-large-patch14.safetensors"], "Aero-Ex/ComfyUI-Hi3D", "clip_vision/clip-vit-large-patch14.safetensors", 1.71),
}
HI3D_NODES = ["Hi3DCheckpointLoader", "Hi3DConditioning", "Hi3DRefineStage", "Hi3DSampler", "VAEDecodeHi3D"]
CORE_NODES = ["Trellis2Conditioning", "Trellis2UpsampleStage", "Trellis2TextureStage", "RemeshMesh", "DecimateMesh",
              "UnwrapMesh", "BakeTextureFromVoxel", "BakeNormalMapFromMesh", "BakeAmbientOcclusion", "ApplyTextureToMesh", "SaveGLB"]
HI3D_NODES_REPO = "https://github.com/Aero-Ex/Aero-Ex-ComfyUI-Hi3D"
PASSES = {"512": ["512"], "1024": ["512", "1024"], "1536": ["512", "1024", "1536"]}
CLEAN_RES = 512                     # voxel grid of the clean-up remesh before the game mesh (about 1M faces)
CLEAN_FALLBACK = 1024               # 5.62.0: a Direct3D-V3 build whose 1536 clean-up runs out of memory retries here


def clean_res(p: dict) -> int:
    """5.62.0: the clean-up grid. "auto" (default): a Direct3D-V3 build is cleaned at its own detail (1024 / 1536), so
    the relief it added reaches the bakes (PixelArtistry's 1.1 workflows remesh at 1536 after refining; at 512 the
    clean-up threw most of it away), every other build at 512 as before."""
    v = p.get("clean_resolution")
    if v in (None, "", "auto"):
        if p.get("refiner") in ("direct3d", "direct3d_native"):
            return max(CLEAN_RES, int(p.get("detail") or 1024))
        return CLEAN_RES
    return int(v)
LATO_INPUT_FACES = 300_000          # LATO.2's input is cut to this first (PixelArtistry: 300k -> 8.5k in 71 s)
LATO_NODES = ["LATO2Remesh"]


def lato_vertices(target_faces: int) -> int:
    """LATO.2 places vertices, about two triangles each on a closed surface; it takes 200-5000."""
    return int(max(200, min(5000, round(target_faces / 2 / 50) * 50)))
BAKE_SOURCE_FACES = 2_000_000       # the bakes read the detailed mesh; a 1536 one has 8-17M faces, so cap it first
MODEL_LABELS = {"trellis2": "TRELLIS.2 + Hi3D 1.0", "pixal3d": "Pixal3D + Hi3D 1.0",
                "pixal3d_mv": "Pixal3D multi-view + Hi3D 1.0"}


def _label(model: str, refiner: str) -> str:
    if refiner == "none":
        return MODEL_LABELS[model].replace(" + Hi3D 1.0", " (no refiner)")
    if refiner == "direct3d_native":
        return MODEL_LABELS[model].replace("Hi3D 1.0", "Direct3D-V3 (ComfyUI built-in)")
    return MODEL_LABELS[model].replace("Hi3D 1.0", "Direct3D-V3") if refiner == "direct3d" else MODEL_LABELS[model]
MV_NODES = ["Pixal3DMultiViewConditioning", "ImageCompositeMasked"]
MV_FOV = 20.0          # the rig's field of view for drawn or generated views (ComfyUI's default for this node)
LICENSES = {
    "TRELLIS.2": "MIT", "Pixal3D": "MIT",
    "Hi3D": ("Hi3D Open License v1.0 (outputs may be used and sold freely; the 200k-monthly-user / US$1M scale licence "
             "and the 'Powered by Hi3D 1.0' notice apply to products that ship Hi3D itself; the weights carry the "
             "Acceptable Use Policy)"),
    "Direct3D-V3": "MIT (code and geometry weights); its DINOv3 image encoder is under Meta's DINOv3 License",
}

# Direct3D-V3 refiner: a model folder laid out like the Hugging Face repository (the node pack reads it as is)
D3D_MODEL = "Direct3D-V3-INT8"
D3D_DIR = f"direct3d_v3/{D3D_MODEL}"
D3D_REPO = "MostAadTech/Direct3D-V3-int8"
DINOV3_REPO = "facebook/dinov3-vith16plus-pretrain-lvd1689m"
D3D_STAGES = ("512", "1024", "1536")
# path in the model folder -> (repo, path in the repo, size GB, stage it belongs to or None)
D3D_FILES = {
    "model_index.json": (D3D_REPO, "model_index.json", 0.0, None),
    "config.json": (D3D_REPO, "config.json", 0.0, None),
    **{f"shape_transformers_{s}/{f}": (D3D_REPO, f"shape_transformers_{s}/{f}", 1.40 if f.endswith("safetensors") else 0.0, s)
       for s in D3D_STAGES for f in ("config.json", "model.safetensors")},
    "image_encoder/config.json": (DINOV3_REPO, "config.json", 0.0, None),
    "image_encoder/preprocessor_config.json": (DINOV3_REPO, "preprocessor_config.json", 0.0, None),
    "image_encoder/model.safetensors": (DINOV3_REPO, "model.safetensors", 3.36, None),
}
D3D_NODES = ["Direct3DV3ModelLoader", "Direct3DV3RefineMesh", "Direct3DV3RefineMeshMultiview", "MediaGenFitMeshBounds"]
D3D_STEPS = 15                 # the model's own default; 8 steps roughly doubles the surface error
D3D_GUIDANCE = 4.0
D3D_MAX_TOKENS = 150_000
D3D_ADDONS_NOTE = ("install the Direct3D-V3 add-ons in ComfyUI (comfyui/addons/install.sh from the media-gen package, "
                   "see its README) and restart ComfyUI")
REFINER_LABELS = {"hi3d": "Hi3D 1.0", "direct3d": "Direct3D-V3", "direct3d_native": "Direct3D-V3 (ComfyUI built-in)"}


def d3d_native_status(detail: str = "1024") -> dict:
    """Whether the built-in Direct3D-V3 refiner (ComfyUI 0.48+, engines27) can run: its files and nodes."""
    e27 = __import__("sys").modules.get("engines27")
    if e27 is None:
        return {"ready": False, "missing_files": [], "missing_nodes": ["engines27"], "notes": ["engines27.py not loaded"],
                "files": [], "download_gb": 0.0}
    root = _models_dir()
    have = lambda f: bool(root and (root / "diffusion_models" / f).is_file())   # noqa: E731
    version = e27.d3d_version(have)
    precision = e27.d3d_precision(have) if version == "1.1" else "bf16"
    stages = e27.d3d_stages(version, precision)
    want = [(stages[r], "diffusion_models") for r in (512, 1024, 1536) if r <= max(512, int(detail or 1024))]
    want.append((e27.D3D_DINO, "clip_vision"))
    sizes = {e27.D3D_DINO: 1.68, **e27.D3D_SIZES_GB}
    files = [{"role": "direct3d_native", "file": f, "folder": folder, "size_gb": sizes.get(f, 2.49),
              "url": f"{HF}/Comfy-Org/Direct3D-v3/resolve/main/{folder}/{f}", "path": f"{folder}/{f}", "gated": False,
              "installed": bool(root and (root / folder / f).is_file())} for f, folder in want]
    if S is not None and S.install_check_off():
        files = [dict(f, installed=True) for f in files]
    missing = [f for f in files if not f["installed"]]
    nodes = missing_nodes_only(e27.D3D_NATIVE_NODES)
    notes = ["update ComfyUI to 0.48 or newer (it has the Direct3D-V3 nodes built in)"] if nodes else []
    return {"ready": not missing and not nodes, "missing_files": missing, "missing_nodes": nodes, "notes": notes,
            "files": files, "download_gb": round(sum(f["size_gb"] for f in missing), 2), "version": version,
            "precision": precision}


def roles(model: str, texture: bool, refiner: str = "hi3d") -> list[str]:
    need = ["birefnet", model, "dino3", "shape_vae"] + (["hi3d", "dinov2", "clip_l"] if refiner == "hi3d" else [])
    if model == "pixal3d":
        need.append("moge")
    if texture:
        need.append("texture_vae")
    return need


def _installed(folder: str) -> list[str]:
    return S._available_models(folder) if S else []


def pick_files(model: str, texture: bool, refiner: str = "hi3d") -> tuple[dict, list[dict]]:
    """(role -> installed file, missing downloads). The Pixal3D model needs the NAF DINOv3 file."""
    lists: dict = {}
    chosen, missing = {}, []
    for role in roles(model, texture, refiner):
        folder, accepted, repo, path, size = FILES[role]
        if role == "dino3" and model in ("pixal3d", "pixal3d_mv"):      # both need the NAF DINOv3 file
            accepted = accepted[:1]
        have = lists.setdefault(folder, {Path(f).name: f for f in _installed(folder)})
        found = next((have[a] for a in accepted if a in have), None)
        if found:
            chosen[role] = found
        else:
            if S is not None and S.install_check_off():      # the workflow check: build with the expected file name
                chosen[role] = accepted[0]
            missing.append({"role": role, "file": Path(path).name, "folder": folder, "size_gb": size,
                            "url": f"{HF}/{repo}/resolve/main/{path}"})
    return chosen, missing


def missing_nodes(extra: tuple = ()) -> list[str]:
    out = []
    try:
        with httpx.Client(base_url=S.COMFY_URL, timeout=8) as c:
            for cls in HI3D_NODES + CORE_NODES + list(extra):
                r = c.get(f"/object_info/{cls}")
                if r.status_code != 200 or cls not in (r.json() or {}):
                    out.append(cls)
    except Exception as exc:  # noqa: BLE001
        return [f"ComfyUI unreachable ({type(exc).__name__})"]
    return out


def _models_dir() -> Optional[Path]:
    m = __import__("sys").modules.get("models")
    d = getattr(m, "MODELS_DIR", None) if m is not None else None
    return d if d is not None and Path(d).is_dir() else None


def d3d_files(detail: str = "1024") -> list[dict]:
    """The Direct3D-V3 files a run at `detail` needs (stages 512 up to detail, the index, the DINOv3 encoder), each
    with whether it is installed. The node pack reads the folder as is, so these are plain files on disk."""
    root = _models_dir()
    need = D3D_STAGES[:D3D_STAGES.index(detail) + 1] if detail in D3D_STAGES else D3D_STAGES[:2]
    out = []
    for rel, (repo, path, size, stage) in D3D_FILES.items():
        if stage is not None and stage not in need:
            continue
        sub, _, name = rel.rpartition("/")
        out.append({"role": "direct3d", "file": name, "folder": f"{D3D_DIR}/{sub}".rstrip("/"), "size_gb": size,
                    "url": f"{HF}/{repo}/resolve/main/{path}", "path": f"{D3D_DIR}/{rel}", "gated": repo == DINOV3_REPO,
                    "installed": bool(root and (root / D3D_DIR / rel).is_file())})
    return out


def d3d_status(detail: str = "1024", nodes: Optional[list] = None) -> dict:
    """Whether the Direct3D-V3 refiner can run: its files and its ComfyUI nodes."""
    files = d3d_files(detail)
    if S is not None and S.install_check_off():
        files = [dict(f, installed=True) for f in files]
    missing = [f for f in files if not f["installed"]]
    nodes = missing_nodes_only(D3D_NODES) if nodes is None else nodes
    notes = []
    if nodes:
        notes.append(D3D_ADDONS_NOTE)
    if any(f["gated"] for f in missing):
        notes.append(f"the DINOv3 encoder is a gated download: accept Meta's licence on {HF}/{DINOV3_REPO} with your "
                     "Hugging Face account (approval can take a while), add your token under Models > Tokens, then "
                     "download the missing files")
    return {"ready": not missing and not nodes, "missing_files": missing, "missing_nodes": nodes, "notes": notes,
            "files": files, "download_gb": round(sum(f["size_gb"] for f in missing), 2)}


def _tm_kw(p: dict) -> dict:
    """The texture-model choice a child or retry build inherits (already resolved, so no second auto pick)."""
    return {"texture_model": p.get("texture_model") or "hi3d", "ultratex_variant": p.get("ultratex_variant") or "int8",
            "shape_from": p.get("shape_from_arg") or "auto", "anchor_model": p.get("anchor_model") or "trellis2",
            "clean_mesh": "always" if p.get("clean_always") else bool(p.get("clean_mesh", True)),
            "wings": p.get("wings_arg") or "auto",
            "anchor_view": p.get("anchor_view_arg") or "auto", "shape_views": p.get("shape_views_arg") or None,
            "sampling": p.get("sampling") or "standard", "shape_resolution": int(p.get("shape_resolution_arg") or 1024),
            **quality_kw(p)}


def pick_texture_model(choice: str, variant: str, textured: bool) -> tuple:
    """("ultratex" | "hi3d", note or None). auto: UltraTex when it is installed and ComfyUI has its nodes, else the Hi3D
    paint with a note saying why. Untextured builds (texture=false or game_faces=0) have nothing to paint."""
    choice = str(choice or "auto").lower()
    if choice not in ("auto", "hi3d", "ultratex"):
        raise ValueError('texture_model must be "auto", "hi3d" or "ultratex"')
    if str(variant or "int8") not in ("int8", "bf16"):
        raise ValueError('ultratex_variant must be "int8" or "bf16"')
    if not textured or choice == "hi3d":
        return "hi3d", None
    ut = __import__("sys").modules.get("ultratex")
    if ut is None:
        if choice == "ultratex":
            raise ValueError("UltraTex is not loaded on this server (ultratex.py)")
        return "hi3d", None
    if choice == "ultratex":
        return "ultratex", None              # requirements.check_job refuses with the missing files / nodes
    ok, why = ut.ready(variant)
    if ok:
        return "ultratex", None
    return "hi3d", (f"painted with Hi3D's texture: UltraTex (the better texture model) is not ready ({why}); "
                    "install it from the console's Models page")


def missing_nodes_only(classes: list) -> list[str]:
    out = []
    try:
        with httpx.Client(base_url=S.COMFY_URL, timeout=8) as c:
            for cls in classes:
                r = c.get(f"/object_info/{cls}")
                if r.status_code != 200 or cls not in (r.json() or {}):
                    out.append(cls)
    except Exception as exc:  # noqa: BLE001
        return [f"ComfyUI unreachable ({type(exc).__name__})"]
    return out


_NODE_CACHE: dict = {}


def nodes_ready(classes: list, ttl: float = 300.0) -> bool:
    """Whether ComfyUI has every node class (cached for ttl seconds; False when ComfyUI can't be asked)."""
    import time
    key = tuple(classes)
    hit = _NODE_CACHE.get(key)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    ok = not missing_nodes_only(list(classes))
    _NODE_CACHE[key] = (time.time(), ok)
    return ok


def pick_game_mesh(choice: str, target_faces=None) -> tuple:
    """(game mesh route, note). "auto" decimates; LATO.2 is opt-in (game_mesh="lato2", needs install.sh LATO2=1).
    5.47 GPU A/B (King 20k, Bear 20k, wrench 8k): decimation looked as good or better every time. At 20k LATO.2 stops
    near 8-10k faces (it places at most 5000 vertices) and left loose pieces (King 161, Bear 64) and a smeared
    monocle; on the 8k wrench, where the face counts matched, it gave 250 UV islands against decimation's 33."""
    if choice not in ("auto", "decimate", "lato2"):
        raise ValueError('game_mesh must be "auto", "decimate" or "lato2"')
    if choice == "lato2" and not nodes_ready(LATO_NODES) and not S.install_check_off():
        raise ValueError("game_mesh=\"lato2\" needs the LATO.2 node pack in ComfyUI (run comfyui/addons/install.sh "
                         "with LATO2=1, then restart ComfyUI). Nothing was queued.")
    return ("decimate" if choice == "auto" else choice), None


def quality_kw(p: dict) -> dict:
    """The 5.47.0 quality options a child or retry build inherits (already resolved where they were picked)."""
    gm = p.get("game_mesh")
    if gm not in ("decimate", "lato2"):             # a route whose record predates the option: resolve "auto" now
        try:
            gm = pick_game_mesh("auto", p.get("game_faces"))[0]
        except Exception:  # noqa: BLE001
            gm = "decimate"
    return {"game_mesh": gm, "unwrap_method": p.get("unwrap_method") or "pec",
            "clay": p.get("clay") or "auto", "refine_strength": float(p.get("refine_strength") or 1.0),
            "d3d_guidance": p.get("d3d_guidance") or "auto",
            "clean_resolution": p.get("clean_resolution") if p.get("clean_resolution") not in (None, "") else "auto",
            "ultratex_pass2": bool(p.get("ultratex_pass2"))}


def status(model: str = "trellis2", texture: bool = True, refiner: str = "hi3d", detail: str = "1024") -> dict:
    _, missing = pick_files(model, texture, refiner)
    extra = tuple(MV_NODES) if model == "pixal3d_mv" else ()
    nodes = missing_nodes(extra) if refiner == "hi3d" else missing_nodes_only(CORE_NODES + list(extra))
    hi3d_missing = [n for n in nodes if n in HI3D_NODES]
    core_missing = [n for n in nodes if n not in HI3D_NODES]
    notes = []
    if hi3d_missing:
        notes.append(f"install the Hi3D custom nodes ({HI3D_NODES_REPO}) and restart ComfyUI")
    if core_missing:
        notes.append("update ComfyUI (missing core 3D nodes: " + ", ".join(core_missing) + ")")
    if refiner in ("direct3d", "direct3d_native"):
        d = d3d_status(detail) if refiner == "direct3d" else d3d_native_status(detail)
        missing = missing + d["missing_files"]
        nodes = nodes + d["missing_nodes"]
        notes += d["notes"]
    return {"ready": not missing and not nodes, "missing_files": missing, "missing_nodes": nodes, "notes": notes,
            "download_gb": round(sum(m["size_gb"] for m in missing), 2)}


def _not_ready(st: dict) -> str:
    """Same wording as requirements.check_job, so a chat client can recognise every 'not installed' refusal."""
    parts = []
    if st["missing_files"]:
        total = sum(m["size_gb"] for m in st["missing_files"])
        parts.append("missing " + ", ".join(m.get("path") or f"{m['folder']}/{m['file']}" for m in st["missing_files"])
                     + (f" ({total:.1f} GB)" if total else ""))
    parts += st["notes"]
    return ("3D model from a picture is not installed on the media server: " + "; ".join(parts) +
            ". Tell the user to install it in the media-gen console (the tool's form has a 'Download the missing "
            "files' button, or Models). Nothing was queued.")


# ---------------------------------------------------------------- graph

def build_mesh3d(p: dict, prefix: str, names: dict) -> dict:
    f = p["files"]
    seed = int(p["seed"])
    g: dict = {}

    def n(nid: str, cls: str, **inputs) -> str:
        g[nid] = {"class_type": cls, "inputs": inputs}
        return nid

    # picture -> cut-out, square crops (black for TRELLIS.2 / Pixal3D, white with 1.2x padding for Hi3D)
    # the picture the shape is built from: the front, or the anchor drawing (shape_from="anchor": one drawing decides
    # the shape, the others only paint and check it)
    colour_name = names.get("shape_image") or names["image"]
    clay = names.get("clay_image") if p.get("model") != "pixal3d_mv" else None
    clay_shape = bool(clay) and p.get("clay_use") == "shape"
    n("1", "LoadImage", image=clay if clay_shape else colour_name)
    n("2", "LoadBackgroundRemovalModel", bg_removal_name=f["birefnet"])
    n("3", "RemoveBackground", bg_removal_model=["2", 0], image=["1", 0])
    # 5.47.0 clay: a grey clay render of the same picture (FLUX Klein) shows the form without paint, which the shape
    # refiners read as surface ("clay renders or normal maps give the most surface detail; detail only painted in a
    # colour photo is mostly lost": ComfyUI's Direct3D-V3). The colour picture still paints the model.
    if clay and not clay_shape:
        n("16", "LoadImage", image=clay)
        n("17", "RemoveBackground", bg_removal_model=["2", 0], image=["16", 0])
        ref_img, ref_mask = ["16", 0], ["17", 0]
    else:
        ref_img, ref_mask = ["1", 0], ["3", 0]
    n("4", "ImageCropToMask", images=["1", 0], masks=["3", 0], width=1024, height=1024, pad_factor=1.1, grow_mask=0, background="#000000")
    n("5", "CLIPVisionLoader", clip_name=f["dino3"])
    n("10", "UNETLoader", unet_name=f[p["model"]], weight_dtype="default")
    combined = None
    if p["model"] == "pixal3d_mv":
        # every view is already framed alike (sheetviews.py): cut it out and put it on black without reframing
        n("6", "EmptyImage", width=1024, height=1024, batch_size=1, color=0)
        views = {"front": ["7", 0]}
        n("7", "ImageCompositeMasked", destination=["6", 0], source=["1", 0], x=0, y=0, resize_source=True, mask=["3", 0])
        for i, v in enumerate(("left", "back", "right")):
            if f"view_{v}" not in names:
                continue
            b = 200 + 10 * i
            n(str(b), "LoadImage", image=names[f"view_{v}"])
            n(str(b + 1), "RemoveBackground", bg_removal_model=["2", 0], image=[str(b), 0])
            n(str(b + 2), "ImageCompositeMasked", destination=["6", 0], source=[str(b), 0], x=0, y=0, resize_source=True,
              mask=[str(b + 1), 0])
            views[v] = [str(b + 2), 0]
        n("14", "Pixal3DMultiViewConditioning", clip_vision_model=["5", 0], fov=float(p.get("mv_fov") or MV_FOV),
          **views)
    elif p["model"] == "pixal3d":
        n("11", "LoadMoGeModel", model_name=f["moge"])
        n("12", "MoGeInference", moge_model=["11", 0], image=["4", 0], resolution_level=9, fov_x_degrees=0.0, batch_size=4,
          force_projection=True, apply_mask=True, refine_steps=3)
        n("13", "MoGeGeometryToFOV", moge_geometry=["12", 0], axis="horizontal", unit="degrees")
        n("14", "Pixal3DConditioning", clip_vision_model=["5", 0], image=["4", 0], camera_angle_x=["13", 0])
    else:
        n("14", "Trellis2Conditioning", clip_vision_model=["5", 0], image=["4", 0])
        # 5.38.4 shape_views: more drawings condition the same TRELLIS.2 run. ComfyUI averages the model's prediction
        # over every positive conditioning at each step (as TRELLIS's own multi-image mode does); TRELLIS.2 builds in
        # its own canonical frame from any view, so a back or side drawing adds what the anchor cannot see
        pos, neg = ["14", 0], ["14", 1]
        for i, v in enumerate(p.get("shape_views") or []):
            key = "image" if v == "front" else f"view_{v}"
            if key not in names or names[key] == (names.get("shape_image") or names["image"]):
                continue
            b = 240 + 10 * i
            n(str(b), "LoadImage", image=names[key])
            n(str(b + 1), "RemoveBackground", bg_removal_model=["2", 0], image=[str(b), 0])
            n(str(b + 2), "ImageCropToMask", images=[str(b), 0], masks=[str(b + 1), 0], width=1024, height=1024,
              pad_factor=1.1, grow_mask=0, background="#000000")
            n(str(b + 3), "Trellis2Conditioning", clip_vision_model=["5", 0], image=[str(b + 2), 0])
            # 5.38.6: each extra drawing counts SHAPE_EXTRA_WEIGHT against the anchor's 1 in the averaged prediction
            # (equal shares let the Bear's back drawing put its vest band across his rump as a ridge)
            n(str(b + 5), "ConditioningSetAreaStrength", conditioning=[str(b + 3), 0], strength=SHAPE_EXTRA_WEIGHT)
            # ... and only over the first SHAPE_EXTRA_UNTIL of each stage's steps: the early steps settle where the
            # parts are (the tail, the back, the width), the late ones the surface detail the anchor alone gives
            n(str(b + 6), "ConditioningSetTimestepRange", conditioning=[str(b + 5), 0], start=0.0,
              end=SHAPE_EXTRA_UNTIL)
            n(str(b + 4), "ConditioningCombine", conditioning_1=pos, conditioning_2=[str(b + 6), 0])
            pos = [str(b + 4), 0]                # the negative (zeros) stays one: one more model pass per drawing
        combined = (pos, neg) if pos[0] != "14" else None

    tex_cond = None
    if clay_shape and p.get("texture") and p.get("game_faces"):
        # the shape was built from the clay picture: TRELLIS.2's own colours come from the colour picture
        n("150", "LoadImage", image=colour_name)
        n("151", "RemoveBackground", bg_removal_model=["2", 0], image=["150", 0])
        n("152", "ImageCropToMask", images=["150", 0], masks=["151", 0], width=1024, height=1024, pad_factor=1.1,
          grow_mask=0, background="#000000")
        if p["model"] == "pixal3d":
            n("153", "Pixal3DConditioning", clip_vision_model=["5", 0], image=["152", 0], camera_angle_x=["13", 0])
        else:
            n("153", "Trellis2Conditioning", clip_vision_model=["5", 0], image=["152", 0])
        tex_cond = (["153", 0], ["153", 1])

    # coarse shape: structure, shape 512, upsample to the shape resolution
    n("20", "CFGOverride", model=["10", 0], cfg=1.0, start_percent=0.667, end_percent=1.0)
    n("21", "RescaleCFG", model=["20", 0], multiplier=0.7)
    n("22", "ModelSamplingSD3", model=["21", 0], shift=5.0)
    n("23", "EmptyTrellis2LatentStructure", batch_size=1)
    ks = dict(cfg=7.5, sampler_name="euler", denoise=1.0)
    st_s, st_shape, st_up = SAMPLING_STEPS.get(p.get("sampling") or "standard", SAMPLING_STEPS["standard"])
    n("24", "KSampler", model=["22", 0], positive=["14", 0], negative=["14", 1], latent_image=["23", 0],
      seed=seed, steps=st_s, scheduler="normal", **ks)
    n("25", "VAELoader", vae_name=f["shape_vae"])
    n("26", "VaeDecodeStructureTrellis2", samples=["24", 0], vae=["25", 0], resolution="32")
    n("27", "CFGOverride", model=["10", 0], cfg=1.0, start_percent=0.769, end_percent=1.0)
    n("28", "RescaleCFG", model=["27", 0], multiplier=0.5)
    n("29", "Trellis2ShapeStage", positive=["14", 0], negative=["14", 1], voxel=["26", 0])
    n("30", "KSampler", model=["28", 0], positive=["29", 0], negative=["29", 1], latent_image=["29", 2],
      seed=seed + 1, steps=st_shape, scheduler="normal", **ks)
    if p.get("shape_512"):
        # last resort after two out-of-memory runs (5.45.4): the 512-voxel shape decoded as it is, without the upsample
        # to 1024 (a candy sack full of little spheres asked for 10 GB more at the 1024 decode)
        n("33", "VaeDecodeShapeTrellis", samples=["30", 0], vae=["25", 0])
    else:
        n("31", "Trellis2UpsampleStage", positive=["29", 0], negative=["29", 1], shape_latent=["30", 0],
          vae=["25", 0], target_resolution=int(p["shape_resolution"]))
        n("32", "KSampler", model=["28", 0], positive=["31", 0], negative=["31", 1], latent_image=["31", 2],
          seed=seed + 1, steps=st_up, scheduler="simple", **ks)
        n("33", "VaeDecodeShapeTrellis", samples=["32", 0], vae=["25", 0])
    if p.get("keep_coarse"):
        n("34", "SaveGLB", mesh=["33", 0], filename_prefix=f"{prefix}_coarse")

    # two solid remeshes clean stair-steps and broken thin parts before Hi3D (AeroX's advice)
    # after two out-of-memory runs the remeshes go down to 512 as well: the 5.49.1 Corvette's V8 engine ran out at
    # RemeshMesh (14.5 GB in use, 1.8 GB more asked) on all three tries, the 512-voxel shape included
    remesh = {"resolution": 512 if p.get("shape_512") else 1024, "sign_mode": "solid", "sign_mode.fill": 20.0, "sign_mode.qef": False, "band": 1.0,
              "project_back": 0.0, "fix_poles": False, "smooth_iters": 0, "drop_small_components": 0.01,
              "precluster_max_verts": 20_000_000}
    n("35", "RemeshMesh", mesh=["33", 0], **remesh)
    n("36", "RemeshMesh", mesh=["35", 0], **remesh)

    if p.get("refiner") == "none":
        # no refiner: the 1024 shape, remeshed solid, goes straight to the game mesh. The refiners add fur and feather
        # relief that a 20 000-triangle game mesh cannot hold; decimation turned it into shards and loose slivers
        mesh = ["36", 0]
    elif p.get("refiner") == "direct3d_native":
        # Direct3D-V3 on ComfyUI's own nodes (0.48+, engines27): the same cascade and views, ComfyUI's sampler and
        # model management; the mesh comes back in the coarse mesh's frame
        mesh = __import__("sys").modules["engines27"].d3d_native_graph(n, p, names, seed, ["36", 0], ref_img, ref_mask)
    elif p.get("refiner") == "direct3d":
        # Direct3D-V3: the cascade 512 -> detail, front picture plus every drawn view (the multiview node turns the
        # voxel grid a quarter turn per view and blends the views per surface patch). The pictures go in with their
        # cut-out masks (white = object), so the node never needs its own BiRefNet. Its mesh comes back in its own
        # normalised frame and is fitted onto the coarse mesh's bounds, the frame the texture voxels and bakes use.
        n("90", "Direct3DV3ModelLoader", model=D3D_MODEL, precision="auto", offload="model", image_encoder="auto")
        refine = dict(direct3d_model=["90", 0], image=ref_img, mask=ref_mask, coarse_mesh=["36", 0],
                      resolution=str(p["detail"]), start_from="512", seed=seed, steps=int(p.get("d3d_steps") or D3D_STEPS),
                      guidance_scale=D3D_GUIDANCE, target_faces=0, max_tokens=D3D_MAX_TOKENS, mc_threshold=-1.0)
        extra = {}
        for i, v in enumerate(("left", "back", "right")):
            if f"view_{v}" in names and p["model"] == "pixal3d_mv":
                b = 200 + 10 * i
                extra[f"{v}_image"] = [str(b), 0]
                extra[f"{v}_mask"] = [str(b + 1), 0]
        if extra:
            n("91", "Direct3DV3RefineMeshMultiview", view_sharpness=2.0, **refine, **extra)
        else:
            n("91", "Direct3DV3RefineMesh", **refine)
        n("92", "MediaGenFitMeshBounds", mesh=["91", 0], reference=["36", 0])
        mesh = ["92", 0]
    else:
        # Hi3D refinement chain
        n("40", "Hi3DCheckpointLoader", ckpt_name=f["hi3d"])
        n("41", "CLIPVisionLoader", clip_name=f["dinov2"])
        n("42", "CLIPVisionLoader", clip_name=f["clip_l"])
        n("43", "ImageCropToMask", images=ref_img, masks=ref_mask, width=1024, height=1024, pad_factor=1.2, grow_mask=0, background="#ffffff")
        n("44", "Hi3DConditioning", dino_vision=["41", 0], clip_vision=["42", 0], image=["43", 0])
        mesh = ["36", 0]
        for i, res in enumerate(PASSES[p["detail"]]):
            b = 100 + 10 * i
            n(str(b), "Hi3DRefineStage", positive=["44", 0], negative=["44", 1], mesh=mesh, resolution=res)
            n(str(b + 1), "Hi3DSampler", model=["40", 0], positive=[str(b), 0], negative=[str(b), 1], latent=[str(b), 2],
              seed=seed, steps=int(p["steps"]))
            n(str(b + 2), "VAEDecodeHi3D", samples=[str(b + 1), 0], vae=["40", 1])
            mesh = [str(b + 2), 0]
    if p.get("keep_detail", True) or not p.get("game_faces"):
        n("50", "SaveGLB", mesh=mesh, filename_prefix=f"{prefix}_detail")

    # game version: decimate, unwrap, bake, one textured GLB
    if p.get("game_faces"):
        tex = int(p["texture_size"])
        src = mesh
        if p.get("clean_mesh") and (p.get("refiner") != "none" or p.get("clean_always")):
            # one watertight solid before the game mesh is cut (5.38.0). The refined mesh carries loose shards,
            # double shells and faces buried inside the body: 22 of 27 game models were not watertight, 23
            # self-intersected, and up to 41 % of a model's 20 000 triangles sat where no view can see them, so the
            # unwrap cut the atlas into up to 1500 islands. Solid mode closes it into one skin and drops the crumbs;
            # the triangle budget then goes to surface that shows, and the bakes read this clean mesh, not the shards
            cres = min(clean_res(p), 384 if p.get("shape_512") else 4096)
            n("55", "RemeshMesh", mesh=mesh, resolution=cres,
              **{"sign_mode": "solid", "sign_mode.fill": 20.0,
                                                                      "sign_mode.qef": False},
              band=1.0, project_back=0.0, fix_poles=True, smooth_iters=2, drop_small_components=0.01,
              precluster_max_verts=20_000_000)
            src = high = ["55", 0]
            if cres > 1024:
                # 5.62.0: a 1536 clean-up gives several million faces: the bakes read a 2M-face copy (PixelArtistry's
                # 1.1 workflows: remesh 1536, then decimate to 2M)
                n("56", "DecimateMesh", mesh=["55", 0], target_face_count=BAKE_SOURCE_FACES, placement_mode="midpoint")
                src = high = ["56", 0]
        else:
            n("60", "DecimateMesh", mesh=mesh, target_face_count=BAKE_SOURCE_FACES, placement_mode="midpoint")
            high = ["60", 0]
        # room for the parts added after the paint (5.39.0): eyewear, lens plates and a rebuilt tail add up to ~1000
        # triangles, and 5.38.7's lens surfaces took the Bear to 21 300, over Roblox's 20 000 MeshPart limit
        budget = int(p["game_faces"])
        target = budget - min(PARTS_RESERVE_MAX, int(budget * PARTS_RESERVE)) if p.get("texture") else budget
        if p.get("game_mesh") == "lato2":
            # 5.47.0: LATO.2 rebuilds the surface with artist-like topology (edges follow the form) instead of
            # collapsing the dense mesh's own triangles; the refined detail goes into the normal map baked below.
            # It wants a dense but not huge input (PixelArtistry: trimmed to 300k first) and places 200-5000
            # vertices, about two triangles each
            n("60", "DecimateMesh", mesh=src, target_face_count=LATO_INPUT_FACES, placement_mode="midpoint")
            n("61", "LATO2Remesh", mesh=["60", 0], vertex_count=lato_vertices(target), seed=seed % (2**31 - 1),
              filename_prefix=f"{prefix.replace('/', '_')}_lato2")
        else:
            n("61", "DecimateMesh", mesh=src, target_face_count=target, placement_mode="midpoint")
        n("62", "MeshSmoothNormals", mesh=["61", 0], crease_angle=180.0)
        # padding 3: with 1 texel the two sides of a seam bled into each other (a seam through a pupil on 5 of 8 eyes)
        n("63", "UnwrapMesh", mesh=["62", 0], segmenter=p.get("unwrap_method") or "pec", resolution=tex, padding=3,
          weld_distance=0.0002)
        low = ["63", 0]
        n("64", "BakeNormalMapFromMesh", low_poly=low, high_poly=high, resolution=tex, cage_distance=0.05, ignore_backfaces=True)
        n("65", "BakeAmbientOcclusion", low_poly=low, high_poly=high, resolution=min(tex, 2048), samples=64,
          max_distance=0.71, strength=1.0, bias=0.01)
        if p.get("texture"):
            n("70", "VAELoader", vae_name=f["texture_vae"])
            up = ("29", "30") if p.get("shape_512") else ("31", "32")
            pos_t, neg_t = tex_cond if tex_cond else ([up[0], 0], [up[0], 1])
            n("71", "Trellis2TextureStage", positive=pos_t, negative=neg_t, shape_latent=[up[1], 0])
            n("72", "KSampler", model=["10", 0], positive=["71", 0], negative=["71", 1], latent_image=["71", 2],
              seed=seed + 2, steps=TEXTURE_STEPS, cfg=TEXTURE_CFG, sampler_name="euler", scheduler="normal",
              denoise=1.0)
            n("73", "VaeDecodeTextureTrellis", samples=["72", 0], vae=["70", 0], shape_subdivides=["33", 1])
            # the voxel colours sit in the TRELLIS.2 mesh's frame; Hi3D fits its meshes to that frame
            n("74", "BakeTextureFromVoxel", mesh=low, voxel_colors=["73", 0], texture_size=tex, reference_mesh=["33", 0])
            n("80", "ApplyTextureToMesh", mesh=low, base_color=["74", 0], metallic=["74", 1], roughness=["74", 2],
              occlusion=["65", 0], normal_map=["64", 0])
        else:
            n("75", "EmptyImage", width=tex, height=tex, batch_size=1, color=0xB4B4B4)
            n("80", "ApplyTextureToMesh", mesh=low, base_color=["75", 0], occlusion=["65", 0], normal_map=["64", 0])
        n("81", "MeshSmoothNormals", mesh=["80", 0], crease_angle=180.0)
        n("82", "SaveGLB", mesh=["81", 0], filename_prefix=f"{prefix}_game")
    if combined:                               # every stage reads the combined drawings, not the anchor's alone
        own = {nid for nid, node in g.items() if node["class_type"] == "ConditioningCombine"}
        for nid, node in g.items():
            if nid in own:
                continue
            for k, v in node["inputs"].items():
                if v == ["14", 0]:
                    node["inputs"][k] = list(combined[0])
    return g


# ---------------------------------------------------------------- finishing

ROLE_ORDER = ("game", "detail", "coarse")


FLAT_RATIO = 0.12      # thinnest side under 12% of the largest: a relief, not a figure


_FLAT_THINGS = re.compile(
    r"\b(wrench|spanner|key|coin|token|medal|badge|sword|blade|knife|dagger|axe|spatula|ruler|shield|card|ticket|"
    r"letter|envelope|paper|scroll|map|book ?mark|leaf|feather|plank|board|sign|signpost|plate|disc|disk|coaster|"
    r"tile|panel|door|gate|mirror|frame|flag|banner|ring|bracelet|comb|saw|scissors|tag|label|wing)s?\b", re.I)


_FIGURE_WORDS = re.compile(
    r"\b(person|people|man|woman|boy|girl|child|kid|character|hero|knight|warrior|soldier|wizard|king|queen|robot|"
    r"creature|monster|animal|dog|cat|bear|horse|dragon|bird|figure|figurine|statue|mascot|holding|wearing|riding|"
    r"standing|sitting|house|car|truck|vehicle|building|chair|table)s?\b", re.I)


def _flat_by_nature(p: dict, job: dict) -> bool:
    """True when what was asked for is a naturally flat thing (a wrench at 12% depth is right, not a relief)."""
    text = " ".join(str(x or "") for x in (p.get("description"), p.get("prompt"), p.get("name"), job.get("name")))
    text = text.replace("_", " ")
    # "a knight holding a sword" is a figure: a flat knight still needs the warning
    return bool(_FLAT_THINGS.search(text)) and not _FIGURE_WORDS.search(text)


def _flatness(path) -> Optional[float]:
    """Thinnest / largest side of a GLB's bounding box, from the POSITION accessors' min and max (no extra libraries).
    None when the file can't be read."""
    import struct
    try:
        data = Path(path).read_bytes()
        if data[:4] != b"glTF":
            return None
        length, ctype = struct.unpack_from("<II", data, 12)
        if ctype != 0x4E4F534A:                      # "JSON"
            return None
        gltf = json.loads(data[20:20 + length])
        lo, hi = [float("inf")] * 3, [float("-inf")] * 3
        for mesh in gltf.get("meshes", []):
            for prim in mesh.get("primitives", []):
                acc = gltf["accessors"][prim["attributes"]["POSITION"]]
                for i in range(3):
                    lo[i] = min(lo[i], acc["min"][i])
                    hi[i] = max(hi[i], acc["max"][i])
        size = [h - l for h, l in zip(hi, lo)]
        return round(min(size) / max(size), 3) if max(size) > 0 else None
    except (OSError, ValueError, KeyError, IndexError, TypeError, struct.error):
        return None


def _pieces(path) -> Optional[dict]:
    """How the model's surface splits into loose pieces: {"pieces": pieces with >= 1 % of the area, "largest": the
    biggest piece's share, "stray": small pieces (< 3 %) standing apart from the rest (> 2 % of the size away)}. None
    when it can't be read.
    A model whose drawings disagree breaks into shards (round 19's tipped cauldron); a stray chunk floats near a paw."""
    try:
        import numpy as np
        import trimesh
        sc = trimesh.load(str(path), force="scene")
        geoms = [g for g in sc.dump() if isinstance(g, trimesh.Trimesh) and len(g.faces)]
        if not geoms:
            return None
        m = trimesh.util.concatenate(geoms)
        m = trimesh.Trimesh(vertices=m.vertices, faces=m.faces, process=True)      # welds UV seams
        comps = m.split(only_watertight=False)
        if not comps:
            return None
        areas = np.array([c.area for c in comps])
        total = float(areas.sum()) or 1.0
        share = areas / total
        size = float(np.ptp(m.vertices, axis=0).max()) or 1.0
        from scipy.spatial import cKDTree
        tree = cKDTree(comps[int(areas.argmax())].vertices)
        stray = 0
        for c, sh in zip(comps, share):
            if sh < 0.03:
                d, _ = tree.query(c.vertices[:: max(1, len(c.vertices) // 40)])
                if float(np.min(d)) > 0.02 * size:
                    stray += 1
        return {"pieces": int((share >= 0.01).sum()), "largest": round(float(share.max()), 3), "stray": stray}
    except Exception as exc:  # noqa: BLE001
        log.debug("pieces check failed for %s: %s", path, exc)
        return None


def _free_quietly() -> None:
    """Unload ComfyUI's models (a cancelled build would otherwise leave TRELLIS.2 / Klein in VRAM)."""
    try:
        with httpx.Client(base_url=S.COMFY_URL, timeout=30) as c:
            S._comfy_free(c)
    except Exception as exc:  # noqa: BLE001
        log.warning("could not free ComfyUI's memory: %s", exc)


def _skipped(said: list, what: str) -> None:
    """5.63.0: a check or fix step that threw was only logged, and the job ended "done" as if it had run. The step is
    named in the job's notes, once."""
    line = f"{what} did not run (an error, see the log): the model is delivered without it"
    if line not in said:
        said.append(line)


# ---------------------------------------------------------------- the verdict (5.66.0, MG-21)

VERDICTS = ("pass", "needs_review", "fail")


def failed(check: str, level: str, what: str) -> dict:
    """One entry of a job's failed_checks. level: "fail" (the model is wrong) or "needs_review" (a person should
    look, or the check gave no answer)."""
    return {"check": check, "level": level, "what": str(what)[:400]}


def verdict_of(checks: list) -> dict:
    """{"verdict": pass | needs_review | fail, "failed_checks": [...]}, the fields a 3D job ends with. status stays
    "done" (there is a model to look at); a caller that reads only fields now sees that a check failed."""
    worst = max((VERDICTS.index(c["level"]) for c in checks), default=0)
    return {"verdict": VERDICTS[worst], "failed_checks": list(checks)}


def child_checks(job: Optional[dict]) -> list:
    """The failed checks of the child job that built the model, for the job that hands it on."""
    return list((job or {}).get("failed_checks") or [])


def left_out_checks(p: dict) -> list:
    """MG-23: a drawing the checks took out of the build leaves its side guessed (the Nature Shield's grips are only
    on its BACK drawing)."""
    return [failed("drawing_left_out", "needs_review", f"the {v} drawing was not used, so that side of the model is a "
                                                       "guess") for v in p.get("left_out_views") or []]


def shape_failures(chk: Optional[dict]) -> list:
    """build_checks' findings as failed checks. What a rebuild is worth (too many legs, two or more short, a crumpled
    surface, a large separate part) fails the model; a stub, one leg short or a thin sheet asks for a look, because
    the leg counter reads wing claws and tails as legs too often to fail a model on those alone."""
    if not chk:
        return []
    out = []
    retry = chk.get("retry") or []
    lc, sq = chk.get("lc") or {}, chk.get("sq") or {}
    if chk.get("want") is not None and lc.get("problems"):
        out.append(failed("legs", "fail" if any(str(r).endswith("legs") for r in retry) else "needs_review",
                          "; ".join(lc["problems"]) + f" ({chk['want']} expected from {chk.get('src')})"))
    if sq.get("problems"):
        out.append(failed("surface", "fail", "; ".join(sq["problems"])))
    big = [sp for sp in (chk.get("separate") or []) if sp.get("share", 0) >= SEPARATE_RETRY]
    if chk.get("separate"):
        out.append(failed("separate_part", "fail" if big else "needs_review",
                          f"{len(chk['separate'])} part(s) do not touch the body"))
    if len(chk.get("problems") or []) > 0 and not out and not any(str(r).startswith("review:") for r in retry):
        out.append(failed("shape", "needs_review", "; ".join(chk["problems"])))
    return out


# ---------------------------------------------------------------- the tail step

_BIRD_RX = re.compile(r"\b(birds?|beaks?|tail feathers?|feather(?:ed|y)? tail|woodpecker|hawk|eagle|falcon|owl|crow|raven|"
                      r"vulture|buzzard|goose|duck|chicken|rooster|hen|turkey|pigeon|parrot|penguin|heron|pelican|"
                      r"ostrich|seagull|sparrow|peacock|flamingo|toucan|magpie|bluejay)s?\b", re.I)
_SKIN_WINGS_RX = re.compile(r"\b(bat|dragon|wyvern|demon|devil|gargoyle|imp|griffin|gryphon|pterodactyl|succubus)s?\b", re.I)


def feather_tailed(description: Optional[str], expected_parts: Optional[dict] = None) -> bool:
    """A bird: its tail is a fan of feathers, which the tail step would replace with a smooth tube (5.66.0:
    EN-WOODPECKER). Anything winged counts unless it is named as a bat, a dragon or the like."""
    d = str(description or "")
    if _SKIN_WINGS_RX.search(d):
        return False
    import parts3d
    return bool(_BIRD_RX.search(d)) or parts3d.has_wings(d, expected_parts)


def _tail_step(g: Path, side, front, back, desc: str, p: dict, want_legs: Optional[int]) -> dict:
    """tailfix.rebuild_tail on a copy, taken over only when no leg went with the old tail (5.66.0: EN-WBOAR lost its
    right hind leg to the tail step and still said "legs 4", a count made before the step)."""
    import shutil
    import legs
    import tailfix
    if feather_tailed(desc, p.get("expected_parts")):
        return {"rebuilt": False, "note": None, "skipped": "a bird: its feather tail is not replaced with a tube"}
    copy = g.with_name(g.stem + "_tailfix.glb")
    try:
        r = tailfix.rebuild_tail(g, side, front_drawing=front, back_drawing=back, out=copy, description=desc,
                                 expected_legs=want_legs)
        if not r.get("rebuilt"):
            return r
        n = [int((legs.count_legs(f, want_legs, p.get("other_ground_contacts")) or {}).get("reaching") or 0)
             for f in (g, copy)]
        if want_legs and n[1] < min(n[0], want_legs):     # a dropped tail that was counted as a leg may go
            return dict(r, rebuilt=False, note=None, skipped=f"the rebuilt tail left {n[1]} legs of {n[0]}: the model "
                                                             "is kept as it was")
        shutil.copyfile(copy, g)
        return r
    finally:
        copy.unlink(missing_ok=True)


def _fix_parts(jid: str, p: dict, files: dict, sizes: dict, reviewed: dict) -> list:
    """The part fixes after the paint (5.39.0), on the painted game model and its Hi3D copy: the eyes repainted from the
    front drawing (eyes.py), the eyewear rebuilt as clean geometry (glasses.py; else the 5.38.5 lens caps), and a tail
    that went wrong rebuilt along the side drawing's tail (tailfix.py). Each step is skipped on its own when it finds
    nothing or fails. Any change drops the review made before it. -> notes; a lens note first, prefixed "lens:"."""
    import texproject
    ins = p.get("inputs") or {}
    front = ins.get("image")
    side = ins.get("view_left") if ins.get("view_left") and Path(ins["view_left"]).is_file() else None
    back = ins.get("view_back") if ins.get("view_back") and Path(ins["view_back"]).is_file() else None
    desc = str(p.get("description") or "")
    lens, out = None, []
    want_legs = _expected_legs(S._get(jid) or {"params": p})[0]
    S._update(jid, progress="fixing the eyes, eyewear and tail")
    for key in ("glb", "glb_hi3d"):
        if key not in files:
            continue
        g = Path(S._url_to_path(files[key]))
        changed, said = False, []
        try:
            import eyes
            r = eyes.repaint_eyes(g, front, side_drawing=side)
            log.info("job %s: eyes on %s: %s", jid, key, r.get("note") or r.get("skipped"))
            if r.get("eyes"):
                changed = True
                said.append(r.get("note"))
            elif r.get("skipped") and "already matches" not in r["skipped"]:       # 5.67.2: the Mole's was only in the log
                import glasses
                why = r["skipped"]
                if "dark lenses" in why and desc and not re.search(rf"\b(?:{glasses.EYEWEAR_WORDS})\b", desc, re.I):
                    why = "no pair of eyes found in it"       # 5.68.1: said of BS-MATRIARCH, who wears no glasses
                said.append(f"the eyes were not repainted from the front drawing: {why}")
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s: eye repaint failed on %s: %s", jid, key, exc)
            _skipped(said, "the eye repaint")
        wear_lenses = False
        try:
            import glasses
            r = glasses.build_eyewear(g, front, side_drawing=side, description=desc)
            log.info("job %s: eyewear on %s: %s", jid, key, r.get("note") or r.get("skipped"))
            if r.get("parts"):
                changed = True
                wear_lenses = bool(r.get("lenses"))
                said.append(r.get("note"))
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s: eyewear step failed on %s: %s", jid, key, exc)
            _skipped(said, "the eyewear step")
        if not wear_lenses:          # 5.38.5: open glasses rims get a lens where the drawing shows a solid, tinted one
            try:
                r = texproject.cap_lenses(g, front)
                if r.get("lenses"):
                    changed = True
                if key == "glb" and r.get("note"):
                    lens = r.get("note")
            except Exception as exc:  # noqa: BLE001
                log.warning("job %s: lens step failed on %s: %s", jid, key, exc)
                _skipped(said, "the lens step")       # 5.66.0: only when it threw (it was said on all 46 jobs)
        if not side:
            log.info("job %s: tail on %s: no side drawing (%s)", jid, key, ins.get("view_left"))
        else:
            try:
                r = _tail_step(g, side, front, back, desc, p, want_legs)
                log.info("job %s: tail on %s: %s", jid, key, r.get("note") or r.get("skipped"))
                if r.get("rebuilt"):
                    changed = True
                    said.append(r.get("note"))
                elif r.get("fault"):
                    said.append(f"the tail is not as drawn ({r['fault']}) and was left as it is: {r.get('skipped')}")
            except Exception as exc:  # noqa: BLE001
                log.warning("job %s: tail step failed on %s: %s", jid, key, exc)
                _skipped(said, "the tail step")
        if changed:
            sizes[key] = g.stat().st_size
            reviewed.pop(str(g), None)
            reviewed.pop("_sheet_" + str(g), None)
        if key == "glb":
            out = [n_ for n_ in said if n_]
            if changed and p.get("game_faces"):
                try:
                    import trimesh
                    sc = trimesh.load(str(g), force="scene")
                    tris = sum(len(m.faces) for m in sc.geometry.values())
                    if tris > int(p["game_faces"]):
                        out.append(f"the added parts took the game model to {tris} triangles, over the "
                                   f"{int(p['game_faces'])} asked for: decimate it a little before a Roblox import")
                except Exception as exc:  # noqa: BLE001
                    log.warning("job %s: triangle count failed: %s", jid, exc)
    return (["lens:" + lens] if lens else []) + out



def finish_mesh3d(jid: str, entry: dict) -> None:
    job = S._get(jid)
    items = S._outputs(entry, "3d")
    if not items:
        raise RuntimeError("ComfyUI finished but saved no 3D model")
    dest_dir = S._dest(job["library"], "3d")
    base = f"{job['name']}_{jid[:8]}"
    found: dict = {}
    for item in items:                      # SaveGLB names files <prefix>_<role>_00001_.glb
        fname = item.get("filename", "")
        role = next((r for r in ROLE_ORDER if f"_{r}_" in fname), f"extra{len(found)}")
        found.setdefault(role, item)
    files, sizes = {}, {}
    main_role = "game" if "game" in found else "detail" if "detail" in found else next(iter(found))
    for role in sorted(found, key=lambda r: (r != main_role, r)):     # the main file first: game, else detail
        out = S._take(found[role], dest_dir / (f"{base}.glb" if role == "game" else f"{base}_{role}.glb"))
        key = "glb" if role == main_role else f"glb_{role}"
        files[key] = S._url(out)
        sizes[key] = out.stat().st_size
    p = job["params"]
    paint_note, outline_warn = None, None
    strays_note = None
    turn_note = None
    skipped: list = []                # 5.63.0: the check and fix steps that threw, for the notes (_skipped)
    if p.get("shape_from") == "anchor":
        turn_note = _face_front(jid, p, files)
    if main_role == "game" and p.get("drop_strays", True):
        try:
            import texproject
            n = texproject.drop_loose_pieces(S._url_to_path(files["glb"]))
            if n:
                strays_note = (f"removed {n} small loose piece{'s' if n > 1 else ''} floating apart from the game model "
                               "(the detailed .glb keeps them)")
                sizes["glb"] = Path(S._url_to_path(files["glb"])).stat().st_size
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s: loose-piece removal failed: %s", jid, exc)
            _skipped(skipped, "the removal of loose pieces")
    # the checks and the one retry come BEFORE the paint (5.38.0): 14 of 27 builds were rebuilt after UltraTex had
    # already painted the first one (4-6 GPU minutes each), and the notes described the build that was thrown away
    qa_note, qa_warn = None, None
    contacts_note, contacts_warn = None, None
    kept_chk: Optional[dict] = None            # the shape checks of the build that is delivered, for the verdict
    qa_res: Optional[dict] = None
    reviewed: dict = {}                        # glb path -> (note, warning, result) of the close review
    if main_role == "game":
        try:
            chk = build_checks(job, S._url_to_path(files["glb"]))
            contacts_note = chk["note"]
            kept_chk = chk
            if not chk.get("retry") and p.get("leg_retry", True):
                chk = _review_for_retry(jid, p, chk, S._url_to_path(files["glb"]), reviewed, dest_dir, base)
            if chk.get("retry") and p.get("leg_retry", True):
                retry = _retry_build(jid, job, p, chk, files, sizes, reviewed, dest_dir, base)
                if retry:
                    if retry.get("files"):
                        files, sizes = retry["files"], retry["sizes"]
                    contacts_note = retry["note"]
                    kept_chk = retry.get("chk") or chk
                    contacts_warn = retry.get("warning")
            elif chk["problems"]:
                contacts_warn = "; ".join(chk["problems"])
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s: leg and surface checks failed: %s", jid, exc)
            _skipped(skipped, "the leg and surface checks")
    if (S._get(jid) or {}).get("status") == "cancelled":       # cancelled while it was rebuilt: no paint, no review
        log.info("job %s: cancelled before the paint", jid)
        _free_quietly()
        return
    ut_note, ut_warn, ut_done = None, None, False
    if main_role == "game" and p.get("texture") and p.get("texture_model") == "ultratex" and not p.get("paint_later"):
        ut_done, ut_note, ut_warn = _ultratex_paint(jid, p, files, sizes, dest_dir, base)
    if main_role == "game" and (p.get("model") == "pixal3d_mv" or p.get("shape_from") == "anchor") \
            and p.get("texture") and p.get("paint_views", True) and not ut_done and not p.get("paint_later"):
        # over UltraTex + Hi3D (hybrid) the drawings painted ghost parts (a tail, a horn): only without UltraTex
        S._update(jid, progress="painting the colours from the drawings")
        glb_path = S._url_to_path(files["glb"])
        paint_note, outline_warn = paint_drawings(jid, p, glb_path)
        sizes["glb"] = Path(glb_path).stat().st_size
    if (S._get(jid) or {}).get("status") == "cancelled":       # cancelled during the paint: stop here
        log.info("job %s: cancelled during the paint", jid)
        _free_quietly()
        return
    # every painted copy is matte (5.38.6: the copies that kept the shape model's metal map gave chrome eyes)
    for key in [k for k in files if k.startswith("glb") and k != "glb_detail"]:     # the detail mesh has no paint
        try:
            import texproject
            texproject.make_matte(S._url_to_path(files[key]))
            sizes[key] = Path(S._url_to_path(files[key])).stat().st_size
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s: matte material on %s failed: %s", jid, key, exc)
            _skipped(skipped, "the matte material step")
    lens_note = None
    parts_notes: list = []
    # a retry build that its parent paints with UltraTex afterwards gets its lenses and parts then, not now
    repainted_later = bool(job.get("parent")) and p.get("texture_model") == "hi3d" and p.get("paint_views") is False
    if main_role == "game" and p.get("texture") and not p.get("paint_later") and not repainted_later \
            and (p.get("inputs") or {}).get("image"):
        parts_notes = _fix_parts(jid, p, files, sizes, reviewed)
        lens_note = parts_notes.pop(0) if parts_notes and parts_notes[0] and parts_notes[0].startswith("lens:") else None
        lens_note = lens_note[5:] if lens_note else None
    if ut_done or paint_note:                  # a review made before the paint (the retry's) no longer shows the model
        kept_ = str(S._url_to_path(files["glb"]))
        reviewed.pop(kept_, None)
        reviewed.pop("_sheet_" + kept_, None)
    if p.get("views_png") and Path(p["views_png"]).is_file():          # the views the model was built from
        import shutil
        out = dest_dir / f"{base}_views.png"
        shutil.copyfile(p["views_png"], out)
        files["views_png"] = S._url(out)
        sizes["views_png"] = out.stat().st_size
    if main_role == "game" and S.mesh_tools is not None:
        work = dest_dir / f".angles_{jid}"
        try:
            S._update(jid, progress="drawing the 10-angle sheet")
            ang = S.mesh_tools.angles_sheet(S._url_to_path(files["glb"]), work, dest_dir / f"{base}_angles.png")
            if ang:
                files["angles_png"] = S._url(ang)
                sizes["angles_png"] = ang.stat().st_size
                if p.get("qa", True):
                    ref = p.get("views_png") if p.get("views_png") and Path(p["views_png"]).is_file() else \
                        (p.get("inputs") or {}).get("image")
                    kept = str(S._url_to_path(files["glb"]))
                    if kept in reviewed:
                        qa_note, qa_warn, qa_res = reviewed[kept]
                        if reviewed.get("_sheet_" + kept):
                            files["review_png"] = reviewed["_sheet_" + kept]
                    else:
                        qa_note, qa_warn, qa_res = review_model(jid, p, S._url_to_path(files["glb"]), ref, work,
                                                                dest_dir, base, files, sizes)
                    if qa_res is not None:
                        S._update(jid, qa=qa_res)
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s: 10-angle sheet / check failed: %s", jid, exc)
            _skipped(skipped, "the 10-angle sheet and its check")
        finally:
            import shutil as _sh
            _sh.rmtree(work, ignore_errors=True)
    ordered = files
    for key, url in files.items():         # every file gets its record, so the Files page links each one to the job
        S._sidecar(S._url_to_path(url), job, part=key, faces_target=p.get("game_faces"), detail=p.get("detail"), sizes=sizes)
    warning = job.get("warning")
    flat = _flatness(S._url_to_path(next(iter(files.values()))))   # the main file comes first
    if flat is not None and flat < FLAT_RATIO and _flat_by_nature(p, job):
        flat = None        # 5.51: a wrench, key, coin or sword is meant to be flat (the sweep's wrench was warned)
    if flat is not None and flat < FLAT_RATIO:
        note = (f"the model came out flat: its depth is about {flat * 100:.0f}% of its size, so it is a relief, not a "
                "figure. The 3D model reads a flat, unshaded drawing as a flat object. Run it again with "
                "shaded_render=true (redraws the picture as a shaded 3D-style render first), or use a shaded "
                "three-quarter picture.")
        warning = f"{warning}; {note}" if warning else note
    pc = _pieces(S._url_to_path(next(iter(files.values()))))
    if pc and pc["largest"] < 0.6 and pc["pieces"] >= 6:
        note = (f"the model came out in pieces: {pc['pieces']} large loose parts, the biggest only "
                f"{pc['largest'] * 100:.0f}% of the surface. The drawings probably disagree (a side view drawn tipped, "
                "opened or in another pose than the front): build it again with skip_views=[\"side\"] (or "
                "[\"back\"]), or from fewer views.")
        warning = f"{warning}; {note}" if warning else note
    for extra in (outline_warn, ut_warn, contacts_warn, qa_warn):
        if extra:
            warning = f"{warning}; {extra}" if warning else extra
    view_extra = []
    if pc and pc["stray"]:
        view_extra.append(f"{pc['stray']} small loose piece{'s' if pc['stray'] > 1 else ''} float"
                          f"{'' if pc['stray'] > 1 else 's'} apart from the model; delete "
                          f"{'them' if pc['stray'] > 1 else 'it'} in Blender or Studio if unwanted")
    notes = list(p.get("view_notes") or []) + list((S._get(jid) or {}).get("refiner_notes") or p.get("refiner_notes") or []) + view_extra
    if turn_note:
        notes.append(turn_note)
    if strays_note:
        notes.append(strays_note)
    if p.get("texture_model_note"):
        notes.append(p["texture_model_note"])
    if ut_note:
        notes.append(ut_note)
    if paint_note:
        notes.append(paint_note)
    if lens_note:
        notes.append(lens_note)
    notes.extend(n_ for n_ in parts_notes if n_)
    notes.extend(skipped)
    if contacts_note:
        notes.append(contacts_note)
    if qa_note:
        notes.append(qa_note)
    mapchk = None
    if p.get("game_faces") and files.get("glb"):
        # 5.47.0: the baked maps and the UV layout read back (a bake fails quietly: black AO, flipped normals)
        try:
            import bakecheck
            mapchk = bakecheck.check(S._url_to_path(files["glb"]), repair=True)
            line = bakecheck.summary(mapchk)
            if line:
                notes.append(line)
            if mapchk.get("problems"):
                bad = "the map check found: " + "; ".join(mapchk["problems"])
                warning = f"{warning}; {bad}" if warning else bad
            notes.extend(mapchk.get("notes") or [])
            if "occlusion" not in (mapchk.get("removed") or []):
                ao_note = bakecheck.ao_into_colour(S._url_to_path(files["glb"]))
                if ao_note:
                    notes.append(ao_note)
                    mapchk.setdefault("removed", [])
            if mapchk.get("removed") is not None:
                sizes["glb"] = Path(S._url_to_path(files["glb"])).stat().st_size
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s: map check failed: %s", jid, exc)
            _skipped(notes, "the texture map check")
    notes.append("review_png shows the game model from 16 close views (8 turns, 4 low under-belly, top, bottom, 2 at "
                 "ground level) and angles_png from 10: look at every view before judging it") \
        if files.get("review_png") else (notes.append("angles_png shows the game model from 10 angles (8 turns every 45 "
                                                      "degrees, top, bottom): look at every angle before judging it")
                                         if files.get("angles_png") else None)
    checks = []
    if main_role != "game":
        checks.append(failed("not_run", "needs_review", "no game version was made, so nothing was checked"))
    else:
        if kept_chk is not None and parts_notes:
            # the parts steps ran after the legs were counted: count them again on the file that is delivered
            try:
                import legs
                want = kept_chk.get("want")
                lc = legs.count_legs(S._url_to_path(files["glb"]), want, p.get("other_ground_contacts"))
                before = int((kept_chk.get("lc") or {}).get("reaching") or 0)
                if lc and int(lc.get("reaching") or 0) < before:
                    line = f"a leg was lost after the paint: {lc['reaching']} reach the ground, {before} did before"
                    checks.append(failed("legs", "fail", line))
                    warning = f"{warning}; {line}" if warning else line
            except Exception as exc:  # noqa: BLE001
                log.warning("job %s: second leg count failed: %s", jid, exc)
                _skipped(notes, "the second leg count")
        checks += shape_failures(kept_chk)
        if (qa_res or {}).get("verdict") in ("bad", "unsure"):
            bad = qa_res["verdict"] == "bad"
            what = "; ".join(str(x.get("what")) for x in (qa_res.get("problems") or [])) if bad else ""
            checks.append(failed("vision_review", "fail" if bad else "needs_review", what or qa_warn or "unsure"))
        elif qa_warn:
            checks.append(failed("vision_review", "needs_review", qa_warn))
        elif p.get("qa", True) and not qa_note:
            checks.append(failed("vision_review", "needs_review", "the model was not checked by the vision model"))
        for name_, line in (("outline", outline_warn), ("texture", ut_warn)):
            if line:
                checks.append(failed(name_, "needs_review", line))
        if (mapchk or {}).get("problems"):
            checks.append(failed("texture_maps", "needs_review", "; ".join(mapchk["problems"])))
        checks += left_out_checks(p)
    if flat is not None and flat < FLAT_RATIO:
        checks.append(failed("flat", "needs_review", f"the depth is {flat * 100:.0f}% of the size"))
    if pc and pc["largest"] < 0.6 and pc["pieces"] >= 6:
        checks.append(failed("pieces", "fail", f"{pc['pieces']} large loose parts"))
    checks += [failed("not_run", "needs_review", n_) for n_ in dict.fromkeys(notes) if "did not run (an error" in str(n_)]
    S._update(jid, status="done", finished=S.now(), files=ordered, warning=warning, depth_ratio=flat,
              **verdict_of(checks),
              **({"notes": notes} if notes else {}), **({"map_check": mapchk} if mapchk else {}))
    with httpx.Client(base_url=S.COMFY_URL, timeout=30) as c:    # TRELLIS.2 + Hi3D would otherwise stay in VRAM and RAM
        S._comfy_free(c)
    log.info("job %s done: %s (%s)", jid, base, ", ".join(ordered))


YAW_FOR = {"front": 0.0, "left": 90.0, "back": 180.0, "right": 270.0}
FLIP_MARGIN = 0.05      # side-outline gain needed to turn a model round (the Bear: 0.10 to 0.12 either way)


def flip_scores(glb, sides: dict, yaw: float, flip: float) -> dict:
    """Side-drawing outline match of the model turned by yaw and by yaw plus half a turn: {yaw: IoU, flip: IoU}."""
    import texproject
    return texproject.orientation_scores(glb, sides, yaws=[yaw, flip])


def _face_front(jid: str, p: dict, files: dict) -> Optional[str]:
    """A build from one anchor drawing is posed to that drawing (the pictured side toward +Z). Turn every saved model
    so it faces +Z like every other build: a quarter turn for a side anchor. The turn is checked against the
    drawings' outlines (texproject.orientation_scores): when another quarter turn matches them clearly better, that
    one is used and the note says so. -> a note or None."""
    import texproject
    view = p.get("shape_view") or "front"
    want = YAW_FOR.get(view, 0.0)
    ins = p.get("inputs") or {}
    drawn = {"front": ins.get("image"), **{v: ins.get(f"view_{v}") for v in ("left", "back", "right")}}
    drawn = {k: v for k, v in drawn.items() if v and Path(v).is_file()}
    main = S._url_to_path(files[next(iter(files))])
    yaw, note = want, None
    if view == "three_quarter":
        # posed to a three-quarter picture: which way it faces is read from the drawings' outlines, every 10 degrees
        # and then finely, and the model's own mirror plane settles the last degrees
        said = []
        try:
            sc = texproject.orientation_scores(main, drawn, yaws=[float(a) for a in range(0, 360, 10)])
            best = max(sc, key=sc.get)
            sc2 = texproject.orientation_scores(main, drawn, yaws=[(best + d) % 360.0 for d in range(-8, 9, 2)])
            yaw = max(sc2, key=sc2.get)
            try:
                yaw += texproject.symmetry_yaw(main, span=8.0, pre=yaw)
            except Exception as exc:  # noqa: BLE001
                log.warning("job %s: straightening check failed: %s", jid, exc)
            flat = sorted(sc.values(), reverse=True)
            said.append(f"built from the three-quarter view and turned {yaw % 360.0:.0f} degrees so the model faces "
                        f"forward (outline match with the drawings {sc2[max(sc2, key=sc2.get)]:.2f})")
            if len(drawn) < 2 or flat[0] - sc.get((best + 180.0) % 360.0, 0.0) < 0.03:
                said.append("the drawings do not tell its front from its back clearly: check that it faces forward")
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s: facing search failed: %s", jid, exc)
            return f"the model could not be turned to face forward ({str(exc)[:80]}): it stands as the picture shows it"
        M = texproject._yaw(yaw)
        for key, url in files.items():
            if key.startswith("glb"):
                try:
                    texproject.transform_model(S._url_to_path(url), M)
                except Exception as exc:  # noqa: BLE001
                    log.warning("job %s: could not turn %s: %s", jid, key, exc)
                    said.append(f"{key} could not be turned to face forward ({str(exc)[:80]})")
        return "; ".join(said)
    # a Pixal3D build from the front drawing is pixel-aligned to it: nothing to check. A side anchor (or TRELLIS.2,
    # which poses the mesh its own way) is checked against the outlines
    if len(drawn) > 1 and (view != "front" or p.get("model") != "pixal3d"):
        try:
            sc = texproject.orientation_scores(main, drawn)
            best = max(sc, key=sc.get)
            if best != want and sc[best] > sc.get(want, 0.0) + 0.05:
                yaw = best
                note = (f"the model matched the drawings better turned {best:.0f} degrees than the {want:.0f} expected "
                        f"from a {view} drawing (outline match {sc[best]:.2f} against {sc.get(want, 0.0):.2f}), so it "
                        "was turned that way; check that it faces forward")
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s: facing check failed: %s", jid, exc)
    # front or back (5.40.5): the mean above is diluted by the front and back drawings, whose outlines are nearly
    # the same shape for a stocky body (a bear's front and rump), so a model built facing backwards slipped through
    # (side outline 0.74 turned round against 0.63, mean only 0.03 apart). Only a side drawing tells the nose from
    # the tail: it alone decides between the turn and the turn plus half a turn
    sides = {k: v for k, v in drawn.items() if k in ("left", "right")}
    if sides and (view != "front" or p.get("model") != "pixal3d"):
        try:
            flip = (yaw + 180.0) % 360.0
            ss = flip_scores(main, sides, yaw, flip)
            if ss[flip] > ss[yaw] + FLIP_MARGIN:
                note = ((note + "; ") if note else "") + (
                    f"the side drawing{'s' if len(sides) > 1 else ''} matched the model clearly better turned round "
                    f"(outline match {ss[flip]:.2f} against {ss[yaw]:.2f}), so it was turned half a turn more: it "
                    "had been built facing backwards")
                yaw = flip
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s: front-back check failed: %s", jid, exc)
    fine = 0.0
    if view in ("left", "right"):              # a side drawing is rarely a pure profile: straighten the few degrees
        try:
            fine = texproject.symmetry_yaw(main, span=12.0, pre=yaw)
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s: straightening check failed: %s", jid, exc)
    M = texproject._yaw(yaw + fine)
    said = []
    if (yaw + fine) % 360.0:
        said.append(f"built from the {view} drawing and turned " + ("a quarter turn" if yaw in (90.0, 270.0) else
                                                                    f"{yaw:.0f} degrees")
                    + (f" plus {abs(fine):.0f} degrees to stand straight (the drawing is not a pure profile)"
                       if fine else "") + " so the model faces forward")
    # the direction the anchor drawing does not show is the shape model's guess: bring it to the other drawings
    try:
        tmp = Path(main).with_suffix(".turned.glb")
        texproject.transform_model(main, M, out=tmp)
        axis, factor = texproject.proportion_fix(tmp, drawn, view, shaped=p.get("shape_views") or ())
        tmp.unlink(missing_ok=True)
        if axis is not None:
            S_ = np.eye(3)
            S_[axis, axis] = factor
            M = S_ @ M
            said.append(f"{'width' if axis == 0 else 'length'} scaled by {factor:.2f} to match the "
                        f"{'front and back' if axis == 0 else 'side'} drawing"
                        f"{'s' if axis == 0 else ''} (one drawing cannot show it)")
    except Exception as exc:  # noqa: BLE001
        log.warning("job %s: proportion check failed: %s", jid, exc)
    if not np.allclose(M, np.eye(3)):
        for key, url in files.items():
            if not key.startswith("glb"):
                continue
            try:
                texproject.transform_model(S._url_to_path(url), M)
            except Exception as exc:  # noqa: BLE001
                log.warning("job %s: could not turn %s: %s", jid, key, exc)
                said.append(f"{key} could not be turned to face forward ({str(exc)[:80]})")
    return "; ".join(([note] if note else []) + said) or None


def paint_drawings(jid: str, p: dict, glb_path, after_ultratex: bool = False) -> tuple:
    """Project the drawings the model was built from onto its colour map (texproject.paint_from_views). After UltraTex,
    which paints from the front drawing only, only the side and back drawings are projected: they bring back what is
    drawn only from the side (the Gecko's striped back) and leave UltraTex's front alone. -> (note, outline warning)."""
    ins = p.get("inputs") or {}
    drawn = {"front": ins.get("image"), **{v: ins.get(f"view_{v}") for v in ("left", "back", "right")}}
    if after_ultratex:
        drawn.pop("front")
    drawn = {k: v for k, v in drawn.items() if v and Path(v).is_file()}
    if not drawn:
        return (None, None)
    try:
        import texproject
        res = texproject.paint_from_views(glb_path, drawn, override=after_ultratex, mirror_missing=after_ultratex)
    except Exception as exc:  # noqa: BLE001
        log.warning("job %s: painting from the drawings failed: %s", jid, exc)
        return (f"the colours could not be painted from the drawings ({type(exc).__name__}: {str(exc)[:160]}); the "
                "model keeps the texture model's colours", None)
    note = res.get("note")
    if after_ultratex and note:
        note = "side and back drawings painted over UltraTex's colours: " + note
    return note, (None if after_ultratex else outline_warning(res))


def _ultratex_paint(jid: str, p: dict, files: dict, sizes: dict, dest_dir: Path, base: str,
                    hi3d_src=None) -> tuple:
    """Repaint the game model with UltraTex (texture_model="ultratex"): colour only, from the front drawing plus the
    side and back drawings that match the model. The Hi3D-painted model is kept as glb_hi3d to compare and for the
    hybrid (its colours where no drawing given to UltraTex sees the surface). hi3d_src: the build's real Hi3D-painted
    model when the model being painted already wears UltraTex (a repaint), else the model itself is the Hi3D copy.
    On any failure the Hi3D paint stays (and the drawings paint it as before). Returns (done, note, warning)."""
    import shutil
    front = (p.get("inputs") or {}).get("image")
    if not front or not Path(front).is_file():
        return False, "UltraTex was asked for but there is no front picture to paint from; Hi3D's paint is kept", None
    glb_path = Path(S._url_to_path(files["glb"]))
    hi3d = dest_dir / f"{base}_hi3d.glb"
    try:
        import ultratex
        shutil.copyfile(hi3d_src if hi3d_src and Path(hi3d_src).is_file() else glb_path, hi3d)
        with httpx.Client(base_url=S.COMFY_URL, timeout=120) as c:
            S._comfy_free(c)                 # TRELLIS.2 / Hi3D out of VRAM before Klein 9B goes in
            ins = p.get("inputs") or {}
            others = {v: ins.get(f"view_{v}") for v in ("left", "back", "right") if ins.get(f"view_{v}")}
            res = ultratex.paint(c, jid, hi3d, front, glb_path, variant=p.get("ultratex_variant") or "int8",
                                 texture_size=p.get("texture_size"), seed=int(p.get("seed") or 0), views=others,
                                 description=p.get("description"), pass2=bool(p.get("ultratex_pass2")))
    except S.JobCancelled:
        hi3d.unlink(missing_ok=True)
        raise
    except Exception as exc:  # noqa: BLE001
        log.warning("job %s: UltraTex paint failed: %s", jid, exc)
        hi3d.unlink(missing_ok=True)
        return False, (f"UltraTex could not paint the model ({type(exc).__name__}: {str(exc)[:200]}); it keeps "
                       "Hi3D's texture"), None
    files["glb_hi3d"] = S._url(hi3d)
    sizes["glb_hi3d"] = hi3d.stat().st_size
    # 5.62.1: reduce the bake (BAKE_OVER x the final size, 4096 for a 2048 map) to its final size BEFORE the blends.
    # Blending at 4096 took ~10 GB in media-mcp; with Strata's locked memory and ComfyUI's cache leaving 13 GB free
    # the box swapped and these CPU steps took 30-40 minutes instead of under one (the A1 bear and fox, 2026-12-21).
    # The blend masks are feathered, so blending at the final size looks the same.
    S._update(jid, progress="UltraTex: reducing the baked colour map to its final size")
    try:
        import texproject
        texproject.resize_colour_map(glb_path, int(res.get("final_size") or p.get("texture_size") or 1024))
    except Exception as exc:  # noqa: BLE001
        log.warning("job %s: could not reduce the colour map: %s", jid, exc)
    S._update(jid, progress="UltraTex: blending with the Hi3D paint where no drawing sees the surface")
    hy_note = hybrid_with(jid, glb_path, hi3d, res.get("references"))
    S._update(jid, progress="UltraTex: repainting detail no drawing shows, matching the drawings' colours")
    try:                                         # decoration UltraTex invented on a surface the drawings show plain
        import texproject
        ins_ = p.get("inputs") or {}
        drawn_ = {"front": ins_.get("image"), **{v: ins_.get(f"view_{v}") for v in ("left", "back", "right")}}
        inv = texproject.drop_invented_detail(glb_path, hi3d, {k: v for k, v in drawn_.items() if v})
        if inv.get("patches"):
            hy_note = ((hy_note + "; ") if hy_note else "") + (
                f"{inv['patches']} patch{'es' if inv['patches'] != 1 else ''} of detail that no drawing shows "
                f"(seen from the {', '.join(inv['views'])}) repainted plain")
    except Exception as exc:  # noqa: BLE001
        log.warning("job %s: invented-detail check failed: %s", jid, exc)
    try:                                         # UltraTex drifts in colour (cocoa fur came out orange): pull it back
        import texproject
        ins_ = p.get("inputs") or {}
        drawn_ = {"front": ins_.get("image"), **{v: ins_.get(f"view_{v}") for v in ("left", "back", "right")}}
        cm = texproject.match_drawing_colours(glb_path, {k: v for k, v in drawn_.items() if v})
        if cm.get("shifted"):
            hy_note = ((hy_note + "; ") if hy_note else "") + (
                f"colours pulled back to the drawings' ({cm['groups']} colour group"
                f"{'s' if cm['groups'] != 1 else ''}, from the {', '.join(cm['views'])} drawing"
                f"{'s' if len(cm['views']) != 1 else ''})")
    except Exception as exc:  # noqa: BLE001
        log.warning("job %s: colour match failed: %s", jid, exc)
    try:                                         # a patch of another part's colour on a plain surface (Rhino, 5.66.3)
        import texproject
        st_ = texproject.drop_stray_colour(glb_path, {k: v for k, v in drawn_.items() if v})
        if st_.get("patches"):
            hy_note = ((hy_note + "; ") if hy_note else "") + (
                f"{st_['patches']} small patch{'es' if st_['patches'] != 1 else ''} of a colour no drawing shows there "
                f"(seen from the {', '.join(st_['views'])}) painted over")
    except Exception as exc:  # noqa: BLE001
        log.warning("job %s: stray-colour check failed: %s", jid, exc)
    try:                                         # 5.68.2: two surfaces on the same piece of the colour map
        import texproject
        sh = texproject.mend_shared_texels(glb_path, {k: v for k, v in drawn_.items() if v})
        if sh.get("share"):
            hy_note = ((hy_note + "; ") if hy_note else "") + (
                f"{sh['share']:.1%} of the surface shares its place in the colour map with another part: repainted from the "
                f"{', '.join(sh['views'])} drawing{'s' if len(sh['views']) != 1 else ''}, look there for a patch of the wrong colour")
    except Exception as exc:  # noqa: BLE001
        log.warning("job %s: shared-texel repair failed: %s", jid, exc)
    S._update(jid, progress="UltraTex: mending the texture seams")
    try:                                         # pale or dark one-texel rims the bake leaves along the UV seams
        import texproject
        texproject.mend_seams(glb_path)
    except Exception as exc:  # noqa: BLE001
        log.warning("job %s: seam mend failed: %s", jid, exc)
    sizes["glb"] = glb_path.stat().st_size
    fit = res.get("fit") or {}
    refs = res.get("references") or ["front"]
    note = (f"painted with {res.get('model', 'UltraTex')} from the {', '.join(refs)} drawing"
            f"{'s' if len(refs) > 1 else ''} (colour only, matte); the Hi3D-painted version is glb_hi3d to compare "
            f"(front outline match {fit.get('iou', 0):.2f})")
    for extra_note in res.get("notes") or []:
        note += "; " + extra_note
    warn = fit.get("note") if fit.get("iou") is not None and fit["iou"] < ultratex.MIN_FIT_IOU else None
    if fit.get("note") and not warn:
        note += "; " + fit["note"]
    if hy_note:
        note += "; " + hy_note
    return True, note, warn


def hybrid_with(jid: str, glb_path, hi3d, seen_from: Optional[list] = None) -> Optional[str]:
    """UltraTex sees only the front drawing and invents decoration on the sides it doesn't see (armour panels, logos,
    numbers): keep UltraTex where a drawing it was given sees the surface (seen_from) and take Hi3D's colours (the
    shape model's own bake: blotchier, but it invents no decoration) elsewhere (texproject.hybrid_paint), then set the
    material to non-metal. -> a note, or None when it couldn't run."""
    try:
        import texproject
        r = texproject.hybrid_paint(glb_path, hi3d, seen_from=seen_from)
        try:
            texproject.make_matte(glb_path)
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s: matte material failed: %s", jid, exc)
        return r.get("note") or (f"UltraTex kept where the front drawing sees the surface "
                                 f"({r.get('kept_ultratex', 0) * 100:.0f}%), Hi3D's colours elsewhere")
    except Exception as exc:  # noqa: BLE001
        log.warning("job %s: hybrid paint failed: %s", jid, exc)
        return None


def _expected_legs(job: dict) -> tuple:
    """(real legs expected, where that comes from): expected_legs as given, then the description, then what the
    drawings showed (a mid-stride side drawing shows each leg apart), here or on the parent job. (None, None).
    Wing tips, a tail tip or a cape hem on the ground are other_ground_contacts, never legs (MG-05)."""
    p = job.get("params") or {}
    par = S._get(job["parent"]) if job.get("parent") else None
    pp = (par.get("params") or {}) if par else {}
    if p.get("expected_legs") is not None and not p.get("expected_legs_from_drawings"):
        return int(p["expected_legs"]), "expected_legs"
    try:
        import legs
        n = legs.expected_counts(p.get("description") or pp.get("description")).get("legs")
    except Exception:  # noqa: BLE001
        n = None
    if n is not None:
        return int(n), "the description"
    if p.get("expected_legs") is not None:
        return int(p["expected_legs"]), "the drawings"
    if pp.get("drawn_legs") is not None:
        return int(pp["drawn_legs"]), "the drawings"
    return None, None


_SEATED = re.compile(r"\b(seated|sitting|sits|sit|crouch(?:ed|ing|es)?|squat(?:s|ting)?|lying|lies|kneel(?:s|ing)?|"
                     r"knelt|tucked|curled up|resting|loaf)\b", re.I)


def build_checks(job: dict, glb: Path) -> dict:
    """The geometric checks of a built game model: legs counted from below (each leg traced from the ground up to the
    belly; feet pieces in thin slabs above the ground; stubs that stop in mid-air; tails, hems and wing tips counted
    apart) against the expected legs, both more AND fewer (MG-02), and the surface (crumpled shards, thin sheets:
    MG-08). -> {"problems", "note", "lc", "sq", "want", "src", "score"}."""
    p = job.get("params") or {}
    want, src = _expected_legs(job)
    other = p.get("other_ground_contacts")
    probs, notes, lc, sq = [], [], None, None
    try:
        import legs
        lc = legs.count_legs(glb, want, other)
    except Exception as exc:  # noqa: BLE001
        log.warning("leg count failed: %s", exc)
    try:
        import geomcheck
        sq = geomcheck.surface_quality(glb)
    except Exception as exc:  # noqa: BLE001
        log.warning("surface check failed: %s", exc)
    seated = bool(_SEATED.search(str(p.get("description") or "")))
    if lc and want == 0 and not picked_character(p.get("description")):
        # 5.75.0: a chest's four feet and a gate's two posts were reported as "4 legs where 0 are expected". An object may
        # stand on whatever it likes
        lc = dict(lc, problems=[x for x in lc.get("problems") or [] if "other parts touch the ground" in x], note="",
                  legs=0, reaching=0, stubs=0, extra=0)
    if lc:
        notes.append(lc.get("note") or "")
        if want is not None:
            lp = list(lc.get("problems") or [])
            if seated:        # legs tucked under a seated / crouched body: fewer legs and stubs are how it is drawn
                keep = [x for x in lp if not (re.match(r"(\d+) legs where", x) and
                                              int(re.match(r"(\d+)", x)[1]) < want) and "stop" not in x]
                if len(keep) < len(lp):
                    notes.append("fewer legs reach the ground than expected, accepted: the description says it sits or "
                                 "crouches, so legs are tucked under the body (more legs than expected still count)")
                lp = keep
                lc = dict(lc, problems=lp)
            probs += [f"{x} ({want} expected from {src})" for x in lp]
    if sq:
        notes.append(sq.get("note") or "")
        probs += list(sq.get("problems") or [])
        thin = float(sq.get("thin_sheet_share") or 0)
        if (p.get("refiner") in ("direct3d", "direct3d_native") and str(p.get("detail")) == "1536"
                and thin > D3D_1536_THIN_WARN and not sq.get("problems")):
            # 5.62.1: the A/B lantern at 1536 came out 52 % thin sheets with holes in the candle and a chipped base;
            # at 1024 it was 0 %. A warning, not a rebuild: feathers and capes are thin on purpose
            probs.append(f"the 1536 Direct3D-V3 refine built {thin:.0%} of the surface as thin sheets (on a solid "
                         "object that means holes and chipped edges); rebuild with detail 1024")
    legs_off = 0
    if lc and want is not None and not (seated and not lc.get("problems")):
        st = lc.get("stubs") or 0
        # leg-like parts beyond the expected count are legs off too (5.38.0: an eight-hoofed boar scored 0 here
        # because the counter caps the legs at the expected number and lists the rest apart)
        legs_off = (abs(int(lc.get("reaching") or 0) - want) + (len(st) if isinstance(st, list) else int(st))
                    + int(lc.get("extra") or 0))
    # what is worth a second build (5.38.0). The leg counter's warnings were wrong 4 times in 6 on the batch of 27
    # (wing claws, wing tips, fur shards and tails read as legs or stubs) and each cost a 17-minute rebuild, so only
    # the cases a rebuild does fix start one: clearly too many legs, far too few, or a crumpled surface. A stub or
    # one leg short is reported as a warning.
    retry = []
    if lc and want is not None and lc.get("problems"):
        n_legs, reach = int(lc.get("legs") or 0), int(lc.get("reaching") or 0)
        if n_legs > want or int(lc.get("extra") or 0) > 0:
            retry.append("too many legs")
        elif reach <= want - 2 and not seated:
            retry.append("too few legs")
    if sq and sq.get("problems"):
        retry.append("crumpled surface")
    # a part that is a piece of its own, clear of the body (5.38.2): a tail on the ground beside the character
    parts = []
    try:
        import texproject
        parts = texproject.separate_parts(glb)
    except Exception as exc:  # noqa: BLE001
        log.warning("separate-part check failed: %s", exc)
    for sp in parts:
        probs.append(f"a part ({sp['share'] * 100:.0f}% of the model) is a separate piece that does not touch the body "
                     f"(a gap of {sp['gap'] * 100:.0f}% of the model's size): a tail or prop beside the character")
    if any(sp["share"] >= SEPARATE_RETRY for sp in parts):
        retry.append("separate part")
    return {"problems": probs, "note": "; ".join(n for n in notes if n), "lc": lc, "sq": sq, "want": want,
            "src": src, "retry": retry, "separate": parts,
            "score": (len(probs), legs_off, float((sq or {}).get("roughness") or 0))}


D3D_1536_THIN_WARN = 0.30   # thin-sheet share above which a 1536 Direct3D-V3 refine is flagged (5.62.1)
SEPARATE_RETRY = 0.05   # a separate piece this large (share of the surface) is worth a rebuild from the other drawing
REVIEW_RETRY = os.environ.get("MESH_REVIEW_RETRY", "1").strip().lower() not in ("0", "off", "false", "no")
_STRUCT_RX = re.compile(r"(?i)\b(split|missing|extra|doubled|double|second|two|detached|separate|floating|fused|"
                        r"merged|ghost|where the (?:drawings?|expected|description|picture) (?:has|have|shows?))\b")


def _structural(res: Optional[dict]) -> list:
    """The close review's structural findings that a rebuild can fix (a part split, missing, doubled or extra), only
    from a "bad" verdict: "unsure" was a false alarm too often (5.45.4 run) for a 15-minute rebuild."""
    if not res or res.get("verdict") != "bad":
        return []
    out = [str(x.get("what") or "") for x in (res.get("problems") or []) if _STRUCT_RX.search(str(x.get("what") or ""))]
    out += [str(d.get("what") or "") for d in (res.get("defects") or [])
            if d.get("severity") == "critical" and d.get("kind") in ("extra", "count") and d.get("what") not in out]
    return [o for o in out if o][:4]


def _review_for_retry(jid: str, p: dict, chk: dict, glb, reviewed: dict, dest_dir: Path, base: str) -> dict:
    """5.45.8, merged mode: when the shape checks found nothing to rebuild, the close review runs on the unpainted
    build now (not after the paint), and a "bad" verdict for a split, missing, doubled or extra part asks for the one
    rebuild (from the other drawing when the build was shaped from one, else another seed); the better build is kept
    as before. 5.45.4 run: merged builds with a split or missing part went out without a second try."""
    import shutil
    if not REVIEW_RETRY or not p.get("qa", True) or S.mesh_tools is None:
        return chk
    if not str(S.vision_status() if hasattr(S, "vision_status") else "").startswith("ok"):
        return chk
    ins = p.get("inputs") or {}
    ref = p.get("views_png") if p.get("views_png") and Path(p["views_png"]).is_file() else ins.get("image")
    if not ref or not ins.get("image"):
        return chk
    w = dest_dir / f".review_{jid}_early"
    ff, ss = {}, {}
    try:
        r = review_model(jid, p, glb, ref, w, dest_dir, f"{base}_first", ff, ss)
    except Exception as exc:  # noqa: BLE001
        log.warning("job %s: early review failed: %s", jid, exc)
        return chk
    finally:
        shutil.rmtree(w, ignore_errors=True)
    reviewed[str(glb)] = r
    if ff.get("review_png"):
        reviewed["_sheet_" + str(glb)] = ff["review_png"]
    found = _structural((r or (None, None, None))[2])
    if not found:
        return chk
    return dict(chk, retry=["review: " + "; ".join(found)[:200]],
                problems=list(chk.get("problems") or []) + [f"the vision review found: {x}" for x in found])


def _build_score(chk: dict, review) -> int:
    """One number for choosing between two builds, lower is better: legs off (extra leg-like parts included), a
    crumpled surface (3), and what the close review found (bad 3, unsure 1, plus each problem and each structured
    defect). Roughness to two decimals no longer breaks ties: on a tie the first build stays."""
    n = int((chk.get("score") or (0, 0, 0))[1])
    if (chk.get("sq") or {}).get("problems"):
        n += 3
    n += 3 * sum(1 for sp in (chk.get("separate") or []) if sp.get("share", 0) >= SEPARATE_RETRY)
    res = (review or (None, None, None))[2] or {}
    n += {"bad": 3, "unsure": 1}.get(res.get("verdict"), 0)
    n += len(res.get("problems") or []) + len(res.get("defects") or [])
    return n


def _retry_build(jid: str, job: dict, p: dict, chk: dict, files: dict, sizes: dict, reviewed: dict,
                 dest_dir: Path, base: str) -> Optional[dict]:
    """One more build when a check fails (MG-02, MG-08), and every check run again on both builds (MG-03: the King's
    leg retry fixed his feet and grew a second tail, and only the feet were checked):
      * legs wrong (more, fewer, a stub): the side drawing redrawn in a neutral pose; when it was redrawn already,
        redrawn once more if it is the user's real drawing, else left out; one picture: another seed;
      * a crumpled surface: the other refiner (Direct3D-V3 <-> Hi3D) when installed, else another seed.
    Both builds get the leg and surface checks and, when the vision model is ready, the 16-view review; the build with
    fewer problems is kept and the other stays as glb_first_try / glb_retry; the note gives both results.
    Returns {"files", "sizes", "note", "warning"} or {"note", "warning"} or None."""
    import shutil
    ins = p.get("inputs") or {}
    if not ins.get("image"):
        return None
    lc = chk.get("lc") or {}
    want = chk.get("want")
    legs_bad = any(r.endswith("legs") for r in (chk.get("retry") or [])) or (
        "retry" not in chk and bool(lc) and want is not None and bool(lc.get("problems")))
    reason = "legs" if legs_bad else "surface"
    anchor_build = p.get("shape_from") == "anchor"
    side_v = next((v for v in ("left", "right") if ins.get(f"view_{v}")), None)
    if "separate part" in (chk.get("retry") or []) and not legs_bad and anchor_build and side_v:
        reason = "separate"
    elif any(str(r).startswith("review:") for r in (chk.get("retry") or [])) and not legs_bad:
        reason = "separate" if (anchor_build and side_v) else "review"     # from the other drawing, else a new seed
    par = S._get(job["parent"]) if job.get("parent") else None
    pp = (par.get("params") or {}) if par else {}
    pose_fixed = bool(p.get("pose_fixed") or pp.get("pose_fixed"))
    real_side = side_v in (pp.get("keep_views") or []) or side_v in (p.get("keep_views") or [])
    refs = {}
    for k, path in (("front", ins["image"]), *((v, ins.get(f"view_{v}")) for v in ("left", "back", "right"))):
        if path and Path(path).is_file():
            dst = S.UPLOAD_DIR / ("mv_retry_" + Path(path).name)
            if not dst.exists():
                shutil.copyfile(path, dst)
            refs[k] = f"upload:{dst.name}"
    used = p.get("refiner") or "hi3d"
    kw = dict(library=job["library"], refiner=p.get("refiner_arg") or "auto", detail=p.get("detail") or "1024",
              game_faces=p.get("game_faces") or 20000, texture=bool(p.get("texture", True)),
              texture_size=p.get("texture_size") or 1024, keep_detail=bool(p.get("keep_detail", True)),
              seed=int(p.get("seed") or 0) + 1, name=f"{job['name']}_retry", paint_views=p.get("paint_views", True),
              drop_strays=p.get("drop_strays", True), description=p.get("description"), qa=False,
              mv_fov=p.get("mv_fov") or MV_FOV, leg_retry=False, fix_pose=False, part_check=False,
              expected_legs=want, other_ground_contacts=p.get("other_ground_contacts"),
              expected_parts=p.get("expected_parts"), **_tm_kw(p))
    if p.get("anchor_image_arg"):                 # a three-quarter anchor picture given by the caller: not redrawn
        kw["anchor_image"] = p["anchor_image_arg"]
    if kw.get("texture_model") == "ultratex":     # the builds are compared unpainted; the kept one is painted after
        kw.update(texture_model="hi3d", paint_views=False)
    multi = len(refs) > 1
    if multi:
        kw["views"] = refs
    else:
        kw["image"] = refs["front"]
    if reason == "separate" and (want or 0) >= 4 and p.get("shape_view") == side_v:
        # 5.67.1: the side drawing stays the main one. BS-MATRIARCH's second build was led by her front drawing, which
        # hides the tail, on the same seed: an orange paddle where the side drawing has a small white ball
        kw.update(shape_from="anchor", anchor_view="side", shape_views=list(p.get("shape_views_arg") or ["agree"]))
        how = f"on another seed, shaped by the {side_v} drawing as before"
    elif reason == "separate":
        # the anchor drawing does not show where the part joins the body: the other drawing does (the King's front
        # shows his tail beside him; his side shows it leaving his back)
        other_view = "front" if p.get("shape_view") == side_v else "side"
        kw.update(anchor_view=other_view, shape_from="anchor", seed=int(p.get("seed") or 0))
        how = f"from the {side_v if other_view == 'side' else 'front'} drawing, which shows where that part joins the body"
    elif reason == "legs" and anchor_build and not (side_v and p.get("shape_view") == side_v and not pose_fixed):
        how = "on another seed"                   # one drawing shapes it: nothing to leave out, another seed
    elif reason == "legs" and multi and side_v and (p.get("model") == "pixal3d_mv" or anchor_build):
        if not pose_fixed:
            kw.update(fix_views={side_v: POSE_FIX})
            how = f"with the {side_v} drawing redrawn in a neutral pose"
        elif real_side:                  # the side is the one real drawing: never left out, redrawn once more instead
            kw.update(fix_views={side_v: POSE_FIX + f". Exactly {want} legs, the near and far leg of each pair "
                                                    "overlapping"}, check_views=False)
            how = f"with your {side_v} drawing redrawn once more in a neutral pose (it is the real drawing, so it is kept)"
        elif (want or 0) >= 4:
            # never a four-legged body without its side drawing (5.38.0): front + back have no length in them, and
            # the batch of 27 got a boar with two heads and eight hooves this way
            how = "on another seed"
        else:
            kw.update(views={k: r for k, r in refs.items() if k != side_v}, check_views=False)
            how = f"without the {side_v} drawing (it was already redrawn in a neutral pose)"
    elif reason == "surface" and used == "none":
        how = "on another seed"
    elif reason == "surface":
        other = "hi3d" if used in ("direct3d", "direct3d_native") else "direct3d"
        try:
            ok_other = status(p.get("model") or "trellis2", bool(p.get("texture", True)), other,
                              p.get("detail") or "1024")["ready"]
        except Exception:  # noqa: BLE001
            ok_other = False
        if ok_other:
            kw["refiner"] = other
            how = f"with the other refiner ({'Direct3D-V3' if other == 'direct3d' else 'Hi3D'})"
        else:
            how = "on another seed"
    else:
        how = "on another seed"
    first_probs = chk["problems"]
    S._update(jid, progress=f"the checks found {first_probs[0][:80]}: building it once more, {how}")
    log.info("job %s: retry %s because %s", jid, how, first_probs)
    try:
        cj = S.create_child(jid, S.capture_job("generate_3d_model", **kw))
        kids = list((S._get(jid) or {}).get("children") or [])
        S._update(jid, children=kids + [cj])
        with httpx.Client(base_url=S.COMFY_URL, timeout=120) as c:
            cjob = S.run_child(c, cj, "the second build")
    except S.JobCancelled:
        raise
    except Exception as exc:  # noqa: BLE001
        log.warning("job %s: retry failed: %s", jid, exc)
        return {"note": f"{chk['note']}; a second build {how} failed ({str(exc)[:160]})",
                "warning": "; ".join(first_probs)}
    cf = dict(cjob.get("files") or {})
    if not cf.get("glb"):
        return {"note": f"{chk['note']}; a second build {how} gave no model", "warning": "; ".join(first_probs)}
    g1, g2 = S._url_to_path(files["glb"]), S._url_to_path(cf["glb"])
    chk2 = build_checks(cjob, g2) if cjob.get("params") else build_checks(job, g2)
    # every check on both builds, the close review too when the vision model is ready (MG-03)
    vision = str(S.vision_status() if hasattr(S, "vision_status") else "").startswith("ok")
    ref = p.get("views_png") if p.get("views_png") and Path(p["views_png"]).is_file() else ins.get("image")
    if vision and S.mesh_tools is not None and ref:
        for g, tag in ((g1, "first"), (g2, "second")):
            if str(g) in reviewed:                # reviewed already (5.45.8: the review that asked for this build)
                continue
            w = dest_dir / f".review_{jid}_{tag}"
            ff, ss = {}, {}
            try:
                r = review_model(jid, p, g, ref, w, dest_dir, f"{base}_{tag}", ff, ss)
                reviewed[str(g)] = r
                if ff.get("review_png"):
                    reviewed["_sheet_" + str(g)] = ff["review_png"]
            except Exception as exc:  # noqa: BLE001
                log.warning("job %s: review of the %s build failed: %s", jid, tag, exc)
            finally:
                shutil.rmtree(w, ignore_errors=True)
    n1, n2 = _build_score(chk, reviewed.get(str(g1))), _build_score(chk2, reviewed.get(str(g2)))

    def says(c, r):
        bits = [c["note"]] if c.get("note") else []
        res = (reviewed.get(str(r)) or (None, None, None))[2]
        if res and res.get("verdict"):
            bits.append(f"vision review {res['verdict']}")
        return "; ".join(bits) or "no problems found"
    if n2 < n1:
        out = dict(cf)
        out["glb_first_try"] = files.get("glb")
        new_sizes = {k: Path(S._url_to_path(v)).stat().st_size for k, v in out.items() if v and S._url_to_path(v)}
        note = (f"the first build had problems ({'; '.join(first_probs)}), so it was built once more {how}. "
                f"First build: {says(chk, g1)}. Second build: {says(chk2, g2)}. The second has fewer problems "
                f"({n2} against {n1}) and is the one kept (the first is glb_first_try)")
        return {"files": out, "sizes": new_sizes, "note": note, "chk": chk2,
                "warning": ("; ".join(chk2["problems"]) + " (after the second build)") if chk2["problems"] else None}
    files["glb_retry"] = cf.get("glb")
    note = (f"the first build had problems ({'; '.join(first_probs)}), so it was built once more {how}. First build: "
            f"{says(chk, g1)}. Second build: {says(chk2, g2)}. "
            + ("The two came out equal" if n2 == n1 else f"The second was worse ({n2} against {n1})")
            + ", so the first is kept (the second is glb_retry)")
    return {"note": note, "warning": "; ".join(first_probs)}


# ---------------------------------------------------------------- vision check of the finished model

QA_PARTS = ("heads", "tails", "legs", "arms", "wings")
QA_SYSTEM = ("You check 3D game models against the concept drawings they were made from. You look carefully and count "
             "body parts one by one. Answer only with JSON.")
QA_ASK = ("Image 1 shows the drawings of one {what} (front, side and back, or one picture). Image 2 shows ten renders of "
          "the 3D model made from them: 8 turns around it, then from the top and from below. Count each part in the "
          "drawings and in the 3D model: heads, tails, legs, arms, wings (0 when there are none; a quadruped's four "
          "legs are legs, not arms). Then list what is wrong with the 3D model compared with the drawings: a part "
          "doubled or missing, extra legs, a lump, a hole or torn area, crumpled surfaces, floating pieces, wrong "
          "colours. Compare each side of the model with the drawing of that side: the back of the model with the "
          "BACK drawing, not with the front (a back that looks different from the front is right when the back "
          "drawing shows it so, e.g. a wooden back behind a mirror). The flat end of a handle, a base or the "
          "underside of a part seen from below is not a hole; report a hole only where you can see through the "
          "model or into an opening the drawings don't have. Answer: {{\"drawing\": {{\"heads\": 0, \"tails\": 0, \"legs\": 0, \"arms\": 0, \"wings\": 0}}, "
          "\"model\": {{\"heads\": 0, \"tails\": 0, \"legs\": 0, \"arms\": 0, \"wings\": 0}}, "
          "\"problems\": [\"short description\"], \"verdict\": \"good\" or \"check\" or \"bad\"}}")


def _img_part(path: Path, max_side: int = 1280) -> dict:
    import base64
    import io
    from PIL import Image
    im = Image.open(path).convert("RGB")
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}}


_HOLE_WORDS = re.compile(r"(?i)\b(hole|holes|opening|gap|torn|tear|missing surface|see[- ]through|hollow)\b")


def open_edges(glb) -> Optional[float]:
    """How open the model is: the length of its boundary edges (edges used by one triangle only) as a share of its
    bounding box diagonal. About 0 for a closed model; None when it can't be read."""
    try:
        import numpy as np
        import trimesh
        sc = trimesh.load(str(glb), force="scene")
        total, diag = 0.0, 0.0
        for g in sc.dump() if hasattr(sc, "dump") else [sc]:
            m = trimesh.Trimesh(vertices=g.vertices, faces=g.faces, process=True)       # welded: UV seams aren't edges
            if not len(m.faces):
                continue
            e = m.edges_sorted
            uniq, counts = np.unique(e, axis=0, return_counts=True)
            b = uniq[counts == 1]
            total += float(np.linalg.norm(m.vertices[b[:, 0]] - m.vertices[b[:, 1]], axis=1).sum()) if len(b) else 0.0
            diag = max(diag, float(np.linalg.norm(m.bounds[1] - m.bounds[0])))
        return total / diag if diag else None
    except Exception as exc:  # noqa: BLE001
        log.info("open-edge check skipped: %s", exc)
        return None


OPEN_EDGE_HOLE = 0.5         # boundary length under half the model's diagonal: no hole worth the name


def qa_check(ref: Path, angles: Path, description: Optional[str] = None, glb=None) -> tuple:
    """Ask the vision model to count heads, tails, legs, arms and wings in the drawings and in the 10 renders, and to
    list visible problems. Returns (note, warning or None). Advisory: a small vision model can miscount, so it never
    changes the model; only the vision model being ready ("ok" in media_status) makes it run."""
    state = S.vision_status() if hasattr(S, "vision_status") else ""
    if not str(state).startswith("ok"):
        return None, None
    import producer as _producer
    what = (description or "").strip()[:200] or "character or object"
    try:
        data = _producer._llm_json(QA_SYSTEM, [_img_part(ref), _img_part(angles),
                                               {"type": "text", "text": QA_ASK.format(what=what)}], 900, 0.0)
    except Exception as exc:  # noqa: BLE001
        log.info("3D check: the vision model gave no answer (%s)", exc)
        return "the vision check of the 10 renders got no answer from the vision model", None
    d, m = data.get("drawing") or {}, data.get("model") or {}
    diffs = []
    for part in QA_PARTS:
        try:
            a, b = int(d.get(part, 0) or 0), int(m.get(part, 0) or 0)
        except (TypeError, ValueError):
            continue
        if a != b:
            diffs.append(f"{b} {part} where the drawings have {a}")
    probs = [str(x)[:140] for x in (data.get("problems") or []) if str(x).strip()][:4]
    verdict = str(data.get("verdict") or "").lower()
    # a "hole" the geometry doesn't have (round 5: the warhammer's handle end seen from below) is left out
    dropped = []
    if glb is not None and any(_HOLE_WORDS.search(x) for x in probs):
        oe = open_edges(glb)
        if oe is not None and oe < OPEN_EDGE_HOLE:
            dropped = [x for x in probs if _HOLE_WORDS.search(x)]
            probs = [x for x in probs if not _HOLE_WORDS.search(x)]
            if not probs and not diffs and verdict == "check":
                verdict = "good"
    if dropped:
        log.info("3D check: left out %d hole report(s): the model is closed (open edges %.2f of its size): %s",
                 len(dropped), oe, dropped)
    note = ("vision check of the 10 renders: " + (verdict or "no verdict")
            + (f"; counts differ: {', '.join(diffs)}" if diffs else "; part counts match the drawings")
            + (f"; problems seen: {'; '.join(probs)}" if probs else "")
            + ("; a reported hole was left out: the model is closed there (likely the end of a part seen from "
               "below)" if dropped else ""))
    warn = None
    if diffs or verdict == "bad":
        warn = ("the vision check thinks the model differs from the drawings ("
                + (", ".join(diffs) if diffs else "; ".join(probs[:2])) + "); look at angles_png. A small vision "
                "model can miscount, so judge from the picture")
    return note, warn


def review_model(jid: str, p: dict, glb: Path, ref, work: Path, dest_dir: Path, base: str, files: dict,
                 sizes: dict) -> tuple:
    """The close review (batch 1: the 10-angle check said "good" on 6 broken models): 16 renders at 768 px framed
    tight (8 turns, 4 low under-belly, top, bottom, 2 at ground level) -> review_png; then, when the vision model is
    ready, per-part counting questions on groups of 4 tiles and on the drawing (qa3d), compared with expected_parts /
    the description. Falls back to the 10-angle qa_check if the renders fail. -> (note, warning, result or None)."""
    import shutil
    try:
        S._update(jid, progress="drawing the 16 review views")
        rv = S.mesh_tools.review_renders(glb, work / "review", work / "review_tiles")
        rsheet = dest_dir / f"{base}_review.png"
        shutil.copyfile(rv["sheet"], rsheet)
        files["review_png"] = S._url(rsheet)
        sizes["review_png"] = rsheet.stat().st_size
    except Exception as exc:  # noqa: BLE001
        log.warning("job %s: review renders failed (%s); using the 10-angle check", jid, exc)
        ang = S._url_to_path(files["angles_png"]) if files.get("angles_png") else None
        if ref and ang:
            n, w = qa_check(Path(ref), ang, p.get("description"), glb=glb)
            return n, w, None
        return None, None, None
    if not ref or not str(S.vision_status() if hasattr(S, "vision_status") else "").startswith("ok"):
        return None, None, None
    import qa3d
    S._update(jid, progress="checking the model from 16 views against the drawings (vision model)")
    ins = p.get("inputs") or {}
    drawn = {"front": ins.get("image"), **{v: ins.get(f"view_{v}") for v in ("left", "back", "right")}}
    drawn = {k: v for k, v in drawn.items() if v and Path(v).is_file()}      # the 1024 px framed drawings
    res = qa3d.review(rv["tiles"], Path(ref), expected_parts=p.get("expected_parts"),
                      description=p.get("description"), expected_legs=p.get("expected_legs"),
                      other_ground_contacts=p.get("other_ground_contacts") or 0,
                      votes=2 if p.get("qa_votes") else 1, glb=glb, open_edges=open_edges,
                      **({"drawings": drawn} if drawn else {}))
    res.pop("raw", None)                         # the vision model's raw answers: logged, not kept in the job record
    return res.get("note"), res.get("warning"), res


# ---------------------------------------------------------------- out of GPU memory: free and try once more

def _is_oom(exc) -> bool:
    t = str(exc)
    return "OutOfMemory" in t or "out of memory" in t.lower() or "CUDA error: out of memory" in t


def _decode_oom(exc) -> bool:
    """5.75.0: the shape itself is too large for the card at 1024 voxels. The size of the decode follows from the picture and
    the seed, and the card is cleared right before it, so the same build fails again with the same numbers (seven builds on
    the server, 2026-12-28 to 2027-01-01, each lost 2 to 8 minutes that way)."""
    import freevram
    return _is_oom(exc) and "VaeDecodeShapeTrellis" in str(exc) and freevram.enabled()


def _refiner_note(jid: str, text: str) -> None:
    job = S._get(jid) or {}
    had = list(job.get("refiner_notes") or (job.get("params") or {}).get("refiner_notes") or [])
    S._update(jid, refiner_notes=had + [text])


def _shape_at_512(client, jid: str) -> None:
    """Free the card and set the job to a shape of 512 voxels for its next run."""
    job = S._get(jid) or {}
    if job.get("status") == "cancelled":
        raise S.JobCancelled()
    S._update(jid, progress="the shape is too large for the GPU's memory: making it at 512 voxels", pending=None,
              params={**(job.get("params") or {}), "shape_512": True})
    _refiner_note(jid, "the shape needed more memory than the GPU has at 1024 voxels, so it was made at 512 voxels (less fine "
                       "detail)")
    S._comfy_free(client)
    S._wait_vram(client, timeout=180, slack_gb=1.0)


CLAY_PROMPT = ("Turn this picture into a sculpted clay model render of exactly the same character or object: the same "
               "pose, proportions, outline, size and position in the frame, every part, fold, seam, strap, scale and "
               "surface detail kept as sculpted relief. All colours, patterns, painted markings, printed text and logos "
               "removed: one matte, uniform medium grey clay material. Soft even studio light from the front with gentle "
               "shading that shows the form and the surface relief. Plain pure white background, no floor, no shadow, no "
               "base, no stand.")
CLAY_MIN_IOU = 0.85      # the clay picture's outline against the colour picture's: under this it moved, not used
REFINERS = ("hi3d", "direct3d", "direct3d_native")


def clay_use(p: dict) -> Optional[str]:
    """What a clay render feeds: "shape" (the shape model and the refiner), "refiner" (the refiner only) or None."""
    mode = p.get("clay") or "auto"
    if mode == "off" or p.get("model") == "pixal3d_mv":
        return None
    if mode == "shape":
        return "shape"
    return "refiner" if p.get("refiner") in REFINERS else None


def _ensure_clay(client, jid: str) -> None:
    """5.47.0: before the build, FLUX Klein redraws the shape picture as a grey clay render (same pose and framing,
    no paint), which the shape refiners read as surface. Skipped when the clay render's outline moved."""
    job = S._get(jid) or {}
    p = dict(job.get("params") or {})
    use = clay_use(p)
    ins = dict(p.get("inputs") or {})
    if not use or ins.get("clay_image") or p.get("clay_done"):
        return
    src = ins.get("shape_image") or ins.get("image")
    if not src or not Path(src).is_file():
        return
    prod = dict(job.get("prod") or {})
    note = None
    try:
        import reuse
        if not prod.get("clay"):
            ref = reuse._as_upload(Path(src), f"{jid}_clay_src{Path(src).suffix.lower()}")
            prod["clay"] = S.create_child(jid, S.capture_job(
                "edit_image", prompt=CLAY_PROMPT, images=[ref], library=job.get("library") or "personal",
                enhance_prompt=False, seed=int(p.get("seed") or 0), name=f"{job.get('name') or 'model'}_clay"))
            S._update(jid, prod=prod, children=list(job.get("children") or []) + [prod["clay"]])
        S._update(jid, progress="redrawing the picture as a clay render for the "
                  + ("shape" if use == "shape" else "refiner") + " (FLUX Klein)")
        cj = S.run_child(client, prod["clay"], "the clay render")
        url = (cj.get("files") or {}).get("png") or next(iter((cj.get("files") or {}).values()), None)
        clay = S._url_to_path(url) if url else None
        if not clay or not Path(clay).is_file():
            raise RuntimeError("the clay step saved no picture")
        import texproject
        a = np.asarray(Image.open(src).convert("RGB"))
        b = np.asarray(Image.open(clay).convert("RGB").resize((a.shape[1], a.shape[0]), Image.LANCZOS))
        iou = texproject._iou(texproject._drawing_mask(a), texproject._drawing_mask(b))
        if iou < CLAY_MIN_IOU:
            note = (f"the clay render's outline moved (match {iou:.2f} < {CLAY_MIN_IOU}), so the "
                    f"{'shape' if use == 'shape' else 'refiner'} read the colour picture instead")
            S._update(jid, params={**p, "clay_done": True})
        else:
            ins["clay_image"] = str(clay)
            S._update(jid, params={**p, "inputs": ins, "clay_use": use, "clay_done": True})
            note = (f"a grey clay render of the picture (FLUX Klein, outline match {iou:.2f}) fed the "
                    + ("shape model and the refiner" if use == "shape" else "refiner") + "; the colour picture painted it")
    except S.JobCancelled:
        raise
    except Exception as exc:  # noqa: BLE001
        log.warning("job %s: clay render skipped: %s", jid, exc)
        note = f"the clay render could not be made ({str(exc)[:120]}); the colour picture was used"
        S._update(jid, params={**p, "clay_done": True})
    if note:
        cur = S._get(jid) or {}
        S._update(jid, refiner_notes=list(cur.get("refiner_notes") or []) + [note])
    # 5.62.1: the clay label stayed up through the whole shape + refine graph
    S._update(jid, progress="building the 3D model" + (" (shape, then Direct3D-V3 refine)"
                                                       if p.get("refiner") in ("direct3d", "direct3d_native") else ""))


def _lato_failed(jid: str, exc) -> bool:
    """A LATO.2 game mesh failed: the same build runs once more with plain decimation (True when it was switched)."""
    job = S._get(jid) or {}
    p = dict(job.get("params") or {})
    if p.get("game_mesh") != "lato2" or _is_oom(exc) or job.get("status") == "cancelled":
        return False
    log.warning("job %s: LATO.2 game mesh failed (%s); decimating instead", jid, str(exc)[:200])
    cur = list(job.get("refiner_notes") or [])
    S._update(jid, params={**p, "game_mesh": "decimate"}, pending=None,
              progress="LATO.2 failed: cutting the game mesh by decimation instead",
              refiner_notes=cur + [f"LATO.2 failed ({str(exc)[:160]}), so the game mesh was decimated instead"])
    return True


def run_mesh3d_safe(client, jid: str) -> None:
    """A 3D job starts with the card cleared (models other jobs left loaded are unloaded first, and it waits until
    their memory is free), and a job that runs out of GPU memory is run once more after a full free (batch 1:
    BS-MATRIARCH failed in VaeDecodeShapeTrellis with 10.06 GiB allocated + 5.76 GiB requested)."""
    try:
        S._update(jid, progress="clearing the GPU for the 3D model")
        S._wait_vram(client, timeout=90, slack_gb=2.0)
    except Exception as exc:  # noqa: BLE001
        log.info("job %s: GPU clear before the 3D job skipped: %s", jid, exc)
    _ensure_clay(client, jid)
    try:
        return S.run_comfy_job(client, jid)
    except S.JobCancelled:
        raise
    except Exception as exc:  # noqa: BLE001
        if _lato_failed(jid, exc):
            S._comfy_free(client)
            return S.run_comfy_job(client, jid)
        if not _is_oom(exc):
            raise
        job = S._get(jid) or {}
        if job.get("status") == "cancelled":
            raise S.JobCancelled()
        if _decode_oom(exc) and job.get("workflow") == "mesh3d" and not (job.get("params") or {}).get("shape_512"):
            log.warning("job %s: the shape does not fit the GPU at 1024 voxels (%s); making it at 512", jid, str(exc)[:200])
            _shape_at_512(client, jid)
            try:
                return S.run_comfy_job(client, jid)
            except S.JobCancelled:
                raise
            except Exception as exc2:  # noqa: BLE001
                if _is_oom(exc2):
                    raise RuntimeError("the GPU ran out of memory, also with the shape at 512 voxels (it is very detailed); try "
                                       "another seed or a simpler picture. " + str(exc2)[:300]) from exc2
                raise
        log.warning("job %s: out of GPU memory (%s); freeing everything and running it once more", jid, str(exc)[:200])
        S._update(jid, progress="out of GPU memory: freeing it and running the model once more", pending=None)
        S._comfy_free(client)
        S._wait_vram(client, timeout=180, slack_gb=1.0)
        try:
            S.run_comfy_job(client, jid)
        except S.JobCancelled:
            raise
        except Exception as exc2:  # noqa: BLE001
            if not _is_oom(exc2):
                raise
            job = S._get(jid) or {}
            if job.get("workflow") != "mesh3d" or (job.get("params") or {}).get("shape_512"):
                raise RuntimeError("the GPU ran out of memory twice, also after freeing everything (the shape is very "
                                   "detailed); try detail=\"512\" or another seed. " + str(exc2)[:300]) from exc2
            S._update(jid, progress="out of GPU memory twice: making the shape at 512 voxels", pending=None,
                      params={**(job.get("params") or {}), "shape_512": True})
            S._comfy_free(client)
            S._wait_vram(client, timeout=180, slack_gb=1.0)
            try:
                S.run_comfy_job(client, jid)
            except S.JobCancelled:
                raise
            except Exception as exc3:  # noqa: BLE001
                if _is_oom(exc3):
                    raise RuntimeError("the GPU ran out of memory three times, also at 512 voxels (the shape is very "
                                       "detailed); try another seed or a simpler picture. " + str(exc3)[:300]) from exc3
                raise
            done = S._get(jid) or {}
            S._update(jid, notes=list(done.get("notes") or []) + [
                "out of GPU memory twice at 1024 voxels: the shape was made at 512 voxels (less fine detail)"])
            return
        done = S._get(jid) or {}
        S._update(jid, notes=list(done.get("notes") or []) + [
            "the first try ran out of GPU memory; the GPU was freed and the model was made on the second try"])


# ---------------------------------------------------------------- Direct3D-V3 run with a Hi3D fallback

def run_mesh3d_d3d(client, jid: str) -> None:
    """A Direct3D-V3 job runs like any ComfyUI job. If ComfyUI fails it (out of memory, a node error, a missing
    file), the same model is refined again with Hi3D when Hi3D is installed, and the notes say why."""
    try:
        S._wait_vram(client, timeout=90, slack_gb=2.0)       # what other jobs left loaded goes first
    except Exception as exc:  # noqa: BLE001
        log.info("job %s: GPU clear before the 3D job skipped: %s", jid, exc)
    _ensure_clay(client, jid)
    try:
        return S.run_comfy_job(client, jid)
    except S.JobCancelled:
        raise
    except Exception as exc:  # noqa: BLE001
        if _lato_failed(jid, exc):
            S._comfy_free(client)
            try:
                return S.run_comfy_job(client, jid)
            except S.JobCancelled:
                raise
            except Exception as exc2:  # noqa: BLE001
                exc = exc2
        job = S._get(jid) or {}
        if job.get("status") == "cancelled":
            raise S.JobCancelled()
        if _decode_oom(exc) and not (job.get("params") or {}).get("shape_512"):
            # 5.75.0: this fails before any refiner starts, so another refiner does not help. Six builds were run again with
            # Hi3D, at the same size, and failed the same way
            log.warning("job %s: the shape does not fit the GPU at 1024 voxels (%s); making it at 512", jid, str(exc)[:200])
            _shape_at_512(client, jid)
            try:
                return S.run_comfy_job(client, jid)
            except S.JobCancelled:
                raise
            except Exception as exc2:  # noqa: BLE001
                exc = exc2
            job = S._get(jid) or {}
            if job.get("status") == "cancelled":
                raise S.JobCancelled()
        p = dict(job["params"])
        if _is_oom(exc) and not _decode_oom(exc) and not p.get("shape_512") and clean_res(p) > CLEAN_FALLBACK:
            # 5.62.0: the 1536 clean-up is the heaviest step on the 16 GB card: once more at 1024
            log.warning("job %s: out of GPU memory at the %s clean-up; once more at %s", jid, clean_res(p), CLEAN_FALLBACK)
            S._update(jid, params={**p, "clean_resolution": CLEAN_FALLBACK}, pending=None,
                      progress=f"out of GPU memory: cleaning up at {CLEAN_FALLBACK} instead")
            S._comfy_free(client)
            S._wait_vram(client, timeout=180, slack_gb=1.0)
            out = S.run_comfy_job(client, jid)
            done = S._get(jid) or {}
            S._update(jid, notes=list(done.get("notes") or []) + [
                f"the {clean_res(p)} clean-up ran out of GPU memory, so the refined mesh was cleaned up at "
                f"{CLEAN_FALLBACK} (a little less fine relief in the bakes)"])
            return out
        if p.get("refiner_forced"):
            raise exc
        hst = status(p["model"], bool(p.get("texture")), "hi3d", p.get("detail", "1024"))
        if not hst["ready"]:
            raise RuntimeError(f"Direct3D-V3 failed ({str(exc)[:300]}), and Hi3D isn't installed to fall back on") from exc
        log.warning("job %s: Direct3D-V3 failed (%s); refining with Hi3D", jid, exc)
        files, _ = pick_files(p["model"], bool(p.get("texture")), "hi3d")
        p.update(refiner="hi3d", files=files)
        note = (f"Direct3D-V3 failed ({str(exc)[:200]}), so the shape was refined with Hi3D from the front view "
                "instead; the back and sides follow Pixal3D's multi-view shape")
        S._update(jid, params=p, pending=None, progress="Direct3D-V3 failed: refining with Hi3D instead",
                  model=_label(p["model"], "hi3d"))
        _refiner_note(jid, note)
        with httpx.Client(base_url=S.COMFY_URL, timeout=30) as c:
            S._comfy_free(c)

        def graph():
            names = {k: S._comfy_upload(client, v, f"mcp_{jid}_{k}{Path(v).suffix.lower()}")
                     for k, v in (p.get("inputs") or {}).items()}
            return build_mesh3d(p, f"mcp/{jid}/model3d", names)
        try:
            try:
                entry = S._comfy_exec(client, jid, "hi3d", graph)
            except Exception as exc2:  # noqa: BLE001
                if not _is_oom(exc2) or p.get("shape_512"):
                    raise
                _shape_at_512(client, jid)       # 5.75.0: Direct3D-V3 failed over something else, Hi3D over the memory
                p["shape_512"] = True
                entry = S._comfy_exec(client, jid, "hi3d_512", graph)
        except S.JobCancelled:
            raise
        except Exception as exc2:  # noqa: BLE001
            if not _is_oom(exc2):
                raise
            raise RuntimeError("the GPU ran out of memory with Direct3D-V3 and with Hi3D, also with the shape at 512 voxels (it is "
                               "very detailed); try another seed or a simpler picture. " + str(exc2)[:300]) from exc2
        finish_mesh3d(jid, entry)


# ---------------------------------------------------------------- optional first step: change the picture

# The picture is cut out (BiRefNet) before 3D. A floor, cast shadow, base or stand drawn under the subject survives
# the cut-out and becomes a slab under the model, so ask for a subject floating on a flat mid-grey backdrop.
PREP_SUFFIX = ("Keep the same character or object, its design, colours and art style. The whole subject in view, "
               "facing the viewer, isolated and floating on a flat plain light grey background: no floor, no ground, "
               "no shadow, no base, no stand, no platform, no pedestal.")


# TRELLIS.2 reads depth from shading: a flat, unshaded cartoon comes out as an even-thickness relief.
SHADED_SUFFIX = ("Keep the same character or object, its design, proportions and colours. Render it as a solid "
                 "three-dimensional figure, like a painted vinyl toy or a 3D animation still, with soft studio lighting "
                 "and shading that shows its volume and depth, seen from a slight three-quarter front angle, the whole "
                 "subject in view, isolated and floating on a flat plain light grey background: no floor, no ground, "
                 "no shadow, no base, no stand, no platform, no pedestal.")


def prep_prompt(text: str, shaded: bool = False) -> str:
    # no double quotes: edit_image treats words in quotes as lettering to check and re-render
    text = text.replace(chr(34), "").strip().rstrip(".")
    if shaded:
        return f"{text}. {SHADED_SUFFIX}" if text else f"Turn this picture into a 3D render. {SHADED_SUFFIX}"
    return f"{text}. {PREP_SUFFIX}"


def run_mesh3d_prep(client, jid: str) -> None:
    """change_picture set: FLUX 3 Klein edits the picture to the instruction first, then the 3D model is built from
    the edited picture. Both steps are child jobs (resumed after a restart); this job keeps all their files."""
    job = S._get(jid)
    p = job["params"]
    prod = dict(job.get("prod") or {})
    if job["status"] != "running":
        S._update(jid, status="running", started=S.now())

    def child(key: str, tool: str, **kwargs) -> str:
        if not prod.get(key):
            prod[key] = S.create_child(jid, S.capture_job(tool, **kwargs))
            kids = list((S._get(jid) or {}).get("children") or [])
            S._update(jid, prod=prod, children=kids + [prod[key]])
        return prod[key]

    shaded = bool(p.get("shaded_render"))
    S._update(jid, progress="step 1 of 2: " + ("redrawing the picture as a shaded 3D render" if shaded else "changing the picture")
              + " (FLUX 3 Klein)")
    pic = child("picture", "edit_image", prompt=prep_prompt(p.get("prepare") or "", shaded), images=[p["image_ref"]], library=job["library"],
                aspect_ratio="1:1", megapixels=1.0, seed=p["seed"], name=f"{job['name']}_picture")
    pjob = S.run_child(client, pic, "the picture step")
    if (S._get(jid) or {}).get("status") == "cancelled":
        raise S.JobCancelled()
    S._update(jid, progress="step 2 of 2: building the 3D model from the changed picture")
    mesh = child("mesh", "generate_3d_model", image=pic, library=job["library"], model=p["model"],
                 refiner=p.get("refiner_arg") or "auto", detail=p["detail"],
                 game_faces=p["game_faces"], texture=p["texture"], texture_size=p["texture_size"],
                 keep_detail=p["keep_detail"], seed=p["seed"], name=job["name"], **_tm_kw(p))
    mjob = S.run_child(client, mesh, "the 3D step")
    files = dict(mjob.get("files") or {})
    picture = (pjob.get("files") or {}).get("png")
    if picture:
        files["picture_png"] = picture
    what = "redrawn as a shaded 3D render" if shaded else "changed"
    if p.get("prepare"):
        what += f": \"{p['prepare'][:200]}\""
    notes = [f"picture {what} first (the picture the model was built from is picture_png)"]
    S._update(jid, status="done", finished=S.now(), progress=None, files=files, notes=notes, prod=prod,
              warning=mjob.get("warning"), depth_ratio=mjob.get("depth_ratio"), **verdict_of(child_checks(mjob)))
    log.info("job %s done: picture %s, 3D %s", jid, pic, mesh)


FIX_PROMPT_ABOUT = " It is {description}."


def gen_text(description: Optional[str]) -> str:
    """The description as the picture models get it: counts and ground-contact wording taken out (batch 1: "the wing
    tips rest on the ground, so four ground contacts" made the bat grow a clawed foot on each wing tip). The counts
    stay for the checks only (MG-05)."""
    if not description:
        return ""
    try:
        import legs
        return legs.strip_counts(description)[0].strip()
    except Exception as exc:  # noqa: BLE001
        log.info("count wording kept in the prompt: %s", exc)
        return description
FIX_PROMPT = ("{change}. Keep everything else exactly the same: the same character or object seen from the same side "
              "({view} view), the same size and position in the frame, the same colours, materials and art style, and the "
              "same plain background. Change nothing else.")


def _submit_fix_views(framed: dict, notes: list, fixes: dict, *, lib, name, refiner, detail, game_faces, texture,
                      texture_size, keep_detail, seed, paint_views=True, drop_strays=True, description=None, qa=True,
                      draws=None, source_refs=None, mv_fov=MV_FOV, extra: Optional[dict] = None) -> str:
    """Queue a job that redraws the asked views (FLUX 3 Klein edit) and then builds the model from all views."""
    import shutil
    want = {}
    if "all" in fixes:                           # one change for every view, plus any view's own extra change
        base_text = fixes["all"].strip().rstrip(".")
        own = {k: t for k, t in fixes.items() if k != "all"}
        fixes = {}
        for v in framed:
            also = own.get(v) or (own.get("side") if v in ("left", "right") else None)
            fixes[v] = base_text + (f". Also: {also.strip()}" if also else "")
        for k in own:
            if k not in framed and not (k == "side" and any(x in framed for x in ("left", "right"))):
                raise ValueError(f"fix_views: the {k} view isn't among the views read ({', '.join(framed)})")
    for k, text in fixes.items():
        v = k
        if k == "side":
            v = next((x for x in ("left", "right") if x in framed), None)
        if v not in framed:
            raise ValueError(f"fix_views: the {k} view isn't among the views read ({', '.join(framed)})")
        want[v] = text.strip()
    refs = {}
    for v, path in framed.items():               # the framed views as upload references (the mv_ prefix keeps them
        dst = S.UPLOAD_DIR / Path(path).name     # out of the Uploads list)
        if not dst.exists():
            shutil.copyfile(path, dst)
        refs[v] = f"upload:{dst.name}"
    rq = __import__("sys").modules.get("requirements")
    if rq is not None and getattr(rq, "M", None) is not None:
        kst = rq.status("edit_image", {})
        if kst.get("known") and not kst.get("ready"):
            raise ValueError("fix_views needs FLUX 3 Klein (edit_image), which isn't installed on the media server. "
                             "Nothing was queued.")
    nm = S.slug(name or "model3d", "model3d")
    params = {"view_refs": refs, "fixes": want, "view_notes": list(notes), "refiner_arg": refiner, "detail": detail,
              "game_faces": game_faces, "texture": texture, "texture_size": texture_size, "keep_detail": keep_detail,
              "seed": S._seed(seed), "paint_views": bool(paint_views), "drop_strays": bool(drop_strays),
              "description": description, "qa": bool(qa), "draws": dict(draws or {}), "mv_fov": mv_fov,
              "source_refs": ([refs[v] for v in ("front",) if v in refs] + list(source_refs or [])
                              + [refs[v] for v in ("left", "right", "back") if v in refs]) if draws else None,
              "check_views": True}
    if draws:                                    # turnaround from the sheet: the drawn views replace those framed ones;
        params["view_refs"] = {v: r for v, r in refs.items() if v not in draws}     # the real front stays
    params.update(extra or {})
    return S.submit(tool="generate_3d_model", workflow="mesh3d_fix", kind="model3d", library=lib, name=nm,
                    params=params, model_label="FLUX 3 Klein Edit + Pixal3D multi-view",
                    eta=f"about {len(want) + len(draws or {})} minute{'s' if len(want) + len(draws or {}) > 1 else ''} for the "
                        "redrawn views, then the model (10-60 minutes)" + LEG_RETRY_ETA)


def recent_minutes(workflow: str, multi: bool, n: int = 10) -> Optional[str]:
    """The estimate from the last finished jobs of the same kind on this server (batch 1: the fixed "30-60 minutes"
    against 6-18 measured): "about A-B minutes (measured on the last N jobs like this)", or None with under 3."""
    try:
        from datetime import datetime
        with S._lock:
            jobs = [j for j in S._jobs.values() if j.get("workflow") == workflow and j.get("status") == "done"
                    and j.get("started") and j.get("finished")
                    and (len((j.get("params") or {}).get("inputs") or {}) > 1) == multi]
        jobs.sort(key=lambda j: j["finished"], reverse=True)
        mins = []
        for j in jobs[:n]:
            t = (datetime.fromisoformat(j["finished"]) - datetime.fromisoformat(j["started"])).total_seconds() / 60
            if 0.5 < t < 600:
                mins.append(t)
        if len(mins) < 3:
            return None
        mins.sort()
        lo = max(1, int(mins[len(mins) // 4]))
        hi = max(lo + 2, int(mins[-1] + 0.999))
        return f"about {lo}-{hi} minutes (measured on the last {len(mins)} jobs like this on this server)"
    except Exception as exc:  # noqa: BLE001
        log.info("measured estimate skipped: %s", exc)
        return None


EXPECTED_PART_KEYS = ("heads", "faces", "tails", "horns", "wings", "ears", "arms", "legs", "held_props", "worn")
LEG_RETRY_ETA = "; a creature that comes out with extra legs is built once more, which doubles the time"


TURN_PROMPT = ("Show the same character or object as in the first image, seen from the {desc} (camera turned around it, "
               "eye level, no perspective tilt), with exactly the same design, face, colours, outfit, proportions and "
               "art style. Keep the same number of tails, ears, horns, wings, arms and legs as in the first image: a "
               "single tail stays one single tail.{about} Whole subject in view, neutral standing pose, plain light "
               "grey background, even studio light, nothing else in the picture.")
TURN_DESC = {"front": "front, facing the camera straight on", "left": "its left side, a straight side profile",
             "back": "directly behind"}
TURN_SHEET_PROMPT = ("The images show one {kind} from several sides; the first image is its front. Draw it seen from "
                     "{desc}, as a flat, straight-on view with no perspective, {pose}. Keep exactly the same design, "
                     "face, colours, materials and proportions as in the images, and the same number of tails, ears, "
                     "horns, wings, arms and legs: a single tail stays one single tail.{about} Whole subject in view, "
                     "plain light grey background, even studio light, nothing else in the picture.")
TURN_POSE = {"character": "standing in a neutral pose: legs straight under the body and evenly spaced, the tail "
                          "pointing straight back, arms relaxed at the sides",
             "object": "upright, level and at rest (not tipped, opened or swinging)"}


WINGS_PROMPT = ("The first image shows a winged character from the front. Draw the same character from the front, "
                "standing on both feet exactly as in the first image, with both wings fully spread: each wing "
                "stretched straight out to its own side at shoulder height, well away from the body, every feather "
                "(or the whole membrane) open and visible, the two wing tips far apart. {second}Keep exactly the same "
                "design, head, face, eyes, colours, outfit, accessories, body, legs, feet and tail as in the first "
                "image, at the same proportions. Symmetric: the left wing mirrors the right wing. A flat, straight-on "
                "view with no perspective.{about} Whole subject in view with space beyond both wing tips, plain light "
                "grey background, even studio light, nothing else in the picture.")
WINGS_SECOND = ("The second image shows its wings spread: take the wings' shape and feather pattern from it, but not "
                "its pose and not its viewpoint. ")
_VIEW_WORD = {"front": "front", "left": "left side", "right": "right side", "back": "back"}
Q3_PROMPT = ("The image{n} show one character from the {which}. Draw this same character once, as one single figure, "
             "seen from a three-quarter front view: the camera stands in front of it and 40 degrees round to its left "
             "side, level with its chest, so its whole face, its chest and the whole of its left flank are in view. It "
             "stands still in a neutral pose: every foot flat on the ground, legs straight under the body, arms (if it "
             "has arms) relaxed at its sides, the head facing the way the body faces, the tail in its normal place "
             "behind it. Keep exactly the same design, proportions, colours, face, eyes, outfit and accessories; each "
             "part and each accessory once, on the side of the body where the images show it.{about} Low-poly 3D "
             "render like the images, the whole subject in view and centred with space around it, plain light grey "
             "background, even soft studio light, no shadow on the ground, nothing else in the picture.")
SHAPE_EXTRA_WEIGHT = 0.5   # weight of each drawing that shapes the model with the anchor (the anchor counts 1)
SHAPE_EXTRA_UNTIL = 0.6    # ... over this first share of each stage's steps
PARTS_RESERVE, PARTS_RESERVE_MAX = 0.05, 1000   # share of game_faces (at most this many) kept free for the parts
TEXTURE_STEPS, TEXTURE_CFG = 24, 2.0   # TRELLIS.2's own colour pass (5.38.6, was 12 steps at cfg 1: no guidance from
#                                        the picture, and it invented a logo on the King's unseen cape back)
SAMPLING_STEPS = {"standard": (12, 20, 12),   # structure, shape 512, shape at the full resolution
                  "high": (50, 50, 25)}       # 5.38.4: as PixelArtistry's high-quality TRELLIS.2 workflow
WINGS_OPEN = 1.5       # a front drawing this many times wider than tall has its wings open already (folded fronts in
                       # the batch of 27: 0.9-1.2; the bat's open front 1.8; wings-spread panels 1.7-3.9)


def _wings_open(front_png) -> bool:
    """The front drawing already shows the wings spread (it is much wider than tall)."""
    try:
        import texproject
        m = texproject._drawing_mask(np.asarray(Image.open(front_png).convert("RGB")))
        ys, xs = np.nonzero(m)
        return bool(len(xs)) and (xs.max() - xs.min()) >= WINGS_OPEN * max(1, ys.max() - ys.min())
    except Exception as exc:  # noqa: BLE001
        log.info("wings check skipped: %s", exc)
        return True


def _wings_panel(sheet_path, front_png, vdir: Path, stem: str, ocr) -> Optional[str]:
    """The sheet's "wings spread" drawing as an upload reference for the redraw, or None: found by its label, framed,
    one wing in joint-plan colours replaced by the mirror of the other (texproject.mirror_clean_half). A panel that
    holds two drawings (top and underside views) is not used."""
    if not sheet_path:
        return None
    try:
        import shutil
        import sheetviews
        import texproject
        from scipy import ndimage
        pans = sheetviews.find_panels(sheet_path, {"wings": ["wings spread", "wings full spread", "wings open",
                                                             "wingspan"]}, ocr=ocr)
        if "wings" not in pans:
            return None
        path = Path(sheetviews.frame_one(pans["wings"], vdir, f"{stem}_wings"))
        m = texproject._drawing_mask(np.asarray(Image.open(path).convert("RGB")))
        lab, n = ndimage.label(m)
        if n > 1:
            sizes = np.sort(np.bincount(lab.ravel())[1:])[::-1]
            if sizes[1] > 0.35 * sizes[0]:               # two drawings in the panel
                return None
        texproject.mirror_clean_half(path, Path(front_png))
        dst = S.UPLOAD_DIR / path.name
        shutil.copyfile(path, dst)
        return f"upload:{dst.name}"
    except Exception as exc:  # noqa: BLE001
        log.info("wings panel not used: %s", exc)
        return None


POSE_FIX = ("Change only the pose: it stands in a neutral pose matching the front view, legs straight under the body, "
            "the two front legs side by side and the two hind legs side by side (seen from the side each pair is one "
            "leg in front of the other, overlapping), all feet flat on the ground, the tail pointing straight back")


def texproject_expected(description: Optional[str], part: str) -> Optional[int]:
    import texproject
    return texproject.expected_count(description, part)


VIEW_SYSTEM = ("You look at one picture of a character, creature or object for a 3D model. Say from which side it is "
               "seen: front (it faces the camera), back (we see its back), left (a side profile with its nose or front "
               "pointing to the LEFT edge of the picture: we see its left side), right (a side profile pointing to the "
               "RIGHT edge: its right side), or three-quarter. Answer only with JSON: {\"view\": \"front\" | "
               "\"left\" | \"right\" | \"back\" | \"three-quarter\"}")


def guess_view(path) -> tuple:
    """Which side a single picture shows, for a one-picture turnaround: the vision model when it is ready (a profile
    pointing to the picture's left edge is its left side, as in the sheets), else front. -> (view, note)."""
    state = S.vision_status() if hasattr(S, "vision_status") else ""
    if not str(state).startswith("ok"):
        return "front", "taken as the front: say image_view to give its side"
    try:
        import producer as _producer
        data = _producer._llm_json(VIEW_SYSTEM, [_img_part(Path(path), 768), {"type": "text", "text": "Which side?"}],
                                   80, 0.0)
        v = str(data.get("view") or "").strip().lower()
    except Exception as exc:  # noqa: BLE001
        log.info("view guess skipped: %s", exc)
        return "front", "taken as the front: say image_view to give its side"
    if v in ("front", "left", "right", "back"):
        return v, "the vision model's reading of the picture; say image_view if it is wrong"
    return "front", "taken as the front (the vision model read it as a three-quarter view)"


def run_mesh3d_flat(client, jid: str) -> None:
    """method="extrude": the prop is built from its drawings (flatprop.py) on the CPU, then gets the same 10-angle
    sheet and records as a generated model."""
    import flatprop
    job = S._get(jid)
    p = job["params"]
    S._update(jid, status="running", started=S.now(), progress="building the prop from its drawings")
    dest_dir = S._dest(job["library"], "3d")
    base = f"{job['name']}_{jid[:8]}"
    glb = dest_dir / f"{base}.glb"
    if p.get("lathe"):
        import lathe
        res = lathe.build_lathe(Path(p["front"]), Path(p["side"]) if p.get("side") else None,
                                Path(p["back"]) if p.get("back") else None, glb)
    else:
        res = flatprop.build_flat(Path(p["front"]), Path(p["side"]) if p.get("side") else None,
                                  Path(p["back"]) if p.get("back") else None, glb, p.get("depth_frac"))
    files = {"glb": S._url(glb)}
    if p.get("views_png") and Path(p["views_png"]).is_file():
        import shutil
        out = dest_dir / f"{base}_views.png"
        shutil.copyfile(p["views_png"], out)
        files["views_png"] = S._url(out)
    if S.mesh_tools is not None:
        work = dest_dir / f".angles_{jid}"
        try:
            S._update(jid, progress="drawing the 10-angle sheet")
            ang = S.mesh_tools.angles_sheet(glb, work, dest_dir / f"{base}_angles.png")
            if ang:
                files["angles_png"] = S._url(ang)
        finally:
            import shutil as _sh
            _sh.rmtree(work, ignore_errors=True)
    for key, url in files.items():
        S._sidecar(S._url_to_path(url), job, part=key)
    notes = list(p.get("view_notes") or []) + list(res["notes"]) + [
        "angles_png shows the model from 10 angles: look at every angle before judging it"]
    # nothing counts or reviews this model: "pass" would claim a check that was not made
    S._update(jid, status="done", finished=S.now(), progress=None, files=files, notes=notes,
              **verdict_of([failed("vision_review", "needs_review", "built from the drawings without a model check")]))


def _unflip(jid: str, v: str, before_ref: Optional[str], after_url: str, views: dict) -> Optional[str]:
    """A redrawn side view that came back turned round (its head at the other end) is mirrored back before building:
    a side used the wrong way round builds a head at both ends (brief MG-15). -> a note, or None."""
    if not before_ref:
        return None
    try:
        import sheetviews
        from PIL import Image, ImageOps
        before = S._media(before_ref, "image", f"views.{v}")
        after = S._url_to_path(after_url)
        if not after or not Path(after).is_file():
            return None
        r = sheetviews.mirrored(before, after)
        if not r or not r["flipped"]:
            return None
        dst = S.UPLOAD_DIR / f"mv_{jid[:8]}_{v}_fixed_unflipped.png"
        ImageOps.mirror(Image.open(after).convert("RGB")).save(dst)
        views[v] = f"upload:{dst.name}"
        log.info("job %s: the redrawn %s view faces the other way (outline %.2f vs mirrored %.2f): mirrored back",
                 jid, v, r["same"], r["mirror"])
        return (f"the redrawn {v} view came back facing the other way (its outline matches the drawing mirrored, "
                f"{r['mirror']:.0%} against {r['same']:.0%}), so it was mirrored back before building: a side view "
                "turned round builds a head at both ends")
    except Exception as exc:  # noqa: BLE001
        log.info("job %s: facing check of the redrawn %s view skipped: %s", jid, v, exc)
        return None


FACING_SYSTEM = ("You look at one side view (a profile) of a character or creature drawn for a 3D model. Say which "
                 "edge of the picture its HEAD points to: find the eyes and the nose, snout, beak or mouth. A tail is "
                 "never the head, even a big upright tail that rises higher than the head. Answer only with JSON: "
                 "{\"head\": \"left\" | \"right\" | \"unsure\"}")


OBJ_PROFILE_SYSTEM = ("You compare drawings of one object drawn for a 3D model. Picture 1 is its FRONT view: what you "
                      "see when the object's front faces you. Picture 2 is a side view of it (a profile). Say which "
                      "edge of picture 2 the object's FRONT points to: the end you see facing you in picture 1 (a "
                      "muzzle, nozzle, bolt, blade tip, lens, face or lid). Answer only with JSON: "
                      "{\"front\": \"left\" | \"right\" | \"unsure\"}")
OBJ_END_SYSTEM = ("You compare drawings of one object drawn for a 3D model. Picture 1 is its FRONT view. Picture 2 "
                  "looks straight at one END of it. Say which end of picture 1 picture 2 shows: the end at picture 1's "
                  "LEFT edge or the end at its RIGHT edge. Find the part you see face-on in picture 2 (a wheel, a cap, "
                  "a valve, a lens) and look where it sits in picture 1. Answer only with JSON: "
                  "{\"end\": \"left\" | \"right\" | \"unsure\"}")
_CREATURE = re.compile(r"(?i)\b(legs?|arms?|paws?|hooves|eyes?|tail|wings?|beak|snout|character|creature|"
                       r"animal|person|man|woman|boy|girl|npc|hero|villain|boss|standing|walking|wearing|fur|feathers)\b")


def is_character(description: Optional[str], expected_legs=None) -> bool:
    """A character or creature (its side view has a head end) rather than a prop (a front end or an end-on view)."""
    if expected_legs is not None or not (description or "").strip():
        return True                          # no description: read as before (a character's head end)
    return bool(_CREATURE.search(description))


_WHO_RX = re.compile(r"(?i)\b(?:character|creature|npc|humanoid)\b(?!['\u2019]s)|"
                     r"\b(?:animal|person|man|woman|boy|girl|human|hero|heroine|villain|boss|monster|villager|mechanic|"
                     r"guard|knight|wizard|king|queen|matriarch|lady|lord|merchant|farmer|soldier)\s*$")
_FURNITURE_RX = re.compile(r"(?i)\b(?:table|chair|stool|bench|desk|bed|tripod|stand|easel|cauldron|cart|rack)\s*$")
_BODY_RX = re.compile(r"(?i)\b(legs?|arms?|paws?|hooves|feet|tail|wings?|beak|snout|fur|feathers|beard|hair|face|"
                      r"wearing|wears|shirt|trousers|overalls|jacket|vest)\b")


def picked_character(description: Optional[str], expected_legs=None) -> bool:
    """Is the drawing picked with object= a character? Most picks are props, so this asks for more than is_character:
    legs were given, or the description's subject is someone ("an old man with a cane", not "the king's crown"), or
    it names two different parts of a body or its clothes. No description and no legs: a prop, as before 5.66.0."""
    d = str(description or "")
    subject = re.split(r"(?i)[,.;:(]|\b(?:with|in|on|for|of|from|and|that|which|who|wearing|holding|standing|sitting)\b",
                       d, maxsplit=1)[0]
    if _FURNITURE_RX.search(subject):
        return False                         # a table's legs
    if expected_legs is not None:
        return int(expected_legs) > 0
    if _WHO_RX.search(subject):
        return True
    return len({w.lower().rstrip("s") for w in _BODY_RX.findall(d)}) >= 2


def _end_on(framed: dict, side: str) -> bool:
    """The side drawing looks straight at one end of the object (much narrower for its height than the front, e.g.
    a warhammer's head seen from its wheel end), so it has no front or back end to point with."""
    try:
        import numpy as np
        from PIL import Image as _I
        from texproject import _drawing_mask

        def ratio(p):
            m = _drawing_mask(np.asarray(_I.open(p).convert("RGB").resize((512, 512))))
            ys, xs = np.nonzero(m)
            return (xs.max() - xs.min() + 1) / max(1, ys.max() - ys.min() + 1)
        return ratio(framed[side]) < 0.6 * ratio(framed["front"])
    except Exception:  # noqa: BLE001
        return False


def _ask_twice(system: str, content: list, key: str) -> Optional[str]:
    import producer as _producer
    got = []
    for t in (0.0, 0.4):
        data = _producer._llm_json(system, content, 60, t)
        got.append(str((data or {}).get(key) or "").strip().lower())
    return got[0] if got[0] == got[1] and got[0] in ("left", "right") else None


OUTLINE_WARN = 0.70   # a drawing whose outline matches the built model worse than this: something is doubled, mirrored,
                      # merged or missing (batch 1 props: crossbow 0.63, Regulator's Reach 0.37, Arcane Focus 0.55;
                      # the props that passed 0.91-0.97)


def outline_warning(paint: dict) -> Optional[str]:
    """MG-17: the paint step fits each drawing's outline to the model; a poor fit is a warning of its own."""
    low = {v: float(i) for v, i in (paint.get("views") or {}).items() if float(i) < OUTLINE_WARN}
    for v, why in (paint.get("skipped") or {}).items():
        m = re.search(r"\(([0-9.]+)\)", str(why))
        if m and float(m.group(1)) < OUTLINE_WARN:
            low[v] = float(m.group(1))
    if not low:
        return None
    return ("the model's outline doesn't match the " + ", ".join(f"{v} drawing ({i:.2f})" for v, i in low.items())
            + ": parts may be doubled, mirrored, merged or missing; compare review_png with the drawings")


def check_facing(framed: dict, notes: list, side_view: str = "auto", character: bool = True) -> None:
    """Which way the side drawing faces decides whether it is used as the left or right side; the other way round
    builds the front at both ends (brief MG-15: the skunk's tall upright tail was read as its head end and the model
    got a face at both ends; MG-17: the crossbow got a bolt at each end, the launcher its nozzle mouth on the tank,
    the warhammer a second wheel). The outline guess (sheetviews.facing) is wrong on shells, tall tails and props,
    so it is always checked with the vision model, asked twice; when both answers agree and differ from the guess,
    the side is used the other way round. A character is asked where its head points; a prop where its front end
    points (picture 1 is the front drawing), or, for a side drawing that looks straight at one end, which end of the
    front drawing it shows. Without the vision model an unsure guess stays, with a note. Changes framed and notes."""
    sides = [v for v in ("left", "right") if v in framed]
    unsure = [n for n in notes if str(n).startswith("FACING UNSURE")]
    for n in unsure:
        notes.remove(n)
    if side_view != "auto" or len(sides) != 1:
        return
    cur = sides[0]                            # "left": the drawing points to the picture's left edge
    other = "right" if cur == "left" else "left"
    state = S.vision_status() if hasattr(S, "vision_status") else ""
    want, how = None, ""
    if str(state).startswith("ok"):
        try:
            side_img = _img_part(Path(framed[cur]), 768)
            if character:
                head = _ask_twice(FACING_SYSTEM, [side_img, {"type": "text", "text": "Which edge does the head point "
                                                                                  "to?"}], "head")
                want, how = head, f"the side drawing's head at the picture's {head} edge"
            elif "front" in framed and _end_on(framed, cur):
                end = _ask_twice(OBJ_END_SYSTEM, [_img_part(Path(framed["front"]), 768), side_img,
                                                  {"type": "text", "text": "Which end of picture 1 does picture 2 "
                                                                           "show?"}], "end")
                # the end at the front drawing's right edge is the object's left end, seen from its left
                want = {"right": "left", "left": "right"}.get(end or "")
                how = f"the side drawing showing the end at the front drawing's {end} edge (an end-on view)"
            elif "front" in framed:
                front = _ask_twice(OBJ_PROFILE_SYSTEM, [_img_part(Path(framed["front"]), 768), side_img,
                                                        {"type": "text", "text": "Which edge of picture 2 does the "
                                                                                 "front point to?"}], "front")
                want, how = front, f"the object's front end at the side drawing's {front} edge"
        except Exception as exc:  # noqa: BLE001
            log.info("facing check skipped: %s", exc)
    what = "character" if character else "object"
    if want == other:
        framed[other] = framed.pop(cur)
        notes[:] = [n for n in notes if not ("faces the picture's" in str(n) and f"character's {cur} side" in str(n))]
        for i, n in enumerate(notes):
            if str(n).startswith("views read from the sheet"):
                notes[i] = re.sub(rf"\b{cur}\b", other, str(n))
        notes.append(f"the vision model sees {how} (the outline guess said {cur}"
                     f"{', a tall tail can look like the head end' if unsure and character else ''}), so it is used "
                     f"as the {what}'s {other} side: used the other way round, the build would get its "
                     f"{'head' if character else 'front'} at both ends; pass side_view=\"faces_{cur}\" if the "
                     f"drawing really faces {cur}")
    elif want == cur:
        if unsure or not character:
            notes.append(f"the vision model confirms the side drawing is the {what}'s {cur} side")
    elif unsure or not character:
        notes.append(f"which way the side drawing faces is a guess"
                     + (f" ({unsure[0].split(': ', 1)[-1]})" if unsure else "")
                     + f" and the vision model {'is not available' if not str(state).startswith('ok') else 'gave no clear answer'}"
                     f" to check it: if the model has its {'head' if character else 'front end'} at both ends or a "
                     f"part doubled at the far end, build again with side_view=\"faces_{other}\"")


def _submit_parts(framed: dict, notes: list, *, sheet, lib, name, description, expected_legs, seed, refiner,
                  game_faces, texture, texture_size, qa, texture_model, assembly="merged", quality=None, wings="auto",
                  expected_parts=None, other_ground_contacts=None) -> str:
    """route "parts" (5.40.0, parts3d.py): clean 3D-ready pictures first; assembly "merged" builds one model from them
    with the items on, "kit" the body and each prop separately, "both" the two."""
    from PIL import Image
    order = [v for v in ("front", "left", "back", "right") if v in framed]
    tile = 768
    im = Image.new("RGB", (tile * len(order), tile), (255, 255, 255))
    for i, v in enumerate(order):
        im.paste(Image.open(framed[v]).convert("RGB").resize((tile, tile), Image.LANCZOS), (i * tile, 0))
    views_path = str(S.UPLOAD_DIR / ("parts_" + __import__("uuid").uuid4().hex[:8] + "_views.png"))
    im.save(views_path)
    # 5.66.0 (MG-22): Klein gets the cut-out views side by side, never the whole sheet. It drew the sheet's other
    # panels onto the character: EN-FROG its rig plan's joints and bones, EN-HAWK the colour key of its wings panel
    sheet_ref = "upload:" + Path(views_path).name
    sheet_path = S._media(sheet, "image", "sheet") if sheet else views_path
    params = {"sheet_ref": sheet_ref, "sheet_path": sheet_path, "views_path": views_path, "description": description,
              "expected_legs": expected_legs, "seed": S._seed(seed), "refiner_arg": refiner,
              "game_faces": int(game_faces or 20000), "texture": bool(texture),
              "texture_size": int(texture_size or 1024), "qa": bool(qa), "texture_model_arg": texture_model,
              "assembly": assembly, "wings": wings, "expected_parts": expected_parts,
              "other_ground_contacts": other_ground_contacts, **(quality or {}),
              "view_notes": [n for n in notes if not str(n).startswith("views read from the sheet")] + [
                  n for n in notes if str(n).startswith("views read from the sheet")][:1]}
    return S.submit(tool="generate_3d_model", workflow="mesh3d_parts", kind="model3d", library=lib,
                    name=S.slug(name or "model3d", "model3d"), params=params,
                    model_label="parts route: FLUX Klein reference pictures + TRELLIS.2 " + (
                        "model" if assembly == "merged" else "body and props"),
                    eta="about 3 minutes for the pictures and 10-15 minutes for the model" if assembly == "merged" else
                    "about 5 minutes for the pictures, 10-15 minutes for the body, 3-5 minutes per prop" + (
                        ", then 10-15 minutes for the merged model" if assembly == "both" else ""))



def run_mesh3d_fix(client, jid: str) -> None:
    """fix_views: each asked view is redrawn by FLUX 3 Klein Edit (a child edit_image job), then the model is built from
    all views (a child generate_3d_model job with views=). Child jobs resume after a restart."""
    job = S._get(jid)
    p = job["params"]
    prod = dict(job.get("prod") or {})
    if job["status"] != "running":
        S._update(jid, status="running", started=S.now())

    def child(key: str, tool: str, **kwargs) -> str:
        if not prod.get(key):
            prod[key] = S.create_child(jid, S.capture_job(tool, **kwargs))
            kids = list((S._get(jid) or {}).get("children") or [])
            S._update(jid, prod=prod, children=kids + [prod[key]])
        return prod[key]

    views = dict(p["view_refs"])
    fixed_files = {}
    unflipped: list = []
    draws = dict(p.get("draws") or {})        # turnaround: views drawn from one picture first
    steps = len(draws) + len(p["fixes"]) + 1
    for i, (v, prompt) in enumerate(draws.items(), start=1):
        S._update(jid, progress=f"step {i} of {steps}: drawing the {v} view from the picture (FLUX 3 Klein)")
        cj = child(f"draw_{v}", "edit_image", prompt=prompt, images=list(p.get("source_refs") or [p["source_ref"]])[:4],
                   library=job["library"], aspect_ratio="1:1", megapixels=1.0, seed=p["seed"], enhance_prompt=False,
                   name=f"{job['name']}_{v}_view")
        cjob = S.run_child(client, cj, f"drawing the {v} view")
        if (S._get(jid) or {}).get("status") == "cancelled":
            raise S.JobCancelled()
        views[v] = cj
        png = (cjob.get("files") or {}).get("png")
        if png:
            fixed_files[f"{v}_view_png"] = png
    for i, (v, change) in enumerate(p["fixes"].items(), start=len(draws) + 1):
        S._update(jid, progress=f"step {i} of {steps}: redrawing the {v} view (FLUX 3 Klein)")
        about = FIX_PROMPT_ABOUT.format(description=gen_text(p["description"]).rstrip(". ")) if gen_text(p.get("description")) else ""
        cj = child(f"fix_{v}", "edit_image", prompt=FIX_PROMPT.format(change=change.rstrip(". "), view=v) + about,
                   images=[views[v]], library=job["library"], aspect_ratio="1:1", megapixels=1.0, seed=p["seed"],
                   enhance_prompt=False, name=f"{job['name']}_{v}_fixed")
        cjob = S.run_child(client, cj, f"redrawing the {v} view")
        if (S._get(jid) or {}).get("status") == "cancelled":
            raise S.JobCancelled()
        views[v] = cj
        png = (cjob.get("files") or {}).get("png")
        if png:
            fixed_files[f"{v}_fixed_png"] = png
            if v in ("left", "right"):
                flip_note = _unflip(jid, v, p["view_refs"].get(v), png, views)
                if flip_note:
                    unflipped.append(flip_note)
    anchor_ref = views.pop("anchor", None)       # a three-quarter view drawn as the shape anchor: not a view
    redraw_notes = unflipped + _recheck_drawn(client, jid, job, p, views,
                                              {v: t for v, t in draws.items() if v != "anchor"}, fixed_files, child)
    S._update(jid, progress=f"step {steps} of {steps}: building the 3D model from the views")
    mesh = child("mesh", "generate_3d_model", views=views, library=job["library"], refiner=p.get("refiner_arg") or "auto",
                 detail=p["detail"], game_faces=p["game_faces"], texture=p["texture"], texture_size=p["texture_size"],
                 keep_detail=p["keep_detail"], seed=p["seed"], name=job["name"], paint_views=p.get("paint_views", True),
                 drop_strays=p.get("drop_strays", True), description=p.get("description"), qa=p.get("qa", True),
                 check_views=p.get("check_views", True), mv_fov=p.get("mv_fov") or MV_FOV,
                 keep_views=[v for v in (p.get("keep_views") or []) if v in views], fix_pose=False,
                 leg_retry=p.get("leg_retry", True), expected_legs=p.get("expected_legs"),
                 other_ground_contacts=p.get("other_ground_contacts"), expected_parts=p.get("expected_parts"),
                 qa_votes=bool(p.get("qa_votes")), part_check=False, **_tm_kw(p),
                 **({"anchor_image": anchor_ref} if anchor_ref else {}),
                 **({"method": p["method"]} if p.get("method") in ("extrude", "lathe") else {}))
    mjob = S.run_child(client, mesh, "the 3D step")
    files = dict(mjob.get("files") or {})
    files.update(fixed_files)
    notes = list(p.get("view_notes") or []) + [
        f"the {v} view was redrawn first: \"{c[:160]}\" (see {v}_fixed_png)" for v, c in p["fixes"].items()]
    if draws and p.get("wings_arg") == "drawn":
        notes.append("the front was redrawn with the wings spread: see front_view_png")
    elif anchor_ref:
        pass                                      # said when the job was queued
    elif draws and not any(str(n).startswith("turnaround:") for n in notes):
        real = [v for v in p.get("view_refs") or {} if v not in draws]
        notes.append(f"turnaround: FLUX 3 Klein drew the {', '.join(draws)} views first (keeping the same number of "
                     f"tails, ears and limbs), and the model was built from them"
                     + (f" and your {', '.join(real)} drawing" if real else "") + f"; see "
                     f"{', '.join(v + '_view_png' for v in draws)}")
    notes += redraw_notes
    notes += [n for n in (mjob.get("notes") or []) if not n.startswith("views given")]
    S._update(jid, status="done", finished=S.now(), progress=None, files=files, notes=notes, prod=prod,
              warning=mjob.get("warning"), depth_ratio=mjob.get("depth_ratio"), model=mjob.get("model"),
              **verdict_of(child_checks(mjob) + left_out_checks(p)))
    log.info("job %s done: drew %s, fixed %s, 3D %s", jid, ", ".join(draws), ", ".join(p["fixes"]), mesh)


MATCH_REAL = (" Draw it at exactly the same size, height and proportions as in the first image, in the same pose "
              "family (same number of feet on the ground).")


def _recheck_drawn(client, jid: str, job: dict, p: dict, views: dict, draws: dict, fixed_files: dict, child) -> list:
    """Drawn views next to a real drawing, checked against each other before building (the same tests as
    check_views): a drawn view that disagrees is drawn once more, told to match the real drawing's size and
    proportions; the real drawing is never the one left out (round 4: the side picture was replaced by a drawn copy
    22 % shorter than the drawn front, the check left the side out, and the model came from two drawn views).
    Returns notes."""
    keep = [v for v in (p.get("keep_views") or []) if v in views]
    if not (draws and keep and p.get("check_views", True)):
        return []
    import sheetviews
    try:
        pics = {v: S._media(ref, "image", f"views.{v}") for v, ref in views.items()}
        vdir = S.UPLOAD_DIR / "views"
        vdir.mkdir(parents=True, exist_ok=True)
        framed, _n = sheetviews.from_pictures(pics, vdir, f"mv_chk{jid[:8]}")
        drop, why = sheetviews.check_views(framed, rigid=False, same_scale=False)
    except Exception as exc:  # noqa: BLE001
        log.info("job %s: drawn-view check skipped: %s", jid, exc)
        return []
    notes = []
    for v, reason in zip(drop, why):
        culprit = v if v in draws else ("front" if "front" in draws else None)
        if culprit is None:
            notes.append(reason.split(", so the model")[0] + "; both drawings are real, so both are kept")
            continue
        S._update(jid, progress=f"the drawn {culprit} view disagrees with your drawing; drawing it once more")
        log.info("job %s: drawn %s view disagrees (%s); drawing it again", jid, culprit, reason[:120])
        try:
            cj = child(f"redraw_{culprit}", "edit_image", prompt=draws[culprit] + MATCH_REAL,
                       images=list(p.get("source_refs") or [p["source_ref"]])[:4], library=job["library"],
                       aspect_ratio="1:1", megapixels=1.0, seed=int(p["seed"]) + 101, enhance_prompt=False,
                       name=f"{job['name']}_{culprit}_view2")
            cjob = S.run_child(client, cj, f"drawing the {culprit} view again")
        except S.JobCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            notes.append(f"the drawn {culprit} view disagreed with your drawing and drawing it again failed ({exc}); "
                         "the build's own check decides")
            continue
        views[culprit] = cj
        png = (cjob.get("files") or {}).get("png")
        if png:
            fixed_files[f"{culprit}_view_png"] = png
        notes.append(f"the drawn {culprit} view disagreed with your {', '.join(keep)} drawing ("
                     + reason.split(": something")[0].split(" (drawn")[0].split(", so")[0] + "), so it was drawn once more to match "
                     "it; your "
                     "drawing is always kept")
    return notes


def pick_refiner(refiner: str, multi: bool, detail: str, single_picture: bool = False) -> tuple[str, list[str]]:
    """(refiner to use, notes). auto: Direct3D-V3 for several views when it is installed, else Hi3D (with a note
    saying what Direct3D-V3 still needs). An explicit choice is used as given (status() refuses it if not installed).
    single_picture (5.62.1, a plain one-picture build, not one drawing cut from a sheet): Direct3D-V3 1.1 on ComfyUI's
    own nodes when it is ready (prefs refiner_single, "direct3d_native" by default), else Hi3D. On the 2026-12-21 A/B
    (bear king, fox knight, lantern; seed 611) it was sharper than Hi3D on the bear and the fox, level on the lantern,
    and quicker on the GPU (581 against 686 s, 251 against 320 s); Hi3D left grey specks on the bear's cape hem."""
    if refiner in ("hi3d", "direct3d", "direct3d_native", "none"):
        return refiner, []
    if not multi:
        if single_picture and S is not None and S.pref("refiner_single", "direct3d_native") == "direct3d_native":
            try:
                if d3d_native_status(detail)["ready"]:
                    return "direct3d_native", []
            except Exception as exc:  # noqa: BLE001
                log.warning("Direct3D-V3 status check failed, using Hi3D: %s", exc)
        return "hi3d", []
    if S is not None and S.pref("refiner_auto", "direct3d") == "direct3d_native" and d3d_native_status(detail)["ready"]:
        return "direct3d_native", []              # 5.51: chosen after the 1.0 / 1.1 A/B (prefs refiner_auto)
    d = d3d_status(detail)
    if d["ready"]:
        return "direct3d", []
    what = []
    if d["missing_files"]:
        what.append(f"{len(d['missing_files'])} files, {d['download_gb']:.1f} GB")
    if d["missing_nodes"]:
        what.append("its ComfyUI add-on nodes")
    return "hi3d", [("Direct3D-V3 isn't set up yet (missing " + " and ".join(what) + "), so Hi3D refined the shape from "
                     "the front drawing; the back and sides follow Pixal3D's multi-view shape. With Direct3D-V3 "
                     "installed, the back and sides are refined from their own drawings too")]


# ---------------------------------------------------------------- tool

DOC = """Make a 3D model (GLB) from a picture of a single object or character, or from several views of it (a concept or
turnaround sheet, or separate front / side / back pictures): TRELLIS.2 (or Pixal3D) builds the shape,
Hi3D 1.0 refines it into a detailed mesh, and a game-ready version is decimated, UV-unwrapped and textured
(colour, metal, roughness from TRELLIS.2, normal map and ambient occlusion from the Hi3D detail). All local.
image: one image reference; a square picture with one subject works best, any background (it is cut out).
sheet: instead of image, a concept or turnaround sheet with the character drawn from several sides on a plain
background, labelled FRONT, SIDE (or LEFT / RIGHT) and BACK. The labelled drawings are cut out and framed alike, and
Pixal3D's multi-view model builds one shape that matches all of them (the back and sides come from the drawings, not
guessed); poses, expressions and other drawings on the sheet are left out. side_view: which way the SIDE drawing faces,
"auto" (default), "faces_left" or "faces_right". With "auto" the vision model checks which way the head points,
since an outline guess fails on tall tails and shells; a side used the wrong way round builds a head at both ends.
route: with a sheet or views of a CHARACTER, "auto" (default) and "parts" build it the game-artist way (5.40.0; with
assembly="kit", see assembly below for the default):
FLUX Klein first redraws the sheet as clean 3D-modelling pictures (one full-body reference in a neutral pose on
white; the same picture with every hat, crown, held object, bag, pouch, canteen, bedroll and pair of glasses taken off;
the clean body from the other sides), the body is built from the clean pictures, each prop is drawn on its own and
built as its own small model (2000 triangles), glasses are rebuilt on the face, and the props are attached at named
points (head top, hands, waist, back, flanks). The result glb has the body and each prop as separate meshes, plus
glb_body, glb_prop_*, parts_json (attachment points and parent bones for the rig) and the pictures it built from.
Clothing that hugs the body (vests, capes, scarves, bandanas, belts) stays on the body. "single" builds one mesh from
the drawings as before 5.40. Props picked from a sheet (object=...) build as one; a character picked with object= builds like any character (say
who it is in description, or give expected_legs).
Result: a finished job has verdict ("pass", "needs_review" or "fail") and failed_checks (a list of check, level and
what). status "done" only says the job ran: read verdict before using the model.
assembly: (parts route, 5.42.0) how the items end up. "merged" (default): ONE model built from the clean full-body
reference picture with every item on (the views drawn from it), so hats, held objects and bags are fused into the mesh;
no removal, no separate props, no placement: the dependable way to a good-enough game model. "kit": the body and each
item built separately and put together as named parts (glb_body, glb_prop_*, parts_json, a placement report), for a
human to fine-tune in Blender. "both": the kit, plus the merged model as glb_merged.
description: optional, one line saying what the subject is and how many of each part it has, e.g. "a stylised
wolf standing on four legs, one bushy tail, blue bandana". The 3D models read pictures only, so this guides the
redraws (turnaround, fix_views) and the checks of the finished model. Counts and ground-contact wording are taken
out before it reaches the picture models (they only feed the checks).
qa: (default true) the finished game model is rendered from 16 close views at 768 px (review_png: 8 turns, 4 low
under-belly, top, bottom, 2 at ground level); when the vision model is ready it counts heads, tails, legs reaching
the ground, stubs, horns, wings, ears and held items in groups of 4 views and in the drawing, and the verdict is
good / unsure / bad with the views that show each problem. qa_votes=true asks twice with other groupings and keeps
only problems seen both times (slower).
expected_parts: what the finished model must have, e.g. {"tails": 1, "horns": 2, "heads": 1, "wings": 0,
"arms": 0, "held_props": ["magnifying glass"], "worn": ["monocle", "goggles"]}; filled in from description and the
drawing when not given (a creature: 1 head, 1 face, and on four legs no paws held up; "arms" counts paws or hands
held off the ground). Checked on the drawings before
building (part_check) and on the model after (qa).
part_check: (default true) before building, named parts are placed in each drawing by the vision model and checked
in code: a part seen past the body (horns beside a hump from behind, a tail beside the body in front) or on the
wrong side leaves that drawing out or redraws it first.
other_ground_contacts: parts that touch the ground but aren't legs (wing tips, a tail tip, a cape hem); never
counted as legs. expected_legs counts real legs only; 0 for an object (a chest, a sign): then no head, eyes or legs
are looked for either, unless its drawing has a head.
turnaround: with a sheet or views, FLUX 3 Klein redraws front, left and back as one consistent set from all the
drawings (characters in a neutral standing pose, legs straight and the tail straight back; props upright and at
rest) to match the real front drawing, which is kept as it is, and the model is built from those; use it when the sheet's drawings disagree (a mid-stride side view, a tail
at different angles, a tipped side view). With one picture (image=), FLUX 3 Klein first draws the subject from the front, its left side and
behind, keeping the same number of tails, ears, horns, wings and limbs, and the model is built from those three
views (Pixal3D multi-view) instead of guessing the back from one picture, which is where second tails and faces
come from. About 3 minutes more; the drawn views come back as front_view_png, left_view_png, back_view_png: look at
them. Best for creatures and characters drawn from one side only.
method: "generate" (default: the 3D models) or "extrude": for a FLAT prop drawn as one slab (a gate, wall, door,
fence, sign or panel) with a sheet or views, the front drawing's outline is extruded to the thickness the side drawing
shows and the front, back (straightened when drawn in perspective) and side drawings are projected onto its faces:
the outline matches the drawing exactly, no crumpled thin parts, a few hundred triangles, about 30 seconds, no GPU.
Props whose parts stand apart (a mirror with planters beside it) get each part its own depth: the main part the
side drawing's thickness, compact parts boxes, a stand drawn behind it a strut.
"lathe": a ROUND prop (pot, cauldron, barrel, vase, column) with its stand or frame, from front + back (+ side): the
round body is turned from the front outline (closed, with a lid where the contents show), the stand extruded, both
coloured from the drawings; about 30 seconds, no GPU. With fix_views (e.g. {"all": "remove the stone pillars and the
wall behind it"}) the views are redrawn first and the prop is built from the redrawn ones in the same job.
mv_fov: the multi-view camera's field of view in degrees (default 20, the rig Pixal3D was trained with). Drawings are
flat (orthographic), while the rig's cameras are perspective: at 20 degrees the near and far parts project about
15 % bigger or smaller than drawn. A lower value (about 8) makes the cameras nearly flat like the drawings; an
experiment, compare it with the default on the same sheet.
check_views: (default true) before building, a back drawing that is much wider than the front (a tail or cape swung
to one side), a side drawing whose height differs from the front's (drawn tipped or opened), or, for one object of a
sheet of several props, a back whose outline doesn't mirror the front's (drawn at an angle) is left out, with a note
saying why: disagreeing drawings make doubled tails and shards. false uses every drawing found.
fix_pose: (default true) for characters and creatures, the ground contacts of the side and front drawings are
counted first: a side drawn mid-stride (round 4: the wolf's four paws apart) with a square front builds a leg at every
crossing (8 legs), so that side is redrawn in a neutral standing pose (FLUX 3 Klein, about a minute) before the model
is built, with a note. false builds from the drawings as they are.
leg_retry: (default true) after building, the legs are traced from the ground up (each one reaching the ground or
a stub stopping in mid-air) and the surface is measured for crumpled shards. The model is built once more only for
clearly too many legs, far too few (two or more short), or a crumpled surface: the anchor side drawing redrawn in a
neutral pose, another seed, or the other refiner for a crumpled surface. A stub or one leg short is reported as a
warning (wing claws, tails and fur shards read as legs too often to rebuild on). Both builds get every check (the
16-view review too when the vision model is ready) before either is painted; the second is kept only when it is
clearly better, the other stays as glb_first_try / glb_retry and the note gives both results. expected_legs: the real
leg count, instead of in description.
image_view: with one picture and turnaround=true, which side the picture shows: front, left (a profile pointing to
the picture's left edge), right or back; "auto" (default) asks the vision model when it is ready, else front. The
picture itself goes into the set as that view and only the others are drawn; it is never left out.
keep_views: views check_views never leaves out (set by turnaround for the real drawings).
skip_views: leave drawings of the sheet out: ["back"] or ["side"] (or both). When the drawings disagree, e.g. a tail
swept to one side in the back view but straight back in the side view, or a side view drawn tipped or opened, the
model can come out with doubled parts (two tails, a second face) or in pieces; build it again without that view.
fix_views: with a sheet or views, redraw one or more views first so they agree with the others, then build from all of
them (better than skip_views, which leaves the view out): {"back": "the tail points straight back, as in the side
view"}, {"side": "the cauldron stands upright, not tipped"}. Keys: front, back, side (or left / right). FLUX 3 Klein
edits the framed view (about a minute each); the edited views are kept as <view>_fixed_png. {"all": "..."} makes the
same change to every view, e.g. {"all": "remove the stone wall around it; keep only the cauldron on its stand"} for a
device drawn built into a wall (a wall around an object comes out as a hollow shell).
paint_views: with a sheet or views (default true), the game model's colours are painted straight from the drawings:
each drawing colours only the surfaces it sees (so a face can't show on the back of a head, a wooden back stays
wood), after its outline is matched to the model; a drawing whose outline doesn't match is left out, and surfaces no
drawing sees keep the model's own colours. The notes give each view's outline match. false keeps the texture model's
colours only.
drop_strays: (default true) small pieces floating apart from the game model (under 3 % of its surface, away from it)
are deleted and the notes say how many; the detailed .glb keeps them. false keeps everything.
object: for a sheet with several objects (a prop set, stations, a hero with accessory views): its number or the words
of its title as the refusal lists them, "all" for one model (one job) each, or the label of a single drawing without
views (a module such as "STONE WALL BLOCK"; built from that one picture). A character sheet whose main turnaround is
much bigger than its accessory views uses the main one. Scene paintings and room layouts are not models: use their
labelled modules.
views: instead of image, separate pictures: {"front": ref, "left": ref, "back": ref, "right": ref} (front needed; left
= the character's left side). The views used are saved as views_png. Not with change_picture or shaded_render.
model: "trellis2" (default, all-rounder) or "pixal3d" (follows the picture's camera more closely; needs MoGe).
refiner: what adds the fine detail. "auto" (default): none for a character built from one drawing of a sheet (since
  5.38.2: the refiner's relief broke eyes, glasses and other small parts on the test builds); for builds from every
  view, Direct3D-V3 when it is installed (it refines the back and sides from their own drawings; about 35-60 minutes
  for four views); for a single picture, Direct3D-V3 1.1 at the chosen detail when it is installed (5.62.1: sharper
  than Hi3D on the A/B and quicker on the GPU), else Hi3D. "hi3d": Hi3D 1.0 from the front picture (10-25 minutes). "direct3d":
  Direct3D-V3 for any input (one picture: front only); if a Direct3D-V3 run fails, the model is refined with Hi3D
  instead and the notes say why. "direct3d_native": the same Direct3D-V3 cascade on ComfyUI's built-in nodes (0.48+;
  no add-on to maintain), front plus the drawn side and back views. "none": no refiner; the shape model's own 1024
  shape goes straight to the game mesh (faster by the refiner's minutes, and no fine fur or feather relief for the
  game mesh to turn into shards); try it for flat-shaded low-poly characters.
shape_views (with the TRELLIS.2 anchor model): more drawings that shape the model together with the anchor, so the
sides one drawing cannot show come from a drawing, not a guess. Default "auto": for a side anchor the front and back
drawings, for a front anchor the back drawing, each only when it was checked against its mirror partner and agrees
(front and back outlines, mirrored, must cover each other; a part only one of them shows, like a tail beside the
body in front and straight down behind, would be built twice, so the drawing that shows it then only paints and
checks; a drawing with no partner to check against is left out too). Each added drawing counts half as much as the
anchor and only over the first 60% of each stage's steps (where the parts go), so its surface detail (a vest band on
a bear's rump) does not end up in the shape. ["none"]: the anchor drawing alone. Or name them: "front", "left",
"right", "back", "side" (whichever side drawing there is), "all"; named drawings shape the model even when they
disagree (the notes say so). ["agree"]: every drawing except one that disagrees with its mirror partner. About one
more model pass per drawing.
sampling: "standard" (default) or "high" (about four times the sampling steps; slower, can give cleaner shapes).
shape_resolution: 1024 (default) or 1536 voxels for the shape.
clean_mesh: (default true) before the game mesh is cut, the refined mesh is rebuilt as one watertight solid (loose
shards, double shells and faces buried inside the body removed), so the triangle budget goes to surface that shows,
the texture atlas has fewer islands, and the mesh is one skin for rigging. false keeps the refined mesh as it is.
"always": the same rebuild for refiner="none" too (by default an unrefined shape is used as the shape model made it).
detail: refinement grid "512", "1024" (default) or "1536" (8-17 million faces, very large file, slow). On the
  Direct3D-V3 1.1 A/B (5.62.1) 1536 looked the same as 1024 on a character at twice the GPU time, and on a lantern it
  punched holes in the candle and chipped the base (52 % thin sheets, flagged): keep 1024 unless you check the result.
game_faces: triangle budget of the textured game version (default 20000; 0 = no game version, detailed mesh only).
texture: true (default) bakes colours from the picture; false gives a grey model with normal and AO maps.
texture_size: 1024, 2048 or 4096 (default 1024 in the game library: Roblox uses PBR maps at up to 1024x1024; 2048
elsewhere). For Roblox, keep game_faces at or under 20000 (the MeshPart limit; 2000-10000 is comfortable for props);
import the .glb with Roblox Studio's 3D Importer. keep_detail: also save the detailed (untextured) mesh (default true).
texture_model: what paints the game model. "auto" (default): UltraTex when it is installed (needs ComfyUI 0.46 or
later and its 13 GB of FLUX.2 Klein 9B files), else Hi3D's paint corrected from the drawings. "ultratex": UltraTex
(six views painted by FLUX.2 Klein 9B, then baked: colour only, matte, no metal map; adds about 2-3 minutes). Its
references are the front drawing plus every side and back drawing that matches the model from that side; where no
drawing given to it sees the surface, Hi3D's colours are used, so nothing is invented there. The Hi3D-painted model is
kept as glb_hi3d. "hi3d": the older paint only. ultratex_variant: "int8" (default, 9.4 GB) or "bf16" (larger, slower,
slightly finer).
shape_from: with a sheet or views, what decides the SHAPE. "auto" (default): characters and creatures are built from
ONE anchor drawing (the side drawing for four legs, the front for upright bodies) with Pixal3D on one picture, and the
other drawings only paint and check the model; props (sheet + object) are built from every view. "anchor": force the
one-drawing build. "views": force the old build from every drawing (Pixal3D multi-view), only for drawings that
really agree with each other (a turnaround redrawn as a set): a concept sheet's front, side and back are separate
renders that disagree, and built together they give doubled tails, legs and props. anchor_model: "trellis2" (default since
5.38.2: on the test builds it gave a straight, symmetric body and a sound back and tail from one drawing) or
"pixal3d" (follows the drawing's outline more literally; its unseen side is weaker).
anchor_view: which picture is the anchor. "auto" (default): the side drawing for four legs, the front for upright
bodies. "front" / "side": that drawing. "three_quarter": FLUX 3 Klein first draws ONE three-quarter view of the
character from every drawing on the sheet (face, flank and tail in one picture, in a neutral standing pose), and the
shape is built from that; it comes back as anchor_view_png. A side drawing cannot show the face or the width (they
are guessed, then the width is scaled to the front and back drawings); a front drawing cannot show the back (a tail
may come out loose). The three-quarter view shows both, at the cost of trusting the redraw: look at anchor_view_png.
wings: for winged characters. On the parts route "auto" and "spread" draw the reference picture with both wings
spread and "as_drawn" keeps them as the drawings show them. Built from an anchor drawing: "auto" (default): when the front drawing shows the wings
folded, FLUX 3 Klein redraws it first with both wings spread (using the sheet's "wings spread" drawing when it has
one) and the model is built from that, so the wings come out open and separate and can be rigged to flap; folded wings
are built fused to the body. "spread": always redraw. "as_drawn": never. The redrawn front comes back as
front_view_png: look at it.
change_picture: optional instruction to change the picture first (FLUX 3 Klein edits it, then the model is built from
the edited picture), e.g. "exactly one tail, standing straight, arms slightly away from the body". The 3D models only
see the picture, so this is how to fix extra limbs, crossed legs or a busy background. The changed picture is kept.
shaded_render: true redraws the picture first as a shaded 3D-style render (three-quarter view, soft studio light,
same design and colours). Use it for flat cartoons, line art, logos and pixel art: from an unshaded picture the
model comes out as a flat relief. Works alone or with change_picture. A finished model that came out flat says so in
its warning.
Takes about 10-25 minutes on a 16 GB card with Hi3D, 35-60 with Direct3D-V3 and four views. Files: <name>.glb
(game version), <name>_detail.glb.
"""+'game_mesh: (5.47.0) how the game mesh is cut from the detailed one. "auto" (default) and "decimate": the triangles are\ncollapsed down to game_faces. "lato2" (opt-in, needs the LATO.2 node pack): LATO.2 rebuilds the surface with\nartist-like topology (about 2 triangles per vertex, at most about 10,000 triangles) and the detail goes into the\nnormal map. In the 5.47 tests decimation looked as good or better on every model (LATO.2 left loose pieces and, on\na wrench at the same face count, 250 UV islands against 33).\nunwrap_method: "pec" (default, GPU) or "adaptive" (CPU, slower, can give fewer, larger UV islands).\nclay: (5.47.0) "auto" (default): when a refiner runs, FLUX Klein first redraws the picture as a grey clay render (same\npose and framing, no paint) and the refiner reads that: refiners read form from shading, and detail that is only\npainted in a colour picture is mostly lost. "shape": the shape model reads the clay render too (the colour picture\nstill gives the colours). "off": the colour picture only. A clay render whose outline moved is not used.\nrefine_strength: (Direct3D-V3 built-in) 1.0 (default) re-generates the surface; 0.6-0.9 starts from the coarse shape\nand only adds detail, keeping small parts (eyes, glasses) where the full strength broke them.\nd3d_guidance: (Direct3D-V3 built-in) "auto" (default): on 1.1 "override", the 1.1 recipe (lcm, cfg 1 with 4 over the\nmiddle 80 % of each stage, 15 steps); on 1.0 "fdg". "fdg": frequency-decoupled guidance, more guidance on the fine\nrelief (scale 9 on 1.0, 5.5 on 1.1) than on the overall shape; "apg" gentler; "cfg" the plain one.\nclean_resolution: "auto" (default): a Direct3D-V3 build is cleaned up at its own detail (1024 or 1536, so the added\nrelief reaches the normal map; 1536 falls back to 1024 if the card runs out of memory), every other build at 512.\n512, 1024 or 1536 to choose; higher keeps thinner parts (ears, horns, straps), slower.\nultratex_pass2: (default false) a second UltraTex pass from four cameras 45 degrees round, for the surfaces the first\nsix views saw at a slant. The drawings-first paint already gives those surfaces the shape model\'s own colours, so this\nmatters most for single-picture builds.\nEvery game model\'s maps are read back after the bake (a black ambient-occlusion map, a flipped or noisy normal map, a\nflat colour map) and the UV layout is measured (islands, share of the texture used, stretch): the notes say so, and a\nbroken normal or occlusion map is taken off the material.\n'+"{LIBRARY_NOTE}\nseed, name: optional.\n\n{MEDIA_NOTE}\n\n{REMOTE_NOTE}"


def register(server) -> None:
    global S
    S = server
    mcp = S.mcp
    S.BUILDERS["mesh3d"] = build_mesh3d
    S.FINISHERS["model3d"] = finish_mesh3d
    S.RUN_TIMEOUTS["mesh3d"] = 5400
    S.BUILDERS["mesh3d_d3d"] = build_mesh3d
    S.RUN_TIMEOUTS["mesh3d_d3d"] = 4 * 3600     # four views at 1024: about 40-60 minutes
    S.LOCAL_RUNNERS["mesh3d_d3d"] = run_mesh3d_d3d
    S.LOCAL_RUNNERS["mesh3d_prep"] = run_mesh3d_prep
    S.LOCAL_RUNNERS["mesh3d_fix"] = run_mesh3d_fix
    import parts3d
    parts3d.register(server)
    S.LOCAL_RUNNERS["mesh3d_flat"] = run_mesh3d_flat
    S.LOCAL_RUNNERS["mesh3d"] = run_mesh3d_safe
    S.LIGHT_WORKFLOWS.add("mesh3d_flat")
    S.RUN_TIMEOUTS["mesh3d_fix"] = 5 * 3600
    S.MODEL_LICENSES.update(LICENSES)
    S.HEALTH_EXTRA.append(health)
    doc = DOC.replace("{LIBRARY_NOTE}", S.LIBRARY_NOTE).replace("{MEDIA_NOTE}", S.MEDIA_NOTE).replace("{REMOTE_NOTE}", S.REMOTE_NOTE)

    @mcp.tool(description=doc)
    def generate_3d_model(
        library: str,
        image: Optional[str] = None,
        sheet: Optional[str] = None,
        views: Optional[dict] = None,
        side_view: Literal["auto", "faces_left", "faces_right"] = "auto",
        object: Optional[str] = None,
        skip_views: Optional[list[Literal["back", "side"]]] = None,
        check_views: bool = True,
        keep_views: Optional[list[Literal["front", "left", "right", "back"]]] = None,
        turnaround: bool = False,
        image_view: Literal["auto", "front", "left", "right", "back"] = "auto",
        fix_pose: bool = True,
        leg_retry: bool = True,
        expected_legs: Optional[int] = None,
        other_ground_contacts: Optional[int] = None,
        expected_parts: Optional[dict] = None,
        part_check: bool = True,
        description: Optional[str] = None,
        qa: bool = True,
        qa_votes: bool = False,
        mv_fov: float = MV_FOV,
        method: Literal["generate", "extrude", "lathe"] = "generate",
        shape_from: Literal["auto", "anchor", "views"] = "auto",
        anchor_model: Literal["pixal3d", "trellis2"] = "trellis2",
        anchor_view: Literal["auto", "front", "side", "three_quarter"] = "auto",
        anchor_image: Optional[str] = None,
        shape_views: Optional[list[Literal["auto", "none", "agree", "front", "left", "right", "back", "side", "all"]]] = None,
        sampling: Literal["standard", "high"] = "standard",
        shape_resolution: Literal[1024, 1536] = 1024,
        wings: Literal["auto", "spread", "as_drawn", "drawn"] = "auto",
        fix_views: Optional[dict[str, str]] = None,
        paint_views: bool = True,
        drop_strays: bool = True,
        model: Literal["trellis2", "pixal3d"] = "trellis2",
        refiner: Literal["auto", "hi3d", "direct3d", "direct3d_native", "none"] = "auto",
        clean_mesh: Union[bool, Literal["always"]] = True,
        detail: Literal["512", "1024", "1536"] = "1024",
        game_faces: int = 20000,
        texture: bool = True,
        texture_size: Optional[Literal[1024, 2048, 4096]] = None,
        texture_model: Literal["auto", "hi3d", "ultratex"] = "auto",
        ultratex_variant: Literal["int8", "bf16"] = "int8",
        keep_detail: bool = True,
        change_picture: Optional[str] = None,
        shaded_render: bool = False,
        seed: Optional[int] = None,
        name: Optional[str] = None,
        route: Literal["auto", "parts", "single"] = "auto",
        assembly: Literal["merged", "kit", "both"] = "merged",
        game_mesh: Literal["auto", "decimate", "lato2"] = "auto",
        unwrap_method: Literal["pec", "adaptive"] = "pec",
        clay: Literal["auto", "shape", "off"] = "auto",
        refine_strength: float = 1.0,
        d3d_guidance: Literal["auto", "override", "fdg", "apg", "cfg"] = "auto",
        clean_resolution: Union[Literal["auto"], Literal[512, 1024, 1536]] = "auto",
        ultratex_pass2: bool = False,
    ) -> str:
        lib = S._check_library(library)
        game_faces = int(game_faces or 0)
        if game_faces and not 500 <= game_faces <= 500_000:
            raise ValueError("game_faces must be 0 (no game version) or between 500 and 500000")
        if texture_size is None:
            texture_size = 1024 if lib == "game" else 2048
        if int(texture_size) not in (1024, 2048, 4096):
            raise ValueError("texture_size must be 1024, 2048 or 4096")
        if detail not in PASSES:
            raise ValueError("detail must be 512, 1024 or 1536")
        given = [k for k, v in (("image", image), ("sheet", sheet), ("views", views)) if v]
        if len(given) != 1:
            raise ValueError("give one of image (one picture), sheet (a concept or turnaround sheet with labelled views) "
                             "or views ({\"front\": ..., \"left\": ..., \"back\": ...})"
                             + (f"; got {' and '.join(given)}" if given else ""))
        multi = given[0] != "image"
        if multi:
            if change_picture or shaded_render:
                raise ValueError("change_picture and shaded_render work on one picture; with sheet or views, change the "
                                 "drawings themselves (or run edit_image on each view first)")
            if isinstance(views, dict):
                bad = [k for k in views if k not in ("front", "left", "back", "right")]
                if bad or "front" not in views:
                    raise ValueError("views takes front (needed), left, back and right: " + (f"unknown {', '.join(bad)}" if bad
                                                                                         else "front is missing"))
            elif views is not None:
                raise ValueError("views must be an object like {\"front\": ref, \"left\": ref, \"back\": ref}")
            model = "pixal3d_mv"
        if fix_views:
            if not multi:
                raise ValueError("fix_views needs a sheet or views (for one picture use change_picture)")
            if not isinstance(fix_views, dict):
                raise ValueError('fix_views must be an object like {"back": "what to change in that view"}')
            bad = [k for k in fix_views if k not in ("front", "back", "side", "left", "right", "all")]
            if bad:
                raise ValueError(f"fix_views: unknown view(s) {bad}; use front, back, side, left, right or all")
            for k, v in fix_views.items():
                S._check_text(f"fix_views.{k}", v, 800)
        if refiner not in ("auto", "hi3d", "direct3d", "direct3d_native", "none"):
            raise ValueError("refiner must be auto, hi3d, direct3d, direct3d_native or none")
        description = S._check_text("description", description or "", 300, required=False) or None
        mv_fov = float(S._check_range("mv_fov", mv_fov, 2, 40))
        if image_view not in ("auto", "front", "left", "right", "back"):
            raise ValueError("image_view must be auto, front, left, right or back")
        keep_views = [v for v in (keep_views or []) if v in ("front", "left", "right", "back")]
        if expected_legs is not None:
            expected_legs = int(S._check_range("expected_legs", expected_legs, 0, 12))
        if other_ground_contacts is not None:
            other_ground_contacts = int(S._check_range("other_ground_contacts", other_ground_contacts, 0, 12))
        if expected_parts is not None:
            if not isinstance(expected_parts, dict):
                raise ValueError('expected_parts must be an object, e.g. {"tails": 1, "horns": 2, "heads": 1, '
                                 '"wings": 0, "held_props": ["magnifying glass"]}')
            bad = [k for k in expected_parts if k not in EXPECTED_PART_KEYS]
            if bad:
                raise ValueError(f"expected_parts: unknown part(s) {', '.join(map(str, bad))}; use "
                                 + ", ".join(EXPECTED_PART_KEYS))
        tm, tm_note = pick_texture_model(texture_model, ultratex_variant, bool(texture) and bool(game_faces))
        if shape_from not in ("auto", "anchor", "views"):
            raise ValueError('shape_from must be "auto", "anchor" or "views"')
        if anchor_model not in ("pixal3d", "trellis2"):
            raise ValueError('anchor_model must be "pixal3d" or "trellis2"')
        if anchor_view not in ("auto", "front", "side", "three_quarter"):
            raise ValueError('anchor_view must be "auto", "front", "side" or "three_quarter"')
        if wings not in ("auto", "spread", "as_drawn", "drawn"):
            raise ValueError('wings must be "auto", "spread" or "as_drawn"')
        gm, _ = pick_game_mesh(game_mesh, game_faces or None)
        if unwrap_method not in ("pec", "adaptive"):
            raise ValueError('unwrap_method must be "pec" or "adaptive"')
        if clay not in ("auto", "shape", "off"):
            raise ValueError('clay must be "auto", "shape" or "off"')
        if d3d_guidance not in ("auto", "override", "fdg", "apg", "cfg"):
            raise ValueError('d3d_guidance must be "auto", "override", "fdg", "apg" or "cfg"')
        if clean_resolution != "auto":
            if str(clean_resolution) not in ("512", "1024", "1536"):
                raise ValueError('clean_resolution must be "auto", 512, 1024 or 1536')
            clean_resolution = int(clean_resolution)
        refine_strength = float(S._check_range("refine_strength", refine_strength, 0.3, 1.0))
        QUAL = {"game_mesh": gm, "unwrap_method": unwrap_method, "clay": clay, "refine_strength": refine_strength,
                "d3d_guidance": d3d_guidance, "clean_resolution": clean_resolution,
                "ultratex_pass2": bool(ultratex_pass2),
                "d3d_guidance_node": d3d_guidance in ("cfg", "override") or nodes_ready(["MediaGenD3DGuidance"])}
        CHK = {**QUAL, "expected_parts": expected_parts, "other_ground_contacts": other_ground_contacts,
               "shape_from_arg": shape_from, "anchor_model": anchor_model, "clean_mesh": bool(clean_mesh),
               "clean_always": clean_mesh == "always", "wings_arg": wings,
               "shape_views_arg": list(shape_views or []), "sampling": sampling, "anchor_image_arg": anchor_image,
               "shape_resolution_arg": int(shape_resolution), "anchor_view_arg": anchor_view,
               "qa_votes": bool(qa_votes), "expected_legs": expected_legs, "texture_model": tm,
               "ultratex_variant": ultratex_variant, **({"texture_model_note": tm_note} if tm_note else {})}
        if method not in ("generate", "extrude", "lathe"):
            raise ValueError('method must be "generate", "extrude" or "lathe"')
        if method in ("extrude", "lathe") and not multi:
            raise ValueError(f'method="{method}" builds a prop from a sheet or views (front, and a side or back '
                             "drawing); one picture has no depth to read")
        if method in ("extrude", "lathe") and turnaround:
            raise ValueError(f'method="{method}" builds from the drawings as drawn; leave out turnaround (fix_views '
                             "can redraw them first, e.g. without a wall)")
        if turnaround and fix_views:
            raise ValueError("turnaround redraws every view already; give the change in description instead of "
                             "fix_views")
        if turnaround and not multi:
            if change_picture or shaded_render:
                raise ValueError("turnaround can't be combined with change_picture or shaded_render")
            S._media(image, "image", "image")               # the picture must exist before anything is queued
            st_mv = status("pixal3d_mv", bool(texture) and bool(game_faces), pick_refiner(refiner, True, detail)[0],
                           detail)
            if not st_mv["ready"] and not S.install_check_off():
                raise ValueError(_not_ready(st_mv))
            rq = __import__("sys").modules.get("requirements")
            if rq is not None and getattr(rq, "M", None) is not None:
                kst = rq.status("edit_image", {})
                if kst.get("known") and not kst.get("ready"):
                    raise ValueError("turnaround needs FLUX 3 Klein (edit_image), which isn't installed on the media "
                                     "server. Nothing was queued.")
            about = f" It is {gen_text(description).rstrip('. ')}." if gen_text(description) else ""
            # the picture goes into the set as the view it shows; only the others are drawn (round 4: a side picture
            # was only a reference, the drawn side was left out by the check, and the model came from two drawn
            # views with a second head)
            iv, iv_note = image_view, None
            if iv == "auto":
                iv, iv_note = guess_view(S._media(image, "image", "image"))
            draw_set = [v for v in ("front", "left", "back") if v != iv and not (iv == "right" and v == "left")]
            draws = {v: TURN_PROMPT.format(desc=TURN_DESC[v], about=about) for v in draw_set}
            fixes0: dict = {}
            tnotes = [f"turnaround: your picture is used as the {iv} view" + (f" ({iv_note})" if iv_note else "")
                      + f"; FLUX 3 Klein draws the {', '.join(draw_set)} view(s) from it"]
            stance = None
            if fix_pose and iv in ("left", "right"):
                import legs as _legs
                stance = _legs.stance_check({iv: S._media(image, "image", "image")},
                                            texproject_expected(description, "leg"))
                if stance:
                    fixes0[iv] = POSE_FIX
                    tnotes.append(_legs.describe(stance))
            params = {"view_refs": {iv: image}, "fixes": fixes0, "draws": draws, "source_ref": image,
                      "view_notes": tnotes, "keep_views": [iv], "pose_fixed": bool(fixes0),
                      "drawn_legs": (expected_legs if expected_legs is not None else
                                     (stance["side"] if stance else None)), "leg_retry": bool(leg_retry),
                      "refiner_arg": refiner, "detail": detail, "game_faces": game_faces, "texture": texture,
                      "texture_size": int(texture_size or 1024), "keep_detail": keep_detail, "seed": S._seed(seed),
                      "paint_views": bool(paint_views), "drop_strays": bool(drop_strays), "description": description,
                      "qa": bool(qa), "check_views": bool(check_views), "mv_fov": mv_fov, **CHK}
            return S.submit(tool="generate_3d_model", workflow="mesh3d_fix", kind="model3d", library=lib,
                            name=S.slug(name or "model3d", "model3d"), params=params,
                            model_label="FLUX 3 Klein Edit (turnaround) + Pixal3D multi-view",
                            eta="about 3 minutes for the three views, then the model (10-60 minutes)")
        tex = bool(texture) and bool(game_faces)
        used, refiner_notes = pick_refiner(refiner, multi, detail, single_picture=not multi)
        st = status(model, tex, used, detail)
        if not st["ready"] and not S.install_check_off():
            raise ValueError(_not_ready(st))
        files, _ = pick_files(model, tex, used)
        prepare = (change_picture or "").strip()
        shaded = bool(shaded_render)
        if prepare:
            S._check_text("change_picture", prepare, 1500)
        if prepare or shaded:
            rq = __import__("sys").modules.get("requirements")
            if rq is not None and rq.M is not None:
                kst = rq.status("edit_image", {})
                if kst.get("known") and not kst.get("ready"):
                    raise ValueError("FLUX 3 Klein (the picture step of change_picture / shaded_render) is not installed "
                                     "on the media server: missing " + ", ".join(f"{e['folder']}/{e['file']}" for e in kst["files"]
                                                                                if not e["installed"])
                                     + ". Tell the user to install it in the media-gen console (the tool's form has a "
                                     "'Download the missing files' button, or Models). Nothing was queued.")
        notes: list = []
        if multi and sheet and str(object or "").strip().lower() == "all":
            import sheetviews
            studio = __import__("sys").modules.get("studio")
            src = S._media(sheet, "image", "sheet")
            objs = sheetviews.read_sheet(src, studio.ocr_lines if studio else None)["objects"]
            if not objs:
                raise ValueError("no objects with FRONT / SIDE / BACK views were found on the sheet")
            replies = []
            for i, o in enumerate(objs):
                stem0 = __import__("re").sub(r"^[0-9a-f]{8}(?:[0-9a-f]{8})?_", "", Path(src).stem)
                part = S.slug(f"{name or stem0}_{o['title'] or i + 1}", "model3d")[:60]
                replies.append(f"object {i + 1} ({o['title'] or 'untitled'}):\n" + generate_3d_model(
                    library=lib, sheet=sheet, side_view=side_view, object=str(i + 1), skip_views=skip_views,
                    check_views=check_views, turnaround=turnaround, description=description, qa=qa, mv_fov=mv_fov,
                    model=model, expected_legs=expected_legs, other_ground_contacts=other_ground_contacts,
                    expected_parts=expected_parts, part_check=part_check, qa_votes=qa_votes, fix_pose=fix_pose,
                    leg_retry=leg_retry,
                    refiner=refiner, detail=detail,
                    game_faces=game_faces, texture=texture, texture_size=texture_size, keep_detail=keep_detail,
                    texture_model=texture_model, ultratex_variant=ultratex_variant,
                    shape_from=shape_from, anchor_model=anchor_model, clean_mesh=clean_mesh, wings=wings,
                    anchor_view=anchor_view, paint_views=paint_views, drop_strays=drop_strays, seed=seed, name=part,
                    shape_views=shape_views, sampling=sampling, shape_resolution=shape_resolution, method=method,
                    keep_views=keep_views, fix_views=fix_views, image_view=image_view))
            return f"{len(objs)} objects on the sheet, one job each:\n\n" + "\n\n".join(replies)
        if multi:
            import sheetviews
            studio = __import__("sys").modules.get("studio")
            stem = "mv_" + __import__("uuid").uuid4().hex[:8]
            vdir = S.UPLOAD_DIR / "views"            # the framed views: inputs, not uploads to list
            vdir.mkdir(parents=True, exist_ok=True)
            # 5.66.0 (MG-24): object= says which drawing, not what it is (NPC-RANDY, object="2", was built as a prop)
            prop = bool(sheet and object) and not picked_character(description, expected_legs)
            if sheet:
                src = S._media(sheet, "image", "sheet")
                src_stem = __import__("re").sub(r"^[0-9a-f]{8}(?:[0-9a-f]{8})?_", "", Path(src).stem)     # not the upload's prefix
                skip = tuple(v for v in (skip_views or []) if v in ("back", "side", "left", "right"))
                framed, notes = sheetviews.from_sheet(src, vdir, stem, side_view,
                                                      ocr=studio.ocr_lines if studio else None, obj=object, skip=skip,
                                                      hint=" ".join(x for x in (name, src_stem) if x),
                                                      character=not prop and is_character(description, expected_legs))
                # which way the side faces, checked by the vision model (MG-15 characters, MG-17 props)
                check_facing(framed, notes, side_view,
                             character=not prop and is_character(description, expected_legs))
            else:
                pics = {v: S._media(ref, "image", f"views.{v}") for v, ref in views.items()}
                framed, notes = sheetviews.from_pictures(pics, vdir, stem)
            try:                                 # an elite variant's gold outline glow is not part of the model
                import texproject as _tp
                glowed = [v for v, pth in framed.items() if _tp.strip_rim_glow(pth).get("stripped")]
                if glowed:
                    notes.append(f"a gold glow drawn round the outline was taken off the {', '.join(glowed)} "
                                 f"drawing{'s' if len(glowed) > 1 else ''}: the model would build it as a rim and "
                                 "the paint would bake it on as orange lines")
            except Exception as exc:  # noqa: BLE001
                log.warning("outline glow check skipped: %s", exc)
            if route not in ("auto", "parts", "single"):
                raise ValueError('route must be "auto", "parts" or "single"')
            if assembly not in ("merged", "kit", "both"):
                raise ValueError('assembly must be "merged", "kit" or "both"')
            # "auto" picks the parts route only for a request from outside: a pipeline's own rebuild of one step
            # (a retry, a redraw, the parts route's body) is captured and builds as asked
            nested = bool(getattr(getattr(S, "_CAPTURE", None), "on", False))
            use_parts = route == "parts" or (
                route == "auto" and not nested and method == "generate" and not turnaround and not fix_views
                and not prop and is_character(description, expected_legs))
            if use_parts:
                if method != "generate" or turnaround or fix_views:
                    raise ValueError('route="parts" builds from the clean pictures it draws itself: leave out '
                                     "method, turnaround and fix_views")
                return _submit_parts(framed, notes, sheet=sheet, lib=lib, name=name or (src_stem if sheet else None),
                                     description=description, expected_legs=expected_legs, seed=seed,
                                     refiner=refiner, game_faces=game_faces, texture=texture,
                                     texture_size=texture_size, qa=qa, texture_model=texture_model,
                                     assembly=assembly, quality=QUAL, wings=wings, expected_parts=expected_parts,
                                     other_ground_contacts=other_ground_contacts)
            if method in ("extrude", "lathe") and fix_views:     # redraw first (a wall out), then build from those
                notes.append(f"the views are redrawn first as asked, then the prop is built from them ({method})")
                return _submit_fix_views(framed, notes, fix_views, lib=lib, name=name or (src_stem if sheet else None),
                                         refiner=refiner, detail=detail, game_faces=game_faces, texture=texture,
                                         texture_size=texture_size, keep_detail=keep_detail, seed=seed,
                                         paint_views=paint_views, drop_strays=drop_strays, description=description,
                                         qa=qa, mv_fov=mv_fov, extra={**CHK, "method": method})
            if method in ("extrude", "lathe"):   # built from the drawings (extruded / turned), no GPU
                nm = S.slug(name or (src_stem if sheet else None) or "flat_prop", "flat_prop")
                side_v = next((v for v in ("left", "right") if v in framed), None)
                vdir_f = Path(framed["front"]).parent
                vp = sheetviews.strip(framed, vdir_f / f"{Path(framed['front']).stem}_flat_views.png")
                params = {"front": framed["front"], "side": framed.get(side_v) if side_v else None,
                          "back": framed.get("back"), "views_png": vp, "view_notes": list(notes),
                          "depth_frac": None, "seed": 0, "lathe": method == "lathe"}
                return S.submit(tool="generate_3d_model", workflow="mesh3d_flat", kind="model3d", library=lib,
                                name=nm, params=params,
                                model_label=("turned and extruded from the drawings (no GPU)" if method == "lathe"
                                             else "extruded from the drawings (no GPU)"),
                                eta="about 30 seconds")
            if turnaround:                       # redraw a consistent set from all the drawings, then build from it
                kind = "object" if prop else "character"
                about = f" It is {gen_text(description).rstrip('. ')}." if gen_text(description) else ""
                # the real front drawing stays in the set: a model is never built from drawn views alone (round 4)
                draws = {v: TURN_SHEET_PROMPT.format(kind="object" if kind == "object" else "character or creature",
                                                     desc=TURN_DESC[v].replace("its ", "its "), pose=TURN_POSE[kind],
                                                     about=about) for v in ("left", "back")}
                notes.append("turnaround: the side and back are redrawn (" +
                             ("upright and at rest" if kind == "object" else "a neutral standing pose") +
                             ") from all the drawings to match the front drawing, which is used as it is")
                return _submit_fix_views(framed, notes, {}, lib=lib, name=name or (src_stem if sheet else None),
                                         refiner=refiner, detail=detail, game_faces=game_faces, texture=texture,
                                         texture_size=texture_size, keep_detail=keep_detail, seed=seed,
                                         paint_views=paint_views, drop_strays=drop_strays, description=description,
                                         qa=qa, draws=draws, mv_fov=mv_fov,
                                         extra={**CHK, "keep_views": ["front"], "leg_retry": bool(leg_retry),
                                                "pose_fixed": kind == "character", "drawn_legs": expected_legs,
                                                "shape_from_arg": "views"})
            rigid = prop
            anchor = None
            left_out_views: list = []            # drawings the checks took out of the build: nothing shows that side
            sf = shape_from
            if sf == "auto":                     # characters: one drawing decides the shape (5.38.0); props: all views
                sf = "views" if rigid or not is_character(description, expected_legs) else "anchor"
            if sf == "anchor":
                # The quality pass of 2026-12-07 (27 builds reviewed from 22 views each: none clean, 20 to rebuild):
                # a concept sheet's front, side and back are separate perspective renders that disagree (a tail in
                # three places, a prop on the visible flank of the side view, mid-stride legs), and Pixal3D's
                # multi-view rig averages them with no visibility test, so it builds both versions: two tails, six
                # legs, a briefcase on each flank. One anchor drawing now decides the shape (Pixal3D on one picture);
                # the other drawings paint and check the model. Four legs: the side (it shows the length, the legs
                # and the tail); upright: the front.
                legs_n = expected_legs if expected_legs is not None else texproject_expected(description, "leg")
                side_v = next((v for v in ("left", "right") if v in framed), None)
                anchor = side_v if (legs_n or 0) >= 4 and side_v else "front"
                if anchor_view == "front" or (anchor_view == "side" and side_v):
                    anchor = "front" if anchor_view == "front" else side_v
                if (legs_n or 0) >= 4 and not side_v and anchor_view != "three_quarter" and not anchor_image:
                    notes.append("no side drawing was found for a four-legged body: the model is built from the front "
                                 "drawing alone, which shows nothing of its length; give a side drawing if it comes "
                                 "out short")
                # wings: a bird drawn with its wings folded is built with them fused to its back, and no skeleton can
                # make those flap (5 of the 6 birds in the batch of 27). The front drawing is redrawn first with both
                # wings spread (FLUX 3 Klein; the sheet's "wings spread" drawing, when it has one, shows it the wings),
                # and that picture is the anchor
                wn = (expected_parts or {}).get("wings")
                if wn is None:
                    wn = texproject_expected(description, "wing")
                if wings == "drawn" and not _wings_open(framed["front"]):
                    notes.append("the wings were to be redrawn spread, but the redrawn front still shows them folded: "
                                 "look at front_view_png; the model's wings may be fused to the body")
                if (wings == "spread" or (wings == "auto" and (wn or 0) >= 2)) and anchor == "front" \
                        and not _wings_open(framed["front"]):
                    panel = _wings_panel(src if sheet else None, framed["front"], vdir, stem,
                                         studio.ocr_lines if studio else None)
                    about = f" It is {gen_text(description).rstrip('. ')}." if gen_text(description) else ""
                    notes.append("the wings are drawn folded, so the front drawing is redrawn first with both wings "
                                 "spread" + (" (the sheet's wings-spread drawing shows the wings)" if panel else "")
                                 + ": folded wings come out fused to the body and cannot flap. wings=\"as_drawn\" "
                                 "keeps them as drawn")
                    return _submit_fix_views(framed, notes, dict(fix_views or {}), lib=lib,
                                             name=name or (src_stem if sheet else None), refiner=refiner,
                                             detail=detail, game_faces=game_faces, texture=texture,
                                             texture_size=texture_size, keep_detail=keep_detail, seed=seed,
                                             paint_views=paint_views, drop_strays=drop_strays,
                                             description=description, qa=qa, mv_fov=mv_fov,
                                             draws={"front": WINGS_PROMPT.format(
                                                 about=about, second=WINGS_SECOND if panel else "")},
                                             source_refs=[panel] if panel else None,
                                             extra={**CHK, "leg_retry": bool(leg_retry), "pose_fixed": True,
                                                    "drawn_legs": expected_legs, "keep_views": [],
                                                    "check_views": False, "wings_arg": "drawn"})
                # three-quarter anchor: one drawing shows one side. From the side, the face and the width are the
                # shape model's guess (the Bear's glasses came out round, its body a quarter too narrow); from the
                # front, the back is (the King's tail came out as a loose lump beside him). A three-quarter view
                # shows the face, the flank and how the tail joins, and it is the view image-to-3D models are trained
                # on. FLUX 3 Klein draws it from every drawing of the sheet; the model is built from that picture.
                a_framed = None
                if anchor_image:
                    a_framed = sheetviews.frame_one(S._media(anchor_image, "image", "image"), vdir, f"{stem}_anchor")
                    anchor = "three_quarter"
                elif anchor_view == "three_quarter":
                    about = f" It is {gen_text(description).rstrip('. ')}." if gen_text(description) else ""
                    # the body plan from the drawings (5.38.3: the four-legged Bear came back standing up on two legs
                    # with arms, a different character to build)
                    if (legs_n or 0) >= 4:
                        about += (f" It is a four-legged animal and stands on all {legs_n} legs, the body level and "
                                  "horizontal as in the side image, never upright on its hind legs, no arms.")
                    elif legs_n == 2:
                        about += " It stands upright on its two legs as in the front image."
                    notes.append("the shape is built from a three-quarter view that FLUX 3 Klein draws first from the "
                                 f"sheet's {', '.join(framed)} drawing{'s' if len(framed) > 1 else ''} (it shows the "
                                 "face, the flank and the tail together); see anchor_view_png")
                    return _submit_fix_views(framed, notes, dict(fix_views or {}), lib=lib,
                                             name=name or (src_stem if sheet else None), refiner=refiner,
                                             detail=detail, game_faces=game_faces, texture=texture,
                                             texture_size=texture_size, keep_detail=keep_detail, seed=seed,
                                             paint_views=paint_views, drop_strays=drop_strays,
                                             description=description, qa=qa, mv_fov=mv_fov,
                                             draws={"anchor": Q3_PROMPT.format(
                                                 about=about, n="s" if len(framed) > 1 else "",
                                                 which=", ".join(_VIEW_WORD.get(v, v) for v in framed))},
                                             extra={**CHK, "leg_retry": bool(leg_retry), "pose_fixed": True,
                                                    "drawn_legs": expected_legs, "keep_views": [],
                                                    "check_views": False})
                if fix_pose and anchor not in ("front", "three_quarter"):
                    import legs as _legs                   # a mid-stride anchor gives a mid-stride model: redraw it
                    st_ = _legs.stance_check({anchor: framed[anchor]}, legs_n)
                    if st_:
                        fix_views = dict(fix_views or {})
                        fix_views[anchor] = ((fix_views[anchor].rstrip(". ") + ". Also: " + POSE_FIX)
                                             if fix_views.get(anchor) else POSE_FIX)
                        notes.append(_legs.describe(st_))
                if fix_views:                            # redraw first; the build that follows uses the anchor again
                    return _submit_fix_views(framed, notes, fix_views, lib=lib,
                                             name=name or (src_stem if sheet else None), refiner=refiner,
                                             detail=detail, game_faces=game_faces, texture=texture,
                                             texture_size=texture_size, keep_detail=keep_detail, seed=seed,
                                             paint_views=paint_views, drop_strays=drop_strays,
                                             description=description, qa=qa, mv_fov=mv_fov,
                                             extra={**CHK, "leg_retry": bool(leg_retry), "pose_fixed": True,
                                                    "drawn_legs": expected_legs, "keep_views": keep_views,
                                                    "check_views": False})
                model = anchor_model
                # 5.38.2: a character from one drawing is not refined unless asked. On the test builds the refiner's
                # relief broke small parts (the King's eyes into shards inside his monocle, the Bear's brows welded
                # onto his glasses as blocks); without it they came out clean and the build is minutes shorter
                used, refiner_notes = pick_refiner("none" if refiner == "auto" else refiner, False, detail)
                st = status(model, tex, used, detail)
                if not st["ready"] and not S.install_check_off():
                    raise ValueError(_not_ready(st))
                files, _ = pick_files(model, tex, used)
                local = framed["front"]
                inputs = {"image": local, **{f"view_{v}": framed[v] for v in ("left", "back", "right") if v in framed},
                          "shape_image": a_framed or framed[anchor]}
                views_png = sheetviews.strip(framed, vdir / f"{stem}_views.png")
                others = [v for v in framed if v != anchor]
                if a_framed:
                    notes.append(f"shape built from the three-quarter view alone ({_label(model, used).split(' + ')[0]} "
                                 f"on one picture); the {', '.join(others)} drawing{'s' if len(others) > 1 else ''} "
                                 "paint and check the model")
                else:
                    notes.append(f"shape built from the {anchor} drawing alone ({_label(model, used).split(' + ')[0]} on one "
                             "picture)" + (f"; the {', '.join(others)} drawing{'s' if len(others) > 1 else ''} paint"
                                           f"{'' if len(others) > 1 else 's'} and check" + ("" if len(others) > 1 else "s")
                                           + " the model but do not shape it" if others else "")
                             + '. shape_from="views" builds from every drawing as before')
            else:
                stance = None
                if fix_pose and not rigid and len(framed) > 1:
                    # a mid-stride side with a square front makes extra legs (round 4: 8 on every wolf): redraw the side
                    # in a neutral pose first
                    import legs as _legs
                    stance = _legs.stance_check(framed, texproject_expected(description, "leg"))
                    if stance:
                        fix_views = dict(fix_views or {})
                        sk = "side" if "side" in fix_views else stance["view"]
                        fix_views[sk] = (fix_views[sk].rstrip(". ") + ". Also: " + POSE_FIX) if fix_views.get(sk) else POSE_FIX
                        notes.append(_legs.describe(stance))
                vrep: dict = {}
                if check_views and len(framed) > 1:
                    drop, why = sheetviews.check_views(framed, rigid=rigid, same_scale=bool(sheet), report=vrep)
                    reason = dict(zip(drop, why))          # one note per view left out, in the same order
                    fixing = fix_views or {}
                    for v in drop:
                        if v in fixing or "all" in fixing or (v in ("left", "right") and "side" in fixing):
                            continue                       # being redrawn: the redraw decides
                        if v in keep_views:                # a real drawing among drawn ones is never left out (round 4)
                            notes.append(reason[v].split(", so the model")[0].split(": something")[0]
                                         + f"; the {v} drawing is kept anyway (it is a real drawing, the others were drawn)")
                            continue
                        framed.pop(v, None)
                        left_out_views.append(v)
                        notes.append(reason[v])
                if part_check and len(framed) > 1 and not rigid:
                    # named parts placed in each drawing (vision) and checked against the outlines in code: a part seen
                    # past the body (the bison's horns beside the hump from behind, a tail beside the body in front) or
                    # on the wrong side (the crow's glass) is left out or redrawn before building (MG-04)
                    try:
                        import partcheck
                        import producer as _pr
                        vis_ok = str(S.vision_status() if hasattr(S, "vision_status") else "").startswith("ok")
                        pc = partcheck.check_parts(framed, description, expected_parts,
                                                   llm=_pr._llm_json if vis_ok else None)
                        for v in pc.get("drop") or []:
                            if v != "front" and v not in keep_views and v not in (fix_views or {}):
                                if framed.pop(v, None):
                                    left_out_views.append(v)
                        if pc.get("redraw"):
                            fix_views = dict(fix_views or {})
                            for v, text in pc["redraw"].items():
                                if v not in framed:
                                    continue
                                k = "side" if v in ("left", "right") and "side" in fix_views else v
                                fix_views[k] = (fix_views[k].rstrip(". ") + ". Also: " + text) if fix_views.get(k) else text
                        notes += list(pc.get("notes") or [])
                    except Exception as exc:  # noqa: BLE001
                        log.warning("part check skipped: %s", exc)
                if vrep.get("scale") or vrep.get("notes"):
                    # a side drawn a little taller (a raised tail) is scaled to the front, not left out, and the views
                    # that are left are framed again together (5.38.0: the frame was set before views were dropped)
                    try:
                        framed = sheetviews.reframe(framed, vrep.get("scale"))
                        notes += [n for n in (vrep.get("notes") or []) if any(v in n for v in framed)]
                    except Exception as exc:  # noqa: BLE001
                        log.warning("reframing the views failed: %s", exc)
                if fix_views:
                    return _submit_fix_views(framed, notes, fix_views, lib=lib, name=name or (src_stem if sheet else None),
                                             refiner=refiner, detail=detail, game_faces=game_faces, texture=texture,
                                             texture_size=texture_size, keep_detail=keep_detail, seed=seed,
                                             paint_views=paint_views, drop_strays=drop_strays, description=description,
                                             qa=qa, mv_fov=mv_fov,
                                             extra={**CHK, "leg_retry": bool(leg_retry), "pose_fixed": bool(stance),
                                                    "left_out_views": left_out_views,
                                                    "drawn_legs": expected_legs if expected_legs is not None else
                                                    (stance["side"] if stance else None), "keep_views": keep_views})
                local = framed["front"]
                inputs = {"image": local, **{f"view_{v}": framed[v] for v in ("left", "back", "right") if v in framed}}
                if len(framed) == 1 and model == "pixal3d_mv":     # one drawing: the one-picture pipeline
                    model = "trellis2"
                    used, refiner_notes = pick_refiner(refiner, False, detail)
                    st = status(model, tex, used, detail)
                    if not st["ready"] and not S.install_check_off():
                        raise ValueError(_not_ready(st))
                    files, _ = pick_files(model, tex, used)
                views_png = sheetviews.strip(framed, vdir / f"{stem}_views.png")
                if len(framed) == 1:
                    notes.append("only the front view was found, so the model is built from one view")
            if anchor:
                CHK = {**CHK, "shape_from": "anchor", "shape_view": anchor}
                want = set(shape_views or ["auto"])
                # 5.66.0 "agree" (the parts route): every drawing shapes the model but one that disagrees with its
                # mirror partner. "auto" would also leave out the side drawing, which has no partner
                agree = "agree" in want
                if agree:
                    want = {"all"}
                auto = "auto" in want and not (want & {"front", "left", "right", "back", "side", "all"})
                if "none" in want or (auto and anchor == "three_quarter"):
                    want = set()
                elif auto:
                    # 5.38.5 default: the drawing from the other side of the anchor's pair (and, for a side
                    # anchor, both front and back), each only when its outline agrees with its mirror partner
                    want = {"front", "back"} if anchor in ("left", "right") else {
                        "front": {"back"}, "back": {"front"}}.get(anchor, set())
                if want and model == "trellis2":
                    import parts3d
                    if "all" in want:
                        want = {"front", "left", "right", "back"}
                    if "side" in want:
                        want |= {v for v in ("left", "right") if v in framed}
                    extra_v = [v for v in ("front", "left", "right", "back") if v in want and v in framed and v != anchor]
                    if (agree and anchor in ("left", "right") and "back" in extra_v and (expected_legs or 0) >= 4
                            and parts3d.has_tail(description, expected_parts)):
                        # 5.68.1: as for upright characters since 5.66.2. EL-RHINO's tail is tufted from the side and a
                        # short straight one from behind, and both were built
                        extra_v.remove("back")
                        notes.append("the back drawing paints and checks the model but does not shape it: the tail takes its "
                                     "shape from the side drawing alone, so that it is not built twice")
                    if extra_v:
                        import texproject
                        try:
                            # 5.66.1: a tail behind an upright body is no conflict; four legs always keep their front
                            kept, left_out, cnotes = texproject.shape_view_check(
                                framed, anchor, extra_v, need_check=auto,
                                tail=agree and anchor == "front" and parts3d.has_tail(description, expected_parts),
                                keep_front=anchor in ("left", "right") and (agree or (expected_legs or 0) >= 4))
                        except Exception as exc:  # noqa: BLE001
                            log.warning("drawing agreement check failed: %s", exc)
                            # a drawing that could not be checked does not shape the model by default
                            kept, left_out, cnotes = ([] if auto else extra_v), {}, [
                                f"the drawings could not be compared ({str(exc)[:60]})"]
                        notes += cnotes
                        for v, why in left_out.items():
                            if auto or agree:
                                notes.append(f"{why}: the {v} drawing paints and checks the model but does not shape it, "
                                             "so the part is not built twice"
                                             + (" (a strap or a buckle only the back shows is painted, not shaped)"
                                                if v == "back" else ""))
                            else:
                                notes.append(f"{why}; it shapes the model anyway because shape_views asked for it, "
                                             "so look for a part built twice")
                        if auto or agree:
                            extra_v = kept
                    if extra_v:
                        CHK = {**CHK, "shape_views": extra_v}
                        notes[:] = [x for x in notes if not str(x).startswith("shape built from the")]
                        notes.append(f"the {', '.join(extra_v)} drawing{'s' if len(extra_v) > 1 else ''} also "
                                     f"shape{'' if len(extra_v) > 1 else 's'} "
                                     f"the model, together with the {anchor} drawing (TRELLIS.2 conditioned on "
                                     f"{len(extra_v) + 1} drawings at once)")
                elif want and shape_views:
                    notes.append("shape_views works with TRELLIS.2 (anchor_model=\"trellis2\"); it was not used")
        else:
            local = S._media(image, "image", "image")
            inputs = {"image": local}
            views_png = None
        params = {"inputs": inputs, "model": model, "detail": detail, "game_faces": game_faces,
                  "texture": bool(texture) and bool(game_faces), "texture_size": int(texture_size),
                  "keep_detail": bool(keep_detail) or not game_faces, "keep_coarse": False,
                  "shape_resolution": int(shape_resolution), "steps": 25, "seed": S._seed(seed), "files": files,
                  "refiner": used, "refiner_arg": refiner, "refiner_forced": refiner in ("direct3d", "direct3d_native"),
                  "d3d_version": d3d_native_status(detail).get("version") if used == "direct3d_native" else None,
                  "d3d_precision": d3d_native_status(detail).get("precision") if used == "direct3d_native" else None,
                  "refiner_notes": refiner_notes, "drop_strays": bool(drop_strays), "description": description,
                  "qa": bool(qa), "mv_fov": mv_fov, "leg_retry": bool(leg_retry), "expected_legs": expected_legs,
                  **CHK}
        if multi:
            params.update(views_png=views_png, view_notes=notes, left_out_views=left_out_views, sheet=sheet, views=views, side_view=side_view,
                          paint_views=bool(paint_views))
        nm = S.slug(name or (src_stem if sheet else Path(local).stem.replace("_front", "")) + "_3d", "model3d")
        if prepare or shaded:
            # change_picture / shaded_render: "Edit and run again" refills them
            params.update(prepare=prepare, change_picture=prepare or None, shaded_render=shaded, image_ref=image)
            return S.submit(tool="generate_3d_model", workflow="mesh3d_prep", kind="model3d", library=lib, name=nm,
                            params=params, model_label="FLUX 3 Klein Edit + " + _label(model, used),
                            eta="about 11-26 minutes in all (1 minute for the picture, then 10-25 for the model)"
                            if used == "hi3d" else "about 20-35 minutes in all (1 minute for the picture, then the model)")
        wf = "mesh3d_d3d" if used in ("direct3d", "direct3d_native") else "mesh3d"
        measured = recent_minutes(wf, len(inputs) > 1)
        if measured:
            eta = measured + (LEG_RETRY_ETA if len(inputs) > 1 and leg_retry else "")
        elif used in ("direct3d", "direct3d_native"):
            eta = (f"about 30-60 minutes (Direct3D-V3 refines {len(inputs)} views one after another)"
                   if len(inputs) > 1 else "about 20-30 minutes")
        else:
            eta = "about 10-25 minutes" + (LEG_RETRY_ETA if len(inputs) > 1 and leg_retry else "")
        reply = S.submit(tool="generate_3d_model", workflow=wf,
                         kind="model3d", library=lib, name=nm, params=params, model_label=_label(model, used), eta=eta)
        notes = notes + refiner_notes
        return reply + ("\n" + "\n".join(notes) if notes else "")


_HEALTH_CACHE: dict = {"at": 0.0, "st": None}


def health(info: dict) -> None:
    """The /health line. Cached for a minute: the console and chat clients poll /health often."""
    import time
    try:
        if _HEALTH_CACHE["st"] is None or time.time() - _HEALTH_CACHE["at"] > 60:
            _HEALTH_CACHE.update(st=status(), d3d=d3d_status(), at=time.time())
        st = _HEALTH_CACHE["st"]
    except Exception as exc:  # noqa: BLE001
        info["3d_models"] = f"unknown ({type(exc).__name__})"
        return
    if st["ready"]:
        info["3d_models"] = "ok"
    else:
        bits = [f"{m['folder']}/{m['file']}" for m in st["missing_files"]] + st["notes"]
        info["3d_models"] = "not set up: " + "; ".join(bits)
    d = _HEALTH_CACHE.get("d3d")
    if d is not None:
        info["3d_refiner_direct3d"] = "ok" if d["ready"] else (
            f"not set up: {len(d['missing_files'])} files ({d['download_gb']:.1f} GB)"
            + ("; add-on nodes missing" if d["missing_nodes"] else ""))
