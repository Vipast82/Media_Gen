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
from pathlib import Path
from typing import Literal, Optional

import httpx

log = logging.getLogger("media-mcp.mesh3d")
S = None            # server module, set by register()

HF = "https://huggingface.co"
# role -> (folder, [accepted files, preferred first], file to download if none is there, repo, size GB)
FILES = {
    "birefnet": ("background_removal", ["birefnet.safetensors"], "Comfy-Org/BiRefNet", "background_removal/birefnet.safetensors", 0.44),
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
BAKE_SOURCE_FACES = 2_000_000       # the bakes read the detailed mesh; a 1536 one has 8-17M faces, so cap it first
MODEL_LABELS = {"trellis2": "TRELLIS.2 + Hi3D 1.0", "pixal3d": "Pixal3D + Hi3D 1.0",
                "pixal3d_mv": "Pixal3D multi-view + Hi3D 1.0"}


def _label(model: str, refiner: str) -> str:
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
REFINER_LABELS = {"hi3d": "Hi3D 1.0", "direct3d": "Direct3D-V3"}


def roles(model: str, texture: bool, refiner: str = "hi3d") -> list[str]:
    need = ["birefnet", model, "dino3", "shape_vae"] + (["hi3d", "dinov2", "clip_l"] if refiner != "direct3d" else [])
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


def status(model: str = "trellis2", texture: bool = True, refiner: str = "hi3d", detail: str = "1024") -> dict:
    _, missing = pick_files(model, texture, refiner)
    extra = tuple(MV_NODES) if model == "pixal3d_mv" else ()
    nodes = missing_nodes(extra) if refiner != "direct3d" else missing_nodes_only(CORE_NODES + list(extra))
    hi3d_missing = [n for n in nodes if n in HI3D_NODES]
    core_missing = [n for n in nodes if n not in HI3D_NODES]
    notes = []
    if hi3d_missing:
        notes.append(f"install the Hi3D custom nodes ({HI3D_NODES_REPO}) and restart ComfyUI")
    if core_missing:
        notes.append("update ComfyUI (missing core 3D nodes: " + ", ".join(core_missing) + ")")
    if refiner == "direct3d":
        d = d3d_status(detail)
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
    n("1", "LoadImage", image=names["image"])
    n("2", "LoadBackgroundRemovalModel", bg_removal_name=f["birefnet"])
    n("3", "RemoveBackground", bg_removal_model=["2", 0], image=["1", 0])
    n("4", "ImageCropToMask", images=["1", 0], masks=["3", 0], width=1024, height=1024, pad_factor=1.1, grow_mask=0, background="#000000")
    n("5", "CLIPVisionLoader", clip_name=f["dino3"])
    n("10", "UNETLoader", unet_name=f[p["model"]], weight_dtype="default")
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
        n("14", "Pixal3DMultiViewConditioning", clip_vision_model=["5", 0], fov=MV_FOV, **views)
    elif p["model"] == "pixal3d":
        n("11", "LoadMoGeModel", model_name=f["moge"])
        n("12", "MoGeInference", moge_model=["11", 0], image=["4", 0], resolution_level=9, fov_x_degrees=0.0, batch_size=4,
          force_projection=True, apply_mask=True, refine_steps=3)
        n("13", "MoGeGeometryToFOV", moge_geometry=["12", 0], axis="horizontal", unit="degrees")
        n("14", "Pixal3DConditioning", clip_vision_model=["5", 0], image=["4", 0], camera_angle_x=["13", 0])
    else:
        n("14", "Trellis2Conditioning", clip_vision_model=["5", 0], image=["4", 0])

    # coarse shape: structure, shape 512, upsample to the shape resolution
    n("20", "CFGOverride", model=["10", 0], cfg=1.0, start_percent=0.667, end_percent=1.0)
    n("21", "RescaleCFG", model=["20", 0], multiplier=0.7)
    n("22", "ModelSamplingSD3", model=["21", 0], shift=5.0)
    n("23", "EmptyTrellis2LatentStructure", batch_size=1)
    ks = dict(cfg=7.5, sampler_name="euler", denoise=1.0)
    n("24", "KSampler", model=["22", 0], positive=["14", 0], negative=["14", 1], latent_image=["23", 0],
      seed=seed, steps=12, scheduler="normal", **ks)
    n("25", "VAELoader", vae_name=f["shape_vae"])
    n("26", "VaeDecodeStructureTrellis2", samples=["24", 0], vae=["25", 0], resolution="32")
    n("27", "CFGOverride", model=["10", 0], cfg=1.0, start_percent=0.769, end_percent=1.0)
    n("28", "RescaleCFG", model=["27", 0], multiplier=0.5)
    n("29", "Trellis2ShapeStage", positive=["14", 0], negative=["14", 1], voxel=["26", 0])
    n("30", "KSampler", model=["28", 0], positive=["29", 0], negative=["29", 1], latent_image=["29", 2],
      seed=seed + 1, steps=20, scheduler="normal", **ks)
    n("31", "Trellis2UpsampleStage", positive=["29", 0], negative=["29", 1], shape_latent=["30", 0], vae=["25", 0],
      target_resolution=int(p["shape_resolution"]))
    n("32", "KSampler", model=["28", 0], positive=["31", 0], negative=["31", 1], latent_image=["31", 2],
      seed=seed + 1, steps=12, scheduler="simple", **ks)
    n("33", "VaeDecodeShapeTrellis", samples=["32", 0], vae=["25", 0])
    if p.get("keep_coarse"):
        n("34", "SaveGLB", mesh=["33", 0], filename_prefix=f"{prefix}_coarse")

    # two solid remeshes clean stair-steps and broken thin parts before Hi3D (AeroX's advice)
    remesh = {"resolution": 1024, "sign_mode": "solid", "sign_mode.fill": 20.0, "sign_mode.qef": False, "band": 1.0,
              "project_back": 0.0, "fix_poles": False, "smooth_iters": 0, "drop_small_components": 0.01,
              "precluster_max_verts": 20_000_000}
    n("35", "RemeshMesh", mesh=["33", 0], **remesh)
    n("36", "RemeshMesh", mesh=["35", 0], **remesh)

    if p.get("refiner") == "direct3d":
        # Direct3D-V3: the cascade 512 -> detail, front picture plus every drawn view (the multiview node turns the
        # voxel grid a quarter turn per view and blends the views per surface patch). The pictures go in with their
        # cut-out masks (white = object), so the node never needs its own BiRefNet. Its mesh comes back in its own
        # normalised frame and is fitted onto the coarse mesh's bounds, the frame the texture voxels and bakes use.
        n("90", "Direct3DV3ModelLoader", model=D3D_MODEL, precision="auto", offload="model", image_encoder="auto")
        refine = dict(direct3d_model=["90", 0], image=["1", 0], mask=["3", 0], coarse_mesh=["36", 0],
                      resolution=str(p["detail"]), start_from="512", seed=seed, steps=int(p.get("d3d_steps") or D3D_STEPS),
                      guidance_scale=D3D_GUIDANCE, target_faces=0, max_tokens=D3D_MAX_TOKENS, mc_threshold=-1.0)
        extra = {}
        for i, v in enumerate(("left", "back", "right")):
            if f"view_{v}" in names:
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
        n("43", "ImageCropToMask", images=["1", 0], masks=["3", 0], width=1024, height=1024, pad_factor=1.2, grow_mask=0, background="#ffffff")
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
        n("60", "DecimateMesh", mesh=mesh, target_face_count=BAKE_SOURCE_FACES, placement_mode="midpoint")
        high = ["60", 0]
        n("61", "DecimateMesh", mesh=mesh, target_face_count=int(p["game_faces"]), placement_mode="midpoint")
        n("62", "MeshSmoothNormals", mesh=["61", 0], crease_angle=180.0)
        n("63", "UnwrapMesh", mesh=["62", 0], segmenter="pec", resolution=tex, padding=1, weld_distance=0.0002)
        low = ["63", 0]
        n("64", "BakeNormalMapFromMesh", low_poly=low, high_poly=high, resolution=tex, cage_distance=0.05, ignore_backfaces=True)
        n("65", "BakeAmbientOcclusion", low_poly=low, high_poly=high, resolution=min(tex, 2048), samples=64,
          max_distance=0.71, strength=1.0, bias=0.01)
        if p.get("texture"):
            n("70", "VAELoader", vae_name=f["texture_vae"])
            n("71", "Trellis2TextureStage", positive=["31", 0], negative=["31", 1], shape_latent=["32", 0])
            n("72", "KSampler", model=["10", 0], positive=["71", 0], negative=["71", 1], latent_image=["71", 2],
              seed=seed + 2, steps=12, cfg=1.0, sampler_name="euler", scheduler="normal", denoise=1.0)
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
    return g


# ---------------------------------------------------------------- finishing

ROLE_ORDER = ("game", "detail", "coarse")


FLAT_RATIO = 0.12      # thinnest side under 12% of the largest: a relief, not a figure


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
    paint_note = None
    strays_note = None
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
    if main_role == "game" and p.get("model") == "pixal3d_mv" and p.get("texture") and p.get("paint_views", True):
        ins = p.get("inputs") or {}
        drawn = {"front": ins.get("image"), **{v: ins.get(f"view_{v}") for v in ("left", "back", "right")}}
        try:
            import texproject
            S._update(jid, progress="painting the colours from the drawings")
            glb_path = S._url_to_path(files["glb"])
            res = texproject.paint_from_views(glb_path, {k: v for k, v in drawn.items() if v})
            paint_note = res["note"]
            sizes["glb"] = Path(glb_path).stat().st_size
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s: painting from the drawings failed: %s", jid, exc)
            paint_note = (f"the colours could not be painted from the drawings ({type(exc).__name__}: "
                          f"{str(exc)[:160]}); the model keeps the texture model's colours")
    if p.get("views_png") and Path(p["views_png"]).is_file():          # the views the model was built from
        import shutil
        out = dest_dir / f"{base}_views.png"
        shutil.copyfile(p["views_png"], out)
        files["views_png"] = S._url(out)
        sizes["views_png"] = out.stat().st_size
    ordered = files
    for key, url in files.items():         # every file gets its record, so the Files page links each one to the job
        S._sidecar(S._url_to_path(url), job, part=key, faces_target=p.get("game_faces"), detail=p.get("detail"), sizes=sizes)
    warning = job.get("warning")
    flat = _flatness(S._url_to_path(next(iter(files.values()))))   # the main file comes first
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
    view_extra = []
    if pc and pc["stray"]:
        view_extra.append(f"{pc['stray']} small loose piece{'s' if pc['stray'] > 1 else ''} float"
                          f"{'' if pc['stray'] > 1 else 's'} apart from the model; delete "
                          f"{'them' if pc['stray'] > 1 else 'it'} in Blender or Studio if unwanted")
    notes = list(p.get("view_notes") or []) + list((S._get(jid) or {}).get("refiner_notes") or p.get("refiner_notes") or []) + view_extra
    if strays_note:
        notes.append(strays_note)
    if paint_note:
        notes.append(paint_note)
    S._update(jid, status="done", finished=S.now(), files=ordered, warning=warning, depth_ratio=flat,
              **({"notes": notes} if notes else {}))
    with httpx.Client(base_url=S.COMFY_URL, timeout=30) as c:    # TRELLIS.2 + Hi3D would otherwise stay in VRAM and RAM
        S._comfy_free(c)
    log.info("job %s done: %s (%s)", jid, base, ", ".join(ordered))


# ---------------------------------------------------------------- Direct3D-V3 run with a Hi3D fallback

def run_mesh3d_d3d(client, jid: str) -> None:
    """A Direct3D-V3 job runs like any ComfyUI job. If ComfyUI fails it (out of memory, a node error, a missing
    file), the same model is refined again with Hi3D when Hi3D is installed, and the notes say why."""
    try:
        return S.run_comfy_job(client, jid)
    except S.JobCancelled:
        raise
    except Exception as exc:  # noqa: BLE001
        job = S._get(jid) or {}
        if job.get("status") == "cancelled":
            raise S.JobCancelled()
        p = dict(job["params"])
        if p.get("refiner_forced"):
            raise
        hst = status(p["model"], bool(p.get("texture")), "hi3d", p.get("detail", "1024"))
        if not hst["ready"]:
            raise RuntimeError(f"Direct3D-V3 failed ({str(exc)[:300]}), and Hi3D isn't installed to fall back on") from exc
        log.warning("job %s: Direct3D-V3 failed (%s); refining with Hi3D", jid, exc)
        files, _ = pick_files(p["model"], bool(p.get("texture")), "hi3d")
        p.update(refiner="hi3d", files=files)
        note = (f"Direct3D-V3 failed ({str(exc)[:200]}), so the shape was refined with Hi3D from the front view "
                "instead; the back and sides follow Pixal3D's multi-view shape")
        S._update(jid, params=p, pending=None, progress="Direct3D-V3 failed: refining with Hi3D instead",
                  refiner_notes=[note], model=_label(p["model"], "hi3d"))
        with httpx.Client(base_url=S.COMFY_URL, timeout=30) as c:
            S._comfy_free(c)

        def graph():
            names = {k: S._comfy_upload(client, v, f"mcp_{jid}_{k}{Path(v).suffix.lower()}")
                     for k, v in (p.get("inputs") or {}).items()}
            return build_mesh3d(p, f"mcp/{jid}/model3d", names)
        entry = S._comfy_exec(client, jid, "hi3d", graph)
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
                 keep_detail=p["keep_detail"], seed=p["seed"], name=job["name"])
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
              warning=mjob.get("warning"), depth_ratio=mjob.get("depth_ratio"))
    log.info("job %s done: picture %s, 3D %s", jid, pic, mesh)


FIX_PROMPT = ("{change}. Keep everything else exactly the same: the same character or object seen from the same side "
              "({view} view), the same size and position in the frame, the same colours, materials and art style, and the "
              "same plain background. Change nothing else.")


def _submit_fix_views(framed: dict, notes: list, fixes: dict, *, lib, name, refiner, detail, game_faces, texture,
                      texture_size, keep_detail, seed, paint_views=True, drop_strays=True) -> str:
    """Queue a job that redraws the asked views (FLUX 3 Klein edit) and then builds the model from all views."""
    import shutil
    want = {}
    if "all" in fixes:
        fixes = {v: fixes["all"] for v in framed}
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
              "seed": S._seed(seed), "paint_views": bool(paint_views), "drop_strays": bool(drop_strays)}
    return S.submit(tool="generate_3d_model", workflow="mesh3d_fix", kind="model3d", library=lib, name=nm,
                    params=params, model_label="FLUX 3 Klein Edit + Pixal3D multi-view",
                    eta=f"about {len(want)} minute{'s' if len(want) > 1 else ''} for the redrawn view"
                        f"{'s' if len(want) > 1 else ''}, then the model (10-60 minutes)")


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
    steps = len(p["fixes"]) + 1
    for i, (v, change) in enumerate(p["fixes"].items(), start=1):
        S._update(jid, progress=f"step {i} of {steps}: redrawing the {v} view (FLUX 3 Klein)")
        cj = child(f"fix_{v}", "edit_image", prompt=FIX_PROMPT.format(change=change.rstrip(". "), view=v),
                   images=[views[v]], library=job["library"], aspect_ratio="1:1", megapixels=1.0, seed=p["seed"],
                   name=f"{job['name']}_{v}_fixed")
        cjob = S.run_child(client, cj, f"redrawing the {v} view")
        if (S._get(jid) or {}).get("status") == "cancelled":
            raise S.JobCancelled()
        views[v] = cj
        png = (cjob.get("files") or {}).get("png")
        if png:
            fixed_files[f"{v}_fixed_png"] = png
    S._update(jid, progress=f"step {steps} of {steps}: building the 3D model from the views")
    mesh = child("mesh", "generate_3d_model", views=views, library=job["library"], refiner=p.get("refiner_arg") or "auto",
                 detail=p["detail"], game_faces=p["game_faces"], texture=p["texture"], texture_size=p["texture_size"],
                 keep_detail=p["keep_detail"], seed=p["seed"], name=job["name"], paint_views=p.get("paint_views", True),
                 drop_strays=p.get("drop_strays", True))
    mjob = S.run_child(client, mesh, "the 3D step")
    files = dict(mjob.get("files") or {})
    files.update(fixed_files)
    notes = list(p.get("view_notes") or []) + [
        f"the {v} view was redrawn first: \"{c[:160]}\" (see {v}_fixed_png)" for v, c in p["fixes"].items()]
    notes += [n for n in (mjob.get("notes") or []) if not n.startswith("views given")]
    S._update(jid, status="done", finished=S.now(), progress=None, files=files, notes=notes, prod=prod,
              warning=mjob.get("warning"), depth_ratio=mjob.get("depth_ratio"), model=mjob.get("model"))
    log.info("job %s done: fixed %s, 3D %s", jid, ", ".join(p["fixes"]), mesh)


def pick_refiner(refiner: str, multi: bool, detail: str) -> tuple[str, list[str]]:
    """(refiner to use, notes). auto: Direct3D-V3 for several views when it is installed, else Hi3D (with a note
    saying what Direct3D-V3 still needs). An explicit choice is used as given (status() refuses it if not installed)."""
    if refiner in ("hi3d", "direct3d"):
        return refiner, []
    if not multi:
        return "hi3d", []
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
"auto" (default), "faces_left" or "faces_right".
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
refiner: what adds the fine detail. "auto" (default): Direct3D-V3 for a sheet or views when it is installed (it
refines the back and sides from their own drawings; about 35-60 minutes for four views), Hi3D otherwise. "hi3d":
Hi3D 1.0 from the front picture (10-25 minutes). "direct3d": Direct3D-V3 for any input (one picture: front only).
If a Direct3D-V3 run fails, the model is refined with Hi3D instead and the notes say why.
detail: refinement grid "512", "1024" (default) or "1536" (8-17 million faces, very large file, slow).
game_faces: triangle budget of the textured game version (default 20000; 0 = no game version, detailed mesh only).
texture: true (default) bakes colours from the picture; false gives a grey model with normal and AO maps.
texture_size: 1024, 2048 or 4096 (default 1024 in the game library: Roblox uses PBR maps at up to 1024x1024; 2048
elsewhere). For Roblox, keep game_faces at or under 20000 (the MeshPart limit; 2000-10000 is comfortable for props);
import the .glb with Roblox Studio's 3D Importer. keep_detail: also save the detailed (untextured) mesh (default true).
change_picture: optional instruction to change the picture first (FLUX 3 Klein edits it, then the model is built from
the edited picture), e.g. "exactly one tail, standing straight, arms slightly away from the body". The 3D models only
see the picture, so this is how to fix extra limbs, crossed legs or a busy background. The changed picture is kept.
shaded_render: true redraws the picture first as a shaded 3D-style render (three-quarter view, soft studio light,
same design and colours). Use it for flat cartoons, line art, logos and pixel art: from an unshaded picture the
model comes out as a flat relief. Works alone or with change_picture. A finished model that came out flat says so in
its warning.
Takes about 10-25 minutes on a 16 GB card with Hi3D, 35-60 with Direct3D-V3 and four views. Files: <name>.glb
(game version), <name>_detail.glb.
"""+"{LIBRARY_NOTE}\nseed, name: optional.\n\n{MEDIA_NOTE}\n\n{REMOTE_NOTE}"


def register(server) -> None:
    global S
    S = server
    mcp = S.mcp
    S.BUILDERS["mesh3d"] = build_mesh3d
    S.FINISHERS["model3d"] = finish_mesh3d
    S.RUN_TIMEOUTS["mesh3d"] = max(S.JOB_TIMEOUT, 5400)
    S.BUILDERS["mesh3d_d3d"] = build_mesh3d
    S.RUN_TIMEOUTS["mesh3d_d3d"] = max(S.JOB_TIMEOUT, 4 * 3600)     # four views at 1024: about 40-60 minutes
    S.LOCAL_RUNNERS["mesh3d_d3d"] = run_mesh3d_d3d
    S.LOCAL_RUNNERS["mesh3d_prep"] = run_mesh3d_prep
    S.LOCAL_RUNNERS["mesh3d_fix"] = run_mesh3d_fix
    S.RUN_TIMEOUTS["mesh3d_fix"] = max(S.JOB_TIMEOUT, 5 * 3600)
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
        fix_views: Optional[dict[str, str]] = None,
        paint_views: bool = True,
        drop_strays: bool = True,
        model: Literal["trellis2", "pixal3d"] = "trellis2",
        refiner: Literal["auto", "hi3d", "direct3d"] = "auto",
        detail: Literal["512", "1024", "1536"] = "1024",
        game_faces: int = 20000,
        texture: bool = True,
        texture_size: Optional[Literal[1024, 2048, 4096]] = None,
        keep_detail: bool = True,
        change_picture: Optional[str] = None,
        shaded_render: bool = False,
        seed: Optional[int] = None,
        name: Optional[str] = None,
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
            if "all" in fix_views and len(fix_views) > 1:
                raise ValueError('fix_views: "all" redraws every view with one change; give it alone')
            for k, v in fix_views.items():
                S._check_text(f"fix_views.{k}", v, 800)
        if refiner not in ("auto", "hi3d", "direct3d"):
            raise ValueError("refiner must be auto, hi3d or direct3d")
        tex = bool(texture) and bool(game_faces)
        used, refiner_notes = pick_refiner(refiner, multi, detail)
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
                stem0 = __import__("re").sub(r"^[0-9a-f]{8}_", "", Path(src).stem)
                part = S.slug(f"{name or stem0}_{o['title'] or i + 1}", "model3d")[:60]
                replies.append(f"object {i + 1} ({o['title'] or 'untitled'}):\n" + generate_3d_model(
                    library=lib, sheet=sheet, side_view=side_view, object=str(i + 1), skip_views=skip_views, model=model,
                    refiner=refiner, detail=detail,
                    game_faces=game_faces, texture=texture, texture_size=texture_size, keep_detail=keep_detail,
                    paint_views=paint_views, drop_strays=drop_strays, seed=seed, name=part))
            return f"{len(objs)} objects on the sheet, one job each:\n\n" + "\n\n".join(replies)
        if multi:
            import sheetviews
            studio = __import__("sys").modules.get("studio")
            stem = "mv_" + __import__("uuid").uuid4().hex[:8]
            vdir = S.UPLOAD_DIR / "views"            # the framed views: inputs, not uploads to list
            vdir.mkdir(parents=True, exist_ok=True)
            if sheet:
                src = S._media(sheet, "image", "sheet")
                src_stem = __import__("re").sub(r"^[0-9a-f]{8}_", "", Path(src).stem)     # not the upload's prefix
                skip = tuple(v for v in (skip_views or []) if v in ("back", "side", "left", "right"))
                framed, notes = sheetviews.from_sheet(src, vdir, stem, side_view,
                                                      ocr=studio.ocr_lines if studio else None, obj=object, skip=skip)
            else:
                pics = {v: S._media(ref, "image", f"views.{v}") for v, ref in views.items()}
                framed, notes = sheetviews.from_pictures(pics, vdir, stem)
            if fix_views:
                return _submit_fix_views(framed, notes, fix_views, lib=lib, name=name or (src_stem if sheet else None),
                                         refiner=refiner, detail=detail, game_faces=game_faces, texture=texture,
                                         texture_size=texture_size, keep_detail=keep_detail, seed=seed,
                                         paint_views=paint_views, drop_strays=drop_strays)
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
        else:
            local = S._media(image, "image", "image")
            inputs = {"image": local}
            views_png = None
        params = {"inputs": inputs, "model": model, "detail": detail, "game_faces": game_faces,
                  "texture": bool(texture) and bool(game_faces), "texture_size": int(texture_size),
                  "keep_detail": bool(keep_detail) or not game_faces, "keep_coarse": False,
                  "shape_resolution": 1024, "steps": 25, "seed": S._seed(seed), "files": files,
                  "refiner": used, "refiner_arg": refiner, "refiner_forced": refiner == "direct3d",
                  "refiner_notes": refiner_notes, "drop_strays": bool(drop_strays)}
        if multi:
            params.update(views_png=views_png, view_notes=notes, sheet=sheet, views=views, side_view=side_view,
                          paint_views=bool(paint_views))
        nm = S.slug(name or (src_stem if sheet else Path(local).stem.replace("_front", "")) + "_3d", "model3d")
        if prepare or shaded:
            # change_picture / shaded_render: "Edit and run again" refills them
            params.update(prepare=prepare, change_picture=prepare or None, shaded_render=shaded, image_ref=image)
            return S.submit(tool="generate_3d_model", workflow="mesh3d_prep", kind="model3d", library=lib, name=nm,
                            params=params, model_label="FLUX 3 Klein Edit + " + _label(model, used),
                            eta="about 11-26 minutes in all (1 minute for the picture, then 10-25 for the model)"
                            if used == "hi3d" else "about 20-35 minutes in all (1 minute for the picture, then the model)")
        if used == "direct3d":
            eta = (f"about 30-60 minutes (Direct3D-V3 refines {len(inputs)} views one after another)"
                   if len(inputs) > 1 else "about 20-30 minutes")
        else:
            eta = "about 10-25 minutes"
        reply = S.submit(tool="generate_3d_model", workflow="mesh3d_d3d" if used == "direct3d" else "mesh3d",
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
