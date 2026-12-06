"""UltraTex: an optional paint stage for generate_3d_model (texture_model="ultratex"), for testing against Hi3D's paint.

UltraTex (SIGGRAPH Asia 2026, github.com/yiboz2001/UltraTex) repaints a finished mesh from one reference picture: the
mesh is rendered as six world-normal views (four sides, top, bottom), FLUX.2 Klein base 9B wearing the UltraTex LoRAs
turns those views plus the reference into six 1024 px texture views, and the views are baked onto the mesh's own UVs:
albedo in one pass, packed metallic/roughness in a second.

It is built into ComfyUI 0.46 and later (comfy_extras/nodes_ultratex.py plus the mesh nodes Render Mesh, Bake Texture
From Views and Apply Texture to Mesh), so no node pack is needed. The graph below follows ComfyUI's own template
"3d_ultratex_texture_3d_model" (comfyui-workflow-templates-json 0.1.151, shipped with ComfyUI 0.47.3) with two changes:
the mesh and camera come from Create Camera Info framing the mesh (the template takes them from a browser viewport,
which an API prompt has not got), and the reference is fitted to the mesh's front silhouette here (the template only
pads the picture to a square and cuts it out with BiRefNet), because the reference shares the front view's positions.

Licence: the weights (FLUX.2 Klein base 9B, the distillation LoRA, both UltraTex LoRAs, the UltraTex VAE, the empty
prompt embedding) are under the FLUX Non-Commercial License. There is no 4B / Apache-2.0 variant: the UltraTex LoRAs
exist for Klein 9B and FLUX.1-dev only (both non-commercial). With the server's COMMERCIAL_LIMITS off (the default:
the game is an in-house project that makes no money) it works in every library and the job notes say which weights were
used; with COMMERCIAL_LIMITS=on, commercial libraries are refused.

Hook for mesh3d: paint(client, jid, glb_path, front_png, out_glb, variant) after the shape is built. Needs the mesh to
have UVs (there is no unwrap step), which every GLB generate_3d_model saves has."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

S = None            # server module, set by register()
log = logging.getLogger("media-mcp")

REPO = "Comfy-Org/UltraTex"
# variant -> diffusion model file (both in Comfy-Org/UltraTex/diffusion_models)
UNETS = {"int8": "flux-2-klein-base-9b_int8_convrot.safetensors",     # 9.44 GB, the template's checkpoint
         "bf16": "flux-2-klein-base-9b_bf16.safetensors"}             # 18.16 GB: more than the 4060 Ti holds, offloads
DISTILL_LORA = "flux-2-klein-9b_distill_lora_avg_rank_345_bf16.safetensors"          # 1.96 GB, at 0.5 under albedo
ALBEDO_LORA = "ultratex_flux2_klein_9b_albedo_lora_bf16.safetensors"                 # 478 MB
MR_LORA = "ultratex_flux2_klein_9b_metallic_roughness_lora_bf16.safetensors"         # 478 MB, no distillation LoRA
EMPTY_PROMPT = "flux-2-klein-9b_empty_prompt.safetensors"                            # 25 MB, embeddings/
VAE = "ultratex_flux2_vae_fp32.safetensors"                                          # 336 MB
DISTILL_STRENGTH = 0.5

VIEW_RES = 1024          # rendered views and latents (the trained resolution; 6 views = a 2x3 grid of 1024 tiles)
TEXTURE_RES = 2048       # baked maps (the template bakes 4096; generate_3d_model's texture_size overrides)
ALBEDO_STEPS, ALBEDO_SEED = 4, 1
MR_STEPS, MR_SEED = 8, 4
SLA_KEEP = 20.0          # the template's sparse attention: SLA keeping 20 % of key blocks, from the first step
# UltraTex's camera: the mesh normalised to a unit-diameter bounding sphere, 1.67 away, 35.5 degree field of view
CAM_DISTANCE = 1.67
CAM_FOV = 35.5
MIN_FIT_IOU = 0.55       # reference silhouette vs the model's front silhouette, below this the result is flagged

NODES = ["Load3DAdvanced", "Get3DComponents", "CreateCameraInfo", "CreateCameraOrbit", "RenderMesh", "MaskToImage",
         "UltraTexConditioning", "ConditioningLoader", "BlockSparseAttention", "LoraLoaderModelOnly", "UNETLoader",
         "VAELoader", "EmptyFlux2LatentImage", "KSampler", "VAEDecode", "BakeTextureFromViews", "SplitImageChannels",
         "ApplyTextureToMesh", "SaveGLB", "LoadImage", "ImageToMask", "SaveImage"]
NEWER_NOTE = "UltraTex needs ComfyUI 0.46 or later (its nodes are built into ComfyUI from 0.46)"
LICENCE_NOTE = "UltraTex runs on FLUX.2 Klein 9B under the FLUX Non-Commercial License"


def files(variant: str = "int8") -> list[str]:
    """Model files UltraTex needs (all in requirements.SOURCES)."""
    return [UNETS.get(variant, UNETS["int8"]), DISTILL_LORA, ALBEDO_LORA, MR_LORA, EMPTY_PROMPT, VAE]


def check_library(library: str) -> str:
    """Refuses commercial libraries only when COMMERCIAL_LIMITS is on; returns the checked library name."""
    return S._check_library(library, personal_only=True)


def ready(variant: str = "int8") -> tuple[bool, str]:
    """(ready, why not): every UltraTex file installed and every node in ComfyUI. generate_3d_model's
    texture_model="auto" picks UltraTex only when this is true."""
    import sys
    rq = sys.modules.get("requirements")
    if rq is None:
        return False, "the model-file check (requirements.py) is not loaded"
    try:
        fs = files(variant)
        inst = rq._installed({rq.SOURCES[f][0] for f in fs})
        gone = [f for f in fs if not inst.get(rq.SOURCES[f][0], {}).get(f)]
    except Exception as exc:  # noqa: BLE001
        return False, f"could not check its files ({type(exc).__name__})"
    if gone:
        return False, f"{len(gone)} of its {len(fs)} model files are not installed"
    miss = missing_nodes()
    if miss:
        return False, NEWER_NOTE
    return True, ""


def missing_nodes() -> list[str]:
    m3 = __import__("sys").modules.get("mesh3d")
    return m3.missing_nodes_only(NODES) if m3 is not None else []


# ------------------------------------------------------------------ graphs

def _mesh_and_camera(n, glb_name: str) -> tuple:
    """Load the GLB, frame its front: (mesh link, front camera link). The front is +Z in the glTF frame, Y up, like
    Pixal3D's orbit and texproject; Create Camera Info's orbit yaw 0 sits on +Z."""
    n("1", "Load3DAdvanced", model_file=glb_name, viewport_state={}, width=VIEW_RES, height=VIEW_RES)
    n("2", "Get3DComponents", model_3d=["1", 0])
    n("3", "CreateCameraInfo", **{"mode": "orbit", "mode.yaw": 0.0, "mode.pitch": 0.0, "mode.distance": CAM_DISTANCE},
      target_x=0.0, target_y=0.0, target_z=0.0, roll=0.0, fov=CAM_FOV, zoom=1.0, camera_type="perspective",
      mesh=["2", 0])
    return ["2", 0], ["3", 0]


def build_frame(p: dict, prefix: str, names: dict) -> dict:
    """Step 1: the model's front silhouette as the UltraTex front camera sees it (white = model), to fit the
    reference to."""
    g: dict = {}

    def n(nid, cls, **inputs):
        g[nid] = {"class_type": cls, "inputs": inputs}

    mesh, cam = _mesh_and_camera(n, names["mesh"])
    n("4", "RenderMesh", mesh=mesh, mode="solid", width=VIEW_RES, height=VIEW_RES, background="#000000", camera_info=cam)
    n("5", "MaskToImage", mask=["4", 1])
    n("6", "SaveImage", images=["5", 0], filename_prefix=f"{prefix}_utframe")
    return g


def build(p: dict, prefix: str, names: dict) -> dict:
    """Step 2: the UltraTex paint. names: mesh (the GLB in ComfyUI's input folder), reference (RGB on white, fitted
    to the front silhouette), reference_mask (white = object). p: variant, texture_size, seed (optional)."""
    g: dict = {}

    def n(nid, cls, **inputs):
        g[nid] = {"class_type": cls, "inputs": inputs}

    variant = p.get("variant") or "int8"
    tex = int(p.get("texture_size") or TEXTURE_RES)
    seed = int(p.get("seed") or 0)
    mesh, cam = _mesh_and_camera(n, names["mesh"])

    # six views: front, then +90 degree steps (Create Camera Orbit), then top and bottom; world-normal renders on white
    n("10", "CreateCameraOrbit", camera_info=cam, count=4, yaw=360.0, pitch=0.0, poles="top and bottom")
    n("11", "RenderMesh", mesh=mesh, mode="world normal", width=VIEW_RES, height=VIEW_RES, background="#ffffff",
      camera_info=["10", 0])

    # reference: fitted here (see fit_reference), its own mask
    n("12", "LoadImage", image=names["reference"])
    n("13", "LoadImage", image=names["reference_mask"])
    n("14", "ImageToMask", image=["13", 0], channel="red")

    # model: Klein base 9B with SLA sparse attention; albedo = distillation LoRA 0.5 + albedo LoRA, MR = MR LoRA alone
    n("20", "UNETLoader", unet_name=UNETS.get(variant, UNETS["int8"]), weight_dtype="default")
    n("21", "BlockSparseAttention", model=["20", 0], **{"selection": "sla", "selection.keep_percent": SLA_KEEP},
      start_percent=0.0, end_percent=1.0, dense_blocks="", min_tokens=12288, extra_tokens=256,
      sink_conditioning="exact_kv_and_rows", verbose=False)
    n("22", "LoraLoaderModelOnly", model=["21", 0], lora_name=DISTILL_LORA, strength_model=DISTILL_STRENGTH)
    n("23", "LoraLoaderModelOnly", model=["22", 0], lora_name=ALBEDO_LORA, strength_model=1.0)
    n("24", "LoraLoaderModelOnly", model=["21", 0], lora_name=MR_LORA, strength_model=1.0)
    n("25", "ConditioningLoader", conditioning_name=EMPTY_PROMPT)
    n("26", "VAELoader", vae_name=VAE)
    n("27", "UltraTexConditioning", conditioning=["25", 0], vae=["26", 0], normals=["11", 0], masks=["11", 1],
      reference=["12", 0], reference_mask=["14", 0], extra_views="off")
    n("28", "EmptyFlux2LatentImage", width=VIEW_RES, height=VIEW_RES, batch_size=6)

    ks = dict(cfg=1.0, sampler_name="euler", scheduler="simple", denoise=1.0)
    n("30", "KSampler", model=["23", 0], positive=["27", 0], negative=["27", 0], latent_image=["28", 0],
      seed=ALBEDO_SEED + seed, steps=ALBEDO_STEPS, **ks)
    n("31", "VAEDecode", samples=["30", 0], vae=["26", 0])
    n("32", "BakeTextureFromViews", mesh=mesh, images=["31", 0], camera_info=["10", 0], resolution=tex,
      blend_exponent=4.0, fill_unseen=True)
    n("40", "KSampler", model=["24", 0], positive=["27", 0], negative=["27", 0], latent_image=["28", 0],
      seed=MR_SEED + seed, steps=MR_STEPS, **ks)
    n("41", "VAEDecode", samples=["40", 0], vae=["26", 0])
    n("42", "BakeTextureFromViews", mesh=mesh, images=["41", 0], camera_info=["10", 0], resolution=tex,
      blend_exponent=4.0, fill_unseen=True)
    n("43", "SplitImageChannels", image=["42", 0])          # glTF packing: green = roughness, blue = metallic

    n("50", "ApplyTextureToMesh", mesh=mesh, base_color=["32", 0], metallic=["43", 2], roughness=["43", 1])
    n("51", "SaveGLB", mesh=["50", 0], filename_prefix=f"{prefix}_ultratex")
    if p.get("keep_views"):
        n("52", "SaveImage", images=["31", 0], filename_prefix=f"{prefix}_utviews")
    return g


# ------------------------------------------------------------------ reference fitting

def _mask_of(img: Image.Image) -> np.ndarray:
    """Object mask of a framed view: its alpha when it has one, else everything unlike the background."""
    if img.mode in ("RGBA", "LA"):
        a = np.asarray(img.getchannel("A"))
        if a.min() < 128 <= a.max():
            return a >= 128
    import texproject
    return texproject._drawing_mask(np.asarray(img.convert("RGB")))


def _bbox(m: np.ndarray):
    ys, xs = np.nonzero(m)
    return (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1) if len(xs) else None


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def fit_reference(front_png, silhouette: np.ndarray, out_rgb: Path, out_mask: Path) -> dict:
    """Scale and place the front drawing on the model's front silhouette (same size along the model's longer side,
    same centre), on white, and its mask; mirrored when that matches the silhouette clearly better. Returns
    {iou, mirrored, note}."""
    img = Image.open(front_png)
    m = _mask_of(img)
    rgb = np.asarray(img.convert("RGB"))
    H, W = silhouette.shape
    fb, rb = _bbox(m), _bbox(silhouette)
    if fb is None or rb is None:
        raise RuntimeError("UltraTex: " + ("the front view has no drawing in it" if fb is None
                                           else "the model's front silhouette is empty"))
    fx0, fy0, fx1, fy1 = fb
    rx0, ry0, rx1, ry1 = rb
    rw, rh = rx1 - rx0, ry1 - ry0
    s = rh / (fy1 - fy0) if rh >= rw else rw / (fx1 - fx0)
    nw, nh = max(1, round((fx1 - fx0) * s)), max(1, round((fy1 - fy0) * s))
    crop = Image.fromarray(rgb[fy0:fy1, fx0:fx1]).resize((nw, nh), Image.LANCZOS)
    cmask = Image.fromarray((m[fy0:fy1, fx0:fx1] * 255).astype(np.uint8)).resize((nw, nh), Image.BILINEAR)
    ox, oy = round((rx0 + rx1) / 2 - nw / 2), round((ry0 + ry1) / 2 - nh / 2)

    def place(c_rgb, c_mask):
        canvas = Image.new("RGB", (W, H), (255, 255, 255))
        mk = Image.new("L", (W, H), 0)
        mk.paste(c_mask, (ox, oy))
        canvas.paste(c_rgb, (ox, oy), c_mask)
        return canvas, mk

    same = place(crop, cmask)
    flip = place(crop.transpose(Image.FLIP_LEFT_RIGHT), cmask.transpose(Image.FLIP_LEFT_RIGHT))
    iou_same = _iou(np.asarray(same[1]) >= 128, silhouette)
    iou_flip = _iou(np.asarray(flip[1]) >= 128, silhouette)
    mirrored = iou_flip > iou_same + 0.06
    canvas, mk = flip if mirrored else same
    iou = iou_flip if mirrored else iou_same
    canvas.save(out_rgb)
    mk.save(out_mask)
    note = None
    if mirrored:
        note = f"UltraTex: the front drawing was mirrored to match the model (outline match {iou:.2f} vs {iou_same:.2f})"
    if iou < MIN_FIT_IOU:
        note = ((note + "; ") if note else "UltraTex: ") + (
            f"the front drawing matches the model's front outline poorly ({iou:.2f}), so the paint may sit off its parts")
    return {"iou": round(iou, 3), "mirrored": mirrored, "note": note}


# ------------------------------------------------------------------ hook

def paint(client, jid: str, glb_path, front_png, out_glb, variant: str = "int8", texture_size: Optional[int] = None,
          seed: int = 0) -> dict:
    """Repaint glb_path with UltraTex from front_png (the framed front view) and save the result to out_glb.
    Two ComfyUI steps: the front silhouette, then the paint. Returns {glb, fit, model}. Raises when the nodes or the
    library don't allow it; the caller keeps the Hi3D paint then."""
    job = S._get(jid) or {}
    check_library(job.get("library") or "")
    miss = missing_nodes()
    if miss:
        raise RuntimeError(f"{NEWER_NOTE}; missing nodes: {', '.join(miss)}")
    glb_path, out_glb = Path(glb_path), Path(out_glb)
    work = out_glb.parent / f".ultratex_{jid[:8]}"
    work.mkdir(parents=True, exist_ok=True)
    prefix = f"mcp/{jid}/ut"
    try:
        mesh_name = S._comfy_upload(client, glb_path, f"mcp_{jid}_ut_mesh.glb", jid)

        S._update(jid, progress="UltraTex: framing the reference on the model's front")
        entry = S._comfy_exec(client, jid, "ultratex_frame", lambda: build_frame({}, prefix, {"mesh": mesh_name}))
        shots = S._outputs(entry, "images")
        if not shots:
            raise RuntimeError("UltraTex: ComfyUI saved no front silhouette")
        sil_png = S._take(shots[0], work / "silhouette.png")
        silhouette = np.asarray(Image.open(sil_png).convert("L")) >= 128
        fit = fit_reference(front_png, silhouette, work / "reference.png", work / "reference_mask.png")
        names = {"mesh": mesh_name,
                 "reference": S._comfy_upload(client, work / "reference.png", f"mcp_{jid}_ut_ref.png", jid),
                 "reference_mask": S._comfy_upload(client, work / "reference_mask.png", f"mcp_{jid}_ut_refmask.png", jid)}

        S._update(jid, progress="UltraTex: painting six views (albedo, then metal and roughness) and baking them")
        p = {"variant": variant, "texture_size": texture_size or TEXTURE_RES, "seed": seed}
        entry = S._comfy_exec(client, jid, "ultratex_paint", lambda: build(p, prefix, names))
        items = S._outputs(entry, "3d")
        if not items:
            raise RuntimeError("UltraTex: ComfyUI finished but saved no model")
        S._take(items[0], out_glb)
    finally:
        for f in work.glob("*"):
            f.unlink(missing_ok=True)
        try:
            work.rmdir()
        except OSError:
            pass
    return {"glb": str(out_glb), "fit": fit, "model": f"UltraTex (FLUX.2 Klein base 9B, {variant})"}


def register(server) -> None:
    global S
    S = server
    server.BUILDERS["ultratex"] = build
    server.BUILDERS["ultratex_frame"] = build_frame
