"""UltraTex: an optional paint stage for generate_3d_model (texture_model="ultratex"), for testing against Hi3D's paint.

UltraTex (SIGGRAPH Asia 2026, github.com/yiboz2001/UltraTex) repaints a finished mesh from one reference picture: the
mesh is rendered as six world-normal views (four sides, top, bottom), FLUX.2 Klein base 9B wearing the UltraTex LoRAs
turns those views plus the reference into six 1024 px texture views, and the views are baked onto the mesh's own UVs.

Two things differ from ComfyUI's template since 5.38.0 (the 2026-12-07 quality pass, 27 builds reviewed):
- colour only. The template's second pass (the metallic/roughness LoRA) painted mirror-chrome eyes and patches on ten
  of the 27 stylised models; the models are matte cartoon surfaces, so the pass is left out and the material is set
  to non-metal (texproject.make_matte). It also halves the paint time.
- more references. UltraTex Conditioning takes the object seen from the other views as well (extra_views): the side
  and back drawings, each fitted to the model's silhouette from that side, go in when they match it. With the front
  drawing alone UltraTex invented decoration on every side it was not shown (number plates, logos, panels, ghost
  copies of props).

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
import re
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
MR_LORA = "ultratex_flux2_klein_9b_metallic_roughness_lora_bf16.safetensors"         # 478 MB; not used since 5.38.0
EMPTY_PROMPT = "flux-2-klein-9b_empty_prompt.safetensors"                            # 25 MB, embeddings/
VAE = "ultratex_flux2_vae_fp32.safetensors"                                          # 336 MB
DISTILL_STRENGTH = 0.5

VIEW_RES = 1024          # rendered views and latents (the trained resolution; 6 views = a 2x3 grid of 1024 tiles)
TEXTURE_RES = 2048       # baked maps (the template bakes 4096; generate_3d_model's texture_size overrides)
ALBEDO_STEPS, ALBEDO_SEED = 4, 1
BLEND_EXP = 8.0          # cos^n view weights in the bake. The template's 4 blended two views into one eye on 3 of 8
                         # models looked at (two irises, two highlights a third of an eye apart); at 8 the most
                         # head-on view decides each texel
BAKE_OVER = 2            # the views are baked at this many times the game map's size (up to 4096), and the map is
                         # reduced once after the hybrid: smooth edges on islands that sit at an angle to the grid
SLA_KEEP = 20.0          # the template's sparse attention: SLA keeping 20 % of key blocks, from the first step
# UltraTex's camera: the mesh normalised to a unit-diameter bounding sphere, 1.67 away, 35.5 degree field of view
CAM_DISTANCE = 1.67
CAM_FOV = 35.5
PASS2_DENOISE = 0.6      # ultratex_pass2: the 45-degree views are repainted from the first pass's renders
PASS2_KEEP = 0.75        # ... and replace the first bake only where it saw the surface less head-on than this
MIN_FIT_IOU = 0.55       # reference silhouette vs the model's front silhouette, below this the result is flagged
EXTRA_MIN_IOU = 0.62     # a side or back drawing goes in as an extra reference only when it matches the model this well
# UltraTex's view names (orbit order: front, then +90 degree steps) -> the drawing that shows that side. Its "right"
# camera stands at +X and so sees the model's LEFT side (texproject's "left" view), its "left" camera the right side.
ORBIT = ["front", "right", "back", "left"]
DRAWING_FOR = {"right": "left", "back": "back", "left": "right"}

NODES = ["Load3DAdvanced", "Get3DComponents", "CreateCameraInfo", "CreateCameraOrbit", "RenderMesh", "MaskToImage",
         "UltraTexConditioning", "ConditioningLoader", "BlockSparseAttention", "LoraLoaderModelOnly", "UNETLoader",
         "VAELoader", "EmptyFlux2LatentImage", "KSampler", "VAEDecode", "BakeTextureFromViews",
         "ApplyTextureToMesh", "SaveGLB", "LoadImage", "ImageToMask", "SaveImage"]
PASS2_NODES = ["ImageFromBatch", "VAEEncode", "ThresholdMask", "InvertMask", "MaskComposite", "ImageCompositeMasked"]
NEWER_NOTE = "UltraTex needs ComfyUI 0.46 or later (its nodes are built into ComfyUI from 0.46)"
LICENCE_NOTE = "UltraTex runs on FLUX.2 Klein 9B under the FLUX Non-Commercial License"


def files(variant: str = "int8") -> list[str]:
    """Model files UltraTex needs (all in requirements.SOURCES)."""
    return [UNETS.get(variant, UNETS["int8"]), DISTILL_LORA, ALBEDO_LORA, EMPTY_PROMPT, VAE]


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
    """Step 1: the model's silhouettes as UltraTex's four side cameras see it (white = model; ORBIT order: front,
    +X, back, -X), to fit the drawings to."""
    g: dict = {}

    def n(nid, cls, **inputs):
        g[nid] = {"class_type": cls, "inputs": inputs}

    mesh, cam = _mesh_and_camera(n, names["mesh"])
    n("7", "CreateCameraOrbit", camera_info=cam, count=4, yaw=360.0, pitch=0.0, poles="none")
    n("4", "RenderMesh", mesh=mesh, mode="solid", width=VIEW_RES, height=VIEW_RES, background="#000000",
      camera_info=["7", 0])
    n("5", "MaskToImage", mask=["4", 1])
    n("6", "SaveImage", images=["5", 0], filename_prefix=f"{prefix}_utframe")
    return g


def build(p: dict, prefix: str, names: dict) -> dict:
    """Step 2: the UltraTex paint (colour only). names: mesh (the GLB in ComfyUI's input folder), reference (RGB on
    white, fitted to the front silhouette), reference_mask (white = object), and optionally extra: {UltraTex view
    name ("right", "back", "left"): fitted picture}. p: variant, texture_size, seed (optional)."""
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

    extra = {k: v for k, v in (names.get("extra") or {}).items() if k in DRAWING_FOR and v}
    for i, (k, v) in enumerate(sorted(extra.items())):
        n(f"15{i}", "LoadImage", image=v)
        extra[k] = [f"15{i}", 0]

    # model: Klein base 9B with SLA sparse attention; albedo = distillation LoRA 0.5 + albedo LoRA
    n("20", "UNETLoader", unet_name=UNETS.get(variant, UNETS["int8"]), weight_dtype="default")
    n("21", "BlockSparseAttention", model=["20", 0], **{"selection": "sla", "selection.keep_percent": SLA_KEEP},
      start_percent=0.0, end_percent=1.0, dense_blocks="", min_tokens=12288, extra_tokens=256,
      sink_conditioning="exact_kv_and_rows", verbose=False)
    n("22", "LoraLoaderModelOnly", model=["21", 0], lora_name=DISTILL_LORA, strength_model=DISTILL_STRENGTH)
    n("23", "LoraLoaderModelOnly", model=["22", 0], lora_name=ALBEDO_LORA, strength_model=1.0)
    n("25", "ConditioningLoader", conditioning_name=EMPTY_PROMPT)
    n("26", "VAELoader", vae_name=VAE)
    n("27", "UltraTexConditioning", conditioning=["25", 0], vae=["26", 0], normals=["11", 0], masks=["11", 1],
      reference=["12", 0], reference_mask=["14", 0],
      **({"extra_views": "on", **{f"extra_views.{k}": v for k, v in extra.items()}} if extra else {"extra_views": "off"}))
    n("28", "EmptyFlux2LatentImage", width=VIEW_RES, height=VIEW_RES, batch_size=6)

    ks = dict(cfg=1.0, sampler_name="euler", scheduler="simple", denoise=1.0)
    n("30", "KSampler", model=["23", 0], positive=["27", 0], negative=["27", 0], latent_image=["28", 0],
      seed=ALBEDO_SEED + seed, steps=ALBEDO_STEPS, **ks)
    n("31", "VAEDecode", samples=["30", 0], vae=["26", 0])
    n("32", "BakeTextureFromViews", mesh=mesh, images=["31", 0], camera_info=["10", 0], resolution=tex,
      blend_exponent=BLEND_EXP, fill_unseen=True)
    colour = ["32", 0]
    if p.get("pass2"):
        colour = _pass2(n, p, mesh, seed, tex)
    # colour only: no metallic/roughness pass (see the module docstring); paint() sets the material to non-metal
    n("50", "ApplyTextureToMesh", mesh=mesh, base_color=colour)
    n("51", "SaveGLB", mesh=["50", 0], filename_prefix=f"{prefix}_ultratex")
    if p.get("keep_views"):
        n("52", "SaveImage", images=["31", 0], filename_prefix=f"{prefix}_utviews")
    return g


def _pass2(n, p: dict, mesh: list, seed: int, tex: int) -> list:
    """5.47.0, ultratex_pass2: PixelArtistry's "Advanced" second pass. The first pass's paint is rendered from four
    cameras 45 degrees round from the first four, UltraTex repaints those views from the renders (denoise 0.6, each
    render its own view's reference), and the result replaces the first bake only where the first pass saw the
    surface at a slant (confidence under PASS2_KEEP) and the new views see it better. Their measure: camera coverage
    86 % -> 93 %. Returns the colour-map link."""
    n("40", "ApplyTextureToMesh", mesh=mesh, base_color=["32", 0])
    n("41", "CreateCameraInfo", **{"mode": "orbit", "mode.yaw": 45.0, "mode.pitch": 0.0, "mode.distance": CAM_DISTANCE},
      target_x=0.0, target_y=0.0, target_z=0.0, roll=0.0, fov=CAM_FOV, zoom=1.0, camera_type="perspective",
      mesh=["40", 0])
    n("42", "CreateCameraOrbit", camera_info=["41", 0], count=4, yaw=360.0, pitch=0.0, poles="none")
    n("43", "RenderMesh", mesh=["40", 0], mode="world normal", width=VIEW_RES, height=VIEW_RES, background="#ffffff",
      camera_info=["42", 0])
    n("44", "RenderMesh", mesh=["40", 0], mode="texture", width=VIEW_RES, height=VIEW_RES, background="#ffffff",
      camera_info=["42", 0])
    for i in range(4):
        n(f"45{i}", "ImageFromBatch", image=["44", 0], batch_index=i, length=1)
    n("46", "UltraTexConditioning", conditioning=["25", 0], vae=["26", 0], normals=["43", 0], masks=["43", 1],
      reference=["450", 0], **{"extra_views": "on", "extra_views.right": ["451", 0], "extra_views.back": ["452", 0],
                               "extra_views.left": ["453", 0]})
    n("47", "VAEEncode", pixels=["44", 0], vae=["26", 0])
    n("48", "KSampler", model=["23", 0], positive=["46", 0], negative=["46", 0], latent_image=["47", 0],
      seed=ALBEDO_SEED + seed + 7, steps=ALBEDO_STEPS, cfg=1.0, sampler_name="euler", scheduler="simple",
      denoise=PASS2_DENOISE)
    n("49", "VAEDecode", samples=["48", 0], vae=["26", 0])
    n("55", "BakeTextureFromViews", mesh=["40", 0], images=["49", 0], camera_info=["42", 0], resolution=tex,
      blend_exponent=BLEND_EXP, fill_unseen=False)
    # where the first pass saw the surface at a slant and the 45-degree views see it better
    n("56", "ThresholdMask", mask=["32", 1], value=PASS2_KEEP)
    n("57", "InvertMask", mask=["56", 0])
    n("58", "MaskComposite", destination=["55", 1], source=["32", 1], x=0, y=0, operation="subtract")
    n("59", "ThresholdMask", mask=["58", 0], value=0.05)
    n("60", "MaskComposite", destination=["57", 0], source=["59", 0], x=0, y=0, operation="multiply")
    n("61", "ImageCompositeMasked", destination=["32", 0], source=["55", 0], x=0, y=0, resize_source=False,
      mask=["60", 0])
    return ["61", 0]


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


def fit_reference(front_png, silhouette: np.ndarray, out_rgb: Path, out_mask: Path, what: str = "front",
                  allow_mirror: bool = True, stretch: float = 0.0) -> dict:
    """Scale and place a drawing on the model's silhouette from the same side (same size along the model's longer
    side, same centre), on white, and its mask. The front drawing is mirrored when that matches the silhouette
    clearly better (allow_mirror); a side or back drawing never is, a mirrored one shows the other side.
    stretch: how far (0.15 = 15 %) the drawing may be scaled differently across than up to meet the silhouette's box,
    for side and back drawings whose proportions differ a little from the model's. Returns {iou, mirrored,
    iou_mirrored, note}."""
    img = Image.open(front_png)
    m = _mask_of(img)
    rgb = np.asarray(img.convert("RGB"))
    H, W = silhouette.shape
    fb, rb = _bbox(m), _bbox(silhouette)
    if fb is None or rb is None:
        raise RuntimeError("UltraTex: " + (f"the {what} view has no drawing in it" if fb is None
                                           else f"the model's {what} silhouette is empty"))
    fx0, fy0, fx1, fy1 = fb
    rx0, ry0, rx1, ry1 = rb
    rw, rh = rx1 - rx0, ry1 - ry0
    s = rh / (fy1 - fy0) if rh >= rw else rw / (fx1 - fx0)
    sx = sy = s
    if stretch > 0:                                  # meet the box on the other axis too, within the limit
        if rh >= rw:
            sx = float(np.clip(rw / (fx1 - fx0), s * (1 - stretch), s * (1 + stretch)))
        else:
            sy = float(np.clip(rh / (fy1 - fy0), s * (1 - stretch), s * (1 + stretch)))
    nw, nh = max(1, round((fx1 - fx0) * sx)), max(1, round((fy1 - fy0) * sy))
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
    mirrored = allow_mirror and iou_flip > iou_same + 0.06
    canvas, mk = flip if mirrored else same
    iou = iou_flip if mirrored else iou_same
    canvas.save(out_rgb)
    mk.save(out_mask)
    note = None
    if mirrored:
        note = (f"UltraTex: the {what} drawing was mirrored to match the model (outline match {iou:.2f} vs "
                f"{iou_same:.2f})")
    if iou < MIN_FIT_IOU:
        note = ((note + "; ") if note else "UltraTex: ") + (
            f"the {what} drawing matches the model's {what} outline poorly ({iou:.2f}), so the paint may sit off its "
            "parts")
    return {"iou": round(iou, 3), "mirrored": mirrored, "iou_mirrored": round(iou_flip, 3), "note": note}


def fit_extras(views: dict, silhouettes: dict, work: Path, top_sym: Optional[float] = None,
               one_sided: Optional[str] = None) -> tuple:
    """Fit the side and back drawings to the model's silhouettes. views: {"left"/"back"/"right": png} (the model's
    own sides); silhouettes: {UltraTex view name: mask}. A drawing goes in when it matches its silhouette
    (EXTRA_MIN_IOU) and does not match clearly better mirrored (then it is drawn facing the other way and would
    put that side's props on this one). -> ({UltraTex view name: fitted png path}, {drawing: iou}, [notes])."""
    fitted, ious, notes = {}, {}, []
    for ut_name, drawing in DRAWING_FOR.items():
        src, sil = views.get(drawing), silhouettes.get(ut_name)
        if not src or sil is None or not Path(src).is_file():
            continue
        try:
            out = work / f"extra_{ut_name}.png"
            f = fit_reference(src, sil, out, work / f"extra_{ut_name}_mask.png", what=drawing, allow_mirror=False,
                              stretch=0.15)
        except Exception as exc:  # noqa: BLE001
            notes.append(f"the {drawing} drawing could not be fitted ({str(exc)[:80]})")
            continue
        ious[drawing] = f["iou"]
        if f["iou_mirrored"] > f["iou"] + 0.08:
            notes.append(f"the {drawing} drawing faces the other way than the model's {drawing} side (outline match "
                         f"{f['iou']:.2f}, mirrored {f['iou_mirrored']:.2f}), so it is not used as a reference")
        elif f["iou"] < EXTRA_MIN_IOU:
            notes.append(f"the {drawing} drawing does not match the model's {drawing} outline ({f['iou']:.2f}), so it "
                         "is not used as a reference")
        else:
            fitted[ut_name] = out
    # 5.38.2: one side drawing, and a model that is the same on both sides: the drawing, mirrored, is the reference
    # for the other flank too. (Without it that flank kept Hi3D's paint: the Bear's vest was crisp with two rivets on
    # the drawn side, soft blue-black with smeared studs on the other.) A model with a tail, a prop or an eyepiece
    # on one side is not symmetric in outline and keeps Hi3D there.
    side_cam = {"left": "right", "right": "left"}                       # drawing -> UltraTex camera that sees it
    have = [d for d in ("left", "right") if side_cam[d] in fitted]
    if len(have) == 1:
        d = have[0]
        other = "right" if d == "left" else "left"
        cam_o = side_cam[other]
        sym = min(_mirror_iou(silhouettes.get("front")), _mirror_iou(silhouettes.get("back")),
                  1.0 if top_sym is None else top_sym)      # top_sym: a tail curled to one side behind the body
        if one_sided:
            # 5.39.0: an outline can be symmetric while the paint is not (the Elephant's monocle, mirrored onto his
            # other eye): a one-sided part in the description keeps the other flank on Hi3D's paint
            notes.append(f"the {d} drawing is not mirrored for the {other} side: the description has a one-sided "
                         f"part ({one_sided})")
        elif not views.get(other) and silhouettes.get(cam_o) is not None and sym >= MIRROR_SYM:
            try:
                flipped = work / f"mirrored_{d}.png"
                Image.open(views[d]).transpose(Image.FLIP_LEFT_RIGHT).save(flipped)
                out = work / f"extra_{cam_o}.png"
                f = fit_reference(flipped, silhouettes[cam_o], out, work / f"extra_{cam_o}_mask.png", what=other,
                                  allow_mirror=False, stretch=0.15)
                if f["iou"] >= EXTRA_MIN_IOU:
                    fitted[cam_o] = out
                    ious[other] = f["iou"]
                    notes.append(f"the model is the same on both sides (outlines match mirrored, {sym:.2f}), so the "
                                 f"{d} drawing, mirrored, is the reference for the {other} side too")
            except Exception as exc:  # noqa: BLE001
                notes.append(f"the mirrored {d} drawing could not be fitted ({str(exc)[:80]})")
    return fitted, ious, notes


MIRROR_SYM = 0.93      # outline match, mirrored, above which a model counts as the same on both sides
ONE_SIDED = re.compile(r"\b(monocle|eye ?patch|eyepatch|one (?:earring|glove|sleeve|strap|pauldron|shoulder pad)|"
                       r"satchel|briefcase|holster|sash|scabbard|quiver|shoulder bag|messenger bag|sling|"
                       r"(?:left|right)[- ](?:hand|arm|eye|ear|side|hip|shoulder|leg|paw|wing))\b", re.I)


def one_sided_part(description: Optional[str]) -> Optional[str]:
    """The first part in the description that sits on one side only (a monocle, a satchel, "left eye"), or None."""
    m = ONE_SIDED.search(description or "")
    return m.group(0).lower() if m else None


def _top_symmetry(glb_path) -> Optional[float]:
    """Mirror match of the model's outline seen from above (X across, Z along), or None when it can't be read."""
    try:
        import texproject
        _g, _b, pos, faces, _uv, _n, _i = texproject._load(Path(glb_path))
        xy = np.stack([pos[:, 0], pos[:, 2]], axis=1)
        lo, hi = xy.min(axis=0), xy.max(axis=0)
        s = (512 - 16) / max(float((hi - lo).max()), 1e-9)
        ids, _zb = texproject._render((xy - lo) * s + 8, np.zeros(len(pos)), faces, 512)
        return _mirror_iou(ids >= 0)
    except Exception as exc:  # noqa: BLE001
        log.warning("UltraTex: top symmetry could not be measured: %s", exc)
        return None


def _mirror_iou(a, b=None) -> float:
    """How well silhouette a matches the mirror image of b (default: of itself), each cut to its own box and brought
    to the same size. 0.0 when either is missing or empty."""
    if a is None:
        return 0.0
    b = a if b is None else b
    ba, bb = _bbox(np.asarray(a) > 0), _bbox(np.asarray(b) > 0)
    if ba is None or bb is None:
        return 0.0
    ca = (np.asarray(a) > 0)[ba[1]:ba[3], ba[0]:ba[2]]
    cb = (np.asarray(b) > 0)[bb[1]:bb[3], bb[0]:bb[2]][:, ::-1]
    cb = np.asarray(Image.fromarray(cb.astype(np.uint8) * 255).resize((ca.shape[1], ca.shape[0]), Image.NEAREST)) > 0
    union = (ca | cb).sum()
    return float((ca & cb).sum() / union) if union else 0.0


# ------------------------------------------------------------------ hook

def paint(client, jid: str, glb_path, front_png, out_glb, variant: str = "int8", texture_size: Optional[int] = None,
          seed: int = 0, views: Optional[dict] = None, description: Optional[str] = None,
          pass2: bool = False) -> dict:
    """Repaint glb_path with UltraTex from front_png (the framed front view) and save the result to out_glb.
    views: the other drawings by the model's own side ({"left": png, "back": png, "right": png}); each that matches
    the model from that side goes in as an extra reference. Two ComfyUI steps: the silhouettes, then the paint.
    Returns {glb, fit, model, references: [drawings used], extra_fit: {drawing: iou}, notes: [...]}. Raises when the
    nodes or the library don't allow it; the caller keeps the Hi3D paint then."""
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

        S._update(jid, progress="UltraTex: framing the drawings on the model")
        entry = S._comfy_exec(client, jid, "ultratex_frame", lambda: build_frame({}, prefix, {"mesh": mesh_name}))
        shots = S._outputs(entry, "images")
        if not shots:
            raise RuntimeError("UltraTex: ComfyUI saved no silhouette")
        sils = {}
        for i, name in enumerate(ORBIT[:len(shots)]):
            png = S._take(shots[i], work / f"silhouette_{name}.png")
            sils[name] = np.asarray(Image.open(png).convert("L")) >= 128
        fit = fit_reference(front_png, sils["front"], work / "reference.png", work / "reference_mask.png")
        extra, extra_fit, notes = fit_extras(views or {}, sils, work, top_sym=_top_symmetry(glb_path),
                                             one_sided=one_sided_part(description))
        names = {"mesh": mesh_name,
                 "reference": S._comfy_upload(client, work / "reference.png", f"mcp_{jid}_ut_ref.png", jid),
                 "reference_mask": S._comfy_upload(client, work / "reference_mask.png", f"mcp_{jid}_ut_refmask.png", jid),
                 "extra": {k: S._comfy_upload(client, v, f"mcp_{jid}_ut_ref_{k}.png", jid) for k, v in extra.items()}}
        used = ["front"] + [DRAWING_FOR[k] for k in ORBIT[1:] if k in extra]

        S._update(jid, progress=f"UltraTex: painting six views from the {', '.join(used)} drawing"
                                f"{'s' if len(used) > 1 else ''} and baking them")
        final = int(texture_size or TEXTURE_RES)
        if pass2:
            m3 = __import__("sys").modules.get("mesh3d")
            if m3 is not None and m3.missing_nodes_only(PASS2_NODES):
                pass2 = False
                notes.append("the second UltraTex pass was skipped: this ComfyUI lacks some of its nodes")
        p = {"variant": variant, "texture_size": min(4096, final * BAKE_OVER), "seed": seed, "pass2": bool(pass2)}
        if pass2:
            notes.append("a second pass from four cameras 45 degrees round repainted the surfaces the first six views "
                         "saw at a slant (ultratex_pass2)")
        entry = S._comfy_exec(client, jid, "ultratex_paint", lambda: build(p, prefix, names))
        items = S._outputs(entry, "3d")
        if not items:
            raise RuntimeError("UltraTex: ComfyUI finished but saved no model")
        S._take(items[0], out_glb)
        try:
            import texproject
            texproject.make_matte(out_glb)
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s: could not set the UltraTex material to non-metal: %s", jid, exc)
            notes.append("the material could not be set to non-metal; it may look glossy")
    finally:
        for f in work.glob("*"):
            f.unlink(missing_ok=True)
        try:
            work.rmdir()
        except OSError:
            pass
    return {"glb": str(out_glb), "fit": fit, "model": f"UltraTex (FLUX.2 Klein base 9B, {variant})",
            "references": used, "extra_fit": extra_fit, "notes": notes, "final_size": final}


def register(server) -> None:
    global S
    S = server
    server.BUILDERS["ultratex"] = build
    server.BUILDERS["ultratex_frame"] = build_frame
