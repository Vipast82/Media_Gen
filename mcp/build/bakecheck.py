"""Checks of a game model's baked maps and UV layout (5.47.0).

PixelArtistry's character run (2026-12) baked its maps four times before they were right: grey, scrambled, flipped
and black maps all came out of the bake without an error. Media_Gen's bakes (BakeNormalMapFromMesh,
BakeAmbientOcclusion, the UltraTex / voxel colour bake) can fail the same quiet way, so every game model is read back:

- colour map: flat grey or mostly empty inside the UV islands;
- normal map: pointing into the surface (blue channel low: flipped or scrambled), or noise;
- ambient occlusion: black (everything in shadow) or white (no shading at all);
- UV layout: island count, share of the texture used, overlap and stretch.

A broken normal or occlusion map is taken off the material (repair), because a model without it looks right and a
model with a black AO or an inverted normal map looks wrong; the notes say so. A good AO map is then multiplied
into the colour map (5.51: Roblox has no AO slot). The colour map is never
removed: a flat one is reported for a human.

Pure numpy / PIL / OpenCV on the CPU, a second or two for a 20k-triangle, 1024 px model."""
from __future__ import annotations

import io
import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

log = logging.getLogger("media-mcp")

CHECK_RES = 512                 # the islands are rasterised at this size for the coverage and overlap figures
COLOUR_FLAT_STD = 0.018         # luminance spread inside the islands under this: one flat colour
COLOUR_EMPTY = 0.6              # this share of island texels the same colour as the gutter: an empty bake
NORMAL_MIN_Z = 0.35             # mean blue (z) of a tangent-space normal map under this: flipped or scrambled
NORMAL_BACK = 0.12              # share of texels pointing into the surface (z < 0) over this: flipped or scrambled
NORMAL_NOISE = 0.22             # mean texel-to-texel change of x/y over this: noise, not relief
AO_BLACK = 0.15                 # mean occlusion under this: everything in shadow
AO_WHITE = 0.985                # mean over this with almost no spread: no shading at all
ISLANDS_MANY = 400              # more UV islands than this: a fragmented atlas (seams everywhere, wasted gutters)
COVERAGE_LOW = 0.35             # less of the texture used than this: texels wasted


# ------------------------------------------------------------------ reading
def _textured_primitive(gltf: dict) -> Optional[tuple]:
    best = None
    for mi, mesh in enumerate(gltf.get("meshes", [])):
        for prim in mesh.get("primitives", []):
            a = prim.get("attributes", {})
            if "TEXCOORD_0" not in a or prim.get("mode", 4) != 4 or "material" not in prim:
                continue
            n = gltf["accessors"][a["POSITION"]]["count"]
            if best is None or n > best[0]:
                best = (n, mi, prim)
    return best


def _image(gltf: dict, binary: bytes, tex_ref: Optional[dict]) -> Optional[np.ndarray]:
    if not tex_ref:
        return None
    try:
        src = gltf["textures"][tex_ref["index"]]["source"]
        im = gltf["images"][src]
        bv = gltf["bufferViews"][im["bufferView"]]
        s = bv.get("byteOffset", 0)
        img = Image.open(io.BytesIO(binary[s: s + bv["byteLength"]])).convert("RGB")
        return np.asarray(img, dtype=np.float32) / 255.0
    except Exception as exc:  # noqa: BLE001
        log.info("bakecheck: could not read a map: %s", exc)
        return None


def _islands_mask(uv: np.ndarray, faces: np.ndarray, size: int) -> np.ndarray:
    import cv2
    m = np.zeros((size, size), dtype=np.uint8)
    tri = np.round((uv[faces] * size - 0.5) * 16).astype(np.int32)
    for t in tri:
        cv2.fillConvexPoly(m, t, 1, lineType=cv2.LINE_8, shift=4)
    return m.astype(bool)


# ------------------------------------------------------------------ UV layout
def uv_stats(uv: np.ndarray, faces: np.ndarray, pos: Optional[np.ndarray] = None, size: int = CHECK_RES) -> dict:
    """islands (faces joined through shared UV corners), coverage (share of the square the islands cover), overlap
    (share of the islands' area drawn more than once) and stretch (spread of UV area per surface area, 0 = even)."""
    key = np.round(uv * 1e5).astype(np.int64)
    corner = key[:, 0] * 2_000_003 + key[:, 1]
    if pos is not None:              # two islands can touch at one UV point by chance: tie the key to the position too
        pk = np.round(pos * 1e4).astype(np.int64)
        corner = corner * 1_000_003 + (pk[:, 0] * 73_856_093 ^ pk[:, 1] * 19_349_663 ^ pk[:, 2] * 83_492_791)
    _, vid = np.unique(corner, return_inverse=True)
    fv = vid[faces]
    parent = np.arange(int(vid.max()) + 1 if len(vid) else 0)

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root
    for a, b, c in fv:
        ra, rb, rc = find(a), find(b), find(c)
        if ra != rb:
            parent[rb] = ra
        rc = find(c)
        if rc != ra:
            parent[rc] = ra
    roots = {find(a) for a in fv[:, 0]} if len(fv) else set()
    t = uv[faces]
    area = 0.5 * np.abs((t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) -
                        (t[:, 2, 0] - t[:, 0, 0]) * (t[:, 1, 1] - t[:, 0, 1]))
    mask = _islands_mask(uv, faces, size)
    cover = float(mask.mean())
    total = float(area.sum())
    overlap = max(0.0, (total - cover) / total) if total > 0 else 0.0
    stretch = None
    if pos is not None:
        p = pos[faces]
        a3 = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
        ok = a3 > 1e-12
        if ok.sum() > 10:
            r = area[ok] / a3[ok]
            r = r / max(np.median(r), 1e-12)
            stretch = float(np.clip(np.std(np.log(np.clip(r, 1e-3, 1e3))), 0, 10))
    return {"islands": len(roots), "coverage": round(cover, 3), "overlap": round(overlap, 3),
            "stretch": round(stretch, 3) if stretch is not None else None}


# ------------------------------------------------------------------ maps
def _colour_problem(img: np.ndarray, inside: np.ndarray) -> tuple[Optional[str], dict]:
    px = img[inside]
    if len(px) < 64:
        return "the colour map has no painted texels inside the UV islands", {}
    lum = px @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    gutter = img[~inside]
    st = {"luminance_spread": round(float(lum.std()), 4)}
    if len(gutter) > 64:
        g = np.median(gutter, axis=0)
        same = float((np.abs(px - g).max(axis=1) < 0.02).mean())
        st["gutter_coloured"] = round(same, 3)
        if same > COLOUR_EMPTY and float(np.abs(g - px.mean(axis=0)).max()) < 0.05:
            return f"the colour map is mostly empty ({same * 100:.0f}% of the islands are the background colour)", st
    if lum.std() < COLOUR_FLAT_STD:
        return "the colour map is one flat colour (the paint did not reach the model)", st
    return None, st


def _normal_problem(img: np.ndarray, inside: np.ndarray) -> tuple[Optional[str], dict]:
    n = img * 2.0 - 1.0
    px = n[inside]
    if len(px) < 64:
        return None, {}
    z = px[:, 2]
    back = float((z < 0).mean())
    st = {"mean_z": round(float(z.mean()), 3), "pointing_in": round(back, 3)}
    if z.mean() < NORMAL_MIN_Z or back > NORMAL_BACK:
        return (f"the normal map is flipped or scrambled (mean blue {z.mean():.2f}, {back * 100:.0f}% of texels point "
                "into the surface)"), st
    dx = np.abs(np.diff(n[..., :2], axis=1))[inside[:, 1:] & inside[:, :-1]]
    dy = np.abs(np.diff(n[..., :2], axis=0))[inside[1:, :] & inside[:-1, :]]
    if len(dx) and len(dy):
        noise = float((dx.mean() + dy.mean()) / 2)
        st["noise"] = round(noise, 4)
        if noise > NORMAL_NOISE:
            return f"the normal map is noise, not relief (texel-to-texel change {noise:.2f})", st
    st["flat"] = bool(float(np.abs(px[:, :2]).mean()) < 0.01)
    return None, st


def _ao_problem(img: np.ndarray, inside: np.ndarray) -> tuple[Optional[str], dict]:
    px = img[..., 0][inside]                  # glTF occlusion: red channel
    if len(px) < 64:
        return None, {}
    st = {"mean": round(float(px.mean()), 3), "spread": round(float(px.std()), 4)}
    if px.mean() < AO_BLACK:
        return f"the ambient-occlusion map is black (mean {px.mean():.2f}): the model would render in shadow", st
    if px.mean() > AO_WHITE and px.std() < 0.01:
        return "the ambient-occlusion map is white (no shading baked)", st
    return None, st


def check(glb, repair: bool = False) -> dict:
    """Check the textured model's maps and UVs. -> {uv: {...}, maps: {colour, normal, occlusion: stats},
    problems: [plain text], removed: [maps taken off the material], notes: [plain text]}. repair=True takes a broken
    normal or occlusion map off the material (the GLB is rewritten in place)."""
    import texproject as T
    glb = Path(glb)
    gltf, binary = T._read_glb(glb)
    best = _textured_primitive(gltf)
    out = {"uv": None, "maps": {}, "problems": [], "removed": [], "notes": []}
    if best is None:
        out["notes"].append("no UV-mapped mesh: maps and UVs not checked")
        return out
    _, mi, prim = best
    a = prim["attributes"]
    uv = T._accessor(gltf, binary, a["TEXCOORD_0"])[:, :2]
    pos = T._accessor(gltf, binary, a["POSITION"])[:, :3]
    faces = (T._accessor(gltf, binary, prim["indices"]).reshape(-1, 3).astype(np.int64) if "indices" in prim
             else np.arange(len(pos)).reshape(-1, 3))
    out["uv"] = uv_stats(uv, faces, pos)
    mat = gltf["materials"][prim["material"]]
    refs = {"colour": (mat.get("pbrMetallicRoughness") or {}).get("baseColorTexture"),
            "normal": mat.get("normalTexture"), "occlusion": mat.get("occlusionTexture")}
    judge = {"colour": _colour_problem, "normal": _normal_problem, "occlusion": _ao_problem}
    broken = []
    for kind, ref in refs.items():
        img = _image(gltf, binary, ref)
        if img is None:
            continue
        inside = _islands_mask(uv, faces, img.shape[0]) if img.shape[0] == img.shape[1] else None
        if inside is None or inside.sum() < 64:
            continue
        # one texel in from the island edges: the bake's own rims and gutter bleed are not the map
        import cv2
        inside = cv2.erode(inside.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        problem, st = judge[kind](img, inside)
        out["maps"][kind] = st
        if problem:
            out["problems"].append(problem)
            if kind in ("normal", "occlusion"):
                broken.append(kind)
    u = out["uv"]
    if u["islands"] > ISLANDS_MANY:
        out["notes"].append(f"the UV layout is fragmented: {u['islands']} islands (seams everywhere, texels lost to "
                            "gutters); unwrap_method \"adaptive\" or game_mesh \"lato2\" give fewer")
    if u["coverage"] < COVERAGE_LOW:
        out["notes"].append(f"only {u['coverage'] * 100:.0f}% of the texture is used by the UV islands")
    if u["overlap"] > 0.02:
        out["problems"].append(f"{u['overlap'] * 100:.0f}% of the UV islands overlap (two surfaces share texels)")
    if repair and broken:
        for kind in broken:
            key = "normalTexture" if kind == "normal" else "occlusionTexture"
            for m in gltf.get("materials", []):
                m.pop(key, None)
            out["removed"].append(kind)
        T._write_glb(glb, gltf, binary, {})
    return out


AO_IN_COLOUR = float(__import__("os").environ.get("AO_IN_COLOUR", "0.6"))


def ao_into_colour(glb, strength: Optional[float] = None) -> Optional[str]:
    """5.51: Roblox's SurfaceAppearance has no ambient-occlusion slot (colour, normal, roughness, metalness only), so
    the baked AO was dropped on import and creases rendered flat. Multiply it into the colour map (1 - strength *
    (1 - ao)) and take the AO map off the material, so no viewer darkens the model twice. -> a note, or None."""
    strength = AO_IN_COLOUR if strength is None else strength          # read per call: it can change while running
    if strength <= 0:
        return None
    import texproject as T
    glb = Path(glb)
    gltf, binary = T._read_glb(glb)
    best = _textured_primitive(gltf)
    if best is None:
        return None
    mat = gltf["materials"][best[2]["material"]]
    cref = (mat.get("pbrMetallicRoughness") or {}).get("baseColorTexture")
    oref = mat.get("occlusionTexture")
    colour, ao = _image(gltf, binary, cref), _image(gltf, binary, oref)
    if colour is None or ao is None:
        return None
    src = gltf["textures"][cref["index"]]["source"]
    im = gltf["images"][src]
    bv = gltf["bufferViews"][im["bufferView"]]
    raw = Image.open(io.BytesIO(binary[bv.get("byteOffset", 0): bv.get("byteOffset", 0) + bv["byteLength"]]))
    alpha = raw.getchannel("A") if raw.mode in ("RGBA", "LA") else None
    occ = ao[..., 0]
    if occ.shape != colour.shape[:2]:
        occ = np.asarray(Image.fromarray((occ * 255).astype(np.uint8)).resize(colour.shape[1::-1], Image.BILINEAR),
                         np.float32) / 255.0
    out = np.clip(colour * (1.0 - strength * (1.0 - occ))[..., None], 0, 1)
    pic = Image.fromarray((out * 255 + 0.5).astype(np.uint8), "RGB")
    if alpha is not None:
        pic.putalpha(alpha)
    buf = io.BytesIO()
    pic.save(buf, "PNG")
    for m in gltf.get("materials", []):
        m.pop("occlusionTexture", None)
    T._write_glb(glb, gltf, binary, {src: (buf.getvalue(), "image/png")})
    return (f"the ambient occlusion is baked into the colour map ({strength:g} strength): Roblox has no AO slot, so it "
            "was lost on import (AO_IN_COLOUR=0 keeps a separate AO map)")


def summary(res: dict) -> Optional[str]:
    """One note line for the job: the UV figures plus what was wrong and what was removed."""
    u = res.get("uv")
    if not u:
        return None
    s = (f"UV layout: {u['islands']} islands, {u['coverage'] * 100:.0f}% of the texture used"
         + (f", stretch {u['stretch']:.2f}" if u.get("stretch") is not None else ""))
    if res.get("problems"):
        s += "; map check: " + "; ".join(res["problems"])
    if res.get("removed"):
        s += f" ({' and '.join(res['removed'])} map taken off the material, so the model renders without it)"
    elif not res.get("problems") and res.get("maps"):
        s += "; maps checked: " + ", ".join(res["maps"]) + " fine"
    return s


def as_json(res: dict) -> str:
    return json.dumps(res, indent=1)
