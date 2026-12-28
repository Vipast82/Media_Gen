"""Paint a generated model's colour map straight from the drawings it was built from (sheet / multi-view jobs).

The texture model blends every view into every surface (Pixal3D's multi-view conditioning averages the views with no
visibility test), so a face drawn on the front view shows faintly on the back of a head, and a panel drawn wood on
the back view can come out grey. This step projects each framed view onto the surfaces that view can actually see:

  * cameras: Pixal3D's orbit (front +Z, left +X, back -Z, right -X in the glTF frame, Y up), looked at
    orthographically, like the drawings;
  * each view is first fitted to the model: the model's silhouette from that side is matched to the drawing's
    outline (scale and offset), and a view whose outline doesn't match (IoU under MIN_IOU) is left out;
  * a texel takes a view's colour only when that view sees it (depth test, facing the camera, away from the outline's
    edge); views are weighted by cos(angle)^EXP so the most head-on drawing wins;
  * texels no drawing sees well (the top of a head, the underside, the undrawn side) keep the model's own colours,
    with a soft blend at the border.

Pure numpy / OpenCV / PIL. Reads and writes the GLB directly so every other map (normal, occlusion, metal/rough)
stays as it is."""
from __future__ import annotations

import io
import json
import math
import struct
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

AZIMUTH = {"front": 0.0, "front_left": 45.0, "left": 90.0, "back_left": 135.0, "back": 180.0, "back_right": 225.0,
           "right": 270.0, "front_right": 315.0, "top": 0.0}
ELEVATION = {"top": 90.0}   # the top view looks straight down, with the model's front (+Z) at the bottom of the picture
RES = 1024            # silhouette / depth render size per view
MIN_IOU = 0.80         # a view whose outline matches the model's silhouette this well is painted wherever it sees
MIN_IOU_LOCAL = 0.70   # ... down to this, a view still paints, but only where model and drawing agree locally (round
                       # 5 batch: Capo's front matched 0.73, so nothing was painted and the sack kept the tail's rings)
LOCAL_R = 28           # half-size (pixels at RES) of the window the local agreement is measured in
LOCAL_MIN = 0.90       # local outline agreement (IoU in that window) needed to paint there
EXP = 4.0              # cos^EXP view weights: the most head-on drawing wins
ANGLE_LIMIT = 60.0     # degrees: a view paints only surfaces facing it within this angle (MG-07: paint was projected
                       # onto faces the view hardly sees)
EDGE_PX = 8            # stay this far inside a drawing's outline (its edge holds background and line art)
BG_DIST = 28           # a sampled colour this close to the drawing's background colour is never painted (thin parts
                       # such as a crown's spikes would otherwise turn background grey)
AGREE_LO, AGREE_HI = 10.0, 25.0   # colour difference (Lab, lightness at half weight, blurred) between drawing and
                                  # model: below LO the drawing is blended in at half strength (keeps the model's
                                  # detail), above HI fully. A hue change counts fully (a pink visor drawn orange)
HUE_DEG = 25.0         # two chromatic colours whose hues differ by more than this are different colours
OVERRIDE_LO, OVERRIDE_HI = 0.25, 0.45   # override=True (over UltraTex): the drawing takes over from these facings
MIRROR_PLAIN_SD = 7.0  # a mirrored drawing paints only where it is this plain (grey-level std in a 15 px window)
MIRROR_WEIGHT = 0.6    # ... and with this weight against a real drawing that sees the same surface
BLEND_LO, BLEND_HI = 0.5, 0.75    # facing of the best view: below LO keep the model's colour, above HI the drawing's
FILL_REACH = 0.25      # hidden surface takes its own part's drawn colour up to this far (share of the model's size)
NECK_K = 6.0           # surface paths that bend sharply (the seam between a sack and the tail behind it) cost more
FOREIGN_DE = 20.0      # a hidden texel this far from its own part's colour, and nearer another part's, is filled
PALETTE_K = 8          # colour groups of the painted surface, to tell one part's colours from another's
CLAIM_K = 1.0          # a drawn patch recolours hidden surface up to this many times its own size away
MATCH_DE = 15.0        # a hidden texel must be this close to another drawn colour group to count as foreign
DRIFT_DE = 25.0        # a colour group the drawing changed this much is reported as repainted
# alignment: after the scale/offset fit, the drawing is bent onto the model's silhouette by a smooth flow between
# the two outlines' signed distance maps (pixels at RES)
WARP_MAX = 24.0        # largest shift of any point of the drawing (a doubled or missing part can't be bent away)
WARP_CLIP = 48.0       # signed distances are clipped to this (the flow only follows the outlines)
WARP_SIGMA = 16.0      # smoothing of the flow field
WARP_BAND = 40.0       # the bend fades out this far inside the silhouette: only the outline's band moves, so inner
                       # features (eyes, a nose, a badge) stay where the scale/offset fit put them
WARP_GAIN = 0.003      # the bent drawing is used only when it matches the silhouette at least this much better
# palette snap: the drawings' own colours (k-means in Lab over the drawn area, near ones merged)
PAL_K = 20             # colours looked for
PAL_MERGE_DE = 10.0    # colours closer than this (Lab, lightness at half weight) are one colour
PAL_MIN_SHARE = 0.003  # a colour covering less of the drawings than this is dropped (stray anti-aliasing)
FLAT_GRAD = 0.6        # a drawn pixel whose colour changes less than this per pixel (Lab, at RES) is flat
FLAT_MIN = 0.35        # drawings with less of their area flat than this are painted or airbrushed: no snap (the
                       # batch's low-poly sheets measure 0.35-0.75; an airbrushed glow measures 0)
GLOW_GRAD = (0.6, 6.0) # a soft gradient: colour changing steadily, not flat and not an edge
GLOW_LO, GLOW_HI = 0.5, 0.8    # share of a 15-px window that is soft gradient, from which it counts as a glow
SNAP_DE = 18.0         # a texel further than this from every palette colour keeps its colour
SNAP_STRENGTH = 0.6    # how far a texel moves to its palette colour (0 = off, 1 = all the way)
SNAP_L = 0.3           # lightness moves only this share as far as the colour (a/b): the model's shading stays and
                       # two greys of the palette don't posterise a smooth shadow into bands
# drift repaint: parts of the model (surface regions of one model colour) whose colour drifted from the drawing's
PART_MIN = 0.003       # parts smaller than this share of the surface are left alone
PART_SEEN = 0.10       # ... and parts the drawings see less of than this share
PART_CONSIST = 0.6     # the drawn colour over a part must be one colour (this share within MATCH_DE of its median)

_COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


# ------------------------------------------------------------------ GLB reading / writing

def _read_glb(path: Path) -> tuple[dict, bytes]:
    data = Path(path).read_bytes()
    if data[:4] != b"glTF":
        raise ValueError("not a GLB file")
    off, gltf, binary = 12, None, b""
    while off < len(data):
        length, ctype = struct.unpack_from("<II", data, off)
        chunk = data[off + 8: off + 8 + length]
        if ctype == 0x4E4F534A:
            gltf = json.loads(chunk)
        elif ctype == 0x004E4942:
            binary = chunk
        off += 8 + length
    if gltf is None:
        raise ValueError("GLB without JSON")
    return gltf, binary


def _accessor(gltf: dict, binary: bytes, idx: int) -> np.ndarray:
    acc = gltf["accessors"][idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    dt = np.dtype(_COMP[acc["componentType"]])
    n = _NCOMP[acc["type"]]
    start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = bv.get("byteStride") or dt.itemsize * n
    count = acc["count"]
    if stride == dt.itemsize * n:
        arr = np.frombuffer(binary, dtype=dt, count=count * n, offset=start).reshape(count, n)
    else:
        raw = np.frombuffer(binary, dtype=np.uint8, count=stride * count, offset=start).reshape(count, stride)
        arr = raw[:, : dt.itemsize * n].copy().view(dt).reshape(count, n)
    arr = arr.astype(np.float64) if dt == np.float32 else arr
    if acc.get("normalized") and dt != np.float32:
        arr = arr.astype(np.float64) / np.iinfo(dt).max
    return arr


def _node_matrices(gltf: dict) -> dict:
    """mesh index -> world matrix of the first node that uses it."""
    def local(nd):
        if "matrix" in nd:
            return np.array(nd["matrix"], dtype=np.float64).reshape(4, 4).T
        m = np.eye(4)
        if "scale" in nd:
            m = np.diag(list(nd["scale"]) + [1.0]) @ m
        if "rotation" in nd:
            x, y, z, w = nd["rotation"]
            r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                          [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                          [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
            rm = np.eye(4)
            rm[:3, :3] = r
            m = rm @ m
        if "translation" in nd:
            t = np.eye(4)
            t[:3, 3] = nd["translation"]
            m = t @ m
        return m
    out: dict = {}
    nodes = gltf.get("nodes", [])
    scene = gltf.get("scenes", [{}])[gltf.get("scene", 0)] if gltf.get("scenes") else {"nodes": list(range(len(nodes)))}

    def walk(i, parent):
        nd = nodes[i]
        m = parent @ local(nd)
        if "mesh" in nd and nd["mesh"] not in out:
            out[nd["mesh"]] = m
        for c in nd.get("children", []):
            walk(c, m)
    for i in scene.get("nodes", []):
        walk(i, np.eye(4))
    return out


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def _write_glb(path: Path, gltf: dict, binary: bytes, replace: dict, views_data: Optional[dict] = None) -> None:
    """Rewrite the GLB with image bufferViews replaced: {image index: (bytes, mime)}, and any bufferView's bytes
    replaced by views_data {view index: bytes}. Every bufferView is copied into a fresh, 4-byte-aligned buffer."""
    views = gltf["bufferViews"]
    new_data = dict(views_data or {})
    for img_i, (blob, mime) in replace.items():
        im = gltf["images"][img_i]
        new_data[im["bufferView"]] = blob
        im["mimeType"] = mime
    out = bytearray()
    for i, bv in enumerate(views):
        chunk = new_data.get(i)
        if chunk is None:
            s = bv.get("byteOffset", 0)
            chunk = binary[s: s + bv["byteLength"]]
        while len(out) % 4:
            out.append(0)
        bv["byteOffset"] = len(out)
        bv["byteLength"] = len(chunk)
        bv["buffer"] = 0
        out += chunk
    while len(out) % 4:
        out.append(0)
    gltf["buffers"] = [{"byteLength": len(out)}]
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    total = 12 + 8 + len(js) + 8 + len(out)
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, total))
        fh.write(struct.pack("<II", len(js), 0x4E4F534A))
        fh.write(js)
        fh.write(struct.pack("<II", len(out), 0x004E4942))
        fh.write(bytes(out))
    tmp.replace(path)


def make_matte(glb: Path, roughness: float = 0.9, out: Optional[Path] = None) -> dict:
    """Make every material non-metal: metallicFactor 0, roughnessFactor `roughness`, and the metallic/roughness map
    taken off. glTF's default metallicFactor is 1, so a material without the map and without the factor renders as
    polished metal; and UltraTex's own metallic map painted mirror-chrome eyes and patches on stylised models (the
    2026-12-07 quality pass: fur, cloth and eye whites marked as metal, eyes with roughness 0). The occlusion slot
    goes too when it read the same image (its red channel was plain white on all 27 models). The colour and normal
    maps stay. Writes out (default: in place). Returns {"materials": n, "maps_removed": n}."""
    glb = Path(glb)
    gltf, binary = _read_glb(glb)
    removed = 0
    for mat in gltf.get("materials", []):
        pbr = mat.setdefault("pbrMetallicRoughness", {})
        mr = pbr.pop("metallicRoughnessTexture", None)
        if mr is not None:
            removed += 1
            occ = mat.get("occlusionTexture")
            if occ and occ.get("index") == mr.get("index"):
                mat.pop("occlusionTexture", None)
        pbr["metallicFactor"] = 0.0
        pbr["roughnessFactor"] = float(roughness)
        for ext in ("KHR_materials_specular", "KHR_materials_clearcoat", "KHR_materials_sheen", "KHR_materials_ior"):
            (mat.get("extensions") or {}).pop(ext, None)
    _write_glb(Path(out) if out else glb, gltf, binary, {})
    return {"materials": len(gltf.get("materials", [])), "maps_removed": removed}


def _fill_gutters(rgb: np.ndarray, inside: np.ndarray, reach: Optional[int] = None) -> np.ndarray:
    """Give every texel outside the UV islands (inside == False) the colour of its nearest island texel (within
    `reach` texels; None = the whole map), in place. A texture is read with filtering, so the texels just outside an
    island show along its seams: they must carry that island's own colours. (A max-dilation, used until 5.38.1,
    carries the LIGHTEST neighbour instead: pale lines along every seam of a dark surface.)"""
    from scipy import ndimage
    out = ~np.asarray(inside, bool)
    if not out.any() or out.all():
        return rgb
    d, (iy, ix) = ndimage.distance_transform_edt(out, return_indices=True)
    sel = out if reach is None else (out & (d <= reach))
    rgb[sel] = rgb[iy[sel], ix[sel]]
    return rgb


def resize_colour_map(glb: Path, size: int, out: Optional[Path] = None) -> bool:
    """Scale the colour map to size x size. UltraTex bakes at twice the game size and the map is reduced once at the
    end: edges that sit at an angle to the texel grid (an iris on an island turned 45 degrees) come out smooth, not
    saw-toothed. The reduction is done per UV island (5.38.2): each small texel is the mean of the big texels of it
    that lie inside an island, and the gutters are then filled from the nearest island, so a neighbouring island's
    colour (or the lightest colour nearby) never lands on a seam. -> True when the map was resized."""
    glb = Path(glb)
    gltf, binary, _pos, faces, uv, _nrm, img_i = _load(glb)
    img = _image_array(gltf, binary, img_i)
    if max(img.size) <= size:
        return False
    alpha = img.getchannel("A").resize((size, size), Image.LANCZOS) if img.mode in ("RGBA", "LA") else None
    big = np.asarray(img.convert("RGB")).astype(np.float32)
    S0 = big.shape[0]
    small = None
    if big.shape[0] == big.shape[1] and S0 % size == 0:
        try:
            k = S0 // size
            ys, xs, _f, _b = _texel_map(uv, faces, S0)
            ins = np.zeros((S0, S0), np.float32)
            ins[ys, xs] = 1.0
            num = (big * ins[:, :, None]).reshape(size, k, size, k, 3).sum(axis=(1, 3))
            den = ins.reshape(size, k, size, k).sum(axis=(1, 3))
            small = num / np.maximum(den, 1.0)[:, :, None]
            small = _fill_gutters(small, den > 0)
        except Exception:  # noqa: BLE001
            small = None
    if small is None:
        new = img.convert("RGB").resize((size, size), Image.LANCZOS)
    else:
        new = Image.fromarray(np.clip(small + 0.5, 0, 255).astype(np.uint8))
    if alpha is not None:
        new.putalpha(alpha)
    _write_glb(Path(out) if out else glb, gltf, binary, {img_i: (_png_bytes(new), "image/png")})
    return True


def mend_seams(glb: Path, out: Optional[Path] = None, gap: float = 22.0, agree: float = 12.0) -> float:
    """Remove one-texel rims along the UV islands' borders. A bake leaves the outermost texel of an island lighter or
    darker than the surface just inside it (the bake's background mixed in): on the model that is a thin pale or dark
    line along every seam. An island's border texel that differs from the texel two steps inside by more than `gap`
    (mean of RGB), where the texels two and three steps inside agree within `agree` (so it is a rim, not a gradient
    or a drawn edge running on), takes the inner colour; the gutters are then filled from the nearest island texel.
    -> share of the border texels that were mended."""
    from scipy import ndimage
    glb = Path(glb)
    gltf, binary, _pos, faces, uv, _nrm, img_i = _load(glb)
    img = _image_array(gltf, binary, img_i)
    a = np.asarray(img.convert("RGB")).astype(np.float32).copy()
    if a.shape[0] != a.shape[1]:
        return 0.0
    S = a.shape[0]
    ys, xs, _f, _b = _texel_map(uv, faces, S)
    ins = np.zeros((S, S), bool)
    ins[ys, xs] = True
    d = ndimage.distance_transform_edt(ins)
    edge = ins & (d <= 1.01)
    share = 0.0
    c2, c3 = d >= 2.0, d >= 3.0
    if edge.any() and c3.any():
        d2, (y2, x2) = ndimage.distance_transform_edt(~c2, return_indices=True)
        d3, (y3, x3) = ndimage.distance_transform_edt(~c3, return_indices=True)
        e = edge & (d2 <= 2.5) & (d3 <= 3.6)
        in2, in3 = a[y2[e], x2[e]], a[y3[e], x3[e]]
        bad = (np.abs(a[e].mean(1) - in2.mean(1)) >= gap) & (np.abs(in2 - in3).max(1) <= agree)
        ey, ex = np.nonzero(e)
        a[ey[bad], ex[bad]] = in2[bad]
        share = float(bad.sum() / max(int(edge.sum()), 1))
    a = _fill_gutters(a, ins)
    new = Image.fromarray(np.clip(a + 0.5, 0, 255).astype(np.uint8))
    if img.mode in ("RGBA", "LA"):
        new.putalpha(img.getchannel("A"))
    _write_glb(Path(out) if out else glb, gltf, binary, {img_i: (_png_bytes(new), "image/png")})
    return round(share, 4)


def _yaw(deg: float) -> np.ndarray:
    """Rotation about +Y (up) by deg, as a matrix for row vectors' transpose: p' = p @ R.T. +90 turns -X to +Z."""
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def transform_model(glb: Path, M: np.ndarray, out: Optional[Path] = None) -> None:
    """Apply the 3x3 matrix M to the model's vertex data itself (positions; normals by the inverse transpose and
    made unit length again; tangents; POSITION min/max updated), so every tool downstream sees the result."""
    glb = Path(glb)
    gltf, binary = _read_glb(glb)
    M = np.asarray(M, dtype=np.float64)
    N = np.linalg.inv(M).T
    data = bytearray(binary)
    done = set()
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            for name in ("POSITION", "NORMAL", "TANGENT"):
                ai = prim.get("attributes", {}).get(name)
                if ai is None or ai in done:
                    continue
                done.add(ai)
                acc = gltf["accessors"][ai]
                if acc.get("componentType") != 5126 or acc.get("type") not in ("VEC3", "VEC4") or "sparse" in acc:
                    raise ValueError(f"cannot transform the model: its {name} data is not plain float32")
                bv = gltf["bufferViews"][acc["bufferView"]]
                width = 3 if acc["type"] == "VEC3" else 4
                stride = bv.get("byteStride") or width * 4
                start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
                n = acc["count"]
                raw = np.frombuffer(bytes(data[start:start + (n - 1) * stride + width * 4]), dtype=np.uint8)
                idx = (np.arange(n)[:, None] * stride + np.arange(width * 4)[None, :]).reshape(-1)
                vals = raw[idx].copy().view(np.float32).reshape(n, width).astype(np.float64)
                if name == "POSITION":
                    vals[:, :3] = vals[:, :3] @ M.T
                else:
                    v = vals[:, :3] @ (N.T if name == "NORMAL" else M.T)
                    vals[:, :3] = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
                packed = vals.astype(np.float32).view(np.uint8).reshape(-1)
                buf = raw.copy()
                buf[idx] = packed
                data[start:start + len(raw)] = buf.tobytes()
                if name == "POSITION":
                    acc["min"] = [float(v) for v in vals[:, :3].min(axis=0)]
                    acc["max"] = [float(v) for v in vals[:, :3].max(axis=0)]
    _write_glb(Path(out) if out else glb, gltf, bytes(data), {})


def rotate_y(glb: Path, degrees: float, out: Optional[Path] = None) -> None:
    """Turn the model about its up axis (+Y) by `degrees`, in the vertex data itself. For builds made from a side
    drawing: the shape model poses the mesh to its picture (the pictured side toward +Z), and the game model must
    face +Z."""
    transform_model(glb, _yaw(degrees), out)


def symmetry_yaw(glb: Path, span: float = 18.0, step: float = 1.0, pre: float = 0.0) -> float:
    """The small turn about the up axis (within +-span degrees) that brings the model's own left-right mirror plane
    onto x = 0: a side drawing is rarely a pure profile (the Bear's was 6 degrees off), and the shape model poses the
    mesh to it exactly, so the model stands a few degrees askew. Measured on the surface points: for each turn, how
    far each point is from the nearest point of the model mirrored in x. pre: a turn already decided (degrees),
    applied first. -> degrees to add (0.0 when no turn is clearly better)."""
    from scipy.spatial import cKDTree
    pos, _faces = _geometry(Path(glb))[:2]
    pts = pos[np.random.default_rng(0).choice(len(pos), min(len(pos), 6000), replace=False)] @ _yaw(pre).T
    size = float(np.ptp(pts, axis=0).max()) or 1.0

    def cost(deg: float) -> float:
        p = pts @ _yaw(deg).T
        p = p - np.array([(p[:, 0].min() + p[:, 0].max()) / 2, 0.0, 0.0])
        d, _ = cKDTree(p).query(p * np.array([-1.0, 1.0, 1.0]), workers=-1)
        return float(np.mean(d)) / size
    cands = np.arange(-span, span + 1e-6, step)
    costs = np.array([cost(float(c)) for c in cands])
    best = float(cands[int(costs.argmin())])
    here = cost(0.0)
    if abs(best) < 2.0 or costs.min() > 0.85 * here:
        return 0.0
    return best


PROP_BAND = (0.30, 0.75)  # rows (share of the height from the top) whose widths are compared: the trunk


def _band_width(mask: np.ndarray, band=PROP_BAND) -> Optional[float]:
    """Median width of the outline's rows in `band` (share of its height from the top), over its height. The trunk,
    not the box: splayed paws, a ground shadow or an ear tuft move a box, not the middle rows."""
    ys, xs = np.nonzero(mask)
    if len(ys) < 50:
        return None
    y0, y1 = int(ys.min()), int(ys.max())
    h = max(1, y1 - y0)
    widths = []
    for y in range(y0 + int(band[0] * h), y0 + int(band[1] * h) + 1):
        row = np.nonzero(mask[y])[0]
        if len(row):
            widths.append(row.max() - row.min() + 1)
    return float(np.median(widths)) / h if widths else None


def proportion_fix(glb: Path, drawings: dict, shape_view: str, lo: float = 0.85, hi: float = 1.3,
                   dead: float = 0.07, shaped=()) -> tuple:
    """A model built from ONE drawing has the proportions that drawing shows; the direction it does not show is the
    shape model's guess (the side-anchored Bear came out a quarter too narrow). The other drawings do show it: the
    front and back drawings give width over height for a side anchor, a side drawing gives length over height for a
    front anchor. Compared on the trunk (the median width of the middle rows, _band_width) of the model's outline
    and the drawing's from the same side (5.38.3: comparing the boxes narrowed the Bear by 9% because his front
    paws splay wider than his body). -> (axis 0 = width | 2 = length | None, factor) for the scale that brings the
    model to them, within lo..hi, None when it is within `dead` of them already or no drawing tells.
    shaped: the other drawings that shaped the model with the anchor (shape_views). When one of the drawings that
    tells the missing direction shaped the model, that direction is not a guess and is left alone (5.38.5: the Bear
    shaped from all three drawings was narrowed by 0.91 to 0.81 width over height, against 0.93 drawn)."""
    side = _view_key(shape_view) in ("left", "right")
    tell = ("front", "back") if side else ("left", "right")
    if any(_view_key(v) in tell for v in (shaped or ())):
        return None, 1.0
    pos, faces = _geometry(Path(glb))[:2]
    factors = []
    for view, path in drawings.items():
        key = _view_key(view)
        if key not in tell or not path or not Path(path).is_file():
            continue
        dm = _drawing_mask(np.asarray(Image.open(path).convert("RGB").resize((RES, RES), Image.LANCZOS)))
        right, down, toward = _basis(key)
        xy = np.stack([pos @ right, pos @ down], axis=1)
        lo_, hi_ = xy.min(axis=0), xy.max(axis=0)
        sc = (RES - 16) / max(float((hi_ - lo_).max()), 1e-9)
        ids, _zb = _render((xy - lo_) * sc + 8, -(pos @ toward), faces, RES)
        wd, wm = _band_width(dm), _band_width(ids >= 0)
        if wd and wm:
            factors.append(wd / wm)
    if not factors:
        return None, 1.0
    axis = 0 if side else 2
    factor = float(np.clip(float(np.median(factors)), lo, hi))
    if abs(factor - 1.0) < dead:
        return None, 1.0
    return axis, factor


# 5.38.5 drawings that disagree. A drawing from behind is the mirror image of the drawing from the front in outline
# (and the right side of the left), up to the perspective of the render: the outlines, brought to one height and
# mirrored, cover each other except for a thin rim. A part one of them shows and the other does not (the King's
# tail beside him in front, hanging straight down behind) is a thick patch of difference. Shaping the model from
# both builds both versions of it (his tail came out twice), so such a drawing is left out of the shape.
AGREE_H = 256           # outline height the pair is compared at
AGREE_THICK = 0.05      # a difference this thick (inscribed radius over the height) is a part, not a rim
AGREE_AREA = 0.02       # ... and this large (share of the joined outlines)
AGREE_IOU = 0.85        # below this the outlines disagree overall


def _height_crop(m: np.ndarray, h: int = AGREE_H) -> Optional[np.ndarray]:
    import cv2
    b = _bbox(m)
    if b is None or b[3] - b[1] < 8:
        return None
    x0, y0, x1, y1 = b
    c = m[y0:y1, x0:x1].astype(np.uint8) * 255
    w = max(1, int(round((x1 - x0) * h / (y1 - y0))))
    return cv2.resize(c, (w, h), interpolation=cv2.INTER_AREA) > 127


def mirror_agreement(a_img, b_img) -> Optional[dict]:
    """How well two drawings from opposite sides agree (front/back or left/right): both outlines brought to one
    height, b mirrored, then the best width scale (0.85-1.15, perspective) and shift. -> {"iou", "part": the
    thickest patch of difference as {"thick", "area", "in": "a" | "b", "x", "y"} (x, y: its centre as a share of
    a's outline, x from a's left) or None, "disagree": bool} or None when an outline is missing."""
    import cv2
    masks = []
    for im in (a_img, b_img):
        arr = np.asarray(Image.open(im).convert("RGB") if not isinstance(im, np.ndarray) else im)
        masks.append(_height_crop(_drawing_mask(arr)))
    A, B = masks
    if A is None or B is None:
        return None
    B = B[:, ::-1]
    H = AGREE_H

    def centre(m):                                  # the trunk's middle: a tail or a held prop does not move it
        cs = [(np.nonzero(m[y])[0][[0, -1]].mean()) for y in range(int(PROP_BAND[0] * H), int(PROP_BAND[1] * H))
              if m[y].any()]
        return float(np.median(cs)) if cs else m.shape[1] / 2.0

    W = int(max(A.shape[1], B.shape[1]) * 2.4) + 40
    ca = np.zeros((H, W), bool)
    oa = int(round(W / 2 - centre(A)))
    ca[:, oa:oa + A.shape[1]] = A
    cxb = centre(B)
    best, cb = -1.0, None
    span = int(0.06 * H)
    for sx in np.arange(0.85, 1.151, 0.03):
        Bs = cv2.resize(B.astype(np.uint8), (max(1, int(B.shape[1] * sx)), H), interpolation=cv2.INTER_NEAREST) > 0
        for dx in range(-span, span + 1, 2):
            off = int(round(W / 2 - cxb * sx)) + dx
            if off < 0 or off + Bs.shape[1] > W:
                continue
            c = np.zeros((H, W), bool)
            c[:, off:off + Bs.shape[1]] = Bs
            i = _iou(ca, c)
            if i > best:
                best, cb = i, c
    x = np.logical_xor(ca, cb).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(x, connectivity=8)
    dt = cv2.distanceTransform(x, cv2.DIST_L2, 5)
    u = max(1, int(np.logical_or(ca, cb).sum()))
    part, per = None, {}
    for i in range(1, n):
        sel = lab == i
        thick, area = float(dt[sel].max()) / H, float(st[i, cv2.CC_STAT_AREA]) / u
        one = {"thick": round(thick, 3), "area": round(area, 3), "in": "a" if ca[sel].mean() > 0.5 else "b",
               "x": round(float(cen[i][0] - oa) / A.shape[1], 2), "y": round(float(cen[i][1]) / H, 2)}
        if part is None or thick > part["thick"]:
            part = one
        if thick > per.get(one["in"], {"thick": -1})["thick"]:
            per[one["in"]] = one                    # the thickest patch each of the two shows alone
    big = part is not None and part["thick"] >= AGREE_THICK and part["area"] >= AGREE_AREA
    return {"iou": round(best, 3), "part": part, "per": per, "disagree": bool(big or best < AGREE_IOU)}


def _picture_spot(x: float, y: float) -> str:
    v = "top" if y < 0.33 else ("bottom" if y > 0.67 else "middle")
    h = "left" if x < 0.33 else ("right" if x > 0.67 else "centre")
    return f"{v} {h}" if h != "centre" else (f"{v} centre" if v != "middle" else "centre")


TAIL_IOU = 0.70         # 5.66.1: a back drawing that differs by a tail still covers this much of the front's outline


def _only_a_tail(r: dict) -> bool:
    """Is a front/back disagreement (a: front, b: back) the tail that only the back can show? Then the back has a patch
    in the lower part of the body that the front lacks, and the front has none of its own. (The King's first sheet had
    his tail beside him in front as well: that one is still a conflict.)"""
    per = r.get("per") or {}
    b, a = per.get("b"), per.get("a")
    return bool(b and b["thick"] >= AGREE_THICK and b["y"] > 0.35 and r["iou"] >= TAIL_IOU
                and not (a and a["thick"] >= AGREE_THICK and a["area"] >= AGREE_AREA))


def shape_view_check(drawings: dict, anchor: str, extra: list, need_check: bool = False, tail: bool = False,
                     keep_front: bool = False) -> tuple:
    """Which of the extra drawings may shape the model with the anchor (5.38.5). Front and back are compared, and
    left and right. When a pair disagrees, the drawing that shows the extra part is left out of the shape (5.38.6:
    the back was always the one dropped), never the anchor: with the anchor in the pair, its partner goes. A left-out
    drawing still paints and checks the model. need_check (the "auto" default): an extra drawing whose partner is
    missing, or that could not be compared, is left out too, since nothing says it agrees.
    tail (5.66.1): the character has one, so a part low on the body that only the back drawing shows is no conflict.
    keep_front: the back is the one left out, whichever shows the extra part (a four-legged animal's front drawing is the
    only one with its face and both horns: BS-BISONCHIEF was built without it and got a third horn).
    -> (kept views, {view: reason left out}, notes)."""
    keep, out, notes = list(extra), {}, []
    have = {_view_key(k): v for k, v in drawings.items() if v and Path(v).is_file()}
    checked = set()
    for a, b in (("front", "back"), ("left", "right")):
        if not ({a, b} & (set(keep) | {anchor})):
            continue
        if a not in have or b not in have:
            continue
        try:
            r = mirror_agreement(have[a], have[b])
        except Exception as exc:  # noqa: BLE001
            notes.append(f"the {a} and {b} drawings could not be compared ({str(exc)[:60]})")
            continue
        if not r:
            continue
        checked |= {a, b}
        if not r["disagree"]:
            continue
        if tail and a == "front" and _only_a_tail(r):
            notes.append("the back drawing shows the tail, which the front cannot: it shapes the model")
            continue
        pt = r["part"] or {}
        thick = pt.get("thick", 0) >= AGREE_THICK
        shown = (a if pt.get("in") == "a" else b) if thick else b
        other = b if shown == a else a
        drop = other if shown == anchor else shown
        if keep_front and a == "front":
            drop = "back"
        if drop not in keep:
            continue
        keep.remove(drop)
        where = _picture_spot(pt.get("x", 0.5), pt.get("y", 0.5)) if pt else ""
        out[drop] = (f"the {a} and {b} drawings disagree (mirrored outlines match {r['iou']:.2f}"
                     + (f"; the {shown} drawing shows a part at the {where} of the {a} picture that the {other} "
                        "drawing does not have there" if thick else "") + ")")
    if need_check:
        for v in list(keep):
            if v not in checked:
                keep.remove(v)
                partner = {"front": "back", "back": "front", "left": "right", "right": "left"}.get(v, "?")
                out[v] = (f"there is no {partner} drawing to check the {v} drawing against"
                          if partner not in have else f"the {v} drawing could not be checked against the {partner} one")
    return keep, out, notes


# 5.38.5 lenses. A glasses frame comes out of the shape model as an open wire loop: no lens surface, so the
# background shows through the rims from the side and the drawing's dark lens is painted on the face behind
# (reviewed on every Bear build). A lens hole is found in the front view: a region seen much deeper than the thin
# geometry closing round it. When the front drawing shows a solid, tinted lens there (dark and even), a flat lens
# is added inside the rim, showing what is painted behind it. A see-through lens (an eye seen through a monocle, light
# reading glasses) is left open: what is painted behind it is what the drawing shows.
LENS_RES = 1024
LENS_GAP = 0.02         # the lens hole is this much deeper than the rim round it (share of the model size)
LENS_THIN = 0.02        # geometry this thin (share of the model size) can be a rim
LENS_AREA = (0.0015, 0.08)   # share of the front picture (a chain link's opening is smaller)
LENS_TOP = 0.42         # glasses sit on the head: the hole's centre is in the top of the front picture
LENS_CLOSER = 0.7       # share of the ring round the hole that is in front of it
LENS_RIM_THIN = 0.6     # share of the ring that is thin geometry
LENS_DARK = 80          # drawing's lens: median luminance below this ...
LENS_EVEN = 32          # ... and luminance spread below this: a solid tinted lens
LENS_GRID = 6           # spacing (front-view pixels) of the lens surface's inner points
LENS_TINT_MIN = 0.35    # the face behind a lens is darkened at most to this share of its brightness
LENS_UV_SPAN = 0.02     # a lens triangle whose corners lie further apart than this in the colour map takes one colour


def _thin_faces(pos: np.ndarray, faces: np.ndarray, thin: float, n: int = 200000, seed: int = 0) -> np.ndarray:
    """Faces with an opposite-facing surface within `thin` behind them (a wire, a rim, an ear flap)."""
    from scipy.spatial import cKDTree
    v0, v1, v2 = pos[faces[:, 0]], pos[faces[:, 1]], pos[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    area = np.linalg.norm(fn, axis=1) * 0.5
    fn = fn / (2 * area[:, None] + 1e-12)
    rng = np.random.default_rng(seed)
    fi = rng.choice(len(faces), n, p=area / max(area.sum(), 1e-12))
    a, b = rng.random(n), rng.random(n)
    m = a + b > 1
    a[m], b[m] = 1 - a[m], 1 - b[m]
    pts = v0[fi] + a[:, None] * (v1[fi] - v0[fi]) + b[:, None] * (v2[fi] - v0[fi])
    pn = fn[fi]
    c = (v0 + v1 + v2) / 3
    # asked from half the thickness inside the surface: the face's own side is thin/2 away from there, so whatever is
    # within thin/2 is another surface behind it (the asking from the surface itself is crowded out by its own side)
    q = c - fn * (thin * 0.5)
    k = 16
    d, idx = cKDTree(pts).query(q, k=k, distance_upper_bound=thin * 0.55, workers=-1)
    out = np.zeros(len(faces), bool)
    for j in range(k):
        ii = np.nonzero(np.isfinite(d[:, j]))[0]
        sel = idx[ii, j]
        opp = np.einsum("ij,ij->i", pn[sel], fn[ii]) < -0.3
        out[ii[opp]] = True
    return out


def find_lenses(glb: Path, front_drawing=None) -> dict:
    """Lens holes in the front view (see LENS_*): {"holes": [{"mask", "depth", "solid", "colour", ...}], "render":
    (lo, sc, right, down, toward, size)}. With the front drawing, each hole is sampled there: solid when the drawing
    shows an even, dark lens."""
    import cv2
    gltf, binary, pos, faces, uv, nrm, img_i = _load(Path(glb))
    R = LENS_RES
    right, down, toward = _basis("front")
    xy = np.stack([pos @ right, pos @ down], axis=1)
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    size = float((hi - lo).max())
    sc = (R - 16) / max(size, 1e-9)
    ids, zb = _render((xy - lo) * sc + 8, -(pos @ toward), faces, R)
    occ = ids >= 0
    thin = _thin_faces(pos, faces, LENS_THIN * float(np.ptp(pos, axis=0).max()))
    tmask = np.zeros_like(occ)
    tmask[occ] = thin[ids[occ]]
    nf = np.where(occ, -zb, (-zb[occ]).min() - size).astype(np.float32)
    k = int(R * 0.08) | 1
    closed = cv2.erode(cv2.dilate(nf, np.ones((k, k), np.uint8)), np.ones((k, k), np.uint8))
    deep = occ & (closed - nf > LENS_GAP * size) & ~tmask
    # a wide opening (goggles) is wider than the closing reaches: what a loop of thin geometry closes round counts
    loops = cv2.morphologyEx(tmask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)
    m_, l_, s_, _c = cv2.connectedComponentsWithStats((~loops).astype(np.uint8), connectivity=4)
    for j in range(1, m_):
        x_, y_, w_, h_ = s_[j, :4]
        if x_ == 0 or y_ == 0 or x_ + w_ >= R or y_ + h_ >= R:
            continue                                # reaches the picture's edge: outside, not inside a loop
        deep |= (l_ == j) & occ
    n, lab, st, cen = cv2.connectedComponentsWithStats(deep.astype(np.uint8), connectivity=8)
    holes = []
    used = set()
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA] / (R * R)
        if not LENS_AREA[0] <= a <= LENS_AREA[1] or cen[i][1] / R > LENS_TOP:
            continue
        reg = lab == i
        # a rim with a sliver of geometry across it (a lump of the frame, the eye behind) splits the opening:
        # the neighbouring pieces that are deep behind the same rim join it
        near = cv2.dilate(reg.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)
        for j in np.unique(lab[near & (lab > 0) & (lab != i)]):
            if j in used or st[j, cv2.CC_STAT_AREA] > st[i, cv2.CC_STAT_AREA]:
                continue
            rj = lab == j
            rg = cv2.dilate(rj.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & ~rj & ~reg
            if rg.any() and float((nf[rg] > float(np.median(nf[rj])) + LENS_GAP * size).mean()) >= 0.5:
                reg = reg | rj
                used.add(int(j))
        ring = cv2.dilate(reg.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & ~reg
        hd = float(np.median(nf[reg]))
        closer = float((nf[ring] > hd + LENS_GAP * size).mean())
        rim_thin = float(tmask[ring].mean())
        if closer < LENS_CLOSER or rim_thin < LENS_RIM_THIN:
            continue
        rim = ring & tmask & (nf > hd + LENS_GAP * size)
        # the opening is everything the rim closes round, not only the deep middle: face surface that bulges up
        # close behind the rim (cheeks) shows through it too
        x0, y0, w0, h0 = cv2.boundingRect(reg.astype(np.uint8))
        px, py = int(w0 * 0.6) + 4, int(h0 * 0.6) + 4
        X0, Y0, X1, Y1 = max(0, x0 - px), max(0, y0 - py), min(R, x0 + w0 + px), min(R, y0 + h0 + py)
        loop = tmask[Y0:Y1, X0:X1].astype(np.uint8)
        loop = cv2.morphologyEx(loop, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        inner = (~loop.astype(bool)) & occ[Y0:Y1, X0:X1]
        m2, l2 = cv2.connectedComponents(inner.astype(np.uint8), connectivity=4)
        seeds = np.unique(l2[reg[Y0:Y1, X0:X1] & inner])
        seeds = seeds[seeds > 0]
        if len(seeds):
            opening = np.isin(l2, seeds)
            touches_edge = opening[0].any() or opening[-1].any() or opening[:, 0].any() or opening[:, -1].any()
            if not touches_edge and opening.sum() <= 3 * reg[Y0:Y1, X0:X1].sum():
                full = np.zeros_like(reg)
                full[Y0:Y1, X0:X1] = opening
                reg = reg | full
        # a deep rim (goggle-like) shows its inner walls between the opening and the frame's front: they slope back
        # from it, so they are the rim pixels next to the opening clearly behind the frame's front face
        front = float(np.median(nf[rim])) if rim.any() else float(np.median(nf[ring]))
        lip = cv2.dilate(nf, np.ones((9, 9), np.uint8))          # the nearest surface a few pixels round
        for _ in range(12):
            grow = cv2.dilate(reg.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~reg
            wall = grow & tmask & (nf < lip - 0.006 * size)
            if not wall.any():
                break
            reg = reg | wall
        holes.append({"mask": reg, "depth": front - max(0.006 * size, 0.3 * (front - hd)), "behind": hd,
                      "area": round(a, 4), "closer": round(closer, 2), "rim_thin": round(rim_thin, 2),
                      "x": round(float(cen[i][0]) / R, 2), "y": round(float(cen[i][1]) / R, 2),
                      "solid": None, "colour": None})
    if holes and front_drawing and Path(front_drawing).is_file():
        img = np.asarray(Image.open(front_drawing).convert("RGB").resize((RES, RES), Image.LANCZOS))
        fit = _fit_view(xy, -(pos @ toward), faces, _drawing_mask(img))
        if fit and fit[2] >= 0.55:
            s_, t_ = fit[0], fit[1]
            lum = img.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
            for h in holes:
                ys, xs = np.nonzero(cv2.erode(h["mask"].astype(np.uint8), np.ones((5, 5), np.uint8)))
                if len(xs) < 20:
                    ys, xs = np.nonzero(h["mask"])
                mx = (xs - 8) / sc + lo[0]
                my = (ys - 8) / sc + lo[1]
                dx = np.clip(np.round(mx * s_ + t_[0]).astype(int), 0, RES - 1)
                dy = np.clip(np.round(my * s_ + t_[1]).astype(int), 0, RES - 1)
                L = lum[dy, dx]
                h["drawn_lum"], h["drawn_spread"] = round(float(np.median(L)), 1), round(float(np.std(L)), 1)
                h["solid"] = bool(np.median(L) < LENS_DARK and np.std(L) < LENS_EVEN)
                h["colour"] = tuple(int(v) for v in np.median(img[dy, dx], axis=0))
    return {"holes": holes, "render": (lo, sc, right, down, toward, size)}


def cap_lenses(glb: Path, front_drawing, out: Optional[Path] = None) -> dict:
    """Add a lens in each solid lens hole find_lenses reports (see the LENS_* note): a surface set back inside the
    rim, each point taking the UV of the face straight behind it, so it shows the tint and the eyes painted there
    (5.38.6; 5.38.5 gave it one flat colour from the drawing, which hid the eyes). The colour map is not changed.
    -> {"lenses": n, "open": n see-through holes left open, "note"}."""
    import cv2
    glb = Path(glb)
    found = find_lenses(glb, front_drawing)
    solid = [h for h in found["holes"] if h["solid"]]
    res = {"lenses": 0, "open": sum(1 for h in found["holes"] if h["solid"] is False), "note": None}
    if not solid:
        return res
    gltf, binary = _read_glb(glb)
    _g, _b, pos, faces, uv, nrm, img_i = _load(glb)
    mesh_i = None
    for mi, mesh in enumerate(gltf["meshes"]):
        for prim in mesh["primitives"]:
            if prim.get("attributes", {}).get("POSITION") is not None and \
                    gltf["accessors"][prim["attributes"]["POSITION"]]["count"] == len(pos):
                mesh_i, P = mi, prim
    if mesh_i is None or "indices" not in P:
        return {**res, "note": "lens holes found but the model's layout is not one the lens step can extend"}
    m = _node_matrices(gltf).get(mesh_i, np.eye(4))
    if not np.allclose(m, np.eye(4)):
        return {**res, "note": "lens holes found but the model carries a node transform; no lenses added"}
    attrs = dict(P["attributes"])
    for name, ai in list(attrs.items()) + [("indices", P["indices"])]:
        acc = gltf["accessors"][ai]
        bv = gltf["bufferViews"][acc["bufferView"]]
        width = _NCOMP[acc["type"]] * np.dtype(_COMP[acc["componentType"]]).itemsize
        if acc.get("byteOffset", 0) or bv.get("byteStride", width) != width or "sparse" in acc or \
                bv["byteLength"] != acc["count"] * width or \
                sum(1 for a in gltf["accessors"] if a.get("bufferView") == acc["bufferView"]) != 1 or \
                (name != "indices" and acc["componentType"] != 5126):
            return {**res, "note": "lens holes found but the model's buffers are interleaved; no lenses added"}
    # the lens shows what is painted on the face behind it (the drawing's tint, with the eyes through it: 5.38.6,
    # a flat colour hid the eyes): each lens vertex takes the UV of the surface point straight behind it
    from scipy.spatial import Delaunay
    lo, sc, right, down, toward, msize = found["render"]
    R = LENS_RES
    xy = np.stack([pos @ right, pos @ down], axis=1)
    xyp = (xy - lo) * sc + 8
    ids, _zb = _render(xyp, -(pos @ toward), faces, R)
    new_pos, new_uv = [], []
    for h in solid:
        mask = cv2.dilate(h["mask"].astype(np.uint8), np.ones((5, 5), np.uint8))      # tuck under the rim
        cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            continue
        c = max(cs, key=cv2.contourArea)
        c = cv2.approxPolyDP(c, 2.0, True).reshape(-1, 2).astype(np.float64)
        if len(c) < 3:
            continue
        inner = cv2.erode(mask, np.ones((5, 5), np.uint8))
        gy, gx = np.mgrid[0:R:LENS_GRID, 0:R:LENS_GRID]
        keep = inner[gy, gx] > 0
        pts = np.concatenate([c, np.stack([gx[keep], gy[keep]], axis=1).astype(np.float64)])
        if len(pts) < 3:
            continue
        try:
            tri = Delaunay(pts).simplices
        except Exception:  # noqa: BLE001
            continue
        cen = pts[tri].mean(1)
        tri = tri[mask[np.clip(cen[:, 1].round().astype(int), 0, R - 1), np.clip(cen[:, 0].round().astype(int), 0, R - 1)] > 0]
        if not len(tri):
            continue
        P2 = pts[tri]
        cross = (P2[:, 1, 0] - P2[:, 0, 0]) * (P2[:, 2, 1] - P2[:, 0, 1]) - (P2[:, 1, 1] - P2[:, 0, 1]) * (P2[:, 2, 0] - P2[:, 0, 0])
        tri = np.where((cross > 0)[:, None], tri[:, [0, 2, 1]], tri)   # face the camera (picture y runs down)
        # the UV behind each point: the face the front view sees there, by its barycentric coordinates
        px = np.clip(pts[:, 0].round().astype(int), 0, R - 1)
        py = np.clip(pts[:, 1].round().astype(int), 0, R - 1)
        fid = ids[py, px]
        if (fid < 0).any():
            ok_ = fid >= 0
            if not ok_.any():
                continue
            nn = np.argmin(((pts[:, None, :] - pts[ok_][None]) ** 2).sum(-1), axis=1)
            fid = fid[ok_][nn]
        tv = xyp[faces[fid]]                                            # (n, 3, 2)
        v0, v1, v2 = tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0], pts - tv[:, 0]
        d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d11 = (v1 * v1).sum(1)
        d20 = (v2 * v0).sum(1); d21 = (v2 * v1).sum(1)
        den = np.where(np.abs(d00 * d11 - d01 * d01) < 1e-12, 1.0, d00 * d11 - d01 * d01)
        b1 = np.clip((d11 * d20 - d01 * d21) / den, 0, 1)
        b2 = np.clip((d00 * d21 - d01 * d20) / den, 0, 1)
        b0 = np.clip(1 - b1 - b2, 0, 1)
        bs = np.stack([b0, b1, b2], axis=1)
        bs /= np.maximum(bs.sum(1, keepdims=True), 1e-9)
        puv = (uv[faces[fid]] * bs[:, :, None]).sum(1)
        # points on the rim (the lens is tucked under it) would show the frame's black as specks along the lens
        # edge (5.38.7 on the GPU): they take the UV of the nearest point inside the opening
        inside = h["mask"][py, px]
        if inside.any() and (~inside).any():
            from scipy.spatial import cKDTree
            near = cKDTree(pts[inside]).query(pts[~inside], k=1, workers=-1)[1]
            puv[~inside] = puv[inside][near]
        X = (pts[:, 0] - 8) / sc + lo[0]
        Y = (pts[:, 1] - 8) / sc + lo[1]
        P3 = X[:, None] * right + Y[:, None] * down + h["depth"] * toward
        # every triangle has its own corners, so a triangle whose corners fall on different UV islands can take
        # one colour (its first corner's) instead of a smear across the colour map
        tuv = puv[tri]                                                   # (t, 3, 2)
        span = np.max(np.linalg.norm(tuv - tuv[:, :1], axis=2), axis=1)
        tuv = np.where((span > LENS_UV_SPAN)[:, None, None], tuv[:, :1].repeat(3, axis=1), tuv)
        new_pos.append(P3[tri].reshape(-1, 3))
        new_uv.append(tuv.reshape(-1, 2))
    if not new_pos:
        return res
    # the tint: the face behind the lens is darkened toward the drawing's lens (5.38.7 showed it about twice as light
    # as the drawing: reading glasses, not sunglasses). Only texels the front view sees inside an opening change;
    # the eye's detail stays, at the drawing's brightness
    replace = {}
    try:
        base = _image_array(gltf, binary, img_i)
        rgb = np.asarray(base.convert("RGB")).astype(np.float32)
        size = rgb.shape[0]
        tys, txs, tf, tb = _texel_map(uv, faces, size)
        tp = (pos[faces[tf]] * tb[:, :, None]).sum(1)
        q = (np.stack([tp @ right, tp @ down], axis=1) - lo) * sc + 8
        qx = np.clip(q[:, 0].round().astype(int), 0, R - 1)
        qy = np.clip(q[:, 1].round().astype(int), 0, R - 1)
        seen = ids[qy, qx] == tf
        changed = False
        for h in solid:
            if h.get("drawn_lum") is None:
                continue
            m = cv2.dilate(h["mask"].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            sel = seen & m[qy, qx]
            if sel.sum() < 20:
                continue
            col = rgb[tys[sel], txs[sel]]
            lum = col @ np.array([0.299, 0.587, 0.114], np.float32)
            k = float(np.clip(h["drawn_lum"] / max(float(np.median(lum)), 1.0), LENS_TINT_MIN, 1.0))
            if k < 0.95:
                rgb[tys[sel], txs[sel]] = col * k
                changed = True
        if changed:
            img_out = Image.fromarray(np.clip(rgb + 0.5, 0, 255).astype(np.uint8))
            if base.mode in ("RGBA", "LA"):
                img_out.putalpha(base.getchannel("A"))
            replace[img_i] = (_png_bytes(img_out), "image/png")
    except Exception as exc:  # noqa: BLE001
        import logging
        logging.getLogger("media-mcp.texproject").warning("lens tint skipped: %s", exc)
    V = np.concatenate(new_pos)
    T = np.arange(len(V)).reshape(-1, 3)
    nV = len(V)
    add = {"POSITION": V, "NORMAL": np.tile(toward, (nV, 1)), "TEXCOORD_0": np.concatenate(new_uv),
           "TANGENT": np.tile([right[0], right[1], right[2], 1.0], (nV, 1))}
    views_data = {}
    for name, ai in attrs.items():
        acc = gltf["accessors"][ai]
        old = _accessor(gltf, binary, ai).astype(np.float32)
        if name in add:
            extra = np.asarray(add[name], np.float32)[:, :old.shape[1]]
        else:                                  # any other attribute: repeat its first value
            extra = np.repeat(old[:1], nV, axis=0)
        allv = np.concatenate([old, extra])
        views_data[acc["bufferView"]] = allv.astype(np.float32).tobytes()
        acc["count"] = len(allv)
        if name == "POSITION":
            acc["min"] = [float(v) for v in allv.min(axis=0)]
            acc["max"] = [float(v) for v in allv.max(axis=0)]
    iacc = gltf["accessors"][P["indices"]]
    idx = _accessor(gltf, binary, P["indices"]).reshape(-1).astype(np.int64)
    allidx = np.concatenate([idx, (T + len(pos)).reshape(-1)])
    dt = np.uint32 if allidx.max() > 65535 or iacc["componentType"] == 5125 else np.uint16
    iacc["componentType"] = 5125 if dt == np.uint32 else 5123
    iacc["count"] = len(allidx)
    iacc.pop("min", None)
    iacc.pop("max", None)
    views_data[iacc["bufferView"]] = allidx.astype(dt).tobytes()
    _write_glb(Path(out) if out else glb, gltf, binary, replace, views_data=views_data)
    n = len(new_pos)
    res.update(lenses=n, note=f"{'a lens' if n == 1 else f'{n} lenses'} added inside the glasses rim"
               f"{'s' if n > 1 else ''} (the shape model leaves them open), showing the tint and eyes painted behind")
    return res


def orientation_scores(glb: Path, drawings: dict, yaws=(0.0, 90.0, 180.0, 270.0)) -> dict:
    """How well the model, turned by each yaw, matches the drawings' outlines: {yaw: mean outline IoU over the
    drawings}. drawings: {"front"/"left"/"back"/"right": framed png}. A side drawing tells front from back (the nose
    points the other way), the front drawing tells facing the camera from standing side-on."""
    pos, faces = _geometry(Path(glb))[:2]
    loaded = []
    for view, path in drawings.items():
        key = _view_key(view)
        if key in AZIMUTH and path and Path(path).is_file():
            img = np.asarray(Image.open(path).convert("RGB").resize((RES, RES), Image.LANCZOS))
            loaded.append((key, _drawing_mask(img)))
    scores = {}
    for yaw in yaws:
        p = pos @ _yaw(yaw).T
        vals = []
        for key, target in loaded:
            right, down, toward = _basis(key)
            fit = _fit_view(np.stack([p @ right, p @ down], axis=1), -(p @ toward), faces, target)
            vals.append(fit[2] if fit else 0.0)
        scores[float(yaw)] = round(float(np.mean(vals)), 3) if vals else 0.0
    return scores


def mirror_clean_half(path: Path, palette_from: Path, out: Optional[Path] = None, far: float = 26.0,
                      min_share: float = 0.10, min_gap: float = 0.06) -> dict:
    """A sheet's "wings spread" construction view often shows one wing in joint-plan colours (blue, green and red
    feather groups) for the rigger. Built and painted from as it is, the model gets one rainbow wing. This compares
    each half of the picture (left and right of the drawing's middle) with the colours of the character's front
    drawing: when one half holds clearly more colours the front drawing has none of, that half is replaced by the
    mirror image of the other. path: the framed spread view; palette_from: the framed front drawing.
    -> {"mirrored": bool, "side": "left" | "right" | None, "odd": {"left": share, "right": share}}."""
    import cv2
    from sheetviews import _background
    path = Path(path)
    img = np.asarray(Image.open(path).convert("RGB"))
    m = _drawing_mask(img)
    ref = np.asarray(Image.open(palette_from).convert("RGB").resize((512, 512), Image.LANCZOS))
    rm = _drawing_mask(ref)
    if m.sum() < 500 or rm.sum() < 500:
        return {"mirrored": False, "side": None, "odd": {}}
    pal, _ = _kmeans(_lab(ref[rm].astype(np.float32)), 10)
    lab = _lab(img.reshape(-1, 3).astype(np.float32)).reshape(img.shape)
    d = np.linalg.norm(lab[:, :, None, :] - pal[None, None, :, :], axis=3).min(axis=2)
    odd = (d > far) & m
    xs = np.nonzero(m.any(axis=0))[0]
    mid = int(round((xs.min() + xs.max()) / 2))
    # the body's own symmetry axis, not the middle of the box (a wing stretched further on one side moves the box):
    # the column about which the outline near the middle mirrors best
    span = int(xs.max() - xs.min())
    hw = max(8, int(0.12 * span))
    best = (-1.0, mid)
    for c in range(max(hw, mid - int(0.15 * span)), min(m.shape[1] - hw, mid + int(0.15 * span)) + 1):
        a, b = m[:, c - hw:c], m[:, c:c + hw][:, ::-1]
        u = np.logical_or(a, b).sum()
        v = float(np.logical_and(a, b).sum() / u) if u else 0.0
        if v > best[0] + 1e-9 or (abs(v - best[0]) <= 1e-9 and abs(c - mid) < abs(best[1] - mid)):
            best = (v, c)
    mid = best[1]
    share = {"left": float(odd[:, :mid].sum() / max(m[:, :mid].sum(), 1)),
             "right": float(odd[:, mid:].sum() / max(m[:, mid:].sum(), 1))}
    worse = max(share, key=share.get)
    better = "left" if worse == "right" else "right"
    res = {"mirrored": False, "side": None, "odd": {k: round(v, 3) for k, v in share.items()}}
    if share[worse] < min_share or share[worse] - share[better] < min_gap:
        return res
    H, W = m.shape
    outimg = img.copy()
    bg = _background(img).astype(np.uint8)
    half = min(mid, W - mid)
    if worse == "right":                       # the left half, mirrored, replaces the right
        src = img[:, mid - half:mid][:, ::-1]
        outimg[:, mid:] = bg
        outimg[:, mid:mid + half] = src
    else:
        src = img[:, mid:mid + half][:, ::-1]
        outimg[:, :mid] = bg
        outimg[:, mid - half:mid] = src
    # a soft join down the middle so the body shows no seam
    band = max(2, W // 256)
    blend = cv2.GaussianBlur(outimg, (0, 0), band)
    outimg[:, mid - band:mid + band] = blend[:, mid - band:mid + band]
    Image.fromarray(outimg).save(Path(out) if out else path)
    res.update(mirrored=True, side=worse)
    return res


def strip_rim_glow(path: Path, out: Optional[Path] = None, band_frac: float = 0.014, min_ring: float = 0.55) -> dict:
    """Concept art for elite variants has a soft gold glow drawn round the whole outline. Left in, the shape model
    builds a rim and the paint bakes it onto the skin as orange lines (EL-RHINO in the 2026-12-07 quality pass).
    A glow ring is: pixels in a thin band along the drawing's outline (holes between the legs included) that are
    yellow-gold, brighter than and clearly different from the drawing's own colour just inside them, round at least
    `min_ring` of the outline. When found, the gold is painted with the background (twice when the ring is wider than
    the band), and what it leaves standing apart from the drawing (the glow's pale outer edge) goes too. Only the
    gold is touched, so cream horns and spikes at the outline stay. A yellow character's own edge is not a ring: its
    edge has the colour of what lies just inside. -> {"stripped": bool, "ring": share}."""
    import cv2
    from scipy import ndimage
    from sheetviews import _background, _mask
    path = Path(path)
    img = np.asarray(Image.open(path).convert("RGB")).copy()
    bg = _background(img)
    H, W = img.shape[:2]
    r = max(3, int(round(band_frac * max(H, W))))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    k3 = np.ones((3, 3), np.uint8)

    def ring_of(im):
        m = cv2.morphologyEx(_mask(im, bg).astype(np.uint8), cv2.MORPH_OPEN, k3) > 0
        inner = cv2.erode(m.astype(np.uint8), k) > 0
        band = m & ~inner
        if band.sum() < 50 or inner.sum() < 50:
            return None
        f = im.astype(np.float32) / 255.0
        mx, mn = f.max(axis=2), f.min(axis=2)
        sat = (mx - mn) / np.maximum(mx, 1e-6)
        d = np.maximum(mx - mn, 1e-6)
        rr, gg, bb = f[..., 0], f[..., 1], f[..., 2]
        hue = np.where(mx == rr, ((gg - bb) / d) % 6, np.where(mx == gg, (bb - rr) / d + 2, (rr - gg) / d + 4)) * 60.0
        gold = (hue >= 22) & (hue <= 62) & (sat >= 0.22) & (mx >= 0.70)
        _, idx = ndimage.distance_transform_edt(~inner, return_indices=True)
        inside = im[idx[0], idx[1]].astype(np.float32)              # the drawing's colour just inside each pixel
        lab_d = np.linalg.norm(_lab(im.reshape(-1, 3).astype(np.float32)) - _lab(inside.reshape(-1, 3)), axis=1
                               ).reshape(H, W)
        brighter = mx > inside.max(axis=2) / 255.0 + 0.06
        glow = band & gold & (lab_d > 18.0) & brighter
        edge = m & ~(cv2.erode(m.astype(np.uint8), k3) > 0)
        near = cv2.dilate(glow.astype(np.uint8), k) > 0
        return m, inner, band, glow, float((edge & near).sum() / max(edge.sum(), 1))

    got = ring_of(img)
    if got is None or got[4] < min_ring:
        return {"stripped": False, "ring": round(got[4], 3) if got else 0.0}
    first = got[4]
    for n in range(2):
        m, inner, band, glow, ring = got
        if n and ring < min_ring / 2:
            break
        img[(cv2.dilate(glow.astype(np.uint8), k3) > 0) & band] = bg.astype(np.uint8)
        got = ring_of(img)
        if got is None:
            break
    # what the gold left standing apart from the drawing: thin pieces of the glow's pale outer edge
    m = _mask(img, bg)
    lab_, n_ = ndimage.label(m)
    if n_ > 1:
        sizes = np.bincount(lab_.ravel())
        sizes[0] = 0
        main = sizes.max()
        thick = cv2.erode(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r + 1, r + 1))) > 0
        solid = np.unique(lab_[thick])                       # pieces with real body to them
        for j in range(1, n_ + 1):
            if sizes[j] < 0.05 * main and j not in solid:
                img[lab_ == j] = bg.astype(np.uint8)
    Image.fromarray(img).save(Path(out) if out else path)
    return {"stripped": True, "ring": round(first, 3)}


def match_drawing_colours(glb: Path, drawings: dict, out: Optional[Path] = None, k: int = 8,
                          max_shift: float = 40.0, min_iou: float = 0.6) -> dict:
    """Pull the texture's colours back to the drawings'. UltraTex drifts: the Bear's cocoa-brown fur came out bright
    orange on two builds (the 2026-12-07 quality pass and the first 5.38.0 test). For every drawing that fits the
    model's outline from its side, each texel that side sees head-on is paired with the drawing's pixel there. The
    texture's colours are grouped (k-means in Lab), and each group that maps to ONE drawing colour (its pixels in the
    drawing agree with each other) is shifted by the difference of the medians: fur to fur, vest to vest. Groups that
    map to several colours (a misregistered edge, a pattern) stay as they are. The shift is applied over the whole
    texture, softly by colour, so the back and underside follow. drawings: {"front"/"left"/"back"/"right": png}.
    -> {"shifted": bool, "groups": n shifted, "largest": biggest shift in Lab units, "views": [used]}."""
    import cv2
    glb = Path(glb)
    gltf, binary, pos, faces, uv, _nrm, img_i = _load(glb)
    base = _image_array(gltf, binary, img_i)
    alpha = base.getchannel("A") if base.mode in ("RGBA", "LA") else None
    rgb = np.asarray(base.convert("RGB")).astype(np.float32)
    H0, W0 = rgb.shape[:2]
    size = max(H0, W0)
    if H0 != W0:
        rgb = np.asarray(base.convert("RGB").resize((size, size), Image.LANCZOS)).astype(np.float32)
    ys, xs, f, bary = _texel_map(uv, faces, size)
    p3 = (pos[faces[f]] * bary[:, :, None]).sum(1)
    fn = np.cross(pos[faces[:, 1]] - pos[faces[:, 0]], pos[faces[:, 2]] - pos[faces[:, 0]])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    n3 = fn[f]
    extent = float(np.ptp(pos, axis=0).max()) or 1.0
    tex_c, draw_c, used = [], [], []
    for view, path in drawings.items():
        key = _view_key(view)
        if key not in AZIMUTH or not path or not Path(path).is_file():
            continue
        img = np.asarray(Image.open(path).convert("RGB").resize((RES, RES), Image.LANCZOS))
        target = _drawing_mask(img)
        right, down, toward = _basis(key)
        xy0 = np.stack([pos @ right, pos @ down], axis=1)
        depth = -(pos @ toward)
        fit = _fit_view(xy0, depth, faces, target)
        if not fit or fit[2] < min_iou:
            continue
        sc, t, _iou = fit
        _ids, zb = _render(xy0 * sc + t, depth, faces, RES)
        pq = np.stack([p3 @ right, p3 @ down], axis=1) * sc + t
        px = np.clip(np.round(pq[:, 0]).astype(int), 0, RES - 1)
        py = np.clip(np.round(pq[:, 1]).astype(int), 0, RES - 1)
        inner = cv2.erode(target.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0     # away from the outline
        sel = (n3 @ toward > 0.5) & (-(p3 @ toward) <= zb[py, px] + HYB_VIS_TOL * extent) & inner[py, px]
        if sel.sum() < 200:
            continue
        tex_c.append(rgb[ys[sel], xs[sel]])
        draw_c.append(img[py[sel], px[sel]].astype(np.float32))
        used.append(key)
    res = {"shifted": False, "groups": 0, "largest": 0.0, "views": used}
    if not tex_c:
        return res
    lab_t, lab_d = _lab(np.concatenate(tex_c)), _lab(np.concatenate(draw_c))
    if len(lab_t) > 60000:                                   # plenty for medians
        pick = np.random.default_rng(0).choice(len(lab_t), 60000, replace=False)
        lab_t, lab_d = lab_t[pick], lab_d[pick]
    centres, idx = _kmeans(lab_t.astype(np.float64), k)
    deltas = np.zeros((len(centres), 3))
    for c in range(len(centres)):
        m = idx == c
        if m.sum() < 0.01 * len(lab_t):
            continue
        med_d = np.median(lab_d[m], axis=0)
        spread = float(np.median(np.linalg.norm(lab_d[m] - med_d, axis=1)))
        if spread > 14.0:                                    # this colour lands on several drawing colours: leave it
            continue
        d = med_d - np.median(lab_t[m], axis=0)
        n = float(np.linalg.norm(d))
        if n < 4.0:
            continue
        deltas[c] = d * min(1.0, max_shift / n)
    shifted = int((np.linalg.norm(deltas, axis=1) > 0).sum())
    if not shifted:
        return res
    lab_all = _lab(rgb.reshape(-1, 3)).astype(np.float64)
    d2 = ((lab_all[:, None, :] - centres[None, :, :]) ** 2).sum(-1)
    w = np.exp(-(d2 - d2.min(axis=1, keepdims=True)) / (2 * 9.0 ** 2))
    w /= w.sum(axis=1, keepdims=True)
    new = np.clip(_rgb((lab_all + w @ deltas).astype(np.float32)), 0, 255).reshape(size, size, 3).astype(np.uint8)
    img_out = Image.fromarray(new)
    if (H0, W0) != (size, size):
        img_out = img_out.resize((W0, H0), Image.LANCZOS)
    if alpha is not None:
        img_out.putalpha(alpha)
    _write_glb(Path(out) if out else glb, gltf, binary, {img_i: (_png_bytes(img_out), "image/png")})
    res.update(shifted=True, groups=shifted, largest=round(float(np.linalg.norm(deltas, axis=1).max()), 1))
    return res


INV_DENSE = 0.30       # share of edge pixels in a window of the painted model that counts as "busy"
INV_CALM = 0.12        # ... where the drawing (anywhere near) and the Hi3D paint have at most this share
INV_MIXED = 25.0       # Lab spread (10th to 90th percentile) of the drawing over a patch above which it shows two parts
INV_MAX_SHARE = 0.08   # more of a view flagged than this: the drawing doesn't register, nothing is changed
# a small patch of a colour no drawing shows there (drop_stray_colour, 5.66.3)
STRAY_MIN_IOU = 0.7     # the drawing fits the model's outline this well
STRAY_REACH = 0.03      # drawn colours this near (share of the picture) count as shown there
STRAY_HUE = 26.0        # hue and colourfulness (Lab a, b) this far from every one of them is stray
STRAY_MIN = 0.0002      # a patch covers this share of the outline at least ...
STRAY_MAX = 0.02        # ... and at most
STRAY_EDGE = 0.017      # it is taken out this far past its edge (its painted dark outline goes with it)
STRAY_PLAIN = 14.0      # the surface around it varies less than this in hue
INV_MIN_IOU = 0.6      # a drawing is used down to this outline match: every patch is still checked pixel by pixel
#                        against the drawing being calm all round it (5.38.6: the King's back drawing matches 0.69
#                        because of his tail, and the logo Hi3D invented on his cape back was never looked at)


def _edge_density(lum: np.ndarray, mask: np.ndarray, win: int, g: float = 10.0) -> np.ndarray:
    """Share of pixels with a clear brightness step in a win x win window, counted inside mask."""
    import cv2
    lum = cv2.GaussianBlur(lum.astype(np.float32), (0, 0), 0.8)
    gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3)
    e = ((np.hypot(gx, gy) / 4.0) > g) & mask
    num = cv2.boxFilter(e.astype(np.float32), -1, (win, win))
    den = cv2.boxFilter(mask.astype(np.float32), -1, (win, win))
    return num / np.maximum(den, 1e-3)


def drop_invented_detail(glb: Path, hi3d_glb: Path, drawings: dict, out: Optional[Path] = None,
                         min_iou: float = INV_MIN_IOU) -> dict:
    """Take out decoration UltraTex painted that no drawing shows (5.38.2: a ridged, vent-like rectangle under a
    bear's tail, on plain fur in the back drawing). For every drawing that fits the model's outline from its side
    (IoU >= min_iou): the painted model and the Hi3D-painted model are drawn from that side, and a patch counts as
    invented when the painted model is busy there (many fine edges), the drawing is calm there and all around it
    (so a small misregistration can't hide drawn detail), and Hi3D's paint is calm too. Those texels take Hi3D's
    colours, moved to the tone of UltraTex's paint around the patch. Both GLBs must be the same mesh and UV layout.
    -> {"patches": n, "share": share of the surface repainted, "views": [views a patch was found in]}."""
    import cv2
    from scipy import ndimage
    glb, hi3d_glb = Path(glb), Path(hi3d_glb)
    gltf, binary, pos, faces, uv, _nrm, img_i = _load(glb)
    g2, b2, pos2, faces2, uv2, _n2, img2_i = _load(hi3d_glb)
    res = {"patches": 0, "share": 0.0, "views": []}
    if not (pos.shape == pos2.shape and faces.shape == faces2.shape and np.allclose(uv, uv2, atol=1e-6)):
        return res
    base = _image_array(gltf, binary, img_i)
    rgb = np.asarray(base.convert("RGB")).astype(np.float32)
    if rgb.shape[0] != rgb.shape[1]:
        return res
    size = rgb.shape[0]
    hi = np.asarray(_image_array(g2, b2, img2_i).convert("RGB").resize((size, size), Image.LANCZOS)).astype(np.float32)
    ys, xs, f, bary = _texel_map(uv, faces, size)
    p3 = (pos[faces[f]] * bary[:, :, None]).sum(1)
    fn = np.cross(pos[faces[:, 1]] - pos[faces[:, 0]], pos[faces[:, 2]] - pos[faces[:, 0]])
    a3 = 0.5 * np.linalg.norm(fn, axis=1)
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    n3 = fn[f]
    extent = float(np.ptp(pos, axis=0).max()) or 1.0
    tuv = uv[faces] * size
    auv = 0.5 * np.abs((tuv[:, 1, 0] - tuv[:, 0, 0]) * (tuv[:, 2, 1] - tuv[:, 0, 1])
                       - (tuv[:, 2, 0] - tuv[:, 0, 0]) * (tuv[:, 1, 1] - tuv[:, 0, 1]))
    ta = (a3 / np.maximum(auv, 1e-9))[f]
    ut_t, hi_t = rgb[ys, xs], hi[ys, xs]
    weight = np.zeros(len(p3), np.float32)
    flat = np.zeros(len(p3), np.float32)        # patches where Hi3D's paint is busy too: no shading from it
    win = (RES // 40) | 1
    for view, path in (drawings or {}).items():
        key = _view_key(view)
        if key not in AZIMUTH or not path or not Path(path).is_file():
            continue
        img = np.asarray(Image.open(path).convert("RGB").resize((RES, RES), Image.LANCZOS))
        target = _drawing_mask(img)
        right, down, toward = _basis(key)
        xy0 = np.stack([pos @ right, pos @ down], axis=1)
        depth = -(pos @ toward)
        fit = _fit_view(xy0, depth, faces, target)
        if not fit or fit[2] < min_iou:
            continue
        sc, t, _iou = fit
        _ids, zb = _render(xy0 * sc + t, depth, faces, RES)
        pq = np.stack([p3 @ right, p3 @ down], axis=1) * sc + t
        px = np.clip(np.round(pq[:, 0]).astype(int), 0, RES - 1)
        py = np.clip(np.round(pq[:, 1]).astype(int), 0, RES - 1)
        sel = (n3 @ toward > 0.3) & (-(p3 @ toward) <= zb[py, px] + HYB_VIS_TOL * extent)
        if sel.sum() < 500:
            continue
        got = np.zeros((RES, RES), bool)
        got[py[sel], px[sel]] = True
        d, (iy, ix) = ndimage.distance_transform_edt(~got, return_indices=True)
        seen = got | (d <= 2)
        lum_m = np.zeros((RES, RES), np.float32)
        lum_h = np.zeros((RES, RES), np.float32)
        lum_m[py[sel], px[sel]] = ut_t[sel].mean(1)
        lum_h[py[sel], px[sel]] = hi_t[sel].mean(1)
        lum_m, lum_h = lum_m[iy, ix], lum_h[iy, ix]
        inner = cv2.erode(seen.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        t_in = cv2.erode(target.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        d_m = _edge_density(lum_m, inner, win)
        d_h = _edge_density(lum_h, inner, win)
        d_d = cv2.dilate(_edge_density(img.astype(np.float32).mean(2), t_in, win), np.ones((3 * win, 3 * win), np.uint8))
        # Hi3D's paint is not asked to be calm (5.38.6): where no drawing reference reached, the paint IS Hi3D's,
        # and the King's cape logo was Hi3D's own invention
        flag = (d_m >= INV_DENSE) & (d_d <= INV_CALM) & inner & t_in
        busy_h = d_h > INV_CALM
        n, lab, st, _c = cv2.connectedComponentsWithStats(flag.astype(np.uint8), 8)
        keep = np.zeros((RES, RES), np.uint8)
        hi_busy = np.zeros((RES, RES), np.uint8)
        found = 0
        d_lab = _lab(img.reshape(-1, 3).astype(np.float32)).reshape(RES, RES, 3)
        for i in range(1, n):
            if st[i, 4] < win * win:
                continue
            comp = cv2.dilate((lab == i).astype(np.uint8), np.ones((win, win), np.uint8)) > 0
            # the drawing is one colour across the patch: two drawn parts meeting there (the edge of a vest on the
            # fur) means the busy paint may be that edge, misregistered (5.38.3: the Bear's vest edge was repainted
            # into a lilac smear)
            dl = d_lab[comp & t_in]
            if len(dl) and float(np.linalg.norm(np.percentile(dl, 90, axis=0) - np.percentile(dl, 10, axis=0))) > INV_MIXED:
                continue
            keep[lab == i] = 1
            if busy_h[lab == i].mean() > 0.5:
                hi_busy[lab == i] = 1
            found += 1
        if not found or keep.sum() > INV_MAX_SHARE * max(int(inner.sum()), 1):
            continue
        keep = cv2.dilate(keep, np.ones((win, win), np.uint8))            # the density window shrinks a patch
        soft = cv2.GaussianBlur(keep.astype(np.float32), (0, 0), 3.0)
        near = (n3 @ toward > 0.0) & (-(p3 @ toward) <= zb[py, px] + HYB_VIS_TOL * extent)   # round the patch's edge too
        w_v = np.where(near, soft[py, px], 0.0)
        weight = np.maximum(weight, w_v)
        hb = cv2.dilate(hi_busy, np.ones((win, win), np.uint8)) > 0
        flat = np.maximum(flat, np.where(near & hb[py, px], 1.0, 0.0))
        res["patches"] += found
        res["views"].append(key)
    if not res["patches"]:
        return res
    core = weight > 0.5
    ring = (weight > 0.02) & (weight < 0.3)
    # the fill: the drawing shows this surface plain, so the paint around the patch has its colour; Hi3D gives only
    # the light and shade (5.38.3: Hi3D's own colour there was the vest's and left a lilac smear on the Bear's fur)
    hi_lab = _lab(hi_t)
    base_ = ring if ring.sum() >= 50 else core
    if base_.sum() >= 50:
        ring_ut = np.median(_lab(ut_t[base_]), axis=0)
        fill = np.repeat(ring_ut[None, :], len(hi_lab), axis=0)
        shade = hi_lab[:, 0] - np.median(hi_lab[core if core.sum() >= 50 else base_, 0])
        fill[:, 0] = ring_ut[0] + np.clip(shade, -12.0, 12.0) * (1.0 - flat)
        hi_lab = fill
    new_t = ut_t * (1 - weight[:, None]) + _rgb(hi_lab) * weight[:, None]
    new = rgb.copy()
    new[ys, xs] = new_t
    ins = np.zeros((size, size), bool)
    ins[ys, xs] = True
    new = _fill_gutters(new, ins, reach=max(4, round(8 * size / 1024.0)))
    img_out = Image.fromarray(np.clip(new + 0.5, 0, 255).astype(np.uint8))
    if base.mode in ("RGBA", "LA"):
        img_out.putalpha(base.getchannel("A"))
    _write_glb(Path(out) if out else glb, gltf, binary, {img_i: (_png_bytes(img_out), "image/png")})
    res["share"] = round(float((weight * ta).sum() / max(float(ta.sum()), 1e-12)), 4)
    return res


def drop_stray_colour(glb: Path, drawings: dict, out: Optional[Path] = None, min_iou: float = STRAY_MIN_IOU) -> dict:
    """Take out small patches of a colour no drawing shows there (5.66.3: three red, wound-like patches on the
    Rhino's grey rump, in the colour of his neckerchief; drop_invented_detail looks for busy paint only and
    match_drawing_colours moves whole colours, so both passed them). For every drawing that fits the model's outline
    from its side: a texel is stray when no drawn colour within STRAY_REACH of its place has its hue. A patch of
    stray texels goes when it is small, lies inside one plain surface the drawing agrees with (never at the outline
    or next to another part: a bow drawn from another angle is stray at its edge, not an island), and no other
    drawing shows its colour there. It is filled from the paint around it.
    -> {"patches": n, "share": share of the surface repainted, "views": [views a patch was found in]}."""
    import cv2
    from scipy import ndimage
    glb = Path(glb)
    res = {"patches": 0, "share": 0.0, "views": []}
    gltf, binary, pos, faces, uv, _nrm, img_i = _load(glb)
    base = _image_array(gltf, binary, img_i)
    rgb = np.asarray(base.convert("RGB")).astype(np.float32)
    if rgb.shape[0] != rgb.shape[1]:
        return res
    size = rgb.shape[0]
    ys, xs, f, bary = _texel_map(uv, faces, size)
    p3 = (pos[faces[f]] * bary[:, :, None]).sum(1)
    fn = np.cross(pos[faces[:, 1]] - pos[faces[:, 0]], pos[faces[:, 2]] - pos[faces[:, 0]])
    a3 = 0.5 * np.linalg.norm(fn, axis=1)
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    n3 = fn[f]
    extent = float(np.ptp(pos, axis=0).max()) or 1.0
    paint = rgb[ys, xs]
    ab = _lab(paint)[:, 1:]
    q, reach = 4, max(1, int(round(STRAY_REACH * RES / 4)))
    small = RES // q
    seen_views = []
    shown = np.zeros(len(p3), bool)            # some drawing shows this texel's colour at its place
    for view, path in (drawings or {}).items():
        key = _view_key(view)
        if key not in AZIMUTH or not path or not Path(path).is_file():
            continue
        img = np.asarray(Image.open(path).convert("RGB").resize((RES, RES), Image.LANCZOS))
        target = _drawing_mask(img)
        right, down, toward = _basis(key)
        depth = -(pos @ toward)
        xy0 = np.stack([pos @ right, pos @ down], axis=1)
        fit = _fit_view(xy0, depth, faces, target)
        if not fit or fit[2] < min_iou:
            continue
        sc, t, _iou = fit
        ids, zb = _render(xy0 * sc + t, depth, faces, RES)
        pq = np.stack([p3 @ right, p3 @ down], axis=1) * sc + t
        px = np.clip(np.round(pq[:, 0]).astype(int), 0, RES - 1)
        py = np.clip(np.round(pq[:, 1]).astype(int), 0, RES - 1)
        near = -(p3 @ toward) <= zb[py, px] + HYB_VIS_TOL * extent
        sel = near & (n3 @ toward > 0.1)
        if sel.sum() < 500:
            continue
        got = np.zeros((RES, RES), bool)
        got[py[sel], px[sel]] = True
        iy, ix = ndimage.distance_transform_edt(~got, return_distances=False, return_indices=True)
        pic = np.zeros((RES, RES, 3), np.float32)
        pic[py[sel], px[sel]] = paint[sel]
        pic = pic[iy, ix]
        # the least hue difference to any drawn colour near the place, at a quarter of the size
        mab = cv2.resize(_lab(pic.reshape(-1, 3)).reshape(RES, RES, 3)[..., 1:].astype(np.float32), (small, small),
                         interpolation=cv2.INTER_AREA)
        dab = _lab(img.reshape(-1, 3).astype(np.float32)).reshape(RES, RES, 3)[::q, ::q, 1:].astype(np.float32)
        dm = target[::q, ::q]
        pad = np.pad(dab, ((reach, reach), (reach, reach), (0, 0)))
        padm = np.pad(dm, reach)
        least = np.full((small, small), 1e3, np.float32)
        for dy in range(-reach, reach + 1):
            for dx in range(-reach, reach + 1):
                if dy * dy + dx * dx > reach * reach:
                    continue
                y_, x_ = reach + dy, reach + dx
                d = np.linalg.norm(mab - pad[y_: y_ + small, x_: x_ + small], axis=2)
                d[~padm[y_: y_ + small, x_: x_ + small]] = 1e3
                least = np.minimum(least, d)
        least = cv2.resize(least, (RES, RES), interpolation=cv2.INTER_LINEAR)
        sil = ids >= 0
        shown |= sel & (n3 @ toward > 0.3) & (least[py, px] < STRAY_HUE)
        seen_views.append((key, toward, pic, least, sil, sel, near, px, py))
    weight = np.zeros(len(p3), np.float32)
    fill = paint.copy()
    pad_px = max(3, int(STRAY_EDGE * RES))
    for key, toward, pic, least, sil, sel, near, px, py in seen_views:
        flag = ((least >= STRAY_HUE) & sil).astype(np.uint8)
        # a grown patch swallows its own dark outline and the slivers between its pieces
        flag = cv2.morphologyEx(flag, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, lab, st, _c = cv2.connectedComponentsWithStats(flag, 8)
        area = float(sil.sum())
        hole = np.zeros((RES, RES), np.uint8)
        found = 0
        for i in range(1, n):
            if not STRAY_MIN * area <= st[i, 4] <= STRAY_MAX * area:
                continue
            comp = (lab == i).astype(np.uint8)
            grown = cv2.dilate(comp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad_px + 1,) * 2)) > 0
            ring = (cv2.dilate(grown.astype(np.uint8),
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad_px + 1,) * 2)) > 0) & ~grown
            if (~sil & (ring | grown)).any() or (least[ring] >= STRAY_HUE * 0.6).mean() > 0.03:
                continue
            rl = _lab(pic[ring])
            if float(np.linalg.norm(np.percentile(rl[:, 1:], 90, axis=0) - np.percentile(rl[:, 1:], 10, axis=0))) \
                    > STRAY_PLAIN:
                continue                                     # not one plain surface all round it
            on = sel & (lab[py, px] == i)
            if not on.any() or shown[on].mean() > 0.2:
                continue                                     # another drawing shows it
            hole[grown] = 255
            found += 1
        if not found:
            continue
        filled = cv2.inpaint(np.clip(pic + 0.5, 0, 255).astype(np.uint8), hole, 5, cv2.INPAINT_TELEA)
        filled = np.where(hole[..., None] > 0, cv2.GaussianBlur(filled, (0, 0), 3.0), filled).astype(np.float32)
        soft = cv2.GaussianBlur((hole > 0).astype(np.float32), (0, 0), 1.5)
        soft = np.where(hole > 0, np.maximum(soft, 0.6), soft)
        w = np.where(near & (n3 @ toward > 0.0), soft[py, px], 0.0)
        w = np.where((hole[py, px] > 0) & (w > 0), np.minimum(1.0, w * 1.6), w).astype(np.float32)
        take = w > weight
        fill[take] = filled[py[take], px[take]]
        weight = np.maximum(weight, w)
        res["patches"] += found
        res["views"].append(key)
    if not res["patches"]:
        return res
    new = rgb.copy()
    new[ys, xs] = paint * (1 - weight[:, None]) + fill * weight[:, None]
    ins = np.zeros((size, size), bool)
    ins[ys, xs] = True
    new = _fill_gutters(new, ins, reach=max(4, round(8 * size / 1024.0)))
    img_out = Image.fromarray(np.clip(new + 0.5, 0, 255).astype(np.uint8))
    if base.mode in ("RGBA", "LA"):
        img_out.putalpha(base.getchannel("A"))
    _write_glb(Path(out) if out else glb, gltf, binary, {img_i: (_png_bytes(img_out), "image/png")})
    nt = np.maximum(np.bincount(f, minlength=len(faces)), 1)
    ta = (a3 / nt)[f]
    res["share"] = round(float((weight * ta).sum() / max(float(a3.sum()), 1e-12)), 4)
    return res


# ------------------------------------------------------------------ geometry

def _load(path: Path):
    """(positions, faces, uvs, normals per vertex, base colour image index, material) of the textured primitive."""
    gltf, binary = _read_glb(path)
    mats = _node_matrices(gltf)
    best = None
    for mi, mesh in enumerate(gltf.get("meshes", [])):
        for prim in mesh.get("primitives", []):
            a = prim.get("attributes", {})
            mat = gltf.get("materials", [{}])[prim["material"]] if "material" in prim else {}
            tex = (mat.get("pbrMetallicRoughness") or {}).get("baseColorTexture")
            if "TEXCOORD_0" not in a or tex is None or prim.get("mode", 4) != 4:
                continue
            n = gltf["accessors"][a["POSITION"]]["count"]
            if best is None or n > best[0]:
                best = (n, mi, prim, tex)
    if best is None:
        raise ValueError("the model has no textured, UV-mapped mesh")
    _, mi, prim, tex = best
    a = prim["attributes"]
    pos = _accessor(gltf, binary, a["POSITION"])[:, :3]
    m = mats.get(mi, np.eye(4))
    pos = pos @ m[:3, :3].T + m[:3, 3]
    uv = _accessor(gltf, binary, a["TEXCOORD_0"])[:, :2]
    if "indices" in prim:
        faces = _accessor(gltf, binary, prim["indices"]).reshape(-1, 3).astype(np.int64)
    else:
        faces = np.arange(len(pos)).reshape(-1, 3)
    if "NORMAL" in a:
        nrm = _accessor(gltf, binary, a["NORMAL"])[:, :3] @ m[:3, :3].T
    else:
        nrm = _vertex_normals(pos, faces)
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    img_i = gltf["textures"][tex["index"]]["source"]
    if tex.get("texCoord", 0) != 0:
        raise ValueError("the colour map uses a second UV set")
    return gltf, binary, pos, faces, uv, nrm, img_i


def _vertex_normals(pos, faces):
    fn = np.cross(pos[faces[:, 1]] - pos[faces[:, 0]], pos[faces[:, 2]] - pos[faces[:, 0]])
    vn = np.zeros_like(pos)
    for k in range(3):
        np.add.at(vn, faces[:, k], fn)
    return vn


def _view_key(view: str) -> str:
    return str(view).strip().lower().replace("-", "_").replace(" ", "_")


def _basis(view: str):
    """(right, down, toward) of the view's camera: image x along right, image y along down, toward = from the model
    toward the camera. Front +Z, left +X, back -Z, right -X, the diagonals between them; top looks down -Y with the
    front at the bottom of the picture."""
    v = _view_key(view)
    a = math.radians(AZIMUTH[v])
    e = math.radians(ELEVATION.get(v, 0.0))
    right = np.array([math.cos(a), 0.0, -math.sin(a)])
    toward = np.array([math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)])
    down = np.cross(right, toward)
    return right, down, toward


def _camera(view: str):
    right, _down, toward = _basis(view)
    return right, toward


def _render(xy: np.ndarray, depth: np.ndarray, faces: np.ndarray, res: int):
    """Painter's algorithm z-buffer: (face id image, -1 = empty; depth image) for vertices already in pixels."""
    import cv2
    ids = np.full((res, res), -1, dtype=np.int32)
    zb = np.full((res, res), np.inf, dtype=np.float32)
    fdepth = depth[faces].mean(axis=1)
    order = np.argsort(-fdepth)                     # far first, near last (near overwrites)
    tri = np.round(xy[faces] * 16).astype(np.int32)  # 4 fractional bits for cv2's shift
    for f in order:
        cv2.fillConvexPoly(ids, tri[f], int(f), lineType=cv2.LINE_8, shift=4)
    ok = ids >= 0
    zb[ok] = fdepth[ids[ok]]
    return ids, zb


def _texel_map(uv: np.ndarray, faces: np.ndarray, size: int):
    """Per texel of the colour map: face id (-1 = outside every triangle) and barycentric coordinates."""
    import cv2
    ids = np.full((size, size), -1, dtype=np.int32)
    px = uv * size - 0.5                            # glTF UV: (0, 0) is the image's top-left corner
    tri = np.round(px[faces] * 16).astype(np.int32)
    for f in range(len(faces)):
        cv2.fillConvexPoly(ids, tri[f], int(f), lineType=cv2.LINE_8, shift=4)
    ys, xs = np.nonzero(ids >= 0)
    f = ids[ys, xs]
    t = px[faces[f]]                                # (n, 3, 2)
    p = np.stack([xs, ys], axis=1).astype(np.float64)
    v0, v1, v2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0], p - t[:, 0]
    d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d11 = (v1 * v1).sum(1)
    d20 = (v2 * v0).sum(1); d21 = (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    b1 = (d11 * d20 - d01 * d21) / den
    b2 = (d00 * d21 - d01 * d20) / den
    bary = np.clip(np.stack([1 - b1 - b2, b1, b2], axis=1), 0, 1)
    bary /= np.maximum(bary.sum(1, keepdims=True), 1e-9)
    return ys, xs, f, bary


def _bilinear(img: np.ndarray, pq: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    x = np.clip(pq[:, 0], 0, w - 1.001)
    y = np.clip(pq[:, 1], 0, h - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    a = img.astype(np.float32)
    return (a[y0, x0] * (1 - fx) * (1 - fy) + a[y0, x0 + 1] * fx * (1 - fy)
            + a[y0 + 1, x0] * (1 - fx) * fy + a[y0 + 1, x0 + 1] * fx * fy)


def _drawing_mask(img: np.ndarray) -> np.ndarray:
    """The drawing in a framed view: everything that differs from the background colour, holes filled."""
    from sheetviews import _background, _fill, _mask
    import cv2
    m = _mask(img, _background(img))
    k = max(3, img.shape[1] // 160)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n > 1:                                       # drop specks (< 0.2 % of the frame)
        keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= m.size * 0.002]
        m = np.isin(lab, keep)
    return _fill(m.astype(bool))


def _bbox(m: np.ndarray):
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return None
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def _fit_view(xy0: np.ndarray, depth: np.ndarray, faces: np.ndarray, target: np.ndarray):
    """Scale and offset (pixels = xy0 * s + t) that best lay the model's silhouette onto the drawing's outline:
    a box match, then a small search on a 256-px grid. Returns (s, t, iou)."""
    import cv2
    tb = _bbox(target)
    lo, hi = xy0.min(axis=0), xy0.max(axis=0)
    if tb is None or (hi - lo).min() <= 0:
        return None
    s0 = (tb[3] - tb[1]) / (hi[1] - lo[1])              # height decides: widths differ with tails and capes
    t0 = np.array([(tb[0] + tb[2]) / 2, (tb[1] + tb[3]) / 2]) - s0 * (lo + hi) / 2
    small = 256
    k = small / RES
    tgt = cv2.resize(target.astype(np.uint8), (small, small), interpolation=cv2.INTER_NEAREST) > 0
    # the silhouette is drawn once, at about the 256-px grid's scale, on its own canvas; every candidate scale and
    # offset is then a resample of it (the orthographic silhouette only scales and moves), not a fresh render
    c = s0 * k * 4.0                                  # drawn 4x supersampled, then averaged down to coverage
    n4 = int(np.ceil(float((hi - lo).max()) * c / 4.0) + 8) * 4
    o = 16.0 - lo * c
    sil4 = (_render(xy0 * c + o, depth, faces, n4)[0] >= 0).astype(np.float32)
    sil = cv2.resize(sil4, (n4 // 4, n4 // 4), interpolation=cv2.INTER_AREA)
    c, o = c / 4.0, (o - 1.5) / 4.0                  # the 1x canvas (pixel centres of the 4x blocks)
    best = (0.0, s0, t0)
    for ds in (0.94, 0.97, 1.0, 1.03, 1.06):
        for dx in (-12, -6, 0, 6, 12):
            for dy in (-12, -6, 0, 6, 12):
                s = s0 * ds
                t = t0 + np.array([dx, dy]) + (1 - ds) * s0 * (lo + hi) / 2
                a = s * k / c
                b = (t - o * s / c) * k
                m = cv2.warpAffine(sil, np.float32([[a, 0, b[0]], [0, a, b[1]]]), (small, small),
                                   flags=cv2.INTER_LINEAR) > 0.5
                v = _iou(m, tgt)
                if v > best[0]:
                    best = (v, s, t)
    return best[1], best[2], best[0]


_DEBUG: dict = {}             # benches set _DEBUG["on"] = True to keep the last paint's per-texel arrays
RELIEF_STD = 14.0             # drawing grey-level spread (9-px window) under which the drawing counts as plain there
BUSY_LO = 4.0                 # model texture lightness spread (5-texel window, L units) from which it counts as busy


def _image_array(gltf: dict, binary: bytes, idx: int) -> Image.Image:
    im = gltf["images"][idx]
    bv = gltf["bufferViews"][im["bufferView"]]
    return Image.open(io.BytesIO(binary[bv.get("byteOffset", 0): bv.get("byteOffset", 0) + bv["byteLength"]]))


def _flatten_relief(gltf: dict, binary: bytes, color_i: int, ys, xs, size: int, relief: np.ndarray) -> dict:
    """Blend the normal map toward flat, and the occlusion (red channel of the occlusion texture) toward its local
    mean, by `relief` per colour-map texel. Only the material that uses colour image color_i. -> {image index:
    (png bytes, mime)}."""
    import cv2
    out = {}
    mat = None
    for m in gltf.get("materials", []):
        t = (m.get("pbrMetallicRoughness") or {}).get("baseColorTexture")
        if t is not None and gltf["textures"][t["index"]]["source"] == color_i:
            mat = m
            break
    if mat is None:
        return out
    wmap = np.zeros((size, size), np.float32)
    wmap[ys, xs] = relief
    wmap = cv2.GaussianBlur(wmap, (0, 0), max(1.0, size / 512.0))
    for key, kind in (("normalTexture", "normal"), ("occlusionTexture", "occlusion")):
        t = mat.get(key)
        if t is None or t.get("texCoord", 0) != 0:
            continue
        src_i = gltf["textures"][t["index"]]["source"]
        if src_i in out or src_i == color_i:
            continue
        img = _image_array(gltf, binary, src_i)
        mode = img.mode
        a = np.asarray(img.convert("RGBA" if "A" in mode else "RGB")).astype(np.float32)
        h, w = a.shape[:2]
        wm = cv2.resize(wmap, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
        if kind == "normal":
            flat = np.zeros_like(a[..., :3])
            flat[..., 0] = 128.0
            flat[..., 1] = 128.0
            flat[..., 2] = 255.0
            a[..., :3] = a[..., :3] * (1 - wm) + flat * wm
        else:
            r = a[..., 0]
            smooth = cv2.GaussianBlur(r, (0, 0), max(2.0, w / 128.0))
            a[..., 0] = r * (1 - wm[..., 0]) + smooth * wm[..., 0]
        res = Image.fromarray(np.clip(a + 0.5, 0, 255).astype(np.uint8), "RGBA" if a.shape[2] == 4 else "RGB")
        out[src_i] = (_png_bytes(res), "image/png")
    return out


def _lab(rgb: np.ndarray) -> np.ndarray:
    """(n, 3) RGB 0-255 -> CIE Lab (L 0-100)."""
    import cv2
    x = np.clip(rgb, 0, 255).astype(np.float32).reshape(-1, 1, 3) / 255.0
    return cv2.cvtColor(x, cv2.COLOR_RGB2Lab).reshape(-1, 3)


def _rgb(lab: np.ndarray) -> np.ndarray:
    import cv2
    x = lab.astype(np.float32).reshape(-1, 1, 3)
    return np.clip(cv2.cvtColor(x, cv2.COLOR_Lab2RGB).reshape(-1, 3) * 255.0, 0, 255)


def _colour_diff(a_lab: np.ndarray, b_lab: np.ndarray) -> np.ndarray:
    """Lab difference with lightness at half weight (shading differs between a drawing and a lit model), and a hue
    change between two clearly coloured surfaces counted in full (pink vs orange is a different colour)."""
    d = a_lab - b_lab
    de = np.sqrt((0.5 * d[:, 0]) ** 2 + d[:, 1] ** 2 + d[:, 2] ** 2)
    ca = np.hypot(a_lab[:, 1], a_lab[:, 2])
    cb = np.hypot(b_lab[:, 1], b_lab[:, 2])
    ha = np.degrees(np.arctan2(a_lab[:, 2], a_lab[:, 1]))
    hb = np.degrees(np.arctan2(b_lab[:, 2], b_lab[:, 1]))
    dh = np.abs((ha - hb + 180.0) % 360.0 - 180.0)
    hue = (ca > 15) & (cb > 15) & (dh > HUE_DEG)
    return np.where(hue, np.maximum(de, AGREE_HI + 1.0), de)


def colour_name(rgb) -> str:
    """A plain name for a colour, for the notes."""
    import colorsys
    r, g, b = (float(v) / 255.0 for v in rgb)
    h, s_, v = colorsys.rgb_to_hsv(r, g, b)
    if v < 0.16:
        return "black"
    if s_ < 0.14:
        return "white" if v > 0.85 else "light grey" if v > 0.6 else "grey" if v > 0.3 else "dark grey"
    hd = h * 360
    if s_ < 0.45 and 15 <= hd < 50 and v < 0.75:
        return "brown"
    names = [(12, "red"), (38, "orange"), (52, "gold" if s_ > 0.45 and v < 0.85 else "yellow"), (70, "yellow"),
             (160, "green"), (200, "teal"), (255, "blue"), (290, "purple"), (335, "pink"), (361, "red")]
    for lim, nm in names:
        if hd < lim:
            return ("dark " if v < 0.4 else "") + nm
    return "red"


def _weld(pos: np.ndarray, faces: np.ndarray):
    """Vertices welded by position (UV seams split them): (welded id per vertex, welded faces, count)."""
    q = np.round(pos / max(float(np.ptp(pos, axis=0).max()), 1e-9) * 2e5).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    return inv, inv[faces], int(inv.max()) + 1


def _surface_graph(wpos: np.ndarray, wf: np.ndarray, wn: np.ndarray):
    """Sparse graph over the welded vertices: edge cost = length, raised where the surface bends sharply, so a path
    from one part into the next (round a fold, over a seam) costs more than one across the same part."""
    from scipy import sparse
    e = np.concatenate([wf[:, [0, 1]], wf[:, [1, 2]], wf[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    e = e[e[:, 0] != e[:, 1]]
    ln = np.linalg.norm(wpos[e[:, 0]] - wpos[e[:, 1]], axis=1)
    bend = 1.0 - np.clip((wn[e[:, 0]] * wn[e[:, 1]]).sum(1), -1, 1)
    w = ln * (1.0 + NECK_K * bend) + 1e-9
    n = len(wpos)
    return sparse.coo_matrix((np.concatenate([w, w]), (np.concatenate([e[:, 0], e[:, 1]]),
                                                       np.concatenate([e[:, 1], e[:, 0]]))), shape=(n, n)).tocsr()


def _local_agreement(sil: np.ndarray, target: np.ndarray, r: int = LOCAL_R) -> np.ndarray:
    """Per pixel: how well the model's silhouette and the drawing's outline agree in a (2r+1)^2 window (IoU)."""
    import cv2
    a = sil.astype(np.float32)
    b = target.astype(np.float32)
    k = (2 * r + 1, 2 * r + 1)
    inter = cv2.boxFilter(a * b, -1, k, normalize=False)
    union = cv2.boxFilter(np.maximum(a, b), -1, k, normalize=False)
    return np.where(union > 0, inter / np.maximum(union, 1e-6), 0.0)


def _kmeans(x: np.ndarray, k: int, w: Optional[np.ndarray] = None, iters: int = 12, seed: int = 0):
    """Small weighted k-means: (centres, labels)."""
    rng = np.random.default_rng(seed)
    n = len(x)
    k = max(1, min(k, n))
    c = x[rng.choice(n, k, replace=False)].astype(np.float64)
    w = np.ones(n) if w is None else w
    lab = np.zeros(n, dtype=np.int64)
    for _ in range(iters):
        d = ((x[:, None, :] - c[None, :, :]) ** 2).sum(-1)
        lab = d.argmin(1)
        for j in range(k):
            m = lab == j
            if m.any():
                c[j] = (x[m] * w[m, None]).sum(0) / max(w[m].sum(), 1e-9)
    return c, lab


def _sdf(m: np.ndarray, clip: float) -> np.ndarray:
    import cv2
    m8 = m.astype(np.uint8)
    d = cv2.distanceTransform(m8, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m8, cv2.DIST_L2, 5)
    return np.clip(d, -clip, clip)


def _align_warp(sil: np.ndarray, target: np.ndarray, max_shift: float = WARP_MAX):
    """A smooth non-rigid bend that lays the drawing's outline onto the model's silhouette (both RES x RES masks,
    already fitted by scale and offset): dense optical flow between the two outlines' signed distance maps, smoothed
    and capped at max_shift pixels. Returns (map_x, map_y, iou_after, largest shift) for cv2.remap (a pixel x of the
    model's frame reads the drawing at x + flow(x)), or None when bending doesn't help."""
    import cv2
    h = sil.shape[0]
    half = h // 2
    a = cv2.resize(_sdf(sil, WARP_CLIP), (half, half), interpolation=cv2.INTER_AREA)
    b = cv2.resize(_sdf(target, WARP_CLIP), (half, half), interpolation=cv2.INTER_AREA)
    to8 = lambda x: np.clip((x + WARP_CLIP) * (255.0 / (2 * WARP_CLIP)), 0, 255).astype(np.uint8)  # noqa: E731
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow = dis.calc(to8(a), to8(b), None).astype(np.float32)       # a(x) ~ b(x + flow(x))
    sg = WARP_SIGMA / 2.0
    flow = np.dstack([cv2.GaussianBlur(flow[..., i], (0, 0), sg) for i in range(2)])
    sil_h = cv2.resize(sil.astype(np.uint8), (half, half), interpolation=cv2.INTER_NEAREST)
    d_in = cv2.distanceTransform(sil_h, cv2.DIST_L2, 5)
    flow *= np.clip(1.0 - d_in / (WARP_BAND / 2.0), 0, 1)[..., None]
    mag = np.hypot(flow[..., 0], flow[..., 1])
    lim = max_shift / 2.0
    flow *= np.minimum(1.0, lim / np.maximum(mag, 1e-6))[..., None]
    flow = cv2.resize(flow, (h, h), interpolation=cv2.INTER_LINEAR) * 2.0
    gy, gx = np.mgrid[0:h, 0:h].astype(np.float32)
    mx, my = gx + flow[..., 0], gy + flow[..., 1]
    tw = cv2.remap(target.astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) > 0
    before, after = _iou(sil, target), _iou(sil, tw)
    if after < before + WARP_GAIN:
        return None
    return mx, my, after, float(np.hypot(flow[..., 0], flow[..., 1]).max())


def _wdist(a_lab: np.ndarray, b_lab: np.ndarray) -> np.ndarray:
    """Lab distance with lightness at half weight, every a against every b: (len(a), len(b))."""
    d = a_lab[:, None, :] - b_lab[None, :, :]
    return np.sqrt((0.5 * d[..., 0]) ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)


def _grad(img: np.ndarray) -> np.ndarray:
    """Per pixel: how fast the colour changes (Lab, lightness at half weight, per pixel at RES), after a slight blur."""
    import cv2
    lab = _lab(cv2.GaussianBlur(img, (0, 0), 1.0).reshape(-1, 3)).reshape(img.shape).astype(np.float32)
    g = np.zeros(img.shape[:2], np.float32)
    for c, wt in ((0, 0.5), (1, 1.0), (2, 1.0)):
        gx = cv2.Sobel(lab[..., c], cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy = cv2.Sobel(lab[..., c], cv2.CV_32F, 0, 1, ksize=3) / 8.0
        g += wt * wt * (gx * gx + gy * gy)
    return np.sqrt(g) * (img.shape[1] / float(RES))


def _drawing_palette(drawings: list) -> tuple:
    """The drawings' own colours: [(RES image, outline mask)] -> (palette Lab (n, 3), shares, flat share).
    k-means in Lab over the drawn area (outline edges left out), colours closer than PAL_MERGE_DE merged, rare ones
    dropped. flat = share of the drawn area (outline edges left out) whose colour hardly changes from pixel to
    pixel: high for flat, faceted or cel-shaded drawings, low for painted or airbrushed ones."""
    import cv2
    samples, flat_n, flat_d = [], 0.0, 0.0
    rng = np.random.default_rng(3)
    for img, mask in drawings:
        inner = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        gi = _grad(img)[inner]
        flat_n += float((gi < FLAT_GRAD).sum())
        flat_d += float(len(gi))
        lab = _lab(cv2.GaussianBlur(img, (0, 0), 1.0).reshape(-1, 3)).reshape(img.shape)
        px = lab[inner]
        if len(px) > 15000:
            px = px[rng.choice(len(px), 15000, replace=False)]
        samples.append(px)
    x = np.concatenate(samples) if samples else np.zeros((0, 3))
    if len(x) < 200:
        return np.zeros((0, 3)), np.zeros(0), 0.0
    xs = x * np.array([0.5, 1.0, 1.0])                         # k-means in the half-lightness metric
    c, lab_ = _kmeans(xs, PAL_K, iters=15)
    cnt = np.bincount(lab_, minlength=len(c)).astype(np.float64)
    c, cnt = c[cnt > 0], cnt[cnt > 0]
    while len(c) > 1:                                           # merge the closest pair while they are one colour
        d = np.sqrt(((c[:, None] - c[None]) ** 2).sum(-1))
        np.fill_diagonal(d, np.inf)
        i, j = np.unravel_index(d.argmin(), d.shape)
        if d[i, j] >= PAL_MERGE_DE:
            break
        c[i] = (c[i] * cnt[i] + c[j] * cnt[j]) / (cnt[i] + cnt[j])
        cnt[i] += cnt[j]
        c, cnt = np.delete(c, j, 0), np.delete(cnt, j)
    keep = cnt / cnt.sum() >= PAL_MIN_SHARE
    # a small colour lying between two bigger ones is the anti-aliased edge where they meet, not a colour of its own
    order = np.argsort(cnt)
    for i in order:
        big = np.nonzero(keep & (cnt > 2 * cnt[i]))[0]
        for j in big:
            for k in big:
                if k <= j:
                    continue
                seg = c[k] - c[j]
                tt = float(np.dot(c[i] - c[j], seg) / max(np.dot(seg, seg), 1e-9))
                if 0.1 < tt < 0.9 and np.linalg.norm(c[j] + tt * seg - c[i]) < PAL_MERGE_DE:
                    keep[i] = False
                    break
            if not keep[i]:
                break
    c, cnt = c[keep], cnt[keep]
    pal = c / np.array([0.5, 1.0, 1.0])
    share = cnt / cnt.sum()
    order = np.argsort(-share)
    return pal[order], share[order], flat_n / max(flat_d, 1.0)


def _glow_map(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per pixel of a drawing, 0..1: how much its neighbourhood is a soft gradient or glow (colour changing steadily
    over an area: a glowing core, an airbrushed sky), as opposed to flat facets with sharp edges between them."""
    import cv2
    g = _grad(img)
    soft = ((g >= GLOW_GRAD[0]) & (g < GLOW_GRAD[1]) & mask).astype(np.float32)
    m = cv2.blur(soft, (15, 15)) / np.maximum(cv2.blur(mask.astype(np.float32), (15, 15)), 1e-6)
    return (np.clip((m - GLOW_LO) / (GLOW_HI - GLOW_LO), 0, 1) * mask).astype(np.float32)


def _model_parts(pos: np.ndarray, faces: np.ndarray, f: np.ndarray, bary: np.ndarray, lab_base: np.ndarray):
    """Parts of the model: surface regions of one model colour, joined along the mesh (UV seams don't split them).
    Returns a part id per texel (-1 = none)."""
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    vid, wf, nv = _weld(pos, faces)
    tv = vid[faces[f, bary.argmax(1)]]
    vsum = np.zeros((nv, 3))
    vcnt = np.zeros(nv)
    np.add.at(vsum, tv, lab_base)
    np.add.at(vcnt, tv, 1.0)
    has = vcnt > 0
    vcol = vsum[has] / vcnt[has, None]
    sel = np.arange(len(vcol))
    if len(sel) > 30000:
        sel = np.random.default_rng(2).choice(sel, 30000, replace=False)
    scale = np.array([0.5, 1.0, 1.0])
    c, lab_ = _kmeans(vcol[sel] * scale, PALETTE_K, w=vcnt[has][sel])
    cnt = np.bincount(lab_, weights=vcnt[has][sel], minlength=len(c))
    c, cnt = c[cnt > 0], cnt[cnt > 0]
    while len(c) > 1:                         # one colour split by k-means into near shades is one colour
        d = np.sqrt(((c[:, None] - c[None]) ** 2).sum(-1))
        np.fill_diagonal(d, np.inf)
        i, j = np.unravel_index(d.argmin(), d.shape)
        if d[i, j] >= MATCH_DE:
            break
        c[i] = (c[i] * cnt[i] + c[j] * cnt[j]) / (cnt[i] + cnt[j])
        cnt[i] += cnt[j]
        c, cnt = np.delete(c, j, 0), np.delete(cnt, j)
    vg = np.full(nv, -1)
    vg[np.nonzero(has)[0]] = ((vcol[:, None, :] * scale - c[None]) ** 2).sum(-1).argmin(1)
    e = np.concatenate([wf[:, [0, 1]], wf[:, [1, 2]], wf[:, [2, 0]]])
    e = e[(vg[e[:, 0]] >= 0) & (vg[e[:, 0]] == vg[e[:, 1]])]
    g = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(nv, nv))
    _n, comp = connected_components(g, directed=False)
    comp = np.where(vg >= 0, comp, -1)
    return comp[tv]


def _where(p3: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> str:
    """A rough place on the model for a part's centre: upper / middle / lower, front / back."""
    c = (p3.mean(0) - lo) / np.maximum(hi - lo, 1e-9)
    hgt = "upper" if c[1] > 0.66 else "lower" if c[1] < 0.33 else "middle"
    dep = "front" if c[2] > 0.6 else "back" if c[2] < 0.4 else ""
    return f"{hgt} {dep}".strip()


def paint_from_views(glb: Path, views: dict, out: Optional[Path] = None, angle_limit: float = ANGLE_LIMIT,
                     fill_hidden: bool = False, warp: bool = False, palette_snap: bool = False,
                     snap_strength: float = SNAP_STRENGTH, drift_repaint: bool = False, override: bool = False,
                     mirror_missing: bool = False) -> dict:
    """Project the framed views ({view: PNG path}, Pixal3D's front / left / back / right) onto the GLB's colour map.
    Writes the GLB in place (or to out). Returns {"painted": bool, "views": {view: iou}, "skipped": {view: reason},
    "coverage": share of the surface the drawings painted, "filled": share of hidden surface re-coloured from its own
    part, "repainted": [(drawn colour, model colour, share)], "note": a line for the job's notes}.

    MG-07 (round 5 batch): a view paints only surfaces facing it within angle_limit and visible in its depth buffer;
    a view whose outline matches 0.70-0.80 paints only where model and drawing agree locally; colour differences are
    measured in Lab with hue changes counted in full; and hidden surface whose colour belongs to another part (the
    sack that got the tail's rings) takes the drawn colour of the nearest painted surface of its OWN part, found along
    the surface with sharp bends costing more, keeping the model's soft shading but not another part's pattern.

    Views: front, left, back, right, the diagonals front_left / front_right / back_left / back_right (45 degrees
    between them; "front-left" works too) and top (looking down, front at the bottom of the picture).

    Texture set 1 (all on by default, each reported in the result and the note):
      * warp: after the scale/offset fit, each drawing is bent onto the model's silhouette (smooth flow between the
        outlines' signed distance maps, at most WARP_MAX px); result "alignment" {view: {iou_before, iou_after,
        shift}} and "seen" {before, after} (share of the surface a drawing sees). The outline check ("views", the
        IoU that decides whether a view is used) stays the unbent fit, so a doubled part is still caught.
      * drift_repaint: the model is split into parts (regions of one model colour joined along the surface); a part
        whose colour drifted more than DRIFT_DE from the drawing's colour over it is recoloured toward it, hidden
        side included, keeping its shading (Lab a/b shift, lightness scaled); result "drift_parts".
      * palette_snap: the drawings' palette (k-means in Lab, near colours merged) and, when the drawings are flat-
        shaded, every texel near a palette colour (picked on an edge-aware smoothed copy, in UV space) moves
        snap_strength of the way to its colour, lightness only SNAP_L of that (shading stays); gradients and glows
        in the drawing are left alone; result "palette".

    override (used over UltraTex, which invents decoration where its single front reference shows nothing): a drawing
    replaces the model's colour fully wherever it is the view that faces the surface (blend from facing 0.25, full from
    0.45, no half-strength where they agree). mirror_missing: a missing left or right drawing is the other one mirrored,
    used only where the mirrored drawing is plain (flat colour, not a small detail such as a monocle or a badge), so an
    invented pattern on the undrawn side gives way to the drawn base colour without copying one-sided details."""
    import cv2
    glb = Path(glb)
    gltf, binary, pos, faces, uv, nrm, img_i = _load(glb)
    im = gltf["images"][img_i]
    bv = gltf["bufferViews"][im["bufferView"]]
    base = Image.open(io.BytesIO(binary[bv.get("byteOffset", 0): bv.get("byteOffset", 0) + bv["byteLength"]]))
    has_alpha = base.mode in ("RGBA", "LA")
    base_rgb = np.asarray(base.convert("RGB")).astype(np.float32)
    size = base_rgb.shape[0]
    if base_rgb.shape[0] != base_rgb.shape[1]:
        base_rgb = np.asarray(base.convert("RGB").resize((max(base.size),) * 2, Image.LANCZOS)).astype(np.float32)
        size = base_rgb.shape[0]
    ys, xs, f, bary = _texel_map(uv, faces, size)
    p3 = (pos[faces[f]] * bary[:, :, None]).sum(1)
    n3 = (nrm[faces[f]] * bary[:, :, None]).sum(1)
    n3 /= np.maximum(np.linalg.norm(n3, axis=1, keepdims=True), 1e-12)
    extent = float(np.ptp(pos, axis=0).max()) or 1.0
    tol = 0.02 * extent
    facing_min = math.cos(math.radians(float(angle_limit)))
    acc = np.zeros((len(f), 3), dtype=np.float64)
    wsum = np.zeros(len(f), dtype=np.float64)
    best_cos = np.zeros(len(f), dtype=np.float64)
    acc_std = np.zeros(len(f), dtype=np.float64)          # how busy the drawing is there (plain = low)
    used, skipped, local_only = {}, {}, []
    from sheetviews import _background
    loaded = []
    for view, path in views.items():
        key = _view_key(view)
        if key not in AZIMUTH or not path or not Path(path).is_file():
            continue
        img = np.asarray(Image.open(path).convert("RGB").resize((RES, RES), Image.LANCZOS))
        loaded.append((key, img, _drawing_mask(img), _background(img).astype(np.float32)))
    mirrored = set()
    if mirror_missing:
        have = {k for k, *_ in loaded}
        for a, b in (("left", "right"), ("right", "left")):
            if a in have and b not in have:
                k_, im_, m_, bg_ = next(x for x in loaded if x[0] == a)
                loaded.append((b, np.ascontiguousarray(im_[:, ::-1]), np.ascontiguousarray(m_[:, ::-1]), bg_))
                mirrored.add(b)
    # the drawings' palette, and whether they are flat-shaded at all (palette snap)
    pal = np.zeros((0, 3))
    pal_info: dict = {"on": bool(palette_snap), "colours": [], "flat": None, "snapped": 0.0, "why_not": None}
    snap_ok = False
    if palette_snap and loaded:
        pal, pal_share, flat = _drawing_palette([(im_, m_) for _k, im_, m_, _b in loaded])
        pal_info["flat"] = round(flat, 3)
        pal_info["colours"] = ["#%02x%02x%02x" % tuple(int(round(v)) for v in _rgb(pal[i:i + 1])[0])
                               for i in range(len(pal))]
        if len(pal) < 1:
            pal_info["why_not"] = "no palette"
        elif flat < FLAT_MIN:
            pal_info["why_not"] = f"the drawings aren't flat-shaded ({flat * 100:.0f}% flat)"
        elif snap_strength <= 0:
            pal_info["why_not"] = "strength 0"
        else:
            snap_ok = True
    acc_glow = np.zeros(len(f), dtype=np.float64)
    seen_before = np.zeros(len(f), dtype=bool)
    seen_after = np.zeros(len(f), dtype=bool)
    alignment: dict = {}
    for view, img, target, bg in loaded:
        right, down, toward = _basis(view)
        xy0 = np.stack([pos @ right, pos @ down], axis=1)          # image x right, y down
        depth = -(pos @ toward)                                     # bigger = farther from the camera
        fit = _fit_view(xy0, depth, faces, target)
        if fit is None:
            skipped[view] = "nothing to match"
            continue
        s, t, iou = fit
        if iou < MIN_IOU_LOCAL:
            skipped[view] = f"its outline doesn't match the model ({iou:.2f})"
            continue
        used[view] = round(iou, 3)
        ids, zb = _render(xy0 * s + t, depth, faces, RES)
        sil = ids >= 0
        pq = np.stack([p3 @ right, p3 @ down], axis=1) * s + t
        px = np.clip(np.round(pq[:, 0]).astype(int), 0, RES - 1)
        py = np.clip(np.round(pq[:, 1]).astype(int), 0, RES - 1)
        cos = n3 @ toward
        dz = -(p3 @ toward)
        front_vis = (cos > facing_min) & (dz <= zb[py, px] + tol)

        def seen_by(tgt):
            inn = cv2.distanceTransform(tgt.astype(np.uint8), cv2.DIST_L2, 3)
            v_ = front_vis & (inn[py, px] > EDGE_PX)
            if iou < MIN_IOU:                 # a loose match: only where the outlines agree locally
                v_ &= _local_agreement(sil, tgt)[py, px] >= LOCAL_MIN
            return v_, inn
        vis0, inner = seen_by(target)
        seen_before |= vis0
        al = {"iou_before": round(_iou(sil, target), 3), "iou_after": round(_iou(sil, target), 3), "shift": 0.0}
        glow = _glow_map(img, target) if snap_ok else None
        if warp:
            wr = _align_warp(sil, target)
            if wr is not None:
                mx, my, iou_w, shift = wr
                img = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                target = cv2.remap(target.astype(np.uint8), mx, my, cv2.INTER_NEAREST,
                                   borderMode=cv2.BORDER_CONSTANT) > 0
                if glow is not None:
                    glow = cv2.remap(glow, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                al.update(iou_after=round(iou_w, 3), shift=round(shift, 1))
                vis, inner = seen_by(target)
            else:
                vis = vis0
        else:
            vis = vis0
        alignment[view] = al
        seen_after |= vis
        if iou < MIN_IOU:
            local_only.append(view)
        w = np.where(vis, np.clip(cos, 0, 1) ** EXP * np.clip((inner[py, px] - EDGE_PX) / 6.0, 0, 1), 0.0)
        if view in mirrored:              # only the plain areas of a mirrored drawing (no one-sided details)
            g_ = img.astype(np.float32).mean(2)
            m_ = cv2.blur(g_, (15, 15))
            sd_ = np.sqrt(np.maximum(cv2.blur(g_ * g_, (15, 15)) - m_ * m_, 0))
            plain_ = cv2.erode((sd_ < MIRROR_PLAIN_SD).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            w = np.where(plain_[py, px], w * MIRROR_WEIGHT, 0.0)
        col = _bilinear(img, pq)
        w = np.where(np.linalg.norm(col - bg, axis=1) < BG_DIST, 0.0, w)
        acc += col * w[:, None]
        wsum += w
        gray = img.astype(np.float32).mean(2)
        mu = cv2.blur(gray, (9, 9))
        sd = np.sqrt(np.maximum(cv2.blur(gray * gray, (9, 9)) - mu * mu, 0))
        acc_std += sd[py, px] * w
        if glow is not None:
            acc_glow += _bilinear(glow[..., None], pq)[:, 0] * w
        best_cos = np.where(w > 0, np.maximum(best_cos, cos), best_cos)
    if not used:
        return {"painted": False, "views": {}, "skipped": skipped, "coverage": 0.0, "filled": 0.0, "repainted": [],
                "alignment": alignment, "seen": {"before": 0.0, "after": 0.0}, "palette": pal_info,
                "drift_parts": [],
                "note": "the colours were not painted from the drawings: "
                        + "; ".join(f"{v}: {r}" for v, r in skipped.items()) if skipped else "no drawings to paint from"}
    has = wsum > 1e-6
    painted = acc / np.maximum(wsum[:, None], 1e-9)
    if _DEBUG.get("on"):
        _DEBUG.update(ys=ys, xs=xs, f=f, p3=p3, n3=n3, wsum=wsum, best_cos=best_cos, painted=painted)
    lo, hi = max(facing_min, BLEND_LO), max(facing_min + 0.1, BLEND_HI)
    if override:
        lo, hi = max(facing_min, OVERRIDE_LO), max(facing_min + 0.1, OVERRIDE_HI)
    blend = np.clip((best_cos - lo) / max(hi - lo, 1e-6), 0, 1) * has
    # where the drawing and the model already agree, blend half (the model's own detail stays); where they differ
    # (a face on the back of a head, a grey panel drawn wood, a pink visor drawn orange) the drawing replaces it.
    # Decided on a blurred map so it changes by regions, not texel by texel.
    base_t = base_rgb[ys, xs]
    lab_base = _lab(base_t)
    lab_paint = _lab(painted)
    diff_img = np.zeros((size, size), np.float32)
    diff_img[ys, xs] = _colour_diff(lab_paint, lab_base) * has
    wimg = np.zeros((size, size), np.float32)
    wimg[ys, xs] = has
    sig = max(1.0, size / 300.0)
    diff = (cv2.GaussianBlur(diff_img, (0, 0), sig) / np.maximum(cv2.GaussianBlur(wimg, (0, 0), sig), 1e-6))[ys, xs]
    # a plain area of the drawing over busy model texture (thin lines of a lanyard and whistle copied onto the back
    # of a shirt, round 4-5 Gus) is replaced in full too: half strength left those lines showing
    plain = np.clip(1.0 - (acc_std / np.maximum(wsum, 1e-9)) / RELIEF_STD, 0, 1)
    lum = np.zeros((size, size), np.float32)
    lum[ys, xs] = lab_base[:, 0]
    pres = np.zeros((size, size), np.float32)
    pres[ys, xs] = 1.0
    m1 = cv2.blur(lum, (5, 5)) / np.maximum(cv2.blur(pres, (5, 5)), 1e-6)
    m2 = cv2.blur(lum * lum, (5, 5)) / np.maximum(cv2.blur(pres, (5, 5)), 1e-6)
    busy = np.clip((np.sqrt(np.maximum(m2 - m1 * m1, 0))[ys, xs] - BUSY_LO) / BUSY_LO, 0, 1)
    differs = np.maximum(np.clip((diff - AGREE_LO) / (AGREE_HI - AGREE_LO), 0, 1), busy * plain)
    if not override:
        blend *= 0.5 + 0.5 * differs
    new_t = base_t * (1 - blend[:, None]) + painted * blend[:, None]
    # relief: where a plain area of the drawing replaced a clearly different colour (a whistle on the back of a
    # shirt the drawing shows plain), the model's baked normal and occlusion detail of that feature goes too
    # (MG-07: Gus's whistle stayed on his back as relief after its colour was painted out)
    relief = np.clip((diff - AGREE_HI) / AGREE_HI, 0, 1) * np.clip((blend - 0.5) / 0.3, 0, 1) * plain * has
    if _DEBUG.get("on"):
        _DEBUG.update(blend=blend, diff=diff, base_t=base_t, relief=relief)

    # colour groups of the painted surface (what the drawings say each part's colours are), and which of them the
    # drawing changed a lot: the part colour check, reported in the notes
    repainted, filled_share = [], 0.0
    strong = blend > 0.5
    groups = None
    if strong.sum() > 200:
        sel = np.nonzero(strong)[0]
        if len(sel) > 40000:
            sel = np.random.default_rng(1).choice(sel, 40000, replace=False)
        centres, _ = _kmeans(lab_paint[sel], PALETTE_K)
        groups = centres
        g_all = ((lab_paint[strong][:, None, :] - centres[None]) ** 2).sum(-1).argmin(1)
        dd = _colour_diff(lab_paint[strong], lab_base[strong])
        total = float(len(f))
        for j in range(len(centres)):
            m = g_all == j
            share = m.sum() / total
            if share < 0.005:
                continue
            if float(np.median(dd[m])) > DRIFT_DE:
                drawn_n = colour_name(_rgb(centres[j:j + 1])[0])
                model_n = colour_name(np.median(base_t[strong][m], axis=0))
                if drawn_n != model_n:            # a shade change of the same colour isn't worth a note
                    repainted.append((drawn_n, model_n, round(float(share), 3)))
    # drift repaint: a part of the model (one model colour, joined along the surface) whose colour drifted from the
    # colour the drawings show over it is recoloured toward the drawn colour everywhere, its hidden side included,
    # keeping its shading (a/b shifted, lightness scaled); the painted share of each texel stays the drawing's
    drift_parts: list = []
    if drift_repaint and strong.sum() > 200:
        try:
            part = _model_parts(pos, faces, f, bary, lab_base)
            ids_p, inv_p, cnt_p = np.unique(part, return_inverse=True, return_counts=True)
            recol = lab_base.copy()
            lo3, hi3 = pos.min(0), pos.max(0)
            changed = np.zeros(len(f), bool)
            for j, pid in enumerate(ids_p):
                if pid < 0 or cnt_p[j] < PART_MIN * len(f):
                    continue
                m = inv_p == j
                ms = m & strong
                if ms.sum() < max(50, PART_SEEN * cnt_p[j]):
                    continue
                drawn = np.median(lab_paint[ms], axis=0)
                model = np.median(lab_base[ms], axis=0)
                d = float(_colour_diff(drawn[None], model[None])[0])
                if d <= DRIFT_DE:
                    continue
                if (_wdist(lab_paint[ms], drawn[None])[:, 0] < MATCH_DE).mean() < PART_CONSIST:
                    continue                      # the drawing shows several colours over this part: not one drift
                lsc = float(np.clip(drawn[0] / max(model[0], 5.0), 0.6, 1.6))
                recol[m, 0] = np.clip(lab_base[m, 0] * lsc, 0, 100)
                recol[m, 1:] = lab_base[m, 1:] + (drawn[1:] - model[1:])
                changed |= m
                drift_parts.append({"drawn": colour_name(_rgb(drawn[None])[0]),
                                    "model": colour_name(_rgb(model[None])[0]), "de": round(d, 1),
                                    "share": round(float(m.mean()), 3), "seen": round(float(ms.sum() / m.sum()), 2),
                                    "where": _where(p3[m], lo3, hi3)})
            if changed.any():
                rb = _rgb(recol[changed])
                bl = blend[changed][:, None]
                new_t[changed] = rb * (1 - bl) + painted[changed] * bl
            drift_parts.sort(key=lambda r: -r["share"])
        except Exception as exc:  # noqa: BLE001
            import logging
            logging.getLogger("media-mcp.texproject").warning("drift repaint skipped: %s", exc)
    # hidden or grazing surface: where the model's colour belongs to ANOTHER part's colours than the one its own part
    # is drawn in, take its own part's drawn colour (nearest painted surface along the surface, sharp bends costing
    # more), with the model's soft shading but not the other part's pattern
    if fill_hidden and groups is not None:
        try:
            from scipy.sparse.csgraph import dijkstra
            vid, wf, nv = _weld(pos, faces)
            wpos = np.zeros((nv, 3))
            wpos[vid] = pos
            fn = np.cross(wpos[wf[:, 1]] - wpos[wf[:, 0]], wpos[wf[:, 2]] - wpos[wf[:, 0]])
            wn = np.zeros((nv, 3))
            for k in range(3):
                np.add.at(wn, wf[:, k], fn)
            wn /= np.maximum(np.linalg.norm(wn, axis=1, keepdims=True), 1e-12)
            # drawn colour per welded vertex, from its strongly painted texels
            tv = vid[faces[f, bary.argmax(1)]]
            vsum = np.zeros((nv, 3))
            vcnt = np.zeros(nv)
            np.add.at(vsum, tv[strong], lab_paint[strong])
            np.add.at(vcnt, tv[strong], 1.0)
            src = np.nonzero(vcnt >= 2)[0]
            if len(src) >= 20:
                vcol = np.zeros((nv, 3))
                vcol[src] = vsum[src] / vcnt[src, None]
                graph = _surface_graph(wpos, wf, wn)
                # drawn patches: painted vertices of one colour group joined along the surface (the sack's front,
                # the tail's rings, a belt's bombs); a patch claims hidden surface only within its own size, so a
                # small patch (a smoke bomb) can't recolour the body behind it
                from scipy.sparse.csgraph import connected_components
                vg = np.full(nv, -1)
                vg[src] = ((vcol[src][:, None, :] - groups[None]) ** 2).sum(-1).argmin(1)
                gc = graph.tocoo()
                keep_e = (vg[gc.row] >= 0) & (vg[gc.row] == vg[gc.col])
                from scipy import sparse as _sp
                pg = _sp.coo_matrix((np.ones(keep_e.sum()), (gc.row[keep_e], gc.col[keep_e])), shape=(nv, nv))
                _ncomp, comp = connected_components(pg, directed=False)
                comp = np.where(vg >= 0, comp, -1)
                diam = {}
                for c in np.unique(comp[src]):
                    pts = wpos[comp == c]
                    diam[c] = float(np.linalg.norm(pts.max(0) - pts.min(0))) if len(pts) > 1 else 0.0
                dist, _pred, near = dijkstra(graph, directed=False, indices=src, min_only=True,
                                             return_predecessors=True, limit=FILL_REACH * extent)
                ok_v = np.isfinite(dist) & (near >= 0)
                claim = np.full(nv, -1.0)
                claim[ok_v] = np.array([min(FILL_REACH * extent, CLAIM_K * diam.get(comp[n], 0.0))
                                        for n in near[ok_v]]) if ok_v.any() else claim[ok_v]
                ok_v &= dist <= claim
                tcol = np.zeros((nv, 3))
                tcol[ok_v] = vcol[near[ok_v]]
                tdist = np.where(ok_v, dist, np.inf)
                # per texel: interpolate the three corners' own-part colours
                corner = vid[faces[f]]                               # (n, 3)
                okc = np.isfinite(tdist[corner])
                wc = bary * okc
                wsc = wc.sum(1)
                own = (tcol[corner] * wc[:, :, None]).sum(1) / np.maximum(wsc[:, None], 1e-9)
                d_t = np.where(wsc > 0, (np.where(okc, tdist[corner], 0) * wc).sum(1) / np.maximum(wsc, 1e-9), np.inf)
                cand = (blend < 0.5) & (wsc > 0.5)
                if cand.any():
                    # foreign: the texel's colour is clearly one of the drawing's OTHER colour groups (the tail's
                    # rings on the sack), and its own part, by the surface, is drawn in another one
                    lb = lab_base[cand]
                    own_c = own[cand]
                    g_model = ((lb[:, None, :] - groups[None]) ** 2).sum(-1).argmin(1)
                    g_own = ((own_c[:, None, :] - groups[None]) ** 2).sum(-1).argmin(1)
                    d_match = np.sqrt(((lb - groups[g_model]) ** 2).sum(1))
                    d_own = _colour_diff(lb, own_c)
                    foreign = (g_model != g_own) & (d_own > FOREIGN_DE) & (d_match < MATCH_DE)
                    reach = np.clip(1.0 - d_t[cand] / (FILL_REACH * extent), 0, 1) ** 0.5
                    k_fill = np.where(foreign, reach, 0.0) * (1.0 - blend[cand])
                    if k_fill.any():
                        # soft shading kept: the model's lightness around its blurred mean, small amplitude
                        limg = np.zeros((size, size), np.float32)
                        limg[ys, xs] = lab_base[:, 0]
                        pres = np.zeros((size, size), np.float32)
                        pres[ys, xs] = 1.0
                        lblur = (cv2.GaussianBlur(limg, (0, 0), size / 40.0)
                                 / np.maximum(cv2.GaussianBlur(pres, (0, 0), size / 40.0), 1e-6))
                        detail = np.clip(0.35 * (lab_base[cand, 0] - lblur[ys[cand], xs[cand]]), -10, 10)
                        tgt = own_c.copy()
                        tgt[:, 0] = np.clip(own_c[:, 0] + detail, 0, 100)
                        rgb_t = _rgb(tgt)
                        cur = new_t[cand]
                        new_t[cand] = cur * (1 - k_fill[:, None]) + rgb_t * k_fill[:, None]
                        filled_share = float((k_fill > 0.5).sum() / len(f))
        except Exception as exc:  # noqa: BLE001
            import logging
            logging.getLogger("media-mcp.texproject").warning("hidden-surface fill skipped: %s", exc)
    # palette snap: the drawings are flat-shaded, so texels near one of their colours move toward that colour; the
    # colour is picked on an edge-aware smoothed copy (bilateral, in UV space, gutters filled first so islands don't
    # bleed into each other); lightness moves less (shading stays); where the drawing is a gradient or glow, nothing
    if snap_ok:
        try:
            cur = np.zeros((size, size, 3), np.float32)
            cur[ys, xs] = new_t
            inside = np.zeros((size, size), np.uint8)
            inside[ys, xs] = 1
            filled, have = cur.copy(), inside.copy()
            for _ in range(4):
                g_ = cv2.dilate(filled, np.ones((3, 3), np.uint8))
                ring = (cv2.dilate(have, np.ones((3, 3), np.uint8)) > 0) & (have == 0)
                filled[ring] = g_[ring]
                have[ring] = 1
            lab_img = cv2.cvtColor(np.clip(filled, 0, 255) / 255.0, cv2.COLOR_RGB2Lab)
            sm = cv2.bilateralFilter(lab_img, 7, 12.0, max(1.5, size / 512.0))[ys, xs].astype(np.float64)
            cur_lab = _lab(new_t)
            dn = np.empty(len(f))
            idx = np.empty(len(f), np.int64)
            step = 200000
            for i in range(0, len(f), step):
                d_ = _wdist(sm[i:i + step], pal)
                idx[i:i + step] = d_.argmin(1)
                dn[i:i + step] = d_.min(1)
            glow_t = np.where(has, acc_glow / np.maximum(wsum, 1e-9), 0.0)
            k = float(np.clip(snap_strength, 0, 1)) * np.clip((SNAP_DE - dn) / (0.5 * SNAP_DE), 0, 1) * (1 - glow_t)
            tgt = pal[idx].copy()
            tgt[:, 0] = cur_lab[:, 0] + SNAP_L * (pal[idx, 0] - cur_lab[:, 0])
            out_lab = cur_lab * (1 - k[:, None]) + tgt * k[:, None]
            new_t = _rgb(out_lab)
            pal_info["snapped"] = round(float((k > 0.25).mean()), 3)
            pal_info["glow_skipped"] = round(float(((glow_t > 0.5) & (dn < SNAP_DE)).mean()), 3)
        except Exception as exc:  # noqa: BLE001
            import logging
            logging.getLogger("media-mcp.texproject").warning("palette snap skipped: %s", exc)
    new = base_rgb.copy()
    new[ys, xs] = new_t
    # carry the new colours a few texels into the UV gutters (no old colour peeking out along seams)
    inside = np.zeros((size, size), np.uint8)
    inside[ys, xs] = 1
    new = _fill_gutters(new, inside > 0, reach=max(4, round(8 * size / 1024.0)))
    out_img = Image.fromarray(np.clip(new, 0, 255).astype(np.uint8))
    if has_alpha:
        out_img.putalpha(base.getchannel("A"))
    replace = {img_i: (_png_bytes(out_img), "image/png")}
    flattened = 0.0
    if relief.max() > 0.05:
        try:
            replace.update(_flatten_relief(gltf, binary, img_i, ys, xs, size, relief))
            flattened = float((relief > 0.5).mean())
        except Exception as exc:  # noqa: BLE001
            import logging
            logging.getLogger("media-mcp.texproject").warning("relief flattening skipped: %s", exc)
    _write_glb(Path(out or glb), gltf, binary, replace)
    cover = float((blend > 0.5).mean())
    note = (f"colours painted from the drawings ({', '.join(f'{v} {iou:.2f}' for v, iou in used.items())} outline "
            f"match), covering {cover * 100:.0f}% of the surface, each view only on surfaces facing it within "
            f"{angle_limit:.0f} degrees")
    if local_only:
        note += f" ({', '.join(local_only)}: a looser match, painted only where model and drawing agree locally)"
    if mirrored & set(used):
        note += (f"; the {' and '.join(sorted(mirrored & set(used)))} side has no drawing, so the other side's drawing "
                 "was mirrored and used only on its plain areas")
    if filled_share >= 0.005:
        note += (f"; {filled_share * 100:.0f}% of the hidden surface had another part's colours and took its own "
                 "part's drawn colour")
    if flattened >= 0.002:
        note += (f"; on {flattened * 100:.1f}% of the surface a feature the drawing doesn't show there (a print or a "
                 "part copied from another side) was smoothed out of the relief too")
    note += "; the rest keeps the model's own colours"
    if repainted:
        note += "; repainted to the drawing's colours: " + ", ".join(
            f"{a} where the model had {b} ({sh * 100:.0f}%)" for a, b, sh in repainted[:4])
    if skipped:
        note += "; left out: " + "; ".join(f"{v}: {r}" for v, r in skipped.items())
    sb, sa = round(float(seen_before.mean()), 3), round(float(seen_after.mean()), 3)
    bent = {v: a for v, a in alignment.items() if a["iou_after"] > a["iou_before"]}
    if warp and bent:
        note += ("; drawings bent onto the model's outline (" + ", ".join(
            f"{v} {a['iou_before']:.2f}->{a['iou_after']:.2f}" for v, a in bent.items())
            + f"), the drawings now see {sa * 100:.0f}% of the surface (was {sb * 100:.0f}%)")
    if drift_parts:
        note += "; parts whose colour drifted, recoloured to the drawing's: " + ", ".join(
            f"{r['where']} {r['model']} -> {r['drawn']} ({r['share'] * 100:.0f}%)" for r in drift_parts[:4])
    if palette_snap:
        if snap_ok:
            note += (f"; colours snapped to the drawings' {len(pal)}-colour palette on "
                     f"{pal_info['snapped'] * 100:.0f}% of the surface (strength {snap_strength:.1f})")
        elif pal_info["why_not"]:
            note += f"; palette snap off: {pal_info['why_not']}"
    return {"painted": True, "views": used, "skipped": skipped, "coverage": round(cover, 3),
            "filled": round(filled_share, 3), "repainted": repainted, "alignment": alignment,
            "seen": {"before": sb, "after": sa}, "palette": pal_info, "drift_parts": drift_parts, "note": note}


# ------------------------------------------------------------------ hybrid paint (UltraTex front + Hi3D elsewhere)

HYB_COS_LO, HYB_COS_HI = 0.15, 0.5   # facing toward the front camera (normal . +Z): below LO Hi3D, above HI UltraTex
HYB_VIS_TOL = 0.02     # a texel this much (share of the model's size) behind the front depth buffer is hidden
HYB_FEATHER = 3.0      # Gaussian feather of the blend mask in UV space (texels at 1024)
HYB_EXTRA_COS = (0.4, 0.75)   # the same band for the side and back drawings' views (they invent at a slant)
HYB_TRUST = 0.9        # texels weighted at least this are where both paints are trusted (colour transfer statistics)
HYB_SMOOTH = 0.03      # the blend mask is diffused over the mesh about this far (share of the model's size): softens
                       # the hard step where the body hides part of a tail (passes = 2 (r / median edge)^2, max 40)
HYB_GROUPS = 6         # colour groups of the tone match
HYB_GROUP_SIGMA = 12.0 # Lab distance over which a Hi3D colour follows a group's offset (soft assignment)
HYB_MAX_SHIFT = 25.0   # largest tone-match offset (Lab)
# 5.38.6 marks Hi3D invents where no drawing UltraTex was given sees the surface (a logo-like "m" on the King's cape
# back): a small, isolated patch of a slightly different colour, inside one colour region, away from every surface a
# drawing saw. Long lines (a trim along an edge), strong colour changes (gold on purple) and patterns that run on
# into the seen surface (a tail's rings) are kept.
MARK_RADIUS = 0.10     # neighbourhood (share of the model's size) whose median colour a texel is compared with
MARK_K = 160           # ... sampled at up to this many points
MARK_DE = (9.0, 55.0)  # Lab difference from that median that makes a texel part of a mark (above: a real part edge)
MARK_EXTENT = 0.20     # a mark is smaller than this across (share of the model's size)
MARK_SEEN = 0.15       # ... and at most this share of its rim lies on surface a drawing saw
MARK_MIN_SHARE = 0.0004  # ... and covers at least this share of the surface (single texels are noise)
BLEED_WHITE = 230      # UltraTex texels at least this light on every channel (and grey) may be baked background
BLEED_GAP = 60.0       # ... when the Hi3D paint of the same point is this much darker (mean of RGB)


def _smoothstep(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    t = np.clip((x - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _closest_on_mesh(pts: np.ndarray, pos: np.ndarray, faces: np.ndarray, k: int = 8, chunk: int = 200000):
    """Closest triangle and barycentric coordinates on (pos, faces) for each point: the k triangles with the nearest
    centroids are tried, each point projected onto the triangle's plane and its barycentrics clipped (exact for
    points on the surface, which is the use here: the same mesh painted twice)."""
    from scipy.spatial import cKDTree
    tri = pos[faces]
    tree = cKDTree(tri.mean(axis=1))
    k = min(k, len(faces))
    out_f = np.zeros(len(pts), np.int64)
    out_b = np.zeros((len(pts), 3))
    for s in range(0, len(pts), chunk):
        p = pts[s: s + chunk]
        _d, cand = tree.query(p, k=k, workers=-1)
        cand = cand.reshape(len(p), k)
        best_d = np.full(len(p), np.inf)
        for j in range(k):
            t = tri[cand[:, j]]
            v0, v1, v2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0], p - t[:, 0]
            d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d11 = (v1 * v1).sum(1)
            d20 = (v2 * v0).sum(1); d21 = (v2 * v1).sum(1)
            den = d00 * d11 - d01 * d01
            den = np.where(np.abs(den) < 1e-18, 1e-18, den)
            b1 = (d11 * d20 - d01 * d21) / den
            b2 = (d00 * d21 - d01 * d20) / den
            b = np.clip(np.stack([1 - b1 - b2, b1, b2], axis=1), 0, None)
            b /= np.maximum(b.sum(1, keepdims=True), 1e-12)
            q = (t * b[:, :, None]).sum(1)
            d = np.linalg.norm(q - p, axis=1)
            better = d < best_d
            best_d = np.where(better, d, best_d)
            out_f[s: s + chunk][better] = cand[better, j]
            out_b[s: s + chunk][better] = b[better]
    return out_f, out_b


def _quiet_unseen_marks(hi_s, ut_s, w, p3, ys, xs, ta, size, extent):
    """Flatten the marks Hi3D invents on surface no drawing given to UltraTex sees (see MARK_*): each Hi3D texel
    is compared with the median colour of the model's paint around it in 3D; small, isolated, low-contrast patches
    away from the seen surface take that median. -> (new hi_s, {"patches", "share"})."""
    import cv2
    from scipy.spatial import cKDTree
    out = {"patches": 0, "share": 0.0}
    unseen = w < 0.3
    if unseen.sum() < 500:
        return hi_s, out
    comp = ut_s * w[:, None] + hi_s * (1.0 - w[:, None])
    lab_all = _lab(comp)
    rng = np.random.default_rng(1)
    n = len(p3)
    sub = rng.choice(n, min(80000, n), replace=False)
    tree = cKDTree(p3[sub])
    q = np.nonzero(unseen)[0]
    # the neighbourhood median changes slowly: worked out on every 4th texel and carried to the others
    qs = q[(ys[q] % 2 == 0) & (xs[q] % 2 == 0)]
    if len(qs) < 100:
        qs = q
    # 5.62.2: the neighbour search runs on every core (workers=-1) and the median comes from one sort (NaNs sort to
    # the end; the middle of the c finite values, the mean of the two middle ones when c is even, as nanmedian):
    # these two lines were 80 % of the blend's time, single-threaded
    d, idx = tree.query(p3[qs], k=MARK_K, distance_upper_bound=MARK_RADIUS * extent, workers=-1)
    ok = np.isfinite(d)
    cnt = ok.sum(1)
    med_s = np.full((len(qs), 3), np.nan, np.float32)
    good = np.nonzero(cnt >= 12)[0]
    lab_sub = lab_all[sub]
    for a in range(0, len(good), 20000):
        g = good[a:a + 20000]
        nb = np.where(ok[g][:, :, None], lab_sub[np.where(ok[g], idx[g], 0)], np.nan)
        nb.sort(axis=1)
        c = cnt[g]
        lo = ((c - 1) // 2)[:, None, None]
        hi = (c // 2)[:, None, None]
        med_s[g] = 0.5 * (np.take_along_axis(nb, np.broadcast_to(lo, (len(g), 1, 3)), 1)[:, 0]
                          + np.take_along_axis(nb, np.broadcast_to(hi, (len(g), 1, 3)), 1)[:, 0])
    near_i = cKDTree(p3[qs]).query(p3[q], k=1, workers=-1)[1]
    med = med_s[near_i]
    has = np.isfinite(med).all(1)
    de = np.linalg.norm(lab_all[q] - med, axis=1)
    cand = has & (de >= MARK_DE[0]) & (de <= MARK_DE[1])
    if not cand.any():
        return hi_s, out
    cmap = np.zeros((size, size), np.uint8)
    cmap[ys[q[cand]], xs[q[cand]]] = 1
    cmap = cv2.morphologyEx(cmap, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    seen_map = np.zeros((size, size), np.uint8)
    seen_map[ys[w >= 0.5], xs[w >= 0.5]] = 1
    inside = np.zeros((size, size), np.uint8)
    inside[ys, xs] = 1
    tex_i = np.full((size, size), -1, np.int64)
    tex_i[ys, xs] = np.arange(n)
    q_pos = np.full(n, -1, np.int64)
    q_pos[q] = np.arange(len(q))
    k_n, lab_c, st, _cen = cv2.connectedComponentsWithStats(cmap, connectivity=8)
    total = float(ta.sum()) or 1.0
    changed = np.zeros(n, bool)
    # 5.62.2: each patch is worked on inside its own bounding box (padded by the 7x7 rim's reach), not as a full
    # size x size mask per patch: thousands of patches made this the slowest step of a 3D build (11 minutes on the
    # server for a 2048 map, 54 s here); the result is the same texel for texel
    kernel = np.ones((7, 7), np.uint8)
    pad = 3
    for c in range(1, k_n):
        x, y, bw, bh = (int(v) for v in st[c, :4])
        x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(size, x + bw + pad), min(size, y + bh + pad)
        sel = lab_c[y0:y1, x0:x1] == c
        ti = tex_i[y0:y1, x0:x1][sel]
        ti = ti[ti >= 0]
        if not len(ti):
            continue
        area = float(ta[ti].sum()) / total
        if area < MARK_MIN_SHARE:
            continue
        span = float(np.ptp(p3[ti], axis=0).max()) / extent
        if span > MARK_EXTENT:
            continue
        rim = (cv2.dilate(sel.astype(np.uint8), kernel) > 0) & ~sel & (inside[y0:y1, x0:x1] > 0)
        if rim.any() and float(seen_map[y0:y1, x0:x1][rim].mean()) > MARK_SEEN:
            continue
        qi = q_pos[ti]
        ti, qi = ti[qi >= 0], qi[qi >= 0]
        if not len(ti):
            continue
        changed[ti] = True
        hi_s = hi_s.copy() if out["patches"] == 0 else hi_s
        hi_s[ti] = _rgb(med[qi])
        out["patches"] += 1
        out["share"] += area
    out["share"] = round(out["share"], 4)
    return hi_s, out


SHARED_MIN = 0.003      # a patch of shared texels smaller than this (share of the painted texels) is left alone


def _texel_faces(uv: np.ndarray, faces: np.ndarray, size: int) -> tuple:
    """Every (texel, face) pair of the colour map, not just the last face drawn: face, row, column, weights."""
    tuv = uv[faces] * size

    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    out = []
    for k, t in enumerate(tuv):
        d = float(cross(t[1] - t[0], t[2] - t[0]))
        if abs(d) < 1e-9:
            continue
        lo = np.maximum(np.floor(t.min(0)).astype(int), 0)
        hi = np.minimum(np.ceil(t.max(0)).astype(int) + 1, size)
        if (hi <= lo).any():
            continue
        yy, xx = np.mgrid[lo[1]:hi[1], lo[0]:hi[0]]
        q = np.stack([xx + 0.5, yy + 0.5], axis=-1) - t[0]
        b1, b2 = cross(q, t[2] - t[0]) / d, cross(t[1] - t[0], q) / d
        ins = (b1 > 1e-3) & (b2 > 1e-3) & (b1 + b2 < 1 - 1e-3)
        if ins.any():
            out.append((np.full(int(ins.sum()), k), yy[ins], xx[ins],
                        np.stack([1 - b1[ins] - b2[ins], b1[ins], b2[ins]], axis=1)))
    if not out:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0, int), np.zeros((0, 3))
    return tuple(np.concatenate(v) for v in zip(*out))


def mend_shared_texels(glb: Path, drawings: dict, out: Optional[Path] = None, min_iou: float = 0.6) -> dict:
    """Repaint texels that two surfaces share from the drawing that sees one of them. An island that the unwrap folds over
    itself gives a seen surface the paint of a hidden one (5.68.2: BS-BISONCHIEF's blanket had a dark patch, the colour of the
    fur under it, and no paint step can be right for both). -> {"share": share of the surface repainted, "views": [...]}."""
    import cv2
    glb = Path(glb)
    res = {"share": 0.0, "views": []}
    gltf, binary, pos, faces, uv, _nrm, img_i = _load(glb)
    base = _image_array(gltf, binary, img_i)
    rgb = np.asarray(base.convert("RGB")).astype(np.float32)
    if rgb.shape[0] != rgb.shape[1]:
        return res
    size = rgb.shape[0]
    f, y, x, b = _texel_faces(uv, faces, size)
    cnt = np.zeros((size, size), np.int32)
    np.add.at(cnt, (y, x), 1)
    two = cv2.morphologyEx((cnt > 1).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _cen = cv2.connectedComponentsWithStats(two, connectivity=8)
    big = [i for i in range(1, n) if st[i, 4] >= SHARED_MIN * (cnt > 0).sum()]
    if not big:
        return res
    fn = np.cross(pos[faces[:, 1]] - pos[faces[:, 0]], pos[faces[:, 2]] - pos[faces[:, 0]])
    a3 = 0.5 * np.linalg.norm(fn, axis=1)
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    per_texel = a3 / np.maximum(np.bincount(f, minlength=len(faces)), 1)
    two = cv2.dilate(np.isin(lab, big).astype(np.uint8), np.ones((7, 7), np.uint8))
    s = two[y, x] > 0
    f, y, x, b = f[s], y[s], x[s], b[s]
    p3 = (pos[faces[f]] * b[:, :, None]).sum(1)
    extent = float(np.ptp(pos, axis=0).max()) or 1.0
    best, new = np.zeros((size, size), np.float32), rgb.copy()       # how squarely the best drawing sees each texel
    for view, path in (drawings or {}).items():
        key = _view_key(view)
        if key not in AZIMUTH or not path or not Path(path).is_file():
            continue
        img = np.asarray(Image.open(path).convert("RGB").resize((RES, RES), Image.LANCZOS))
        target = _drawing_mask(img)
        right, down, toward = _basis(key)
        xy0, depth = np.stack([pos @ right, pos @ down], axis=1), -(pos @ toward)
        fit = _fit_view(xy0, depth, faces, target)
        if not fit or fit[2] < min_iou:
            continue
        sc, t, _iou = fit
        _ids, zb = _render(xy0 * sc + t, depth, faces, RES)
        pq = np.stack([p3 @ right, p3 @ down], axis=1) * sc + t
        px, py = (np.clip(np.round(pq[:, j]).astype(int), 0, RES - 1) for j in (0, 1))
        cos = fn[f] @ toward
        ok = (cos > 0.5) & (-(p3 @ toward) <= zb[py, px] + 0.008 * extent) & target[py, px] & (cos > best[y, x] + 0.05)
        if not ok.any():
            continue
        new[y[ok], x[ok]] = _bilinear(img.astype(np.float32), pq[ok])
        best[y[ok], x[ok]] = cos[ok]
        res["views"].append(key)
    if not res["views"]:
        return res
    near = cv2.morphologyEx((best > 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0
    hole = (two > 0) & (best <= 0) & near                            # specks between
    new = cv2.inpaint(np.clip(new, 0, 255).astype(np.uint8), hole.astype(np.uint8), 3, cv2.INPAINT_TELEA).astype(np.float32)
    best = np.where(hole, 0.5, best)
    w = cv2.GaussianBlur((best > 0).astype(np.float32), (0, 0), 1.0)[..., None]
    w = np.where(best[..., None] > 0, np.maximum(w, 0.7), 0.0)
    img_out = Image.fromarray(np.clip(rgb * (1 - w) + new * w + 0.5, 0, 255).astype(np.uint8))
    if base.mode in ("RGBA", "LA"):
        img_out.putalpha(base.getchannel("A"))
    _write_glb(Path(out) if out else glb, gltf, binary, {img_i: (_png_bytes(img_out), "image/png")})
    res["share"] = round(float((per_texel[f] * (best[y, x] > 0)).sum() / max(float(a3.sum()), 1e-12)), 4)
    return res


def hybrid_paint(ut_glb: Path, hi3d_glb: Path, out: Optional[Path] = None, views: Optional[dict] = None,
                 cos_lo: float = HYB_COS_LO, cos_hi: float = HYB_COS_HI, feather: float = HYB_FEATHER,
                 smooth: float = HYB_SMOOTH, tone_match: bool = True, seen_from: Optional[list] = None) -> dict:
    """Keep UltraTex's colours where the FRONT drawing sees the surface, take the Hi3D paint's colours elsewhere.

    UltraTex paints from the front drawing only and invents decoration on the sides and back (armour panels and a
    number plate on a badger's flanks, gold swirls on a cape's back); the Hi3D paint of the same mesh, averaged from
    all the drawings, is blotchier but invents nothing. Per texel of UltraTex's colour map: its 3D point and smooth
    normal; the Hi3D colour at the same surface point (same UV when both GLBs share the UV layout, else the closest
    point on the Hi3D mesh and that triangle's UV); a weight from how directly the front camera (+Z, orthographic,
    depth-tested) sees it, smoothstep(cos_lo, cos_hi) of the facing, feathered in UV space. The Hi3D colours are
    matched to UltraTex's tone (per-channel mean/std transfer in Lab, measured where the front sees well and both
    paints are trusted) so the join shows no colour jump. Metallic/roughness/normal maps stay as they are.

    cos_lo / cos_hi: facing band of the blend; smooth: how far (share of the size) the mask spreads over the mesh; feather:
    UV-space blur (texels at 1024); tone_match=False leaves Hi3D's colours as they are.

    seen_from (["front", "left", "back", ...], default the front alone): the views UltraTex had a drawing for (its
    reference and extra references); its colours are kept wherever one of those cameras sees the surface.
    views ({"left": png, "back": png, ...}, optional): reported only (the result's "views_note"); a drawing UltraTex
    was not given does not make its colours there any less invented.

    Writes out (default: in place of ut_glb). Returns {"kept_ultratex": share of the surface (by area) from
    UltraTex, "from_hi3d": share from Hi3D, "uv_same": bool, "transfer": {...}, "seconds": float, "note": str}."""
    import time
    import cv2
    t_start = time.time()
    seen = [v for v in dict.fromkeys(_view_key(v) for v in (seen_from or ["front"])) if v in AZIMUTH] or ["front"]
    ut_glb, hi3d_glb = Path(ut_glb), Path(hi3d_glb)
    gltf, binary, pos, faces, uv, _nrm, img_i = _load(ut_glb)
    g2, b2, pos2, faces2, uv2, _nrm2, img2_i = _load(hi3d_glb)
    base = _image_array(gltf, binary, img_i)
    has_alpha = base.mode in ("RGBA", "LA")
    ut_rgb = np.asarray(base.convert("RGB")).astype(np.float32)
    H0, W0 = ut_rgb.shape[:2]
    size = max(H0, W0)
    if H0 != W0:
        ut_rgb = np.asarray(base.convert("RGB").resize((size, size), Image.LANCZOS)).astype(np.float32)
    hi_img = _image_array(g2, b2, img2_i).convert("RGB")
    hi_rgb = np.asarray(hi_img).astype(np.float32)
    hh, hw = hi_rgb.shape[:2]

    ys, xs, f, bary = _texel_map(uv, faces, size)
    p3 = (pos[faces[f]] * bary[:, :, None]).sum(1)
    # smooth normals over the welded mesh (low-poly models are flat-shaded: per-facet normals would cut the blend
    # mask into facets)
    inv, wf, nw = _weld(pos, faces)
    fn = np.cross(pos[faces[:, 1]] - pos[faces[:, 0]], pos[faces[:, 2]] - pos[faces[:, 0]])
    wn = np.zeros((nw, 3))
    for c in range(3):
        np.add.at(wn, wf[:, c], fn)
    vn = wn[inv]
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    n3 = (vn[faces[f]] * bary[:, :, None]).sum(1)
    n3 /= np.maximum(np.linalg.norm(n3, axis=1, keepdims=True), 1e-12)
    extent = float(np.ptp(pos, axis=0).max()) or 1.0

    # the same surface point on the Hi3D model
    uv_same = (pos.shape == pos2.shape and faces.shape == faces2.shape and bool(np.array_equal(faces, faces2))
               and bool(np.allclose(pos, pos2, atol=1e-5 * extent)) and bool(np.allclose(uv, uv2, atol=1e-6)))
    if uv_same:
        q_uv = (uv[faces[f]] * bary[:, :, None]).sum(1)
    else:
        f2, bary2 = _closest_on_mesh(p3, pos2, faces2)
        q_uv = (uv2[faces2[f2]] * bary2[:, :, None]).sum(1)
    hi_s = _bilinear(hi_rgb, np.stack([q_uv[:, 0] * hw - 0.5, q_uv[:, 1] * hh - 0.5], axis=1))
    ut_s = ut_rgb[ys, xs]

    # how well a camera that UltraTex had a drawing for sees each texel: facing and that view's depth buffer; the
    # best of those views counts (5.38.0: the side and back drawings are references too, see ultratex.fit_extras)
    w_raw = np.zeros(len(p3))
    vpos0 = np.zeros((nw, 3))
    vpos0[inv] = pos
    vn_w0 = wn / np.maximum(np.linalg.norm(wn, axis=1, keepdims=True), 1e-12)
    w_vert = np.zeros(nw)
    for view in seen:
        right, down, toward = _basis(view)
        xy0 = np.stack([pos @ right, pos @ down], axis=1)
        lo, hi = xy0.min(axis=0), xy0.max(axis=0)
        s = (RES - 16) / max(float((hi - lo).max()), 1e-9)
        t = 8.0 - lo * s
        depth = -(pos @ toward)
        ids, zb = _render(xy0 * s + t, depth, faces, RES)
        pq = np.stack([p3 @ right, p3 @ down], axis=1) * s + t
        px = np.clip(np.round(pq[:, 0]).astype(int), 0, RES - 1)
        py = np.clip(np.round(pq[:, 1]).astype(int), 0, RES - 1)
        cos = n3 @ toward
        visible = -(p3 @ toward) <= zb[py, px] + HYB_VIS_TOL * extent
        # a side or back drawing's view is trusted only where it looks at the surface squarely (5.38.6: UltraTex's
        # left view, seen at a slant, painted a logo on the King's cape back; the front keeps the wider band)
        c_lo, c_hi = (cos_lo, cos_hi) if view == "front" else HYB_EXTRA_COS
        w_raw = np.maximum(w_raw, _smoothstep(cos, c_lo, c_hi) * visible)
        # the same for the welded vertices no texel lands on (5.38.6: this used the last view only)
        vq_ = (vpos0 @ np.stack([right, down], axis=1)) * s + t
        vx_ = np.clip(np.round(vq_[:, 0]).astype(int), 0, RES - 1)
        vy_ = np.clip(np.round(vq_[:, 1]).astype(int), 0, RES - 1)
        w_vert = np.maximum(w_vert, _smoothstep(vn_w0 @ toward, c_lo, c_hi)
                            * (-(vpos0 @ toward) <= zb[vy_, vx_] + HYB_VIS_TOL * extent))

    # soften the mask along the surface (an occlusion edge, where the body hides part of a tail, is a hard step):
    # texel weights are gathered on the welded vertices, diffused about `smooth` (share of the model's size) along
    # the mesh's edges (never across a gap, so a cape's back doesn't mix with its front), and interpolated back;
    # then feathered a little in UV space
    a3 = 0.5 * np.linalg.norm(fn, axis=1)
    tuv = uv[faces] * size
    auv = 0.5 * np.abs((tuv[:, 1, 0] - tuv[:, 0, 0]) * (tuv[:, 2, 1] - tuv[:, 0, 1])
                       - (tuv[:, 2, 0] - tuv[:, 0, 0]) * (tuv[:, 1, 1] - tuv[:, 0, 1]))
    ta = (a3 / np.maximum(auv, 1e-9))[f]               # surface area each texel stands for
    acc_v = np.zeros(nw)
    wt_v = np.zeros(nw)
    wv_f = wf[f]
    for c in range(3):
        np.add.at(acc_v, wv_f[:, c], bary[:, c] * ta * w_raw)
        np.add.at(wt_v, wv_f[:, c], bary[:, c] * ta)
    vpos = vpos0
    wv = np.where(wt_v > 0, acc_v / np.maximum(wt_v, 1e-18), w_vert)
    if smooth > 0:
        from scipy import sparse
        e = np.concatenate([wf[:, [0, 1]], wf[:, [1, 2]], wf[:, [2, 0]]])
        e = e[e[:, 0] != e[:, 1]]
        adj = sparse.coo_matrix((np.ones(2 * len(e)), (np.concatenate([e[:, 0], e[:, 1]]),
                                                       np.concatenate([e[:, 1], e[:, 0]]))), shape=(nw, nw)).tocsr()
        adj.data[:] = 1.0
        deg = np.asarray(adj.sum(1)).ravel()
        edge = float(np.median(np.linalg.norm(vpos[e[:, 0]] - vpos[e[:, 1]], axis=1))) or 1e-9
        passes = int(min(40, round(2.0 * (smooth * extent / edge) ** 2)))
        for _ in range(passes):
            wv = 0.5 * wv + 0.5 * (adj @ wv) / np.maximum(deg, 1)
    w_s = (wv[wv_f] * bary).sum(1)
    inside = np.zeros((size, size), np.float32)
    inside[ys, xs] = 1.0
    wmap = np.zeros((size, size), np.float32)
    wmap[ys, xs] = w_s
    sig = max(0.5, feather * size / 1024.0)
    num = cv2.GaussianBlur(wmap, (0, 0), sig)
    den = cv2.GaussianBlur(inside, (0, 0), sig)
    w = np.clip(num[ys, xs] / np.maximum(den[ys, xs], 1e-6), 0.0, 1.0)

    ut_min, ut_lum, hi_lum = ut_s.min(1), ut_s.mean(1), hi_s.mean(1)
    core = (ut_min >= BLEED_WHITE) & (ut_s.max(1) - ut_min <= 12) & (hi_lum <= ut_lum - BLEED_GAP)
    bleed = core.copy()
    if core.any():
        cmap = np.zeros((size, size), np.uint8)
        cmap[ys, xs] = core
        r = max(1, round(6 * size / 1024.0))
        near = cv2.dilate(cmap, np.ones((2 * r + 1, 2 * r + 1), np.uint8))[ys, xs] > 0
        bleed |= near & ((ut_lum - hi_lum >= BLEED_GAP / 2.5) | (np.abs(ut_s - hi_s).max(1) >= 40))
    bleed_share = float(ta[bleed].sum() / max(float(ta.sum()), 1e-12))

    # tone-match Hi3D to UltraTex where both are trusted (the front sees the surface well): Hi3D's trusted colours
    # are grouped (k-means in Lab) and each group gets the median Lab offset UltraTex - Hi3D over its texels; every
    # Hi3D sample moves by the offsets of the groups near its colour (soft assignment), so the fur, the cape and the
    # vest each get their own correction (one global mean/std transfer over-saturated a vest to make a face match)
    trust = (w_raw >= HYB_TRUST) & ~bleed
    transfer = {"texels": int(trust.sum())}
    hi_lab = _lab(hi_s)
    if tone_match and trust.sum() >= 200:
        ut_lab_t = _lab(ut_s[trust])
        hi_lab_t = hi_lab[trust]
        diff = ut_lab_t - hi_lab_t
        rng = np.random.default_rng(0)
        sub = rng.choice(len(hi_lab_t), min(20000, len(hi_lab_t)), replace=False)
        cen, _ = _kmeans(hi_lab_t[sub], HYB_GROUPS)
        lab_t = ((hi_lab_t[:, None, :] - cen[None]) ** 2).sum(-1).argmin(1)
        g_off = np.median(diff, axis=0)
        offs = []
        for j in range(len(cen)):
            m = lab_t == j
            o = np.median(diff[m], axis=0) if m.sum() >= 50 else g_off
            k_ = m.sum() / (m.sum() + 500.0)             # few texels: lean on the global offset
            o = k_ * o + (1 - k_) * g_off
            nrm_o = np.linalg.norm(o)
            offs.append(o * min(1.0, HYB_MAX_SHIFT / max(nrm_o, 1e-9)))
        offs = np.array(offs)
        d2 = ((hi_lab[:, None, :] - cen[None]) ** 2).sum(-1)
        sw = np.exp(-(d2 - d2.min(1, keepdims=True)) / (2 * HYB_GROUP_SIGMA ** 2))
        sw /= sw.sum(1, keepdims=True)
        hi_lab = hi_lab + sw @ offs
        hi_s = _rgb(hi_lab)
        transfer.update(groups=len(cen), offset=[round(float(v), 1) for v in g_off])
    # background bleed (5.38.2): UltraTex's generated views follow the drawing's outline, not the mesh's, so where
    # the mesh shows through a gap the drawing has (the far leg seen between the near legs) it bakes the picture's
    # white background onto the model. Texels that are pure white where the Hi3D paint of the same point is clearly
    # darker take Hi3D's colour, with the blended rim around them
    w = np.where(bleed, 0.0, w)
    marks = {"patches": 0, "share": 0.0}
    try:
        # twice: the first pass takes a mark's rim, so the second compares its middle with the colour round it
        for _pass in range(2):
            hi_s, m_ = _quiet_unseen_marks(hi_s, ut_s, w, p3, ys, xs, ta, size, extent)
            if _pass == 0:
                marks = m_
            if not m_["patches"]:
                break
    except Exception as exc:  # noqa: BLE001
        marks = {"patches": 0, "share": 0.0, "error": str(exc)[:120]}
    new_t = ut_s * w[:, None] + hi_s * (1.0 - w[:, None])

    new = ut_rgb.copy()
    new[ys, xs] = new_t
    # carry the new colours a few texels into the UV gutters (no invented colour peeking out along seams / mips)
    ins8 = inside.astype(np.uint8)
    # (each gutter texel takes its nearest painted texel: a dilation takes the lightest neighbour, which kept the
    # white of a replaced background patch alive along its seams)
    new = _fill_gutters(new, ins8 > 0, reach=max(4, round(8 * size / 1024.0)))
    out_img = Image.fromarray(np.clip(new + 0.5, 0, 255).astype(np.uint8))
    if out_img.size != base.size:
        out_img = out_img.resize(base.size, Image.LANCZOS)
    if has_alpha:
        out_img.putalpha(base.getchannel("A"))
    _write_glb(Path(out or ut_glb), gltf, binary, {img_i: (_png_bytes(out_img), "image/png")})

    # shares by surface area
    kept = float((w * ta).sum() / max(ta.sum(), 1e-12))
    views_note = None
    if views:
        unused = sorted(_view_key(v) for v in views if _view_key(v) not in seen)
        if unused:
            views_note = f"drawings {', '.join(unused)} were not given to UltraTex, so they keep none of its colours"
    where = "the front drawing sees" if seen == ["front"] else f"the {', '.join(seen)} drawings see"
    note = (f"hybrid paint: UltraTex kept where {where} the surface ({kept * 100:.0f}% of it), Hi3D's paint "
            f"(tone-matched) on the other and hidden surfaces ({(1 - kept) * 100:.0f}%), so no invented decoration "
            "where no drawing shows any")
    if bleed_share >= 0.0005:
        note += (f"; white background that UltraTex baked onto the model ({bleed_share * 100:.1f}% of the surface, "
                 "seen through a gap in a drawing) was replaced by Hi3D's colours")
    if marks.get("patches"):
        note += (f"; {marks['patches']} small mark{'s' if marks['patches'] != 1 else ''} Hi3D painted where no drawing "
                 f"sees ({marks['share'] * 100:.1f}% of the surface) took the colour round {'them' if marks['patches'] != 1 else 'it'}")
    return {"kept_ultratex": round(kept, 3), "from_hi3d": round(1.0 - kept, 3), "uv_same": uv_same,
            "bleed": round(bleed_share, 4), "marks": marks, "transfer": transfer, "views_note": views_note,
            "seconds": round(time.time() - t_start, 1), "note": note}


def separate_parts(glb: Path, min_share: float = 0.02, gap: float = 0.015) -> list:
    """Parts of the model that are separate pieces standing clear of the body (5.38.2: the King's tail came out twice
    as a lump on the ground beside him, 11% of the surface and 5% of his size away from his body; his front drawing
    shows the tail beside him and not where it joins). A piece counts when it holds at least min_share of the surface
    and its surface comes no nearer than gap (share of the model's size) to the largest piece's; a piece that pokes
    into the body crosses its surface and is joined for every practical purpose. Distances are taken between points
    spread evenly over both surfaces, so a few large triangles measure like many small ones.
    -> [{"share": of the surface, "gap": nearest distance / model size, "centre": [x, y, z]}], largest first."""
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    _g, _b, pos, faces, _uv, _n, _i = _load(Path(glb))
    inv, wf, nw = _weld(pos, faces)
    e = np.concatenate([wf[:, [0, 1]], wf[:, [1, 2]], wf[:, [2, 0]]])
    nc, lab = connected_components(sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(nw, nw)),
                                   directed=False)
    if nc < 2:
        return []
    tri = pos[faces]
    fa = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    flab = lab[wf[:, 0]]
    area = np.bincount(flab, weights=fa, minlength=nc)
    total = max(float(area.sum()), 1e-12)
    order = np.argsort(-area)
    extent = float(np.ptp(pos, axis=0).max()) or 1.0
    rng = np.random.default_rng(0)

    def spread(sel, n):
        """n points evenly over the faces sel (by area), plus their corners."""
        idx = np.nonzero(sel)[0]
        pick = rng.choice(idx, size=n, p=fa[idx] / max(float(fa[idx].sum()), 1e-12))
        r1, r2 = np.sqrt(rng.random(n)), rng.random(n)
        t3 = tri[pick]
        pts = (1 - r1)[:, None] * t3[:, 0] + (r1 * (1 - r2))[:, None] * t3[:, 1] + (r1 * r2)[:, None] * t3[:, 2]
        return np.concatenate([pts, tri[idx].reshape(-1, 3)])

    tree = cKDTree(spread(flab == order[0], 120000))
    out = []
    for k in order[1:]:
        share = float(area[k] / total)
        if share < min_share:
            break
        pts = spread(flab == k, max(4000, int(120000 * share)))
        d, _ = tree.query(pts, workers=-1)
        if float(d.min()) / extent > gap:
            out.append({"share": round(share, 3), "gap": round(float(d.min()) / extent, 3),
                        "centre": [round(float(v), 3) for v in pts.mean(axis=0)]})
    return out


# ------------------------------------------------------------------ loose pieces

def drop_loose_pieces(glb: Path, min_share: float = 0.03, away: float = 0.02) -> int:
    """Delete small pieces floating apart from the model (under min_share of the surface and more than `away` of the
    model's size from its largest piece), the stray chunks a refiner sometimes leaves by a paw or on a post. Returns
    how many pieces were removed.
    5.63.0: the pieces' vertices go too. Only the triangle list was rewritten, so a chunk 1.4 units out was "removed"
    while its vertices and the POSITION min/max stayed: the file's bounds still reached it, and every reader that
    takes bounds from the vertices or the accessor (the flat-model check, the preview's framing) was off."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    glb = Path(glb)
    gltf, binary = _read_glb(glb)
    best = None
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            if prim.get("mode", 4) != 4 or "indices" not in prim:
                continue
            n = gltf["accessors"][prim["attributes"]["POSITION"]]["count"]
            if best is None or n > best[0]:
                best = (n, prim)
    if best is None:
        return 0
    prim = best[1]
    pos = _accessor(gltf, binary, prim["attributes"]["POSITION"])[:, :3]
    faces = _accessor(gltf, binary, prim["indices"]).reshape(-1, 3).astype(np.int64)
    size = float(np.ptp(pos, axis=0).max()) or 1.0
    # weld: vertices split along UV seams share a position
    q = np.round(pos / (size * 1e-5)).astype(np.int64)
    _, weld = np.unique(q, axis=0, return_inverse=True)
    weld = weld.reshape(-1)
    f = weld[faces]
    nv = int(weld.max()) + 1
    rows = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
    cols = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
    ncomp, lab = connected_components(coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(nv, nv)), directed=False)
    if ncomp < 2:
        return 0
    flab = lab[f[:, 0]]
    area = 0.5 * np.linalg.norm(np.cross(pos[faces[:, 1]] - pos[faces[:, 0]], pos[faces[:, 2]] - pos[faces[:, 0]]), axis=1)
    carea = np.bincount(flab, weights=area, minlength=ncomp)
    share = carea / (carea.sum() or 1.0)
    main = int(share.argmax())
    tree = cKDTree(pos[np.unique(faces[flab == main])])
    drop = []
    for c in np.nonzero((share < min_share) & (share > 0))[0]:
        vs = np.unique(faces[flab == c])
        d, _ = tree.query(pos[vs[:: max(1, len(vs) // 40)]])
        if float(np.min(d)) > away * size:
            drop.append(int(c))
    if not drop:
        return 0
    keep = ~np.isin(flab, drop)
    acc = gltf["accessors"][prim["indices"]]
    new_idx = faces[keep].reshape(-1)
    views_data = _compact_vertices(gltf, binary, prim, new_idx, len(pos))
    if views_data is not None:
        used = np.zeros(len(pos), bool)
        used[new_idx] = True
        new_idx = (np.cumsum(used) - 1)[new_idx]
    dtype = np.uint32 if int(new_idx.max()) > 65535 or acc["componentType"] == 5125 else np.uint16
    acc.update(count=int(new_idx.size), componentType=5125 if dtype == np.uint32 else 5123, byteOffset=0)
    acc.pop("max", None)
    acc.pop("min", None)
    view_i = acc["bufferView"]
    shared = sum(1 for a in gltf["accessors"] if a.get("bufferView") == view_i) > 1
    if shared:                                       # give the indices a bufferView of their own
        gltf["bufferViews"].append({"buffer": 0, "byteLength": 0})
        view_i = len(gltf["bufferViews"]) - 1
        acc["bufferView"] = view_i
    gltf["bufferViews"][view_i].pop("byteStride", None)
    gltf["bufferViews"][view_i]["target"] = 34963
    _write_glb(glb, gltf, binary, {}, {**(views_data or {}), view_i: new_idx.astype(dtype).tobytes()})
    return len(drop)


def _compact_vertices(gltf: dict, binary: bytes, prim: dict, new_idx: np.ndarray, n_vert: int) -> Optional[dict]:
    """5.63.0: keep only the vertices the triangles in new_idx still use, in every vertex attribute of the primitive
    (and its morph targets); POSITION's min/max are written again. -> {bufferView index: new bytes} for _write_glb
    (the accessors are updated in place), or None when it is left as it was: nothing to drop, or an attribute that is
    sparse or shared with another primitive (then only the triangle list changes, as before)."""
    used = np.zeros(n_vert, bool)
    used[new_idx] = True
    if used.all():
        return None
    mine = list(prim["attributes"].values()) + [a for t in prim.get("targets") or [] for a in t.values()]
    others = set()
    for mesh in gltf.get("meshes", []):
        for q in mesh.get("primitives", []):
            if q is not prim:
                others.update(q.get("attributes", {}).values())
                others.update(a for t in q.get("targets") or [] for a in t.values())
    accs = gltf["accessors"]
    if others & set(mine) or any(accs[a].get("sparse") or "bufferView" not in accs[a] or accs[a]["count"] != n_vert
                                  for a in mine):
        return None
    raw = np.frombuffer(binary, dtype=np.uint8)
    views = gltf["bufferViews"]
    out: dict = {}
    pos_acc = prim["attributes"]["POSITION"]
    for a in dict.fromkeys(mine):
        acc = accs[a]
        bv = views[acc["bufferView"]]
        dt = np.dtype(_COMP[acc["componentType"]])
        width = dt.itemsize * _NCOMP[acc["type"]]
        stride = bv.get("byteStride") or width
        start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        rows = raw[start + stride * np.nonzero(used)[0][:, None] + np.arange(width)[None, :]]
        data = np.ascontiguousarray(rows).tobytes()
        view_i = acc["bufferView"]
        alone = sum(1 for x in accs if x.get("bufferView") == view_i) == 1 and not any(
            im.get("bufferView") == view_i for im in gltf.get("images", []))
        if not alone:                                    # an interleaved or shared view: a view of its own
            views.append({"buffer": 0, "byteLength": 0, "target": 34962})
            view_i = len(views) - 1
            acc["bufferView"] = view_i
        views[view_i].pop("byteStride", None)
        acc.update(count=int(used.sum()), byteOffset=0)
        if a == pos_acc or "min" in acc or "max" in acc:
            vals = np.frombuffer(data, dtype=dt).reshape(int(used.sum()), -1)
            acc["min"], acc["max"] = vals.min(axis=0).tolist(), vals.max(axis=0).tolist()
        out[view_i] = data
    return out


# ------------------------------------------------------------------ ground contacts (a count that needs no vision model)

def ground_contacts(glb: Path, band: float = 0.06) -> Optional[int]:
    """How many separate places the model stands on: the parts within the lowest `band` of its height, seen from
    above, counted as separate blobs (feet, a tail tip resting on the ground, a cape hem, a lump). Extra legs show up
    as extra contacts. None when it can't be read."""
    import cv2
    try:
        gltf, binary, pos, faces, _uv, _n, _i = _load(Path(glb))
    except Exception:  # noqa: BLE001
        return None
    y0, h = float(pos[:, 1].min()), float(np.ptp(pos[:, 1])) or 1.0
    t = pos[faces]
    ws = [(a / 4, b / 4) for a in range(5) for b in range(5 - a)]
    pts = np.concatenate([t[:, 0] * (1 - a - b) + t[:, 1] * a + t[:, 2] * b for a, b in ws])
    low = pts[pts[:, 1] < y0 + band * h]
    if len(low) < 10:
        return None
    xz = pos[:, [0, 2]]
    lo, size = xz.min(axis=0), float(np.ptp(xz, axis=0).max()) or 1.0
    res = 160
    ij = np.clip(((low[:, [0, 2]] - lo) / size * (res - 1)).astype(int), 0, res - 1)
    grid = np.zeros((res, res), np.uint8)
    grid[ij[:, 1], ij[:, 0]] = 1
    grid = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, _lab, stats, _ = cv2.connectedComponentsWithStats(grid, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA] if n > 1 else []
    big = max(areas) if len(areas) else 0
    return int(sum(1 for a in areas if a >= max(4, big * 0.08)))


def _geometry(path: Path) -> tuple:
    """(positions, faces) of every triangle mesh in a GLB, placed by its node, textured or not (a game model made with
    texture=false has no UVs)."""
    gltf, binary = _read_glb(path)
    mats = _node_matrices(gltf)
    P, F, off = [], [], 0
    for mi, mesh in enumerate(gltf.get("meshes", [])):
        m = mats.get(mi, np.eye(4))
        for prim in mesh.get("primitives", []):
            a = prim.get("attributes", {})
            if "POSITION" not in a or prim.get("mode", 4) != 4:
                continue
            pos = _accessor(gltf, binary, a["POSITION"])[:, :3] @ m[:3, :3].T + m[:3, 3]
            fc = (_accessor(gltf, binary, prim["indices"]).reshape(-1, 3).astype(np.int64) if "indices" in prim
                  else np.arange(len(pos)).reshape(-1, 3))
            P.append(pos)
            F.append(fc + off)
            off += len(pos)
    if not P:
        raise ValueError("no triangle mesh in the model")
    return np.concatenate(P), np.concatenate(F)


LEG_BANDS = (0.04, 0.06, 0.08, 0.1)    # heights (share of the model) the feet are looked for in
LEG_ELONGATED = 2.2                    # a blob longer than this many times its width is a tail, a hem or a lump
LEG_CENTRE = 0.05                      # a blob this close to the centre line (share of the model's size) isn't a foot


def leg_contacts(glb: Path) -> Optional[dict]:
    """Feet seen from below: the parts in the lowest few percent of the model's height, as separate blobs, at several
    heights (a paw lifted mid-stride or a model standing slightly tilted reaches the ground a little higher). A
    compact blob is a foot; a long thin one is a tail resting on the ground, a cape hem or a lump. Round 4: the three
    8-legged wolves give 7-8 feet, Gus 2 and the King 2 (plus his tail and the lump behind his foot).
    -> {"legs": feet at the height that shows the most, "other": the long blobs there, "band": that height,
        "by_band": {band: [feet, other]}}; None when it can't be read."""
    import cv2
    try:
        pos, faces = _geometry(Path(glb))
    except Exception:  # noqa: BLE001
        return None
    if len(pos) < 4 or len(faces) < 4:
        return None
    y0, h = float(pos[:, 1].min()), float(np.ptp(pos[:, 1])) or 1.0
    t = pos[faces]
    ws = [(a / 4, b / 4) for a in range(5) for b in range(5 - a)]
    pts = np.concatenate([t[:, 0] * (1 - a - b) + t[:, 1] * a + t[:, 2] * b for a, b in ws])
    xz = pos[:, [0, 2]]
    lo, size = xz.min(axis=0), float(np.ptp(xz, axis=0).max()) or 1.0
    res = 160
    cx_px = (float(np.median(pos[:, 0])) - lo[0]) / size * (res - 1)     # the body's centre line (a cape or a
    # lump at one side moves the box's centre, not the median)
    by_band, best = {}, None
    for band in LEG_BANDS:
        low = pts[pts[:, 1] < y0 + band * h]
        if len(low) < 10:
            continue
        ij = np.clip(((low[:, [0, 2]] - lo) / size * (res - 1)).astype(int), 0, res - 1)
        grid = np.zeros((res, res), np.uint8)
        grid[ij[:, 1], ij[:, 0]] = 1
        grid = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(grid, connectivity=8)
        if n <= 1:
            continue
        areas = stats[1:, cv2.CC_STAT_AREA]
        big = int(areas.max())
        feet = other = 0
        for k in range(1, n):
            a = int(stats[k, cv2.CC_STAT_AREA])
            if a < max(4, big * 0.08):
                continue
            ys, xs = np.nonzero(lab == k)
            (_c, (rw, rh), _a) = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
            lng, sht = max(rw, rh, 1.0), max(min(rw, rh), 1.0)
            # feet stand to the sides of the centre line (left/right pairs); a blob on the centre line is a tail
            # tip or a hem resting on the ground (round 4: the King's tail behind him)
            off = abs(xs.mean() - cx_px) / res
            if lng / sht > LEG_ELONGATED or (off < LEG_CENTRE and n > 2):
                other += 1
            else:
                feet += 1
        by_band[band] = [feet, other]
        if best is None or feet > by_band[best][0]:
            best = band
    if best is None:
        return None
    return {"legs": by_band[best][0], "other": by_band[best][1], "band": best, "by_band": by_band}


_NUM = {"no": 0, "zero": 0, "one": 1, "a": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "eight": 8}


def expected_count(description: Optional[str], part: str) -> Optional[int]:
    """'four legs' / '4 legs' / 'one bushy tail' in a description -> the number, else None."""
    import re
    if not description:
        return None
    m = re.search(r"\b(no|zero|one|a|two|three|four|five|six|eight|\d+)\s+(?:[a-z-]+\s+){0,2}" + part + r"s?\b",
                  description.lower())
    if not m:
        return None
    w = m.group(1)
    return int(w) if w.isdigit() else _NUM.get(w)
