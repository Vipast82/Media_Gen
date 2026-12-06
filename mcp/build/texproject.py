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
                     snap_strength: float = SNAP_STRENGTH, drift_repaint: bool = False) -> dict:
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
        in the drawing are left alone; result "palette"."""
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
    grown = cv2.dilate(new, np.ones((3, 3), np.uint8), iterations=1)
    ring = (cv2.dilate(inside, np.ones((5, 5), np.uint8)) > 0) & (inside == 0)
    for _ in range(2):
        new[ring] = grown[ring]
        grown = cv2.dilate(new, np.ones((3, 3), np.uint8), iterations=1)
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


# ------------------------------------------------------------------ loose pieces

def drop_loose_pieces(glb: Path, min_share: float = 0.03, away: float = 0.02) -> int:
    """Delete small pieces floating apart from the model (under min_share of the surface and more than `away` of the
    model's size from its largest piece), the stray chunks a refiner sometimes leaves by a paw or on a post. Only the
    triangle list of the textured mesh is rewritten. Returns how many pieces were removed."""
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
    _write_glb(glb, gltf, binary, {}, {view_i: new_idx.astype(dtype).tobytes()})
    return len(drop)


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
