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

AZIMUTH = {"front": 0.0, "left": 90.0, "back": 180.0, "right": 270.0}
RES = 1024             # silhouette / depth render size per view
MIN_IOU = 0.80         # a view whose outline matches the model's silhouette worse than this is not painted
EXP = 4.0              # cos^EXP view weights: the most head-on drawing wins
FACING_MIN = 0.15      # cos of the view angle under which a view doesn't paint (grazing)
EDGE_PX = 4            # stay this far inside a drawing's outline (its edge holds background and line art)
BLEND_LO, BLEND_HI = 0.25, 0.55   # facing of the best view: below LO keep the model's colour, above HI the drawing's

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


def _camera(view: str):
    a = math.radians(AZIMUTH[view])
    right = np.array([math.cos(a), 0.0, -math.sin(a)])
    toward = np.array([math.sin(a), 0.0, math.cos(a)])        # from the model toward the camera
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
    best = (0.0, s0, t0)
    for ds in (0.94, 0.97, 1.0, 1.03, 1.06):
        for dx in (-12, -6, 0, 6, 12):
            for dy in (-12, -6, 0, 6, 12):
                s = s0 * ds
                t = t0 + np.array([dx, dy]) + (1 - ds) * s0 * (lo + hi) / 2
                ids, _ = _render((xy0 * s + t) * k, depth, faces, small)
                v = _iou(ids >= 0, tgt)
                if v > best[0]:
                    best = (v, s, t)
    return best[1], best[2], best[0]


def paint_from_views(glb: Path, views: dict, out: Optional[Path] = None) -> dict:
    """Project the framed views ({view: PNG path}, Pixal3D's front / left / back / right) onto the GLB's colour map.
    Writes the GLB in place (or to out). Returns {"painted": bool, "views": {view: iou}, "skipped": {view: reason},
    "coverage": share of the surface the drawings painted, "note": a line for the job's notes}."""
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
    acc = np.zeros((len(f), 3), dtype=np.float64)
    wsum = np.zeros(len(f), dtype=np.float64)
    best_cos = np.zeros(len(f), dtype=np.float64)
    used, skipped = {}, {}
    for view, path in views.items():
        if view not in AZIMUTH or not path or not Path(path).is_file():
            continue
        img = np.asarray(Image.open(path).convert("RGB").resize((RES, RES), Image.LANCZOS))
        target = _drawing_mask(img)
        right, toward = _camera(view)
        xy0 = np.stack([pos @ right, -pos[:, 1]], axis=1)          # image x right, y down
        depth = -(pos @ toward)                                     # bigger = farther from the camera
        fit = _fit_view(xy0, depth, faces, target)
        if fit is None:
            skipped[view] = "nothing to match"
            continue
        s, t, iou = fit
        if iou < MIN_IOU:
            skipped[view] = f"its outline doesn't match the model ({iou:.2f})"
            continue
        used[view] = round(iou, 3)
        ids, zb = _render(xy0 * s + t, depth, faces, RES)
        inner = cv2.distanceTransform(target.astype(np.uint8), cv2.DIST_L2, 3)
        pq = np.stack([p3 @ right, -p3[:, 1]], axis=1) * s + t
        px = np.clip(np.round(pq[:, 0]).astype(int), 0, RES - 1)
        py = np.clip(np.round(pq[:, 1]).astype(int), 0, RES - 1)
        cos = n3 @ toward
        dz = -(p3 @ toward)
        vis = (cos > FACING_MIN) & (dz <= zb[py, px] + tol) & (inner[py, px] > EDGE_PX)
        w = np.where(vis, np.clip(cos, 0, 1) ** EXP * np.clip((inner[py, px] - EDGE_PX) / 6.0, 0, 1), 0.0)
        # bilinear colour lookup
        col = _bilinear(img, pq)
        acc += col * w[:, None]
        wsum += w
        best_cos = np.where(vis, np.maximum(best_cos, cos), best_cos)
    if not used:
        return {"painted": False, "views": {}, "skipped": skipped, "coverage": 0.0,
                "note": "the colours were not painted from the drawings: "
                        + "; ".join(f"{v}: {r}" for v, r in skipped.items()) if skipped else "no drawings to paint from"}
    painted = acc / np.maximum(wsum[:, None], 1e-9)
    blend = np.clip((best_cos - BLEND_LO) / (BLEND_HI - BLEND_LO), 0, 1) * (wsum > 1e-6)
    new = base_rgb.copy()
    new[ys, xs] = base_rgb[ys, xs] * (1 - blend[:, None]) + painted * blend[:, None]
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
    _write_glb(Path(out or glb), gltf, binary, {img_i: (_png_bytes(out_img), "image/png")})
    cover = float((blend > 0.5).mean())
    note = (f"colours painted from the drawings ({', '.join(f'{v} {iou:.2f}' for v, iou in used.items())} outline "
            f"match), covering {cover * 100:.0f}% of the surface; the rest keeps the model's own colours")
    if skipped:
        note += "; left out: " + "; ".join(f"{v}: {r}" for v, r in skipped.items())
    return {"painted": True, "views": used, "skipped": skipped, "coverage": round(cover, 3), "note": note}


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
