"""5.69.0: an existing 3D model made ready to print: solid, in millimetres, standing flat, in up to four plain colours.

A model that comes from a picture (or from anywhere else) is a surface with a texture. A printer needs a closed solid
and one of four filaments for every bit of its skin. Here:

- load(): any file as triangles with a colour at every point of the surface, Z up, in mm;
- solid(): a manifold3d solid: the mesh as it is when it is closed, else rebuilt from a voxel shell and pulled back onto
  the original surface;
- flat_bottom(): trims a sliver off the bottom when the model would stand on a few points;
- paint(): the filament of every triangle. Matched in CIELAB with lightness counting less than hue (a texture has
  shadows baked in, and those must not come out as black patches), then smoothed over the surface so that borders are
  clean and specks too small for the nozzle join their neighbours.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Optional

import numpy as np

import printshape as P

log = logging.getLogger("media-mcp.printmodel")
L_WEIGHT = 0.6                             # how much lightness counts against hue when a colour is matched
SMOOTH = 14.0                              # Lab units a triangle pays when all its neighbours have another colour
MAX_TRIS = 380000                          # what the slicer and the browser still open quickly
SAMPLES = 600000


class Surface:
    """Triangles (mm, Z up) and their colours as a cloud of points: .points, .normals, .rgb, .label (or None)."""

    def __init__(self, vertices, faces, face_rgb: Callable, face_label=None):
        self.vertices, self.faces = np.asarray(vertices, float), np.asarray(faces, np.int64)
        self._rgb = face_rgb                                   # f(face index, barycentric) -> uint8 RGB
        self.face_label = face_label
        self.points = None

    def sample(self, n: int = SAMPLES, seed: int = 0) -> None:
        tri = self.vertices[self.faces]
        cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area = np.linalg.norm(cr, axis=1) / 2
        if area.sum() <= 0:
            raise ValueError("the model has no surface")
        rng = np.random.default_rng(seed)
        f = np.searchsorted(np.cumsum(area) / area.sum(), rng.random(n)).clip(0, len(area) - 1)
        r = np.sqrt(rng.random(n))
        s = rng.random(n)
        b = np.c_[1 - r, r * (1 - s), r * s]
        self.points = (tri[f] * b[:, :, None]).sum(1)
        self.normals = cr[f] / np.maximum(2 * area[f], 1e-12)[:, None]
        self.rgb = self._rgb(f, b)
        self.label = None if self.face_label is None else np.asarray(self.face_label)[f]


def _colour_of(m) -> tuple:
    """(function of face and barycentric -> RGB, does it have colours) for one trimesh mesh."""
    from trimesh.visual import color as tc
    v = m.visual
    faces = m.faces
    try:
        if v.kind == "texture" and v.uv is not None:
            mat = v.material
            img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
            factor = getattr(mat, "baseColorFactor", None)
            f3 = np.ones(3)
            if factor is not None:
                f3 = np.asarray(factor, float)[:3]
                f3 = f3 / 255.0 if f3.max() > 1.0 else f3
            if img is None:
                c = np.asarray(mat.main_color, np.uint8)[:3]
                return (lambda f, b: np.tile(c, (len(f), 1))), False
            px = np.asarray(img.convert("RGB"))
            uv = np.asarray(v.uv, float)

            def at(f, b):
                q = (uv[faces[f]] * b[:, :, None]).sum(1)
                x = (np.mod(q[:, 0], 1.0) * (px.shape[1] - 1)).round().astype(int)
                y = ((1.0 - np.mod(q[:, 1], 1.0)) * (px.shape[0] - 1)).round().astype(int)
                return (px[y, x] * f3).clip(0, 255).astype(np.uint8)
            return at, True
        if v.kind == "vertex":
            vc = np.asarray(v.vertex_colors)[:, :3].astype(float)
            return (lambda f, b: (vc[faces[f]] * b[:, :, None]).sum(1).round().astype(np.uint8)), True
        if v.kind == "face":
            fc = np.asarray(v.face_colors)[:, :3]
            return (lambda f, b: fc[f]), True
    except Exception as exc:  # noqa: BLE001
        log.info("colours of a mesh not read: %s", exc)
    c = np.asarray(tc.DEFAULT_COLOR if hasattr(tc, "DEFAULT_COLOR") else [180, 180, 180, 255], np.uint8)[:3]
    return (lambda f, b: np.tile(c, (len(f), 1))), False


def load(path: Path, size_mm: Optional[float] = None, axis: str = "auto") -> tuple:
    """(Surface, info). size_mm: the wanted size (axis: "height", "width", "depth", or "auto" for the longest side); None
    keeps the file's own size: millimetres for .stl and .3mf, and for .glb and .obj metres when that gives a size
    between 5 and 2000 mm, else millimetres."""
    path = Path(path)
    ext = path.suffix.lower()
    label, mixes = None, []
    if ext == ".3mf":
        import print3mf
        got = print3mf.read(path)
        v, f, label, palette = got["vertices"], got["faces"], got["labels"], got["colors"]
        mixes = got["mixes"]
        pal = np.array([P._rgb(c) for c in palette], np.uint8)
        rgb = lambda fi, b: pal[label[fi] - 1]                                       # noqa: E731
        coloured = len(palette) > 1
    else:
        import trimesh
        try:
            sc = trimesh.load(str(path), force="scene", process=False)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"{path.name} could not be read as a 3D model ({str(exc)[:160]})") from exc
        ms = [m for m in sc.dump() if isinstance(m, trimesh.Trimesh) and len(m.faces)]
        if not ms:
            raise ValueError(f"{path.name} holds no triangles")
        off, vs, fs, fns, starts = 0, [], [], [], [0]
        coloured = False
        for m in ms:
            vs.append(np.asarray(m.vertices, float))
            fs.append(np.asarray(m.faces) + off)
            off += len(m.vertices)
            fn, has = _colour_of(m)
            fns.append(fn)
            coloured = coloured or has
            starts.append(starts[-1] + len(m.faces))
        v, f = np.concatenate(vs), np.concatenate(fs)
        starts = np.array(starts)

        def rgb(fi, b):
            out = np.zeros((len(fi), 3), np.uint8)
            which = np.searchsorted(starts, fi, side="right") - 1
            for i, fn in enumerate(fns):
                at = which == i
                if at.any():
                    out[at] = fn(fi[at] - starts[i], b[at])
            return out
        palette = None
        if ext != ".stl":                              # glTF and OBJ: Y up, front +Z -> Z up, front -Y
            v = np.c_[v[:, 0], -v[:, 2], v[:, 1]]
    ext3 = np.ptp(v, axis=0)
    if size_mm:
        side = {"width": ext3[0], "depth": ext3[1], "height": ext3[2]}.get(axis, ext3.max())
        k = float(size_mm) / max(side, 1e-9)
    elif ext in (".stl", ".3mf"):
        k = 1.0
    else:
        k = 1000.0 if 0.005 <= ext3.max() <= 2.0 else 1.0
    v = v * k
    lo, hi = v.min(0), v.max(0)
    v = v - np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    return Surface(v, f, rgb, label), {"scale": k, "size_mm": [round(float(x), 2) for x in np.ptp(v, axis=0)],
                                       "triangles": int(len(f)), "coloured": bool(coloured), "palette": palette, "mixes": mixes}


# ================================================================== a closed solid
def _weld(v: np.ndarray, f: np.ndarray, tol: float) -> tuple:
    key = np.round(v / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    f = inv.reshape(-1)[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    return v[first], f


def _caps(v: np.ndarray, f: np.ndarray) -> tuple:
    """(points, triangles) with a lid over every hole: the open edges followed round, each loop closed with a fan from
    its middle. A model made from a picture often has no underside."""
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    key = np.sort(e, 1)
    _, first, cnt = np.unique(key, axis=0, return_index=True, return_counts=True)
    after: dict = {}
    for a, b in e[first[cnt == 1]]:                    # an open edge a -> b; its lid runs b -> a
        after.setdefault(int(b), []).append(int(a))
    pts, tris = [], []
    while after:
        start = next(iter(after))
        loop, at = [start], start
        while at in after:
            to = after[at].pop()
            if not after[at]:
                del after[at]
            if to == start:
                break
            loop.append(to)
            at = to
        if len(loop) < 3 or at not in loop:
            continue
        c = len(v) + len(pts)
        pts.append(v[loop].mean(0))
        tris += [(a, b, c) for a, b in zip(loop, loop[1:] + loop[:1])]
    if not tris:
        return v, f
    return np.concatenate([v, pts]), np.concatenate([f, np.array(tris, np.int64)])


def _manifold(v, f):
    import manifold3d as mf
    try:
        m = mf.Manifold(mf.Mesh(np.ascontiguousarray(v, np.float32), np.ascontiguousarray(f, np.uint32)))
    except Exception as exc:  # noqa: BLE001           (4.0 raises, 3.x gave a status)
        log.info("not a closed mesh: %s", exc)
        return None
    if m.is_empty() or "no" not in str(m.status()).lower():
        return None
    return m


def solid(s: Surface, detail: Optional[float] = None) -> tuple:
    """(manifold3d solid, how: "as it is", "holes closed" or "rebuilt"). Shells inside other shells (an AI model's inner surfaces) are
    dropped, shells that touch are joined; loose pieces are kept (the checks name them)."""
    import manifold3d as mf
    size = np.ptp(s.vertices, axis=0)
    v, f = _weld(s.vertices, s.faces, max(size.max() * 1e-6, 1e-5))
    m = _manifold(v, f)
    if m is None:
        m = _manifold(v, f[:, ::-1])
    if m is not None and m.volume() < 0:
        m = _manifold(v, f[:, ::-1])
    how = "as it is"
    if m is None:
        v, f = _caps(v, f)
        m, how = _manifold(v, f), "holes closed"
        if m is not None and m.volume() < 0:
            m = _manifold(v, f[:, ::-1])
    if m is not None and m.volume() > 1e-4 * float(np.prod(np.maximum(size, 1e-3))):
        bits = m.decompose()
        if len(bits) > 1:
            bits = [b for b in bits if b.volume() > 0.05]
            m = mf.Manifold.batch_boolean(bits, mf.OpType.Add) if bits else m
        return m, how
    return _rebuild(s, detail, Surface(v, f, s._rgb)), "rebuilt"


def _rebuild(s: Surface, detail: Optional[float], lids: Optional[Surface] = None) -> "object":
    """A closed skin round the surface: voxels the surface runs through, the outside found by flooding, the border
    smoothed, meshed, and its points moved back onto the surface they stand next to."""
    from scipy import ndimage as nd
    from scipy.spatial import cKDTree
    from skimage import measure
    size = np.ptp(s.vertices, axis=0)
    h = max(detail or 0.0, size.max() / 260.0, 0.15)
    if s.points is None:
        s.sample()
    pad = 4
    lo = s.vertices.min(0) - pad * h
    n = np.ceil(size / h).astype(int) + 2 * pad + 1
    grid = np.zeros(n, bool)
    src = lids or s                                    # with a lid over each hole: flooding would run in through it
    need = int(8 * (np.linalg.norm(np.cross(src.vertices[src.faces[:, 1]] - src.vertices[src.faces[:, 0]],
                                            src.vertices[src.faces[:, 2]] - src.vertices[src.faces[:, 0]]), axis=1).sum() / 2) / h ** 2)
    dense = Surface(src.vertices, src.faces, lambda f, b: np.zeros((len(f), 3), np.uint8))
    dense.sample(max(200_000, min(need, 6_000_000)), 1)
    grid[tuple(((dense.points - lo) / h).round().astype(int).T)] = True
    for close in (1, 2, 3, 4):                         # a hole a few voxels wide is bridged
        shell = nd.binary_dilation(grid, iterations=close)
        out, _ = nd.label(~shell)
        inside = out != out[0, 0, 0]
        full = nd.binary_erosion(inside, iterations=close) | grid
        if full.sum() > 1.6 * grid.sum() or close == 4:
            break
    keep, k = nd.label(full, np.ones((3, 3, 3)))
    if k > 1:
        cnt = np.bincount(keep.ravel())
        full = np.isin(keep, [i for i in range(1, k + 1) if cnt[i] > max(27, 0.0005 * cnt[1:].sum())])
    sd = nd.distance_transform_edt(full) - nd.distance_transform_edt(~full)
    sd = nd.gaussian_filter(sd.astype(np.float32), 0.8)
    v, f, _, _ = measure.marching_cubes(sd, 0.0)
    v = v * h + lo
    tree = cKDTree(s.points)
    d, i = tree.query(v, workers=-1)
    near = (d < 1.6 * h) & bool(full.sum() > 1.6 * grid.sum())      # a skin with nothing inside keeps its two voxels
    # the skin stands half a voxel outside the surface: each point goes to the plane of the surface point next to it
    nrm = s.normals[i]
    off = ((v - s.points[i]) * nrm).sum(1)
    v2 = v.copy()
    v2[near] -= (nrm * off[:, None])[near] * 0.95
    m = _manifold(v2, f) or _manifold(v2, f[:, ::-1]) or _manifold(v, f) or _manifold(v, f[:, ::-1])
    if m is None:
        raise ValueError("the model's surface could not be closed into a solid")
    if m.volume() < 0:
        m = _manifold(v2, f[:, ::-1]) or m
    return m.simplify(0.02)


def flat_bottom(m, want: Optional[float] = None) -> tuple:
    """(solid standing on z = 0, contact area in mm2 before, after, mm trimmed). Trims at most 3% of the height, only as
    far as needed for a contact of `want` mm2 (default: 6% of the footprint, 40-400)."""
    b = m.bounding_box()
    w, d, h = b[3] - b[0], b[4] - b[1], b[5] - b[2]
    want = want or min(400.0, max(40.0, 0.06 * w * d))
    first = m.slice(b[2] + 0.1).area()
    cut = 0.0
    now = first
    for t in np.linspace(0, min(0.03 * h, 4.0), 16)[1:]:
        if now >= want:
            break
        cut, now = float(t), m.slice(b[2] + float(t) + 0.1).area()
    if cut:
        m = m.trim_by_plane((0, 0, 1), b[2] + cut)
    return m.translate((0, 0, -m.bounding_box()[2])), first, now, cut


# ================================================================== colours
def _weighted(lab: np.ndarray) -> np.ndarray:
    return lab * np.array([L_WEIGHT, 1.0, 1.0], np.float32)


def choose_palette(s: Surface, n: int, shares: bool = False) -> list:
    """The n colours that tell the model's parts apart best, as filament suggestions, the most used first. Many small
    groups first (k-means in the weighted space), then the two groups whose joining loses least are joined until n are
    left; a group's size counts little, so the white of an eye is not given up for a second shade of the coat. Each
    colour is taken from the lighter half of its group: the darker half is mostly shadow. shares: [(colour, its share)] instead."""
    if s.points is None:
        s.sample()
    rng = np.random.default_rng(0)
    pick = rng.choice(len(s.rgb), min(30000, len(s.rgb)), replace=False)
    rgb, lab = s.rgb[pick], P._lab(s.rgb[pick])
    x = _weighted(lab)
    cen = [x[rng.integers(len(x))]]
    for _ in range(13):
        d = np.min([((x - c) ** 2).sum(1) for c in cen], 0)
        cen.append(x[np.argsort(d)[int(0.997 * len(d))]])
    cen = np.array(cen)
    for _ in range(25):
        who = np.argmin(((x[:, None] - cen[None]) ** 2).sum(-1), 1)
        cen = np.array([x[who == i].mean(0) if (who == i).any() else cen[i] for i in range(len(cen))])
    groups = [who == i for i in range(len(cen)) if (who == i).mean() >= 0.003]
    while len(groups) > n:
        c = np.array([x[g].mean(0) for g in groups])
        w = np.array([g.mean() for g in groups]) ** 0.4
        loss = (((c[:, None] - c[None]) ** 2).sum(-1)) * (w[:, None] * w[None] / (w[:, None] + w[None]))
        loss[np.arange(len(c)), np.arange(len(c))] = np.inf
        i, j = np.unravel_index(loss.argmin(), loss.shape)
        groups = [g for k, g in enumerate(groups) if k not in (i, j)] + [groups[i] | groups[j]]
    out = []
    for g in groups:
        c = np.median(rgb[g][lab[g, 0] >= np.percentile(lab[g, 0], 55)], 0).astype(int)
        out.append((float(g.mean()), "#%02X%02X%02X" % tuple(c)))
    out.sort(reverse=True)
    return [(h, w) for w, h in out] if shares else [h for _, h in out]


SHADE = 22.0                               # what a filament's shade costs: at 0.45 of its brightness 12, half of what tells black from a middle grey


def islands(v: np.ndarray, f: np.ndarray, lab: np.ndarray) -> list:
    """The patches of one colour on a painted model, the largest first: {"faces", "label", "area", "round": {label: share of its border}, "normal", "at"}."""
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    tri = v[f]
    cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) / 2
    area = np.linalg.norm(cr, axis=1)
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    owner = np.tile(np.arange(len(f)), 3)
    order = np.lexsort((e[:, 1], e[:, 0]))
    e, owner = e[order], owner[order]
    pair = np.flatnonzero((e[1:] == e[:-1]).all(1))
    a, b, ln = owner[pair], owner[pair + 1], np.linalg.norm(v[e[pair, 0]] - v[e[pair, 1]], axis=1)
    same = lab[a] == lab[b]
    k, comp = connected_components(sparse.coo_matrix((np.ones(same.sum()), (a[same], b[same])), shape=(len(f),) * 2), directed=False)
    size = np.bincount(comp, area, k)
    out = []
    for c in np.argsort(-size)[:200]:
        own = np.flatnonzero(comp == c)
        x, y = ~same & (comp[a] == c), ~same & (comp[b] == c)
        edge = np.bincount(np.r_[lab[b[x]], lab[a[y]]], np.r_[ln[x], ln[y]], int(lab.max()) + 1)
        nrm = cr[own].sum(0)
        out.append({"faces": own, "label": int(lab[own[0]]), "area": float(size[c]), "round": {int(i): float(w / max(edge.sum(), 1e-9)) for i, w in enumerate(edge) if w > 0},
                    "normal": nrm / max(float(np.linalg.norm(nrm)), 1e-9), "at": tri[own].mean((0, 1))})
    return out


def cover(v: np.ndarray, f: np.ndarray, lab: np.ndarray, stains: list) -> tuple:
    """(labels, how many patches): the patches an inspection called stains, given the colour round them. stains: [{"from", "to" (or None: what is round it), "seen": [directions]}]. Only a
    small patch, enclosed by that one colour, that faces a side the fault was seen from: the pupil of an eye looks the other way."""
    lab, n = lab.copy(), 0
    if not stains:
        return lab, 0
    rows = islands(v, f, lab)
    whole = sum(r["area"] for r in rows)
    for r in rows:
        for q in stains:
            to = q["to"] or max(r["round"], key=r["round"].get, default=0)
            if r["label"] == q["from"] and r["area"] < 0.05 * whole and r["round"].get(to, 0) > 0.8 and max(float(np.dot(r["normal"], d)) for d in q["seen"]) > 0.35:
                lab[r["faces"]] = to
                n += 1
                break
    return lab, n


def fine(m, longest: float = 0.7):
    """The solid cut into triangles small enough for a clean colour border."""
    area = m.surface_area()
    edge = max(longest, (area / (0.35 * MAX_TRIS)) ** 0.5)
    return m.refine_to_length(edge)


def mesh_of(m) -> tuple:
    g = m.to_mesh()
    return np.asarray(g.vert_properties)[:, :3].astype(float), np.asarray(g.tri_verts).astype(np.int64)


def _thin_dark(pts: np.ndarray, light: np.ndarray, area: float, reach: float) -> np.ndarray:
    """Which points are clearly darker than most of what lies within `reach` mm of them."""
    from scipy.spatial import cKDTree
    pick = np.random.default_rng(1).choice(len(pts), min(80000, len(pts)), replace=False)
    k = int(np.clip(len(pick) / max(area, 1e-9) * np.pi * reach ** 2, 8, 48))
    _, i = cKDTree(pts[pick]).query(pts, k=k, workers=-1)
    return np.median(light[pick][i], 1) - light > 10.0


def paint(v: np.ndarray, f: np.ndarray, s: Surface, colours: list, nozzle: float = 0.4, extra: Optional[list] = None, plan: Optional[list] = None) -> tuple:
    """(filament number 1..n of every triangle, report). A model that came with filament numbers (.3mf) keeps them when
    it is given its own palette back. extra: what each colour costs besides (a mixed one has to be clearly nearer than a filament)."""
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    if s.points is None:
        s.sample()
    tri = v[f]
    cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cr, axis=1) / 2
    nrm = cr / np.maximum(2 * area, 1e-12)[:, None]
    n = len(colours)
    if n == 1:
        return np.ones(len(f), int), {"share": [1.0], "joined": 0, "match": [0.0]}
    tree = cKDTree(s.points)
    mid = tri.mean(1)
    probes = [mid] + [(mid + tri[:, i]) / 2 for i in range(3)]
    pal = _weighted(P._lab(np.array([[P._rgb(c)] for c in colours], np.uint8))[:, 0])
    if s.label is not None:
        slab = np.zeros((len(s.label), n), np.float32)
        slab[np.arange(len(s.label)), np.minimum(s.label, n) - 1] = 1
        cost_s = 60.0 * (1 - slab)
    elif plan:                                           # 5.72.1: painted in exactly these colours, [(hex, colour number)]: nothing is matched again
        hue = P._lab(np.array([[P._rgb(h)] for h, _ in plan], np.uint8))[:, 0]
        near = np.linalg.norm(P._lab(s.rgb)[:, None] - hue[None], axis=2).argmin(1)
        cost_s = np.full((len(near), n), 60.0, np.float32)
        cost_s[np.arange(len(near)), np.array([k - 1 for _, k in plan])[near]] = 0
    else:
        # 5.70.2: shade is painted into a sculpture's colours. The grey of a shaded eye (109) was nearer to black than to white, and dark red flipped between
        # red and black: every filament counts in its darker shades too, at a price
        lab = _weighted(P._lab(s.rgb))
        cost_s = np.full((len(lab), n), 90.0, np.float32)
        line = _thin_dark(s.points, lab[:, 0] / L_WEIGHT, float(area.sum()), 4 * nozzle)
        price = np.where(np.linalg.norm(pal[:, 1:], axis=1) > 25, 1.5, 1.0) * SHADE           # dark yellow is brown: a coloured filament's shade costs more
        # 5.71.0: with mixed colours there is a grey beside the black and a white beside the tan, and highlights went to them in blotches: lighter shades count too
        # then, and where a place has a hue, the hue counts more than how light it is
        mixed = extra is not None and any(extra)
        tints = (1.2, 1.45) if mixed else ()
        less = np.where(np.linalg.norm(lab[:, 1:], axis=1) > 14, 0.5, 1.0)[:, None] if mixed else 1.0
        for k in (1.0, 0.85, 0.7, 0.55, 0.45, *tints):
            dark = np.array([[np.array(P._rgb(c), float) * k + max(0.0, k - 1) * 60] for c in colours]).round().clip(0, 255).astype(np.uint8)
            gap = lab[:, None] - _weighted(P._lab(dark)[:, 0])[None]
            gap[..., 0] *= less
            near = np.linalg.norm(gap, axis=2) + price * abs(1 - k)
            if k < 1:                                  # not for a thin dark line on lighter ground (a mouth): that is drawn, not shade
                near[line] = 90.0
            cost_s = np.minimum(cost_s, near)
        if extra is not None:
            cost_s = cost_s + np.asarray(extra, np.float32)[None]
    cost = np.zeros((len(f), n), np.float32)
    for q in probes:
        _, i = tree.query(q, k=4, workers=-1)
        same = (s.normals[i] * nrm[:, None]).sum(-1)     # a thin part's other side has other colours
        w = np.where(same > 0.2, 1.0, 0.02)
        cost += (cost_s[i] * w[..., None]).sum(1) / w.sum(1)[:, None]
    cost /= len(probes)
    raw = cost.argmin(1)
    # neighbours across edges, by shared length
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    owner = np.tile(np.arange(len(f)), 3)
    order = np.lexsort((e[:, 1], e[:, 0]))
    e, owner = e[order], owner[order]
    pair = np.flatnonzero((e[1:] == e[:-1]).all(1))
    a, b = owner[pair], owner[pair + 1]
    ln = np.linalg.norm(v[e[pair, 0]] - v[e[pair, 1]], axis=1)
    W = sparse.coo_matrix((np.r_[ln, ln], (np.r_[a, b], np.r_[b, a])), shape=(len(f), len(f))).tocsr()
    W = sparse.diags(1.0 / np.maximum(np.asarray(W.sum(1)).ravel(), 1e-9)) @ W
    lab_f = raw.copy()
    rng = np.random.default_rng(0)
    for it in range(24):
        one = np.zeros((len(f), n), np.float32)
        one[np.arange(len(f)), lab_f] = 1
        new = (cost + SMOOTH * (1 - W @ one)).argmin(1)
        ch = new != lab_f
        if not ch.any():
            break
        ch &= rng.random(len(f)) < 0.6
        lab_f[ch] = new[ch]
    joined = 0
    least = (2.5 * nozzle) ** 2                          # an island smaller than this cannot be laid down cleanly
    for _ in range(6):
        same = lab_f[a] == lab_f[b]
        k, comp = connected_components(sparse.coo_matrix((np.ones(same.sum()), (a[same], b[same])), shape=(len(f),) * 2), directed=False)
        size = np.bincount(comp, area, k)
        small = np.flatnonzero(size < least)
        if not len(small):
            break
        is_small = np.zeros(k, bool)
        is_small[small] = True
        vote = np.zeros((k, n))
        x = ~same
        for p, q in ((a, b), (b, a)):
            at = x & is_small[comp[p]]
            np.add.at(vote, (comp[p[at]], lab_f[q[at]]), ln[at])
        ok = is_small & (vote.sum(1) > 0)
        if not ok.any():
            break
        joined += int(ok.sum())
        at = ok[comp]
        lab_f[at] = vote.argmax(1)[comp[at]]
    share = np.bincount(lab_f, area, n) / area.sum()
    off = [float(np.average(cost[lab_f == i, i], weights=np.maximum(area[lab_f == i], 1e-9))) if (lab_f == i).any() else 0.0
           for i in range(n)]
    rep = {"share": [round(float(x), 4) for x in share], "joined": joined, "match": [round(x, 1) for x in off]}
    if plan and s.label is None:
        pal2 = P._lab(np.array([[P._rgb(c)] for c in colours], np.uint8))[:, 0]
        rep["match"] = [round(max((float(np.linalg.norm(hue[i] - pal2[k - 1])) for i, (_, k) in enumerate(plan) if k == j + 1), default=0.0), 1) if share[j] else 0.0 for j in range(n)]
        was = np.bincount(raw, area, n)                  # a planned colour that was there and is nearly gone: said, not passed over
        rep["lost"] = [h for h, k in plan if was[k - 1] > 4 and share[k - 1] * area.sum() < 0.4 * was[k - 1]]
    return lab_f + 1, rep
