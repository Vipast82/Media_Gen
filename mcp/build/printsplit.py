"""5.70.0: a finished print turned so that it needs the fewest supports, its thin places made thicker, and what is larger than
the printer cut into pieces that are joined with pins.

All three work on closed solids (manifold3d) and are measured afterwards like any other print.
"""
from __future__ import annotations

import logging
import math
from typing import Optional

import numpy as np

import printmodel as M
import printparts
import printshape as P

log = logging.getLogger("media-mcp.printsplit")
MAX_PIECES = 12
PINS = (8.0, 6.0, 5.0, 4.0)                # mm; the thickest that fits is taken
PIN_DEEP = 10.0                            # how far a pin goes into each piece
SKIN = 1.6                                 # what stays round a pin's hole


# ================================================================== how it lies on the plate
def turned(m, rot):
    return m.rotate(tuple(rot)) if any(rot) else m


def matrix(rot) -> np.ndarray:
    """What manifold3d's rotate does: about X, then Y, then Z."""
    a, b, c = np.radians(rot)
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return rz @ ry @ rx


def _down(d: np.ndarray) -> list:
    """The turn about X and Y that points d at the plate."""
    a = math.degrees(math.atan2(d[1], -d[2])) if abs(d[1]) + abs(d[2]) > 1e-9 else 0.0
    a = -a
    e = matrix([a, 0, 0]) @ d
    b = math.degrees(math.atan2(e[0], -e[2]))
    return [round(x, 3) + 0.0 for x in (a, b, 0.0)]


def best_turn(solids: list, bed: tuple = (262.0, 262.0, 262.0)) -> dict:
    """{"turn", "before", "after"}: the side to lie on. Tried are the six sides and the largest flat places of the outside;
    each is scored by the room its supports would fill (mm3), with a small price on height and on standing on little."""
    import manifold3d as mf
    whole = mf.Manifold.batch_boolean([s["solid"] for s in solids], mf.OpType.Add) if len(solids) > 1 else solids[0]["solid"]
    v, f = M.mesh_of(whole)
    t = v[f]
    cr = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    ar = np.linalg.norm(cr, axis=1) / 2
    n, mid = cr / np.maximum(2 * ar, 1e-12)[:, None], t.mean(1)
    hv, hf = M.mesh_of(whole.hull())
    ht = hv[hf]
    hc = np.cross(ht[:, 1] - ht[:, 0], ht[:, 2] - ht[:, 0])
    ha = np.linalg.norm(hc, axis=1) / 2
    hn = hc / np.maximum(2 * ha, 1e-12)[:, None]
    dirs: list = [np.array([0, 0, -1.0])]             # as it is comes first: another side has to be clearly better
    dirs += [np.array(x, float) for x in ((0, 0, 1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))]
    flat: list = []
    for i in np.argsort(-ha)[:400]:
        for q in flat:
            if hn[i] @ q[0] > 0.998:
                q[1] += ha[i]
                break
        else:
            flat.append([hn[i], ha[i]])
    dirs += [q[0] for q in sorted(flat, key=lambda q: -q[1])[:24] if max(q[0] @ x for x in dirs) < 0.998]
    size = np.ptp(v, axis=0)

    def score(d: np.ndarray) -> tuple:
        rot = _down(d)
        up = -d
        z = v @ up
        high = z - z.min()
        w = np.ptp(v @ matrix(rot).T, axis=0)
        zm = mid @ up - z.min()
        foot = float(ar[(n @ up < -0.99) & (zm < 0.15)].sum())
        hang = (n @ up < -math.sin(math.radians(48))) & (zm > 0.3)
        room = float((ar * -(n @ up) * zm)[hang].sum())
        fits = all(w[i] <= bed[i] + 1e-6 for i in range(3))
        cost = room + 0.02 * float(np.prod(size)) * float(high.max()) / float(size.max()) + (0 if foot >= 60 else (60 - foot) * 200) + (0 if fits else 1e12)
        return cost, room, foot, rot
    rows = [score(d) for d in dirs]
    now = rows[0]
    best = min((q for q in rows if q[2] >= min(60.0, now[2])), key=lambda q: q[0])
    if best[0] > 0.8 * now[0]:
        best = now
    pick = lambda q: {"support_cm3": round(q[1] / 1000, 1), "contact_mm2": round(q[2])}                # noqa: E731
    return {"turn": best[3] if best is not now else [0.0, 0.0, 0.0], "before": pick(now), "after": pick(best)}


# ================================================================== thin places of a sculpture
def thicken(m, want: float) -> tuple:
    """(solid, cm3 added): ears, tails and straps thinner than `want` grown to about that; everything else keeps its surface.
    Found on a grid: what a ball of that size cannot reach is thin, sharp edges of thick parts aside."""
    import manifold3d as mf
    from scipy import ndimage as nd
    from skimage import measure
    lo, hi = P._bounds(m)
    h = max(want / 4.0, float((hi - lo).max()) / 330.0)
    r = want / 2
    if h > want / 2.2:                                # too coarse to tell thin from thick
        return m, 0.0
    pad = 5
    n = np.ceil((hi - lo) / h).astype(int) + 2 * pad
    grid = np.zeros(n, bool)
    from PIL import Image, ImageDraw
    k = 3                                             # each layer is drawn three times finer, so that a thin sheet is not lost
    for i in range(pad, n[2] - pad):
        cs = m.slice(lo[2] + (i - pad + 0.5) * h)
        if cs.is_empty():
            continue
        im = Image.new("1", (int(n[0]) * k, int(n[1]) * k))
        d = ImageDraw.Draw(im)
        for q in sorted((np.asarray(x) for x in cs.to_polygons()), key=lambda x: -abs(_area(x))):
            d.polygon([tuple(p) for p in ((q - lo[:2]) / h + pad) * k], fill=1 if _area(q) > 0 else 0)
        a = np.asarray(im).T.reshape(n[0], k, n[1], k).mean((1, 3))
        grid[:, :, i] = a > 0.3
    deep = nd.distance_transform_edt(grid) * h
    core = deep >= r - 0.35 * h
    thick = nd.distance_transform_edt(~core) * h < r + 0.5 * h if core.any() else np.zeros_like(grid)
    thin = grid & ~thick
    # an edge or a corner of a thick part also ends beyond the ball's reach, but only just: thin parts reach further out
    lab, c = nd.label(thin, np.ones((3, 3, 3)))
    if not c:
        return m, 0.0
    far = nd.maximum(nd.distance_transform_edt(~thick) * h if thick.any() else grid * 99.0, lab, np.arange(1, c + 1))
    cnt = np.bincount(lab.ravel())[1:]
    keep = np.isin(lab, 1 + np.where((far > 0.8 * want) & (cnt * h ** 3 > 0.5 * want ** 3))[0])
    if not keep.any():
        return m, 0.0
    half = nd.maximum_filter(np.where(keep, deep, 0), size=3)          # about half the thickness there
    lack = np.clip(r - half, 0, r)
    near = nd.distance_transform_edt(~keep, return_indices=True)
    grow = near[0] * h <= lack[tuple(near[1])] + 0.25 * h
    sd = nd.gaussian_filter(np.where(grow | keep, 1.0, 0.0).astype(np.float32), 0.8) - 0.5
    v, f, _, _ = measure.marching_cubes(np.pad(sd, 1, constant_values=-0.5), 0.0)
    extra = M._manifold((v - 1 - pad + 0.5) * h + lo, f) or M._manifold((v - 1 - pad + 0.5) * h + lo, f[:, ::-1])
    if extra is None:
        return m, 0.0
    if extra.volume() < 0:
        extra = M._manifold((v - 1 - pad + 0.5) * h + lo, f[:, ::-1]) or extra
    out = m + extra.simplify(0.03)
    # nothing may grow through the plate it stands on
    out = out.trim_by_plane((0, 0, 1), float(lo[2]))
    bits = [b for b in out.decompose() if b.volume() > 0.05]
    out = mf.Manifold.batch_boolean(bits, mf.OpType.Add) if len(bits) > 1 else out
    return out, max(0.0, (out.volume() - m.volume()) / 1000)


def _area(q: np.ndarray) -> float:
    return 0.5 * float((q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]).sum())


# ================================================================== larger than the printer
# the cut's own frame: its axis becomes Z. A turn of the axes round, so nothing is mirrored
FRAME = {0: np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float), 1: np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float), 2: np.eye(3)}


def _to(m, axis: int, back: bool = False):
    r = FRAME[axis].T if back else FRAME[axis]
    return m.transform(np.c_[r, np.zeros(3)])


def _places(section, d: float) -> list:
    """Up to four places for pins of diameter d in a cut face, as far apart as they can be."""
    from shapely.geometry import MultiPoint, Point, Polygon
    from shapely.ops import unary_union
    rings = [np.asarray(x) for x in section.to_polygons()]
    solid = unary_union([Polygon(x) for x in rings if _area(x) > 0 and len(x) > 2])
    holes = [Polygon(x) for x in rings if _area(x) < 0 and len(x) > 2]
    g = solid.difference(unary_union(holes)) if holes else solid
    g = g.buffer(-(d / 2 + printparts.PRINT_GAP + SKIN))
    if g.is_empty:
        return []
    x0, y0, x1, y1 = g.bounds
    step = max(1.0, max(x1 - x0, y1 - y0) / 40)
    pts = [(x, y) for x in np.arange(x0, x1 + step / 2, step) for y in np.arange(y0, y1 + step / 2, step) if g.buffer(1e-6).contains(Point(x, y))]
    pts += [tuple(p.representative_point().coords[0]) for p in getattr(g, "geoms", [g])]
    p = np.array(pts)
    c = np.array(MultiPoint(pts).centroid.coords[0])
    out = [p[np.argmax(((p - c) ** 2).sum(1))]]
    while len(out) < 4:
        far = np.min([((p - q) ** 2).sum(1) for q in out], 0)
        i = int(np.argmax(far))
        if far[i] < (3 * d) ** 2:
            break
        out.append(p[i])
    return [(float(q[0]), float(q[1])) for q in out]


def _cut_at(whole, axis: int, lo: float, hi: float, limit: float, keep_off: list) -> list:
    """Where to cut along an axis: even pieces, each cut moved within its slack away from lettering and to where the
    face is large enough for pins."""
    n = math.ceil((hi - lo) / limit - 1e-9)
    if n <= 1:
        return []
    m = _to(whole, axis)
    slack = max(0.0, (limit * n - (hi - lo)) / (2 * n))          # both neighbours stay within the limit
    out = []
    for i in range(1, n):
        mid = lo + (hi - lo) * i / n
        best = None
        for s in np.linspace(-1, 1, 13) * min(slack, 0.2 * (hi - lo) / n):
            z = mid + s
            a = m.slice(float(z)).area()
            bad = sum(1 for b in keep_off if b[0][axis] - 0.5 < z < b[1][axis] + 0.5)
            cost = (bad, -min(a, 400.0), abs(s))
            if best is None or cost < best[0]:
                best = (cost, float(z))
        out.append(best[1])
    return out


def split(solids: list, limit: tuple) -> dict:
    """{"pieces": [{"name", "solids", "shift"}], "pins": [{"d", "h"}...], "glue": how many cut faces took no pin}. The solids of every piece
    stay in the place they have in the whole."""
    import manifold3d as mf
    whole = mf.Manifold.batch_boolean([s["solid"] for s in solids], mf.OpType.Add) if len(solids) > 1 else solids[0]["solid"]
    lo, hi = P._bounds(whole)
    letters = [P._bounds(s["solid"]) for s in solids if s.get("lettering") is not None]
    cuts = [_cut_at(whole, a, float(lo[a]), float(hi[a]), limit[a], letters) for a in range(3)]
    count = [len(c) + 1 for c in cuts]
    if math.prod(count) > MAX_PIECES:
        raise P.DesignError(f"it is {hi[0] - lo[0]:.0f} x {hi[1] - lo[1]:.0f} x {hi[2] - lo[2]:.0f} mm and would take {math.prod(count)} pieces; at most {MAX_PIECES} are made. Make it smaller")
    edge = [[lo[a] - 1, *cuts[a], hi[a] + 1] for a in range(3)]
    boxes = [((i, j, k), [edge[0][i], edge[1][j], edge[2][k]], [edge[0][i + 1], edge[1][j + 1], edge[2][k + 1]])
             for k in range(count[2]) for j in range(count[1]) for i in range(count[0])]
    cell = {ix: mf.Manifold.cube(tuple(np.subtract(b, a))).translate(tuple(a)) for ix, a, b in boxes}
    holes, pins, glue = [], [], 0
    for ix, a, b in boxes:                            # each cut face between two neighbours is pinned once
        for ax in range(3):
            nx = tuple(ix[i] + (i == ax) for i in range(3))
            if nx not in cell:
                continue
            z = float(b[ax])
            near = _to(whole ^ (cell[ix] + cell[nx]), ax)
            face = near.slice(z - 0.05) ^ near.slice(z + 0.05)
            if face.is_empty() or face.area() < 1:
                continue
            made = 0
            for d in PINS:
                spots = _places(face, d)
                good = []
                for x, y in spots:
                    for deep in (PIN_DEEP, 7.0, 5.0):   # the hole must stay inside on both sides, with its skin
                        big = mf.Manifold.cylinder(2 * deep + 2, d / 2 + 1.0, -1, 24).translate((x, y, z - deep - 1))
                        if (big ^ near).volume() > 0.985 * big.volume():
                            good.append((x, y, deep))
                            break
                if len(good) >= 2 or (good and d == PINS[-1]):
                    for x, y, deep in good:
                        hole = mf.Manifold.cylinder(2 * deep + 1, d / 2 + max(0.1, printparts.PRINT_GAP - 0.15), -1, 48).translate((x, y, z - deep - 0.5))
                        holes.append(_to(hole, ax, True))
                        pins.append({"d": d, "h": 2 * deep})
                    made = len(good)
                    break
            glue += not made
    cut = mf.Manifold.batch_boolean(holes, mf.OpType.Add) if holes else None
    words = (("left", "middle", "right"), ("front", "middle", "back"), ("bottom", "middle", "top"))
    pieces = []
    for ix, a, b in boxes:
        own = []
        for s in solids:
            q = s["solid"] ^ cell[ix]
            if cut is not None and not q.is_empty():
                q = q - cut
            if not q.is_empty() and q.volume() > 0.05:
                own.append({**s, "solid": q})
        if own:
            where = [w[0] if ix[i] == 0 else w[2] if ix[i] == count[i] - 1 else (w[1] if count[i] == 3 else f"{w[1]} {ix[i]}") for i, w in enumerate(words) if count[i] > 1]
            pieces.append({"name": " ".join(where), "solids": own, "cell": ix})
    return {"pieces": pieces, "pins": pins, "glue": glue, "cuts": [[round(float(x), 1) for x in c] for c in cuts]}


def pin_solids(pins: list) -> list:
    """The pins lying side by side, each with a flat underside: lying down they do not snap along their layers."""
    import manifold3d as mf
    out = []
    for i, q in enumerate(pins):
        d, h = q["d"], q["h"] - 0.6
        c = 0.6
        m = mf.Manifold.batch_boolean([mf.Manifold.cylinder(h - 2 * c, d / 2, -1, 48).translate((0, 0, c)), mf.Manifold.cylinder(c, d / 2 - c, d / 2, 48),
                                       mf.Manifold.cylinder(c, d / 2, d / 2 - c, 48).translate((0, 0, h - c))], mf.OpType.Add)
        m = m.rotate((0, 90, 0)).translate((-h / 2, 0, 0)).trim_by_plane((0, 0, 1), -0.4 * d)
        col, row = divmod(i, 12)
        out.append(m.translate((col * 26.0, row * 13.0, 0.4 * d)))
    return [{"id": "pins", "of": "pins", "color": 1, "solid": mf.Manifold.batch_boolean(out, mf.OpType.Add), "model": False}] if out else []


def apart(pieces: list, gap: float) -> list:
    """How far each piece is moved to show how they go together."""
    c = np.array([q["cell"] for q in pieces], float)
    return [tuple((x - c.mean(0)) * gap) for x in c]
