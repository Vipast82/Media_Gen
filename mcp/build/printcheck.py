"""5.69.0: is a print worth starting? Measured on the solids, before any slicer runs.

Each finding is {"check", "level": "fail" | "warn" | "info", "what"}, "what" being a plain sentence with the measurement.
The limits come from the maker guides and from the U1's own profile (docs/3d-printing.md lists where each one is from).
"""
from __future__ import annotations

import math

import numpy as np

import printshape as P

PRINTERS = {"snapmaker_u1": {"name": "Snapmaker U1", "bed": (270.0, 270.0, 270.0), "origin": (0.5, 1.0), "filaments": 4,
                             "nozzles": (0.2, 0.4, 0.6, 0.8)}}
OVERHANG = 45.0                            # degrees from upright that print without support
LEAST_CONTACT = 20.0                       # mm2 on the plate; under this a print comes loose
RAYS = 2500


def _f(check: str, level: str, what: str, **kw) -> dict:
    return {"check": check, "level": level, "what": what, **kw}


def thickness(m, nozzle: float, n: int = RAYS) -> dict:
    """How thick the solid is behind its skin: a ray inwards from points spread over the surface; only a hit on a face
    that looks the other way counts as a wall (near an edge the ray meets the next side, which is no thin wall)."""
    import printmodel as M
    v, f = M.mesh_of(m)
    tri = v[f]
    cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cr, axis=1) / 2
    if area.sum() <= 0:
        return {"thin_share": 0.0, "thinnest": 0.0, "at": None}
    rng = np.random.default_rng(3)
    pick = np.searchsorted(np.cumsum(area) / area.sum(), rng.random(n)).clip(0, len(f) - 1)
    r, s = np.sqrt(rng.random(n)), rng.random(n)
    o = (tri[pick] * np.c_[1 - r, r * (1 - s), r * s][:, :, None]).sum(1)
    d = -cr[pick] / np.maximum(2 * area[pick], 1e-12)[:, None]
    t = np.full(n, np.inf)
    reach = 4.0
    for i in range(n):
        a = o[i] + d[i] * 1e-3
        for h in m.ray_cast(tuple(a), tuple(o[i] + d[i] * reach)):
            if float(np.dot(np.asarray(h.normal, float), d[i])) > 0.7:
                t[i] = float(np.linalg.norm(np.asarray(h.position, float) - o[i]))
                break
    thin = t < 2 * nozzle - 0.05
    return {"thin_share": float(thin.mean()), "thinnest": float(np.percentile(t[thin], 20)) if thin.any() else reach,
            "at": [round(float(x), 1) for x in np.median(o[thin], 0)] if thin.any() else None, "z_only": bool(
                thin.any() and (np.abs(d[thin, 2]) > 0.9).mean() > 0.9)}


def loose(solids: list) -> list:
    """5.70.2: parts that do not stand on the plate and hold on to the rest by next to nothing. "One piece" is not enough: a gear can hang on one letter."""
    import manifold3d as mf
    body = [s for s in solids if "lettering" not in s and not s.get("model")]
    if len(body) < 2 or len(body) > 60 or any(s.get("model") for s in solids):
        return []
    out, e = [], 0.2
    for s in body:
        m = s["solid"]
        if P._bounds(m)[0][2] < 0.06 or m.volume() < 50:
            continue
        rest = [x["solid"] for x in body if x is not s]
        rest = mf.Manifold.batch_boolean(rest, mf.OpType.Add) if len(rest) > 1 else rest[0]
        held = sum((m.translate(d) ^ rest).volume() / e for d in ((e, 0, 0), (-e, 0, 0), (0, e, 0), (0, -e, 0), (0, 0, e), (0, 0, -e)))
        if held < 3 or held < 12 and m.volume() > 1000:
            out.append(_f("joint", "fail" if held < 3 else "warn", f"{s['id']} is joined to the rest by {'next to nothing' if held < 3 else f'only {held:.0f} mm2'}: it breaks "
                          "off. Let it overlap what carries it by 0.5 mm or more"))
    return out


def _plain(s: dict) -> bool:
    """Raised letters and reliefs: their small undersides print without support."""
    return bool(s.get("relief")) or (s.get("lettering") is not None and s["lettering"] <= 1.2)


def check(solids: list, printer: str = "snapmaker_u1", nozzle: float = 0.4, layer: float = 0.2) -> dict:
    """{"findings", "size_mm", "volume_cm3", "contact_mm2", "overhang_mm2", "supports": bool, "pieces"}. solids stand on
    z = 0 (printshape.ground)."""
    import manifold3d as mf
    import printmodel as M
    pr = PRINTERS[printer]
    out = []
    whole = mf.Manifold.batch_boolean([s["solid"] for s in solids], mf.OpType.Add) if len(solids) > 1 else solids[0]["solid"]
    lo, hi = P._bounds(whole)
    size = hi - lo
    if any(size[i] > pr["bed"][i] for i in range(3)):
        k = min(pr["bed"][i] / size[i] for i in range(3))
        out.append(_f("size", "fail", f"it is {size[0]:.0f} x {size[1]:.0f} x {size[2]:.0f} mm and the {pr['name']} prints "
                      f"{pr['bed'][0]:.0f} x {pr['bed'][1]:.0f} x {pr['bed'][2]:.0f} mm; at {100 * k:.0f}% it fits"))
    # pieces: what does not touch the rest and does not stand on the plate would be printed in the air
    # two solids that share a face can come out as separate bodies: closed up by a hair before counting
    bits = whole.decompose()
    boxes = [P._bounds(b) for b in bits]
    root = list(range(len(bits)))

    def find(i):
        while root[i] != i:
            i = root[i]
        return i
    if len(bits) <= 200:
        for i in range(len(bits)):
            for j in range(i):
                if find(i) != find(j) and (boxes[i][0] <= boxes[j][1] + 0.02).all() and (boxes[j][0] <= boxes[i][1] + 0.02).all() \
                        and bits[i].min_gap(bits[j], 0.05) < 0.02:
                    root[find(i)] = find(j)
    groups: dict = {}
    for i in range(len(bits)):
        groups.setdefault(find(i), []).append(i)
    floating = [g for g in groups.values() if min(boxes[i][0][2] for i in g) > max(layer, 0.05) + 0.05]
    if floating:
        vol = sum(bits[i].volume() for g in floating for i in g)
        where = np.mean([(boxes[g[0]][0] + boxes[g[0]][1]) / 2 for g in floating], 0)
        out.append(_f("floating", "fail", f"{len(floating)} piece{'s' if len(floating) != 1 else ''} ({vol / 1000:.2f} cm3) hang in the air, "
                      f"joined to nothing, near x {where[0]:.0f}, y {where[1]:.0f}, z {where[2]:.0f} mm", pieces=len(floating)))
    pieces = len(groups) - len(floating)
    if pieces > 1:
        out.append(_f("pieces", "info", f"it prints as {pieces} separate pieces on one plate"))
    out += loose(solids)
    # on the plate
    foot = whole.slice(min(0.1, layer / 2))
    contact = float(foot.area())
    if contact < LEAST_CONTACT:
        out.append(_f("contact", "fail" if contact < 5 else "warn", f"only {contact:.0f} mm2 touch the plate; it can come loose. A flat base "
                      "or a brim holds it"))
    if contact > 0:
        from shapely.geometry import MultiPoint, Point
        hull = MultiPoint(np.concatenate([np.asarray(p) for p in foot.to_polygons()])).convex_hull
        v, f = M.mesh_of(whole)
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        vol = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6
        com = ((a + b + c) / 4 * vol[:, None]).sum(0) / max(vol.sum(), 1e-9)
        spot = Point(com[0], com[1])
        inside = hull.exterior.distance(spot) if hull.geom_type == "Polygon" and hull.contains(spot) else -hull.distance(spot)
        if inside < 0:
            out.append(_f("balance", "warn", f"its weight lies {-inside:.0f} mm outside the area it stands on: it tips over once it is off the "
                          "plate. A wider base fixes that"))
        elif inside > 0 and com[2] / inside > 8:
            out.append(_f("balance", "warn", f"it is tall for its foot (weight {com[2]:.0f} mm up, {inside:.0f} mm from the edge): it falls over easily"))
        slim = size[2] / max(min(hull.bounds[2] - hull.bounds[0], hull.bounds[3] - hull.bounds[1]), 0.1)
        if slim > 10:
            out.append(_f("slender", "warn", f"it is {slim:.0f} times as high as its foot is wide; it may wobble while it prints. Use a brim"))
    else:
        v, f = M.mesh_of(whole)
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    # overhangs; the undersides of letters that stand out by a line or two from an upright face print without support
    # so does the skin of a photo relief, standing or lying
    flat = [s["solid"] for s in solids if not _plain(s)]
    if 0 < len(flat) < len(solids):
        v, f = M.mesh_of(mf.Manifold.batch_boolean(flat, mf.OpType.Add) if len(flat) > 1 else flat[0])
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cr = np.cross(b - a, c - a)
    ar = np.linalg.norm(cr, axis=1) / 2
    nz = cr[:, 2] / np.maximum(2 * ar, 1e-12)
    steep = (nz < -math.sin(math.radians(OVERHANG + 3))) & ((a[:, 2] + b[:, 2] + c[:, 2]) / 3 > layer + 0.1)
    over = float((ar * -nz)[steep].sum())
    air = starts_in_air(whole if len(flat) in (0, len(solids)) else mf.Manifold.batch_boolean(flat, mf.OpType.Add) if len(flat) > 1 else flat[0], layer) \
        if size[2] < 400 else []
    if not flat and any(s.get("relief") for s in solids):
        over, air = 0.0, []
    supports = over > 25.0 or bool(air)
    if over > 25.0:
        out.append(_f("overhang", "info", f"{over:.0f} mm2 hang over by more than {OVERHANG:.0f} degrees"))
    if air:
        out.append(_f("starts_in_air", "info", f"{len(air)} spot{'s' if len(air) != 1 else ''} (chins, fingertips, hanging edges) start in the air, the lowest at "
                      f"z {air[0][2]:.0f} mm", spots=air[:40]))
    # thin walls
    t = thickness(whole, nozzle)
    if t["thin_share"] > 0.004:
        lvl = "warn" if t["thin_share"] > 0.03 or t["thinnest"] < nozzle else "info"
        if not (t["z_only"] and t["thinnest"] >= 2 * layer):
            out.append(_f("thin", lvl, f"{100 * t['thin_share']:.1f}% of the surface has under {2 * nozzle:g} mm behind it (about "
                          f"{t['thinnest']:.2f} mm), around x {t['at'][0]:g}, y {t['at'][1]:g}, z {t['at'][2]:g}: that breaks easily or is left out"))
    vol = float(whole.volume())
    return {"findings": out, "size_mm": [round(float(x), 1) for x in size], "volume_cm3": round(vol / 1000, 2),
            "contact_mm2": round(contact, 1), "overhang_mm2": round(over, 1), "supports": bool(supports), "pieces": pieces, "air": air}


def starts_in_air(m, layer: float) -> list:
    """[[x, y, z, mm2]] of every place where a new outline begins with nothing under it, from the plate up. A piece can
    begin so with hardly any area, which the overhang sum alone does not see."""
    top = m.bounding_box()[5]
    step = max(layer, 0.2) if top < 80 else max(layer, top / 400)
    out, below = [], m.slice(min(0.1, layer / 2))
    z = min(0.1, layer / 2) + step
    while z < top:
        now = m.slice(z)
        if not now.is_empty():
            bits = now.decompose()
            if len(bits) > 1 or below.is_empty():
                grown = below.offset(0.3) if not below.is_empty() else below
                for b in bits:
                    if b.area() > 0.02 and (grown.is_empty() or (b ^ grown).is_empty()):
                        x0, y0, x1, y1 = b.bounds()
                        out.append([round((x0 + x1) / 2, 1), round((y0 + y1) / 2, 1), round(z, 2), round(b.area(), 2)])
                        if len(out) >= 200:
                            return out
        below, z = now, z + step
    return out


NEEDS = 35.0                               # degrees from level: flatter than this, a face needs something under it


def supported(solids: list, air: list, spots: np.ndarray, layer: float, seed: int = 5) -> dict:
    """Did the slicer put supports where they are needed? spots: n x 4 (x, y, z in mm round the plate's middle, 1 = skin)
    from the sliced file. {"share": 0-1 of the hanging area with support right under it, "missing": [[x, y, z, mm2]],
    "air_missing": [...]}. Raised letters are left out: they print without."""
    import manifold3d as mf
    import printmodel as M
    from scipy.spatial import cKDTree
    keep = [s["solid"] for s in solids if not _plain(s)] or [s["solid"] for s in solids]
    v, f = M.mesh_of(mf.Manifold.batch_boolean(keep, mf.OpType.Add) if len(keep) > 1 else keep[0])
    t = v[f]
    cr = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    ar = np.linalg.norm(cr, axis=1) / 2
    nz = cr[:, 2] / np.maximum(2 * ar, 1e-12)
    hang = (nz < -math.cos(math.radians(NEEDS))) & (t[:, :, 2].mean(1) > layer + 0.3)
    area = float(ar[hang].sum())
    scale = np.array([2.5, 2.5, 1.7])                      # a support this near counts: it ends short of walls and edges
    tree = cKDTree(spots[:, :3] / scale) if len(spots) else None
    near = lambda p: tree.query((p - [0, 0, 0.9]) / scale)[0] <= 1.0 if tree is not None else np.zeros(len(p), bool)      # noqa: E731
    out = {"hanging_mm2": round(area, 1), "share": 1.0, "missing": [], "air_missing": []}
    if area > 5:
        t, w = t[hang], ar[hang]
        n = int(min(20000, max(500, area * 4)))
        rng = np.random.default_rng(seed)
        pick = np.searchsorted(np.cumsum(w) / w.sum(), rng.random(n)).clip(0, len(w) - 1)
        r, s = np.sqrt(rng.random(n)), rng.random(n)
        p = (t[pick] * np.c_[1 - r, r * (1 - s), r * s][:, :, None]).sum(1)
        ok = near(p)
        out["share"] = round(float(ok.mean()), 3)
        bad = p[~ok]
        if len(bad):
            cell = np.floor(bad / [8, 8, 6]).astype(int)
            _, inv = np.unique(cell, axis=0, return_inverse=True)
            for i in range(inv.max() + 1):
                q = bad[inv.ravel() == i]
                a = len(q) * area / n
                if a > 12:
                    out["missing"].append([round(float(x), 1) for x in q.mean(0)] + [round(a, 1)])
            out["missing"].sort(key=lambda q: -q[3])
    # a spot that starts in the air may stand on the support's skin a little lower
    if air:
        a = np.array(air, float)
        out["air_missing"] = [list(q) for q, ok in zip(air, near(a[:, :3])) if not ok and q[3] > 0.3]
    return out


def support_mesh(spots: np.ndarray, cell: float = 1.0) -> list:
    """[(vertices, faces, skin?)]: the supports as blocks, to draw them with the print."""
    out = []
    for skin in (False, True):
        q = spots[spots[:, 3].astype(bool) == skin][:, :3]
        if not len(q):
            continue
        c = np.unique(np.floor(q / [cell, cell, cell]).astype(int), axis=0)
        lo = c.min(0) - 1
        c = c - lo
        g = np.zeros(c.max(0) + 2, bool)
        g[tuple(c.T)] = True
        V, F, n = [], [], 0
        for ax in range(3):
            for d in (1, -1):
                open_ = c[~g[tuple((c + np.eye(3, dtype=int)[ax] * d).T)]]
                if not len(open_):
                    continue
                b, e = [(1, 2), (2, 0), (0, 1)][ax]
                quad = np.zeros((4, 3))
                quad[:, ax] = 1 if d > 0 else 0
                quad[:, b], quad[:, e] = ([0, 1, 1, 0], [0, 0, 1, 1]) if d > 0 else ([0, 0, 1, 1], [0, 1, 1, 0])
                vs = (open_[:, None] + quad[None]).reshape(-1, 3)
                k = np.arange(len(open_))[:, None] * 4 + n
                F.append(np.concatenate([k + [0, 1, 2], k + [0, 2, 3]]))
                V.append(vs)
                n += len(vs)
        out.append(((np.concatenate(V) + lo) * cell, np.concatenate(F), skin))
    return out


def small_colours(parts: list, colours: list, nozzle: float) -> list:
    """A colour that is on the model only in specks: it costs tool changes on every layer it is on and barely shows."""
    out = []
    inside = set()                                     # filaments that are in a mix that is used
    for i, c in enumerate(colours):
        if c.get("mix") and any((q["color"] == i + 1) if q.get("labels") is None else (q["labels"] == i + 1).any() for q in parts):
            inside |= set(c["mix"])
    for i, c in enumerate(colours):
        area = 0.0
        for q in parts:
            f = q["faces"] if q.get("labels") is None else q["faces"][q["labels"] == i + 1]
            if q.get("labels") is None and q["color"] != i + 1:
                continue
            if len(f):
                t = q["vertices"][f]
                area += float(np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum() / 2)
        if area <= 0:
            if not c.get("mix") and i + 1 not in inside:
                out.append(_f("colour", "info", f"filament {i + 1} ({c['name']}) is not used"))
        elif area < (8 * nozzle) ** 2 and i + 1 not in inside:
            out.append(_f("colour", "warn", f"filament {i + 1} ({c['name']}) covers only {area:.0f} mm2; it adds tool changes for very little"))
    return out
