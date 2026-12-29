"""5.71.0: colours for a 3D model that has none.

The model is drawn from six sides on one sheet, straight on and to scale. The picture editor colours that sheet; the colours are then laid back onto the
model, each place from the side that sees it best. One sheet, not six pictures: a sleeve keeps its colour from front to back that way.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

CELL, GRID = 640, (3, 2)
# name, looks along, right on the picture, up on the picture
VIEWS = (("front", (0, 1, 0), (1, 0, 0), (0, 0, 1)), ("right side", (-1, 0, 0), (0, 1, 0), (0, 0, 1)), ("back", (0, -1, 0), (-1, 0, 0), (0, 0, 1)),
         ("left side", (1, 0, 0), (0, -1, 0), (0, 0, 1)), ("top", (0, 0, -1), (1, 0, 0), (0, 1, 0)), ("underside", (0, 0, 1), (1, 0, 0), (0, -1, 0)))
GROUND = (166, 194, 222)                       # pale blue: a white helmet has to stand out from it
PROMPT = ("The picture is a sheet with one unpainted 3D model seen from six sides: front, right side, back in the top row; left side, top, underside in the bottom row. "
          "Paint the model: {how}. Flat, matte, plain colours with clear borders, like a painted toy{only}. The same part has the same colour in all six views. "
          "Keep every outline, shape, detail, position and size exactly as it is, and the plain pale blue background. Add nothing, move nothing, no text. If there is raised lettering, leave its letters exactly as they are.")


def sheet(v: np.ndarray, f: np.ndarray) -> tuple:
    """(picture as an array, what lay() needs): the model in plain grey from six sides."""
    rng = np.random.default_rng(0)
    tri = v[f]
    cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cr, axis=1)
    nrm = cr / np.maximum(area, 1e-12)[:, None]
    mid, size = (v.min(0) + v.max(0)) / 2, float(np.ptp(v, axis=0).max())
    k = 0.9 * CELL / size
    n = int(min(6_000_000, max(600_000, 3.0 * area.sum() / 2 * k * k)))
    who = rng.choice(len(f), n, p=area / area.sum())
    a, b = rng.random(n), rng.random(n)
    flip = a + b > 1
    a[flip], b[flip] = 1 - a[flip], 1 - b[flip]
    pts = tri[who, 0] + a[:, None] * (tri[who, 1] - tri[who, 0]) + b[:, None] * (tri[who, 2] - tri[who, 0]) - mid
    from scipy import ndimage as nd
    im = np.empty((CELL * GRID[1], CELL * GRID[0], 3), np.uint8)
    im[:] = GROUND
    depth, masks = [], []
    for i, (_, d, r, u) in enumerate(VIEWS):
        x = np.clip((pts @ np.array(r) * k + CELL / 2).astype(int), 0, CELL - 1)
        y = np.clip((CELL / 2 - pts @ np.array(u) * k).astype(int), 0, CELL - 1)
        z = pts @ np.array(d)
        face = nrm[who] @ np.array(d) < 0.05
        order = np.argsort(-z[face])                   # the nearest is written last
        yy, xx = y[face][order], x[face][order]
        zb = np.full((CELL, CELL), np.inf)
        zb[yy, xx] = z[face][order]
        sh = np.zeros((CELL, CELL))
        light = np.array(d) * -0.75 + np.array(u) * 0.5 + np.array(r) * -0.3
        sh[yy, xx] = (nrm[who] @ (light / np.linalg.norm(light)))[face][order]
        have = np.isfinite(zb)
        full = nd.binary_closing(have, iterations=2) | have
        near = nd.distance_transform_edt(~have, return_distances=False, return_indices=True)
        zb, sh = zb[tuple(near)], sh[tuple(near)]
        for _ in range(2):                             # a pixel no sample hit in front shows what is behind it
            m = nd.median_filter(zb, 5)
            leak = zb - m > 0.008 * size
            zb, sh = np.where(leak, m, zb), np.where(leak, nd.median_filter(np.where(leak, np.nan_to_num(nd.minimum_filter(sh, 1)), sh), 5), sh)
        sh = nd.median_filter(sh, 3)
        zb[~full] = np.inf
        edge = nd.maximum_filter(np.where(full, zb, zb[full].max()), 3) - nd.minimum_filter(np.where(full, zb, zb[full].max()), 3) > 0.03 * size
        g = 105 + 95 * np.clip(sh, 0, 1)
        g[edge & full] *= 0.75                         # an outline where one part stands before another
        cell = im[(i // GRID[0]) * CELL:(i // GRID[0] + 1) * CELL, (i % GRID[0]) * CELL:(i % GRID[0] + 1) * CELL]
        cell[full] = g[full][:, None]
        depth.append(zb)
        masks.append(full)
    return im, {"mid": mid, "k": k, "depth": depth, "masks": masks, "size": size}


def kept(im: np.ndarray, info: dict) -> float:
    """How much of the model's outline the painted sheet kept: the share of overlap (1 = all of it)."""
    ground = np.median(np.concatenate([im[:12].reshape(-1, 3), im[-12:].reshape(-1, 3)]), 0)
    on = np.abs(im.astype(float) - ground).max(-1) > 22
    want = np.zeros(on.shape, bool)
    for i, m in enumerate(info["masks"]):
        want[(i // GRID[0]) * CELL:(i // GRID[0] + 1) * CELL, (i % GRID[0]) * CELL:(i % GRID[0] + 1) * CELL] = m
    return float((on & want).sum() / max((on | want).sum(), 1))


def flat(im: np.ndarray, info: dict, hues: list) -> np.ndarray:
    """5.71.1: the painted sheet as numbers into hues. The editor paints one part orange from the side and red from above, a white tail tip cream; only what
    was asked for is taken over: each pixel is the asked colour next to it, hue before brightness, and specks take the colour round them."""
    from scipy import ndimage as nd

    import printshape as P
    pal = P._lab(np.array([[P._rgb(h) for h in hues]], np.uint8))[0].astype(np.float32)
    lab = P._lab(im).astype(np.float32)
    has = np.linalg.norm(pal[:, 1:], axis=1)
    d = np.zeros((*im.shape[:2], len(hues)), np.float32)
    for i, p in enumerate(pal):
        c = np.linalg.norm(lab[..., 1:], axis=-1)
        w = np.where(np.minimum(c, has[i]) > 14, 0.45, 0.8)           # two coloured things: the hue says which; else light and dark do
        turn = 0.0
        if has[i] > 14:                                                 # cream is white, not a pale olive
            turn = np.where(c > 6, np.degrees(np.abs((np.arctan2(lab[..., 2], lab[..., 1]) - np.arctan2(p[2], p[1]) + np.pi) % (2 * np.pi) - np.pi)), 30) * 0.35
        d[..., i] = np.sqrt((w * (lab[..., 0] - p[0])) ** 2 + (0.6 * np.linalg.norm(lab[..., 1:] - p[1:], axis=-1)) ** 2) + turn
    out = np.zeros(im.shape[:2], int)
    for i, m in enumerate(info["masks"]):                               # smoothed inside each view: the ground has no say
        y, x = (i // GRID[0]) * CELL, (i % GRID[0]) * CELL
        cell = d[y:y + CELL, x:x + CELL]
        inside = np.maximum(nd.gaussian_filter(m.astype(np.float32), 1.6), 1e-4)
        out[y:y + CELL, x:x + CELL] = np.stack([nd.gaussian_filter(np.minimum(cell[..., k], 60) * m, 1.6) / inside for k in range(len(hues))], -1).argmin(-1)
    return out


def lay(v: np.ndarray, n: np.ndarray, num: np.ndarray, info: dict, count: int) -> tuple:
    """(share of every colour for each point v with normal n, which points some side saw): every side votes, the one that looks straight at it most. What
    the four sides see well is theirs: from above and below the editor guesses more."""
    from scipy import ndimage as nd
    p = v - info["mid"]
    votes = np.zeros((len(v), count))
    tol = max(0.012 * info["size"], 3 / info["k"])
    rows = np.arange(len(v))
    for i, (_, d, r, u) in enumerate(VIEWS):
        x = np.clip((p @ np.array(r) * info["k"] + CELL / 2).astype(int), 0, CELL - 1)
        y = np.clip((CELL / 2 - p @ np.array(u) * info["k"]).astype(int), 0, CELL - 1)
        cell = num[(i // GRID[0]) * CELL:(i // GRID[0] + 1) * CELL, (i % GRID[0]) * CELL:(i % GRID[0] + 1) * CELL]
        inside = nd.distance_transform_edt(info["masks"][i])
        w = np.clip(-(n @ np.array(d)), 0, 1) ** 3 * np.clip(inside[y, x] / 5, 0, 1) * (p @ np.array(d) <= info["depth"][i][y, x] + tol)
        np.add.at(votes, (rows, cell[y, x]), w * (1.0 if i < 4 else 0.35))
    return votes, votes.sum(1) > 0.01


def planes(v: np.ndarray, f: np.ndarray) -> tuple:
    """(number of the flat face each triangle is in, -1 = none; their area, normal and place): triangles next to each other that lie in one plane."""
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    tri = v[f]
    cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cr, axis=1) / 2
    nrm = cr / np.maximum(2 * area, 1e-12)[:, None]
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    own = np.tile(np.arange(len(f)), 3)
    o = np.lexsort((e[:, 1], e[:, 0]))
    e, own = e[o], own[o]
    k = np.flatnonzero((e[1:] == e[:-1]).all(1))
    a, b = own[k], own[k + 1]
    same = (nrm[a] * nrm[b]).sum(1) > 0.9995
    c, comp = connected_components(sparse.coo_matrix((np.ones(same.sum()), (a[same], b[same])), shape=(len(f),) * 2), directed=False)
    size = np.bincount(comp, area, c)
    n = np.stack([np.bincount(comp, area * nrm[:, i], c) for i in range(3)], 1) / np.maximum(size, 1e-9)[:, None]
    mid = np.stack([np.bincount(comp, area * tri.mean(1)[:, i], c) for i in range(3)], 1) / np.maximum(size, 1e-9)[:, None]
    good = (size > 1.5) & (np.linalg.norm(n, axis=1) > 0.998)
    new = np.full(c, -1)
    new[good] = np.arange(good.sum())
    return new[comp], size[good], n[good], mid[good], (a, b)


def by_shape(v: np.ndarray, f: np.ndarray, lab: np.ndarray, count: int) -> tuple:
    """(labels, letters): flat tops get one colour when most of them has it already, flat sides lose their specks, and raised letters one that stands out from what they are on.
    5.71.1: the editor wrote COKNE over the raised RUSTY; where the letters are is known from the shape."""
    face, size, nrm, mid, (a, b) = planes(v, f)
    lab = lab.copy()
    if not len(size):
        return lab, 0
    area = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2
    on = face >= 0
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    share = np.zeros((len(size), count))
    np.add.at(share, (face[on], lab[on]), area[on])
    pic = share / np.maximum(size, 1e-9)[:, None]
    letters = 0
    done = np.zeros(len(size), bool)
    off = (mid * nrm).sum(1)
    for g in np.argsort(-size):                         # a large face and the small ones that stand 0.3 to 4 mm before it
        if size[g] < 60 or done[g]:
            continue
        near = np.flatnonzero((nrm @ nrm[g] > 0.9995) & (off - off[g] > 0.3) & (off - off[g] < 4) & (size < 0.4 * size[g]) & ~done)
        if len(near) < 2:
            continue
        lo, hi = v[f[face == g]].reshape(-1, 3).min(0) - 1, v[f[face == g]].reshape(-1, 3).max(0) + 1
        near = near[((mid[near] > lo - 4) & (mid[near] < hi + 4)).all(1)]
        steps = np.round((off[near] - off[g]) / 0.05)
        if len(near) < 2:
            continue
        best = max(set(steps.tolist()), key=lambda s: (steps == s).sum())      # letters all stand out by the same
        near = near[np.abs(steps - best) <= 1]
        if len(near) < 2:
            continue
        ground = int(share[g].argmax())
        fr = v[f[np.isin(face, near)]].reshape(-1, 3)
        c = v[f].mean(1)
        by = (face == g) & ((c > fr.min(0) - 5) & (c < fr.max(0) + 5)).all(1)      # the wrong word lies beside the letters as well as on them
        ink = share[near].sum(0) + np.bincount(lab[by], area[by], count)
        ink[ground] = 0
        if ink.sum() < 0.12 * size[near].sum():
            continue                                     # painted like the ground: so it was meant
        ink = int(ink.argmax())
        height = float(best * 0.05)
        done[near] = done[g] = True
        lab[face == g] = ground
        # the letters: their fronts, and their sides down to the ground
        fronts = np.isin(face, near)
        c = v[f].mean(1)
        up = c @ nrm[g] - off[g]
        n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        n = n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
        side = (up > 0.02) & (up < height + 0.06) & (np.abs(n @ nrm[g]) < 0.3) & ((c > lo - 4) & (c < hi + 4)).all(1)
        band = fronts.copy()
        for _ in range(60):                              # only sides that hang together with a front
            more = side & ~band
            hit = np.zeros(len(f), bool)
            hit[a[band[b]]] = hit[b[band[a]]] = True
            if not (hit & more).any():
                break
            band |= hit & more
        lab[band] = ink
        letters += len(near)
    # a facet of a round leg is flat too, and may well be half boot: only faces with sharp edges all round count
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    rim, sharp = face[a] != face[b], (n[a] * n[b]).sum(1) < 0.8
    edges, hard = np.zeros(len(size)), np.zeros(len(size))
    for q in (face[a], face[b]):
        np.add.at(edges, q[rim & (q >= 0)], 1)
        np.add.at(hard, q[rim & sharp & (q >= 0)], 1)
    plate = ~done & (size > 12) & (hard > 0.7 * np.maximum(edges, 1))
    for g in np.flatnonzero(plate & (nrm[:, 2] > 0.99)):      # a top: one filament shows there, and the editor splashes on it
        k = int(pic[g].argmax())
        if pic[g, k] > 0.6:
            lab[face == g] = k
    # an upright face keeps its stripes and signs, specks go
    ok = (face[a] == face[b]) & (face[a] >= 0) & (lab[a] == lab[b])
    c, isle = connected_components(sparse.coo_matrix((np.ones(ok.sum()), (a[ok], b[ok])), shape=(len(f),) * 2), directed=False)
    big = np.bincount(isle, area, c)
    up = on & plate[face]
    speck = up & (big[isle] < np.minimum(0.02 * size[face], 6.0))
    lab[speck] = share.argmax(1)[face[speck]]
    return lab, letters


def painted(solid, im: np.ndarray, info: dict, dest, hues: list) -> dict:
    """The solid with its colours, as a .glb (metres, Y up). {"seen": the share of it that some side saw, "letters": how many raised letters were found}."""
    import trimesh
    from scipy.spatial import cKDTree

    import printmodel
    v, f = printmodel.mesh_of(printmodel.fine(solid))
    tri = v[f]
    cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cr, axis=1)
    n, c = cr / np.maximum(area, 1e-12)[:, None], tri.mean(1)
    votes, seen = lay(c, n, flat(im, info, hues), info, len(hues))
    lab = votes.argmax(1)
    if seen.any() and not seen.all():                  # an armpit: the colour of the nearest place that looks the same way
        k = 0.15 * info["size"]
        lab[~seen] = lab[seen][cKDTree(np.c_[c[seen], n[seen] * k]).query(np.c_[c[~seen], n[~seen] * k], workers=-1)[1]]
    lab, letters = by_shape(v, f, lab, len(hues))
    pal = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] + [255] for h in hues], np.uint8)
    pts = tri.reshape(-1, 3)                           # a colour a triangle: borders stay sharp
    out = trimesh.Trimesh(np.c_[pts[:, 0], pts[:, 2], -pts[:, 1]] / 1000.0, np.arange(len(pts)).reshape(-1, 3), process=False, vertex_colors=np.repeat(pal[lab], 3, 0))
    trimesh.Scene([out]).export(str(dest))
    return {"seen": float(area[seen].sum() / area.sum()), "letters": letters}


def prompt(how: str, only: Optional[list] = None) -> str:
    return PROMPT.format(how=how.strip().rstrip("."), only=f", in these colours: {', '.join(only)}" if only else "")
