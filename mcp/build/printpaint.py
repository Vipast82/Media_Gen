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
          "Keep every outline, shape, detail, position and size exactly as it is, and the plain pale blue background. Add nothing, move nothing, no text.")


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


def lay(v: np.ndarray, n: np.ndarray, im: np.ndarray, info: dict) -> tuple:
    """(a colour for every point v with normal n, the share that some side saw)."""
    from scipy import ndimage as nd
    from scipy.spatial import cKDTree
    p = v - info["mid"]
    best, out = np.zeros(len(v)), np.zeros((len(v), 3))
    tol = max(0.012 * info["size"], 3 / info["k"])
    for i, (_, d, r, u) in enumerate(VIEWS):
        x = np.clip((p @ np.array(r) * info["k"] + CELL / 2).astype(int), 0, CELL - 1)
        y = np.clip((CELL / 2 - p @ np.array(u) * info["k"]).astype(int), 0, CELL - 1)
        cell = im[(i // GRID[0]) * CELL:(i // GRID[0] + 1) * CELL, (i % GRID[0]) * CELL:(i % GRID[0] + 1) * CELL].astype(float)
        inside = nd.distance_transform_edt(info["masks"][i])
        w = np.clip(-(n @ np.array(d)), 0, 1) ** 2 * np.clip(inside[y, x] / 5, 0, 1) * (p @ np.array(d) <= info["depth"][i][y, x] + tol) * (1.0 if i < 4 else 0.85)
        smooth = nd.median_filter(cell, (3, 3, 1))
        better = w > best
        out[better], best[better] = smooth[y, x][better], w[better]
    seen = best > 0.02
    if seen.any() and not seen.all():                  # an armpit: the colour of the nearest place that looks the same way
        k = 0.15 * info["size"]
        _, j = cKDTree(np.c_[p[seen], n[seen] * k]).query(np.c_[p[~seen], n[~seen] * k], workers=-1)
        out[~seen] = out[seen][j]
    return out.round().astype(np.uint8), float(seen.mean())


def painted(solid, im: np.ndarray, info: dict, dest) -> float:
    """The solid with its colours, as a .glb (metres, Y up); the share of it that some side saw."""
    import trimesh

    import printmodel
    v, f = printmodel.mesh_of(printmodel.fine(solid))
    m = trimesh.Trimesh(v, f, process=False)
    rgb, seen = lay(v, np.asarray(m.vertex_normals), im, info)
    out = trimesh.Trimesh(np.c_[v[:, 0], v[:, 2], -v[:, 1]] / 1000.0, f, process=False, vertex_colors=np.c_[rgb, np.full(len(rgb), 255, np.uint8)])
    trimesh.Scene([out]).export(str(dest))
    return seen


def prompt(how: str, only: Optional[list] = None) -> str:
    return PROMPT.format(how=how.strip().rstrip("."), only=f", in these colours: {', '.join(only)}" if only else "")
