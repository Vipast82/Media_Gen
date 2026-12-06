"""Round props built from their drawings, not generated: a pot, cauldron, barrel, vase, bucket or column (the round
body) with whatever frame or stand holds it.

Generative 3D models made the oil cauldron (round 4) a hollow oval pot on two loose flat sheets: the pot's oil
surface came out as a thin open shell and the stand's uprights as unconnected slabs. A round body is fully described
by its front outline, so:
  * the round body is found in the front drawing (a colour region on the centre line, mirror-symmetric, with
    everything between its left and right edges on each row, e.g. the oil inside the rim), and its outline is turned
    about the vertical axis (a lathe): a closed solid with a lid where its top is;
  * the rest of the drawing (the stand, uprights, pivots, a front plate) is extruded like a flat prop, as deep as
    half the body's diameter, centred on it;
  * the front half takes the front drawing's colours, the back half the back drawing's (straightened onto the front's
    outline), the lid the colours just under the body's top edge (the oil).
Output: one textured GLB (glTF Y-up, front +Z, height 1 unit), watertight parts, a few thousand triangles."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

import flatprop
from flatprop import TEX, _bbox, _grow, _load, _parts, _polygons, _straighten_back

log = logging.getLogger("media-mcp.lathe")
SEGMENTS = 48                 # around the body
STAND_DEPTH = 0.3             # the stand's depth, as a share of the body's diameter
PLATE_DEPTH = 0.06            # how far a front plate stands out in front of the body, as a share of its diameter


def _segments(img: np.ndarray, mask: np.ndarray, k: int = 8) -> np.ndarray:
    """A label map of the drawing's colour groups (k-means in Lab, smoothed so texture specks don't split regions);
    -1 off the drawing."""
    import cv2
    lab3 = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    cv2.setRNGSeed(7)
    _c, lab, _cent = cv2.kmeans(lab3[mask], k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    labels = np.full(mask.shape, -1, np.int32)
    labels[mask] = lab.ravel()
    lm = cv2.medianBlur((labels + 1).astype(np.uint8), 5).astype(np.int32) - 1
    lm[~mask] = -1
    return lm


def find_wall(img: np.ndarray, mask: np.ndarray) -> Optional[np.ndarray]:
    """The wall a device is drawn mounted in (round 5: the oil cauldron's stone pillars and wooden back panel were
    built as parts of it). Colour regions of the drawing:
      * pillars: plain-coloured (unsaturated) regions at the drawing's left or right edge, at least 45 % of its height;
      * then, repeatedly, regions touching what is already wall that are the pillars' stone colour, or touch the
        drawing's top edge and are unsaturated (a lintel, the wall above), or touch its bottom without reaching its
        sides and aren't strongly coloured (the planks of a back panel), or have a removed panel's colour.
    Returns the wall mask, or None when there are no pillars (a free-standing pot)."""
    import cv2
    if mask.sum() < 500:
        return None
    lm = _segments(img, mask)
    lab3 = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    sat = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)[..., 1].astype(np.float32) / 255
    x0, y0, x1, y1 = _bbox(mask)
    W, H = x1 - x0, y1 - y0
    comps = []
    for c in range(int(lm.max()) + 1):
        n, comp, st, _ = cv2.connectedComponentsWithStats((lm == c).astype(np.uint8), 8)
        for i in range(1, n):
            x, y, w, h, ar = (int(v) for v in st[i])
            if ar < 0.0005 * mask.sum():
                continue
            cm = comp == i
            comps.append({"m": cm, "box": (x, y, x + w, y + h), "sat": float(sat[cm].mean()), "col": lab3[cm].mean(0),
                          "area": ar})
    e = 0.03

    def at_side(d):
        return d["box"][0] <= x0 + e * W or d["box"][2] >= x1 - e * W
    def upright(d):
        """A pillar stands straight along the drawing's edge: on most of its rows it reaches that edge (a pot tipped
        against the side touches it only over a short stretch)."""
        x, y, x2, y2 = d["box"]
        if x2 - x > 0.4 * W:
            return False
        m = d["m"][y:y2]
        band = int(max(2, 0.04 * W))
        left = m[:, x0:x0 + band].any(1).mean() if x <= x0 + e * W else 0.0
        right = m[:, x1 - band:x1].any(1).mean() if x2 >= x1 - e * W else 0.0
        return max(left, right) >= 0.7
    pillars = [d for d in comps if at_side(d) and d["box"][3] - d["box"][1] >= 0.45 * H and d["sat"] < 0.3
               and upright(d)]
    if not pillars:
        return None
    wall = np.zeros_like(mask)
    for d in pillars:
        wall |= d["m"]
        d["wall"] = True
    stone = [d["col"] for d in pillars]
    panel: list = []
    grow = np.ones((7, 7), np.uint8)
    changed = True
    while changed:
        changed = False
        near = cv2.dilate(wall.astype(np.uint8), grow).astype(bool)
        for d in comps:
            if d.get("wall") or not (d["m"] & near).any():
                continue
            is_stone = d["sat"] < 0.35 and min(float(np.linalg.norm(d["col"] - c)) for c in stone) < 28
            is_top = d["box"][1] <= y0 + e * H and d["sat"] < 0.35
            is_panel = d["box"][3] >= y1 - e * H and not at_side(d) and d["sat"] < 0.6
            # small bits of a removed panel's colour (the planks seen between the stand's legs)
            like_panel = d["area"] < 0.015 * mask.sum() and any(float(np.linalg.norm(d["col"] - c)) < 20 for c in panel)
            if is_stone or is_top or is_panel or like_panel:
                d["wall"] = True
                wall |= d["m"]
                if is_panel and d["sat"] >= 0.2:
                    panel.append(d["col"])
                changed = True
    # what is left of the panel, cut off from the rest of the wall by the stand (the planks seen between the stand's
    # uprights and the pot): small pieces of a removed panel's colour
    for d in comps:
        if not d.get("wall") and panel and d["sat"] >= 0.2 and d["area"] < 0.03 * mask.sum() and \
                any(float(np.linalg.norm(d["col"] - c)) < 18 for c in panel):
            wall |= d["m"]
    return wall


def _without_wall(img: np.ndarray, mask: np.ndarray) -> tuple:
    """(object mask, wall share) with the wall left out and the specks it leaves cleaned away; the mask unchanged and
    0 when there is no wall or too little would be left."""
    import cv2
    wall = find_wall(img, mask)
    if wall is None:
        return mask, 0.0
    obj = mask & ~wall
    obj = cv2.morphologyEx(obj.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)
    n, comp, st, _ = cv2.connectedComponentsWithStats(obj.astype(np.uint8), 8)
    keep = np.zeros_like(obj)
    for i in range(1, n):
        if st[i, 4] >= 0.004 * mask.sum():
            keep |= comp == i
    if keep.sum() < 0.2 * mask.sum():
        return mask, 0.0
    return keep, float((mask & ~keep).sum() / mask.sum())


def find_body(img: np.ndarray, mask: np.ndarray) -> Optional[dict]:
    """The round body in a front drawing. The drawing's colours are grouped (k-means); every colour patch that
    reaches the drawing's outer sides or its bottom is the stand or frame (uprights, pivots, a front plate); what is
    left, in one piece, is the body, if it mirrors itself about its middle. With nothing left (a plain vase or
    barrel) the whole drawing is the body. -> {rows: [(y, left, right)], axis, mask, top, side_top, bottom} or None."""
    import cv2
    ys, xs = np.nonzero(mask)
    if len(xs) < 500:
        return None
    px = img[mask].astype(np.float32)
    k = 5
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    cv2.setRNGSeed(7)
    _c, lab, _cent = cv2.kmeans(px, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    labels = np.full(mask.shape, -1, np.int32)
    labels[mask] = lab.ravel()
    x0, y0, x1, y1 = _bbox(mask)
    W, H = x1 - x0, y1 - y0
    edge_l, edge_r, edge_b = x0 + 0.06 * W, x1 - 0.06 * W, y1 - 0.06 * H
    stand = np.zeros_like(mask)
    mid_l, mid_r = x0 + 0.2 * W, x1 - 0.2 * W
    cut = max(3, int(0.008 * max(W, H))) | 1
    for c in range(k):
        # thin outline slivers don't join a colour region to the stand (round 5: the pot's dark colour ran down the
        # stand's shadow lines to the bottom, so the whole pot counted as stand)
        cmask = cv2.morphologyEx((labels == c).astype(np.uint8), cv2.MORPH_OPEN, np.ones((cut, cut), np.uint8))
        n, comp, st, _ = cv2.connectedComponentsWithStats(cmask, 8)
        for i in range(1, n):
            x, y, w, h, _a = st[i]
            if y + h >= edge_b:
                stand |= (comp == i)
            elif x <= edge_l or x + w >= edge_r:
                # at the sides: a stand's upright or a pivot, unless most of it is in the middle (the body itself,
                # joined to a pivot by its outline: round 5's pot)
                cm = comp == i
                xs_c = np.nonzero(cm)[1]
                if ((xs_c > mid_l) & (xs_c < mid_r)).mean() < 0.5:
                    stand |= cm
    # a beam held between the stand's uprights (a front plate, a cross bar) is stand too: wide, and on most of its
    # rows the stand is right at both its ends (round 5 bench: the cauldron's blue front plate was turned into a ring
    # round the pot's foot). The pot meets the uprights only at its pivots
    for _pass in range(2):
        near = cv2.dilate(stand.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        for c in range(k):
            cmask = cv2.morphologyEx(((labels == c) & ~stand).astype(np.uint8), cv2.MORPH_OPEN,
                                     np.ones((cut, cut), np.uint8))
            n, comp, st, _ = cv2.connectedComponentsWithStats(cmask, 8)
            for i in range(1, n):
                x, y, w, h, _a = st[i]
                if w < 0.4 * W or h < 4:
                    continue
                cm = comp == i
                held = 0
                for yy in range(y, y + h):
                    xs_r = np.nonzero(cm[yy])[0]
                    if len(xs_r) and near[yy, max(0, xs_r.min() - 4)] and near[yy, min(cm.shape[1] - 1, xs_r.max() + 4)]:
                        held += 1
                if held >= 0.6 * h:
                    stand |= cm
    body = mask & ~stand
    body = cv2.morphologyEx(body.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)
    n, comp, st, _ = cv2.connectedComponentsWithStats(body.astype(np.uint8), 8)
    whole = False
    if n > 1:
        i = 1 + int(np.argmax(st[1:, 4]))
        bx, bw_ = st[i, 0], st[i, 2]
        by_mid = st[i, 1] + st[i, 3] / 2
        # with the patches in and on it (the oil over the rim, the rim's highlights): every other piece centred over
        # the largest one and higher than its middle (an emblem on a plate below it isn't the body)
        body = np.zeros_like(mask)
        for j in range(1, n):
            if j == i or (bx <= st[j, 0] + st[j, 2] / 2 <= bx + bw_ and st[j, 1] + st[j, 3] / 2 < by_mid):
                body |= comp == j
    if n <= 1 or body.sum() < 0.2 * mask.sum():
        body, whole = mask.copy(), True                 # no separate stand: the whole drawing turns
    from sheetviews import _fill
    body = _fill(body)
    bx0, by0, bx1, by1 = _bbox(body)
    axis0 = (bx0 + bx1) / 2.0
    shift = int(round(2 * axis0 - (body.shape[1] - 1)))
    mirror = np.roll(body[:, ::-1], shift, axis=1)
    iou = float((body & mirror).sum() / max(1, (body | mirror).sum()))
    if iou < 0.6:
        return None
    rows = []
    last = None
    for y in range(by0, by1):
        xs_r = np.nonzero(body[y])[0]
        if len(xs_r) >= 3:
            last = (int(xs_r.min()), int(xs_r.max()) + 1)
        if last:
            rows.append((y, last[0], last[1]))
    if len(rows) < 10:
        return None
    axis = float(np.median([(l_ + r_) / 2.0 for _, l_, r_ in rows]))
    # the opening: rows at the top whose middle isn't the body's own colour (the oil, seen over the rim) belong to
    # the lid, not the side. The body's own colour: the commonest colour group in its lower half
    lower = labels[(by0 + by1) // 2:by1][body[(by0 + by1) // 2:by1]]
    own_c = int(np.bincount(lower[lower >= 0]).argmax()) if (lower >= 0).any() else -1
    rr = max(2, int(0.15 * (bx1 - bx0) / 2))
    a0 = int(axis)
    own = [float((labels[y, max(0, a0 - rr):a0 + rr] == own_c).mean()) for y in range(by0, by1)]
    side_top, run = by0, max(3, (by1 - by0) // 20)
    for j in range(len(own) - run):
        if np.mean(own[j:j + run]) > 0.5:
            side_top = by0 + j
            break
    if side_top - by0 > 0.45 * (by1 - by0):          # mostly "open": not an opening, keep the whole outline
        side_top = by0
    return {"rows": rows, "axis": axis, "mask": body, "symmetry": round(iou, 2), "top": by0, "side_top": side_top,
            "bottom": by1 - 1, "whole": whole}


def _track_outline(img: np.ndarray, body_mask: np.ndarray, rows: list, axis: float,
                   start: Optional[int] = None) -> tuple:
    """The body's outline followed down the drawing by its inked edge: per row, the pairs of strong edges mirrored
    about the axis are candidates, and the one nearest the row above is taken (from the widest row near the top, down
    and up). A dark region beside the body (the stand's inner faces in shadow, round 5 bench) has the same colour as
    the pot, so the body's colour alone made its foot as wide as the stand; its edge doesn't. -> (rows, found flags)."""
    import cv2
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32), (5, 5), 0)
    gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
    ys = [r[0] for r in rows]
    span = np.zeros(len(rows))
    for j, (y, l_, r_) in enumerate(rows):
        span[j] = max(axis - l_, r_ - axis)
    zone = cv2.dilate(body_mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    thr = float(np.percentile(gx[zone], 80)) if zone.any() else 0.0
    n = len(rows)
    if start is None:
        start = int(np.argmax(span[:max(1, n // 3)]))
    radius = np.full(n, np.nan)
    radius[start] = span[start]
    found = np.zeros(n, bool)
    found[start] = True

    def candidates(j):
        y = ys[j]
        lim = int(span[j]) + 3
        xl = np.arange(max(0, int(axis) - lim), int(axis))
        xr = np.arange(int(axis) + 1, min(img.shape[1], int(axis) + lim + 1))
        L = axis - xl[gx[y, xl] > thr]
        R = xr[gx[y, xr] > thr] - axis
        if not len(L) or not len(R):
            return np.array([])
        out = []
        for rl in L:
            k_ = np.argmin(np.abs(R - rl))
            if abs(R[k_] - rl) <= max(3.0, 0.03 * rl):
                out.append((rl + R[k_]) / 2.0)
        return np.array(out)
    for order in (range(start + 1, n), range(start - 1, -1, -1)):
        prev = span[start]
        for j in order:
            c = candidates(j)
            ok = c[(c <= prev + max(2.0, 0.01 * prev)) & (c >= prev - max(3.0, 0.04 * prev))] if len(c) else c
            if len(ok):
                prev = float(ok[np.argmin(np.abs(ok - prev))])
                found[j] = True
            radius[j] = prev
    new_rows = [(y, int(round(axis - r)), int(round(axis + r))) for y, r in zip(ys, radius)]
    return new_rows, found


def _profile(rows: list, axis: float, step: int, occluded: Optional[list] = None) -> list:
    """[(y, radius)] down the body, every `step` rows: one continuous outline (round 5: the turned profile broke where
    the stand covers the pot, and the body came out as floating discs with gaps).
      * the radius per row is the outer half-width about the axis;
      * rows where something in front hides the body's edge (the stand, a pivot) or where the body isn't seen are
        filled in from the rows above and below;
      * narrow spikes (a highlight, a handle) are taken off and narrow dents (a strut crossing it) filled, then the
        outline is smoothed."""
    from scipy import ndimage
    ys = np.array([r[0] for r in rows])
    half = np.array([max(axis - r[1], r[2] - axis) * 0.5 + (r[2] - r[1]) * 0.25 for r in rows], dtype=np.float64)
    occ = np.array(occluded if occluded is not None else [False] * len(rows), bool)
    # with most of the edge hidden there is too little to fill from: keep what is seen, the smoothing below does it
    if occ.any() and (~occ).sum() >= max(3, 0.25 * len(occ)):
        half[occ] = np.interp(ys[occ], ys[~occ], half[~occ])
    n = len(half)
    if n >= 8:
        w_open = max(3, int(0.04 * n) | 1)
        w_close = max(5, int(0.14 * n) | 1)
        half = ndimage.grey_opening(half, size=w_open, mode="nearest")
        half = ndimage.grey_closing(half, size=w_close, mode="nearest")
        pad = np.pad(half, 3, mode="edge")
        half = np.convolve(pad, np.ones(7) / 7.0, mode="valid")
    keep = list(range(0, len(ys), step))
    if keep[-1] != len(ys) - 1:
        keep.append(len(ys) - 1)
    return [(int(ys[i]), float(max(1.0, half[i]))) for i in keep]


def _lathe(profile: list, cx: float, cy: float, scale: float, dome_px: float = 0.0) -> tuple:
    """A closed solid of revolution from [(image row, radius px)] (top to bottom): rings plus a lid and a bottom.
    dome_px: the lid rises this many pixels in a low dome (oil heaped over the rim), else it is flat.
    -> (vertices, faces) in model units."""
    n = SEGMENTS
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    verts, faces = [], []
    if dome_px > 1:
        y0, r0 = profile[0]
        # a lip just inside the rim, then the heap rising from it
        cap = [(y0 - dome_px * np.sin(t), 0.9 * r0 * np.cos(t)) for t in np.radians([70, 50, 28])]
        profile = cap + [(y0, 0.9 * r0)] + list(profile)
    for y, r in profile:
        Y = (cy - y) * scale
        R = r * scale
        for a in ang:
            verts.append((R * np.sin(a), Y, R * np.cos(a)))      # angle 0 faces the front (+Z)
    rings = len(profile)
    for i in range(rings - 1):
        for j in range(n):
            a, b = i * n + j, i * n + (j + 1) % n
            c, d = (i + 1) * n + j, (i + 1) * n + (j + 1) % n
            faces += [(a, c, b), (b, c, d)]
    top = len(verts)
    verts.append((0.0, (cy - (profile[0][0] - (dome_px * (1 - np.sin(np.radians(70))) if dome_px > 1 else 0))) * scale,
                  0.0))
    bot = len(verts)
    verts.append((0.0, (cy - profile[-1][0]) * scale, 0.0))
    last = (rings - 1) * n
    for j in range(n):
        faces.append((top, j, (j + 1) % n))
        faces.append((bot, last + (j + 1) % n, last + j))
    return np.array(verts), np.array(faces)


def _band_uv(img_px: np.ndarray, f: np.ndarray, start: float, band: float, sign: np.ndarray) -> np.ndarray:
    """Pixel positions for a face that runs back from the drawing's outline (a top, a side): `start` in from the edge,
    then `band` pixels further in across the face's depth (f 0-1), so it shows the drawing's own edge detail
    folded over instead of one pixel stretched into a stripe."""
    return img_px + sign * (start + f * band)


def build_lathe(front: Path, side: Optional[Path], back: Optional[Path], out_glb: Path,
                stand_depth: Optional[float] = None, walls: bool = True) -> dict:
    """Write the round body (lathe) plus its stand to out_glb. walls: leave out a wall the device is drawn mounted in
    (stone pillars, a back panel) - from every drawing. side is only used for the stand's depth when it is drawn
    upright (a tipped or pouring side drawing is ignored). Raises ValueError when the front drawing has no round,
    mirror-symmetric body (use build_flat or generate then)."""
    import cv2
    import trimesh
    from shapely.geometry import Polygon, box as sbox
    notes = []
    fa, fm = _load(front)
    if fm.sum() < fm.size * 0.002:
        raise ValueError("the front drawing has nothing on a plain background to build from")
    if walls:
        fm, wshare = _without_wall(fa, fm)
        if wshare:
            notes.append(f"the wall the device is drawn in (pillars, back panel: {wshare * 100:.0f}% of the front "
                         "drawing) was left out (if that was part of the prop, build it with method=\"generate\" instead)")
    fb = _bbox(fm)
    parts, strips = _parts(fm, fb)
    if parts:
        keep = np.zeros_like(fm)
        for pm, _b in parts:
            keep |= pm
        fm = keep
        fb = _bbox(fm)
    fh = fb[3] - fb[1]
    scale = 1.0 / fh
    body = find_body(fa, fm)
    if body is None:
        raise ValueError("no round body was found in the front drawing (a colour region on the centre line that "
                         "mirrors itself); build it with method=\"extrude\" or generate it")
    # pieces of the drawing that don't touch the device (a bit of wall left over above it) are left out
    nfm, cfm, sfm, _ = cv2.connectedComponentsWithStats(fm.astype(np.uint8), 8)
    on = set(np.unique(cfm[body["mask"]])) - {0}
    loose = [i for i in range(1, nfm) if i not in on and sfm[i, 4] >= fm.size * 0.0005]
    if on and loose:
        fm = np.isin(cfm, list(on))
        notes.append(f"{len(loose)} piece(s) of the drawing that don't touch the device left out")
        fb = _bbox(fm)
        fh = fb[3] - fb[1]
        scale = 1.0 / fh
    cx, cy = body["axis"], fb[3]
    grow = max(3, int(0.012 * fh))
    bmask = body["mask"]
    rest = fm & ~cv2.dilate(bmask.astype(np.uint8), np.ones((grow, grow), np.uint8)).astype(bool)
    # what hides the body's edge: the stand's solid parts (an outline ring left around the body doesn't)
    solid = cv2.morphologyEx(rest.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2 * grow + 1, 2 * grow + 1), np.uint8))
    hide = cv2.dilate(solid, np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)).astype(bool)
    rows = [r for r in body["rows"] if r[0] >= body["side_top"]]
    # rows whose edge is hidden behind the stand (or not seen at all) are filled in from their neighbours
    seen = {y for y in range(fm.shape[0]) if bmask[y].sum() >= 3}
    occ = []
    for y, l_, r_ in rows:
        hid = (hide[y, max(0, l_ - 2):l_ + 1].any() or hide[y, max(0, r_ - 2):min(fm.shape[1], r_ + 2)].any())
        occ.append(bool(hid or y not in seen))
    if body["side_top"] > body["top"]:
        # the rim: as wide as the widest row of the opening band, so the lid covers what was seen over the rim
        band = [r for r in body["rows"] if r[0] < body["side_top"]]
        wl = min(r[1] for r in band)
        wr = max(r[2] for r in band)
        r0 = (rows[0][2] - rows[0][1]) / 2.0                  # no wider than a lip on the side's top row
        c0 = (rows[0][2] + rows[0][1]) / 2.0
        wl, wr = max(wl, c0 - 1.06 * r0), min(wr, c0 + 1.06 * r0)
        rows = [(rows[0][0], int(min(rows[0][1], wl)), int(max(rows[0][2], wr)))] + rows
        occ = [False] + occ
        notes.append("the opening seen over the rim (the drawing's top rows) became the lid")
    # the outline followed by its inked edge; rows where it can't be followed are filled in from their neighbours
    lid_rows = rows[:1] if body["side_top"] > body["top"] else []
    side_rows = rows[len(lid_rows):]
    # start from the widest row above where the stand begins beside the body (the rim): lower down, the body's colour
    # can run out to the stand's uprights
    side_occ = occ[len(lid_rows):]
    first_hidden = next((j for j, o in enumerate(side_occ) if o), len(side_occ))
    span_ = [max(cx - l_, r_ - cx) for _, l_, r_ in side_rows]
    start = int(np.argmax(span_[:first_hidden])) if first_hidden >= 3 else None
    traced, found = _track_outline(fa, bmask, side_rows, cx, start)
    if found.mean() >= 0.3:
        # the body ends where its edge is lost for good (the foot hidden behind a front plate): the rows below it are
        # the plate, not the body
        last = int(np.nonzero(found)[0].max())
        run = max(3, int(0.06 * len(found)))
        if last < len(found) - run:
            traced, found = traced[:last + 1], found[:last + 1]
            side_occ = side_occ[:last + 1]
            notes.append("the body's foot is hidden behind the stand; it is closed where its edge is last seen")
        occ = [False] * len(lid_rows) + [bool(o and not f) for o, f in zip(side_occ, found)]
        rows = lid_rows + traced
        notes.append(f"the body's outline was followed along its drawn edge ({found.mean() * 100:.0f}% of its rows)")
        # the body is what lies inside that outline; the rest of the drawing is stand
        tb = np.zeros_like(bmask)
        for y, l_, r_ in rows:
            tb[y, max(0, l_):r_] = True
        if lid_rows:                                    # what shows over the rim (the oil) is the body's too
            tb[body["top"]:lid_rows[0][0] + 1, max(0, lid_rows[0][1]):lid_rows[0][2]] = True
        bmask = tb & fm
        rest = fm & ~cv2.dilate(bmask.astype(np.uint8), np.ones((grow, grow), np.uint8)).astype(bool)
    n_occ = int(sum(occ))
    prof = _profile(rows, cx, max(1, fh // 120), occ)
    if n_occ:
        notes.append(f"the body's outline was filled in where the stand hides it ({n_occ * 100 // max(1, len(occ))}% "
                     "of its height) and smoothed into one continuous profile")
    # the contents heaped over the rim (the oil and its bubbles) make the lid a low dome up to the drawing's top
    dome = 0.0
    if body["side_top"] > body["top"]:
        dome = float(min(prof[0][0] - body["top"], 0.3 * prof[0][1]))
        if dome > 0.02 * fh:
            notes.append("what shows heaped over the rim became a low dome on the lid")
        else:
            dome = 0.0
    bv, bf = _lathe(prof, cx, cy, scale, dome)
    rim_y = (cy - prof[0][0]) * scale
    body_mesh = trimesh.Trimesh(bv, bf, process=False)
    rmax = max(r for _, r in prof) * scale
    diam = 2 * rmax
    notes.append(f"the round body was turned from the front drawing's outline (mirror match {body['symmetry']:.2f}), "
                 f"{diam:.2f} of the height across, with a lid at its top")
    p_ys = np.array([y for y, _ in prof], float)
    p_rs = np.array([r for _, r in prof], float) * scale

    def radius_at(y):                                   # the body's radius at an image row (0 above / below it)
        y = np.asarray(y, float)
        return np.where((y >= p_ys[0]) & (y <= p_ys[-1]), np.interp(y, p_ys, p_rs), 0.0)
    # the stand's depth: from the side drawing when it is drawn upright, else a share of the body's diameter
    sd = (stand_depth * diam) if stand_depth else STAND_DEPTH * diam
    if side and Path(side).is_file() and not stand_depth:
        sa, sm = _load(side)
        if walls:
            sm, _w = _without_wall(sa, sm)
        sb = _bbox(sm) if sm.any() else None
        if sb and abs((sb[3] - sb[1]) / fh - 1) < 0.12:          # drawn upright: its narrowest rows are the stand
            w = sm.sum(axis=1)
            w = w[w > 0]
            if len(w):
                sd = max(0.08 * diam, min(diam, float(np.percentile(w, 25)) * scale))
                notes.append(f"the stand is {sd:.2f} deep, from the side drawing")
        else:
            notes.append(f"the side drawing isn't upright (tipped or another pose), so the stand's depth is "
                         f"{STAND_DEPTH:.1f} of the body's diameter")
    # the stand: what is left of the drawing. Beside the body: centred, sd deep. In front of the body (a front plate):
    # from the stand's front face to just in front of the body's surface. Below the body (a base): about as deep as
    # the body. Never one slab through the middle (round 5)
    meshes = [body_mesh]
    kinds = [np.zeros(len(body_mesh.faces), np.int8)]
    spans = [(0.0, 0.0)]
    n_stand = {"beside": 0, "front": 0, "base": 0}
    reach = rmax / scale * 0.97
    k, lab, st, _ = cv2.connectedComponentsWithStats(rest.astype(np.uint8), 8)
    body_bottom = p_ys[-1]
    dropped = 0
    for i in range(1, k):
        if st[i, 4] < fm.size * 0.0015:
            continue
        if st[i, 1] + st[i, 3] <= body["top"] + 0.02 * fh and st[i, 3] < 0.06 * fh:
            dropped += 1                    # a thin strip above the body: the top of a wall behind it, not the stand
            continue
        for p in _polygons(lab == i):
            pieces = [("beside", p.intersection(sbox(-1e5, -1e5, cx - reach, 1e5))),
                      ("beside", p.intersection(sbox(cx + reach, -1e5, 1e5, 1e5))),
                      ("inner", p.intersection(sbox(cx - reach, -1e5, cx + reach, 1e5)))]
            for kind, g in pieces:
                for q in getattr(g, "geoms", [g]):
                    if q.is_empty or q.geom_type != "Polygon" or q.area < fm.size * 0.0008:
                        continue
                    qy0, qy1 = q.bounds[1], q.bounds[3]
                    if kind == "inner" and qy0 >= body_bottom - 0.02 * fh:      # under the body: a base
                        r_b = float(radius_at(body_bottom - 1))
                        z0, z1 = -max(sd / 2, 0.85 * r_b), max(sd / 2, 0.85 * r_b)
                        kind = "base"
                    elif kind == "inner" and qy1 > p_ys[0]:                       # over the body: in front of it
                        ys_ = np.linspace(max(qy0, p_ys[0]), min(qy1, p_ys[-1]), 12)
                        dx = max(0.0, min(abs(q.bounds[0] - cx), abs(q.bounds[2] - cx))
                                 if (q.bounds[0] - cx) * (q.bounds[2] - cx) > 0 else 0.0) * scale
                        rr = radius_at(ys_)
                        zf = float(np.sqrt(np.clip(rr ** 2 - dx ** 2, 0, None)).max()) + PLATE_DEPTH * diam
                        z0, z1 = -sd / 2, max(zf, sd / 2 + 0.02)
                        kind = "front"
                    elif qy1 <= p_ys[0] + 0.15 * (p_ys[-1] - p_ys[0]) and qy0 < p_ys[0]:
                        z0, z1 = -0.02 * diam, 0.02 * diam              # over the rim: a handle, thin
                        kind = "beside"
                    else:
                        z0, z1 = -sd / 2, sd / 2
                        kind = "beside"
                    ext = [((x - cx) * scale, (cy - y) * scale) for x, y in np.asarray(q.exterior.coords)]
                    holes = [[((x - cx) * scale, (cy - y) * scale) for x, y in np.asarray(h.coords)]
                             for h in q.interiors]
                    try:
                        m = trimesh.creation.extrude_polygon(Polygon(ext, holes).buffer(0), height=z1 - z0)
                    except Exception:  # noqa: BLE001
                        continue
                    m.apply_translation([0, 0, z0])
                    meshes.append(m)
                    kinds.append(np.ones(len(m.faces), np.int8))
                    spans.append((z0, z1))
                    n_stand[kind] += 1
    total = sum(n_stand.values())
    if dropped:
        notes.append(f"{dropped} thin strip(s) above the body (the top of a wall behind it) left out")
    if total:
        bits = [f"{n_stand['beside']} beside the body, {sd:.2f} deep"] if n_stand["beside"] else []
        if n_stand["front"]:
            bits.append(f"{n_stand['front']} in front of it (a front plate, out to just past its surface)")
        if n_stand["base"]:
            bits.append(f"{n_stand['base']} under it (a base about as deep as the body)")
        notes.append(f"the stand and fittings ({total} part{'s' if total > 1 else ''}) were extruded from the rest of "
                     "the front drawing: " + "; ".join(bits))
    span_of = np.concatenate([np.full((len(mm.faces), 2), sp) for mm, sp in zip(meshes, spans)])
    mesh = trimesh.util.concatenate(meshes)
    kind = np.concatenate(kinds)
    watertight = all(mm.is_watertight for mm in meshes)
    mesh.unmerge_vertices()
    # texture: front | back
    front_tex = _grow(fa, fm)
    back_img, back_note = front_tex, "the back shows the front's colours (no usable back drawing)"
    if back and Path(back).is_file():
        ba, bm = _load(back)
        if walls:
            bm, _w = _without_wall(ba, bm)
        if bm.sum() > bm.size * 0.002:
            back_img, how = _straighten_back(_grow(ba, bm), bm, fb, box_only=True)
            back_note = f"the back half shows the back drawing ({how} onto the front's outline)"
    notes.append(back_note)
    atlas = np.concatenate([front_tex, back_img], axis=1)
    v = mesh.vertices
    fn = mesh.face_normals
    fov = np.repeat(np.arange(len(mesh.faces)), 3)
    kv = kind[fov]
    nx, ny, nz = fn[fov, 0], fn[fov, 1], fn[fov, 2]
    px = v[:, 0] / scale + cx
    py = cy - v[:, 1] / scale
    u = px / TEX / 2
    vv = 1.0 - py / TEX
    # body: the front half from the front drawing, the back half from the back drawing (already mirrored into place)
    face_z = mesh.triangles_center[:, 2][fov]
    bk = (kv == 0) & (face_z < 0)
    u[bk] = (1 + px[bk] / TEX) / 2
    # the lid: the colours just under the body's top edge (the oil), spread over the disc
    lid = (kv == 0) & ((ny > 0.9) | (mesh.triangles_center[:, 1][fov] > rim_y + 1e-4))
    if lid.any():
        depth_f = np.clip((rmax - v[:, 2]) / (2 * rmax), 0, 1)        # 0 at the front edge, 1 at the back
        t0, t1 = body["top"], max(body["side_top"], body["top"] + int(0.06 * (body["bottom"] - body["top"])))
        # the middle of the band seen over the rim (the oil), not its dark edges: a small patch spread over the disc
        vv[lid] = 1.0 - (t1 - (t1 - t0) * (0.35 + 0.3 * depth_f[lid])) / TEX
        u[lid] = (cx + (px[lid] - cx) * 0.25) / TEX / 2
    bot = (kv == 0) & (ny < -0.9)
    vv[bot] = 1.0 - (prof[-1][0] - 0.04 * fh) / TEX
    # the stand: back faces from the back drawing; tops, bottoms and sides show the drawing's edge detail folded over
    sk = kv == 1
    z0v, z1v = span_of[fov, 0], span_of[fov, 1]
    f = np.clip((z1v - v[:, 2]) / np.maximum(z1v - z0v, 1e-6), 0, 1)       # 0 at the front face, 1 at the back
    band_px = 0.04 * fh
    sb_ = sk & (nz < -0.5)
    u[sb_] = (1 + px[sb_] / TEX) / 2
    capm = sk & (np.abs(ny) > 0.5)
    vv[capm] = 1.0 - _band_uv(py, f, 0.01 * fh, band_px, np.where(ny > 0, 1.0, -1.0))[capm] / TEX
    sides = sk & (np.abs(nx) > 0.5)
    u[sides] = _band_uv(px, f, 0.01 * fh, band_px, np.where(nx > 0, -1.0, 1.0))[sides] / TEX / 2
    uv = np.clip(np.stack([u, vv], axis=1), 0.0005, 0.9995)
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(atlas), metallicFactor=0.0,
                                              roughnessFactor=0.8)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
    out_glb = Path(out_glb)
    mesh.export(out_glb)
    tris = len(mesh.faces)
    notes.insert(0, f"built from the drawing, not generated: a turned round body plus {total} extruded stand "
                    f"part(s), {tris:,} triangles")
    if strips:
        notes.append(f"{strips} thin strip(s) along the ground (a drawn shadow) left out")
    return {"notes": notes, "triangles": tris, "diameter": diam, "stand_parts": total, "watertight": watertight}


__all__ = ["build_lathe", "find_body", "find_wall", "flatprop"]
