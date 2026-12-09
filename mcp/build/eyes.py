"""Repaint a generated character's eyes on its colour map, sharply, from the front drawing (5.38.9).

The painted eyes are the most common fault the reviews name: an eye blurred or smeared, the pupils not where the
drawing has them, the two eyes of different sizes, and on the King "glossy chrome eye whites" (the material is
matte: the chrome look is paint, a white streak of highlight smeared across the eye). The front drawing is the truth,
so the eyes are taken from it:

  * found in the drawing: in the head (the top of the figure's outline), an eye is a compact white sclera with a dark
    iris / pupil beside or inside it, and the eyes are a pair of about the same size, at about the same height,
    symmetric about the face's centre line. Eyes behind dark sunglasses lenses (the Bear) are left alone: the lens
    step already shows the painted eyes through a tint, and the drawing's colours there are the lens's;
  * registered to the model: the model's current paint is drawn from the front at the drawing's scale (texproject's
    silhouette fit), the pair is matched to it by correlation (shift and a common scale), then each eye by a small
    shift. A weak match, or an eye on surface not facing the front, is skipped: a projection that lands beside the
    model's own painted eye paints a second eye (5.37.0, "double eyes");
  * left alone when the model's eye already matches the drawing (EYE_KEEP_*), so a build whose eyes are right
    is not touched;
  * painted: every colour-map texel whose surface point is seen from the front and falls inside an eye's circle takes
    the drawing's colour there (bilinear, the drawing's own colours crisped with a clamped unsharp mask: no highlight
    is added), with a feathered edge; surface facing away, and thin geometry in front (glasses rims, a monocle), is
    not touched. The gutters round the changed texels are refilled.

Pure numpy / OpenCV / PIL, on texproject's GLB reader, renderer and writer. Only the base-colour image changes."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

import texproject as T

EYE_HEAD = 0.55        # eyes are looked for in this top share of the figure's height
EYE_WHITE_L = 160      # a sclera pixel is at least this light (luminance 0-255; the King's eye behind his monocle
#                        glass is about 180) ...
EYE_WHITE_SAT = 0.18   # ... and this grey ((max - min) / max of RGB): fur and skin highlights are tinted
EYE_SIZE = (0.01, 0.05)    # a sclera's half-width, as a share of the figure's height (a catchlight is smaller)
EYE_FILL = 0.40        # a sclera fills at least this share of its convex hull (fur streaks are ragged)
EYE_ENCLOSED = 0.5     # a sclera is ringed by darker paint (lids, outline, iris) on at least this share of its edge:
#                        a pale fur patch shades into the fur round it
EYE_RING_DE = 70       # ... "darker" meaning this much below the sclera's median luminance
EYE_PUPIL_DE = 100     # the darkest disc beside the sclera (iris / pupil) is this much darker than the sclera
EYE_IRIS = 0.7         # the iris's radius, as a share of the sclera's half-width (its darkest middle is smaller)
EYE_PAIR_DY = 0.45     # the two eyes' heights differ by at most this many eye radii
EYE_PAIR_R = 1.6       # ... their sizes by at most this ratio
EYE_PAIR_DX = (2.5, 14.0)  # ... and they lie this many eye radii apart
EYE_CENTRE = 0.22      # the pair's midpoint is within this share of their distance of the head's centre line
EYE_CROP = 1.6         # the drawing's eye crop (and correlation window) is a circle this many eye radii across
EYE_PAINT = 1.25       # the painted circle is this many eye radii (covers a smear round the model's old eye)
EYE_FEATHER = 0.15     # the painted circle's edge fades over this outer share of its radius
EYE_PAIR_SHIFT = 0.035 # the pair's registration moves it at most this share of the figure's height
EYE_PAIR_SCALE = (0.85, 1.2)   # ... and scales it within this range (one scale for both eyes: same size)
EYE_SHIFT = 0.2        # each eye then moves at most this share of its diameter on its own, each way (the King's
#                        model eyes sit closer together than drawn: about 8 px each at RES)
EYE_MIN_NCC = 0.45     # the eye crop must correlate at least this well with the model's front render
EYE_COS_EYE = 0.5      # an eye whose surface faces the front less than this (median cosine) is skipped
EYE_COS_MIN = 0.3      # texels facing the front less than this are never touched (fully painted from 0.5)
EYE_LENS_L = 80        # luminance under which the drawing's paint round the eyes counts as a dark lens (the eyes are
#                        then skipped: the lens step shows the painted eyes through its tint)
EYE_LEFTOVER = 0.18    # the model's own sclera (white centred on the eye) running out of the painted circle, as a
#                        share of its part inside: above this the old eye would show beside the new one, so skipped
EYE_VIS_TOL = 0.008    # a texel this much (share of the model's size) behind the front depth buffer is hidden (tight:
#                        the face just behind a monocle's rim must not take the drawing's rim colour)
EYE_KEEP_NCC = 0.85    # a model eye that already matches the drawing this well (correlation, unblurred) ...
EYE_KEEP_DE = 12.0     # ... and this close in colour (mean Lab difference over the eye) is left as it is: no harm
#                        to eyes that are right (the King d4's monocle eye: 0.89 / 10; the smeared ones <= 0.75 / >= 14)
EYE_SHARP_SIGMA = 2.0  # the drawing's eyes are crisped before painting: unsharp mask of this radius (pixels at RES) ...
EYE_SHARP = 1.0        # ... and strength, clamped to the 5-px neighbourhood's own colours (no halo, no new highlight:
#                        a drawing cut from a sheet is soft, and the colour map halves its detail again)
EYE_THIN = 0.02        # geometry this thin (share of the model's size: glasses rims, a monocle ring) is not painted
EYE_COVER = 0.3        # an eye whose seen surface is mostly thin geometry in front (a monocle's glass) is not counted
EYE_MIN_IOU = 0.6      # the front drawing must match the model's outline at least this well (texproject._fit_view)

_DEBUG: dict = {}      # benches set _DEBUG["on"] = True to keep the last run's renders and eye positions

_LUM = np.array([0.299, 0.587, 0.114], np.float32)


# ------------------------------------------------------------------ the drawing's eyes

def _head_centre(mask: np.ndarray, y: float, band: int) -> Optional[float]:
    """The figure's horizontal centre in a band of rows round y: the face's centre line."""
    y0, y1 = max(0, int(y) - band), min(mask.shape[0], int(y) + band + 1)
    cols = []
    for row in mask[y0:y1]:
        xs = np.nonzero(row)[0]
        if len(xs):
            cols.append((xs.min() + xs.max()) / 2.0)
    return float(np.median(cols)) if cols else None


def _pupil(L: np.ndarray, cx: float, cy: float, rw: float):
    """The darkest disc (radius 0.45 rw) within 1.6 rw of a sclera's centre: the iris / pupil. (x, y, r, mean L)."""
    import cv2
    h, w = L.shape
    r = max(2.0, 0.45 * rw)
    R = int(math.ceil(1.6 * rw + r)) + 1
    X0, Y0, X1, Y1 = max(0, int(cx) - R), max(0, int(cy) - R), min(w, int(cx) + R + 1), min(h, int(cy) + R + 1)
    q = int(math.ceil(r))
    gy, gx = np.mgrid[-q:q + 1, -q:q + 1]
    disc = (np.hypot(gx, gy) <= r).astype(np.float32)
    mean = cv2.filter2D(L[Y0:Y1, X0:X1].astype(np.float32), -1, disc / disc.sum(), borderType=cv2.BORDER_REPLICATE)
    yy, xx = np.mgrid[Y0:Y1, X0:X1]
    mean = np.where(np.hypot(xx - cx, yy - cy) <= 1.6 * rw, mean, 1e9)
    i = int(np.argmin(mean))
    return float(xx.flat[i]), float(yy.flat[i]), r, float(mean.flat[i])


def find_eyes(drawing) -> dict:
    """The eyes in a front drawing (a path or an RGB array), at texproject.RES: {"eyes": [{"x", "y", "r"}], "lens":
    bool (the eyes sit behind dark lenses), "skipped": reason or None}. A pair is returned only when one is found
    with confidence; both eyes then have the same radius."""
    import cv2
    if isinstance(drawing, (str, Path)):
        img = np.asarray(Image.open(drawing).convert("RGB").resize((T.RES, T.RES), Image.LANCZOS))
    else:
        img = np.asarray(drawing)
    imf = img.astype(np.float32)
    L = imf @ _LUM
    mx, mn = imf.max(2), imf.min(2)
    sat = (mx - mn) / np.maximum(mx, 1.0)
    mask = T._drawing_mask(img.astype(np.uint8))
    bb = T._bbox(mask)
    res = {"eyes": [], "lens": False, "skipped": None, "candidates": 0}
    if bb is None:
        res["skipped"] = "no figure in the drawing"
        return res
    x0, y0, x1, y1 = bb
    H = float(y1 - y0)
    head = np.zeros_like(mask)
    head[y0:int(y0 + EYE_HEAD * H)] = True
    head &= cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    white = (L > EYE_WHITE_L) & (sat < EYE_WHITE_SAT) & head
    n, lab, st, cen = cv2.connectedComponentsWithStats(white.astype(np.uint8), connectivity=8)
    cands = []
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        rw = 0.5 * max(w, h)
        if not EYE_SIZE[0] * H <= rw <= EYE_SIZE[1] * H or a < 12:
            continue
        reg = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
        hull = cv2.convexHull(cv2.findNonZero(reg))
        fill = min(1.0, a / max(float(cv2.contourArea(hull)), 1.0))
        if fill < EYE_FILL:
            continue
        X0, Y0, X1, Y1 = max(0, x - 6), max(0, y - 6), min(T.RES, x + w + 6), min(T.RES, y + h + 6)
        comp = lab[Y0:Y1, X0:X1] == i
        ring = cv2.dilate(comp.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & ~comp & \
            ~(white[Y0:Y1, X0:X1])
        if not ring.any():
            continue
        lw = float(np.median(L[Y0:Y1, X0:X1][comp]))
        enclosed = float((L[Y0:Y1, X0:X1][ring] < lw - EYE_RING_DE).mean())
        if enclosed < EYE_ENCLOSED:
            continue
        cx, cy = float(cen[i][0]), float(cen[i][1])
        px, py, pr, pl = _pupil(L, cx, cy, rw)
        if pl > lw - EYE_PUPIL_DE:
            continue
        # the eye: the sclera's box and the pupil's disc together
        ir = EYE_IRIS * rw
        ex0, ey0 = min(x, px - ir), min(y, py - ir)
        ex1, ey1 = max(x + w, px + ir), max(y + h, py + ir)
        r = 0.5 * max(ex1 - ex0, ey1 - ey0)
        cands.append({"x": 0.5 * (ex0 + ex1), "y": 0.5 * (ey0 + ey1), "r": r, "white": (cx, cy, rw),
                      "pupil": (px, py, pr), "score": fill * enclosed})
    res["candidates"] = len(cands)
    best = None
    for i in range(len(cands)):
        for j in range(i + 1, len(cands)):
            a, b = sorted((cands[i], cands[j]), key=lambda c: c["x"])
            rm = 0.5 * (a["r"] + b["r"])
            dx, dy = b["x"] - a["x"], abs(b["y"] - a["y"])
            if dy > EYE_PAIR_DY * rm or max(a["r"], b["r"]) / min(a["r"], b["r"]) > EYE_PAIR_R:
                continue
            if not EYE_PAIR_DX[0] * rm <= dx <= EYE_PAIR_DX[1] * rm:
                continue
            mid = 0.5 * (a["x"] + b["x"])
            c = _head_centre(mask, 0.5 * (a["y"] + b["y"]), max(2, int(rm)))
            if c is None or abs(mid - c) > EYE_CENTRE * dx:
                continue
            sym = 1.0 - abs(mid - c) / (EYE_CENTRE * dx)
            score = (a["score"] + b["score"]) * (0.5 + 0.5 * sym) * (1.0 - dy / (EYE_PAIR_DY * rm) * 0.5)
            if best is None or score > best[0]:
                best = (score, a, b)
    if best is None:
        res["lens"] = _dark_lenses(L, head, H)
        res["skipped"] = "eyes behind dark lenses" if res["lens"] else "no pair of eyes found in the front drawing"
        return res
    _s, a, b = best
    r = max(a["r"], b["r"])                         # one size for both: the eye drawn less covered
    for e in (a, b):
        ring = _ring(L, e["x"], e["y"], 1.3 * r, 2.2 * r)
        if ring is not None and float(np.median(ring)) < EYE_LENS_L and \
                float(np.percentile(ring, 90)) < 1.25 * EYE_LENS_L:
            res["lens"] = True
    if res["lens"]:
        res["skipped"] = "eyes behind dark lenses"
        return res
    res["eyes"] = [{"x": round(e["x"], 1), "y": round(e["y"], 1), "r": round(r, 1)} for e in (a, b)]
    return res


def _ring(L: np.ndarray, cx: float, cy: float, r0: float, r1: float) -> Optional[np.ndarray]:
    h, w = L.shape
    R = int(math.ceil(r1)) + 1
    X0, Y0, X1, Y1 = max(0, int(cx) - R), max(0, int(cy) - R), min(w, int(cx) + R + 1), min(h, int(cy) + R + 1)
    yy, xx = np.mgrid[Y0:Y1, X0:X1]
    d = np.hypot(xx - cx, yy - cy)
    v = L[Y0:Y1, X0:X1][(d >= r0) & (d <= r1)]
    return v if len(v) else None


def _dark_lenses(L: np.ndarray, head: np.ndarray, H: float) -> bool:
    """A pair of large, even, dark patches side by side in the head: sunglasses lenses."""
    import cv2
    dark = ((L < EYE_LENS_L) & head).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(dark, connectivity=8)
    big = [i for i in range(1, n) if (0.04 * H) ** 2 <= st[i, 4] <= (0.3 * H) ** 2]
    # one bridged pair of lenses is one wide patch: count it when it is well over twice as wide as tall
    if any(st[i, 2] >= 2.2 * st[i, 3] for i in big):
        return True
    big = [i for i in big if st[i, 2] < 0.5 * H and st[i, 4] <= (0.2 * H) ** 2]
    for i in big:
        for j in big:
            if j <= i:
                continue
            if abs(cen[i][1] - cen[j][1]) < 0.5 * max(st[i, 3], st[j, 3]) and \
                    max(st[i, 4], st[j, 4]) / max(min(st[i, 4], st[j, 4]), 1) < 1.6:
                return True
    return False


def _crisp(img: np.ndarray, sigma: float, amount: float = EYE_SHARP) -> np.ndarray:
    """img sharpened by an unsharp mask, each pixel clamped to the range of its neighbourhood (flat cartoon colours
    get hard edges back; nothing lighter or darker than the drawing's own colours appears)."""
    import cv2
    a = img.astype(np.float32)
    u = a + amount * (a - cv2.GaussianBlur(a, (0, 0), sigma))
    k = max(3, int(round(2.5 * sigma)) | 1)
    return np.clip(u, cv2.erode(a, np.ones((k, k), np.uint8)), cv2.dilate(a, np.ones((k, k), np.uint8)))


# ------------------------------------------------------------------ the model's front view

def _front_render(pos, faces, uv, tex: np.ndarray, s: float, t: np.ndarray):
    """The model's paint seen from the front at the drawing's scale (pixels = xy0 * s + t, texproject.RES): (RGB
    float image, face id image, depth image). Each pixel samples the colour map at its surface point's UV."""
    right, down, toward = T._basis("front")
    xy0 = np.stack([pos @ right, pos @ down], axis=1)
    depth = -(pos @ toward)
    xy = xy0 * s + t
    ids, zb = T._render(xy, depth, faces, T.RES)
    out = np.zeros((T.RES, T.RES, 3), np.float32)
    py, px = np.nonzero(ids >= 0)
    f = ids[py, px]
    tri = xy[faces[f]]
    p = np.stack([px, py], axis=1).astype(np.float64)
    v0, v1, v2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], p - tri[:, 0]
    d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d11 = (v1 * v1).sum(1)
    d20 = (v2 * v0).sum(1); d21 = (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    b1 = np.clip((d11 * d20 - d01 * d21) / den, 0, 1)
    b2 = np.clip((d00 * d21 - d01 * d20) / den, 0, 1)
    b0 = np.clip(1 - b1 - b2, 0, 1)
    bary = np.stack([b0, b1, b2], axis=1)
    bary /= np.maximum(bary.sum(1, keepdims=True), 1e-9)
    puv = (uv[faces[f]] * bary[:, :, None]).sum(1)
    size = tex.shape[0]
    out[py, px] = T._bilinear(tex, puv * size - 0.5)
    return out, ids, zb


def _ncc_search(img: np.ndarray, tpl: np.ndarray, cx: float, cy: float, reach: int):
    """Best normalised correlation of tpl (odd-sized, centred on its middle pixel) placed round (cx, cy) in img,
    within reach pixels each way: (score, dx, dy)."""
    import cv2
    th, tw = tpl.shape
    hy, hx = th // 2, tw // 2
    X0, Y0 = int(round(cx)) - hx - reach, int(round(cy)) - hy - reach
    X1, Y1 = int(round(cx)) + hx + reach + 1, int(round(cy)) + hy + reach + 1
    if X0 < 0 or Y0 < 0 or X1 > img.shape[1] or Y1 > img.shape[0] or float(tpl.std()) < 1e-3:
        return -1.0, 0, 0
    win = img[Y0:Y1, X0:X1].astype(np.float32)
    r = cv2.matchTemplate(win, tpl.astype(np.float32), cv2.TM_CCOEFF_NORMED)
    r = np.nan_to_num(r, nan=-1.0)
    j = int(np.argmax(r))
    dy, dx = divmod(j, r.shape[1])
    return float(r.flat[j]), dx - reach + (int(round(cx)) - cx), dy - reach + (int(round(cy)) - cy)


def _crop(img: np.ndarray, cx: float, cy: float, half: int, scale: float = 1.0) -> np.ndarray:
    """A (2 half + 1)^2 crop of img centred on (cx, cy), the content scaled by `scale` about the centre."""
    import cv2
    M = np.float32([[1 / scale, 0, cx - half / scale], [0, 1 / scale, cy - half / scale]])
    return cv2.warpAffine(img.astype(np.float32), M, (2 * half + 1, 2 * half + 1),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def _register(dL: np.ndarray, mL: np.ndarray, eyes: list, H: float):
    """Where the drawing's eyes lie on the model's front render. The pair is placed first (one shift and scale for
    the box round both eyes), then each eye is matched on its own round that place, within EYE_SHIFT, at one scale
    for both (the eyes stay the same size). -> (scale, [(x, y, ncc) per eye in render pixels], pair ncc)."""
    import cv2
    r = eyes[0]["r"]
    xs = [e["x"] for e in eyes]
    ys = [e["y"] for e in eyes]
    cx, cy = float(np.mean(xs)), float(np.mean(ys))
    half_x = int(math.ceil((max(xs) - min(xs)) / 2 + EYE_CROP * r))
    half_y = int(math.ceil((max(ys) - min(ys)) / 2 + EYE_CROP * r))
    dLb = cv2.GaussianBlur(dL, (0, 0), max(1.0, r / 10))
    mLb = cv2.GaussianBlur(mL, (0, 0), max(1.0, r / 10))
    reach = int(math.ceil(EYE_PAIR_SHIFT * H))
    best = (-2.0, 1.0, 0.0, 0.0)
    for k in np.linspace(EYE_PAIR_SCALE[0], EYE_PAIR_SCALE[1], 8):
        hx, hy = int(round(half_x * k)), int(round(half_y * k))
        M = np.float32([[1 / k, 0, cx - hx / k], [0, 1 / k, cy - hy / k]])
        tpl = cv2.warpAffine(dLb, M, (2 * hx + 1, 2 * hy + 1), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_REPLICATE)
        v, dx, dy = _ncc_search(mLb, tpl, cx, cy, reach)
        if v > best[0]:
            best = (v, float(k), dx, dy)
    pair_v, kp, pdx, pdy = best
    guess = [(cx + pdx + kp * (e["x"] - cx), cy + pdy + kp * (e["y"] - cy)) for e in eyes]
    top = (-9.0, 1.0, None)
    for k in np.linspace(EYE_PAIR_SCALE[0], EYE_PAIR_SCALE[1], 8):
        half = int(math.ceil(EYE_CROP * r * k))
        step = max(1, int(math.ceil(EYE_SHIFT * 2 * r * k)))
        got = []
        for e, (gx, gy) in zip(eyes, guess):
            v, dx, dy = _ncc_search(mLb, _crop(dLb, e["x"], e["y"], half, k), gx, gy, step)
            got.append((gx + dx, gy + dy, v))
        score = min(g[2] for g in got) + float(np.mean([g[2] for g in got]))
        if score > top[0]:
            top = (score, float(k), got)
    return top[1], top[2], pair_v


# ------------------------------------------------------------------ the step

def repaint_eyes(glb: Path, front_drawing: Path, out: Optional[Path] = None,
                 side_drawing: Optional[Path] = None) -> dict:
    """Repaint the eyes on the GLB's colour map from the front drawing (see the module note). Writes out (default: in
    place) only when an eye was repainted; only the base-colour image changes. side_drawing is accepted for the
    pipeline's call but not used: the front drawing is the one that shows both eyes whole.
    -> {"eyes": n repainted, "note": a line for the job's notes or None, "skipped": reason or None, "detail": [...]}"""
    import cv2
    glb = Path(glb)
    res = {"eyes": 0, "note": None, "skipped": None, "detail": []}
    if not front_drawing or not Path(front_drawing).is_file():
        res["skipped"] = "no front drawing"
        return res
    full = Image.open(front_drawing).convert("RGB")
    img = np.asarray(full.resize((T.RES, T.RES), Image.LANCZOS))
    full = np.asarray(full).astype(np.float32)
    found = find_eyes(img)
    if not found["eyes"]:
        res["skipped"] = found["skipped"]
        return res
    gltf, binary, pos, faces, uv, nrm, img_i = T._load(glb)
    base = T._image_array(gltf, binary, img_i)
    tex = np.asarray(base.convert("RGB")).astype(np.float32)
    if tex.shape[0] != tex.shape[1]:
        res["skipped"] = "the colour map is not square"
        return res
    size = tex.shape[0]
    right, down, toward = T._basis("front")
    xy0 = np.stack([pos @ right, pos @ down], axis=1)
    depth = -(pos @ toward)
    fit = T._fit_view(xy0, depth, faces, T._drawing_mask(img))
    if not fit or fit[2] < EYE_MIN_IOU:
        res["skipped"] = "the front drawing does not match the model's outline (IoU %.2f)" % (fit[2] if fit else 0)
        return res
    s, t, _iou = fit
    rend, _ids, zb = _front_render(pos, faces, uv, tex, s, t)
    mL = rend @ _LUM
    dL = img.astype(np.float32) @ _LUM
    bb = T._bbox(T._drawing_mask(img))
    H = float(bb[3] - bb[1])
    eyes = found["eyes"]
    k, placed, pair_ncc = _register(dL, mL, eyes, H)
    # every texel's surface point, its facing and where the front view sees it
    ys, xs, f, bary = T._texel_map(uv, faces, size)
    p3 = (pos[faces[f]] * bary[:, :, None]).sum(1)
    n3 = (nrm[faces[f]] * bary[:, :, None]).sum(1)
    n3 /= np.maximum(np.linalg.norm(n3, axis=1, keepdims=True), 1e-12)
    cos = n3 @ toward
    pq = np.stack([p3 @ right, p3 @ down], axis=1) * s + t
    px = np.clip(np.round(pq[:, 0]).astype(int), 0, T.RES - 1)
    py = np.clip(np.round(pq[:, 1]).astype(int), 0, T.RES - 1)
    extent = float(np.ptp(pos, axis=0).max()) or 1.0
    seen = (-(p3 @ toward) <= zb[py, px] + EYE_VIS_TOL * extent) & np.isfinite(zb[py, px])
    face_w = np.clip((cos - EYE_COS_MIN) / (EYE_COS_EYE - EYE_COS_MIN), 0.0, 1.0)
    # rims standing in front of the eyes (glasses, a monocle) take the drawing's colour of the face behind them in
    # the front view: they keep their own paint
    face_w[T._thin_faces(pos, faces, EYE_THIN * extent)[f]] = 0.0
    m_lab = T._lab(rend.reshape(-1, 3)).reshape(rend.shape)
    d_lab = T._lab(img.reshape(-1, 3).astype(np.float32)).reshape(rend.shape)
    sx, sy = full.shape[1] / float(T.RES), full.shape[0] / float(T.RES)
    crisp = _crisp(full, EYE_SHARP_SIGMA * 0.5 * (sx + sy))
    weight = np.zeros(len(f), np.float32)
    colour = np.zeros((len(f), 3), np.float32)
    dwhite = (dL > EYE_WHITE_L)
    mx_, mn_ = rend.max(2), rend.min(2)
    mwhite = (mL > EYE_WHITE_L) & ((mx_ - mn_) / np.maximum(mx_, 1.0) < EYE_WHITE_SAT)
    for e, (mx, my, ncc) in zip(eyes, placed):
        d = {"drawing": (e["x"], e["y"]), "model": (round(mx, 1), round(my, 1)), "ncc": round(ncc, 2),
             "scale": round(k, 3), "r": e["r"], "painted": False}
        res["detail"].append(d)
        rm = EYE_PAINT * e["r"] * k
        dist = np.hypot(pq[:, 0] - mx, pq[:, 1] - my)
        inside = dist < rm
        core = inside & seen & (dist < e["r"] * k) & (cos > 0.0)      # (the back of a thin lid is "seen" too)
        if ncc < EYE_MIN_NCC:
            d["why"] = "weak match with the model's paint"
            continue
        if core.sum() < 20 or float(np.median(cos[core])) < EYE_COS_EYE:
            d["why"] = "the eye's surface does not face the front"
            continue
        h = int(round(e["r"] * k))
        cy_, cx_ = np.mgrid[-h:h + 1, -h:h + 1]
        disc = np.hypot(cx_, cy_) <= h
        mc, dc = _crop(mL, mx, my, h), _crop(dL, e["x"], e["y"], h, k)
        same = float(np.corrcoef(mc[disc], dc[disc])[0, 1]) if mc[disc].std() > 1e-3 and dc[disc].std() > 1e-3 else 0.0
        de = float(np.linalg.norm(np.stack([_crop(m_lab[..., c], mx, my, h) - _crop(d_lab[..., c], e["x"], e["y"], h, k)
                                            for c in range(3)], -1), axis=2)[disc].mean())
        d["already"] = (round(same, 2), round(de, 1))
        if same >= EYE_KEEP_NCC and de <= EYE_KEEP_DE:
            d["why"] = "the model's eye already matches the drawing"
            continue
        # the model's old sclera running out of the circle (white the drawing doesn't have there) would show as a
        # second eye beside the new one: the white patches that reach into the eye, measured outside the circle
        yy, xx = np.mgrid[:T.RES, :T.RES]
        dd = np.hypot(xx - mx, yy - my)
        gx = np.clip(np.round(e["x"] + (xx - mx) / k).astype(int), 0, T.RES - 1)
        gy = np.clip(np.round(e["y"] + (yy - my) / k).astype(int), 0, T.RES - 1)
        kk = max(3, int(round(0.2 * e["r"] * k)) | 1)         # thin rims (glasses) touching the sclera break off
        body = cv2.morphologyEx((mwhite & (dd < 2.5 * rm)).astype(np.uint8), cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk)))
        _n, wl = cv2.connectedComponents(body, connectivity=8)
        old_eye = np.zeros_like(dd, bool)
        for j in np.unique(wl[(dd < 0.8 * rm) & (wl > 0)]):
            cj = wl == j
            if (cj & (dd < rm)).sum() >= 0.5 * cj.sum():   # centred on the eye: a sclera, not fur or a rim touching it
                old_eye |= cj
        left = old_eye & (dd >= rm) & ~dwhite[gy, gx]
        d["leftover"] = round(float(left.sum()) / max(int((old_eye & (dd < rm)).sum()), 1), 2)
        if d["leftover"] > EYE_LEFTOVER:
            d["why"] = "the model's own eye lies outside the drawing's (a second eye would show)"
            continue
        sel = inside & seen & (face_w > 0)
        q = np.stack([e["x"] + (pq[sel, 0] - mx) / k, e["y"] + (pq[sel, 1] - my) / k], axis=1)
        q = (q + 0.5) * np.array([sx, sy]) - 0.5            # RES pixel centres -> the drawing's own pixels
        w = np.clip((1.0 - dist[sel] / rm) / EYE_FEATHER, 0.0, 1.0) * face_w[sel]
        idx = np.nonzero(sel)[0]
        if float((w[dist[sel] < e["r"] * k] > 0.5).sum()) < EYE_COVER * float(core.sum()):
            d["why"] = "the eye is behind glass or a rim in the front view"
            continue
        better = w > weight[idx]
        weight[idx[better]] = w[better]
        colour[idx[better]] = T._bilinear(crisp, q[better])
        d["painted"] = True
        res["eyes"] += 1
    if _DEBUG.get("on"):
        _DEBUG.update(render=rend, eyes=eyes, placed=placed, k=k, pair_ncc=pair_ncc, fit=fit)
    if not res["eyes"]:
        res["skipped"] = "; ".join(sorted({d.get("why", "") for d in res["detail"]} - {""})) or "no eye placed"
        return res
    old = tex[ys, xs]
    new = tex.copy()
    new[ys, xs] = old * (1.0 - weight[:, None]) + colour * weight[:, None]
    # the gutters round the changed texels take their island's new colours (mip levels read across seams)
    changed = np.zeros((size, size), bool)
    changed[ys[weight > 0], xs[weight > 0]] = True
    ins = np.zeros((size, size), bool)
    ins[ys, xs] = True
    reach = max(4, round(8 * size / 1024.0))
    filled = T._fill_gutters(new.copy(), ins, reach=reach)
    near = cv2.dilate(changed.astype(np.uint8), np.ones((2 * reach + 1,) * 2, np.uint8)).astype(bool) & ~ins
    new[near] = filled[near]
    img_out = Image.fromarray(np.clip(new + 0.5, 0, 255).astype(np.uint8))
    if base.mode in ("RGBA", "LA"):
        img_out.putalpha(base.getchannel("A"))
    T._write_glb(Path(out) if out else glb, gltf, binary, {img_i: (T._png_bytes(img_out), "image/png")})
    res["note"] = "eyes: %d repainted sharp from the front drawing (match %s)" % (
        res["eyes"], ", ".join("%.2f" % d["ncc"] for d in res["detail"] if d["painted"]))
    if res["eyes"] < len(eyes):
        res["note"] += "; %d left as painted (%s)" % (len(eyes) - res["eyes"], "; ".join(
            d["why"] for d in res["detail"] if not d["painted"]))
    return res
