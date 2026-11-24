"""CPU steps for generate_texture (v5.25): make a picture tile seamlessly, then derive PBR maps from it.

Seamless: the classic "offset and cut" method (Efros & Freeman's minimum-error boundary cut, applied across the wrap).
  1. Shift the picture by half its width: its left/right edges now meet in the middle as a vertical seam, and the old
     middle sits on the wrap, where it is continuous. Inside a band around the middle, a minimum-cost vertical path
     (dynamic programming over the colour difference) decides pixel by pixel which of the two copies to keep, so the
     cut runs where the copies already agree. The result tiles left to right.
  2. The same, top to bottom, on that result. The horizontal path starts and ends on the same row, so the cut itself
     wraps cleanly. The result tiles both ways; only two thin cut lines are new, and they are feathered.
  The cut lines are returned as a mask, so a diffusion model can repaint just them (generate_texture's repair pass).

PBR maps (all wrap-aware, so they tile too): a de-lit colour map (slow light gradients removed), height (band-pass
luminance), normal (OpenGL / Y+ convention, what Roblox SurfaceAppearance and MaterialVariant use), roughness
(material base plus detail), metalness, ambient occlusion."""
from __future__ import annotations

from typing import Optional

import numpy as np
from PIL import Image
from scipy import ndimage

# base roughness and metalness per material family (PBR rule-of-thumb values)
MATERIALS = {
    "stone": (0.86, 0.0), "brick": (0.88, 0.0), "wood": (0.72, 0.0), "metal": (0.38, 1.0), "fabric": (0.92, 0.0),
    "ground": (0.93, 0.0), "grass": (0.88, 0.0), "organic": (0.70, 0.0), "plastic": (0.45, 0.0), "tiles": (0.55, 0.0),
    "ice": (0.12, 0.0), "other": (0.75, 0.0),
}
AUTO_WORDS = [  # first match wins: what the surface is made of before what grows on it
    ("metal", ("metal", "steel", "iron", "rust", "copper", "brass", "gold", "silver", "chrome", "aluminium", "aluminum")),
    ("brick", ("brick",)), ("tiles", ("tile", "ceramic", "mosaic")),
    ("wood", ("wood", "plank", "bark", "timber", "oak", "pine", "parquet")),
    ("stone", ("stone", "rock", "cobble", "concrete", "granite", "marble", "slate", "cliff", "asphalt", "pavement")),
    ("fabric", ("fabric", "cloth", "carpet", "wool", "denim", "leather", "canvas", "knit")),
    ("ice", ("ice", "glass", "crystal")),
    ("plastic", ("plastic", "rubber", "vinyl")),
    ("ground", ("dirt", "mud", "soil", "sand", "gravel", "ground", "snow", "path")),
    ("grass", ("grass", "moss", "leaves", "lawn", "foliage")),
    ("organic", ("skin", "scale", "fur", "flesh", "lava", "slime", "coral")),
]


def guess_material(prompt: str) -> str:
    t = (prompt or "").lower()
    for mat, words in AUTO_WORDS:
        if any(w in t for w in words):
            return mat
    return "other"


# ------------------------------------------------------------------ seamless
def _min_vertical_path(cost: np.ndarray, start: Optional[int] = None, end: Optional[int] = None) -> np.ndarray:
    """Column index per row of the cheapest top-to-bottom path through cost (H x W), moving at most one column per
    row. start/end pin the first/last row's column."""
    h, w = cost.shape
    acc = cost.astype(np.float64).copy()
    big = 1e18
    if start is not None:
        row = np.full(w, big)
        row[start] = acc[0, start]
        acc[0] = row
    back = np.zeros((h, w), dtype=np.int8)
    for y in range(1, h):
        prev = acc[y - 1]
        left = np.concatenate(([big], prev[:-1]))
        right = np.concatenate((prev[1:], [big]))
        stack = np.vstack((left, prev, right))
        k = np.argmin(stack, axis=0)
        acc[y] += stack[k, np.arange(w)]
        back[y] = k.astype(np.int8) - 1
    path = np.zeros(h, dtype=np.int64)
    path[-1] = end if end is not None else int(np.argmin(acc[-1]))
    for y in range(h - 1, 0, -1):
        path[y - 1] = path[y] + back[y, path[y]]
    return path


def _join_band(a_out: np.ndarray, a_in: np.ndarray, band: int, closed: bool) -> tuple[np.ndarray, np.ndarray]:
    """Vertical seam in the middle of a_out (its two halves don't match there); a_in is continuous there. Replace a
    band around the middle with a_in, bounded by two minimum-error cuts (left and right), so a_in shows only between
    them. Returns (image, mask of the two cut lines)."""
    h, w, _ = a_out.shape
    c = w // 2
    d = np.sqrt(((a_out - a_in) ** 2).sum(axis=2))
    # left cut runs in [c-band, c-2]; right cut in [c+2, c+band]: a_in fills the gap, covering the seam at c
    l0, l1 = max(1, c - band), c - 2
    r0, r1 = c + 2, min(w - 1, c + band)
    pl = _min_vertical_path(d[:, l0:l1], (l1 - l0) // 2 if closed else None, (l1 - l0) // 2 if closed else None) + l0
    pr = _min_vertical_path(d[:, r0:r1], (r1 - r0) // 2 if closed else None, (r1 - r0) // 2 if closed else None) + r0
    cols = np.arange(w)[None, :]
    use_in = (cols >= pl[:, None]) & (cols < pr[:, None])
    m = use_in.astype(np.float64)
    seam = np.zeros((h, w))
    seam[np.arange(h), np.clip(pl, 0, w - 1)] = 1
    seam[np.arange(h), np.clip(pr, 0, w - 1)] = 1
    return m, seam


def make_seamless(img: np.ndarray, band_frac: float = 0.18, feather: float = 2.5) -> tuple[np.ndarray, np.ndarray]:
    """float RGB H x W x 3 in 0..1 -> (tileable image, map 0..1 of the cut lines, for an optional repaint)."""
    h, w, _ = img.shape
    # pass 1: left/right
    a_out = np.roll(img, w // 2, axis=1)
    m1, seam1 = _join_band(a_out, img, max(8, int(w * band_frac)), closed=False)
    m1s = ndimage.gaussian_filter(m1, feather, mode="wrap") if feather > 0 else m1
    out1 = a_out * (1 - m1s[..., None]) + img * m1s[..., None]
    # pass 2: top/bottom, on the transposed picture (its horizontal cut must wrap, so it starts and ends on one row)
    t = out1.transpose(1, 0, 2)
    t_out = np.roll(t, h // 2, axis=1)
    m2, seam2 = _join_band(t_out, t, max(8, int(h * band_frac)), closed=True)
    m2s = ndimage.gaussian_filter(m2, feather, mode="wrap") if feather > 0 else m2
    out2 = (t_out * (1 - m2s[..., None]) + t * m2s[..., None]).transpose(1, 0, 2)
    m2, seam2 = m2.T, seam2.T
    # where pass 1's cut lines ended up: rows from the middle band are unchanged, the others came from the copy
    # shifted by half the height
    seam1_final = m2 * seam1 + (1 - m2) * np.roll(seam1, h // 2, axis=0)
    return np.clip(out2, 0, 1), np.clip(np.maximum(seam1_final, seam2), 0, 1)


def wrap_seam_score(img: np.ndarray) -> float:
    """How visible the wrap is: mean colour jump across the left/right and top/bottom borders, relative to the
    picture's own neighbour-to-neighbour differences. ~1 = seamless, 3+ = an obvious seam."""
    g = img.mean(axis=2) if img.ndim == 3 else img
    inner = (np.abs(np.diff(g, axis=1)).mean() + np.abs(np.diff(g, axis=0)).mean()) / 2 + 1e-6
    wrap = (np.abs(g[:, 0] - g[:, -1]).mean() + np.abs(g[0, :] - g[-1, :]).mean()) / 2
    return float(wrap / inner)


# ------------------------------------------------------------------ PBR maps
def _lum(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def _norm01(x: np.ndarray, lo_pct: float = 1, hi_pct: float = 99) -> np.ndarray:
    lo, hi = np.percentile(x, lo_pct), np.percentile(x, hi_pct)
    return np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1)


def delight(rgb: np.ndarray, strength: float = 0.7) -> np.ndarray:
    """Remove slow light falloff and big shadows (a colour map should hold colour, not lighting)."""
    h, w, _ = rgb.shape
    lum = _lum(rgb) + 1e-3
    low = ndimage.gaussian_filter(lum, max(h, w) / 8, mode="wrap")
    gain = (low.mean() / low) ** strength
    return np.clip(rgb * gain[..., None], 0, 1)


def pbr_maps(rgb: np.ndarray, material: str, normal_strength: float = 1.0) -> dict:
    """float RGB (tileable) -> dict of float maps: color (RGB), height, normal (RGB), roughness, metalness, ao."""
    h, w, _ = rgb.shape
    s = max(h, w)
    color = delight(rgb)
    lum = _lum(color)
    # height: fine + medium detail, large shapes removed (a tiling texture has no slope)
    fine = ndimage.gaussian_filter(lum, s / 1024, mode="wrap")
    broad = ndimage.gaussian_filter(lum, s / 12, mode="wrap")
    height = _norm01(fine - broad)
    hs = ndimage.gaussian_filter(height, s / 1024 * 1.2, mode="wrap")
    k = 4.0 * normal_strength * (s / 1024)
    dx = ndimage.sobel(hs, axis=1, mode="wrap") / 8.0 * k
    dy = ndimage.sobel(hs, axis=0, mode="wrap") / 8.0 * k
    # OpenGL convention: +X right, +Y up (image rows run down, so +Y = +d/drow), +Z out of the surface
    n = np.dstack((-dx, dy, np.ones_like(hs)))
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    normal = n * 0.5 + 0.5
    base_r, metal = MATERIALS.get(material, MATERIALS["other"])
    detail = _norm01(ndimage.gaussian_filter(lum, s / 512, mode="wrap") - ndimage.gaussian_filter(lum, s / 48, mode="wrap"))
    cavity = 1 - height
    rough = np.clip(base_r + 0.14 * (0.5 - detail) + 0.10 * (cavity - 0.5), 0.04, 1.0)
    if metal >= 0.5:      # worn metal: darker, rougher spots read as rust or grime
        rough = np.clip(rough + 0.35 * (1 - _norm01(lum)) ** 2, 0.04, 1.0)
        metalness = np.clip(0.55 + 0.45 * _norm01(lum), 0, 1)
    else:
        metalness = np.zeros_like(lum)
    occl = ndimage.gaussian_filter(height, s / 96, mode="wrap") - height
    ao = np.clip(1 - np.clip(occl * 3.0, 0, 1) * 0.8, 0, 1)
    return {"color": color, "height": height, "normal": normal, "roughness": rough, "metalness": metalness, "ao": ao}


def to_png(arr: np.ndarray, path, size: Optional[int] = None) -> None:
    a = np.clip(arr, 0, 1)
    mode = "RGB" if a.ndim == 3 else "L"
    im = Image.fromarray((a * 255 + 0.5).astype(np.uint8), mode)
    if size and im.width != size:
        im = im.resize((size, size), Image.LANCZOS)
    im.save(path, optimize=True)


def load_rgb(path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0


def tiled_preview(rgb: np.ndarray, path, reps: int = 3, size: int = 1024) -> None:
    to_png(np.tile(rgb, (reps, reps, 1)), path, size)


def repaint_mask(seam: np.ndarray, width_frac: float = 0.02, border_fade_frac: float = 0.05) -> np.ndarray:
    """The cut lines grown into a soft band (what the repair pass repaints). It fades out near the picture's edges:
    a repaint there would not know the opposite edge and could break the wrap."""
    h, w = seam.shape
    r = max(3.0, w * width_frac)
    m = ndimage.gaussian_filter((ndimage.binary_dilation(seam > 0, iterations=int(r))).astype(np.float64), r / 2)
    m = np.clip(m * 1.6, 0, 1)
    f = max(2, int(min(h, w) * border_fade_frac))
    ry = np.clip(np.minimum(np.arange(h), np.arange(h)[::-1]) / f, 0, 1)
    rx = np.clip(np.minimum(np.arange(w), np.arange(w)[::-1]) / f, 0, 1)
    return m * ry[:, None] * rx[None, :]
