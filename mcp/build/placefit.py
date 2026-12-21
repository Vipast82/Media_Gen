"""Placement check and fix for the parts route (5.41.0): every prop is placed where reference picture A shows it,
checked by measurement and by the local vision model, and corrected, up to TRIES times.

5.40.x placed each prop by rules for its kind (a hat 1.05 x the head's width, a worn item 15 % of the body's height,
turned out along the surface ...) that never looked at the picture. Every miss was a rule guessing wrong: Capo's
chest-wide sunglasses, the Turtle's bedroll floating on its dome and its satchel and bucket put on the far side, the
Weasel's briefcase on its spine. Picture A shows where each item is, how big it is and which side it is on. Here:

  1. the target: each item's outline in picture A is where A (items on) and picture B (the same picture with the items
     taken off, drawn from A by an edit, so the two line up) differ. Each difference blob is given to the item whose
     box (the vision model's, prop_boxes) holds most of it, or, with no boxes, to the item placed nearest.
  2. the frame: the body is laid onto picture B's outline (texproject._fit_view: scale and offset), so a pixel of the
     picture is a place on the model in the picture's plane. Depth (toward the camera) the picture can't give: the
     prop is seated against the body along it, as the rules did.
  3. the rule placement (attach._place) is the start. An item drawn on the side the picture shows, but planned for the
     far side (the Turtle's satchel and bucket), is moved to the near side first; in a front view, left or right is
     where the picture has it.
  4. each try: the props are moved in the picture's plane and scaled until their outlines in a render of the model
     (the body hides what it covers, as in the picture) sit on the items' outlines in A; then seated against the body
     (touching, not floating, not swallowed). The first try also tries each prop turned a quarter, half and three
     quarters (a briefcase facing the wrong way). The placement accuracy per item:
        min(1 - centre offset / body height, 1 - |size ratio - 1| / 2)
     so 95 % is within 5 % of the body's height of where the picture has it and within 10 % of its size.
  5. the vision model sees picture A and a render of the assembled model from the same side, and says per item
     whether it sits in the same place, size and turn (a score 0-100), and if not, which way to move, scale or turn
     it. Its corrections are applied on the next try to items the measurement can't place (no outline in A, or the
     measurement already says right but the vision model does not).
  6. it stops when every item is at ACCEPT accuracy and the vision model scores it VISION_OK or more (or there is no
     vision model), or after TRIES tries; each item keeps its best try. The notes give each item's accuracy, the
     vision model's score and the number of tries.

numpy + scipy + trimesh + opencv; the colour render (mesh_tools.review_renders) and the vision model are passed in."""
from __future__ import annotations

import logging
import math
import shutil
import tempfile
from pathlib import Path
from typing import Callable, Optional

import numpy as np

import attach as A

log = logging.getLogger("media-gen")

TRIES = 5               # checks at most (the first is the rule placement, each later one a corrected placement)
ACCEPT = 0.95           # placement accuracy an item needs (see the module text)
VISION_OK = 90          # the vision model's score an item needs
RES = 1024              # silhouette render size (texproject.RES)
DIFF = 40.0             # colour distance (RGB, after a 5-px blur) where A and B differ: an item
MIN_ITEM = 0.002        # an item outline smaller than this share of the picture is not used for measuring
FRAME_OK = 0.6          # the body must match picture B's outline at least this well (IoU) to measure in its frame
SEAT_MAX = 0.05         # seating against the body moves a prop at most this share of the body's height
SHAPE_OK = 0.8          # an outline this far off the picture's in height-to-width (the bedroll lying across, not
                        # along) has the quarter, half and three-quarter turns tried on the first correction
TURN_GAIN = 0.08        # a quarter/half turn is kept when it matches the item's outline this much better (IoU)
REACH = 0.3             # with no box, an outline is given to an item only this near (share of the body's height) to
                        # where the rules placed it (Capo's 5.40.2 sack, taken off the picture but not built, went to
                        # his sunglasses and pulled them to his hip)
SCALE_RANGE = (0.4, 3.0)  # the fitted size stays within this of the rule placement's (the Turtle's canteen: 3x the rules' size)
NEAREST_MAX = 0.08      # a prop still floating after that moves toward the body's nearest point, at most this far
FRONT_SHARE = 0.35      # eyewear: the front share of its depth that is seated on the face (lenses, rims)
FACE_SEAT_MAX = 0.12    # ... and how far (share of the body's height) it may move back onto the face
DISTRUST = 55           # the vision model scoring a measured-right item under this (50 = "clearly misplaced"): the
                        # measured outline is wrong (5.41.2 used 50 with "<": Capo's two smoke bombs, scored 50, kept
                        # the sack's outline and grew to the size of his head)
CMATCH = 26.0           # colour distance (Lab) under which a difference pixel counts as an item's colour
SAME_COLOUR = 18.0      # items whose main colours are this close are told apart by outline, not colour
SCALE_RANGE_REL = (0.6, 1.6)  # ... and within this when the rules already sized it from its box in the picture
STEP = {"slight": 0.02, "some": 0.05, "a lot": 0.12}    # vision model moves, share of the body's height
GROW = {"slight": 1.08, "some": 1.18, "a lot": 1.4}     # vision model size changes
NEAR = {"left": {"flank_right": "flank_left", "waist_right": "waist_left", "hand_right": "hand_left"},
        "right": {"flank_left": "flank_right", "waist_left": "waist_right", "hand_left": "hand_right"}}
SIDE_PAIRS = (("hand_left", "hand_right"), ("waist_left", "waist_right"), ("flank_left", "flank_right"))
CHECK_SYSTEM = "You check 3D models against their reference drawings. Answer only with JSON."


# ---------------------------------------------------------------- pictures
def _load(png, res: int = RES) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(png).convert("RGB").resize((res, res), Image.LANCZOS))


def item_masks(a_png, b_png, names: list, boxes: Optional[dict] = None, guess: Optional[dict] = None,
               res: int = RES, reach: Optional[float] = None, keep: Optional[dict] = None) -> dict:
    """{name: bool mask (res x res)} of each item in picture A: where A and B differ, split into blobs, each blob given
    to the item whose box holds most of it (boxes: {name: [l, t, r, b] fractions}), else to the item whose guessed
    centre (guess: {name: (x, y) pixels}) is nearest. Items with no blob are left out."""
    import cv2
    from texproject import _drawing_mask
    a, b = _load(a_png, res), _load(b_png, res)
    ma = _drawing_mask(a)
    d = np.linalg.norm(cv2.GaussianBlur(a.astype(np.float32), (5, 5), 0) -
                       cv2.GaussianBlur(b.astype(np.float32), (5, 5), 0), axis=2)
    m = ((d > DIFF) & ma).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(m, 8)
    if keep is not None:
        keep["diff"] = m > 0                          # every pixel where A and B differ
    out: dict = {}
    boxes = {k: v for k, v in (boxes or {}).items() if k in names and v}
    grown = {}
    for nm, (l, t, r, bt) in boxes.items():
        gx, gy = 0.1 * (r - l), 0.1 * (bt - t)
        grown[nm] = (int(max(0, l - gx) * res), int(max(0, t - gy) * res), int(min(1, r + gx) * res),
                     int(min(1, bt + gy) * res))
    yy, xx = np.mgrid[0:res, 0:res]
    loose = []
    for c in range(1, n):
        area = stats[c, cv2.CC_STAT_AREA]
        if area < 0.0002 * res * res:
            continue
        comp = lab == c
        best, share = None, 0.3
        shares = {}
        for nm, (x0, y0, x1, y1) in grown.items():
            s = float(comp[y0:y1, x0:x1].sum()) / area
            shares[nm] = s
            if s > share:
                best, share = nm, s
        many = [nm for nm, s in shares.items() if s >= 0.15]
        if len(many) > 1:
            # one blob over several items' boxes (the Turtle's bedroll and canteen touch): split it, each pixel to
            # the box holding it, a pixel in two boxes to the nearer box centre
            cost = np.full(comp.shape, np.inf)
            owner = np.full(comp.shape, -1)
            for k_, nm in enumerate(many):
                x0, y0, x1, y1 = grown[nm]
                inside = np.zeros_like(comp)
                inside[y0:y1, x0:x1] = True
                dist = np.hypot(xx - (x0 + x1) / 2, yy - (y0 + y1) / 2) / max(x1 - x0, y1 - y0, 1)
                dist = np.where(inside, dist, dist + 10.0)
                better = comp & (dist < cost)
                cost[better], owner[better] = dist[better], k_
            for k_, nm in enumerate(many):
                part = comp & (owner == k_) & (cost < 10.0)
                if part.any():
                    out[nm] = out.get(nm, np.zeros_like(comp)) | part
            continue
        if best is None:
            loose.append(c)
            continue
        out[best] = out.get(best, np.zeros_like(comp)) | comp
    # blobs no box claims, given by the rule placements (guess: {name: [(x, y, area), ...]}, a left/right item
    # with both sides): first one blob per item, matched one to one by distance and size together (the rules put
    # Capo's 5.40.4 sunglasses on his hat brim: matched by distance alone they took the hat's outline and left the
    # hat none), then each smaller leftover piece (a lens of a pair of glasses) to the nearest item within reach
    # an item whose box held no outline (a box drawn off the item: the Turtle's 5.41.2 bedroll, canteen and bucket)
    # is matched like an item without one
    free = [nm for nm in names if nm not in out and nm in (guess or {})]
    if loose and free:
        from scipy.optimize import linear_sum_assignment
        BIG = 1e6
        cost = np.full((len(loose), len(free)), BIG)
        dist = np.full((len(loose), len(free)), np.inf)
        for i, c in enumerate(loose):
            cx, cy = cents[c]
            area = stats[c, cv2.CC_STAT_AREA]
            for j, nm in enumerate(free):
                gs = guess[nm]
                for g in (gs if isinstance(gs, list) else [gs]):
                    dd = math.hypot(cx - g[0], cy - g[1])
                    dist[i, j] = min(dist[i, j], dd)
                    if reach is not None and dd > reach:
                        continue
                    size = abs(math.log(max(area, 1) / max(g[2] if len(g) > 2 else area, 1)))
                    cost[i, j] = min(cost[i, j], dd / max(reach or res, 1.0) + 0.25 * size)
        rows, cols = linear_sum_assignment(cost)
        primary = {}
        for i, j in zip(rows, cols):
            if cost[i, j] < BIG:
                primary[i] = j
                nm = free[j]
                out[nm] = out.get(nm, np.zeros(lab.shape, bool)) | (lab == loose[i])
        for i, c in enumerate(loose):
            if i in primary:
                continue
            area = stats[c, cv2.CC_STAT_AREA]
            ok = [j for j in range(len(free)) if (reach is None or dist[i, j] <= reach) and
                  any(area <= 0.5 * (g[2] if len(g) > 2 else area * 4) for g in (
                      guess[free[j]] if isinstance(guess[free[j]], list) else [guess[free[j]]]))]
            if ok:
                j = min(ok, key=lambda j_: dist[i, j_])
                nm = free[j]
                out[nm] = out.get(nm, np.zeros(lab.shape, bool)) | (lab == c)
    import cv2 as _cv
    for nm in list(out):
        if out[nm].sum() < MIN_ITEM * res * res:
            del out[nm]
            continue
        # holes inside an item (a hat's band the same colour on both pictures) belong to it
        f = out[nm].astype(np.uint8)
        cnts, _ = _cv.findContours(f, _cv.RETR_EXTERNAL, _cv.CHAIN_APPROX_SIMPLE)
        _cv.drawContours(f, cnts, -1, 1, thickness=-1)
        out[nm] = f > 0
    return out


def palette(png, k: int = 3) -> Optional[np.ndarray]:
    """An item's colours (Lab, main first) from its own picture (the prop drawn alone on white), or None."""
    try:
        from texproject import _drawing_mask, _kmeans, _lab
        img = _load(png, 256)
        m = _drawing_mask(img)
        if m.sum() < 200:
            return None
        lab = _lab(img[m].astype(np.float32))
        c, lb = _kmeans(lab, k)
        share = np.bincount(lb, minlength=len(c)) / len(lb)
        keep = [i for i in np.argsort(-share) if share[i] >= 0.08]
        return np.asarray(c)[keep]
    except Exception as exc:  # noqa: BLE001
        log.info("placefit: no colours from %s (%s)", png, exc)
        return None


def colour_targets(a_png, diff: np.ndarray, pals: dict, guess: dict, boxes: dict, reach: float,
                   unbuilt: Optional[dict] = None, face_items: tuple = (), claim_only: tuple = (),
                   claim_at: Optional[dict] = None) -> dict:
    """{name: mask} of each item with colours (pals: {name: palette}) among the pixels where A and B differ: each pixel
    goes to the item whose colours are nearest (within CMATCH). Items of nearly the same colour (a hat and sunglasses
    both black, a smoke bomb on each hip) share their pixels, split by outline: one piece each, matched to where each
    was placed (and its box, when the box agrees). Outlines touching each other (the Turtle's bedroll, canteen and
    pouch; Capo's sack and smoke bomb) come apart by colour, and a box drawn off its item does not move it."""
    import cv2
    from scipy.optimize import linear_sum_assignment
    from texproject import _lab
    names = [n for n, pl in pals.items() if pl is not None and len(pl)]
    if not names or diff is None:
        return {}
    a = cv2.GaussianBlur(_load(a_png, RES).astype(np.float32), (5, 5), 0)
    ys, xs = np.nonzero(diff)
    lab = _lab(a[ys, xs])
    dist = np.stack([np.min(np.linalg.norm(lab[:, None, :] - pals[n][None, :, :], axis=2), axis=1) for n in names])
    for i, n in enumerate(names):
        if n in claim_only:                  # a failed build claims only near its attach points (none: nowhere)
            near = np.zeros(len(xs), bool)
            for (px_, py_) in (claim_at or {}).get(n) or []:
                near |= np.hypot(xs - px_, ys - py_) <= reach
            dist[i, ~near] = np.inf
    best = dist.argmin(0)
    bd = dist[best, np.arange(len(best))]
    ok = bd < CMATCH
    # pixels in the box of a planned item that was not built belong to it unless they clearly match a built one
    for b in (unbuilt or {}).values():
        x0, y0, x1, y1 = (np.array(b) * RES).astype(int)
        inside = (xs >= x0) & (xs < x1) & (ys >= y0) & (ys < y1)
        ok &= ~(inside & (bd >= 0.5 * CMATCH))
    raw = {}
    for i, n in enumerate(names):
        m = np.zeros(diff.shape, bool)
        sel = ok & (best == i)
        m[ys[sel], xs[sel]] = True
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        raw[n] = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)) > 0
    # groups of nearly the same colour (items that only claim pixels, failed builds, take no part: their pixels are
    # simply no one's)
    groups, seen = [], set(claim_only)
    for n in names:
        if n in seen:
            continue
        g = [n] + [o for o in names if o != n and o not in seen and
                   float(np.linalg.norm(pals[n][0] - pals[o][0])) < SAME_COLOUR]
        g = [o for o in g if o not in claim_only]
        seen.update(g)
        groups.append(g)
    out = {}
    min_area = MIN_ITEM * RES * RES
    for g in groups:
        u = np.zeros(diff.shape, bool)
        for n in g:
            u |= raw[n]
        cnt, lbl, st, ce = cv2.connectedComponentsWithStats(u.astype(np.uint8), 8)
        comps = [c for c in range(1, cnt) if st[c, cv2.CC_STAT_AREA] >= 0.3 * min_area]
        if not comps:
            continue
        if len(g) == 1:
            # the only item of its colour: its biggest piece, a little less for being far from where the rules put
            # it (the Turtle's pouch, put small on its far flank by the rules, lost to brown scraps near that spot)
            n = g[0]
            gs = guess.get(n) or []

            def worth(c):
                dd = min((math.hypot(ce[c][0] - q[0], ce[c][1] - q[1]) for q in gs), default=0.0)
                if dd > (0.5 * reach if n in face_items else 2 * reach):
                    return -1.0
                return float(st[c, cv2.CC_STAT_AREA]) * math.exp(-dd / max(2 * reach, 1.0))
            top = max(comps, key=worth)
            if worth(top) < 0:
                continue
            m = lbl == top
            cx, cy = ce[top]
            for c in comps:
                if c != top and math.hypot(ce[c][0] - cx, ce[c][1] - cy) <= 0.5 * reach:
                    m |= lbl == c
            out[n] = m
            continue
        cost = np.full((len(comps), len(g)), 1e6)
        for i, c in enumerate(comps):
            cx, cy = ce[c]
            area = st[c, cv2.CC_STAT_AREA]
            for j, n in enumerate(g):
                gs = guess.get(n) or []
                dd = min((math.hypot(cx - q[0], cy - q[1]) for q in gs), default=0.0)
                # eyewear stays on the face: a dark patch at Capo's hip (where his sack was taken off) took his
                # black sunglasses, the same colour group as his hat
                if gs and dd > (0.5 * reach if n in face_items else 2 * reach):
                    continue
                size = min((abs(math.log(max(area, 1) / max(q[2], 1))) for q in gs if len(q) > 2), default=0.0)
                c_ = dd / max(reach, 1.0) + 0.25 * size
                b = boxes.get(n)
                if _is_box(b):
                    x0, y0, x1, y1 = (np.array(b) * RES).astype(int)
                    if x0 <= cx <= x1 and y0 <= cy <= y1:
                        c_ -= 0.3
                cost[i, j] = c_
        rows, cols = linear_sum_assignment(cost)
        primary = {}
        for i, j in zip(rows, cols):
            if cost[i, j] < 1e6:
                primary[i] = j
                out[g[j]] = out.get(g[j], np.zeros(diff.shape, bool)) | (lbl == comps[i])
        # smaller pieces near an item's main piece join it (the lenses and bridge of a pair of glasses)
        for i, c in enumerate(comps):
            if i in primary:
                continue
            cx, cy = ce[c]
            near = []
            for n in g:
                if n not in out:
                    continue
                py, px = np.nonzero(out[n])
                d = math.hypot(cx - px.mean(), cy - py.mean())
                if d <= 0.5 * reach and st[c, cv2.CC_STAT_AREA] <= out[n].sum():
                    near.append((d, n))
            if near:
                n = min(near)[1]
                out[n] |= lbl == c
    for n in list(out):
        if out[n].sum() < min_area:
            del out[n]
            continue
        f = out[n].astype(np.uint8)
        cnts, _ = cv2.findContours(f, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(f, cnts, -1, 1, thickness=-1)
        out[n] = f > 0
    return out


# ---------------------------------------------------------------- the frame and the renders
class Frame:
    """The camera of picture A: view (front/left/...), and pixels = (V . right, V . down) * s + t."""

    def __init__(self, view: str, s: float, t: np.ndarray, iou: float):
        import texproject as T
        self.view = view
        self.right, self.down, self.toward = T._basis(view)
        self.s, self.t, self.iou = float(s), np.asarray(t, float), float(iou)

    def px(self, V: np.ndarray) -> np.ndarray:
        return np.stack([V @ self.right, V @ self.down], axis=1) * self.s + self.t

    def depth(self, V: np.ndarray) -> np.ndarray:
        return -(V @ self.toward)

    def world(self, dxy) -> np.ndarray:
        """A move in pixels -> a move in the picture's plane, model units."""
        return (float(dxy[0]) * self.right + float(dxy[1]) * self.down) / self.s


def fit_frame(B: "A.Body", b_png, view: str) -> Optional[Frame]:
    import texproject as T
    from texproject import _drawing_mask
    V, F = B.mesh.vertices, B.mesh.faces
    right, down, toward = T._basis(view)
    tgt = _drawing_mask(_load(b_png, RES))
    fit = T._fit_view(np.stack([V @ right, V @ down], axis=1), -(V @ toward), F, tgt)
    if not fit:
        return None
    return Frame(view, fit[0], fit[1], fit[2])


def visible(B: "A.Body", props: list, fr: Frame) -> tuple:
    """Render the body and the props (P, M) together: (body mask, [each prop's visible mask])."""
    import texproject as T
    Vs, Fs, starts = [B.mesh.vertices], [B.mesh.faces], [0]
    off, fcount = len(B.mesh.vertices), len(B.mesh.faces)
    for P, M in props:
        Vs.append(A._apply(M, P.mesh.vertices))
        Fs.append(P.mesh.faces + off)
        starts.append(fcount)
        off += len(P.mesh.vertices)
        fcount += len(P.mesh.faces)
    V, F = np.vstack(Vs), np.vstack(Fs)
    ids = T._render(fr.px(V), fr.depth(V), F, RES)[0]
    starts.append(fcount)
    body = (ids >= 0) & (ids < starts[1])
    return body, [(ids >= starts[k + 1]) & (ids < starts[k + 2]) for k in range(len(props))]


def measure(pm: np.ndarray, im: np.ndarray, body_h: float) -> dict:
    """The model's visible outline of an item against the picture's: centre offset (target - model, pixels), size
    ratio (picture / model), IoU, accuracy."""
    if pm.sum() < 20:
        return {"acc": 0.0, "iou": 0.0, "d": None, "ratio": None, "hidden": True}
    y1, x1 = np.nonzero(pm)
    y2, x2 = np.nonzero(im)
    c1, c2 = np.array([x1.mean(), y1.mean()]), np.array([x2.mean(), y2.mean()])
    h1, w1 = np.ptp(y1) + 1, np.ptp(x1) + 1
    h2, w2 = np.ptp(y2) + 1, np.ptp(x2) + 1
    ratio = float(np.median([h2 / h1, w2 / w1, math.sqrt(len(x2) / len(x1))]))
    d = c2 - c1
    pos = 1.0 - float(np.linalg.norm(d)) / max(body_h, 1.0)
    size = 1.0 - 0.5 * abs(ratio - 1.0)
    # shape: the outline's height-to-width against the picture's (the Turtle's bedroll lying across its shell, round
    # end to the camera, scored 100 % on place and size where the picture has it lying along)
    shape = 1.0 - 0.5 * abs(math.log((h1 / w1) / (h2 / w2)))
    inter, union = float((pm & im).sum()), float((pm | im).sum())
    # the outlines' overlap with their centres laid on each other: how alike their shapes are, whatever the offset
    # (the turn search compares turns by it: a bedroll lying along but a little off to one side lost to one lying
    # across, its round end on the target, by plain overlap)
    import cv2
    sh = cv2.warpAffine(pm.astype(np.uint8), np.float32([[1, 0, d[0]], [0, 1, d[1]]]), (pm.shape[1], pm.shape[0]),
                        flags=cv2.INTER_NEAREST) > 0
    ali = float((sh & im).sum()) / max(float((sh | im).sum()), 1.0)
    return {"acc": round(max(0.0, min(pos, size)), 3), "pos": round(pos, 3), "size": round(size, 3),
            "shape": round(shape, 3), "aligned": round(ali, 3),
            "iou": round(inter / max(union, 1.0), 3), "d": d, "ratio": ratio, "hidden": False}


# ---------------------------------------------------------------- moving a prop
def _centre(P, M) -> np.ndarray:
    W = A._apply(M, P.surf)
    return 0.5 * (W.min(axis=0) + W.max(axis=0))


def _scaled(P, M, f: float) -> np.ndarray:
    c = _centre(P, M)
    S = np.eye(4)
    S[:3, :3] *= f
    S[:3, 3] = c - f * c
    return S @ M


def _turned(P, M, deg: float) -> np.ndarray:
    c = _centre(P, M)
    R = np.eye(4)
    R[:3, :3] = A._rot_y(deg)
    T1, T2 = np.eye(4), np.eye(4)
    T1[:3, 3], T2[:3, 3] = -c, c
    return T2 @ R @ T1 @ M


class _Front:
    """Eyewear seen by its front only: the lenses and rims (the front FRONT_SHARE of its depth along n). Its side arms
    run back along the head and touched the cheeks first, holding Capo's sunglasses off his face."""

    def __init__(self, P, M, n):
        W = A._apply(M, P.surf) @ n
        keep = W >= W.max() - FRONT_SHARE * float(np.ptp(W))
        self.surf = P.surf[keep]
        Wv = A._apply(M, P.vol) @ n
        self.vol = P.vol[Wv >= Wv.max() - FRONT_SHARE * float(np.ptp(Wv))]
        if len(self.vol) < 10:
            self.vol = self.surf


def _seat(B, P, M, n, kind: str) -> np.ndarray:
    """Touching the body, not floating, not swallowed: along the attach point's normal (up for a hat), at most
    SEAT_MAX of the body's height. Eyewear is seated by its front (_Front)."""
    H = B.H
    n = np.array([0.0, 1.0, 0.0]) if kind == "hat" else A._unit(n)
    if kind == "face":
        P = _Front(P, M, n)
    met = A._metrics(B, P, M)
    if met["gap"] > A.GAP_OK * H:
        depth = float(np.ptp(A._apply(M, P.surf) @ n))
        M2 = A._seat_along(B, P, M, n, -A.OVERLAP_SHARE * depth, 0.3 * H)
        mv = M2[:3, 3] - M[:3, 3]
        k = np.linalg.norm(mv)
        lim = (FACE_SEAT_MAX if kind == "face" else SEAT_MAX) * H
        if k > lim:
            M2 = A._move(M, mv * (lim / k))
        M = M2
    if A._metrics(B, P, M)["gap"] > A.GAP_OK * H:
        # still floating: the gap is not along the normal (the Turtle's bucket, at the picture's place behind the shell
        # rim, floated off its back edge): toward the body's nearest point, at most NEAREST_MAX of its height
        W = A._apply(M, P.surf)
        dd, jj = B.kd.query(W, workers=-1)
        i = int(np.argmin(dd))
        d = W[i] - B.sp[jj[i]]
        if np.linalg.norm(d) > 1e-9:
            depth = float(np.ptp(W @ A._unit(d)))
            M2 = A._seat_along(B, P, M, d, -A.OVERLAP_SHARE * min(depth, 0.1 * H), 0.3 * H)
            mv = M2[:3, 3] - M[:3, 3]
            k = np.linalg.norm(mv)
            if k > NEAREST_MAX * H:
                M2 = A._move(M, mv * (NEAREST_MAX * H / k))
            M = M2
    if A._metrics(B, P, M)["swallowed"] > A.SWALLOW_MAX:
        M = A._unswallow(B, P, M, n, A.SWALLOW_GOAL, 0.05 * H)
    return M


def _fit_once(B, fr, it: dict, others: list, body_h: float, target: np.ndarray) -> dict:
    """One measured correction of one item: move its outline's centre onto the picture's, scale it to the picture's
    size, seat it. -> its new measurement."""
    P, M = it["P"], it["M"]
    for _ in range(3):
        _, vis = visible(B, others + [(P, M)], fr)
        m = measure(vis[-1], target, body_h)
        if m["hidden"]:                  # inside the body or behind it: out toward the camera first
            M = A._move(M, -fr.toward * 0.0 + _toward_cam(fr) * 0.05 * B.H)
            continue
        if m["acc"] >= ACCEPT and m["pos"] >= ACCEPT:
            break
        f = float(np.clip(m["ratio"], 0.6, 1.6))
        if "M0" in it:
            now = float(np.cbrt(abs(np.linalg.det(M[:3, :3])) / abs(np.linalg.det(it["M0"][:3, :3]))))
            # 5.42.1: the narrow range only when the rules sized it from its box; a hat whose box size the head
            # fit overruled (the Elephant's 5.41.6 top hat, drawn at a third of the head fit) gets the wide one
            rng = SCALE_RANGE_REL if (it["part"].get("rel_height") and it["res"].get("rel_used", True)) \
                else SCALE_RANGE
            f = float(np.clip(now * f, *rng)) / now
        if abs(f - 1) > 0.03:
            M = _scaled(P, M, f)
        M = A._move(M, fr.world(m["d"]))
        M = _seat(B, P, M, it["normal"], it["kind"])
    it["M"] = M
    _, vis = visible(B, others + [(P, M)], fr)
    return measure(vis[-1], target, body_h)


def _area(P, M, fr: Frame) -> float:
    """The prop's own outline area (pixels) in the picture's frame, nothing in front of it."""
    import texproject as T
    V = A._apply(M, P.mesh.vertices)
    return float((T._render(fr.px(V), fr.depth(V), P.mesh.faces, RES)[0] >= 0).sum())


def _toward_cam(fr: Frame) -> np.ndarray:
    return np.asarray(fr.toward, float)


def _try_turns(B, fr, it: dict, others: list, body_h: float, target: np.ndarray) -> Optional[float]:
    """First try only: the prop turned a quarter, a half and three quarters about its upright axis, each fitted; the
    best by IoU is kept when clearly better. -> the turn kept (degrees) or None."""
    if it["kind"] in ("face", "hat"):
        return None
    base = dict(it)
    m0 = _fit_once(B, fr, base, others, body_h, target)
    best = (m0.get("aligned", m0["iou"]), 0.0, base["M"])
    for deg in (90.0, 180.0, 270.0):
        cand = dict(it, M=_turned(it["P"], it["M"], deg))
        m = _fit_once(B, fr, cand, others, body_h, target)
        if m.get("aligned", m["iou"]) > best[0] + TURN_GAIN:
            best = (m.get("aligned", m["iou"]), deg, cand["M"])
    it["M"] = best[2]
    return best[1] or None


# ---------------------------------------------------------------- the vision model
def _crop(png, out: Path, bg=None) -> Path:
    from PIL import Image
    from texproject import _drawing_mask
    im = Image.open(png).convert("RGB")
    a = np.asarray(im)
    m = _drawing_mask(a)
    ys, xs = np.nonzero(m)
    if len(xs):
        g = int(0.06 * max(np.ptp(xs), np.ptp(ys)))
        im = im.crop((max(0, xs.min() - g), max(0, ys.min() - g), min(a.shape[1], xs.max() + g),
                      min(a.shape[0], ys.max() + g)))
    side = max(im.size)
    sq = Image.new("RGB", (side, side), (255, 255, 255) if bg is None else bg)
    sq.paste(im, ((side - im.size[0]) // 2, (side - im.size[1]) // 2))
    sq.resize((768, 768), Image.LANCZOS).save(out)
    return out


def vision_check(a_png, render_png, names: list, llm, work: Path) -> Optional[dict]:
    """{name: {"match": 0-100, "move": [(direction, amount)], "size": ..., "turn": ...}} from the vision model, or
    None. Directions are the picture's: left, right, up, down; toward (the viewer), away."""
    if llm is None or not names:
        return None
    from mesh3d import _img_part
    ca, cr = _crop(a_png, work / "check_a.png"), _crop(render_png, work / "check_model.png")
    listed = "; ".join(names)
    try:
        data = llm(CHECK_SYSTEM, [_img_part(ca, 768), _img_part(cr, 768), {"type": "text", "text": (
            "Picture 1 is a character's reference drawing. Picture 2 is its 3D model, seen from the same side. "
            f"Check these items on the model: {listed}. For each, compare it in picture 2 with the same item in "
            "picture 1: is it on the same part of the body, at the same height and side, the same size relative to "
            "the character, and turned the same way? Give match: 100 when it sits exactly as drawn, 90 when only a "
            "little off, 50 when clearly misplaced, 0 when missing or on the wrong part of the body. When it is off, "
            "say how to fix it, using directions in the picture (left, right, up, down; toward = closer to the "
            "viewer, away = further from the viewer): move (a list of [direction, amount], amount one of \"slight\", "
            "\"some\", \"a lot\"), size (\"same\", \"bigger\", \"smaller\", \"much bigger\", \"much smaller\") and turn "
            "(\"same\", \"left\", \"right\", \"around\" for facing the wrong way). Answer: {\"items\": [{\"name\": "
            "\"...\", \"match\": 0-100, \"move\": [[\"up\", \"slight\"]], \"size\": \"same\", \"turn\": \"same\"}]}")}],
            900, 0.0)
    except Exception as exc:  # noqa: BLE001
        log.info("placefit: vision check gave no answer (%s)", exc)
        return None
    out = {}
    for row in (data or {}).get("items") or []:
        nm = str(row.get("name") or "").lower()
        hit = next((n for n in names if n.lower() == nm or n.lower() in nm or nm in n.lower()), None)
        if hit is None:
            continue
        try:
            match = int(float(row.get("match")))
        except (TypeError, ValueError):
            continue
        moves = []
        for mv in row.get("move") or []:
            if isinstance(mv, (list, tuple)) and len(mv) >= 2 and str(mv[0]).lower() in (
                    "left", "right", "up", "down", "toward", "away"):
                moves.append((str(mv[0]).lower(), str(mv[1]).lower() if str(mv[1]).lower() in STEP else "some"))
        out[hit] = {"match": max(0, min(100, match)), "move": moves, "size": str(row.get("size") or "same").lower(),
                    "turn": str(row.get("turn") or "same").lower()}
    return out or None


def apply_vision(B, fr: Frame, it: dict, v: dict) -> list:
    """The vision model's corrections on one item. -> what was done (words)."""
    P, M, H = it["P"], it["M"], B.H
    did = []
    dirs = {"left": -fr.right, "right": fr.right, "up": -fr.down, "down": fr.down,
            "toward": _toward_cam(fr), "away": -_toward_cam(fr)}
    for d, amt in v.get("move") or []:
        if it["kind"] == "face" and amt == "a lot":      # Capo's 5.41.2 sunglasses wandered "a lot" up, left, down
            amt = "some"
        M = A._move(M, np.asarray(dirs[d], float) * STEP[amt] * H)
        did.append(f"moved {d} ({amt})")
    sz = v.get("size") or "same"
    f = {"bigger": GROW["some"], "much bigger": GROW["a lot"], "smaller": 1 / GROW["some"],
         "much smaller": 1 / GROW["a lot"]}.get(sz)
    if f:
        M = _scaled(P, M, f)
        did.append(f"made {sz}")
    turn = v.get("turn") or "same"
    deg = {"left": 30.0, "right": -30.0, "around": 180.0}.get(turn)
    if deg:
        M = _turned(P, M, deg)
        did.append(f"turned {turn}")
    it["M"] = _seat(B, P, M, it["normal"], it["kind"])
    return did


# ---------------------------------------------------------------- the loop
def assemble_checked(body_glb, parts: list, out_glb, plan: str, a_png=None, b_png=None, boxes: Optional[dict] = None,
                     view: str = "front", llm=None, render: Optional[Callable] = None, tries: int = TRIES,
                     labels: Optional[dict] = None, progress: Optional[Callable] = None,
                     unbuilt_pictures: Optional[dict] = None) -> dict:
    """attach.assemble, then the placement check and fix (module text). parts: as attach.assemble; labels: {part name:
    the item's words for the vision model} (default the name). render(glb, png_out, view) draws the colour view for
    the vision model (None: no vision check). -> attach.assemble's result plus "checked": {name: {acc, iou, vision,
    tries, turned, side}} and notes."""
    labels = labels or {}
    B, pts, fail, info = A._analyse(body_glb, plan)
    notes = [f"point {k}: {v}" for k, v in fail.items()]
    items, skipped = [], []
    names = set()
    for part in parts:
        name = str(part.get("name") or Path(part.get("glb", "prop")).stem)
        base, k = name, 2
        while name in names:
            name, k = f"{base}_{k}", k + 1
        names.add(name)
        part = dict(part, name=name)
        if part.get("attach") not in pts:
            skipped.append({"name": name, "why": f"attach point {part.get('attach')!r} not found on this body"})
            continue
        try:
            P = A.Prop(part["glb"])
        except Exception as exc:  # noqa: BLE001
            skipped.append({"name": name, "why": f"prop GLB unreadable: {exc}"})
            continue
        res = A._place(B, P, part, pts, info, notes)
        items.append({"name": name, "part": part, "P": P, "M": res.pop("matrix"), "res": res,
                      "kind": res["kind"], "normal": np.array(pts[part["attach"]]["normal"], float),
                      "label": labels.get(name) or name.replace("_", " ")})
    checked: dict = {}
    fr = fit_frame(B, b_png, view) if (a_png and b_png and items) else None
    if items and fr is None:
        notes.append("placement not checked against the picture (no clean picture to measure in)")
    elif fr is not None and fr.iou < FRAME_OK:
        notes.append(f"placement not measured against the picture: the body matches the clean picture's outline only "
                     f"{fr.iou:.2f} (needs {FRAME_OK})")
        fr = None if llm is None or render is None else fr
    if fr is not None:
        _check_loop(B, pts, info, fr, items, a_png, b_png, boxes, llm, render, tries, checked, notes, body_glb,
                    progress, unbuilt_pictures or {})
    merge = [(it["name"], it["part"]["glb"], it["M"]) for it in items]
    node_names = A._merge(body_glb, merge, out_glb)
    placed, rows = [], []
    for it in items:
        r = dict(it["res"])
        met = A._metrics(B, it["P"], it["M"])
        W = A._apply(it["M"], it["P"].surf)
        r.update({"attach": it["part"]["attach"], "scale": A._r(float(np.cbrt(abs(np.linalg.det(it["M"][:3, :3])))), 5),
                  "position": A._r(it["M"][:3, 3]), "centre": A._r(0.5 * (W.min(axis=0) + W.max(axis=0))),
                  "bounds": [A._r(W.min(axis=0)), A._r(W.max(axis=0))], "gap": A._r(met["gap"], 5),
                  "overlap": A._r(met["overlap"], 5), "swallowed": A._r(met["swallowed"], 3),
                  "touching": bool(met["gap"] <= A.GAP_OK * B.H), "glb": str(it["part"]["glb"]),
                  "bone": A.BONES[B.plan].get(it["part"]["attach"], r.get("bone")),
                  "node": node_names.get(it["name"], it["name"]), "check": checked.get(it["name"])})
        placed.append(r)
        rows.append({k: r.get(k) for k in ("name", "node", "attach", "kind", "bone", "position", "centre", "scale",
                                           "rotate_y", "check")})
    return {"placed": placed, "notes": notes, "skipped": skipped, "parts": rows, "points": pts, "info": info,
            "checked": checked, "out": str(out_glb)}


def _replace(B, pts, info, it: dict, att: str, notes: list) -> None:
    part = dict(it["part"], attach=att, kind=it["part"].get("kind") if not str(it["part"].get("kind", "")).startswith(
        ("worn", "held")) else it["part"]["kind"])
    res = A._place(B, it["P"], part, pts, info, notes)
    it.update(part=part, M=res.pop("matrix"), res=res, normal=np.array(pts[att]["normal"], float))


def _is_box(v) -> bool:
    return isinstance(v, (list, tuple)) and len(v) == 4 and all(isinstance(x, (int, float)) for x in v)


def _assign_boxes(items: list, boxes: dict, guess: dict) -> dict:
    """{item name: box} from the vision model's boxes by item words. An item placed at several points (a smoke bomb on
    each hip) gets one box each from boxes["_all"][words], matched to its placements by distance (either side); with
    fewer boxes than placements the rest get none and are matched by outline."""
    from scipy.optimize import linear_sum_assignment
    every = dict(boxes.get("_all") or {})
    by_label: dict = {}
    for it in items:
        by_label.setdefault(it["label"], []).append(it)
    out = {}
    for label, its in by_label.items():
        cand = []
        for key in (label, its[0]["name"], its[0]["name"].replace("_", " ")):
            got = every.get(key) or ([boxes[key]] if _is_box(boxes.get(key)) else [])
            cand = [b for b in got if _is_box(b)]
            if cand:
                break
        if not cand:
            continue
        if len(its) == 1:
            out[its[0]["name"]] = cand[0]
            continue
        cost = np.zeros((len(cand), len(its)))
        for i, b in enumerate(cand):
            cx, cy = (b[0] + b[2]) / 2 * RES, (b[1] + b[3]) / 2 * RES
            for j, it in enumerate(its):
                cost[i, j] = min(math.hypot(cx - g[0], cy - g[1]) for g in guess.get(it["name"]) or [(cx, cy)])
        rows, cols = linear_sum_assignment(cost)
        for i, j in zip(rows, cols):
            out[its[j]["name"]] = cand[i]
    return out


def _check_loop(B, pts, info, fr, items, a_png, b_png, boxes, llm, render, tries, checked, notes, body_glb,
                progress=None, unbuilt_pictures: Optional[dict] = None):
    body_h = float(np.ptp(np.nonzero(visible(B, [], fr)[0])[0])) or 1.0
    # targets: the items' outlines in picture A
    # each item's rule placement, projected (hidden or not: a far-side item lands where its near-side twin would)
    guess = {}
    axis_px = float(fr.px(np.array([[float(info.get("axis_x", 0.0)), 0.0, 0.0]]))[0, 0]) if fr.view == "front" else None
    for it in items:
        x, y = fr.px(_centre(it["P"], it["M"])[None])[0]
        a = _area(it["P"], it["M"], fr)
        guess[it["name"]] = [(float(x), float(y), a)]
        if axis_px is not None and any(it["part"]["attach"] in pair for pair in SIDE_PAIRS):
            guess[it["name"]].append((2 * axis_px - float(x), float(y), a))     # drawn on the other side
    box_by = _assign_boxes(items, boxes or {}, guess)
    # the boxes of planned items that were not built (Capo's sack ran out of memory) still claim their pixels: the
    # sack's outline, touching a smoke bomb's, went to the bomb and blew it up to the size of his head
    labels = {it["label"] for it in items} | {it["name"] for it in items}
    others = {f"_other_{k}": v for k, v in (boxes or {}).items()
              if not str(k).startswith("_") and k not in labels and _is_box(v)}
    box_by.update(others)
    bm = visible(B, [], fr)[0]
    body_size = float(max(np.ptp(np.nonzero(bm)[0]), np.ptp(np.nonzero(bm)[1])))   # a long, low weasel side-on
    kept: dict = {}
    targets = item_masks(a_png, b_png, [it["name"] for it in items] + list(others), box_by, guess,
                         reach=REACH * body_size, keep=kept)
    for k in others:
        targets.pop(k, None)
    # 5.41.4: by colour first, from each prop's own picture; the outline/box matching above stays for items without
    # one (or whose colours found nothing)
    pals = {it["name"]: palette(it["part"]["picture"]) for it in items if it["part"].get("picture")}
    # items that failed to build still claim their pixels by their own colours (Capo's 5.41.4 candy sack, out of
    # memory and with no box, had its purple and pink candies taken for a smoke bomb)
    claim, claim_at = {}, {}
    for k, v in (unbuilt_pictures or {}).items():
        pic, atts = (v.get("picture"), v.get("attach") or []) if isinstance(v, dict) else (v, [])
        pl = palette(pic) if pic else None
        if pl is None:
            continue
        claim[f"_other_{k}"] = pl
        at = []
        for a in atts:                       # only near where it would hang (its browns took Capo's hat otherwise)
            if a in pts:
                x, y = fr.px(np.array([pts[a]["pos"]], float))[0]
                at.append((float(x), float(y)))
                if fr.view == "front":
                    at.append((2 * float(fr.px(np.array([[float(info.get("axis_x", 0.0)), 0.0, 0.0]]))[0, 0]) - x,
                               float(y)))
        claim_at[f"_other_{k}"] = at
    if pals and kept.get("diff") is not None:
        byc = colour_targets(a_png, kept["diff"], {**pals, **claim}, guess, box_by, REACH * body_size, others,
                             face_items=tuple(it["name"] for it in items if it["kind"] == "face"),
                             claim_only=tuple(claim), claim_at=claim_at)
        claimed = np.zeros(kept["diff"].shape, bool)
        for v in byc.values():
            claimed |= v
        for it in items:
            if it["name"] in byc:
                targets[it["name"]] = byc[it["name"]]
                it["by_colour"] = True
            elif it["name"] in targets:
                # no colour match (or no picture): its outline without the pixels other items' colours claim
                rest = targets[it["name"]] & ~claimed
                if rest.sum() >= MIN_ITEM * RES * RES:
                    targets[it["name"]] = rest
                else:
                    del targets[it["name"]]
    # eyewear with no outline of its own: the difference pixels at its height across the face that no other item
    # claims (its outline merged with the hat's, or its box missing)
    diff = kept.get("diff")
    if diff is not None:
        taken = np.zeros_like(diff)
        for v in targets.values():
            taken |= v
        for it in items:
            if it["kind"] != "face" or it["name"] in targets:
                continue
            V = A._apply(it["M"], it["P"].surf)
            xy = fr.px(V)
            (x0, y0), (x1, y1) = xy.min(axis=0), xy.max(axis=0)
            h, w = y1 - y0, x1 - x0
            band = np.zeros_like(diff)
            band[int(max(0, y0 - 0.5 * h)):int(min(RES, y1 + 0.5 * h)),
                 int(max(0, x0 - 0.15 * w)):int(min(RES, x1 + 0.15 * w))] = True
            cand = diff & band & ~taken
            if cand.sum() >= MIN_ITEM * RES * RES:
                targets[it["name"]] = cand
                notes.append(f"{it['name']}: its outline taken from the picture's difference at its height")
    for it in items:
        it["M0"] = it["M"].copy()
    # eyewear from the front sits centred on the face: its outline is made symmetric about the body's middle (only
    # one lens of Capo's thin round glasses differed between his 5.40.4 pictures, and the fit pulled them to one eye)
    if fr.view == "front" and axis_px is not None:
        ax = int(round(axis_px))
        for it in items:
            tm = targets.get(it["name"])
            if tm is None or it["kind"] != "face":
                continue
            mir = np.zeros_like(tm)
            ys, xs = np.nonzero(tm)
            xm = 2 * ax - xs
            ok = (xm >= 0) & (xm < tm.shape[1])
            mir[ys[ok], xm[ok]] = True
            targets[it["name"]] = tm | mir
    # sides: an item the picture shows on the near side (or, from the front, on the picture's left or right)
    for it in items:
        tm = targets.get(it["name"])
        att = it["part"]["attach"]
        if tm is None:
            continue
        new = None
        if fr.view in NEAR and att in NEAR[fr.view]:
            new = NEAR[fr.view][att]
        elif fr.view == "front" and axis_px is not None:
            xs = np.nonzero(tm)[1]
            char_left = float(xs.mean()) > axis_px          # picture right = the character's left (+X)
            for l_, r_ in SIDE_PAIRS:
                if att in (l_, r_):
                    want = l_ if char_left else r_
                    if want != att:
                        new = want
        if new and new in pts:
            notes.append(f"{it['name']}: moved from {att} to {new} (the picture shows it on that side)")
            _replace(B, pts, info, it, new, notes)
            it["side"] = new
    best: dict = {}
    verdict = None
    work = Path(tempfile.mkdtemp(prefix="placefit_"))
    try:
        for t in range(tries):
            if progress:
                try:
                    progress(f"checking where the props sit against the reference picture (try {t + 1} of {tries})")
                except Exception:  # noqa: BLE001
                    pass
            # correct (from the second try on; the first measures the rule placement)
            if t > 0:
                for k, it in enumerate(items):
                    nm = it["name"]
                    st = best.get(nm, {}).get("last") or {}
                    if st.get("done"):
                        continue
                    others = [(o["P"], o["M"]) for o in items if o is not it]
                    tm = targets.get(nm)
                    v = (verdict or {}).get(it["label"])
                    meas_ok = (st.get("acc") or 0.0) >= ACCEPT
                    # an outline found by the item's own colours is not dropped on the vision model's word: it scored
                    # the Turtle's 5.41.4 bucket 0 and the Weasel's briefcase 50, both sitting as drawn, and back on
                    # the rules they ended at the turtle's head and under the weasel's belly
                    if tm is not None and meas_ok and v is not None and v["match"] < DISTRUST and \
                            not it.get("by_colour"):
                        # measured right, seen wrong: the outline it was fitted to is not this item. Back to the
                        # rule placement, and from here on the vision model's corrections
                        targets.pop(nm, None)
                        tm = None
                        it["M"] = it["M0"].copy()
                        it["distrusted"] = True
                        best.pop(nm, None)
                        continue
                    shape_off = (st.get("shape") or 1.0) < SHAPE_OK
                    if tm is not None and (not meas_ok or (t == 1 and shape_off)):
                        if t == 1:
                            turn = _try_turns(B, fr, it, others, body_h, tm)
                            if turn:
                                it["turned"] = turn
                        _fit_once(B, fr, it, others, body_h, tm)
                    elif v is not None and v["match"] < VISION_OK:
                        if tm is not None:
                            # measured right in the picture's plane: from the vision model only what a flat
                            # picture can't tell, nearer or further and the turn
                            v = dict(v, move=[mv for mv in v["move"] if mv[0] in ("toward", "away")], size="same")
                        did = apply_vision(B, fr, it, v)
                        if did:
                            it.setdefault("vision_fixes", []).extend(did)
            # measure
            _, vis = visible(B, [(it["P"], it["M"]) for it in items], fr)
            meas = {it["name"]: (measure(vm, targets[it["name"]], body_h) if it["name"] in targets else None)
                    for it, vm in zip(items, vis)}
            verdict = None
            if llm is not None and render is not None:
                try:
                    tmp = work / f"try{t}.glb"
                    A._merge(body_glb, [(it["name"], it["part"]["glb"], it["M"]) for it in items], tmp)
                    png = render(tmp, work / f"try{t}.png", fr.view)
                    verdict = vision_check(a_png, png, [it["label"] for it in items], llm, work) if png else None
                except Exception as exc:  # noqa: BLE001
                    log.info("placefit: render for the vision check failed (%s)", exc)
            all_done = True
            for it in items:
                nm = it["name"]
                m = meas[nm]
                v = (verdict or {}).get(it["label"])
                acc = m["acc"] if m else None
                vis_ok = v is None or v["match"] >= VISION_OK
                # nothing to check it by (no outline, no vision model): kept as the rules placed it
                done = (acc is None or acc >= ACCEPT) and vis_ok
                score = (acc if acc is not None else 0.5) + (v["match"] / 100.0 if v else 0.5)
                row = {"acc": acc, "iou": m["iou"] if m else None, "vision": v["match"] if v else None,
                       "tries": t + 1, "done": done, "shape": m.get("shape") if m else None}
                b = best.get(nm)
                if b is None or score > b["score"] + 1e-6:
                    best[nm] = {"score": score, "M": it["M"].copy(), "row": row, "last": row}
                else:
                    b["last"] = row
                if not done:
                    all_done = False
            if all_done:
                break
    finally:
        shutil.rmtree(work, ignore_errors=True)
    for it in items:
        b = best.get(it["name"])
        if not b:
            continue
        it["M"] = b["M"]
        row = dict(b["row"], tries=(b["last"] or b["row"])["tries"])
        if it.get("turned"):
            row["turned"] = it["turned"]
        if it.get("side"):
            row["side"] = it["side"]
        if it.get("distrusted"):
            row["outline_dropped"] = True
        if it.get("vision_fixes"):
            row["vision_fixes"] = it["vision_fixes"][:8]
        checked[it["name"]] = row
        if row["acc"] is None and row["vision"] is None:
            notes.append(f"{it['name']}: placed by the rules (no outline in the picture to measure it by, and no "
                         "vision model check)")
            continue
        acc = f"{row['acc']:.0%}" if row["acc"] is not None else "not measurable (no outline in the picture)"
        vis_ = f", vision model {row['vision']}/100" if row["vision"] is not None else ""
        verdict_ = "as drawn" if row["done"] else "closest of the tries, check it"
        notes.append(f"{it['name']}: placement {acc}{vis_} after {row['tries']} tr{'y' if row['tries'] == 1 else 'ies'}"
                     f" ({verdict_})")
