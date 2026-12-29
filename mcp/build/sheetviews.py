"""Views for a multi-view 3D model: find the front / side / back drawings on a concept or turnaround sheet by their
labels, or take separate pictures, and frame every view the same way for Pixal3D's multi-view rig.

The rig (ComfyUI's Pixal3DMultiViewConditioning) wants square views, the object about 1/1.1 of the frame at its
widest and the same scale in every view. Each view is cut from its own drawing, centred on its own bounding box (the
bounding box of a view is the 3D box seen from that side, so the centres line up) and scaled by one factor for all
views: the largest drawing spans 1/1.1 of the frame. BiRefNet then cuts each view out in ComfyUI.

How a drawing is cut (audit of 27 builds, B1 / B2):
  * the labels of a row are matched to the row's drawings as a set, one drawing per label, in left-to-right order
    (_assign), so a SIDE drawing is never taken by the BACK label;
  * "more than 30 levels from the panel colour" only finds the drawing (its box, its outline, "mask"); what is kept
    in the framed picture ("keep") is every pixel inside the drawing's convex hull, so a grey elephant's lit back on
    a grey panel stays. Other drawings, text and floor-shadow bands inside the hull are painted with the panel
    colour; everything outside the hull is too.

Pure numpy / OpenCV / PIL; text is read with the OCR the server already has (studio.ocr_lines)."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image

FRAME = 1024
PAD = 1.1                      # the rig's framing: the object spans 1/1.1 of the frame at its widest
DIFF = 30                      # a pixel this far (max over R, G, B) from the background colour is drawing
ORDER = ("front", "left", "back", "right")
FLOOR_THIN = 0.05              # a floor band or shadow is thinner than this share of the drawings' height ...
FLOOR_CHROMA = 16              # ... and a lighter or darker shade of the panel colour (R, G, B shift alike)
FLOOR_ZONE = 0.2               # a floor drawn behind a row of drawings begins in the lowest fifth of their height
FLOOR_MAX = 50                 # ... and is within this many levels of the panel colour
HULL_MARGIN = 0.05             # a part drawn in nearly the panel's colour may lie this far (share of the drawing's
WEAK = 8                       # longer side) outside the hull of what was found; it differs by this little
PIECE_NEAR = 0.03              # a loose piece beside a drawing belongs to it within this share of its longer side


import logging
_log = logging.getLogger("sheetviews")


def _background(a: np.ndarray) -> np.ndarray:
    border = np.concatenate([a[:6].reshape(-1, 3), a[-6:].reshape(-1, 3), a[:, :6].reshape(-1, 3), a[:, -6:].reshape(-1, 3)])
    return np.median(border, axis=0)


def _mask(a: np.ndarray, bg: np.ndarray) -> np.ndarray:
    return (np.abs(a.astype(np.int16) - bg.astype(np.int16)).max(axis=2) > DIFF)


def _fill(mask: np.ndarray) -> np.ndarray:
    """The mask with its holes filled (a light belly or a lens inside the outline stays part of the drawing)."""
    import cv2
    flood = np.pad(mask.astype(np.uint8), 1).copy()
    cv2.floodFill(flood, None, (0, 0), 2)      # the background reachable from outside the picture
    return flood[1:-1, 1:-1] != 2


_VIEW_WORDS = {"front": "front", "back": "back", "rear": "back", "left": "left", "right": "right", "side": "side",
               "profile": "side"}
_QUALIFIERS = {"view", "closed", "open", "north", "south", "east", "west", "intact", "broken"}


def _label_of(text: str) -> Optional[tuple]:
    """(view, name) for a view label: "FRONT", "SIDE VIEW" (also read as "SIDEVIEW"), "BACK (SOUTH) - CLOSED",
    "WALL PANEL (FRONT)" -> ("front", "wall panel"). Not "Front Leg (R)" or "(STOWED SIDE-LOOP)"."""
    t = text.lower().strip()
    m = re.fullmatch(r"(.*?)\s*\(\s*(front|back|rear|left|right|side|profile)\s*\)", t)
    if m and m.group(1) and len(m.group(1).split()) <= 4:
        return _VIEW_WORDS[m.group(2)], m.group(1).strip(" -:")
    plain = re.sub(r"\([^)]*\)", " ", t)
    words = re.findall(r"[a-z]+", plain)
    if not words:
        return None
    first = words[0]
    for vw in _VIEW_WORDS:                       # OCR glues "FRONTVIEW", "SIDEVIEW"
        if first == vw + "view":
            first, words = vw, [vw, "view"] + words[1:]
    if first in _VIEW_WORDS and all(w in _QUALIFIERS for w in words[1:]):
        return _VIEW_WORDS[first], ""
    return None


def _components(mask: np.ndarray, min_area: int):
    import cv2
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    comps = []
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        if area >= min_area:
            comps.append({"id": k, "x0": int(x), "y0": int(y), "x1": int(x + w), "y1": int(y + h), "area": int(area)})
    return lab, comps


def facing(mask: np.ndarray) -> tuple:
    """Which way a side view faces, from its outline: the head end (the top third's centre) against the whole
    drawing's box centre; a tail, cape or backpack trails behind. -> (faces_left, sure, why).

    Not sure when the outline has two separate high points, one in each half (a head at one end and a tall upright
    tail at the other): the top third is then the taller of the two, which may be the tail (brief MG-15: the skunk's
    upright tail was taken as its head end, the side drawing was used as the wrong side, and the build got a head at
    both ends). The caller then asks the vision model, or says to give side_view."""
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    top = ys < y0 + (y1 - y0) * 0.35
    left = float(xs[top].mean()) < (x0 + x1) / 2
    w, h = max(1, x1 - x0 + 1), max(1, y1 - y0 + 1)
    col_top = np.full(w, np.inf)                    # highest outline point of each column (smaller y is higher)
    np.minimum.at(col_top, xs - x0, ys - y0)
    hgt = np.where(np.isfinite(col_top), (h - col_top) / h, 0.0)      # height of each column, share of the drawing
    third = max(1, w // 3)
    lo_peak, hi_peak = float(hgt[:third].max()), float(hgt[-third:].max())
    mid_dip = float(hgt[third:-third].min()) if w > 2 * third else 1.0
    two = min(lo_peak, hi_peak) >= 0.6 and mid_dip < min(lo_peak, hi_peak) - 0.12
    if two:
        return left, False, ("the side drawing has a high point at each end (a head and an upright tail?), so which "
                             "end is the head is a guess")
    # second cue: the highest point sits over the middle of the body (a shell, a hump, a backpack) rather than at an
    # end, so the top third says little (BS-TORTOISE and EN-TURTLE face left; the shell's top made them "right")
    peak_x = float(np.argmax(hgt)) / w
    if 0.3 <= peak_x <= 0.7 and float(xs[top].std()) / w < 0.22:
        return left, False, ("the side drawing's highest part is over the middle of the body (a shell, hump or "
                             "pack), so which end is the head is a guess")
    return left, True, ""


def _faces_left(mask: np.ndarray) -> bool:
    return facing(mask)[0]


def mirrored(before, after) -> Optional[dict]:
    """Whether a redrawn side view came back facing the other way: its outline against the original's and the
    mirrored original's (both cropped to the drawing and scaled to one size). -> {"flipped", "same", "mirror"}
    (overlaps, 0-1), or None when either picture has no drawing. A pose fix changes the legs but keeps the head and
    tail ends, so the outline overlaps the original better than its mirror image unless it was turned round."""
    import cv2

    def norm(path):
        from texproject import _drawing_mask          # the same outline check_views and the paint step use
        m = _drawing_mask(np.asarray(Image.open(path).convert("RGB").resize((512, 512))))
        ys, xs = np.nonzero(m)
        if len(xs) < 50:
            return None
        c = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8)
        return cv2.resize(c, (160, 160), interpolation=cv2.INTER_AREA) > 0

    a, b = norm(before), norm(after)
    if a is None or b is None:
        return None
    iou = lambda p, q: float((p & q).sum()) / max(1.0, float((p | q).sum()))   # noqa: E731
    same, mirror = iou(a, b), iou(a[:, ::-1], b)
    return {"flipped": mirror > same + 0.06, "same": round(same, 3), "mirror": round(mirror, 3)}


def _local_bg(region: np.ndarray) -> np.ndarray:
    """The most common colour of a region (its panel's background), to the nearest 8 levels."""
    q = (region.reshape(-1, 3) // 8).astype(np.int32)
    keys = q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2]
    k = np.bincount(keys).argmax()
    sel = region.reshape(-1, 3)[keys == k]
    return np.median(sel, axis=0)


def _panel_edge(reg: np.ndarray, m: np.ndarray, side: str) -> Optional[int]:
    """Where the label's panel ends in a search area (m: the area's drawing mask): the first row past the label's
    drawing that is all one flat colour other than the background, right across the area, with background just before
    it (the top edge of the next panel). Not a flat strip the drawings stand on (a ground plate under a row of
    buildings: drawing right up to it, ENV-CASTLE), nor one before any drawing (a label set over a drawing's base), and
    rows like that at the label itself (a label set inside a band) are skipped. -> row index in reg, or None."""
    n, wd = m.shape[:2]
    if n < 12 or wd < 12:
        return None
    cnt = m.sum(axis=1)
    f = reg.astype(np.float32) * m[..., None]
    s1, s2 = f.sum(axis=1), (f * reg).sum(axis=1)
    c = np.maximum(cnt, 1)[:, None]
    mean = s1 / c
    std = np.sqrt(np.maximum(s2 / c - mean ** 2, 0)).mean(axis=1)
    band = (cnt >= 0.9 * wd) & (std < 15)
    step = 1 if side == "below" else -1
    lead, start = True, 0 if side == "below" else n - 1
    for i in range(0, n) if side == "below" else range(n - 1, -1, -1):
        if not band[i]:
            lead = False
            continue
        if lead:
            start = i + step
            continue
        # the rows just before it that hold only bits of the same flat colour (a rounded corner, a soft edge)
        # belong to the panel too
        j = i - step
        while 0 <= j < n and cnt[j] > 0 and std[j] < 15 and np.abs(mean[j] - mean[i]).max() < 20:
            i, j = j, j - step
        before = cnt[start:i] if side == "below" else cnt[i + 1:start + 1]     # the rows from the label to it
        drawn = bool(len(before)) and float(before.max()) >= 0.05 * wd
        if not drawn or not 0 <= j < n or float(cnt[j]) > 0.3 * wd:
            return None
        return i if side == "below" else i + 1
    return None


def _hull(mask: np.ndarray) -> np.ndarray:
    """The filled convex hull of a mask: the region a drawing owns (everything in it is kept when framing)."""
    import cv2
    pts = cv2.findNonZero(mask.astype(np.uint8))
    out = np.zeros(mask.shape, np.uint8)
    if pts is not None:
        cv2.fillConvexPoly(out, cv2.convexHull(pts), 1)
    return (out > 0) | mask.astype(bool)


def _lit(reg: np.ndarray, bg: np.ndarray, hull: np.ndarray, seed: np.ndarray) -> np.ndarray:
    """What a drawing owns just outside the hull of its outline: a part in nearly the panel's colour on the outline
    itself is not inside that hull (EN-ELEPHANT's side view: the lit top of the back lies over the line from the ear
    to the rump). Whatever differs at all from the panel colour (bg: one colour, or one per row) within HULL_MARGIN
    of the hull and touches it, but nothing beside or under the lowest fifth of the drawing (that is floor and
    shadow; lit parts are on top) and no thin strokes. Where the panel itself is uneven this is simply a rim of
    panel around the drawing; BiRefNet cuts it off later."""
    import cv2
    ys, xs = np.nonzero(seed)
    if len(xs) == 0:
        return np.zeros(seed.shape, dtype=bool)
    r = max(4, int(HULL_MARGIN * (max(ys.max() - ys.min(), xs.max() - xs.min()) + 1)))
    band = cv2.dilate(hull.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    band[ys.max() + 1 - int(FLOOR_ZONE * (ys.max() - ys.min() + 1)):] = False
    d = reg.astype(np.int16) - (bg[:, None, :] if bg.ndim == 2 else bg).astype(np.int16)
    weak = ((np.abs(d).max(axis=2) > WEAK) & band).astype(np.uint8)
    weak = cv2.morphologyEx(weak, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0       # not a panel line or a stroke
    _n, lab = cv2.connectedComponents((hull | weak).astype(np.uint8), connectivity=8)
    return np.isin(lab, np.unique(lab[hull])) & ~hull


def _stand(m: np.ndarray, side: str) -> Optional[tuple]:
    """(top, bottom) rows of the block of drawings nearest the label in a search area (m: its drawing mask; the
    label is under the area for side "above", over it for "below"), or None."""
    n, wd = m.shape[:2]
    occ = m.sum(axis=1) >= max(3, 0.02 * wd)
    order = range(n - 1, -1, -1) if side == "above" else range(n)
    first = last = None
    hole = 0
    for y in order:
        if occ[y]:
            first = y if first is None else first
            last, hole = y, 0
        elif first is not None:
            hole += 1
            if hole > max(6, 0.03 * n):
                break
    if first is None or abs(last - first) < 24:
        return None
    return min(first, last), max(first, last)


def _rows_bg(reg: np.ndarray, bg: np.ndarray, m: np.ndarray, side: str) -> Optional[np.ndarray]:
    """The backdrop colour of each row of a search area where the drawings stand on a drawn floor: a lighter or
    darker shade of the panel colour right across the area, beginning near their feet (EN-RSCOUT: against the one
    panel colour the floor was "drawing", joined the three views and brought a neighbour's muzzle and tail into
    them). Found in the lowest FLOOR_ZONE of the drawings and below; a row's backdrop is the commonest shade of the
    panel colour in it, when that covers a third of the row and is not the colour of something tall (a grey wall
    standing in those columns). -> one colour per row, or None when the panel is one colour all the way down."""
    n, wd = m.shape[:2]
    st = _stand(m, side)
    if st is None:
        return None
    top, bot = st
    d = reg.astype(np.int16) - bg.astype(np.int16)
    near = (np.abs(d).max(axis=2) <= FLOOR_MAX) & ((d.max(axis=2) - d.min(axis=2)) < FLOOR_CHROMA)
    zone = int(bot - FLOOR_ZONE * (bot - top))
    up = reg[max(0, zone - int(FLOOR_ZONE * (bot - top)))].astype(np.int16)       # a row well above the feet
    out = np.tile(bg.astype(np.float32), (n, 1))
    hit = False
    for y in range(zone, n) if side == "above" else range(zone, min(n, bot + int(0.1 * (bot - top)) + 1)):
        sel = near[y]
        if sel.sum() < 0.33 * wd:
            continue
        px = reg[y][sel]
        q = px.astype(np.int32).sum(axis=1) // 18                # brightness, in steps of 6 levels
        col = np.median(px[q == np.bincount(q).argmax()], axis=0)
        if np.abs(col - bg).max() < 8:
            continue
        same = np.abs(reg[y].astype(np.int16) - col.astype(np.int16)).max(axis=1) <= 12
        if same.sum() < 0.33 * wd or (np.abs(up[same] - col.astype(np.int16)).max(axis=1) <= 12).mean() > 0.5:
            continue
        out[y] = col
        hit = True
    if not hit:
        return None
    pad = np.pad(out, ((2, 2), (0, 0)), mode="edge")             # a stray row does not make a stripe
    return np.median(np.stack([pad[i:i + n] for i in range(5)]), axis=0).astype(np.float32)


def _floor(reg: np.ndarray, m: np.ndarray, bg: np.ndarray, side: str = "above") -> np.ndarray:
    """The shadow strips under the drawings in a search area (m: its drawing mask; bg: the panel colour, or one
    colour per row): a strip the drawings stand on, drawn as a darker or lighter shade of the panel colour. It joins
    the drawings of a row into one and widens their boxes. A strip pixel is thin (in no vertical run of drawing as
    long as FLOOR_THIN of the drawings' height), has nothing tall just under it (a hat brim has a face under it), is
    a shade of the panel colour (a rat's pink tail on the ground is not), and lies in a run at least three times as
    wide as that height; what is left of the strip between the feet (same rows, same colour) goes with it."""
    import cv2
    n, wd = m.shape[:2]
    none = np.zeros((n, wd), dtype=bool)
    st = _stand(m, side)
    if st is None:
        return none
    hh = max(4, int(FLOOR_THIN * (st[1] - st[0] + 1)))
    tall = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((hh, 1), np.uint8)) > 0
    d = reg.astype(np.int16) - (bg[:, None, :] if bg.ndim == 2 else bg).astype(np.int16)
    shade = (d.max(axis=2) - d.min(axis=2)) < FLOOR_CHROMA
    c = np.cumsum(tall, axis=0)
    under = c[np.minimum(np.arange(n) + 3 * hh, n - 1)] - c > 0        # something tall within 3 heights below
    thin = m & ~tall & shade & ~under
    band = cv2.morphologyEx(thin.astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, max(24, 3 * hh)), np.uint8)) > 0
    if not band.any():
        return none
    for y in np.nonzero(band.any(axis=1))[0]:
        col = np.median(reg[y][band[y]], axis=0)
        band[y] |= thin[y] & (np.abs(reg[y].astype(np.int16) - col.astype(np.int16)).max(axis=1) <= 16)
    return band


def _search(a: np.ndarray, text_mask: np.ndarray, lab: dict, reach: float, side: str, taken: list,
            span: Optional[float] = None, xf: float = 2.4, piece: float = 1.0) -> list:
    """The drawings on one side ("above" / "below") of a label, on its panel's own background: every drawing near its
    column, for _assign (a row of labels) or _drawing_at (one label) to pick from. Each: {"box", "gap", "side",
    "area", "incol", "win" (the search area), "seed" (the drawing's filled mask in it), "foreign" (the other drawings
    in it), "floor", "bg" (the panel colour), "level" (first row, each row's backdrop less the panel colour: a floor
    drawn behind the drawings, see _rows_bg; None without one)}."""
    import cv2
    h, w = a.shape[:2]
    lx0, lx1, ly0, ly1 = lab["x"], lab["x"] + lab["w"], lab["y"], lab["y"] + lab["h"]
    lcx = (lx0 + lx1) / 2
    base_span = min(h * 0.5, max(reach * 4.0, h * 0.16))         # how far from its label a drawing may start
    span = base_span if span is None else span
    y0, y1 = (max(0, int(ly0 - span)), int(ly0)) if side == "above" else (int(ly1), min(h, int(ly1 + span)))
    x0, x1 = max(0, int(lcx - reach * xf)), min(w, int(lcx + reach * xf))
    if y1 - y0 < 12 or x1 - x0 < 12:
        return []
    reg = a[y0:y1, x0:x1]
    bg = _local_bg(reg)
    m = _mask(reg, bg)
    edge = _panel_edge(reg, m, side)          # (a panel's header text is part of its band: not left out)
    m = m & ~text_mask[y0:y1, x0:x1]
    walled = False
    if edge is not None:
        # the label's own panel ends there: what lies past it is another panel (BS-BISONCHIEF: the turnaround's
        # hooves stand just over the next row of panels; joined to them, the drawings "ran out" of the search
        # area, the wider look took its background from those panels, and the BACK drawing came with half the
        # SIDE drawing)
        if side == "below":
            y1 = y0 + edge
        else:
            y0 = y0 + edge
            m = m[edge:]
        m = m[:y1 - y0]
        reg = a[y0:y1, x0:x1]
        walled = True
        if y1 - y0 < 12:
            return []
    rows = _rows_bg(reg, bg, m, side)         # a floor drawn behind the drawings is backdrop, not drawing ...
    if rows is not None:
        m = (np.abs(reg.astype(np.int16) - rows[:, None, :].astype(np.int16)).max(axis=2) > DIFF) & ~text_mask[y0:y1, x0:x1]
    floor = _floor(reg, m, bg if rows is None else rows, side)       # ... nor are the shadow strips (audit B2)
    m = m & ~floor
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))     # thin panel lines
    raw = m > 0
    k = max(3, int(reach / 18))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    min_area = max(40, int(reach * reach * 0.02))
    labels, comps = _components(m, min_area)
    # closing joins the pieces of a drawing, not two things standing side by side: where it bridged a gap that ran
    # from top to bottom between two big parts, the bridge is taken out again (BS-CAPO with its SIDE caption unread:
    # the labels are far apart, so the closing is coarse, and the back drawing came with the two head close-ups)
    split = False
    for c in comps:
        own = labels[c["y0"]:c["y1"], c["x0"]:c["x1"]] == c["id"]
        cols = (raw[c["y0"]:c["y1"], c["x0"]:c["x1"]] & own).sum(axis=0)
        total, run = float(cols.sum()), None
        for x in range(len(cols) + 1):
            if x < len(cols) and cols[x] == 0:
                run = x if run is None else run
            elif run is not None:
                if run > 0 and x < len(cols) and min(cols[:run].sum(), cols[x:].sum()) >= 0.2 * total:
                    m[c["y0"]:c["y1"], c["x0"] + run:c["x0"] + x][own[:, run:x]] = 0
                    split = True
                run = None
    if split:
        labels, comps = _components(m, min_area)
    nb = [q for q in (lab.get("nbr") or []) if abs(q - lcx) > lab["w"] * 0.5]

    def neck(cols, q, fallback):
        """Where joined drawings are thinnest between this label and the next one at q, when they clearly are thin
        there (they only touch through a shadow or a wing tip), else `fallback`. (EN-BAT: cut at a fixed distance,
        the SIDE view came with the tip of the BACK drawing's wing.)"""
        lo, hi = sorted((lcx + 0.25 * (q - lcx) - x0, lcx + 0.75 * (q - lcx) - x0))
        lo, hi = max(0, int(lo)), min(len(cols), int(hi) + 1)
        if hi - lo < 5:
            return fallback
        sm = np.convolve(cols, np.ones(5) / 5, mode="same")[lo:hi]
        if not (sm > 0).any() or sm.min() > 0.25 * np.median(sm[sm > 0]):
            return fallback
        best = np.nonzero(sm <= sm.min() + 1)[0]
        return x0 + lo + int(best[np.argmin(np.abs(best - ((lcx + q) / 2 - x0 - lo)))])

    wide = [c["id"] for c in comps if (c["x1"] - c["x0"]) > reach * 3.2]
    if wide:        # drawings touching across the row (a strip of wall tiers): cut at the label's column
        cut = np.isin(labels, wide)
        cols = cut.sum(axis=0)
        lo = max([neck(cols, q, lcx - reach * 1.05) for q in nb if q < lcx][-1:], default=lcx - reach * 1.05)
        hi = min([neck(cols, q, lcx + reach * 1.05) for q in nb if q > lcx][:1], default=lcx + reach * 1.05)
        col = np.zeros(m.shape, dtype=bool)
        col[:, max(0, int(lo) - x0):max(0, int(hi) - x0)] = True
        m = (m.astype(bool) & ~(cut & ~col)).astype(np.uint8)
        labels, comps = _components(m, min_area)
        # a panel's header bar cut to the column is a flat strip, not a drawing
        comps = [c for c in comps if not (cut[labels == c["id"]].any() and (c["y1"] - c["y0"]) < 0.4 * (c["x1"] - c["x0"]))]
    spans = [c["id"] for c in comps if any(x0 + c["x0"] + 4 < q < x0 + c["x1"] - 4 for q in nb)]
    if spans:       # drawings standing close (or joined by a shadow) reach over the next label's column: one
        # drawing per label, cut half way to each neighbour (MG-17: the censer's front and side became one
        # picture with two lanterns, built as two), or where they are thinnest
        cut = np.isin(labels, spans)
        cols = cut.sum(axis=0)
        lo = max([neck(cols, q, (lcx + q) / 2) for q in nb if q < lcx], default=-1e9)
        hi = min([neck(cols, q, (lcx + q) / 2) for q in nb if q > lcx], default=1e9)
        col = np.zeros(m.shape, dtype=bool)
        col[:, max(0, int(lo) - x0):max(0, int(hi) - x0)] = True
        m = (m.astype(bool) & ~(cut & ~col)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        labels, comps = _components(m, min_area)
    far = ly0 if side == "above" else h - ly1
    near = []
    for c in comps:
        ccx = x0 + (c["x0"] + c["x1"]) / 2
        gap = (ly0 - (y0 + c["y1"])) if side == "above" else ((y0 + c["y0"]) - ly1)
        # in its column: centred near the label, or (a caption set at the drawing's corner, BS-BISONCHIEF's
        # SIDE over the left end of a long side view) over the drawing and nearer this label than any other
        corner = (x0 + c["x0"] < lx1 and x0 + c["x1"] > lx0
                  and all(abs(ccx - q) > abs(ccx - lcx) for q in (lab.get("nbr") or [])))
        incol = abs(ccx - lcx) <= reach or corner
        # beside its column but with the label at (or just off) one of its ends: only a row of labels read as a set
        # can tell whose it is (BS-CAPO: every caption at its drawing's top-left corner)
        off = max(0.0, x0 + c["x0"] - lcx, lcx - (x0 + c["x1"]))
        if not (incol or off <= max(lab["w"], 0.5 * reach)) or gap > base_span * 0.3 or gap < -lab["h"]:
            continue                         # not in its column, or too far
        cw, ch = c["x1"] - c["x0"], c["y1"] - c["y0"]
        if ch < 10 or ch < 0.15 * cw:
            continue                         # a rule or a strip, not a drawing
        if float(reg[labels == c["id"]].std(axis=0).mean()) < 10:
            continue                         # one flat colour: a bar or a panel, not a drawing
        box = (x0 + c["x0"], y0 + c["y0"], x0 + c["x1"], y0 + c["y1"])
        if any(_overlap(box, t) > 0.5 for t in taken):
            continue
        near.append((c, gap, incol))
    if not near:
        return []
    big = max((t for t in near if t[2]), key=lambda t: t[0]["area"], default=None)
    if big is not None:
        c = big[0]
        if not walled and span < far - 4 and ((side == "above" and c["y0"] <= 1) or (side == "below" and c["y1"] >= y1 - y0 - 1)):
            # the drawing runs out of the search area (a tall staff or halberd: MG-16, the Regulator's Reach was
            # built from its shaft alone): look again over the whole height on that side
            return _search(a, text_mask, lab, reach, side, taken, far, xf, piece)
        if ((c["x0"] <= 0 and x0 > 0) or (c["x1"] >= x1 - x0 and x1 < w)) and xf < 12:
            return _search(a, text_mask, lab, reach, side, taken, span, xf * 1.8, piece)      # ... or its sides
    out = []
    for c, gap, incol in near:
        if (c["x0"] <= 0 and x0 > 0) or (c["x1"] >= x1 - x0 and x1 < w):
            continue                         # cut off by the search area's edge: a piece of a neighbour (audit B2)
        # pieces mostly inside its box belong to it (a crown, a tail tip, a held prop) ...
        cw, ch = c["x1"] - c["x0"], c["y1"] - c["y0"]
        mx, my = cw * 0.06, ch * 0.06
        bb = (c["x0"] - mx, c["y0"] - my, c["x1"] + mx, c["y1"] + my)
        ids, dist = [c["id"]], None
        for o in comps:
            if o is c or o["area"] >= c["area"] or _overlap((o["x0"], o["y0"], o["x1"], o["y1"]), bb) < 0.6:
                continue
            sel = labels == o["id"]
            sticks = o["x0"] < c["x0"] - 1 or o["x1"] > c["x1"] + 1
            px = reg[sel].astype(np.float32)
            dm = px.mean(axis=0) - bg
            plain = float(px.std(axis=0).mean()) < 10 and float(dm.max() - dm.min()) < FLOOR_CHROMA
            if sticks or plain or o["area"] > piece * c["area"]:
                # ... but not one that widens the box, or a plain patch in the panel's own shade, unless it sits
                # right at the drawing (EN-MOLE: the edge of the grey size-reference figure came into the back view);
                # nor, for a panel (piece < 1), a big one that does not touch it: a second drawing in its box
                # (EN-HAWK: a small back view under the spread wing)
                if dist is None:
                    dist = cv2.distanceTransform((labels != c["id"]).astype(np.uint8), cv2.DIST_L2, 3)
                gap_o = float(dist[sel].min())
                if (sticks or plain) and gap_o > max(6.0, PIECE_NEAR * max(cw, ch)):
                    continue
                if o["area"] > piece * c["area"] and gap_o > 3:
                    continue
            ids.append(o["id"])
        seed = _fill(np.isin(labels, ids))
        ys, xs = np.nonzero(seed)
        box = (x0 + int(xs.min()), y0 + int(ys.min()), x0 + int(xs.max()) + 1, y0 + int(ys.max()) + 1)
        foreign = np.isin(labels, [o["id"] for o in comps if o["id"] not in ids]) & ~seed
        out.append({"box": box, "gap": max(0, gap), "side": side, "area": c["area"], "incol": incol,
                    "score": c["area"] / (1.0 + max(0, gap) / max(8.0, lab["h"] * 3)),
                    "win": (x0, y0, x1, y1), "seed": seed, "foreign": foreign, "floor": floor, "bg": bg,
                    "level": None if rows is None else (y0, rows - bg.astype(np.float32))})
    return [_over_label(c, a, text_mask) for c in out]


BESIDE = 0.25           # a drawing beside its label may reach this share of its height above the label's lower edge


def _over_label(c: dict, a: np.ndarray, text_mask: np.ndarray) -> dict:
    """A drawing found under a label begins at the label's lower edge. Where the label stands beside it (BS-BISONCHIEF: FRONT in
    the corner, the lawn chair as high as the word) its top was cut off flat: what goes on upwards from it is added (5.68.4).
    Left as it is when that is wider than the drawing or does not end within BESIDE: a header or another panel."""
    import cv2
    x0, y0, x1, y1 = c["win"]
    seed = c["seed"]
    if c["side"] != "below" or not seed[:2].any():
        return c
    b = c["box"]
    up = min(y0, int(BESIDE * (b[3] - b[1])))
    if up < 3:
        return c
    more = _mask(a[y0 - up:y0, x0:x1], c["bg"]) & ~text_mask[y0 - up:y0, x0:x1]
    more = cv2.morphologyEx(more.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    _n, lab = cv2.connectedComponents(np.vstack([more, seed]).astype(np.uint8), connectivity=8)
    grown = np.isin(lab, np.setdiff1d(np.unique(lab[up:][seed]), [0]))
    ys, xs = np.nonzero(grown[:up])
    side = 0.06 * (b[2] - b[0])
    if not len(ys) or ys.min() <= 1 or x0 + xs.min() < b[0] - side or x0 + xs.max() + 1 > b[2] + side:
        return c
    grown = _fill(grown)
    ys, xs = np.nonzero(grown)
    pad = ((up, 0), (0, 0))
    level = c["level"]
    if level is not None:
        level = (y0 - up, np.pad(level[1], pad, mode="edge"))
    return dict(c, seed=grown, win=(x0, y0 - up, x1, y1), level=level,
                box=(x0 + int(xs.min()), y0 - up + int(ys.min()), x0 + int(xs.max()) + 1, y0 - up + int(ys.max()) + 1),
                foreign=np.pad(c["foreign"], pad) & ~grown, floor=np.pad(c["floor"], pad) & ~grown)


def _cut(cand: dict, a: np.ndarray, text_mask: np.ndarray, others: Optional[np.ndarray] = None) -> tuple:
    """(mask, keep) of a found drawing, in sheet coordinates. mask is its outline (what differs from the panel
    colour, holes filled). keep is what stays in its framed picture: every pixel inside its convex hull, so parts
    drawn in nearly the panel's colour are not erased (audit B2: the elephant's back, the raccoon's torso), and what
    touches the hull from outside (_lit), without the text, the floor band and whatever is nearer to another drawing
    (`others`: the sheet's other found drawings) than to this one."""
    import cv2
    shape = a.shape[:2]
    x0, y0, x1, y1 = cand["win"]
    seed = cand["seed"]
    foreign = cand["foreign"]
    if others is not None:
        foreign = foreign | (others[y0:y1, x0:x1] & ~seed)
    hull = _hull(seed)
    rows = None if cand["level"] is None else cand["level"][1] + cand["bg"].astype(np.float32)
    keep = (hull | _lit(a[y0:y1, x0:x1], cand["bg"] if rows is None else rows, hull, seed))
    keep &= ~text_mask[y0:y1, x0:x1] & ~cand["floor"]
    if foreign.any():
        mine = cv2.distanceTransform((~seed).astype(np.uint8), cv2.DIST_L2, 3)
        theirs = cv2.distanceTransform((~foreign).astype(np.uint8), cv2.DIST_L2, 3)
        keep &= (mine <= theirs) & (theirs > 3)
    keep |= seed
    mask = np.zeros(shape, dtype=bool)
    mask[y0:y1, x0:x1] = seed
    full = np.zeros(shape, dtype=bool)
    full[y0:y1, x0:x1] = keep
    return mask, full


def _around(a: np.ndarray, keep: np.ndarray, bg: np.ndarray, level=None) -> Optional[np.ndarray]:
    """The panel colour right around a drawing: the median of the panel in a ring just outside its hull (a panel is
    rarely one colour from end to end; painted with the colour of its far end, the hull shows as a patch). bg: the
    panel colour of the search area, to tell panel from other drawings in the ring. None when there is too little."""
    import cv2
    ys, xs = np.nonzero(keep)
    if len(xs) == 0:
        return None
    r = max(6, int(0.05 * max(ys.max() - ys.min(), xs.max() - xs.min())))
    y0, y1 = max(0, ys.min() - r), min(a.shape[0], ys.max() + 1 + r)
    x0, x1 = max(0, xs.min() - r), min(a.shape[1], xs.max() + 1 + r)
    k = keep[y0:y1, x0:x1].astype(np.uint8)
    ring = (cv2.dilate(k, np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0) & ~(cv2.dilate(k, np.ones((5, 5), np.uint8)) > 0)
    px = a[y0:y1, x0:x1].astype(np.float32)
    if level is not None:
        r0, offs = level
        lo, hi = max(y0, r0), min(y1, r0 + len(offs))
        if hi > lo:
            px[lo - y0:hi - y0] -= offs[lo - r0:hi - r0][:, None, :]
    ring &= np.abs(px - np.asarray(bg, dtype=np.float32)).max(axis=2) <= DIFF
    if ring.sum() < 200:
        return None
    return np.median(px[ring], axis=0)


def _drawing_at(a: np.ndarray, text_mask: np.ndarray, lab: dict, reach: float, taken: list,
                sides: tuple = ("above", "below"), piece: float = 1.0):
    """The drawing one label names: the biggest drawing just above or just below it, in its column, on its panel's
    own background. Returns (outline mask in sheet coordinates, box, gap, side, keep mask, panel colour, level) or
    None.
    (A row of view labels is read as a set instead: _assign.)"""
    best = None
    for side in sides:
        cands = [c for c in _search(a, text_mask, lab, reach, side, taken, piece=piece) if c["incol"]]
        if not cands:
            continue
        c = max(cands, key=lambda c: c["area"])
        if best is None or c["score"] > best["score"]:
            best = c
    if best is None:
        return None
    mask, keep = _cut(best, a, text_mask)
    return mask, best["box"], best["gap"], best["side"], keep, best["bg"], best["level"]


def _assign(items: list, cands: list) -> dict:
    """One drawing per label, in left-to-right order (audit B1). items: the labels of a row, sorted by x; cands[i]:
    the drawings _search found for items[i]. Labels caption their drawings the same way along a row: centred under
    or over them, or all at the same corner (BS-CAPO: at the top-left, where the SIDE drawing's centre is nearer the
    BACK label than its own, so BACK took the SIDE drawing and the real back was never used). Both readings are
    tried; the one that gives most labels a drawing wins, then the one whose labels sit closest to where that
    reading puts them. No drawing serves two labels and the order never crosses. -> {index in items: candidate}."""
    draws: list = []                     # the row's distinct drawings (the same one is found from several labels)
    for i in range(len(items)):
        for c in cands[i]:
            d = next((d for d in draws if _overlap(d["box"], c["box"]) > 0.6 and _overlap(c["box"], d["box"]) > 0.6), None)
            if d is None:
                d = {"box": c["box"], "by": {}}
                draws.append(d)
            if i not in d["by"] or c["area"] > d["by"][i]["area"]:
                d["by"][i] = c
    draws.sort(key=lambda d: (d["box"][0] + d["box"][2]) / 2)
    n, k = len(items), len(draws)
    if not n or not k:
        return {}
    top = [max((c["area"] for c in cands[i]), default=1) for i in range(n)]

    def cost(i, j, how):
        c = draws[j]["by"].get(i)
        if c is None:
            return None
        lb, b = items[i], c["box"]
        off = abs(b[0] - lb["x"]) if how == "corner" else abs((b[0] + b[2]) / 2 - (lb["x"] + lb["w"] / 2))
        # a small drawing beside a big one (an accessory) and a far one are less likely the label's
        return off + 0.35 * lb.get("reach", lb["w"]) * (1 - c["area"] / top[i]) + 0.5 * c["gap"]

    best = None
    for how in ("centre", "corner"):
        # f[i][j]: (labels matched, -cost, pairs) using the first i labels and the first j drawings
        f = [[(0, 0.0, ())] * (k + 1) for _ in range(n + 1)]
        for i in range(1, n + 1):
            for j in range(1, k + 1):
                opts = [f[i - 1][j], f[i][j - 1]]
                cc = cost(i - 1, j - 1, how)
                if cc is not None:
                    p = f[i - 1][j - 1]
                    opts.append((p[0] + 1, p[1] - cc, p[2] + ((i - 1, j - 1),)))
                f[i][j] = max(opts, key=lambda t: (t[0], t[1]))
        got = f[n][k]
        if best is None or (got[0], got[1]) > (best[0], best[1]):
            best = got
    return {i: draws[j]["by"][i] for i, j in best[2]}


def _overlap(b: tuple, o: tuple) -> float:
    """The share of box b inside box o."""
    ix = max(0.0, min(b[2], o[2]) - max(b[0], o[0]))
    iy = max(0.0, min(b[3], o[3]) - max(b[1], o[1]))
    area = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / area


_CACHE: dict = {}


def read_sheet(path: str, ocr: Optional[Callable] = None) -> dict:
    """Every object drawn with views on the sheet: "objects": [{"title", "views": {view: [{"mask" (its outline),
    "box", "text", "keep" (what stays in its framed picture), "bg", "level"}]}, "area"}], plus the other labelled
    drawings (a single picture each: modules, accessories; "singles"), for picking one by its label, "lines" (all
    the text read), "text_mask" and "image". Kept for a few minutes, so object="all" reads a sheet once."""
    import time
    key = (str(path), Path(path).stat().st_mtime, ocr is not None)
    hit = _CACHE.get(key)
    if hit and time.time() - hit[0] < 600:
        return hit[1]
    sheet = _read_sheet(path, ocr)
    _CACHE.clear()
    _CACHE[key] = (time.time(), sheet)
    return sheet


def _plate(a: np.ndarray, ln: dict, text_mask: np.ndarray) -> None:
    """A caption printed on a plate (EN-MOLE: FRONT in a dark box right under the feet) is text all over: the plate's
    corners beside the words were taken into the drawing over it as two bars. Adds the plate to text_mask: the flat
    colour around the words, when it ends on at least two sides within a few text heights (the panel itself goes on
    in all directions)."""
    import cv2
    h, w = a.shape[:2]
    lh = max(6, int(ln["h"]))
    g = int(ln["h"] * 0.25) + 2
    x0, y0 = max(0, int(ln["x"]) - g), max(0, int(ln["y"]) - g)
    x1, y1 = min(w, int(ln["x"] + ln["w"]) + g), min(h, int(ln["y"] + ln["h"]) + g)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return
    ty0, ty1 = int(ln["y"]) + 2, max(int(ln["y"]) + 3, int(ln["y"] + ln["h"]) - 2)
    ring = np.concatenate([a[ty0:ty1, max(0, x0 - 3):x0].reshape(-1, 3), a[ty0:ty1, x1:x1 + 3].reshape(-1, 3)])
    if len(ring) < 12 or float(ring.std(axis=0).mean()) > 10:      # what the words stand on, at their two ends
        return
    col = np.median(ring, axis=0)
    rx0, ry0 = max(0, x0 - 3 * lh), max(0, y0 - int(1.5 * lh))
    rx1, ry1 = min(w, x1 + 3 * lh), min(h, y1 + int(1.5 * lh))
    same = np.abs(a[ry0:ry1, rx0:rx1].astype(np.int16) - col.astype(np.int16)).max(axis=2) <= 14
    same[y0 - ry0:y1 - ry0, x0 - rx0:x1 - rx0] = True            # the words' own box joins the plate around them
    _n, lab = cv2.connectedComponents(same.astype(np.uint8), connectivity=4)
    plate = lab == lab[(ty0 + ty1) // 2 - ry0, x0 - rx0]
    open_sides = int(plate[0].any()) + int(plate[-1].any()) + int(plate[:, 0].any()) + int(plate[:, -1].any())
    if open_sides > 2:
        return
    plate = cv2.dilate(plate.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    text_mask[ry0:ry1, rx0:rx1] |= plate


ALIKE = 0.1             # one side of a label row holds the turnaround when its drawings' heights are this much more alike


def _read_sheet(path: str, ocr: Optional[Callable] = None) -> dict:
    a = np.asarray(Image.open(path).convert("RGB"))
    h, w = a.shape[:2]
    lines = ocr(path) if ocr else []
    # OCR also "reads" drawings: a door's Z braces came back as 'IZSI' in a box over the whole gate (round 19), which
    # then masked the gate out. Only confident lines of ordinary text height count as text.
    if lines:
        hs = sorted(ln["h"] for ln in lines)
        med = hs[len(hs) // 2]
        lines = [ln for ln in lines if ln.get("score", 1.0) >= 0.8 or (ln["h"] <= 1.6 * med and len(ln["text"]) >= 6)]
        lines = [ln for ln in lines if ln["h"] <= max(3.0 * med, 40) or ln.get("score", 1.0) >= 0.9]
    text_mask = np.zeros((h, w), dtype=bool)
    for ln in lines:
        g = int(ln["h"] * 0.25) + 2
        text_mask[max(0, int(ln["y"]) - g):int(ln["y"] + ln["h"]) + g, max(0, int(ln["x"]) - g):int(ln["x"] + ln["w"]) + g] = True
    for ln in lines:
        _plate(a, ln, text_mask)
    labels = []
    for ln in lines:
        lv = _label_of(ln["text"])
        if lv:
            labels.append(dict(ln, view=lv[0], name=lv[1]))
    # rows of labels, then objects: a new object starts at each FRONT
    labels.sort(key=lambda l: l["y"])
    rows: list = []
    for lb in labels:
        cy = lb["y"] + lb["h"] / 2
        row = next((r for r in rows if abs(r["cy"] - cy) < max(lb["h"], r["h"]) * 0.9), None)
        if row is None:
            rows.append({"cy": cy, "h": lb["h"], "items": [lb]})
        else:
            row["items"].append(lb)
    sets = []
    for row in rows:
        items = sorted(row["items"], key=lambda l: l["x"])
        xs = [l["x"] + l["w"] / 2 for l in items]
        cur = None
        for i, lb in enumerate(items):
            gaps = [abs(xs[i] - xs[j]) for j in (i - 1, i + 1) if 0 <= j < len(items)]
            lb["reach"] = max(lb["w"] * 0.9, min(gaps) / 2 if gaps else w * 0.16)
            lb["nbr"] = [xs[j] for j in range(len(items)) if j != i]      # the other labels' columns in the row
            if lb["view"] == "front":
                cur = {"labels": [lb], "name": lb["name"], "row": rows.index(row) + 1}
                sets.append(cur)
            elif cur is not None and lb["view"] not in [x["view"] for x in cur["labels"] if x["view"] != "side"]:
                cur["labels"].append(lb)
    # a row of labels captions its drawings on one side: the side where most of them have a drawing close by
    # (round 18 sheets: turnaround labels sit under the drawings, prop-panel labels over them)
    for row in rows:
        votes = {"above": 0, "below": 0}
        near = {"above": [], "below": []}
        for lb in row["items"]:             # each label votes for the side whose drawing is closer
            gaps = {}
            for sd in ("above", "below"):
                got = _drawing_at(a, text_mask, lb, lb.get("reach", w * 0.16), [], (sd,))
                if got and got[2] <= lb["h"] * 3:
                    gaps[sd] = got[2]
                    near[sd].append(got[1])
            if gaps:
                votes[min(gaps, key=gaps.get)] += 1
        row["vote"] = votes
        row["pref"] = "below" if votes["below"] > votes["above"] else "above"
        # 5.68.3: the labels disagree and both sides have a drawing for each: a turnaround is one figure drawn equally tall.
        # BS-BARONESS's attack poses start right under her FRONT / SIDE / BACK labels, and she was built from those
        if min(votes.values()) and len(row["items"]) >= 3 and all(len(b) == len(row["items"]) for b in near.values()):
            alike = {sd: min(b[3] - b[1] for b in bs) / max(1, max(b[3] - b[1] for b in bs)) for sd, bs in near.items()}
            if abs(alike["above"] - alike["below"]) >= ALIKE:
                row["pref"] = max(alike, key=alike.get)
        _log.debug("row at y=%d: %s -> %s", row["cy"], votes, row["pref"])
    # one sheet captions its rows the same way: a row that disagrees with all the others (2 or more) is read like them
    # (round 19: the walls sheet's third tier, whose labels sit just above the modular-parts row, took those drawings)
    prefs = [r["pref"] for r in rows if sum(r["vote"].values())]
    for row in rows:
        others = [p for r, p in zip([r for r in rows if sum(r["vote"].values())], prefs) if r is not row]
        if len(others) >= 2 and len(set(others)) == 1 and row["pref"] != others[0]:
            row["pref"] = others[0]
        pref = row["pref"]
        strong = row["vote"][pref] >= 3 and row["vote"]["below" if pref == "above" else "above"] * 3 <= row["vote"][pref]
        for lb in row["items"]:
            # a clear caption side: never take a drawing from the other side (that is the next row's drawing)
            lb["sides"] = (pref,) if strong else (pref, "below" if pref == "above" else "above")
    # each row's labels get their drawings together: one drawing per label, in left-to-right order (_assign)
    taken: list = []
    found: dict = {}                              # id(label) -> the drawing _search found for it
    for row in rows:
        items = sorted(row["items"], key=lambda l: l["x"] + l["w"] / 2)
        for turn in (0, 1):                       # the row's caption side first, then (when allowed) the other
            todo = [lb for lb in items if id(lb) not in found and len(lb["sides"]) > turn]
            if not todo:
                break
            cands = [_search(a, text_mask, lb, lb["reach"], lb["sides"][turn], taken) for lb in todo]
            for i, c in sorted(_assign(todo, cands).items()):
                found[id(todo[i])] = c
                taken.append(c["box"])
    everything = np.zeros((h, w), dtype=bool)     # every drawing a label got: none of it goes into another's view
    for c in found.values():
        x0, y0, x1, y1 = c["win"]
        everything[y0:y1, x0:x1] |= c["seed"]
    objects = []
    for st in sets:
        views: dict = {}
        for lb in st["labels"]:
            c = found.get(id(lb))
            if c is None:
                continue
            m, keep = _cut(c, a, text_mask, everything)
            views.setdefault(lb["view"], []).append({"mask": m, "box": c["box"], "text": lb["text"], "keep": keep,
                                                     "bg": c["bg"], "level": c["level"]})
        if "front" not in views:
            continue
        top = min(v["box"][1] for vs in views.values() for v in vs)
        x0 = min(v["box"][0] for vs in views.values() for v in vs)
        x1 = max(v["box"][2] for vs in views.values() for v in vs)
        title = st["name"]
        # 5.68.3: every line printed over one of the drawings: a sheet has a name, a subtitle and an id, and the title is only one
        over = [ln["text"] for ln in lines if not _label_of(ln["text"]) and len(re.findall(r"[A-Za-z]", ln["text"])) >= 3
                and any(ln["x"] < v["box"][2] and ln["x"] + ln["w"] > v["box"][0]
                        and ln["y"] + ln["h"] <= v["box"][1] + max(4, 0.5 * ln["h"]) for vs in views.values() for v in vs)]
        if not title:                             # the nearest heading above the drawings
            heads = [ln for ln in lines if not _label_of(ln["text"]) and ln["y"] + ln["h"] <= top + 4
                     and ln["x"] < x1 and ln["x"] + ln["w"] > x0 and len(re.findall(r"[A-Za-z]", ln["text"])) >= 3
                     and not ln["text"].strip().startswith(("(", "（"))
                     and sum(ch.isupper() for ch in ln["text"]) >= sum(ch.islower() for ch in ln["text"])]
            if not heads:                         # 5.68.3: over its own drawing, beside a taller one (the Matriarch's ears)
                for ln in lines:
                    under = [v["box"][1] for vs in views.values() for v in vs
                             if ln["x"] < v["box"][2] and ln["x"] + ln["w"] > v["box"][0]]
                    if under and ln["y"] + ln["h"] <= min(under) + max(4, 0.5 * ln["h"]) and not _label_of(ln["text"]) \
                            and len(re.findall(r"[A-Za-z]", ln["text"])) >= 3 and ln["text"].isupper():
                        heads.append(ln)
            if heads:
                title = max(heads, key=lambda ln: ln["y"])["text"]
        area = sum(int(v["mask"].sum()) for vs in views.values() for v in vs)
        objects.append({"title": (title or "").strip(), "views": views, "area": area, "row": st.get("row"),
                        "top": top, "over": over})
    for o in objects:                             # only at the top of the sheet: further down they are captions of the row above
        first = o["top"] <= min(q["top"] for q in objects) + 0.05 * h
        o["names"] = o.pop("over") if first else []
    if not labels:                                # no FRONT / SIDE / BACK anywhere: group the drawings by look (MG-10)
        objects = _unlabelled(a, text_mask)
    singles = []
    for ln in lines:                              # any other label names one drawing (a module, an accessory)
        if _label_of(ln["text"]) or len(re.findall(r"[A-Za-z]", ln["text"])) < 3:
            continue
        singles.append(ln)
    return {"image": a, "objects": objects, "singles": singles, "text_mask": text_mask, "lines": lines}


UNL_MIN = 0.004          # an unlabelled drawing covers at least this share of the sheet
UNL_PAIR = 0.72          # front and back outlines (one mirrored) overlap at least this much


def _norm_mask(m: np.ndarray, size: int = 256) -> np.ndarray:
    """A drawing's mask scaled to a fixed height, centred on its box, in a size x size*2 canvas."""
    import cv2
    ys, xs = np.nonzero(m)
    crop = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8)
    h, w = crop.shape
    sc = size * 0.9 / h
    r = cv2.resize(crop, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_NEAREST)[:, :size * 2]
    c = np.zeros((size, size * 2), np.uint8)
    y0, x0 = (size - r.shape[0]) // 2, (size * 2 - r.shape[1]) // 2
    c[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    return c > 0


def _iou(p: np.ndarray, q: np.ndarray) -> float:
    u = np.logical_or(p, q).sum()
    return float(np.logical_and(p, q).sum() / u) if u else 0.0


def _face_score(a: np.ndarray, m: np.ndarray) -> float:
    """How much a drawing looks like it shows a face: dark features (eyes, nose, mouth, a mask) and edge detail in
    the top 45 % of the figure. Checked on 11 labelled sheets: the front scores higher than the back on all 11."""
    import cv2
    ys, xs = np.nonzero(m)
    y0, y1 = ys.min(), ys.max()
    head = np.zeros_like(m)
    head[y0:y0 + int(0.45 * (y1 - y0))] = True
    head &= m
    if not head.any():
        return 0.0
    g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    dark = float(((g < 60) & head).sum() / head.sum())
    edges = float((cv2.Canny(g, 60, 140) > 0)[head].mean())
    return 4 * dark + edges


BACK_MIRROR = 0.5        # a back whose outline overlaps the mirrored front's by less than this mirrors nothing of it
BACK_LOOSE = 0.72        # ... and under this it is doubted when it also shows a face or is lopsided like a side view
BACK_FACE = 0.85         # a face: its face score is at least this share of the front's
BACK_LOPSIDED = 0.25     # lopsided: its own left-right symmetry is this much under the front's


def back_doubt(a: np.ndarray, front: np.ndarray, back: np.ndarray) -> str:
    """Why a drawing read as a character's BACK may not be one (audit B1: BS-CAPO's SIDE drawing was built as its
    back), or "". Seen straight from behind, a character's outline mirrors the front's, is as symmetric as the
    front's and shows no face. For the notes: the drawing is still used, the caller decides.
    On the 27 audited sheets this doubts none of the 27 real backs and 24 of the 27 side drawings put in the back's
    place (not a tortoise, an elephant and a mole, whose side outlines are near enough to their fronts')."""
    fs, bs = _face_score(a, front), _face_score(a, back)
    nf, nb = _norm_mask(front), _norm_mask(back)
    mirror = _iou(nf, nb[:, ::-1])
    lop = _iou(nf, nf[:, ::-1]) - _iou(nb, nb[:, ::-1])
    face = fs > 0 and bs >= BACK_FACE * fs
    if mirror >= BACK_LOOSE or (mirror >= BACK_MIRROR and not face and lop < BACK_LOPSIDED):
        return ""
    signs = [f"its outline mirrors little of the front's (overlap {mirror:.0%})"]
    if face:
        signs.append(f"it shows as much face-like detail as the front (face score {bs:.2f}, the front's {fs:.2f})")
    if lop >= BACK_LOPSIDED:
        signs.append("it is lopsided where the front is symmetric, like a side or three-quarter drawing")
    return ("the drawing read as the BACK may not show the back: " + "; ".join(signs)
            + ". Check views_png; skip_views=[\"back\"] builds without it, views={...} gives the right drawing")


def _own(mask: np.ndarray, foreign: np.ndarray, text_mask: Optional[np.ndarray] = None,
         a: Optional[np.ndarray] = None, bg: Optional[np.ndarray] = None) -> np.ndarray:
    """What is kept of a drawing when it is framed: every pixel inside its convex hull (parts drawn in nearly the
    background's colour stay) and, given the picture `a` and its background colour, what touches the hull from
    outside (_lit); without text and whatever is nearer to another drawing (`foreign`) than to it."""
    import cv2
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return mask.astype(bool)
    r = int(HULL_MARGIN * max(ys.max() - ys.min(), xs.max() - xs.min())) + 6
    y0, y1 = max(0, ys.min() - r), min(mask.shape[0], ys.max() + 1 + r)
    x0, x1 = max(0, xs.min() - r), min(mask.shape[1], xs.max() + 1 + r)
    seed = mask[y0:y1, x0:x1].astype(bool)
    keep = _hull(seed)
    if a is not None and bg is not None:
        keep |= _lit(a[y0:y1, x0:x1], np.asarray(bg), keep, seed)
    if text_mask is not None:
        keep &= ~text_mask[y0:y1, x0:x1]
    other = foreign[y0:y1, x0:x1] & ~seed
    if other.any():
        mine = cv2.distanceTransform((~seed).astype(np.uint8), cv2.DIST_L2, 3)
        theirs = cv2.distanceTransform((~other).astype(np.uint8), cv2.DIST_L2, 3)
        keep &= (mine <= theirs) & (theirs > 3)
    full = np.zeros(mask.shape, dtype=bool)
    full[y0:y1, x0:x1] = keep | seed
    return full


def _unlabelled(a: np.ndarray, text_mask: np.ndarray) -> list:
    """Objects on a sheet without view labels (BS-BARONESS concept_v1): the big drawings, grouped by row, size and
    colour (one character's turnaround), then named by shape: the two outlines that mirror each other best are the
    front and the back (the one with a face is the front), the rest a side view. A lone drawing is a front."""
    import cv2
    h, w = a.shape[:2]
    m = _mask(a, _background(a)) & ~text_mask
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    k = max(3, w // 200)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    labels, comps = _components(m, int(h * w * UNL_MIN * 0.1))
    if not comps:
        return []
    top = max(c["area"] for c in comps)
    big = [c for c in comps if c["area"] >= 0.25 * top and (c["y1"] - c["y0"]) >= 0.12 * h]
    draws = []
    for c in big:                                # small pieces inside a drawing's box belong to it (a held prop)
        mx, my = (c["x1"] - c["x0"]) * 0.08, (c["y1"] - c["y0"]) * 0.08
        bb = (c["x0"] - mx, c["y0"] - my, c["x1"] + mx, c["y1"] + my)
        ids = [c["id"]] + [o["id"] for o in comps if o not in big and _overlap((o["x0"], o["y0"], o["x1"], o["y1"]), bb) >= 0.6]
        mk = _fill(np.isin(labels, ids))
        ys, xs = np.nonzero(mk)
        box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        hist = cv2.calcHist([cv2.cvtColor(a, cv2.COLOR_RGB2HSV)], [0, 1], mk.astype(np.uint8), [18, 8], [0, 180, 0, 256])
        draws.append({"mask": mk, "box": box, "hist": cv2.normalize(hist, None).flatten(), "area": int(mk.sum())})
    # rows of drawings of one character: overlapping heights, similar size and colours
    draws.sort(key=lambda d: d["box"][0])
    groups: list = []
    for d in sorted(draws, key=lambda d: -d["area"]):
        hd = d["box"][3] - d["box"][1]
        cy = (d["box"][1] + d["box"][3]) / 2
        for g in groups:
            r = g[0]
            hr = r["box"][3] - r["box"][1]
            if (abs(cy - (r["box"][1] + r["box"][3]) / 2) < 0.5 * hr and 0.75 <= hd / hr <= 1.33
                    and cv2.compareHist(r["hist"], d["hist"], cv2.HISTCMP_CORREL) >= 0.5 and len(g) < 4):
                g.append(d)
                break
        else:
            groups.append([d])
    objects = []
    for g in sorted(groups, key=lambda g: (-len(g), -sum(d["area"] for d in g))):
        g = sorted(g, key=lambda d: d["box"][0])
        nm = [_norm_mask(d["mask"]) for d in g]
        views: dict = {}
        if len(g) == 1:
            views["front"] = g[0]
        else:
            pairs = sorted(((_iou(nm[i], nm[j][:, ::-1]), i, j) for i in range(len(g)) for j in range(i + 1, len(g))),
                           reverse=True)
            best, i, j = pairs[0]
            selfsym = [_iou(n, n[:, ::-1]) for n in nm]
            if len(g) == 2 and not (best >= UNL_PAIR and min(selfsym) >= 0.7):
                f = int(np.argmax(selfsym))         # two drawings that don't mirror: a front and a side
                views["front"], views["side"] = g[f], g[1 - f]
            else:
                fi, bi = (i, j) if _face_score(a, g[i]["mask"]) >= _face_score(a, g[j]["mask"]) else (j, i)
                views["front"], views["back"] = g[fi], g[bi]
                rest = [g[k] for k in range(len(g)) if k not in (i, j)]
                if rest:
                    views["side"] = rest[0]
                if len(rest) > 1:
                    views["side2"] = rest[1]
        out = {}
        for v, d in views.items():
            name = "side" if v.startswith("side") else v
            out.setdefault(name, []).append({"mask": d["mask"], "box": d["box"], "text": f"{name} (unlabelled)",
                                             "keep": _own(d["mask"], m.astype(bool) & ~d["mask"], text_mask, a,
                                                          _background(a))})
        objects.append({"title": "", "views": out, "area": sum(d["area"] for d in g), "row": None, "unlabelled": True})
        _log.info("unlabelled sheet: a group of %d drawing(s) -> %s", len(g),
                  {v: [x["box"] for x in vs] for v, vs in out.items()})
    return objects


def _views_of(obj: dict, side_view: str, notes: list) -> dict:
    out: dict = {}
    for view in ("front", "left", "right", "back", "side"):
        for v in obj["views"].get(view, []):
            name = view
            if view == "side":
                sure, why = True, ""
                if side_view == "auto":
                    faces_left, sure, why = facing(v["mask"])
                else:
                    faces_left = side_view == "faces_left"
                # a side drawing facing the picture's left shows the character's left side (the rig's "left" view)
                name = "left" if faces_left else "right"
                if name in out:
                    name = "right" if name == "left" else "left"
                if name in out:
                    continue
                notes.append(f"the {v['text'].strip().upper()} drawing faces the picture's "
                             f"{'left' if faces_left else 'right'}{'' if side_view == 'auto' else ' (as given)'}, so "
                             f"it is used as the character's {name} side"
                             + (f"; pass side_view=\"{'faces_right' if faces_left else 'faces_left'}\" if it faces "
                                "the other way" if side_view == "auto" else ""))
                if not sure:
                    notes.append(f"FACING UNSURE ({name}): {why}")
            if name not in out:
                out[name] = v
    return out


def _match(text: str, query: str) -> float:
    a, b = re.sub(r"[^a-z0-9]+", "", query.lower()), re.sub(r"[^a-z0-9]+", "", text.lower())
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if a in b or b in a:
        return 0.9 * min(len(a), len(b)) / max(len(a), len(b)) + 0.1
    import difflib
    return difflib.SequenceMatcher(a=a, b=b).ratio() * 0.8


_DETAIL = re.compile(r"(?i)(detail|views?\b|close|grip|pose|equip|fit|r15|context|reference|breakdown|exploded|held|"
                     r"action|clearance|parts?\b|underside|alternate|angle|hand|use)")
_STOP = {"the", "a", "an", "of", "row", "character", "object", "view", "views", "sheet", "concept", "unscaled", "ref",
         "and", "with", "mg531", "v1", "v2", "v3"}


def _words(t: str) -> set:
    return {w for w in re.findall(r"[a-z0-9]+", (t or "").lower()) if len(w) >= 3 and w not in _STOP}


def _word_match(title: str, q: str) -> float:
    """Shared words between a title and what was asked, as a share of the title's words (MG-10: "ROVING RANDY
    (character row)" asked, the sheet says "ROVING")."""
    tw, qw = _words(title), _words(q)
    return len(tw & qw) / len(tw) if tw and qw and tw & qw else 0.0


def find_views(path: str, side_view: str = "auto", ocr: Optional[Callable] = None, obj: Optional[str] = None,
               skip: tuple = (), hint: Optional[str] = None, character: Optional[bool] = None):
    """(views {front/left/back/right: {"mask", "box", "keep", "bg", "level"}}, notes, the object list) for one
    object on the sheet: the only one, the biggest when it clearly dominates (a character beside small accessory
    views), or the one `obj` names (its number, or words of its title or of a single drawing's label).
    character: the subject is a character or creature, so its BACK drawing is checked against the front (a note
    starting "BACK UNSURE:" when it may not show the back, see back_doubt); None: checked unless `obj` picks one
    object of several (a prop sheet)."""
    sh = read_sheet(path, ocr)
    objects = sh["objects"]
    many_rows = len({o.get("row") for o in objects}) > 1
    listing = [f"{i + 1}: {o['title'] or 'untitled'} ("
               + (f"row {o['row']}; " if many_rows and o.get("row") else "")
               + f"{', '.join(v for v in ('front', 'side', 'left', 'right', 'back') if v in o['views'])})"
               for i, o in enumerate(objects)]
    notes: list = []
    pick = None
    if obj not in (None, ""):
        q = str(obj).strip()
        if q.isdigit() and 1 <= int(q) <= len(objects):
            pick = objects[int(q) - 1]
        else:
            scored = sorted(((max(_match(o["title"], q), 0.9 * _word_match(o["title"], q)), i)
                             for i, o in enumerate(objects)), reverse=True)
            if scored and scored[0][0] >= 0.6:
                same = [i for sc, i in scored if sc >= scored[0][0] - 0.02]
                if len(same) > 1:                # e.g. "gate closed" on every tier of a walls sheet
                    raise ValueError(f"{len(same)} objects on the sheet match {q!r}: "
                                     + "; ".join(listing[i] for i in sorted(same))
                                     + ". Pass object= with the number of the one you want")
                pick = objects[scored[0][1]]
            else:                                # a single labelled drawing: a module, an accessory
                cands = sorted(((_match(ln["text"], q), k) for k, ln in enumerate(sh["singles"])), reverse=True)
                # 5.68.3: "DIGBY" is the one object titled with that word, not the drawing labelled DIG
                named = [o for o in objects if _words(q) and any(_words(q) <= _words(t) for t in
                                                                 [o["title"], *o.get("names", [])])]
                if len(named) == 1:
                    pick = named[0]
                elif cands and cands[0][0] >= 0.6:
                    ln = sh["singles"][cands[0][1]]
                    lb = dict(ln, reach=max(ln["w"] * 0.9, a_w(sh) * 0.08))
                    # the drawing nearest the label: a caption sits just under its drawing, a section title just
                    # over it (round 19: "FULL TANK WARHAMMER" took the big body drawing above it, not the hammer)
                    found = [g for g in (_drawing_at(sh["image"], sh["text_mask"], lb, lb["reach"], [], (sd,))
                                         for sd in ("above", "below")) if g]
                    got = min(found, key=lambda g: g[2]) if found else None
                    if len(found) == 2 and abs(found[0][2] - found[1][2]) <= ln["h"]:
                        got = max(found, key=lambda g: int(g[0].sum()))
                    # 5.68.3: a heading over an object's own drawing names that object: BS-MATRIARCH, asked for by the name
                    # printed on her sheet, was built from her front alone, and the side of her head was made up
                    # (only a heading in line with the drawing's top: a caption beside one part names that part)
                    pick = next((o for o in objects if got and "names" in o for vs in o["views"].values() for v in vs
                                 if ln["y"] + ln["h"] / 2 < v["box"][1] + 0.25 * (v["box"][3] - v["box"][1])
                                 and _overlap(got[1], v["box"]) > 0.6 and _overlap(v["box"], got[1]) > 0.6), None)
                    if got and pick is None:
                        notes.append(f"one drawing used: the one labelled {ln['text'].strip()!r} (no views, so the "
                                     "model is built from this one picture)")
                        return {"front": {"mask": got[0], "box": got[1], "keep": got[4], "bg": got[5],
                                          "level": got[6]}}, notes, listing
                if pick is None:
                    raise ValueError(f"nothing on the sheet is labelled {q!r}. "
                                     + ("Objects with views: " + "; ".join(listing) if listing else "No views were found."))
    elif not objects:
        raise ValueError("no views found on the sheet: label the drawings FRONT, SIDE and BACK, give the views "
                         "separately (views={\"front\": ..., \"left\": ..., \"back\": ...}), or name one labelled "
                         "drawing with object=")
    elif len(objects) == 1:
        pick = objects[0]
    else:
        big = sorted(objects, key=lambda o: -o["area"])
        top = min((o.get("row") or 0) for o in objects)
        hw = _words(hint or "") | _words(Path(path).stem.replace("_", " "))
        # the other objects are close-ups of the same item (an "item views (detailed)" row, a "held pose" row, a row
        # titled with the item's own name): the big top-row drawing is the item (MG-10: five gear sheets refused)
        details = all(_DETAIL.search(o["title"] or "") or (hw and _words(o["title"]) and _words(o["title"]) <= hw)
                      for o in big[1:])
        if big[0]["area"] >= 2.5 * big[1]["area"]:
            pick = big[0]
            notes.append("the sheet also has views of: " + "; ".join(l for o, l in zip(objects, listing) if o is not pick)
                         + " (pass object= with a number or name for one of them)")
        elif details and (big[0].get("row") or 0) == top and len(big[0]["views"]) >= max(len(o["views"]) for o in big):
            pick = big[0]
            notes.append(f"the sheet's other views look like close-ups of the same item ("
                         + "; ".join(l for o, l in zip(objects, listing) if o is not pick)
                         + f"), so the big top-row drawings ({pick['title'] or 'untitled'}) were used; pass object= "
                         "with a number for another")
        else:
            raise ValueError("this sheet shows several objects with views; pass object= with a number or name, or "
                             "object=\"all\" for one model each: " + "; ".join(listing))
    if pick.get("unlabelled"):
        notes.append("the sheet has no FRONT / SIDE / BACK labels: its drawings were grouped by look and size, and "
                     "named by shape (the two outlines that mirror each other are the front and the back, the one "
                     "with a face is the front). Check views_png; give the views separately if they are wrong")
    views = _views_of(pick, side_view, notes)
    if (character if character is not None else obj in (None, "")) and "back" in views and "front" in views:
        why = back_doubt(sh["image"], views["front"]["mask"], views["back"]["mask"])
        if why:
            notes.append("BACK UNSURE: " + why)
    dropped = [v for v in list(views) if v != "front" and (v in skip or ("side" in skip and v in ("left", "right")))]
    for v in dropped:
        views.pop(v)
    notes.insert(0, f"views read from the sheet for {pick['title'] or 'the object'}: "
                    + ", ".join(v for v in ORDER if v in views)
                    + (f" (left out as asked: {', '.join(dropped)})" if dropped else ""))
    return views, notes, listing


def _label_match(text: str, pattern: str) -> float:
    """How well a label on the sheet fits a caller's pattern ("wings spread", "idle"), 0-1. A qualifier in brackets
    does not count against it and OCR that joins words is read as well: "WINGS SPREAD (CONSTRUCTION VIEW)",
    "WINGSSPREAD'(CONSTRUCTIONVIEW)" -> 1.0; "IDLE / PERCH", "IDLE(NEUTRAL)" -> 0.9+; "PERCH (IDLE)" (the pattern
    in the brackets) -> 0.8; "WINGS (FULL SPREAD - CONSTRUCTION)" (its words in order, others between) -> 0.7. A
    long line that only happens to hold the words (a sentence of the description) counts for less."""
    def norm(t):
        return re.sub(r"[^a-z0-9]+", "", t.lower())
    low = text.lower()
    full, head, pat = norm(low), norm(re.split(r"[(\[（{]", low, maxsplit=1)[0]), norm(pattern)
    words = re.findall(r"[a-z0-9]+", pattern.lower())
    if not pat or not full:
        return 0.0
    if head == pat:
        score = 1.0
    elif head.startswith(pat) or head.endswith(pat):
        score = 0.9
    elif pat in head:
        score = 0.85
    elif pat in full:
        score = 0.8
    else:
        pos, ok = 0, len(words) > 1
        for wd in words:
            i = full.find(wd, pos)
            if i < 0:
                ok = False
                break
            pos = i + len(wd)
        if ok:
            score = 0.7
        else:
            import difflib
            r = difflib.SequenceMatcher(a=pat, b=head).ratio()          # a letter misread
            score = 0.75 * r if r >= 0.85 else 0.0
    if 0 < score < 1 and not re.search(r"(?<![a-z0-9])" + r"[^a-z0-9]*".join(map(re.escape, words)) + r"(?![a-z0-9])", low):
        # the words run together (OCR), or the pattern is a piece of a longer word ("idle" in "BRIDLE")
        score = 0.0 if pat in head and len(head) - len(pat) < 3 else score - 0.05
    if len(full) > 3 * len(pat) + 24:
        score *= 0.5
    return max(0.0, score)


def find_panels(path: str, wanted, ocr: Optional[Callable] = None) -> dict:
    """Other labelled drawings on a sheet, by their labels: a bird's "WINGS SPREAD (CONSTRUCTION VIEW)" panel (the
    bird from the front with its wings fully open, which the FRONT / SIDE / BACK drawings do not show), an "IDLE
    (NEUTRAL)" three-quarter drawing.
    wanted: a label pattern, a list of them, or {name: pattern or [patterns]}; see _label_match for what fits.
    -> {name (or the pattern): {"text": the label as read, "label": its box (x, y, w, h), "match": 0-1, "side":
    "above" / "below" (where the drawing is from the label), "box", "mask", "keep", "bg", "level" (the drawing, cut
    like a view: see _cut), "image": the sheet}} for the patterns that were found; frame_one frames one.
    The drawing is the biggest one right under or over the label, in its column: under it for a panel's title, over
    it for a caption. Not one with other text between it and the label (that text is its caption), and not, over
    the label, one of the sheet's FRONT / SIDE / BACK drawings (a title set right under the turnaround row). A
    second drawing standing loose in its box is left out. Of several labels fitting a pattern the best fit wins,
    then the bigger drawing."""
    sh = read_sheet(path, ocr)
    a, text_mask = sh["image"], sh["text_mask"]
    if isinstance(wanted, str):
        wanted = [wanted]
    asks = ({k: ([v] if isinstance(v, str) else list(v)) for k, v in wanted.items()} if isinstance(wanted, dict)
            else {p: [p] for p in wanted})
    taken = [v["box"] for o in sh["objects"] for vs in o["views"].values() for v in vs]
    out: dict = {}
    for name, pats in asks.items():
        best = None
        for ln in sh.get("lines") or []:
            sc = max((_label_match(ln["text"], p) for p in pats), default=0.0)
            if sc < 0.6:
                continue
            lb = dict(ln, reach=max(ln["w"] * 0.9, a_w(sh) * 0.08))
            found = []
            for sd in ("below", "above"):
                g = _drawing_at(a, text_mask, lb, lb["reach"], taken if sd == "above" else [], (sd,), piece=0.15)
                if not g:
                    continue
                b = g[1]
                y0, y1 = (b[3], ln["y"]) if sd == "above" else (ln["y"] + ln["h"], b[1])
                between = [o for o in sh.get("lines") or [] if o is not ln and o["y"] >= y0 - 2
                           and o["y"] + o["h"] <= y1 + 2 and o["x"] < b[2] and o["x"] + o["w"] > b[0]]
                if not between:
                    found.append(g)
            if not found:
                continue
            got = min(found, key=lambda g: g[2])              # the nearer side; the bigger drawing when both are close
            if len(found) == 2 and abs(found[0][2] - found[1][2]) <= ln["h"]:
                got = max(found, key=lambda g: int(g[0].sum()))
            rank = (round(sc, 2), int(got[0].sum()))
            if best is None or rank > best[0]:
                best = (rank, ln, got, sc)
        if best is not None:
            _r, ln, got, sc = best
            out[name] = {"text": ln["text"], "label": (ln["x"], ln["y"], ln["w"], ln["h"]), "match": round(sc, 2),
                         "side": got[3], "box": got[1], "mask": got[0], "keep": got[4], "bg": got[5],
                         "level": got[6], "image": a}
    return out


def a_w(sh: dict) -> int:
    return sh["image"].shape[1]


def list_objects(path: str, ocr: Optional[Callable] = None) -> list:
    return [o["title"] or f"object {i + 1}" for i, o in enumerate(read_sheet(path, ocr)["objects"])]


_SOURCES: dict = {}          # framed picture -> what it was cut from (for reframe), the last few dozen


def _parts(t) -> tuple:
    """(image, outline mask, box, keep mask or None, panel colour or None, level or None) of one entry of
    frame_views' `images`: a tuple (image, mask, box[, keep[, bg[, level]]]) or a dict with those keys (what
    find_views and find_panels return, with "image" added)."""
    if isinstance(t, dict):
        a, m, b, keep, bg, level = t["image"], t["mask"], t["box"], t.get("keep"), t.get("bg"), t.get("level")
    else:
        a, m, b, keep, bg, level = (tuple(t) + (None, None, None))[:6]
    return a, m, tuple(int(v) for v in b), keep, bg, level


ROUND_TOL = 0.015        # a round outline's points lie this near one ellipse (share of its longer axis) ...
ROUND_SHARE = 0.6        # ... in at least this share of the directions round its centre
ROUND_OUT = 0.03         # and at most this share of the drawing lies outside it


def round_outline(m: np.ndarray) -> Optional[np.ndarray]:
    """5.66.1: the full disc of a round drawing whose outline has gaps, else None. Where a lit metal rim has the panel's
    own grey the outline is not found: GEAR-X-PALADIN-SHIELD's rim was cut away along a chord, in the front and the back
    drawing, before any 3D step saw it, and the model has the same torn rim. m: the outline mask."""
    import cv2
    cs, _h = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    pts = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
    if len(pts) < 100:
        return None
    sel = cv2.convexHull(pts).reshape(-1, 2)      # gaps and notches lie inside the hull: start from its corners
    lim, fit = 0.06, None
    for _ in range(12):
        if len(sel) < 8:
            return None
        (cx, cy), (d1, d2), ang = fit = cv2.fitEllipse(sel)
        if not (d1 > 20 and d2 > 20 and np.isfinite([cx, cy, d1, d2, ang]).all()):
            return None
        th = np.deg2rad(ang)
        q = (pts - (cx, cy)) @ np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], dtype=np.float32)
        off = (np.hypot(q[:, 0] / (d1 / 2), q[:, 1] / (d2 / 2)) - 1) * min(d1, d2) / max(d1, d2)
        near = np.abs(off) <= max(lim, ROUND_TOL)
        sel, lim = pts[near], lim * 0.7
    if min(d1, d2) < 0.5 * max(d1, d2):
        return None
    turn = np.arctan2(q[near, 1] / d2, q[near, 0] / d1)
    share = len(np.unique(((turn + np.pi) / (2 * np.pi) * 72).astype(int) % 72)) / 72
    disc = np.zeros(m.shape, np.uint8)
    cv2.ellipse(disc, fit, 1, -1)
    disc = disc > 0
    if share < ROUND_SHARE or (m & ~disc).sum() > ROUND_OUT * max(1, m.sum()):
        return None
    lost = disc & ~m & ~(cv2.erode(disc.astype(np.uint8), np.ones((5, 5), np.uint8)) == 0)
    if lost.sum() <= 0.002 * disc.sum():
        return None
    # a handle or a stud outside the disc stays; scraps of panel and the thin shadow under it go
    k = max(3, int(0.025 * max(d1, d2)))
    solid = cv2.morphologyEx((m & ~disc).astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8)) > 0
    return disc | solid


def _frame(parts: dict, out: dict, scales: Optional[dict] = None, info: Optional[dict] = None) -> dict:
    """Frame each view of `parts` ({view: _parts tuple}) into the square picture out[view]. One scale for all the
    views given (the longest box side of these views spans 1/1.1 of the frame), times each view's own factor in
    `scales`; each centred on its own box. Inside its `keep` region the picture is the sheet as drawn; everything
    else is painted with the panel colour."""
    import cv2
    fac = {v: float((scales or {}).get(v) or 1.0) for v in parts}
    longest = max(max(p[2][2] - p[2][0], p[2][3] - p[2][1]) * fac[v] for v, p in parts.items())
    scale = FRAME / PAD / longest                          # frame pixels per source pixel of a view with factor 1
    paths = {}
    for view, (a, m, b, keep, bg, level) in parts.items():
        side = FRAME / (scale * fac[view])                 # the square window in source pixels
        if bg is None:
            px, py = int((b[2] - b[0]) * 0.15) + 4, int((b[3] - b[1]) * 0.15) + 4      # its own panel's background
            bg = _local_bg(a[max(0, b[1] - py):b[3] + py, max(0, b[0] - px):b[2] + px])
        if keep is None:
            keep = _own(m, np.zeros(m.shape, dtype=bool), None, a, _background(a) if bg is None else np.asarray(bg))
        near = _around(a, keep, bg, level)
        bg = np.asarray(bg if near is None else near)
        disc = round_outline(m)
        if disc is not None:
            # the whole disc as the sheet draws it, on a colour its rim does not have (the rim vanished because the
            # panel has that colour, and the background removal would lose it again)
            keep = disc
            bg = np.array([255.0] * 3 if float(np.mean(bg)) < 215 else [110.0] * 3)
        rim = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0 if disc is None else disc
        clean = np.where((keep | rim)[..., None], a, bg.astype(a.dtype))
        if level is not None:
            # a floor drawn behind the drawing: inside the hull, what is not outline is brought to the panel colour
            # row by row (the backdrop's shade taken off), so no patch of floor stays under the body
            r0, offs = level
            rows = slice(r0, r0 + len(offs))
            sub = clean[rows].astype(np.float32)
            sel = (keep & ~rim)[rows]
            sub[sel] -= np.broadcast_to(offs[:, None, :], sub.shape)[sel]
            clean[rows] = np.clip(sub + 0.5, 0, 255).astype(a.dtype)
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        x0, y0 = cx - side / 2, cy - side / 2
        # the window may run past the picture: paste into a background-coloured canvas first
        pad = int(np.ceil(side)) + 2
        canvas = np.empty((a.shape[0] + 2 * pad, a.shape[1] + 2 * pad, 3), dtype=a.dtype)
        canvas[:] = bg.astype(a.dtype)
        canvas[pad:pad + a.shape[0], pad:pad + a.shape[1]] = clean
        crop = Image.fromarray(canvas).crop((int(round(x0 + pad)), int(round(y0 + pad)),
                                             int(round(x0 + pad + side)), int(round(y0 + pad + side))))
        p = Path(out[view])
        crop.resize((FRAME, FRAME), Image.LANCZOS).save(p)
        paths[view] = str(p)
        _SOURCES.pop(str(p), None)
        _SOURCES[str(p)] = {"image": a, "mask": m, "box": b, "keep": keep, "bg": bg, "level": level,
                            "factor": fac[view]}
        if info is not None:
            # a sheet pixel (x, y) is at ((x - x0) * scale, (y - y0) * scale) in the framed picture
            info[view] = {"scale": FRAME / side, "x0": x0, "y0": y0, "side": side, "box": b, "factor": fac[view]}
    while len(_SOURCES) > 48:
        _SOURCES.pop(next(iter(_SOURCES)))
    return paths


def frame_views(images: dict, dest: Path, stem: str, scales: Optional[dict] = None,
                info: Optional[dict] = None) -> dict:
    """{view: (RGB array, mask, box[, keep[, panel colour]])} -> {view: path of the framed 1024 square PNG}: one scale
    for all views, each centred on its own box. What is kept of each picture is its `keep` region (the drawing's
    hull, see _cut; the hull of `mask` when not given); the rest is painted with the panel colour.
    scales: {view: factor} makes a view that much bigger (> 1) or smaller than the sheet draws it (check_views'
    suggestion); the common scale is then set from the scaled sizes. info: a dict to fill with each view's
    {"scale", "x0", "y0", "side", "box", "factor"} (where the sheet's pixels went)."""
    return _frame({v: _parts(t) for v, t in images.items()}, {v: Path(dest) / f"{stem}_{v}.png" for v in images},
                  scales, info)


def reframe(framed: dict, scales: Optional[dict] = None, dest: Optional[Path] = None, stem: Optional[str] = None,
            info: Optional[dict] = None) -> dict:
    """Frame the views that are still in use once more (audit B6): {view: framed picture} as from_sheet /
    from_pictures / frame_views returned it, without the views that were left out since. The common scale is set
    from these views only (EN-SQUIRREL: with its side, the longest, left out, the front and back filled 70 % of the
    frame), and `scales` ({view: factor}, relative to how each is framed now: check_views' report["scale"]) is
    applied. Each view is cut again from its sheet or picture, not from the framed copy; the keys may have been
    renamed (a side swapped from left to right), the pictures are found by their paths. Written over the same files,
    or to dest / f"{stem}_{view}.png" when given. -> {view: path}."""
    parts, fac = {}, {}
    for v, p in framed.items():
        src = _SOURCES.get(str(Path(p)))
        if src is not None:
            parts[v] = (src["image"], src["mask"], src["box"], src["keep"], src["bg"], src["level"])
            fac[v] = src["factor"]
        else:                                # framed by another process: from the framed picture itself
            a = np.asarray(Image.open(p).convert("RGB"))
            m = _picture_mask(a)
            if m is None:
                raise ValueError(f"{v}: nothing found in {p}")
            ys, xs = np.nonzero(m)
            parts[v] = (a, m, (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1),
                        np.ones(m.shape, dtype=bool), _background(a), None)
            fac[v] = 1.0
        fac[v] *= float((scales or {}).get(v) or 1.0)
    out = {v: (Path(dest) if dest else Path(p).parent) / (f"{stem}_{v}.png" if stem else Path(p).name)
           for v, p in framed.items()}
    return _frame(parts, out, fac, info)


def frame_one(image, dest: Path, stem: str, info: Optional[dict] = None) -> str:
    """One drawing framed square the way frame_views frames a view (the drawing spans 1/1.1 of a 1024 frame at its
    widest, centred on its box, its hull kept, the rest in the panel colour) -> the path dest / f"{stem}.png".
    image: a panel from find_panels (or any dict with "image", "mask", "box" and optionally "keep", "bg"), or a
    picture (path or RGB array) of one drawing on a plain background."""
    if isinstance(image, dict):
        part = _parts(image)
    else:
        a = image if isinstance(image, np.ndarray) else np.asarray(Image.open(image).convert("RGB"))
        m = _picture_mask(a)
        if m is None:
            raise ValueError("nothing found on a plain background")
        ys, xs = np.nonzero(m)
        part = (a, m, (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1), None, None, None)
    sub: dict = {}
    path = _frame({"one": part}, {"one": Path(dest) / f"{stem}.png"}, None, sub)["one"]
    if info is not None:
        info.update(sub["one"])
    return path


def from_sheet(path: str, dest: Path, stem: str, side_view: str = "auto", ocr: Optional[Callable] = None,
               obj: Optional[str] = None, skip: tuple = (), hint: Optional[str] = None,
               scales: Optional[dict] = None, info: Optional[dict] = None, character: Optional[bool] = None):
    """The views of one object on a sheet, framed -> ({view: path}, notes). scales / info: see frame_views;
    character: see find_views."""
    a = np.asarray(Image.open(path).convert("RGB"))
    views, notes, _ = find_views(path, side_view, ocr, obj, skip, hint, character)
    return frame_views({v: dict(d, image=a) for v, d in views.items()}, dest, stem, scales, info), notes


def _picture_mask(a: np.ndarray) -> Optional[np.ndarray]:
    """The drawing in a picture of one drawing on a plain background (its outline, holes filled), or None."""
    import cv2
    m = _mask(a, _background(a))
    k = max(3, a.shape[1] // 160)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    lab, comps = _components(m, int(a.shape[0] * a.shape[1] * 0.002))
    if not comps:
        return None
    return _fill(np.isin(lab, [c["id"] for c in comps]))


def from_pictures(pictures: dict, dest: Path, stem: str, info: Optional[dict] = None):
    """Separate pictures, one per view (each one drawing on a plain background)."""
    images = {}
    for view, path in pictures.items():
        a = np.asarray(Image.open(path).convert("RGB"))
        m = _picture_mask(a)
        if m is None:
            raise ValueError(f"views.{view}: nothing found on a plain background")
        ys, xs = np.nonzero(m)
        images[view] = (a, m, (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    # separate pictures share no scale (a drawn front can fill its picture, a side photo half of its own): seen
    # straight on, every view of one subject is equally tall, so each is scaled to the front's height (round 4:
    # a drawn front and a side picture came out 22 % apart, the side was left out, and the model got a second head)
    ref_h = images["front"][2][3] - images["front"][2][1] if "front" in images else None
    scales = None
    if ref_h and len(images) > 1:
        scales = {view: ref_h / max(1, b[3] - b[1]) for view, (_a, _m, b) in images.items()}
        scales = {view: (1.0 if abs(f - 1) < 0.01 else f) for view, f in scales.items()}
    return frame_views(images, dest, stem, scales, info), [f"views given: {', '.join(v for v in ORDER if v in pictures)}"
                                                           + ("; each scaled to the front's height (separate pictures "
                                                              "share no scale)" if ref_h and len(images) > 1 else "")]


CHECK_WIDE = 1.12        # back view wider than the front (for its height) by more than this: a part swings out
CHECK_SIDE = 0.12        # a rigid object's side view whose height differs from the front's by more than this: tipped
CHECK_POSE = 0.30        # a character's side view this much taller or shorter than the front: another pose
CHECK_SCALE = 0.03       # a view's height within this of the front's needs no scaling
CHECK_NARROW = 0.82      # back narrower than the front by more than this: a part sticks out sideways in the front only
CHECK_TILT = 0.03        # a rigid object's back whose top edge slopes by more than this (share of its height) from
                         # one end to the other is drawn in perspective (the front's slopes < 0.015)


def _top_tilt(m: np.ndarray) -> float:
    """How much the top edge drops from the left end to the right end (median of the outer 12 % of columns), as a
    share of the drawing's height: ~0 for a flat front or back view, clearly non-zero in perspective."""
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return 0.0
    x0, x1 = xs.min(), xs.max()
    w = x1 - x0
    h = max(1, int(np.ptp(ys)))

    def top(a, b):
        t = [np.nonzero(m[:, c])[0].min() for c in range(int(x0 + a * w), int(x0 + b * w) + 1) if m[:, c].any()]
        return float(np.median(t)) if t else 0.0
    return (top(0.88, 1.0) - top(0.0, 0.12)) / h


def _ref_height(m: np.ndarray, hf: float) -> tuple:
    """The height of a side view to hold against the front's height hf (both in pixels of the same scale): its whole
    height, or, when its outline has a high point at each end (a head and a raised tail, see facing), the lower of
    the two when that is nearer the front's height: a tail raised over the head in the side drawing only does not
    make the body bigger. -> (height, what it is)."""
    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    w, h = max(1, x1 - x0 + 1), max(1, y1 - y0 + 1)
    col_top = np.full(w, np.inf)
    np.minimum.at(col_top, xs - x0, ys - y0)
    hgt = np.where(np.isfinite(col_top), h - col_top, 0.0)
    third = max(1, w // 3)
    lo, hi = float(hgt[:third].max()), float(hgt[-third:].max())
    dip = float(hgt[third:-third].min()) if w > 2 * third else h
    low = min(lo, hi)
    if low >= 0.6 * h and dip < low - 0.12 * h and low < 0.97 * h and abs(low - hf) < abs(h - hf):
        return low, "its lower end, the higher end being a raised tail or the like"
    return float(h), "its whole height"


def check_views(framed: dict, rigid: bool = False, same_scale: bool = True, report: Optional[dict] = None) -> tuple:
    """Drawings that disagree with the front make doubled parts (two tails) or shards. Orthographic front and back
    views of one object have mirror-image outlines and every view has the same height (frame_views keeps one scale),
    so these tests on the framed views:
      * the back is wider than the front for its height by > 12 %: something (a tail, a cape) swings out to one
        side in the back drawing only -> leave the back out;
      * characters: the back is narrower than the front by > 18 %: something sticks out sideways in the front drawing
        only (a tail drawn at one side, centred in the back) -> leave the back out (the front and side agree);
      * rigid objects (one picked from a sheet of several props): a back whose top edge slopes from one end to the
        other (> 3 % of its height) while the front's is level is a perspective drawing -> leave the back out.
        (A back that only leaves out some parts, like the mirror's planters, is kept.)
      * a side view's height against the front's (sheets only: separate pictures are scaled to the front's height,
        same_scale=False). Rigid objects: more than 12 % off is drawn tipped or opened -> leave that side out.
        Characters (audit B5: a squirrel's side, 13 % taller for its raised tail, was left out, and a four-legged
        animal was built with no view of its length): the side is kept and a scale is suggested that brings it to
        the front's height; only more than 30 % off is another pose (reared up, sitting) -> leave that side out.
    Returns (views to leave out, notes: one per view left out, in the same order).
    report: a dict to fill with what is suggested for the views that stay:
      "scale"  {view: factor}, 1.0 for the front and for views of the right size; reframe(framed, report["scale"])
               frames the views once more with them (after taking the left-out views out of `framed`);
      "height" {view: its height / the front's, as drawn};
      "pose"   the views left out as another pose (a turnaround can redraw them);
      "notes"  what to say about the scaling."""
    import cv2
    from PIL import Image as _I

    def mask(path):
        from texproject import _drawing_mask          # the same outline the paint step fits
        return _drawing_mask(np.asarray(_I.open(path).convert("RGB").resize((512, 512))))

    def box(m):
        ys, xs = np.nonzero(m)
        return (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1) if len(xs) else None

    def norm(m, size=256):
        b = box(m)
        crop = m[b[1]:b[3], b[0]:b[2]].astype(np.uint8)
        h, w = crop.shape
        sc = size * 0.9 / h
        r = cv2.resize(crop, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_NEAREST)
        c = np.zeros((size, size * 2), np.uint8)
        r = r[:, : size * 2]
        y0, x0 = (size - r.shape[0]) // 2, (size * 2 - r.shape[1]) // 2
        c[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
        return c > 0

    if "front" not in framed:
        return [], []
    try:
        m = {v: mask(p) for v, p in framed.items()}
    except Exception:  # noqa: BLE001
        return [], []
    fb = box(m["front"])
    if fb is None:
        return [], []
    hf, wf = fb[3] - fb[1], fb[2] - fb[0]
    drop, notes = [], []
    if "back" in m and box(m["back"]):
        bb = box(m["back"])
        hb, wb = bb[3] - bb[1], bb[2] - bb[0]
        wide = (wb / hb) / (wf / hf)
        if wide > CHECK_WIDE:
            drop.append("back")
            notes.append(f"the BACK drawing is {round((wide - 1) * 100)}% wider than the front for its height: "
                         "something (a tail, a cape, an arm) swings out to one side only in the back drawing, and "
                         "drawings that disagree make doubled parts, so the model is built without it. "
                         "check_views=false uses it anyway; fix_views={\"back\": \"...\"} redraws it to match")
        elif wide < CHECK_NARROW and not rigid:      # props: a back often just leaves parts out (planters)
            drop.append("back")
            notes.append(f"the BACK drawing is {round((1 - wide) * 100)}% narrower than the front for its height: "
                         "something (a tail, an arm) sticks out to one side in the front drawing but not in the back, "
                         "and drawings that disagree make lumps or doubled parts, so the model is built from the front "
                         "and side. check_views=false uses it anyway; fix_views={\"back\": \"...\"} redraws it")
        elif rigid:
            tb, tf = _top_tilt(m["back"]), _top_tilt(m["front"])
            if abs(tb) > CHECK_TILT and abs(tf) < CHECK_TILT / 2:
                drop.append("back")
                notes.append(f"the BACK drawing is drawn in perspective (its top edge slopes {abs(tb) * 100:.0f}% "
                             "of its height from one end to the other; the front's is level), so the model is built "
                             "without it. check_views=false uses it anyway")
    rep = {"scale": {v: 1.0 for v in framed}, "height": {}, "pose": [], "notes": []}
    for v in ("left", "right", "back"):
        if v in m and box(m[v]):
            rep["height"][v] = round(float(box(m[v])[3] - box(m[v])[1]) / float(hf), 3)
    for v in ("left", "right") if same_scale else ():      # separate pictures are scaled to one height already
        if v in m and box(m[v]):
            b = box(m[v])
            hs = b[3] - b[1]
            if rigid:
                if abs(hs / hf - 1) > CHECK_SIDE:
                    drop.append(v)
                    notes.append(f"the SIDE drawing is {abs(round((hs / hf - 1) * 100))}% "
                                 f"{'taller' if hs > hf else 'shorter'} than the front (drawn tipped, opened or in "
                                 "another pose), so the model is built without it. check_views=false uses it anyway")
                continue
            ref, what = _ref_height(m[v], float(hf))
            off = float(ref / hf - 1)
            if abs(off) > CHECK_POSE:
                drop.append(v)
                rep["pose"].append(v)
                notes.append(f"the SIDE drawing is {abs(round(off * 100))}% {'taller' if off > 0 else 'shorter'} than "
                             "the front: it is drawn in another pose (reared up, sitting, lying), not just with a "
                             "raised tail, so the model is built without it. check_views=false uses it anyway; "
                             "turnaround=true redraws it to match the front")
            elif abs(off) > CHECK_SCALE:
                rep["scale"][v] = round(float(hf / ref), 4)
                rep["notes"].append(f"the SIDE drawing is {abs(round((hs / hf - 1) * 100))}% "
                                    f"{'taller' if hs > hf else 'shorter'} than the front as drawn; it is kept and "
                                    f"scaled by {hf / ref:.2f} so that {what} matches the front's height")
    if same_scale and not rigid and "back" in m and "back" not in drop and box(m["back"]):
        off = float((box(m["back"])[3] - box(m["back"])[1]) / hf - 1)
        if CHECK_SCALE < abs(off) <= CHECK_POSE:
            rep["scale"]["back"] = round(float(1 / (1 + off)), 4)
            rep["notes"].append(f"the BACK drawing is {abs(round(off * 100))}% {'taller' if off > 0 else 'shorter'} "
                                f"than the front as drawn; it is scaled by {1 / (1 + off):.2f} to the front's height")
    if report is not None:
        report.update(rep)
    return drop, notes


def strip(paths: dict, out: Path) -> str:
    """The framed views side by side (what the model was built from), for the result."""
    views = [v for v in ORDER if v in paths]
    tile = 384
    im = Image.new("RGB", (tile * len(views), tile), (40, 40, 40))
    for i, v in enumerate(views):
        im.paste(Image.open(paths[v]).convert("RGB").resize((tile, tile), Image.LANCZOS), (i * tile, 0))
    im.save(out)
    return str(out)
