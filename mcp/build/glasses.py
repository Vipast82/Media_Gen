"""Eyewear rebuilt from the front drawing as clean, separate geometry (glasses, sunglasses, half-glasses, a monocle).

The shape model (TRELLIS.2) makes a glasses frame as a lumpy wire loop: temple arms that stop mid-cheek, a bridge that
comes out in the fur colour, half-glasses that are a thick block on one side and missing on the other, a monocle that
stands off the face. This step draws the eyewear again from the front drawing and adds it to the model:

  * found in the drawing: the head part of the figure is split into its own colours (k-means in Lab); a colour's
    piece that is a thin stroke closing round an opening (the opening larger than the stroke, the stroke thin next to
    the head, the opening compact) is a rim, and the opening's convex hull its lens (an eye drawn inside a lens pokes
    in from the rim). Two rims joined by a bridge of the same stroke are a pair of glasses (the bridge and the hinge
    stubs past the outer sides belong to the frame), one round rim a monocle (a chain hanging from it is left out:
    only the stroke close round the opening is kept). Half-moon reading glasses named in the description are found
    as two pale grey patches (their glass) side by side on the face, see _half_glasses. Conservative: a bridged
    pair counts on its own (two closely matching rims) or when the description names eyewear; a lone rim only
    when the description says monocle, and only round and in a metal colour (gold or silver; a drawn eye's outline is
    dark or brown); one of each at most;
  * registered like texproject's other front-view steps: the model's front silhouette is fitted to the drawing's
    outline (texproject._fit_view), so the frame lands where the colour step painted the drawing's frame;
  * the shape model's own eyewear deleted first: thin geometry (texproject._thin_faces at LENS_THIN) whose connected
    piece stands off the face (OLD_STANDOFF) and lies in the new part's footprint (dilated by OLD_ZONE of the head)
    or, for glasses, along the temples goes whole; of a piece floating well off the face that reaches beyond (a
    monocle's ring hung on its chain) the part near the footprint; small kept crumbs left touching only deleted
    faces go too, and so does an old lens sheet left in the zone; sliver shards (SHARD_DEG) on the rim of a hole
    in the zone go; a temple stub's socket beside the eye loses its raised collar (COLLAR); every hole this opens,
    or that the shape model left in the zone, is closed flat in the colour of the surface beside it. A monocle is
    left as the model made it (MONOCLE_REPLACE off: the generated ring and chain read
    better than a rebuilt ring; its ring and chain are protected from the clean-up); with it on, a monocle is only
    replaced when its old ring was found and deleted (no second ring);
  * built: the frame's stroke outline (with its openings) is extruded into a slab FRAME_DEPTH deep. Each lens sits in
    its own plane seated on the eye area behind it (its back FRAME_GAP of the head in front of all but SEAT_SKIP of
    that surface, turned at most PLANE_TILT; the two planes of a pair are mirror images), so the frame sits on the
    face, not at a snout's tip (a snout may rise in front of an inner corner, as on a real face); the bridge blends
    from one plane to the other and arches forward to rest on the snout's ridge (BRIDGE_REST); where the face
    still stands in front (a muzzle under a lens's inner lower corner) frame and lens come forward over it locally
    (BEND_R). Old thin eyewear
    the rule kept but standing further than STANDOFF off the face is not cleared. A dark, even lens (sunglasses)
    gets a sheet set back inside the rim that shows the drawing's own lens (dark, the eyes faint behind it) copied
    into free room of the colour map (the other lens's picture mirrored when there is room for one only; without
    any room, the face behind it darkened,
    as texproject.cap_lenses does); a see-through lens gets none. Half-moon glasses are thin silver wire
    (HALF_RIM, HALF_DEPTH) round two mirrored half-moons (flat top, round bottom), clear, in the drawn rim's colour.
    A pair of glasses gets temple arms from hinges on its outer sides HINGE_Y down the openings (below the brow)
    back along the side of the head, level: the outer envelope of the head's cross-section at that height,
    TEMPLE_GAP of the head outside it in a few straight runs (in from the frame's outer edge, bending with the
    head), ending at the ear (the head's highest point on that side) or where the head ends at that height, never
    in the air; both as long as the shorter, an arm that could not be traced
    being the other mirrored through the glasses' middle plane;
  * coloured from the drawing: the frame takes the median colour of its stroke in a BLOCK-texel block of the colour
    map no triangle uses; the normal map is made flat (an occlusion map white) under every block and lens picture;
  * appended to the one textured primitive (the rig later skins it with the head): the frame and arms are closed
    solids with flat normals and outward winding (engines cull back faces), the lens sheets face the camera.

Not handled: half-glasses not named in the description, or whose glass is not a grey patch; glasses whose second
rim is hidden or not closed in the drawing; goggles' straps; a rebuilt monocle's chain (with MONOCLE_REPLACE on, the
old one is cut where it met the deleted ring).

Pure numpy / scipy / OpenCV / shapely / trimesh (mapbox_earcut as a fallback); reads and writes the GLB through
texproject's helpers."""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

import texproject as T

log = logging.getLogger("media-mcp.glasses")

# ------------------------------------------------------------------ finding eyewear in the drawing
# words in the description that say the character wears half-moon reading glasses (looked for as pale silver lenses)
HALF_WORDS = r"half[- ]?(moon )?glasses|reading glasses|half[- ]?moon|half[- ]?specs"
# words in the description that say the character wears eyewear
EYEWEAR_WORDS = r"glasses|sunglasses|spectacles|goggles|monocle|eyeglasses|shades|specs|eyewear|pince-?nez|lorgnette"
HEAD_BAND = 0.5          # eyewear is looked for in this top share of the figure's height (the head part)
SEG_K = 10               # colour groups the head part is split into
SEG_AB = 1.5             # weight of the colour (a, b) against lightness in that split: gold vs fur, black vs dark lens
MERGE_DE = 12.0          # two colour groups this close (Lab) are also tried together (a stroke split by shading)
HOLE_AREA = (0.004, 0.16)  # an opening's area, as a share of the head part's size squared (sqrt of its area, squared)
HOLE_SOLID = 0.6         # an opening fills at least this share of its convex hull (an eye socket between two fur
#                          tufts is ragged, a lens round; an eye drawn inside a lens pokes in from the rim)
HOLE_ASPECT = 3.5        # ... and is at most this much wider than high (or higher than wide)
STROKE_MIN = 2.5         # a rim's stroke is at least this thick (px at RES; thinner is a drawn outline's edge)
STROKE_THIN = 0.05       # the rim's stroke is at most this thick (share of the head part's size) ...
STROKE_REL = 0.40        # ... and at most this share of the opening's size (sqrt of its area)
LOOP_RATIO = 1.0         # the opening is at least this many times the rim stroke's area (a loop, not a blob)
RIM_REACH = 1.6          # the rim is the stroke within this many stroke thicknesses of the opening (a chain, an
#                          eyebrow touching the frame, the rest of a gold cape trim are cut off)
HINGE_Y = 0.3            # the temples leave the frame this share of the opening's height down from its top
HINGE_REACH = 0.25       # a pair's frame also takes its stroke this share of an opening's width out past each side
PAIR_AREA = 2.8          # two openings whose areas differ by less than this factor ...
PAIR_DY = 0.6            # ... whose centres are less than this share of their height apart vertically ...
PAIR_GAP = 1.6           # ... and less than this many opening widths apart sideways are a pair of glasses
STRICT_AREA = 1.6        # without a word for eyewear in the description, a bridged pair's openings must match this
STRICT_DY = 0.25         # ... closely in area and height
MONO_ROUND = 0.78        # a lone rim is a monocle only when the description names one, its opening is at least this
#                          round (4 pi area / perimeter^2; an ear's inside is a triangle) ...
MONO_GOLD_B = 40.0       # ... and its colour is a metal: gold (Lab b above this) ...
MONO_SILVER_C = 12.0     # ... or silver (chroma below this), lightness within MONO_L (an eye's dark outline is not)
MONO_L = (45.0, 92.0)    # ... the lightness range of those metals
ON_MODEL = 0.75          # share of a rim's pixels that must fall on the registered model's front view
MIN_FIT_IOU = 0.6        # the drawing must register to the model's front silhouette at least this well
HALF_CHROMA = 9.0        # half-moon reading glasses: their glass is a grey patch (Lab chroma below this) ...
HALF_L = (40.0, 88.0)    # ... of a middle lightness (a white of an eye is lighter, a pupil darker) ...
HALF_AREA = (0.002, 0.03)  # ... this big (share of the head part's size squared) ...
HALF_BELOW = 0.25        # ... and lie at least this share of the head part's height below its top
HALF_RIM = 2.0           # half-moon glasses are thin wire: their rim is this wide (px at RES) ...
HALF_SILVER = (190, 190, 196)   # ... in the drawing's rim colour, or this silver when it can't be sampled
HALF_DEPTH = 0.5         # ... and this share of the frame's depth
HALF_WIDE = 1.8          # ... and at least this much wider than high (an eye's white is round)
LENS_DARK = T.LENS_DARK  # a lens whose median luminance is below this ...
LENS_EVEN = T.LENS_EVEN  # ... with a luminance spread below this is solid (sunglasses): it gets a plate

# ------------------------------------------------------------------ building the geometry
FRAME_DEPTH = 0.010      # the frame slab's depth, front to back (share of the model's size)
FRAME_GAP = 0.01         # the frame's back sits this far in front of the eye area (share of the head's size)
STANDOFF = 0.025         # old thin eyewear further than this off the face (share) is not cleared: it hangs elsewhere
FRAME_MIN_W = 0.012      # a drawn stroke thinner than this (share of the head part's size) is widened to it
PLANE_TILT = (0.3, 0.25) # each lens's plane turns at most this much (slope, depth per unit) sideways (the wrap of
#                          real frames round a face) / up-down (the lean)
BRIDGE_REST = 0.5        # the bridge arches out in front of this share of the surface under it (the snout's ridge)
BEND_R = 0.25            # a lens corner the face still stands in front of comes forward over it, the bend reaching
#                          this share of the lens's height round it
SEAT_SKIP = 0.15         # a lens's plane is seated in front of all but this share of the eye area behind it
SMOOTH_PX = 1.4          # the drawn stroke is smoothed this much (Gaussian sigma, px at RES) before its outline is
#                          traced: the drawing is a 384 px tile made large, its edges are steps
OUTLINE_EPS = 1.6        # outline simplification (px at RES): fewer triangles (Roblox counts every one)
OUTLINE_SEG = 20.0       # ... but no outline edge across the bridge longer than this (px at RES): the frame
#                          turns there from one lens's plane to the other's
LENS_SET = 0.5           # the lens plate sits this share of the frame's depth behind the frame's front
TEMPLE_STEP = 0.006      # the head's cross-section is followed back in steps of this (share of the model's size)
TEMPLE_GAP = 0.01        # the temple arm's inner side keeps this far outside the head's surface (share of the
#                          head's size)
TEMPLE_LEN = (0.25, 0.7) # temple arm length, shortest and longest, as a share of the glasses' width
TEMPLE_JUMP = 0.03       # the head's side stepping out this much between two steps is an ear: the arm stops
MIRROR_SHORT = 0.6       # an arm reaching less than this share of the other's is the other one mirrored
TEMPLE_FIT = 0.006       # an arm's straight run may stand off the head this much more where it spans a hollow
EAR_SIDE = 0.2           # an ear is looked for this share of the glasses' width out from their middle
TEMPLE_H = 0.8           # the arm is this share of the frame stroke's (model) thickness high
OLD_ZONE = 0.03          # the model's own eyewear is looked for within this of the new part's footprint (share of
#                          the head part's size), and for glasses also along the temples
OLD_WIDE = 0.08          # ... and of a piece that floats well off the face, the faces this far round it go too
OLD_STANDOFF = 0.006     # a thin piece standing off the rest of the surface by at least this (median, share of the
#                          model's size) is eyewear, not an eyelid or a brow lying on the face
OLD_FLOAT = 0.02         # ... and by this much it floats: it may be cut where it leaves the zone (a ring on a chain)
OLD_SHARE = 0.75         # a piece with this share of its faces in the zone goes whole (else only a floating one's part)
OLD_MIN_FACES = 10       # pieces with fewer faces in the zone are left alone
OLD_CRUMB_SHARE = 0.05   # ... or pieces up to this share of the model's faces lying in the eyewear's zone (an old lens)
SHARD_DEG = 12.0         # a triangle this sharp on the rim of such a hole is a shard of the old eyewear
COLLAR = 1.6             # ... with the surface within this many times its size round it (the raised collar)
COLLAR_MAX = 0.08        # ... for holes up to this size (share of the head's size)
FILL_MAX = 80            # holes the deletion opens, up to this many edges round, are closed
OLD_CRUMB = 40           # kept pieces this small (faces) left touching only deleted eyewear go with it
MONOCLE_REPLACE = False  # a monocle in the drawing is left as the model made it (its ring and chain read better
#                          than a rebuilt ring); True rebuilds it, deleting the old ring
OLD_RING_MIN = 30        # a monocle is replaced only when at least this many faces of the old ring are deleted
LENS_EPS = 2.5           # a lens outline's simplification (px at RES)
LENS_PATCH = (0.07, 0.055, 0.045, 0.035, 0.028)   # a lens's picture is copied into the colour map this big
#                          (its long side, share of the map's side): the largest that finds free room
BLOCK = 17               # side (texels) of the colour map block each eyewear colour is written into
BLOCK_MARGIN = 3         # ... at least this far from any texel a triangle uses
SAME_COLOUR_DE = 6.0     # two eyewear colours this close (Lab) share a block

_DEBUG: dict = {}        # benches set _DEBUG["on"] = True to keep the found pieces


def _wants(description: str) -> dict:
    d = (description or "").lower()
    return {"any": bool(re.search(EYEWEAR_WORDS, d)), "monocle": "monocle" in d,
            "pair": bool(re.search(r"glasses|spectacles|goggles|shades|specs|eyewear|pince", d)),
            "half": bool(re.search(HALF_WORDS, d))}


def _fill_outside(c: np.ndarray) -> np.ndarray:
    """Pixels reachable from the crop's border without crossing `c` (the crop has a 1 px empty border)."""
    import cv2
    m = (~c).astype(np.uint8)
    h, w = m.shape
    ff = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(m, ff, (0, 0), 2, flags=4)
    return m == 2


def _loops(comp: np.ndarray, scale: float) -> list:
    """Rims in one connected stroke (a crop with an empty border): [{"hole", "rim", "t", ...}] for each opening that
    passes the HOLE_* / STROKE_* / LOOP_RATIO tests."""
    import cv2
    outside = _fill_outside(comp)
    holes = ~comp & ~outside
    n, lab, st, cen = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=4)
    out = []
    if n <= 1:
        return out
    do = cv2.distanceTransform((comp | holes).astype(np.uint8), cv2.DIST_L2, 5)
    why = _DEBUG.setdefault("why", []) if _DEBUG.get("on") else None
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < HOLE_AREA[0] * scale ** 2 * 0.3:
            continue
        # the opening with whatever stroke-coloured islands lie in it (pupils behind a dark lens)
        hole = ~_fill_outside(lab == i)
        area = int(hole.sum())
        if not HOLE_AREA[0] <= area / scale ** 2 <= HOLE_AREA[1]:
            why is not None and why.append(("area", area, round(area / scale ** 2, 4)))
            continue
        w, h = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
        if max(w, h) > HOLE_ASPECT * max(1, min(w, h)):
            why is not None and why.append(("aspect", area, w, h))
            continue
        cs, _ = cv2.findContours(hole.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=cv2.contourArea)
        hc = cv2.convexHull(c)
        hull = cv2.contourArea(hc)
        if hull <= 0 or area / hull < HOLE_SOLID:
            why is not None and why.append(("solid", area, round(area / max(hull, 1), 2)))
            continue
        # the lens is its opening's convex hull: what the stroke's colour pokes into it from the rim (an eye's
        # outline, a pupil behind a dark lens) belongs to the lens, not the frame
        hm = np.zeros(hole.shape, np.uint8)
        cv2.fillConvexPoly(hm, hc, 1)
        # ... and so do the pieces of the same opening such an outline cuts off (they lie inside its hull)
        near = cv2.dilate(hm, np.ones((5, 5), np.uint8)) > 0
        for j in np.unique(lab[near & (lab > 0)]):
            if j != i and (near & (lab == j)).sum() >= 0.6 * st[j, cv2.CC_STAT_AREA]:
                hole |= lab == j
        cs, _ = cv2.findContours(hole.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        hc = cv2.convexHull(np.concatenate(cs))
        hm[:] = 0
        cv2.fillConvexPoly(hm, hc, 1)
        hole = hole | (hm > 0)
        area = int(hole.sum())
        per = cv2.arcLength(hc, True)
        dh = cv2.distanceTransform((~hole).astype(np.uint8), cv2.DIST_L2, 5)
        edge = comp & ~hole & (dh <= 1.5)
        if edge.sum() < 8:
            continue
        tt = do[edge] + dh[edge] - 1.0
        t = float(np.median(tt))
        if t < STROKE_MIN or t > STROKE_THIN * scale or t > STROKE_REL * np.sqrt(area):
            why is not None and why.append(("thick", area, round(t, 1)))
            continue
        reach = max(RIM_REACH * t, float(np.percentile(tt, 85))) + 2.0
        rim = comp & ~hole & (dh <= reach)
        # only the stroke connected round this opening
        m2, l2 = cv2.connectedComponents(rim.astype(np.uint8), connectivity=8)
        keep = np.unique(l2[edge & rim])
        rim = np.isin(l2, keep[keep > 0])
        if area < LOOP_RATIO * rim.sum():
            why is not None and why.append(("blob", area, int(rim.sum())))
            continue
        out.append({"hole": hole, "rim": rim, "t": t, "area": int(area), "cx": float(cen[i][0]),
                    "cy": float(cen[i][1]), "w": int(w), "h": int(h), "round": float(4 * np.pi * area / per ** 2)})
    return out


def _half_glasses(img: np.ndarray, lab: np.ndarray, band: np.ndarray, scale: float) -> Optional[dict]:
    """Half-moon reading glasses, asked for by the description: thin silver rims are too faint to trace in a small
    drawing, but their glass reads as a neutral grey patch on a coloured face. Two such patches (HALF_*: low chroma,
    wide, of a size), side by side at one height, are the lenses; each gets a thin rim round it, and a bridge joins
    their inner top corners. -> a glasses piece (kind "glasses", "pale" lenses) or None."""
    import cv2
    ch = np.hypot(lab[..., 1], lab[..., 2])
    rows = np.nonzero(band.any(1))[0]
    top, bottom = (int(rows.min()), int(rows.max())) if len(rows) else (0, band.shape[0])
    m = (ch < HALF_CHROMA) & (lab[..., 0] > HALF_L[0]) & (lab[..., 0] < HALF_L[1]) & band
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lb, st, _c = cv2.connectedComponentsWithStats(m, connectivity=8)
    blobs = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a >= HALF_AREA[0] * scale ** 2 and a <= HALF_AREA[1] * scale ** 2 and w >= HALF_WIDE * h and \
                y >= top + HALF_BELOW * (bottom - top):         # on the face, not at the top of the head
            blobs.append([x, y, x + w, y + h, lb == i])
    # a lens and the rim drawn under it are often two patches: join those stacked within a few pixels
    merged = []
    for b in sorted(blobs, key=lambda b: b[1]):
        for q in merged:
            ov = min(b[2], q[2]) - max(b[0], q[0])
            if ov > 0.5 * min(b[2] - b[0], q[2] - q[0]) and b[1] - q[3] < 8:
                q[0], q[1], q[2], q[3] = min(q[0], b[0]), min(q[1], b[1]), max(q[2], b[2]), max(q[3], b[3])
                q[4] = q[4] | b[4]
                break
        else:
            merged.append(list(b))
    best = None
    for i in range(len(merged)):
        for j in range(len(merged)):
            a, b = merged[i], merged[j]
            if a[0] >= b[0]:
                continue
            wa, wb = a[2] - a[0], b[2] - b[0]
            ha, hb = a[3] - a[1], b[3] - b[1]
            gap = b[0] - a[2]
            if max(wa, wb) > 1.6 * min(wa, wb) or abs((a[1] + a[3]) - (b[1] + b[3])) / 2 > 0.6 * max(ha, hb) or \
                    not 0.3 * max(wa, wb) <= gap <= 2.5 * max(wa, wb):
                continue
            score = -abs(wa - wb) - abs((a[1] + a[3]) - (b[1] + b[3]))
            if best is None or score > best[0]:
                best = (score, a, b)
    if best is None:
        return None
    _s, a, b = best
    # the two lenses alike (mirror images about the pair's middle): half-moons, flat on top, round below
    wa = ((a[2] - a[0]) + (b[2] - b[0])) / 2
    ha = ((a[3] - a[1]) + (b[3] - b[1])) / 2
    top = (a[1] + b[1]) / 2
    ca, cb = (a[0] + a[2]) / 2, (b[0] + b[2]) / 2
    mid, d = (ca + cb) / 2, (cb - ca) / 2
    t = HALF_RIM
    k = max(1, int(round(t)))
    holes, rims = [], []
    for cx in (mid - d, mid + d):
        hm = np.zeros(band.shape, np.uint8)
        cv2.ellipse(hm, (int(round(cx)), int(round(top))), (int(round(wa / 2)), int(round(ha))), 0, 0, 180, 1, -1)
        hole = hm > 0
        rim = (cv2.dilate(hm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))) > 0) & ~hole
        holes.append(hole)
        rims.append(rim)
    frame = rims[0] | rims[1]
    # the bridge over the snout: from the left lens's inner top corner to the right one's
    fr = np.zeros(band.shape, np.uint8)
    cv2.line(fr, (int(round(mid - d + wa / 2)), int(round(top))), (int(round(mid + d - wa / 2)), int(round(top))), 1,
             max(1, 2 * k - 1))
    frame |= fr > 0
    # silver: the light, neutral pixels of the drawn rim just round the glass (not the glass, not the fur)
    ring = np.zeros(band.shape, bool)
    for q in (a, b):
        qm = q[4].astype(np.uint8)
        ring |= (cv2.dilate(qm, np.ones((9, 9), np.uint8)) > 0) & ~(cv2.dilate(qm, np.ones((3, 3), np.uint8)) > 0)
    near = ring & (ch < 1.5 * HALF_CHROMA)
    if near.sum() > 20:
        Lr = lab[..., 0][near]
        colour = np.median(img[near][Lr >= np.percentile(Lr, 60)], axis=0)
    else:
        colour = np.array(HALF_SILVER, np.float64)
    lum = img.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    # the lenses are clear (the face, painted from the drawing, shows through): no sheet
    lens = [(False, tuple(int(v) for v in np.median(img[h], axis=0)), round(float(np.median(lum[h])), 1), 0.0)
            for h in holes]
    return {"kind": "glasses", "score": (0.0, -t), "rims": rims, "holes": holes, "frame": frame, "t": t,
            "frame_colour": tuple(int(v) for v in colour), "lens": lens, "bridged": True, "half": True,
            "centres": [(round(mid - d), round(top)), (round(mid + d), round(top))]}


def find_eyewear(img: np.ndarray, description: str = "") -> dict:
    """Eyewear in a front drawing (RES x RES RGB): {"pieces": [{"kind", "rims": [mask], "holes": [mask], "frame":
    mask (rims and bridge), "t": stroke px, "frame_colour", "lens": [(solid, colour)], ...}], "scale": px, "why"}."""
    import cv2
    want = _wants(description)
    fig = T._drawing_mask(img)
    ys, xs = np.nonzero(fig)
    if not len(ys):
        return {"pieces": [], "scale": 0.0, "why": "no figure in the front drawing"}
    top, bot = ys.min(), ys.max()
    band = fig.copy()
    band[int(top + HEAD_BAND * (bot - top)):] = False
    scale = float(np.sqrt(band.sum()))
    lab = T._lab(img.reshape(-1, 3)).reshape(img.shape).astype(np.float32)
    X = lab[band] * np.array([1.0, SEG_AB, SEG_AB], np.float32)
    c, _l = T._kmeans(X[:: max(1, len(X) // 20000)], SEG_K, iters=20)
    lbl = np.full(img.shape[:2], -1, np.int32)
    lbl[band] = ((X[:, None, :] - c[None].astype(np.float32)) ** 2).sum(-1).argmin(1)
    cl = c / np.array([1.0, SEG_AB, SEG_AB])
    groups = [[j] for j in range(len(c))]
    for a in range(len(c)):
        for b in range(a + 1, len(c)):
            if np.linalg.norm(cl[a] - cl[b]) < MERGE_DE:
                groups.append([a, b])
    found = []                                         # every rim, from every colour group
    for g in groups:
        m = np.isin(lbl, g).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, cc, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a < 40 or w < 12 or h < 8:
                continue
            X0, Y0 = max(0, x - 2), max(0, y - 2)
            X1, Y1 = min(img.shape[1], x + w + 2), min(img.shape[0], y + h + 2)
            comp = np.zeros((Y1 - Y0 + 2, X1 - X0 + 2), bool)
            comp[1:-1, 1:-1] = cc[Y0:Y1, X0:X1] == i
            for lp in _loops(comp, scale):
                for k in ("hole", "rim"):
                    full = np.zeros(img.shape[:2], bool)
                    full[Y0:Y1, X0:X1] = lp[k][1:-1, 1:-1]
                    lp[k] = full
                lp["cx"] += X0 - 1
                lp["cy"] += Y0 - 1
                lp["comp"] = (tuple(g), i)
                lp["group"] = tuple(g)
                found.append(lp)
    # one opening found from several colour groups: keep the cleanest (the thinnest stroke for its opening)
    found.sort(key=lambda r: r["t"] / np.sqrt(r["area"]))
    rims = []
    for r in found:
        if any((r["hole"] & q["hole"]).sum() > 0.5 * min(r["area"], q["area"]) or
               (r["rim"] & q["hole"]).sum() > 0.3 * r["rim"].sum() for q in rims):
            continue                                    # the same opening, or a stroke inside a lens already taken
        rims.append(r)
    # pairs: two openings side by side, of a size
    pieces, used = [], set()
    order = sorted(range(len(rims)), key=lambda i: -rims[i]["area"])
    for i in order:
        if i in used:
            continue
        a = rims[i]
        best = None
        for j in order:
            if j == i or j in used:
                continue
            b = rims[j]
            if max(a["area"], b["area"]) > PAIR_AREA * min(a["area"], b["area"]):
                continue
            if abs(a["cy"] - b["cy"]) > PAIR_DY * max(a["h"], b["h"]):
                continue
            gap = abs(a["cx"] - b["cx"]) - (a["w"] + b["w"]) / 2
            if gap < -2 or gap > PAIR_GAP * max(a["w"], b["w"]):
                continue
            bridged = a["comp"] == b["comp"]
            score = (bridged, -abs(a["cy"] - b["cy"]))
            if best is None or score > best[0]:
                best = (score, j)
        if best is not None:
            j = best[1]
            used |= {i, j}
            pieces.append({"kind": "glasses", "rims": sorted([a, rims[j]], key=lambda r: r["cx"]),
                           "bridged": bool(best[0][0])})
    for i in order:
        if i not in used:
            pieces.append({"kind": "monocle", "rims": [rims[i]], "bridged": False})
    # what counts: the description names eyewear, or the drawing is unmistakable
    keep, why = [], []
    flat = img.reshape(-1, 3)
    lum = img.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    for p in pieces:
        rs = p["rims"]
        frame = np.zeros(img.shape[:2], bool)
        for r in rs:
            frame |= r["rim"]
        t = float(np.median([r["t"] for r in rs]))
        if p["kind"] == "glasses" and p["bridged"]:
            # the bridge: the stroke between the two openings, at their height
            (l_, r_) = rs
            comp_mask = np.isin(lbl, list(l_["group"]))
            x0 = int(l_["cx"] + l_["w"] / 2 - t)
            x1 = int(r_["cx"] - r_["w"] / 2 + t)
            y0 = int(min(l_["cy"] - l_["h"] / 2, r_["cy"] - r_["h"] / 2) - t)
            y1 = int(max(l_["cy"] + l_["h"] / 2, r_["cy"] + r_["h"] / 2) + t)
            box = np.zeros_like(frame)
            box[max(0, y0):y1 + 1, max(0, x0):x1 + 1] = True
            # ... and the hinges: the stroke reaching out past each outer side, at the openings' height
            for r, sd in ((l_, -1), (r_, 1)):
                xo = r["cx"] + sd * r["w"] / 2
                xa, xb = sorted((int(xo - sd * t), int(xo + sd * (HINGE_REACH * r["w"] + t))))
                box[max(0, int(r["cy"] - r["h"] / 2 - t)):int(r["cy"] + r["h"] / 2 + t) + 1, max(0, xa):xb + 1] = True
            cand = frame | (comp_mask & box)
            n2, l2 = cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)
            ks = np.unique(l2[frame])
            frame = np.isin(l2, ks[ks > 0])
        # pockets between the rim and its lens (a lens drawn dark at its edge) are frame
        allh = np.zeros_like(frame)
        for r in rs:
            allh |= r["hole"]
        pad = np.pad(frame | allh, 1)
        frame = (~_fill_outside(pad))[1:-1, 1:-1] & ~allh
        fpx = frame & (cv2.erode(frame.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        if fpx.sum() < 20:
            fpx = frame
        colour = np.median(flat[fpx.reshape(-1)], axis=0)
        clab = T._lab(colour[None])[0]
        chroma = float(np.hypot(clab[1], clab[2]))
        metal = (clab[2] > MONO_GOLD_B and MONO_L[0] < clab[0] < MONO_L[1]) or \
                (chroma < MONO_SILVER_C and clab[0] > MONO_L[0])
        if p["kind"] == "glasses":
            # two rims joined by a bridge; without a word for eyewear, only a close match of two rims
            a_, b_ = rs
            close = max(a_["area"], b_["area"]) < STRICT_AREA * min(a_["area"], b_["area"]) and \
                abs(a_["cy"] - b_["cy"]) < STRICT_DY * max(a_["h"], b_["h"])
            ok = p["bridged"] and (want["any"] or close)
            score = (min(a_["area"], b_["area"]) / max(a_["area"], b_["area"]), -t)
        else:
            # a lone rim: only asked for, round, and in a metal colour (a drawn eye's outline is dark or brown)
            ok = want["monocle"] and rs[0]["round"] >= MONO_ROUND and metal
            score = (rs[0]["round"], -t / np.sqrt(rs[0]["area"]))
        if not ok:
            why.append(f"a {p['kind']}-like loop that is not clearly eyewear")
            continue
        lens = []
        for r in rs:
            inner = cv2.erode(r["hole"].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            if inner.sum() < 20:
                inner = r["hole"]
            L = lum[inner]
            solid = bool(np.median(L) < LENS_DARK and np.std(L) < LENS_EVEN)
            lens.append((solid, tuple(int(v) for v in np.median(img[inner], axis=0)), round(float(np.median(L)), 1),
                         round(float(np.std(L)), 1)))
        keep.append({"kind": p["kind"], "score": score, "rims": [r["rim"] for r in rs],
                     "holes": [r["hole"] for r in rs], "frame": frame, "t": t,
                     "frame_colour": tuple(int(v) for v in colour), "lens": lens,
                     "bridged": p["bridged"], "centres": [(round(r["cx"]), round(r["cy"])) for r in rs]})
    if want["half"] and not any(k["kind"] == "glasses" for k in keep):
        half = _half_glasses(img, lab, band, scale)
        if half is not None:
            keep.append(half)
        else:
            why.append("half-glasses named but not found clearly in the drawing")
    # one of each at most: a face wears one pair of glasses and one monocle
    best = {}
    for k in keep:
        if k["kind"] not in best or k["score"] > best[k["kind"]]["score"]:
            best[k["kind"]] = k
    return {"pieces": list(best.values()), "scale": scale, "why": "; ".join(sorted(set(why))) or None}


# ------------------------------------------------------------------ geometry

def _densify(ring: np.ndarray, dense: np.ndarray) -> np.ndarray:
    """Extra points every OUTLINE_SEG px along the ring's edges where they cross `dense` (picture mask: the bridge,
    where the frame turns from one lens's plane to the other's, and where it bends forward round a snout);
    elsewhere the frame is flat and keeps its few points."""
    out = []
    h, w = dense.shape
    for a, b in zip(ring, np.roll(ring, -1, axis=0)):
        out.append(a)
        n = int(np.linalg.norm(b - a) // OUTLINE_SEG)
        for k in range(1, n + 1):
            q = a + (b - a) * k / (n + 1)
            if dense[int(np.clip(round(q[1]), 0, h - 1)), int(np.clip(round(q[0]), 0, w - 1))]:
                out.append(q)
    return np.array(out)


def _polys(mask: np.ndarray, eps: float = OUTLINE_EPS, dense: Optional[np.ndarray] = None) -> list:
    """The mask's outline as shapely polygons with holes (pixel coordinates), oriented: outer CCW, holes CW (in the
    coordinates' own handedness), so the material is on the left of every edge; edges crossing the picture mask
    `dense` get extra points (see _densify)."""
    import cv2
    from shapely.geometry import Polygon, MultiPolygon
    from shapely.geometry.polygon import orient
    cs, hier = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        return []
    hier = hier[0]
    out = []
    for i, c in enumerate(cs):
        if hier[i][3] != -1:
            continue
        ext = cv2.approxPolyDP(c, eps, True).reshape(-1, 2).astype(np.float64)
        if len(ext) < 3:
            continue
        holes = []
        j = hier[i][2]
        while j != -1:
            h = cv2.approxPolyDP(cs[j], eps, True).reshape(-1, 2).astype(np.float64)
            if len(h) >= 3 and cv2.contourArea(h.astype(np.float32)) > 6:
                holes.append(h)
            j = hier[j][0]
        # contour points run along pixel centres: the outline sits half a pixel out (cv2 traces the inner pixels)
        poly = Polygon(ext, holes).buffer(0)
        geoms = poly.geoms if isinstance(poly, MultiPolygon) else [poly]
        for g in geoms:
            if g.area <= 6:
                continue
            g = g.simplify(0.3)
            if dense is not None and dense.any():
                g = Polygon(_densify(np.asarray(g.exterior.coords)[:-1], dense),
                            [_densify(np.asarray(r.coords)[:-1], dense) for r in g.interiors])
            out.append(orient(g, sign=1.0))
    return out


def _lens_cap(lm: np.ndarray, bent: np.ndarray) -> Optional[np.ndarray]:
    """A lens sheet's triangles in picture points (m, 3, 2): its outline, plus inner points every OUTLINE_SEG px
    where the sheet bends forward round a snout (`bent`), so it follows the bend instead of cutting through it."""
    from scipy.spatial import Delaunay
    polys = _polys(lm, eps=LENS_EPS, dense=bent)
    if not polys:
        return None
    g = max(polys, key=lambda q: q.area)
    ring = np.asarray(g.exterior.coords)[:-1]
    inner = bent & (cv2_erode(lm, 5))
    ys, xs = np.nonzero(inner)
    pts = ring
    if len(xs):
        step = int(OUTLINE_SEG)
        gy, gx = np.mgrid[ys.min():ys.max() + 1:step, xs.min():xs.max() + 1:step]
        ok = inner[gy, gx]
        if ok.any():
            pts = np.concatenate([ring, np.stack([gx[ok], gy[ok]], axis=1).astype(np.float64)])
    if len(pts) == len(ring):
        idx = _cap_triangles(g, ring, [ring])
        return None if idx is None or not len(idx) else ring[idx]
    tri = Delaunay(pts).simplices
    cen = pts[tri].mean(1)
    from shapely import contains_xy
    tri = tri[contains_xy(g, cen[:, 0], cen[:, 1])]
    return pts[tri] if len(tri) else None


def cv2_erode(mask: np.ndarray, k: int) -> np.ndarray:
    import cv2
    return cv2.erode(mask.astype(np.uint8), np.ones((k, k), np.uint8)) > 0


def _cap_triangles(g, verts: np.ndarray, rings: list) -> Optional[np.ndarray]:
    """Triangles (indices into verts) covering polygon g, using every outline point."""
    try:
        import shapely
        lut = {tuple(v): i for i, v in enumerate(verts)}
        tris = shapely.constrained_delaunay_triangles(g)
        idx = np.array([[lut[tuple(c)] for c in np.asarray(t.exterior.coords)[:3]] for t in tris.geoms], np.int64)
        if len(idx) and abs(sum(t.area for t in tris.geoms) - g.area) < 1e-6 * max(g.area, 1.0) + 1e-6:
            return idx
    except Exception:  # noqa: BLE001
        pass
    try:
        import mapbox_earcut as earcut
        ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
        return np.asarray(earcut.triangulate_float64(verts, ends), np.int64).reshape(-1, 3)
    except Exception:  # noqa: BLE001
        return None


def _slab(polys: list, to3d, front, back) -> list:
    """The polygons extruded between two depth functions (front(x, y) / back(x, y): depth along toward per pixel
    point; to3d(x, y, z) -> (n, 3)): [(kind "front" | "back" | "wall", triangles (m, 3, 3), outward direction in
    the picture (m, 2) for walls)]. Caps come from a constrained Delaunay triangulation that keeps every outline
    point (earcut drops points on straight runs, which leaves cracks against the walls: the slab must be closed),
    earcut as the fallback; walls from every outline edge."""
    out = []
    for g in polys:
        rings = [np.asarray(g.exterior.coords)[:-1]] + [np.asarray(r.coords)[:-1] for r in g.interiors]
        verts = np.concatenate(rings)
        idx = _cap_triangles(g, verts, rings)
        if idx is None:
            continue
        F = to3d(verts[:, 0], verts[:, 1], front(verts[:, 0], verts[:, 1]))
        B = to3d(verts[:, 0], verts[:, 1], back(verts[:, 0], verts[:, 1]))
        if len(idx):
            out.append(("front", F[idx], None))
            out.append(("back", B[idx], None))
        off = 0
        for r in rings:
            n = len(r)
            a = np.arange(n) + off
            b = np.roll(a, -1)
            d = verts[b] - verts[a]
            o2 = np.stack([d[:, 1], -d[:, 0]], axis=1)                 # material on the left: outward is right
            out.append(("wall", np.concatenate([np.stack([F[a], F[b], B[b]], axis=1),
                                                np.stack([F[a], B[b], B[a]], axis=1)]), np.concatenate([o2, o2])))
            off += n
    return out


def _want(kind: str, o2, n: int, right, down, toward) -> np.ndarray:
    """Outward direction (n, 3) for a slab's triangles: the caps face toward / away from the camera, a wall faces
    its outline edge's outward direction (picture x along right, picture y along down)."""
    if kind == "front":
        return np.tile(toward, (n, 1))
    if kind == "back":
        return np.tile(-toward, (n, 1))
    return o2[:, :1] * right + o2[:, 1:2] * down


def _orient(tri: np.ndarray, want: np.ndarray) -> np.ndarray:
    """Flip the triangles whose normal points against `want` (m, 3)."""
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flip = (n * want).sum(1) < 0
    tri = tri.copy()
    tri[flip] = tri[flip][:, [0, 2, 1]]
    return tri


def _box_tris(p0: np.ndarray, p1: np.ndarray, up: np.ndarray, side: np.ndarray, h: float, w: float) -> np.ndarray:
    """A bar from p0 to p1 (centre line), `h` high along up and `w` wide along side, wound outward: (12, 3, 3)."""
    c = []
    for p in (p0, p1):
        for su, ss in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            c.append(p + su * up * h / 2 + ss * side * w / 2)
    c = np.array(c)
    quads = [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
    tris = []
    for a, b, cc, d in quads:
        tris += [(a, b, cc), (a, cc, d)]
    t = c[np.array(tris)]
    centre = c.mean(0)
    return _orient(t, t.mean(1) - centre)


def _cross_section(mesh, origin: np.ndarray, normal: np.ndarray):
    """Segments (n, 2, 3) where the plane through origin with this normal cuts the mesh."""
    import trimesh
    try:
        seg = trimesh.intersections.mesh_plane(mesh, plane_normal=normal, plane_origin=origin)
    except Exception:  # noqa: BLE001
        return np.zeros((0, 2, 3))
    return np.asarray(seg).reshape(-1, 2, 3)


def _ear_back(mesh, start: np.ndarray, side: float, right, down, toward, frame_w: float) -> Optional[float]:
    """How far back from the hinge the ear on this side stands: the highest point of the head on that side, behind the
    frame and within TEMPLE_LEN[1] of its width (a bear's, a raccoon's ears are the head's top). None if none."""
    v = np.asarray(mesh.vertices)
    z0, centre = float(start @ toward), float(start @ right) - side * frame_w / 2
    up = -(v @ down)
    sel = (side * (v @ right - centre) > EAR_SIDE * frame_w) & (v @ toward < z0) & \
        (v @ toward > z0 - TEMPLE_LEN[1] * frame_w) & (up > -float(start @ down))
    if not sel.any():
        return None
    i = int(np.argmax(np.where(sel, up, -np.inf)))
    return z0 - float(v[i] @ toward)


def _temple(mesh, start: np.ndarray, side: float, right, down, toward, frame_w: float, size: float,
            bar_h: float, bar_w: float, gap: float) -> list:
    """The temple arm's centre line from the hinge point `start` back along -toward, level: from the frame's outer
    edge in to the head's side and along it, `gap` outside its cross-section at that height (a few straight runs,
    bending in and out with the head), ending at the ear (_ear_back) or where the head ends at that height, never in
    the air beyond: [(3,) points]."""
    heights = [start @ down + k * bar_h / 2 for k in (-1, 0, 1)]
    segs = [s3 for s3 in (_cross_section(mesh, hgt * down, down) for hgt in heights) if len(s3)]
    if not segs:
        return []
    s3 = np.concatenate(segs)
    sx, sz = s3 @ right, s3 @ toward                   # (n, 2) lateral, depth
    x0, z0 = float(start @ right), float(start @ toward)
    centre = x0 - side * frame_w / 2                   # the glasses' middle
    step = TEMPLE_STEP * size
    ear = _ear_back(mesh, start, side, right, down, toward, frame_w)
    hi_len = float(np.clip(ear if ear is not None else TEMPLE_LEN[1] * frame_w, TEMPLE_LEN[0] * frame_w,
                           TEMPLE_LEN[1] * frame_w))
    hgt = float(start @ down)
    us, ls = [0.0], [side * x0]
    misses, k = 0, 1
    while k * step <= hi_len:
        z = z0 - k * step
        zl, zh = sz.min(1), sz.max(1)
        on = (zl <= z) & (zh >= z) & (np.abs(zh - zl) > 1e-12)
        ext = None
        if on.any():
            f = (z - sz[on, 0]) / np.where(np.abs(sz[on, 1] - sz[on, 0]) < 1e-12, 1.0, sz[on, 1] - sz[on, 0])
            xs = sx[on, 0] + f * (sx[on, 1] - sx[on, 0])
            xs = xs[side * (xs - centre) > 0]          # this side of the head only
            if len(xs):
                ext = float((side * xs).max())
        if ext is None:
            misses += 1
            if misses >= 3 and len(us) > 1:
                break                                   # the head has ended at this height: no arm in the air
        else:
            misses = 0
            if len(us) > 1 and ext + gap + bar_w / 2 - ls[-1] > TEMPLE_JUMP * size:
                break                                   # the side steps out: an ear, a shoulder
            us.append(k * step)
            ls.append(ext + gap + bar_w / 2)             # just outside the head's side
        k += 1
    if len(us) < 2:
        return []
    # in front of the head's widest point the arm keeps out at that width (it must not cut in across the cheek to
    # the narrower front of the face); behind it, it follows the head in
    tail = np.maximum.accumulate(np.array(ls[1:])[::-1])[::-1]
    ls = [ls[0]] + list(tail)
    # a few straight runs: drop the points a straight run passes within TEMPLE_FIT of, never cutting into the head
    keep = [0]
    i = 0
    while i < len(us) - 1:
        j = len(us) - 1
        while j > i + 1:
            u = np.array(us[i + 1:j])
            chord = ls[i] + (ls[j] - ls[i]) * (u - us[i]) / max(us[j] - us[i], 1e-12)
            dev = chord - np.array(ls[i + 1:j])
            if (dev >= -0.25 * gap).all() and (dev <= TEMPLE_FIT * size).all():
                break
            j -= 1
        keep.append(j)
        i = j
    return [side * ls[i] * right + hgt * down + (z0 - us[i]) * toward for i in keep]


def _mirror_arms(paths: list, starts: list, right, toward) -> list:
    """The two temple arms made alike: as long as each other; an arm that could not be traced, or reaches less than
    MIRROR_SHORT of the other, is the other mirrored through the glasses' middle plane (a face is symmetric)."""
    if len(starts) != 2:
        return [pp for pp in paths if len(pp) >= 2]
    reach = [float((pp[0] - pp[-1]) @ toward) if len(pp) >= 2 else 0.0 for pp in paths]
    mid = (float(starts[0][1] @ right) + float(starts[1][1] @ right)) / 2
    for i in (0, 1):
        j = 1 - i
        if reach[j] > 0 and reach[i] < MIRROR_SHORT * reach[j]:
            st = starts[i][1]
            out = [q - 2 * ((q @ right) - mid) * right for q in paths[j]]
            # start exactly at this side's hinge, keep the mirrored shape behind it
            shift = st - out[0]
            paths[i] = [q + shift for q in out]
            reach[i] = reach[j]
    ok = [pp for pp in paths if len(pp) >= 2]
    if len(ok) == 2:
        r = min(reach)
        ok = [_cut_back(pp, r, toward) for pp in ok]
    return ok


def _cut_back(path: list, reach: float, toward) -> list:
    """The path cut where it has gone `reach` back (along -toward) from its first point."""
    z0 = float(path[0] @ toward)
    out = [path[0]]
    for a, b in zip(path[:-1], path[1:]):
        za, zb = z0 - float(a @ toward), z0 - float(b @ toward)
        if zb <= reach + 1e-9:
            out.append(b)
            continue
        f = (reach - za) / max(zb - za, 1e-12)
        if f > 1e-6:
            out.append(a + f * (b - a))
        break
    return out


def _free_map(uv: np.ndarray, faces: np.ndarray, size: int) -> np.ndarray:
    """Texels of the colour map no triangle samples (uint8 1 = free); the image's border counts as used."""
    ys, xs, _f, _b = T._texel_map(uv, faces, size)
    free = np.ones((size, size), np.uint8)
    free[ys, xs] = 0
    free[:1, :] = free[-1:, :] = 0
    free[:, :1] = free[:, -1:] = 0
    return free


def _alloc(free: np.ndarray, w: int, h: int) -> Optional[tuple]:
    """Top-left (x, y) of a w x h rectangle of free texels, BLOCK_MARGIN clear all round (filtering never reaches a
    used texel), in the tightest free room it fits (the large rooms stay for what is larger); marked used. None
    when there is no room."""
    import cv2
    kw, kh = w + 2 * BLOCK_MARGIN, h + 2 * BLOCK_MARGIN
    ok = cv2.erode(free, np.ones((kh, kw), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    yy, xx = np.nonzero(ok)
    if not len(xx):
        return None
    dist = cv2.distanceTransform(free, cv2.DIST_L2, 5)
    i = int(np.argmin(dist[yy, xx]))
    cx, cy = int(xx[i]), int(yy[i])                    # the kernel's anchor is its centre
    x0, y0 = cx - kw // 2 + BLOCK_MARGIN, cy - kh // 2 + BLOCK_MARGIN
    free[max(0, y0 - BLOCK_MARGIN):y0 + h + BLOCK_MARGIN, max(0, x0 - BLOCK_MARGIN):x0 + w + BLOCK_MARGIN] = 0
    return x0, y0


def _seat_plane(X, Y, Z, gap: float, tilt=None) -> np.ndarray:
    """A lens's plane depth = a X + b Y + c seated on the face behind it (X, Y, Z: the surface under the opening, the
    eye area): fitted to it, turning at most PLANE_TILT (or the given (a, b)), and set `gap` in front of all but the
    SEAT_SKIP share of it that stands out most (a snout under an inner corner may show through there, as on a real
    face). -> (a, b, c)."""
    A = np.stack([X, Y, np.ones_like(X)], axis=1)
    if tilt is None:
        keep = np.ones(len(X), bool)
        coef = np.array([0.0, 0.0, float(np.median(Z))])
        for _ in range(3):                              # refit without what stands far out (the snout)
            coef, *_ = np.linalg.lstsq(A[keep], Z[keep], rcond=None)
            r = Z - A @ coef
            keep = r <= np.percentile(r, 100 * (1 - SEAT_SKIP))
        a, b = float(np.clip(coef[0], -PLANE_TILT[0], PLANE_TILT[0])), float(np.clip(coef[1], -PLANE_TILT[1],
                                                                                         PLANE_TILT[1]))
    else:
        a, b = tilt
    r = Z - (a * X + b * Y)
    return np.array([a, b, float(np.percentile(r, 100 * (1 - SEAT_SKIP))) + gap])


def _depth_field(p: dict, frame: np.ndarray, occ: np.ndarray, surf: np.ndarray, t: np.ndarray, s: float,
                 gap: float):
    """The frame's front depth per picture point (see the FRAME note): each lens in its own plane seated on the eye
    area behind it (_seat_plane), the two turned alike (mirror images); the bridge between them blends from one
    plane to the other and arches forward as far as the surface right under it (the top of a snout) needs.
    -> depth(px, py)."""

    def pts(mask):
        ys, xs = np.nonzero(mask & occ)
        return xs, ys, (xs - t[0]) / s, (ys - t[1]) / s, surf[ys, xs]

    def flat(c):
        return lambda px, py: c[0] * (px - t[0]) / s + c[1] * (py - t[1]) / s + c[2]

    def as1d(px, py):
        return np.atleast_1d(np.asarray(px, np.float64)), np.atleast_1d(np.asarray(py, np.float64))

    if len(p["holes"]) != 2:
        _x, _y, X, Y, Z = pts(p["holes"][0])
        f = flat(_seat_plane(X, Y, Z, gap))
        return lambda px, py: f(*as1d(px, py))
    xa = float(np.nonzero(p["holes"][0].any(0))[0].max())          # inner edges of the two openings
    xb = float(np.nonzero(p["holes"][1].any(0))[0].min())
    if xb <= xa:
        xa = xb = (xa + xb) / 2
    _x, _y, XL, YL, ZL = pts(p["holes"][0])
    _x, _y, XR, YR, ZR = pts(p["holes"][1])
    cl, cr = _seat_plane(XL, YL, ZL, gap), _seat_plane(XR, YR, ZR, gap)
    a, b = (cr[0] - cl[0]) / 2, (cl[1] + cr[1]) / 2            # mirror images: the same turn either way, one lean
    cl, cr = _seat_plane(XL, YL, ZL, gap, (-a, b)), _seat_plane(XR, YR, ZR, gap, (a, b))
    fl, fr = flat(cl), flat(cr)

    def blend(px, py):
        u = np.clip((px - xa) / max(xb - xa, 1e-9), 0, 1)
        w = u * u * (3 - 2 * u)
        return (1 - w) * fl(px, py) + w * fr(px, py), np.sin(np.pi * u)

    arch = 0.0
    band = np.zeros_like(frame)
    band[:, int(np.ceil(xa)):int(xb) + 1] = True
    bx, by, _X, _Y, BZ = pts(frame & band)
    if len(bx):
        base, win = blend(bx.astype(np.float64), by.astype(np.float64))
        need = (BZ + gap - base) / np.maximum(win, 0.25)
        # the bridge rests on the snout's ridge: in front of the upper part of what is under it; the snout may
        # rise in front of its lower edge rather than push the whole bridge out to its tip
        arch = float(max(0.0, np.percentile(need, 100 * BRIDGE_REST)))

    def depth(px, py):
        px, py = as1d(px, py)
        base, win = blend(px, py)
        return np.where(px <= xa, fl(px, py), np.where(px >= xb, fr(px, py), base + arch * win))
    return depth


# ------------------------------------------------------------------ the step

def _target_primitive(gltf: dict, n_pos: int):
    for mi, mesh in enumerate(gltf["meshes"]):
        for prim in mesh["primitives"]:
            a = prim.get("attributes", {})
            if a.get("POSITION") is not None and gltf["accessors"][a["POSITION"]]["count"] == n_pos:
                return mi, prim
    return None, None


def _check_layout(gltf: dict, mesh_i, P) -> Optional[str]:
    if mesh_i is None or P is None or "indices" not in P:
        return "the model's layout is not one this step can extend"
    m = T._node_matrices(gltf).get(mesh_i, np.eye(4))
    if not np.allclose(m, np.eye(4)):
        return "the model carries a node transform"
    for name, ai in list(P["attributes"].items()) + [("indices", P["indices"])]:
        acc = gltf["accessors"][ai]
        bv = gltf["bufferViews"][acc["bufferView"]]
        width = T._NCOMP[acc["type"]] * np.dtype(T._COMP[acc["componentType"]]).itemsize
        if acc.get("byteOffset", 0) or bv.get("byteStride", width) != width or "sparse" in acc or \
                bv["byteLength"] != acc["count"] * width or \
                sum(1 for a in gltf["accessors"] if a.get("bufferView") == acc["bufferView"]) != 1 or \
                (name != "indices" and acc["componentType"] != 5126):
            return "the model's buffers are interleaved or shared"
    return None


def _thin_parts(pos: np.ndarray, faces: np.ndarray, size: float):
    """Thin geometry (wire rims, arms, rings, ear flaps, cape edges: texproject._thin_faces at LENS_THIN, as
    find_lenses uses), its connected pieces, and how far each face stands off the rest of the surface.
    -> (thin (F,) bool, piece label (F,) int, -1 off thin, stand-off (F,) as a share of the model's size, the
    welded mesh's face adjacency (n, 2))."""
    import trimesh
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    thin = T._thin_faces(pos, faces, T.LENS_THIN * size)
    lab = np.full(len(faces), -1, np.int64)
    so = np.zeros(len(faces))
    m = trimesh.Trimesh(pos, faces, process=False)
    m.merge_vertices()                                 # the GLB splits vertices along UV seams
    _DEBUG["adjacency"] = full = np.asarray(m.face_adjacency)
    if not thin.any() or thin.all():
        return thin, lab, so, full
    adj = full[thin[full[:, 0]] & thin[full[:, 1]]]
    g = sp.coo_matrix((np.ones(len(adj)), (adj[:, 0], adj[:, 1])), shape=(len(faces), len(faces)))
    _n, comp = connected_components(g, directed=False)
    lab[thin] = comp[thin]
    rest = trimesh.Trimesh(pos, faces[~thin], process=False)
    pts, _ = trimesh.sample.sample_surface(rest, 80000, seed=0)
    so[thin] = cKDTree(pts).query(pos[faces[thin]].mean(1), workers=-1)[0] / size
    return thin, lab, so, full


def _old_eyewear(zone: np.ndarray, wide: np.ndarray, thin, lab, so) -> np.ndarray:
    """Faces of the shape model's own eyewear to delete (see OLD_*): thin pieces standing off the face that lie in
    `zone` (the new part's footprint and, for glasses, the temple band) as a whole; of a piece that floats well
    off the face but reaches beyond the zone (a monocle's ring hung on its chain), the faces in `wide`."""
    out = np.zeros(len(lab), bool)
    for k in np.unique(lab[zone & thin]):
        piece = lab == k
        inz = piece & zone
        if inz.sum() < OLD_MIN_FACES or np.median(so[inz]) < OLD_STANDOFF:
            continue                                    # lies on the face: an eyelid, a brow, fur
        if inz.sum() >= OLD_SHARE * piece.sum():
            out |= piece
        elif np.median(so[inz]) >= OLD_FLOAT:
            out |= piece & wide & (so >= OLD_STANDOFF)
    return out


def _crumbs(remove: np.ndarray, adjacency: np.ndarray, n: int, zone: Optional[np.ndarray] = None) -> np.ndarray:
    """Pieces left touching only what is deleted (a wire's end caps, a lump of the old rim, the sheet of an old lens
    set in the rim): connected pieces of the kept surface that touch a deleted face and have at most OLD_CRUMB faces,
    or at most OLD_CRUMB_SHARE of the model's faces nearly all inside the eyewear's `zone`."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    out = np.zeros(n, bool)
    if not remove.any() or not len(adjacency):
        return out
    keep = ~remove
    a = adjacency[keep[adjacency[:, 0]] & keep[adjacency[:, 1]]]
    _k, comp = connected_components(sp.coo_matrix((np.ones(len(a)), (a[:, 0], a[:, 1])), shape=(n, n)),
                                    directed=False)
    sizes = np.bincount(comp[keep], minlength=comp.max() + 1)
    touch = adjacency[remove[adjacency[:, 0]] ^ remove[adjacency[:, 1]]]
    near = np.where(remove[touch[:, 0]], touch[:, 1], touch[:, 0])
    for c in np.unique(comp[near]):
        piece = keep & (comp == c)
        if sizes[c] <= OLD_CRUMB or (zone is not None and sizes[c] <= OLD_CRUMB_SHARE * n and
                                     zone[piece].mean() >= 0.9):
            out |= piece
    return out


def _shards(pos: np.ndarray, faces: np.ndarray, keep: np.ndarray, zone: np.ndarray) -> np.ndarray:
    """Sliver triangles (smallest angle under SHARD_DEG) on an open edge in the eyewear's zone: the jagged shards round
    the hole where the shape model's eyewear went into the face. Their removal is repeated while new ones show."""
    from collections import Counter
    key = np.round(pos / max(float(np.ptp(pos, axis=0).max()), 1e-9) * 1e6).astype(np.int64)
    _u, wid = np.unique(key, axis=0, return_inverse=True)
    wf = wid.reshape(-1)[faces]
    v = pos[faces]
    ang = []
    for i in range(3):
        a, b, c = v[:, i], v[:, (i + 1) % 3], v[:, (i + 2) % 3]
        u1, u2 = b - a, c - a
        cs = (u1 * u2).sum(1) / np.maximum(np.linalg.norm(u1, axis=1) * np.linalg.norm(u2, axis=1), 1e-12)
        ang.append(np.degrees(np.arccos(np.clip(cs, -1, 1))))
    sliver = np.min(ang, axis=0) < SHARD_DEG
    out = np.zeros(len(faces), bool)
    for _ in range(3):
        k = keep & ~out
        cnt = Counter()
        for f in wf[k]:
            for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
                cnt[(min(a, b), max(a, b))] += 1
        new = np.zeros(len(faces), bool)
        for fi in np.nonzero(k & zone & sliver)[0]:
            f = wf[fi]
            if any(cnt[(min(a, b), max(a, b))] == 1 for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))):
                new[fi] = True
        if not new.any():
            break
        out |= new
    return out


def _fill_holes(pos: np.ndarray, faces: np.ndarray, keep: np.ndarray, zone: Optional[np.ndarray] = None,
                loops: Optional[list] = None):
    """Close the holes deleting the old eyewear opened in the surface it was welded to (a temple stub grown into the
    cheek), and the holes the shape model left where its eyewear went into the face (in the eyewear's `zone`): every
    loop of open edges, up to FILL_MAX edges, is triangulated flat across (in the plane that fits it best) with the
    existing vertices' positions, wound like the surface round it. -> ((m, 3) vertex indices of the new triangles,
    (m,) the kept face beside each one's hole, whose colour it takes)."""
    from collections import defaultdict
    key = np.round(pos / max(float(np.ptp(pos, axis=0).max()), 1e-9) * 1e6).astype(np.int64)
    _u, wid = np.unique(key, axis=0, return_inverse=True)
    wid = wid.reshape(-1)
    wf = wid[faces]
    uses = defaultdict(int)
    for f in wf:
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            uses[(min(a, b), max(a, b))] += 1
    nxt, rep, owner = {}, {}, {}
    for fi in np.nonzero(keep)[0]:
        f = wf[fi]
        for k, (a, b) in enumerate(((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))):
            rep.setdefault(a, faces[fi][k])
            rep.setdefault(b, faces[fi][(k + 1) % 3])
    kept_uses = defaultdict(int)
    for f in wf[keep]:
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            kept_uses[(min(a, b), max(a, b))] += 1
    for fi in np.nonzero(keep)[0]:
        f = wf[fi]
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            e = (min(a, b), max(a, b))
            # it had a face on the other side (now open), or it was open already, in the eyewear's zone
            if kept_uses[e] == 1 and (uses[e] == 2 or (zone is not None and zone[fi])):
                nxt[b] = a                              # the hole runs against the kept face's edge
                owner[b] = fi
    out, uvf, seen = [], [], set()
    for start in list(nxt):
        if start in seen:
            continue
        loop, v = [], start
        while v in nxt and v not in seen and len(loop) <= FILL_MAX:
            seen.add(v)
            loop.append(v)
            v = nxt[v]
        if v != start or not 3 <= len(loop) <= FILL_MAX:
            continue
        P3 = pos[[rep[w] for w in loop]]
        c = P3.mean(0)
        if loops is not None:
            loops.append((c, float(np.linalg.norm(P3 - c, axis=1).max())))
        _s, _v, vt = np.linalg.svd(P3 - c)
        e1, e2 = vt[0], vt[1]
        q = np.stack([(P3 - c) @ e1, (P3 - c) @ e2], axis=1)
        try:
            from shapely.geometry import Polygon
            g = Polygon(q)
            if not g.is_valid or g.area <= 0:
                continue
            idx = _cap_triangles(g, q, [q])
        except Exception:  # noqa: BLE001
            idx = None
        if idx is None or not len(idx):
            continue
        tri = np.array([[rep[loop[i]] for i in t_] for t_ in idx])
        # wind like the loop: the loop runs against the kept faces' edges, so its own order is the hole's outward one
        area = sum(np.cross(P3[i] - c, P3[(i + 1) % len(P3)] - c) for i in range(len(P3)))
        tn = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
        flip = (tn @ area) < 0
        tri[flip] = tri[flip][:, [0, 2, 1]]
        out.append(tri)
        uvf.append(np.full(len(tri), owner[loop[0]]))   # the patch takes the colour of the surface beside it
    if not out:
        return np.zeros((0, 3), np.int64), np.zeros(0, np.int64)
    return np.concatenate(out), np.concatenate(uvf)


def _bary_uv(pts: np.ndarray, ids: np.ndarray, xyp: np.ndarray, faces: np.ndarray, uv: np.ndarray, R: int):
    """UV of the surface the front view sees at each picture point (its face's barycentric mix); points over no
    surface take their nearest neighbour's. -> (uv (n, 2), face ids (n,)) or None."""
    px = np.clip(pts[:, 0].round().astype(int), 0, R - 1)
    py = np.clip(pts[:, 1].round().astype(int), 0, R - 1)
    fid = ids[py, px]
    if (fid < 0).all():
        return None
    if (fid < 0).any():
        ok = fid >= 0
        nn = np.argmin(((pts[:, None, :] - pts[ok][None]) ** 2).sum(-1), axis=1)
        fid = fid[ok][nn]
    tv = xyp[faces[fid]]
    v0, v1, v2 = tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0], pts - tv[:, 0]
    d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d11 = (v1 * v1).sum(1)
    d20 = (v2 * v0).sum(1); d21 = (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    den = np.where(np.abs(den) < 1e-12, 1.0, den)
    b1 = np.clip((d11 * d20 - d01 * d21) / den, 0, 1)
    b2 = np.clip((d00 * d21 - d01 * d20) / den, 0, 1)
    bs = np.stack([np.clip(1 - b1 - b2, 0, 1), b1, b2], axis=1)
    bs /= np.maximum(bs.sum(1, keepdims=True), 1e-9)
    return (uv[faces[fid]] * bs[:, :, None]).sum(1), fid


def build_eyewear(glb: Path, front_drawing: Path, side_drawing: Optional[Path] = None, out: Optional[Path] = None,
                  description: str = "", clean_body: bool = False) -> dict:
    """Rebuild the eyewear the front drawing shows as clean geometry appended to the model's textured primitive,
    deleting the shape model's own eyewear (see the module note). The GLB is rewritten in place unless `out`;
    nothing is written when skipped. -> {"parts": rims built, "kinds": ["glasses" | "monocle", ...], "lenses":
    lens sheets, "temples": arms, "triangles": added, "removed": old eyewear triangles deleted, "note": str or None,
    "skipped": reason or None}. side_drawing is accepted for later use (not read yet)."""
    import cv2
    import trimesh
    glb = Path(glb)
    res = {"parts": 0, "kinds": [], "left": [], "lenses": 0, "temples": 0, "triangles": 0, "removed": 0,
           "note": None, "skipped": None}
    if not front_drawing or not Path(front_drawing).is_file():
        return {**res, "skipped": "no front drawing"}
    R = T.RES
    img = np.asarray(Image.open(front_drawing).convert("RGB").resize((R, R), Image.LANCZOS))
    found = find_eyewear(img, description)
    if _DEBUG.get("on"):
        _DEBUG["found"] = found
    pieces = found["pieces"]
    if not pieces:
        return {**res, "skipped": "no eyewear in the front drawing" + (f" ({found['why']})" if found["why"] else "")}
    gltf, binary = T._read_glb(glb)
    _g, _b, pos, faces, uv, nrm, img_i = T._load(glb)
    mesh_i, P = _target_primitive(gltf, len(pos))
    bad = _check_layout(gltf, mesh_i, P)
    if bad:
        return {**res, "skipped": f"eyewear found but {bad}; nothing added"}
    right, down, toward = T._basis("front")
    xy = np.stack([pos @ right, pos @ down], axis=1)
    depth = -(pos @ toward)
    fit = T._fit_view(xy, depth, faces, T._drawing_mask(img))
    if not fit or fit[2] < MIN_FIT_IOU:
        return {**res, "skipped": f"eyewear found but the drawing does not register to the model "
                                  f"(outline IoU {fit[2] if fit else 0:.2f})"}
    s, t = float(fit[0]), np.asarray(fit[1], np.float64)
    xyp = xy * s + t
    ids, zb = T._render(xyp, depth, faces, R)
    occ = ids >= 0
    surf = np.where(occ, -zb, -np.inf)                 # toward-coordinate of the front surface per pixel
    size = float(np.ptp(pos, axis=0).max())
    D = FRAME_DEPTH * size
    try:
        thin, lab, so, adjacency = _thin_parts(pos, faces, size)
    except Exception as exc:  # noqa: BLE001
        log.warning("thin geometry: %s", exc)
        thin, lab, so = np.zeros(len(faces), bool), np.full(len(faces), -1), np.zeros(len(faces))
        adjacency = np.zeros((0, 2), np.int64)
    cen = pos[faces].mean(1)
    cpx = np.clip((np.stack([cen @ right, cen @ down], axis=1) * s + t).round().astype(int), 0, R - 1)
    cz = cen @ toward
    scale = found["scale"]
    head = scale / s                                   # the head part's size in model units

    def to3d(px, py, z):
        X = (np.asarray(px, np.float64) - t[0]) / s
        Y = (np.asarray(py, np.float64) - t[1]) / s
        return X[:, None] * right + Y[:, None] * down + np.asarray(z, np.float64)[:, None] * toward

    def disk(r):
        r = max(1, int(round(r)))
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))

    # 1. the parts to build, and the shape model's own eyewear each one replaces
    min_w = max(2.0, FRAME_MIN_W * scale)
    plan, notes, left, remove = [], [], [], np.zeros(len(faces), bool)
    zone_all = np.zeros(len(faces), bool)                 # where any new part looked for the old eyewear
    temple_zone = np.zeros(len(faces), bool)              # ... of that, beside the eyes where the old temples sat
    # eyewear left as the model made it (a monocle, see MONOCLE_REPLACE) is kept whole: no other part's clean-up
    # may cut into it
    protect = np.zeros(len(faces), bool)
    for p in pieces:
        if p["kind"] == "monocle" and not MONOCLE_REPLACE and not clean_body:
            fp = p["frame"].copy()
            for hmask in p["holes"]:
                fp |= hmask
            wp = cv2.dilate(fp.astype(np.uint8), disk(OLD_WIDE * scale)) > 0
            hit = thin & wp[cpx[:, 1], cpx[:, 0]] & (so >= OLD_STANDOFF)
            protect |= np.isin(lab, np.unique(lab[hit])) & thin   # the whole piece: the ring and its chain
    for p in pieces:
        frame = p["frame"].copy()
        if p["t"] < min_w and not p.get("half"):       # a wire drawn thinner than the frame can be built
            k = int(np.ceil((min_w - p["t"]) / 2))
            frame = cv2.dilate(frame.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0
            for hmask in p["holes"]:
                frame &= ~(cv2.erode(hmask.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0)
        on = occ[frame].mean() if frame.any() else 0.0
        if on < ON_MODEL:
            notes.append(f"a {p['kind']} drawn off the model's head ({on:.0%} on it) was left out")
            continue
        foot = frame.copy()
        for hmask in p["holes"]:
            foot |= hmask
        if (foot & occ).sum() < 30:
            continue
        zref = float(np.max(surf[foot & occ]))
        ys_, xs_ = np.nonzero(frame)
        fw = (xs_.max() - xs_.min()) / s
        zone_px = cv2.dilate(foot.astype(np.uint8), disk(OLD_ZONE * scale)) > 0
        wide_px = cv2.dilate(foot.astype(np.uint8), disk(OLD_WIDE * scale)) > 0
        near = cz > zref - 0.5 * fw                      # not the body behind the head the picture also covers
        zone = zone_px[cpx[:, 1], cpx[:, 0]] & near
        wide = wide_px[cpx[:, 1], cpx[:, 0]] & near
        hinges = []
        if p["kind"] == "glasses":
            lh = float(np.median([h_.any(1).sum() for h_ in p["holes"]])) / s
            xc = (xs_.min() + xs_.max()) / 2
            X, Y = cen @ right, cen @ down
            for side, hm in ((-1.0, p["holes"][0]), (1.0, p["holes"][1])):
                # the hinge: on the frame's outer side, HINGE_Y down the opening (below the brow line)
                hys = np.nonzero(hm.any(1))[0]
                hy = float(hys.min() + HINGE_Y * (hys.max() - hys.min()))
                row = np.abs(ys_ - hy) <= max(2.0, p["t"] / 2)
                xe = float(xs_[row].min() if side < 0 else xs_[row].max()) if row.any() else \
                    float(xs_.min() if side < 0 else xs_.max())
                hinges.append((side, xe - side * max(2.0, p["t"] / 2), hy))
                # the old temple arm: thin, near the hinge's height, out to that side, back from the frame
                band_t = (np.abs(Y - (hy - t[1]) / s) < 0.75 * lh) & (side * (X - (xc - t[0]) / s) > 0.3 * fw) & \
                    (cz < zref + 0.1 * fw) & (cz > zref - 1.2 * TEMPLE_LEN[1] * fw)
                zone |= band_t
                temple_zone |= band_t & (side * (X - (xc - t[0]) / s) > 0.4 * fw)
        if p["kind"] == "monocle" and not MONOCLE_REPLACE and not clean_body:
            left.append("monocle")
            notes.append("a monocle in the drawing: the model's own ring is left as it is (replacing it is off)")
            continue
        old = _old_eyewear(zone, wide | zone, thin, lab, so) & ~protect
        zone_all |= zone | wide
        if p["kind"] == "monocle" and not clean_body and (old & zone).sum() < OLD_RING_MIN:
            notes.append("a monocle in the drawing, but the model's own ring could not be found to replace: "
                         "no second ring added")
            continue
        if not clean_body:                 # a body drawn without eyewear has none of its own to delete
            remove |= old
        plan.append((p, frame, foot, fw, hinges))
    res["left"] = left
    if not plan:
        why = "; ".join(notes) if left and len(notes) == len(left) else \
            "eyewear found but nothing could be built on the model" + (f" ({'; '.join(notes)})" if notes else "")
        return {**res, "skipped": why}
    remove |= _crumbs(remove, adjacency, len(faces), zone_all)
    remove &= ~protect
    keep = ~remove
    kept = np.nonzero(keep)[0]
    remove |= _shards(pos, faces, keep, zone_all) & ~protect
    keep = ~remove
    kept = np.nonzero(keep)[0]
    holes_found: list = []
    _fill_holes(pos, faces, keep, zone_all & ~protect, holes_found)
    # the collar round such a hole (where the old eyewear grew out of the face) stands out: the surface within
    # COLLAR of each hole's size goes too, and the wider hole is closed flush with the face round it
    if _DEBUG.get("on"):
        _DEBUG["holes"] = holes_found
    for hc, hr in holes_found:
        near_f = np.linalg.norm(cen - hc, axis=1) < COLLAR * hr
        # a temple stub's socket beside the eye (not a big opening, not the snout under the bridge)
        if hr <= COLLAR_MAX * head and temple_zone[near_f].any():
            remove |= zone_all & keep & ~protect & near_f
    keep = ~remove
    kept = np.nonzero(keep)[0]
    patches, beside = _fill_holes(pos, faces, keep, zone_all & ~protect)
    # 2. the face as it is without the old eyewear: what the new parts clear, what the lenses show, what the
    # temples follow (old thin eyewear the rule kept but that stands far off the face is not cleared either)
    ids_k, zb_k = T._render(xyp, depth, faces[keep], R)
    ids = np.where(ids_k >= 0, kept[np.maximum(ids_k, 0)], -1)
    occ = ids >= 0
    surf = np.where(occ, -zb_k, -np.inf)
    solid = keep & ~thin
    if solid.sum() < 0.5 * len(faces):
        solid = keep.copy()
    if not solid.all():
        ids2, zb2 = T._render(xyp, depth, faces[solid], R)
        face = np.where(ids2 >= 0, -zb2, -np.inf)
        with np.errstate(invalid="ignore"):
            off = occ & thin[np.maximum(ids, 0)] & (surf - face > STANDOFF * size)
        surf = np.where(off, face, surf)
        occ = occ & (surf > -np.inf)
    mesh = trimesh.Trimesh(pos, faces[solid], process=False)

    # 3. the new parts
    groups = []                                        # (triangles (m,3,3), outward (m,3), colour, uv (m,3,2) | None)
    lenses = []                                        # lens sheets: triangles, their picture points, masks
    kinds, n_rims, n_lens, n_temples = [], 0, 0, 0
    for p, frame, foot, fw, hinges in plan:
        foot = (cv2.dilate(foot.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & occ
        if foot.sum() < 30:
            continue
        D = FRAME_DEPTH * size * (HALF_DEPTH if p.get("half") else 1.0)
        back = FRAME_GAP * head + D                     # the frame's back this far in front of the face
        seat = _depth_field(p, frame, occ, surf, t, s, back)
        # where the face still stands in front of that (a snout under a lens's inner lower corner), the frame and
        # the lens come forward over it, locally and smoothly
        foot2 = frame.copy()
        for hmask in p["holes"]:
            foot2 |= hmask
        fy, fx = np.nonzero((cv2.dilate(foot2.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & occ)
        need_v = surf[fy, fx] + back - seat(fx.astype(np.float64), fy.astype(np.float64))
        bent = np.zeros(frame.shape, bool)
        bump = None
        if (need_v > 0).any():
            need = np.zeros(frame.shape, np.float32)
            need[fy, fx] = np.clip(need_v, 0, None)
            lh = float(np.median([h_.any(1).sum() for h_ in p["holes"]]))
            r = max(3.0, BEND_R * lh)
            bump = cv2.GaussianBlur(cv2.dilate(need, disk(r)), (0, 0), r / 2)
            bump = np.maximum(bump, cv2.dilate(need, disk(2)))
            bent = bump > 1e-5

        def plane(px, py, seat=seat, bump=bump):
            px, py = np.atleast_1d(np.asarray(px, np.float64)), np.atleast_1d(np.asarray(py, np.float64))
            if bump is None:
                return seat(px, py)
            return seat(px, py) + T._bilinear(bump[:, :, None], np.stack([px, py], axis=1))[:, 0]
        sm = frame if p.get("half") else cv2.GaussianBlur(frame.astype(np.float32), (0, 0), SMOOTH_PX) > 0.5
        dense = bent.copy()
        if len(p["holes"]) == 2:                       # the bridge's columns (see _depth_field)
            xa = float(np.nonzero(p["holes"][0].any(0))[0].max())
            xb = float(np.nonzero(p["holes"][1].any(0))[0].min())
            dense[:, max(0, int(min(xa, xb) - OUTLINE_SEG)):int(max(xa, xb) + OUTLINE_SEG) + 1] = True
        tri_list, want_list = [], []
        eps = OUTLINE_EPS * (0.5 if p.get("half") else 1.0)       # a thin wire keeps its shape
        for kind, tr, o in _slab(_polys(sm, eps=eps, dense=dense), to3d, plane, lambda px, py: plane(px, py) - D):
            tri_list.append(tr)
            want_list.append(_want(kind, o, len(tr), right, down, toward))
        if not tri_list:
            continue
        groups.append((np.concatenate(tri_list), np.concatenate(want_list), p["frame_colour"], None))
        n_rims += len(p["holes"])
        kinds.append(p["kind"])
        # lenses: a dark, even one (sunglasses) gets a sheet set back inside the rim showing the drawing's own lens
        # (dark, the eyes faint behind it), copied into free room of the colour map; without room, the face
        # painted straight behind it, darkened to the drawing's lens (as texproject.cap_lenses does)
        for hmask, (solid_lens, _colour, lum, _sd) in zip(p["holes"], p["lens"]):
            if not solid_lens:
                continue
            k = int(max(1, round(p["t"] / 2)))
            lm = cv2.dilate(hmask.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8))
            lm = cv2.GaussianBlur(lm.astype(np.float32), (0, 0), SMOOTH_PX) > 0.5
            p2 = _lens_cap(lm, bent)                   # (m, 3, 2) picture points
            if p2 is None:
                continue
            z_ = plane(p2[..., 0].ravel(), p2[..., 1].ravel()) - LENS_SET * D
            P3 = to3d(p2[..., 0].ravel(), p2[..., 1].ravel(), z_).reshape(-1, 3, 3)
            lenses.append({"tris": P3, "p2": p2, "mask": lm, "hole": hmask, "lum": lum})
            n_lens += 1
        # temples: a pair of glasses gets arms back along the side of the head from its outer ends
        if p["kind"] == "glasses":
            bar_h = max(TEMPLE_H * p["t"] / s, 0.006 * size * (HALF_DEPTH if p.get("half") else 1.0))
            bar_w = 0.8 * D
            starts = [(side, to3d(np.array([hx]), np.array([hy]), np.array([float(plane(hx, hy)[0]) - 0.5 * D]))[0])
                      for side, hx, hy in hinges]
            paths = [_temple(mesh, st, side, right, down, toward, fw, size, bar_h, bar_w, TEMPLE_GAP * head)
                     for side, st in starts]
            paths = _mirror_arms(paths, starts, right, toward)
            if _DEBUG.get("on"):
                _DEBUG["temples"] = paths
            for path in paths:
                path[0] = path[0] + 0.5 * D * toward     # start inside the frame, overlapping it
                bt = []
                for a, b in zip(path[:-1], path[1:]):
                    sd = np.cross(down, b - a)
                    sd = sd / max(np.linalg.norm(sd), 1e-12)
                    bt.append(_box_tris(a, b, down, sd, bar_h, bar_w))
                bt = np.concatenate(bt)
                groups.append((bt, np.cross(bt[:, 1] - bt[:, 0], bt[:, 2] - bt[:, 0]), p["frame_colour"], None))
                n_temples += 1
    if not groups:
        return {**res, "skipped": "eyewear found but nothing could be built on the model" +
                (f" ({'; '.join(notes)})" if notes else "")}

    # 4. colours: one free block of the colour map per frame colour, one free patch per lens
    base = T._image_array(gltf, binary, img_i)
    rgb = np.asarray(base.convert("RGB")).copy()
    tsize = rgb.shape[0]
    free = _free_map(uv, faces, tsize)
    flat_rects = []                                    # (x, y, w, h) to make flat in the normal map
    cols = []
    for _tr, _w, c, _uv in groups:
        if c is None:
            continue
        cl = T._lab(np.array([c], np.float64))[0]
        if not any(np.linalg.norm(cl - T._lab(np.array([q_], np.float64))[0]) < SAME_COLOUR_DE for q_ in cols):
            cols.append(c)
    h_ = BLOCK // 2
    col_uv = []
    for c in cols:
        spot = _alloc(free, BLOCK, BLOCK)
        if spot is None:
            return {**res, "skipped": "eyewear found but the colour map has no free room for its colours"}
        x0, y0 = spot
        rgb[y0:y0 + BLOCK, x0:x0 + BLOCK] = c
        flat_rects.append((x0, y0, BLOCK, BLOCK))
        col_uv.append(((x0 + h_ + 0.5) / tsize, (y0 + h_ + 0.5) / tsize))
    shared = None                                      # a lens patch the other lens can reuse, mirrored
    for L in lenses:
        ys_, xs_ = np.nonzero(L["mask"])
        bx, by = int(xs_.min()) - 2, int(ys_.min()) - 2
        bw, bh = int(xs_.max()) - bx + 3, int(ys_.max()) - by + 3
        spot = None
        for share in LENS_PATCH:                       # as big as the free room allows
            f = min(1.0, share * tsize / max(bw, bh))
            pw, ph = max(2, int(round(bw * f))), max(2, int(round(bh * f)))
            spot = _alloc(free, pw + 4, ph + 4)
            if spot is not None:
                break
        if spot is not None:
            crop = img[max(0, by):by + bh, max(0, bx):bx + bw].copy()
            hole = L["hole"][max(0, by):by + bh, max(0, bx):bx + bw]
            # what lies under the rim in the picture is the frame's black: the lens's own pixels spread over it
            crop = cv2.inpaint(crop, (~hole).astype(np.uint8), 3, cv2.INPAINT_TELEA)
            patch = cv2.resize(crop, (pw, ph), interpolation=cv2.INTER_AREA)
            patch = cv2.copyMakeBorder(patch, 2, 2, 2, 2, cv2.BORDER_REPLICATE)
            x0, y0 = spot
            rgb[y0:y0 + ph + 4, x0:x0 + pw + 4] = patch
            flat_rects.append((x0, y0, pw + 4, ph + 4))
            shared = (x0, y0, pw, ph)
            q = L["p2"]
            tx = x0 + 2 + (q[..., 0] - bx + 0.5) * (pw / bw) - 0.5
            ty = y0 + 2 + (q[..., 1] - by + 0.5) * (ph / bh) - 0.5
            L["uv"] = np.stack([(tx + 0.5) / tsize, (ty + 0.5) / tsize], axis=-1)
            continue
        if shared is not None:
            # no room for this one: the other lens's picture, mirrored (a pair's lenses are mirror images)
            x0, y0, pw, ph = shared
            q = L["p2"]
            tx = x0 + 2 + (1.0 - (q[..., 0] - bx + 0.5) / bw) * pw - 0.5
            ty = y0 + 2 + (q[..., 1] - by + 0.5) * (ph / bh) - 0.5
            L["uv"] = np.stack([(tx + 0.5) / tsize, (ty + 0.5) / tsize], axis=-1)
            continue
        # no room: the face straight behind, darkened (cap_lenses' way)
        flat = L["p2"].reshape(-1, 2)
        got = _bary_uv(flat, ids, xyp, faces, uv, R)
        if got is None:
            L["uv"] = None
            continue
        puv = got[0]
        inside = L["hole"][np.clip(flat[:, 1].round().astype(int), 0, R - 1),
                           np.clip(flat[:, 0].round().astype(int), 0, R - 1)]
        if inside.any() and (~inside).any():
            from scipy.spatial import cKDTree
            puv[~inside] = puv[inside][cKDTree(flat[inside]).query(flat[~inside], k=1, workers=-1)[1]]
        tuv = puv.reshape(-1, 3, 2)
        span = np.max(np.linalg.norm(tuv - tuv[:, :1], axis=2), axis=1)
        L["uv"] = np.where((span > T.LENS_UV_SPAN)[:, None, None], tuv[:, :1].repeat(3, axis=1), tuv)
        tys, txs, tf, tb = T._texel_map(uv, faces, tsize)
        tp = (pos[faces[tf]] * tb[:, :, None]).sum(1)
        qq = np.clip((np.stack([tp @ right, tp @ down], axis=1) * s + t).round().astype(int), 0, R - 1)
        sel = (ids[qq[:, 1], qq[:, 0]] == tf) & L["mask"][qq[:, 1], qq[:, 0]]
        if sel.sum() >= 20:
            col = rgb[tys[sel], txs[sel]].astype(np.float32)
            have = float(np.median(col @ np.array([0.299, 0.587, 0.114], np.float32)))
            k = float(np.clip(L["lum"] / max(have, 1.0), T.LENS_TINT_MIN, 1.0))
            if k < 0.95:
                rgb[tys[sel], txs[sel]] = np.clip(col * k + 0.5, 0, 255).astype(np.uint8)
    for L in lenses:
        if L.get("uv") is not None:
            groups.append((L["tris"], np.tile(toward, (len(L["tris"]), 1)), None, L["uv"]))
    if len(patches):
        # the holes closed: their own corners, the colour of the surface beside each (its middle's UV), flat
        ptri = pos[patches]
        pn = np.cross(ptri[:, 1] - ptri[:, 0], ptri[:, 2] - ptri[:, 0])
        puv = uv[faces[beside]].mean(1)
        groups.append((ptri, pn, None, np.repeat(puv[:, None, :], 3, axis=1)))
    img_out = Image.fromarray(rgb)
    if base.mode in ("RGBA", "LA"):
        img_out.putalpha(base.getchannel("A"))
    replace = {img_i: (T._png_bytes(img_out), "image/png")}
    mat = gltf["materials"][P["material"]] if "material" in P else {}
    for key, value in (("normalTexture", (128, 128, 255)), ("occlusionTexture", None)):
        tex = mat.get(key)
        if tex is None:
            continue
        ti = gltf["textures"][tex["index"]]["source"]
        if ti == img_i or ti in replace:
            continue
        timg = np.asarray(T._image_array(gltf, binary, ti).convert("RGB")).copy()
        f = timg.shape[1] / tsize
        for x0, y0, w0, h0 in flat_rects:
            sl = (slice(int(y0 * f), max(int(np.ceil((y0 + h0) * f)), int(y0 * f) + 1)),
                  slice(int(x0 * f), max(int(np.ceil((x0 + w0) * f)), int(x0 * f) + 1)))
            if value is None:
                timg[sl + (0,)] = 255                  # occlusion: none
            else:
                timg[sl] = value                       # normal map: flat
        replace[ti] = (T._png_bytes(Image.fromarray(timg)), "image/png")

    # 5. the triangles, wound outward, three corners each with the triangle's own (flat) normal
    Vs, Ns, UVs = [], [], []
    for tr, want, c, tuv in groups:
        n = np.cross(tr[:, 1] - tr[:, 0], tr[:, 2] - tr[:, 0])
        flip = (n * want).sum(1) < 0
        tr = tr.copy()
        tr[flip] = tr[flip][:, [0, 2, 1]]
        if tuv is None:
            cl = T._lab(np.array([c], np.float64))[0]
            ci = int(np.argmin([np.linalg.norm(cl - T._lab(np.array([q_], np.float64))[0]) for q_ in cols]))
            tuv = np.tile(col_uv[ci], (len(tr), 3, 1))
        else:
            tuv = tuv.copy()
            tuv[flip] = tuv[flip][:, [0, 2, 1]]
        n = np.cross(tr[:, 1] - tr[:, 0], tr[:, 2] - tr[:, 0])
        ln = np.linalg.norm(n, axis=1)
        good = ln > 1e-14
        Vs.append(tr[good].reshape(-1, 3))
        Ns.append(np.repeat(n[good] / ln[good, None], 3, axis=0))
        UVs.append(tuv[good].reshape(-1, 2))
    V, N, UVn = np.concatenate(Vs), np.concatenate(Ns), np.concatenate(UVs)
    tan = right[None] - (N @ right)[:, None] * N
    weak = np.linalg.norm(tan, axis=1) < 0.3
    tan[weak] = down[None] - (N[weak] @ down)[:, None] * N[weak]
    tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-12)
    nV = len(V)
    add = {"POSITION": V, "NORMAL": N, "TEXCOORD_0": UVn, "TANGENT": np.concatenate([tan, np.ones((nV, 1))], 1)}
    attrs = dict(P["attributes"])
    views_data = {}
    for name, ai in attrs.items():
        acc = gltf["accessors"][ai]
        old = T._accessor(gltf, binary, ai).astype(np.float32)
        if name in add:
            extra = np.asarray(add[name], np.float32)[:, :old.shape[1]]
        else:                                          # any other attribute: repeat its first value
            extra = np.repeat(old[:1], nV, axis=0)
        allv = np.concatenate([old, extra])
        views_data[acc["bufferView"]] = allv.astype(np.float32).tobytes()
        acc["count"] = len(allv)
        if name == "POSITION":
            acc["min"] = [float(v) for v in allv.min(axis=0)]
            acc["max"] = [float(v) for v in allv.max(axis=0)]
    iacc = gltf["accessors"][P["indices"]]
    idx = T._accessor(gltf, binary, P["indices"]).reshape(-1, 3).astype(np.int64)[keep].reshape(-1)
    allidx = np.concatenate([idx, np.arange(nV, dtype=np.int64) + len(pos)])     # the old eyewear's faces gone
    dt = np.uint32 if allidx.max() > 65535 or iacc["componentType"] == 5125 else np.uint16
    iacc["componentType"] = 5125 if dt == np.uint32 else 5123
    iacc["count"] = len(allidx)
    iacc.pop("min", None)
    iacc.pop("max", None)
    views_data[iacc["bufferView"]] = allidx.astype(dt).tobytes()
    T._write_glb(Path(out) if out else glb, gltf, binary, replace, views_data=views_data)
    ntri = nV // 3
    nrem = int(remove.sum())
    what = ", ".join(f"{kinds.count(k)} {k if kinds.count(k) == 1 else k + 'es' if k.endswith('s') else k + 's'}"
                     for k in sorted(set(kinds)))
    res.update(parts=n_rims, kinds=kinds, lenses=n_lens, temples=n_temples, triangles=ntri, removed=nrem,
               filled=int(len(patches)),
               note=f"eyewear rebuilt from the front drawing ({what}: {n_rims} rim{'s' if n_rims != 1 else ''}, "
                    f"{n_lens} lens{'es' if n_lens != 1 else ''}, {n_temples} temple arm"
                    f"{'s' if n_temples != 1 else ''}, {ntri} triangles; the model's own eyewear, {nrem} "
                    f"triangles, deleted)" + (f"; {'; '.join(notes)}" if notes else ""))
    return res
