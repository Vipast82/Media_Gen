"""Rebuild a badly shaped tail as a clean swept tube from the drawings (upright characters built from a front drawing).

A shape model working from one front drawing cannot see where a tail behind the character goes: the King (an upright
raccoon with a big ringed tail) came out with a "drumstick" tail in every one-drawing build of round 18 -- a thin stalk
through a notch in his cape hem, ending in a fat club lying on the ground beside him, its rings only painted blotches.
His SIDE drawing shows the tail plainly: thick, ringed, leaving his lower back and curving out and down behind him.
This step finds the model's tail, and when it is clearly wrong, replaces it with a tube swept along the tail the side
drawing shows:

  * the model's tail: extremities of the surface low and behind the body, followed back along the surface (geodesic
    bands from the tip, their "radius" from the band's area) until the band grows into the body; a drumstick shows as
    a fat club, then a thin neck, then the body. The tail is everything on the tip side of where the neck widens into
    the body;
  * the drawn tail: the side drawing, registered to the model's left view without its tail (texproject._fit_view), minus
    the body's silhouette, behind the body; its centreline from the body to the tip and its width along it;
  * clearly wrong (any one): a neck (drumstick), the tail lying on the ground where the drawing holds it clear, the tail
    far to one side where the drawings keep it on the midline, or its side outline far from the drawn tail's;
  * the new tail: circular sections (TUBE_SIDES sides) along the drawn centreline (Y and Z from the side drawing, X on
    the body's midline or the back drawing's offset), radius half the drawn width, started inside the body so it is
    joined, its tip closed; the old tail's triangles are taken out of the index list and the hole left is capped;
  * rings: the drawing's colour along the centreline is written into a small unused strip of the colour map, and the
    tube's UVs run along it (the normal map is made flat there).

Conservative: with no tail in the description or the drawing, no tail found on the model, or a tail that is close
enough to the drawing, nothing changes. Pure numpy / SciPy / OpenCV / PIL; reads and writes the GLB directly."""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

import texproject as T

log = logging.getLogger("media-mcp.tailfix")

# --- finding the model's tail
TAIL_LOW = 0.6          # a tail tip sits below this share of the model's height ...
TAIL_BEHIND = 0.05      # ... and behind the torso's centre by at least this share of the model's size
TAIL_TIPS = 24          # surface extremities looked at (furthest from the torso along the surface first)
TAIL_TIP_GAP = 0.08     # extremities closer than this (share of the size) are one
TAIL_BAND = 0.02        # geodesic band width (share of the size) the tail's thickness is read in
TAIL_REACH = 1.2        # the tail is followed at most this far along the surface (share of the size)
TAIL_MIN_LEN = 0.12     # a tail shorter than this (share of the size) is a stub: left alone
TAIL_MAX_SHARE = 0.25   # a "tail" holding more of the surface than this is not a tail
NECK_RATIO = 0.55       # a band this much thinner than the thickest band beyond it makes a neck (drumstick stalk)
NECK_GROW = 1.5         # the tail ends where the bands have grown this much past the neck (the rump)
WAIST = 0.8             # a fat tail that thins to this share of its thickest before the body widens again ends there
END_GROW = 1.5          # no neck: the tail ends where a band is this much thicker than the tail a little before it
# --- reading the drawn tail
FIT_MIN = 0.6           # side drawing to tail-less body outline match (IoU) needed to read the tail from it
DRAWN_MIN = 0.008       # the drawn tail covers at least this share of the drawing
DRAWN_OPEN = 0.012      # slivers thinner than this (share of the picture) between the outlines are not a tail
DRAWN_TOUCH = 0.02      # the drawn tail reaches within this (share of the picture) of the body's outline
TAIL_SECTIONS = 26      # sections along the drawn centreline
ROOT_SPAN = 0.15        # the first share of the centreline is at least as thick as the tail just beyond it
END_SHOULDER = 0.8      # from where the tail first thins below this share of its thickest, the tip is an ellipse
# --- clearly wrong
GROUND = 0.03           # a tail reaching this close to the ground (share of the height) lies on it ...
DRAWN_CLEAR = 0.08      # ... which is wrong when the drawn tail stays this far clear of it
SIDEWAYS = 0.15         # the tail's middle this far (share of the size) to one side of the midline the drawings keep it on
CLUB_DRAWN = 2.5        # a neck is the model's fault unless the drawing is this much thicker at the club than
                        # along the stalk
SEPARATE_IN_BODY = 0.35 # at most this share of the part taken out may lie where the side drawing has the body
TUBE_MAX_GROW = 1.8     # the drawn tail at most this many times as thick as the model's thickest tail band
STUB_FIT = 0.7          # no separate tail on the model: the side drawing fits the whole model this well, ...
STUB_OPEN = 0.05        # ... the drawn tail beyond the model is thicker than this (share of the picture), ...
STUB_DRAWN = 0.04       # ... covers this share of the drawn figure ...
STUB_SHORT = 0.08       # ... and reaches this much further back than the model (share of the size)
RING_TONE = 18.0        # a ring is this much lighter or darker (0-255) than its neighbour
RING_DRAWN = 2          # the side drawing changes tone at least this often along a ringed tail ...
RING_MODEL = 1          # ... and a model's tail that does so at most this often has lost its rings
RING_ON_TAIL = 0.4      # rings go only on a part that covers the drawn tail this well in the side view (5.68.1: the middle of
#                         the King's cape was taken for his tail, 0.21, and got the rings; the Baroness's tail has 0.55)
RING_FAINT = 0.75        # ... or bands this much weaker than the drawn ones
NOTCH_SPAN = 0.025      # the drawing's outline turns inward by NOTCH_TURN degrees within this (share of the picture)
NOTCH_TURN = 40.0       # ... where a tail leaves the body
SHORT_OF_DRAWN = 0.6     # a tail shorter than this share of the drawn one is reported when nothing could be done
STUB_HUE = 18.0         # a drawn colour this far in hue from the tail's outer half is another part's (a cape's hem)
STUB_ROOT = 0.7         # the new tail's root on the rump, as a share of its thickness where it comes into view
MAX_HOLES = 2           # taking the old tail off may open at most this many holes
ATTACH_REACH = 1.5      # the old tail's hole lies within this many root radii of the new tail's centreline
BACK_CENTRED = 0.04     # a tail the back drawing shows this close to the midline (share of the size) is centred
# --- the new tail
TUBE_SIDES = 16         # sides of each circular section
TUBE_SINK = 0.9         # the tube starts this many root radii inside the body (joined, no gap)
ROOT_BEND = 0.95        # it starts at the old tail's root instead when that lies this straight (cosine) behind the drawn
                        # root: a sharper bend would fold the first sections into each other
TUBE_MIN_R = 0.004      # smallest section radius (share of the size) before the tip point
STRIP_W, STRIP_H = 72, 8     # colour-map strip: 64 texels of rings along the tail and 8 for the old hole's cap
STRIP_RING_W = 64
STRIP_MARGIN = 3        # the strip keeps this many texels from every texel a triangle uses
STRIP_FITS = ((STRIP_H, STRIP_MARGIN), (5, 3), (3, 3), (5, 2), (3, 2), (3, 1))     # (height, margin), the first that fits:
#                         a full colour map has no 72 x 8 gap (the King's build on 5.67.2 kept his stub for that)
FLAT_NORMAL = (128, 128, 255)
CAP_DIMPLE = 0.3        # the old hole's cap is pushed this share of its radius into the body

_RINGED = re.compile(r"\b(?:ring(?:ed|s)?|strip(?:ed|es|y)|band(?:ed|s))\b[^.;]{0,40}\btails?\b|"
                     r"\btail\b[^.;]{0,40}\b(?:rings?|ringed|stripes?|striped|bands?|banded)\b", re.I)
_TAIL_WORD = re.compile(r"\btails?\b|\btailed\b", re.I)


# ------------------------------------------------------------------ the model's tail

def _mesh(glb: Path) -> dict:
    """The textured primitive with a welded surface graph (texproject._load / _weld)."""
    from scipy import sparse
    gltf, binary, pos, faces, uv, nrm, img_i = T._load(glb)
    inv, wf, nw = T._weld(pos, faces)
    wpos = np.zeros((nw, 3))
    wpos[inv] = pos
    e = np.unique(np.sort(np.concatenate([wf[:, [0, 1]], wf[:, [1, 2]], wf[:, [2, 0]]]), axis=1), axis=0)
    e = e[e[:, 0] != e[:, 1]]
    ln = np.linalg.norm(wpos[e[:, 0]] - wpos[e[:, 1]], axis=1) + 1e-12
    G = sparse.coo_matrix((np.r_[ln, ln], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(nw, nw)).tocsr()
    fa = 0.5 * np.linalg.norm(np.cross(pos[faces[:, 1]] - pos[faces[:, 0]], pos[faces[:, 2]] - pos[faces[:, 0]]), axis=1)
    y0, h = float(pos[:, 1].min()), float(np.ptp(pos[:, 1])) or 1.0
    size = float(np.ptp(pos, axis=0).max()) or 1.0
    band = (wpos[:, 1] > y0 + 0.3 * h) & (wpos[:, 1] < y0 + 0.7 * h)
    torso = np.median(wpos[band] if band.sum() > 10 else wpos, axis=0)
    torso[1] = y0 + 0.5 * h
    return dict(gltf=gltf, binary=binary, pos=pos, faces=faces, uv=uv, nrm=nrm, img_i=img_i, inv=inv, wf=wf,
                wpos=wpos, G=G, fa=fa, y0=y0, h=h, size=size, torso=torso)


def _restrict(m: dict, keep: np.ndarray) -> dict:
    """The mesh dict with only the faces `keep` (the surface graph rebuilt over them)."""
    from scipy import sparse
    wf, wpos = m["wf"][keep], m["wpos"]
    nw = len(wpos)
    e = np.unique(np.sort(np.concatenate([wf[:, [0, 1]], wf[:, [1, 2]], wf[:, [2, 0]]]), axis=1), axis=0)
    e = e[e[:, 0] != e[:, 1]]
    ln = np.linalg.norm(wpos[e[:, 0]] - wpos[e[:, 1]], axis=1) + 1e-12
    G = sparse.coo_matrix((np.r_[ln, ln], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(nw, nw)).tocsr()
    return {**m, "faces": m["faces"][keep], "wf": wf, "fa": m["fa"][keep], "G": G}


def _profile(m: dict, tip: int) -> tuple:
    """Geodesic bands from the tip: (face distance, smoothed band radius per band). A band's radius is its area over
    its width and 2 pi: a tube's cross-section radius."""
    from scipy.sparse.csgraph import dijkstra
    bw = TAIL_BAND * m["size"]
    d = dijkstra(m["G"], indices=tip, limit=TAIL_REACH * m["size"])
    fd = d[m["wf"]].max(axis=1)
    nb = int(TAIL_REACH / TAIL_BAND)
    k = np.where(np.isfinite(fd), np.floor(fd / bw), nb).astype(int)
    ok = k < nb
    r = np.bincount(k[ok], weights=m["fa"][ok], minlength=nb)[:nb] / bw / (2 * np.pi)
    rs = np.convolve(np.pad(r, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    return fd, rs


def _tail_end(rs: np.ndarray) -> tuple:
    """Where the tail meets the body in a band profile: (end band or None, neck ratio or None, neck band).

    Without a neck the tail ends where the bands grow well past anything the tail had (END_GROW), looked for once
    the tip's own swelling from a point has levelled off (5.38.x took that swelling for the body and cut Capo's fat
    tail one club-width from its tip). A drumstick's neck counts only before that end: a dip further on is the body's
    own shape (the Weasel's hips)."""
    n = len(rs)
    run = np.maximum.accumulate(rs)
    start = next((k for k in range(3, n) if rs[k] < 1.2 * max(rs[k - 2], 1e-12)), n)
    # 5.68.1: never measured against the tip itself: the Baroness's tail was cut at half its length, just past its point
    plain = next((k for k in range(max(start, 4), n) if rs[k] >= END_GROW * max(run[max(k - 3, start)], 1e-12)), None)
    # a drumstick: a band much thinner than the club beyond it, and the body (thicker than the club) further on
    best, k2 = None, None
    for k in range(max(start, 4), (plain if plain is not None else n) - 1):
        ratio = rs[k] / max(run[k], 1e-12)
        if ratio < NECK_RATIO and rs[k:].max() > run[k] and (best is None or ratio < best):
            best, k2 = ratio, k
    if k2 is not None:
        for k in range(k2 + 1, n):
            if rs[k] >= NECK_GROW * rs[k2]:
                return k, round(float(best), 2), k2
    return plain, None, None


def _tail_waist(rs: np.ndarray) -> Optional[int]:
    """Where a fat tail ends that thins only a little to its root and then widens slowly into a skirt: its thinnest band
    before the body (5.70.0: BS-BARONESS has no jump anywhere for _tail_end, so her tail was no candidate and her leg was)."""
    n = len(rs)
    top = next((k for k in range(3, n) if rs[k] < 1.2 * max(rs[k - 2], 1e-12)), n)
    if top >= n:
        return None
    for k in range(top, n):
        if rs[k] > rs[top]:
            if rs[top:k + 1].min() <= WAIST * rs[top]:
                return top + int(np.argmin(rs[top:k + 1]))
            top = k
    return None


def find_tail(glb: Path, m: Optional[dict] = None, waist: bool = False) -> list:
    """Tail candidates on the model (see TAIL_*): surface extremities low and behind the torso, each followed back
    along the surface to where it meets the body. -> [{"tip", "faces" (bool per face), "length", "neck", "end",
    "lowest", "centre", "share"}], the furthest tip first; one per tail-like region. waist: a tail without
    a clear end counts too, up to its thinnest place (_tail_waist)."""
    from scipy.sparse.csgraph import dijkstra
    m = m or _mesh(Path(glb))
    wpos, size, h, y0, torso = m["wpos"], m["size"], m["h"], m["y0"], m["torso"]
    seed = int(np.argmin(np.linalg.norm(wpos - torso, axis=1)))
    d0 = dijkstra(m["G"], indices=seed)
    order = np.argsort(-np.where(np.isfinite(d0), d0, -1))
    tips: list = []
    for v in order:
        if not np.isfinite(d0[v]) or len(tips) >= TAIL_TIPS:
            break
        p = wpos[v]
        if p[1] > y0 + TAIL_LOW * h or p[2] > torso[2] - TAIL_BEHIND * size:
            continue
        if all(np.linalg.norm(p - wpos[u]) > TAIL_TIP_GAP * size for u in tips):
            tips.append(int(v))
    out: list = []
    total = float(m["fa"].sum()) or 1.0
    for v in tips:
        if any(c["vert"][v] for c in out):
            continue                                     # on a tail already found
        fd, rs = _profile(m, v)
        end, neck, k2 = _tail_end(rs)
        if end is None and waist:
            end = _tail_waist(rs)
        if end is None:
            continue
        length = end * TAIL_BAND * size
        sel = fd < length
        share = float(m["fa"][sel].sum() / total)
        if length < TAIL_MIN_LEN * size or share > TAIL_MAX_SHARE or not sel.any():
            continue
        vert = np.zeros(len(wpos), bool)
        vert[np.unique(m["wf"][sel])] = True
        tp = m["pos"][m["faces"][sel]].reshape(-1, 3)
        w = np.repeat(m["fa"][sel], 3)
        bw = TAIL_BAND * size

        def band_centre(k):
            b = (fd >= k * bw) & (fd < (k + 1) * bw)
            return m["pos"][m["faces"][b]].reshape(-1, 3).mean(0) if b.any() else None
        club_k = int(np.argmax(rs[:k2])) if k2 is not None and k2 > 0 else None
        out.append({"tip": wpos[v], "faces": sel, "vert": vert, "length": round(length / size, 3), "neck": neck,
                    "neck_r": round(float(rs[k2]) / size, 4) if k2 is not None else None,
                    "neck_at": band_centre(k2) if k2 is not None else None,
                    "club_at": band_centre(club_k) if club_k is not None else None,
                    "stalk_at": [p_ for p_ in (band_centre(k) for k in range(club_k + 1, k2 + 1)) if p_ is not None]
                    if club_k is not None else [],
                    "thickest": float(rs[:end].max()),
                    "lowest": round(float((tp[:, 1].min() - y0) / h), 3),
                    "centre": (tp * w[:, None]).sum(0) / max(w.sum(), 1e-12), "share": round(share, 3),
                    "profile": rs})
    return out


# ------------------------------------------------------------------ the drawn tail

def _view(m: dict, view: str, faces_sel: np.ndarray):
    """(xy0, depth) of the positions in a view's picture plane, and the faces selected."""
    right, down, toward = T._basis(view)
    pos = m["pos"]
    return np.stack([pos @ right, pos @ down], axis=1), -(pos @ toward), m["faces"][faces_sel]


def _load_drawing(path) -> Optional[np.ndarray]:
    if not path or not Path(path).is_file():
        return None
    return np.asarray(Image.open(path).convert("RGB").resize((T.RES, T.RES), Image.LANCZOS))


def _register(m: dict, body: np.ndarray, img: np.ndarray, view: str) -> Optional[dict]:
    """The drawing laid onto the tail-less body's outline in a view: texproject._fit_view (one scale, set by the
    height), then the picture's x stretched to match the body's width row by row above the tail (a one-drawing build
    is stretched front to back to match the side drawing's length, tail included, so its body comes out deeper than
    the drawn one). -> {"sc": (sx, sy), "t": (tx, ty), "iou", "sil", "drawing", "xy", "depth", "f"}: pixels =
    xy * sc + t."""
    xy, depth, f = _view(m, view, body)
    used = np.unique(f)
    dm = T._drawing_mask(img)
    fit = T._fit_view(xy[used], depth[used], np.searchsorted(used, f), dm)
    if not fit:
        return None
    import cv2
    s, t, _iou = fit
    R = T.RES
    sc, tt = np.array([s, s], float), np.array(t, float)
    # the search: both scales and both offsets on a 256-px grid, the outlines compared everywhere but behind and
    # below the body's middle, where the drawn tail is (the model's is gone)
    small = 256
    k = small / R
    tgt = cv2.resize(dm.astype(np.uint8), (small, small), interpolation=cv2.INTER_NEAREST) > 0
    ys_, xs_ = np.nonzero(tgt)
    top, bot = ys_.min(), ys_.max()
    upper = ys_ < top + 0.5 * (bot - top)
    cx = float(np.median(xs_[upper]))
    yy, xx = np.mgrid[0:small, 0:small]
    weigh = ~((xx > cx) & (yy > top + 0.5 * (bot - top)))
    tw = tgt & weigh
    c = sc[0] * k * 2.0
    lo = xy[np.unique(f)].min(axis=0)
    n2 = int(np.ceil(float(np.ptp(xy[np.unique(f)], axis=0).max()) * c) + 16)
    o = 8.0 - lo * c
    sil2 = (T._render(xy * c + o, depth, f, n2)[0] >= 0).astype(np.float32)
    best = (-1.0, 1.0, 1.0, 0.0, 0.0)
    base_t = tt * k
    cen = (xy[np.unique(f)].min(axis=0) + xy[np.unique(f)].max(axis=0)) / 2
    for ax in (0.85, 0.89, 0.93, 0.97, 1.0, 1.03, 1.07):
        for ay in (0.9, 0.93, 0.96, 1.0, 1.03):
            for dx in range(-24, 25, 4):
                for dy in range(-16, 17, 4):
                    # pixels(small) = xy * (sc*k*a) + t', with the scale taken about the body's centre
                    S = sc * k * np.array([ax, ay])
                    tp = base_t + sc * k * cen - S * cen + np.array([dx, dy])
                    A = S / c
                    B = tp - o * A
                    mm = cv2.warpAffine(sil2, np.float32([[A[0], 0, B[0]], [0, A[1], B[1]]]), (small, small),
                                        flags=cv2.INTER_LINEAR) > 0.5
                    mw = mm & weigh
                    u = np.logical_or(mw, tw).sum()
                    v = float(np.logical_and(mw, tw).sum() / u) if u else 0.0
                    if v > best[0]:
                        best = (v, ax, ay, dx, dy)
    _v, ax, ay, dx, dy = best
    S = sc * np.array([ax, ay])
    tt = tt + sc * cen - S * cen + np.array([dx, dy]) / k
    sc = S
    sil = T._render(xy * sc + tt, depth, f, R)[0] >= 0
    iou = T._iou(sil & cv2.resize(weigh.astype(np.uint8), (R, R), interpolation=cv2.INTER_NEAREST).astype(bool),
                 dm & cv2.resize(weigh.astype(np.uint8), (R, R), interpolation=cv2.INTER_NEAREST).astype(bool))
    return {"sc": sc, "t": tt, "iou": round(float(iou), 3), "sil": sil, "drawing": dm, "xy": xy, "depth": depth,
            "f": f}


def _drawn_tail(m: dict, body: np.ndarray, img: np.ndarray, view: str = "left") -> Optional[dict]:
    """The tail in a side drawing: the drawing registered to the tail-less body's outline (_register), minus that
    outline, behind it and touching it. -> {"mask", "body" (silhouette), "sc", "t", "iou"} or None."""
    import cv2
    reg = _register(m, body, img, view)
    if reg is None or reg["iou"] < FIT_MIN:
        return None
    R = T.RES
    sil, dm = reg["sil"], reg["drawing"]
    k = max(3, int(DRAWN_OPEN * R)) | 1
    rest = dm & ~cv2.dilate(sil.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    rest = cv2.morphologyEx(rest.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, st, cen = cv2.connectedComponentsWithStats(rest, connectivity=8)
    if n <= 1:
        return None
    near = cv2.dilate(sil.astype(np.uint8), np.ones((int(DRAWN_TOUCH * R) * 2 + 1,) * 2, np.uint8)).astype(bool)
    sx = float(np.nonzero(sil)[1].mean())
    ys_ = np.nonzero(sil)[0]
    top, bot = float(ys_.min()), float(ys_.max())
    best = None
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA]
        if a < DRAWN_MIN * R * R or not (near & (lab == i)).any():
            continue
        # behind the body (the left view's picture x runs toward the back) and below the shoulders
        if cen[i][0] <= sx or cen[i][1] < top + 0.3 * (bot - top):
            continue
        if best is None or a > st[best, cv2.CC_STAT_AREA]:
            best = i
    if best is None:
        return None
    red = lab == best
    tail, body = red, sil
    # the model's rump can stand further back than the drawn one and hide the tail's root: the drawn tail is cut from
    # the drawn body along the chord between the two places the seam meets the drawing's outline (the notch under
    # the cape and the one at the heel), not along the model's outline
    seam = red & cv2.dilate(sil.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    bgd = cv2.distanceTransform(dm.astype(np.uint8), cv2.DIST_L2, 5)
    sy, sx_ = np.nonzero(seam)
    if len(sx_) >= 10:
        pts = np.stack([sx_, sy], 1).astype(np.float64)
        # the seam's two ends (along its main direction), each at its pixel nearest the drawing's outline
        ax_ = np.linalg.svd(pts - pts.mean(0), full_matrices=False)[2][0]
        along = (pts - pts.mean(0)) @ ax_
        lo_q, hi_q = np.percentile(along, [12, 88])
        ends = []
        for sel in (along <= lo_q, along >= hi_q):
            q = pts[sel]
            ends.append(q[int(np.argmin(bgd[q[:, 1].astype(int), q[:, 0].astype(int)]))])
        A, B = ends
        if np.linalg.norm(A - B) > 0.03 * R and max(bgd[int(A[1]), int(A[0])], bgd[int(B[1]), int(B[0])]) <= 0.02 * R:
                u = (B - A) / np.linalg.norm(B - A)
                def out_to_edge(p, step):
                    """Walk from p along step until outside the drawing (the chord must cut it right through)."""
                    for _k in range(int(0.06 * R)):
                        q = np.clip(p.astype(int), 0, R - 1)
                        if not dm[q[1], q[0]]:
                            break
                        p = p + step
                    return p + 2 * step
                cut = dm.astype(np.uint8).copy()
                cv2.line(cut, tuple(int(v) for v in out_to_edge(A, -u)), tuple(int(v) for v in out_to_edge(B, u)), 0, 3)
                n2, lab2 = cv2.connectedComponents(cut, connectivity=4)
                ids_, cnt = np.unique(lab2[red & (lab2 > 0)], return_counts=True)
                if len(ids_):
                    full = lab2 == ids_[np.argmax(cnt)]
                    if red.sum() <= full.sum() <= 3 * red.sum() and full.sum() < 0.35 * dm.sum():
                        tail = full | red
                        body = dm & ~cv2.dilate(tail.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    return {**reg, "mask": tail, "body": body, "outside": red}


def _geodesic(mask: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """Distance in pixels from the seed pixels, walking inside the mask (8 neighbours, diagonal steps sqrt 2), as
    scipy's Dijkstra on the pixel graph; inf outside the mask or out of reach. (skimage's MCP did this before; the
    media-mcp image has no scikit-image.)"""
    from scipy import sparse
    from scipy.sparse.csgraph import dijkstra
    h, w = mask.shape
    idx = -np.ones((h, w), np.int64)
    ys, xs = np.nonzero(mask)
    idx[ys, xs] = np.arange(len(ys))
    rows, cols, wts = [], [], []
    for dy, dx, c in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, 2 ** 0.5), (1, -1, 2 ** 0.5)):
        y2, x2 = ys + dy, xs + dx
        ok = (y2 >= 0) & (y2 < h) & (x2 >= 0) & (x2 < w)
        a, b = idx[ys[ok], xs[ok]], idx[y2[ok], x2[ok]]
        keep = b >= 0
        rows.append(a[keep]); cols.append(b[keep]); wts.append(np.full(int(keep.sum()), c))
    n = len(ys)
    G = sparse.coo_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
    src = idx[seeds & mask]
    out = np.full((h, w), np.inf)
    if n == 0 or len(src) == 0:
        return out
    d = dijkstra(G, directed=False, indices=src, min_only=True)
    out[ys, xs] = d
    return out


def _centreline(tail: np.ndarray, body: np.ndarray, n: int = TAIL_SECTIONS) -> Optional[tuple]:
    """Centreline of a drawn tail mask from where it leaves the body to its tip. The mask is walked out from the seam
    with the body (geodesic distance inside it, _geodesic); in each band of that distance the centreline point is
    the band's medial point (largest inscribed circle), and the radius is that circle's: the circles along a medial
    line fill the drawn shape; the final radius is the chord across the line. (The mask's skeleton was tried first: a tail cut flat at the seam has a fork at the
    seam, and the path through it zigzags.) Where the inscribed circle reaches the seam the width is cut short by it,
    so the root takes the radius of the first point clear of it. -> (points (n, 2) in pixels, radii (n,) in pixels;
    root first) or None."""
    import cv2
    R = T.RES
    touch = cv2.dilate(body.astype(np.uint8), np.ones((int(DRAWN_TOUCH * R) * 2 + 1,) * 2, np.uint8)).astype(bool)
    seam = tail & cv2.dilate(body.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if seam.sum() < 3:
        seam = tail & touch
    if seam.sum() < 3:
        return None
    sm = cv2.GaussianBlur(tail.astype(np.float32), (0, 0), 3) > 0.5          # a smooth outline
    sm |= seam
    dt_in = cv2.distanceTransform(sm.astype(np.uint8), cv2.DIST_L2, 5)
    # the medial point is picked by the distance to the drawing's background (the seam is not an edge): near the
    # seam the circle inside the tail alone is squeezed against it and its centre slides along the seam
    whole = cv2.morphologyEx((sm | body).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))  # no seam gap
    dt_bg = cv2.distanceTransform(whole, cv2.DIST_L2, 5)
    g = _geodesic(sm, seam)
    g = np.where(sm & np.isfinite(g), g, np.nan)
    L = float(np.nanmax(g)) if np.isfinite(g).any() else 0.0
    if L < 10:
        return None
    pts, rad = [], []
    edges = np.linspace(0.0, L, 2 * n + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        band = sm & (g >= a) & (g < b)
        if band.sum() < 3:
            continue
        v = dt_bg[band]
        top = band & (dt_bg >= v.max() * 0.95)
        yy, xx = np.nonzero(top)
        pts.append([xx.mean(), yy.mean()])
        rad.append(float(dt_in[band].max()))
    ty, tx = np.unravel_index(int(np.nanargmax(g)), g.shape)
    pts.append([float(tx), float(ty)])
    rad.append(0.0)
    # keep the line going toward the tip: round the end the bands are arcs, and an arc's medial point can sit at its
    # end, beside or behind the last one (d5's line looped back on itself there)
    tip = np.array(pts[-1])
    keep = [0]
    for i in range(1, len(pts)):
        p, q = np.array(pts[i]), np.array(pts[keep[-1]])
        if i == len(pts) - 1 or ((p - q) @ (tip - q) > 0 and np.linalg.norm(tip - p) < np.linalg.norm(tip - q)):
            keep.append(i)
    P, Rr = np.array(pts, np.float64)[keep], np.array(rad)[keep]
    # widths cut short by the seam: a circle that reaches the body's outline
    bd = cv2.distanceTransform((~touch).astype(np.uint8), cv2.DIST_L2, 5)
    clear = np.nonzero(bd[np.clip(P[:, 1].astype(int), 0, R - 1), np.clip(P[:, 0].astype(int), 0, R - 1)]
                       > Rr * 0.9)[0]
    if len(clear) and clear[0] > 0:
        Rr[:clear[0]] = np.maximum(Rr[:clear[0]], Rr[clear[0]])
    # resample by length (n sections), then smooth the line (the band centres wander by a pixel or two)
    seg = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    if seg[-1] < 5:
        return None
    t_ = np.linspace(0.0, 1.0, n)
    s = seg[-1] * (0.5 * t_ + 0.5 * (1.0 - (1.0 - t_) ** 2))   # closer together toward the rounded tip
    Pn = np.stack([np.interp(s, seg, P[:, 0]), np.interp(s, seg, P[:, 1])], axis=1)
    Rn = np.interp(s, seg, Rr)
    for _ in range(2):
        Pn[1:-1] = (Pn[:-2] + 2 * Pn[1:-1] + Pn[2:]) / 4
    # the width across the line (a chord square to it through the drawn tail), not the inscribed circle: round
    # sections square to the line then give back the drawn outline, an egg-shaped end included (circles shrinking
    # along the line leave the sections too thin there, a cone); the line moves to the chords' middles
    sm_line = Pn.copy()
    for _ in range(6):
        sm_line[1:-1] = (sm_line[:-2] + 2 * sm_line[1:-1] + sm_line[2:]) / 4
    tg = np.gradient(sm_line, axis=0)
    tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-9)
    nr = np.stack([-tg[:, 1], tg[:, 0]], axis=1)
    reach = np.zeros((len(Pn), 2))
    for side, sgn in ((0, 1.0), (1, -1.0)):
        for i in range(len(Pn)):
            d = 0.0
            while d < 0.4 * R:
                qi = np.clip((Pn[i] + sgn * (d + 1.0) * nr[i]).round().astype(int), 0, R - 1)
                if not sm[qi[1], qi[0]]:
                    break
                d += 1.0
            reach[i, side] = d
    Rc = reach.sum(1) / 2.0
    shift = np.clip((reach[:, 0] - reach[:, 1]) / 2.0, -0.3 * Rc, 0.3 * Rc)
    shift = np.convolve(np.pad(shift, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    shift *= np.clip((0.85 - np.linspace(0, 1, len(shift))) / 0.25, 0, 1)   # none round the tip (the chords
    # there run along the end, and a shifted point lands behind its neighbours)
    Pn[1:-1] = Pn[1:-1] + (shift[:, None] * nr)[1:-1]
    Rc = np.convolve(np.pad(Rc, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    Rn = np.where(Rc > 0, Rc, Rn)
    k = max(1, int(round(ROOT_SPAN * len(Rn))))      # chords at the seam run out through it: the root is as thick
    Rn[:k] = np.maximum(Rn[:k], Rn[k])                # as the tail just clear of it
    # the end: an elliptical arc from the shoulder (where the tail has thinned to END_SHOULDER of its thickest) to
    # the tip, like the drawn round end; the chords there catch every wobble of the outline's last pixels
    sl = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Pn, axis=0), axis=1))]
    top = int(np.argmax(Rn[: max(2, int(0.7 * len(Rn)))]))   # the thickest, away from the chords along the end
    thin = np.nonzero(Rn[top:] < END_SHOULDER * Rn[top])[0]
    q = max(top, top + int(thin[0]) - 1) if len(thin) else len(Rn) - 2
    if q < len(Rn) - 2 and sl[-1] > sl[q]:
        u = (sl[q + 1:] - sl[q]) / (sl[-1] - sl[q])
        Rn[q + 1:] = Rn[q] * np.sqrt(np.clip(1.0 - u ** 2, 0.0, 1.0))
        # and straight from the shoulder to the tip: a line that hooks round the end (d5) folds the sections
        Pn[q + 1:] = Pn[q] + u[:, None] * (Pn[-1] - Pn[q])
    Rn[-1] = 0.0
    return Pn, Rn


def _back_offset(m: dict, body: np.ndarray, img: Optional[np.ndarray], y_lo: float, y_hi: float,
                 mid: float) -> Optional[float]:
    """The drawn tail's sideways offset from the body's midline X = mid, from the back drawing: where the part of the
    drawing standing out from the tail-less body's outline between heights y_lo and y_hi lies (a tail swept to one
    side, or its tip showing below the body), or 0.0 when nothing stands out there (the tail hangs straight down
    behind, in front of the body's outline) or what stands out is within BACK_CENTRED of the midline. None without a
    back drawing or when it does not register."""
    import cv2
    if img is None:
        return None
    reg = _register(m, body, img, "back")
    if reg is None or reg["iou"] < FIT_MIN:
        return None
    R = T.RES
    sc, t = reg["sc"], reg["t"]
    rest = reg["drawing"] & ~cv2.dilate(reg["sil"].astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    py0, py1 = int(np.clip(-y_hi * sc[1] + t[1], 0, R - 1)), int(np.clip(-y_lo * sc[1] + t[1], 0, R - 1))
    band = np.zeros_like(rest)
    band[min(py0, py1): max(py0, py1) + 1] = True
    k = max(3, int(DRAWN_OPEN * R)) | 1
    rest = cv2.morphologyEx((rest & band).astype(np.uint8), cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, st, cen = cv2.connectedComponentsWithStats(rest, connectivity=8)
    big = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= DRAWN_MIN * R * R]
    if not big:
        return 0.0
    i = max(big, key=lambda j: st[j, cv2.CC_STAT_AREA])
    right = T._basis("back")[0]                         # picture x runs along -X from the back
    x = float((cen[i][0] - t[0]) / sc[0]) * float(np.sign(right[0]))
    off = x - mid
    return 0.0 if abs(off) < BACK_CENTRED * m["size"] else off


def _hole_loops(m: dict, removed: np.ndarray) -> list:
    """Boundary loops the removed faces leave in the kept surface: [directed welded edges (a, b) as the kept faces
    run them], one list per loop."""
    wf = m["wf"]
    kept = wf[~removed]
    rem = wf[removed]
    de = np.concatenate([kept[:, [0, 1]], kept[:, [1, 2]], kept[:, [2, 0]]])
    de = de[de[:, 0] != de[:, 1]]
    have = set(map(tuple, de.tolist()))
    re_ = np.concatenate([rem[:, [0, 1]], rem[:, [1, 2]], rem[:, [2, 0]]])
    rem_set = set(map(tuple, np.sort(re_, axis=1).tolist()))
    nxt: dict = {}
    for a, b in de.tolist():
        if (b, a) not in have and (min(a, b), max(a, b)) in rem_set:
            nxt.setdefault(a, b)
    loops, seen = [], set()
    for start in list(nxt):
        if start in seen:
            continue
        loop, a = [], start
        while a in nxt and a not in seen:
            seen.add(a)
            loop.append((a, nxt[a]))
            a = nxt[a]
        if len(loop) >= 3:
            loops.append(loop)
    return loops


def _free_strip(uv: np.ndarray, faces: np.ndarray, size: int, w: int, h: int,
                margin: int = STRIP_MARGIN) -> Optional[tuple]:
    """Top-left texel (x, y) of a w x h rectangle of the colour map no triangle uses, margin texels clear of
    every used texel (texproject._texel_map), or None."""
    import cv2
    ys, xs, _f, _b = T._texel_map(uv, faces, size)
    used = np.zeros((size, size), np.uint8)
    used[ys, xs] = 1
    k = 2 * margin + 1
    used = cv2.dilate(used, np.ones((k, k), np.uint8))
    used[:margin] = used[-margin:] = 1
    used[:, :margin] = used[:, -margin:] = 1
    ii = cv2.integral(used)
    s = ii[h:, w:] - ii[:-h, w:] - ii[h:, :-w] + ii[:-h, :-w]
    fy, fx = np.nonzero(s == 0)
    if not len(fx):
        return None
    # the free spot furthest from used texels' bulk is not needed: the first one in reading order is enough
    j = int(np.lexsort((fx, fy))[0])
    return int(fx[j]), int(fy[j])


def _frames(C: np.ndarray) -> tuple:
    """Tangents and parallel-transported normals / binormals along a polyline (no twist)."""
    tg = np.gradient(C, axis=0)
    tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-12)
    ref = np.array([1.0, 0.0, 0.0]) if abs(tg[0, 0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    n0 = ref - tg[0] * (ref @ tg[0])
    N = [n0 / np.linalg.norm(n0)]
    for i in range(1, len(C)):
        n = N[-1] - tg[i] * (N[-1] @ tg[i])
        nn = np.linalg.norm(n)
        N.append(n / nn if nn > 1e-9 else N[-1])
    N = np.array(N)
    return tg, N, np.cross(tg, N)


def _tube(C: np.ndarray, r: np.ndarray, sides: int = TUBE_SIDES, cap_rings: int = 3) -> tuple:
    """A closed tube round the centreline C with radii r (the drawn widths square to the line), its sections round,
    running to the last section with a width; a half-sphere of that section's radius rounds the tip off. The root is
    closed with a fan. -> (vertices, normals, tangents (along the tail), arc length from the root per vertex, triangles facing
    outward)."""
    seg = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    e = max(1, int(np.nonzero(r > 0)[0].max()) if (r > 0).any() else len(r) - 1)
    # the end: a half-ellipsoid reaching to the centreline's last point (one radius on when the line stops there)
    cap_len = float(seg[e + 1] - seg[e]) if e + 1 < len(seg) else float(r[e])
    cap_len = float(np.clip(cap_len, 0.3 * r[e], r[e]))
    C, r, seg = C[: e + 1], r[: e + 1], seg[: e + 1]
    tg, N, B = _frames(C)
    centre, rad, at = list(C), list(r), list(seg)
    TT, NN, BB = list(tg), list(N), list(B)
    for k in range(1, cap_rings + 1):                  # the half-sphere's rings, toward the tip
        ph = 0.5 * np.pi * k / (cap_rings + 1)
        centre.append(C[-1] + tg[-1] * cap_len * np.sin(ph))
        rad.append(r[-1] * np.cos(ph))
        at.append(seg[-1] + cap_len * np.sin(ph))
        TT.append(tg[-1]), NN.append(N[-1]), BB.append(B[-1])
    centre, rad, at = np.array(centre), np.array(rad), np.array(at)
    tg, N, B = np.array(TT), np.array(NN), np.array(BB)
    th = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    # no folds: where the line bends tighter than the tube is thick, a section would cut through the one before it;
    # such sections are dropped (the tube runs straight across to the next one that clears)
    def ring_of(i):
        return centre[i] + rad[i] * (np.cos(th)[:, None] * N[i] + np.sin(th)[:, None] * B[i])
    keep = [0]
    for i in range(1, len(centre)):
        j = keep[-1]
        ahead = (ring_of(i) - centre[j]) @ tg[j]
        behind = (ring_of(j) - centre[i]) @ tg[i]
        if ((ahead > 0).all() and (behind < 0).all()) or i == len(centre) - 1:
            keep.append(i)
    keep = np.array(keep)
    centre, rad, at, tg, N, B = centre[keep], rad[keep], at[keep], tg[keep], N[keep], B[keep]
    ring = (np.cos(th)[None, :, None] * N[:, None, :] + np.sin(th)[None, :, None] * B[:, None, :])  # (k, s, 3)
    V = (centre[:, None, :] + rad[:, None, None] * ring).reshape(-1, 3)
    # normals: square to the surface of revolution (radial, tipped forward where the radius shrinks)
    dr = np.gradient(rad, at) if len(at) > 1 else np.zeros_like(rad)
    Nv = ring - (dr[:, None, None] * tg[:, None, :])
    Nv = (Nv / np.maximum(np.linalg.norm(Nv, axis=2, keepdims=True), 1e-12)).reshape(-1, 3)
    Tv = np.repeat(tg, sides, axis=0)
    along = np.repeat(at, sides)
    k = len(centre)
    F = []
    for i in range(k - 1):
        for j in range(sides):
            a, b = i * sides + j, i * sides + (j + 1) % sides
            c, d = a + sides, b + sides
            F += [(a, b, d), (a, d, c)]
    root_i, tip_i = len(V), len(V) + 1
    tip_p = C[-1] + tg[-1] * cap_len
    V = np.concatenate([V, C[:1], tip_p[None]])
    Nv = np.concatenate([Nv, -tg[:1], tg[-1:]])
    Tv = np.concatenate([Tv, N[:1], N[-1:]])
    along = np.r_[along, 0.0, seg[-1] + cap_len]
    for j in range(sides):
        F.append((root_i, (j + 1) % sides, j))
        a, b = (k - 1) * sides + j, (k - 1) * sides + (j + 1) % sides
        F.append((a, b, tip_i))
    F = np.array(F, np.int64)
    # the sides and both fans are wound alike (every inner edge is run once each way): one turn for all, outward when
    # the enclosed volume comes out positive
    vol = float(np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum())
    if vol < 0:
        F = F[:, [0, 2, 1]]
    Tv = Tv - Nv * np.einsum("ij,ij->i", Tv, Nv)[:, None]
    Tv /= np.maximum(np.linalg.norm(Tv, axis=1, keepdims=True), 1e-12)
    return V, Nv, Tv, along, F


# ------------------------------------------------------------------ the step

def _wants_tail(description: str) -> Optional[bool]:
    """True when the description asks for a tail, False when it says there is none, None when it says nothing."""
    try:
        import legs
        n = legs.expected_counts(description or "").get("tails")
    except Exception:  # noqa: BLE001
        n = None
    if n is not None:
        return n > 0
    return True if _TAIL_WORD.search(description or "") else None


def _primitive(gltf: dict, n_pos: int):
    """(mesh index, primitive) of the textured primitive texproject._load read, or None."""
    found = None
    for mi, mesh in enumerate(gltf["meshes"]):
        for prim in mesh["primitives"]:
            a = prim.get("attributes", {})
            if a.get("POSITION") is not None and gltf["accessors"][a["POSITION"]]["count"] == n_pos:
                found = (mi, prim)
    return found


def _layout_problem(gltf: dict, P: dict) -> Optional[str]:
    """Why the primitive's buffers can't be rewritten in place (interleaved, shared, sparse), or None."""
    if "indices" not in P:
        return "the model has no index list"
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


def _sample_colours(img: np.ndarray, mask: np.ndarray, P: np.ndarray, Rpx: np.ndarray) -> np.ndarray:
    """The drawing's colour at each centreline point: the median over a small disc round it inside the tail."""
    import cv2
    H, W = mask.shape
    yy, xx = np.mgrid[0:H, 0:W]
    mask = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)   # off the anti-aliased edge
    out = []
    for p, r in zip(P, Rpx):
        rr = max(3.0, 0.15 * float(r))
        x0, x1 = int(max(0, p[0] - rr)), int(min(W, p[0] + rr + 1))
        y0, y1 = int(max(0, p[1] - rr)), int(min(H, p[1] + rr + 1))
        win = ((xx[y0:y1, x0:x1] - p[0]) ** 2 + (yy[y0:y1, x0:x1] - p[1]) ** 2 <= rr * rr) & mask[y0:y1, x0:x1]
        out.append(np.median(img[y0:y1, x0:x1][win], axis=0) if win.sum() >= 3 else
                   (out[-1] if out else np.array([128.0, 128.0, 128.0])))
    return np.array(out, np.float64)


def _skip(res: dict, why: str) -> dict:
    res["skipped"] = why
    return res


def _is_leg(glb: Path, m: dict, c: dict, expected_legs: int) -> bool:
    """5.66.0 (EN-WBOAR lost a hind leg): a part on the ground of a body whose legs are all there. On four legs or
    more it is never the tail. On two the King's dropped tail does lie on the ground, so there the legs are counted
    without the part, and it is a leg when one goes missing."""
    if c["lowest"] >= GROUND:
        return False
    import legs
    import tempfile
    import trimesh
    whole = legs.count_legs(glb, expected_legs)
    if not whole:
        return False
    n = int(whole.get("reaching") or 0)
    if expected_legs >= 4 and n == expected_legs:
        return True
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "without.glb"
        trimesh.Trimesh(m["wpos"], m["wf"][~c["faces"]], process=False).export(f)
        left = legs.count_legs(f, expected_legs)
    return bool(left) and int(left.get("reaching") or 0) < min(n, expected_legs)


def _rewritable(glb: Path, m: dict) -> tuple:
    """(gltf, binary, primitive, None) when the model's file can take new triangles, else (None, None, None, why)."""
    gltf, binary = T._read_glb(glb)
    found = _primitive(gltf, len(m["pos"]))
    if found is None:
        return None, None, None, "the textured primitive could not be found again"
    mesh_i, P = found
    if not np.allclose(T._node_matrices(gltf).get(mesh_i, np.eye(4)), np.eye(4)):
        return None, None, None, "the model carries a node transform"
    prob = _layout_problem(gltf, P)
    if prob:
        return None, None, None, prob
    return gltf, binary, P, None


def _write_tail(glb: Path, out: Optional[Path], m: dict, side: np.ndarray, dt: dict, P2: np.ndarray, Rpx: np.ndarray,
                Cfull: np.ndarray, rfull: np.ndarray, n_start: int, gone: np.ndarray, why: list, res: dict,
                cols: Optional[np.ndarray] = None) -> dict:
    """Write the model with the tube along Cfull / rfull in it (its first n_start points lie inside the body), the
    faces `gone` taken out and their holes capped, and the drawing's colours along the tube."""
    gltf, binary, P, prob = _rewritable(glb, m)
    if prob:
        return _skip(res, prob)
    wpos, size, r0 = m["wpos"], m["size"], float(rfull[n_start])
    loops = _hole_loops(m, gone)
    removed_v = np.unique(m["wf"][gone])
    hole_c = wpos[np.array([a for a, _b in max(loops, key=len)])].mean(0) if loops else None
    V, Nv, Tv, along, F = _tube(Cfull, rfull)
    # colour along the tube: the drawing's, root to tip (the sunk part takes the root's), by arc length
    if cols is None:
        cols = _sample_colours(side, dt["mask"], P2, Rpx)
    segf = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Cfull, axis=0), axis=1))]
    total = float(along.max())
    at_cols = (np.arange(STRIP_RING_W) + 0.5) / STRIP_RING_W * total
    ring_cols = np.stack([np.interp(at_cols, segf[n_start:], cols[:, k]) for k in range(3)], axis=1)
    along = along / max(total, 1e-12)
    # --- the cap over the old hole (hidden under the new tail when it starts there)
    cap_V, cap_F = [], []
    for loop in loops:
        lv = np.array(list(dict.fromkeys([v for ab in loop for v in ab])))   # an open chain ends on a b
        cen = wpos[lv].mean(0)
        # the fan's centre sits a little inside the body: a shallow dimple, mostly under the new tail's root
        near_rm = removed_v[np.linalg.norm(wpos[removed_v] - cen, axis=1) < 3 * r0]
        if len(near_rm):
            od = wpos[near_rm].mean(0) - cen
            cen = cen - od / max(np.linalg.norm(od), 1e-12) * CAP_DIMPLE * float(np.linalg.norm(wpos[lv] - cen,
                                                                                               axis=1).mean())
        base = len(cap_V)
        idx = {a: base + i for i, a in enumerate(lv)}
        cap_V += list(wpos[lv])
        ci = len(cap_V)
        cap_V.append(cen)
        for a, b in loop:
            cap_F.append((idx[b], idx[a], ci))
    cap_V = np.array(cap_V).reshape(-1, 3)
    cap_F = np.array(cap_F, np.int64).reshape(-1, 3)
    cap_N = T._vertex_normals(cap_V, cap_F) if len(cap_F) else np.zeros((0, 3))
    cap_N = cap_N / np.maximum(np.linalg.norm(cap_N, axis=1, keepdims=True), 1e-12)
    # --- the colour map strip
    base_img = T._image_array(gltf, binary, m["img_i"])
    rgb = np.asarray(base_img.convert("RGB")).copy()
    tsize = rgb.shape[0]
    kept_faces = m["faces"][~gone]
    spot = None
    for sh, margin in STRIP_FITS if rgb.shape[0] == rgb.shape[1] else ():
        spot = _free_strip(m["uv"], kept_faces, tsize, STRIP_W, sh, margin)
        if spot is not None:
            break
    if spot is None:
        return _skip(res, "no free room in the colour map for the tail's rings")
    sx, sy = spot
    rgb[sy: sy + sh, sx: sx + STRIP_RING_W] = np.clip(ring_cols + 0.5, 0, 255).astype(np.uint8)[None]
    # the cap takes the tail root's fur colour: it shows, if at all, round the new tail's root (the old stalk could
    # leave through the cape, whose purple on the cap read as a flat plate under the tail)
    cap_col = ring_cols[0]
    rgb[sy: sy + sh, sx + STRIP_RING_W: sx + STRIP_W] = np.clip(cap_col + 0.5, 0, 255).astype(np.uint8)
    v_mid = (sy + sh / 2.0) / tsize
    tube_uv = np.stack([(sx + 0.5 + along * (STRIP_RING_W - 1)) / tsize, np.full(len(V), v_mid)], axis=1)
    cap_uv = np.tile([(sx + STRIP_RING_W + (STRIP_W - STRIP_RING_W) / 2.0) / tsize, v_mid], (len(cap_V), 1))
    replace = {}
    img_out = Image.fromarray(rgb)
    if base_img.mode in ("RGBA", "LA"):
        img_out.putalpha(base_img.getchannel("A"))
    replace[m["img_i"]] = (T._png_bytes(img_out), "image/png")
    mat = gltf.get("materials", [{}])[P["material"]] if "material" in P else {}
    extra_maps = []
    if mat.get("normalTexture"):
        extra_maps.append((mat["normalTexture"], FLAT_NORMAL))
    if mat.get("occlusionTexture"):
        extra_maps.append((mat["occlusionTexture"], (255, 255, 255)))
    mr = (mat.get("pbrMetallicRoughness") or {}).get("metallicRoughnessTexture")
    if mr:
        extra_maps.append((mr, (255, 230, 0)))
    for tex, flat in extra_maps:
        ii = gltf["textures"][tex["index"]]["source"]
        if ii == m["img_i"] or tex.get("texCoord", 0) != 0:
            continue
        im = T._image_array(gltf, binary, ii)
        arr = np.asarray(im.convert("RGB")).copy()
        f = arr.shape[0] / tsize
        y0_, y1_ = int(sy * f), int(np.ceil((sy + sh) * f))
        x0_, x1_ = int(sx * f), int(np.ceil((sx + STRIP_W) * f))
        arr[y0_:y1_, x0_:x1_] = flat
        if ii in replace:
            continue
        o = Image.fromarray(arr)
        if im.mode in ("RGBA", "LA"):
            o.putalpha(im.getchannel("A"))
        replace[ii] = (T._png_bytes(o), "image/png")
    # --- the GLB: old tail's triangles out of the index list, tube and cap appended
    n0 = len(m["pos"])
    newV = np.concatenate([V, cap_V])
    add = {"POSITION": newV, "NORMAL": np.concatenate([Nv, cap_N]),
           "TEXCOORD_0": np.concatenate([tube_uv, cap_uv]),
           "TANGENT": np.concatenate([np.c_[Tv, np.ones(len(Tv))],
                                      np.tile([1.0, 0.0, 0.0, 1.0], (len(cap_V), 1))])}
    newF = np.concatenate([F, cap_F + len(V)]) + n0
    views_data = {}
    for name, ai in P["attributes"].items():
        acc = gltf["accessors"][ai]
        old = T._accessor(gltf, binary, ai).astype(np.float32)
        if name in add:
            extra = np.asarray(add[name], np.float32)[:, :old.shape[1]]
            if extra.shape[1] < old.shape[1]:
                extra = np.c_[extra, np.ones((len(extra), old.shape[1] - extra.shape[1]), np.float32)]
        else:
            extra = np.repeat(old[:1], len(newV), axis=0)
        allv = np.concatenate([old, extra])
        views_data[acc["bufferView"]] = allv.astype(np.float32).tobytes()
        acc["count"] = len(allv)
        if name == "POSITION":
            acc["min"] = [float(v) for v in allv.min(axis=0)]
            acc["max"] = [float(v) for v in allv.max(axis=0)]
    iacc = gltf["accessors"][P["indices"]]
    allidx = np.concatenate([m["faces"][~gone].reshape(-1), newF.reshape(-1)])
    dt_ = np.uint32 if allidx.max() > 65535 or iacc["componentType"] == 5125 else np.uint16
    iacc["componentType"] = 5125 if dt_ == np.uint32 else 5123
    iacc["count"] = len(allidx)
    iacc.pop("min", None)
    iacc.pop("max", None)
    views_data[iacc["bufferView"]] = allidx.astype(dt_).tobytes()
    T._write_glb(Path(out) if out else glb, gltf, binary, replace, views_data=views_data)
    log.info("tail rebuilt on %s: %s", glb.name, "; ".join(why))
    # the old hole inside the new tube (its centre nearer the centreline than the radius there)?
    covers = False
    if hole_c is not None:
        dd = np.linalg.norm(Cfull - hole_c, axis=1)
        covers = bool((dd < rfull).any())
    # joined: how far the tube's root ring is from the kept surface
    from scipy.spatial import cKDTree
    kp = m["pos"][kept_faces].mean(1)
    gap = float(cKDTree(np.concatenate([kp, m["pos"][np.unique(kept_faces)]])).query(V[:TUBE_SIDES * 3])[0].min())
    res.update(rebuilt=True, removed_faces=int(gone.sum()), added_faces=int(len(newF)), tube_faces=int(len(F)),
               holes_capped=len(loops), strip=[sx, sy, STRIP_W, sh], root_gap=round(gap / size, 4),
               covers_hole=covers,
               note=f"tail rebuilt from the side drawing: the model's was {'; '.join(why)}; now one ringed tail "
                    f"{res['drawn_tail']['length']:.0%} of the model's size long joined to the lower back "
                    f"({int(gone.sum())} triangles out, {len(newF)} in)")
    return res


def _midline(m: dict, kept_v: np.ndarray, toward: np.ndarray) -> float:
    """The body's midline: the middle of its width, slice by slice over the trunk and head (the median of those;
    an arm held out or a staff moves one slice, the old tail moved the box)."""
    y0, h = m["y0"], m["h"]
    kx, ky = m["wpos"][kept_v] @ toward, m["wpos"][kept_v, 1]
    mids = []
    for a in np.linspace(0.35, 0.95, 13)[:-1]:
        sl = (ky >= y0 + a * h) & (ky < y0 + (a + 0.05) * h)
        if sl.sum() > 10:
            mids.append(0.5 * (kx[sl].min() + kx[sl].max()))
    return float(np.median(mids)) if mids else float(np.median(kx))


def _rump(m: dict, x: float, y: float) -> Optional[float]:
    """Z of the body's own back at (x, y): the first surface met going back from the trunk's centre, when the centre
    is inside the body there (a cape hangs behind it and is met later)."""
    p = m["pos"][m["faces"]]
    a, b, c = p[:, 0], p[:, 1], p[:, 2]
    d = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    d = np.where(np.abs(d) < 1e-14, np.nan, d)
    w1 = ((x - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (y - a[:, 1])) / d
    w2 = ((b[:, 0] - a[:, 0]) * (y - a[:, 1]) - (x - a[:, 0]) * (b[:, 1] - a[:, 1])) / d
    hit = (w1 >= 0) & (w2 >= 0) & (w1 + w2 <= 1)
    if not hit.any():
        return None
    z = (a[:, 2] + w1 * (b[:, 2] - a[:, 2]) + w2 * (c[:, 2] - a[:, 2]))[hit]
    faces_back = d[hit] < 0                      # counter-clockwise from outside: its normal's Z has d's sign
    behind = z < m["torso"][2]
    if not behind.any():
        return None
    k = int(np.argmax(np.where(behind, z, -np.inf)))
    return float(z[k]) if faces_back[k] else None


def _between_notches(dm: np.ndarray, red: np.ndarray) -> Optional[np.ndarray]:
    """The whole drawn tail, from the part of it, `red`, that shows beyond the model: the drawing's outline is walked
    from the tail's rearmost point both ways to the first inward corner (under the cape's hem, over the heel), and the
    drawing is cut from corner to corner. None without two such corners."""
    import cv2
    cs, _h = cv2.findContours(dm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    p = max(cs, key=cv2.contourArea)[:, 0].astype(np.float64)
    n, k = len(p), max(8, int(NOTCH_SPAN * T.RES))
    if n < 8 * k:
        return None
    ker = np.ones(9) / 9
    ps = np.stack([np.convolve(np.r_[p[-4:, j], p[:, j], p[:4, j]], ker, mode="valid") for j in range(2)], axis=1)
    a, b = ps - np.roll(ps, k, 0), np.roll(ps, -k, 0) - ps
    turn = np.degrees(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1)))
    x_, y_ = ps[:, 0], ps[:, 1]
    if 0.5 * float((x_ * np.roll(y_, -1) - np.roll(x_, -1) * y_).sum()) < 0:
        turn = -turn                                        # inward corners are the negative ones, either way round
    on = red[p[:, 1].astype(int), p[:, 0].astype(int)]
    if not on.any():
        return None
    tip = int(np.argmax(np.where(on, p[:, 0], -1)))
    ends = []
    for step in (1, -1):
        for d in range(1, n // 2):
            i = (tip + step * d) % n
            if turn[i] <= -NOTCH_TURN and turn[i] <= min(turn[(i + step * e) % n] for e in range(1, k)):
                ends.append(p[i])
                break
    if len(ends) < 2 or np.linalg.norm(ends[0] - ends[1]) < 0.03 * T.RES:
        return None
    A, B = ends
    u = (B - A) / np.linalg.norm(B - A)
    cut = dm.astype(np.uint8).copy()
    cv2.line(cut, tuple(int(v) for v in A - 6 * u), tuple(int(v) for v in B + 6 * u), 0, 3)
    _n, lab = cv2.connectedComponents(cut, connectivity=4)
    ids, cnt = np.unique(lab[red & (lab > 0)], return_counts=True)
    if not len(ids):
        return None
    full = lab == ids[int(np.argmax(cnt))]
    return full if (full & red).sum() > 0.7 * red.sum() and full.sum() < 0.35 * dm.sum() else None


def _ring_swings(tones: np.ndarray) -> int:
    """How often the tone turns from light to dark or back along a tail, counting only swings of RING_TONE or more."""
    n, up, ref = 0, 0, None
    for v in tones:
        if ref is None:
            lo = hi = ref = float(v)
            continue
        lo, hi = min(lo, float(v)), max(hi, float(v))
        if up <= 0 and v - lo >= RING_TONE:
            n, up, hi = n + 1, 1, float(v)
        elif up >= 0 and hi - v >= RING_TONE:
            n, up, lo = n + 1, -1, float(v)
    return n


def _whole_rings(cols: np.ndarray, paint: np.ndarray) -> np.ndarray:
    """The drawn rings (root to tip) with the one a skirt cuts off at the root made half a ring wide: _paint_rings goes on
    there as a mirror image, so it comes out as wide as the others and not as a thin line.
    Light and dark rings take the colours they have over the whole drawn tail (paint, its pixels): along its middle the
    drawing's own shade leaves little between them."""
    t = np.asarray(cols, float).mean(1)
    dark = t < 0.5 * (np.percentile(t, 20) + np.percentile(t, 80))
    turns = np.nonzero(np.diff(dark.astype(int)))[0] + 1
    if len(turns) < 2:
        return cols
    tone = np.asarray(paint, float).mean(1)
    cut = 0.5 * (np.percentile(tone, 10) + np.percentile(tone, 90))
    cols = np.where(dark[:, None], np.median(paint[tone < cut], axis=0), np.median(paint[tone >= cut], axis=0))
    half = int(round(0.5 * float(np.median(np.diff(turns)))))
    if turns[0] >= half:
        return cols
    return np.concatenate([np.repeat(cols[:1], half - turns[0], axis=0), cols])


def _ring_strength(tones: np.ndarray) -> float:
    """How far the tone along a tail typically lies from its even slope from end to end: one odd band hardly counts."""
    t = np.asarray(tones, float)
    if len(t) < 4:
        return 0.0
    x = np.arange(len(t))
    return float(np.median(np.abs(t - np.polyval(np.polyfit(x, t, 1), x))))


def _band_tones(m: dict, c: dict) -> np.ndarray:
    """The model's own tone along its tail: the median over each band of the way from the tip (a ring goes all the way
    round, a blotch does not move the median)."""
    fd, _rs = _profile(m, int(np.argmin(np.linalg.norm(m["wpos"] - c["tip"], axis=1))))
    img = np.asarray(T._image_array(m["gltf"], m["binary"], m["img_i"]).convert("L")).astype(np.float32)
    uv = m["uv"][m["faces"]].mean(1)
    tone = img[np.clip((uv[:, 1] * img.shape[0]).astype(int), 0, img.shape[0] - 1),
               np.clip((uv[:, 0] * img.shape[1]).astype(int), 0, img.shape[1] - 1)]
    bw, out = TAIL_BAND * m["size"], []
    for k in range(int(c["length"] / TAIL_BAND) + 1):
        b = c["faces"] & (fd >= k * bw) & (fd < (k + 1) * bw)
        if b.sum() >= 4:
            o = np.argsort(tone[b])
            w = np.cumsum(m["fa"][b][o])
            out.append(float(tone[b][o][int(np.searchsorted(w, 0.5 * w[-1]))]))
    return np.array(out)


def _paint_rings(glb: Path, out: Optional[Path], m: dict, c: dict, cols: np.ndarray, drawn_len: float,
                 res: dict) -> dict:
    """Paint the drawn rings on a tail whose shape is right. A place on the tail is known by its share of the way from
    the cut at the body to the tip; from the tip inward the rings follow the drawing's, and where the drawing hides
    the root (a skirt over it) they go on as its mirror image. Only the tail's own fur is painted: a bow on it stays."""
    from scipy.sparse.csgraph import dijkstra
    rim = np.unique([v for loop in _hole_loops(m, c["faces"]) for ab in loop for v in ab]).astype(int)
    if not len(rim):
        return _skip(res, "the tail's rings could not be placed: where it leaves the body is not clear")
    tail_only = _restrict(m, c["faces"])
    tip = int(np.argmin(np.linalg.norm(m["wpos"] - c["tip"], axis=1)))
    d_tip = dijkstra(tail_only["G"], indices=tip)
    d_rim = dijkstra(tail_only["G"], indices=rim, min_only=True)
    ok = np.isfinite(d_tip) & np.isfinite(d_rim)
    d_tip, d_rim = np.where(ok, d_tip, 1.0), np.where(ok, d_rim, 0.0)
    u = d_rim / np.maximum(d_rim + d_tip, 1e-12)                            # 0 at the body, 1 at the tip
    gltf, binary = T._read_glb(glb)
    base = T._image_array(gltf, binary, m["img_i"])
    rgb = np.asarray(base.convert("RGB")).astype(np.float32)
    if rgb.shape[0] != rgb.shape[1]:
        return _skip(res, "the colour map is not square")
    ts = rgb.shape[0]
    ys, xs, f, bary = T._texel_map(m["uv"], m["faces"], ts)
    on = c["faces"][f]
    ys, xs, f, bary = ys[on], xs[on], f[on], bary[on]
    if len(ys) < 200:
        return _skip(res, "the tail has too little room in the colour map for rings")
    old = rgb[ys, xs]
    ab = T._lab(old)[:, 1:]
    fur = np.linalg.norm(ab - np.median(ab, axis=0), axis=1) < STUB_HUE
    if fur.mean() < 0.6:
        return _skip(res, "the tail's paint is not one fur: its rings are left alone")
    at = (u[m["wf"][f]] * bary).sum(1)
    length = c["length"] * m["size"]
    from_tip = (1.0 - at) * max(length, 1e-9) / max(drawn_len, 1e-9)          # in drawn tail lengths
    x = np.abs(((from_tip + 1.0) % 2.0) - 1.0)                              # 0..1 and back: the mirror image
    grid = np.linspace(1.0, 0.0, len(cols))
    ring = np.stack([np.interp(x, grid[::-1], cols[::-1, k]) for k in range(3)], axis=1)
    p = m["pos"][m["faces"][f]]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    ring *= (0.95 + 0.07 * n[:, 1:2])                                       # the facets still read, as in the drawing
    rgb[ys[fur], xs[fur]] = ring[fur]
    ins = np.zeros((ts, ts), bool)
    ay, ax, _f, _b = T._texel_map(m["uv"], m["faces"], ts)
    ins[ay, ax] = True
    rgb = T._fill_gutters(rgb, ins, reach=max(4, round(8 * ts / 1024.0)))
    img = Image.fromarray(np.clip(rgb + 0.5, 0, 255).astype(np.uint8))
    if base.mode in ("RGBA", "LA"):
        img.putalpha(base.getchannel("A"))
    T._write_glb(Path(out) if out else glb, gltf, binary, {m["img_i"]: (T._png_bytes(img), "image/png")})
    res.update(rebuilt=True, repainted=True, removed_faces=0, added_faces=0,
               note="the tail had lost the rings the side drawing shows: they were painted on, its shape was kept")
    return res


def _band_colours(img: np.ndarray, mask: np.ndarray, P: np.ndarray) -> np.ndarray:
    """The drawing's colour at each centreline point, read across the whole tail square to its length (5.68.2: small discs
    along the middle missed the King's ring at the root). A cape's colours over the root are left out; where nothing else
    shows, the first ring in view goes on under the cape."""
    import cv2
    inner = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    y, x = np.nonzero(inner)
    if len(x) < 50:
        return _sample_colours(img, mask, P, np.full(len(P), 20.0))
    q, c = np.stack([x, y], axis=1).astype(float), img[y, x].astype(np.float64)
    far = np.linalg.norm(q - P[0], axis=1)
    ax = np.median(q[far >= np.percentile(far, 97)], axis=0) - P[0]
    ax /= max(float(np.linalg.norm(ax)), 1e-9)
    at = (q - P[0]) @ ax
    at /= max(float(np.percentile(at, 99.5)), 1e-9)
    ab = T._lab(c.astype(np.float32))[:, 1:]
    own = np.linalg.norm(ab - np.median(ab[at > 0.5], axis=0), axis=1) <= STUB_HUE
    seg = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    out = []
    for s_ in seg / max(float(seg[-1]), 1e-9):
        near = np.abs(at - min(float(s_), 0.98)) <= 0.02
        w = near & own
        out.append(np.median(c[w], axis=0) if w.sum() >= max(8, 0.35 * near.sum()) else None)
    seen = [i for i, v in enumerate(out) if v is not None]
    if not seen:
        return _sample_colours(img, mask, P, np.full(len(P), 20.0))
    return np.array([out[min(seen, key=lambda j: (abs(j - i), j))] for i in range(len(out))], np.float64)


def _cover_stub(glb: Path, out: Optional[Path], m: dict, side: np.ndarray, back_drawing, want: Optional[bool],
                res: dict, no_tail: str) -> dict:
    """The model has no tail that comes off on its own, and the side drawing shows a long one: put the drawn tail over
    what is there (5.66.3: the King's tail was a stub fused to the notch in his cape, ending 0.14 of his size short of
    the drawn one). Nothing is taken out: the new tail starts in the rump and must hold the stub inside it, else there
    would be two. Only for an upright character whose description names the tail. no_tail: the reason given when this does not apply."""
    import cv2
    if want is not True:
        return _skip(res, no_tail)
    whole = np.ones(len(m["faces"]), bool)
    reg = _register(m, whole, side, "left")
    if reg is None or reg["iou"] < STUB_FIT:
        return _skip(res, no_tail)
    R, sil, dm = T.RES, reg["sil"], reg["drawing"]
    # the drawn tail beyond the model's outline, without the slabs a leg or the back standing elsewhere leaves
    rest = dm & ~cv2.dilate(sil.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    k = int(STUB_OPEN * R) | 1
    rest = cv2.morphologyEx(rest.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, st, cen = cv2.connectedComponentsWithStats(rest, connectivity=8)
    ys_, xs_ = np.nonzero(sil)
    top, bot, sx = float(ys_.min()), float(ys_.max()), float(xs_.mean())
    low = [i for i in range(1, n) if cen[i][0] > sx and cen[i][1] > top + 0.4 * (bot - top)
           and st[i, 4] >= STUB_DRAWN * dm.sum()]
    if not low:
        return _skip(res, no_tail)
    i = max(low, key=lambda j: st[j, 4])
    red = lab == i
    sc, t = reg["sc"], reg["t"]
    px = float(np.sqrt(sc[0] * sc[1]))
    size, h, y0 = m["size"], m["h"], m["y0"]
    right, down, toward = T._basis("left")
    # it must stick out well past the model, not follow its outline a little further out
    rows = np.nonzero(red.any(1))[0]
    past = (np.nonzero(red.any(0))[0].max() - np.nonzero(sil[rows].any(0))[0].max()) / px / size
    if past < STUB_SHORT:
        return _skip(res, no_tail)
    tail = _between_notches(dm, red)
    if tail is None:
        return _skip(res, "where the drawn tail leaves the body could not be read from the side drawing")
    body = dm & ~cv2.dilate(tail.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    cl = _centreline(tail, body)
    if cl is None:
        return _skip(res, "the drawn tail's centreline could not be traced")
    P2, Rpx = cl
    xy, rad = (P2 - t) / sc, Rpx / px
    mid = _midline(m, np.arange(len(m["wpos"])), toward)
    off = _back_offset(m, whole, _load_drawing(back_drawing), float((-xy[:, 1] - rad).min()),
                       float((-xy[:, 1] + rad).max()), mid)
    off = 0.0 if off is None or abs(off) > SIDEWAYS * size else off
    seg = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    C = xy[:, :1] * right + xy[:, 1:] * down + (mid + seg / max(seg[-1], 1e-12) * off)[:, None] * toward
    r0 = float(rad[0])
    # the root: on the rump, a little above where the tail comes into view
    root = behind = None
    for up in np.arange(0.5, 3.0, 0.25):
        y = float(C[0, 1] + up * r0)
        if y > y0 + 0.6 * h:
            break
        z = _rump(m, mid * float(toward[0]), y)
        # 5.68.2: a cape's hem is not the rump. The King's tail started on it, behind where it is drawn, and folded back on
        # itself: a ball on a square stump. The body is looked for beside the midline, or lower
        if z is not None and z < C[0, 2]:
            behind = behind if behind is not None else (y, z)
            z = None
        if z is None:
            zs = [_rump(m, mid * float(toward[0]) + dx * size, y - dy * r0)
                  for dy in (0.0, 0.1, 0.2) for dx in (0.0, 0.01, -0.01, 0.02, -0.02)]
            zs = [v for v in zs if v is not None and v >= C[0, 2]]
            z = float(np.median(zs)) if zs else None
        if z is not None:
            root = np.array([0.0, y, z]) + mid * np.array([toward[0], 0.0, 0.0])
            break
    if root is None and behind is not None:       # nothing nearer anywhere: it is the rump after all
        root = np.array([0.0, *behind]) + mid * np.array([toward[0], 0.0, 0.0])
    if root is None:
        return _skip(res, "the drawn tail's root could not be placed on the model's rump")
    a = root + np.array([0.0, 0.0, 0.9 * STUB_ROOT * r0])          # inside the body
    way = C[0] - root
    start = [a] + [root + s_ * way for s_ in (0.0, 0.25, 0.5, 0.75)]
    Cfull = np.concatenate([np.array(start), C])
    rfull = np.concatenate([r0 * np.array([STUB_ROOT, STUB_ROOT, 0.5 * (STUB_ROOT + 1), 0.9, 0.95]), rad])
    rfull[:-1] = np.maximum(rfull[:-1], TUBE_MIN_R * size)
    # what the model has there now (its rearmost surface near the midline, over the tail's height) must end up inside
    w = m["wpos"]
    strip = np.nonzero((np.abs(w @ toward - mid) < 0.05 * size) & (w[:, 1] > C[0, 1] - r0) & (w[:, 1] < root[1])
                       & (w[:, 2] < root[2]))[0]
    if len(strip):
        tip = w[strip[int(np.argmin(w[strip, 2]))]]
        dd = [np.linalg.norm(tip - (p_ + np.clip((tip - p_) @ (q_ - p_) / max((q_ - p_) @ (q_ - p_), 1e-12), 0, 1)
                                    * (q_ - p_))) - max(r_, s_)
              for p_, q_, r_, s_ in zip(Cfull[:-1], Cfull[1:], rfull[:-1], rfull[1:])]
        if min(dd) > 0:
            return _skip(res, "the model's own tail stub would stay beside the drawn tail")
    cols = _band_colours(side, tail, P2)
    res.update(drawn_tail={"length": round(float(seg[-1] + np.linalg.norm(way)) / size, 3),
                           "radius": round(float(rad.max()) / size, 3)}, short_by=round(float(past), 3), fit=reg["iou"])
    return _write_tail(glb, out, m, side, {"mask": tail, "body": body}, P2, Rpx, Cfull, rfull, len(start),
                       np.zeros(len(m["faces"]), bool),
                       [f"a stub that ends {past:.0%} of the model's size short of the drawn one"], res, cols)


def rebuild_tail(glb: Path, side_drawing: Path, front_drawing: Optional[Path] = None,
                 back_drawing: Optional[Path] = None, out: Optional[Path] = None, description: str = "",
                 expected_legs: Optional[int] = None) -> dict:
    """Replace a clearly wrong tail with a tube swept along the tail the side drawing shows (see the module note and
    the TAIL_* / TUBE_* constants). front_drawing is accepted for the pipeline's call but not used: a one-drawing
    build already follows it, and it shows the tail at the side, where the back drawing hangs it straight down. Writes
    out (default: in place) only when it rebuilds. expected_legs: with it, a leg is never taken for the tail (see
    _is_leg). -> {"rebuilt": bool, "note": str or None, "skipped": reason or
    None, plus measurements}."""
    import cv2
    glb = Path(glb)
    res: dict = {"rebuilt": False, "note": None, "skipped": None}
    want = _wants_tail(description)
    if want is False:
        return _skip(res, "the description says there is no tail")
    side = _load_drawing(side_drawing)
    if side is None:
        return _skip(res, "no side drawing")
    try:
        m = _mesh(glb)
    except Exception as exc:  # noqa: BLE001
        return _skip(res, f"the model can't be read ({exc})")
    cands = find_tail(glb, m)
    if not cands:
        return _cover_stub(glb, out, m, side, back_drawing, want and (expected_legs or 2) == 2, res,
                           "no tail-like part found low behind the body")
    R = T.RES
    pick, legs_met = None, 0
    ringed = bool(_RINGED.search(description or ""))
    # 5.70.0: a ringed tail not found that way is looked for by its waist, to paint its rings only (never to replace it)
    for c, by_waist in [(c, False) for c in cands] + ([(c, True) for c in find_tail(glb, m, waist=True)] if ringed else []):
        dt = _drawn_tail(m, ~c["faces"], side)
        if dt is None:
            continue
        xy, depth = dt["xy"], dt["depth"]
        tsil = T._render(xy * dt["sc"] + dt["t"], depth, m["faces"][c["faces"]], R)[0] >= 0
        near = cv2.dilate(dt["mask"].astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool)
        overlap = float((tsil & near).sum() / max(tsil.sum(), 1))
        if overlap < 0.3:
            continue                                   # not where the drawing has its tail: a leg, a hem
        if expected_legs and _is_leg(glb, m, c, expected_legs):
            legs_met += 1
            continue
        pick = (c, dt, tsil, overlap)
        break
    by_waist = bool(pick and by_waist)
    if by_waist:                                       # a short stub is still covered first, as before
        r = _cover_stub(glb, out, m, side, back_drawing, want and (expected_legs or 2) == 2, dict(res), "")
        if r["rebuilt"]:
            return r
    if pick is None and legs_met:
        return _skip(res, "the only tail-like part where the drawing has its tail is a leg")
    if pick is None:
        return _cover_stub(glb, out, m, side, back_drawing, want and (expected_legs or 2) == 2, res,
                           "no tail-like part of the model lies where the side drawing has its tail (or none comes "
                           "off on its own)")
    c, dt, tsil, overlap = pick
    cl = _centreline(dt["mask"], dt["body"])
    if cl is None:
        return _skip(res, "the drawn tail's centreline could not be traced")
    P2, Rpx = cl
    seg2 = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P2, axis=0), axis=1))]
    if want is None:
        # nothing said: the drawing must show a tail plainly (longer than wide, in alternating bands)
        lum = _sample_colours(side, dt["mask"], P2, Rpx) @ np.array([0.299, 0.587, 0.114])
        swings = int(np.sum(np.abs(np.diff(np.sign(lum - np.median(lum)))) > 0))
        if seg2[-1] < 1.5 * float(Rpx.max()) or swings < 2:
            return _skip(res, "the description names no tail and the drawing shows no plain one")
    # into the model: picture (x, y) = xy * sc + t, xy = (pos . right, pos . down); X along the view's toward axis
    right, down, toward = T._basis("left")
    sc, t = dt["sc"], dt["t"]
    xy = (P2 - t) / sc
    rad = Rpx / float(np.sqrt(sc[0] * sc[1]))
    wpos, size, y0, h = m["wpos"], m["size"], m["y0"], m["h"]
    kept_v = np.unique(m["wf"][~c["faces"]])
    C0 = xy[:, :1] * right + xy[:, 1:] * down           # in the picture plane; X (toward the camera) comes next
    Ys = C0[:, 1]
    mid = _midline(m, kept_v, toward)
    off = _back_offset(m, ~c["faces"], _load_drawing(back_drawing), float((Ys - rad).min()), float((Ys + rad).max()),
                       mid)
    along2 = seg2 / max(seg2[-1], 1e-12)
    C = C0 + (mid + along2 * (off or 0.0))[:, None] * toward
    # --- clearly wrong? Only a fault in the tail's build counts (5.38.x also acted on a poor side outline match
    # alone, and replaced the Weasel's good long tail): a neck the drawing does not have, lying on the ground where
    # the drawing holds it clear, or swung to one side where the back drawing has it centred
    drawn_low = float(((C[:, 1] - rad).min() - y0) / h)
    dm = dt["drawing"]
    dtd = cv2.distanceTransform(dm.astype(np.uint8), cv2.DIST_L2, 5)

    def drawn_thickness(p3):
        """The drawing's thickness (distance to its background, the largest in a small window) at a model point."""
        q = (np.array([p3 @ right, p3 @ down]) * sc + t).round().astype(int)
        x0_, y0_ = np.clip(q - 4, 0, R - 1)
        return float(dtd[y0_: y0_ + 9, x0_: x0_ + 9].max()) if dm.any() else 0.0
    why = []
    club_drawn = None
    if c["neck"] is not None and c["stalk_at"] and c["club_at"] is not None:
        # a club or tuft at the tip is a fault only when the drawing has none there: the drawing is about as thick
        # at the model's club as along its stalk (the King's drumstick lies inside his fat drawn tail), not much
        # thicker (the Elephant's thin drawn tail with its drawn tuft)
        tn = float(np.median([drawn_thickness(p_) for p_ in c["stalk_at"]]))
        tc = drawn_thickness(c["club_at"])
        club_drawn = bool(tc >= CLUB_DRAWN * max(tn, 1.0))
        res["club_to_stalk_drawn"] = round(tc / max(tn, 1.0), 2)
        if not club_drawn:
            why.append(f"a thin neck ({c['neck']:.2f} of the club's thickness) between the body and a lump the drawing "
                       f"does not have")
    if c["lowest"] < GROUND and drawn_low > DRAWN_CLEAR:
        why.append("lying on the ground where the drawing holds it clear")
    side_off = float(c["centre"] @ toward - mid)
    if off is not None and abs(side_off - off) > SIDEWAYS * size:
        why.append(f"{abs(side_off) / size:.0%} of its size to one side, where the back drawing has it "
                   f"{'centred' if abs(off) < 0.02 * size else 'nearer the middle'}")
    if by_waist and why:
        return _skip(res, "the tail runs into the body without a clear end: it is left as it is")
    side_iou = T._iou(tsil, dt["mask"])
    # --- the old tail must come off cleanly: what is taken out lies beyond the drawn body (not a sack or the hips
    # fused to it: Capo), and what stays has no tail-like piece left at the cut (a tail cut short: Capo in 5.38.x
    # kept most of his old tail beside the new one)
    dbody = dm & ~cv2.dilate(dt["mask"].astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    dbody = cv2.erode(dbody.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    in_body = float((tsil & dbody).sum() / max(tsil.sum(), 1))
    # what stays must not still hold a tail-like piece next to the cut (the rest of a tail cut short)
    rim = np.zeros(len(m["wpos"]), bool)
    for loop in _hole_loops(m, c["faces"]):
        rim[[v_ for ab in loop for v_ in ab]] = True
    leftover = None
    if rim.any():
        # ... reaching further out from the trunk than the cut does (a cape's edge or a hem next to the cut is no
        # tail: they hang closer in)
        ax = m["torso"][[0, 2]]
        rim_out = float(np.linalg.norm(wpos[rim][:, [0, 2]] - ax, axis=1).mean())
        for c2 in find_tail(glb, _restrict(m, ~c["faces"])):
            if (c2["vert"] & rim).any() and \
                    float(np.linalg.norm(c2["tip"][[0, 2]] - ax)) > rim_out + TAIL_TIP_GAP * size:
                leftover = c2
                break
    res.update(model_tail={"length": c["length"], "neck": c["neck"], "lowest": c["lowest"], "share": c["share"],
                           "sideways": round(side_off / size, 3), "radius": round(c["thickest"] / size, 3)},
               drawn_tail={"length": round(float(seg2[-1] / np.sqrt(sc[0] * sc[1])) / size, 3),
                           "radius": round(float(rad.max()) / size, 3), "lowest": round(drawn_low, 3),
                           "offset": None if off is None else round(off / size, 3), "club": club_drawn},
               side_iou=round(side_iou, 3), fit=dt["iou"], removed_in_body=round(in_body, 2),
               leftover=None if leftover is None else round(leftover["length"], 3))
    # 5.67.1: a stub long enough to be taken for a tail (the King's real file: 0.18 of his size, the drawn one 0.45; a copy
    # with rounded coordinates had none, so 5.66.3 looked right and did nothing on the server). It is not taken out, because
    # part of it is the cape: the drawn tail goes over it
    uncovered = None
    if not why and not by_waist:
        r = _cover_stub(glb, out, m, side, back_drawing, want and (expected_legs or 2) == 2, dict(res), "")
        if r["rebuilt"]:
            return r
        uncovered = r["skipped"]
    # the job's notes say why a tail that is not the drawn one was left (5.67.1: 5.66.3 said so in the log only)
    short = want and c["length"] < SHORT_OF_DRAWN * res["drawn_tail"]["length"]
    res["fault"] = "; ".join(why) or (f"{c['length']:.0%} of the model's size long, drawn {res['drawn_tail']['length']:.0%}"
                                      if short else None)
    # rings the description names and the side drawing shows, and the model's paint does not (5.66.3: the Baroness's
    # back drawing had a plain tail, so hers came out brown with a few pale blotches): the shape stays, they are painted
    if not why and _RINGED.search(description or "") and side_iou >= RING_ON_TAIL and in_body <= SEPARATE_IN_BODY:
        cols = _sample_colours(side, dt["mask"], P2, Rpx)
        res["rings"] = {"drawn": _ring_swings(cols.mean(1)), "model": _ring_swings(_band_tones(m, c))}
        # 5.67.2: or bands much fainter than the drawn ones (BS-BARONESS: one dark band and a dark tip on a brown tail
        # counted as three changes of tone)
        # 5.70.0: or on one half only (BS-BARONESS: rings on the side her side drawing shows, plain brown on the other)
        x = m["pos"][m["faces"]].mean(1) @ toward - float(c["centre"] @ toward)
        halves = [_band_tones(m, dict(c, faces=c["faces"] & (s_ * x > 0))) for s_ in (1, -1)]
        res["rings"]["strength"] = round(min(_ring_strength(t_) for t_ in [_band_tones(m, c), *(h_ for h_ in halves if len(h_) >= 4)])
                                         / max(_ring_strength(cols.mean(1)), 1e-6), 2)
        if res["rings"]["drawn"] >= RING_DRAWN and (res["rings"]["model"] <= RING_MODEL or
                                                    res["rings"]["strength"] < RING_FAINT):
            wide = _whole_rings(cols, side[dt["mask"]])
            return _paint_rings(glb, out, m, c, wide, float(seg2[-1] / np.sqrt(sc[0] * sc[1])) * len(wide) / len(cols), res)
    if not why and short and uncovered:
        return _skip(res, uncovered)
    if not why:
        return _skip(res, "the model's tail has no fault the drawings show (no undrawn neck, not lying on the ground "
                          "or swung aside against the drawings)")
    if in_body > SEPARATE_IN_BODY:
        return _skip(res, f"the old tail is not cleanly separable: {in_body:.0%} of what would come off is where the "
                          f"drawing has the body (fused with another part?)")
    if leftover is not None:
        return _skip(res, f"the old tail would not be fully removed: a tail-like piece {leftover['length']:.0%} of the "
                          f"model's size long would stay at the cut")
    if float(rad.max()) > TUBE_MAX_GROW * c["thickest"]:
        return _skip(res, f"the drawn tail reads {float(rad.max()) / c['thickest']:.1f} times as thick as the model's: "
                          f"the drawing's tail was probably not read cleanly")
    # --- the old tail's hole, and where the new tube starts
    loops = _hole_loops(m, c["faces"])
    removed_v = np.unique(m["wf"][c["faces"]])
    r0 = float(rad[0])
    d0 = C[min(2, len(C) - 1)] - C[0]
    d0 /= max(np.linalg.norm(d0), 1e-12)
    start = [C[0] - d0 * TUBE_SINK * r0]
    hole_c = None
    if loops:
        big = max(loops, key=len)
        lv = np.array([a for a, _b in big])
        hole_c = wpos[lv].mean(0)
        near_rm = removed_v[np.linalg.norm(wpos[removed_v] - hole_c, axis=1) < 3 * r0]
        out_dir = (wpos[near_rm].mean(0) - hole_c) if len(near_rm) else d0
        out_dir /= max(np.linalg.norm(out_dir), 1e-12)
        sink = hole_c - out_dir * 0.5 * r0
        to_root = C[0] - sink
        if np.linalg.norm(hole_c - C[0]) < 2.5 * r0 and to_root @ d0 > max(0.3 * r0, ROOT_BEND *
                                                                           float(np.linalg.norm(to_root))):
            # the tube grows out of the old tail's root: it covers the hole and is joined where the old one was
            start = [sink]
    Cfull = np.concatenate([np.array(start), C])
    rfull = np.concatenate([np.full(len(start), r0), rad])
    rfull = np.maximum(rfull, 0.0)
    rfull[:-1] = np.maximum(rfull[:-1], TUBE_MIN_R * size)
    # the old tail must have joined the body where the new one does: its hole lies at the new tail's root, under it
    # (a tail joined to something else, or several holes, is not a clean swap)
    if len(loops) > MAX_HOLES:
        return _skip(res, f"taking the old tail off would leave {len(loops)} holes: it is not one clean piece")
    if hole_c is not None:
        seg_d = []
        for a_, b_ in zip(Cfull[:-1], Cfull[1:]):
            ab = b_ - a_
            tt_ = float(np.clip((hole_c - a_) @ ab / max(ab @ ab, 1e-12), 0, 1))
            seg_d.append(float(np.linalg.norm(hole_c - (a_ + tt_ * ab))))
        res["hole_from_root"] = round(min(seg_d) / max(r0, 1e-9), 2)
        if min(seg_d) > ATTACH_REACH * r0:
            return _skip(res, "the old tail joins the body away from where the drawn tail does: swapping it would "
                              "leave a patched hole in plain view")
    return _write_tail(glb, out, m, side, dt, P2, Rpx, Cfull, rfull, len(start), c["faces"], why, res)
