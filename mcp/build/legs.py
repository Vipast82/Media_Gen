"""Legs from the drawings, before a model is built (round 4: every wolf model had 8 legs).

Pixal3D multi-view averages the views' features per voxel with no visibility test, so a side drawing in a mid-stride
pose (four paws apart along the body) built together with a square front (two paws apart across it) gives a leg at
every crossing: 4 x 2 = 8. The count of separate ground contacts in each drawing predicts it:
  * the side drawing's bottom band: 4 separate paws in the wolf sheet's side (mid-stride), 2 in a neutral pose (the
    near and far legs of each pair overlap), 2 for Gus and the King;
  * the front drawing's: 2 for the wolf, Gus and the King.
A side with 3 or more contacts and more than the front has is in another pose than the front: it is redrawn in a
neutral pose before the model is built (mesh3d, fix_pose)."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import numpy as np

BAND = 0.07           # the bottom share of the subject's height the feet are looked for in
GAP = 0.015           # columns closer than this share of the subject's width are one contact
MIN_W = 0.015         # a contact narrower than this share of the width is a speck


def fg_mask(a: np.ndarray) -> np.ndarray:
    """The drawing's own pixels on its plain background, gaps between the legs kept and the soft ground shadow left
    out (texproject._drawing_mask fills the outline, so the legs merge)."""
    import cv2
    a = a.astype(np.int16)
    border = np.concatenate([a[:4].reshape(-1, 3), a[-4:].reshape(-1, 3), a[:, :4].reshape(-1, 3),
                             a[:, -4:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    d = np.abs(a - bg).max(axis=2)
    mx, mn = a.max(axis=2), a.min(axis=2)
    sat = (mx - mn) / np.maximum(mx, 1)
    lum = a.mean(axis=2)
    shadow = (sat < 0.10) & (lum < bg.mean() + 5) & (lum > bg.mean() - 70)
    m = (d > 30) & ~shadow
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0


def ground_runs(path) -> Optional[dict]:
    """Separate ground contacts in a drawing (paws, feet, a tail tip on the ground), from its bottom band.
    -> {"contacts": n, "aspect": width / height}, or None when the drawing can't be read."""
    import cv2
    from PIL import Image
    try:
        a = np.asarray(Image.open(path).convert("RGB").resize((512, 512)))
    except Exception:  # noqa: BLE001
        return None
    m = fg_mask(a)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    if n <= 1:
        return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    ys, xs = np.nonzero(lab == k)                    # the subject: its largest part
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    h, w = max(1, y1 - y0), max(1, x1 - x0)
    col = m[int(y1 - BAND * h):y1 + 1, x0:x1 + 1].any(axis=0)
    runs, start = [], None
    for x, c in enumerate(list(col) + [False]):
        if c and start is None:
            start = x
        elif not c and start is not None:
            runs.append((start, x))
            start = None
    merged: list = []
    for s, e in runs:
        if merged and s - merged[-1][1] < GAP * w:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    merged = [(s, e) for s, e in merged if e - s >= MIN_W * w]
    return {"contacts": len(merged), "aspect": round(w / h, 2)}


def stance_check(framed: dict, legs: Optional[int] = None) -> Optional[dict]:
    """The side drawing in another pose than the front (mid-stride), from their ground contacts. `legs` from the
    description: a two-legged subject is left alone (two feet and a tail tip are three contacts). With only a side
    drawing (a one-picture turnaround from a side view), 3 or more contacts in it is enough.
    -> {"view", "side", "front", "predicted"} or None."""
    if legs is not None and legs < 4:
        return None
    side_v = next((v for v in ("left", "right") if v in framed), None)
    if not side_v:
        return None
    s = ground_runs(framed[side_v])
    if not s or s["contacts"] < 3:
        return None
    f = ground_runs(framed["front"]) if framed.get("front") else None
    if f is not None and s["contacts"] <= f["contacts"]:
        return None
    return {"view": side_v, "side": s["contacts"], "front": f["contacts"] if f else None,
            "predicted": s["contacts"] * (f["contacts"] if f else 2)}


def drawn_legs(stance: Optional[dict]) -> Optional[int]:
    """How many legs a mid-stride side drawing shows: each paw is apart, so its contacts are its legs."""
    return stance["side"] if stance else None


def describe(stance: dict) -> str:
    front = (f" and the FRONT on {stance['front']}" if stance.get("front") is not None else "")
    return (f"the SIDE drawing stands on {stance['side']} separate places{front}: the side is drawn in another pose "
            f"(mid-stride), and built together the views would give about {stance['predicted']} legs (round 4: the "
            "wolf's 8 legs). The side was redrawn first in a neutral standing pose matching the front (see "
            f"{stance['view']}_fixed_png); fix_pose=false builds from the drawings as they are")


# ---------------------------------------------------------------- the built model's legs (after building)
# Round 5 / batch 1: the bottom-view foot count merged legs that touch (a rhino and a tortoise with 6 legs were "4
# feet"), counted a tail or a sack as a foot, and only "more feet than expected" started a retry (a boar with a stub
# leg ending in mid-air was "3 feet" and passed). Here the model is cut into horizontal slices; a leg is a column that
# stays in the same place through most of the slices between the ground and the belly, legs come in mirrored
# left/right pairs, and a column that only starts some way above the ground is a stub.

SLICE = 0.01            # slice spacing, share of the model's height
SLICE_TOP = 0.8         # slices are cut up to this share of the height
SLICE_RES = 200         # cross-section raster (pixels across the model's larger ground extent)
BELLY_SHARE = 0.35      # the belly: the lowest slice with a part this big (share of the largest cross-section)
PERSIST = 0.6           # a column is in at least this share of the slices between the ground and the belly
REACH = 0.035          # a leg ending more than this share of the height above the ground is a stub
HANG = 0.08             # paired parts ending higher than this, once the legs that reach make the count: hem, wings
PAIR_TOL = 0.07         # mirrored legs: same distance from the centre line and same front-back place, within this


def _sections(glb):
    """Filled horizontal cross-sections of the model: [(slice height share, [component dict])], plus its size.
    Exact plane cuts of the mesh (a closed model gives closed outlines), rasterised and filled."""
    import cv2
    import trimesh
    from scipy import ndimage
    from texproject import _geometry
    pos, faces = _geometry(Path(glb))
    m = trimesh.Trimesh(pos, faces, process=True)
    y0, h = float(m.bounds[0, 1]), float(m.extents[1]) or 1.0
    lo = m.bounds[0, [0, 2]]
    size = float(max(m.extents[0], m.extents[2])) * 1.02 or 1.0
    out = []
    for hh in np.arange(SLICE / 2, SLICE_TOP, SLICE):
        lines = trimesh.intersections.mesh_plane(m, [0, 1, 0], [0, y0 + hh * h, 0])
        g = np.zeros((SLICE_RES, SLICE_RES), np.uint8)
        if len(lines):
            p = ((lines[:, :, [0, 2]] - lo) / size * (SLICE_RES - 1)).round().astype(np.int32)
            cv2.polylines(g, list(p), False, 1, 1)
        g = ndimage.binary_fill_holes(g)
        lab, n = ndimage.label(g)
        comps = []
        for k in range(1, n + 1):
            mk = lab == k
            a = int(mk.sum())
            if a >= 6:
                comps.append({"a": a, "m": mk})
        out.append((float(hh), comps))
    cx = (float(np.median(pos[:, 0])) - lo[0]) / size
    return out, {"h": h, "size": size, "cx": cx}


def _shape(mask) -> tuple:
    """(x, z, elongation) of a mask, x and z as shares of the raster."""
    import cv2
    ys, xs = np.nonzero(mask)
    (_c, (rw, rh), _a) = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
    return xs.mean() / SLICE_RES, ys.mean() / SLICE_RES, max(rw, rh, 1.0) / max(min(rw, rh), 1.0)


def _pairs(cols: list) -> set:
    """Indices of columns that have a mirrored partner (same front-back place, same distance from a shared centre
    line): legs come in left/right pairs; a tail, a sack or a cape hem doesn't."""
    best: set = set()
    axes = [(cols[i]["x"] + cols[j]["x"]) / 2 for i in range(len(cols)) for j in range(i + 1, len(cols))
            if abs(cols[i]["z"] - cols[j]["z"]) < PAIR_TOL * 1.5 and abs(cols[i]["x"] - cols[j]["x"]) > PAIR_TOL]
    for ax in axes:
        used: set = set()
        order = sorted(range(len(cols)), key=lambda k: abs(cols[k]["x"] - ax), reverse=True)
        for i in order:
            if i in used or abs(cols[i]["x"] - ax) < PAIR_TOL / 2:
                continue
            mate = [j for j in range(len(cols)) if j != i and j not in used
                    and abs(cols[j]["z"] - cols[i]["z"]) < PAIR_TOL * 1.5
                    and abs((cols[i]["x"] - ax) + (cols[j]["x"] - ax)) < max(PAIR_TOL, 0.2 * abs(cols[i]["x"] - cols[j]["x"]))
                    and (cols[i]["x"] - ax) * (cols[j]["x"] - ax) < 0]
            if mate:
                j = min(mate, key=lambda q: abs((cols[i]["x"] - ax) + (cols[q]["x"] - ax)) + abs(cols[q]["z"] - cols[i]["z"]))
                used |= {i, j}
        if len(used) > len(best):
            best = used
    return best


def _split_lobes(core, ref_area: float) -> list:
    """A column much bigger than a leg (a tortoise's middle legs joined to the plate under its shell): its lobes
    after eroding the narrow joins, when it falls apart into two or more leg-sized parts."""
    from scipy import ndimage
    best = [core]
    m = core.copy()
    for _ in range(12):
        m = ndimage.binary_erosion(m)
        if not m.any():
            break
        lab, n = ndimage.label(m)
        parts = [lab == k for k in range(1, n + 1)]
        big = [p for p in parts if p.sum() >= 0.15 * ref_area]
        if len(big) >= 2:
            best = big
            break
    return best


def _track_down(S, start, top: int, low: int):
    """Follow a column down from slice top to the lowest slice it reaches (a foot can stick out forward or back of
    the column above it). -> (bottom slice, {slice: mask} on the way down)."""
    from scipy import ndimage
    cur, bottom, seen = ndimage.binary_dilation(start, iterations=2), top, {}
    gap = 0
    for i in range(top, low - 1, -1):
        hit = [c["m"] for c in S[i] if (c["m"] & cur).any()]
        if not hit:
            gap += 1
            if gap > 2:                                  # a missing slice or two: an open seam, not the end
                break
            continue
        gap = 0
        m = np.logical_or.reduce(hit)
        seen[i], bottom = m, i
        cur = ndimage.binary_dilation(m & ndimage.binary_dilation(cur, iterations=4), iterations=2)
    return bottom, seen


def count_legs(glb, expected_legs: Optional[int] = None, other_contacts: Optional[int] = None) -> Optional[dict]:
    """Legs of a built model from horizontal cross-sections, against the expected count.
    -> {legs, reaching, stubs, other_contacts, per_leg: [{x, z, reaches, bottom}], belly, ok, problems, note};
    None when the model can't be read. Legs are parts that run from the belly towards the ground, matched in
    left/right pairs; legs counts reaching legs and stubs (a leg ending more than REACH of the height above the
    ground). other_contacts are parts on the ground that aren't legs: a tail, a sack, a cape hem, wing tips, or an
    unpaired leg-like part beyond expected_legs. ok is False when legs differ from expected_legs (more or fewer),
    when there is a stub, or when other contacts exceed other_contacts (when given)."""
    from scipy import ndimage
    try:
        secs, info = _sections(glb)
    except Exception:  # noqa: BLE001
        return None
    S = [c for _h, c in secs]
    hs = [h for h, _c in secs]
    if not any(S):
        return None
    maxa = max(c["a"] for cs in S for c in cs)
    belly = next((i for i, cs in enumerate(S) if cs and max(c["a"] for c in cs) >= BELLY_SHARE * maxa), len(S) - 1)
    g0 = next(i for i, cs in enumerate(S) if cs)
    i0, i1 = g0 + 1, min(len(S), max(g0 + 4, belly - 1))
    union = [np.zeros((SLICE_RES, SLICE_RES), bool) for _ in S]
    for i, cs in enumerate(S):
        for c in cs:
            union[i] |= c["m"]
    core = np.mean([union[i] for i in range(i0, i1)], axis=0) >= PERSIST
    lab, n = ndimage.label(ndimage.binary_dilation(core, iterations=1))
    cols = [m for m in ((lab == k) & core for k in range(1, n + 1)) if m.sum() >= 4]
    lobes: set = set()
    if cols:
        areas = sorted((int(c.sum()) for c in cols), reverse=True)
        top = float(np.median(areas[:max(1, (len(areas) + 1) // 2)]))
        cols = [c for c in cols if c.sum() >= 0.15 * top]
        med = float(np.median([c.sum() for c in cols]))
        split = [(c, _split_lobes(c, med) if c.sum() > 2.5 * med and len(cols) > 1 else [c]) for c in cols]
        lobes = {id(p) for _c, ps in split if len(ps) > 1 for p in ps}
        cols = [p for _c, ps in split for p in ps]
    feats = []
    for c in cols:
        x, z, el = _shape(c)
        bottom, seen = _track_down(S, c, i1 - 1, g0)
        cd = ndimage.binary_dilation(c, iterations=2)
        bottom = min(bottom, next((i for i in range(g0, belly + 1) if (union[i] & cd).any()), belly))
        feats.append({"mask": c, "x": x, "z": z, "el": el, "area": int(c.sum()), "bottom": bottom, "seen": seen,
                      "lobe": id(c) in lobes})
    paired = _pairs(feats)
    pa = [f["area"] for k, f in enumerate(feats) if k in paired] or [f["area"] for f in feats]
    leg_area = float(np.median(pa)) if pa else 0.0
    axis = float(np.mean([f["x"] for k, f in enumerate(feats) if k in paired])) if paired else info["cx"]
    legs, spares, others = [], [], []
    for k, f in enumerate(feats):
        like = leg_area > 0 and 0.35 * leg_area <= f["area"] <= 2.6 * leg_area and f["el"] <= 3.0
        if k in paired and (f["el"] <= 3.0 or f["lobe"]):
            legs.append(f)
        elif like and abs(f["x"] - axis) >= PAIR_TOL:          # a leg whose partner is a stub or missing - or a tail
            spares.append(f)
        else:
            others.append(f)
    reach_n = max(1, int(round(REACH / SLICE)))
    # stubs that never become columns: compact parts hanging under the body inside the legs' footprint
    stubs = []
    foot = legs + spares
    if foot:
        lx0, lx1 = min(f["x"] for f in foot) - 0.06, max(f["x"] for f in foot) + 0.06
        lz0, lz1 = min(f["z"] for f in foot) - 0.06, max(f["z"] for f in foot) + 0.06
        taken = np.zeros((SLICE_RES, SLICE_RES), bool)
        for f in feats:
            taken |= ndimage.binary_dilation(f["mask"], iterations=3)
        runs: list = []
        for i in range(g0 + reach_n + 1, int(0.85 * belly) + 1):
            for c in S[i]:
                if (c["m"] & taken).any() or not (0.15 * leg_area <= c["a"] <= 3.0 * leg_area):
                    continue
                x, z, el = _shape(c["m"])
                if el > 2.4 or not (lx0 <= x <= lx1 and lz0 <= z <= lz1):
                    continue
                for r in runs:
                    if r["last"] == i - 1 and (ndimage.binary_dilation(r["m"], iterations=2) & c["m"]).any():
                        r.update(last=i, m=c["m"])
                        break
                else:
                    runs.append({"first": i, "last": i, "m": c["m"], "x": x, "z": z})
        for r in runs:                                   # a stub stands in for the missing partner of a lone leg
            partner = any(abs(f["z"] - r["z"]) < 1.5 * PAIR_TOL and abs(f["x"] - r["x"]) > PAIR_TOL for f in spares)
            if partner and r["last"] - r["first"] + 1 >= max(3, int(0.08 * belly)) and r["last"] >= int(0.6 * belly):
                stubs.append({"x": r["x"], "z": r["z"], "bottom": r["first"], "mask": r["m"], "seen": {}})
    reach_lim, hanging, extra = g0 + reach_n, 0, 0
    if expected_legs is not None and sum(f["bottom"] <= reach_lim for f in legs) >= expected_legs:
        hang_lim = g0 + int(round(HANG / SLICE))             # parts ending well above the ground when the legs that
        hang = [f for f in legs if f["bottom"] > hang_lim]    # reach it already make the count: a hem, wings, arms
        legs = [f for f in legs if f["bottom"] <= hang_lim]   # (a pair ending just above it is a pair of lifted legs)
        others += hang
        hanging = len(hang)
        stubs = []                                             # nothing missing for a stub to stand in for
    if expected_legs is not None:                            # unpaired leg-like parts: legs only up to the count
        spares.sort(key=lambda f: (f["bottom"], abs(f["area"] - leg_area)))
        room = max(0, expected_legs - len(legs) - len(stubs))
        legs, others = legs + spares[:room], others + spares[room:]
        extra = sum(1 for f in spares[room:] if f["bottom"] <= reach_lim)
    else:
        legs += spares
    ground = min((f["bottom"] for f in legs), default=g0)
    allegs = legs + stubs
    for f in allegs:
        f["lift"] = f["bottom"] - ground
        f["reaches"] = f["lift"] <= REACH / SLICE
    # other ground contacts: parts in the ground band that no leg leads down to
    band = range(g0, min(len(S), ground + reach_n + 1))
    feet = np.zeros((SLICE_RES, SLICE_RES), bool)
    for f in legs:
        for i in band:
            if i in f["seen"]:
                feet |= f["seen"][i]
    low = np.zeros((SLICE_RES, SLICE_RES), bool)
    for i in band:
        low |= union[i]
    olab, on = ndimage.label(ndimage.binary_dilation(low, iterations=3))
    other_n = 0
    for k in range(1, on + 1):
        m = (olab == k) & low
        if not (m & feet).any() and m.sum() >= max(6, 0.1 * leg_area):
            other_n += 1
    per_leg = [{"x": round(float(f["x"]), 3), "z": round(float(f["z"]), 3), "reaches": bool(f["reaches"]),
                "bottom": round(f["lift"] * SLICE, 3)} for f in allegs]
    n_legs, reaching = len(allegs), sum(1 for f in allegs if f["reaches"])
    n_stubs = n_legs - reaching
    problems = []
    if expected_legs is not None and n_legs > expected_legs:
        problems.append(f"{n_legs} legs where {expected_legs} are expected")
    elif expected_legs is not None and n_legs < expected_legs:
        problems.append(f"{n_legs} legs where {expected_legs} are expected")
    if n_stubs:
        problems.append(f"{n_stubs} leg{'s' if n_stubs > 1 else ''} stop{'' if n_stubs > 1 else 's'} above the "
                        "ground (a stub ending in mid-air)")
    if extra and expected_legs is not None and expected_legs >= 4:   # a four-legged body's tail rarely stands
        problems.append(f"{extra} more leg-like part{'s' if extra > 1 else ''} on the ground beyond the "
                        f"{expected_legs} legs (an extra leg, or a tail standing like one)")
    if other_contacts is not None and other_n > other_contacts:
        problems.append(f"{other_n} other parts touch the ground where {other_contacts} are expected")
    note = (f"legs counted from cross-sections: {n_legs} ({reaching} reach the ground"
            + (f", {n_stubs} stop{'s' if n_stubs == 1 else ''} above it" if n_stubs else "") + ")"
            + (f", plus {other_n} other part{'s' if other_n != 1 else ''} on the ground (tail, hem, sack or wing tip)"
               if other_n else "")
            + (f"; {hanging} part{'s' if hanging != 1 else ''} hanging under the body not counted as legs (a hem, "
               "wings or arms - or extra legs)" if hanging else "")
            + (f"; expected {expected_legs}" if expected_legs is not None else ""))
    return {"legs": n_legs, "reaching": reaching, "stubs": n_stubs, "other_contacts": other_n,
            "per_leg": per_leg, "belly": round(hs[min(belly, len(hs) - 1)], 3), "ok": not problems,
            "hanging": hanging, "extra": int(extra), "problems": problems, "note": note}


# --- counts in a description: what the checks expect, and a prompt without them (MG-05) ---

_WORDS = {"no": 0, "zero": 0, "a": 1, "an": 1, "one": 1, "single": 1, "two": 2, "both": 2, "twin": 2, "a pair of": 2,
          "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "twelve": 12}
_PARTS = {"leg": "legs", "foot": "legs", "feet": "legs", "paw": "legs", "hoof": "legs", "hooves": "legs",
          "talon": "legs", "head": "heads", "tail": "tails", "horn": "horns", "antler": "horns", "wing": "wings",
          "arm": "arms"}
_NUMRE = r"(\d+|a pair of|no|zero|an?|one|single|two|both|twin|three|four|five|six|seven|eight|nine|ten|twelve)"
_PARTRE = r"(legs?|feet|foot|paws?|hooves|hoofs?|talons?|heads?|tails?|horns?|antlers?|wings?|arms?)"
# the counts a generator draws anyway: said again they make it count (and miscount); unusual counts are kept
_PLAIN = {"legs": {2, 4}, "heads": {1}, "tails": {1}, "horns": {1, 2}, "wings": {2}, "arms": {2}}
_GROUND = [
    # a bracket or clause about what touches the ground (batch 1's bat: "(the wing tips rest on the ground, so four
    # ground contacts)" -> clawed feet grew on the wing tips)
    r"\s*\([^()]*\b(?:ground|floor|contacts?)\b[^()]*\)",
    r"[,;]?\s*(?:so|giving|making|for)\s+(?:\w+\s+){0,2}ground\s+contacts?\b",
    r"[,;]?\s*(?:the|its|both)?\s*(?:\w+\s+){0,2}(?:tips?|tail|hem|wings?)\s+(?:rests?|touch(?:es)?|drags?|trails?)\s+(?:(?:on|along)\s+)?the\s+(?:ground|floor)\b",
    r"\b(?:all\s+(?:four|two|\d+)|both|its|his|her|their)\s+(?:feet|paws|hooves|legs|talons)\s+"
    r"(?:(?:planted|placed|set|resting|standing|flat|firmly|squarely|solidly)\s+)*(?:on|touching)\s+the\s+"
    r"(?:ground|floor|base)\b",
    r"\b(?:feet|paws|hooves|talons)\s+(?:(?:planted|placed|set|resting|flat|firmly|squarely|solidly)\s+)*on\s+the\s+"
    r"(?:ground|floor|base)\b",
    r"\b(?:standing\s+)?on\s+all\s+(?:fours|four\s+(?:legs|feet|paws|hooves))\b",
    r"\b(?:(?:its|the|a|his|her|their)\s+(?:\w+\s+){0,2}?)?(?:tail|cape|cloak|robe|hem|wing\s*tips?)\s+(?:touching|resting\s+on|"
    r"trailing\s+on|dragging\s+on|on)\s+the\s+(?:ground|floor)\b",
    r"\b(?:touching|resting on|planted on)\s+the\s+(?:ground|floor)\b",
    r"\bfirmly\s+planted\b",
]
_CONTACT = re.compile(r"\b(tail|cape|cloak|robe|hem|wing\s*tips?|sack|bag)\b[^.,;]{0,30}\b(?:touching|resting on|"
                      r"trailing on|dragging on|on)\s+the\s+(?:ground|floor)", re.I)


def _num(w: str) -> Optional[int]:
    w = w.lower()
    return int(w) if w.isdigit() else _WORDS.get(w)


def expected_counts(description: Optional[str]) -> dict:
    """Counts a description asks for: {'legs': 4, 'heads': 2, 'tails': 1, 'horns': 2, 'wings': 2, 'arms': 2,
    'other_contacts': 1}, only the parts it mentions. 'four legs', 'a pair of wings', 'six-legged', 'two-headed',
    'biped', 'quadruped', 'on all fours'; feet, paws, hooves and talons count as legs. other_contacts counts parts
    said to touch the ground that aren't feet (a tail on the ground, a cape trailing on the floor)."""
    out: dict = {}
    if not description:
        return out
    t = description.lower()
    for m in re.finditer(_NUMRE + r"[\s-]+(?:[a-z]+[\s-]+){0,2}?" + _PARTRE + r"\b", t):
        n, part = _num(m.group(1)), _PARTS.get(re.sub(r"s$", "", m.group(2)) if m.group(2) not in ("feet", "hooves")
                                                  else m.group(2))
        if n is not None and part and part not in out:
            out[part] = n
    for m in re.finditer(r"\b(\w+)-(legged|footed|headed|tailed|horned|winged|armed)\b", t):
        n = _num(m.group(1))
        part = {"legged": "legs", "footed": "legs", "headed": "heads", "tailed": "tails", "horned": "horns",
                "winged": "wings", "armed": "arms"}[m.group(2)]
        if n is not None and part not in out:
            out[part] = n
    if "legs" not in out:
        if re.search(r"\b(?:quadruped|on all fours)\b", t):
            out["legs"] = 4
        elif re.search(r"\bbiped(?:al)?\b", t):
            out["legs"] = 2
    contacts = len(_CONTACT.findall(description))
    if contacts:
        out["other_contacts"] = contacts
    return out


def strip_counts(description: Optional[str]) -> tuple:
    """A generator prompt without the counts it draws anyway and without ground-contact wording (said out loud, they
    make the image and shape models add legs and plant extra parts on the ground), and the counts for the checks.
    -> (prompt, expected_counts(description)). Unusual counts stay in the prompt ('three-headed', 'six wings',
    'eight legs'): leaving them out would change the subject."""
    counts = expected_counts(description)
    if not description:
        return description or "", counts
    t = description
    for pat in _GROUND:
        t = re.sub(pat, "", t, flags=re.I)

    def plain(n: Optional[int], part: Optional[str]) -> bool:
        return n is not None and part is not None and n in _PLAIN.get(part, set())

    def word(m) -> str:                                   # 'with four sturdy legs' -> 'with sturdy legs'
        n = _num(m.group("n"))
        raw = m.group("p").lower()
        part = _PARTS.get(raw if raw in ("feet", "hooves") else re.sub(r"s$", "", raw))
        if not plain(n, part):
            return m.group(0)
        return ("a " if n == 1 else "") + (m.group("adj") or "") + m.group("p")
    t = re.sub(r"\b(?P<n>" + _NUMRE[1:-1] + r")[\s-]+(?P<adj>(?:[a-z]+[\s-]+){0,2}?)(?P<p>" + _PARTRE[1:-1] + r")\b",
               word, t, flags=re.I)

    def hyph(m) -> str:                                   # 'a four-legged wolf' -> 'a wolf'
        part = {"legged": "legs", "footed": "legs", "headed": "heads", "tailed": "tails", "horned": "horns",
                "winged": "wings", "armed": "arms"}[m.group(2).lower()]
        return "" if plain(_num(m.group(1)), part) else m.group(0)
    t = re.sub(r"\b(\w+)-(legged|footed|headed|tailed|horned|winged|armed)\b\s*", hyph, t, flags=re.I)
    t = re.sub(r"\bwith\s*,\s*", "with ", t)
    t = re.sub(r"\b(?:with|and)\s+(?=[,.;]|$)", "", t)
    t = re.sub(r",\s*(?:legs|feet|paws|hooves|wings|horns|arms)\s*(?=[,.;]|$)", "", t, flags=re.I)  # '4 legs' as a list item
    t = re.sub(r"\s+([,.;])", r"\1", t)
    t = re.sub(r"([,;])\s*(?=[,.;]|$)", "", t)
    t = re.sub(r"\b(?:an?|the)\s+(an?)\s+", r"\1 ", t)
    t = re.sub(r"\ba(?=\s+[aeiou])", "an", t)
    return re.sub(r"\s{2,}", " ", t).strip(" ,;"), counts
