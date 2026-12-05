"""Views for a multi-view 3D model: find the front / side / back drawings on a concept or turnaround sheet by their
labels, or take separate pictures, and frame every view the same way for Pixal3D's multi-view rig.

The rig (ComfyUI's Pixal3DMultiViewConditioning) wants square views, the object about 1/1.1 of the frame at its
widest and the same scale in every view. Each view is cut from its own drawing (other drawings on the sheet are
painted over with the background), centred on its own bounding box (the bounding box of a view is the 3D box seen
from that side, so the centres line up) and scaled by one factor for all views: the largest drawing spans 1/1.1 of
the frame. BiRefNet then cuts each view out in ComfyUI.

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


def _faces_left(mask: np.ndarray) -> bool:
    """Which way a side view faces: the head end (the top third's centre) against the whole drawing's box centre;
    a tail, cape or backpack trails behind."""
    ys, xs = np.nonzero(mask)
    top = ys < ys.min() + (ys.max() - ys.min()) * 0.35
    return float(xs[top].mean()) < (xs.min() + xs.max()) / 2


def _local_bg(region: np.ndarray) -> np.ndarray:
    """The most common colour of a region (its panel's background), to the nearest 8 levels."""
    q = (region.reshape(-1, 3) // 8).astype(np.int32)
    keys = q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2]
    k = np.bincount(keys).argmax()
    sel = region.reshape(-1, 3)[keys == k]
    return np.median(sel, axis=0)


def _drawing_at(a: np.ndarray, text_mask: np.ndarray, lab: dict, reach: float, taken: list,
                sides: tuple = ("above", "below")):
    """The drawing a label names: the biggest drawing just above or just below it, in its column, on its panel's own
    background. Returns (filled mask in sheet coordinates, box, gap, side) or None."""
    import cv2
    h, w = a.shape[:2]
    lx0, lx1, ly0, ly1 = lab["x"], lab["x"] + lab["w"], lab["y"], lab["y"] + lab["h"]
    lcx = (lx0 + lx1) / 2
    span = min(h * 0.5, max(reach * 4.0, h * 0.16))
    best = None
    for side in sides:
        y0, y1 = (max(0, int(ly0 - span)), int(ly0)) if side == "above" else (int(ly1), min(h, int(ly1 + span)))
        x0, x1 = max(0, int(lcx - reach * 2.4)), min(w, int(lcx + reach * 2.4))
        if y1 - y0 < 12 or x1 - x0 < 12:
            continue
        reg = a[y0:y1, x0:x1]
        m = _mask(reg, _local_bg(reg)) & ~text_mask[y0:y1, x0:x1]
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))     # thin panel lines
        k = max(3, int(reach / 18))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        labels, comps = _components(m, max(40, int(reach * reach * 0.02)))
        wide = [c["id"] for c in comps if (c["x1"] - c["x0"]) > reach * 3.2]
        if wide:        # drawings touching across the row (a strip of wall tiers): cut at the label's column
            col = np.zeros(m.shape, dtype=bool)
            col[:, max(0, int(lcx - reach * 1.05) - x0):max(0, int(lcx + reach * 1.05) - x0)] = True
            cut = np.isin(labels, wide)
            m = (m.astype(bool) & ~(cut & ~col)).astype(np.uint8)
            labels, comps = _components(m, max(40, int(reach * reach * 0.02)))
            # a panel's header bar cut to the column is a flat strip, not a drawing
            comps = [c for c in comps if not (cut[labels == c["id"]].any() and (c["y1"] - c["y0"]) < 0.4 * (c["x1"] - c["x0"]))]
        near = []
        for c in comps:
            ccx = x0 + (c["x0"] + c["x1"]) / 2
            gap = (ly0 - (y0 + c["y1"])) if side == "above" else ((y0 + c["y0"]) - ly1)
            if abs(ccx - lcx) > reach or gap > span * 0.3 or gap < -lab["h"]:
                continue                         # not in its column, or too far
            cw, ch = c["x1"] - c["x0"], c["y1"] - c["y0"]
            if ch < 10 or ch < 0.15 * cw:
                continue                         # a rule or a strip, not a drawing
            if float(reg[labels == c["id"]].std(axis=0).mean()) < 10:
                continue                         # one flat colour: a bar or a panel, not a drawing
            box = (x0 + c["x0"], y0 + c["y0"], x0 + c["x1"], y0 + c["y1"])
            if any(_overlap(box, t) > 0.5 for t in taken):
                continue
            near.append((c, gap, box))
        if not near:
            continue
        c, gap, box = max(near, key=lambda t: t[0]["area"])
        # pieces mostly inside its box belong to it (a crown, a tail tip, a held prop)
        mx, my = (c["x1"] - c["x0"]) * 0.06, (c["y1"] - c["y0"]) * 0.06
        bb = (c["x0"] - mx, c["y0"] - my, c["x1"] + mx, c["y1"] + my)
        ids = [c["id"]] + [o["id"] for o in comps if o is not c and o["area"] < c["area"]
                           and _overlap((o["x0"], o["y0"], o["x1"], o["y1"]), bb) >= 0.6]
        score = c["area"] / (1.0 + max(0, gap) / max(8.0, lab["h"] * 3))
        if best is None or score > best[0]:
            full = np.zeros((h, w), dtype=bool)
            full[y0:y1, x0:x1] = _fill(np.isin(labels, ids))
            ys, xs = np.nonzero(full)
            best = (score, full, (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1), max(0, gap), side)
    return None if best is None else best[1:]


def _overlap(b: tuple, o: tuple) -> float:
    """The share of box b inside box o."""
    ix = max(0.0, min(b[2], o[2]) - max(b[0], o[0]))
    iy = max(0.0, min(b[3], o[3]) - max(b[1], o[1]))
    area = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / area


_CACHE: dict = {}


def read_sheet(path: str, ocr: Optional[Callable] = None) -> dict:
    """Every object drawn with views on the sheet: [{"title", "views": {view: {"mask", "box"}}, "area"}], plus the
    other labelled drawings (a single picture each: modules, accessories), for picking one by its label. Kept for a
    few minutes, so object="all" reads a sheet once."""
    import time
    key = (str(path), Path(path).stat().st_mtime, ocr is not None)
    hit = _CACHE.get(key)
    if hit and time.time() - hit[0] < 600:
        return hit[1]
    sheet = _read_sheet(path, ocr)
    _CACHE.clear()
    _CACHE[key] = (time.time(), sheet)
    return sheet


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
            if lb["view"] == "front":
                cur = {"labels": [lb], "name": lb["name"], "row": rows.index(row) + 1}
                sets.append(cur)
            elif cur is not None and lb["view"] not in [x["view"] for x in cur["labels"] if x["view"] != "side"]:
                cur["labels"].append(lb)
    # a row of labels captions its drawings on one side: the side where most of them have a drawing close by
    # (round 18 sheets: turnaround labels sit under the drawings, prop-panel labels over them)
    for row in rows:
        votes = {"above": 0, "below": 0}
        for lb in row["items"]:             # each label votes for the side whose drawing is closer
            gaps = {}
            for sd in ("above", "below"):
                got = _drawing_at(a, text_mask, lb, lb.get("reach", w * 0.16), [], (sd,))
                if got and got[2] <= lb["h"] * 3:
                    gaps[sd] = got[2]
            if gaps:
                votes[min(gaps, key=gaps.get)] += 1
        row["vote"] = votes
        row["pref"] = "below" if votes["below"] > votes["above"] else "above"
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
    taken: list = []
    objects = []
    for st in sets:
        views: dict = {}
        for lb in st["labels"]:
            got = _drawing_at(a, text_mask, lb, lb["reach"], taken, lb["sides"][:1]) \
                or (_drawing_at(a, text_mask, lb, lb["reach"], taken, lb["sides"][1:]) if lb["sides"][1:] else None)
            if not got:
                continue
            m, box = got[0], got[1]
            taken.append(box)
            views.setdefault(lb["view"], []).append({"mask": m, "box": box, "text": lb["text"]})
        if "front" not in views:
            continue
        top = min(v["box"][1] for vs in views.values() for v in vs)
        x0 = min(v["box"][0] for vs in views.values() for v in vs)
        x1 = max(v["box"][2] for vs in views.values() for v in vs)
        title = st["name"]
        if not title:                             # the nearest heading above the drawings
            heads = [ln for ln in lines if not _label_of(ln["text"]) and ln["y"] + ln["h"] <= top + 4
                     and ln["x"] < x1 and ln["x"] + ln["w"] > x0 and len(re.findall(r"[A-Za-z]", ln["text"])) >= 3
                     and not ln["text"].strip().startswith(("(", "（"))
                     and sum(ch.isupper() for ch in ln["text"]) >= sum(ch.islower() for ch in ln["text"])]
            if heads:
                title = max(heads, key=lambda ln: ln["y"])["text"]
        area = sum(int(v["mask"].sum()) for vs in views.values() for v in vs)
        objects.append({"title": (title or "").strip(), "views": views, "area": area, "row": st.get("row")})
    singles = []
    for ln in lines:                              # any other label names one drawing (a module, an accessory)
        if _label_of(ln["text"]) or len(re.findall(r"[A-Za-z]", ln["text"])) < 3:
            continue
        singles.append(ln)
    return {"image": a, "objects": objects, "singles": singles, "text_mask": text_mask}


def _views_of(obj: dict, side_view: str, notes: list) -> dict:
    out: dict = {}
    for view in ("front", "left", "right", "back", "side"):
        for v in obj["views"].get(view, []):
            name = view
            if view == "side":
                faces_left = _faces_left(v["mask"]) if side_view == "auto" else side_view == "faces_left"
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


def find_views(path: str, side_view: str = "auto", ocr: Optional[Callable] = None, obj: Optional[str] = None,
               skip: tuple = ()):
    """(views {front/left/back/right: {"mask", "box"}}, notes, the object list) for one object on the sheet:
    the only one, the biggest when it clearly dominates (a character beside small accessory views), or the one
    `obj` names (its number, or words of its title or of a single drawing's label)."""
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
            scored = sorted(((_match(o["title"], q), i) for i, o in enumerate(objects)), reverse=True)
            if scored and scored[0][0] >= 0.6:
                same = [i for sc, i in scored if sc >= scored[0][0] - 0.02]
                if len(same) > 1:                # e.g. "gate closed" on every tier of a walls sheet
                    raise ValueError(f"{len(same)} objects on the sheet match {q!r}: "
                                     + "; ".join(listing[i] for i in sorted(same))
                                     + ". Pass object= with the number of the one you want")
                pick = objects[scored[0][1]]
            else:                                # a single labelled drawing: a module, an accessory
                cands = sorted(((_match(ln["text"], q), k) for k, ln in enumerate(sh["singles"])), reverse=True)
                if cands and cands[0][0] >= 0.6:
                    ln = sh["singles"][cands[0][1]]
                    lb = dict(ln, reach=max(ln["w"] * 0.9, a_w(sh) * 0.08))
                    # the drawing nearest the label: a caption sits just under its drawing, a section title just
                    # over it (round 19: "FULL TANK WARHAMMER" took the big body drawing above it, not the hammer)
                    found = [g for g in (_drawing_at(sh["image"], sh["text_mask"], lb, lb["reach"], [], (sd,))
                                         for sd in ("above", "below")) if g]
                    got = min(found, key=lambda g: g[2]) if found else None
                    if len(found) == 2 and abs(found[0][2] - found[1][2]) <= ln["h"]:
                        got = max(found, key=lambda g: int(g[0].sum()))
                    if got:
                        got = got[:2]
                        notes.append(f"one drawing used: the one labelled {ln['text'].strip()!r} (no views, so the "
                                     "model is built from this one picture)")
                        return {"front": {"mask": got[0], "box": got[1]}}, notes, listing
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
        if big[0]["area"] >= 2.5 * big[1]["area"]:
            pick = big[0]
            notes.append("the sheet also has views of: " + "; ".join(l for o, l in zip(objects, listing) if o is not pick)
                         + " (pass object= with a number or name for one of them)")
        else:
            raise ValueError("this sheet shows several objects with views; pass object= with a number or name, or "
                             "object=\"all\" for one model each: " + "; ".join(listing))
    views = _views_of(pick, side_view, notes)
    dropped = [v for v in list(views) if v != "front" and (v in skip or ("side" in skip and v in ("left", "right")))]
    for v in dropped:
        views.pop(v)
    notes.insert(0, f"views read from the sheet for {pick['title'] or 'the object'}: "
                    + ", ".join(v for v in ORDER if v in views)
                    + (f" (left out as asked: {', '.join(dropped)})" if dropped else ""))
    return views, notes, listing


def a_w(sh: dict) -> int:
    return sh["image"].shape[1]


def list_objects(path: str, ocr: Optional[Callable] = None) -> list:
    return [o["title"] or f"object {i + 1}" for i, o in enumerate(read_sheet(path, ocr)["objects"])]


def frame_views(images: dict, dest: Path, stem: str) -> dict:
    """{view: (RGB array, mask, box)} -> {view: path of the framed 1024 square PNG}: one scale for all views, each
    centred on its own box, everything outside its drawing painted with the background colour."""
    import cv2
    longest = max(max(b[2] - b[0], b[3] - b[1]) for _, _, b in images.values())
    scale = FRAME / PAD / longest
    side = FRAME / scale                               # the square window in source pixels
    paths = {}
    for view, (a, m, b) in images.items():
        px, py = int((b[2] - b[0]) * 0.15) + 4, int((b[3] - b[1]) * 0.15) + 4      # its own panel's background
        bg = _local_bg(a[max(0, b[1] - py):b[3] + py, max(0, b[0] - px):b[2] + px])
        keep = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        clean = np.where(keep[..., None], a, bg.astype(a.dtype))
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        x0, y0 = cx - side / 2, cy - side / 2
        # the window may run past the picture: paste into a background-coloured canvas first
        pad = int(np.ceil(side)) + 2
        canvas = np.empty((a.shape[0] + 2 * pad, a.shape[1] + 2 * pad, 3), dtype=a.dtype)
        canvas[:] = bg.astype(a.dtype)
        canvas[pad:pad + a.shape[0], pad:pad + a.shape[1]] = clean
        crop = Image.fromarray(canvas).crop((int(round(x0 + pad)), int(round(y0 + pad)),
                                             int(round(x0 + pad + side)), int(round(y0 + pad + side))))
        p = dest / f"{stem}_{view}.png"
        crop.resize((FRAME, FRAME), Image.LANCZOS).save(p)
        paths[view] = str(p)
    return paths


def from_sheet(path: str, dest: Path, stem: str, side_view: str = "auto", ocr: Optional[Callable] = None,
               obj: Optional[str] = None, skip: tuple = ()):
    a = np.asarray(Image.open(path).convert("RGB"))
    views, notes, _ = find_views(path, side_view, ocr, obj, skip)
    return frame_views({v: (a, d["mask"], d["box"]) for v, d in views.items()}, dest, stem), notes


def from_pictures(pictures: dict, dest: Path, stem: str):
    """Separate pictures, one per view (each one drawing on a plain background)."""
    import cv2
    images = {}
    for view, path in pictures.items():
        a = np.asarray(Image.open(path).convert("RGB"))
        m = _mask(a, _background(a))
        k = max(3, a.shape[1] // 160)
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        lab, comps = _components(m, int(a.shape[0] * a.shape[1] * 0.002))
        if not comps:
            raise ValueError(f"views.{view}: nothing found on a plain background")
        m = _fill(np.isin(lab, [c["id"] for c in comps]))
        ys, xs = np.nonzero(m)
        images[view] = (a, m, (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    return frame_views(images, dest, stem), [f"views given: {', '.join(v for v in ORDER if v in pictures)}"]


def strip(paths: dict, out: Path) -> str:
    """The framed views side by side (what the model was built from), for the result."""
    views = [v for v in ORDER if v in paths]
    tile = 384
    im = Image.new("RGB", (tile * len(views), tile), (40, 40, 40))
    for i, v in enumerate(views):
        im.paste(Image.open(paths[v]).convert("RGB").resize((tile, tile), Image.LANCZOS), (i * tile, 0))
    im.save(out)
    return str(out)
