"""Part-by-part agreement between the drawings of one subject, before a multi-view model is built (MG-04).

Pixal3D multi-view fuses every drawing into one shape with no idea which drawing sees what, so a part that a drawing
shows in a place the other drawings can't explain is built twice. The batch-1 review (2026-12-05) found three ways:

  * seen past the body: a part at the far end of the body shows beside or above it in the front or back view, at a
    height where the side view has body all along. Nothing tells the model how deep it sits, and it is built at the
    near surface too. EN-BISON: from behind the horns show beside the hump (the head is hidden behind it), so two
    more horns grew on the hump. BS-ALPHA: the tail fans out beside the body in the front view, so a tail-shaped plume
    grew at the shoulder. BS-KING: the tail sits beside him in the front view; the kept build had two tails.
  * shown on the wrong side: a single part the front shows on one side of the character, drawn over the body in the
    side view of the other side (where the body would hide it). EN-CROW: the magnifying glass is in the right wing
    in the front view and on the belly in the left view, so a second glass grew on the left wing.
  * too many: a view shows more of a part than the subject has (a tail drawn twice, a forked tail).

Finding a part in a drawing needs a picture model (geometry can't tell a tail from a cape: they share the fur
colour); the vision model only says where each named part is (boxes), which clean concept drawings make an easy
question. The rules are then applied in code against the drawings' own outlines. Without the vision model nothing is
checked (a note says so).

check_parts(framed, description, expected_parts=None, llm=None) -> {"drop": [...], "redraw": {...}, "notes": [...],
"findings": [...], "located": {...}}. The caller applies drop/redraw the way check_views' drops and fix_views
redraws are applied (redraws through FLUX Klein edit, enhance_prompt off)."""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image

log = logging.getLogger("media-mcp.partcheck")

TILE = 512                     # each framed view's size in the picture sent to the vision model
PAST_COVER = 0.55              # side-view body covering this share of the way from the viewer's end to the part
END_SHARE = 0.5                # a part whose nearer edge is past the middle of the side view sits at that end
SIDE_DX = 0.12                 # a single part this far (share of the front's width) off centre is on that side
PART_WORDS = {
    "tail": r"tails?", "horn": r"horns?|antlers?", "wing": r"wings?", "ear": r"ears?",
}
_HELD = re.compile(r"\b(?:holds?|holding|carries|carrying|with)\s+(?:a|an|one|the|his|her|its)?\s*"
                   r"((?:[a-z-]+\s+){0,2}(?:glass|sack|bag|staff|wand|sword|hammer|axe|shield|book|lantern|bell|"
                   r"club|spear|pipe|cane|umbrella|scroll|rolling pin|pin|stick|net|torch|mug|cup|bottle|deck))\b",
                   re.I)
_SINGLE_PROPS = re.compile(r"\b(magnifying glass|monocle|sack|staff|wand|sword|hammer|axe|shield|book|lantern|bell|"
                           r"cowbell|club|spear|pipe|cane|umbrella|scroll|rolling pin|whistle)\b", re.I)


def parts_from(description: Optional[str], expected_parts: Optional[dict] = None) -> dict:
    """{part name: expected count or None} to look for: the expected_parts given (counts, held props by name), else
    tails, horns and wings the description names, and the single props it mentions. Ears only when asked for (they
    sit on the head, where the views agree)."""
    out: dict = {}
    ep = dict(expected_parts or {})
    for k, n in ep.items():
        if k in ("held_props", "props", "worn") and isinstance(n, (list, tuple)):
            for p in n:
                out[str(p).strip().lower()] = 1
            continue
        if k in ("legs", "heads", "faces", "arms"):
            continue
        name = {"tails": "tail", "horns": "horn", "wings": "wing", "ears": "ear"}.get(k, k.rstrip("s"))
        try:
            out[name] = int(n)
        except (TypeError, ValueError):
            out[name] = None
    d = (description or "").lower()
    nums = {"no": 0, "zero": 0, "one": 1, "a": 1, "single": 1, "two": 2, "pair of": 2, "three": 3, "four": 4}
    for name, rx in PART_WORDS.items():
        if name in out or name == "ear":
            continue
        m = re.search(rf"\b(no|zero|one|a|single|two|pair of|three|four|\d+)\s+(?:[a-z-]+\s+){{0,3}}?(?:{rx})\b", d)
        if m:
            n = nums.get(m.group(1)) if not m.group(1).isdigit() else int(m.group(1))
            if n != 0:
                out[name] = n
        elif re.search(rf"\b(?:{rx})\b", d):
            out[name] = None
    for m in list(_HELD.finditer(d)) + list(_SINGLE_PROPS.finditer(d)):
        p = m.group(1).strip()
        if p and p not in out and not any(p in k or k in p for k in out):
            out[p] = 1
    return out


PARTS_SYSTEM = ("You find parts in concept drawings of one character. Look carefully at each drawing separately. "
                "Answer only with JSON.")
PARTS_ASK = ("The picture shows {n} drawings of one subject ({what}), side by side, each labelled above it: {labels}. For "
             "each drawing and each of these parts: {parts}, give a box around every copy of the part that is "
             "VISIBLE in that drawing, as [left, top, right, bottom] in percent of THAT drawing's own square (0-100), "
             "or an empty list when the part can't be seen in it (hidden behind the body). A held object counts where "
             "it is drawn. Don't guess parts that aren't drawn. Answer: {{\"front\": {{\"<part>\": [[l, t, r, b], "
             "...]}}, ...}} with one key per drawing ({keys}).")


def _sheet(framed: dict) -> tuple:
    """The framed views side by side with a label over each, for the vision model. -> (path, order)"""
    from PIL import ImageDraw
    order = [v for v in ("front", "left", "back", "right") if v in framed]
    lab = {"front": "FRONT", "left": "LEFT SIDE (head to the left)", "right": "RIGHT SIDE (head to the right)",
           "back": "BACK"}
    head = 40
    im = Image.new("RGB", (TILE * len(order), TILE + head), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    for k, v in enumerate(order):
        im.paste(Image.open(framed[v]).convert("RGB").resize((TILE, TILE)), (k * TILE, head))
        dr.text((k * TILE + 10, 12), lab[v], fill=(0, 0, 0))
    out = Path(framed[order[0]]).with_name(Path(framed[order[0]]).stem + "_parts_ask.jpg")
    im.save(out, quality=90)
    return str(out), order


def ask_parts(framed: dict, parts: dict, llm: Callable, what: str = "character") -> Optional[dict]:
    """{view: {part: [boxes as fractions]}} from the vision model, or None when it gives no usable answer."""
    import base64
    path, order = _sheet(framed)
    lab = {"front": "FRONT", "left": "LEFT SIDE", "right": "RIGHT SIDE", "back": "BACK"}
    text = PARTS_ASK.format(n=len(order), what=what, labels=", ".join(lab[v] for v in order),
                            parts=", ".join(parts), keys=", ".join(f'"{v}"' for v in order))
    content = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,"
                                                  + base64.b64encode(Path(path).read_bytes()).decode()}},
               {"type": "text", "text": text}]
    try:
        data = llm(PARTS_SYSTEM, content, 1200, 0.0)
    except Exception as exc:  # noqa: BLE001
        log.info("part check: the vision model gave no answer (%s)", exc)
        return None
    return normalise(data, order, parts)


def normalise(data, order: list, parts: dict) -> Optional[dict]:
    """The model's answer -> {view: {part: [[l, t, r, b] fractions]}}; percent, fractions and 0-1000 understood;
    unknown parts and broken boxes left out."""
    if not isinstance(data, dict):
        return None
    alias = {"side": "left" if "left" in order else "right", "left side": "left", "right side": "right"}
    out: dict = {}
    for k, val in data.items():
        v = alias.get(str(k).lower().strip(), str(k).lower().strip())
        if v not in order or not isinstance(val, dict):
            continue
        got: dict = {}
        for p, boxes in val.items():
            pn = str(p).lower().strip()
            name = next((q for q in parts if q == pn or q in pn or pn.rstrip("s") == q), None)
            if name is None or not isinstance(boxes, list):
                continue
            if boxes and isinstance(boxes[0], (int, float)):
                boxes = [boxes]
            good = []
            for b in boxes:
                try:
                    b = [float(x) for x in b][:4]
                except (TypeError, ValueError):
                    continue
                if len(b) < 4:
                    continue
                top = max(b)
                f = 1.0 if top <= 1.0 else 100.0 if top <= 100.0 else 1000.0
                b = [min(1.0, max(0.0, x / f)) for x in b]
                if b[2] - b[0] > 0.005 and b[3] - b[1] > 0.005:
                    good.append(b)
            got[name] = got.get(name, []) + good
        out[v] = got
    return out if out else None


def _masks(framed: dict) -> dict:
    from texproject import _drawing_mask
    return {v: _drawing_mask(np.asarray(Image.open(p).convert("RGB").resize((TILE, TILE)))) for v, p in framed.items()}


def _bbox(m):
    ys, xs = np.nonzero(m)
    return (xs.min() / m.shape[1], ys.min() / m.shape[0], (xs.max() + 1) / m.shape[1], (ys.max() + 1) / m.shape[0]) \
        if len(xs) else None


def _cover(m: np.ndarray, y0: float, y1: float, x0: float, x1: float) -> float:
    """The share of the stretch x0..x1 (fractions) that the outline covers at rows y0..y1, taking the row band's
    union of columns (body that is there at any of those heights)."""
    H, W = m.shape
    a, b = int(y0 * H), max(int(y0 * H) + 1, int(y1 * H))
    c, d = int(min(x0, x1) * W), int(max(x0, x1) * W)
    if d - c < 2:
        return 0.0
    cols = m[a:b, c:d].any(axis=0)
    return float(cols.mean())


def evaluate(framed: dict, located: dict, parts: dict, masks: Optional[dict] = None) -> dict:
    """The rules, against the drawings' outlines. -> {"drop", "redraw", "notes", "findings"}"""
    masks = masks if masks is not None else _masks(framed)
    side = next((v for v in ("left", "right") if v in located and v in masks), None)
    found, redraw, drop, notes = [], {}, [], []

    def say(kind, view, part, text, fix):
        found.append({"kind": kind, "view": view, "part": part, "text": text})
        if fix == "drop":
            if view not in drop:
                drop.append(view)
        else:
            redraw.setdefault(view, [])
            if fix not in redraw[view]:
                redraw[view].append(fix)

    # 1. too many: a view shows more copies than the subject has
    for v, got in located.items():
        for p, boxes in got.items():
            want = parts.get(p)
            if want is not None and len(boxes) > want > 0:
                say("too_many", v, p, f"the {v.upper()} drawing shows {len(boxes)} {p}(s) where the subject has "
                    f"{want}", f"exactly {want} {p}{'s' if want > 1 else ''}, no second or forked {p}")
    if side:
        sm, sb = masks[side], _bbox(masks[side])
        head_left = side == "left"                # the rig's left view faces the picture's left
        for p in parts:
            sboxes = located[side].get(p) or []
            if not sboxes or sb is None:
                continue
            # where along the body the part sits in the side view: 0 at the head end, 1 at the rear end; its
            # head-side edge and its rear-side edge (a wing over the flank starts mid-body, a tail past the middle)
            length = max(1e-6, sb[2] - sb[0])

            def along(x):
                t = (x - sb[0]) / length
                return t if head_left else 1 - t
            head_edge = min(min(along(b[0]), along(b[2])) for b in sboxes)
            rear_edge = max(max(along(b[0]), along(b[2])) for b in sboxes)
            # 2. seen past the body
            for v, far in (("front", "rear"), ("back", "head")):
                vb = (located.get(v) or {}).get(p) or []
                if not vb or v not in masks:
                    continue
                at_far = head_edge >= END_SHARE if far == "rear" else rear_edge <= 1 - END_SHARE
                if not at_far:
                    continue
                y0 = min(b[1] for b in vb)
                y1 = max(b[3] for b in vb)
                # the stretch of the side view between the viewer's end of the body and the part, at its height
                if far == "rear":                 # front viewer: head end -> the part's nearest edge
                    s0 = sb[0] if head_left else sb[2]
                    s1 = min(b[0] for b in sboxes) if head_left else max(b[2] for b in sboxes)
                else:                             # back viewer: rear end -> the part's nearest edge
                    s0 = sb[2] if head_left else sb[0]
                    s1 = max(b[2] for b in sboxes) if head_left else min(b[0] for b in sboxes)
                if abs(s1 - s0) < 0.12 * length:
                    continue                      # the part is at the viewer's end after all
                cov = _cover(sm, y0, y1, s0, s1)
                log.info("part check: %s in the %s view at %.2f-%.2f high, %s end of the side view, body covers %.0f%% "
                         "of the way", p, v, y0, y1, far, cov * 100)
                if cov < PAST_COVER:
                    continue
                if v == "back" and len([w for w in masks if w != "back"]) >= 2:
                    say("seen_past", v, p, f"from behind the {p} shows past the body although it sits at the "
                        f"{'head' if far == 'head' else 'rear'} end (the side view), at a height where the body is "
                        f"there all along: the model would build it again at the back", "drop")
                else:
                    say("seen_past", v, p, f"the {v.upper()} drawing shows the {p} beside the body although it sits "
                        f"at the {far} end (the side view), at a height where the body is there all along: the model "
                        f"would build it again at the {v}",
                        f"the {p} is hidden behind the body from this side (it is at the {far} end), so it doesn't "
                        f"show here; everything else stays exactly the same")
        # 3. a single part on one side, drawn over the body in the other side's view
        fb = _bbox(masks["front"]) if "front" in masks else None
        for p, want in parts.items():
            fboxes = (located.get("front") or {}).get(p) or []
            # held or worn objects only: a tail is drawn past the rump in a side view whichever way it curls
            if want != 1 or len(fboxes) != 1 or fb is None or p in PART_WORDS:
                continue
            fcx = ((fboxes[0][0] + fboxes[0][2]) / 2 - (fb[0] + fb[2]) / 2) / max(1e-6, fb[2] - fb[0])
            if abs(fcx) < SIDE_DX:
                continue
            char_side = "right" if fcx < 0 else "left"     # the picture's left in the front view is the character's right
            if char_side == side:
                continue
            for b in located[side].get(p) or []:
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                H, W = sm.shape
                inside = sm[min(H - 1, int(cy * H)), min(W - 1, int(cx * W))]
                row = np.nonzero(sm[min(H - 1, int(cy * H))])[0]
                at_edge = len(row) and (cx * W - row.min() < 0.05 * W or row.max() - cx * W < 0.05 * W)
                if inside and not at_edge:
                    say("wrong_side", side, p, f"the front drawing has the {p} on the character's {char_side} side, "
                        f"but the {side.upper()} drawing shows it over the body, where the body would hide it: the "
                        f"model would build a second {p} on the {side}",
                        f"the {p} is on the character's {char_side} side, hidden behind the body from this side, so "
                        f"it is not in this view; everything else stays exactly the same")
                    break
    for f in found:
        notes.append(f"part check: {f['text']}")
    redraw = {v: "; ".join(fx) for v, fx in redraw.items() if v not in drop}
    return {"drop": drop, "redraw": redraw, "notes": notes, "findings": found}


def check_parts(framed: dict, description: Optional[str] = None, expected_parts: Optional[dict] = None,
                llm: Optional[Callable] = None, located: Optional[dict] = None) -> dict:
    """Check the named parts across the drawings (see the module text). `llm(system, content, max_tokens,
    temperature)` is producer._llm_json; `located` (a recorded answer, for tests) skips the question.
    -> {"drop": [views], "redraw": {view: instruction}, "notes": [...], "findings": [...], "located": {...}}"""
    res = {"drop": [], "redraw": {}, "notes": [], "findings": [], "located": None}
    if len(framed) < 2 or "front" not in framed:
        return res
    parts = {k: n for k, n in parts_from(description, expected_parts).items() if n != 0}
    if not parts:
        return res
    if located is None:
        if llm is None:
            res["notes"].append("part check skipped: it needs the vision model")
            return res
        what = (description or "character").split(",")[0][:80]
        located = ask_parts(framed, parts, llm, what)
        if located is None:
            res["notes"].append("part check skipped: the vision model gave no usable answer")
            return res
    out = evaluate(framed, located, parts)
    out["located"] = located
    return out
