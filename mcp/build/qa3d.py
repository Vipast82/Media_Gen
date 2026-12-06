"""The model check after a 3D build, done the way a person reviews it (Quality Brief MG-06, MG-04).

The old check sent one 10-angle sheet (each view about 250 px, the model at half the frame) with one generic
question; on batch 1 it called 6 of 10 broken models "good" and flagged parts that were there. This one:
  * looks at the 16 review renders (mesh_tools.review_renders: 8 level turns, 4 low views under the belly, top,
    bottom, 2 ground-level sides, each 768 px framed tight), sent four at a time at full size;
  * asks counting questions per part (heads, tails, legs that reach the ground, leg stubs that don't, horns, wings,
    ears, and each held item by name), with the view that shows each part, of every group of views AND of the
    concept drawing;
  * compares the model with expected_parts (or what the description says) and with the drawing, part by part;
  * says "good" only when everything agrees and no group is unsure, "unsure" when groups disagree or can't see a
    part, "bad" naming the views that show each problem;
  * optionally asks twice with the views grouped differently and reports a problem only when both passes see it;
  * takes a hole or gap claim only when the mesh is open (the caller passes open_edges).
5.33.0 (brief update 2-3): also counts faces anywhere (MG-15: a face at both ends, on a tail tip, at the back of a
shell) and paws held up off the ground (MG-14: a second pair under the chest); a creature is expected to have one head,
one face and, on four legs, no raised paws unless told otherwise. Worn items the description names (bow tie, monocle,
goggles, radio...) and every item the drawing shows are counted one each, and the drawing is shown beside each group
of views to say what came out different (MG-16: a chair reduced to a box, a lost check pattern).
It never changes the model: it returns a verdict and notes for the job."""
from __future__ import annotations

import base64
import io
import logging
import re
from pathlib import Path
from typing import Callable, Optional

log = logging.getLogger("media-mcp.qa3d")

PARTS = ("heads", "faces", "tails", "legs", "stubs", "arms", "horns", "wings", "ears")
PART_WORDS = {"heads": "heads", "faces": "faces (eyes with a nose, snout, beak or mouth) anywhere on the model, also at the back, on a "
              "tail tip, under a tail or on the back of a shell", "tails": "tails",
              "legs": "legs that reach the ground (feet standing on the ground)",
              "stubs": "legs or leg stubs that stop above the ground (not touching it)",
              "arms": "arms, hands or paws held up off the ground: limbs ending in a hand or paw that don't stand on the "
                      "ground, for example a pair folded under the chest (not wings, not legs)",
              "horns": "horns (not tusks)", "wings": "wings", "ears": "ears"}
NUM = {"no": 0, "zero": 0, "none": 0, "a": 1, "an": 1, "one": 1, "single": 1, "two": 2, "pair of": 2, "three": 3,
       "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8}
_NOUN = {"tail": "tails", "tails": "tails", "horn": "horns", "horns": "horns", "wing": "wings", "wings": "wings",
         "head": "heads", "heads": "heads", "leg": "legs", "legs": "legs", "ear": "ears", "ears": "ears",
         "arm": "arms", "arms": "arms", "face": "faces", "faces": "faces"}
_COUNT_RX = re.compile(r"(?i)\b(no|zero|none|an?|one|single|two|three|four|five|six|seven|eight|\d+)\s+"
                       r"(?:[a-z-]+\s+){0,4}?(tails?|horns?|wings?|heads?|legs?|ears?|arms?|faces?)\b")
_HOLD_RX = re.compile(r"(?i)\b(?:holds?|holding|carries|carrying|clutching|clutches|wields?|wielding)\s+"
                      r"(?:an?\s+|the\s+|his\s+|her\s+|its\s+)?([a-z][a-z -]{2,40}?)(?=,|;|\.|$| and | on | in | with )")
_PLUS_RX = re.compile(r"(?i)\bplus\s+(?!an?\s|one\s|two\s)(?:[a-z-]+\s+){0,2}?(tail|horn|wing|ear|head)\b")
# worn or carried items a description names: each is counted on the model (one each) - the elephant's monocle built
# as two rings, the raccoon's two radios, the skunk's second bow tie under its tail, the hawk's missing goggles
_WORN_RX = re.compile(r"(?i)\b(bow ?tie|monocle|goggles|sunglasses|glasses|spectacles|top hat|cowboy hat|fedora|hat|"
                      r"cap|helmet|crown|scarf|bandana|cape|collar|radio|walkie-talkie|backpack|satchel|whistle|mask|"
                      r"visor|headband|necktie|cardigan|vest|medal|badge|sack|bag)\b")
HOLE_RX = re.compile(r"(?i)\b(hole|holes|opening|gap|torn|tear|missing surface|see[- ]through|hollow)\b")
OPEN_EDGE_HOLE = 0.5


def expected_from_description(description: Optional[str]) -> dict:
    """{"tails": 1, "horns": 2, ..., "held_props": [...]} from what a description states ("one ringed tail", "two
    cream horns", "no wings", "holds brown candy sack"). Parts it doesn't mention are left out (unknown)."""
    out: dict = {}
    text = description or ""
    for m in _COUNT_RX.finditer(text):
        w = m.group(1).lower()
        n = int(w) if w.isdigit() else NUM.get(w)
        part = _NOUN[m.group(2).lower()]
        if n is None:
            continue
        if part in out and text[:m.start()].rstrip().lower().endswith("plus"):
            out[part] += n                        # "one horn plus a small horn"
            continue
        if part in out and out[part] != n:
            continue                              # "two arms ... two legs": keep the first value for a part
        out[part] = n
    for m in _PLUS_RX.finditer(text):           # "one big horn plus small horn" is two horns
        part = _NOUN[m.group(1).lower()]
        if part in out:
            out[part] += 1
    props = [re.sub(r"\s+", " ", m.group(1)).strip(" -") for m in _HOLD_RX.finditer(text)]
    for m in _WORN_RX.finditer(text):
        w = m.group(1).lower()
        if not any(w in p.lower() or p.lower() in w for p in props):
            props.append(w)
    if props:
        out["held_props"] = props[:6]
    return out


def parse_expected(expected_parts: Optional[dict], description: Optional[str] = None,
                   expected_legs: Optional[int] = None) -> dict:
    """expected_parts as given (keys heads, tails, legs, horns, wings, ears, held_props), filled in from the
    description for parts it doesn't give. expected_legs is legs that reach the ground."""
    exp = expected_from_description(description)
    given_items: dict = {}
    for k, v in (expected_parts or {}).items():
        k = {"tail": "tails", "horn": "horns", "wing": "wings", "head": "heads", "leg": "legs", "ear": "ears",
             "props": "held_props", "held": "held_props"}.get(k, k)
        if k in ("held_props", "worn"):
            given_items[k] = [str(x) for x in (v if isinstance(v, (list, tuple)) else [v]) if str(x).strip()]
        elif k in PARTS:
            try:
                exp[k] = int(v)
            except (TypeError, ValueError):
                pass
    if given_items:                               # given held props replace the description's; worn ones add to them
        held = given_items.get("held_props", exp.get("held_props") or [])
        exp["held_props"] = list(dict.fromkeys(held + given_items.get("worn", [])))
    if expected_legs is not None:
        exp["legs"] = int(expected_legs)
        # a creature: one head and one face unless said otherwise (MG-15: a face at both ends), and on four legs no
        # paws held up besides them (MG-14: a second pair folded under the chest)
        exp.setdefault("heads", 1)
        exp.setdefault("faces", exp["heads"])
        if int(expected_legs) >= 4:
            exp.setdefault("arms", 0)
    return exp


SYSTEM = ("You inspect a 3D game model, or the concept drawing it was made from, and count its parts one by one. "
          "You are careful and literal: you count what you can see, you say which picture shows it, and you say "
          "'unsure' about a part you can't see well. Answer only with JSON.")

ASK_MODEL = ("The images show ONE 3D model of {what}, seen from these views: {views}. Count its parts as far as these "
             "views show them; a pair of glasses or goggles is one item. For each part give the number and the view that shows it best; list a part as unsure "
             "when these views can't show it (it may be hidden). Parts: {parts}{props}. Also list clear defects you "
             "can see (a doubled or extra part, a part in the wrong place, a leg that stops in mid-air, a lump, "
             "shards), each with the view that shows it. The flat end of a handle, a base or an underside seen from "
             "below is not a hole.{compare} Answer: {{\"counts\": {{{keys}}}, \"seen_in\": {{\"<part>\": \"<view>\"}}, "
             "\"unsure\": [\"<part>\"], \"problems\": [{{\"what\": \"...\", \"view\": \"<view>\"}}], "
             "\"changed\": [{{\"item\": \"...\", \"what\": \"...\", \"view\": \"<view>\"}}]}}")
COMPARE = (" The first image is the concept drawing, for comparison only (don't count its parts). Under \"changed\" "
           "list each item or part that came out clearly different from the drawing: reduced to a plain block or box, "
           "missing a piece (a chair without its backrest, a harness or strap gone), a pattern lost (a check or stripes "
           "painted plain), a clearly wrong colour, or an item in the wrong place (a bell in the mouth instead of on the "
           "collar). Style differences and small details are not changes.")

ASK_DRAWING = ("The image is the concept drawing of {what}: one character or object drawn from several sides (front, "
               "side, back). Count its parts ONCE (not once per drawing): {parts}{props}. Also list by name every item it "
               "wears, holds, carries or sits on (a hat, glasses, a scarf, a bag, a chair, a blanket, a bell), up to "
               "eight, with how many of each it has (a crossbow's two valve wheels: 2). Answer: {{\"counts\": {{{keys}}}, "
               "\"unsure\": [\"<part>\"], \"items\": {{\"<item>\": <how many>}}}}")


def _img(path: Path, max_side: int = 768) -> dict:
    from PIL import Image
    im = Image.open(path).convert("RGB")
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}}


def _keys(props: list) -> str:
    ks = [f"\"{p}\": 0" for p in PARTS] + [f"\"{p}\": 0" for p in props]
    return ", ".join(ks)


def _parts_text(props: list) -> tuple:
    parts = "; ".join(f"{p} = {PART_WORDS[p]}" for p in PARTS)
    pr = ("; and these held or worn items, each counted separately: " + ", ".join(f"\"{p}\"" for p in props)) if props else ""
    return parts, pr


def _num(v) -> Optional[int]:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def ask_group(llm: Callable, tiles: list, what: str, props: list, drawing: Optional[Path] = None) -> Optional[dict]:
    """One request: up to 4 (view, path) tiles, after the concept drawing when given (MG-16: the drawing beside the
    views, to say what came out different). -> {"counts", "seen_in", "unsure", "problems", "changed", "views"}."""
    views = [v for v, _ in tiles]
    parts, pr = _parts_text(props)
    content: list = []
    if drawing is not None:
        content.append({"type": "text", "text": "Concept drawing (for comparison):"})
        content.append(_img(Path(drawing), 768))
    for v, p in tiles:
        content.append({"type": "text", "text": f"View: {v}"})
        content.append(_img(Path(p)))
    content.append({"type": "text", "text": ASK_MODEL.format(what=what, views=", ".join(views), parts=parts, props=pr,
                                                             keys=_keys(props),
                                                             compare=COMPARE if drawing is not None else "")})
    try:
        data = llm(SYSTEM, content, 900, 0.0)
    except Exception as exc:  # noqa: BLE001
        log.info("model check: no answer for %s (%s)", views, exc)
        return None
    if not isinstance(data, dict):
        return None
    counts = {k: _num(v) for k, v in (data.get("counts") or {}).items()}
    seen = {str(k): str(v) for k, v in (data.get("seen_in") or {}).items()}
    unsure = [str(x) for x in (data.get("unsure") or [])]
    probs = []
    for x in data.get("problems") or []:
        if isinstance(x, dict) and str(x.get("what") or "").strip():
            probs.append({"what": str(x["what"])[:160], "view": str(x.get("view") or "")[:30]})
        elif isinstance(x, str) and x.strip():
            probs.append({"what": x[:160], "view": ""})
    changed = []
    for x in data.get("changed") or []:
        if isinstance(x, dict) and str(x.get("what") or "").strip():
            changed.append({"item": str(x.get("item") or "")[:60].strip().lower(), "what": str(x["what"])[:160],
                            "view": str(x.get("view") or "")[:30]})
    return {"counts": counts, "seen_in": seen, "unsure": unsure, "problems": probs, "changed": changed, "views": views}


def ask_drawing(llm: Callable, drawing: Path, what: str, props: list) -> Optional[dict]:
    parts, pr = _parts_text(props)
    try:
        data = llm(SYSTEM, [_img(drawing, 1280), {"type": "text", "text": ASK_DRAWING.format(
            what=what, parts=parts, props=pr, keys=_keys(props))}], 600, 0.0)
    except Exception as exc:  # noqa: BLE001
        log.info("model check: no answer for the drawing (%s)", exc)
        return None
    if not isinstance(data, dict):
        return None
    raw = data.get("items") or []
    pairs = list(raw.items()) if isinstance(raw, dict) else [(x, None) for x in raw]
    items = {str(k).strip().lower()[:40]: _num(v) for k, v in pairs if str(k).strip()}
    return {"counts": {k: _num(v) for k, v in (data.get("counts") or {}).items()},
            "unsure": [str(x) for x in (data.get("unsure") or [])], "items": dict(list(items.items())[:8])}


SECOND_FACE = ("The first picture shows a 3D model's head from the front. The other pictures show the same model from "
               "behind, above and below. Is there a SECOND face anywhere apart from the head seen in the first "
               "picture: eyes, a nose, a snout, a mouth or a beak on the back, the rump, the tail, a shell, a pack or "
               "under the tail? Patterns and markings that don't look like a face don't count. Answer only with JSON: "
               "{{\"answer\": \"yes\" | \"no\" | \"unsure\", \"where\": \"...\", \"view\": \"<view>\"}}")


def ask_second_face(llm: Callable, tiles: list, what: str) -> Optional[dict]:
    """A yes/no question with the rear views (brief MG-15: the count of faces, asked of four views at a time, missed
    the skunk's second face under its tail; one direct question about the far end is easier to answer)."""
    by = dict(tiles)
    front = by.get("front")
    rear = [(v, by[v]) for v in ("back", "back-left", "back-right", "top", "bottom", "low-back-left") if v in by][:4]
    if not front or not rear:
        return None
    content: list = [{"type": "text", "text": "View: front"}, _img(Path(front))]
    for v, p in rear:
        content.append({"type": "text", "text": f"View: {v}"})
        content.append(_img(Path(p)))
    content.append({"type": "text", "text": f"The model is {what}. " + SECOND_FACE.format()})
    try:
        data = llm(SYSTEM, content, 200, 0.0)
    except Exception as exc:  # noqa: BLE001
        log.info("second-face question: no answer (%s)", exc)
        return None
    if not isinstance(data, dict):
        return None
    ans = str(data.get("answer") or "").strip().lower()
    return {"answer": ans if ans in ("yes", "no", "unsure") else None, "where": str(data.get("where") or "")[:120],
            "view": str(data.get("view") or "")[:30]}


def _combine(groups: list, keys: list) -> tuple:
    """Per part across groups: the highest count a group gives while sure of it, with the view that shows it;
    disagreement = two sure groups giving different non-zero counts. -> (counts, views, disagree, unsure)."""
    counts, views, disagree, unsure = {}, {}, [], []
    for k in keys:
        sure = [(g["counts"].get(k), g) for g in groups if g and k not in g["unsure"] and g["counts"].get(k) is not None]
        if not sure:
            unsure.append(k)
            continue
        best, g = max(sure, key=lambda t: t[0])
        counts[k] = best
        views[k] = g["seen_in"].get(k) or (g["views"][0] if g["views"] else "")
        nz = {c for c, _g in sure if c}
        if len(nz) > 1:
            disagree.append(k)
    return counts, views, disagree, unsure


def _groupings(tiles: list, size: int, passes: int) -> list:
    first = [tiles[i:i + size] for i in range(0, len(tiles), size)]
    if passes < 2:
        return [first]
    n = (len(tiles) + size - 1) // size
    second = [tiles[i::n] for i in range(n)]               # the same views, mixed differently
    return [first, second]


def review(tiles: list, drawing: Optional[Path], *, expected_parts: Optional[dict] = None,
           description: Optional[str] = None, expected_legs: Optional[int] = None, other_ground_contacts: int = 0,
           votes: int = 1, glb=None, open_edges: Optional[Callable] = None, llm: Optional[Callable] = None,
           group_size: int = 4) -> dict:
    """The check. tiles: [(view name, png)] from mesh_tools.review_renders. Returns {verdict: good|unsure|bad|None,
    counts_model, counts_drawing, expected, problems: [{part, what, views}], note, warning}. verdict None when the
    vision model gave no answer at all."""
    if llm is None:
        import producer as _producer
        llm = _producer._llm_json
    exp = parse_expected(expected_parts, description, expected_legs)
    props = list(exp.get("held_props") or [])
    what = (description or "").strip()[:200] or "a character or object"
    have_drawing = bool(drawing) and Path(drawing).is_file()
    dr = ask_drawing(llm, drawing, what, props) if have_drawing else None
    item_n: dict = {}                              # how many of each item the drawing shows (default one)
    for it, n in ((dr or {}).get("items") or {}).items():   # MG-16/17: every prop the drawing shows is checked
        same = next((p for p in props if it in p.lower() or p.lower() in it), None)
        if same is None and len(props) < 8:
            props.append(it)
            same = it
        if same is not None and n and n > 0:
            item_n[same] = n
    keys = list(PARTS) + props
    if other_ground_contacts:                      # brief MG-05: wing tips or a tail tip on the ground aren't legs
        what += (f" (besides its legs it touches the ground in {int(other_ground_contacts)} other place(s), such as "
                 "wing tips or a tail tip: don't count those as legs)")
    passes = []
    for grouping in _groupings(list(tiles), group_size, 2 if votes >= 2 else 1):
        groups = [ask_group(llm, g, what, props, drawing if have_drawing else None) for g in grouping]
        groups = [g for g in groups if g]
        if groups:
            passes.append(groups)
    if not passes:
        return {"verdict": None, "counts_model": {}, "counts_drawing": {}, "expected": exp, "problems": [],
                "note": "the model check got no answer from the vision model", "warning": None}
    dcounts = {k: v for k, v in ((dr or {}).get("counts") or {}).items() if k not in (dr or {}).get("unsure", [])}

    def problems_of(groups):
        counts, views, disagree, unsure = _combine(groups, keys)
        found = []
        for k in keys:
            if k not in counts:
                continue
            m = counts[k]
            want = exp.get(k) if k in PARTS else (item_n.get(k, 1) if k in props else None)
            ref, src = (want, "expected") if want is not None else (dcounts.get(k), "drawing")
            if k == "stubs" and m:
                found.append({"part": k, "what": f"{m} leg(s) stop in mid-air", "views": [views.get(k, "")]})
            elif ref is not None and k != "stubs" and m != ref:
                if src == "drawing" and ref == 0 and k not in ("heads", "faces"):
                    continue        # "0 ears / tails in the drawing" is mostly a stylised or hidden part (batch 1
                    #                 re-check: the owl's ear tufts, the bat's tail were called extra)
                if (k in props or k == "ears") and 0 < m < ref:
                    continue        # fewer items seen than drawn: views hide them (the goose's second shoulder
                    #                 pad); missing (0) or extra items still count
                why = (" (a head or face at both ends?)" if k in ("heads", "faces") and m > ref else
                       " (an extra pair of limbs held up under the body?)" if k == "arms" and m > ref else "")
                found.append({"part": k, "what": f"{m} {k} where the {src} has {ref}{why}", "views": [views.get(k, "")]})
        return counts, found, disagree, unsure, groups

    results = [problems_of(g) for g in passes]
    second = None
    if exp.get("faces") == 1 or exp.get("heads") == 1:
        second = ask_second_face(llm, list(tiles), what)
    counts, found, disagree, unsure, groups = results[0]
    if len(results) > 1:                           # votes: a problem counts only when both passes see it
        other = {(p["part"], p["what"]) for p in results[1][1]}
        confirmed = [p for p in found if (p["part"], p["what"]) in other]
        shaky = [p for p in found if (p["part"], p["what"]) not in other]
        disagree = sorted(set(disagree) | set(results[1][2]) | {p["part"] for p in shaky})
        found = confirmed
        for p in found:
            v2 = next((q["views"] for q in results[1][1] if (q["part"], q["what"]) == (p["part"], p["what"])), [])
            p["views"] = sorted({v for v in p["views"] + v2 if v})
    # free-text defects: shown, but they only decide the verdict with votes (seen in both passes)
    seen_text = list(dict.fromkeys((p["what"], p["view"]) for g in groups for p in g["problems"]))
    holes = [t for t in seen_text if HOLE_RX.search(t[0])]
    dropped_holes = 0
    if holes and (open_edges is not None) and glb is not None:
        try:
            oe = open_edges(glb)
        except Exception:  # noqa: BLE001
            oe = None
        if oe is not None and oe < OPEN_EDGE_HOLE:
            seen_text = [t for t in seen_text if not HOLE_RX.search(t[0])]
            dropped_holes = len(holes)
    # items that came out different from the drawing (MG-16): each pass's changes; with votes only those both passes
    # name (by item) count as problems, without votes they make the verdict "unsure" at least
    named = [k.lower() for k in keys]

    def changes_of(gs):
        out = {}
        for g in gs:
            for c in g.get("changed") or []:
                it = (c["item"] or "").lower()
                # only a named part or item counts: "the cleaver may differ" (the whole prop) was said of props that
                # passed review (batch 1 re-check: cleaver, dagger, wrench)
                if it and any(it in k or k in it for k in named):
                    out.setdefault(it, c)
        return out
    ch = changes_of(groups)
    if len(passes) > 1:
        ch2 = changes_of(passes[1])
        both = {k: c for k, c in ch.items() if k in ch2}
        for k, c in both.items():
            found.append({"part": k, "what": f"{k}: {c['what']}", "views": [c["view"]]})
        ch = {k: c for k, c in ch.items() if k not in both}
    if second and second.get("answer") == "yes":
        found.append({"part": "faces", "what": "a second face (eyes, nose or mouth) away from the head: "
                      + (second.get("where") or "seen from behind") + " (a head or face at both ends?)",
                      "views": [second.get("view") or "back"]})
    must = [k for k in keys if k in exp or k in props]
    unsure_needed = [k for k in unsure if k in must]
    if found:
        verdict = "bad"
    elif disagree or unsure_needed or ch:
        verdict = "unsure"
    else:
        verdict = "good"
    cm = {k: v for k, v in counts.items() if v is not None}
    note = ("model check (16 views, " + ("2 passes" if len(results) > 1 else "1 pass") + f"): {verdict}"
            + (f"; counts {', '.join(f'{k} {v}' for k, v in cm.items() if v or k in exp)}" if cm else "")
            + ("; problems: " + "; ".join(f"{p['what']} (see {', '.join(v for v in p['views'] if v) or 'the views'})"
                                          for p in found) if found else "")
            + (f"; views disagree about: {', '.join(disagree)}" if disagree else "")
            + (f"; couldn't see: {', '.join(unsure_needed)}" if unsure_needed else "")
            + ("; different from the drawing: " + "; ".join(f"{c['what']} ({c['view']})" if c['view'] else c['what']
                                                             for c in ch.values()) if ch else "")
            + ("; also mentioned: " + "; ".join(f"{w} ({v})" if v else w for w, v in seen_text[:3]) if seen_text else "")
            + (f"; {dropped_holes} hole report(s) left out: the model is closed" if dropped_holes else ""))
    warning = None
    if verdict == "bad":
        warning = ("the model check found: " + "; ".join(p["what"] + (f" (see {', '.join(v for v in p['views'] if v)})"
                                                                         if any(p["views"]) else "") for p in found)
                   + ". Look at the review views before using it")
    elif verdict == "unsure":
        warning = ("the model check is unsure (" + ", ".join(disagree + unsure_needed
                                                             + [f"{k} may differ from the drawing" for k in ch])
                   + "): look at the review views before using it")
    return {"verdict": verdict, "counts_model": cm, "counts_drawing": dcounts, "expected": exp, "problems": found,
            "note": note, "warning": warning}
