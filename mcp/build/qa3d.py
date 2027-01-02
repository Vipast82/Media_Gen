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

The strict review (audit of 27 builds, 2026-12-07, finding B9: "good" was wrong 11 times out of 13):
  * a part doubled on opposite flanks: every single item (each item the drawing has once, the tail, a single horn)
    gets one question that shows the LEFT and the RIGHT view together ("one on each side? how many in total?"), and
    a part's count is the total for the whole model: the both-sides answer where there is one, never less than what a
    group of views counted (before, a radio on each flank was "1" in the left views, "1" in the right views -> 1);
  * the vision model's own remarks count: a defect word in a free-text answer (doubled, two, second, extra, fused,
    floating, detached, ghost, split, merged, missing, chrome, metallic, mirror...) makes the verdict "unsure" at
    least, "bad" when both passes of votes=2 say it, and every finding is returned as a structured defect
    (area, what, views) for the retry score;
  * eyes: the head is cut out of the front, front-left, front-right, left and right renders (and of the drawing) and
    shown enlarged with yes/no questions (how many eyes, same size and height, an extra eye-like mark, chrome,
    pupils as drawn, blurry); an extra or missing eye is "bad", any other "no" is "unsure";
  * invented decoration and ghost copies: one question per side view and the back view, beside the drawing of
    that side;
  * the drawings are shown one view per image at up to 1024 px (the framed views) where they can be found; the
    384 px-per-view strip is cut into its views, and used whole only as the last fallback;
  * every answer of the vision model is kept in the result ("raw").
It never changes the model: it returns a verdict and notes for the job."""
from __future__ import annotations

import base64
import io
import logging
import math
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
NUM = {"no": 0, "zero": 0, "none": 0, "a": 1, "an": 1, "one": 1, "single": 1, "two": 2, "both": 2, "pair of": 2,
       "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8}
_NOUN = {"tail": "tails", "tails": "tails", "horn": "horns", "horns": "horns", "wing": "wings", "wings": "wings",
         "head": "heads", "heads": "heads", "leg": "legs", "legs": "legs", "ear": "ears", "ears": "ears",
         "arm": "arms", "arms": "arms", "face": "faces", "faces": "faces", "eye": "eyes", "eyes": "eyes"}
_NUMW = r"no|zero|none|an?|one|single|two|both|three|four|five|six|seven|eight|\d+"
# words that end a count's reach: "an upright eagle on two legs" is not one leg (audit B9: the article reached over
# "on two" to "legs"), "a fox with four legs" is not one leg either
_STOP = (_NUMW + r"|on|in|at|with|and|or|plus|of|from|to|by|that|which|who|has|have|having|is|are|was|its|his|her|"
         r"their|the|for|under|over|behind|beside|above|below|between|without|but|not|holds?|holding|wears?|wearing|"
         r"carries|carrying|stands?|standing|sits?|sitting|pairs?")
_PART_NOUN = r"tails?|horns?|wings?|heads?|legs?|ears?|arms?|faces?|eyes?"
_COUNT_RX = re.compile(rf"(?i)\b(?:(?:(?P<pairs>{_NUMW})\s+)?(?P<pair>pairs?)\s+of|(?P<n>{_NUMW}))\s+"
                       rf"(?:(?!(?:{_STOP})\b)[a-z][a-z-]*\s+){{0,4}}?(?P<noun>{_PART_NOUN})\b")
_LEGGED_RX = re.compile(r"(?i)\b(one|single|two|three|four|five|six|seven|eight|\d+)[- ]"
                        r"(legged|headed|tailed|horned|winged|eared|armed|eyed|faced)\b")
_LEGGED = {"legged": "legs", "headed": "heads", "tailed": "tails", "horned": "horns", "winged": "wings",
           "eared": "ears", "armed": "arms", "eyed": "eyes", "faced": "faces"}
_LESS_RX = re.compile(r"(?i)\b(tail|wing|horn|ear|leg|arm)less\b")
_EYE_SKIP_RX = re.compile(r"(?i)^\s*(patch|closed|shut|covered|hidden|contact|level|height|socket)")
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


def _word_n(w: str) -> Optional[int]:
    w = (w or "").lower()
    return int(w) if w.isdigit() else NUM.get(w)


def expected_from_description(description: Optional[str]) -> dict:
    """{"tails": 1, "horns": 2, ..., "held_props": [...]} from what a description states ("one ringed tail", "two
    cream horns", "no wings", "a pair of wings", "an upright eagle on two legs", "holds brown candy sack"). Parts
    it doesn't mention are left out (unknown)."""
    out: dict = {}
    text = description or ""
    for m in _COUNT_RX.finditer(text):
        noun = m.group("noun").lower()
        part = _NOUN[noun]
        if m.group("pair"):                       # "a pair of wings" 2, "two pairs of legs" 4
            pairs = _word_n(m.group("pairs")) if m.group("pairs") else 1
            n = None if pairs is None else 2 * pairs
        else:
            w = m.group("n").lower()
            n = _word_n(w)
            if w in ("a", "an", "one", "single") and noun.endswith("s"):
                continue                          # "an eagle wings spread": the article belongs to another word
        if n is None:
            continue
        before = text[:m.start()].rstrip().lower()
        if before.endswith("without"):
            n = 0                                 # "without a tail"
        if part == "eyes" and _EYE_SKIP_RX.match(text[m.end():]):
            continue                              # "one eye closed", "an eye patch" say nothing about the count
        if part in out and re.search(r"\b(plus|and)$", before):
            out[part] += n                        # "one horn plus a small horn", "two front legs and two hind legs"
            continue
        if part in out and out[part] != n:
            continue                              # "two arms ... two legs": keep the first value for a part
        out[part] = n
    for m in _LEGGED_RX.finditer(text):         # "a four-legged beast", "two-headed"
        n = _word_n(m.group(1))
        if n is not None:
            out.setdefault(_LEGGED[m.group(2).lower()], n)
    for m in _LESS_RX.finditer(text):           # "tailless"
        out.setdefault(_NOUN[m.group(1).lower()], 0)
    for m in _PLUS_RX.finditer(text):           # "one big horn plus small horn" is two horns
        part = _NOUN[m.group(1).lower()]
        if part in out:
            out[part] += 1
    if "eyes" not in out and re.search(r"(?i)\b(eye ?patch|cyclops)\b", text):
        out["eyes"] = 1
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
    """expected_parts as given (keys heads, tails, legs, horns, wings, ears, eyes, held_props), filled in from the
    description for parts it doesn't give. expected_legs is legs that reach the ground."""
    exp = expected_from_description(description)
    given_items: dict = {}
    for k, v in (expected_parts or {}).items():
        k = {"tail": "tails", "horn": "horns", "wing": "wings", "head": "heads", "leg": "legs", "ear": "ears",
             "eye": "eyes", "arm": "arms", "face": "faces", "props": "held_props", "held": "held_props"}.get(k, k)
        if k in ("held_props", "worn"):
            given_items[k] = [str(x) for x in (v if isinstance(v, (list, tuple)) else [v]) if str(x).strip()]
        elif k in PARTS or k == "eyes":
            try:
                exp[k] = int(v)
            except (TypeError, ValueError):
                pass
    if given_items:                               # given held props replace the description's; worn ones add to them
        held = given_items.get("held_props", exp.get("held_props") or [])
        exp["held_props"] = list(dict.fromkeys(held + given_items.get("worn", [])))
    if expected_legs is not None:
        exp["legs"] = int(expected_legs)
    if expected_legs:                             # 5.75.0: not for 0, which is what an object has (see is_object)
        # a creature: one head and one face unless said otherwise (MG-15: a face at both ends), and on four legs no
        # paws held up besides them (MG-14: a second pair folded under the chest)
        exp.setdefault("heads", 1)
        exp.setdefault("faces", exp["heads"])
        if int(expected_legs) >= 4:
            exp.setdefault("arms", 0)
    return exp


def is_object(exp: dict, drawn: dict, built: list) -> bool:
    """5.75.0: nothing that lives: no legs asked for, and no head or face named, drawn or (when the drawing does not say) built.
    expected_legs=0 was read as a creature without legs, so 14 trees, signs, chests and lanterns were each reported to
    lack a head, a face and two eyes. A snake or a ghost has a head in its drawing and is still checked for one."""
    if exp.get("legs") != 0 or any(exp.get(k) for k in ("heads", "faces", "eyes")):
        return False
    said = [drawn.get(k) for k in ("heads", "faces") if drawn.get(k) is not None]
    return not any(said) if said else not any((c or {}).get(k) for c in built for k in ("heads", "faces"))


def _several(name: str) -> bool:
    """A name for more than one ("rocks", "gold coins"), which a drawing that gives no number leaves open."""
    last = name.strip().lower().split()[-1:] or [""]
    return last[0].endswith("s") and not last[0].endswith(("ss", "us", "is"))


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
COMPARE = (" The first image is the concept drawing{of}, for comparison only (don't count its parts). Under \"changed\" "
           "list each item or part that came out clearly different from the drawing: reduced to a plain block or box, "
           "missing a piece (a chair without its backrest, a harness or strap gone), a pattern lost (a check or stripes "
           "painted plain), a clearly wrong colour, or an item in the wrong place (a bell in the mouth instead of on the "
           "collar). Style differences and small details are not changes.")

ASK_DRAWING = ("{lead} of {what}: one character or object drawn from several sides (front, "
               "side, back). Count its parts ONCE (not once per drawing): {parts}{props}. Also list by name every item it "
               "wears, holds, carries or sits on (a hat, glasses, a scarf, a bag, a chair, a blanket, a bell), up to "
               "eight, with how many of each it has (a crossbow's two valve wheels: 2). Answer: {{\"counts\": {{{keys}}}, "
               "\"unsure\": [\"<part>\"], \"items\": {{\"<item>\": <how many>}}}}")

# --- the strict questions (audit B9). Each is one short question with a fixed JSON answer.
ASK_DOUBLED = ("Picture A shows the LEFT side of one 3D model, picture B its RIGHT side, picture C the same model "
               "from {third}. The concept drawing has exactly ONE {item}. How many do you see in A? How many in B? "
               "Is there one on each side of the model (two separate ones), or is it the same one seen from both "
               "sides? How many does the model have in total? Answer only with JSON: {{\"left\": 0, \"right\": 0, "
               "\"one_on_each_side\": \"yes\" | \"no\" | \"unsure\", \"total\": 0, \"note\": \"...\"}}")
ASK_DOUBLED_MANY = ("Picture A shows the LEFT side of one 3D model, picture B its RIGHT side, picture C the same model "
                    "from {third}. The concept drawing has exactly ONE of each of these: {items}. For each one: how "
                    "many do you see in A, how many in B, is there one on each side of the model (two separate ones), "
                    "and how many does the model have in total? Answer only with JSON: {{{keys}}}")
ASK_EYES = ("Picture 1 is the head in the concept drawing. The other pictures are close-ups of the head of ONE 3D "
            "model: {views}. Look only at the model's eyes. Give numbers for the first three and \"yes\", \"no\" or "
            "\"unsure\" for the rest. Answer only with JSON: {{"
            "\"eyes\": <how many eyes the model has, each counted once>, "
            "\"left_side\": <eyes or eye-like marks in the left-side picture>, "
            "\"right_side\": <the same in the right-side picture>, "
            "\"same_size\": <are the eyes the same size?>, \"same_height\": <are they at the same height?>, "
            "\"extra_eye\": <is there an extra eye, a second eye painted over or beside an eye, or an eye-like mark "
            "elsewhere on the head or body?>, "
            "\"chrome\": <does an eye look like chrome, metal or a mirror?>, "
            "\"pupils_match\": <are the pupils where the drawing has them?>, "
            "\"blurry\": <is an eye blurry, smeared or cut by a seam?>, "
            "\"where\": \"<picture and place of any problem>\"}}")
ASK_INVENTED = ("The first picture is the concept drawing{of}. The second picture is the 3D model seen from the "
                "{view}. On the model, is there any marking, logo, number, panel, or a painted copy of a prop or body "
                "part that the drawings do not show? Shading, facets and small colour differences don't count. "
                "Answer only with JSON: {{\"answer\": \"yes\" | \"no\" | \"unsure\", \"what\": \"...\", "
                "\"where\": \"...\"}}")

STRICT_CHECKS = ("doubled", "eyes", "invented", "parts", "fused", "straight", "tail", "confirm")
DOUBLED_CALLS = 3                # one question per single item; beyond this many the rest share the last question
INVENTED_VIEWS = ("left", "right", "back")
EYE_VIEWS = ("front", "front-left", "front-right", "left", "right")
EYE_CROP_PX = 768                # a head crop is a quarter of a tile's area or less, shown at the size of a tile
REF_PX = 1024


def _open(src):
    from PIL import Image
    if isinstance(src, Image.Image):
        return src.convert("RGB")
    return Image.open(src).convert("RGB")


def _img(path, max_side: int = 768) -> dict:
    """A picture for the vision model: a path or a PIL image, at most max_side px on its longer side."""
    im = _open(path).copy()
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


def _yn(v) -> Optional[str]:
    if isinstance(v, bool):
        return "yes" if v else "no"
    s = str(v or "").strip().lower()
    if s in ("yes", "y", "true", "1"):
        return "yes"
    if s in ("no", "n", "false", "0"):
        return "no"
    return "unsure" if s.startswith("unsure") or s in ("?", "maybe", "unclear") else None


class _Recorder:
    """The vision model with every question and answer kept (the audit asked for the raw answers in the job)."""

    def __init__(self, llm: Callable):
        self.llm = llm
        self.raw: list = []
        self.tag: dict = {}

    def mark(self, q: str, about: Optional[str] = None, views: Optional[list] = None) -> "_Recorder":
        self.tag = {"q": q, "about": about, "views": list(views or [])}
        return self

    def __call__(self, system, content, max_tokens=600, temperature=0.0):
        entry = dict(self.tag or {"q": "?", "about": None, "views": []})
        texts = [c.get("text") for c in content if isinstance(c, dict) and c.get("type") == "text"] \
            if isinstance(content, list) else [str(content)]
        entry["ask"] = (texts[-1] if texts else "")[:2400]
        entry["images"] = sum(1 for c in content if isinstance(c, dict) and c.get("type") == "image_url") \
            if isinstance(content, list) else 0
        try:
            ans = self.llm(system, content, max_tokens, temperature)
        except Exception as exc:  # noqa: BLE001
            entry.update(answer=None, error=str(exc)[:200])
            self.raw.append(entry)
            raise
        entry["answer"] = ans if isinstance(ans, (dict, list, str, int, float, bool, type(None))) else str(ans)[:2000]
        self.raw.append(entry)
        return ans


# ------------------------------------------------------------------ the drawings as reference, one view per image

def _square_ok(p: Path, least: int = 512) -> bool:
    try:
        from PIL import Image
        with Image.open(p) as im:
            w, h = im.size
        return abs(w - h) <= 2 and w >= least
    except Exception:  # noqa: BLE001
        return False


def _beside_strip(strip: Path, n: int) -> dict:
    """The framed 1024 px views a strip was made of, when they still lie beside it (sheetviews writes
    <stem>_<view>.png and the strip as <stem>_views.png or <stem>_front_flat_views.png). Used only when exactly as
    many are found as the strip has views: a view the build dropped is still on disk."""
    name = strip.name
    stem = None
    for tail in ("_front_flat_views.png", "_flat_views.png", "_views.png"):
        if name.endswith(tail):
            stem = name[:-len(tail)]
            break
    if not stem:
        return {}
    found = {}
    for v in ("front", "left", "back", "right"):
        p = strip.with_name(f"{stem}_{v}.png")
        if p.is_file() and _square_ok(p):
            found[v] = p
    return found if len(found) == n and n else {}


def reference_views(drawing=None, drawings: Optional[dict] = None) -> dict:
    """The concept drawings as {"views": {name: PIL image}, "kind", "whole"}: the framed views given (drawings =
    {"front": path, "left" | "right" | "side": path, "back": path}, 1024 px each), else those found beside the
    strip, else the strip cut into its square views (384 px each: front, side, back by position), else the one
    picture as it is. kind: "framed", "framed (found beside the strip)", "strip cut into views", "one picture",
    None. whole: the strip or picture itself, for the last fallback."""
    out: dict = {"views": {}, "kind": None, "whole": None}
    given = {}
    for k, p in (drawings or {}).items():
        try:
            if p and Path(p).is_file():
                given[str(k).lower()] = Path(p)
        except (TypeError, OSError):
            pass
    try:
        whole = Path(drawing) if drawing and Path(drawing).is_file() else None
    except (TypeError, OSError):
        whole = None
    out["whole"] = whole
    try:
        if given:
            out["views"] = {k: _open(p) for k, p in given.items()}
            out["kind"] = "framed"
            return out
        if whole is None:
            return out
        im = _open(whole)
        w, h = im.size
        n = round(w / h) if h and w >= h else 0
        if n >= 2 and abs(w - n * h) <= 2 and n <= 4:
            beside = _beside_strip(whole, n)
            if beside:
                out["views"] = {k: _open(p) for k, p in beside.items()}
                out["kind"] = "framed (found beside the strip)"
                return out
            names = {2: ("front", "side"), 3: ("front", "side", "back"), 4: ("front", "left", "back", "right")}[n]
            out["views"] = {nm: im.crop((i * h, 0, (i + 1) * h, h)) for i, nm in enumerate(names)}
            out["kind"] = "strip cut into views"
            return out
        out["views"] = {"front": im}
        out["kind"] = "one picture"
    except Exception as exc:  # noqa: BLE001
        log.info("model check: the drawings could not be read (%s)", exc)
    return out


def _ref_view(ref: dict, want: str):
    """(label, image) of the drawing that shows the model's `want` side (front, left, right, back), or None. The
    other side's drawing is shown mirrored; a strip's "side" is shown as it is (its facing isn't known here)."""
    from PIL import ImageOps
    vs = ref.get("views") or {}
    if want in vs:
        return f"{want} view", vs[want]
    if want in ("left", "right"):
        other = "right" if want == "left" else "left"
        if other in vs:
            return "side view, mirrored", ImageOps.mirror(vs[other])
        if "side" in vs:
            return "side view", vs["side"]
    return None


def _ref_for_group(ref: dict, views: list):
    """The one drawing to show beside a group of views: the view most of them look from."""
    score = {"front": 0, "left": 0, "right": 0, "back": 0}
    for v in views:
        if v in ("front", "front-left", "front-right"):
            score["front"] += 1
        elif v.startswith("back"):
            score["back"] += 1
        elif "left" in v:
            score["left"] += 1
        elif "right" in v:
            score["right"] += 1
        else:
            score["left"] += 0.5
    for want in sorted(score, key=lambda k: -score[k]):
        got = _ref_view(ref, want)
        if got:
            return got
    return None


# ------------------------------------------------------------------ where the head is, and the close-ups of it

_AZ = {"front": 0.0, "front-left": 45.0, "left": 90.0, "right": 270.0, "front-right": 315.0}
_AN = 384                      # silhouettes are analysed at this size


def _mask(im):
    """The silhouette of a render or a framed drawing: what differs from the border's colour."""
    import numpy as np
    small = _open(im).resize((_AN, _AN))
    a = np.asarray(small).astype(np.int16)
    edge = np.concatenate([a[:3].reshape(-1, 3), a[-3:].reshape(-1, 3), a[:, :3].reshape(-1, 3), a[:, -3:].reshape(-1, 3)])
    bg = np.median(edge, axis=0)
    return np.abs(a - bg).sum(2) > 28


def _bbox(m):
    import numpy as np
    cols, rows = np.nonzero(m.sum(0) > 1)[0], np.nonzero(m.sum(1) > 1)[0]
    if len(cols) < 4 or len(rows) < 4:
        return None
    return int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1


def _head_in_side(m) -> Optional[dict]:
    """The head in a side silhouette whose head end is at the picture's left: the part that reaches furthest
    forward in the upper part of the body (a snout, a beak, a horn; the feet and a low-held item are left out by
    looking only at the upper 65 % of a long body, the upper 38 % of an upright one). Sizes in analysis pixels."""
    import numpy as np
    bb = _bbox(m)
    if bb is None:
        return None
    x0, y0, x1, y1 = bb
    L, H = x1 - x0, y1 - y0
    a = L / max(1, H)
    band = 0.65 if a >= 1.2 else 0.38 if a <= 0.8 else 0.38 + (a - 0.8) / 0.4 * 0.27
    sub = m[y0:y0 + max(4, int(band * H))]
    cols = np.nonzero(sub.sum(0) > 1)[0]
    if not len(cols):
        return None
    xf = int(cols.min())
    # the rows a little below that band count for where the head's middle is (a rabbit's tall ears make its
    # body look upright, and its face then lies under the band)
    front = m[y0:y0 + max(4, int(min(band + 0.1, 0.75) * H)), xf:xf + max(4, int(0.2 * H))]
    per_row = front.sum(1).astype(float)
    rows = np.nonzero(per_row > 0)[0]
    if not len(rows):
        return None
    th = int(rows.max()) + 1 - int(rows.min())
    cen = y0 + float((per_row * np.arange(len(per_row))).sum() / max(1.0, per_row.sum()))
    sn = min(max(1.6 * th, 0.42 * H), 0.75 * H) / H            # the head's size as a share of the body's height
    s = min(max(sn * H, _AN / 3.2), _AN / 2.0)       # shown 2 to 3.2 times enlarged
    cx = xf + 0.42 * s
    return {"cx": cx, "cy": cen + 0.02 * s, "s": s, "yn": (cen - y0) / H, "sn": sn,
            "d": ((x0 + x1) / 2 - cx) / H, "bbox": bb}


def _inside(cx: float, cy: float, s: float, bb: tuple) -> tuple:
    x0, y0, x1, y1 = bb
    cx = min(max(cx, x0 - 0.06 * s + s / 2), x1 + 0.06 * s - s / 2) if x1 - x0 > s else (x0 + x1) / 2
    cy = min(max(cy, y0 - 0.06 * s + s / 2), y1 + 0.06 * s - s / 2) if y1 - y0 > s else (y0 + y1) / 2
    return cx, cy, s


def head_boxes(images: dict) -> dict:
    """{view: (cx, cy, side)} as shares of the picture (0-1) for the head in front, front-left, front-right, left
    and right pictures of one model, each framed tight on it, plus "how". The head is found in the side
    silhouettes (it is not always at the top centre: a rhino's or a tortoise's is low and in front); its height and
    how far forward of the middle it sits are carried over to the front and three-quarter views (the views are
    level, so heights agree; across, the head moves by sin(turn) x that distance). Without a side view the head is
    taken at the top centre of the front view (right for an upright character only)."""
    import numpy as np
    masks = {}
    for v, im in images.items():
        if v in _AZ:
            try:
                masks[v] = _mask(im)
            except Exception as exc:  # noqa: BLE001
                log.info("head crop: %s unread (%s)", v, exc)
    out: dict = {}
    sides = []
    if "left" in masks:
        h = _head_in_side(masks["left"])
        if h:
            out["left"] = _inside(h["cx"], h["cy"], h["s"], h["bbox"])
            sides.append(h)
    if "right" in masks:
        h = _head_in_side(masks["right"][:, ::-1])
        if h:
            x0, y0, x1, y1 = h["bbox"]
            out["right"] = _inside(_AN - h["cx"], h["cy"], h["s"], (_AN - x1, y0, _AN - x0, y1))
            sides.append(h)
    side = None
    if sides:
        side = {k: sum(h[k] for h in sides) / len(sides) for k in ("yn", "sn", "d")}
    for v in ("front", "front-left", "front-right"):
        if v not in masks:
            continue
        bb = _bbox(masks[v])
        if bb is None:
            continue
        x0, y0, x1, y1 = bb
        hv = y1 - y0
        if side is None:                           # no side view: the top centre
            s = min(max(0.5 * hv, _AN / 2.2), _AN / 2.0)
            cy = y0 + 0.27 * hv
        else:                                      # the near head looks larger from the front than from the side
            s = side["sn"] * hv * (1.3 if v == "front" else 1.15)
            s = min(max(s, _AN / (2.2 if v == "front" else 2.6)), _AN / 2.0)
            cy = y0 + side["yn"] * hv
        if v == "front" or side is None:
            band = masks[v][int(max(0, cy - s / 2)):int(cy + s / 2)]
            xs = np.nonzero(band)[1]
            cx = float(np.median(xs)) if len(xs) else (x0 + x1) / 2
        else:
            cx = (x0 + x1) / 2 - math.sin(math.radians(_AZ[v])) * side["d"] * hv
        out[v] = _inside(cx, cy, s, bb)
    res = {v: (cx / _AN, cy / _AN, s / _AN) for v, (cx, cy, s) in out.items()}
    res["how"] = ("from the side silhouette" if side is not None else "top centre of the front view (no side view)") \
        if out else None
    if side is not None:
        res["_side"] = side
    return res


def _cut(im, box: tuple, px: int = EYE_CROP_PX):
    from PIL import Image
    im = _open(im)
    w, h = im.size
    cx, cy, s = box[0] * w, box[1] * h, box[2] * min(w, h)
    s = min(s, w, h)
    left, top = min(max(0.0, cx - s / 2), w - s), min(max(0.0, cy - s / 2), h - s)
    return im.crop((int(left), int(top), int(left + s), int(top + s))).resize((px, px), Image.LANCZOS)


def head_crops(tiles: list, ref: Optional[dict] = None, save_dir=None, px: int = EYE_CROP_PX) -> dict:
    """The close-ups for the eye check. tiles: [(view, png)] of the review renders. -> {"crops": {view: image},
    "boxes": {view: (cx, cy, side) shares}, "drawing": image or None, "drawing_how": text, "how": text, "zoom":
    {view: times}, "files": {name: path} when save_dir is given}. The drawing's head comes from its own side view
    when the framed left or right drawing is there, else from where the model's head sits in its front view."""
    by = {v: p for v, p in tiles}
    images = {}
    for v in EYE_VIEWS:
        if v in by:
            try:
                images[v] = _open(by[v])
            except Exception as exc:  # noqa: BLE001
                log.info("head crop: %s unread (%s)", v, exc)
    boxes = head_boxes(images) if images else {}
    how = boxes.pop("how", None)
    boxes.pop("_side", None)
    crops = {v: _cut(images[v], boxes[v], px) for v in EYE_VIEWS if v in boxes and v in images}
    out = {"crops": crops, "boxes": {v: tuple(round(x, 4) for x in boxes[v]) for v in crops}, "how": how,
           "zoom": {v: round(1.0 / boxes[v][2], 2) for v in crops}, "drawing": None, "drawing_how": None, "files": {}}
    vs = (ref or {}).get("views") or {}
    if "front" in vs:
        try:
            dv = {"front": vs["front"]}
            if "left" in vs:
                dv["left"] = vs["left"]
            elif "right" in vs:
                dv["right"] = vs["right"]
            db = head_boxes(dv) if len(dv) > 1 else {}
            if "front" in db and db.get("how") == "from the side silhouette":
                out["drawing"], out["drawing_how"] = _cut(vs["front"], db["front"], px), "from the drawing's own side view"
            elif "front" in boxes:
                mb, dbb = _bbox(_mask(images["front"])), _bbox(_mask(vs["front"]))
                if mb and dbb:                     # the same place in the drawing's outline as in the model's
                    cx, cy, s = (x * _AN for x in boxes["front"])
                    fx, fy = (cx - mb[0]) / (mb[2] - mb[0]), (cy - mb[1]) / (mb[3] - mb[1])
                    fs = s / (mb[3] - mb[1])
                    ds = min(max(fs * (dbb[3] - dbb[1]), _AN / 8), _AN / 1.5)
                    box = ((dbb[0] + fx * (dbb[2] - dbb[0])) / _AN, (dbb[1] + fy * (dbb[3] - dbb[1])) / _AN, ds / _AN)
                    out["drawing"], out["drawing_how"] = _cut(vs["front"], box, px), \
                        "the place of the model's head, carried over to the front drawing"
        except Exception as exc:  # noqa: BLE001
            log.info("head crop: the drawing's head was not cut out (%s)", exc)
    if save_dir is not None:
        d = Path(save_dir)
        d.mkdir(parents=True, exist_ok=True)
        for v, im in crops.items():
            p = d / f"head_{v}.png"
            im.save(p)
            out["files"][v] = str(p)
        if out["drawing"] is not None:
            p = d / "head_drawing.png"
            out["drawing"].save(p)
            out["files"]["drawing"] = str(p)
    return out


# ------------------------------------------------------------------ the questions

def ask_group(llm: Callable, tiles: list, what: str, props: list, drawing=None,
              drawing_label: Optional[str] = None) -> Optional[dict]:
    """One request: up to 4 (view, path) tiles, after the concept drawing when given (MG-16: the drawing beside the
    views, to say what came out different; a path or an image, one view at up to 1024 px where the framed views
    are known). -> {"counts", "seen_in", "unsure", "problems", "changed", "views"}."""
    views = [v for v, _ in tiles]
    parts, pr = _parts_text(props)
    content: list = []
    if drawing is not None:
        content.append({"type": "text", "text": "Concept drawing (for comparison)"
                        + (f", {drawing_label}:" if drawing_label else ":")})
        content.append(_img(drawing, REF_PX if drawing_label else 768))
    for v, p in tiles:
        content.append({"type": "text", "text": f"View: {v}"})
        content.append(_img(Path(p)))
    compare = COMPARE.format(of=f" ({drawing_label})" if drawing_label else "") if drawing is not None else ""
    content.append({"type": "text", "text": ASK_MODEL.format(what=what, views=", ".join(views), parts=parts, props=pr,
                                                             keys=_keys(props), compare=compare)})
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


def ask_drawing(llm: Callable, drawing, what: str, props: list) -> Optional[dict]:
    """The drawing's own counts and item list. drawing: the strip or picture (a path), or the reference of
    reference_views(): then each view is its own image at up to 1024 px."""
    parts, pr = _parts_text(props)
    content: list = []
    vs = drawing.get("views") if isinstance(drawing, dict) else None
    if vs and (drawing.get("kind") or "").startswith(("framed", "strip cut")):
        for name in ("front", "left", "side", "right", "back"):
            if name in vs:
                content.append({"type": "text", "text": f"Concept drawing, {name} view:"})
                content.append(_img(vs[name], REF_PX))
        lead = "The images are the concept drawings"
    else:
        whole = (drawing.get("whole") or next(iter(vs.values()), None)) if isinstance(drawing, dict) else drawing
        if whole is None:
            return None
        content.append(_img(whole, 1280))
        lead = "The image is the concept drawing"
    content.append({"type": "text", "text": ASK_DRAWING.format(lead=lead, what=what, parts=parts, props=pr,
                                                               keys=_keys(props))})
    try:
        data = llm(SYSTEM, content, 600, 0.0)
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


_HEAD_ITEM_RX = re.compile(r"(?i)\b(monocle|goggles|sunglasses|glasses|spectacles|hat|fedora|cap|helmet|crown|mask|"
                           r"visor|headband|earmuffs?|bow ?tie|necktie|scarf|bandana|collar|medal|badge|whistle|"
                           r"horn|beak|nose)\b")


def _third_view(item: str, by: dict) -> Optional[str]:
    """The picture that shows both sides at once, beside the left and right views: from behind for a tail, from
    the front for what sits on the head or neck, from above for the rest."""
    if re.search(r"(?i)\btail", item):
        order = ("back", "top", "front")
    elif _HEAD_ITEM_RX.search(item):
        order = ("front", "top", "back")
    else:
        order = ("top", "back", "front")
    return next((v for v in order if v in by), None)


_THIRD_WORDS = {"top": "above", "back": "behind", "front": "the front"}


def _doubled_reading(d: dict, want: int = 1) -> dict:
    """What a both-sides answer says: doubled True (one on each side, or more in total than drawn), False, or None
    when it contradicts itself or can't say. total: the count for the whole model, None when unknown."""
    left, right, total = _num(d.get("left")), _num(d.get("right")), _num(d.get("total"))
    each = _yn(d.get("one_on_each_side"))
    seen_both = bool(left) and bool(right)
    if each == "yes":
        doubled = True if seen_both or (total or 0) > want else None
    elif (total is not None and total > want) or (left or 0) > want or (right or 0) > want:
        doubled = True
    elif each == "no":
        doubled = False
    elif seen_both and total is None:
        doubled = None                             # one in each picture and no word on whether it is the same one
    elif each == "unsure":
        doubled = None
    elif total is not None or left is not None or right is not None:
        doubled = False
    else:
        doubled = None
    if doubled:
        whole = max(total or 0, (left or 0) + (right or 0) if each == "yes" else max(left or 0, right or 0), want + 1)
    elif doubled is False:
        whole = total if total is not None else max(left or 0, right or 0)
    else:
        whole = None
    return {"left": left, "right": right, "one_on_each_side": each, "total": total, "doubled": doubled,
            "whole": whole, "note": str(d.get("note") or "")[:160]}


def ask_doubled(llm: Callable, tiles: list, items: list) -> dict:
    """The both-sides question (audit B9): the left and the right view together, and a view that shows both sides
    at once. One item: one short question. Several: the same question with one answer per item (used only for the
    items beyond DOUBLED_CALLS). -> {item: {left, right, one_on_each_side, total, doubled, whole, note, views}};
    an item is left out when there was no answer for it."""
    by = dict(tiles)
    if "left" not in by or "right" not in by or not items:
        return {}
    third = _third_view(items[0], by)
    views = ["left", "right"] + ([third] if third else [])
    content: list = [{"type": "text", "text": "Picture A, the model's LEFT side:"}, _img(Path(by["left"])),
                     {"type": "text", "text": "Picture B, the model's RIGHT side:"}, _img(Path(by["right"]))]
    if third:
        content += [{"type": "text", "text": f"Picture C, from {_THIRD_WORDS[third]}:"}, _img(Path(by[third]))]
    where = _THIRD_WORDS.get(third or "", "another side")
    if len(items) == 1:
        text = ASK_DOUBLED.format(item=items[0], third=where)
    else:
        keys = ", ".join(f"\"{it}\": {{\"left\": 0, \"right\": 0, \"one_on_each_side\": \"yes\" | \"no\" | "
                         f"\"unsure\", \"total\": 0}}" for it in items)
        text = ASK_DOUBLED_MANY.format(items=", ".join(items), third=where, keys=keys)
    if not third:
        text = text.replace(f", picture C the same model from {where}", "")
    content.append({"type": "text", "text": text})
    try:
        data = llm(SYSTEM, content, 200 + 80 * len(items), 0.0)
    except Exception as exc:  # noqa: BLE001
        log.info("both-sides question: no answer for %s (%s)", items, exc)
        return {}
    if not isinstance(data, dict):
        return {}
    out = {}
    if len(items) == 1:
        out[items[0]] = dict(_doubled_reading(data), views=views)
    else:
        low = {str(k).strip().lower(): v for k, v in data.items()}
        for it in items:
            d = low.get(it.lower())
            if isinstance(d, dict):
                out[it] = dict(_doubled_reading(d), views=views)
    return out


# 5.66.1: a part the caller expects gets a question of its own, in the views that show it best. In groups of four views
# the check counted a tail on two raccoons that have none (a cape, a gold stub) and two horns on a bison with three
PART_VIEWS = {"tails": ("back", "left", "right", "bottom"), "horns": ("top", "front", "left", "right"),
              "ears": ("back", "back-left", "top", "front"), "wings": ("front", "back", "top")}
PART_NOTES = {"tails": "A tail grows out of the lower back or the rump. A cape, a belt end, a strap, a small stub of trim, a "
                       "spur on a heel and a tuft of fur elsewhere are NOT tails.",
              "horns": "Count every horn, also one on top of the head, behind an ear or on the back. Tusks and ears are not "
                       "horns.", "ears": "Count every ear-shaped part, also a smaller pair behind or inside the big ears: two big ears with two "
                      "more behind them are 4.", "wings": "Count folded wings too, each once."}
ITEM_VIEWS = ("front", "back", "top", "left")
ASK_PART = ("The pictures show ONE 3D model, {what}, from these sides: {views}. Look only for its {part}. {note} How many "
            "{part} does the whole model have? Count each one once, even when several pictures show it. Say what you see "
            "there, not what the description promises; 0 when you find none. Answer only with JSON: {{\"n\": <number>, "
            "\"view\": \"<view that shows it best>\", \"where\": \"...\"}}")


def ask_part(llm: Callable, tiles: list, what: str, part: str, order: Optional[tuple] = None) -> Optional[dict]:
    """How many of one part the whole model has. -> {"n": number or None (could not be found), "view", "where"}; None
    without an answer."""
    by = dict(tiles)
    views = [v for v in (order or PART_VIEWS.get(part) or ITEM_VIEWS) if v in by]
    if not views:
        return None
    content: list = []
    for v in views:
        content += [{"type": "text", "text": f"View: {v}"}, _img(Path(by[v]))]
    content.append({"type": "text", "text": ASK_PART.format(what=what, views=", ".join(views), part=part,
                                                            note=PART_NOTES.get(part, ""))})
    try:
        data = llm(SYSTEM, content, 200, 0.0)
    except Exception as exc:  # noqa: BLE001
        log.info("part question: no answer for %s (%s)", part, exc)
        return None
    if not isinstance(data, dict) or "n" not in data:
        return None
    return {"n": _num(data.get("n")), "view": str(data.get("view") or views[0])[:30],
            "where": str(data.get("where") or "")[:120]}


# 5.66.2: BS-BARONESS's rolling pin was two pins grown together along their length: one from each side, so every count said 1
FUSED_VIEWS = ("right", "left", "front", "top")
ASK_FUSED = ("The pictures show ONE 3D model, {what}, from these sides: {views}. Look only at its {item}. It should be ONE clean "
             "{item}. Does it look in any picture like two of them grown together: two bodies side by side, a deep groove down "
             "its whole length, a doubled outline or doubled handles? A groove or a pair of parts that a normal {item} has does "
             "not count. Answer only with JSON: {{\"answer\": \"yes\" | \"no\" | \"unsure\", \"view\": \"<view>\", \"where\": "
             "\"...\"}}")
# 5.66.2: BS-BISONCHIEF and EL-RHINO passed every count with the head turned to one side
STRAIGHT_VIEWS = ("top", "front")
ASK_STRAIGHT = ("The pictures show ONE 3D model of a four-legged animal, {what}, from these sides: {views}. A game model must "
                "look straight ahead. From above: does the head point straight on along the line of the back, or is it turned "
                "to one side? From the front: does the face look straight at you, with as much of the left half as of the "
                "right? Answer only with JSON: {{\"answer\": \"straight\" | \"turned\" | \"unsure\", \"where\": \"...\"}}")
# 5.67.1: BS-MATRIARCH's small round white tail came out as an orange paddle as wide as her hips; the count said one tail,
# and she passed. Its outline from the side fits the drawing's, so it takes a look at the shape
TAIL_VIEWS = ("back", "left", "right")
ASK_TAIL = ("The pictures show ONE 3D model of a four-legged animal from these sides: {views}. Its tail should be {tail}. Look "
            "only at what grows out of the rump. Is the tail like that, or is it plainly another shape, size or colour: long, "
            "flat like a paddle, as wide as the hips? Answer only with JSON: {{\"answer\": \"right\" | \"wrong\" | "
            "\"unsure\", \"where\": \"<what the tail looks like>\"}}")
# 5.66.2: all ten test models of 5.66.1 were "unsure", also the four that were right: one remark from one question was
# enough ("the arms are larger", of a mole without arms). Each remark is asked about once more, on its own
CONFIRM_MAX = 6
ASK_CONFIRM = ("{lead}the 3D model made from it, seen from the {view}. Somebody checking the model wrote: \"{text}\". Look for "
               "yourself. Answer \"fault\" only when it is true AND a player would notice it as wrong on a stylised, "
               "low-polygon game character: a part missing, doubled, broken, out of place or plainly the wrong shape or "
               "colour. Answer \"minor\" when it is true but small, or only simpler than the drawing, and \"wrong\" when the "
               "pictures do not show it. Answer only with JSON: {{\"answer\": \"fault\" | \"minor\" | \"wrong\"}}")


def _ask_views(llm: Callable, tiles: list, order: tuple, ask: str, **words) -> Optional[dict]:
    by = dict(tiles)
    views = [v for v in order if v in by]
    if not views:
        return None
    content: list = []
    for v in views:
        content += [{"type": "text", "text": f"View: {v}"}, _img(Path(by[v]))]
    content.append({"type": "text", "text": ask.format(views=", ".join(views), **words)})
    try:
        data = llm(SYSTEM, content, 200, 0.0)
    except Exception as exc:  # noqa: BLE001
        log.info("model check: no answer (%s)", exc)
        return None
    if not isinstance(data, dict) or not data.get("answer"):
        return None
    return {"answer": str(data["answer"]).strip().lower(), "view": str(data.get("view") or views[0])[:30],
            "where": str(data.get("where") or "")[:120]}


def ask_confirm(llm: Callable, tile, view: str, text: str, ref_image=None) -> Optional[str]:
    """"fault", "minor" or "wrong" for one remark, or None without an answer."""
    content = [_img(ref_image, REF_PX)] if ref_image is not None else []
    lead = "The first picture is the concept drawing. The second picture is " if content else "A model was made from a concept drawing. The picture is "
    content += [_img(Path(tile)), {"type": "text", "text": ASK_CONFIRM.format(lead=lead, view=view, text=text)}]
    try:
        data = llm(SYSTEM, content, 100, 0.0)
    except Exception as exc:  # noqa: BLE001
        log.info("model check: a remark was not confirmed (%s)", exc)
        return None
    a = str((data or {}).get("answer") or "").strip().lower() if isinstance(data, dict) else ""
    return a if a in ("fault", "minor", "wrong") else None


def paws_as_legs(counts: dict, exp: dict) -> dict:
    """On four legs or more without arms, limbs a group of views called arms are front legs, as long as legs and arms
    together are no more than the legs expected (EN-MOLE: "2 legs, 2 arms" failed a correct mole). More than that is
    still a second pair of paws held up under the body."""
    legs, arms, want = counts.get("legs"), counts.get("arms"), exp.get("legs")
    if (want or 0) >= 4 and exp.get("arms") == 0 and arms and (legs or 0) + arms <= want:
        return dict(counts, legs=(legs or 0) + arms, arms=0)
    return counts


_EYE_KEYS = ("same_size", "same_height", "extra_eye", "chrome", "pupils_match", "blurry")
_EYE_BAD_ANSWER = {"same_size": "no", "same_height": "no", "extra_eye": "yes", "chrome": "yes", "pupils_match": "no",
                   "blurry": "yes"}
_EYE_WORDS = {"same_size": "the eyes are not the same size", "same_height": "the eyes are not at the same height",
              "extra_eye": "an extra eye or eye-like mark", "chrome": "an eye looks like chrome or a mirror",
              "pupils_match": "the pupils are not where the drawing has them", "blurry": "an eye is blurry or smeared"}


def ask_eyes(llm: Callable, crops: dict, drawing_crop=None, want: int = 2) -> Optional[dict]:
    """The eye check on the head close-ups (head_crops). -> {"answers": {...}, "count", "want", "missing", "extra",
    "issues": [text], "unsure": [key], "verdict": good | unsure | bad, "where"}; None without an answer."""
    views = [v for v in EYE_VIEWS if v in crops]
    if not views:
        return None
    content: list = []
    n = 1
    if drawing_crop is not None:
        content += [{"type": "text", "text": "Picture 1, the head in the concept drawing:"}, _img(drawing_crop, EYE_CROP_PX)]
    names = []
    for v in views:
        n += 1
        label = {"left": "left side", "right": "right side"}.get(v, v)
        names.append(f"picture {n} from the {label}")
        content += [{"type": "text", "text": f"Picture {n}, the model's head from the {label}:"},
                    _img(crops[v], EYE_CROP_PX)]
    text = ASK_EYES.format(views=", ".join(names))
    if drawing_crop is None:
        text = text.replace("Picture 1 is the head in the concept drawing. The other pictures are",
                            "The pictures are (there is no drawing: answer pupils_match \"unsure\")")
    content.append({"type": "text", "text": text})
    try:
        data = llm(SYSTEM, content, 300, 0.0)
    except Exception as exc:  # noqa: BLE001
        log.info("eye question: no answer (%s)", exc)
        return None
    if not isinstance(data, dict):
        return None
    ans = {k: _yn(data.get(k)) for k in _EYE_KEYS}
    count, ls, rs = _num(data.get("eyes")), _num(data.get("left_side")), _num(data.get("right_side"))
    per_side = max(1, (want + 1) // 2)
    missing = count is not None and count < want
    extra = (count is not None and count > want) or ans["extra_eye"] == "yes" \
        or ("left" in crops and ls is not None and ls > per_side) \
        or ("right" in crops and rs is not None and rs > per_side)
    issues, unsure = [], []
    if missing:
        issues.append(f"{count} eye(s) where {want} are expected (an eye is missing)")
    if count is not None and count > want:
        issues.append(f"{count} eyes where {want} are expected (an extra eye)")
    for side, n_side in (("left", ls), ("right", rs)):
        if side in crops and n_side is not None and n_side > per_side:
            issues.append(f"{n_side} eyes or eye-like marks on the {side} side of the head")
    for k in _EYE_KEYS:
        if ans[k] == _EYE_BAD_ANSWER[k]:
            issues.append(_EYE_WORDS[k])
        elif ans[k] != ("no" if _EYE_BAD_ANSWER[k] == "yes" else "yes"):
            if not (k == "pupils_match" and drawing_crop is None):
                unsure.append(k)
    if count is None:
        unsure.append("eyes")
    verdict = "bad" if (missing or extra) else "unsure" if (issues or unsure) else "good"
    return {"answers": dict(ans, eyes=count, left_side=ls, right_side=rs), "count": count, "want": want,
            "missing": bool(missing), "extra": bool(extra), "issues": issues, "unsure": unsure, "verdict": verdict,
            "where": str(data.get("where") or "")[:160], "views": views}


def ask_invented(llm: Callable, view: str, tile, ref_image=None, ref_label: Optional[str] = None) -> Optional[dict]:
    """Invented decoration and ghost copies on one side: the drawing of that side, then the model's view. ->
    {"answer": yes | no | unsure | None, "what", "where", "view"}."""
    content: list = []
    if ref_image is not None:
        content += [{"type": "text", "text": "Concept drawing" + (f", {ref_label}:" if ref_label else ":")},
                    _img(ref_image, REF_PX)]
    content += [{"type": "text", "text": f"3D model, {view} view:"}, _img(Path(tile))]
    text = ASK_INVENTED.format(of=f" ({ref_label})" if ref_label else "", view=view)
    if ref_image is None:
        text = text.replace("The first picture is the concept drawing. The second picture is", "The picture is")
    content.append({"type": "text", "text": text})
    try:
        data = llm(SYSTEM, content, 200, 0.0)
    except Exception as exc:  # noqa: BLE001
        log.info("invented-decoration question: no answer for %s (%s)", view, exc)
        return None
    if not isinstance(data, dict):
        return None
    return {"answer": _yn(data.get("answer")), "what": str(data.get("what") or "")[:160],
            "where": str(data.get("where") or "")[:80], "view": view}


# ------------------------------------------------------------------ what the vision model writes in its own words

_DEFECT_KINDS = (
    ("extra", r"doubled?|doubling|duplicat\w*|twice|two|second|third|extra|additional"),
    ("fused", r"fused|merged|merging"),
    ("floating", r"floating|detached"),
    ("ghost", r"ghost\w*"),
    ("split", r"split\w*|forked"),
    ("missing", r"missing"),
    ("chrome", r"chrome|metallic|mirror(?:-?like|ed)?"),
    ("surface", r"shards?|crumpled"),
)
_DEFECT_RX = re.compile(r"(?i)\b(" + "|".join(rx for _k, rx in _DEFECT_KINDS) + r")\b")
_NEG_RX = re.compile(r"(?i)\b(no|not|none|nothing|without|never|neither|nor|isn't|aren't|doesn't|don't|cannot|can't)\b")
_ORDINAL_SKIP_RX = re.compile(r"(?i)^\s*(picture|view|image|photo|pass|drawing|one\b|look)")
_PAIR_WORDS_RX = re.compile(r"(?i)^\s*(?:[a-z-]+\s+){0,2}?(ears?|wings?|legs?|arms?|eyes?|horns?|tusks?|hands?|feet|"
                            r"foot|paws?|sides?|halves|lenses|nostrils?|cheeks?|brows?|straps?|views?|pictures?)\b")
# items whose one name means a pair or a set: two straps of "suspenders" are one item, not a doubled one (5.45.3 test:
# the old miner NPC was flagged for "2 suspenders where the expected has 1")
PAIRED_ITEM_RX = re.compile(r"(?i)\b(suspenders?|braces|glasses|goggles|sunglasses|spectacles|boots?|shoes|sandals|"
                            r"gloves?|mittens?|gauntlets?|earrings?|socks|bracers|shin ?guards?|greaves|pauldrons?|"
                            r"shoulder ?pads?|epaulettes?|pigtails|braids|antlers|horns|headphones|earmuffs|skis|"
                            r"crutches|pom-?poms)\b")


def _paired_item(name: str) -> bool:
    return bool(PAIRED_ITEM_RX.search(name or ""))


_PAINT_RX = re.compile(r"(?i)\b(paint\w*|texture\w*|colou?r\w*|ghost\w*|chrome|metallic|mirror\w*|smear\w*|blurr?y|"
                       r"logo|number|marking|pattern|printed|decal)\b")
_AREAS = (
    ("eyes", r"eyes?|pupils?|iris|eyeballs?|eyelids?"),
    ("tail", r"tails?"),
    ("wings", r"wings?|feathers?|membranes?"),
    ("props", None),
    ("limbs", r"legs?|arms?|paws?|feet|foot|hoof|hooves|claws?|hands?|limbs?|stubs?|toes?"),
    ("head", r"heads?|ears?|horns?|antlers?|crest|tusks?"),
    ("face", r"faces?|nose|mouth|snout|beak|teeth|whiskers?|muzzle"),
    ("texture", r"paint\w*|texture\w*|colou?r\w*|logo|number|panel|marking|pattern|chrome|metallic|mirror\w*|ghost\w*|"
                r"smear\w*|blurr?y"),
    ("surface", r"shards?|crumpled|slivers?|holes?|surface|lump|ragged"),
)
_PART_AREA = {"heads": "head", "faces": "face", "tails": "tail", "legs": "limbs", "stubs": "limbs", "arms": "limbs",
              "horns": "head", "wings": "wings", "ears": "head", "eyes": "eyes"}


def area_of(text: str, props: Optional[list] = None) -> str:
    """The review guide's area for a remark: eyes, face, head, body, limbs, tail, wings, props, surface, texture."""
    t = (text or "").lower()
    for area, rx in _AREAS:
        if area == "props":
            words = [w[-1] for w in (re.findall(r"[a-z]{3,}", p.lower()) for p in (props or [])) if w]
            if any(re.search(rf"\b{re.escape(w)}", t) for w in words) or _WORN_RX.search(t) \
                    or re.search(r"\b(prop|item|strap|harness|handle|buckle|briefcase|pouch)\b", t):
                return "props"
        elif re.search(rf"\b(?:{rx})\b", t):
            return area
    return "body"


def defect_words(text: str, exp: Optional[dict] = None) -> list:
    """The defect words a remark really uses: [(kind, word)]. Left out: a word after "no", "not", "without" in the
    same clause ("no extra parts", "nothing is missing"); "two" before a part that comes in pairs or is expected
    that often ("two ears"); "second picture"."""
    out = []
    t = text or ""
    for m in _DEFECT_RX.finditer(t):
        w = m.group(1).lower()
        clause = re.split(r"[,;:.!?()]", t[:m.start()])[-1]
        if _NEG_RX.search(" ".join(clause.split()[-5:])):
            continue
        after = t[m.end():]
        if w in ("two", "second", "third"):
            if _ORDINAL_SKIP_RX.match(after):
                continue
            pm = _PAIR_WORDS_RX.match(after)
            if w == "two" and pm:
                part = _NOUN.get(pm.group(1).lower())
                known = (exp or {}).get(part) if part else None
                if known is None or known >= 2:
                    continue
        if w.startswith("mirror") and re.match(r"\s*(image|pose)", after):
            continue
        kind = next(k for k, rx in _DEFECT_KINDS if re.fullmatch(rx, w, re.I))
        out.append((kind, w))
    return out


def text_defects(remarks: list, exp: Optional[dict] = None, props: Optional[list] = None) -> list:
    """Structured defects from free-text remarks. remarks: [(text, [views], source)]. -> [{area, what, views, kind,
    paint, words, source}], one per remark that uses a defect word."""
    out, seen = [], set()
    for text, views, source in remarks:
        text = str(text or "").strip()
        hits = defect_words(text, exp)
        if not hits:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append({"area": area_of(text, props), "what": text[:200], "views": [v for v in (views or []) if v],
                    "kind": hits[0][0], "paint": bool(_PAINT_RX.search(text)),
                    "words": sorted({w for _k, w in hits}), "source": source})
    return out


def _combine(groups: list, keys: list, sides: Optional[dict] = None) -> tuple:
    """Per part, the count for the whole model. A group of four views can only say what its views show, so a part
    that sits once on each flank is "1" for the left views and "1" for the right views: where the both-sides
    question (ask_doubled: the left and right view together) answered for a part, its total for the whole model is
    used, and never less than what a group counted while sure of it. Parts without a both-sides answer (legs, ears,
    wings: seen whole from either side) take the highest count a group is sure of. Disagreement = two sure groups
    giving different non-zero counts. -> (counts, views, disagree, unsure)."""
    counts, views, disagree, unsure = {}, {}, [], []
    for k in keys:
        sure = [(g["counts"].get(k), g) for g in groups if g and k not in g["unsure"] and g["counts"].get(k) is not None]
        side = (sides or {}).get(k) or {}
        whole = side.get("whole") or None        # "none seen from the sides" decides nothing: it may sit in front
        if not sure and whole is None:
            unsure.append(k)
            continue
        best, g = max(sure, key=lambda t: t[0]) if sure else (None, None)
        if whole is not None and (best is None or whole > best):
            counts[k] = whole
            views[k] = "left + right"
        else:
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


def _empty(exp: dict, note: str, raw: list, ref_kind=None) -> dict:
    return {"verdict": None, "counts_model": {}, "counts_drawing": {}, "expected": exp, "problems": [],
            "note": note, "warning": None, "defects": [], "eyes": {"asked": False, "verdict": None},
            "doubled": {"found": None, "parts": [], "unsure": [], "asked": [], "answers": {}},
            "invented": {"found": None, "views": {}, "what": []}, "raw": raw, "calls": len(raw),
            "reference": ref_kind}


THIN_FRAC = 0.35                 # a view whose outline is under this share of the widest view's is "thin"
THIN_SAYS_RX = re.compile(r"(?i)\b(missing|absent|gone|lost|not visible|can'?t see|cannot see|hidden|differ\w*|"
                          r"different|shape|thinner|narrower|flat\w*|shorter|smaller|incomplete|cut off)\b")
_VIEW_DIRS = {"front": (0, 85), "front-left": (45, 85), "left": (90, 85), "back-left": (135, 85), "back": (180, 85),
              "back-right": (225, 85), "right": (270, 85), "front-right": (315, 85), "low-front-left": (45, 112),
              "low-front-right": (315, 112), "low-back-left": (135, 112), "low-back-right": (225, 112),
              "top": (0, 0.5), "bottom": (0, 179.5), "ground-left": (90, 90), "ground-right": (270, 90)}


def thin_views(glb, names: list, frac: float = THIN_FRAC) -> set:
    """The review views (mesh_tools.REVIEW_VIEWS names) in which the model shows a thin outline: the model's box
    (glTF, Y up) projected along each view direction, under `frac` of the largest. Empty when unread."""
    import math
    try:
        import trimesh
        b = trimesh.load(str(glb), force="scene").bounds
        ex, ey, ez = (float(b[1][i] - b[0][i]) for i in range(3))
    except Exception:  # noqa: BLE001
        return set()
    if min(ex, ey, ez) <= 0 and max(ex, ey, ez) <= 0:
        return set()
    area = {}
    for n in names:
        if n not in _VIEW_DIRS:
            continue
        az, pol = (math.radians(x) for x in _VIEW_DIRS[n])
        dx, dy, dz = math.sin(pol) * math.sin(az), math.cos(pol), math.sin(pol) * math.cos(az)
        area[n] = ey * ez * abs(dx) + ex * ez * abs(dy) + ex * ey * abs(dz)
    top = max(area.values(), default=0)
    return {n for n, a in area.items() if top > 0 and a < frac * top}


def review(tiles: list, drawing: Optional[Path], *, expected_parts: Optional[dict] = None,
           description: Optional[str] = None, expected_legs: Optional[int] = None, other_ground_contacts: int = 0,
           votes: int = 1, glb=None, open_edges: Optional[Callable] = None, llm: Optional[Callable] = None,
           group_size: int = 4, drawings: Optional[dict] = None, checks: tuple = STRICT_CHECKS,
           crops_dir=None) -> dict:
    """The check. tiles: [(view name, png)] from mesh_tools.review_renders. drawing: the strip of the views used
    (or one picture); drawings: the framed views themselves, {"front": path, "left" | "right": path, "back": path}
    (1024 px each), shown one per image in place of the strip. checks: which of the strict questions to ask
    ("doubled", "eyes", "invented"). crops_dir: where to save the head close-ups of the eye check.
    Returns {verdict: good|unsure|bad|None, counts_model, counts_drawing, expected, problems: [{part, what, views}],
    note, warning} as before, and
      defects: [{area, what, views, kind, paint, severity: critical|major, source}] - everything found, for a score;
      doubled: {found: True|False|None, parts: [...], unsure: [...], asked: [...], answers: {item: {...}}};
      eyes: {asked, verdict, count, want, missing, extra, issues, unsure, answers, where, crops: {view: path}};
      invented: {found: True|False|None, views: {view: {answer, what, where}}, what: [...]};
      raw: every question asked and the vision model's answer; calls: how many; reference: how the drawings were shown.
    verdict None when the vision model gave no answer at all."""
    if llm is None:
        import producer as _producer
        llm = _producer._llm_json
    rec = _Recorder(llm)
    exp = parse_expected(expected_parts, description, expected_legs)
    props = list(exp.get("held_props") or [])
    what = (description or "").strip()[:200] or "a character or object"
    ref = reference_views(drawing, drawings)
    have_drawing = bool(ref["views"]) or ref["whole"] is not None
    per_view = (ref["kind"] or "").startswith(("framed", "strip cut"))
    dr = ask_drawing(rec.mark("drawing", views=list(ref["views"])), ref, what, props) if have_drawing else None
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
    tiles = list(tiles)
    by = dict(tiles)

    def group_ref(g):
        if not have_drawing:
            return None, None
        if per_view:
            got = _ref_for_group(ref, [v for v, _ in g])
            if got:
                return got[1], got[0]
        return (ref["whole"] if ref["whole"] is not None else next(iter(ref["views"].values()))), None

    passes = []
    for grouping in _groupings(tiles, group_size, 2 if votes >= 2 else 1):
        groups = []
        for g in grouping:
            dimg, dlabel = group_ref(g)
            groups.append(ask_group(rec.mark("group", views=[v for v, _ in g]), g, what, props, dimg, dlabel))
        groups = [dict(g, counts=paws_as_legs(g["counts"], exp)) for g in groups if g]
        if groups:
            passes.append(groups)
    if not passes:
        return _empty(exp, "the model check got no answer from the vision model", rec.raw, ref["kind"])
    dcounts = {k: v for k, v in ((dr or {}).get("counts") or {}).items() if k not in (dr or {}).get("unsure", [])}
    thing = is_object(exp, dcounts, [g["counts"] for gs in passes for g in gs])
    if thing:
        # words that name a part of a body mean something else here: a sign's arm, a tree's crown
        own = parse_expected(expected_parts)
        for k in [k for k in exp if k in PARTS and k not in own and (k == "legs" or not dcounts.get(k))]:
            exp.pop(k)
        mine = own.get("held_props") or []
        props = [x for x in props if x in mine or x in item_n or dcounts.get(x)]
        exp.pop("held_props", None)
        if mine:
            exp["held_props"] = mine
        keys = list(PARTS) + props
    elif expected_legs == 0:
        exp.setdefault("heads", 1)
        exp.setdefault("faces", exp["heads"])

    # --- a part doubled on opposite sides (audit B9): one question per single item, left and right view together
    def single(part):
        return exp.get(part) == 1 if part in exp else dcounts.get(part) == 1
    singles = [("tails", "tail")] if single("tails") else []
    singles += [(p, p) for p in props if item_n.get(p, 1) == 1 and not (thing and _several(p))]
    if single("horns"):
        singles.append(("horns", "horn"))
    sides: dict = {}                               # part key -> the both-sides reading
    asked_doubled: list = []
    if "doubled" in checks and singles and "left" in by and "right" in by:
        alone = singles if len(singles) <= DOUBLED_CALLS else singles[:DOUBLED_CALLS - 1]
        rest = singles[len(alone):]
        for key, word in alone:
            got = ask_doubled(rec.mark("doubled", about=word, views=["left", "right"]), tiles, [word])
            asked_doubled.append(word)
            if word in got:
                sides[key] = got[word]
        if rest:
            words = [w for _k, w in rest]
            got = ask_doubled(rec.mark("doubled", about=", ".join(words), views=["left", "right"]), tiles, words)
            asked_doubled += words
            for key, word in rest:
                if word in got:
                    sides[key] = got[word]
    unanswered_doubled = [w for k, w in singles if "doubled" in checks and w in asked_doubled and k not in sides]

    # 5.66.1: each part asked for, on its own; its answer replaces the groups' count
    asked_items = [str(x).lower() for k in ("held_props", "held", "props", "worn")
                   for x in (lambda v: v if isinstance(v, (list, tuple)) else [v] if v else [])((expected_parts or {}).get(k))]

    def asked_for(k) -> bool:
        """Did the caller ask for this item? Without expected_parts every item counts, as before."""
        return not expected_parts or any(k.lower() in a or a in k.lower() for a in asked_items)
    direct: dict = {}
    if "parts" in checks:
        for k in PART_VIEWS:
            # ears are asked for whenever the drawing has a pair (5.66.2: nobody lists them, and the Matriarch had four)
            if (exp.get(k) is not None and (exp[k] or any(g["counts"].get(k) for g in passes[0]))) or (
                    k == "ears" and k not in exp and dcounts.get(k) == 2):
                got = ask_part(rec.mark("part", about=k), tiles, what, k)
                if got:
                    direct[k] = got
        for k in props:                          # an item seen from both flanks is not two items (Capo's one sack)
            if asked_for(k) and (sides.get(k) or {}).get("doubled") and not _paired_item(k):
                got = ask_part(rec.mark("part", about=k), tiles, what, k)
                if got and got["n"] == 1:
                    sides[k] = dict(sides[k], doubled=False, whole=1)
                    direct[k] = got

    # 5.66.2: faults no count can show. Worth a look, not a rebuild from the same drawings
    looks: list = []
    if "fused" in checks:
        for k in [k for k in props if item_n.get(k, 1) == 1 and not _WORN_RX.search(k) and not _paired_item(k)
                  and any(k.lower() in h.lower() or h.lower() in k.lower() for h in exp.get("held_props") or [])][:2]:
            got = _ask_views(rec.mark("fused", about=k), tiles, FUSED_VIEWS, ASK_FUSED, what=what, item=k)
            if got and got["answer"] == "yes":
                looks.append({"part": k, "what": f"the {k} looks like two grown together"
                              + (f" ({got['where']})" if got["where"] else ""), "views": [got["view"]]})
    if "straight" in checks and (exp.get("legs") or 0) >= 4:
        got = _ask_views(rec.mark("straight"), tiles, STRAIGHT_VIEWS, ASK_STRAIGHT, what=what)
        if got and got["answer"] == "turned":
            looks.append({"part": "heads", "what": "the head is turned to one side"
                          + (f" ({got['where']})" if got["where"] else ""), "views": ["top"]})
    if "tail" in checks and (exp.get("legs") or 0) >= 4:
        import parts3d
        short = parts3d.short_tail(description)
        got = _ask_views(rec.mark("tail"), tiles, TAIL_VIEWS, ASK_TAIL, tail=short) if short else None
        if got and got["answer"] == "wrong":
            looks.append({"part": "tails", "what": f"the tail is not {short} as described"
                          + (f" ({got['where']})" if got["where"] else ""), "views": ["back"]})

    def problems_of(groups):
        counts, views, disagree, unsure = _combine(groups, keys, sides)
        found, soft = [], []
        for k, d in direct.items():
            if d["n"] is not None and d["n"] == counts.get(k) and k in disagree and k in PARTS:
                disagree.remove(k)               # two sure groups differed; the part's own question settles it
            counts[k], views[k] = d["n"] or 0, d["view"]
            unsure = [u for u in unsure if u != k]
        for k in keys:
            if k not in counts:
                continue
            m = counts[k]
            want = exp.get(k) if k in PARTS else (item_n.get(k, 1) if k in props else None)
            ref_n, src = (want, "expected") if want is not None else (dcounts.get(k), "drawing")
            if k == "stubs" and m:
                found.append({"part": k, "what": f"{m} leg(s) stop in mid-air", "views": [views.get(k, "")]})
            elif ref_n is not None and k != "stubs" and m != ref_n and not (
                    k in props and _paired_item(k) and ref_n == 1 and m == 2):
                if src == "drawing" and ref_n == 0 and k not in ("heads", "faces"):
                    continue        # "0 ears / tails in the drawing" is mostly a stylised or hidden part (batch 1
                    #                 re-check: the owl's ear tufts, the bat's tail were called extra)
                if (k in props or k == "ears") and 0 < m < ref_n:
                    continue        # fewer items seen than drawn: views hide them (the goose's second shoulder
                    #                 pad); missing (0) or extra items still count
                if thing and m > ref_n and ((k in props and (ref_n > 1 or _several(k))) or k == "legs"):
                    continue        # 5.75.0: "12 gold coins where the expected has 11", "10 rocks where it has 1": one
                    #                 drawing hides those at the back
                both = (sides.get(k) or {}).get("doubled") and views.get(k) == "left + right"
                why = (" (one on each side: the left and the right view each show one)" if both else
                       " (a head or face at both ends?)" if k in ("heads", "faces") and m > ref_n else
                       " (an extra pair of limbs held up under the body?)" if k == "arms" and m > ref_n else "")
                if k in direct and not m:
                    why = " (it is missing, or cannot be found from any side)"
                # an item nobody asked for by name is worth a look, not a fail or a second build (BS-BARONESS was built
                # twice over hair curlers, BS-CAPO over smoke bombs)
                (soft if (k in props and not asked_for(k)) or (k == "ears" and src == "drawing") else found).append(
                    {"part": k, "what": f"{m} {k} where the {src} has {ref_n}{why}",
                     "views": ["left", "right"] if both else [views.get(k, "")]})
        return counts, found, disagree, unsure, groups, soft

    results = [problems_of(g) for g in passes]
    second = None
    if exp.get("faces") == 1 or exp.get("heads") == 1:
        second = ask_second_face(rec.mark("second_face", views=["front", "back"]), tiles, what)
    counts, found, disagree, unsure, groups, soft = results[0]
    soft = soft + looks
    if len(results) > 1:                           # votes: a problem counts only when both passes see it
        other = {(p["part"], p["what"]) for p in results[1][1]}
        confirmed = [p for p in found if (p["part"], p["what"]) in other]
        shaky = [p for p in found if (p["part"], p["what"]) not in other]
        disagree = sorted(set(disagree) | set(results[1][2]) | {p["part"] for p in shaky})
        found = confirmed
        for p in found:
            v2 = next((q["views"] for q in results[1][1] if (q["part"], q["what"]) == (p["part"], p["what"])), [])
            p["views"] = sorted({v for v in p["views"] + v2 if v})
    # a both-sides answer that says "doubled" stands by itself (it is one direct question, not a group's count)
    for key, word in singles:
        s = sides.get(key) or {}
        if _paired_item(word) or _paired_item(key):
            continue                               # a pair by name: one on each side is how it should look
        if key in props and not asked_for(key):
            continue
        if s.get("doubled") and not any(p["part"] == key for p in found):
            found.append({"part": key, "what": f"{s.get('whole') or 2} {key} where the drawing has 1 (one on each "
                          "side: the left and the right view each show one)", "views": ["left", "right"]})
            disagree = [d for d in disagree if d != key]
    doubled_parts = [w for k, w in singles if (sides.get(k) or {}).get("doubled") and not _paired_item(w)]
    doubled_unsure = [w for k, w in singles if k in sides and sides[k].get("doubled") is None] + unanswered_doubled

    # free-text defects: what the vision model writes in its own words. A remark with a defect word (doubled, two,
    # second, extra, fused, floating, detached, ghost, split, merged, missing, chrome, metallic, mirror) makes the
    # verdict "unsure" at least; with votes, one that both passes make about the same area is a problem ("bad")
    hole_closed = False
    if (open_edges is not None) and glb is not None and any(
            HOLE_RX.search(p["what"]) for gs in passes for g in gs for p in g["problems"]):
        try:
            oe = open_edges(glb)
        except Exception:  # noqa: BLE001
            oe = None
        hole_closed = oe is not None and oe < OPEN_EDGE_HOLE

    def remarks_of(gs):
        out = []
        for g in gs:
            for p in g["problems"]:
                if not (hole_closed and HOLE_RX.search(p["what"])):
                    out.append((p["what"], [p["view"]], "remark"))
            for c in g.get("changed") or []:
                out.append(((f"{c['item']}: " if c["item"] else "") + c["what"], [c["view"]], "changed"))
        return out

    all_text = list(dict.fromkeys((p["what"], p["view"]) for g in groups for p in g["problems"]))
    seen_text = [t for t in all_text if not (hole_closed and HOLE_RX.search(t[0]))]
    dropped_holes = len(all_text) - len(seen_text)
    said = text_defects(remarks_of(groups), exp, props)
    if len(passes) > 1:
        said2 = text_defects(remarks_of(passes[1]), exp, props)
        both_say = {(d["area"], d["kind"]) for d in said2}
        for d in said:
            d["confirmed"] = (d["area"], d["kind"]) in both_say
        have = {(d["area"], d["kind"]) for d in said}
        said += [dict(d, confirmed=False) for d in said2 if (d["area"], d["kind"]) not in have]
        for d in said:
            if d["confirmed"]:
                found.append({"part": d["area"], "what": d["what"] + " (said in both passes)", "views": d["views"]})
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
                if exp.get("arms") == 0 and it in ("arm", "arms"):
                    continue                     # an animal's front legs (EN-MOLE's only remark)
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

    # --- eyes: the head enlarged, from five sides, beside the drawing's head
    known_face = [n for n in (exp.get("faces"), exp.get("heads"), dcounts.get("faces"), dcounts.get("heads"))
                  if n is not None]
    creature = not thing and (max(known_face) >= 1 if known_face else any(
        (exp.get(k) or dcounts.get(k) or 0) > 0 for k in ("legs", "tails", "ears", "wings", "horns", "eyes")))
    eyes: dict = {"asked": False, "verdict": None}
    if "eyes" in checks and creature:
        want_eyes = exp.get("eyes") if exp.get("eyes") is not None else 2
        try:
            hc = head_crops(tiles, ref, crops_dir)
        except Exception as exc:  # noqa: BLE001
            log.info("eye check: the head close-ups failed (%s)", exc)
            hc = {"crops": {}, "drawing": None, "how": None, "files": {}, "zoom": {}, "boxes": {}, "drawing_how": None}
        if hc["crops"] and want_eyes > 0:
            got = ask_eyes(rec.mark("eyes", views=list(hc["crops"])), hc["crops"], hc["drawing"], want_eyes)
            eyes = dict(got or {"verdict": None}, asked=True, crops=hc["files"], head_found=hc["how"],
                        zoom=hc["zoom"], boxes=hc["boxes"], drawing_head=hc["drawing_how"])
        else:
            eyes = {"asked": False, "verdict": None,
                    "why": "no eyes expected" if want_eyes <= 0 else "no front or side view to cut the head from"}
    eye_bad = eyes.get("verdict") == "bad"
    eye_unsure = eyes.get("asked") and eyes.get("verdict") in ("unsure", None)
    if eye_bad:
        bad_bits = [i for i in eyes["issues"] if "eye(s) where" in i or "eyes where" in i or "eye-like" in i]
        found.append({"part": "eyes", "what": "eyes: " + "; ".join(bad_bits or eyes["issues"])
                      + (f" ({eyes['where']})" if eyes.get("where") else ""), "views": list(eyes.get("views") or [])})

    # --- invented decoration, ghost copies: one question per side view and the back view
    inv_views: dict = {}
    if "invented" in checks:
        for v in INVENTED_VIEWS:
            if v not in by:
                continue
            got_ref = _ref_view(ref, v) if per_view else None
            if got_ref is None and ref["whole"] is not None:
                got_ref = (None, ref["whole"])
            r_label, r_img = got_ref if got_ref else (None, None)
            inv_views[v] = ask_invented(rec.mark("invented", about=v, views=[v]), v, by[v], r_img, r_label) \
                or {"answer": None, "what": "", "where": "", "view": v}
    inv_yes = [v for v, a in inv_views.items() if a["answer"] == "yes"]
    inv_open = [v for v, a in inv_views.items() if a["answer"] in ("unsure", None)]
    invented = {"found": True if inv_yes else (None if inv_open else False) if inv_views else None,
                "views": inv_views,
                "what": [f"{a['what'] or 'something the drawings do not show'}"
                         + (f" ({a['where']})" if a["where"] else "") + f" [{v}]" for v, a in inv_views.items()
                         if a["answer"] == "yes"]}

    # more of the vision model's own words: the notes of the strict questions
    more = []
    for key, word in singles:
        s = sides.get(key) or {}
        if s.get("note"):
            more.append((f"{word}: {s['note']}", s.get("views") or ["left", "right"], "doubled"))
    if second and second.get("answer") != "no" and second.get("where"):
        more.append((second["where"], [second.get("view") or "back"], "second_face"))
    if eyes.get("where") and not eyes.get("issues"):      # with issues, "where" is already part of each of them
        more.append(("eyes: " + eyes["where"], list(eyes.get("views") or []), "eyes"))
    for d in text_defects(more, exp, props):
        if not any(d["what"].lower() == x["what"].lower() for x in said):
            said.append(dict(d, confirmed=False))

    # 5.45.8: "missing" / "different shape" remarks seen only from views where the model is thin (a wrench from
    # its edge, a sword end-on) say nothing: the part is foreshortened, not gone (5.45.4 run: wrench "jaw missing")
    thin = thin_views(glb, [n for n, _t in tiles]) if glb is not None else set()
    thin_dropped: list = []
    if thin:
        keep = []
        for d in said:
            vs = {v for v in (d.get("views") or []) if v}
            if not d.get("confirmed") and vs and vs <= thin and THIN_SAYS_RX.search(d["what"]):
                thin_dropped.append(d["what"])
            else:
                keep.append(d)
        said = keep
        for k in [k for k, c in ch.items() if c.get("view") in thin and THIN_SAYS_RX.search(c["what"])]:
            thin_dropped.append(f"{k}: {ch.pop(k)['what']}")

    # each remark once more, on its own: only what is seen again as a fault keeps the model from passing
    not_confirmed: list = []
    if "confirm" in checks and not found:
        left = CONFIRM_MAX

        def holds(text: str, view: str) -> bool:
            nonlocal left
            v = view if view in by else next((x for x in by if x in (view or "")), None)
            if v is None or left <= 0:
                return True                      # cannot be looked at again: it stands
            left -= 1
            got = _ref_for_group(ref, [v]) if per_view else None
            pic = got[1] if got else ref["whole"]
            if ask_confirm(rec.mark("confirm", about=text[:80], views=[v]), by[v], v, text, pic) in ("minor", "wrong"):
                not_confirmed.append(text)
                return False
            return True
        for k in list(ch):
            if not holds(f"{k}: {ch[k]['what']}", ch[k]["view"]):
                gone = ch.pop(k)["what"]
                said = [d for d in said if d.get("confirmed") or gone not in d["what"]]
        for d in [d for d in said if not d.get("confirmed")]:
            if d["source"] in ("remark", "changed") and not any(c["what"] in d["what"] for c in ch.values()) \
                    and not holds(d["what"], (d["views"] or [""])[0]):
                said.remove(d)
        for v in list(inv_yes):
            a = inv_views[v]
            if not holds("not in the drawing: " + (a["what"] or "something") + (f" ({a['where']})" if a["where"] else ""), v):
                inv_yes.remove(v)
                a["answer"] = "no"
        invented["found"] = True if inv_yes else (None if inv_open else False) if inv_views else None
        invented["what"] = [w for w in invented["what"] if any(w.endswith(f"[{v}]") for v in inv_yes)]

    must = [k for k in keys if k in exp or k in props]
    unsure_needed = [k for k in unsure if k in must]
    said_open = [d for d in said if not d.get("confirmed")]
    # a change already listed under "different from the drawing" is not repeated among the remarks
    said_note = [d for d in said_open if not (d["source"] == "changed" and any(c["what"] in d["what"] for c in ch.values()))]
    if found:
        verdict = "bad"
    elif (soft or any(k not in props or asked_for(k) for k in disagree) or unsure_needed or ch or said_open or doubled_unsure or eye_unsure or inv_yes or inv_open):
        verdict = "unsure"
    else:
        verdict = "good"

    # --- everything found, as structured defects (area, what, views) for the retry score
    defects: list = []
    for p in found:
        part = p["part"]
        area = _PART_AREA.get(part) or ("props" if part in props else part if part in
                                         {a for a, _r in _AREAS} | {"body"} else area_of(p["what"], props))
        defects.append({"area": area, "what": p["what"], "views": [v for v in p["views"] if v],
                        "kind": "extra" if (sides.get(part) or {}).get("doubled") else "count",
                        "paint": area == "eyes", "severity": "critical",
                        "source": "doubled" if (sides.get(part) or {}).get("doubled") else
                                  "eyes" if part == "eyes" else "counts"})
    if eyes.get("asked"):
        for i in eyes.get("issues") or []:
            if not (eye_bad and any(i in d["what"] for d in defects)):
                defects.append({"area": "eyes", "what": i + (f" ({eyes['where']})" if eyes.get("where") else ""),
                                "views": list(eyes.get("views") or []), "kind": "eyes", "paint": True,
                                "severity": "major", "source": "eyes"})
    for v in inv_yes:
        a = inv_views[v]
        defects.append({"area": "texture", "what": (a["what"] or "something the drawings do not show")
                        + (f" ({a['where']})" if a["where"] else ""), "views": [v], "kind": "invented",
                        "paint": True, "severity": "major", "source": "invented"})
    for d in said:
        if not any(d["what"] in x["what"] for x in defects):
            defects.append({"area": d["area"], "what": d["what"], "views": d["views"], "kind": d["kind"],
                            "paint": d["paint"], "severity": "critical" if d.get("confirmed") else "major",
                            "source": d["source"], "words": d["words"]})
    for x in looks:
        defects.append({"area": _PART_AREA.get(x["part"], "props"), "what": x["what"], "views": x["views"], "kind": "shape",
                        "paint": False, "severity": "major", "source": "looks"})
    for k, c in ch.items():
        if not any(c["what"] in x["what"] for x in defects):
            defects.append({"area": _PART_AREA.get(k) or area_of(f"{k} {c['what']}", props), "what": f"{k}: {c['what']}",
                            "views": [c["view"]] if c["view"] else [], "kind": "changed", "paint": bool(_PAINT_RX.search(c["what"])),
                            "severity": "major", "source": "changed"})

    doubled = {"found": True if doubled_parts else (None if doubled_unsure else False) if asked_doubled else None,
               "parts": doubled_parts, "unsure": doubled_unsure, "asked": asked_doubled,
               "answers": {w: sides[k] for k, w in singles if k in sides}}
    cm = {k: v for k, v in counts.items() if v is not None}
    n_calls = len(rec.raw)
    note = (f"model check ({len(tiles)} views, " + ("2 passes" if len(results) > 1 else "1 pass")
            + f", {n_calls} questions): {verdict}"
            + (f"; counts {', '.join(f'{k} {v}' for k, v in cm.items() if v or k in exp)}" if cm else "")
            + ("; problems: " + "; ".join(f"{p['what']} (see {', '.join(v for v in p['views'] if v) or 'the views'})"
                                          for p in found) if found else "")
            + ("; to look at: " + "; ".join(p["what"] for p in soft) if soft else "")
            + (f"; views disagree about: {', '.join(disagree)}" if disagree else "")
            + (f"; couldn't see: {', '.join(unsure_needed)}" if unsure_needed else "")
            + ("; different from the drawing: " + "; ".join(f"{c['what']} ({c['view']})" if c['view'] else c['what']
                                                             for c in ch.values()) if ch else "")
            + (f"; left and right compared for: {', '.join(asked_doubled)}"
               + (f" (can't tell whether doubled: {', '.join(doubled_unsure)})" if doubled_unsure else "")
               if asked_doubled else "")
            + ((f"; eyes ({eyes.get('count')} seen): " + ("; ".join(eyes.get("issues") or []) or "as drawn")
                + (f"; not answered: {', '.join(eyes['unsure'])}" if eyes.get("unsure") else ""))
               if eyes.get("asked") and eyes.get("verdict") else
               "; the eye question got no answer" if eyes.get("asked") else "")
            + ("; not in the drawings: " + "; ".join(invented["what"]) if inv_yes else "")
            + (f"; no clear answer about invented decoration from: {', '.join(inv_open)}" if inv_open else "")
            + ("; the vision model also says: " + "; ".join(
                f"{d['what']} ({', '.join(d['views'])})" if d["views"] else d["what"] for d in said_note[:4])
               if said_note else
               "; also mentioned: " + "; ".join(f"{w} ({v})" if v else w for w, v in seen_text[:3])
               if seen_text and not said else "")
            + (f"; {dropped_holes} hole report(s) left out: the model is closed" if dropped_holes else "")
            + (f"; left out (seen only from thin views {', '.join(sorted(thin))}): " + "; ".join(thin_dropped[:3])
               if thin_dropped else "")
            + ("; looked at again and too small or not there: " + "; ".join(not_confirmed) if not_confirmed else ""))
    warning = None
    if verdict == "bad":
        warning = ("the model check found: " + "; ".join(p["what"] + (f" (see {', '.join(v for v in p['views'] if v)})"
                                                                         if any(p["views"]) else "") for p in found)
                   + ". Look at the review views before using it")
    elif verdict == "unsure":
        why = ([p["what"] for p in soft] + disagree + unsure_needed + [f"{k} may differ from the drawing" for k in ch]
               + [f"{w} may be doubled" for w in doubled_unsure]
               + ([f"eyes: {'; '.join(eyes.get('issues') or []) or 'no clear answer'}"] if eye_unsure else [])
               + [f"not in the drawings: {x}" for x in invented["what"]]
               + ([f"no clear answer about invented decoration ({', '.join(inv_open)})"] if inv_open else [])
               + [f"the vision model says: {d['what']}" for d in said_note[:3]])
        warning = "the model check is unsure (" + ", ".join(why) + "): look at the review views before using it"
    return {"verdict": verdict, "counts_model": cm, "counts_drawing": dcounts, "expected": exp, "problems": found,
            "note": note, "warning": warning, "defects": defects, "eyes": eyes, "doubled": doubled,
            "invented": invented, "raw": rec.raw, "calls": n_calls, "reference": ref["kind"]}
