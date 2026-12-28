"""The parts route for characters (5.40.0): concept drawings -> clean 3D-ready pictures -> a clean body mesh plus each
rigid prop as its own mesh, attached at named points.

Why (the 2026-12-07/08 quality rounds, 40+ builds reviewed from 22 views each): nearly every remaining fault was a
prop or an accessory fused into one mesh with the body (doubled canteens and briefcases where the side drawing put
them on the other flank, Capo's sack fused with his tail, the Bear's lumpy glasses, ears growing out of a hat), or a
part the shape model guessed because the drawing it built from was not a clean modelling reference. PixelArtistry's
low-poly character pipeline, and every commercial pipeline, starts from ONE clean picture (full body, straight view,
neutral A-pose, empty hands, plain background, no props) and builds each prop separately (character ~12k triangles,
prop ~2k), attaching it afterwards. Tested on the GPU on 2026-12-09 with FLUX Klein edit (see the notes per prompt).

Steps (a LOCAL_RUNNER, children like mesh3d_fix; every child resumes after a restart):
  1. plan: which items come off the body (props, eyewear), where each attaches, what is underneath (vision model,
     falling back to the description's words);
  2. picture A: the sheet redrawn as one reference picture in the anchor view (front for upright bodies, the left
     side on all fours for four legs), items kept: it fixes where each prop sits on the body;
  3. picture B: the items removed from A (one edit, then one per leftover item, checked by the vision model);
  4. the other views of the clean body (front / left / back), drawn from B with the sheet as a reference;
  5. the body: generate_3d_model from the clean views (route "single": TRELLIS.2 anchor, paint, checks);
  6. each prop: its own picture (only that object, cut from picture A, else from the sheet), checked, then built as
     a small object (2000 triangles);
  7. eyewear: rebuilt on the body by glasses.py from picture A (or a front picture with the eyewear put back);
  8. assembly (attach.py): props placed at their attachment points, scaled from picture A, one GLB with the body and
     every prop as separate named meshes, plus parts.json for the rig.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Optional

log = logging.getLogger("media-mcp")
S = None                      # the server module, set by register()

PROP_FACES = 2000             # triangles per prop (PixelArtistry: 2k per prop, 12k per character)

SEED_STEP = 101

# ---------------------------------------------------------------- prompts (FLUX Klein edit; enhance off, 1:1, 1 MP)
# All tested on the GPU 2026-12-09 on the Bear, King, Capo, Weasel, Turtle, Hawk, Elephant, Vulture and Gecko sheets.
VIEW_TEXT = {
    "front": "seen straight from the front at eye level, standing upright in a relaxed A-pose: arms held down and out "
             "to the sides, clear of the body, hands open; feet apart, flat on the ground",
    "front_bird": "seen straight from the front at eye level, standing upright, both wings spread out to the sides, "
                  "clear of the body; feet apart, flat on the ground",
    # 5.66.0: wings="as_drawn"
    "front_bird_as_drawn": "seen straight from the front at eye level, standing upright, its wings held exactly as the "
                           "sheet's front view shows them (folded wings stay folded); feet apart, flat on the ground",
    # without "on all fours ... not standing upright" Klein drew the four-legged Bear standing upright
    "left4": "seen exactly from its left side, facing left, at eye level, standing ON ALL FOURS like a real {animal} "
             "walking: body horizontal, all four feet flat on the ground, four legs visible and apart, head level and "
             "facing left, not standing upright",
    "front4": "seen straight from the front at eye level, standing on all four legs, the front legs apart, head level "
              "and facing the viewer",
    "back": "seen straight from behind at eye level (we see its back and tail; its face is not visible), in the same "
            "pose",
    # 5.40.0's "back ... in the same pose" drew the four-legged Bear standing upright and waving
    "back4": "seen straight from behind at eye level, looking at its rump and tail (its body runs away from the "
             "viewer and its face is hidden behind it; not a side view), standing ON ALL FOURS like a real {animal}: "
             "body horizontal, all four feet flat on the ground, not standing upright",
    "left": "seen exactly from its left side, facing left, at eye level, in the same pose",
}
# 5.66.0: BS-WEDGIE's picture came out with sleeved arms and hands, EN-WOODPECKER's with arms and wings
NO_ARMS = " Its wings are its only upper limbs: no arms, no hands, no sleeves, no paws. "
WINGS_AND_ARMS = "; its arms are held down and out, in front of the wings"
# 5.66.0 (MG-16): "hands open" was asked of characters that hold something, and their props stayed behind in the air
# when the arms moved (the Baroness's rolling pin, Capo's sack). 5.66.1: every hand is named, because "each hand closed
# round what it holds" gave the Baroness a lump in each hand for her one rolling pin
IN_HAND = "its own {side} hand (on the {pic} of the picture) is closed round the {item}, which moves with the hand"
EMPTY_HAND = "its own {side} hand (on the {pic} of the picture) is empty and open"
# 5.66.1: a sheet that draws its character crouched or sitting (BS-MATRIARCH was asked to stand and walk)
POSED = {
    "left4": "seen exactly from its left side, facing left, at eye level, {pose} on all fours exactly as the character "
             "sheet shows it: body low, legs folded the way they are drawn, every foot on the ground, head facing "
             "left, not standing up",
    "front4": "seen straight from the front at eye level, {pose} on all fours exactly as the character sheet shows it, "
              "body low, head level and facing the viewer, not standing up",
    "back4": "seen straight from behind at eye level, looking at its rump and tail (its body runs away from the viewer "
             "and its face is hidden behind it; not a side view), {pose} on all fours like the {animal} in the first "
             "image, body low, not standing up",
    "front": "seen straight from the front at eye level, {pose} exactly as the character sheet shows it, not standing "
             "up: arms clear of the body, hands open",
}
_POSES = ((r"crouch(?:ed|ing|es)?", "crouched"), (r"squat(?:s|ting)?", "squatting"), (r"kneel(?:s|ing)?|knelt", "kneeling"),
          (r"seated|sitting|sits", "sitting"), (r"lying|lies|curled up", "lying down"))
# 5.66.2: BS-BISONCHIEF, EL-RHINO and BS-MATRIARCH were drawn with the head turned to the viewer in the side picture, and
# were built that way: a turned head, or (the rabbit) a second pair of ears where the front picture has none
PROFILE = (" The head is in strict profile too, in line with the body: the nose points exactly left, only one eye can be "
           "seen, and the far side of the face{far} hidden behind the near side. ")
# 5.66.3: naming what must go straightens it; "turn the head" alone left the far horn standing (tried on BS-BISONCHIEF)
STRAIGHTEN = ("Show the head of this {animal} in exact side profile, in line with the body, like the head on a coin: the nose "
              "points exactly left, and there is only {one} to be seen. Remove {gone}: the near side of the head hides {them}. "
              "Keep everything else exactly the same: the body, the legs, everything it wears or carries, the size, the camera "
              "angle, the colours, the lighting and the white background.")
# 5.66.3: "its whole tail can be seen" gave BS-MATRIARCH, a rabbit, a long pointed one
# 5.68.1: "on the rump" put it half on the near hip, and the model had a white ball on each hip
SHORT_TAIL = ("Remove the tail of this {animal} completely: its hip and thigh show plain fur. Draw one {tail} tail at the very back "
              "end of the body instead, behind the rump, standing out to the right against the white background, so that no part "
              "of it lies on the hip or the thigh. It has no other tail and no other patch like it. "
              "Keep everything else exactly the same: the body, the legs, everything it wears or carries, the size, the camera "
              "angle, the colours, the lighting and the white background.")
_TAIL_LOOK = ("small", "short", "tiny", "little", "stubby", "stub", "bobbed", "bob", "round", "fluffy", "puffy", "fuzzy",
              "cotton", "cottonball", "cotton-ball", "puffball", "white", "cream", "grey", "gray", "brown", "black", "tan",
              "pink", "orange", "red", "blue", "green", "yellow", "purple")
_TAIL_SHORT = {"small", "short", "tiny", "little", "stubby", "stub", "bobbed", "bob", "cotton", "cottonball", "cotton-ball",
               "puffball"}
# 5.66.2: EN-WOODPECKER's crest was drawn beside the hard hat in the front picture and built beside it
CENTRED = ("Its {what} grows on the middle line of the head: {seen} it is centred, with as much of it to the left as to the "
           "right. ")
# 5.66.3: "move it to the middle" drew a red mark on the forehead and left the crest where it was; taking it away and
# drawing it anew above the head puts it there (tried on EN-WOODPECKER's picture)
CENTRE_IT = ("Take away the {what} where it is now, so that nothing sticks out beside the head or its hat. Draw the same {what} "
             "straight above the middle of the head instead, rising from behind the top of the head or its hat: its tallest "
             "point is exactly in the middle, and its left half is a mirror image of its right half. Keep everything else "
             "exactly the same: the character, its face, its pose, its hat, the camera angle, the colours, the lighting and "
             "the white background.")
_CREST_RX = re.compile(r"\b(?:(red|orange|yellow|blue|green|purple|pink|white|black) )?(crest|mohawk|topknot|quiff|"
                       r"cockscomb)\b", re.I)
# 5.66.2: BS-BARONESS's rolling pin was beside her in the front picture and ahead of her chest in the side picture, and
# came out as two pins grown together
ARMS_LEVEL = "Its arms are held out to its sides, level with the body, not reaching forward. "
HELD_FROM_LEFT = {"right": "The {item} is in its right hand, on the far side: the body hides it, except for what is taller or "
                           "wider than the body. ",
                  "left": "The {item} is in its left hand, on the near side: it is seen across the middle of the body, not "
                          "ahead of it. "}
ON_ITS_BACK = "The {items} on its back can be seen behind the head and shoulders, as far as those do not hide {it}. "
REF_A = ("Turn the character sheet in the first image into ONE clean reference picture for 3D modelling. Draw the "
         "same character once, full body, {view}. Keep everything identical to the sheet: body proportions, head "
         "shape, ears, face, eyes, colours and markings, clothing, and every item it wears or carries, where the "
         "sheet shows it. " )
CLEAN = ("Pure white background, soft even lighting, no cast shadows, no ground shadow, no outlines, no text or "
         "labels. The whole character is in frame, centred, with a small margin.")
# removal on the picture itself: cleaned the Elephant, Weasel, Turtle (but its pouch) and Capo's hat + sunglasses
# (not his smoke bombs) in one go, so leftovers are checked and removed one at a time
REMOVE = ("Remove {items} from the character completely, and draw what would be underneath ({under}). Keep everything "
          "else exactly the same: the character, its pose, the camera angle, the colours, the lighting and the white "
          "background.")
OTHER_VIEW = ("The first image shows a character drawn as a clean reference for 3D modelling; the second image is its "
              "character sheet. Draw the same character as in the first image once more, full body, {view}. Same "
              "proportions, colours, markings and clothing as the first image. What the first image's camera angle "
              "hides is taken from the character sheet; add nothing that is in neither image{without}. {tail}" + CLEAN)
# 5.66.1: BS-BARONESS, BS-CAPO and BS-KING lost their tail. The front picture cannot show it, and the side picture was
# told to draw nothing the front does not show
TAIL_BEHIND = {
    "left": "It has a tail, which the first image may hide behind the body: draw the whole tail, leaving the lower back "
            "and visible behind the body, with the size, shape and markings the character sheet gives it. ",
    "back": "It has a tail: draw the whole tail, leaving the lower back, with the size, shape and markings the character "
            "sheet gives it. "}
# a prop alone: from the sheet this isolated the crown, bedroll, briefcase, fedora, sunglasses and monocle, and drew
# the character instead of the sack and the canteen; from picture A first (same angle as on the body), sheet second
KEEP_ONLY = ("Keep only {prop}, exactly as it appears in the {where} (same shape, colours and details). Remove the "
             "character and everything else. Show {prop} alone, whole, centred, seen from the front at eye level, on "
             "a pure white background, soft even lighting, no shadows, no text.")
WEAR_BACK = ("Put {items} from the second image on the character in the first image, exactly where the second image "
             "shows {them}. Keep everything else exactly the same: pose, camera angle, colours, lighting and the white "
             "background.")

# ---------------------------------------------------------------- the plan
PLAN_SYSTEM = ("You prepare a game character for 3D modelling. The body is built as one clean mesh; rigid items it "
               "wears or carries are built as separate meshes and attached afterwards. Answer only with JSON.")
PLAN_ASK = ("The picture is the character's concept sheet. {about}List every item to take OFF the body and build "
            "separately: hats, caps, crowns, helmets, headbands with objects, glasses, sunglasses, goggles, monocles, "
            "held objects, bags, sacks, satchels, briefcases, pouches, canteens, bottles, buckets, bedrolls, "
            "backpacks, bombs, weapons, tools, badges that stick out, and any rigid gear on straps (the strap goes "
            "with the item). Do NOT list clothing that hugs the body (shirts, vests, jackets, capes, cloaks, scarves, "
            "bandanas, bow ties, belts, collars), nor body parts (shells, horns, tails, wings, manes, tufts). For "
            "each item give: name (a few words with its colour, e.g. \"black fedora hat\"); kind: \"eyewear\" for "
            "glasses, sunglasses, goggles and monocles, else \"prop\"; attach: where it sits, one of head_top, "
            "face_front, neck_front, chest_front, back_upper, back_top, waist_front, waist_back, waist_left, "
            "waist_right, hand_left, hand_right, flank_left, flank_right (left and right are the CHARACTER's own "
            "left and right; a bag, briefcase, satchel or pouch on a strap hangs at a flank or hip unless the drawing "
            "clearly shows it on the back); under: what is underneath it when it is taken off (a few words, e.g. \"the top of the "
            "head with two furry ears\"). Also body: \"biped\" (stands upright on two legs), \"quadruped\" (stands "
            "on four legs) or \"bird\" (two legs and wings); and animal: the kind of animal in one or two words. "
            "Answer: {{\"body\": \"...\", \"animal\": \"...\", \"items\": [{{\"name\": \"...\", \"kind\": \"...\", "
            "\"attach\": \"...\", \"under\": \"...\"}}]}}")
ATTACH_POINTS = ("head_top", "face_front", "neck_front", "chest_front", "back_upper", "back_top", "waist_front",
                 "waist_back", "waist_left", "waist_right", "hand_left", "hand_right", "flank_left", "flank_right")
# the description's words, when the vision model is not there: (pattern, kind, attach, under)
_WORDS = [
    (r"(?:\w+ )?(?:hat|fedora|cap|beret|helmet|crown|tiara|beanie|bowler|top hat|cowboy hat)", "prop", "head_top",
     "the top of the head"),
    (r"(?:\w+ )?(?:sunglasses|glasses|goggles|spectacles|monocle)", "eyewear", "face_front", "the eyes"),
    (r"(?:\w+ )?(?:sack|bag|briefcase|satchel|pouch|canteen|bucket|bedroll|backpack|bombs?|sword|axe|hammer|staff|"
     r"wand|shield|club|bottle|lantern|basket)", "prop", None, "the plain body"),
]
_HELD = re.compile(r"\b(?:holds?|holding|carries|carrying|wields?|in (?:his|her|its) (?:right|left)? ?(?:hand|paw))\b",
                   re.I)
_WORN_RX = re.compile(r"\b(?:vest|shirt|jacket|cape|cloak|scarf|bandana|bow ?tie|belt|collar|tie|coat|robe|shawl|"
                      r"apron|onesie|harness)\b", re.I)


def _count(part: str, description: Optional[str], expected_parts: Optional[dict]) -> Optional[int]:
    """How many wings or arms the caller asked for: expected_parts first, then the description's count, else None."""
    v = (expected_parts or {}).get(part, (expected_parts or {}).get(part.rstrip("s")))
    if v is not None:
        try:
            return int(v)
        except (TypeError, ValueError):
            pass
    import legs
    return legs.expected_counts(description).get(part)


def has_wings(description: Optional[str], expected_parts: Optional[dict] = None) -> bool:
    n = _count("wings", description, expected_parts)
    if n is not None:
        return n > 0
    d = (description or "").lower()
    return bool(re.search(r"\bwing(?:s|ed)\b", d)) and not re.search(r"\bwithout (?:\w+ )?wings\b", d)


def has_tail(description: Optional[str], expected_parts: Optional[dict] = None) -> bool:
    d = re.sub(r"\btail[- ]?(?:coat|suit)s?\b|\bcoat[- ]?tails?\b", "", (description or "").lower())
    if re.search(r"\bwithout (?:an? |any )?(?:\w+ )?tails?\b", d):       # "without a tail" reads as one tail below
        d = ""
    n = _count("tails", d, expected_parts)
    return n > 0 if n is not None else bool(re.search(r"\btail(?:s|ed)?\b", d))


def short_tail(description: Optional[str], animal: Optional[str] = None) -> Optional[str]:
    """"small, round, fluffy, white": how a short tail looks, in the description's words, or a rabbit's when it only says
    that there is one. None for any other tail: the sheet shows it, and words such as "long" make the picture model
    lengthen it."""
    d = (description or "").lower()
    for m in re.finditer(r"((?:[a-z-]+,? (?:and )?){1,6})tail\b", d):
        words = []
        for w in reversed(re.findall(r"[a-z-]+", m.group(1))):
            if w == "and":
                continue
            if w not in _TAIL_LOOK:
                break
            words.insert(0, w)
        if set(words) & _TAIL_SHORT:
            return ", ".join(words)
        if words and set(re.findall(r"[a-z-]+", m.group(1))) & {"long", "bushy", "big", "large", "thick"}:
            return None
    if re.search(r"\b(?:rabbit|bunny|hare)s?\b", f"{d} {(animal or '').lower()}") and not \
            re.search(r"\b(?:long|big|large|bushy|thick|thin)\b[\w ,-]{0,30}\btail\b", d):
        return "small, round, fluffy"
    return None


def drawn_pose(description: Optional[str]) -> Optional[str]:
    """"crouched", "sitting" ... when the description says the character is not standing, else None. A hat that sits
    on a head says nothing about the character."""
    d = re.sub(r"\b(?:sits|sitting|lies|lying) (?:on|over|across|around|against) (?:its|his|her|their|the) (?:\w+ )?"
               r"(?:head|nose|face|back|shoulders?|neck|belt|hips?|waist|chest)\b", "", (description or "").lower())
    hits = [(m.start(), word) for rx, word in _POSES for m in re.finditer(rf"\b(?:{rx})\b", d)]
    return min(hits)[1] if hits else None


def _pairs(description: Optional[str], expected_parts: Optional[dict]) -> list:
    """"ear", "horn": named only when the character has two, because the picture model draws what it is told about."""
    d = (description or "").lower()
    return [w for w, k in (("ear", "ears"), ("horn", "horns"))
            if (_count(k, description, expected_parts) or 0) > 1 or re.search(rf"\b{w}s\b", d)]


def far_side(description: Optional[str], expected_parts: Optional[dict] = None) -> str:
    """The end of "the far side of the face ..."."""
    far = _pairs(description, expected_parts)
    return "".join(f", the far {w}" for w in far[:-1]) + (f" and the far {far[-1]} are" if far else " is")


def straighten(animal: str, description: Optional[str], expected_parts: Optional[dict] = None) -> str:
    seen = ["eye"] + _pairs(description, expected_parts)
    return STRAIGHTEN.format(animal=animal, gone=_join([f"far {w}" for w in seen]),
                             one=_join([f"far {w}" for w in seen]).replace("the far", "one"), them="them" if len(seen) > 1 else "it")


def crest(description: Optional[str]) -> Optional[str]:
    """"red crest": something that stands on the middle line of the head, when the description names it."""
    d = (description or "").lower()
    m = _CREST_RX.search(d)
    if not m or re.search(r"\bcrest (?:on|of) (?:its|his|her|the) (?:shield|chest|shirt|jacket|cape)\b", d):
        return None                              # a coat of arms
    return " ".join(x for x in m.groups() if x)


def hands_of(items: list, description: Optional[str]) -> dict:
    """{"right" | "left": item name} for what an upright character holds. One item goes in one hand, unless the
    description gives it more than one."""
    hands: dict = {}
    for it in items:
        at = [a for a in [it["attach"]] + list(it.get("also") or []) if str(a).startswith("hand_")]
        key = re.escape(it["name"].split()[-1].rstrip("s"))
        many = re.search(rf"\b(?:two|2|both|pair of|dual|twin)\b(?: [\w-]+){{0,3}}? {key}", (description or "").lower()) \
            or re.search(r"^(?:two|2|pair of|twin|dual)\b", it["name"])
        for a in at if many else at[:1]:
            side = a[5:]
            if side in hands and not many:            # the vision model put two things in one hand
                side = "left" if side == "right" else "right"
            hands.setdefault(side, it["name"])
    return hands


def hands_text(items: list, description: Optional[str]) -> tuple:
    """What each hand of an upright character does, from the plan. -> (text, {item name: how many}); ("", {}) when it
    holds nothing."""
    hands = hands_of(items, description)
    if not hands:
        return "", {}
    pic = {"right": "left", "left": "right"}       # seen from the front its right hand is on the picture's left
    text = "; ".join(IN_HAND.format(side=s, pic=pic[s], item=hands[s]) if s in hands else
                     EMPTY_HAND.format(side=s, pic=pic[s]) for s in ("right", "left"))
    count = {n: list(hands.values()).count(n) for n in hands.values()}
    one = [n for n, k in count.items() if k == 1]
    return text + (f"; there is only one {' and only one '.join(one)} in the picture" if one else ""), count


def body_plan(description: Optional[str], expected_legs: Optional[int], expected_parts: Optional[dict] = None) -> str:
    d = (description or "").lower()
    if has_wings(d, expected_parts) and (expected_legs in (None, 2)) and not re.search(r"\b(?:four|4) legs\b", d):
        return "bird"
    if expected_legs == 4 or re.search(r"\b(?:four|4) (?:short |long )?legs\b|\bon all fours\b|\bquadruped\b", d):
        return "quadruped"
    return "biped"


def _attach_for(name: str, description: str, plan: str) -> str:
    n = name.lower()
    if re.search(r"hat|cap|crown|helmet|tiara|beanie|bowler|fedora", n):
        return "head_top"
    if re.search(r"glasses|goggles|monocle|spectacles", n):
        return "face_front"
    if re.search(r"bedroll|backpack|pack\b", n):
        return "back_top" if plan == "quadruped" else "back_upper"
    key = re.escape(n.split()[-1])
    chunk = next((c for c in re.split(r"[,.;]", description) if re.search(rf"\b{key}", c, re.I)), "")
    side = "left" if re.search(r"\bleft\b", chunk, re.I) else "right"
    if _HELD.search(chunk):
        return f"hand_{side}" if plan != "quadruped" else f"flank_{side}"
    if re.search(r"\b(?:belt|waist|hip)\b", chunk, re.I):
        return f"waist_{side}" if plan != "quadruped" else f"flank_{side}"
    if re.search(r"bomb|pouch|canteen|bottle", n):
        return f"waist_{side}" if plan != "quadruped" else f"flank_{side}"
    return f"flank_{side}" if plan == "quadruped" else f"waist_{side}"


def plan_from_words(description: Optional[str], plan: str) -> list:
    d = description or ""
    items, seen = [], set()
    for rx, kind, attach, under in _WORDS:
        for m in re.finditer(rf"\b({rx})\b", d, re.I):
            name = re.sub(r"^(?:and|with|in|on|wearing|wears|holds|holding|carries|carrying|a|an|the|his|her|its)\s+", "", m.group(1).strip().lower())
            key = name.split()[-1]
            if key in seen:
                continue
            seen.add(key)
            items.append({"name": name, "kind": kind, "attach": attach or _attach_for(name, d, plan),
                          "under": under})
    return items


def normalise_plan(data, description: Optional[str], plan_hint: str) -> dict:
    """The vision model's plan, checked: known attach points, kinds, no clothing or body parts; falls back to the
    description's words for what it leaves out."""
    out = {"body": plan_hint, "animal": "", "items": []}
    if isinstance(data, dict):
        if str(data.get("body") or "").lower() in ("biped", "quadruped", "bird"):
            out["body"] = str(data["body"]).lower()
        out["animal"] = str(data.get("animal") or "")[:40]
        for it in data.get("items") or []:
            if not isinstance(it, dict) or not str(it.get("name") or "").strip():
                continue
            name = re.sub(r"\s+", " ", str(it["name"]).strip().lower())[:60]
            if _WORN_RX.search(name) and not re.search(r"hat|cap|bag|pouch|bomb", name):
                continue                     # clothing stays on the body
            kind = "eyewear" if re.search(r"glasses|goggles|monocle|spectacles", name) else "prop"
            attach = str(it.get("attach") or "").lower().strip()
            if attach not in ATTACH_POINTS:
                attach = _attach_for(name, description or "", out["body"])
            same = next((x for x in out["items"] if x["name"] == name), None)
            if same is not None:              # two smoke bombs: one prop, attached twice
                if attach != same["attach"] and attach not in same.setdefault("also", []):
                    same["also"].append(attach)
                continue
            out["items"].append({"name": name, "kind": kind, "attach": attach,
                                 "under": str(it.get("under") or "the plain body")[:120]})
    if not out["items"]:
        out["items"] = plan_from_words(description, out["body"])
    return out


def make_plan(sheet_path: str, description: Optional[str], expected_legs: Optional[int], llm,
              expected_parts: Optional[dict] = None) -> tuple:
    """-> (plan, note)"""
    hint = body_plan(description, expected_legs, expected_parts)
    data, note = None, None
    if llm is not None:
        try:
            from mesh3d import _img_part
            about = f"It is {description.rstrip('. ')}. " if description else ""
            data = llm(PLAN_SYSTEM, [_img_part(Path(sheet_path), 1536),
                                     {"type": "text", "text": PLAN_ASK.format(about=about)}], 1500, 0.0)
        except Exception as exc:  # noqa: BLE001
            note = f"the vision model gave no item list ({str(exc)[:80]}): the description's words were used"
    elif description:
        note = "no vision model: the items come from the description's words"
    plan = normalise_plan(data, description, hint)
    if expected_legs == 4:
        plan["body"] = "quadruped"
    elif hint == "bird" and not (plan["body"] == "quadruped" and expected_legs is None):
        # 5.66.0: the vision model called winged characters "biped", and the picture was then asked for arms and open
        # hands. Only a four-legged body with wings, when no leg count says otherwise, stays as the model saw it
        plan["body"] = "bird"
    return plan, note


def body_description(description: Optional[str], off: list) -> Optional[str]:
    """The description without the items taken off ("..., black sunglasses, black studded leather vest" -> "...,
    black studded leather vest"): the body's own checks must not look for them."""
    if not description:
        return description
    colours = {"black", "white", "brown", "red", "blue", "green", "yellow", "purple", "pink", "orange", "grey", "gray",
               "gold", "golden", "silver", "dark", "light", "small", "big", "large", "little", "metal", "with", "and"}
    keys = {w.rstrip("s") for n in off for w in re.findall(r"[a-z]+", n.lower()) if len(w) > 3 and w not in colours}
    keep = [c for c in re.split(r"\s*,\s*", description)
            if not any(re.search(rf"\b{re.escape(k)}s?\b", c, re.I) for k in keys)]
    return ", ".join(keep) or description


# ---------------------------------------------------------------- checks with the vision model
CHECK_SYSTEM = "You check pictures made for 3D modelling. Answer only with JSON."


def still_visible(png: str, names: list, llm) -> Optional[list]:
    """Which of the named items the picture still shows; None when the vision model gives no answer."""
    if llm is None or not names:
        return None
    from mesh3d import _img_part
    try:
        data = llm(CHECK_SYSTEM, [_img_part(Path(png), 1024), {"type": "text", "text": (
            "Which of these items can you still see anywhere in the picture: " + "; ".join(names) + "? Count an item "
            "only when it is clearly there. Answer: {\"visible\": [the items you can see, named as in the list]}")}],
            400, 0.0)
    except Exception as exc:  # noqa: BLE001
        log.info("parts: removal check gave no answer (%s)", exc)
        return None
    seen = [str(x).lower() for x in (data or {}).get("visible") or []]
    return [n for n in names if any(n == s or n in s or s in n or n.split()[-1] in s for s in seen)]


SEEN = {"front": "seen from the front", "back": "seen from behind", "left": "seen from its left side",
        "right": "seen from its right side"}
# 5.40.2's Bear: the "back" view came out as another side view, and the check (same character, same stance) passed it
LOOK = {"front": "its face toward the viewer", "back": "its back and tail toward the viewer, its face not visible",
        "left": "its head pointing left, one side of the body toward the viewer",
        "right": "its head pointing right, one side of the body toward the viewer"}


def _ask(llm, pngs: list, text: str, key: str, max_side: int = 768):
    """One question about some pictures -> the answer's value for key, or None without an answer."""
    if llm is None or not all(pngs):
        return None
    from mesh3d import _img_part
    try:
        data = llm(CHECK_SYSTEM, [_img_part(Path(p), max_side) for p in pngs] + [{"type": "text", "text": text}], 200, 0.0)
    except Exception as exc:  # noqa: BLE001
        log.info("parts: the check for %s gave no answer (%s)", key, exc)
        return None
    return data.get(key) if isinstance(data, dict) else None


SIDE_ON = 0.70          # a "back" picture whose outline covers the side picture's this well is a side view (5.66.1: the
                        # Bison Chief 0.82 and the Matriarch 0.79; the Rhino's real back view 0.49)


def side_on(side_png: str, back_png: str, llm) -> Optional[bool]:
    """Is the "back" picture of a four-legged animal really a side view? Measured on the outlines first, then asked as
    its own question: same_pose let four of seven through."""
    try:
        import numpy as np
        import texproject
        from PIL import Image
        b = np.asarray(Image.open(back_png).convert("RGB"))
        got = [texproject.mirror_agreement(str(side_png), x) for x in (b, b[:, ::-1])]
        if max((r["iou"] for r in got if r), default=0) >= SIDE_ON:
            return True
    except Exception as exc:  # noqa: BLE001
        log.info("parts: the back picture's outline was not compared (%s)", exc)
    v = str(_ask(llm, [back_png], "Which way does this animal's head point in the picture: to the left, to the right, toward "
                 "the viewer, or away from the viewer (we look at its rump)? If you see one whole flank, it points left "
                 "or right. Answer: {\"head\": \"left\" or \"right\" or \"toward\" or \"away\"}", "head") or "").lower()
    return True if v in ("left", "right", "toward") else False if v == "away" else None


def shows_tail(png: str, llm) -> Optional[bool]:
    v = _ask(llm, [png], "This character should have a tail. Can you see its tail in the picture, growing out of the lower "
             "back or rump? A cape, a belt, a strap or a tuft of fur elsewhere is not a tail. Answer: {\"tail\": true "
             "or false}", "tail")
    return v if isinstance(v, bool) else None


def item_count(png: str, name: str, llm) -> Optional[int]:
    v = _ask(llm, [png], f"How many of these does the character hold: {name}? Look at both hands. Count a lump or a broken "
             f"piece of the same colour in the other hand as one more. Answer: {{\"count\": 0}}", "count", 1024)
    return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def head_turned(png: str, llm) -> Optional[bool]:
    """Is the head turned to the viewer in what should be an exact side view?"""
    v = _ask(llm, [png], "This should be an exact side view of an animal. Look only at its head. Is the head turned toward "
             "the viewer, so that you see the front of the face as well: a second eye, both nostrils, the inside of both "
             "ears, or a horn or an ear of the far side standing clear of the near one? In a true side view only one eye "
             "can be seen and the far ear and horn are hidden. Answer: {\"turned\": true or false}", "turned", 1024)
    return v if isinstance(v, bool) else None


def head_count(png: str, pairs: list, llm) -> Optional[int]:
    """How many eyes, ears and horns a side view's head shows, all together. None without a full answer (5.68.1)."""
    names = ["eyes"] + [f"{w}s" for w in pairs]
    total = 0
    for w in names:
        v = _ask(llm, [png], f"Look only at the head of this animal. How many {w} can be seen in this picture? Count one that is "
                 f"partly hidden behind the other as one more. Answer: {{\"seen\": 0}}", "seen", 1024)
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            return None
        total += int(v)
    return total


def off_centre(png: str, what: str, llm) -> Optional[bool]:
    v = _ask(llm, [png], f"The {what} of this character should stand on the middle line of its head. Does the picture show it "
             f"clearly to one side instead, with much more of it to the left of the head than to the right or the other way "
             f"round? Answer: {{\"off_centre\": true or false}}", "off_centre", 1024)
    return v if isinstance(v, bool) else None


def held_ahead(png: str, item: str, llm) -> Optional[bool]:
    v = _ask(llm, [png], f"This character is seen from its left side, facing left. Is the {item} held out in front of it, so "
             f"that it is ahead of the chest and the belly (to the left of the body, clear of it)? Answer: {{\"ahead\": true or "
             f"false}}", "ahead", 1024)
    return v if isinstance(v, bool) else None


_SECOND_RX = re.compile(r"\b(?:second|third|extra|another|additional|duplicate|two|double)\b", re.I)
_BODY_RX = re.compile(r"\b(tail|ear|horn|head|face|arm|hand|leg|paw|foot|eye|wing)s?\b", re.I)


def _asked_part(what: str, known: str) -> bool:
    """Is an "added" part one the character should have? BS-CAPO's own tail and BS-MATRIARCH's were called added, and
    the redraw was told to take them off. A second one of it is still added."""
    if _SECOND_RX.search(what):
        return False
    thing = re.split(r"\b(?:on|at|in|behind|under|around|near|over|of|from|above|below|beside)\b", what.lower())[0]
    m = _BODY_RX.search(thing)
    word = m.group(1).lower() if m else (re.findall(r"[a-z]+", thing) or [""])[-1].rstrip("s")
    return bool(word) and re.search(rf"\b{re.escape(word)}s?\b", known.lower()) is not None


def added_parts(sheet_png: str, png: str, view: str, llm, known: str = "") -> list:
    """Parts the clean picture shows and no drawing on the sheet does (5.66.1: a white puff behind the Matriarch's
    ears, a spur on Randy's heel). known: the words for what the character should have. Each one is asked about again on
    its own (5.66.2: 8 of the 10 test models were drawn again over something the sheet does show). [] without an
    answer."""
    v = _ask(llm, [sheet_png, png], f"Picture 1 has the concept drawings of a character. Picture 2 is the same character "
             f"drawn again, {SEEN[view]}. List what was ADDED in picture 2: a whole body part or object that none of the "
             "drawings has, such as a second tail, a puff of fur, a spur on a heel, an extra strap or buckle. Do not list "
             "a part that only looks a little different, or that the drawings show from another side. Usually nothing was "
             "added. Answer: {\"added\": [\"what and where\"]}", "added", 1024)
    out = []
    for x in v if isinstance(v, list) else []:
        x = re.sub(r"^(?:an?|the|some)\s+", "", str(x).strip(), flags=re.I)[:80]
        if not x or _asked_part(x, known):
            continue
        if _ask(llm, [sheet_png, png], f"Picture 1 has the concept drawings of a character, picture 2 the same character drawn "
                f"again. Look for this: {x}. Is it in picture 2, and does NO drawing in picture 1 show anything like it? "
                "Answer: {\"new\": true or false}", "new", 1024) is not False:
            out.append(x)
    return out[:3]


def lost_parts(before: str, after: str, llm) -> list:
    """What the head wore before its correction and does not wear after it (5.68.2: BS-MATRIARCH's hair curlers went with the
    far ear, and the outlines still matched at 0.93). The far eye, ear and horn are meant to go. The question gives no examples,
    and each answer is asked about again on each picture alone (5.68.3: "hair curlers", the example it gave, came back for
    BS-BISONCHIEF, who has none, and his good profile was refused). [] without an answer."""
    v = _ask(llm, [before, after], "Picture 2 is picture 1 with the head of the animal put in exact side profile. Look only at the "
             "heads. List the things worn or fixed on the head in picture 1 that are gone in picture 2, or of which much less is "
             "left. Name only what you really see in picture 1. Do not list a far eye, a far ear or a far horn, nor a thing that is "
             "still there and only looks a little different. Usually nothing is gone, and the list is empty. Answer: "
             "{\"gone\": []}", "gone", 1024)

    def there(png: str, what: str) -> Optional[bool]:
        got = _ask(llm, [png], f"Look only at the head of this animal. Can you clearly see this on it: {what}? Answer: "
                   "{\"there\": true or false}", "there", 1024)
        return got if isinstance(got, bool) else None
    out = []
    for x in v if isinstance(v, list) else []:
        x = re.sub(r"^(?:an?|the|some|its|her|his)\s+", "", str(x).strip(), flags=re.I)[:80]
        if not x or re.search(r"\b(?:far|second|other)\b.*\b(?:eye|ear|horn)s?\b|^(?:eye|ear|horn)s?$", x, re.I):
            continue
        if there(before, x) is True and there(after, x) is False:
            out.append(x)
    return out[:3]


def serious(added: str) -> bool:
    """A second tail or ear is a wrong model; a bow or a stud nobody drew is a remark."""
    return bool(_SECOND_RX.search(added) and _BODY_RX.search(added))


def same_pose(ref_png: str, png: str, view: str, body: str, llm, pose: Optional[str] = None) -> Optional[bool]:
    """Does the drawn view show the same character as the clean picture, in the same kind of stance?"""
    if llm is None:
        return None
    from mesh3d import _img_part
    stance = {"quadruped": "standing on all four legs", "bird": "standing on two legs",
              "biped": "standing upright on two legs"}[body]
    if pose:
        stance = pose + (" on all fours" if body == "quadruped" else "")
    try:
        data = llm(CHECK_SYSTEM, [_img_part(Path(ref_png), 768), _img_part(Path(png), 768), {"type": "text", "text": (
            f"Picture 1 is a character; picture 2 should be the same character {SEEN[view]}, {stance}, in the same "
            f"pose as picture 1. Is picture 2 the same character, {stance}, in that pose (no raised paws or arms, no "
            f"other stance), and is it really {SEEN[view]} ({LOOK[view]})? Answer: {{\"same\": true or false}}")}],
            60, 0.0)
    except Exception as exc:  # noqa: BLE001
        log.info("parts: view check gave no answer (%s)", exc)
        return None
    v = (data or {}).get("same")
    return bool(v) if isinstance(v, bool) else None


SAME_OUTLINE = 0.72      # a corrected picture whose outline covers the first one's less than this is another picture


def still_the_same(png: str, changed: str) -> bool:
    """Is a picture that was asked to change in one place still the same picture everywhere else? By outline, on the same
    canvas: a head turned straight, a crest moved or a tail made short leaves most of it."""
    import numpy as np
    from PIL import Image
    import texproject as T
    try:
        a, b = (T._drawing_mask(np.asarray(Image.open(x).convert("RGB").resize((512, 512), Image.LANCZOS))) for x in
                (png, changed))
    except Exception as exc:  # noqa: BLE001
        log.info("parts: the corrected picture could not be compared (%s)", exc)
        return False
    return T._iou(a, b) >= SAME_OUTLINE


def arms_beside_wings(png: str, llm) -> Optional[bool]:
    """Does the reference picture of a winged character show arms or hands? None without an answer (5.66.0)."""
    if llm is None:
        return None
    from mesh3d import _img_part
    try:
        data = llm(CHECK_SYSTEM, [_img_part(Path(png), 1024), {"type": "text", "text": (
            "This character should have two wings and no arms. Does the picture show any arm, hand, sleeve or raised paw "
            "on it, instead of a wing or as well as the wings? Feathers at a wing's tip are not a hand. Answer: "
            "{\"arms\": true or false}")}], 60, 0.0)
    except Exception as exc:  # noqa: BLE001
        log.info("parts: arms check gave no answer (%s)", exc)
        return None
    v = (data or {}).get("arms")
    return v if isinstance(v, bool) else None


def prop_only(png: str, name: str, llm) -> Optional[bool]:
    if llm is None:
        return None
    from mesh3d import _img_part
    try:
        data = llm(CHECK_SYSTEM, [_img_part(Path(png), 768), {"type": "text", "text": (
            f"Does this picture show only {name} on its own, whole, with no animal, person or character and no other "
            "objects? Answer: {\"only\": true or false}")}], 60, 0.0)
    except Exception as exc:  # noqa: BLE001
        log.info("parts: prop check gave no answer (%s)", exc)
        return None
    v = (data or {}).get("only")
    return bool(v) if isinstance(v, bool) else None


def prop_boxes(png: str, names: list, llm, counts: Optional[dict] = None, view: str = "front") -> dict:
    """{name: [l, t, r, b] fractions} of each item in picture A (its first box), "_body" for the whole character, and
    "_all": {name: [every box found]} (an item drawn twice, Capo's smoke bomb on each hip, has two)."""
    import numpy as np
    from PIL import Image
    out: dict = {}
    try:
        from texproject import _drawing_mask
        m = _drawing_mask(np.asarray(Image.open(png).convert("RGB").resize((512, 512))))
        ys, xs = np.nonzero(m)
        if len(xs):
            out["_body"] = [xs.min() / 512, ys.min() / 512, (xs.max() + 1) / 512, (ys.max() + 1) / 512]
    except Exception as exc:  # noqa: BLE001
        log.info("parts: outline of picture A failed (%s)", exc)
    if llm is None or not names:
        return out
    try:
        import partcheck
        # labelled as the side it shows (5.41.2 called a four-legged character's side picture "FRONT")
        got = partcheck.ask_parts({view: png}, {n: (counts or {}).get(n, 1) for n in names}, llm) or {}
        for n, boxes in (got.get(view) or {}).items():
            if boxes:
                out[n] = boxes[0]
                out.setdefault("_all", {})[n] = list(boxes)
    except Exception as exc:  # noqa: BLE001
        log.info("parts: prop boxes gave no answer (%s)", exc)
    return out


def _crop_ref(png: str, box: list, stem: str) -> Optional[str]:
    """The item's box in picture A, grown by a quarter, on white, as an upload reference for Klein."""
    try:
        from PIL import Image
        im = Image.open(png).convert("RGB")
        w, h = im.size
        l, t, r, b = box
        gx, gy = (r - l) * 0.25, (b - t) * 0.25
        l, t, r, b = max(0, l - gx) * w, max(0, t - gy) * h, min(1, r + gx) * w, min(1, b + gy) * h
        if r - l < 16 or b - t < 16:
            return None
        c = im.crop((int(l), int(t), int(r), int(b)))
        side = max(c.size)
        sq = Image.new("RGB", (side, side), (255, 255, 255))
        sq.paste(c, ((side - c.size[0]) // 2, (side - c.size[1]) // 2))
        name = re.sub(r"[^a-z0-9_]+", "_", stem.lower())[:60] + "_crop.png"
        sq.resize((768, 768), Image.LANCZOS).save(S.UPLOAD_DIR / name)
        return "upload:" + name
    except Exception as exc:  # noqa: BLE001
        log.info("parts: crop failed (%s)", exc)
        return None


# ---------------------------------------------------------------- the runner
VIEW_AZ = {"front": 0, "left": 90, "back": 180, "right": 270}


def _render_view(glb, png, view: str):
    """The assembled model in colour from picture A's side, for the vision model's placement check."""
    import shutil
    import tempfile
    work = Path(tempfile.mkdtemp(prefix="parts_check_"))
    try:
        r = S.mesh_tools.review_renders(Path(glb), work / "w", work / "t", size=768, render_size=1024,
                                        views=[(view, VIEW_AZ.get(view, 0), 90, None)])
        shutil.copyfile(r["tiles"][0][1], png)
        return png
    finally:
        shutil.rmtree(work, ignore_errors=True)


BODY_FIT_MIN = 0.72     # outline match (IoU) of the body with the clean picture it was built from, under which it
                        # is built again (good bodies 0.74-0.92 on the test set; the stocky 5.40.4 Weasel 0.52, the
                        # 5.41.2 Capo with an arm bent onto his chest 0.67)


def body_fit(glb, png, view: str):
    """The body's outline against the clean picture's, from the picture's side (IoU), or None."""
    if not (glb and png):
        return None
    try:
        import numpy as np
        import texproject
        from PIL import Image
        if texproject._drawing_mask(np.asarray(Image.open(png).convert("RGB").resize((256, 256)))).sum() < 300:
            return None                             # nothing drawn to measure against
        return float(texproject.orientation_scores(Path(glb), {view: str(png)}, yaws=[0.0])[0.0])
    except Exception as exc:  # noqa: BLE001
        log.info("parts: body outline check failed (%s)", exc)
        return None


def _llm():
    try:
        import producer
        if not getattr(S, "PROMPT_LLM_URL", None):
            return None
        return producer._llm_json
    except Exception:  # noqa: BLE001
        return None


def _join(names: list) -> str:
    names = [f"the {n}" if not n.startswith("the ") else n for n in names]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def run_parts(client, jid: str) -> None:
    job = S._get(jid)
    p = job["params"]
    prod = dict(job.get("prod") or {})
    lib, nm, seed = job["library"], job["name"], int(p.get("seed") or 0)
    notes: list = list(p.get("view_notes") or [])
    files: dict = {}
    from mesh3d import child_checks, failed, verdict_of
    checks: list = []                            # 5.66.0: what this route found itself; the model's own are added
    if job["status"] != "running":
        S._update(jid, status="running", started=S.now())

    def child(key: str, tool: str, **kwargs) -> str:
        if not prod.get(key):
            prod[key] = S.create_child(jid, S.capture_job(tool, **kwargs))
            kids = list((S._get(jid) or {}).get("children") or [])
            S._update(jid, prod=prod, children=kids + [prod[key]])
        return prod[key]

    def run(key: str, tool: str, label: str, **kwargs) -> tuple:
        cj = child(key, tool, **kwargs)
        cjob = S.run_child(client, cj, label)
        if (S._get(jid) or {}).get("status") == "cancelled":
            raise S.JobCancelled()
        return cj, cjob

    def png_of(cjob: dict) -> Optional[str]:
        u = (cjob.get("files") or {}).get("png")
        return str(S._url_to_path(u)) if u else None

    def edit(key: str, label: str, prompt: str, images: list, s: int) -> tuple:
        S._update(jid, progress=label)
        cj, cjob = run(key, "edit_image", label, prompt=prompt, images=images[:4], library=lib, aspect_ratio="1:1",
                       megapixels=1.0, seed=s, enhance_prompt=False, name=f"{nm}_{key}")
        return cj, png_of(cjob)

    llm = _llm()
    # 5.42.0: how the items end up. "merged" (the default): one model built from the clean reference picture with the
    # items on, fused into the mesh (no removal, no separate props, no placement: the robust way to B-grade assets).
    # "kit": the clean body and each item built separately and put together (named parts for a human to fine-tune).
    # "both": the kit, and the merged model as glb_merged
    # A job queued before 5.42.0 has no assembly and was asked as the kit (new requests always carry one)
    assembly = p.get("assembly") or "kit"
    sheet = p["sheet_ref"]                       # the cut-out views side by side, as Klein's reference
    description = p.get("description") or ""
    # 1. the plan
    if prod.get("plan"):
        plan = prod["plan"]
    else:
        S._update(jid, progress="listing the items to build as separate parts (vision model)")
        # 5.40.1: from the character's own views, not the whole sheet (the King's sheet gave a backpack and a pipe
        # from its other drawings)
        plan, pnote = make_plan(p.get("views_path") or p["sheet_path"], description, p.get("expected_legs"), llm,
                                p.get("expected_parts"))
        if pnote:
            notes.append(pnote)
        prod["plan"] = plan
        S._update(jid, prod=prod)
    body = plan["body"]
    animal = plan.get("animal") or "animal"
    items = plan["items"] if assembly != "merged" else []        # merged: everything stays on
    off = [it["name"] for it in items]
    anchor_view = "left" if body == "quadruped" else "front"
    pose = drawn_pose(description) if body != "bird" else None

    def view_text(key: str) -> str:              # a crouched or sitting character keeps the sheet's pose
        return (POSED[key].format(pose=pose, animal=animal) if pose and key in POSED else
                VIEW_TEXT[key].format(animal=animal))
    vtext = view_text("left4") if body == "quadruped" else \
        VIEW_TEXT["front_bird_as_drawn" if p.get("wings") == "as_drawn" else "front_bird"] if body == "bird" else \
        view_text("front")
    armless = body == "bird" and not _count("arms", description, p.get("expected_parts"))
    if body == "bird" and not armless:           # a winged character that was said to have arms too
        vtext += WINGS_AND_ARMS
    hands, held = hands_text(plan["items"], description) if body == "biped" else ("", {})
    if hands:
        vtext = vtext.replace("hands open", hands)
    tail = has_tail(description, p.get("expected_parts"))
    in_hand = hands_of(plan["items"], description) if body == "biped" else {}
    top = crest(description)
    far = far_side(description, p.get("expected_parts"))
    known = " ".join([description, " ".join(it["name"] for it in plan["items"]), "tail" if tail else "",
                      " ".join(str(k) for k, v in (p.get("expected_parts") or {}).items() if v)])
    on_back = [it["name"] for it in plan["items"] if str(it.get("attach")).startswith("back") and it.get("kind") == "prop"]
    if body == "quadruped":
        vtext += "." + PROFILE.format(far=far)
        if tail:                                 # the rabbit's side picture had none, and its tail came out as a slab
            vtext += (f"Its tail stands out behind the rump, at the very back end of the body, not on the hip: "
                      f"{short_tail(description, animal)}. "
                      if short_tail(description, animal) else
                      "Its whole tail can be seen at the rump, with the size and shape the sheet gives it. ")
    elif top:
        vtext += ". " + CENTRED.format(what=top, seen="seen from the front")

    def judged(key: str, ask):                   # a check's answer, kept: a restart must not decide otherwise
        if key not in prod:
            prod[key] = ask()
            S._update(jid, prod=prod)
        return prod[key]

    def _report(check: str, where: str, bad: list) -> None:
        """What a second drawing still has wrong: a small thing the sheet does not show is a note, the rest a check."""
        small = [b for b in bad if b.startswith("no ") and not serious(b)]
        rest = [b for b in bad if b not in small]
        if rest:
            checks.append(failed(check, "needs_review", f"{where}: " + "; ".join(rest)))
        if small:
            notes.append(f"{where} may show something the sheet does not: "
                         + "; ".join(b[3:].split(": the character sheet")[0] for b in small))
    # 2. picture A: one clean reference picture with the items on
    ask_a = REF_A.format(view=vtext) + (NO_ARMS if armless else "") + CLEAN
    a_cj, a_png = edit("ref_a", "drawing the reference picture with the items on (FLUX Klein)", ask_a, [sheet], seed)
    if armless and a_png:
        # everything after this is drawn from picture A: arms on it are built (all 6 winged models of 2026-12-24)
        if "arms_a" not in prod:
            prod["arms_a"] = arms_beside_wings(a_png, llm)
            S._update(jid, prod=prod)
        if prod["arms_a"]:
            a_cj, a_png = edit("ref_a_2", "drawing the reference picture again, without arms (FLUX Klein)",
                               ask_a + " The character has NO ARMS: where arms would be there are only its two wings.",
                               [sheet], seed + SEED_STEP)
            if "arms_a2" not in prod:
                prod["arms_a2"] = arms_beside_wings(a_png, llm) if a_png else None
                S._update(jid, prod=prod)
            notes.append("the reference picture showed arms on a winged character, so it was drawn again"
                         + (", and the second one shows arms too: look at reference_png" if prod["arms_a2"] else ""))
            if prod["arms_a2"]:
                checks.append(failed("reference_picture", "needs_review", "arms drawn on a winged character, twice"))
    elif a_png:
        # 5.66.1: the picture everything is drawn from, checked for what it holds and for parts nobody drew
        def faults_a(png: str) -> list:
            out = []
            for n, want in held.items():
                got = item_count(png, n, llm)
                if got is not None and got != want:
                    out.append(f"it must hold exactly {want} {n}, not {got}")
            if tail and anchor_view == "left" and shows_tail(png, llm) is False:
                out.append("its tail must be visible at the rump")
            return out + [f"no {x}: the character sheet does not show it" for x in
                          added_parts(p.get("views_path") or p["sheet_path"], png, anchor_view, llm, known)]
        bad = judged("faults_a", lambda: faults_a(a_png))
        if bad:
            cj2, png2 = edit("ref_a_2", "drawing the reference picture again (FLUX Klein)",
                             ask_a + " Take care: " + "; ".join(bad) + (f". {hands}." if hands else "."), [sheet],
                             seed + SEED_STEP)
            bad2 = judged("faults_a2", lambda: faults_a(png2) if png2 else bad)
            if png2 and len(bad2) < len(bad):
                a_cj, a_png, bad = cj2, png2, bad2
                notes.append("the reference picture was drawn again: the first one had something the sheet does not")
            _report("reference_picture", "the reference picture", bad)
    # 5.66.2: one thing wrong with a good picture is changed in that picture, not drawn anew. 5.66.3: the head
    # and a short tail always, because the vision model did not see them (Bison Chief's turned head and Matriarch's long
    # tail both passed); the crest only when it is off the middle, which the vision model did see. The changed picture
    # is used unless it is another picture altogether
    fixes = []
    if body == "quadruped":
        fixes.append(("head", lambda png: head_turned(png, llm), straighten(animal, description, p.get("expected_parts")),
                      "the head turned to the viewer in the side picture"))
        if tail and short_tail(description, animal):
            fixes.append(("tail", None, SHORT_TAIL.format(animal=animal, tail=short_tail(description, animal)), ""))
    elif top:
        fixes.append(("crest", lambda png: off_centre(png, top, llm), CENTRE_IT.format(what=top),
                      f"the {top} to one side of the head"))
    done = []
    for key, wrong, ask, said in fixes if a_png else []:
        if key == "crest" and not judged("crest_a", lambda: wrong(a_png)):
            continue
        cj2, png2 = edit(f"ref_a_{key}", f"correcting the reference picture: the {key} (FLUX Klein)", ask, [a_cj],
                         seed + 3 * SEED_STEP)
        # 5.68.1: a head that was right already can come back worse: BS-MATRIARCH's side picture had one ear and an open
        # eye, and its correction had two ears. More on the head than before: the picture stays as it was
        named = _pairs(description, p.get("expected_parts"))

        def change(png: str) -> int:             # eyes, ears and horns to be seen, against the picture before
            was = head_count(a_png, named, llm)
            now_ = head_count(png, named, llm) if was is not None else None
            return now_ - was if now_ is not None else 0

        def usable(png: Optional[str]) -> bool:
            return bool(png) and still_the_same(a_png, png) and not (key == "head" and change(png) > 0)
        kept = judged(f"{key}_kept", lambda: usable(png2))
        if key == "head" and kept:               # 5.68.2: once more with what it lost named, then not at all
            gone = judged("head_gone", lambda: lost_parts(a_png, png2, llm))
            if gone:
                first = (cj2, png2)
                cj2, png2 = edit("ref_a_head_2", "correcting the head in the reference picture again (FLUX Klein)",
                                 ask + f" The head keeps everything it has on it, all of it, where it is now: {_join(gone)}.",
                                 [a_cj], seed + 4 * SEED_STEP)
                kept = judged("head_kept_2", lambda: usable(png2) and not lost_parts(a_png, png2, llm))
                # 5.68.3: a head turned to the viewer is built turned, which is worse than something small gone from it
                if not kept and judged("head_was_turned", lambda: change(first[1]) < 0):
                    kept, (cj2, png2) = True, first
                    notes.append(f"the head was put in line with the body in the reference picture, and lost this: {_join(gone)}")
        if key == "head" and png2 and not kept:
            notes.append("the correction of the head in the reference picture was not used: it changed or took away more than it "
                         "should, or showed more eyes, ears or horns than before")
        if kept:
            a_cj, a_png = cj2, png2
            done.append({"head": "the head in line with the body", "tail": f"the tail {short_tail(description, animal)}",
                         "crest": f"the {top} on the middle line of the head"}[key])
        if wrong and judged(f"{key}_a2", lambda: wrong(a_png)):
            checks.append(failed("reference_picture", "needs_review", f"the reference picture shows {said}, and correcting it "
                                 "did not work: look at the model from the front and the top"))
    if done:
        notes.append(f"the reference picture was gone over once more before anything was built from it: {_join(done)}")
    files["reference_png"] = (S._get(a_cj).get("files") or {}).get("png")
    if off and a_png and not prod.get("checked_a"):
        seen = still_visible(a_png, off, llm)  # an item the reference picture doesn't show is not built
        if seen is not None and set(seen) != set(off):
            gone = [n for n in off if n not in seen]
            notes.append(f"left out of the plan: {_join(gone)} (not in the reference picture)")
            items = [it for it in items if it["name"] in seen]
            off = [it["name"] for it in items]
            plan["items"] = items
        prod["checked_a"] = True
        prod["plan"] = plan
        S._update(jid, prod=prod)
    # 3. picture B: the items taken off, checked. Each try starts from A (5.40.0 chained up to 4 edits on Capo:
    # every edit greyed and blurred the picture further); the best try is kept, and an item no try takes off stays
    # on the body (it is not built a second time as a prop)
    b_cj, b_png = a_cj, a_png
    removed_note = []
    if off:
        under = "; ".join(f"{it['under']} where the {it['name']} was" for it in items)
        tries = []
        b_cj, b_png = edit("ref_b", f"taking off {len(off)} item(s) (FLUX Klein)",
                           REMOVE.format(items=_join(off), under=under), [a_cj], seed)
        left = still_visible(b_png, off, llm) if b_png else None
        tries.append((len(left or []), 0, b_cj, b_png, left))
        if left:
            stress = REMOVE.format(items=_join(off), under=under) + (
                f" Make sure {_join(left)} {'are' if len(left) > 1 else 'is'} gone completely.")
            cj2, png2 = edit("ref_b_2", f"taking off {len(off)} item(s) again (FLUX Klein)", stress, [a_cj],
                             seed + SEED_STEP)
            left2 = still_visible(png2, off, llm) if png2 else None
            tries.append((len(left2 if left2 is not None else off), 1, cj2, png2, left2))
        _, _, b_cj, b_png, left = min(tries, key=lambda t: (t[0], t[1]))
        if left:
            under_l = "; ".join(next(i for i in items if i["name"] == n)["under"] for n in left)
            cj3, png3 = edit("ref_b_3", f"taking off {_join(left)} (FLUX Klein)",
                             REMOVE.format(items=_join(left), under=under_l), [b_cj], seed + 2 * SEED_STEP)
            left3 = still_visible(png3, left, llm) if png3 else None
            if left3 is not None and len(left3) < len(left):
                b_cj, b_png, left = cj3, png3, left3
        if left:
            removed_note.append(f"{_join(left)} could not be taken off the clean picture: "
                                f"{'they stay' if len(left) > 1 else 'it stays'} on the body and "
                                f"{'are' if len(left) > 1 else 'is'} not built separately")
            items = [it for it in items if it["name"] not in left]
            off = [it["name"] for it in items]
        elif left is None and llm is None:
            removed_note.append("the removals were not checked (no vision model)")
    files["body_png"] = (S._get(b_cj).get("files") or {}).get("png")
    # 4. the other views of the clean body, from B with the sheet as reference
    def draw_views(base_cj, base_png, off, items, pre: str = "") -> dict:
        got = {anchor_view: base_cj}
        without = f": no {_join(off).replace('the ', '')}" if off else ""
        for v in ("front", "left", "back"):
            if v == anchor_view:
                continue
            vt = view_text(f"{v}4") if body == "quadruped" else VIEW_TEXT[v]
            what = "clean " if off else ""
            more = TAIL_BEHIND.get(v, "") if tail else ""
            held_here = {s: n for s, n in in_hand.items() if n not in off}
            if v == "left" and held_here:
                more += ARMS_LEVEL + "".join(HELD_FROM_LEFT[s].format(item=n) for s, n in sorted(held_here.items()))
            if v == "back" and top and body != "quadruped":
                more += CENTRED.format(what=top, seen="seen from behind")
            up = [n for n in on_back if n not in off]
            if v == "front" and body == "quadruped" and up:
                more += ON_ITS_BACK.format(items=_join(up), it="them" if len(up) > 1 else "it")
            ask = OTHER_VIEW.format(view=vt, without=without, tail=more)

            def look(png: Optional[str]) -> dict:
                """What is wrong with a drawn view: "pose" (it cannot be used) and "parts" (it can, if need be)."""
                if not (base_png and png):
                    return {"pose": None if png else "nothing was drawn", "parts": []}
                bad = None
                if same_pose(base_png, png, v, body, llm, pose) is False:
                    bad = f"it must be the same pose, {SEEN[v]}"     # a four-legged bear drawn upright from behind
                elif body == "quadruped" and v == "back" and side_on(base_png, png, llm):
                    bad = ("that was a side view: turn the animal so that its rump faces the viewer and its head points "
                           "away, hidden behind the body")
                parts = ["its tail must be visible"] if tail and v in TAIL_BEHIND and shows_tail(png, llm) is False else []
                if v == "left":
                    # an item of the near hand seen across the body is where it should be; only one ahead of it is built twice
                    parts += [f"the {n} must not be ahead of the chest: the arm is held out to the side" for n in
                              dict.fromkeys(held_here.values()) if held_ahead(png, n, llm)]
                return {"pose": bad, "parts": parts + [f"no {x}" for x in added_parts(
                    p.get("views_path") or p["sheet_path"], png, v, llm, known)]}
            cj, cpng = edit(f"{pre}view_{v}", f"drawing the {what}{v} view (FLUX Klein)", ask, [base_cj, sheet], seed + 7)
            seen = judged(f"{pre}look_{v}", lambda: look(cpng))
            if seen["pose"] or seen["parts"]:
                cj2, png2 = edit(f"{pre}view_{v}_2", f"drawing the {what}{v} view again (FLUX Klein)",
                                 ask + " Take care: " + "; ".join([x for x in [seen["pose"]] if x] + seen["parts"]) + ".",
                                 [base_cj, sheet], seed + 57)
                seen2 = judged(f"{pre}look_{v}_2", lambda: look(png2))
                if (bool(seen2["pose"]), len(seen2["parts"])) <= (bool(seen["pose"]), len(seen["parts"])):
                    cj, cpng, seen = cj2, png2, seen2
                if seen["pose"] and v != "front":
                    notes.append(f"the {what}{v} view came out wrong twice ({seen['pose'].split(':')[0]}): the model is "
                                 "built without it")
                    checks.append(failed("drawing_left_out", "needs_review",
                                         f"the {v} view could not be drawn, so that side of the model is a guess"))
                    continue
                if seen["pose"]:                  # the build needs a front picture (the Elephant failed without one)
                    notes.append(f"the {what}front view came out in another pose twice: the second one is used anyway")
                if seen["parts"]:
                    _report("drawn_view", f"the {v} view", seen["parts"])
            if off and cpng:
                left = still_visible(cpng, off, llm)
                if left:
                    cj, cpng = edit(f"{pre}view_{v}_rm", f"taking {len(left)} item(s) off the {v} view",
                                    REMOVE.format(items=_join(left), under="; ".join(
                                        next(i for i in items if i["name"] == n)["under"] for n in left)), [cj],
                                    seed + 9)
            got[v] = cj
            files[f"{pre}{v}_view_png"] = (S._get(cj).get("files") or {}).get("png")
        return got
    views = draw_views(b_cj, b_png, off, items)
    # 5. the body
    S._update(jid, progress="building the model from the views" if assembly == "merged" else
              "building the body from the clean views")
    body_desc = body_description(description, off)
    # every clean view shapes the body (the King's tail came out thin and hidden behind the cape from front + back
    # alone), except one that disagrees with its mirror partner. 5.66.0: they are drawn from one picture but do not
    # always agree (15 of 46 jobs), and "all" forced those in: EN-MOLE got 6 legs twice from a clean picture
    x_parts = dict(p.get("expected_parts") or {})
    if off:                                      # the bare body is not checked for what was taken off it
        x_parts = {k: v for k, v in x_parts.items() if k not in ("held_props", "worn")}

    def legs_wrong(j: Optional[dict]) -> bool:
        return any(c["check"] == "legs" and c["level"] == "fail" for c in child_checks(j))

    def build(views: dict, desc: str, ref_png, key: str, what: str) -> tuple:
        """The model from the drawn views, checked against the clean picture it was built from (5.41.2): under
        BODY_FIT_MIN, or with its leg count still wrong after its own retry (5.66.0), built again from that picture
        alone and the better one kept. -> (job, files, glb path)."""
        # 5.66.2: a tail is drawn raised from the side and hanging from behind, and both were built: a second lump under
        # the Baroness's tail, a stub under the King's. The side picture shows the whole tail, so it shapes the model with
        # the front; the back picture paints and checks it. A bird's tail fan is the same from both
        side_tail = tail and body == "biped" and anchor_view == "front" and bool(views.get("left"))
        used = "the front and left pictures" if side_tail else "all the views"
        if side_tail and views.get("back"):
            notes.append("the back drawing paints and checks the model but does not shape it: the tail takes its shape from the "
                         "side drawing alone, so that it is not built twice")
        kw = dict(views=views, library=lib, route="single", shape_views=["left"] if side_tail else ["agree"],
                  wings="as_drawn",   # the clean front already has the wings spread; a second redraw folded them
                  description=desc, expected_legs=p.get("expected_legs"), seed=seed, name=f"{nm}_{key}",
                  game_faces=p["game_faces"], texture=p["texture"], texture_size=p["texture_size"],
                  keep_detail=False, refiner=p.get("refiner_arg") or "auto", qa=p.get("qa", True),
                  texture_model=p.get("texture_model_arg") or "auto", part_check=False, check_views=False,
                  expected_parts=x_parts or None, other_ground_contacts=p.get("other_ground_contacts"),
                  fix_pose=False, **__import__("mesh3d").quality_kw(p))
        _, bj = run(key, "generate_3d_model", f"the {what}", **kw)
        bf = dict(bj.get("files") or {})
        glb = S._url_to_path(bf["glb"])
        # 5.66.1: with a side picture as the anchor, the front is compared as well (EL-RHINO: the second build matched
        # the side better, 0.84 against 0.72, with its head turned)
        front_png = png_of(S._get(views["front"]) or {}) if anchor_view != "front" and views.get("front") else None

        def both(g, side_fit):
            ff = body_fit(g, front_png, "front") if front_png and side_fit is not None else None
            return side_fit if ff is None else (side_fit + ff) / 2
        # what the anchor picture cannot show is not left to the shape model: the front of a four-legged animal (its
        # face and both horns), the side of an upright one with a tail
        second = ["front"] if anchor_view != "front" and views.get("front") else \
            ["left"] if tail and anchor_view == "front" and views.get("left") else ["none"]
        alone = "the clean picture alone" if second == ["none"] else f"the clean {anchor_view} and {second[0]} pictures"
        fit = body_fit(glb, ref_png, anchor_view)
        poor, bad_legs = fit is not None and fit < BODY_FIT_MIN, legs_wrong(bj)
        if poor or bad_legs:
            S._update(jid, progress=(f"the {what} matches the clean picture only {fit:.2f}" if poor else
                                     f"the {what} has the wrong number of legs")
                      + f": building it again from {alone}")
            bj2, b2, fit2 = None, {}, None
            try:
                _, bj2 = run(f"{key}_2", "generate_3d_model", f"the {what} again, from {alone}",
                             **dict(kw, shape_views=second, seed=seed + 1, name=f"{nm}_{key}2"))
                b2 = dict(bj2.get("files") or {})
                fit2 = body_fit(S._url_to_path(b2["glb"]), ref_png, anchor_view) if b2.get("glb") else None
            except RuntimeError as exc:
                bj2 = None
                notes.append(f"the second {what} build failed ({str(exc)[:120]})")
            if bad_legs:
                # the legs decide; a second build that lost the picture's outline is no better
                ok2 = bool(b2.get("glb")) and not legs_wrong(bj2) and (fit2 is None or poor or fit2 >= BODY_FIT_MIN)
                if ok2:
                    notes.append(f"the first {what} had the wrong number of legs (built from {used}): built "
                                 f"again from {alone}, and that one is used")
                    bj, bf, glb = bj2, b2, S._url_to_path(b2["glb"])
                elif bj2 is not None:
                    notes.append(f"the {what} has the wrong number of legs, and a second build from {alone} "
                                 "was no better: the first is kept")
            elif fit2 is not None and both(S._url_to_path(b2["glb"]), fit2) > both(glb, fit) and not legs_wrong(bj2):
                notes.append(f"the first {what} matched the clean picture's outline only {fit:.2f} (built from {used}"
                             f"): built again from {alone}, {fit2:.2f}, and that one is used")
                bj, bf, glb = bj2, b2, S._url_to_path(b2["glb"])
            elif fit2 is not None:
                notes.append(f"the {what} matches the clean picture's outline only {fit:.2f}; a second build from {alone} "
                             f"matched {fit2:.2f}, so the first is kept: check its shape")
        elif fit is not None:
            notes.append(f"{what}: matches the clean picture's outline {fit:.2f}")
        return bj, bf, glb

    bjob, bfiles, body_glb = build(views, body_desc, b_png, "body", "body" if assembly != "merged" else "model")
    if assembly == "merged":
        # one model, the items on: done (the body's own review views and files are the model's)
        files.update({k: v for k, v in bfiles.items() if k not in files})
        files["glb"] = bfiles.get("glb")
        notes = ["merged: one model built from the clean reference picture with the items on (assembly=\"kit\" builds "
                 "the items as separate parts)"] + notes + \
                [f"model: {n}" for n in (bjob.get("notes") or []) if not str(n).startswith("views given")]
        S._update(jid, status="done", finished=S.now(), progress=None, files=files, notes=notes, prod=prod,
                  warning=bjob.get("warning"), model=bjob.get("model"), **verdict_of(checks + child_checks(bjob)))
        log.info("job %s done: parts route, merged model %s", jid, prod.get("body"))
        return
    notes += [f"body: {n}" for n in (bjob.get("notes") or []) if not str(n).startswith("views given")]
    # 6. eyewear on the face (glasses.py, procedural); what it can't build becomes a prop like the others
    out_glb = Path(body_glb).with_name(Path(body_glb).stem.replace("_body", "") + "_parts.glb")
    import shutil
    shutil.copyfile(body_glb, out_glb)
    eyewear = [it for it in items if it["kind"] == "eyewear"]
    eyewear_built: list = []
    if eyewear and a_png:
        try:
            import glasses
            front_ref = a_png
            if anchor_view != "front" and views.get("front"):
                cj, front_ref = edit("eyewear_ref", "putting the eyewear back on the front view",
                                     WEAR_BACK.format(items=_join([e["name"] for e in eyewear]),
                                                      them="them" if len(eyewear) > 1 else "it"),
                                     [views["front"], sheet], seed + 13)
            r = glasses.build_eyewear(out_glb, front_ref, description=description, clean_body=True)
            if r.get("parts"):
                eyewear_built = list(r.get("kinds") or [])
            if r.get("note"):
                notes.append(r["note"])
            elif r.get("skipped"):
                notes.append(f"glasses.py built no eyewear ({r['skipped']}): it is built as a prop instead")
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s: eyewear failed: %s", jid, exc)
    def _covered(it) -> bool:
        n = it["name"]
        kinds = " ".join(eyewear_built)
        return bool(kinds) and (("monocle" in n and "monocle" in kinds) or
                                ("monocle" not in n and re.search(r"glasses|goggles|spectacles", n) and
                                 re.search(r"glasses|goggles", kinds)))
    # 7. the props: each drawn on its own (from picture A, then the sheet, then a crop of picture A) and built small
    props = [it for it in items if it["kind"] == "prop" or (it["kind"] == "eyewear" and not _covered(it))]
    boxes = prop_boxes(a_png, [it["name"] for it in props], llm,
                       counts={it["name"]: 1 + len(it.get("also") or []) for it in props},
                       view=anchor_view) if (props and a_png) else {}
    built = []
    unbuilt_pics = {}
    for k, it in enumerate(props):
        name = it["name"]
        tag = re.sub(r"[^a-z0-9]+", "_", name)[:30].strip("_") or f"prop{k}"
        cj, ppng = edit(f"prop_{tag}", f"drawing the {name} on its own (FLUX Klein)",
                        KEEP_ONLY.format(prop=f"the {name}", where="picture"), [a_cj], seed + 31 * (k + 1))
        ok = prop_only(ppng, name, llm) if ppng else False
        if ok is False:
            cj, ppng = edit(f"prop_{tag}_2", f"drawing the {name} on its own, from the sheet",
                            KEEP_ONLY.format(prop=f"the {name}", where="character sheet"), [sheet],
                            seed + 31 * (k + 1) + 5)
            ok = prop_only(ppng, name, llm) if ppng else False
        if ok is False and boxes.get(name) and a_png:
            crop = _crop_ref(a_png, boxes[name], f"{nm}_{tag}")     # the item close up: little character left
            if crop:
                cj, ppng = edit(f"prop_{tag}_3", f"drawing the {name} on its own, from a close-up",
                                KEEP_ONLY.format(prop=f"the {name}", where="picture"), [crop],
                                seed + 31 * (k + 1) + 9)
                ok = prop_only(ppng, name, llm) if ppng else False
        if ok is False:
            notes.append(f"the {name} could not be drawn on its own (the picture model kept drawing the character): "
                         "it was left off")
            checks.append(failed("prop_missing", "fail", f"the {name} was left off"))
            continue
        files[f"prop_{tag}_png"] = (S._get(cj).get("files") or {}).get("png")
        S._update(jid, progress=f"building the {name} ({k + 1} of {len(props)})")
        prop_kw = dict(image=cj, library=lib, route="single", description=f"a {name}, a single object",
                       expected_legs=0, seed=seed, name=f"{nm}_{tag}", game_faces=PROP_FACES, texture=p["texture"],
                       texture_size=1024, keep_detail=False,
                       detail="512",   # Capo's sack ran the GPU out of memory twice at 1024; 2000 triangles need no more
                       refiner="none", qa=False, part_check=False, leg_retry=False,
                       texture_model=p.get("texture_model_arg") or "auto", **__import__("mesh3d").quality_kw(p))
        try:
            _, pjob = run(f"mesh_{tag}", "generate_3d_model", f"the {name}", **prop_kw)
        except RuntimeError as exc:
            pjob = None
            if "out of memory" in str(exc):
                # 5.41.5: another seed, as the error itself advises (Capo's candy sack, at 512 already, ran out of
                # memory in 5.41.2 and 5.41.4; a different shape of the same sack may fit). 5.41.7: same texture
                # size (5.41.5 asked for 512, which the tool refuses, and that failed Capo's whole build)
                try:
                    _, pjob = run(f"mesh_{tag}_2", "generate_3d_model", f"the {name}, again with another seed",
                                  **dict(prop_kw, seed=seed + 1000))
                    notes.append(f"the {name} ran the GPU out of memory: built again with another seed")
                except Exception as exc2:  # noqa: BLE001 - any failure here leaves the prop off, never the job
                    exc = exc2
            if pjob is None:
                notes.append(f"the {name} failed to build ({str(exc)[:160]}): it was left off")
                checks.append(failed("prop_missing", "fail", f"the {name} was left off"))
                if ppng:     # its colours still claim its place in the picture, near where it hangs (placefit)
                    unbuilt_pics[name] = {"picture": ppng, "attach": [it["attach"]] + list(it.get("also") or [])}
                continue
        pglb = S._url_to_path((pjob.get("files") or {})["glb"])
        files[f"glb_prop_{tag}"] = (pjob.get("files") or {})["glb"]
        box, bb = boxes.get(name), boxes.get("_body")
        rel = rel_w = None
        if box and bb and bb[3] - bb[1] > 0.05:
            rel = (box[3] - box[1]) / (bb[3] - bb[1])
        if box and bb and bb[2] - bb[0] > 0.05:
            rel_w = (box[2] - box[0]) / (bb[2] - bb[0])        # 5.45.8: caps the scale (attach._cap_scale)
        for j, at in enumerate([it["attach"]] + list(it.get("also") or [])):
            built.append({"glb": str(pglb), "name": tag if j == 0 else f"{tag}_{j + 1}", "attach": at,
                          "rel_height": rel, "rel_width": rel_w, "label": name, "picture": ppng,     # its colours, for placefit
                          "kind": ("hat" if at == "head_top" else "face" if at == "face_front"
                                   else "held" if at.startswith("hand")
                                   else "back" if at.startswith("back") else "worn_side")})
    parts_info = {"body": "body", "plan": plan, "props": [], "boxes": boxes}   # boxes: to trace a placement
    if built:
        S._update(jid, progress="attaching the props")
        try:
            # 5.41.0: placed by the rules, then checked against picture A (measured, and by the vision model) and
            # corrected, up to placefit.TRIES times (placefit.py)
            import placefit
            r = placefit.assemble_checked(
                str(out_glb), built, str(out_glb), body, a_png=a_png, b_png=b_png if b_png != a_png else None,
                boxes=boxes, view=anchor_view, llm=llm, render=_render_view,
                labels={b["name"]: b["label"] for b in built}, unbuilt_pictures=unbuilt_pics,
                progress=lambda msg: S._update(jid, progress=msg))
            notes += [n for n in (r.get("notes") or []) if not str(n).startswith("point ")]
            parts_info["props"] = r.get("placed") or []
            for sk in r.get("skipped") or []:
                notes.append(f"not attached: {sk}")
                checks.append(failed("prop_missing", "fail", f"not attached: {sk}"))
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s: assembly failed: %s", jid, exc)
            notes.append(f"the props could not be attached ({str(exc)[:120]}); they are in the glb_prop_* files")
            checks.append(failed("prop_missing", "fail", "the props could not be attached"))
    S._update(jid, progress="drawing the review views of the assembled model")
    try:                                          # the body's own review saw it without its props: draw them all
        import shutil
        import tempfile
        work = Path(tempfile.mkdtemp(prefix="parts_"))
        rv = S.mesh_tools.review_renders(out_glb, work / "review", work / "review_tiles")
        rsheet = out_glb.with_name(out_glb.stem + "_review.png")
        shutil.copyfile(rv["sheet"], rsheet)
        files["review_png"] = S._url(rsheet)
        ang = S.mesh_tools.angles_sheet(out_glb, work, out_glb.with_name(out_glb.stem + "_angles.png"))
        if ang:
            files["angles_png"] = S._url(ang)
        shutil.rmtree(work, ignore_errors=True)
    except Exception as exc:  # noqa: BLE001
        log.warning("job %s: review views of the assembled model failed: %s", jid, exc)
    pj = out_glb.with_suffix(".parts.json")
    pj.write_text(json.dumps(parts_info, indent=1))
    files["glb"] = S._url(out_glb)
    files["glb_body"] = bfiles.get("glb")
    files["parts_json"] = S._url(pj)
    for k in ("glb_hi3d", "review_png", "angles_png", "views_png"):
        if bfiles.get(k):
            files[f"body_{k}"] = bfiles[k]
    if assembly == "both" and a_png:
        try:
            S._update(jid, progress="drawing the views with the items on, for the merged model")
            aviews = draw_views(a_cj, a_png, [], [], pre="m_")
            mjob, mfiles, mglb = build(aviews, description, a_png, "merged", "merged model")
            files["glb_merged"] = mfiles.get("glb")
            notes.append(f"glb_merged was checked on its own: {mjob.get('verdict') or 'no verdict'} (this job's verdict "
                         "is the kit's)")
            if mfiles.get("review_png"):
                files["merged_review_png"] = mfiles["review_png"]
        except Exception as exc:  # noqa: BLE001 - the kit is already done: the merged model is extra
            log.warning("job %s: merged model failed: %s", jid, exc)
            notes.append(f"the merged model failed ({str(exc)[:120]}); the kit is complete")
    notes = [f"parts route: {len(built)} prop(s) built separately and attached ("
             + ", ".join(f"{b['name']} at {b['attach']}" for b in built) + ")" if built else
             "parts route: no props to build separately"] + \
            ([f"eyewear built on the body: {', '.join(eyewear_built)}"] if eyewear_built else []) + \
            removed_note + notes
    S._update(jid, status="done", finished=S.now(), progress=None, files=files, notes=notes, prod=prod,
              warning=bjob.get("warning"), model=bjob.get("model"), **verdict_of(checks + child_checks(bjob)))
    log.info("job %s done: parts route, body %s, %d prop(s)", jid, prod.get("body"), len(built))


def register(server) -> None:
    global S
    S = server
    S.LOCAL_RUNNERS["mesh3d_parts"] = run_parts
    S.RUN_TIMEOUTS["mesh3d_parts"] = 6 * 3600
