"""5.66.1: the 3D faults of 5.66.0: tails lost on upright characters, side views drawn as the back of four-legged animals,
counts the model check got wrong, one held item in both hands, crouching animals drawn standing, round rims cut away."""
import os
import sys
import tempfile
import types
from pathlib import Path

os.environ.setdefault("STATE_DIR", tempfile.mkdtemp())
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "build"))
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import mesh3d as M  # noqa: E402
import parts3d as P  # noqa: E402
import qa3d as Q  # noqa: E402
import sheetviews as V  # noqa: E402
import texproject as T  # noqa: E402

tmp = Path(tempfile.mkdtemp())
ok = 0


def check(c, msg):
    global ok
    assert c, msg
    ok += 1


def draw(name, *shapes, size=512, bg="white"):
    im = Image.new("RGB", (size, size), bg)
    d = ImageDraw.Draw(im)
    for kind, box, col in shapes:
        getattr(d, kind)(box, fill=col)
    f = tmp / f"{name}.png"
    im.save(f)
    return str(f)


# ------------------------------------------------------------------ words
check(P.has_tail("an upright raccoon, one ringed tail") and P.has_tail("a fox", {"tails": 1}), "a tail that is asked for")
check(not P.has_tail("Randy, a mechanic") and not P.has_tail("a cat with a tail", {"tails": 0})
      and not P.has_tail("a butler in a tailcoat") and not P.has_tail("a bear without a tail"), "no tail")
check(P.drawn_pose("a grandma rabbit crouched on four legs") == "crouched" and P.drawn_pose("a cat, sitting") == "sitting",
      "the drawn pose")
check(P.drawn_pose("a bear standing on four legs") is None and P.drawn_pose("a man, a hat sits on his head") is None, "standing")
pin = {"name": "wooden rolling pin", "attach": "hand_right", "also": ["hand_left"]}
text, n = P.hands_text([pin], "holds wooden rolling pin")
check(n == {"wooden rolling pin": 1} and "left hand (on the right of the picture) is empty" in text
      and "only one wooden rolling pin" in text, text)
text, n = P.hands_text([dict(pin, name="pistol")], "a cowboy with two pistols")
check(n == {"pistol": 2} and "empty" not in text, text)
check(P.hands_text([{"name": "hat", "attach": "head_top"}], "") == ("", {}), "nothing held")

# ------------------------------------------------------------------ the drawings against each other
BODY = [("ellipse", (170, 40, 342, 200), "brown"), ("rectangle", (190, 180, 322, 440), "brown"),
        ("rectangle", (190, 430, 236, 490), "black"), ("rectangle", (276, 430, 322, 490), "black")]
front = draw("front", *BODY)
back = draw("back", *BODY, ("ellipse", (300, 330, 400, 480), "gray"))
beside = draw("beside", *BODY, ("ellipse", (90, 300, 200, 420), "gray"))
kept, out, notes = T.shape_view_check({"front": front, "back": back}, "front", ["back"])
check(kept == [] and "back" in out, "without a tail an extra part is a conflict, as before")
kept, out, notes = T.shape_view_check({"front": front, "back": back}, "front", ["back"], tail=True)
check(kept == ["back"] and not out and "tail" in notes[0], (kept, out, notes))
other = draw("other", *BODY, ("ellipse", (90, 340, 200, 480), "gray"))
kept, out, _ = T.shape_view_check({"front": beside, "back": other}, "front", ["back"], tail=True)
check(kept == [], "a tail beside the body in front and behind it at the back is still built twice: left out")
horned = draw("horned", *BODY, ("ellipse", (60, 30, 180, 110), "white"), ("ellipse", (60, 30, 175, 105), "tan"))
kept, out, _ = T.shape_view_check({"front": horned, "back": front, "left": front}, "left", ["front", "back"])
check(kept == ["back"], "5.38.6, unchanged without keep_front")
kept, out, _ = T.shape_view_check({"front": horned, "back": front, "left": front}, "left", ["front", "back"], keep_front=True)
check(kept == ["front"] and list(out) == ["back"], (kept, out))

flank = [("ellipse", (90, 180, 420, 340), "brown"), ("ellipse", (30, 130, 150, 260), "brown"),
         ("rectangle", (130, 300, 170, 440), "brown"), ("rectangle", (350, 300, 390, 440), "brown")]
left = draw("left", *flank)
rump = draw("rump", ("ellipse", (170, 120, 342, 340), "brown"), ("rectangle", (185, 300, 225, 440), "brown"),
            ("rectangle", (287, 300, 327, 440), "brown"))
M._img_part = lambda *a, **k: {}
check(P.side_on(left, left, None) is True, "the side picture again is a side view, without asking")
turned = str(tmp / "turned.png")
Image.open(left).transpose(Image.FLIP_LEFT_RIGHT).save(turned)
check(P.side_on(left, turned, None) is True, "and so is one that faces the other way")
check(P.side_on(left, rump, None) is None, "a real back view is not called a side view by its outline")
check(P.side_on(left, rump, lambda *a: {"head": "left"}) is True and P.side_on(left, rump, lambda *a: {"head": "away"}) is False,
      "then the vision model is asked")

# ------------------------------------------------------------------ the parts route, stand-in children
jobs, seen = {}, []
ANSWER = {}
KEYS = {"head": "Which way does", "tail": "Can you see its tail", "count": "How many of these", "added": "what was ADDED",
        "same": "same character"}


def llm(system, content, *a, **k):
    text = content[-1]["text"]
    if system == P.PLAN_SYSTEM:
        return PLAN
    for key, words in KEYS.items():
        if words in text:
            q = ANSWER.get(key)
            return {key: q.pop(0)} if q else {}
    return {}


def run_child(client, cid, label):
    j = jobs[cid]
    seen.append(j["kw"])
    nm = j["kw"]["name"]
    if j["tool"] == "edit_image":
        j["files"] = {"png": rump if "view_back" in nm else front if "view_front" in nm else left}
    else:
        f = tmp / f"{nm}.glb"
        trimesh.creation.box((0.5, 1, 0.3)).export(f)
        j.update(files={"glb": str(f)}, notes=[], **M.verdict_of([]))
    j["status"] = "done"
    return j


def create_child(parent, j):
    cid = f"c{len(jobs)}"
    jobs[cid] = {"id": cid, "status": "queued", "files": {}, **j}
    return cid


P.S = types.SimpleNamespace(
    _get=jobs.get, _update=lambda j, **k: jobs[j].update(k), now=lambda: "now", create_child=create_child,
    capture_job=lambda tool, **kw: {"tool": tool, "kw": kw}, run_child=run_child, JobCancelled=RuntimeError,
    PROMPT_LLM_URL="x", _url_to_path=lambda u: Path(u), _url=str)
P._llm = lambda: llm
FITS = {}
P.body_fit = lambda glb, png, view: FITS.get((Path(glb).stem.split("_")[-1], view))


def build(pid, plan_, answers=None, **params):
    global PLAN
    PLAN = plan_
    ANSWER.clear()
    ANSWER.update({k: list(v) for k, v in (answers or {}).items()})
    seen.clear()
    jobs[pid] = {"id": pid, "status": "queued", "library": "game", "name": pid, "params": {
        "sheet_ref": "upload:strip.png", "sheet_path": "s", "views_path": front, "seed": 1, "game_faces": 20000,
        "texture": True, "texture_size": 1024, "qa": True, "assembly": "merged", **params}}
    P.run_parts(None, pid)
    return jobs[pid], {k["name"][len(pid) + 1:]: k for k in seen}


king = dict(description="an upright raccoon king, two arms, one ringed tail", expected_legs=2, expected_parts={"tails": 1})
two = {"body": "biped", "items": []}
j, c = build("king", two, **king)
check("draw the whole tail" in c["view_left"]["prompt"] and "draw the whole tail" in c["view_back"]["prompt"]
      and "Draw nothing the first image does not show" not in c["view_left"]["prompt"], c["view_left"]["prompt"])
check("view_left_2" not in c and j["verdict"] == "pass", j["failed_checks"])
j, c = build("king2", two, {"tail": [False, True, True]}, **king)
check("its tail must be visible" in c["view_left_2"]["prompt"] and c["body"]["views"]["left"] == j["prod"]["view_left_2"]
      and j["verdict"] == "pass", list(c))
j, c = build("king3", two, {"tail": [False, False, True]}, **king)
check(j["verdict"] == "needs_review" and "tail" in j["failed_checks"][0]["what"], j["failed_checks"])
j, c = build("randy", two, description="Randy, a mechanic, two arms", expected_legs=2)
check("tail" not in c["view_left"]["prompt"], "no tail for a man")
j, c = build("spur", two, {"added": [[], [], ["a dark spur on the heel"], []]}, description="Randy, a mechanic", expected_legs=2)
check("no a dark spur" in c["view_back_2"]["prompt"] and j["verdict"] == "pass", list(c))
FITS.update({("body", "front"): 0.6, ("body2", "front"): 0.8})
j, c = build("tailfit", two, **king)
check(c["body2"]["shape_views"] == ["left"], "a second build of a tailed character keeps the picture with the tail")
FITS.clear()

cook = {"body": "biped", "items": [dict(pin)]}
j, c = build("cook", cook, {"count": [2, 1]}, description="an upright cook, holds wooden rolling pin", expected_legs=2)
check("exactly 1 wooden rolling pin, not 2" in c["ref_a_2"]["prompt"] and c["body"]["views"]["front"] == j["prod"]["ref_a_2"]
      and j["verdict"] == "pass", (list(c), j["failed_checks"]))
check("hands open" not in c["ref_a"]["prompt"] and "is empty and open" in c["ref_a"]["prompt"], c["ref_a"]["prompt"])

quad = {"body": "quadruped", "animal": "bison", "items": []}
bison = dict(description="a bison on four legs, one tail, two horns", expected_legs=4, expected_parts={"tails": 1, "horns": 2})
j, c = build("bison", quad, {"head": ["left", "away"]}, **bison)
check("side view" in c["view_back_2"]["prompt"] and c["body"]["views"]["back"] == j["prod"]["view_back_2"], list(c))
j, c = build("bison2", quad, {"head": ["left", "right"]}, **bison)
check("back" not in c["body"]["views"] and "front" in c["body"]["views"] and j["verdict"] == "needs_review", c["body"]["views"])
FITS.update({("body", "left"): 0.71, ("body2", "left"): 0.84, ("body", "front"): 0.9, ("body2", "front"): 0.6})
j, c = build("rhino", quad, **bison)
check(c["body2"]["shape_views"] == ["front"] and j["files"]["glb"].endswith("_body.glb"),
      "a better side with a worse front is not a better model")
FITS.clear()
j, c = build("rabbit", quad, description="a rabbit crouched on four legs, small tail", expected_legs=4)
check("crouched on all fours" in c["ref_a"]["prompt"] and "walking" not in c["ref_a"]["prompt"]
      and "crouched" in c["view_front"]["prompt"], c["ref_a"]["prompt"])

# ------------------------------------------------------------------ the model check
tiles = []
for n in Q._VIEW_DIRS:
    tiles.append((n, Path(draw("t_" + n, ("ellipse", (100, 100, 400, 400), "brown"), size=512))))


def vision(counts, parts=None, doubled=None, items=None):
    def ask(system, content, *a, **k):
        text = content[-1]["text"]
        if "Look only for its" in text:
            for k_, v in (parts or {}).items():
                if f"Look only for its {k_}." in text:
                    return {"n": v, "view": "back", "where": "x"}
            return {}
        if "\"items\"" in text:
            return {"counts": {}, "unsure": [], "items": items or {}}
        if "\"problems\"" in text:
            return {"counts": counts, "unsure": [], "problems": [], "changed": []}
        if "Picture A shows" in text:
            return doubled or {"left": 1, "right": 1, "one_on_each_side": "no", "total": 1}
        return {}
    return ask


def review(ask, **k):
    return Q.review(tiles, tiles[0][1], llm=ask, checks=("doubled", "parts"), **k)


base = {"heads": 1, "faces": 1}
mole = dict(description="a mole on four legs, one tail", expected_legs=4, expected_parts={"tails": 1})
r = review(vision({**base, "legs": 2, "arms": 2, "tails": 1}, {"tails": 1}), **mole)
check(r["counts_model"]["legs"] == 4 and r["counts_model"]["arms"] == 0 and r["verdict"] == "good", r["note"])
r = review(vision({**base, "legs": 4, "arms": 2, "tails": 1}, {"tails": 1}), **mole)
check(r["verdict"] == "bad", "a second pair of paws besides four legs is still a fault")
raccoon = dict(description="an upright raccoon, two arms, one ringed tail, pink hair curlers", expected_legs=2,
               expected_parts={"tails": 1, "arms": 2, "held_props": ["rolling pin"]})
seen_ok = {**base, "legs": 2, "arms": 2, "tails": 1, "rolling pin": 1, "hair curlers": 1}
r = review(vision(seen_ok, {"tails": 0}), **raccoon)
check(r["verdict"] == "bad" and "0 tails where the expected has 1" in r["note"], r["note"])
check(M._structural(r), "and a rebuild is worth it")
r = review(vision(seen_ok, {"tails": "unsure"}), **raccoon)
check(r["verdict"] == "bad" and "missing" in r["note"], "a tail that cannot be found is missing, not passed over")
r = review(vision(seen_ok, {"tails": 1}), **raccoon)
check(r["verdict"] == "good", r["note"])
r = review(vision({**seen_ok, "hair curlers": 4}, {"tails": 1}, items={"hair curlers": 1}), **raccoon)
check(r["verdict"] == "unsure" and not M._structural(r) and "4 hair curlers" in r["note"], r["note"])
r = review(vision({**seen_ok, "rolling pin": 2}, {"tails": 1}), **raccoon)
check(r["verdict"] == "bad", "an item the caller asked for by name still counts")
both = {"left": 1, "right": 1, "one_on_each_side": "yes", "total": 2}
r = review(vision(seen_ok, {"tails": 1, "rolling pin": 1}, doubled=both), **dict(raccoon, expected_parts={
    "tails": 0, "arms": 2, "held_props": ["rolling pin"]}, description="a cook, two arms"))
check(not any(x["part"] == "rolling pin" for x in r["problems"]), "one pin seen from both sides is one pin")
r = review(vision({**base, "legs": 4, "horns": 2}, {"horns": 3}), description="a bison on four legs, two horns",
           expected_legs=4, expected_parts={"horns": 2})
check(r["verdict"] == "bad" and "3 horns" in r["note"], r["note"])

# ------------------------------------------------------------------ a round rim in the panel's own grey
grey = (199, 199, 203)
im = Image.new("RGB", (900, 900), grey)
d = ImageDraw.Draw(im)
d.ellipse((150, 150, 750, 750), fill=(130, 130, 135))
d.pieslice((150, 150, 750, 750), 285, 330, fill=(205, 205, 208))      # the lit part of the rim: the panel's colour
d.ellipse((210, 210, 690, 690), fill=(30, 80, 180))
a = np.asarray(im)
m = V._fill(V._mask(a, V._background(a)))
disc = V.round_outline(m)
truth = np.zeros(m.shape, bool)
yy, xx = np.mgrid[:900, :900]
truth = (xx - 450) ** 2 + (yy - 450) ** 2 <= 300 ** 2
iou = lambda p, q: (p & q).sum() / (p | q).sum()  # noqa: E731
check(iou(m, truth) < 0.99 and disc is not None and iou(disc, truth) > 0.99, "the whole disc is found")
ys, xs = np.nonzero(m)
out = V.frame_views({"front": (a, m, (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))}, tmp, "shield")
f = np.asarray(Image.open(out["front"]))
check(V._mask(f, V._background(f)).sum() > 0.985 * np.pi * (1024 / V.PAD / 2) ** 2, "and stands clear of its background")
check(V.round_outline(truth) is None, "a whole round outline is left as it was")
for name in (front, back, left, rump):
    check(V.round_outline(T._drawing_mask(np.asarray(Image.open(name)))) is None, f"{name} is not a round drawing")
print(f"check_5661_3d: {ok} checks passed")
