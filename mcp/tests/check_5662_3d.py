"""5.66.2: what 5.66.1 still built wrong: a tail built from two drawings that hold it differently, heads turned to the
viewer in the side picture, a crest beside the head, a rolling pin built twice; and a model check that let no model pass."""
import os
import sys
import tempfile
import types
from pathlib import Path

os.environ.setdefault("STATE_DIR", tempfile.mkdtemp())
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "build"))
import trimesh  # noqa: E402
from PIL import Image  # noqa: E402

import mesh3d as M  # noqa: E402
import parts3d as P  # noqa: E402
import qa3d as Q  # noqa: E402

tmp = Path(tempfile.mkdtemp())
ok = 0


def check(c, msg):
    global ok
    assert c, msg
    ok += 1


# ------------------------------------------------------------------ words
check(P.crest("a woodpecker, red crest, yellow hard hat") == "red crest" and P.crest("a punk rat with a mohawk") == "mohawk", "crest")
check(P.crest("a knight, a crest on his shield") is None and P.crest("a bear") is None, "a coat of arms is no crest")
check(P.far_side("a bison, two horns") == " and the far horn are" and P.far_side("a mole on four legs") == " is", "horns only when it has them")
check(P.far_side("a rabbit, two ears, two horns") == ", the far ear and the far horn are", P.far_side("a rabbit, two ears, two horns"))
known = "an upright raccoon, one ringed tail, brown candy sack tail"
check(P._asked_part("tail", known) and P._asked_part("purple oval-shaped tail", known) and P._asked_part("candy sack on the hip", known),
      "a part the character should have is not an added one")
check(not P._asked_part("second tail", known) and not P._asked_part("pouch on the left hip", known)
      and not P._asked_part("spur beside the tail", known), "but a second one, or something else near it, is")
check(P.serious("second tail on the hip") and not P.serious("pink bow on the slippers"), "serious")
pin = {"name": "wooden rolling pin", "attach": "hand_right", "also": ["hand_left"]}
check(P.hands_of([pin], "") == {"right": "wooden rolling pin"}, P.hands_of([pin], ""))

# ------------------------------------------------------------------ added parts are asked about twice
M._img_part = lambda *a, **k: {}


def says(added, new):
    return lambda s, c, *a, **k: {"added": added} if "what was ADDED" in c[-1]["text"] else {"new": new}


check(P.added_parts("a", "b", "back", says(["a pink bow on the waist"], True)) == ["pink bow on the waist"], "confirmed, without its article")
check(P.added_parts("a", "b", "back", says(["a pink bow on the waist"], False)) == [], "the sheet does show it")
check(P.added_parts("a", "b", "back", says(["a white tail", "second tail"], True), "a rabbit, one tail") == ["second tail"], "its own tail")

# ------------------------------------------------------------------ the parts route, stand-in children
jobs, seen, ANSWER, FITS = {}, [], {}, {}
KEYS = {"tail": "Can you see its tail", "count": "How many of these", "added": "what was ADDED", "new": "does NO drawing",
        "turned": "Is the head turned toward", "off_centre": "middle line of its head", "ahead": "held out in front of it",
        "there": "clearly see this on it", "gone": "put in exact side profile", "seen": "can be seen in this picture", "head": "Which way does", "arms": "no arms. Does", "same": "same character"}
PIC = str(tmp / "p.png")
_im = Image.new("RGB", (64, 64), "white")
_im.paste((90, 80, 70), (14, 10, 50, 58))
_im.save(PIC)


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
    if j["tool"] == "edit_image":
        j["files"] = {"png": PIC}
    else:
        f = tmp / f"{j['kw']['name']}.glb"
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
P.side_on = lambda *a: False
P.body_fit = lambda glb, png, view: FITS.get((Path(glb).stem.split("_")[-1], view))


def build(pid, plan_, answers=None, **params):
    global PLAN
    PLAN = plan_
    ANSWER.clear()
    ANSWER.update({k: list(v) for k, v in (answers or {}).items()})
    seen.clear()
    jobs[pid] = {"id": pid, "status": "queued", "library": "game", "name": pid, "params": {
        "sheet_ref": "upload:strip.png", "sheet_path": "s", "views_path": PIC, "seed": 1, "game_faces": 20000,
        "texture": True, "texture_size": 1024, "qa": True, "assembly": "merged", **params}}
    P.run_parts(None, pid)
    return jobs[pid], {k["name"][len(pid) + 1:]: k for k in seen}


cook = dict(description="an upright raccoon, two arms, one ringed tail, holds wooden rolling pin", expected_legs=2,
            expected_parts={"tails": 1})
held = {"body": "biped", "items": [dict(pin)]}
j, c = build("cook", held, **cook)
check(c["body"]["shape_views"] == ["left"] and "back" in c["body"]["views"], "the tail is shaped by one drawing, painted by both")
check(any("does not shape it" in n for n in j["notes"]), j["notes"])
check("level with the body" in c["view_left"]["prompt"] and "far side" in c["view_left"]["prompt"]
      and "far side" not in c["view_back"]["prompt"], c["view_left"]["prompt"])
j, c = build("cook2", held, {"ahead": [True, False]}, **cook)
check("not be ahead of the chest" in c["view_left_2"]["prompt"] and j["verdict"] == "pass", (list(c), j["failed_checks"]))
j, c = build("cook3", held, {"added": [["a bow on the waist"], ["a bow on the waist"]], "new": [True, True]}, **cook)
check("ref_a_2" in c and j["verdict"] == "pass" and any("bow on the waist" in n for n in j["notes"]), (j["failed_checks"], j["notes"]))
j, c = build("cook4", held, {"added": [["second tail"], ["second tail"]], "new": [True, True]}, **cook)
check(j["verdict"] == "needs_review", "a second tail in the picture is reported")
j, c = build("man", {"body": "biped", "items": []}, description="Randy, a mechanic", expected_legs=2)
check(c["body"]["shape_views"] == ["agree"], "no tail: as before")
FITS.update({("body", "front"): 0.6, ("body2", "front"): 0.8})
j, c = build("fit", held, **cook)
check(any("built from the front and left pictures" in n for n in j["notes"]), j["notes"])
FITS.clear()

quad = {"body": "quadruped", "animal": "bison", "items": [{"name": "lawn chair", "kind": "prop", "attach": "back_top"}]}
bison = dict(description="a bison on four legs, one tail, two horns", expected_legs=4, expected_parts={"tails": 1, "horns": 2})
j, c = build("bison", quad, {"turned": [False]}, **bison)
check("strict profile" in c["ref_a"]["prompt"] and "far horn" in c["ref_a"]["prompt"], list(c))
check("ref_a_head" in c and c["body"]["views"]["left"] == j["prod"]["ref_a_head"], "5.66.3: gone over whatever the check says")
check("lawn chair on its back can be seen" in c["view_front"]["prompt"], c["view_front"]["prompt"])
check(c["body"]["shape_views"] == ["agree"], "four legs keep all the drawings that agree")
j, c = build("bison2", quad, {"turned": [False]}, **bison)
check(c["body"]["views"]["left"] == j["prod"]["ref_a_head"] and c["ref_a_head"]["images"] == [j["prod"]["ref_a"]]
      and j["verdict"] == "pass", "a turned head is straightened in the picture, and that one is built")
j, c = build("bison3", quad, {"turned": [True]}, **bison)
check(j["verdict"] == "needs_review", "a head still turned afterwards is reported")
j, c = build("rabbit", quad, {"tail": [False, True]}, **bison)
check("tail must be visible at the rump" in c["ref_a_2"]["prompt"], list(c))

bird = {"body": "bird", "items": []}
wood = dict(description="a woodpecker on two legs, two wings, one tail, red crest, yellow hard hat", expected_legs=2)
j, c = build("wood", bird, {"off_centre": [True, False]}, **wood)
check("middle line of the head" in c["ref_a"]["prompt"] and c["body"]["views"]["front"] == j["prod"]["ref_a_crest"], list(c))
check(c["body"]["shape_views"] == ["agree"], "a bird's tail fan keeps the back drawing")

# ------------------------------------------------------------------ the model check
tiles = []
for n in Q._VIEW_DIRS:
    f = tmp / f"t_{n}.png"
    Image.new("RGB", (256, 256), "gray").save(f)
    tiles.append((n, f))


def vision(counts, changed=(), confirm=None, ears=2, fused="no", head="straight", drawn=None, asked=None):
    def ask(system, content, *a, **k):
        t = content[-1]["text"]
        if asked is not None:
            asked.append(t)
        if "Somebody checking" in t:
            return {"answer": confirm} if confirm else {}
        if "grown together" in t:
            return {"answer": fused, "view": "right"}
        if "look straight ahead" in t:
            return {"answer": head}
        if "Look only for its" in t:
            return {"n": ears if "its ears" in t else 1, "view": "back"}
        if "\"items\"" in t:
            return {"counts": drawn or {}, "unsure": [], "items": {}}
        if "\"problems\"" in t:
            return {"counts": counts, "unsure": [], "problems": [], "changed": list(changed)}
        if "Picture A shows" in t:
            return {"left": 1, "right": 1, "one_on_each_side": "no", "total": 1}
        return {}
    return ask


def review(ask, **k):
    return Q.review(tiles, tiles[0][1], llm=ask, checks=("doubled", "parts", "fused", "straight", "confirm"), **k)


mole = dict(description="a mole on four legs, one tail", expected_legs=4, expected_parts={"tails": 1})
four = {"heads": 1, "faces": 1, "legs": 4, "tails": 1, "arms": 0}
bigger = {"item": "arms", "what": "The arms are larger than in the drawing.", "view": "front"}
r = review(vision(four, [bigger]), **mole)
check(r["verdict"] == "good", r["note"])
tail = {"item": "tail", "what": "The tail lacks its tuft.", "view": "right"}
for answer, want in (("minor", "good"), ("wrong", "good"), ("fault", "unsure"), (None, "unsure")):
    r = review(vision(four, [tail], answer), **mole)
    check(r["verdict"] == want and ("looked at again" in r["note"]) == (want == "good"), (answer, r["note"]))
many = [{"item": i, "what": f"The {i} number {n} is wrong.", "view": "front"} for n, i in enumerate(["tail", "head", "face", "leg"] * 3)]
asked: list = []
review(vision(four, many, "minor", asked=asked), **mole)
check(sum("Somebody checking" in t for t in asked) <= Q.CONFIRM_MAX, "a limit on the extra questions")
r = review(vision(four, head="turned"), **mole)
check(r["verdict"] == "unsure" and "head is turned" in r["warning"] and not M._structural(r), r["note"])
r = review(vision({**four, "ears": 2}, ears=4, drawn={"ears": 2}), **mole)
check(r["verdict"] == "unsure" and "4 ears" in r["note"], r["note"])
r = review(vision({**four, "ears": 2}, ears=4, drawn={"ears": 2}), **dict(mole, expected_parts={"tails": 1, "ears": 2}))
check(r["verdict"] == "bad", "ears the caller asked for are a fail")
two = {"heads": 1, "faces": 1, "legs": 2, "tails": 1, "arms": 2, "rolling pin": 1}
cook = dict(description="an upright raccoon, two arms, one tail", expected_legs=2,
            expected_parts={"tails": 1, "arms": 2, "held_props": ["rolling pin"]})
check(review(vision(two), **cook)["verdict"] == "good", "one clean pin")
r = review(vision(two, fused="yes"), **cook)
check(r["verdict"] == "unsure" and "two grown together" in r["note"], r["note"])
print(f"check_5662_3d: {ok} checks passed")
