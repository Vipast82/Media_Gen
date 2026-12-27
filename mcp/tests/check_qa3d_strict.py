"""Check of the strict model review (mcp/build/qa3d.py, audit finding B9) with a scripted vision model: no GPU, no
vision server. Run:  python mcp/tests/check_qa3d_strict.py [--all]
Needs Pillow and numpy. The review renders and drawings of the 27 audited builds are read from QP (default
/home/claude/qp: tiles/<ASSET>/<view>.png, data/png/<ASSET>__views_png.png); the head close-ups are written to
QP/qafix/<ASSET>/. Without that folder the picture checks are skipped and the logic checks run on plain tiles.
--all cuts the head close-ups of every asset under QP/tiles (one contact sheet per asset in QP/qafix/sheets)."""
import base64
import io
import os
import re
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "mcp" / "build"))
import qa3d as Q  # noqa: E402
from PIL import Image  # noqa: E402

QP = Path(os.environ.get("QP", "/home/claude/qp"))
OUT = QP / "qafix"
tmp = Path(tempfile.mkdtemp(prefix="mg_qa3d_"))
fails = []
VIEWS16 = ["front", "front-left", "left", "back-left", "back", "back-right", "right", "front-right",
           "low-front-left", "low-front-right", "low-back-left", "low-back-right", "top", "bottom",
           "ground-left", "ground-right"]


def check(cond, what):
    print(("ok   " if cond else "FAIL ") + what)
    if not cond:
        fails.append(what)


def stand_in(view: str, size: int) -> "Image.Image":
    """Without the audited tiles: a plain four-legged outline on the render grey, so the head finder has a head to
    cut out (on blank grey tiles the eye question was never asked and these checks failed)."""
    from PIL import ImageDraw
    im = Image.new("RGB", (size, size), (192, 194, 198))
    d = ImageDraw.Draw(im)
    k, ink = size / 768, (120, 80, 50)
    if view in ("left", "right", "ground-left", "ground-right", "back-left", "back-right"):
        head_x = 600 if view in ("right", "ground-right", "back-left") else 168
        d.ellipse([200 * k, 330 * k, 568 * k, 500 * k], fill=ink)                      # body
        for x in (230, 300, 470, 530):
            d.rectangle([x * k, 480 * k, (x + 30) * k, 620 * k], fill=ink)             # legs
        d.ellipse([(head_x - 75) * k, 230 * k, (head_x + 75) * k, 380 * k], fill=ink)  # head, up at one end
    else:
        d.ellipse([234 * k, 330 * k, 534 * k, 560 * k], fill=ink)
        d.ellipse([309 * k, 200 * k, 459 * k, 350 * k], fill=ink)
        for x in (270, 470):
            d.rectangle([x * k, 540 * k, (x + 30) * k, 640 * k], fill=ink)
    return im


def tiles_of(asset: str, size: int = 768) -> list:
    """The 16 review views of an audited build at the size the server renders them (768 px), or grey stand-ins."""
    d = tmp / f"tiles_{asset}_{size}"
    d.mkdir(exist_ok=True)
    out = []
    for v in VIEWS16:
        src = QP / "tiles" / asset / f"{v}.png"
        p = d / f"{v}.png"
        if not p.is_file():
            if src.is_file():
                Image.open(src).convert("RGB").resize((size, size), Image.LANCZOS).save(p)
            else:
                stand_in(v, size).save(p)
        out.append((v, p))
    return out


# ---------------------------------------------------------------- the scripted vision model
PARTS0 = {"heads": 1, "faces": 1, "tails": 1, "legs": 4, "stubs": 0, "arms": 0, "horns": 0, "wings": 0, "ears": 2}
EYES_OK = {"eyes": 2, "left_side": 1, "right_side": 1, "same_size": "yes", "same_height": "yes", "extra_eye": "no",
           "chrome": "no", "pupils_match": "yes", "blurry": "no", "where": ""}


def clean_script() -> dict:
    return {"drawing": {"counts": dict(PARTS0), "unsure": [], "items": {"briefcase": 1}},
            "group": lambda views: {"counts": dict(PARTS0, briefcase=1), "seen_in": {"briefcase": views[0]},
                                    "unsure": [], "problems": [], "changed": []},
            "second_face": {"answer": "no", "where": "", "view": ""},
            "doubled": {"tail": {"left": 1, "right": 1, "one_on_each_side": "no", "total": 1, "note": ""},
                        "briefcase": {"left": 1, "right": 0, "one_on_each_side": "no", "total": 1, "note": ""}},
            "eyes": dict(EYES_OK),
            "invented": {v: {"answer": "no", "what": "", "where": ""} for v in ("left", "right", "back")}}


class Fake:
    """Stands in for producer._llm_json(system, content, max_tokens, temperature): tells the question from its
    text and answers from the script. A script value may be a dict, a function of the views or item, or an
    Exception to raise."""

    def __init__(self, script: dict):
        self.script = script
        self.calls = []                            # (kind, about, number of images, sizes of the images, text)

    def __call__(self, system, content, max_tokens, temperature):
        text = [c["text"] for c in content if c.get("type") == "text"][-1]
        sizes = []
        for c in content:
            if c.get("type") == "image_url":
                raw = base64.b64decode(c["image_url"]["url"].split(",", 1)[1])
                sizes.append(Image.open(io.BytesIO(raw)).size)
        if "Count its parts ONCE" in text:
            kind, about = "drawing", None
        elif "The images show ONE 3D model of" in text:
            kind = "group"
            about = re.search(r"seen from these views: (.+?)\. Count", text).group(1).split(", ")
        elif "SECOND face" in text:
            kind, about = "second_face", None
        elif "exactly ONE of each of these" in text:
            kind = "doubled_many"
            about = re.search(r"each of these: (.+?)\. For each", text).group(1).split(", ")
        elif "The concept drawing has exactly ONE" in text:
            kind, about = "doubled", re.search(r"exactly ONE (.+?)\. How many", text).group(1)
        elif "Look only at the model's eyes" in text:
            kind, about = "eyes", None
        elif "painted copy of a prop or body part" in text:
            kind, about = "invented", re.search(r"3D model seen from the ([a-z-]+)\.", text).group(1)
        elif "grows out of the rump" in text:                   # 5.67.1
            kind, about = "tail", None
        elif "Look only for its" in text:                       # 5.66.1: a part on its own; no answer unless scripted
            kind, about = "part", re.search(r"Look only for its (.+?)\.", text).group(1)
        elif "grown together" in text or "look straight ahead" in text or "Somebody checking" in text:
            kind, about = ("fused" if "grown together" in text else "straight" if "straight ahead" in text else   # 5.66.2
                           "confirm"), None
        else:
            raise AssertionError("unknown question: " + text[:120])
        self.calls.append((kind, about, len(sizes), sizes, text))
        ans = self.script.get("doubled" if kind == "doubled_many" else kind)
        if isinstance(ans, Exception):
            raise ans
        if kind == "group":
            ans = ans(about) if callable(ans) else ans
        elif kind == "doubled":
            ans = ans.get(about)
            if ans is None:
                raise RuntimeError("no scripted answer for " + str(about))
        elif kind == "doubled_many":
            ans = {it: ans[it] for it in about if it in ans}
        elif kind == "invented":
            ans = ans[about]
        elif kind == "part":
            ans = (ans or {}).get(about) or {}
        if isinstance(ans, Exception):
            raise ans
        return ans


DESC = "a stylised weasel standing on four short legs, one long tail, brown fur, maroon briefcase on a strap"
have_qp = (QP / "tiles" / "EN-WEASEL" / "front.png").is_file()
strip = QP / "data" / "png" / "EN-WEASEL__views_png.png"
if not strip.is_file():                            # a stand-in strip: three grey squares
    strip = tmp / "strip_views.png"
    Image.new("RGB", (1152, 384), (190, 190, 195)).save(strip)
TILES = tiles_of("EN-WEASEL")


def run(script, **kw):
    fake = Fake(script)
    res = Q.review(TILES, strip, description=DESC, expected_legs=4, llm=fake, **kw)
    return res, fake


OLD_KEYS = ("verdict", "counts_model", "counts_drawing", "expected", "problems", "note", "warning")
NEW_KEYS = ("defects", "eyes", "doubled", "invented", "raw", "calls", "reference")

# ---------------------------------------------------------------- 1. clean answers: good, and what was asked
res, fake = run(clean_script())
kinds = [c[0] for c in fake.calls]
check(res["verdict"] == "good", f"clean answers: verdict good (got {res['verdict']}: {res['note'][:200]})")
check(all(k in res for k in OLD_KEYS + NEW_KEYS), "the old result keys are kept and the new ones added")
check(res["defects"] == [] and res["problems"] == [] and res["warning"] is None, "clean answers: no defects, no warning")
check(kinds.count("drawing") == 1 and kinds.count("group") == 4 and kinds.count("second_face") == 1
      and kinds.count("doubled") == 2 and kinds.count("eyes") == 1 and kinds.count("invented") == 3,
      f"questions asked: 1 drawing, 4 groups, 1 second face, 2 both-sides, 1 eyes, 3 invented (got {kinds})")
check(res["calls"] == len(fake.calls) == 15, f"15 questions for a creature with a tail and one item (got {res['calls']})")
check(len(res["raw"]) == res["calls"] and all("answer" in r and r["ask"] for r in res["raw"]),
      "raw keeps every question and its answer")
check([c[1] for c in fake.calls if c[0] == "doubled"] == ["tail", "briefcase"],
      "the both-sides question is asked of the tail and of the item the drawing has once")
dq = next(c for c in fake.calls if c[0] == "doubled")
check(dq[2] == 3 and "LEFT side" in dq[4] and "RIGHT side" in dq[4],
      "a both-sides question shows the left and the right view together (and one view of both sides)")
check(res["doubled"]["found"] is False and res["doubled"]["asked"] == ["tail", "briefcase"],
      "clean answers: nothing doubled")
check(res["invented"]["found"] is False and sorted(res["invented"]["views"]) == ["back", "left", "right"],
      "invented decoration is asked of the left, right and back view")
check(res["eyes"]["asked"] and res["eyes"]["verdict"] == "good" and res["eyes"]["count"] == 2, "clean answers: eyes good")
gq = next(c for c in fake.calls if c[0] == "group")
check(res["reference"] == "strip cut into views" and gq[2] == 5 and gq[3][0][0] == gq[3][0][1],
      f"with only the strip, each group gets one view cut from it, not the whole strip (first image {gq[3][0]})")
dr = next(c for c in fake.calls if c[0] == "drawing")
check(dr[2] == 3 and all(w == h for w, h in dr[3]), "the drawing question gets the three views as three images")
check(all(len(c[4]) < 1200 for c in fake.calls if c[0] in ("doubled", "eyes", "invented")),
      "the new questions are short (under 1200 characters)")

# ---------------------------------------------------------------- 2. a prop on each flank
s = clean_script()
s["doubled"]["briefcase"] = {"left": 1, "right": 1, "one_on_each_side": "yes", "total": 2, "note": ""}
res, fake = run(s)
check(res["doubled"]["found"] is True and res["doubled"]["parts"] == ["briefcase"],
      "a briefcase seen once in the left view and once in the right view: doubled")
check(res["verdict"] == "bad", f"a doubled prop: verdict not good (got {res['verdict']})")
check(res["counts_model"].get("briefcase") == 2, "the count is the total for the whole model (2), not the highest per group (1)")
d = [x for x in res["defects"] if x["source"] == "doubled"]
check(len(d) == 1 and d[0]["area"] == "props" and d[0]["views"] == ["left", "right"] and d[0]["severity"] == "critical",
      f"the doubled prop is a structured defect (area props, views left + right): {d}")
groups = [{"counts": {"briefcase": 1}, "unsure": [], "seen_in": {}, "views": ["left"]},
          {"counts": {"briefcase": 1}, "unsure": [], "seen_in": {}, "views": ["right"]}]
check(Q._combine(groups, ["briefcase"])[0]["briefcase"] == 1
      and Q._combine(groups, ["briefcase"], {"briefcase": {"whole": 2, "doubled": True}})[0]["briefcase"] == 2,
      "_combine: 1 + 1 per group stays 1 without the both-sides answer and is 2 with it")
s = clean_script()
s["doubled"]["briefcase"] = {"left": 1, "right": 1}
res, fake = run(s)
check(res["verdict"] == "unsure" and res["doubled"]["found"] is None and res["doubled"]["unsure"] == ["briefcase"],
      f"one in each side view and no word on whether it is the same one: unsure (got {res['verdict']})")
s = clean_script()
s["doubled"]["tail"] = {"left": 1, "right": 1, "one_on_each_side": "no", "total": 2, "note": "a second tail"}
res, fake = run(s)
check(res["verdict"] == "bad" and "tail" in res["doubled"]["parts"] and res["counts_model"].get("tails") == 2,
      "two tails in total: doubled, bad")
s = clean_script()
s["doubled"]["briefcase"] = RuntimeError("timeout")
res, fake = run(s)
check(res["verdict"] == "unsure" and "briefcase" in res["doubled"]["unsure"],
      "a both-sides question without an answer: unsure, never good")

# ---------------------------------------------------------------- 3. the vision model's own words count
def with_remark(text, view="front-right", passes=(0,)):
    sc = clean_script()
    n = {"i": -1}

    def group(views):
        n["i"] += 1
        a = {"counts": dict(PARTS0, briefcase=1), "seen_in": {}, "unsure": [], "problems": [], "changed": []}
        first_of_pass = n["i"] % 4 == 0
        if first_of_pass and (n["i"] // 4) in passes:
            a["problems"] = [{"what": text, "view": view}]
        return a
    sc["group"] = group
    return sc


res, fake = run(with_remark("second tail at the shoulder"))
td = [x for x in res["defects"] if x["source"] == "remark"]
check(res["verdict"] == "unsure", f"free text 'second tail at the shoulder': at least unsure (got {res['verdict']})")
check(len(td) == 1 and td[0]["area"] == "tail" and td[0]["views"] == ["front-right"] and "second" in td[0]["words"]
      and td[0]["kind"] == "extra", f"...and a structured defect (area tail, view front-right): {td}")
check("second tail at the shoulder" in (res["warning"] or ""), "...and it is in the warning")
res, fake = run(with_remark("second tail at the shoulder", passes=(0, 1)), votes=2)
check(res["verdict"] == "bad" and any(p["part"] == "tail" for p in res["problems"]),
      f"votes=2 and both passes say it: bad (got {res['verdict']})")
check(res["calls"] == 19, f"votes=2 adds the four group questions of the second pass (got {res['calls']})")
res, fake = run(with_remark("second tail at the shoulder", passes=(0,)), votes=2)
check(res["verdict"] == "unsure", "votes=2 and only one pass says it: unsure")
for text in ("the tail is split into two distinct points, looks like a double tail", "two boars fused together",
             "the briefcase is floating, detached from the body", "a ghost copy of the briefcase on the flank",
             "the eyes look chrome, like a mirror", "an extra leg under the chest", "the left ear is missing",
             "the wings are merged with the body", "metallic patches on the back", "a duplicate radio"):
    res, fake = run(with_remark(text))
    check(res["verdict"] != "good" and any(x["source"] == "remark" for x in res["defects"]),
          f"free text '{text}': not good, structured defect")
for text in ("no extra parts, nothing is missing", "the two ears are large", "the tail is not split",
             "the second picture shows the briefcase well", "smooth surface without floating pieces"):
    res, fake = run(with_remark(text))
    check(res["verdict"] == "good", f"free text '{text}': no defect word in use, stays good (got {res['verdict']})")
check(Q.area_of("chrome eyes") == "eyes" and Q.area_of("two boars fused together") == "body"
      and Q.area_of("a ghost copy of the briefcase on the flank", ["maroon briefcase"]) == "props"
      and Q.area_of("jagged shards on the wings") == "wings" and Q.area_of("a logo painted on the flank") == "texture",
      "remarks are sorted into the review guide's areas")

# ---------------------------------------------------------------- 4. eyes
for name, change, want, flag in (
        ("an extra eye-like mark", {"extra_eye": "yes", "where": "picture 5, behind the left eye"}, "bad", "extra"),
        ("three eyes", {"eyes": 3}, "bad", "extra"),
        ("two eyes on the left side of the head", {"left_side": 2}, "bad", "extra"),
        ("one eye only", {"eyes": 1}, "bad", "missing"),
        ("chrome eyes", {"chrome": "yes"}, "unsure", None),
        ("eyes of different size", {"same_size": "no"}, "unsure", None),
        ("eyes at different heights", {"same_height": "no"}, "unsure", None),
        ("pupils not as drawn", {"pupils_match": "no"}, "unsure", None),
        ("a blurry eye", {"blurry": "yes"}, "unsure", None),
        ("an 'unsure' answer", {"same_size": "unsure"}, "unsure", None)):
    s = clean_script()
    s["eyes"].update(change)
    res, fake = run(s)
    ok = res["verdict"] == want and (flag is None or res["eyes"][flag] is True)
    ok = ok and (any(x["area"] == "eyes" for x in res["defects"]) or name.startswith("an 'unsure'"))
    check(ok, f"eyes, {name}: {want} (got {res['verdict']}; eyes {res['eyes'].get('issues')})")
s = clean_script()
s["eyes"].update({"extra_eye": "yes"})
res, fake = run(s)
check(any(x["area"] == "eyes" and x["severity"] == "critical" for x in res["defects"])
      and any(p["part"] == "eyes" for p in res["problems"]), "an extra eye is a critical defect and a problem")
s = clean_script()
s["eyes"] = RuntimeError("timeout")
res, fake = run(s)
check(res["verdict"] == "unsure" and res["eyes"]["asked"] and res["eyes"]["verdict"] is None,
      "the eye question without an answer: unsure, never good")
eq = next(c for c in fake.calls if c[0] == "eyes")
check(eq[2] == 6 and all(sz == (Q.EYE_CROP_PX, Q.EYE_CROP_PX) for sz in eq[3]),
      f"the eye question gets the drawing's head and five head close-ups ({eq[2]} images of {eq[3][0]})")

# ---------------------------------------------------------------- 5. invented decoration
s = clean_script()
s["invented"]["left"] = {"answer": "yes", "what": "a number plate with a 1", "where": "flank"}
res, fake = run(s)
iv = [x for x in res["defects"] if x["source"] == "invented"]
check(res["verdict"] == "unsure" and res["invented"]["found"] is True and len(iv) == 1 and iv[0]["area"] == "texture"
      and iv[0]["views"] == ["left"] and iv[0]["paint"], f"invented decoration on the left: unsure, texture defect ({iv})")
iq = [c for c in fake.calls if c[0] == "invented"]
check(all(c[2] == 2 for c in iq) and all("marking, logo, number, panel, or a painted copy of a prop or body part "
                                          "that the drawings do not show" in c[4] for c in iq),
      "each invented-decoration question shows one drawing and one view")
s = clean_script()
s["invented"]["back"] = {"answer": "unsure", "what": "", "where": ""}
res, fake = run(s)
check(res["verdict"] == "unsure" and res["invented"]["found"] is None, "an unsure answer about decoration: unsure")

# ---------------------------------------------------------------- 6. counts still work as before
s = clean_script()
s["group"] = lambda views: {"counts": dict(PARTS0, legs=6, briefcase=1), "seen_in": {"legs": "bottom"}, "unsure": [],
                            "problems": [], "changed": []}
res, fake = run(s)
check(res["verdict"] == "bad" and any(p["part"] == "legs" and "6 legs" in p["what"] for p in res["problems"])
      and any(x["area"] == "limbs" for x in res["defects"]), "six legs where four are expected: bad, as before")
s = clean_script()
s["second_face"] = {"answer": "yes", "where": "under the tail", "view": "back"}
res, fake = run(s)
check(res["verdict"] == "bad" and any(p["part"] == "faces" for p in res["problems"]), "a second face: bad, as before")
boom = {k: RuntimeError("down") for k in ("drawing", "group", "second_face", "doubled", "eyes", "invented")}
res, fake = run(boom)
check(res["verdict"] is None and all(k in res for k in OLD_KEYS + NEW_KEYS) and res["calls"] == 5,
      "no answer at all: verdict None after the drawing and group questions, all keys present")
res, fake = run(clean_script(), checks=())
check(res["verdict"] == "good" and res["calls"] == 6, "checks=() asks only the six questions of before")
many = clean_script()
many["drawing"]["items"] = {"briefcase": 1, "strap": 1, "hat": 1, "radio": 1}
for it in ("strap", "hat", "radio"):
    many["doubled"][it] = {"left": 1, "right": 1, "one_on_each_side": "no", "total": 1}
many["group"] = lambda views: {"counts": dict(PARTS0, briefcase=1, strap=1, hat=1, radio=1), "seen_in": {},
                               "unsure": [], "problems": [], "changed": []}
res, fake = run(many)
k2 = [c[0] for c in fake.calls]
check(res["verdict"] == "good" and k2.count("doubled") == 2 and k2.count("doubled_many") == 1 and res["calls"] == 16
      and len(res["doubled"]["asked"]) == 5, f"five single items: three both-sides questions, 16 in all (got {res['calls']})")

# ---------------------------------------------------------------- 7. the framed drawings as reference
fr = tmp / "framed"
fr.mkdir()
sv = Image.open(strip).convert("RGB")
framed = {}
for i, v in enumerate(("front", "left", "back")):
    p = fr / f"mv_test_{v}.png"
    sv.crop((i * 384, 0, (i + 1) * 384, 384)).resize((1024, 1024), Image.LANCZOS).save(p)
    framed[v] = p
fake = Fake(clean_script())
res = Q.review(TILES, strip, description=DESC, expected_legs=4, llm=fake, drawings=framed)
gq = [c for c in fake.calls if c[0] == "group"]
check(res["reference"] == "framed" and all(c[3][0] == (1024, 1024) for c in gq),
      "drawings= given: each group is shown one framed drawing at 1024 px")
check([("front view" in c[4], "back view" in c[4]) for c in gq[:2]] == [(True, False), (False, True)],
      "the front group gets the front drawing, the back group the back drawing")
iq = {c[1]: c for c in fake.calls if c[0] == "invented"}
check("side view, mirrored" in iq["right"][4] and "left view" in iq["left"][4] and "back view" in iq["back"][4]
      and iq["left"][3][0] == (1024, 1024), "the right side is compared with the left drawing mirrored, at 1024 px")
sv.save(fr / "mv_test_views.png")
fake = Fake(clean_script())
res = Q.review(TILES, fr / "mv_test_views.png", description=DESC, expected_legs=4, llm=fake)
check(res["reference"] == "framed (found beside the strip)" and next(c for c in fake.calls if c[0] == "group")[3][0]
      == (1024, 1024), "the framed views lying beside the strip are found and used")
one = tmp / "one.png"
sv.crop((0, 0, 384, 384)).save(one)
fake = Fake(clean_script())
res = Q.review(TILES, one, description=DESC, expected_legs=4, llm=fake)
check(res["reference"] == "one picture" and res["verdict"] == "good", "one picture as the drawing still works")

# ---------------------------------------------------------------- 8. the description parser
for text, want in (("an upright eagle on two legs", {"legs": 2}),
                   ("upright eagle on two legs", {"legs": 2}),
                   ("four legs", {"legs": 4}),
                   ("stands on four short legs, one long tail", {"legs": 4, "tails": 1}),
                   ("one big horn plus small horn", {"horns": 2}),
                   ("one horn plus a small horn", {"horns": 2}),
                   ("one big horn and one small horn", {"horns": 2}),
                   ("a pair of wings", {"wings": 2}),
                   ("two pairs of wings", {"wings": 4}),
                   ("no tail", {"tails": 0}),
                   ("without a tail", {"tails": 0}),
                   ("no wings, two cream horns", {"wings": 0, "horns": 2}),
                   ("a fox with a bushy tail and two pointed ears", {"tails": 1, "ears": 2}),
                   ("two front legs and two hind legs", {"legs": 4}),
                   ("a four-legged beast", {"legs": 4}),
                   ("two arms raised, two legs", {"arms": 2, "legs": 2}),
                   ("a bat on two small hind legs, two membrane wings as arms, tiny tail", {"legs": 2, "wings": 2}),
                   ("an eagle wings spread", {}),
                   ("a single curved horn", {"horns": 1}),
                   ("both ears torn", {"ears": 2})):
    got = {k: v for k, v in Q.expected_from_description(text).items() if k != "held_props"}
    check(got == want, f"parse '{text}' -> {want} (got {got})")
check(Q.parse_expected({"tail": 2, "eyes": 1}, "an upright eagle on two legs", None) == {"legs": 2, "tails": 2, "eyes": 1},
      "expected_parts overrides the description; eyes can be given")
check(Q.parse_expected(None, "a goat, holds brown candy sack", 4)
      == {"held_props": ["brown candy sack"], "legs": 4, "heads": 1, "faces": 1, "arms": 0}, "held props and legs as before")

# ---------------------------------------------------------------- 9. the head close-ups, from real renders
if have_qp:
    import numpy as np
    wanted = ["EN-WEASEL", "EN-BAT", "EL-RHINO", "BS-TORTOISE"]
    if "--all" in sys.argv:
        wanted += [d.name for d in sorted((QP / "tiles").iterdir()) if d.is_dir() and d.name not in wanted]
    (OUT / "sheets").mkdir(parents=True, exist_ok=True)
    for asset in wanted:
        if not (QP / "tiles" / asset / "front.png").is_file():
            print(f"skip {asset}: no tiles")
            continue
        tl = tiles_of(asset)
        sp = QP / "data" / "png" / f"{asset}__views_png.png"
        ref = Q.reference_views(sp if sp.is_file() else None)
        hc = Q.head_crops(tl, ref, OUT / asset)
        files = hc["files"]
        ok = all(v in files and Path(files[v]).is_file() for v in Q.EYE_VIEWS)
        check(ok, f"{asset}: head close-ups written for {', '.join(Q.EYE_VIEWS)} in {OUT / asset}")
        check(hc["how"] == "from the side silhouette" and all(2.0 <= z <= 3.21 for z in hc["zoom"].values()),
              f"{asset}: head found from the side silhouette, shown {min(hc['zoom'].values())}-"
              f"{max(hc['zoom'].values())} times enlarged")
        fill = {}
        for v, im in hc["crops"].items():
            a = np.asarray(im.resize((96, 96))).astype(int)
            fill[v] = float((np.abs(a - np.array([192, 194, 198])).sum(2) > 28).mean())
        check(all(f > 0.25 for f in fill.values()), f"{asset}: every close-up shows the model, not background "
              f"({', '.join(f'{v} {round(f * 100)}%' for v, f in fill.items())})")
        if sp.is_file():
            check(hc["drawing"] is not None and Path(files["drawing"]).is_file(),
                  f"{asset}: the drawing's head is cut out too ({hc['drawing_how']})")
        cell = 384                                 # a contact sheet: boxes on the tiles above, the close-ups below
        by = dict(tl)
        sheet = Image.new("RGB", (cell * 6, cell * 2), "white")
        from PIL import ImageDraw
        for i, v in enumerate(Q.EYE_VIEWS):
            t = Image.open(by[v]).convert("RGB").resize((cell, cell))
            cx, cy, sz = (x * cell for x in hc["boxes"][v])
            ImageDraw.Draw(t).rectangle((cx - sz / 2, cy - sz / 2, cx + sz / 2, cy + sz / 2), outline=(255, 0, 0), width=3)
            sheet.paste(t, (i * cell, 0))
            sheet.paste(hc["crops"][v].resize((cell, cell)), (i * cell, cell))
        if hc["drawing"] is not None:
            sheet.paste(ref["views"]["front"].resize((cell, cell)), (5 * cell, 0))
            sheet.paste(hc["drawing"].resize((cell, cell)), (5 * cell, cell))
        sheet.save(OUT / "sheets" / f"{asset}.jpg", quality=88)
    # the eye question of a whole review uses the same close-ups and saves them where asked
    fake = Fake(clean_script())
    res = Q.review(TILES, strip, description=DESC, expected_legs=4, llm=fake, crops_dir=OUT / "EN-WEASEL")
    check(sorted(res["eyes"]["crops"]) == sorted(list(Q.EYE_VIEWS) + ["drawing"])
          and res["eyes"]["head_found"] == "from the side silhouette", "review(crops_dir=...) saves the close-ups it asked about")
else:
    print(f"skip the head close-up checks: {QP / 'tiles'} not found")

print()
print("FAILED: " + "; ".join(fails) if fails else "all checks passed")
sys.exit(1 if fails else 0)
