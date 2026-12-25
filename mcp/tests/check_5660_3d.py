"""5.66.0: the 3D fixes from the review of 46 models built on 5.65.1 (no GPU, no vision model).

- the lens and tail steps say "did not run" only when they threw (MG-25)
- a leg is never taken for the tail, a rebuilt tail that costs a leg is dropped, a bird keeps its feather tail (MG-19)
- the job ends with verdict and failed_checks (MG-21)
- Klein gets the cut-out views, never the whole sheet (MG-22); wings and expected_parts reach the parts route (MG-18)
- a drawing that disagrees with its partner does not shape the model; wrong legs are built again from one picture (MG-04)
- a character picked with object= is not a prop (MG-24)

Run: python3 mcp/tests/check_5660_3d.py"""
import asyncio
import os
import sys
import tempfile
import types
from pathlib import Path

tmp = Path(tempfile.mkdtemp())
os.environ.setdefault("STATE_DIR", str(tmp / "state"))
os.environ.setdefault("OUTPUT_ROOT", str(tmp / "out"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build"))
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import server as S  # noqa: E402
import legs  # noqa: E402
import mesh3d as M  # noqa: E402
import parts3d as P  # noqa: E402
import tailfix as TF  # noqa: E402

ok = 0


def check(c, msg):
    global ok
    assert c, msg
    ok += 1


# ------------------------------------------------------------------ the notes of the parts steps (MG-25)
import eyes  # noqa: E402
import glasses  # noqa: E402
import texproject as T  # noqa: E402

real = (S._get, S._update, S._url_to_path)
S._get, S._update, S._url_to_path = (lambda j: {"params": {}}), (lambda j, **k: {}), (lambda u: Path(u))
keep = (eyes.repaint_eyes, glasses.build_eyewear, T.cap_lenses, TF.rebuild_tail)
glb = tmp / "m.glb"
trimesh.creation.box((1, 1, 1)).export(glb)
side = tmp / "side.png"
Image.new("RGB", (64, 64), "white").save(side)
par = {"inputs": {"image": str(side), "view_left": str(side)}, "description": "a fox on four legs, one tail"}
eyes.repaint_eyes = glasses.build_eyewear = lambda *a, **k: {}
T.cap_lenses = TF.rebuild_tail = lambda *a, **k: {"rebuilt": False}
got = M._fix_parts("j", par, {"glb": str(glb)}, {}, {})
check(not any("did not run" in n for n in got), f"a clean run says no step failed: {got}")


def boom(*a, **k):
    raise ValueError("x")


T.cap_lenses = TF.rebuild_tail = boom
got = M._fix_parts("j", par, {"glb": str(glb)}, {}, {})
check(sum("did not run" in n for n in got) == 2, f"both steps are named when they throw: {got}")
eyes.repaint_eyes, glasses.build_eyewear, T.cap_lenses, TF.rebuild_tail = keep


# ------------------------------------------------------------------ the tail step (MG-19)
def boar(path, n_legs=4):
    parts = [trimesh.creation.box((0.5, 0.4, 1.0), trimesh.transformations.translation_matrix((0, 0.7, 0)))]
    for x, z in [(-0.18, 0.38), (0.18, 0.38), (-0.18, -0.38), (0.18, -0.38)][:n_legs]:
        parts.append(trimesh.creation.box((0.12, 0.6, 0.12), trimesh.transformations.translation_matrix((x, 0.3, z))))
    trimesh.util.concatenate(parts).export(path)


four, three = tmp / "four.glb", tmp / "three.glb"
boar(four)
boar(three, 3)
n4, n3 = legs.count_legs(four, 4)["reaching"], legs.count_legs(three, 4)["reaching"]
check(n4 == 4 and n3 < 4, f"the stand-in boars have 4 and fewer legs: {n4}, {n3}")
before = four.read_bytes()


def takes_a_leg(g, s, out=None, **k):
    out.write_bytes(three.read_bytes())
    return {"rebuilt": True, "note": "tail rebuilt"}


TF.rebuild_tail = takes_a_leg
r = M._tail_step(four, side, None, None, "a boar on four legs, one tail", {}, 4)
check(not r["rebuilt"] and four.read_bytes() == before, f"a tail that cost a leg is not kept: {r}")
check(not list(tmp.glob("*_tailfix.glb")), "the copy is cleaned up")


def keeps_legs(g, s, out=None, **k):
    boar(out)
    return {"rebuilt": True, "note": "tail rebuilt"}


TF.rebuild_tail = keeps_legs
check(M._tail_step(four, side, None, None, "a boar on four legs, one tail", {}, 4)["rebuilt"], "a sound one is kept")
TF.rebuild_tail = boom
r = M._tail_step(four, side, None, None, "an upright woodpecker, two wings, one tail", {}, 2)
check(not r["rebuilt"] and "feather" in r["skipped"], f"a bird's tail is left alone: {r}")
TF.rebuild_tail = keep[3]
check(M.feather_tailed("a stylised creature", {"wings": 2}) and not M.feather_tailed("a dragon with two wings")
      and not M.feather_tailed("a fox with no wings"), "bird tails and others")
# a part on the ground: always a leg on four legs; on two only when a leg goes missing without it (the King's dropped
# tail lies on the ground and must still be replaced)
fm = trimesh.load(four, force="mesh")
sel = np.zeros(len(fm.faces), bool)
cen = fm.triangles_center
sel[(cen[:, 1] < 0.61) & (cen[:, 0] > 0.1) & (cen[:, 2] < -0.3)] = True
md = {"wpos": np.asarray(fm.vertices), "wf": np.asarray(fm.faces)}
check(TF._is_leg(four, md, {"lowest": 0.0, "faces": sel}, 4), "a hind leg is not a tail")
check(not TF._is_leg(four, md, {"lowest": 0.3, "faces": sel}, 4), "a tail clear of the ground can be")
two = trimesh.util.concatenate([
    trimesh.creation.box((0.6, 0.9, 0.4), trimesh.transformations.translation_matrix((0, 1.0, 0))),
    trimesh.creation.box((0.15, 0.6, 0.15), trimesh.transformations.translation_matrix((-0.2, 0.3, 0))),
    trimesh.creation.box((0.15, 0.6, 0.15), trimesh.transformations.translation_matrix((0.2, 0.3, 0))),
    trimesh.creation.box((0.2, 0.2, 0.3), trimesh.transformations.translation_matrix((0.1, 0.1, -0.6)))])
tg = tmp / "two.glb"
two.export(tg)
c2 = two.triangles_center
md2 = {"wpos": np.asarray(two.vertices), "wf": np.asarray(two.faces)}
tail = c2[:, 2] < -0.4
leg = (c2[:, 1] < 0.61) & (c2[:, 0] > 0.05) & (c2[:, 2] > -0.2)
check(not TF._is_leg(tg, md2, {"lowest": 0.0, "faces": tail}, 2), "a tail lying on the ground is still a tail")
check(TF._is_leg(tg, md2, {"lowest": 0.0, "faces": leg}, 2), "one of two legs is not")

# ------------------------------------------------------------------ the verdict (MG-21)
check(M.verdict_of([]) == {"verdict": "pass", "failed_checks": []}, "nothing failed")
look, bad = M.failed("outline", "needs_review", "x"), M.failed("legs", "fail", "y")
check(M.verdict_of([look])["verdict"] == "needs_review" and M.verdict_of([look, bad])["verdict"] == "fail", "the worst")
mole = {"problems": ["6 legs where 4 are expected (4 expected from expected_legs)"], "want": 4, "src": "expected_legs",
        "lc": {"problems": ["6 legs where 4 are expected"], "legs": 6, "reaching": 6}, "sq": {}, "separate": [],
        "retry": ["too many legs"]}
check([c["level"] for c in M.shape_failures(mole)] == ["fail"], "EN-MOLE's six legs fail")
stub = dict(mole, retry=[], lc={"problems": ["1 leg stops above the ground"]})
check([c["level"] for c in M.shape_failures(stub)] == ["needs_review"], "a stub asks for a look")
check(M.shape_failures(None) == [] and M.shape_failures(dict(mole, problems=[], lc={}, retry=[])) == [], "clean")
check([c["check"] for c in M.left_out_checks({"left_out_views": ["back"]})] == ["drawing_left_out"], "MG-23")
job = {"id": "a" * 12, "status": "done", "tool": "generate_3d_model", "library": "game", "name": "mole", "files": {},
       "kind": "model3d", "params": {}, "model": "x", "created": "now", **M.verdict_of([bad])}
S._get, S._update, S._url_to_path = real
st = S._job_struct(job)
check(st["status"] == "done" and st["verdict"] == "fail" and st["failed_checks"][0]["check"] == "legs", st)
check("verdict: fail (failed checks: legs)" in S._describe(job), "the text reply says it")

# ------------------------------------------------------------------ wings (MG-18)
check(P.has_wings("a hawk with two folded wings") and P.has_wings("a winged imp") and P.has_wings("", {"wings": 2}),
      "wings by word or by expected_parts")
check(not P.has_wings("a rat, no wings") and not P.has_wings("two wings", {"wings": 0}), "and none")
say = lambda body: (lambda *a, **k: {"body": body, "items": []})  # noqa: E731
M_img = M._img_part
M._img_part = lambda *a, **k: {}
plan = lambda d, n, b, x=None: P.make_plan("s.png", d, n, say(b), x)[0]["body"]  # noqa: E731
check(plan("a stocky boss", 2, "biped", {"wings": 2}) == "bird", "expected_parts beats the vision model's biped")
check(plan("a woodpecker with two wings", None, "biped") == "bird", "so does the description")
check(plan("a griffin with two wings", None, "quadruped") == "quadruped", "a four-legged one stays four-legged")
check(plan("a griffin with two wings", 4, "biped") == "quadruped", "and is by its leg count")
check(plan("a raccoon", 2, "biped") == "biped", "no wings, no change")
M._img_part = M_img

# ------------------------------------------------------------------ object= (MG-24)
pc = M.picked_character
check(pc("Randy, a mechanic", 2) and pc("an old man with a cane") and pc("NPC Randy, brown cap"), "characters")
check(pc("a stocky raccoon in a red shirt, two legs"), "a body and clothes")
for d in ("a warhammer with a valve wheel", "a wizard hat", "the king's crown", "a round shield with a bear face", "", None):
    check(not pc(d), f"a prop: {d}")
check(not pc("a crossbow", 0) and not pc("a wooden table with four legs", 4), "no legs, or a table's")

# ------------------------------------------------------------------ the tool: what the parts route is given
views = {}
for v in ("front", "left", "back"):
    f = tmp / f"{v}.png"
    im = Image.new("RGB", (256, 256), "white")
    ImageDraw.Draw(im).ellipse((60, 20, 196, 240), fill=(120, 80, 60))
    im.save(f)
    views[v] = str(f)
import sheetviews  # noqa: E402

sheetviews.from_sheet = lambda *a, **k: (dict(views), [])
S._media = lambda ref, *a, **k: str(tmp / "front.png")
S.install_check_off = lambda: True
sent = []
S.submit = lambda **k: sent.append(k) or "queued"
_fn = S.mcp._tool_manager._tools["generate_3d_model"].fn
tool = lambda **k: asyncio.run(_fn(**k))  # noqa: E731
tool(library="game", sheet="upload:sheet.png", description="an upright hawk, two folded wings", expected_legs=2,
     wings="as_drawn", expected_parts={"wings": 2}, other_ground_contacts=1)
q = sent[-1]["params"]
check(sent[-1]["workflow"] == "mesh3d_parts" and q["sheet_ref"] == "upload:" + Path(q["views_path"]).name, q["sheet_ref"])
check(q["wings"] == "as_drawn" and q["expected_parts"] == {"wings": 2} and q["other_ground_contacts"] == 1, q)
tool(library="game", sheet="upload:sheet.png", object="2", description="Randy, a mechanic", expected_legs=2)
check(sent[-1]["workflow"] == "mesh3d_parts", "a picked character takes the character route")
tool(library="game", sheet="upload:sheet.png", object="2", description="a round shield")
check(sent[-1]["workflow"] != "mesh3d_parts", "a picked prop does not")

# shape_views "agree": the drawing that disagrees is left out, the side drawing (no partner) stays
T.shape_view_check = lambda framed, anchor, extra, need_check=False, **k: (
    [v for v in extra if v != "back"], {"back": "the front and back drawings disagree"}, [])
for arg, want in ((["agree"], ["left"]), (["all"], ["left", "back"])):
    tool(library="game", views={v: "x" for v in views}, route="single", description="a mole on two legs", expected_legs=2,
         shape_views=arg)
    check(sent[-1]["params"].get("shape_views") == want, (arg, sent[-1]["params"].get("shape_views")))

# ------------------------------------------------------------------ the parts route itself, stand-in children
jobs, seen = {}, []
ARMS, LEGS = [], {}


def png(name):
    f = tmp / f"{name}.png"
    Image.new("RGB", (64, 64), "white").save(f)
    return str(f)


def run_child(client, cid, label):
    j = jobs[cid]
    seen.append(j["kw"])
    nm = j["kw"]["name"]
    if j["tool"] == "edit_image":
        j["files"] = {"png": png(nm)}
    else:
        f = tmp / f"{nm}.glb"
        trimesh.creation.box((0.5, 1, 0.3)).export(f)
        j.update(files={"glb": str(f)}, notes=[], **M.verdict_of(LEGS.get(nm, [])))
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
P.body_fit = lambda *a: None
P.same_pose = lambda *a: True
P.arms_beside_wings = lambda png_, llm: ARMS.pop(0) if ARMS else False
P._llm = lambda: (lambda *a, **k: PLAN)
M._img_part = lambda *a, **k: {}


def build(pid, plan_, **params):
    global PLAN
    PLAN = plan_
    seen.clear()
    jobs[pid] = {"id": pid, "status": "queued", "library": "game", "name": pid, "params": {
        "sheet_ref": "upload:strip.png", "sheet_path": "s", "views_path": views["front"], "seed": 1, "game_faces": 20000,
        "texture": True, "texture_size": 1024, "qa": True, "assembly": "merged", **params}}
    P.run_parts(None, pid)
    return jobs[pid], [k["name"] for k in seen]


bird = dict(description="an upright woodpecker, two wings", expected_legs=2)
j, names = build("bird", {"body": "biped", "items": []}, **bird)
ask = seen[0]["prompt"]
check("both wings spread" in ask and "no arms, no hands" in ask and "hands open" not in ask, ask)
check(j["verdict"] == "pass" and names.count("bird_ref_a_2") == 0, (names, j["failed_checks"]))
check(seen[-1]["shape_views"] == ["agree"], seen[-1])
j, names = build("folded", {"body": "biped", "items": []}, **bird, wings="as_drawn", expected_parts={"wings": 2})
check("folded wings stay folded" in seen[0]["prompt"] and "spread" not in seen[0]["prompt"], seen[0]["prompt"])
check(seen[-1]["expected_parts"] == {"wings": 2}, "the model's own check is told what to expect")
ARMS[:] = [True, False]
j, names = build("arms", {"body": "biped", "items": []}, **bird)
check("arms_ref_a_2" in names and seen[-1]["views"]["front"] == j["prod"]["ref_a_2"] and j["verdict"] == "pass", names)
ARMS[:] = [True, True]
j, names = build("arms2", {"body": "biped", "items": []}, **bird)
check(j["verdict"] == "needs_review" and j["failed_checks"][0]["check"] == "reference_picture", j["failed_checks"])
j, _ = build("imp", {"body": "biped", "items": []}, description="an imp, two wings, two arms", expected_legs=2)
check("no arms" not in seen[0]["prompt"] and "arms are held" in seen[0]["prompt"], "a winged body with arms keeps them")
j, _ = build("cook", {"body": "biped", "items": [{"name": "rolling pin", "attach": "hand_right"}]},
             description="an upright cook, two arms", expected_legs=2)
check("hands open" not in seen[0]["prompt"] and "rolling pin" in seen[0]["prompt"], "MG-16: a held prop stays held")

mole_d = dict(description="a mole on four legs", expected_legs=4)
six = [M.failed("legs", "fail", "6 legs where 4 are expected")]
LEGS.update(mole_body=six)
j, names = build("mole", {"body": "quadruped", "items": []}, **mole_d)
check(names[-1] == "mole_body2" and seen[-1]["shape_views"] == ["front"], f"wrong legs: once more, without the back {names}")
check(j["verdict"] == "pass" and j["files"]["glb"].endswith("mole_body2.glb"), j["files"])
LEGS.update(bad_body=six, bad_body2=six)
j, names = build("bad", {"body": "quadruped", "items": []}, **mole_d)
check(j["status"] == "done" and j["verdict"] == "fail" and j["files"]["glb"].endswith("bad_body.glb"), j)
# ------------------------------------------------------------------ a finished build, end to end but for the GPU
class Client:
    def __init__(self, *a, **k): pass
    def __enter__(self): return self
    def __exit__(self, *a): return False


ends = {}
fin = tmp / "fin"
fin.mkdir()
M.httpx = types.SimpleNamespace(Client=Client)
M.S = types.SimpleNamespace(
    _get=lambda j: ends[j], _update=lambda j, **k: ends[j].update(k), now=lambda: "now", COMFY_URL="x",
    _outputs=lambda e, k: [{"filename": e}], _dest=lambda *a: fin, _url=str, _url_to_path=lambda u: Path(u),
    _take=lambda item, dst: (dst.write_bytes(four.read_bytes()), dst)[1], _sidecar=lambda *a, **k: None,
    _comfy_free=lambda c: None, vision_status=lambda: "ok", UPLOAD_DIR=tmp,
    mesh_tools=types.SimpleNamespace(angles_sheet=lambda g, w, o: (o.write_bytes(b"x"), o)[1]))


def finish(name, review, want=4, **params):
    M.review_model = lambda *a, **k: review
    ends[name] = {"id": name, "status": "running", "library": "game", "name": name, "params": {
        "inputs": {"image": str(side)}, "expected_legs": want, "leg_retry": False, "texture": False, "game_faces": 20000,
        **params}}
    M.finish_mesh3d(name, f"x_{params.pop('role', 'game')}_00001_.glb")
    e = ends[name]
    check(e["status"] == "done" and e["verdict"] in M.VERDICTS, e)
    return e["verdict"], {c["check"]: c["level"] for c in e["failed_checks"]}


good = ("checked", None, {"verdict": "good", "problems": []})
v, c = finish("clean", good)
check("legs" not in c and "vision_review" not in c and "not_run" not in c, (v, c))
v, c = finish("sixlegs", ("bad", "bad", {"verdict": "bad", "problems": [{"what": "6 legs where 4"}]}))
check(v == "fail" and c["vision_review"] == "fail", (v, c))
v, c = finish("short", good, want=8)
check(v == "fail" and c["legs"] == "fail", f"four legs where eight are expected: {(v, c)}")
v, c = finish("blind", (None, None, None))
check(v != "pass" and c["vision_review"] == "needs_review", f"no review is not a pass: {(v, c)}")
v, c = finish("noback", good, left_out_views=["back"])
check(v != "pass" and c["drawing_left_out"] == "needs_review", (v, c))
v, c = finish("raw", good, role="detail")
check(v == "needs_review" and "not_run" in c, f"nothing was checked without a game version: {(v, c)}")
print(f"check_5660_3d: {ok} checks passed")
