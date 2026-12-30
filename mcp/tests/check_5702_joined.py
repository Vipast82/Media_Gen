"""5.70.2, from the first sign made on the server: a gear placed by numbers hung 0.5 mm in front of its board on one letter and covered that letter.
No network, no GPU. Run: d=$(mktemp -d); STATE_DIR=$d/st OUTPUT_ROOT=$d/out python3 mcp/tests/check_5702_joined.py"""
import json, os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build"))
d = tempfile.mkdtemp()
os.environ.setdefault("STATE_DIR", d + "/st"); os.environ.setdefault("OUTPUT_ROOT", d + "/out")
os.makedirs(os.environ["STATE_DIR"] + "/jobs", exist_ok=True)
import numpy as np  # noqa: E402
import server as S  # noqa: E402,F401
import print3d as D, printparts as Q, printreview as R, printshape as P  # noqa: E402

n = 0


def check(ok, what):
    global n
    n += 1
    if not ok:
        raise SystemExit(f"FAILED: {what}")


COLS = [{"name": "white", "hex": "#F4F4F0"}, {"name": "black", "hex": "#1A1A1A"}, {"name": "yellow", "hex": "#F6CF1C"}]
SIGN = [{"id": "foot", "shape": "box", "color": 1, "size": [150, 40, 5]}, {"id": "sign", "shape": "box", "color": 2, "size": [150, 8, 62], "round": 3, "at": [0, -10, 4.5]},
        {"id": "words", "shape": "text", "color": 1, "text": "OPEN", "on": "sign", "face": "front", "height": 36, "style": "raised", "depth": 0.8, "offset": [-10, 0]}]
build = lambda x: D.build_all(x, None, None, 0.4, 0.2)                                             # noqa: E731


def made(*more, base=SIGN):
    x = P.normalise(json.loads(json.dumps({"title": "t", "colors": COLS, "parts": [*base, *more]})))
    return x, build(x)


def fails(b):
    return [f["check"] for f in b["check"]["findings"] if f["level"] == "fail"]


def solid(b, i):
    return next(s["solid"] for s in b["solids"] if s["id"] == i)


GEAR = {"id": "gear", "shape": "gear", "color": 3, "module": 1.8, "teeth": 12, "h": 3}
for more in ({"rotate": [90, 0, 0], "at": [45, -14.5, 37]}, {"on": "sign", "face": "front", "offset": [45, 0]}):
    x, b = made({**GEAR, **more})
    check(b["covered"] and "covered" in fails(b), "a gear over a letter is found")
    x2, b2 = D.tidy(x, b, build)
    check(not b2["covered"] and not fails(b2), f"put side by side: {fails(b2)}")
    g, w = P._bounds(solid(b2, "gear")), P._bounds(solid(b2, "words"))
    check(g[0][0] - w[1][0] > 2 and w[0][0] > -73 and g[1][0] < 73, f"room between them and to the edges: {w} {g}")
    joined = (solid(b2, "gear").translate((0, 0.2, 0)) ^ solid(b2, "sign")).volume() / 0.2
    check(joined > 200, f"the whole back of the gear is on the board: {joined}")
    json.dumps(x2)
# letters pushed over the edge come back onto it
x, b = made()
lo, hi = P._bounds(solid(b, "words"))
check(lo[0] > -74.9 and hi[0] < 74.9 and any("run over the edge" in t for t in b["notes"]), f"the O was cut off at the edge: {lo} {hi}")
# joined to next to nothing, or in the air
x, b = made({"id": "arm", "shape": "box", "color": 3, "size": [20, 10, 10], "at": [0, 0, 63]})
check("joint" in fails(b) or "floating" in fails(b), f"{fails(b)}")
x, b = made({"id": "arm", "shape": "box", "color": 3, "size": [20, 10, 10], "at": [84.9, -10, 40]}, base=SIGN[:2])
check(not fails(b), f"an arm on the side holds: {fails(b)}")
x, b = made({"id": "pin", "shape": "cylinder", "color": 3, "d": 6, "h": 20, "at": [0, 0, 4]}, base=SIGN[:1])
check(not fails(b), f"a pin on its plate holds: {fails(b)}")
# an axle with room all round is not pushed against its hub, nor a lid beside its box
x, b = made({"id": "axle", "shape": "cylinder", "color": 2, "d": 9.4, "h": 20, "at": [0, 0, 1]}, base=[{"id": "hub", "shape": "tube", "color": 1, "d": 30, "hole": 10, "h": 10}])
check(not any("moved" in t for t in b["notes"]), f"{b['notes']}")
x, b = made({"id": "lid", "shape": "box", "color": 2, "size": [30, 30, 3], "at": [30.8, 0, 0]}, base=[{"id": "box", "shape": "box", "color": 1, "size": [30, 30, 20]}])
check(not any("moved" in t for t in b["notes"]) and b["check"]["pieces"] == 2, f"{b['notes']}")
# any shape on any side, a round one too, and a cut from the side
for face in P.FACES:
    x, b = made({"id": "knob", "shape": "cylinder", "color": 3, "d": 8, "h": 6, "on": "drum", "face": face}, {"id": "dent", "shape": "cylinder", "op": "cut", "d": 3, "h": 2, "on": "knob", "face": face},
                base=[{"id": "drum", "shape": "cylinder", "color": 1, "d": 40, "h": 40}])
    size = b["check"]["size_mm"]
    axis = int(np.argmax(np.abs(P.FACES[face][0])))
    check(abs(size[axis] - 46) < 0.15 and b["check"]["pieces"] == 1 and "joint" not in fails(b), f"{face}: {size} {fails(b)}")
    want = np.pi * 16 * 6 - np.pi * 1.5 ** 2 * 2
    check(want * 0.97 < solid(b, "knob").volume() < want * 1.35 + 60, f"{face}: the knob with its dent: {solid(b, 'knob').volume():.0f}, {want:.0f}")
# a gear to look at: blunt teeth and a hole; one that works keeps its teeth
q = P.normalise({"title": "g", "colors": COLS, "parts": [GEAR]})["parts"][0]
check(q["look"] and q["hole"] > 5 and P.normalise({"title": "g", "colors": COLS, "parts": [q]})["parts"][0] == q, f"{q}")
check("look" not in P.normalise({"title": "g", "colors": COLS, "parts": [{**GEAR, "hole": 5}]})["parts"][0], "with an axle hole it is a real gear")
check("look" not in P.normalise({"title": "g", "colors": COLS, "parts": [GEAR, {**GEAR, "at": [30, 0, 0]}]})["parts"][0], "two gears mesh")
check(abs(np.ptp(np.array(Q.gear_picture(1.8, 12).exterior.coords)[:, 0]) - 1.8 * 14) < 0.6, "the same size as the real one")
# "missing" is asked once, with all sides in view, and a word that shows from the front is not missing
asked = []


def ask(system, content, tokens):
    asked.append((system, content))
    if system == R.REVIEW_SYSTEM:
        names = content[-1]["text"].split("The pictures: ")[1].split(".")[0].split(", ")
        return {"views": [{"view": v, "problems": [{"kind": "missing", "what": "OPEN is not visible"}] if v in ("left", "back") else []} for v in names]}
    return {"real": False}


views = ["front", "left", "back", "right"]
out = R.closely(ask, lambda p, s: str(p), {"groups": [(views, "g")], "one": {v: v for v in views}, "sheet": "ALL"}, "a sign", "none")
check(out["problems"] == [] and len(asked) == 2 and asked[1][0] == R.MISSING_SYSTEM and asked[1][1][0] == "ALL", f"{out} {len(asked)}")
# a sheet without an answer is shown once more, then its pictures one by one
calls = []


def shy(system, content, tokens):
    names = content[-1]["text"].split("The pictures: ")[1].split(".")[0].split(", ")
    calls.append(names)
    if len(names) > 1:
        raise RuntimeError("no answer")
    return {"views": [{"view": "", "problems": []}]}


out = R.closely(shy, lambda p, s: str(p), {"groups": [(views, "g")], "one": {v: v for v in views}, "sheet": "ALL"}, "a sign", "none")
check(out["views"] == out["of"] == 4 and [len(c) for c in calls] == [4, 4, 1, 1, 1, 1], f"{out} {calls}")
# colours keep the place their spool has in the printer
import printsetup as U  # noqa: E402
rack = U.filaments("white, black, yellow, red")[0]
put = lambda *c, r=rack: [(x["name"], x["slot"]) for x in U.onto(r, [{k: v for k, v in q.items() if k != "slot"} for q in U.filaments(list(c))[0]])[0]]             # noqa: E731
check(put("black") == [("black", 2)] and put("red", "white") == [("red", 4), ("white", 1)], f"{put('black')} {put('red', 'white')}")
cols, sup, new = U.onto(rack, [{k: v for k, v in U.filaments(["blue"])[0][0].items() if k != "slot"}])
check(cols[0]["slot"] == 4 and "slot 4 in place of red" in new[0], f"{cols} {new}")
check(put("blue", r=rack[:2]) == [("blue", 3)] and put("black PETG")[0][1] == 4, "an empty place is taken first; another plastic is another spool")
c4, s4 = U.filaments("white, black, red, dissolvable support")
_, sup, new = U.onto([*c4, s4], [{"name": "black", "hex": "#1A1A1A", "use": "color"}], {k: v for k, v in s4.items() if k != "slot"})
check(sup["slot"] == 4 and not new, f"{sup} {new}")
D.PRINT_FILAMENTS = "white, black, yellow, red"
PLATE = {"title": "p", "parts": [{"id": "p", "shape": "box", "size": [30, 20, 4]}]}
lib = S.library_names("personal")[0]
par = S.capture_job("create_3d_print", library=lib, design=PLATE, filaments=["black"])["params"]
check([c["slot"] for c in par["colors"]] == [2] and [q["slot"] for q in par["rack"]] == [1, 2, 3, 4], f"{par['colors']}")
full = U.loaded(par["colors"], None, "PLA", par["rack"])
check([q["name"] for q in full] == ["white", "black", "yellow", "red"], f"the file lists what is loaded: {full}")
check(D.needs({"parts": [{"shape": "box", "op": "add", "color": 1}]}, par["colors"], None) == {2}, "only black is needed")
# "in two colours" with four loaded: the colours used count, not the list
check(D.used(made(base=SIGN)[0]) == 2, "two of three are used")
# captions of a drawing are not words for the thing
import printsize as Z  # noqa: E402
check(Z.lettering("TOP VIEW, SIDE VIEW, 2x \u00d85 through, Mounting plate. All sizes in mm.") == "" and Z.lettering("OPEN") == "OPEN" and Z.lettering("Viewpoint Cafe") == "Viewpoint Cafe", "captions")
# a .3mf and a .stl for the console's viewer
import trimesh  # noqa: E402
from pathlib import Path  # noqa: E402
import print3mf  # noqa: E402
x, b = made(GEAR | {"on": "sign", "face": "front", "offset": [60, 20], "module": 0.9})
parts = D.coloured(x, b, None, 0.4)
print3mf.write(Path(d) / "a.3mf", "t", parts, U.loaded([{**c, "slot": i + 1, "material": "PLA", "use": "color"} for i, c in enumerate(COLS)], None, "PLA"))
D.write_stl(parts, Path(d) / "a.stl")
for ext, many in ((".3mf", 3), (".stl", 1)):
    D.view_glb(Path(d) / ("a" + ext), Path(d) / "v.glb")
    sc = trimesh.load(str(Path(d) / "v.glb"))
    size = sorted(1000 * sc.extents)
    check(len({tuple(g.visual.material.baseColorFactor) for g in sc.geometry.values()}) == many and abs(size[2] - 150) < 0.1, f"{ext}: {size} {len(sc.geometry)}")
# the fox of 8f09720066d4: a grey eye in the shade is white, dark red is red, black hair and brown stay as they were
import printmodel as M  # noqa: E402
ball = trimesh.creation.icosphere(subdivisions=6, radius=30)
SPOTS = [((0, -1, 0), (109, 112, 112)), ((0, 1, 0), (43, 41, 41)), ((0, 0, 1), (97, 5, 7)), ((1, 0, 0), (60, 60, 66)), ((0, 0, -1), (234, 188, 30))]


def painted(pts):
    rgb = np.tile(np.array([189, 59, 51], np.uint8), (len(pts), 1))
    u = pts / np.linalg.norm(pts, axis=1)[:, None]
    for at, c in SPOTS:
        rgb[u @ np.array(at, float) > 0.97] = c
    return rgb


v, f = np.asarray(ball.vertices), np.asarray(ball.faces)
surf = M.Surface(v, f, lambda fi, b: painted((v[f][fi] * b[:, :, None]).sum(1)))
FOUR = ["#F4F4F0", "#1A1A1A", "#F6CF1C", "#D02020"]
lab, _ = M.paint(v, f, surf, FOUR)
u = ball.triangles_center / np.linalg.norm(ball.triangles_center, axis=1)[:, None]
at = [int(np.bincount(lab[u @ np.array(a, float) > 0.985]).argmax()) for a, _ in SPOTS]
check(at == [1, 2, 4, 2, 3], f"grey eye, black patch, dark red, black hair, yellow: {at}")
# a thin dark line on light ground is drawn, not shade: the middle of the fox's mouth went white
def mouth(p):
    rgb = np.tile(np.array([229, 171, 161], np.uint8), (len(p), 1))
    rgb[(np.abs(p[:, 2]) < 0.6) & (np.abs(p[:, 0]) < 14) & (p[:, 1] < 0)] = (104, 84, 80)
    return rgb


face = M.Surface(v, f, lambda fi, b: mouth((v[f][fi] * b[:, :, None]).sum(1)))
two, _ = M.paint(v, f, face, FOUR)
c = ball.triangles_center
on = (np.abs(c[:, 2]) < 0.35) & (np.abs(c[:, 0]) < 12) & (c[:, 1] < 0)
check((two[on] == 2).mean() > 0.9 and (two[(np.abs(c[:, 2]) > 3)] == 1).all(), f"the mouth is one line: {(two[on] == 2).mean():.2f}")
# a stain the inspection named gets the colour round it; the same black elsewhere stays
names = [{"name": x} for x in ("white", "black", "yellow", "red")]
st = D.stains([{"view": "back-left", "kind": "color", "what": "There is an irregular black patch on the back of the red head"},
               {"view": "back-upper", "kind": "color", "what": "a black patch that does not belong there"}, {"view": "front", "kind": "broken", "what": "the black ear is torn"}], names)
check([(q["from"], q["to"]) for q in st] == [(2, 4), (2, None)] and st[1]["seen"][0][1] > 0.9, f"{st}")
lab2, k = M.cover(v, f, lab, st[1:])
check(k == 1 and [int(np.bincount(lab2[u @ np.array(a, float) > 0.985]).argmax()) for a, _ in SPOTS] == [1, 4, 4, 2, 3], f"only the patch at the back: {k}")
check(M.cover(v, f, lab, [])[1] == 0, "nothing named, nothing done")
print(f"check_5702_joined: {n} checks passed")
