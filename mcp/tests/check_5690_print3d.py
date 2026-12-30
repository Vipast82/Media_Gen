"""5.69.0: things to print in four colours (print3d.py, printshape.py, printmodel.py, print3mf.py, printcheck.py). The solids,
the files and the pictures are made for real; the language model, the picture and model steps and the slicer are stand-ins."""
import io, json, os, re, sys, tempfile, threading, zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build"))
d = tempfile.mkdtemp()
os.makedirs(d + "/st/jobs", exist_ok=True); os.makedirs(d + "/out", exist_ok=True)
os.environ.setdefault("STATE_DIR", d + "/st"); os.environ.setdefault("OUTPUT_ROOT", d + "/out")
os.makedirs(os.environ["STATE_DIR"] + "/jobs", exist_ok=True)
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from pathlib import Path  # noqa: E402
import server as S  # noqa: E402
import print3d as D, print3mf, printcheck, printmodel as M, printsetup as U, printshape as P, printsize as Z  # noqa: E402

n = 0


def check(ok, what):
    global n
    n += 1
    if not ok:
        raise SystemExit(f"FAILED: {what}")


def refused(fn, *words):
    try:
        fn()
    except (ValueError, RuntimeError) as exc:
        check(all(w.lower() in str(exc).lower() for w in words), f"the refusal says why: {words} in {exc}")
        return
    raise SystemExit(f"FAILED: not refused ({words})")


# ---- colours
check(U.colour("matte dark blue")["hex"] == "#16305E" and U.colour("Snow #f4f4f0") == {"name": "Snow", "hex": "#F4F4F0"}, "names and hex values")
check(U.colour("teal")["hex"] == "#008080" and [c["name"] for c in U.filaments("black, white")[0]] == ["black", "white"], "CSS names, a list in text")
refused(lambda: U.colour("sparkly dream"), "hex")
refused(lambda: U.filaments(["red"] * 5), "4")

# ---- four spools are not always four colours
cols, sup = U.filaments("red, white PETG, matte black PLA, dissolvable support")
check([(c["slot"], c["name"], c.get("material")) for c in cols] == [(1, "red", None), (2, "white", "PETG"), (3, "matte black", "PLA Matte")], f"colours with their plastic: {cols}")
check(sup["slot"] == 4 and sup["material"] == "PVA" and sup["use"] == "support", f"the fourth spool is the support: {sup}")
for t, m in (("water-soluble", "PVA"), ("BVOH", "BVOH"), ("Support for PLA", "Support For PLA"), ("white PETG for supports", "PETG"), ("breakaway support", "Support For PLA")):
    check(U.filament(t)["material"] == m and U.filament(t)["use"] == "support", f"{t} is a support of {m}")
refused(lambda: U.filaments("PVA, red, BVOH"), "one of them")
refused(lambda: U.filament("PETG"), "no colour")
cols, sup = U.filaments(["red", "PVA", "blue"])
check([q["material"] for q in U.loaded(*U.place(cols, sup), "PLA")] == ["PLA", "PVA", "PLA"] and cols[1]["slot"] == 3, "a support in the middle keeps its place")
c2, s2 = U.place([{"hex": "#FFFFFF"}, {"hex": "#000000"}], {"material": "PVA", "slot": 1})
check([c["slot"] for c in c2] == [2, 3] and s2["slot"] == 1, "colours take the free places")
check(any("ABS" in t for _, t in U.problems([{"material": "ABS"}], {"material": "PVA"}, "PLA", 0.4)) and U.problems([{}], {"material": "PVA"}, "PLA", 0.2)[0][0] == "fail"
      and not U.problems([{}], {"material": "PETG"}, "PLA", 0.4) and any("fast" in t for _, t in U.problems([{}], {"material": "PLA"}, "PLA", 0.4)), "what does not go together is said")
pl = U.support_plan({}, {"material": "PVA", "slot": 4}, True)
check(pl["whole"] and pl["slot"] == 4 and "soak" in U.support_words(pl, {"material": "PVA", "slot": 4}), "a dissolving support is made wholly of it")
check(not U.support_plan({"support_use": "interface"}, {"material": "PVA", "slot": 4}, True)["whole"] and not U.support_plan({}, {"material": "PETG", "slot": 2}, True)["whole"],
      "a skin only, when asked for or when it snaps off")
check(U.support_plan({"supports": "none"}, None, True) == {"on": False} and U.support_plan({}, None, False) == {"on": False} and U.support_plan({"supports": "everywhere"}, None, False)["on"],
      "none, not needed, everywhere")
check(U.support_plan({}, None, True, 0)["type"] == "tree(auto)" and U.support_plan({}, None, True, 1)["type"] == "normal(auto)", "the second try is another kind")

# ---- sizes: units, words, and measured on the solids
check([Z.length(x, "w") for x in (90, "90 mm", "9 cm", "3 1/2 in", '3.5"', "1/2 in")] == [90, 90, 90, 88.9, 88.9, 12.7] and Z.length(2, "w", "in") == 50.8, "sizes with their units")
refused(lambda: Z.length("large", "width"), "width")
check([d["mm"] for d in Z.from_text("a box 4 x 2 x 1 1/2 in, blue")] == [101.6, 50.8, 38.1] and Z.from_text("height 90 mm")[0]["of"] == "height" and not Z.from_text("a hole 5 mm wide"), "sizes in words")
rows = [{"name": "hole", "value": 5, "unit": "mm", "of": "other", "kind": "diameter"}, {"name": "made up", "value": 77, "of": "other"}, {"name": "bend", "value": "1/4", "unit": "in", "kind": "radius"}]
check([(d["name"], d["mm"]) for d in Z.from_answer(rows, "a 5 mm hole and a 1/4 in radius")] == [("hole", 5), ("bend", 12.7)], "a size the user never wrote is dropped; a radius becomes a diameter")
check([d["id"] for d in Z.merge([Z.dim("w", 10, "width")], [Z.dim("wide", 12, "width"), Z.dim("hole", 5)])] == ["D1", "D2"], "the first to name the width wins")

# ---- a design is checked before it is built, and says which part is wrong
TAG = {"title": "tag", "colors": [{"name": "blue", "hex": "#1F4FC4"}, {"name": "white", "hex": "#F4F4F0"}], "parts": [
    {"id": "plate", "shape": "box", "size": [60, 24, 3.2], "round": 6, "chamfer": 0.6},
    {"id": "hole", "shape": "cylinder", "op": "cut", "d": 5, "h": 10, "at": [-23, 0, -2]},
    {"id": "name", "shape": "text", "color": 2, "text": "MILO", "on": "plate", "face": "top", "height": 12, "depth": 0.8, "offset": [5, 0]}]}


def part(i, **kw):
    t = json.loads(json.dumps(TAG)); t["parts"][i].update(kw); return t


refused(lambda: P.normalise(part(0, shape="blob")), "part plate", "shape")
refused(lambda: P.normalise(part(2, on="nothing")), "part name", "plate")
refused(lambda: P.normalise(part(2, color=3)), "part name", "color")
refused(lambda: P.normalise(part(0, size=[60, float("nan"), 3])), "number")
refused(lambda: P.build(P.normalise(part(1, at=[200, 0, 0]))), "part hole", "touches nothing")
b = D.build_all(P.normalise(TAG), None, None, 0.4, 0.2)
check([s["color"] for s in b["solids"]] == [1, 2] and b["check"]["size_mm"] == [60.0, 24.0, 4.0], "plate and letters, 4 mm high in all")
vol = sum(s["solid"].volume() for s in b["solids"])
check(abs((b["solids"][0]["solid"] ^ b["solids"][1]["solid"]).volume()) < 1e-3, "two colours never share room")
check(not b["check"]["findings"], f"nothing to complain about: {b['check']['findings']}")
half = P.scaled(P.normalise(TAG), 0.5)
check(half["parts"][0]["size"] == [30, 12, 1.6] and half["parts"][2]["height"] == 6 and half["parts"][2]["depth"] == 0.8,
      "half the size; the depth of the letters stays")
for style, sign in (("engraved", -1), ("inlay", 0), ("raised", 1)):
    t = sum(s["solid"].volume() for s in P.build(P.normalise(part(2, style=style)))["solids"]) - sum(
        s["solid"].volume() for s in P.build(P.normalise({**TAG, "parts": TAG["parts"][:2]}))["solids"])
    check((abs(t) < 0.05) if sign == 0 else t * sign > 20, f"{style} letters change the volume by {t:.1f} mm3")
tiny = P.build(P.normalise(part(2, height=2.5, font="serif")))
check(any("stroke" in w for w in tiny["warnings"] + tiny["notes"]), "letters too thin for the nozzle are named")

# ---- new shapes, repeats, and sizes that are checked
PLATE = {"title": "p", "colors": ["#FFFFFF"], "parts": [{"id": "plate", "shape": "box", "size": [80, 40, 6]},
         {"id": "holes", "shape": "hole", "screw": "M4", "fit": "countersunk", "h": 6, "at": [0, 0, 0], "repeat": {"count": [2, 1], "step": [60, 0]}},
         {"id": "mid", "shape": "cylinder", "op": "cut", "d": 20, "h": 10, "at": [0, 0, -1]}, {"id": "post", "shape": "tube", "d": 12, "hole": 8, "h": 20, "at": [0, 14, 5]}],
         "measures": [{"dim": "D4", "is": "mid.d"}, {"dim": "D5", "is": "distance_y(mid, post)"}, {"dim": "D6", "is": "wall(post)"}, {"dim": "D7", "is": "left(mid)"}]}
dims = Z.merge([Z.dim("w", 80, "width"), Z.dim("d", 40, "depth"), Z.dim("h", 25, "height"), Z.dim("bore", 20), Z.dim("bore to post", 14), Z.dim("wall", 2), Z.dim("edge", 40)])
pn = P.normalise(PLATE)
b = D.build_all(pn, None, None, 0.4, 0.2, dims)
check(all(r["ok"] for r in b["dims"]) and not [q for q in b["check"]["findings"] if q["check"] == "dimension"], f"every size is right: {b['dims']}")
free = b["solids"][0]["solid"].slice(1).area()
check(abs(free - (80 * 40 - np.pi * (100 + 2 * 2.25 ** 2))) < 3, "two free M4 holes and the bore")
check(b["solids"][0]["solid"].slice(5.99).area() < free - 60, "the heads are sunk at the top")
off = D.build_all(P.normalise({**PLATE, "measures": PLATE["measures"][:2]}), None, None, 0.4, 0.2, Z.merge([Z.dim("w", 82, "width")], dims[1:]))["check"]["findings"]
check(any("should be 82 mm and is 80.00" in q["what"] for q in off) and sum("not measured" in q["what"] for q in off) == 2, f"wrong and unnamed sizes are said: {off}")
refused(lambda: P.normalise({**PLATE, "parts": [PLATE["parts"][0], {"shape": "hole", "screw": "M77", "h": 3}]}), "M3")
refused(lambda: P.build(P.normalise({**PLATE, "parts": [PLATE["parts"][0], {"id": "x", "shape": "hole", "screw": "M8", "fit": "cylinder_head", "h": 6}]})), "too thin")
turn = P.normalise({"title": "x", "colors": ["#FFFFFF"], "parts": [{"id": "v", "shape": "revolve", "points": [[0, 0], [15, 0], [15, 3], [5, 20], [0, 20]]},
                    {"id": "hook", "shape": "path", "d": 5, "points": [[0, 0, 18], [0, 0, 30], [12, 0, 36]]},
                    {"id": "feet", "shape": "cylinder", "d": 6, "h": 4, "repeat": {"ring": 30, "count": 6}}]})
b = D.build_all(turn, None, None, 0.4, 0.2)
check(abs(b["check"]["size_mm"][0] - 36) < 0.3 and b["check"]["pieces"] == 1 and b["check"]["size_mm"][2] > 38, f"turned, bent and set in a ring: {b['check']['size_mm']}")
half = P.scaled(turn, 0.5)
check(half["parts"][1]["points"][2] == [6, 0, 18] and half["parts"][2]["repeat"]["ring"] == 15, "all of it is scaled")
pic = Z.sheet(D.build_all(pn, None, None, 0.4, 0.2, dims), Z.check(dims, pn, D.build_all(pn, None, None, 0.4, 0.2))[1], pn["colors"], "plate", Path(d) / "sizes.png")
check(pic and Image.open(pic).size == (2000, 1400), "a drawing with the sizes")

# ---- the measurements
air = {"title": "x", "colors": ["#FFFFFF"], "parts": [{"id": "a", "shape": "box", "size": [20, 20, 5]},
                                                       {"id": "b", "shape": "sphere", "d": 6, "at": [0, 0, 20]}]}
f = {q["check"]: q["level"] for q in D.build_all(P.normalise(air), None, None, 0.4, 0.2)["check"]["findings"]}
check(f.get("floating") == "fail", "a ball in the air")
big = {"title": "x", "colors": ["#FFFFFF"], "parts": [{"id": "a", "shape": "box", "size": [300, 20, 5]}]}
f = D.build_all(P.normalise(big), None, None, 0.4, 0.2)["check"]["findings"]
check(any(q["check"] == "size" and "90%" in q["what"] for q in f), "too large, and the size it fits at")
tee = {"title": "x", "colors": ["#FFFFFF"], "parts": [{"id": "a", "shape": "box", "size": [10, 10, 20]}, {"id": "b", "shape": "box", "size": [60, 10, 4], "at": [0, 0, 19]}]}
bt = D.build_all(P.normalise(tee), None, None, 0.4, 0.2)
check(bt["check"]["supports"], "a T needs supports")
none = printcheck.supported(bt["solids"], bt["check"]["air"], np.zeros((0, 4)), 0.2)
check(none["share"] == 0 and abs(sum(q[3] for q in none["missing"]) - 500) < 60, f"without supports both arms are named: {none}")
gx, gy = np.meshgrid(np.arange(-30, 31), np.arange(-5, 6))
grid = np.c_[gx.ravel(), gy.ravel(), np.full(gx.size, 18.8), np.ones(gx.size)]
full = printcheck.supported(bt["solids"], [], grid, 0.2)
check(full["share"] > 0.99 and not full["missing"], "with a support under them nothing is")
left = printcheck.supported(bt["solids"], [], grid[grid[:, 0] < 0], 0.2)
check(0.3 < left["share"] < 0.7 and all(q[0] > 0 for q in left["missing"]), f"only the right arm is missing one: {left['missing']}")
v, f, skin = printcheck.support_mesh(grid)[0]
check(skin and len(f) == 2 * (2 * 61 * 11 + 2 * 61 + 2 * 11) and trimesh.Trimesh(v, f).is_watertight, "the supports as a closed block to draw")
chin = {"title": "x", "colors": ["#FFFFFF"], "parts": [{"id": "a", "shape": "box", "size": [10, 10, 30]}, {"id": "b", "shape": "box", "size": [30, 4, 4], "at": [10, 0, 24]},
        {"id": "c", "shape": "cone", "d": 0.5, "d2": 3, "h": 9, "at": [22, 0, 16]}]}
air = D.build_all(P.normalise(chin), None, None, 0.4, 0.2)["check"]["air"]
check(len(air) == 1 and abs(air[0][0] - (22 - 10)) < 1 and 15.9 < air[0][2] < 16.6, f"a tip that starts in the air is found: {air}")
sign = {"title": "x", "colors": ["#FFFFFF", "#000000"], "parts": [{"id": "a", "shape": "box", "size": [90, 8, 30]}, {"id": "t", "shape": "text", "text": "OPEN", "on": "a", "face": "front", "height": 16, "color": 2}]}
check(not D.build_all(P.normalise(sign), None, None, 0.4, 0.2)["check"]["supports"], "letters that stand out by 0.8 mm need none")
foil = {"title": "x", "colors": ["#FFFFFF"], "parts": [{"id": "a", "shape": "box", "size": [30, 30, 2]}, {"id": "b", "shape": "box", "size": [30, 0.4, 20], "at": [0, 0, 1]}]}
f = [q for q in D.build_all(P.normalise(foil), None, None, 0.4, 0.2)["check"]["findings"] if q["check"] == "thin"]
check(f and "0.40 mm" in f[0]["what"], f"a wall of one line, measured: {f}")

# ---- a model made printable: open at the bottom, painted, on a round foot; its colours follow it when it is moved
ball = trimesh.creation.icosphere(5, 1.0)
keepf = ball.triangles_center[:, 1] > -0.97
ball.update_faces(keepf)                                       # open: no closed surface
ball.remove_unreferenced_vertices()
rgb = np.where(ball.vertices[:, :1] > 0, [[208, 32, 32, 255]], [[244, 244, 240, 255]]).astype(np.uint8)
ball.visual = trimesh.visual.ColorVisuals(ball, vertex_colors=rgb)
glb = Path(d) / "ball.glb"
ball.export(str(glb))
fig = D.Figure(glb, 60)
check(fig.how == "holes closed" and max(abs(x - 60) for x in fig.size) < 1.6 and fig.solid.volume() > 0.93 * 4 / 3 * np.pi * 27000,
      f"closed, solid, 60 mm: {fig.size}, {fig.solid.volume():.0f}")
pal = M.choose_palette(fig.surface, 2)
check(len(pal) == 2 and U.contrast(*pal) > 60, f"red and white are found: {pal}")
cols = [{"name": "white", "hex": "#F4F4F0"}, {"name": "red", "hex": "#D02020"}]
des = P.normalise(D.base_design(fig, cols, "RED BALL", "auto", "ball"), None, True)
check([q["id"] for q in des["parts"]] == ["base", "words", "figure"] and des["parts"][1]["color"] != des["parts"][0]["color"], "words on a base in another colour")
b = D.build_all(des, fig, None, 0.4, 0.2)
check(not [q for q in b["check"]["findings"] if q["level"] == "fail"], "ball and base are one piece on the plate")
parts = D.coloured(des, b, fig, 0.4)
m = next(q for q in parts if q["labels"] is not None)
mid = m["vertices"][m["faces"]].mean(1)
right = m["labels"][mid[:, 0] > 1.5]
check((right == 2).mean() > 0.99 and (m["labels"][mid[:, 0] < -1.5] == 1).mean() > 0.99, "the red half is red where it stands now")
spun = P.normalise({"title": "x", "colors": cols, "parts": [{"id": "f", "shape": "model", "rotate": [0, 0, 180], "scale": 0.5}]}, None, True)
b2 = D.build_all(spun, fig, None, 0.4, 0.2)
q2 = D.coloured(spun, b2, fig, 0.4)[0]
mid = q2["vertices"][q2["faces"]].mean(1)
check((q2["labels"][mid[:, 0] < -1] == 2).mean() > 0.99 and abs(b2["check"]["size_mm"][0] - 30) < 1, "turned and halved, its colours turn with it")

# ---- the .3mf: written, read back, colours and all
f3 = Path(d) / "x.3mf"
print3mf.write(f3, "ball & co", parts, cols)
back = print3mf.read(f3)
check(back["colors"] == ["#F4F4F0", "#D02020"] and len(back["faces"]) == sum(len(q["faces"]) for q in parts), "every triangle comes back")
want = np.concatenate([q["labels"] if q["labels"] is not None else np.full(len(q["faces"]), q["color"]) for q in parts])
check((back["labels"] == want).all(), "every triangle on its filament")
with zipfile.ZipFile(f3) as z:
    check("<plate>" in z.read("Metadata/model_settings.config").decode() and "Snapmaker_Orca-" in z.read("3D/3dmodel.model").decode(),
          "a plate, or Snapmaker Orca crashes; its name, or it leaves the settings out")
bad = Path(d) / "bad.3mf"
with zipfile.ZipFile(bad, "w") as z:
    z.writestr("3D/3dmodel.model", '<?xml version="1.0"?><!DOCTYPE a [<!ENTITY x "y">]><model/>')
refused(lambda: print3mf.read(bad), "document type")


# ---- the tools, from the call to the files
class Slicer(BaseHTTPRequestHandler):
    specs: list = []
    bodies: list = []
    under: list = []                       # what the next answers hold as supports (n x 4 in mm round the plate's middle)
    fail = False

    def log_message(self, *a): pass

    def _send(self, body, code=200, kind="application/json"):
        self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body))); self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(json.dumps({"ok": True, "version": "2.4.1"} if self.path == "/health" else
                              {"colours": [{"filament": "Snapmaker PLA", "name": "Red", "hex": "#D02525"}]}).encode())

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        Slicer.specs.append(json.loads(self.headers["X-Spec"]))
        Slicer.bodies.append(body)
        if Slicer.fail:
            return self._send(b'{"error": "no such profile"}', 400)
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w") as z:
            z.writestr("project.3mf", body)
            if Slicer.under:
                q = (Slicer.under.pop(0) + [135.5, 136, 0, 0]) * [10, 10, 100, 1]
                z.writestr("supports.bin", np.round(q).astype("<i2").tobytes())
            z.writestr("result.json", json.dumps({"ok": True, "printer": "Snapmaker U1 (0.4 nozzle)", "profile": "0.20mm Standard", "seconds": 5400,
                                                  "grams": 20.0, "tower_grams": 9.0, "support_grams": 0, "changes": 40, "warnings": [], "support_filaments": [json.loads(self.headers["X-Spec"])["supports"]["slot"]] if (json.loads(self.headers["X-Spec"]).get("supports") or {}).get("slot") else []}))
        self._send(out.getvalue(), kind="application/zip")


srv = HTTPServer(("127.0.0.1", 0), Slicer)
threading.Thread(target=srv.serve_forever, daemon=True).start()
D.compare = lambda *a: ([], {})                    # 5.72.0: these count the slices of the print itself; the comparison is check_5720_options
D.SLICER_URL = f"http://127.0.0.1:{srv.server_port}"
D.PRINT_FILAMENTS = ""
asked, answers, finals, looked = [], [], [], []


# the inspection: sixteen sides and four close-ups; the pictures are stand-ins here (one real round is drawn in check_5700_print3d.py)
import printreview as R  # noqa: E402
inspections, doubts, real_pictures = [], [], R.pictures


def fake_pictures(glb, work):
    import mesh_tools as T
    one = {v[0]: Path(d) / "blank.png" for v in T.REVIEW_VIEWS} | {f"{s}-{h}": Path(d) / "blank.png" for s in ("front", "back") for h in ("upper", "lower")}
    Image.new("RGB", (32, 32)).save(d + "/blank.png")
    names = list(one)
    return {"groups": [(names[i:i + 4], Path(d) / "blank.png") for i in range(0, len(names), 4)], "one": one, "sheet": Path(d) / "blank.png"}


R.pictures = fake_pictures


def inspector(system, content):
    """Nothing wrong anywhere, unless a test put a round of faults ({view: [faults]}) into `inspections`."""
    text = content[-1]["text"]
    if system == R.SURE_SYSTEM:
        return {"real": not any(x in text for x in doubts)}
    names = [x.strip() for x in re.search(r"The pictures: ([^.]*)\.", text)[1].split(",")]
    now = inspections[0] if inspections else {}
    out = {"views": [{"view": x, "seen": "a print", "problems": now.get(x, [])} for x in names]}
    if "back upper" in names and inspections:
        inspections.pop(0)
    return out


def llm(system, content, *a, **kw):
    if system in (R.REVIEW_SYSTEM, R.SURE_SYSTEM):
        return inspector(system, content)
    if system == D.FINAL_SYSTEM:
        looked.append(content)
        return finals.pop(0) if finals else {"ok": True, "summary": "it looks as asked"}
    if system == D.BRIEF_SYSTEM and not (answers and isinstance(answers[0], dict) and "way" in answers[0]):
        return {}
    asked.append((system, content))
    r = answers.pop(0)
    return r(content) if callable(r) else json.loads(json.dumps(r))


S._llm_json, S._llm_ready = llm, lambda: True
lib = S.library_names("personal")[0]


def run(tool, **kw):
    cap = S.capture_job(tool, library=lib, **kw)
    jid = S.create_child("none", cap)
    with S._lock:
        S._jobs[jid]["parent"] = None
    S.LOCAL_RUNNERS[cap["workflow"]](None, jid)
    j = S._get(jid)
    check(j["status"] == "done", f"{tool} ended {j['status']}: {j.get('error')}")
    check(not answers, f"{tool}: every prepared answer was used")
    return cap, j


# drawing needs Chromium; without it a plain picture stands in, and only the colours of the preview go unchecked
import mesh_tools  # noqa: E402
g0 = Path(d) / "probe.glb"
D.write_glb(D.coloured(P.normalise(TAG), D.build_all(P.normalise(TAG), None, None, 0.4, 0.2), None, 0.4), TAG["colors"], g0)
drawn = mesh_tools.thumbnail(g0, Path(d) / "probe", Path(d) / "probe.png") is not None
if not drawn:
    def flat(model, work, dest, *a, **kw):
        Image.new("RGB", (768, 768), "#888888").save(dest); return dest
    mesh_tools.thumbnail = mesh_tools.angles_sheet = flat

# a design that cannot be built goes back with the reason; the look corrects a misspelt word
wrong = part(2, text="MLIO")
answers += [{"way": "shape"}, part(1, at=[200, 0, 0]), wrong, {"ok": False, "problems": ["misspelt"], "design": TAG}, {"ok": True}]
cap, j = run("create_3d_print", prompt="a key tag for Milo", words="MILO", filaments=["blue", "white"])
check(cap["workflow"] == "print3d" and "touches nothing" in asked[2][1], "the reason went back to the model")
check(len(looked) == 1 and any("looked at by" in x and "as asked" in x for x in j["notes"]), "the vision model looks at the finished print, and the notes say who")
check(j["print3d"]["design"]["parts"][2]["text"] == "MILO" and any("misspelt" in x for x in j["notes"]) and not j.get("warning"), f"corrected: {j['notes']}")
check(list(j["files"])[0] == "print_3mf" and {"glb", "stl", "preview_png", "angles_png", "report_json"} <= set(j["files"]), f"files: {list(j['files'])}")
check(any("1 h 30 min" in x and "40 filament changes" in x for x in j["notes"]) and any("prime tower" in x and "several copies" in x for x in j["notes"]),
      "time, filament and the tower's share")
sp = Slicer.specs[-1]
check(sp["layer"] == 0.2 and [q["hex"] for q in sp["filaments"]] == ["#1F4FC4", "#F4F4F0"] and sp["supports"] is False, f"what the slicer was told: {sp}")
check(S._media(j["id"], "print", "m").endswith(".3mf") and S._media(j["id"], "model", "m").endswith(".glb"), "the print for print tools, the .glb for the others")
png = Image.open(S._url_to_path(j["files"]["preview_png"])).convert("RGB")
a = np.asarray(png).reshape(-1, 3).astype(int)
check(not drawn or ((a[:, 2] - a[:, 0]) > 60).mean() > 0.05, "the preview shows a blue tag")

# still misspelt after the look: said, not hidden
answers += [wrong, {"ok": True}]
_, j2 = run("create_3d_print", prompt="tag", words="MILO", kind="shape")
check("not on it as given" in j2.get("warning", ""), "a misspelt word is a warning")

# the change is made on the design, and the slicer being away costs only the test slice
new = json.loads(json.dumps(j["print3d"]["design"])); new["parts"][0]["size"] = [70, 24, 3.2]
answers += [new, {"ok": True}]
D.SLICER_URL, was = "", D.SLICER_URL
cap, j3 = run("edit_3d_print", model=j["id"], change="10 mm longer")
check(cap["workflow"] == "print3d_edit_light" and "MILO" in asked[-2][1] and j3["print3d"]["size_mm"][0] == 70, "the earlier design is changed")
check(any("not sliced" in x for x in j3["notes"]), "it says that it was not sliced")
D.SLICER_URL = was
_, j4 = run("edit_3d_print", model=j3["id"], filaments=["red"], size_mm=35)
check([c["name"] for c in j4["print3d"]["colors"]] == ["red", "white"] and abs(j4["print3d"]["size_mm"][0] - 35) < 0.1, "new filament, half the size, no model asked")
Slicer.fail = True
_, j5 = run("edit_3d_print", model=j3["id"], filaments=["red"])
check("NOT sliced" in j5["warning"] and "no such profile" in j5["warning"], "a failed test slice is a warning, the files are there")
Slicer.fail = False
refused(lambda: S.capture_job("edit_3d_print", model=j["id"], library=lib), "what to change")

# three colours and a dissolvable support: said in words, set in the project, and checked in the sliced file
arm = {"title": "arm", "colors": [], "parts": [{"id": "a", "shape": "box", "size": [12, 12, 30]}, {"id": "b", "shape": "box", "color": 3, "size": [60, 12, 4], "at": [0, 0, 28]}]}
gx, gy = np.meshgrid(np.arange(-30, 31), np.arange(-6, 7))
good = np.c_[gx.ravel(), gy.ravel(), np.full(gx.size, 27.8), np.ones(gx.size)]
brief = {"way": "shape", "filaments": [{"color": "red"}, {"color": "white"}, {"color": "black"}, {"color": None, "material": "PVA", "support": True}], "max_colors": 3,
         "dimensions": [{"name": "arm length", "value": 60, "unit": "mm", "of": "width"}]}
answers += [brief, {**arm, "colors": ["#FFFFFF"]}, {"ok": True}]
Slicer.under[:] = [good[good[:, 0] < 0], good]; k0 = len(Slicer.specs)
_, s1 = run("create_3d_print", prompt="an arm 60 mm wide. I have 3 colors, red, white and black, and dissolvable support")
one, two = Slicer.specs[k0:]
check([q["material"] for q in one["filaments"]] == ["PLA", "PLA", "PLA", "PVA"] and one["supports"]["slot"] == 4 and one["supports"]["whole"], f"the fourth spool is told to be the support: {one}")
check(one["supports"]["small"] is False and two["supports"]["small"] is True, "sliced again because the first left an arm hanging")
check(any("every hanging place has a support" in x for x in s1["notes"]) and any("filament 4 dissolvable support PVA" in x for x in s1["notes"]) and not s1.get("warning"), f"notes: {s1['notes']} {s1.get('warning')}")
check({"supports_glb", "sizes_png"} <= set(s1["files"]) and s1["print3d"]["support"]["material"] == "PVA", f"files: {list(s1['files'])}")
check("NOT a color" in json.dumps(asked[-2][1]) and "D1 arm length = 60 mm" in json.dumps(asked[-2][1]), "the model is told what is loaded and which sizes count")
check(any("arm length 60 mm" in x for x in s1["notes"]), "the size was measured")
with zipfile.ZipFile(io.BytesIO(Slicer.bodies[-1])) as z:
    ps = json.loads(z.read("Metadata/project_settings.config"))
check(ps["filament_type"] == ["PLA", "PLA", "PLA", "PVA"], "and the .3mf names the kinds")

# supports that are still missing are a warning; the set-up of the earlier print stays when it is changed
Slicer.under[:] = [good[good[:, 0] < 0], good[good[:, 0] < 0]]
_, s2 = run("edit_3d_print", model=s1["id"], strength="strong", copies=3)
sp = Slicer.specs[-1]
check(sp["supports"]["slot"] == 4 and sp["infill"] == 35 and sp["walls"] == 4 and "hang without a support" in s2["warning"], f"kept and changed: {sp} {s2.get('warning')}")
with zipfile.ZipFile(io.BytesIO(Slicer.bodies[-1])) as z:
    check(z.read("3D/3dmodel.model").decode().count("<item ") == 3 and z.read("Metadata/model_settings.config").decode().count("<model_instance>") == 3, "three copies on one plate")
check(len(D.spots_for(50, [100, 100, 5], True)) == 2 and len(D.spots_for(50, [100, 100, 5], False)) == 4 and len(D.spots_for(6, [40, 40, 5], True)) == 6, "no more copies than fit")
_, s3 = run("edit_3d_print", model=s1["id"], supports="none")
check(Slicer.specs[-1]["supports"] is False and "switched off" in s3["warning"], "switched off by the user: said, with what hangs")

# the last look: what is wrong is a warning with the words for the repair; "more" slices again with other supports
finals += [{"ok": False, "summary": "an arm", "problems": ["the left end hangs"], "supports": "more", "change": "add a brace"}]
Slicer.under[:] = [good, good]; k0 = len(Slicer.specs)
_, s4 = run("edit_3d_print", model=s1["id"], quality="draft")
check(len(Slicer.specs) == k0 + 2 and Slicer.specs[-1]["layer"] == 0.28 and "left end hangs" in s4["warning"] and "add a brace" in s4["warning"], f"{s4['warning']}")
S.PROMPT_LLM_VISION = False
_, s5 = run("edit_3d_print", model=s1["id"], supports="none")
check(any("NOT looked at" in x for x in s5["notes"]), "nobody looked: said")
refused(lambda: S.capture_job("create_3d_print", library=lib, drawing="upload:x.png"), "drawing", "sees pictures")
S.PROMPT_LLM_VISION = True

# a drawing: read twice, a doubtful size is named, a design that is off goes back with both numbers
import bodymotion  # noqa: E402
bodymotion.likeness_check = lambda *a, **k: None
S.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
Image.new("RGB", (900, 600), "white").save(S.UPLOAD_DIR / "abc_plan.png")
one = {"unit": "in", "shape": "a plate with one hole", "dimensions": [{"name": "plate width", "value": 3, "of": "width"}, {"name": "plate depth", "value": "1 1/2", "of": "depth"},
       {"name": "hole", "value": "1/4", "of": "other", "kind": "diameter"}], "unclear": []}
two = {**one, "dimensions": one["dimensions"][:2] + [{"name": "thickness", "value": "1/8", "of": "height"}]}
plan = {"title": "plate", "colors": ["#FFFFFF"], "parts": [{"id": "p", "shape": "box", "size": [76.2, 38.1, 3.175]}, {"id": "h", "shape": "cylinder", "op": "cut", "d": 6.35, "h": 9, "at": [0, 0, -1]}],
        "measures": [{"dim": "D3", "is": "h.d"}]}
bad = json.loads(json.dumps(plan)); bad["parts"][0]["size"][0] = 70
answers += [{"way": "figure"}, one, two, bad, plan, {"ok": True}]
_, z1 = run("create_3d_print", drawing="upload:abc_plan.png")
check("should be 76.2 mm and is 70.00 mm" in json.dumps(asked[-2][1]) and z1["print3d"]["size_mm"][:2] == [76.2, 38.1], f"the wrong width went back: {z1['print3d']['size_mm']}")
check(any("one of two readings" in x and "hole 6.35 mm" in x for x in z1["notes"]) and all(r["ok"] for r in z1["print3d"]["dimensions"]), f"{z1['notes']}")
check(len([c for c in asked[-4][1] if c.get("type") == "image_url"]) == 5, "the second reading sees the quarters enlarged")
check("dissolvable" in D.guide_text() and "get_3d_print_guide" in {t.name for t in S.mcp._tool_manager.list_tools()}, "the guide for chat programs")

# a figure: picture and sculpture are steps of the job; then solid, words on a base, and a change that needs a new sculpture
steps = []


def child(client, jid, prod, key, tool, label, **kw):
    steps.append((tool, kw))
    folder = S._dest(lib, "3d")
    if tool == "generate_3d_model":
        out = folder / f"s_{len(steps)}.glb"; out.write_bytes(glb.read_bytes()); return {"id": "x", "files": {"glb": S._url(out)}}
    out = folder / f"p_{len(steps)}.png"; Image.new("RGB", (64, 64), "red").save(out); return {"id": "x", "files": {"png": S._url(out)}}


import assembly3d  # noqa: E402
assembly3d._child = child
answers += [{"way": "figure", "subject": "a round red and white ball", "words": "BALL", "size_mm": None, "base": False}]
_, k = run("create_3d_print", prompt="a red and white ball that says BALL", filaments=["white", "red"], size_mm=80, size_of="height")
check([t for t, _ in steps] == ["generate_image", "generate_3d_model"] and "white, red" in steps[0][1]["prompt"], "a plain picture in the filaments' colours, then the model")
check([q["id"] for q in k["print3d"]["design"]["parts"]] == ["base", "words", "figure"] and abs(k["print3d"]["size_mm"][2] - 80) < 0.5, f"80 mm with its base: {k['print3d']['size_mm']}")
steps.clear()
answers += [lambda c: {**k["print3d"]["design"], "reshape": "add a hat"}]
cap, k2 = run("edit_3d_print", model=k["id"], change="give it a hat")
check(cap["workflow"] == "print3d_edit" and [t for t, _ in steps] == ["edit_image", "generate_3d_model"] and "add a hat" in steps[0][1]["prompt"], "a change of form is sculpted again")
steps.clear()
answers += [k["print3d"]["design"], {"ok": True}]
_, k3 = run("edit_3d_print", model=k["id"], change="nothing much")
check(not steps and np.allclose(k3["print3d"]["size_mm"], k["print3d"]["size_mm"], atol=0.3), "the same sculpture at the same size")

# a file from anywhere
S.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
(S.UPLOAD_DIR / "abc_ball.3mf").write_bytes(f3.read_bytes())
_, c = run("check_3d_print", model="upload:abc_ball.3mf")
check([q["hex"] for q in c["print3d"]["colors"]] == ["#F4F4F0", "#D02020"], "a .3mf keeps its own filaments")
refused(lambda: S.capture_job("create_3d_print", library=lib), "prompt")
refused(lambda: S.capture_job("create_3d_print", library=lib, prompt="x", material="chocolate"), "PLA")
refused(lambda: S.capture_job("create_3d_print", library=lib, prompt="x", nozzle=0.5), "nozzle")
S._llm_ready = lambda: False
refused(lambda: S.capture_job("create_3d_print", library=lib, prompt="a sign"), "LLM")

# ---- a logo traced in the filaments' colours
logo = Path(d) / "logo.png"
im = Image.new("RGB", (400, 400), "white"); dr = ImageDraw.Draw(im)
dr.ellipse([40, 40, 360, 360], fill="#D02020"); dr.rectangle([160, 160, 240, 240], fill="#1F4FC4")
im.save(logo)
badge = {"title": "badge", "colors": ["#F4F4F0", "#D02020", "#1F4FC4"], "parts": [
    {"id": "disc", "shape": "cylinder", "d": 50, "h": 3}, {"id": "logo", "shape": "picture", "on": "disc", "size": [40, 40], "style": "inlay", "depth": 0.8}]}
b = P.build(P.normalise(badge, None, False, True), None, logo)
vols = {s["color"]: s["solid"].volume() for s in b["solids"]}
check(abs(vols[2] / 0.8 - (np.pi * 16 ** 2 - 64)) < 15 and abs(vols[3] / 0.8 - 64) < 4, f"the disc and the square in their sizes: {vols}")
print(f"{n} checks passed")
