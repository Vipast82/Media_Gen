"""5.70.0: ready-made parts for prints (printparts.py), pieces with pins, laying and thickening (printsplit.py), and the tools with them.
The solids and files are made for real; the language model and the slicer are stand-ins."""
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
import print3d as D, printcheck, print3mf, printmodel as M, printsetup as U, printshape as P, printsize as Z, printparts as Q, printsplit as X  # noqa: E402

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



import manifold3d as mf  # noqa: E402


def design(*parts, colors=("#F4F4F0", "#202020"), **kw):
    return {"title": "t", "colors": list(colors), "parts": list(parts), **kw}


def solids(d, **kw):
    r = P.build(P.normalise(d, has_picture=bool(kw.get("picture"))), **kw)
    P.ground(r["solids"])
    return r


# ---- a QR code says what it should, or is refused with the size it needs
plate = {"id": "plate", "shape": "box", "size": [70, 70, 4]}
code = {"id": "code", "shape": "qr", "text": "https://example.com/menu", "on": "plate", "color": 2, "size": 50}
r = solids(design(plate, code))
dark = Q.qr_modules(code["text"])
check(Q.qr_read(dark) == code["text"] and any("read back" in x for x in r["notes"]), "the code reads back")
qs = next(x["solid"] for x in r["solids"] if x["id"] == "code")
check(abs(qs.volume() - dark.sum() * (50 / len(dark)) ** 2 * 0.8) < 0.03 * qs.volume(), "every dark square is there, 0.8 mm deep")
refused(lambda: solids(design(plate, {**code, "size": 12})), "at least", "mm wide")
refused(lambda: solids(design(plate, {**code, "size": 66})), "free light ground")
refused(lambda: solids(design(plate, {**code}, colors=("#202020", "#F4F4F0"))), "dark code")
refused(lambda: solids(design(plate, code, {"id": "knob", "shape": "cylinder", "d": 12, "h": 10})), "covers")
check(not any("s3cret" in x for x in solids(design({**plate, "size": [90, 90, 4]}, {**code, "size": 60, "text": "WIFI:T:WPA;S:home;P:s3cret;;"}))["notes"]), "a Wi-Fi password is not repeated in the notes")

# ---- a photo as a relief: bright is high, a lithophane the other way round, both closed
im = Image.fromarray(np.tile(np.linspace(0, 255, 400).astype("uint8"), (300, 1)))
im.save(d + "/ramp.png")
for mode, high_right in (("relief", True), ("lithophane", False)):
    m = solids(design({"id": "p", "shape": "relief", "mode": mode, "size": [100, 100], "border": 0}), picture=Path(d + "/ramp.png"))["solids"][0]["solid"]
    b = m.bounding_box()
    left, right = (m ^ mf.Manifold.cube((10, 200, 20)).translate((x, -100, 0)) for x in (-50, 40))
    check(abs(b[3] - b[0] - 100) < 0.1 and abs(b[4] - b[1] - 75) < 0.1 and (right.volume() > left.volume()) == high_right, f"{mode}: proportions and direction")
up = solids(design({"id": "p", "shape": "relief", "mode": "lithophane", "size": [80, 80], "stand": True}, {"id": "foot", "shape": "box", "size": [84, 26, 4]}), picture=Path(d + "/ramp.png"))
c = printcheck.check(up["solids"])
check(abs(c["size_mm"][2] - 60) < 0.3 and not c["supports"] and not any(f["level"] == "fail" for f in c["findings"]), f"it stands without supports: {c['size_mm']}")
Image.new("L", (50, 50), 90).save(d + "/flat.png")
refused(lambda: solids(design({"id": "p", "shape": "relief", "size": [80, 80]}), picture=Path(d + "/flat.png")), "light and dark")
refused(lambda: P.normalise(design({"id": "p", "shape": "relief", "size": [80, 80]})), "no picture")

# ---- a thread turns into its nut with room all round, right-handed, and hangs over by no more than 45 degrees
for prof in ("print", "metric"):
    q = P.normalise(design({"id": "s", "shape": "thread", "d": 20, "h": 20, "profile": prof}))["parts"][0]
    bolt, nut = Q.thread(q, False), mf.Manifold.cylinder(20, 15) - Q.thread(q, True)
    check((bolt ^ nut).volume() < 1e-3 and 0.1 < bolt.min_gap(nut, 2) < 0.31, f"{prof}: bolt and nut do not touch")
    check((bolt.rotate((0, 0, 90)).translate((0, 0, q["pitch"] / 4)).trim_by_plane((0, 0, 1), 4).trim_by_plane((0, 0, -1), -16) ^ nut).volume() < 1e-2, f"{prof}: a quarter turn moves it up a quarter pitch")
    check((bolt.rotate((0, 0, 90)) ^ nut).volume() > 10, f"{prof}: turned without moving up it is stopped")
c = printcheck.check([{"id": "s", "solid": mf.Manifold.cylinder(12, 27) - Q.thread({"d": 44, "pitch": 4, "h": 12, "profile": "print", "gap": 0.3}, True)}])
check(not c["supports"], f"a lid's thread needs no support: {c['overhang_mm2']}")

# ---- gears mesh, Gridfinity parts seat and stack
a, b2 = (P._extrude(Q.gear_outline(2, z, 0.15), 5) for z in (20, 12))
check(max((a.rotate((0, 0, t)) ^ b2.rotate((0, 0, 195 - t * 20 / 12)).translate((32, 0, 0))).volume() for t in range(0, 40, 4)) < 0.01, "two gears turn without touching")
grid = lambda **k: Q.gridfinity(P.normalise(design({"id": "g", "shape": "gridfinity", **k}))["parts"][0])                # noqa: E731
f, pl = grid(units=[2, 1], high=3, divide=[2, 1], magnets=True), grid(units=[2, 1], kind="plate")
fb = f.bounding_box()
check(abs(fb[3] - fb[0] - 83.5) < 0.01 and abs(fb[4] - fb[1] - 41.5) < 0.01 and abs(pl.bounding_box()[3] - 42) < 0.01, "the standard's outer sizes")
check((f.translate((0, 0, 0.02)) ^ pl).volume() < 0.01 and f.translate((0, 0, 0.02)).min_gap(pl, 1) < 0.4 and (f.translate((0, 0, 21.05)) ^ f).volume() < 0.01, "a bin sits in the plate and on a bin")
check(len(f.decompose()) == 1 and len(pl.decompose()) == 1, "each is one piece")
refused(lambda: P.scaled(P.normalise(design({"id": "g", "shape": "gridfinity", "units": [1, 1]})), 1.5), "fixed sizes")

# ---- the room between parts is one setting, read when it is used
old = Q.PRINT_GAP
Q.PRINT_GAP = 0.45
check(P.normalise(design({"id": "s", "shape": "thread", "d": 20, "h": 20}))["parts"][0]["gap"] == 0.45 and "0.45 mm of room" in D._sys(D.DESIGN_SYSTEM) and "@GAP@" not in D._sys(D.LOOK_SYSTEM), "PRINT_GAP reaches shapes and prompts")
Q.PRINT_GAP = old
r = solids(Q.fit_test())
check(len(printcheck.check(r["solids"])["findings"]) <= 1 and not r["warnings"], "the fit test prints as it is")
hole = r["solids"][0]["solid"].slice(4.0)
check([round(0.5 * (max(np.asarray(p)[:, 0]) - min(np.asarray(p)[:, 0])) - 5, 2) for p in sorted((p for p in hole.to_polygons() if np.ptp(np.asarray(p)[:, 0]) < 12), key=lambda p: np.asarray(p)[:, 0].mean())]
      == [0.1, 0.2, 0.3, 0.4, 0.5], "its holes have 0.1 to 0.5 mm of room")

# ---- lying on the side that needs the fewest supports, and a sculpture's colours go with it
tee = mf.Manifold.cube((60, 60, 5), True).translate((0, 0, 50)) + mf.Manifold.cube((10, 10, 50), True).translate((0, 0, 25))
t = X.best_turn([{"solid": tee}])
check(t["after"]["support_cm3"] < 0.1 < t["before"]["support_cm3"] and tee.rotate(tuple(t["turn"])).slice(tee.rotate(tuple(t["turn"])).bounding_box()[2] + 1).area() > 3000, f"a table goes on its top: {t}")
check(X.best_turn([{"solid": mf.Manifold.cube((20, 20, 20))}])["turn"] == [0, 0, 0], "what stands well stays")
for v in ((1, 0, 0), (0, 1, 0), (0.6, 0, 0.8), (0.48, 0.6, -0.64)):
    check(np.allclose(X.matrix(X._down(np.array(v, float))) @ np.array(v, float), [0, 0, -1], atol=1e-3), "a side is turned to the plate")
    p = mf.Manifold.cube((1, 2, 3)).rotate(tuple(X._down(np.array(v, float)))).bounding_box()
    q = np.array([[x, y, z] for x in (0, 1) for y in (0, 2) for z in (0, 3)]) @ X.matrix(X._down(np.array(v, float))).T
    check(np.allclose(p, [*q.min(0), *q.max(0)], atol=1e-3), "the matrix is what the solid does")

# ---- thin parts of a sculpture grow, thick ones stay as they are
s = mf.Manifold.sphere(20, 64) + mf.Manifold.cube((30, 0.7, 14), True).translate((25, 0, 0))
o, more = X.thicken(s, 1.6)
fin = o ^ mf.Manifold.cube((10, 40, 6), True).translate((32, 0, 0))
check(more > 0.1 and 1.3 < fin.bounding_box()[4] - fin.bounding_box()[1] < 2.2, f"a 0.7 mm fin is about 1.6 now: {fin.bounding_box()}")
rest = mf.Manifold.cube((30, 60, 60), True).translate((-10, 0, 0))
check(abs((o ^ rest).volume() - (s ^ rest).volume()) < 1 and X.thicken(mf.Manifold.cube((40, 40, 40)), 1.6)[1] == 0, "the rest keeps its surface; edges are not thin parts")

# ---- larger than the printer: nothing is lost, every piece fits, pins fit their holes
big = design({"id": "board", "shape": "box", "size": [500, 330, 10], "round": 20}, {"id": "w", "shape": "text", "text": "WORKSHOP", "on": "board", "color": 2, "height": 45})
r = solids(big)
cut = X.split(r["solids"], (262, 198, 262))
size = lambda ss: np.max([P._bounds(x["solid"])[1] for x in ss], 0) - np.min([P._bounds(x["solid"])[0] for x in ss], 0)                 # noqa: E731
check(len(cut["pieces"]) == 4 and all((size(q["solids"]) <= [262, 198, 262]).all() for q in cut["pieces"]) and cut["glue"] == 0, "four pieces that fit")
before, after = sum(x["solid"].volume() for x in r["solids"]), sum(x["solid"].volume() for q in cut["pieces"] for x in q["solids"])
drilled = sum(np.pi * (q["d"] / 2 + 0.15) ** 2 * (q["h"] + 1) for q in cut["pins"])
check(len(cut["pins"]) >= 8 and abs(before - after - drilled) < 0.02 * drilled, f"only the pins' holes are missing: {before - after:.0f} of {drilled:.0f}")
pins = X.pin_solids(cut["pins"])[0]["solid"]
check(len(pins.decompose()) == len(cut["pins"]) and abs(pins.bounding_box()[2]) < 1e-3 and pins.slice(0.05).area() > 20 * len(cut["pins"]), "the pins lie on flat sides")
tower = X.split([{"id": "t", "of": "t", "color": 1, "solid": mf.Manifold.cylinder(600, 40), "model": False}], (262, 262, 262))
check([q["name"] for q in tower["pieces"]] == ["bottom", "middle", "top"] and len(tower["pins"]) >= 4, "a tall one is cut across")
refused(lambda: X.split([{"id": "t", "of": "t", "color": 1, "solid": mf.Manifold.cube((800, 800, 800)), "model": False}], (262, 262, 262)), "pieces")
check(D.beside_tower([250, 165]) == (0.0, -14.5) and D.beside_tower([150, 250]) == (0.0, 0.0) and D.beside_tower([200, 250]) == (20.0, 0.0) and D.beside_tower([250, 250]) is None,
      "a wide print keeps clear of the prime tower")

TAG = {"title": "tag", "colors": [{"name": "blue", "hex": "#1F4FC4"}], "parts": [{"id": "plate", "shape": "box", "size": [60, 24, 3]}]}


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

# the picture gate asks the vision model; that is another test's
import bodymotion  # noqa: E402
bodymotion.likeness_check = lambda p: None
png = "data:image/png;base64," + __import__("base64").b64encode(open(d + "/ramp.png", "rb").read()).decode()

# ---- the tools: a file for each piece and for the pins, each sliced; the whole and the parts apart as pictures
Slicer.specs.clear()
cap, j = run("create_3d_print", design=big, review=False)
f, rep = j["files"], j["print3d"]
check(len(rep["pieces"]) == 5 and all(k in f for k in ("print_3mf", "piece2_3mf", "piece3_3mf", "piece4_3mf", "pins_3mf", "pieces_glb", "glb", "stl", "report_json")), f"files: {sorted(f)}")
check(len(Slicer.specs) == 5 and "4 pieces" in j["notes"][1] and "7 h 30 min" in " ".join(j["notes"]), f"every file was sliced, the times added: {j['notes']}")
g = trimesh.load(S._url_to_path(f["glb"]))
check(np.allclose(sorted(g.extents), [0.0108, 0.33, 0.5], atol=2e-4) and abs(trimesh.load(S._url_to_path(f["stl"])).extents[0] - 500) < 0.1, f"the whole is drawn whole: {g.extents}")
check(trimesh.load(S._url_to_path(f["pieces_glb"])).extents[0] > 0.52, "and apart")
back = print3mf.read(S._url_to_path(f["print_3mf"]))
check(np.ptp(back["vertices"], 0)[0] <= 262 and len(back["colors"]) == 2, "a piece keeps its colours")
refused(lambda: S.capture_job("create_3d_print", library=lib, prompt="a sign", width=400, split="off"), "270", "split is off")
refused(lambda: S.capture_job("create_3d_print", library=lib, prompt="a sign", width=900), "800")
answers.append(big)
cap, j = run("edit_3d_print", model=j["id"], change="make the letters smaller", review=False)
check(len(j["print3d"]["pieces"]) == 5, "a change to it is cut again")

# ---- laid on another side: the sizes stay those of the thing in use
table = design({"id": "leg", "shape": "box", "size": [10, 10, 50]}, {"id": "top", "shape": "box", "size": [60, 40, 5], "at": [0, 0, 49]})
cap, j = run("create_3d_print", design=table, height=54, orient="best", review=False)
check(j["print3d"]["design"]["turn"] != [0, 0, 0] and j["print3d"]["dimensions"][0]["ok"] and not j.get("warning") and "laid on another side" in " ".join(j["notes"]), f"{j['notes']} {j.get('warning')}")
check(Slicer.specs[-1]["supports"] is False, "and it is sliced without supports")
cap, j = run("create_3d_print", design=table, review=False)
check("turn" not in j["print3d"]["design"] and 'orient="best"' in " ".join(j["notes"]), "otherwise it is only suggested")

# ---- a figure's colours follow when a model is laid down
box = trimesh.creation.box((0.02, 0.02, 0.06))
box = box.subdivide().subdivide().subdivide()
box.visual = trimesh.visual.ColorVisuals(box, vertex_colors=np.where(box.vertices[:, 1:2] > 0, [[208, 32, 32, 255]], [[32, 80, 208, 255]]).astype("uint8"))
box.export(d + "/two.glb")
fig = D.Figure(Path(d + "/two.glb"), 60)
dd = P.normalise(design({"id": "f", "shape": "model"}, colors=("#D02020", "#2050D0"), turn=[90, 0, 0]), None, True)
bb = D.build_all(dd, fig, None, 0.4, 0.2)
q = D.coloured(dd, bb, fig, 0.4)[0]
mid = q["vertices"][q["faces"]].mean(1)
red = mid[q["labels"] == 1]
blue = mid[q["labels"] == 2]
check(red[:, 1].mean() < -5 and blue[:, 1].mean() > 5 and abs(red[:, 2].mean() - blue[:, 2].mean()) < 3, f"red and blue lie side by side: {red.mean(0)} {blue.mean(0)}")

# ---- the fit test and a lithophane through the tool
cap, j = run("create_3d_print", kind="fit_test", filaments=["red", "white"])
check(j["print3d"]["colors"][0]["name"] == "red" and len(j["print3d"]["colors"]) == 1 and "Room between fitting parts" in " ".join(j["notes"]), "the fit test in the first filament, with what to do")
cap, j = run("create_3d_print", design=design({"id": "p", "shape": "relief", "mode": "lithophane", "size": [80, 80], "stand": True}, {"id": "foot", "shape": "box", "size": [84, 26, 4]}, colors=("#F4F4F0",)), image=png, review=False)
check(Slicer.specs[-1]["infill"] == 100 and Slicer.specs[-1]["supports"] is False, "a lithophane is printed solid, without supports")

# ---- the complete check before a print is handed over
b = mf.Manifold.sphere(30, 64)
tunnel = mf.Manifold.cylinder(80, 0.8, -1, 24, True).rotate((25, 30, 0)).translate((8, 0, 0))
wide, pit = mf.Manifold.cylinder(80, 5, -1, 24, True).translate((-12, 0, 0)), mf.Manifold.cylinder(10, 0.9, -1, 24).translate((0, 0, 24))
found, plug = R.find_holes(b - tunnel - wide - pit)
check(len(found) == 1 and abs(found[0]["at"][0] - 6.4) < 2 and ((b - tunnel - wide - pit) + plug).genus() == 1, f"the narrow hole is found and closed, the wide one and the pit stay: {found}")
check(R.find_holes(b - pit) == ([], None) and R.find_holes(b - wide)[0] == [], "nothing to find, nothing done")
check("screw hole M4" in R.belongs({"parts": [{"id": "h", "shape": "hole", "screw": "M4", "op": "cut"}]}), "holes that belong are named to the inspector")

hole = {"kind": "hole", "what": "a hole in the plate below the letters"}
tag2 = design({"id": "plate", "shape": "box", "size": [60, 30, 4]}, {"id": "w", "shape": "text", "text": "HI", "on": "plate", "color": 2, "height": 10})
cap, j = run("create_3d_print", design=tag2)
rep = json.loads(S._url_to_path(j["files"]["report_json"]).read_text())
check(j["print3d"]["ready"] is True and j["notes"][0].startswith("READY TO PRINT") and rep["inspection"]["views"] == 20 and "inspection_png" in j["files"], f"{j['notes'][0]}")
# a fault is repaired in the design and looked at again
inspections[:] = [{"top": [hole]}, {}]
answers.append(tag2)
cap, j = run("create_3d_print", design=tag2)
check(j["print3d"]["ready"] is True and "repaired after the inspection" in " ".join(j["notes"]) and "a hole in the plate" in json.dumps(asked[-1][1]), "the fault went back with its place")
# what cannot be repaired is said first
inspections[:] = [{"top": [hole]}, {"top": [hole]}]
answers.append(tag2)
cap, j = run("create_3d_print", design=tag2)
check(j["print3d"]["ready"] is False and j["notes"][0].startswith("NOT READY TO PRINT") and "seen from: top" in j["notes"][0] and "a hole in the plate" in j["warning"], f"{j['notes'][0]}")
# a fault that a second look at the picture does not confirm is dropped
inspections[:], doubts[:] = [{"top": [hole]}], ["below the letters"]
cap, j = run("create_3d_print", design=tag2)
check(j["print3d"]["ready"] is True, "a false alarm")
doubts.clear()
# a file that is only checked: its narrow hole is named, nothing is changed
import printmodel  # noqa: E402
v, fc = printmodel.mesh_of(mf.Manifold.cube((40, 40, 20)) - mf.Manifold.cylinder(60, 0.9, -1, 24, True).translate((20, 20, 0)))
trimesh.Trimesh(v, fc).export(d + "/holed.stl")
stl = "data:model/stl;base64," + __import__("base64").b64encode(open(d + "/holed.stl", "rb").read()).decode()
S._media, keep_media = (lambda ref, *a: d + "/holed.stl"), S._media
cap, j = run("check_3d_print", model="x")
S._media = keep_media
check(j["print3d"]["ready"] is False and "narrow hole goes right through" in j["notes"][0], f"{j['notes'][0]}")
# a sculpture with a serious fault is made once more, the better one is taken
import assembly3d  # noqa: E402
made = []


def child(client, jid, prod, key, tool, label, **kw):
    made.append((key, tool, kw.get("seed")))
    fo = S._dest(lib, "3d")
    o = fo / f"{key}.{'glb' if tool == 'generate_3d_model' else 'png'}"
    if tool == "generate_3d_model":
        shutil.copy(d + "/two.glb", o)
        return {"files": {"glb": S._url(o)}}
    Image.new("RGB", (64, 64)).save(o)
    return {"files": {"png": S._url(o)}}


import shutil  # noqa: E402
assembly3d._child = child
inspections[:] = [{"left": [{"kind": "broken", "what": "the left arm is torn off"}]}, {}, {}]
cap, j = run("create_3d_print", kind="figure", prompt="a small robot", seed=5)
check([m[0] for m in made] == ["picture", "sculpt", "picture_2", "sculpt_2"] and made[2][2] == 1005 and j["print3d"]["ready"] is True and "sculpted once more" in " ".join(j["notes"]), f"{made} {j['notes']}")
# one round with real pictures, where there is a browser
R.pictures = real_pictures
try:
    D.write_glb(D.coloured(P.normalise(tag2), D.build_all(P.normalise(tag2), None, None, 0.4, 0.2), None, 0.4), P.normalise(tag2)["colors"], Path(d + "/t.glb"))
    pics = R.pictures(Path(d + "/t.glb"), Path(d + "/w"))
    check(len(pics["groups"]) == 5 and len(pics["one"]) == 20 and Image.open(pics["groups"][0][1]).size == (1544, 1604), "five sheets of four large pictures")
    check(np.asarray(Image.open(pics["one"]["top"]).convert("L")).std() > 20, "the print is on them")
except Exception as exc:  # noqa: BLE001
    print("pictures not drawn here:", str(exc)[:80])
print(f"check_5700_print3d: {n} checks passed")
