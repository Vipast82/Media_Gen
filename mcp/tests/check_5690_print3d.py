"""5.69.0: things to print in four colours (print3d.py, printshape.py, printmodel.py, print3mf.py, printcheck.py). The solids,
the files and the pictures are made for real; the language model, the picture and model steps and the slicer are stand-ins."""
import io, json, os, sys, tempfile, threading, zipfile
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
import print3d as D, print3mf, printcheck, printmodel as M, printshape as P  # noqa: E402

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
check(D.colour("matte dark blue")["hex"] == "#16305E" and D.colour("Snow #f4f4f0") == {"name": "Snow", "hex": "#F4F4F0"}, "names and hex values")
check(D.colour("teal")["hex"] == "#008080" and [c["name"] for c in D.colours_of("black, white")] == ["black", "white"], "CSS names, a list in text")
refused(lambda: D.colour("sparkly dream"), "hex")
refused(lambda: D.colours_of(["red"] * 5), "4")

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

# ---- the measurements
air = {"title": "x", "colors": ["#FFFFFF"], "parts": [{"id": "a", "shape": "box", "size": [20, 20, 5]},
                                                       {"id": "b", "shape": "sphere", "d": 6, "at": [0, 0, 20]}]}
f = {q["check"]: q["level"] for q in D.build_all(P.normalise(air), None, None, 0.4, 0.2)["check"]["findings"]}
check(f.get("floating") == "fail", "a ball in the air")
big = {"title": "x", "colors": ["#FFFFFF"], "parts": [{"id": "a", "shape": "box", "size": [300, 20, 5]}]}
f = D.build_all(P.normalise(big), None, None, 0.4, 0.2)["check"]["findings"]
check(any(q["check"] == "size" and "90%" in q["what"] for q in f), "too large, and the size it fits at")
tee = {"title": "x", "colors": ["#FFFFFF"], "parts": [{"id": "a", "shape": "box", "size": [10, 10, 20]}, {"id": "b", "shape": "box", "size": [60, 10, 4], "at": [0, 0, 19]}]}
check(D.build_all(P.normalise(tee), None, None, 0.4, 0.2)["check"]["supports"], "a T needs supports")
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
check(len(pal) == 2 and D._contrast(*pal) > 60, f"red and white are found: {pal}")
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
        if Slicer.fail:
            return self._send(b'{"error": "no such profile"}', 400)
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w") as z:
            z.writestr("project.3mf", body)
            z.writestr("result.json", json.dumps({"ok": True, "printer": "Snapmaker U1 (0.4 nozzle)", "profile": "0.20mm Standard", "seconds": 5400,
                                                  "grams": 20.0, "tower_grams": 9.0, "support_grams": 0, "changes": 40, "warnings": []}))
        self._send(out.getvalue(), kind="application/zip")


srv = HTTPServer(("127.0.0.1", 0), Slicer)
threading.Thread(target=srv.serve_forever, daemon=True).start()
D.SLICER_URL = f"http://127.0.0.1:{srv.server_port}"
D.PRINT_COLORS = ""
asked, answers = [], []


def llm(system, content, *a, **kw):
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
cap, j = run("create_3d_print", prompt="a key tag for Milo", words="MILO", colors=["blue", "white"])
check(cap["workflow"] == "print3d" and "touches nothing" in asked[2][1], "the reason went back to the model")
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
_, j4 = run("edit_3d_print", model=j3["id"], colors=["red"], size_mm=35)
check([c["name"] for c in j4["print3d"]["colors"]] == ["red", "white"] and abs(j4["print3d"]["size_mm"][0] - 35) < 0.1, "new filament, half the size, no model asked")
Slicer.fail = True
_, j5 = run("edit_3d_print", model=j3["id"], colors=["red"])
check("NOT sliced" in j5["warning"] and "no such profile" in j5["warning"], "a failed test slice is a warning, the files are there")
Slicer.fail = False
refused(lambda: S.capture_job("edit_3d_print", model=j["id"], library=lib), "what to change")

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
_, k = run("create_3d_print", prompt="a red and white ball that says BALL", colors=["white", "red"], size_mm=80, size_of="height")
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
