"""5.71.0: colours mixed from the loaded filaments, the best four of a collection, and colours for a model that has none. No GPU, no slicer."""
import io
import json
import os
import sys
import tempfile
import types
import zipfile
from pathlib import Path

d = tempfile.mkdtemp()
os.environ.setdefault("STATE_DIR", d + "/st")
os.environ.setdefault("OUTPUT_ROOT", d + "/out")
os.environ["SLICER_URL"] = ""
os.environ["PRINT_FILAMENTS"] = "white, black, yellow, red"
os.makedirs(os.environ["STATE_DIR"] + "/jobs", exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build"))
import numpy as np
import trimesh
from PIL import Image

import server as S

import print3d as D
import print3mf
import printmix as X
import printmodel as M
import printpaint as Q
import printsetup as U
import printshape as P

n = 0


def check(ok, what):
    global n
    if not ok:
        print("FAILED:", what)
        sys.exit(1)
    n += 1


gap = lambda a, b: float(np.linalg.norm(X._labs([a])[0] - X._labs([b])[0]))
RACK = U.filaments("white, black, yellow, red")[0]
# ---------------------------------------------------------------- what a mix looks like (Snapmaker's swatches, as photographed)
for a, b, share, want in (("EEBB00", "0087CB", .5, "00801E"), ("EE006C", "EEBB00", .5, "EB571C"), ("00BBEE", "FCD400", .5, "3FA84B"), ("EE006C", "DADADA", .33, "F66CAC"), ("0087CB", "EE006C", .5, "4D3F92")):
    got = X.blend(["#" + a, "#" + b], [share, 1 - share])
    check(gap(got, "#" + want) < 23, f"{a}+{b}: {got}, printed {want}")
olive = X.entry(RACK, [3, 2, 3])
check(olive["name"] == "olive green" and X._labs([olive["hex"]])[0][1] < 5, f"yellow and black make olive green, not brown: {olive}")
check(gap(X.entry(RACK, [3, 4])["hex"], "#E2571E") < 15, "yellow and red make orange")
names = " ".join(e["name"] for e in X.offer(RACK))
check(all(w in names for w in ("orange", "green", "brown", "grey")) and len(X.offer(RACK)) <= X.MOST, names)
check(not X.fits(U.filaments("red PETG, white PLA")[0]) and X.fits(RACK), "one kind of plastic only")
# ---------------------------------------------------------------- the best four of a collection
OWN = U.many("white, black, yellow, red, blue, green, orange, brown, grey, beige, light blue, purple")
check(len(OWN) == 12 and not U.many("PVA"), "a collection is longer than the printer")
camo = [("#5C5A2A", 3), ("#C9A878", 2), ("#3D2B1F", 2), ("#1A1A1A", 1), ("#53565A", 1)]
got = X.best(OWN, camo, keep=RACK)
check(len(got["filaments"]) == 4 and got["off"] < got["loaded_off"] - 3, f"camouflage: {got}")
sky = {q["name"] for q in X.best(OWN, [("#1F4FC4", 1), ("#2E8B3A", 1), ("#F4F4F0", 1), ("#6E3FA3", 1)], keep=RACK)["filaments"]}
check({"blue", "white"} <= sky, f"{sky}")
same = X.best(OWN, [("#F4F4F0", 1), ("#1A1A1A", 1), ("#D02020", 1), ("#EC6A1E", 1)], keep=RACK)
check({q["name"] for q in same["filaments"]} == {"white", "black", "yellow", "red"}, f"nothing is swapped when what is loaded does as well: {same}")
check(len(X.best(OWN, camo, k=3)["filaments"]) == 3, "three beside a support")
many = [{"name": f"c{i}", "hex": "#%02X%02X%02X" % tuple(np.random.default_rng(i).integers(0, 256, 3)), "use": "color"} for i in range(40)]
import time
t0 = time.time()
X.best(many, camo)
check(time.time() - t0 < 6, "forty spools do not take minutes")
# ---------------------------------------------------------------- the .3mf: written, read back, painted with a mix
rows = X.rows([[3, 2], [3, 3, 2], [1, 3, 1, 4]])
check(rows.split(";")[1] == "3,2,1,1,33,0,g,w,m2,d0,o0,u2,332" and X.turns_of(rows) == [[3, 2], [3, 3, 2], [1, 3, 1, 4]], rows)
check(X.turns_of("3,2,1,1,50;4,1,0,1,50") == [[3, 2]], "a row without a pattern; one that is switched off")
for bad in ([[1]], [[1, 5]], [[1, 2, 3, 4]]):
    try:
        X.rows(bad)
        check(False, f"{bad} was taken")
    except ValueError:
        check(True, "")
box = trimesh.creation.box((10, 10, 10))
lab = np.array([1, 1, 5, 5, 6, 6] + [2] * (len(box.faces) - 6))
f3 = Path(d) / "a.3mf"
print3mf.write(f3, "a", [{"name": "a", "color": 1, "vertices": box.vertices, "faces": box.faces, "labels": lab}], [dict(c, material="PLA") for c in RACK], mixes=[[3, 2], [3, 4]])
raw = zipfile.ZipFile(f3).read("3D/3dmodel.model").decode()
check(raw.count('paint_color="2C"') == 2 and raw.count('paint_color="3C"') == 2, "a mix is filament 5 and up")
back = print3mf.read(f3)
check(len(back["colors"]) == 6 and len(back["mixes"]) == 2 and back["filaments"] == 4, f"{back['colors']} {back['mixes']}")
check(gap(back["colors"][4], X.entry(RACK, [3, 2])["hex"]) < 1 and (back["labels"] == 5).sum() == 2, "mixed colours stay mixed when a file is read")
# ---------------------------------------------------------------- designs
des = {"title": "t", "colors": [*RACK, *X.offer(RACK)], "parts": [{"id": "a", "shape": "box", "size": [20, 20, 5], "color": 1}, {"id": "b", "shape": "box", "size": [10, 10, 10], "at": [0, 0, 4], "color": 7}]}
q = P.normalise(des)
p = {"layer": 0.2, "nozzle": 0.4, "quality": "standard", "layer_given": False, "material": "PLA", "mix": "auto"}
s = D.settle(q, p)
check(len(s["colors"]) == 5 and s["parts"][1]["color"] == 5 and p["layer"] == 0.12, f"unused mixes go, the layers get thin: {s['colors']} {p['layer']}")
p2 = {**p, "layer": 0.2, "layer_given": True}
D.settle(q, p2)
check(p2["layer"] == 0.2, "a layer height the user set stays")
cols, sup = U.place(s["colors"], None)
check([c["slot"] for c in cols] == [1, 2, 3, 4, 5] and U.turns(cols) == [s["colors"][4]["mix"]], f"{cols}")
check(len(U.loaded(U.place([RACK[2], RACK[1], X.entry([RACK[2], RACK[1]], [1, 2])], None)[0], None, "PLA")) == 4, "the slicer always gets four real filaments, or 5 would be another")
check(D.needs(s, cols, None) == {1, *[cols[i - 1]["slot"] for i in cols[4]["mix"]]} and D.used(s) == len({1, *cols[4]["mix"]}), "a mix needs the spools in it")
for bad in ([*RACK, *RACK], [RACK[0], {"hex": "#112233", "mix": [1, 2]}], [X.entry(RACK, [1, 2]), *RACK]):
    try:
        P.normalise({**des, "colors": bad, "parts": des["parts"][:1]})
        check(False, "a wrong list was taken")
    except P.DesignError:
        check(True, "")
check("Mixed colors" in U.setup_text({"nozzle": 0.4, "layer": 0.2, "material": "PLA"}, q["colors"], None), "the language model is told of them")
check(D.with_mixes({**p, "mix": "off"}, RACK) == RACK and D.with_mixes({**p, "nozzle": 0.8}, RACK) == RACK, "off is off; a thick nozzle does not mix")
D.SLICER_URL, real_health = "http://x", D.slicer_health
D.slicer_health = lambda: {"ok": True}
p3 = dict(p)
check(D.with_mixes(p3, RACK) == RACK and "deploy.sh slicer" in p3["mix_note"], "an older slicer service: not mixed, and said")
D.slicer_health, D.SLICER_URL = real_health, ""
new = X.refresh([*U.filaments("white, black, blue, red")[0], olive])
check(new[4]["hex"] != olive["hex"] and new[4]["mix"] == [3, 2, 3], "another spool, another mix")
# ---------------------------------------------------------------- whole jobs
S._llm_ready = lambda: False
import mesh_tools
mesh_tools.thumbnail = mesh_tools.angles_sheet = lambda *a, **k: None
lib = S.library_names("personal")[0]


def run(tool, **kw):
    cap = S.capture_job(tool, library=lib, **kw)
    j = S.create_child("x", cap)
    with S._lock:
        S._jobs[j]["parent"] = None
    S.LOCAL_RUNNERS[cap["workflow"]](None, j)
    return S._get(j)


j = run("create_3d_print", kind="color_chart", name="chart")
text = "\n".join(j["notes"])
check(j["status"] == "done" and "filament 5" in text and "in turns" in text and len(j["print3d"]["colors"]) > 10, text[:400])
conf = json.loads(zipfile.ZipFile(S._url_to_path(j["files"]["print_3mf"])).read("Metadata/project_settings.config"))
check(len(conf["filament_colour"]) == 4 and len(X.turns_of(conf["mixed_filament_definitions"])) == len(j["print3d"]["colors"]) - 4, "the file holds the mixes")
# a soldier-like figure: olive body, black boots, light head
ball = trimesh.util.concatenate([trimesh.creation.cylinder(8, 30).apply_translation((0, 0, 19)), trimesh.creation.cylinder(8, 8), trimesh.creation.icosphere(3, 7).apply_translation((0, 0, 38))])
z = ball.triangles_center[:, 2]
rgb = np.where(z[:, None] < 4.1, [[26, 26, 26]], np.where(z[:, None] < 34.2, [[92, 90, 42]], [[244, 244, 240]])).astype(np.uint8)
plain = Path(d) / "plain.glb"
colour = Path(d) / "col.glb"
y_up = lambda m: trimesh.Trimesh(np.c_[m.vertices[:, 0], m.vertices[:, 2], -m.vertices[:, 1]] / 1000, m.faces, process=False)
y_up(ball).export(plain)
c2 = y_up(ball)
c2.visual.face_colors = np.c_[rgb, np.full(len(rgb), 255)].astype(np.uint8)
trimesh.Scene([c2]).export(colour)
S._media = lambda ref, kind, what=None: str({"plain": plain, "colour": colour}.get(ref, ref))
j = run("edit_3d_print", model="colour", height=50, review=False, name="olive")
mixes = [c for c in j["print3d"]["colors"] if c.get("mix")]
check(j["status"] == "done" and any("olive" in c["name"] for c in mixes) and len(mixes) <= 2, f"the loaded spools and one mix for the uniform: {j['print3d']['colors']}")
check(j["print3d"]["slice"] if D.SLICER_URL else True, "")
off = run("edit_3d_print", model="colour", height=50, review=False, mix="off", name="off")
check(not any(c.get("mix") for c in off["print3d"]["colors"]) and [c["name"] for c in off["print3d"]["colors"]] == ["white", "black", "yellow", "red"], f"{off['print3d']['colors']}")
S.set_3d_print_filaments(["white", "black", "yellow", "red", "olive green #5C5A2A", "blue"], owned=True)
j = run("edit_3d_print", model="colour", height=50, review=False, name="own")
text = "\n".join(j["notes"])
check(any("olive" in c["name"] and not c.get("mix") for c in j["print3d"]["colors"]) and "put it in slot" in text, f"an olive spool of the user's own is better than a mix: {text[:600]}")
j = run("edit_3d_print", model="colour", height=50, review=False, name="given", filaments=["white", "black"])
check([c["name"] for c in j["print3d"]["colors"] if not c.get("mix")] == ["white", "black"], "filaments the user names are used")
S.set_3d_print_filaments([], owned=True)
check(D.PRINT_OWNED == "", "forgotten")
# ---------------------------------------------------------------- colouring a model that has none
import assembly3d
asked = []


def fake(client, jid, prod, key, tool, label, **kw):
    asked.append((tool, kw))
    im = np.asarray(Image.open(S._media(kw["images"][0], "image") if Path(kw["images"][0]).is_file() else S._url_to_path(kw["images"][0]) if "://" in kw["images"][0] else REF[0]).convert("RGB")).astype(int).copy()
    if len(asked) == 1:                                # the first try moves everything: not usable
        out = np.roll(im, 60, 1)
    else:
        out = im
        on = np.abs(im - np.array(Q.GROUND)).max(-1) > 22
        for r in range(2):
            for c in range(3):
                cell, m = out[r * Q.CELL:(r + 1) * Q.CELL, c * Q.CELL:(c + 1) * Q.CELL], on[r * Q.CELL:(r + 1) * Q.CELL, c * Q.CELL:(c + 1) * Q.CELL]
                h = np.arange(Q.CELL)[:, None] * np.ones((1, Q.CELL))
                paint = np.where((h > 540)[..., None], [26, 26, 26], np.where((h > 180)[..., None], [92, 90, 42], [244, 244, 240])) if (r, c) not in ((1, 1), (1, 2)) else \
                    np.full((Q.CELL, Q.CELL, 3), 244 if (r, c) == (1, 1) else 26)
                cell[m] = paint[m]
    dst = Path(os.environ["OUTPUT_ROOT"]) / f"fake{len(asked)}.png"
    Image.fromarray(out.astype(np.uint8)).save(dst)
    return {"id": key, "file": str(dst)}


REF = []
import reuse
reuse._as_upload = lambda src, name: (REF.clear(), REF.append(str(src)), str(src))[2]
assembly3d._child, assembly3d._file = fake, lambda cj, *k: Path(cj["file"])
j = run("edit_3d_print", model="plain", height=50, paint="olive green uniform, black boots, white helmet", review=False, name="painted")
check(j["status"] == "done" and len(asked) == 2 and "olive green uniform" in asked[0][1]["prompt"] and "olive" in asked[0][1]["prompt"].split("in these colours")[1], f"a sheet that lost the outline is made again: {len(asked)}")
got = M.load(Path(S._url_to_path(j["files"]["print_3mf"])))
s3 = got[0]
c = s3.vertices[s3.faces].mean(1)
lab = np.asarray(s3.face_label)
names = [x["name"] for x in j["print3d"]["colors"]]
real = lambda sel: got[1]["palette"][int(np.bincount(lab[sel]).argmax()) - 1]
h = s3.vertices[:, 2].max()
side = np.hypot(c[:, 0], c[:, 1]) > 7
check(gap(real(side & (c[:, 2] > 0.25 * h) & (c[:, 2] < 0.6 * h)), "#5C5A2A") < 14, f"the uniform is olive: {names}")
check(gap(real(side & (c[:, 2] < 0.08 * h)), "#1A1A1A") < 8 and gap(real(c[:, 2] > 0.9 * h), "#F4F4F0") < 8, "boots and helmet")
check("sculpt_glb" in j["files"] and M.load(Path(S._url_to_path(j["files"]["sculpt_glb"])))[1]["coloured"], "a later change starts from the coloured model")
# ---------------------------------------------------------------- 5.71.1: the first blank model on the server got COKNE painted over its raised RUSTY
board = P.normalise({"title": "b", "colors": RACK, "parts": [{"id": "b", "shape": "box", "size": [70, 16, 24], "color": 1}, {"id": "w", "shape": "text", "text": "RUSTY", "color": 1, "on": "b", "face": "front",
                                                                                                         "height": 11, "style": "raised", "depth": 0.8}]})
solid = D.build_all(board, None, None, 0.4, 0.2)["solids"]
whole = solid[0]["solid"]
for q in solid[1:]:
    whole = whole + q["solid"]
v, f = M.mesh_of(whole)
im, info = Q.sheet(v, f)
on = np.zeros(im.shape[:2], bool)
for i, m in enumerate(info["masks"]):
    on[(i // 3) * Q.CELL:(i // 3 + 1) * Q.CELL, (i % 3) * Q.CELL:(i % 3 + 1) * Q.CELL] = m
im[on] = (96, 92, 48)
from PIL import ImageDraw, ImageFont
g = Image.fromarray(im)
ImageDraw.Draw(g).text((320, 320), "COKNE", fill=(246, 238, 214), font=ImageFont.load_default(90), anchor="mm")      # cream, and the wrong word
ImageDraw.Draw(g).rectangle((640 * 2 + 40, 300, 640 * 3 - 40, 330), fill=(230, 110, 50))                                    # a stripe over the back
ImageDraw.Draw(g).ellipse((900, 940, 930, 970), fill=(230, 110, 50))                                                 # a splash on the top
hues = ["#5C5A2A", "#F4F4F0", "#EC6A1E"]
did = Q.painted(whole, np.asarray(g), info, Path(d) / "board.glb", hues)
s4, i4 = M.load(Path(d) / "board.glb")
tri = s4.vertices[s4.faces]
mid, nn = tri.mean(1), np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
area = np.linalg.norm(nn, axis=1)
nn = nn / np.maximum(area, 1e-12)[:, None]
rgb4 = s4._rgb(np.arange(len(tri)), np.full((len(tri), 3), 1 / 3)).astype(int)
white = rgb4.min(1) > 200
yy = mid[:, 1]
ink, ground = (nn[:, 1] < -0.99) & (yy < yy.min() + 0.1), (nn[:, 1] < -0.99) & (np.abs(yy - yy.min() - 0.8) < 0.1)
check(did["letters"] >= 4 and white[ink].all() and not white[ground].any(), f"RUSTY is white, all of it, and nothing beside it: {did} {white[ink].mean():.2f} {white[ground].mean():.2f}")
back = nn[:, 1] > 0.99
check(0.05 < area[back & (rgb4[:, 0] > 200)].sum() / area[back].sum() < 0.3, "a stripe on a flat side stays")
check((rgb4[(nn[:, 2] > 0.99) & (yy > yy.min() + 1)] == [92, 90, 42]).all(), "a splash on a flat top is painted over")
moved = np.asarray(g).copy()
moved[:Q.CELL, :Q.CELL] = np.roll(moved[:Q.CELL, :Q.CELL], (-5, 4), (0, 1))
back_ = Q.aligned(moved, info)[:Q.CELL, :Q.CELL][info["masks"][0]]
check(np.abs(back_.astype(int) - np.array(Q.GROUND)).max(-1).min() > 26, "a view the editor moved is put back, with no ground left inside its outline")
num = Q.flat(np.full_like(im, (160, 154, 140)), info, hues)
check((num[on] == 1).all(), "white in shadow is white, not olive")
num = Q.flat(np.full_like(im, (240, 226, 190)), info, hues)
check((num[on] == 1).all(), "cream is white, not olive")
num = Q.flat(np.full_like(im, (190, 62, 30)), info, ["#5C5A2A", "#F4F4F0", "#EC6A1E", "#402A22", "#1A1A1A"])
check((num[on] == 2).all(), "a redder orange is still the orange that was asked for")
# 5.72.1: the second fox on the server: an olive base in #808000 was printed yellow, and pupils were covered as stains
ball = [dict(c) for c in RACK] + [X.entry(RACK, [3, 3, 4]), X.entry(RACK, [2, 3, 3]), X.entry(RACK, [2, 3, 4])]
to = dict(D.planned(["#EC6A1E", "#808000", "#4A3020", "#000000", "#FFFFFF"], ball))
check(to["#808000"] == 6 and to["#EC6A1E"] == 5 and to["#4A3020"] == 7 and to["#000000"] == 2 and to["#FFFFFF"] == 1, f"every planned colour has its own filament or mix: {to}")
pf = D.Figure(Path(d) / "board.glb", foot=False)
pf.painted = hues
pf.stains = [{"from": 1, "to": 5, "seen": [[0, -1, 0]]}]
want_ = pf.wanted()
check([h for h, _ in want_] == hues or set(h for h, _ in want_) <= set(hues), want_)
d5 = P.normalise({"title": "b", "colors": ball, "parts": [{"id": "figure", "shape": "model", "color": 1}]}, None, True, False)
b5 = D.build_all(d5, pf, None, 0.4, 0.2)
parts5 = D.coloured(d5, b5, pf, 0.4)
from printoptions import shares
got5 = shares(parts5, len(ball))
check(got5[2] < 1 and got5[5] > 1000 and got5[0] > 50 and not b5["paint"]["lost"], f"olive is the olive mix and nothing of it yellow; the white letters stay though an inspection called them a stain: {got5.round()} {b5['paint']}")
# 5.72.2: white in the plain model's own shadow; a tail painted the wrong way round
shade = {**info, "plain": np.where(on, 90, 220).astype(np.uint8)}
num = Q.read(np.full_like(im, (94, 89, 84)), shade, ["#EC6A1E", "#F4F4F0", "#402A22", "#1A1A1A", "#5C5A2A"]).argmin(-1)
check((num[on] == 1).all(), "white in shadow is white, not brown")
num = Q.read(np.full_like(im, (87, 70, 57)), shade, ["#EC6A1E", "#F4F4F0", "#402A22", "#1A1A1A", "#5C5A2A"]).argmin(-1)
check((num[on] == 1).all(), "white in deep shadow is white too")
num = Q.read(np.full_like(im, (24, 22, 22)), shade, ["#EC6A1E", "#F4F4F0", "#402A22", "#1A1A1A", "#5C5A2A"]).argmin(-1)
check((num[on] == 3).all(), "black in shadow stays black")
g.save(Path(d) / "sheet_seen.png")
was_look, was_ask = D.can_look, D._ask
D.can_look = lambda: True
D._ask = lambda jid, system, content, *k: {"parts": [{"part": "Tail tip", "color": "fox orange"}, {"part": "the tail", "color": "differs"}, {"part": "nose", "color": "black"}, {"part": "ears", "color": "not seen"}]}
was_ready = S._llm_ready
S._llm_ready = lambda: True
look_ = D._ask
D._ask = lambda *k: {"colors": [{"name": "fox orange", "hex": "#EC6A1E"}, {"name": "white", "hex": "#FFFFFF"}], "painting": "the body fox orange", "hair": "Fox orange",
                     "clothes": [{"part": "scarf", "color": "white"}], "parts": [{"part": "tail tip", "color": "white"}, {"part": "Scarf", "color": "fox orange"}, {"part": "paws", "color": "blue"}]}
w_, r_, p_ = D.paint_plan("x", "an orange fox", Path(d) / "sheet_seen.png")
check([(q["part"], q["color"]) for q in p_] == [("hair on the head", "fox orange"), ("scarf", "white"), ("tail tip", "white")] and "scarf white" in w_ and "#" not in w_ and r_[1][1] == "#F4F4F0",
      f"hair and clothes are always in the plan, one colour each, and no colour code for the editor to write on the model: {p_} {w_}")
D._ask, S._llm_ready = look_, was_ready
bad = D.sheet_faults("x", Path(d) / "sheet_seen.png", [{"part": "tail tip", "color": "white"}, {"part": "the tail", "color": "fox orange"}, {"part": "nose", "color": "black"}, {"part": "ears", "color": "white"}],
                     ["fox orange", "white", "black"])
check([q[0] for q in bad] == ["tail tip", "the tail"], f"what is painted otherwise than planned is found, what is not seen is no fault: {bad}")
D.can_look, D._ask = was_look, was_ask
words, rows_, _ = D.paint_plan("x", "olive green uniform, dark brown boots, white helmet", plain)
check([n for n, _ in rows_] == ["olive green", "dark brown", "white"], f"the colours in the user's words: {rows_}")
# ---------------------------------------------------------------- suggestions in words
t = S.suggest_3d_print_colors(filaments=["white", "black", "yellow", "red"], wanted=["olive green", "blue"])
check("olive green" in t and "NOT close" in t and "Swap" not in t, t)
t = S.set_3d_print_filaments("white, black, yellow, red, blue, green, brown, beige", owned=True)
check("8 filaments" in t and "The four that make the most colours" in t and "8 filaments" in D.guide_text(), t)
S.set_3d_print_filaments([], owned=True)
print(f"check_5710_mix: {n} checks passed")
