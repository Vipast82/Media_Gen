"""5.48.0 create_3d_assembly: plan -> whole model -> parts (cut by region, built) -> joints -> Blender assembly.
The children and the LLM are faked; with RIG_PYTHON set (bpy 4.2), the real Blender step runs."""
import json, math, os, shutil, subprocess, sys, tempfile, zipfile
from pathlib import Path
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "build"))
import trimesh
from PIL import Image
import io
import server as S
import assembly3d as A
import mesh_tools as MT
ok = 0
def check(c, msg):
    global ok
    assert c, msg
    ok += 1

tmp = Path(tempfile.mkdtemp())
store = {}
S._get = lambda jid: store.get(jid)
S._update = lambda jid, **kw: store.setdefault(jid, {}).update(kw)
S.STATE_DIR, S._dest, S._url, S._sidecar = tmp, (lambda lib, kind: tmp), (lambda p: str(p)), (lambda *a, **k: None)
S._url_to_path = lambda u: u
S.UPLOAD_DIR = tmp / "uploads"
Image.new("RGB", (512, 512), (200, 30, 30)).save(tmp / "car.png")

# a car: long along X (to test the quarter turn), wheels fused, a hood on top at the +X end
def car():
    body = trimesh.creation.box((4.0, 0.7, 1.8)); body.apply_translation((0, 0.65, 0))
    hood = trimesh.creation.box((1.3, 0.08, 1.6)); hood.apply_translation((1.3, 1.04, 0))
    parts = [body, hood]
    for x in (-1.3, 1.3):
        for z in (-0.95, 0.95):
            w = trimesh.creation.cylinder(0.33, 0.25, sections=20)
            w.apply_translation((x, 0.33, z))
            parts.append(w)
    m = trimesh.util.concatenate(parts)
    m = m.subdivide().subdivide()
    m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=np.tile([200, 20, 20, 255], (len(m.vertices), 1)))
    return m
car().export(tmp / "whole.glb")
eng = trimesh.creation.box((0.6, 0.5, 0.8)); eng.export(tmp / "engine.glb")

PLAN = {"object": "test sports car", "category": "vehicle", "length_m": 4.5, "front": "the headlights end",
        "parts": [
            {"id": "body", "name": "Body", "parent": None, "source": "whole", "region": {}, "joint": {"type": "fixed"}},
            {"id": "hood", "name": "Hood", "parent": "body", "source": "whole",
             "region": {"left_right": [0.05, 0.95], "bottom_top": [0.8, 1.0], "back_front": [0.66, 1.0]},
             "joint": {"type": "hinge", "axis": "left_right", "edge": "back top", "opens": "up", "degrees": 60}},
            {"id": "wheel", "name": "Wheel", "parent": "body", "source": "whole", "layer": "wheels",
             "region": {"left_right": [0, 0.2], "bottom_top": [0, 0.5], "back_front": [0.8, 1.0]},
             "instances": [{"suffix": "FL", "region": {"left_right": [0, 0.16], "bottom_top": [0, 0.5], "back_front": [0.72, 1.0]}},
                           {"suffix": "FR", "region": {"left_right": [0.84, 1.0], "bottom_top": [0, 0.5], "back_front": [0.72, 1.0]}},
                           {"suffix": "RL", "region": {"left_right": [0, 0.16], "bottom_top": [0, 0.5], "back_front": [0.0, 0.28]}},
                           {"suffix": "RR", "region": {"left_right": [0.84, 1.0], "bottom_top": [0, 0.5], "back_front": [0.0, 0.28]}}],
             "joint": {"type": "spin", "axis": "left_right"}},
            {"id": "engine", "name": "Engine", "parent": "body", "source": "build", "layer": "engine", "look": "a V8",
             "region": {"left_right": [0.3, 0.7], "bottom_top": [0.3, 0.7], "back_front": [0.65, 0.95]}, "joint": {"type": "fixed"}}],
        "motions": [{"name": "Hood_Open", "parts": ["hood"], "seconds": 1.5}]}
pl = A.normalise_plan(json.loads(json.dumps(PLAN)))
check([q["name"] for q in pl["parts"]][:3] == ["Body", "Hood", "Wheel_FL"] and len(pl["parts"]) == 7, "instances expanded")
check({m["name"] for m in pl["motions"]} >= {"Hood_Open", "Wheel_Spin"}, f"a motion per moving group {[m['name'] for m in pl['motions']]}")

S._llm_json = lambda system, content, *a, **k: (json.loads(json.dumps(PLAN)) if "plan" in system.lower()
                                                 else {"front": "left"})
S._llm_ready = lambda: True
kids = {}
S.capture_job = lambda tool, **kw: {"tool": tool, **kw}
def create_child(parent, spec):
    cid = f"c{len(kids)}"; kids[cid] = spec; return cid
S.create_child = create_child
def run_child(client, cid, label):
    sp = kids[cid]
    if sp["tool"] == "generate_3d_model":
        return {"id": cid, "files": {"glb": str(tmp / ("engine.glb" if "engine" in sp["name"] else "whole.glb"))}}
    return {"id": cid, "files": {"png": str(tmp / "car.png")}}
S.run_child = run_child
import mesh3d
mesh3d.nodes_ready = lambda classes, ttl=300: False
MT.render = lambda *a, **k: [tmp / "car.png"]
MT.angles_sheet = lambda g, w, dest, **k: (shutil.copyfile(g, dest.with_suffix(".glb")) and None)
MT.thumbnail = lambda *a, **k: None
MT.rig_cleanup = lambda jid: None
RIG_PY = os.environ.get("RIG_PYTHON")
RIG = Path(__file__).resolve().parents[2] / "rig"
def fake_rig_run(client, jid, spec, src):
    root = tmp / "rigwork" / "assembly"; shutil.rmtree(root.parent, ignore_errors=True); root.mkdir(parents=True)
    zipfile.ZipFile(src).extractall(root)
    spec_json = json.loads((root / "assembly.json").read_text())
    store[jid]["_spec"] = spec_json
    out = tmp / "rigwork" / "out"
    if RIG_PY:
        r = subprocess.run([RIG_PY, str(RIG / "rig_blender.py"), "assembly", str(root / "assembly.json"), str(out), "car",
                            json.dumps({"formats": ["glb"]})], capture_output=True, text=True, timeout=600, cwd=str(RIG))
        assert "RESULT" in r.stdout, r.stdout[-2000:] + r.stderr[-2000:]
        res = json.loads(next(l for l in r.stdout.splitlines() if l.startswith("RESULT "))[7:])
        res["local"] = {k: str(out / v) for k, v in res["files"].items()}
        return res
    out.mkdir(parents=True, exist_ok=True); (out / "car_assembly.glb").write_bytes((tmp / "whole.glb").read_bytes())
    return {"local": {"assembly_glb": str(out / "car_assembly.glb")}, "files": {}}
MT.rig_run = fake_rig_run
import reuse
reuse._as_upload = lambda src, name: "upload:" + name

store["a1"] = {"id": "a1", "name": "car", "library": "personal", "status": "queued", "tool": "create_3d_assembly",
               "params": {"prompt": "a sports car with an opening hood and spinning wheels, engine underneath",
                          "inputs": {"image": str(tmp / "car.png")}, "plan": None, "category": "auto",
                          "parts_engine": "auto", "complete_parts": True, "max_build": 6, "formats": ["glb"], "seed": 5}}
A.run_assembly(None, "a1")
j = store["a1"]
check(j["status"] == "done", f"done ({j.get('error')})")
spec = j["_spec"]
names = [p["name"] for p in spec["parts"]]
check(set(names) >= {"Body", "Hood", "Wheel_FL", "Wheel_RR", "Engine"}, f"parts {names}")
hood = next(p for p in spec["parts"] if p["name"] == "Hood")
wfl = next(p for p in spec["parts"] if p["name"] == "Wheel_FL")
check(wfl["parent"] == "Body" and hood["parent"] == "Body", "hierarchy")
# canonical frame: length on Z (the car was long on X), front +Z (the fake vision says the front is on the left)
pm = trimesh.load(str(tmp / "rigwork" / "assembly" / "parts" / "body.glb"), force="mesh")
ext = pm.bounds[1] - pm.bounds[0]
check(ext[2] > ext[0] * 1.5 and abs(max(ext) - 4.5) < 0.6, f"turned and scaled to 4.5 m ({ext.round(2)})")
check(pm.bounds[0][1] > -0.05, "on the ground")
hm = trimesh.load(str(tmp / "rigwork" / "assembly" / "parts" / "hood.glb"), force="mesh")
check(abs(hood["pivot"][2] - hm.bounds[0][2]) < 1e-3 and abs(hood["pivot"][1] - hm.bounds[1][1]) < 1e-3,
      "hood pivot at its back top edge")
mot = {m["name"]: m for m in spec["motions"]}
hq = mot["Hood_Open"]["tracks"][0]["rotation"][-1][1]
# the hood's front must go up: rotate its centre about the pivot
ax = np.array(hq[:3]); ang = 2 * math.atan2(np.linalg.norm(ax), hq[3]); ax = ax / np.linalg.norm(ax)
c = hm.centroid - np.array(hood["pivot"])
rot = c * math.cos(ang) + np.cross(ax, c) * math.sin(ang) + ax * np.dot(ax, c) * (1 - math.cos(ang))
check(rot[1] > c[1] + 0.2, f"the hood opens up ({c.round(2)} -> {rot.round(2)})")
check(mot["Wheel_Spin"]["loop"] and len(mot["Wheel_Spin"]["tracks"]) == 4, "four wheels spin in one looping motion")
wm = trimesh.load(str(tmp / "rigwork" / "assembly" / "parts" / "wheel_fl.glb"), force="mesh")
check(np.allclose(wfl["pivot"], (wm.bounds[0] + wm.bounds[1]) / 2, atol=1e-3), "wheel pivot at its hub")
check(wm.bounds[1][0] > 0 and wm.bounds[0][2] > 0, f"the front-left wheel is front (+Z) left (+X) {wm.bounds.round(2)}")
files = j["files"]
check(all(k in files for k in ("glb", "viewer_html", "joints_json", "plan_json")), f"files {list(files)}")
html = Path(files["viewer_html"]).read_text()
check("GLTFLoader" in html and Path(files["glb"]).name in html, "viewer loads the assembly")
if RIG_PY:      # Blender's export at rest must match the parts it was built from (else the job warns)
    check("does not match" not in str(j.get("warning") or "") + " ".join(j.get("notes") or []),
          f"the exported GLB matches its parts ({str(j.get('warning'))[:200]})")
else:           # the stand-in export is the whole model, not the parts: the check notices
    check("does not match" in str(j.get("warning") or ""), "a GLB that differs from its parts is flagged")
jj = json.loads(Path(files["joints_json"]).read_text())
check(any(p["joint"]["type"] == "hinge" for p in jj["parts"]), "joints json")
check(any("Engine" in n and "built" in n for n in j["notes"]), "engine built from its own picture")
madeA = {pp["name"]: pp.get("made") for pp in json.loads(Path(j["files"]["joints_json"]).read_text())["parts"]}
check(sum(1 for v in madeA.values() if v and v.startswith("a copy of")) == 3,
      f"box-cut wheels: the most complete one copied to the other three ({madeA})")
check(any(n.endswith("Backing") for n in madeA) and all(madeA[n] == "an inner panel behind its cut-out part"
                                                         for n in madeA if n.endswith("Backing")),
      "box-cut parts get an inner panel on the body")
if RIG_PY:
    import struct
    b = Path(files["glb"]).read_bytes(); n = struct.unpack("<I", b[12:16])[0]; g = json.loads(b[20:20 + n])
    anims = {a["name"] for a in g.get("animations", [])}
    check({"Hood_Open", "Wheel_Spin"} <= anims, f"glTF animations {anims}")
    print("  real Blender assembly checked")
print(f"check_assembly: {ok} checks passed")

# the segmentation route: X-Part's closed parts (in its own normalised frame) are lined up, coloured and matched
def xpart_parts():
    body = trimesh.creation.box((4.0, 0.7, 1.8)); body.apply_translation((0, 0.65, 0))
    hood = trimesh.creation.box((1.3, 0.08, 1.6)); hood.apply_translation((1.3, 1.04, 0))
    ws = []
    for x in (-1.3, 1.3):
        for z in (-0.95, 0.95):
            w = trimesh.creation.cylinder(0.33, 0.25, sections=20); w.apply_translation((x, 0.33, z)); ws.append(w)
    ps = [body, hood] + ws
    allv = np.concatenate([g.vertices for g in ps]); lo_, hi_ = allv.min(0), allv.max(0)
    for g in ps:                                   # X-Part: everything in [-1, 1]
        g.vertices = (g.vertices - (lo_ + hi_) / 2) / (hi_ - lo_).max() * 2
    return ps
mesh3d.nodes_ready = lambda classes, ttl=300: True
A.segment = lambda client, jid, glb, work, seed, xp, octree: {"seg_mesh": None, "labels": None, "parts": xpart_parts()}
store["a2"] = json.loads(json.dumps({k: v for k, v in store["a1"].items() if k in ("id", "name", "library", "tool")}))
store["a2"].update(id="a2", status="queued", params=dict(store["a1"]["params"], plan=PLAN))
store["a2"]["params"]["inputs"] = {"image": str(tmp / "car.png")}
A.run_assembly(None, "a2")
j2 = store["a2"]
check(j2["status"] == "done", "segmentation route done")
made = {p["name"]: p.get("made") for p in json.loads(Path(j2["files"]["joints_json"]).read_text())["parts"]}
check(made.get("Hood", "").startswith("segmented") and made.get("Wheel_RL", "").startswith("segmented"),
      f"hood and wheels from X-Part ({made})")
hm2 = trimesh.load(str(tmp / "rigwork" / "assembly" / "parts" / "hood.glb"), force="mesh")
check(hm2.visual.kind == "vertex" and hm2.bounds[0][2] > 0, "X-Part hood lined up at the front and coloured")
print(f"check_assembly (with segmentation): {ok} checks passed")

# 5.48.3: the segmentation saves to an absolute path under ComfyUI's output folder, X-Part is kept by an output node,
# and media-mcp reads the files through its own mount of that folder
g = A.seg_graph("mcp_x_whole.glb", 7, "mcp/j9/seg", True, 256)
check(g["6"]["inputs"]["file_path"] == A.COMFY_CONTAINER_OUT + "/mcp/j9/seg_segments", "absolute save path")
check(g["10"]["class_type"] == "PreviewAny" and g["11"]["inputs"]["source"] == ["9", 1],
      "save path and X-Part reported by output nodes (X-Part is no longer skipped)")
check("11" not in A.seg_graph("m.glb", 7, "mcp/j9/seg", False, 256), "no X-Part node when off")
outs = Path(tempfile.mkdtemp())
S.OUTPUT_ROOT = outs
(outs / S.COMFY_OUTPUT_SUBDIR / "mcp" / "j9").mkdir(parents=True)
f = outs / S.COMFY_OUTPUT_SUBDIR / "mcp" / "j9" / "seg_segments.ply"
f.write_bytes(b"ply-bytes")
entry = {"outputs": {"10": {"text": [A.COMFY_CONTAINER_OUT + "/mcp/j9/seg_segments.ply"]}}}
check(A._read_out(None, A._ui_text(entry, "10"), "seg_segments.ply", "mcp/j9") == b"ply-bytes" and not f.exists(),
      "read through the output mount and tidied")
f.write_bytes(b"glb-bytes")
check(A._read_out(None, A.COMFY_APP_OUT + "/mcp/j9/seg_segments.ply", "x") == b"glb-bytes",
      "ComfyUI's default output folder maps to the same mount (5.48.4 link)")
class _C:
    def get(self, url, params=None):
        class R: status_code = 404; content = b""
        return R()
try:
    A._read_out(_C(), "/somewhere/else/x.glb", "x.glb")
    check(False, "a file outside the mount must fail")
except RuntimeError as exc:
    check("/somewhere/else/x.glb" in str(exc), f"error names where the node saved ({exc})")
print(f"check_assembly (all): {ok} checks passed")

# 5.48.5: segmentation frame, built-part prompt and fit, side snapping (from the 5.48.3 Corvette)
import trimesh as _tm
src = _tm.creation.box(extents=[2.0, 1.3, 4.6]); src.apply_translation([0.1, 0.65, -0.2])
bump = _tm.creation.box(extents=[0.6, 0.4, 0.8]); bump.apply_translation([0.8, 1.2, 1.6])   # lopsided, like a car
src = _tm.util.concatenate([src.subdivide().subdivide(), bump.subdivide().subdivide()])
norm = src.vertices.copy(); norm = (norm - norm.mean(0)) / np.max(np.ptp(norm, 0))   # P3-SAM's unit copy
norm = norm[:, [2, 0, 1]] * np.array([1.0, -1.0, 1.0])                               # axes swapped, one flipped
back = A._align_to_source(norm, src.vertices)
check(float(np.abs(back - src.vertices).max()) < 1e-6, "a normalised, axis-swapped segmentation lines up with the model")
parts_ = [{"id": "body_shell", "group": None}, {"id": "chassis_frame", "group": None},
          {"id": "wheel_fl", "group": "wheel"}, {"id": "wheel_rr", "group": "wheel"}, {"id": "door_left", "group": None}]
w = A._without(parts_[1], parts_)
check("wheel" in w and "door" in w and "chassis" not in w and w.count("wheel") == 1, f"build prompt leaves out the rest ({w})")
m_ = _tm.creation.box(extents=[1.0, 0.5, 1.0])
A._fit_into(m_, (np.array([-0.5, 0, -2.0]), np.array([0.5, 0.33, 2.0])))
e = m_.extents
check(abs(e[1] - 0.33) < 1e-6 and abs(e[2] - 0.66 * 1.5) < 1e-6, f"a built part stretches up to 1.5x to fill its box ({e})")
door = {"id": "door_left", "source": "whole", "region": {"left_right": [0.15, 0.45], "bottom_top": [0.25, 0.75], "back_front": [0.4, 0.65]}}
wheel_r = {"id": "wheel_fr", "source": "whole", "region": {"left_right": [0.72, 0.85], "bottom_top": [0.0, 0.35], "back_front": [0.75, 0.9]}}
ttop = {"id": "ttop", "source": "whole", "region": {"left_right": [0.35, 0.48], "bottom_top": [0.75, 0.95], "back_front": [0.45, 0.65]}}
lamp = {"id": "lamp", "source": "whole", "region": {"left_right": [0.25, 0.4], "bottom_top": [0.45, 0.6], "back_front": [0.85, 0.95]}}
check(A._snap_region(door, "body")[0]["left_right"] == [0.0, 0.45] and A._snap_region(wheel_r, "body")[0]["left_right"] == [0.72, 1.0]
      and A._snap_region(ttop, "body")[0]["bottom_top"] == [0.75, 1.0] and not A._snap_region(lamp, "body")[1]
      and door["region"]["left_right"] == [0.15, 0.45], "side and roof parts reach the model's side/top; the plan is untouched")
print(f"check_assembly (all): {ok} checks passed")

# 5.48.5: the closed sheet comes from the exported GLB, after checking it matches its parts
import shutil as _sh
gdir = Path(tempfile.mkdtemp())
box_ = _tm.creation.box(extents=[1, 2, 3]); box_.export(gdir / "a.glb")
_sh.copyfile(gdir / "a.glb", gdir / "b.glb")
moved_ = box_.copy(); moved_.apply_translation([0, 0.5, 0]); moved_.export(gdir / "c.glb")
check(A._export_matches(gdir / "a.glb", gdir / "b.glb") is True, "an export that matches its parts passes")
bad = A._export_matches(gdir / "c.glb", gdir / "a.glb")
check(isinstance(bad, str) and "does not match" in bad, f"an export shifted from its parts is flagged ({bad})")
print(f"check_assembly (all): {ok} checks passed")

# 5.49: the joint review moves a hinge the vision model says is on the wrong edge
check(A._edge_ok("back top") and A._edge_ok("front") and not A._edge_ok("the windscreen end")
      and not A._edge_ok(""), "hinge edges the pivot code understands")
_rev = A.review_joints
A.review_joints = lambda obj, pics, hinged: [{"id": "hood", "ok": "no", "hinge_edge": "front top", "why": "test"}]
store["a3"] = json.loads(json.dumps({k: v for k, v in store["a1"].items() if not k.startswith("_")}))
store["a3"].update(id="a3", status="queued", prod={}, children=[], files={}, notes=[], warning=None)
store["a3"]["params"]["plan"] = json.loads(json.dumps(PLAN))
A.run_assembly(None, "a3")
j3 = store["a3"]
check(any("joint review: Hood hinged at its front top edge" in n for n in j3.get("notes") or []),
      f"the review's edge is used ({[n for n in j3.get('notes') or [] if 'joint' in n]})")
hood3 = next(pp for pp in j3["_spec"]["parts"] if pp["name"] == "Hood")
hm3 = trimesh.load(str(tmp / "rigwork" / "assembly" / "parts" / "hood.glb"), force="mesh")
check(abs(hood3["pivot"][2] - hm3.bounds[1][2]) < 1e-3, "the hood now pivots at its front edge")
A.review_joints = lambda obj, pics, hinged: [{"id": "hood", "ok": "no", "hinge_edge": "near the glass", "why": "x"}]
store["a4"] = json.loads(json.dumps({k: v for k, v in store["a3"].items() if not k.startswith("_")}))
store["a4"].update(id="a4", status="queued", prod={}, children=[], files={}, notes=[], warning=None)
store["a4"]["params"]["plan"] = json.loads(json.dumps(PLAN))
A.run_assembly(None, "a4")
check(any("may open the wrong way" in n for n in store["a4"].get("notes") or []),
      "an unclear answer is reported, the plan kept")
A.review_joints = _rev
print(f"check_assembly (all): {ok} checks passed")

# 5.49: parts found by name. Real Blender draws the views and face maps; a stand-in for WeVisOne-VL answers with the
# faces each name should find (so the votes, the side-free names and the claiming are what is tested)
check(A.part_query({"id": "door_left", "name": "DoorLeft"}, "car") == "the door of the car"
      and A.part_query({"id": "t", "name": "TTopLeft"}, "") == "the t-top"
      and A.part_query({"id": "rear_hatch", "name": "RearHatch"}, "car") == "the rear hatch of the car",
      "names lose their side words, keep front and rear")
ids_a = np.array([[0, 1, -1], [2, 2, -1]]); ids_b = np.array([[0, 3, 3], [-1, -1, 2]])
sc = A.vote_faces([ids_a, ids_b], [np.array([[1, 0, 0], [1, 1, 0]]), np.array([[0, 0, 0], [0, 0, 1]])], 5)
check(np.allclose(sc, [0.5, 0, 1.0, 0, 0]), f"votes are hits over views that see a face ({sc})")
if RIG_PY:
    _rr = MT.rig_run
    def rr2(client, jid, spec, src):
        if spec.get("kind") != "faceviews":
            return _rr(client, jid, spec, src)
        root = tmp / "fvwork"; shutil.rmtree(root, ignore_errors=True); root.mkdir()
        zipfile.ZipFile(src).extractall(root)
        out = root / "out"
        r = subprocess.run([RIG_PY, str(RIG / "rig_blender.py"), "faceviews", str(root / "model.glb"), str(out), "fv",
                            json.dumps({"views": spec["views"], "size": 256, "ids": "ids.glb"})],
                           capture_output=True, text=True, timeout=600, cwd=str(RIG))
        assert "RESULT" in r.stdout, r.stdout[-2000:] + r.stderr[-2000:]
        res = json.loads(next(l for l in r.stdout.splitlines() if l.startswith("RESULT "))[7:])
        res["local"] = {k: str(out / v) for k, v in res["files"].items()}
        return res
    MT.rig_run = rr2
    _rc = MT.rig_cleanup
    def rc2(jid):                                    # like the real one: the rig job's files go (5.49.2 lost its views)
        if jid.endswith("fv") and (tmp / "fvwork" / "out").is_dir():
            shutil.rmtree(tmp / "fvwork" / "gone", ignore_errors=True)
            (tmp / "fvwork" / "out").rename(tmp / "fvwork" / "gone")
        return _rc(jid)
    MT.rig_cleanup = rc2
    A.can_name_parts = lambda: True
    S._comfy_upload = lambda client, path, name, jid=None: (Path(path).read_bytes(), name)[1]
    shown = {}
    def fake_exec(client, jid, key, make):
        g = make()
        whole_m = trimesh.load(str(tmp / "fvwork" / "model.glb"), force="mesh", process=False)
        cen = whole_m.triangles_center
        outs = {}
        for nid, nd in g.items():
            if nd["class_type"] != "WeVisOneDetect":
                continue
            k = nid[1:]
            qtext = nd["inputs"]["query"]
            if "hood" in qtext:
                want = cen[:, 1] > 1.18                      # the hood slab on top (canonical frame, metres)
            elif "wheel" in qtext:
                want = cen[:, 1] < 0.5                       # the wheels at the bottom
            else:
                want = np.zeros(len(cen), bool)
            imgs = []
            for i in range(len(A.NAME_VIEWS)):
                ids = A.decode_ids((tmp / "fvwork" / "gone" / f"id_{i}.png").read_bytes())
                m = np.isin(ids, np.nonzero(want)[0]).astype(np.uint8) * 255
                fn = f"q{k}_{i}.png"
                buf = io.BytesIO(); Image.fromarray(m).save(buf, "PNG"); shown[fn] = buf.getvalue()
                imgs.append({"filename": fn, "subfolder": ""})
            outs[f"s{int(k) - 20}"] = {"images": imgs}
        return {"outputs": outs}
    S._comfy_exec = fake_exec
    _view0 = A._view
    A._view = lambda client, name, sub="": shown[name]
    store["a5"] = json.loads(json.dumps({k: v for k, v in store["a1"].items() if not k.startswith("_")}))
    store["a5"].update(id="a5", status="queued", prod={}, children=[], files={}, notes=[], warning=None)
    store["a5"]["params"]["plan"] = json.loads(json.dumps(PLAN))
    store["a5"]["params"]["joint_review"] = False
    mesh3d.nodes_ready = lambda classes, ttl=300: False          # no segmentation: naming is what finds the parts
    A.run_assembly(None, "a5")
    j5 = store["a5"]
    made5 = {pp["name"]: pp.get("made") for pp in json.loads(Path(j5["files"]["joints_json"]).read_text())["parts"]}
    check(made5.get("Hood", "").startswith("found by name"), f"the hood found by its name ({made5})")
    check(sum(1 for n, v in made5.items() if n.startswith("Wheel") and v and ("found by name" in v or "a copy" in v)) == 4,
          f"the four wheels found by name (and the best one copied) ({made5})")
    check(any(n.startswith("parts found by name: ") for n in j5["notes"]), "a note says how many were found by name")
    check("HoodBacking" in made5, f"a part found by name gets a backing panel too ({sorted(made5)})")
    check(not (j5.get("warning") or "").startswith("the exported GLB does not match"),
          f"the decimated GLB is not flagged against the undecimated parts ({j5.get('warning')})")
    A._view = _view0
    MT.rig_run = _rr
print(f"check_assembly (all): {ok} checks passed")
