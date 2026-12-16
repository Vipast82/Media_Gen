"""5.50.0: the 3D assembly's root-cause fixes. The faces joined across UV islands (Surface), view-weighted votes,
smoothing, arbitration and clean-up of the part masks, the plan fixes (no backing panels in it, groups for side-named
repeats), the engine-bay backing panel, the delivered-GLB report, reuse_from, and Blender decimating a seamed mesh
without cracking it (with RIG_PYTHON pointing at a Python that has bpy)."""
import json, math, os, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "build"))
import numpy as np
import trimesh
import server as S
import assembly3d as A
A.init(S)
ok = 0


def check(c, msg):
    global ok
    assert c, msg
    ok += 1


def seamed(m, islands_axis=0):
    """m with its vertices split into UV islands along one axis (like a GLB with many islands): faces on either
    side of x=0 share no vertex."""
    v, f = m.vertices, m.faces
    side = (m.triangles_center[:, islands_axis] >= 0).astype(int)
    nv, nf, uv = [], [], []
    for s_ in (0, 1):
        idx = np.nonzero(side == s_)[0]
        used = np.unique(f[idx])
        remap = {u: k + len(nv) for k, u in enumerate(used)}
        nv += [v[u] for u in used]
        uv += [[0.25 + 0.5 * s_ + 0.2 * v[u][1], 0.5 + 0.2 * v[u][2]] for u in used]
        nf += [[remap[a] for a in f[i]] for i in idx]
    out = trimesh.Trimesh(np.array(nv), np.array(nf), process=False)
    from PIL import Image
    img = Image.new("RGB", (64, 64), (200, 30, 30))
    out.visual = trimesh.visual.TextureVisuals(uv=np.array(uv), image=img)
    return out


# --- Surface: pieces across UV islands
sph = trimesh.creation.icosphere(4)
soup = seamed(sph)
raw = trimesh.Trimesh(soup.vertices, soup.faces, process=False)
lab = trimesh.graph.connected_component_labels(raw.face_adjacency, node_count=len(raw.faces))
check(len(np.unique(lab)) == 2, "the test sphere is two islands as stored")
surf = A.Surface(soup)
check(surf.n == len(soup.faces) and len(surf.pieces(np.ones(surf.n, bool))) == 1,
      "Surface joins the islands: one piece, same faces")

# --- clean: crumbs dropped, holes filled, blocked faces respected
c = surf.centres
cap = np.nonzero(c[:, 1] > 0.5)[0]                            # a cap of the sphere
crumb = np.nonzero((c[:, 1] < -0.9))[0][:3]                   # a crumb at the other pole
hole = cap[np.linalg.norm(c[cap] - np.array([0, 1, 0]), axis=1) < 0.15]
noisy = np.setdiff1d(np.r_[cap, crumb], hole)
check(len(surf.pieces(np.isin(np.arange(surf.n), noisy))) >= 2, "the noisy mask has a crumb")
cl = surf.clean(noisy)
check(set(hole) <= set(cl), "clean fills the hole in the cap")
check(not (set(crumb) & set(cl)), "clean drops the crumb")
blk = np.zeros(surf.n, bool)
blk[hole] = True
check(not (set(hole) & set(surf.clean(noisy, blk))), "a hole another part owns is not filled")
r = surf.report(cl)
check(r["pieces"] == 1 and r["rim_m"] > 0 and abs(r["area"] - float(surf.area[cl].sum())) < 1e-9, "report: 1 piece")

# --- smoothing: a ragged rim settles, but stops at a crease
box = trimesh.creation.box((1, 1, 1)).subdivide().subdivide().subdivide()
bs = A.Surface(box)
top = bs.normals[:, 1] > 0.9
s0 = np.where(top, 1.0, 0.0)
rng = np.random.default_rng(1)
noise = s0.copy()
flip = rng.random(bs.n) < 0.15
noise[flip & top] = 0.0                                       # holes in the top's mask
sm = bs.smooth(noise)
check((sm[top] >= A.NAME_MIN_SCORE).mean() > 0.97, "smoothing fills a speckled mask on a flat panel")
side = np.abs(bs.normals[:, 0]) > 0.9
check((sm[side] < A.NAME_MIN_SCORE).all(), "smoothing does not spread over the box's 90 degree edge")

# --- votes weighted by how squarely a view sees a face
ids = np.array([[0, 0, 1, -1]])
normals = np.array([[0.0, 0, 1], [1.0, 0, 0]])                 # face 0 faces the front camera, face 1 is edge-on
m_front = np.array([[1.0, 1.0, 0.0, 0.0]])                    # the front view's mask covers face 0 only
side_ids = np.array([[1, 1, 1, 0]])
m_side = np.array([[1.0, 1.0, 1.0, 0.0]])                     # the side view covers face 1
v = A.vote_faces([ids, side_ids], [m_front, m_side], 2, normals, [[0, 0], [90, 0]])
check(v[1] > 0.9, f"a face is judged by the view that sees it squarely ({v})")
check(abs(A.cam_dir(90, 0)[0] - 1) < 1e-9 and abs(A.cam_dir(0, 0)[2] - 1) < 1e-9, "camera directions: 90 = +X")
check(len(A.NAME_VIEWS) == 9 and [90, 6] in A.NAME_VIEWS and [270, 6] in A.NAME_VIEWS, "the sides are looked at")

# --- claim_faces: arbitration and clean-up on the surface
boxes = {"cap": (np.array([-1.0, 0.4, -1.0]), np.array([1.0, 1.0, 1.0])),
         "band": (np.array([-1.0, -0.2, -1.0]), np.array([1.0, 0.45, 1.0]))}
sc_cap = np.where(c[:, 1] > 0.5, 0.9, 0.0)
sc_cap[crumb] = 0.9
sc_band = np.where((c[:, 1] > 0.0) & (c[:, 1] < 0.55), 0.7, 0.0)
got = A.claim_faces({"the cap": sc_cap, "the band": sc_band}, {"the cap": ["cap"], "the band": ["band"]},
                    c, boxes, surf)
check(set(got) == {"cap", "band"} and not (set(got["cap"]) & set(got["band"])), "each face goes to one part")
check(len(surf.pieces(np.isin(np.arange(surf.n), got["cap"]))) == 1, "the claimed cap is one piece")
overlap = (c[:, 1] > 0.5) & (c[:, 1] < 0.55)
check(np.isin(np.nonzero(overlap)[0], got["cap"]).mean() > 0.5, "where both match, the higher score wins")

# --- the plan: backing panels dropped, groups inferred for side-named repeats
plan = {"category": "vehicle", "parts": [
    {"id": "body", "name": "Body", "source": "whole", "region": {}},
    {"id": "wheel_fl", "name": "WheelFL", "parent": "body", "joint": {"type": "spin"}, "region": {}},
    {"id": "wheel_fr", "name": "WheelFR", "parent": "body", "joint": {"type": "spin"}, "region": {}},
    {"id": "door_left", "name": "DoorLeft", "parent": "body", "joint": {"type": "hinge"}, "region": {}},
    {"id": "hood", "name": "Hood", "parent": "body", "joint": {"type": "hinge"}, "region": {}},
    {"id": "hood_backing", "name": "HoodBacking", "parent": "body", "source": "backing", "region": {}}]}
n = A.normalise_plan(json.loads(json.dumps(plan)))
ids_ = [q["id"] for q in n["parts"]]
check("hood_backing" not in ids_, "a backing panel in a passed plan is dropped, not cut out as a part")
g = {q["id"]: q.get("group") for q in n["parts"]}
check(g["wheel_fl"] == g["wheel_fr"] == "wheel" and not g.get("hood") and not g.get("door_left"),
      f"WheelFL and WheelFR form a group; a lone door does not ({g})")
src = Path(A.__file__).read_text()
check('"parts": [q for q in parts if q.get("source") != "backing"]' in src, "plan_json is written without the panels")

# --- backing: joined normals, and dropped under a built part
door = soup.submesh([np.nonzero(c[:, 0] > 0.3)[0]], append=True)
bp = A.backing_part({"id": "d", "name": "D", "region": {}}, door, 0.02, "body")
check(bp is not None, "a backing panel is made")
bm = bp[1]
lab = trimesh.graph.connected_component_labels(bm.face_adjacency, node_count=len(bm.faces))
check(len(np.unique(lab)) == 1, "the backing panel is one piece (normals of the joined surface)")
bp2 = A.backing_part({"id": "d", "name": "D", "region": {}}, door, 0.02, "body", drop=0.3)
check(abs((bp[1].bounds[0][1] - bp2[1].bounds[0][1]) - 0.3) < 1e-6, "drop lowers the panel (the engine-bay floor)")
check("built from its own picture" in src and "drop = max(drop, min(float(mhi[1] - blo[1])" in src,
      "a panel over a built part is dropped below it")

# --- the delivered-GLB report
tmp = Path(tempfile.mkdtemp())
_bx = trimesh.creation.box((0.1, 0.1, 0.1))
broken = trimesh.Trimesh(np.vstack([_bx.vertices + [0.3 * i, 0, 0] for i in range(60)]),
                         np.vstack([_bx.faces + len(_bx.vertices) * i for i in range(60)]), process=False)
sc = trimesh.Scene()
sc.add_geometry(soup, geom_name="Body_Geo")
sc.add_geometry(broken, geom_name="Crumbs_Geo")
sc.export(tmp / "r.glb")
rep = A.glb_report(tmp / "r.glb")
check(rep["Body"]["pieces"] == 1 and rep["Body"]["textured"], f"a seamed textured body reads as 1 piece ({rep})")
check(rep["Crumbs"]["crumbs"] == 60 > A.SHATTER_CRUMBS, "a part in 60 crumbs is counted as broken up")
check("broken into loose pieces in the GLB" in src and "no texture or colour in the GLB" in src,
      "the job warns about broken-up and bare parts")
check("cut check (pieces; open edge" in src and "ragged or broken cuts" in src, "each cut is measured in the notes")
check('files["debug_zip"]' in src, "a debug pack is saved")

# --- reuse_from and hidden parts at 512 voxels
check('params_extra={"shape_512": True}' in src, "hidden parts start at 512 voxels")
check("reuse_from: Optional[str] = None" in src and 'prod["reused_from"] = old["id"]' in src, "reuse_from is offered")
store = {"old1": {"id": "old1", "tool": "create_3d_assembly", "status": "done",
                  "params": {"plan": n, "plan_raw": plan, "seed": 7, "inputs": {"image": "/x/ref.png"}},
                  "prod": {"whole": "c1", "pic_engine": "c2", "model_engine": "c3"}},
         "c1": {"id": "c1", "status": "done", "files": {"glb": "/files/personal/3d/w.glb"}},
         "c2": {"id": "c2", "status": "done", "files": {"png": "/files/personal/3d/p.png"}},
         "c3": {"id": "c3", "status": "failed", "files": {}}}
real = {k: getattr(S, k) for k in ("_get", "_update", "_url_to_path", "STATE_DIR")}
S._get = lambda j: store.get(j)
S._update = lambda j, **kw: None
S._url_to_path = lambda u: tmp / Path(u).name
S.STATE_DIR = tmp
(tmp / "w.glb").write_bytes(b"x")
(tmp / "p.png").write_bytes(b"x")
(tmp / "assembly" / "old1").mkdir(parents=True)
np.savez(tmp / "assembly" / "old1" / "segments.npz", v=np.zeros((3, 3)), f=np.zeros((1, 3), int), lab=np.zeros(1))
store["new1"] = {"id": "new1", "status": "queued", "library": "personal", "name": "x",
                 "params": {"prompt": "x", "inputs": {}, "plan": None, "reuse_from": "old1"}, "prod": {}}
seen = {}


def stop(*a, **kw):
    raise RuntimeError("stop here")


A._child = lambda client, jid, prod, key, *a, **kw: (seen.update(prod=dict(prod)), stop())[1]
import reuse as _reuse
_as_up = _reuse._as_upload
_reuse._as_upload = lambda src, name: name
try:
    A.run_assembly(None, "new1")
except RuntimeError as exc:
    check("stop here" in str(exc), f"run_assembly got to the whole model ({exc})")
check(seen["prod"].get("whole") == "c1" and seen["prod"].get("pic_engine") == "c2"
      and "model_engine" not in seen["prod"], f"the whole model and finished steps are reused, a failed one not ({seen})")
check((tmp / "assembly" / "new1" / "segments.npz").is_file(), "the segmentation cache is copied")
for k, v_ in real.items():
    setattr(S, k, v_)
_reuse._as_upload = _as_up

# --- Blender: decimating a seamed mesh does not crack it (the 1,634-piece body)
py = os.environ.get("RIG_PYTHON")
if py and Path(py).is_file():
    big = seamed(trimesh.creation.icosphere(6))
    big.export(tmp / "seamed.glb")
    script = tmp / "dec.py"
    script.write_text(f"""
import sys, bpy
sys.path.insert(0, {str(Path(__file__).resolve().parent.parent.parent / 'rig')!r})
bpy.ops.wm.read_factory_settings(use_empty=True)
import rig_assembly as RA
from pathlib import Path
o = RA._import_part(Path({str(tmp / 'seamed.glb')!r}), "T")
RA._decimate(o, 4000)
bpy.ops.object.select_all(action="DESELECT")
o.select_set(True)
bpy.ops.export_scene.gltf(filepath={str(tmp / 'dec.glb')!r}, export_format="GLB", use_selection=True)
import os
os._exit(0)                     # (the bpy module can crash while shutting down)
""")
    subprocess.run([py, str(script)], check=True, capture_output=True, timeout=600)
    rep = A.glb_report(tmp / "dec.glb")
    (k, r), = rep.items()
    check(r["pieces"] == 1 and r["faces"] <= 4000 and r["textured"],
          f"Blender decimates a seamed, textured mesh into one piece with its texture ({rep})")
else:
    print("check_550: Blender check skipped (RIG_PYTHON not set)")
# 5.50.1: vertex colours count as colour; the engine-bay floor stays inside the body
sc2 = trimesh.Scene()
sc2.add_geometry(bp[1], geom_name="DBacking_Geo")
sc2.export(tmp / "c.glb")
check(A.glb_report(tmp / "c.glb")["DBacking"]["textured"], "a vertex-coloured panel is not called bare")
tub = trimesh.creation.box((2.0, 1.0, 4.0))
tub.apply_translation([0, 0.7, 0])                          # a body whose underside is at 0.2
under = A._underside(tub)
check(np.allclose(under(np.array([[0.0, 0.0], [0.5, 1.5], [3.0, 0.0]])), 0.2, atol=0.02),
      "the body's underside is found under every point (the nearest cell outside it)")
check("under(v[:, [0, 2]]) + depth" in src, "the dropped panel is lifted to the body's underside where it would poke out")
print(f"check_550 (all): {ok} checks passed")
