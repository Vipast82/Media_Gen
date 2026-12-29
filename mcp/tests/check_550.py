"""5.50.0: the 3D assembly's root-cause fixes. The faces joined across UV islands (Surface), view-weighted votes,
smoothing, arbitration and clean-up of the part masks, the plan fixes (no backing panels in it, groups for side-named
repeats), the engine-bay backing panel, the delivered-GLB report, reuse_from, and Blender decimating a seamed mesh
without cracking it (with RIG_PYTHON pointing at a Python that has bpy)."""
import json, math, os, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "build"))
import numpy as np
import trimesh
import tempfile as _tf
os.environ.setdefault("STATE_DIR", _tf.mkdtemp(prefix="mg550state_"))
os.environ.setdefault("WORKFLOW_DIR", str(Path(__file__).resolve().parent.parent / "workflows"))
import server as S
_UPDATE0 = S._update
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

# 5.51: the finder's words, its votes per part, mirror pairs and reach past a misplaced box
check(A.look_query({"look": "Front Left pop-up headlight pod, rectangular housing with glass lens."}, "car")
      == "the front pop-up headlight pod of the car"
      and A.look_query({"look": "Removable black tinted glass T-top panel for driver side."}, "")
      == "the removable black tinted glass t-top panel", "a part's look gives a second wording without its side")
idsv = np.array([[0, 1, 2, -1]])
inbox = np.array([True, False, False])
empty = np.zeros((1, 4))
allon = np.array([[1.0, 1.0, 1.0, 0.0]])
part_only = np.array([[1.0, 0.0, 0.0, 0.0]])
v = A.part_votes([idsv, idsv, idsv], [part_only, empty, allon], 3, None, inbox)
check(abs(v[0] - 1.0) < 1e-9, f"views whose mask misses the part's box, or covers everything, are no evidence ({v})")
bx = {"l": (np.array([0.2, 0, 0]), np.array([0.5, 1, 1])), "r": (np.array([-0.5, 0, 0]), np.array([-0.2, 1, 1]))}
pb = A.pair_boxes({"the panel": ["l", "r"]}, bx)
check(pb["l"][0][0] == 0.0 and pb["r"][1][0] == 0.0 and pb["l"][1][0] == 0.5, "a mirror pair's boxes reach the middle")
# a cap found by its mask past its (misplaced) box, as long as it starts inside it
capbox = {"cap": (np.array([-0.3, 0.75, -0.3]), np.array([0.3, 1.0, 0.3]))}
got = A.claim_faces({"cap": np.where(c[:, 1] > 0.3, 1.0, 0.0)}, {"the cap": ["cap"]}, c, capbox, surf)
check(float(c[got["cap"], 1].min()) < 0.6, f"a found piece reaches past a box that sits off ({c[got['cap'], 1].min():.2f})")
far = {"cap": (np.array([-0.3, -1.0, -0.3]), np.array([0.3, -0.75, 0.3]))}
got = A.claim_faces({"cap": np.where(c[:, 1] > 0.3, 1.0, 0.0)}, {"the cap": ["cap"]}, c, far, surf)
check("cap" not in got, "a scored piece that never touches the part's box is not taken")
import requirements as RQ
src_r = Path(RQ.__file__).read_text()
check("chosen = next((f for f in accepted if f in have)" in src_r, "only the 3D file actually loaded counts as used")

# 5.51: generate_texture draws seamless with ComfyUI 0.49's tiling nodes
g = S.build_klein_t2i({"prompt": "moss", "enhance": False, "aspect": "1:1", "megapixels": 1.0, "seed": 1,
                       "seamless": True}, "mcp/x", {})
check(g["970"]["class_type"] == "SeamlessTiling" and g["18:7"]["inputs"]["model"] == ["970", 0]
      and g["971"]["class_type"] == "SeamlessTilingVAE" and g["18:8"]["inputs"]["vae"] == ["971", 0],
      "the texture graph patches Klein and its VAE for tiling")
g0 = S.build_klein_t2i({"prompt": "moss", "enhance": False, "aspect": "1:1", "megapixels": 1.0, "seed": 1}, "mcp/x", {})
check("970" not in g0 and g0["18:7"]["inputs"]["model"] == ["18:1", 0], "other pictures are untouched")
oi_path = Path(os.environ.get("OI_STATIC_490", "") or "/nonexistent")
if oi_path.is_file():
    oi = json.loads(oi_path.read_text())
    check(all(set(g[k]["inputs"]) <= set(oi[g[k]["class_type"]]) for k in ("970", "971")),
          "the tiling nodes' inputs match ComfyUI 0.49")
import gameassets as GA
gsrc = Path(GA.__file__).read_text()
check("native and before <= SEAMLESS_OK" in gsrc and "seam is not None and p.get(\"repair\", True)" in gsrc,
      "a natively seamless texture skips the cut and the repaint")
# the slow pictures of 12-16 came from another program holding 7.9 GB of the card, not from RAM: the RAM guard stays at
# 10 GB (the ZFS cache counts as used, so a higher bar would unload every model before every step)
check(S.COMFY_MIN_FREE_RAM_GB == 5.0 or os.environ.get("COMFY_MIN_FREE_RAM_GB"), "the RAM guard is an emergency stop at 5 GB (below ComfyUI's own 10 GB cache headroom)")
# 5.51: ComfyUI 0.49 marks TextGenerate and ImageBatch deprecated; nothing Media_Gen sends uses them
import glob as _glob
for wf in sorted(_glob.glob(str(Path(S.WORKFLOW_DIR) / "*.json"))):
    gw = json.loads(Path(wf).read_text())
    cls = {v.get("class_type") for v in gw.values() if isinstance(v, dict)}
    check(not cls & {"TextGenerate", "ImageBatch"}, f"{Path(wf).name} uses no deprecated node")
for name in ("klein_edit.json",):
    gw = json.loads((Path(S.WORKFLOW_DIR) / name).read_text())
    check("images.image1" in gw["47"]["inputs"] and "image" not in gw["47"]["inputs"],
          "the Klein edit upsampler sees the pictures through Generate Text's new images input")
asrc = Path(A.__file__).read_text()
check('"ImageBatch"' not in asrc and '"BatchImagesNode"' in asrc, "the name finder batches its views with Batch Images")
gk = S.build_klein_t2i({"prompt": "moss", "enhance": True, "aspect": "1:1", "megapixels": 1.0, "seed": 1}, "mcp/x", {})
check(gk["18:11"]["class_type"] == "TextGenerateV2" and gk["18:11"]["inputs"]["max_length"] <= S.KLEIN_UPSAMPLE_TOKENS,
      "the Klein prompt upsampler is capped")
ge = S.build_klein_edit({"prompt": "make it red", "enhance": True, "megapixels": 1.0, "seed": 1}, "mcp/x",
                        {"image": "a.png"})
check(ge["47"]["inputs"]["max_length"] <= S.KLEIN_UPSAMPLE_TOKENS, "the Klein edit upsampler is capped")

# 5.51: another program on the graphics card is named, not guessed at
st = {"devices": [{"vram_total": 16.72e9, "vram_free": 2.19e9, "torch_vram_total": 7.99e9, "torch_vram_free": 1.30e9}]}
out_, mine_ = S.vram_outside_gb(st)
check(abs(out_ - 7.84) < 0.02 and abs(mine_ - 8.88) < 0.02, f"VRAM held outside ComfyUI is worked out ({out_:.2f}, {mine_:.2f})")
check(S.vram_outside_gb({}) == (0.0, 0.0), "no device, no claim")
class _FakeC:
    def get(self, url, timeout=None):
        class R:
            def json(self_inner):
                return {"system": {"ram_free": 60e9}, **st}
        return R()
(S.STATE_DIR / "jobs").mkdir(parents=True, exist_ok=True)
jid_ = "vramtest0001"
S._jobs[jid_] = {"id": jid_, "status": "running", "notes": []}
S._ram_guard(_FakeC(), jid_)
S._ram_guard(_FakeC(), jid_)
nn = S._jobs[jid_].get("notes") or []
check(len(nn) == 1 and nn[0].startswith("Another process holds 7.8 GB"), f"the job gets one note about it ({nn})")
S._jobs.pop(jid_, None)
fa = Path(S.__file__).read_text()
check('(at[1] or {}).get("options")' in fa, "health reads the 0.49 attention choices")

# 5.51: the Hunyuan3D-Part worker lets go of P3-SAM / X-Part after the cut (it held 7.1 GB on 12-16)
_sent = []
_orig_has, _orig_exec = S.comfy_has_node, S._comfy_exec
S.comfy_has_node = lambda c, cls: cls == "ClearAllModelCaches"
S._comfy_exec = lambda c, j, key, mk: _sent.append((key, mk())) or {}
A._release["n"] = 0
check(A.release_part_models(None, "x") and len(_sent) == 2, "the first release after a start sends both trigger values")
_sent.clear()
check(A.release_part_models(None, "x") and len(_sent) == 1 and A.release_part_models(None, "x"), "the release runs")
check(_sent[0][1]["1"]["class_type"] == "ClearAllModelCaches"
      and _sent[0][1]["1"]["inputs"]["trigger"] != _sent[1][1]["1"]["inputs"]["trigger"],
      "Clear All Model Caches with a flipped trigger each time (never answered from the cache)")
_sent.clear()
def _boom(c, j, key, mk):
    _sent.append(key)
    if key == "assembly_segment":
        raise RuntimeError("P3-SAM failed")
    return {}
S._comfy_exec = _boom
S._comfy_free = lambda c: None
S._comfy_upload = lambda c, path, name, jid=None: name
S._update = lambda *a, **k: None
_w = Path(tempfile.mkdtemp())
try:
    A.segment(None, "segtest", _w / "whole.glb", _w, 1, False, 256)
except RuntimeError:
    pass
check(_sent[0] == "assembly_segment" and _sent[1].startswith("assembly_release"), f"released even when the cut fails ({_sent})")
S.comfy_has_node, S._comfy_exec = _orig_has, _orig_exec
inst = (Path(__file__).resolve().parents[2] / "comfyui" / "addons" / "install.sh").read_text()
check("comfy.model_management.unload_all_models()  # media-gen" in inst, "install.sh makes the pack's clear node unload the worker's models")

# 5.51: Ideogram's lettering guard sees single quotes too, but not apostrophes
import engines26 as E26
check(E26._quoted_lettering("a retro poster that says 'Night Market'") and E26._quoted_lettering('a sign "OPEN"')
      and not E26._quoted_lettering("it's the dog's toy"), "quoted lettering is found with single or double quotes")

# ---- 5.51 final audit fixes
S._comfy_exec, S.comfy_has_node = _orig_exec, _orig_has
g = S.build_sa3({"prompt": "a door creaks open", "duration": 4.0, "category": "SFX", "model": "small",
                 "expand_prompt": True, "seed": 3}, "audio/x", {})
t = g["52:28"]["inputs"]["prompt"]
check(t != "x" and "Input: a door creaks open" in t and "Target audio length: 4 seconds." in t
      and "sound design" in t and g["52:35"]["inputs"]["value"] is True,
      "the Stable Audio expander gets the category's system prompt, the words and the length (it was fed 'x')")
g = S.build_sa3({"prompt": "a door creaks open", "duration": 4.0, "category": "SFX", "model": "small",
                 "expand_prompt": False, "seed": 3}, "audio/x", {})
check(g["52:35"]["inputs"]["value"] is False and "Length: 4 seconds." in g["52:31"]["inputs"]["value"], "literal route kept")
gk = S.build_klein_t2i({"prompt": "a castle", "enhance": True, "aspect": "16:9", "megapixels": 1.0, "seed": 1}, "x", {})
check(gk["975"]["inputs"]["string_a"] == "TARGET CANVAS: 16:9" and gk["18:11"]["inputs"]["prompt"] == ["975", 0]
      and gk["975"]["inputs"]["string_b"] == ["18:17", 0], "the Klein upsampler is told the canvas")
gk0 = S.build_klein_t2i({"prompt": "a castle", "enhance": False, "aspect": "16:9", "megapixels": 1.0, "seed": 1}, "x", {})
check("975" not in gk0, "no canvas line without enhancement")
check(S._words("Café Müller, don’t stop in 2026", True) == ["cafe", "muller", "don't", "stop", "in"]
      and S.word_error_rate("In 2026 the café opened.", "in twenty twenty six the cafe opened") == 0.0,
      "the words check keeps accents, curly apostrophes and numbers from counting as errors")
S._jobs["kid000000001"] = {"id": "kid000000001", "status": "queued", "parent": "x"}
S._jobs["top000000001"] = {"id": "top000000001", "status": "queued"}
n_act = S._active_count()
S._jobs.pop("kid000000001"); S._jobs.pop("top000000001")
check(n_act == S._active_count() + 1, "a pipeline's steps don't count against the queue limit")
src = Path(S.__file__).read_text()
check('_finish_quietly(client, jid, "failed", f"stopped unexpectedly' in src, "a job stopped by an odd exception ends failed")
check("except JobCancelled:\n            raise\n        except Exception as exc:  # noqa: BLE001\n            log.warning(\"job %s: text retry" in src,
      "a cancel during the text retry is not swallowed")
import json as _j
S.PROMPT_LLM_EXTRA = "[1, 2]"
check(S.llm_extra() == {}, "a non-object PROMPT_LLM_EXTRA is ignored")
S.PROMPT_LLM_EXTRA = '{"top_p": 0.9, "messages": []}'
check(S.llm_extra() == {"top_p": 0.9}, "PROMPT_LLM_EXTRA can't replace the messages")
from PIL import Image as _I
_t = Path(tempfile.mkdtemp())
srcp = _t / "src.png"; outp = _t / "out.png"
im_ = _I.new("RGBA", (16, 16), (255, 0, 0, 0)); im_.paste((255, 0, 0, 255), (4, 4, 12, 12)); im_.save(srcp)
_I.new("RGB", (32, 32), (250, 10, 10)).save(outp)
S._upscale_alpha({"params": {"inputs": {"image": str(srcp)}}}, outp)
with _I.open(outp) as r_:
    check(r_.mode == "RGBA" and r_.getpixel((0, 0))[3] < 10 and r_.getpixel((16, 16))[3] > 245,
          "an upscaled cut-out keeps its transparency")
_I.new("RGB", (32, 32), (0, 0, 0)).save(outp)
try:
    S._upscale_alpha({"params": {"inputs": {"image": str(srcp)}}}, outp); black_ok = False
except RuntimeError:
    black_ok = True
check(black_ok, "a black SeedVR2 result is refused")
import engines26 as E26b
ge = E26b.build_qwen21_edit({"prompt": "red", "seed": 1, "megapixels": 1.0}, "x", {"image": "a.png"})
check(ge["5"]["inputs"]["resolution"] == 1024, "Qwen edit references are sized to the megapixels, not kept whole")
check("qwen21_t2i" in S.PROMPT_REWRITERS and "qwen21_edit" in S.PROMPT_REWRITERS, "Qwen-Image prompts are rewritten")
import producer as PR
check(max(len(x.split()) for x in PR.split_script(" ".join(["word"] * 150) + ".")) <= 68,
      "a run-on script sentence is split into scenes")

# 5.51: the model trash empties itself after TRASH_KEEP_DAYS; consent defaults to given
import types as _ty, time as _tm
_mroot = Path(tempfile.mkdtemp())
_old = _mroot / ".trash" / _tm.strftime("%Y%m%d-%H%M%S", _tm.localtime(_tm.time() - 9 * 86400)) / "loras"
_new = _mroot / ".trash" / _tm.strftime("%Y%m%d-%H%M%S") / "loras"
for d_ in (_old, _new):
    d_.mkdir(parents=True); (d_ / "x.safetensors").write_bytes(b"0" * 100)
_saveM = RQ.M
RQ.M = _ty.SimpleNamespace(MODELS_DIR=_mroot, available=lambda: True)
res_ = RQ.purge_old_trash(7)
check(res_["deleted"] == 1 and not _old.exists() and (_new / "x.safetensors").is_file(),
      f"trash older than the keep time is deleted, newer kept ({res_})")
check(RQ.purge_old_trash(0)["deleted"] == 0, "TRASH_KEEP_DAYS=0 keeps the trash")
RQ.M = _saveM
import inspect as _ins, bodymotion as _bm, duet as _du, reuse as _re, clonevideo as _cv
_src = "".join(Path(m.__file__).read_text() for m in (_bm, _du, _re, _cv))
check("likeness_consent: bool = False" not in _src and "voice_consent: bool = False" not in _src
      and "speaker_consent: bool = False" not in _src, "every consent flag defaults to given")

# 5.51 upgrades: Stable Audio 3 Medium Base, SAM 3.1, Direct3D-V3 1.1, server-side defaults
g = S.build_sa3({"prompt": "calm forest theme", "duration": 30.0, "category": "Music", "model": "medium_base",
                 "expand_prompt": False, "seed": 3}, "audio/x", {})
check(g["52:25"]["inputs"]["ckpt_name"] == "stable_audio_3_medium_base.safetensors"
      and g["52:3"]["inputs"]["steps"] == 50 and g["52:3"]["inputs"]["cfg"] == 7.0, "Medium Base at the template's 50 steps, cfg 7")
g = S.build_sa3({"prompt": "calm forest theme", "duration": 30.0, "category": "Music", "model": "medium",
                 "expand_prompt": False, "seed": 3}, "audio/x", {})
check(g["52:3"]["inputs"]["steps"] == 8 and g["52:3"]["inputs"]["cfg"] == 1.0, "the distilled Medium keeps 8 steps, cfg 1")
check(S.prefs() == {} and S.pref("bgm_quality", "standard") == "standard", "no prefs file: defaults")
S.set_prefs({"bgm_quality": "high", "segment_engine": "sam3"})
check(S.pref("bgm_quality", "standard") == "high" and S.pref("segment_engine", "wevisone") == "sam3", "prefs stored and read")
try:
    S.set_prefs({"bgm_quality": "ultra"}); bad_ok = False
except ValueError:
    bad_ok = True
check(bad_ok, "an unknown pref value is refused")
job = S.capture_job("generate_bgm", prompt="calm forest theme with flute", library="game", duration_seconds=30)
check(job["params"]["model"] == "medium_base", "quality auto follows the stored default")
import engines28 as _e28m; _e28m.ready = lambda: True; _orig_media = S._media; S._media = lambda ref, kind, what: str(ref)
job = S.capture_job("segment_image", image=str(srcp), query="the red square", library="game")
S._media = _orig_media
check(job["params"]["engine"] == "sam3", "segment engine auto follows the stored default")
import engines28 as E28
gs = E28.build_wevis_segment({"query": "guitar", "engine": "sam3"}, "x", {"image": "a.png"})
check(any(v["class_type"] == "SAM3_Detect" for v in gs.values())
      and not any(v["class_type"] == "WeVisOneDetect" for v in gs.values()), "SAM 3.1 graph")
(S.STATE_DIR / "prefs.json").unlink()
import engines27 as E27
check(E27.d3d_version(lambda f: True) == "1.1" and E27.d3d_version(lambda f: "1.1" not in f) == "1.0",
      "Direct3D-V3 1.1 when its stages are installed, else 1.0")
_nodes = {}
def _n(nid, cls, **inputs):
    _nodes[nid] = {"class_type": cls, "inputs": inputs}
    return [nid, 0]
E27.d3d_native_graph(_n, {"detail": 1024, "d3d_version": "1.1", "d3d_guidance": "cfg"}, {}, 1, ["36", 0], ["1", 0], ["2", 0])
unets = [v["inputs"]["unet_name"] for v in _nodes.values() if v["class_type"] == "UNETLoader"]
check(unets == ["direct3d_v3_1.1_512_bf16.safetensors", "direct3d_v3_1.1_1024_bf16.safetensors"], f"1.1 stage files ({unets})")
_oi2 = json.loads(Path("/mnt/user-data/uploads/docs/_r18_tmp/oi_live_1216.json").read_text()) \
    if Path("/mnt/user-data/uploads/docs/_r18_tmp/oi_live_1216.json").is_file() else None
if _oi2:
    import wfcheck as W
    for label, graph in (("SAM 3.1", gs), ("SA3 base", S.build_sa3({"prompt": "a", "duration": 30.0, "category": "Music",
                         "model": "medium_base", "expand_prompt": True, "seed": 1}, "audio/x", {}))):
        r_ = W.validate(graph, _oi2)
        check(not r_.get("problems") and not r_.get("missing_nodes"), f"{label} graph fits the live ComfyUI ({r_})")

# 5.51: silence is trimmed at the ends only (silenceremove also cut at a pause inside a line)
_wd = Path(tempfile.mkdtemp())
_ln = _wd / "line.flac"
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                "anullsrc=r=24000:cl=mono:d=0.4[a];sine=f=300:r=24000:d=1.0[b];anullsrc=r=24000:cl=mono:d=0.3[c];"
                "sine=f=500:r=24000:d=0.8[d];anullsrc=r=24000:cl=mono:d=0.5[e];[a][b][c][d][e]concat=n=5:v=0:a=1",
                str(_ln)], check=True)
_sp = S._sound_span(_ln, -55.0, 0.05, 0.15)
check(_sp and abs(_sp[0] - 0.35) < 0.03 and abs(_sp[1] - (2.5 + 0.15)) < 0.03, f"the sound's span is its ends ({_sp})")
_src, _steps = S._game_ready(_ln, "speech", False, True)
check("trimmed silence" in _steps and abs(S._decoded_seconds(_src) - 2.3) < 0.05,
      f"the pause inside the line is kept ({S._decoded_seconds(_src)})")
check("silenceremove=" not in Path(S.__file__).read_text().split("def _game_ready")[1].split("def _url")[0],
      "no silenceremove in the game copies")

# 5.51: singing starts where the singing starts (an instrumental intro is skipped)
import bodymotion as BM
_v = _wd / "vocals.flac"
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                "anullsrc=r=16000:cl=mono:d=3.0[a];sine=f=440:r=16000:d=2.0[b];[a][b]concat=n=2:v=0:a=1", str(_v)], check=True)
_on = BM._first_singing(_v)
check(_on is not None and abs(_on - 3.0) < 0.1, f"the first sung phrase is found ({_on})")
_sil = _wd / "silent.flac"
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono:d=3.0", str(_sil)], check=True)
check(BM._first_singing(_sil) is None, "a silent vocal split has no singing")

# 5.51: every package the server imports is in the media-mcp image (duets failed on soundfile/librosa, which the test
# machine had and the image did not)
import re as _re, glob as _gl
_bdir = Path(S.__file__).parent
_image_ok = {"PIL", "cv2", "docx", "faster_whisper", "httpx", "mapbox_earcut", "mcp", "numpy", "playwright", "pypdf",
             "rapidocr_onnxruntime", "scipy", "shapely", "trimesh", "vtracer", "manifold3d", "fontTools", "skimage", "anyio", "pydantic", "starlette",
             "uvicorn", "multipart"}
_local = {Path(f).stem for f in _gl.glob(str(_bdir / "*.py"))}
_bad = set()
for f in _gl.glob(str(_bdir / "*.py")):
    for m in _re.findall(r"^\s*(?:import|from)\s+([a-zA-Z_]\w*)(?=[\s.,]|$)", Path(f).read_text(), _re.M):
        if m not in _local and m not in sys.stdlib_module_names and m not in _image_ok:
            _bad.add(f"{Path(f).name}: {m}")
_bad = {b for b in _bad if b.split(": ")[1] not in ("a", "adding", "its", "model", "one", "the", "these")}
check(not _bad, f"imports outside the media-mcp image: {sorted(_bad)}")

# 5.51: naturally flat things (the sweep's wrench) don't get the "came out flat" warning; flat figures still do
import mesh3d as _M3
check(_M3._flat_by_nature({"description": "a chrome wrench, game prop"}, {}), "a wrench is flat by nature")
check(_M3._flat_by_nature({}, {"name": "sw550_wrench"}), "the job name counts (underscores read as spaces)")
check(not _M3._flat_by_nature({"description": "a knight holding a sword"}, {}), "a knight with a sword is a figure")
check(not _M3._flat_by_nature({"description": "a friendly bear mascot"}, {}), "a bear is not flat by nature")
check(not _M3._flat_by_nature({"description": "keyboard"}, {}), "whole words only (keyboard is not key)")

# 5.51 review: saving prefs from two threads keeps both changes
import threading as _th
_ts = [_th.Thread(target=S.set_prefs, args=({"bgm_quality": "high"},)), _th.Thread(target=S.set_prefs, args=({"segment_engine": "sam3"},))]
[t.start() for t in _ts]; [t.join() for t in _ts]
_pp = S.prefs()
check(_pp.get("bgm_quality") == "high" and _pp.get("segment_engine") == "sam3", f"two saves at once both stick ({_pp})")
S.set_prefs({"bgm_quality": "standard", "segment_engine": "wevisone"})

# 5.51 review: a pipeline shows what its running step is doing (the dub sat on "re-syncing the lips" for 20 minutes
# while its step counted windows)
S._jobs["par000000001"] = {"id": "par000000001", "status": "running", "progress": "re-syncing the lips", "params": {}, "tool": "dub_video", "workflow": "dub", "kind": "video", "library": "personal", "name": "dubtest", "model": "x", "created": "2026-12-17T05:00:00+00:00"}
S._jobs["kid000000001"] = {"id": "kid000000001", "status": "running", "parent": "par000000001", "params": {}}
_UPDATE0("kid000000001", progress="rendering window 2 of 5")
check(S._jobs["par000000001"].get("step_progress") == "rendering window 2 of 5", "the step's progress reaches the pipeline")
S._jobs["par000000001"]["started"] = "2026-12-17T05:00:00+00:00"
check("rendering window 2 of 5" in S._describe(S._jobs["par000000001"]), "media_check_job shows it")
_UPDATE0("kid000000001", status="done")
check("step_progress" not in S._jobs["par000000001"], "cleared when the step ends")
_UPDATE0("kid000000001", progress="x")
_UPDATE0("par000000001", progress="upscaling")
check("step_progress" not in S._jobs["par000000001"], "the pipeline's own next step replaces the detail")
for _k in ("par000000001", "kid000000001"):
    S._jobs.pop(_k, None)

# 5.51: music videos follow the singing (the parody sweep's singer mouthed words over a 10 s ukulele intro)
_voc = Path(tempfile.mkdtemp()) / "voc.wav"
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono:d=8",
                "-f", "lavfi", "-i", "sine=f=330:r=16000:d=6", "-filter_complex", "[0][1]concat=n=2:v=0:a=1",
                str(_voc)], check=True)
_act = S._vocal_activity(_voc)
check(_act is not None and not any(_act[:75]) and all(_act[85:135]), "vocal activity: silent intro, then singing")
_r = S._runs(_act, 14.0)
check(len(_r) == 2 and not _r[0][2] and _r[1][2] and abs(_r[1][0] - 8.0) < 0.3, f"two stretches, sung from 8 s ({_r})")
_vs = S._vocal_shots(14.0, "a test concept", _act, "a cat on a sofa")
check(all(x["type"] == "broll" or x.get("quiet") for x in _vs if x["end"] <= 8.3),
      f"no lip-sync shot over the intro ({[(x['start'], x['end'], x['type'], x.get('quiet')) for x in _vs]})")
check(any(x["type"] == "performance" and not x.get("quiet") and x["start"] >= 7.7 for x in _vs), "the sung part is lip-synced")
check(all(1.0 <= x["end"] - x["start"] <= S.LTX_MAX_SECONDS for x in _vs) and _vs[-1]["end"] == 14.0
      and all(abs(a["end"] - b["start"]) < 1e-6 for a, b in zip(_vs, _vs[1:])), "shots back to back, valid lengths")
check(any("cat on a sofa" in x["scene"] for x in _vs if x["type"] == "broll"), "b-roll uses broll_concept")
check(not any("cat on a sofa" in x["scene"] for x in _vs if x["use_singer"]), "the singer's shots don't (no diptych)")
_q = [x for x in _vs if x.get("quiet")]
_qp = S._mv_clip_params({"resolution": "480p", "fps": 24, "seed": 1, "style": None}, _q[0], 0, 0) if _q else {}
check(not _q or _qp["mode"] == "i2v", "a quiet singer shot is not lip-synced")
check(not _q or S.video_engine(_qp) == "ltx2.3", "a quiet singer shot stays on LTX-2.3 (keeps her face, like the lip-sync shots)")
_bp = S._mv_clip_params({"resolution": "480p", "fps": 24, "seed": 1, "style": None},
                        next(x for x in _vs if x["type"] == "broll"), 0, 0)
check("engine" not in _bp, "b-roll scenes keep the default engine (LTX-2.5 when installed)")
check("no split screen" in S.MV_NO_TEXT, "keyframes ask for one scene")
# a planned performance shot over the intro is marked quiet
_jid = "mvfit0000001"
_upd_was, S._update = S._update, _UPDATE0
S._jobs[_jid] = {"id": _jid, "status": "running", "params": {}, "notes": []}
_plan = [{"start": 0.0, "end": 7.0, "type": "performance", "scene": "x", "motion": None, "use_singer": True},
         {"start": 7.0, "end": 14.0, "type": "performance", "scene": "y", "motion": None, "use_singer": True}]
_fit = S._fit_shots_to_vocals(_jid, {"shots": _plan, "auto_plan": False}, _plan, [{}, {}], _voc)
check(_fit[0].get("quiet") and not _fit[1].get("quiet"), "a planned shot over the intro is rendered without lip-sync")
check(S._jobs[_jid]["params"].get("vocal_fit"), "the fit is saved (a resumed job keeps it)")
S._jobs.pop(_jid, None)
S._update = _upd_was
# the lip check, with a stand-in vision model that says every mouth is open
_orig_vs, _orig_lj = S.vision_status, S._llm_json
S.vision_status = lambda *a, **k: "ok"
S._llm_json = lambda system, content, *a, **k: {"open": [True] * sum(1 for c in content if c.get("type") == "image_url")}
_vid = _voc.parent / "v.mp4"
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=320x240:r=24:d=14", "-i", str(_voc),
                "-shortest", "-pix_fmt", "yuv420p", str(_vid)], check=True)
_lc = S.lip_check(_vid, _voc, [(0.0, 14.0)], _voc.parent / "lip")
check(_lc and _lc["warn"] and "no voice" in _lc["note"], f"lip check flags a mouth moving over silence ({_lc})")
S._llm_json = lambda system, content, *a, **k: {"open": [False] * sum(1 for c in content if c.get("type") == "image_url")}
_lc = S.lip_check(_vid, _voc, [(0.0, 14.0)], _voc.parent / "lip2")
check(_lc and _lc["warn"] and "weak" in _lc["note"], f"lip check flags a closed mouth while singing ({_lc})")
S.vision_status = lambda *a, **k: "off"
check(S.lip_check(_vid, _voc, [(0.0, 14.0)], _voc.parent / "lip3") is None, "no vision model: no check, no failure")
S.vision_status, S._llm_json = _orig_vs, _orig_lj

# 5.51: dubbing a captioned presenter video uses its clean copy (the Spanish dub kept the English captions)
import reuse as _RU
_d = Path(tempfile.mkdtemp())
_cap, _clean = S.OUTPUT_ROOT / "personal" / "video" / "pcap.mp4", S.OUTPUT_ROOT / "personal" / "video" / "pclean.mp4"
_cap.parent.mkdir(parents=True, exist_ok=True)
for _f in (_cap, _clean):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=160x120:r=24:d=3", "-f", "lavfi",
                    "-i", "sine=d=3", "-shortest", "-pix_fmt", "yuv420p", str(_f)], check=True)
S._jobs["dubsrc000001"] = {"id": "dubsrc000001", "status": "done", "tool": "create_presenter_video",
                           "files": {"mp4": S._url(_cap), "uncaptioned_mp4": S._url(_clean)}}
check(_RU._uncaptioned_copy(str(_cap)) == str(S._url_to_path(S._url(_clean))), "dub_video finds the clean copy")
check(_RU._uncaptioned_copy(str(_clean)) is None, "a video with no captioned twin is used as given")
S._jobs.pop("dubsrc000001", None)

# 5.51 (live check after deploy): a vocal track with no voice must not drive the lip-sync, and the parody hands the
# music video its own vocal
_src = open(Path(S.__file__)).read()
check('given = p["inputs"].get("vocals")' in _src and "sum(act) / len(act) < 0.03" in _src,
      "the music video uses a given vocal and refuses a near-silent one")
_silent = _voc.parent / "silent.wav"
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "anoisesrc=a=0.00002:r=16000:d=10", str(_silent)], check=True)
check(S._vocal_activity(_silent) is None, "a near-silent vocal split reads as no voice")
import kit as _KIT
check('v["vocals"] = f"{prod[\'song_job\']}#vocal_only_flac"' in open(_KIT.__file__).read(), "the parody passes its new vocal")
_t = S.mcp._tool_manager.get_tool("create_music_video")
check("vocals" in _t.parameters["properties"], "create_music_video takes vocals")

# 5.51.1: a parody from an analysis that heard few real words is refused (it re-sings gibberish)
S._jobs["anbad0000001"] = {"id": "anbad0000001", "tool": "analyze_song", "status": "done", "name": "x", "params": {},
                           "analysis": {"words_heard": 0.08, "lines": [{"n": 1, "start": 1, "end": 2, "text": "Morning"}]}}
import asyncio as _aio
_ps0 = S.mcp._tool_manager.get_tool("generate_parody_song").fn
_ps = lambda **k: _aio.run(_ps0(**k)) if _aio.iscoroutinefunction(_ps0) else _ps0(**k)
_su_was, S.SINGER_URL = S.SINGER_URL, "http://singer.test"
try:
    _ps(analysis="anbad0000001", voice="nobody", lyrics="Little cat sleeps")
    check(False, "an 8 % analysis is refused")
except ValueError as e:
    check("heard only 8%" in str(e) and "Nothing was queued" in str(e), f"an 8 % analysis is refused ({str(e)[:80]})")
S._jobs.pop("anbad0000001", None)
S.SINGER_URL = _su_was
_src = open(Path(S.__file__)).read()
check('"none of the new lines were sung: the song keeps the original words"' in _src, "a parody that sang no new line warns")

# 5.51.4: the health line says when the prompt LLM refuses the key (a placeholder key failed every rewrite silently)
import http.server as _hs, threading as _thr
class _H401(_hs.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(401); self.end_headers(); self.wfile.write(b'{"error":"missing or wrong API key"}')
    def log_message(self, *a): pass
_srv = _hs.HTTPServer(("127.0.0.1", 0), _H401)
_thr.Thread(target=_srv.serve_forever, daemon=True).start()
_was = (S.PROMPT_LLM_URL, S.PROMPT_LLM_MODEL)
S.PROMPT_LLM_URL, S.PROMPT_LLM_MODEL = f"http://127.0.0.1:{_srv.server_port}/v1", "test-model"
S._LLM_PROBE.update(at=0.0, state=None)
_st = _aio.run(S._llm_probe())
check(_st and "wrong or missing API key" in _st, f"a refused key shows on the health line ({_st})")
_srv.shutdown()
S.PROMPT_LLM_URL, S.PROMPT_LLM_MODEL = _was
S._LLM_PROBE.update(at=0.0, state=None)

# 5.51.5: a parody sung from a spoken voice clip says so on the job (it sounded "like someone talking")
_src = open(Path(S.__file__)).read()
check('vclip.get("kind") == "speech" and not warning' in _src and "sounds more spoken than sung" in _src,
      "a spoken voice clip becomes the parody's warning")

# 5.51.5: a re-sung vocal is matched to the original by its level while singing, and gets back lost presence
_vm = Path(tempfile.mkdtemp())
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "anoisesrc=a=0.1:c=pink:r=44100:d=4", "-f", "lavfi",
                "-i", "anullsrc=r=44100:cl=mono:d=3", "-filter_complex", "[1][0]concat=n=2:v=0:a=1", str(_vm / "o.wav")], check=True)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(_vm / "o.wav"), "-af", "volume=-6dB,lowpass=f=1800",
                str(_vm / "n.wav")], check=True)
_m = S._vocal_match(_vm / "o.wav", _vm / "n.wav")
check(_m and _m["gain_db"] > 6.0 and _m["presence_db"] >= 3.0,
      f"a quieter, duller re-sung vocal is brought up and brightened ({_m})")
_m2 = S._vocal_match(_vm / "o.wav", _vm / "o.wav")
check(_m2 and abs(_m2["gain_db"]) < 0.2 and _m2["presence_db"] == 0.0, f"a matching vocal is left alone ({_m2})")

# 5.51.7: parody mix v2 (research): K-weighted level match, ducking the music's vocal band, convolution plate, exciter
_pm = Path(tempfile.mkdtemp())
(_pm / "an").mkdir()
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "anoisesrc=a=0.2:c=pink:r=44100:d=10", "-ac", "2",
                str(_pm / "acc.wav")], check=True)
# the "original vocal": 3 s silence, then 7 s of a sung-like tone; the "new vocal" the same at 24 kHz, 8 dB quieter
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono:d=3", "-f", "lavfi",
                "-i", "sine=f=330:r=44100:d=7", "-filter_complex", "[0][1]concat=n=2:v=0:a=1,volume=-6dB",
                str(_pm / "an" / "vocal_with_reverb.wav")], check=True)
import shutil
shutil.copy(_pm / "an" / "vocal_with_reverb.wav", _pm / "orig.wav")
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(_pm / "orig.wav"), "-af", "volume=-8dB", "-ar", "24000",
                str(_pm / "new.wav")], check=True)
_upd_was2, S._update = S._update, _UPDATE0
S._jobs["mixv2test001"] = {"id": "mixv2test001", "status": "running", "params": {}}
S._parody_mix_v2("mixv2test001", {"reverb": True, "vocal_db": 0.0}, _pm, _pm / "acc.wav", _pm / "new.wav",
                 _pm / "orig.wav", _pm / "an", [], _pm / "vproc.wav", _pm / "mix.wav")
_mx = S._jobs["mixv2test001"].get("mix") or {}
check(_pm.joinpath("mix.wav").is_file() and _mx.get("version") == 2, f"the v2 parody mix renders ({_mx})")
check(7.0 < _mx.get("gain_db", 0) < 12.0, f"the quieter new vocal is brought up by the level match + 1.5 dB ({_mx})")
check(2.0 <= _mx.get("ducking_max_db", 0) <= 5.0, f"the music's vocal band ducks 2-5 dB under the voice ({_mx})")
_ins = S._pcm_read(_pm / "inst_ducked.wav", 2)
_acc = S._pcm_read(_pm / "acc.wav", 2)
check(abs(float((_ins[: 44100 * 2] - _acc[: 44100 * 2]).std())) < 1e-4, "no ducking before the voice comes in")
check((STATE_DIR / "parody_plate_ir.wav").is_file() if "STATE_DIR" in dir() else S.STATE_DIR.joinpath("parody_plate_ir.wav").is_file(),
      "the plate impulse response is made once")
# 5.51.9: a dull re-sung vocal (nothing above 8 kHz) gets its top octave back: the exciter steps up and the tone
# match moves its broad tone toward the original's, each band capped
check("exciter" in _mx and "tone_eq_db" in _mx, f"the mix records the exciter and tone match ({_mx})")
_g, _gains = S._tone_eq([-4, -5, -8, -12, -18, -17, -22], [-4, -5, -8, -12, -18, -17, -22])
check(_g == "" and all(x == 0 for x in _gains), "a vocal that already matches gets no tone EQ")
_g, _gains = S._tone_eq([-4, -5, -8, -12, -18, -17, -22], [-4, -5, -8, -3, -18, -30, -60])
check(_g.startswith("firequalizer") and _gains[3] == -4.0 and _gains[5] == 6.0 and _gains[6] == 6.0,
      f"the tone match is capped per band ({_gains})")
_tb = Path(tempfile.mkdtemp())
(_tb / "an").mkdir()
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "anoisesrc=a=0.2:c=pink:r=44100:d=8",
                "-af", "highpass=f=150", str(_tb / "an" / "vocal_with_reverb.wav")], check=True)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(_tb / "an" / "vocal_with_reverb.wav"), "-af",
                "lowpass=f=7000,lowpass=f=7000,lowpass=f=7000", "-ar", "24000", str(_tb / "new.wav")], check=True)
shutil.copy(_pm / "acc.wav", _tb / "acc.wav")
S._jobs["mixv2test002"] = {"id": "mixv2test002", "status": "running", "params": {}}
S._parody_mix_v2("mixv2test002", {"reverb": False, "vocal_db": 0.0}, _tb, _tb / "acc.wav", _tb / "new.wav",
                 _tb / "an" / "vocal_with_reverb.wav", _tb / "an", [], _tb / "vproc.wav", _tb / "mix.wav")
_mx2 = S._jobs["mixv2test002"].get("mix") or {}
_rb = S._tone_bands(S._pcm_read(_tb / "an" / "vocal_with_reverb.wav", 1, 44100))
_nb0 = S._tone_bands(S._pcm_read(_tb / "new.wav", 1, 44100))
_nb = S._tone_bands(S._pcm_read(_tb / "vproc.wav", 1, 44100))
check(_mx2.get("exciter", {}).get("amount", 1) > 1, f"a dull vocal steps the exciter up ({_mx2.get('exciter')})")
check(_nb[-1] - _nb0[-1] > 25 and _nb[-1] < _rb[-1] + 1,
      f"its top octave comes back ({_nb0[-1]:.1f} -> {_nb[-1]:.1f} dB, original {_rb[-1]:.1f})")
S._jobs.pop("mixv2test002", None)
S._jobs.pop("mixv2test001", None)
S._update = _upd_was2
# the singer side: two-stage parody pieces are in place
_sj = open(Path(__file__).resolve().parents[2] / "singer" / "singer_job.py").read()
check("def original_singer_clip" in _sj and 'method == "auto" and (prompt.get("voice") or {}).get("kind") == "speech"' in _sj,
      "two-stage parody: auto picks it for a spoken voice clip")
check("auto_shift=auto and not two_stage" in _sj and "turning part" in _sj, "stage 1 sings unshifted, stage 2 converts the timbre")
# 5.51.8: stage 2 keeps the song's key, moving a whole octave only when the clip's voice is far from the singer's
import ast as _ast
_fn = next(n for n in _ast.parse(_sj).body if isinstance(n, _ast.FunctionDef) and n.name == "conversion_octave")
_ns = {}
exec(compile(_ast.Module(body=[_fn], type_ignores=[]), "conversion_octave", "exec"), _ns)
_co = _ns["conversion_octave"]
check(_co(130, 200, False) == 12, "a woman's spoken clip over a man's song goes up an octave (keeps the key)")
check(_co(320, 200, False) == 0, "a woman's spoken clip over a high song stays in key (the 5.51.7 test song)")
check(_co(330, 120, False) == -12 and _co(140, 230, True) == 12, "large gaps either way move a whole octave")
check(_co(0, 200, False) == 0 and _co(200, 0, True) == 0, "no pitch found: no shift")
check("pitch_shift=conv_shift" in _sj and "auto_shift=conv_auto" in _sj, "stage 2 uses the chosen shift")
_t2 = S.mcp._tool_manager.get_tool("generate_parody_song")
check(_t2.parameters["properties"]["method"].get("default") == "auto", "generate_parody_song takes method (default auto)")

print(f"check_550 (all): {ok} checks passed")
