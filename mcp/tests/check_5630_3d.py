"""5.63.0, the 3D review (audit code-3d): the wooden cart's failure chain and the other 3D findings, on a synthetic
cart (a box body, four cylinder wheels, a thin handle pole) standing at a yaw, with stand-ins for P3-SAM (an
over-segmented labelling with stray faces, in its own normalised frame) and for the name finder (face-index pictures
from the nine views, all above the horizon, drawn here without Blender; masks from the true parts).
No network, no GPU, no Blender. Each block names the finding it would fail on with the 5.62.6 code."""
import io, json, math, os, shutil, sys, tempfile, zipfile
from pathlib import Path
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "build"))
import trimesh
from PIL import Image
import server as S
import assembly3d as A
import mesh_tools as MT
import mesh3d
import texproject as TP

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
S._url_to_path = lambda u: Path(u)
S.UPLOAD_DIR = tmp / "uploads"
Image.new("RGB", (64, 64), (150, 110, 60)).save(tmp / "cart.png")

# ------------------------------------------------------------------ the cart
NAMES = ["Body", "Wheel_FL", "Wheel_FR", "Wheel_RL", "Wheel_RR", "Handle"]
R_W, T_W = 0.3, 0.12

def prims():
    """The cart's pieces as closed shells: body, wheels FL FR RL RR, handle pole. +X its left, +Y up, +Z its front."""
    ps = []
    body = trimesh.creation.box((1.0, 0.4, 1.6)); body.apply_translation((0, 0.55, 0))
    ps.append(body)
    for z, x in ((0.5, 1), (0.5, -1), (-0.5, 1), (-0.5, -1)):
        w = trimesh.creation.cylinder(R_W, T_W, sections=40)
        w.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [0, 1, 0]))
        w.apply_translation((x * (0.52 + T_W / 2), R_W, z))
        ps.append(w)
    h = trimesh.creation.cylinder(0.025, 0.9, sections=12)
    h.apply_transform(trimesh.transformations.rotation_matrix(math.radians(-30), [1, 0, 0]))   # leaning forward and up
    h.apply_translation((0, 0.955, 1.17))
    ps.append(h)
    return ps

def finer(p, most):
    """Smaller triangles. 5.74.0: trimesh's subdivide_to_size splits a long triangle and not its short-edged neighbour, which
    left a cylinder's ends joined to nothing; every triangle is split as often as the longest edge needs."""
    v, f = np.asarray(p.vertices), np.asarray(p.faces)
    while np.linalg.norm(v[f] - v[np.roll(f, 1, axis=1)], axis=2).max() > most:
        v, f = trimesh.remesh.subdivide(v, f)
    return v, f

PRIMS = prims()

def cart(yaw=0.0):
    """-> (mesh standing at `yaw` degrees, true part per face, face centres and normals before the yaw)."""
    out, lab = [], []
    for i, p in enumerate(PRIMS):
        v, f = finer(p, 0.07 if i == 0 else 0.05)
        out.append(trimesh.Trimesh(v, f, process=False))
        lab.append(np.full(len(f), i))
    m = trimesh.util.concatenate(out)
    cen, nor = m.triangles_center.copy(), m.face_normals.copy()
    rng = np.random.default_rng(3)
    m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=np.c_[rng.integers(60, 200, (len(m.vertices), 3)),
                                                                 np.full(len(m.vertices), 255)].astype(np.uint8))
    if yaw:
        m.apply_transform(trimesh.transformations.rotation_matrix(math.radians(yaw), [0, 1, 0]))
    return m, np.concatenate(lab), cen, nor

def p3sam_labels(truth, cen, nor, handle_apart=True):
    """An over-segmented labelling, as P3-SAM gives: the body in six, two wheels in tread / outer disc / inner disc,
    one wheel in two halves, one whole, the handle in two, three crumbs, and three stray faces of the body's back
    labelled as the front-left wheel's tread. -> 20 labels."""
    lab = np.zeros(len(truth), int)
    b = truth == 0
    lab[b] = (np.digitize(cen[b, 2], [-0.27, 0.27]) * 2 + (cen[b, 0] > 0)).astype(int)            # 0..5
    for w, base in ((1, 6), (2, 9)):
        f = truth == w
        side = np.sign(PRIMS[w].centroid[0])
        lab[f] = np.where(np.abs(nor[f, 0]) < 0.9, base, np.where(nor[f, 0] * side > 0, base + 1, base + 2))
    f = truth == 3
    lab[f] = np.where(cen[f, 2] > PRIMS[3].centroid[2], 12, 13)
    lab[truth == 4] = 14
    f = truth == 5
    lab[f] = np.where(cen[f, 1] > PRIMS[5].centroid[1], 15, 16) if handle_apart else 5   # else: in a body label
    body = np.nonzero(b)[0]
    for k, c in enumerate(((0.3, 0.75, -0.2), (-0.3, 0.75, 0.3), (0.0, 0.35, 0.0))):              # crumbs 17, 18, 19
        d = np.linalg.norm(cen[body] - np.array(c), axis=1)
        lab[body[np.argsort(d)[:6]]] = 17 + k
    d = np.linalg.norm(cen[body] - np.array((-0.4, 0.7, -0.8)), axis=1)                           # stray faces
    lab[body[np.argsort(d)[:3]]] = 6
    return lab

def region(lo, hi, obj):
    olo, ohi = obj
    s = ohi - olo
    return {"left_right": [float((ohi[0] - hi[0]) / s[0]), float((ohi[0] - lo[0]) / s[0])],
            "bottom_top": [float((lo[1] - olo[1]) / s[1]), float((hi[1] - olo[1]) / s[1])],
            "back_front": [float((lo[2] - olo[2]) / s[2]), float((hi[2] - olo[2]) / s[2])]}

OBJ = (np.min([p.bounds[0] for p in PRIMS], axis=0), np.max([p.bounds[1] for p in PRIMS], axis=0))

def plan(front_off=0.0, cross_handle=False, extra=None):
    """A plan as the LLM writes it: generous boxes (a wheel's box 2.5 times as thick and 1.15 times as round as the
    wheel, the handle's 0.3 wide). front_off: the front wheels' boxes sit this far too far forward (metres).
    cross_handle: the handle's box is misplaced: a low slab across the cart's width that crosses both front wheels
    (smaller than a wheel's box, as in the review's cart)."""
    parts = [{"id": "body", "name": "Body", "parent": None, "source": "whole", "region": {}, "joint": {"type": "fixed"}}]
    for i, suf in ((1, "fl"), (2, "fr"), (3, "rl"), (4, "rr")):
        lo, hi = PRIMS[i].bounds
        c = (lo + hi) / 2
        half = np.array([T_W * 1.25, R_W * 1.15, R_W * 1.15])
        c = c + np.array([0, 0.03, front_off if i in (1, 2) else 0.0])
        parts.append({"id": f"wheel_{suf}", "name": f"Wheel_{suf.upper()}", "parent": "body", "source": "whole",
                      "layer": "wheels", "region": region(c - half, c + half, OBJ),
                      "joint": {"type": "spin", "axis": "left_right"}})
    lo, hi = PRIMS[5].bounds
    if cross_handle:
        reg = {"left_right": [0.0, 1.0], "bottom_top": [0.2, 0.4], "back_front": [0.5, 0.6]}
    else:
        reg = region(np.array([-0.15, lo[1] - 0.05, lo[2] - 0.05]), np.array([0.15, hi[1], hi[2]]), OBJ)
    parts.append({"id": "handle", "name": "Handle", "parent": "body", "source": "whole", "region": reg,
                  "joint": {"type": "hinge", "axis": "left_right", "edge": "back bottom", "opens": "up", "degrees": 30}})
    return {"object": "wooden cart", "category": "other", "front": "the handle end", "parts": parts + (extra or []),
            "motions": []}

# ------------------------------------------------------------------ face-index pictures without Blender
def id_map(m, az, el, size=256, n=500_000):
    """What the rig service's faceviews step draws: the face index per pixel (-1: none), seen from (az, el)."""
    d = A.cam_dir(az, el)
    r = np.cross([0, 1.0, 0], d); r /= np.linalg.norm(r)
    u = np.cross(d, r)
    pts, fid = trimesh.sample.sample_surface(m, n, seed=7)
    pts, fid = np.r_[np.asarray(pts), m.triangles_center], np.r_[np.asarray(fid), np.arange(len(m.faces))]
    front = (m.face_normals @ d) > 0.02
    pts, fid = pts[front[fid]], fid[front[fid]]
    c = (m.bounds[0] + m.bounds[1]) / 2
    rad = float(np.linalg.norm(m.bounds[1] - m.bounds[0])) / 2 * 1.05
    x = np.clip(np.round(((pts - c) @ r / rad * 0.5 + 0.5) * (size - 1)), 0, size - 1).astype(int)
    y = np.clip(np.round((0.5 - (pts - c) @ u / rad * 0.5) * (size - 1)), 0, size - 1).astype(int)
    dep = (pts - c) @ d
    order = np.argsort(dep)                                     # the nearest point is written last
    buf, zb = np.full(size * size, -1), np.full(size * size, -1e9)
    buf[(y * size + x)[order]] = fid[order]
    zb[(y * size + x)[order]] = dep[order]
    z2 = zb.reshape(size, size)
    near = z2.copy()                                            # a point seen through a gap between nearer ones: out
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            near = np.maximum(near, np.roll(np.roll(z2, dy, 0), dx, 1))
    out = buf.reshape(size, size).copy()
    out[(near - z2) > 0.06] = -1
    return out

def id_png(ids):
    k = (ids + 1).astype(np.int64)
    a = np.stack([k & 255, (k >> 8) & 255, (k >> 16) & 255], axis=-1).astype(np.uint8)
    buf = io.BytesIO(); Image.fromarray(a).save(buf, "PNG")
    return buf.getvalue()

# ------------------------------------------------------------------ stand-ins for the services
MT.render = lambda *a, **k: [tmp / "cart.png"]
MT.angles_sheet = lambda g, w, dest, **k: None
MT.thumbnail = lambda *a, **k: None
MT.rig_cleanup = lambda jid: None
import reuse
reuse._as_upload = lambda src, name: "upload:" + name
S._llm_json = lambda system, content, *a, **k: {"front": "left"}
S._llm_ready = lambda: True
S._comfy_upload = lambda client, path, name, jid=None: name
kids = {}
S.capture_job = lambda tool, **kw: {"tool": tool, **kw}
def create_child(parent, spec):
    cid = f"c{len(kids)}_{parent}"; kids[cid] = spec
    store[cid] = {"id": cid, "status": "done", "files": {"glb": str(tmp / "whole.glb")}}
    return cid
S.create_child = create_child
S.run_child = lambda client, cid, label: {"id": cid, "files": {"glb": str(tmp / "whole.glb"), "png": str(tmp / "cart.png")}}
STATE = {"truth": None, "names": {}, "ids": []}

def fake_rig_run(client, jid, spec, src):
    if spec.get("kind") == "faceviews":
        root = tmp / "fv"; shutil.rmtree(root, ignore_errors=True); root.mkdir()
        zipfile.ZipFile(src).extractall(root)
        m = trimesh.load(str(root / "model.glb"), force="mesh", process=False)
        assert len(m.faces) == len(STATE["truth"]), "the face order is kept on the way to the pictures"
        STATE["ids"], local = [], {}
        for i, (az, el) in enumerate(spec["views"]):
            ids = id_map(m, az, el)
            STATE["ids"].append(ids)
            (root / f"id_{i}.png").write_bytes(id_png(ids))
            Image.new("RGB", ids.shape[::-1], (128, 128, 128)).save(root / f"view_{i}.png")
            local[f"id_{i}"], local[f"view_{i}"] = str(root / f"id_{i}.png"), str(root / f"view_{i}.png")
        return {"local": local}
    root = tmp / "rigwork" / "assembly"; shutil.rmtree(root.parent, ignore_errors=True); root.mkdir(parents=True)
    zipfile.ZipFile(src).extractall(root)
    store[jid]["_spec"] = json.loads((root / "assembly.json").read_text())
    out = tmp / "rigwork" / "out"; out.mkdir(parents=True, exist_ok=True)
    (out / "cart_assembly.glb").write_bytes((tmp / "whole.glb").read_bytes())
    return {"local": {"assembly_glb": str(out / "cart_assembly.glb")}, "files": {}}
MT.rig_run = fake_rig_run

SHOWN = {}
def fake_exec(client, jid, key, make):
    """WeVisOne-VL's stand-in: for each asked name, the mask of the true faces of the parts whose name it holds."""
    outs = {}
    for nid, nd in make().items():
        if nd["class_type"] != "WeVisOneDetect":
            continue
        want = np.zeros(len(STATE["truth"]), bool)
        for word, labels in STATE["names"].items():
            if word in nd["inputs"]["query"]:
                want |= np.isin(STATE["truth"], labels)
        imgs = []
        for i, ids in enumerate(STATE["ids"]):
            mask = (np.isin(ids, np.nonzero(want)[0]) & (ids >= 0)).astype(np.uint8) * 255
            fn = f"{key}_{nid}_{i}.png"
            buf = io.BytesIO(); Image.fromarray(mask).save(buf, "PNG"); SHOWN[fn] = buf.getvalue()
            imgs.append({"filename": fn, "subfolder": ""})
        outs[f"s{int(nid[1:]) - 20}"] = {"images": imgs}
    return {"outputs": outs}
S._comfy_exec = fake_exec
A._view = lambda client, name, sub="": SHOWN[name]

def p3sam(mesh, lab):
    """P3-SAM's answer: the model in its own frame (unit size, centred, axes swapped, one flipped) with its labels."""
    v = np.asarray(mesh.vertices, float)
    v = (v - (v.min(0) + v.max(0)) / 2) / np.ptp(v, axis=0).max()
    v = v[:, [2, 0, 1]] * np.array([1.0, -1.0, -1.0])            # a turn, not a mirror image
    return {"seg_mesh": trimesh.Trimesh(v, np.asarray(mesh.faces), process=False), "labels": lab, "parts": None}

def run(jid, mesh, truth, pl, seg=None, names=None, **params):
    """One create_3d_assembly run on the cart. -> (job, {part name: mesh as sent to the rig service})."""
    mesh.export(tmp / "whole.glb")
    STATE.update(truth=truth, names=names or {}, ids=[])
    mesh3d.nodes_ready = lambda classes, ttl=300: seg is not None
    A.segment = lambda client, j, glb, work, seed, xp, octree: seg
    A.can_name_parts = lambda: names is not None
    store[jid] = {"id": jid, "name": "cart", "library": "personal", "status": "queued", "tool": "create_3d_assembly",
                  "params": {"prompt": "a wooden cart", "inputs": {"image": str(tmp / "cart.png")},
                             "plan": json.loads(json.dumps(pl)), "category": "auto", "parts_engine": "auto",
                             "complete_parts": False, "max_build": 6, "formats": ["glb"], "seed": 5,
                             "joint_review": False, **params}}
    A.run_assembly(None, jid)
    j = store[jid]
    assert j["status"] == "done", j
    out = {}
    for sp in j["_spec"]["parts"]:
        out[sp["name"]] = trimesh.load(str(tmp / "rigwork" / "assembly" / sp["file"]), force="mesh", process=False)
    return j, out

def closed(m):
    w = trimesh.Trimesh(np.asarray(m.vertices), np.asarray(m.faces), process=False)
    w.merge_vertices(merge_tex=True, merge_norm=True)
    return bool(w.is_watertight)

def whole_part(m, i, tol=0.02):
    """The part is the true piece i, complete: its area and size, and closed (so no cut runs through it)."""
    t = PRIMS[i].copy().apply_transform(trimesh.transformations.rotation_matrix(math.radians(YAW), [0, 1, 0]))
    return abs(m.area - t.area) <= tol * t.area and closed(m) and np.allclose(m.extents, t.extents, rtol=0.03, atol=0.01)

YAW = 20.0

def made(j):
    return {pp["name"]: pp.get("made") or "" for pp in json.loads(Path(j["files"]["joints_json"]).read_text())["parts"]}

def said(j):
    return " | ".join(j.get("notes") or []) + " || " + str(j.get("warning") or "")

# ------------------------------------------------------------------ A3D-02: the match score
def cyl_box(i, grow):
    lo, hi = PRIMS[i].bounds
    c, half = (lo + hi) / 2, (hi - lo) / 2
    return c - half * grow, c + half * grow
wl, wh = PRIMS[1].bounds
check(A._match_score(wl, wh, *cyl_box(1, np.array([4.0, 1.2, 1.2]))) >= A.MATCH_MIN,
      "a wheel matches a box 4 times as thick and 1.2 times as round (0.42 before: the share of the box's volume)")
hl, hh = PRIMS[5].bounds
check(A._match_score(hl, hh, np.array([-0.15, hl[1], hl[2]]), np.array([0.15, hh[1], hh[2]])) >= A.MATCH_MIN,
      "a thin handle pole matches a box 0.3 wide (0.33 before)")
c = (wl + wh) / 2
hub = (c - np.array([T_W / 2, 0.09, 0.09]), c + np.array([T_W / 2, 0.09, 0.09]))
check(A._match_score(*hub, wl, wh) >= A.MATCH_MIN, "a wheel's hub matches the wheel's box (0.27 before)")
m0, truth0, cen0, nor0 = cart(0.0)
f = np.nonzero(truth0 == 1)[0]
cc = np.r_[cen0[f], [[-0.4, 0.7, -0.8]]]
ar = np.r_[m0.area_faces[f], [m0.area_faces[f].mean()]]
check(A._match_score(cc.min(0), cc.max(0), wl, wh) < A.MATCH_MIN <= A._match_score(*A._robust_box(cc, ar), wl, wh),
      "one stray face moves the box of all centres off the wheel, not the robust box")
disc = cen0[f][np.abs(nor0[f, 0]) > 0.9]
disc = disc[disc[:, 0] > c[0]]
check(A._inside_share(disc.min(0), disc.max(0), wl - 0.01, wh + 0.01) > 0.99,
      "a flat segment (a wheel's outer disc) lies inside the box that holds it (0 before: no volume)")
body_b, door_b = (np.array([-1.07, 0.1, -2.35]), np.array([1.07, 1.28, 2.35])), (np.array([0.11, 0.32, -0.47]),
                                                                              np.array([1.07, 0.96, 0.7]))
check(A._match_score(*body_b, *door_b) < A.MATCH_MIN, "the whole body still does not win a door")

# match_segments on the straight cart: over-segmented wheels come together, strays and crumbs do not disturb
surf0 = A.Surface(m0)
lab0 = p3sam_labels(truth0, cen0, nor0)
check(len(np.unique(lab0)) == 20, f"the stand-in P3-SAM finds 20 parts ({len(np.unique(lab0))})")
units0 = []
for L in np.unique(lab0):
    ps = surf0.pieces(lab0 == L)
    units0 += [p for p in ps if surf0.area[p].sum() >= A.SEG_KEEP * surf0.area[ps[0]].sum()]
pl0 = A.normalise_plan(plan())
boxes0 = {q["id"]: A._box_of(q["region"], m0.bounds[0], m0.bounds[1]) for q in pl0["parts"] if q["id"] != "body"}
got0, said0, strength0 = A.match_segments(units0, m0.triangles_center, surf0.area, boxes0, list(boxes0), surf0,
                                          A.MATCH_PAD_MIN * float(np.max(m0.extents)))
for i, qid in ((1, "wheel_fl"), (2, "wheel_fr"), (3, "wheel_rl"), (4, "wheel_rr"), (5, "handle")):
    fs = np.concatenate([units0[k] for k in got0[qid]]) if got0[qid] else np.zeros(0, int)
    hit = float(surf0.area[fs[truth0[fs] == i]].sum()) / float(surf0.area[truth0 == i].sum())
    wrong = float(surf0.area[fs[truth0[fs] != i]].sum()) / float(surf0.area[truth0 == i].sum())
    check(hit > 0.99 and wrong < 0.01, f"{qid}: its segments, all of them and no others ({hit:.2f}, {wrong:.2f})")
print(f"check_5630_3d (match score, A3D-02): {ok} checks passed")

# ------------------------------------------------------------------ A3D-01: the yaw
for yaw in (0.0, 10.0, 20.0, 35.0, -30.0):
    got = A.straighten_yaw(cart(yaw)[0])
    check(abs(got + yaw) < 1.0, f"a cart standing at {yaw} degrees is straightened by {-yaw} ({got})")
plane = trimesh.util.concatenate([trimesh.creation.box((0.5, 0.4, 4.0)), trimesh.creation.box((4.0, 0.1, 0.6))])
check(A.straighten_yaw(plane) == 0.0, "an aircraft (a diamond from above) is not turned by 45 degrees")
check(A.straighten_yaw(trimesh.creation.cylinder(1.0, 0.2, sections=64).apply_transform(
    trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))) == 0.0, "a round table top is left alone")
def table(yaw):
    t = trimesh.util.concatenate([trimesh.creation.box((1.0, 0.06, 1.0)).apply_translation((0, 0.7, 0))] + [
        trimesh.creation.box((0.08, 0.7, 0.08)).apply_translation((x, 0.35, z)) for x in (-0.44, 0.44) for z in (-0.44, 0.44)])
    return t.apply_transform(trimesh.transformations.rotation_matrix(math.radians(yaw), [0, 1, 0]))
got = A.straighten_yaw(table(20.0))
check(abs(got + 20.0) < 1.0, f"a square table at 20 degrees: its sides go onto the axes, not its diagonals ({got})")
check(A.straighten_yaw(table(0.0)) == 0.0, "...and a straight one is left alone")
print(f"check_5630_3d (yaw, A3D-01): {ok} checks passed")

# ------------------------------------------------------------------ the cart, P3-SAM route (A3D-01 + A3D-02)
mesh, truth, cen, nor = cart(YAW)
j1, p1 = run("s1", mesh, truth, plan(), seg=p3sam(mesh, p3sam_labels(truth, cen, nor)), reuse_instances=False)
m1 = made(j1)
for i in range(1, 6):
    check(m1.get(NAMES[i], "").startswith("segmented"), f"{NAMES[i]} comes from P3-SAM's segments ({m1})")
    check(whole_part(p1[NAMES[i]], i), f"{NAMES[i]} is separate and complete: area {p1[NAMES[i]].area:.3f} against "
                                       f"{PRIMS[i].area:.3f}, closed {closed(p1[NAMES[i]])}")
check(abs(p1["Body"].area - PRIMS[0].area) < 0.02 * PRIMS[0].area, "the body is the rest, nothing of the wheels in it")
check("straightened" in said(j1) and "cut out by a straight box" not in said(j1), f"the yaw is said ({said(j1)[:300]})")
check("matched no planned part for sure" in said(j1) and "stayed with Body" in said(j1),
      "the segments that matched nothing are not dropped in silence: the notes say where they went")
# delivered as the model stood: the wheels where the yawed model has them, their axle the cart's own left-right
ctr = lambda mm: (mm.bounds[0] + mm.bounds[1]) / 2
d_true = ctr(mesh.submesh([np.nonzero(truth == 1)[0]], append=True)) - ctr(mesh.submesh([np.nonzero(truth == 4)[0]],
                                                                                 append=True))
d_got = ctr(p1["Wheel_FL"]) - ctr(p1["Wheel_RR"])
check(np.allclose(d_true, d_got, atol=0.03), f"the assembly stands as the model stood ({d_true.round(2)} {d_got.round(2)})")
spin = next(t for mo in j1["_spec"]["motions"] for t in mo["tracks"] if t["part"] == "Wheel_FL")
q = np.array(spin["rotation"][1][1][:3]); q /= np.linalg.norm(q)
axle = np.array([math.cos(math.radians(YAW)), 0.0, -math.sin(math.radians(YAW))])
check(abs(q @ axle) > 0.999, f"the wheel turns about the cart's own axle, not the world's X ({q.round(3)})")
piv = np.array(next(sp for sp in j1["_spec"]["parts"] if sp["name"] == "Wheel_FL")["pivot"])
check(np.allclose(piv, ctr(p1["Wheel_FL"]), atol=0.01), "the wheel's pivot is its hub")
print(f"check_5630_3d (cart, P3-SAM route): {ok} checks passed")

# ------------------------------------------------------------------ A3D-04: an unfound part's box
# perfect scores for the four wheels, a handle its name does not find, whose box crosses the front of the cart
plw = A.normalise_plan(plan(cross_handle=True))
bx = {q["id"]: A._box_of(q["region"], m0.bounds[0], m0.bounds[1]) for q in plw["parts"] if q["id"] != "body"}
wheels = ["wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr"]
sc = {w: np.where(truth0 == i + 1, 1.0, 0.0) for i, w in enumerate(wheels)}
sc["handle"] = np.zeros(len(truth0))
got = A.claim_faces(sc, {"the wheel": wheels, "the handle": ["handle"]}, m0.triangles_center, bx, surf0, None,
                    set(wheels))
for i, w in enumerate(wheels):
    share = len(got.get(w, [])) / float((truth0 == i + 1).sum())
    check(share > 0.999, f"{w} keeps every face when the unfound handle's box crosses it ({share:.3f}; 0.91 before)")
got = A.claim_faces(sc, {"the wheel": wheels, "the handle": ["handle"]}, m0.triangles_center, bx, surf0)
check(all(len(got[w]) == (truth0 == i + 1).sum() for i, w in enumerate(wheels)),
      "...and without the list of turning parts too: the wheels hold little of what lies in the handle's box")
cen_h = np.array([[0.5, 1.0, 1.5]] * 40 + [[0.9, 1.0, 1.9]] * 30)        # a hood whose mask covered the headlight
bx_h = {"hood": (np.array([0.0, 0.8, 1.0]), np.array([1.0, 1.2, 2.0])),
        "hl": (np.array([0.8, 0.9, 1.8]), np.array([1.0, 1.1, 2.0]))}
got = A.claim_faces({"the hood": np.ones(70), "the headlight": np.zeros(70)},
                    {"the hood": ["hood"], "the headlight": ["hl"]}, cen_h, bx_h)
check(len(got.get("hood", [])) == 40, "the case the rule was written for still works: the hood leaves the headlight's box")
print(f"check_5630_3d (carve, A3D-04): {ok} checks passed")

# ------------------------------------------------------------------ the cart, found by name (A3D-03, A3D-04)
# no segmentation: the wheels and the handle are found by name on views from above; their far sides are in no view
j2, p2 = run("s2", mesh, truth, plan(), seg=None, names={"wheel": [1, 2, 3, 4], "handle": [5]},
             reuse_instances=False)
m2 = made(j2)
for i in range(1, 6):
    check(m2.get(NAMES[i], "").startswith("found by name"), f"{NAMES[i]} is found by name ({m2})")
for i in range(1, 5):
    check(whole_part(p2[NAMES[i]], i), f"{NAMES[i]} found by name is whole, its hidden side too: area "
                                       f"{p2[NAMES[i]].area:.3f} against {PRIMS[i].area:.3f} (78 % of its faces before)")
    check("grown over" in m2[NAMES[i]], f"...and the job says how ({m2[NAMES[i]]})")
check("open shell" not in said(j2), f"no wheel is called an open shell ({j2.get('warning')})")
check("found by name on pictures only" in said(j2) and "not installed" not in str(j2.get("warning") or ""),
      "the weaker way is said in plain words")
check(not any(n.endswith("Backing") and n.startswith("Wheel") for n in m2), "no still panel behind a turning wheel")

# a wheel left an open shell is warned about (the completion switched off)
_cn = A.complete_named
A.complete_named = lambda found, *a, **k: (found, {})
j2b, p2b = run("s2b", mesh, truth, plan(), seg=None, names={"wheel": [1, 2, 3, 4], "handle": [5]},
               reuse_instances=False)
A.complete_named = _cn
check(p2b["Wheel_FL"].area < 0.9 * PRIMS[1].area and "open shell" in str(j2b.get("warning") or "")
      and "Wheel_FL" in str(j2b.get("warning")), f"a wheel that is a partial shell is warned about ({j2b.get('warning')})")

# P3-SAM ran, but the front wheels' boxes sit 0.45 m off (no segment matches them); the handle's box is misplaced
# across the front wheels, so no segment matches it, and its name is not found
j3, p3 = run("s3", mesh, truth, plan(front_off=0.45, cross_handle=True),
             seg=p3sam(mesh, p3sam_labels(truth, cen, nor, handle_apart=False)), names={"wheel": [1, 2, 3, 4]},
             reuse_instances=False)
m3 = made(j3)
check(m3["Wheel_RL"].startswith("segmented") and m3["Wheel_RR"].startswith("segmented"), f"rear wheels: P3-SAM ({m3})")
for i in (1, 2):
    check(m3[NAMES[i]].startswith("found by name") and "P3-SAM segment" in m3[NAMES[i]],
          f"{NAMES[i]}: found by name and made whole from P3-SAM's segments ({m3[NAMES[i]]})")
for i in range(1, 5):
    check(whole_part(p3[NAMES[i]], i), f"{NAMES[i]} is whole though the unfound handle's box crosses the front wheels: "
                                       f"area {p3[NAMES[i]].area:.3f} against {PRIMS[i].area:.3f}")
w3 = str(j3.get("warning") or "")
check(m3.get("Handle") == "cut out by its box" and "cut out by a straight box" in w3 and "Handle" in w3,
      f"the handle's box cut is a warning that says why ({w3})")
check("their names were not found" in w3 or "no P3-SAM segment matched" in w3, "...with the reason")
hb = p3["Handle"].copy().apply_transform(trimesh.transformations.rotation_matrix(math.radians(-YAW), [0, 1, 0]))
check(float(np.abs(hb.vertices[:, 0]).max()) < 0.51, "the handle's box cut takes the body in its box, nothing of the "
                                                      f"wheels beside it ({np.abs(hb.vertices[:, 0]).max():.3f})")
# the same, and the name finder finds nothing: the front wheels' weak matches by place are used, and warned about
j3b, p3b = run("s3b", mesh, truth, plan(front_off=0.45, cross_handle=True),
               seg=p3sam(mesh, p3sam_labels(truth, cen, nor, handle_apart=False)), names={}, reuse_instances=False)
m3b, w3b = made(j3b), str(j3b.get("warning") or "")
check(all("matched by its place only" in m3b[NAMES[i]] and whole_part(p3b[NAMES[i]], i) for i in (1, 2))
      and "weak match" in w3b and "Wheel_FL" in w3b, f"a match by place only is used when the name is not found, and "
                                                      f"warned about ({m3b}; {w3b[:200]})")
print(f"check_5630_3d (cart, found by name): {ok} checks passed")

# ------------------------------------------------------------------ A3D-09 max_build=0, A3D-06 the root
engine = {"id": "load", "name": "Load", "parent": "body", "source": "build", "look": "a crate",
          "region": {"left_right": [0.3, 0.7], "bottom_top": [0.6, 0.9], "back_front": [0.3, 0.6]}, "joint": {"type": "fixed"}}
kids.clear()
j4, p4 = run("s4", mesh, truth, plan(extra=[engine]), seg=p3sam(mesh, p3sam_labels(truth, cen, nor)), max_build=0)
check(not any(k["tool"] in ("generate_3d_model", "edit_image") and "load" in str(k.get("name")) for k in kids.values())
      and "Load" not in p4, f"max_build=0 builds no hidden part (six before) ({[k.get('name') for k in kids.values()]})")
check("max_build limit (0)" in str(j4.get("warning")), "...and says so")
m4 = made(j4)
check(sum(1 for i in range(1, 5) if m4[NAMES[i]].startswith("a copy of")) == 3
      and all(whole_part(p4[NAMES[i]], i) for i in range(1, 5)),
      f"with the best wheel copied to the others (the default), each copy is whole and where its wheel was ({m4})")
check(all(np.allclose(ctr(p4[NAMES[i]]), ctr(p1[NAMES[i]]), atol=0.01) for i in range(1, 5)), "...on the same hubs")

def xpart_all():
    """X-Part's closed parts when every one of them matches a planned part: nothing is left for the root."""
    ps = [p.copy() for p in PRIMS[1:]]
    for g in ps:
        g.apply_transform(trimesh.transformations.rotation_matrix(math.radians(YAW), [0, 1, 0]))
    allv = np.concatenate([g.vertices for g in ps] + [mesh.vertices])
    lo_, hi_ = allv.min(0), allv.max(0)
    for g in ps:
        g.vertices = (g.vertices - (lo_ + hi_) / 2) / (hi_ - lo_).max() * 2
    box = trimesh.creation.box(bounds=[(mesh.bounds[0] - (lo_ + hi_) / 2) / (hi_ - lo_).max() * 2,
                                       (mesh.bounds[1] - (lo_ + hi_) / 2) / (hi_ - lo_).max() * 2])
    return ps, box
xs, frame = xpart_all()
# (the parts alone do not span the model's box, so the stand-in for the line-up maps X-Part's frame back exactly)
_al = A._align_to_source
def align_exact(v, src, samples=4000, info=None):
    lo_, hi_ = frame.bounds
    s_lo, s_hi = src.min(0), src.max(0)
    return (np.asarray(v) - lo_) * ((s_hi - s_lo) / (hi_ - lo_)) + s_lo
A._align_to_source = align_exact
mesh.export(tmp / "whole.glb")
j5, p5 = run("s5", mesh, truth, plan(), seg={"seg_mesh": None, "labels": None, "parts": xs}, complete_parts=True)
A._align_to_source = _al
n_whole = len(mesh.faces)
check(all(len(g.faces) < 0.6 * n_whole for g in p5.values()) and "Body" not in p5,
      f"with every X-Part part matched the root is not a copy of the whole model ({ {k: len(v.faces) for k, v in p5.items()} })")
check("has no mesh of its own" in str(j5.get("warning")), "...and the job says the root was left out")
check(all(sp["parent"] is None for sp in j5["_spec"]["parts"]), "its parts stand on their own")
# A3D-13: the front is asked once per whole model; a reuse_from run keeps the answer
asked = []
def llm(system, content, *a, **k):
    asked.append(1)
    return {"front": "right" if len(asked) == 1 else "left"}
S._llm_json = llm
pv = plan()
pv["category"] = "vehicle"
straight, truth_s, cen_s, nor_s = cart(0.0)
j6, p6 = run("v1", straight, truth_s, pv, seg=p3sam(straight, p3sam_labels(truth_s, cen_s, nor_s)))
check(len(asked) == 1 and store["v1"]["prod"].get("front_flip") is True and "turned round" in said(j6),
      f"the front check's answer is kept with the job ({store['v1'].get('prod')})")
j7, p7 = run("v2", straight, truth_s, pv, seg=p3sam(straight, p3sam_labels(truth_s, cen_s, nor_s)), reuse_from="v1")
check(len(asked) == 1 and "turned round" in said(j7), f"a reuse_from run does not ask again and turns the model the "
                                                      f"same way (asked {len(asked)} times)")
check(np.allclose(ctr(p6["Wheel_FL"]), ctr(p7["Wheel_FL"]), atol=1e-6), "...so its parts are where they were")
S._llm_json = lambda system, content, *a, **k: {"front": "left"}
print(f"check_5630_3d (max_build, root, front): {ok} checks passed")

# ------------------------------------------------------------------ A3D-05: colours without rtree
src_lock = (Path(__file__).parent.parent / "build" / "requirements.lock").read_text()
check("\nrtree==" in src_lock, "the image installs rtree")
tex = trimesh.creation.box((2.0, 2.0, 2.0))
tex = tex.subdivide().subdivide().subdivide()
img = Image.new("RGB", (64, 64))
img.putdata([(255, 0, 0) if x < 32 else (0, 0, 255) for y in range(64) for x in range(64)])
uv = np.c_[(tex.vertices[:, 0] + 1) / 2 * 0.98 + 0.01, (tex.vertices[:, 1] + 1) / 2 * 0.98 + 0.01]   # red left, blue right
tex.visual = trimesh.visual.TextureVisuals(uv=uv, material=trimesh.visual.material.PBRMaterial(baseColorTexture=img))
part = trimesh.creation.icosphere(subdivisions=2, radius=0.9)
blocked = {k: sys.modules.get(k) for k in ("rtree", "rtree.index")}
sys.modules["rtree"] = None                                  # as in the image before 5.63.0: import rtree fails
sys.modules["rtree.index"] = None
try:
    for cache in ("triangles_tree",):
        tex._cache.cache.pop(cache, None)
    how_c = A._vertex_colours_from(part, tex)
finally:
    for k, v in blocked.items():
        if v is None:
            sys.modules.pop(k, None)
        else:
            sys.modules[k] = v
check(how_c == "nearest" and part.visual.kind == "vertex", f"without rtree the colours still come over ({how_c})")
vc = np.asarray(part.visual.vertex_colors)[:, :3].astype(int)
left, right = part.vertices[:, 0] < -0.3, part.vertices[:, 0] > 0.3
check(vc[left][:, 0].mean() > 200 and vc[right][:, 2].mean() > 200 and vc[left][:, 2].mean() < 50,
      f"...the right ones: red on the left, blue on the right ({vc[left].mean(0).round()}, {vc[right].mean(0).round()})")
asrc = (Path(__file__).parent.parent / "build" / "assembly3d.py").read_text()
check('if "nearest" in coloured:' in asrc and "if None in coloured:" in asrc, "the job notes the fallback, warns on no colour")
print(f"check_5630_3d (colours, A3D-05): {ok} checks passed")

# ------------------------------------------------------------------ A3D-08: a box cut is welded
def n_pieces(m):
    return len(np.bincount(trimesh.graph.connected_component_labels(m.face_adjacency, node_count=len(m.faces))))
sp = trimesh.creation.icosphere(subdivisions=5)
sp.visual = trimesh.visual.TextureVisuals(uv=np.c_[sp.vertices[:, 0] / 2 + 0.5, sp.vertices[:, 1] / 2 + 0.5],
                                          material=trimesh.visual.material.PBRMaterial(baseColorTexture=img))
ins, rest = A._box_split(sp, (np.array([0.2, 0.2, 0.2]), np.array([2.0, 2.0, 2.0])), sp)
check(n_pieces(ins) == 1 and n_pieces(rest) == 1, f"a box cut gives two joined pieces ({n_pieces(ins)}, {n_pieces(rest)}; "
                                                  "hundreds of loose ones before)")
check(abs(ins.area + rest.area - sp.area) < 1e-6 and ins.visual.kind == "texture" and rest.visual.kind == "texture",
      "...nothing lost, the texture kept")
check(len(rest.faces) < len(sp.faces) * 1.05, "only the faces at the box are cut")

# ------------------------------------------------------------------ A3D-10: a mirrored frame is said
srcv = trimesh.util.concatenate([trimesh.creation.box((2.0, 1.3, 4.6)).subdivide().subdivide(),
                                 trimesh.creation.box((0.6, 0.4, 0.8)).apply_translation((0.8, 0.85, 1.6)).subdivide()]).vertices
info = {}
back = A._align_to_source(srcv[:, [2, 0, 1]] * 0.3, srcv, info=info)
check(np.abs(back - srcv).max() < 1e-6 and info["mirrored"] is False, "a turned frame lines up and is not called mirrored")
back = A._align_to_source(srcv[:, [2, 0, 1]] * np.array([0.3, -0.3, 0.3]), srcv, info=info)
check(np.abs(back - srcv).max() < 1e-6 and info["mirrored"] is True, "a mirrored frame lines up and is called mirrored")
sym = trimesh.creation.box((2.0, 1.0, 4.0)).subdivide().subdivide().vertices
A._align_to_source(sym * 0.5, sym, info=info)
check(info["mirrored"] is False, "on a symmetric model a turn wins over the mirror image that ties with it")

# ------------------------------------------------------------------ A3D-07 / A3D-11: copies and pivots of cut wheels
full = PRIMS[1].copy()
torn = trimesh.intersections.slice_mesh_plane(PRIMS[3].copy(), [0, 0, 1.0], [0, 0, PRIMS[3].bounds[0][2] + 0.12])
c_fit, r_fit, ax_fit = A._wheel_fit(torn)
c_true = (PRIMS[3].bounds[0] + PRIMS[3].bounds[1]) / 2
check(ax_fit == 0 and abs(r_fit - R_W) < 0.01 and np.allclose(c_fit, c_true, atol=0.01),
      f"a wheel cut short: the circle through its rim gives its hub ({c_fit.round(3)} r {r_fit:.3f}), not its box's centre "
      f"({((torn.bounds[0] + torn.bounds[1]) / 2).round(3)})")
blade = trimesh.creation.box((0.05, 0.1, 1.2))
check(np.allclose(A._wheel_fit(blade)[0], [0, 0, 0], atol=1e-6), "a two-blade propeller keeps its box's centre")
plr = A.normalise_plan(plan())
qs = [q for q in plr["parts"] if q["id"] in ("wheel_fl", "wheel_rl")]
ms = {"wheel_fl": full, "wheel_rl": torn.copy()}
bxs = {q["id"]: A._box_of(q["region"], OBJ[0], OBJ[1]) for q in qs}
done = A.reuse_instances(qs, ms, bxs, "body", {})
check(done == [("wheel_rl", "wheel_fl")], f"the whole wheel is copied to the torn one ({done})")
e = ms["wheel_rl"].extents
check(abs(e[1] - e[2]) < 1e-6 and abs(e[1] - 2 * R_W) < 0.01 and np.allclose(ctr(ms["wheel_rl"]), c_true, atol=0.01),
      f"the copy stays round, full size and on the hub ({e.round(3)}, {ctr(ms['wheel_rl']).round(3)}; oval and "
      "off-centre before)")
# 5.63.1: a copy is not hung on a cut that is no wheel (live: a piece of something else in a wrong place's box)
junk = trimesh.creation.box((0.05, 0.03, 0.04)).apply_translation(np.asarray(c_true) + np.array([0.0, 0.3, 0.5]))
for bad, why in ((junk, "a small piece of something else"),
                 (full.copy().apply_translation((0, 0.6 * R_W, 0)), "a wheel-sized cut at another height")):
    ms = {"wheel_fl": full.copy(), "wheel_rl": bad.copy()}
    before = {k: m.vertices.copy() for k, m in ms.items()}
    odd = []
    done = A.reuse_instances(qs, ms, bxs, "body", {}, odd)
    check(done == [] and len(odd) == 1 and all(np.array_equal(ms[k].vertices, before[k]) for k in ms),
          f"no copy is put on {why}, and the part is named ({odd})")
# 5.63.2: with the whole model given, a torn wheel at a real wheel's place gets the copy (live: two torn rear wheels
# were refused it for their odd circles), and a piece in mid-air still does not
model = trimesh.util.concatenate([full.copy(), PRIMS[3].copy()])
badly = trimesh.intersections.slice_mesh_plane(PRIMS[3].copy(), [0, 1.0, 0.3], PRIMS[3].centroid + np.array([0, 0.25 * R_W, 0]))
ms = {"wheel_fl": full.copy(), "wheel_rl": badly.copy()}
odd = []
done = A.reuse_instances(qs, ms, bxs, "body", {}, odd, model)
e = ms["wheel_rl"].extents
check(done == [("wheel_rl", "wheel_fl")] and odd == [] and abs(e[1] - 2 * R_W) < 0.06 and abs(e[1] - e[2]) < 1e-6
      and np.allclose(ctr(ms["wheel_rl"])[1:], c_true[1:], atol=0.05),
      f"a badly torn wheel where the model has a wheel gets the whole copy ({done}, {e.round(3)}, {ctr(ms['wheel_rl']).round(3)})")
ms = {"wheel_fl": full.copy(), "wheel_rl": junk.copy()}
odd = []
done = A.reuse_instances(qs, ms, bxs, "body", {}, odd, model)
check(done == [] and len(odd) == 1, f"a piece where the model has no wheel gets no copy ({done}, {odd})")
print(f"check_5630_3d (cuts, copies): {ok} checks passed")

# ------------------------------------------------------------------ TEX-01: loose pieces leave the file
ball = trimesh.creation.icosphere(subdivisions=3)
chunk = trimesh.creation.icosphere(subdivisions=1, radius=0.03).apply_translation((1.4, 0, 0))
both = trimesh.util.concatenate([ball, chunk])
both.visual = trimesh.visual.TextureVisuals(uv=np.c_[both.vertices[:, 0] % 1, both.vertices[:, 1] % 1],
                                            material=trimesh.visual.material.PBRMaterial(baseColorTexture=img))
both.export(tmp / "loose.glb")
check(TP.drop_loose_pieces(tmp / "loose.glb") == 1, "the stray chunk is removed")
g, _b = TP._read_glb(tmp / "loose.glb")
pacc = g["accessors"][g["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
check(pacc["count"] == len(ball.vertices) and max(pacc["max"]) <= 1.0 + 1e-6,
      f"its vertices and the accessor's bounds went with it ({pacc['count']} vertices, max {pacc['max']})")
back = trimesh.load(str(tmp / "loose.glb"), force="mesh", process=False)
check(back.bounds[1][0] <= 1.0 + 1e-6 and len(back.faces) == len(ball.faces) and back.visual.kind == "texture"
      and len(back.visual.uv) == len(back.vertices), f"the file's bounds are the model's ({back.bounds[1].round(3)})")
check(np.abs(np.asarray(back.vertices)[np.asarray(back.faces)] - ball.vertices[ball.faces]).max() < 1e-6,
      "the triangles are the same triangles")
check(mesh3d._flatness(tmp / "loose.glb") > 0.9 if hasattr(mesh3d, "_flatness") else True, "the flat-model check reads a ball")

# ------------------------------------------------------------------ a one-skin cart (as the 3D models come out)
# The wheels and the handle fused into the body in one closed skin (marching cubes over the union), so a wheel is
# joined to the body by faces no view shows. Needs scikit-image; skipped without it.
try:
    from skimage import measure
except ImportError:
    measure = None

def sd_box(q, c, h):
    d = np.abs(q - c) - h
    return np.linalg.norm(np.maximum(d, 0), axis=-1) + np.minimum(d.max(-1), 0)

def sd_wheel(q, c):
    d = np.stack([np.linalg.norm(q[..., 1:] - c[1:], axis=-1) - R_W, np.abs(q[..., 0] - c[0]) - T_W / 2], -1)
    return np.minimum(d.max(-1), 0) + np.linalg.norm(np.maximum(d, 0), axis=-1)

def sd_pole(q, a, b, r):
    qa, ba = q - a, b - a
    return np.linalg.norm(qa - np.clip((qa @ ba) / (ba @ ba), 0, 1)[..., None] * ba, axis=-1) - r

def fields(q):
    out = [sd_box(q, np.array([0, 0.55, 0]), np.array([0.5, 0.2, 0.8]))]
    out += [sd_wheel(q, np.array([x * 0.55, R_W, z])) for z, x in ((0.5, 1), (0.5, -1), (-0.5, 1), (-0.5, -1))]
    return out + [sd_pole(q, np.array([0, 0.74, 0.78]), np.array([0, 1.19, 1.56]), 0.03)]

def one_skin(yaw, vox=0.02):
    lo = np.array([-0.753, -0.107, -0.951])     # (off the pieces' flat sides, or the surface gets doubled vertices there)
    grid = np.stack(np.meshgrid(*[np.arange(lo[k], (0.75, 1.35, 1.75)[k], vox) for k in range(3)], indexing="ij"), -1)
    v, f, _, _ = measure.marching_cubes(np.min(fields(grid), axis=0), 0.0, spacing=(vox,) * 3)
    m = trimesh.Trimesh(v + lo, f, process=False)
    if m.volume < 0:
        m.invert()
    c, n = m.triangles_center.copy(), m.face_normals.copy()
    true = np.argmin(np.abs(np.array(fields(c))), axis=0)
    m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=np.tile([150, 110, 60, 255], (len(m.vertices), 1)))
    return m.apply_transform(trimesh.transformations.rotation_matrix(math.radians(yaw), [0, 1, 0])), true, c, n

if measure is not None:
    skin, t_s, c_s, n_s = one_skin(YAW)
    check(skin.is_watertight and len(trimesh.graph.connected_components(skin.face_adjacency)) == 1, "one closed skin")
    area_s = skin.area_faces
    for jid, seg_s, names_s, way in (("k1", None, {"wheel": [1, 2, 3, 4], "handle": [5]}, "found by name"),
                                     ("k2", p3sam(skin, p3sam_labels(t_s, c_s, n_s)), None, "segmented")):
        jk, _pk = run(jid, skin, t_s, plan(), seg=seg_s, names=names_s, reuse_instances=False)
        pf = np.load(tmp / "assembly" / jid / "debug" / "part_faces.npz")
        mk = made(jk)
        for i in range(1, 6):
            fs = pf[NAMES[i].lower()]
            hit = float(area_s[fs[t_s[fs] == i]].sum()) / float(area_s[t_s == i].sum())
            wrong = float(area_s[fs[t_s[fs] != i]].sum()) / float(area_s[t_s == i].sum())
            check(mk[NAMES[i]].startswith(way) and hit > 0.97 and wrong < 0.04,
                  f"one skin, {way}: {NAMES[i]} comes off whole, with its hidden side and little of the body "
                  f"({mk[NAMES[i]]}: {hit:.3f} of it, {wrong:.3f} beside it)")
        check("cut out by a straight box" not in said(jk), "...and nothing falls back to a box cut")
    print(f"check_5630_3d (one skin): {ok} checks passed")
else:
    print("check_5630_3d (one skin): skipped, scikit-image is not installed")

# ------------------------------------------------------------------ the smaller findings
notes_ = []
mesh3d._skipped(notes_, "the leg and surface checks")
mesh3d._skipped(notes_, "the leg and surface checks")
check(len(notes_) == 1 and "did not run" in notes_[0], f"MESH-01: a check step that threw is named in the notes, once ({notes_})")
msrc = (Path(__file__).parent.parent / "build" / "mesh3d.py").read_text()
check(msrc.count("_skipped(") >= 10 and "notes.extend(skipped)" in msrc, "...by every check and fix step that can throw")
tsrc = (Path(__file__).parent.parent / "build" / "mesh_tools.py").read_text()
check("the STL is not a closed surface" in tsrc and "mesh.is_watertight" in tsrc, "CONV-01: the STL export says whether it prints")
check("finally:\n        MT.rig_cleanup(jid)" in asrc, "A3D-14: the rig job's files go when the assembly step fails too")
check("rebuilt closed by X-Part; without them" not in asrc, "A3D-15: the tool text no longer says X-Part is the default")
rig = Path(__file__).parent.parent.parent / "rig"
check("dest.is_relative_to(root.resolve())" in (rig / "rig_job.py").read_text(), "RIG-04: a real path test for the archive")
vsrc = (rig / "rig_vehicle.py").read_text()
check("n1 == n0" in vsrc and "body.data = keep" in vsrc and "wall or end" in vsrc,
      "VEH-01: an arch cut that changed nothing is a failure; the cut's end faces are painted too (not run: no Blender)")
rsrc = (rig / "rig_assembly.py").read_text()
check("img.user_remap(first[key])" in rsrc and "shared = _share_images()" in rsrc,
      "RIG-01: the parts' identical textures are merged after the import (not run: no Blender)")
print(f"check_5630_3d: {ok} checks passed")
