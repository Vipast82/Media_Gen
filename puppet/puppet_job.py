"""One puppet-service job, run as its own process by puppet_api.py:  python puppet_job.py /puppet/work/<id>

Puppeteer (Seed3D/Puppeteer, Apache-2.0; NeurIPS 2025): auto-rigging and video-guided animation of 3D models.

spec.json kinds:
  rig      {"input": "model.glb", "size": 512}
           The GLB becomes a textured OBJ (Y-up, the glTF front facing +Z). Puppeteer predicts a skeleton and skin
           weights on a copy merged by position (so UV seams don't split the surface), and the weights are mapped
           back onto the textured vertices. Then the rigged model is rendered from 8 fixed cameras: one of those
           pictures is the first frame of the guide video. Writes seq/objs/{mesh.obj, material.mtl, texture,
           rig.txt} and first_frames/render_<view>.png.
  animate  {"rig_job": "<id of the rig job>", "video": "guide.mp4", "view": "front", "iters": 200, "size": 512,
            "smooth": true, "seconds": 5 (only the first N seconds of the video are used)}
           Copies the rigged sequence, cuts the guide video (made from render_<view>.png) into frames at 10 fps,
           estimates optical flow, then fits the joint rotations and root motion to the video (Puppeteer's
           optimisation, which also runs depth and point tracking). Writes motion.npz: per frame and joint the 4x4
           skinning matrix in the OBJ's own coordinates (v' = sum_j w_j D_j v), plus the joint names, so Blender can
           key an armature with exactly that motion; and the preview videos.
status.json: {"state": queued|running|done|failed|cancelled, "progress", "error", "result": {"files": {...}, ...}}"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

WORK = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
ROOT = Path(os.environ.get("PUPPET_DIR", "/puppet"))
PUP = Path(os.environ.get("PUPPETEER_DIR", "/opt/puppeteer"))
CKPT = ROOT / "ckpt"
VIEWS = ("front", "back", "left", "right", "front_left", "front_right", "back_left", "back_right")
OPPOSITE = {"front": "back", "back": "front", "left": "right", "right": "left", "front_left": "back_right",
            "back_right": "front_left", "front_right": "back_left", "back_left": "front_right"}
SIDES = {"front": ("left", "right"), "back": ("left", "right"), "left": ("front", "back"), "right": ("front", "back"),
         "front_left": ("front_right", "back_left"), "front_right": ("front_left", "back_right"),
         "back_left": ("front_left", "back_right"), "back_right": ("front_right", "back_left")}
# (Hugging Face repo, file, where Puppeteer's code reads it, size in GB)
CHECKPOINTS = [
    ("Maikou/Michelangelo", "checkpoints/aligned_shape_latents/shapevae-256.ckpt",
     "skeleton/third_partys/Michelangelo/checkpoints/aligned_shape_latents/shapevae-256.ckpt", 0.4),
    ("Seed3D/Puppeteer", "skeleton_ckpts/puppeteer_skeleton_w_diverse_pose.pth",
     "skeleton/skeleton_ckpts/puppeteer_skeleton_w_diverse_pose.pth", 4.4),
    ("Seed3D/Puppeteer", "skinning_ckpts/puppeteer_skin_w_diverse_pose_depth1.pth",
     "skinning/skinning_ckpts/puppeteer_skin_w_diverse_pose_depth1.pth", 1.7),
    ("mikaelaangel/partfield-ckpt", "model_objaverse.ckpt", "skinning/third_partys/PartField/ckpt/model_objaverse.ckpt", 1.4),
    ("facebook/cotracker3", "scaled_offline.pth", "animation/third_partys/co_tracker/ckpt/scaled_offline.pth", 0.1),
    ("depth-anything/Video-Depth-Anything-Large", "video_depth_anything_vitl.pth",
     "animation/third_partys/Video_Depth_Anything/ckpt/video_depth_anything_vitl.pth", 1.5),
]
RIG_PARTS = {"rig": CHECKPOINTS[:4], "animate": CHECKPOINTS[4:]}
# bumped when the image's Puppeteer patches change the fitting speed; media-gen only learns timings from this level
SPEED_PATCH = 2
_child: dict = {"p": None}


def status(**kw) -> None:
    p = WORK / "status.json"
    try:
        st = json.loads(p.read_text()) if p.is_file() else {}
    except json.JSONDecodeError:
        st = {}
    st.update(kw, updated=time.time())
    tmp = p.with_name("status.job.tmp")
    tmp.write_text(json.dumps(st))
    tmp.replace(p)


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def on_term(signum, frame):  # noqa: ARG001
    p = _child.get("p")
    if p and p.poll() is None:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except OSError:
            pass
        # wait until the step's processes are really gone (and have let go of the GPU) before saying cancelled:
        # the next job on the card starts as soon as this one reports stopped
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except OSError:
                pass
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                pass
        for _ in range(30):                     # anything else left in its process group
            try:
                os.killpg(p.pid, 0)
            except OSError:
                break
            time.sleep(0.5)
    status(state="cancelled", progress="cancelled")
    os._exit(1)


def step(label: str, args: list[str], cwd: Path, timeout: int = 3600, env_extra: dict | None = None,
         on_line=None) -> None:
    """Run one command in its own process group (a cancel stops everything it started). With on_line, every line
    the command prints is passed through to the log and handed to on_line(line)."""
    status(state="running", progress=label)
    log("step:", label, "|", " ".join(args))
    # Puppeteer runs its utils/ scripts from the stage folder and imports from there (third_partys, renderer)
    env = dict(os.environ, PYTHONPATH=str(cwd) + os.pathsep + os.environ.get("PYTHONPATH", ""), **(env_extra or {}))
    p = subprocess.Popen(args, cwd=str(cwd), start_new_session=True, env=env,
                         stdout=subprocess.PIPE if on_line else None, stderr=subprocess.STDOUT if on_line else None,
                         text=True if on_line else None, bufsize=1 if on_line else -1)
    _child["p"] = p
    reader = None
    if on_line:
        import threading

        def pump():
            for ln in p.stdout:
                sys.stdout.write(ln)
                try:
                    on_line(ln.rstrip("\n"))
                except Exception:  # noqa: BLE001
                    pass
            sys.stdout.flush()
        reader = threading.Thread(target=pump, daemon=True)
        reader.start()
    try:
        rc = p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        raise RuntimeError(f"{label}: took longer than {timeout // 60} minutes")
    finally:
        _child["p"] = None
    if reader is not None:
        reader.join(timeout=10)
    if rc != 0:
        raise RuntimeError(f"{label} failed (exit {rc}); see the puppet service log for details")


LABELS = ["shape encoder", "skeleton", "skin weights", "PartField", "CoTracker3", "video depth"]


def checkpoints_present() -> dict:
    return {f"{lab} ({gb} GB)": (CKPT / repo / f).is_file() for lab, (repo, f, _, gb) in zip(LABELS, CHECKPOINTS)}


def ensure_checkpoints(kind: str) -> None:
    """Download this kind's checkpoints into /puppet/ckpt once and link them where Puppeteer's code reads them."""
    need = [c for c in RIG_PARTS[kind] if not (CKPT / c[0] / c[1]).is_file()]
    if need:
        from huggingface_hub import hf_hub_download
        gb = sum(c[3] for c in need)
        status(state="running", progress=f"downloading Puppeteer's {kind} models ({gb:.1f} GB, first run only)")
        for repo, f, _, _ in need:
            log("download", repo, f)
            hf_hub_download(repo_id=repo, filename=f, local_dir=str(CKPT / repo))
    for repo, f, target, _ in RIG_PARTS[kind]:
        dst = PUP / target
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink() or dst.exists():
            if dst.resolve() == (CKPT / repo / f).resolve():
                continue
            dst.unlink()
        dst.symlink_to(CKPT / repo / f)


# ------------------------------------------------------------------ mesh preparation
def glb_to_obj(src: Path, objs: Path) -> dict:
    """A textured OBJ (mesh.obj + material.mtl + texture) from a GLB, every vertex kept in the GLB's order."""
    import trimesh
    from trimesh.exchange.obj import export_obj
    try:
        mesh = trimesh.load(str(src), force="mesh", process=False)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"the model could not be read as a 3D model ({str(exc)[:160]})") from exc
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
        raise RuntimeError("the model has no triangles")
    vis = getattr(mesh, "visual", None)
    mat = getattr(vis, "material", None)
    has_image = bool(getattr(vis, "kind", None) == "texture" and getattr(vis, "uv", None) is not None
                     and len(vis.uv) == len(mesh.vertices)
                     and (getattr(mat, "image", None) is not None or getattr(mat, "baseColorTexture", None) is not None))
    if not has_image:
        # no texture (an STL, or a colour-only model): Puppeteer's OBJ loader needs a material with a texture, so give
        # the model a plain grey one (it animates in grey); vertex order and count stay as they are
        from PIL import Image
        mesh.visual = trimesh.visual.TextureVisuals(uv=np.full((len(mesh.vertices), 2), 0.5),
                                                    image=Image.new("RGB", (8, 8), (170, 170, 170)))
    objs.mkdir(parents=True, exist_ok=True)
    text, tex = export_obj(mesh, include_normals=False, include_color=False, include_texture=True,
                           return_texture=True, mtl_name="material.mtl", write_texture=True)
    (objs / "mesh.obj").write_text(text)
    for name, data in (tex or {}).items():
        (objs / name).write_bytes(data)
    return {"vertices": int(len(mesh.vertices)), "faces": int(len(mesh.faces)), "textured": bool(has_image)}


def read_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (in file order) and triangles of an OBJ (polygons fanned)."""
    v, f = [], []
    for ln in path.read_text(errors="replace").splitlines():
        if ln.startswith("v "):
            v.append([float(x) for x in ln.split()[1:4]])
        elif ln.startswith("f "):
            idx = [int(t.split("/")[0]) for t in ln.split()[1:]]
            idx = [i - 1 if i > 0 else len(v) + i for i in idx]
            for k in range(1, len(idx) - 1):
                f.append([idx[0], idx[k], idx[k + 1]])
    return np.asarray(v, dtype=np.float64), np.asarray(f, dtype=np.int64)


def merge_by_position(v: np.ndarray, f: np.ndarray, out: Path) -> np.ndarray:
    """An untextured copy with vertices merged by position (UV seams joined); returns textured -> merged index."""
    size = float(np.ptp(v, axis=0).max()) or 1.0
    keys = np.round(v / (size * 1e-6)).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    mv = v[first]
    mf = inverse[f]
    mf = mf[(mf[:, 0] != mf[:, 1]) & (mf[:, 1] != mf[:, 2]) & (mf[:, 0] != mf[:, 2])]
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        fh.writelines(f"v {a:.7f} {b:.7f} {c:.7f}\n" for a, b, c in mv)
        fh.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in mf)
    return inverse


def _seg_dist(P: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    t = np.clip(((P - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)


def bone_reach(mv: np.ndarray, A, lab: np.ndarray, big: np.ndarray, names: list[str], joints: dict,
               hier: list, W: np.ndarray, diag: float) -> tuple[np.ndarray, int]:
    """Limit each bone's weights to the surface it can reach along the mesh. The skin prediction works in straight-line
    distance, so a chest near a raised arm's shoulder, or a hip next to a hanging hand, picks up that arm's weight and
    bulges or tears when the arm moves. Geodesic distance (along the surface) from each bone tells the chest is far from
    the upper arm. Weight a vertex gives a bone much farther along the surface than its nearest bone is moved to that
    nearest bone. Returns the new weights and how many vertices changed."""
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree
    nv, nj = W.shape
    kids = {}
    for pa, ch in hier:
        kids.setdefault(pa, []).append(ch)
    G = np.full((nj, nv), np.inf)
    comps = [np.where(lab == c)[0] for c in np.unique(lab) if big[c]]
    trees = [cKDTree(mv[ix]) for ix in comps]
    for j, n in enumerate(names):
        if n not in joints:
            continue
        a = np.asarray(joints[n], float)
        segs = [(a, np.asarray(joints[c], float)) for c in kids.get(n, []) if c in joints] or [(a, a)]
        pts = np.concatenate([[s0 + (s1 - s0) * t for t in np.linspace(0, 1, 9)] for s0, s1 in segs])
        seeds = []
        for ix, tr in zip(comps, trees):
            d, k = tr.query(pts, k=min(3, len(ix)))
            d, k = np.atleast_2d(d), np.atleast_2d(k)
            if d.min() > 0.06 * diag:                      # this bone doesn't pass through this part
                continue
            near = d.min(1) <= d.min() + 0.03 * diag
            seeds.extend(ix[np.unique(k[near].ravel())].tolist())
        if seeds:
            G[j] = dijkstra(A, directed=False, indices=sorted(set(seeds)), min_only=True)
    gmin = G.min(0)
    ok = np.isfinite(gmin)
    margin, tau = 0.03 * diag, 0.05 * diag
    with np.errstate(invalid="ignore"):
        F = np.exp(-np.clip(G - gmin[None, :] - margin, 0, None) / tau)
    F[~np.isfinite(G)] = 0.0
    F = F.T                                                # nv x nj
    Wn = W * F
    lost = W.sum(1) - Wn.sum(1)
    nearest = np.argmin(np.where(np.isfinite(G), G, np.inf).T, axis=1)
    Wn[np.arange(nv), nearest] += np.clip(lost, 0, None)
    use = ok & (W.sum(1) > 0) & (lost > 0.05 * np.maximum(W.sum(1), 1e-12))
    out = W.copy()
    out[use] = Wn[use]
    return out, int(use.sum())


def _bone_dirs(names: list[str], joints: dict, hier: list) -> dict:
    """name -> (joint position, unit direction of its bone, bone length, parent name)."""
    parent = {ch: pa for pa, ch in hier}
    kids = {}
    for pa, ch in hier:
        kids.setdefault(pa, []).append(ch)
    out = {}
    for n in names:
        if n not in joints:
            continue
        a = np.asarray(joints[n], float)
        ends = [np.asarray(joints[c], float) for c in kids.get(n, []) if c in joints]
        if ends:
            d = np.mean(ends, 0) - a
        elif parent.get(n) in joints:
            d = a - np.asarray(joints[parent[n]], float)
        else:
            continue
        ln = float(np.linalg.norm(d))
        if ln > 1e-9:
            out[n] = (a, d / ln, ln, parent.get(n))
    return out


def joint_side(mv: np.ndarray, W: np.ndarray, names: list[str], joints: dict, hier: list,
               diag: float = 1.0) -> tuple[np.ndarray, int]:
    """A bone's weight should not reach far behind its own joint: chest points next to the shoulder (behind the
    shoulder joint, seen along the arm) that follow the upper arm get pulled up into the shoulder when the arm rises.
    Weight a bone gives a point more than ~20 % of the bone's length behind its joint, or more than about twice the
    limb's thickness out to the side of the bone, fades to the parent bone."""
    info = _bone_dirs(names, joints, hier)
    idx = {n: i for i, n in enumerate(names)}
    W = W.copy()
    changed = np.zeros(len(mv), bool)
    for n, (a, u, ln, pa) in info.items():
        if not pa or pa not in idx:
            continue
        j, pj = idx[n], idx[pa]
        col = W[:, j]
        if not col.any():
            continue
        t = ((mv - a) @ u) / ln                              # along the bone, in bone lengths (0 = at the joint)
        keep = 1.0 / (1.0 + np.exp(-(t + 0.2) / 0.06))       # 1 in front of the joint, fading out behind it
        # ... nor far out to the side: a limb's weight stays within about twice the limb's own thickness of its bone
        # (the chest beside a hanging arm is close in a straight line, but far wider than the arm)
        d = _seg_dist(mv, a, a + u * ln)
        own = (W.argmax(1) == j) & (col > 0.5)
        if own.sum() >= 8:
            r = float(np.median(d[own]))
            if r > 1e-6:
                keep = keep / (1.0 + np.exp((d - 2.0 * r - 0.01 * diag) / (0.25 * r)))
        moved = col * (1.0 - keep)
        hit = moved > 1e-4
        W[hit, j] -= moved[hit]
        W[hit, pj] += moved[hit]
        changed |= moved > 0.02
    return W, int(changed.sum())


def rigid_parts(mv: np.ndarray, W: np.ndarray, lab: np.ndarray, names: list[str], joints: dict, hier: list,
                main: int) -> tuple[np.ndarray, int]:
    """A separate part that doesn't bend at a joint (a chest plate, a shoulder pad, a visor) moves as one piece with the
    bone most of it follows, instead of being sheared between bones. A part bends at a joint when a bone and its child
    bone both carry a good share of it and the child's share lies beyond the joint (an arm or leg modelled apart)."""
    info = _bone_dirs(names, joints, hier)
    idx = {n: i for i, n in enumerate(names)}
    W = W.copy()
    count = 0
    for c in np.unique(lab):
        if c == main:
            continue
        ix = np.where(lab == c)[0]
        if len(ix) < 4 or not W[ix].any():
            continue
        dom = W[ix].argmax(1)
        share = np.bincount(dom, minlength=W.shape[1]) / len(ix)
        bends = False
        for n, (a, u, ln, pa) in info.items():
            if not pa or pa not in idx:
                continue
            j, pj = idx[n], idx[pa]
            if share[j] >= 0.15 and share[pj] >= 0.15:
                t = ((mv[ix[dom == j]] - a) @ u) / ln
                if np.median(t) > 0.15:
                    bends = True
                    break
        if bends:
            continue
        mode = int(share.argmax())
        if share[mode] < 0.5:
            continue
        w = W[ix[dom == mode]].mean(0)
        parent = {ch: pa for pa, ch in hier}
        keep, n = {mode}, names[mode]
        while n in parent and parent[n] in idx:              # the bone and its chain up to the root (no arm on a plate)
            n = parent[n]
            keep.add(idx[n])
        w = np.where(np.isin(np.arange(len(w)), list(keep)), w, 0.0)
        W[ix] = w / max(w.sum(), 1e-12)
        count += 1
    return W, count


def clean_skin(mv: np.ndarray, mf: np.ndarray, skin: dict, names: list[str], joints: dict | None = None,
               hier: list | None = None) -> tuple[dict, dict]:
    """Tidy predicted skin weights on the merged mesh so big poses don't tear it:
    - small loose pieces (under 2 % of the vertices, e.g. a buckle or a strap modelled separately) take the weights
      of the nearest vertex on the main body, instead of whatever bone the prediction gave them;
    - single vertices (or tiny clusters) that follow a different bone than nearly all their neighbours (spikes and
      shards when that bone moves) take their neighbours' weights;
    - each bone only keeps weight on surface it reaches along the mesh (bone_reach: no chest following an arm);
    - a bone's weight fades behind its own joint (to the parent bone): no chest pulled up into a raised shoulder;
    - separate parts that don't bend at a joint (chest plate, pads, caps, bolts) move as one piece with the bone most of
      them follow;
    - a smoothing pass (softer bends at the joints), then at most 4 bones per vertex (under 2 % dropped).
    Returns the new skin and a small report."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    nv, nj = len(mv), len(names)
    jidx = {n: i for i, n in enumerate(names)}
    W = np.zeros((nv, nj), dtype=np.float64)
    for vi, pairs in skin.items():
        if 0 <= vi < nv:
            for n, w in pairs:
                if n in jidx:
                    W[vi, jidx[n]] += w
    has = W.sum(1) > 0
    rep = {"islands_fixed": 0, "outliers_fixed": 0, "reach_fixed": 0, "behind_joint_fixed": 0, "parts_rigid": 0}
    if not len(mf) or not has.any():
        return skin, rep
    e = np.concatenate([mf[:, [0, 1]], mf[:, [1, 2]], mf[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(nv, nv)).tocsr()
    A.data[:] = 1.0
    ncomp, lab = connected_components(A, directed=False)
    sizes = np.bincount(lab, minlength=ncomp)
    small = sizes < max(20, 0.02 * nv)
    if small.any() and (~small).any():
        from scipy.spatial import cKDTree
        main = np.where(~small[lab] & has)[0]
        if len(main):
            tree = cKDTree(mv[main])
            loose = np.where(small[lab])[0]
            _, nn = tree.query(mv[loose])
            W[loose] = W[main[nn]]
            rep["islands_fixed"] = int(small.sum())
            has = W.sum(1) > 0
    diag = float(np.linalg.norm(mv.max(0) - mv.min(0))) or 1.0
    if joints and hier is not None:
        el = np.linalg.norm(mv[e[:, 0]] - mv[e[:, 1]], axis=1) + 1e-9
        AL = coo_matrix((el, (e[:, 0], e[:, 1])), shape=(nv, nv)).tocsr()
        try:
            W, rep["reach_fixed"] = bone_reach(mv, AL, lab, ~small, names, joints, hier, W, diag)
        except Exception as exc:  # noqa: BLE001
            log("skin clean-up: bone reach skipped:", exc)
        try:
            W, rep["behind_joint_fixed"] = joint_side(mv, W, names, joints, hier, diag)
            # parts that don't bend at a joint move as one piece (no shearing plate, no shard)
            W, rep["parts_rigid"] = rigid_parts(mv, W, lab, names, joints, hier, int(np.argmax(sizes)))
        except Exception as exc:  # noqa: BLE001
            log("skin clean-up: joint side / rigid parts skipped:", exc)
    deg = np.asarray(A.sum(1)).ravel()
    for _ in range(3):                                   # outliers: a vertex that disagrees with its neighbours
        Wn = (A @ W) / np.maximum(deg, 1)[:, None]
        dom, ndom = W.argmax(1), Wn.argmax(1)
        agree = (A @ (np.eye(nj)[dom])) [np.arange(nv), ndom] / np.maximum(deg, 1)
        bad = has & (deg >= 3) & (dom != ndom) & (agree >= 0.75) & (np.abs(W - Wn).sum(1) > 0.8)
        if not bad.any():
            break
        W[bad] = Wn[bad]
        rep["outliers_fixed"] += int(bad.sum())
    for _ in range(6):                                   # smoothing (softer joints after bone_reach)
        Wn = (A @ W) / np.maximum(deg, 1)[:, None]
        W = np.where(has[:, None] & (deg[:, None] > 0), 0.6 * W + 0.4 * Wn, W)
    out = {}
    for vi in np.where(W.sum(1) > 0)[0]:
        w = W[vi]
        top = np.argsort(-w)[:4]
        top = [j for j in top if w[j] >= 0.02 * w.max()]
        tw = w[top] / max(w[top].sum(), 1e-12)
        out[int(vi)] = [(names[j], float(x)) for j, x in zip(top, tw)]
    return out, rep


def read_rig(path: Path) -> dict:
    """RigNet text: joints name x y z / root name / skin vidx name w ... / hier parent child."""
    joints, skin, hier, root = {}, {}, [], None
    order = []
    for ln in path.read_text().splitlines():
        p = ln.split()
        if not p:
            continue
        if p[0] == "joints":
            joints[p[1]] = [float(x) for x in p[2:5]]
            order.append(p[1])
        elif p[0] == "root":
            root = p[1]
        elif p[0] == "skin":
            skin[int(p[1])] = [(p[k], float(p[k + 1])) for k in range(2, len(p) - 1, 2)]
        elif p[0] == "hier":
            hier.append((p[1], p[2]))
    return {"joints": joints, "order": order, "root": root, "skin": skin, "hier": hier}


def write_rig(rig: dict, skin: dict, path: Path) -> None:
    lines = [f"joints {n} {x:.8f} {y:.8f} {z:.8f}" for n in rig["order"] for x, y, z in [rig["joints"][n]]]
    lines.append(f"root {rig['root']}")
    for vi in sorted(skin):
        lines.append(f"skin {vi} " + " ".join(f"{n} {w:.6f}" for n, w in skin[vi]))
    lines += [f"hier {a} {b}" for a, b in rig["hier"]]
    path.write_text("\n".join(lines) + "\n")


def do_rig(spec: dict) -> dict:
    ensure_checkpoints("rig")
    seq = WORK / "seq"
    objs = seq / "objs"
    info = glb_to_obj(WORK / spec["input"], objs)
    v, f = read_obj(objs / "mesh.obj")
    geo_dir = WORK / "geo"
    to_merged = merge_by_position(v, f, geo_dir / "model.obj")
    res = WORK / "results"
    step("predicting the skeleton (Puppeteer; the first run downloads its models)",
         [sys.executable, "demo.py", "--input_dir", str(geo_dir), "--pretrained_weights",
          str(PUP / "skeleton/skeleton_ckpts/puppeteer_skeleton_w_diverse_pose.pth"), "--output_dir", str(res),
          "--save_name", "skel_results", "--input_pc_num", "8192", "--apply_marching_cubes", "--joint_token",
          "--seq_shuffle"], cwd=PUP / "skeleton")
    pred = res / "skel_results" / "model_pred.txt"
    if not pred.is_file():
        raise RuntimeError("Puppeteer wrote no skeleton for this shape")
    (res / "skeletons").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(pred, res / "skeletons" / "model.txt")
    step("predicting the skin weights (Puppeteer)",
         [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=1", "--master_port=10009", "main.py",
          "--num_workers", "1", "--batch_size", "1", "--generate", "--save_skin_npy", "--pretrained_weights",
          str(PUP / "skinning/skinning_ckpts/puppeteer_skin_w_diverse_pose_depth1.pth"),
          "--input_skel_folder", str(res / "skeletons"), "--mesh_folder", str(geo_dir), "--post_filter",
          "--depth", "1", "--save_folder", str(res / "skin_results")], cwd=PUP / "skinning")
    skin_txt = res / "skin_results" / "generate" / "model_skin.txt"
    if not skin_txt.is_file():
        raise RuntimeError("Puppeteer wrote no skin weights")
    rig = read_rig(skin_txt)
    if len(rig["order"]) < 2:
        raise RuntimeError("Puppeteer found fewer than 2 joints for this shape")
    mv, mf = read_obj(geo_dir / "model.obj")
    merged_skin, cleaned = clean_skin(mv, mf, rig["skin"], rig["order"], rig["joints"], rig["hier"])
    log("skin clean-up:", json.dumps(cleaned))
    skin = {vi: merged_skin[int(m)] for vi, m in enumerate(to_merged) if int(m) in merged_skin}
    write_rig(rig, skin, objs / "rig.txt")
    status(state="running", progress="rendering the 8 first-frame views")
    step("rendering the first-frame views", [sys.executable, "utils/render_first_frame.py", "--input_path", str(WORK),
                                             "--seq_name", "seq", "-s", str(int(spec.get("size") or 512))],
         cwd=PUP / "animation", timeout=1200)
    files = {"rig_txt": "seq/objs/rig.txt", "obj": "seq/objs/mesh.obj"}
    for view in VIEWS:
        if (seq / "first_frames" / f"render_{view}.png").is_file():
            files[f"first_{view}"] = f"seq/first_frames/render_{view}.png"
    if "first_front" not in files:
        raise RuntimeError("the first-frame renders are missing")
    return {"files": files, "joints": len(rig["order"]), "bones": len(rig["hier"]), "mesh": info,
            "skinned_vertices": len(skin), "skin_cleanup": cleaned}


# ------------------------------------------------------------------ animation
def motion_matrices(seq: Path, out_dir: Path, rig: dict) -> dict:
    """Per-frame skinning matrices in the OBJ's own coordinates, from Puppeteer's saved motion."""
    import torch
    sys.path.insert(0, str(PUP / "animation"))
    from model import RiggingModel                      # Puppeteer's own forward kinematics
    from utils.quat_utils import quat_to_transform_matrix
    src = out_dir / ("smoothed" if (out_dir / "smoothed" / "local_quats.pt").is_file() else "raw")
    lq = torch.load(src / "local_quats.pt", map_location="cpu").float()
    rq = torch.load(src / "root_quats.pt", map_location="cpu").float()
    rp = torch.load(src / "root_pos.pt", map_location="cpu").float()
    rest = torch.load(out_dir / "raw" / "rest_local_positions.pt", map_location="cpu").float()
    names = rig["order"]
    idx = {n: i for i, n in enumerate(names)}
    parents = [-1] * len(names)
    for a, b in rig["hier"]:
        parents[idx[b]] = idx[a]
    m = RiggingModel(device="cpu")
    m.parent_indices = parents
    m.root_index = idx[rig["root"]]
    m.initialize_bind_matrices(rest)
    gq, gp = m.forward_kinematics(lq, parents, m.root_index)
    jt = quat_to_transform_matrix(rq, rp)[:, None] @ quat_to_transform_matrix(gq, gp)
    d_norm = (jt @ m.bind_matrices_inv).numpy().astype(np.float64)          # (T, J, 4, 4), normalised space
    v, _ = read_obj(seq / "objs" / "mesh.obj")
    vmin, vmax = v.min(axis=0), v.max(axis=0)
    center, scale = (vmax + vmin) / 2.0, float((vmax - vmin).max())
    s = np.eye(4)
    s[:3, :3] *= scale
    s[:3, 3] = center
    d = s @ d_norm @ np.linalg.inv(s)                                         # the same motion, OBJ coordinates
    np.savez(WORK / "motion.npz", D=d.astype(np.float32), names=np.array(names), fps=np.float32(10))
    return {"frames": int(d.shape[0]), "joints": int(d.shape[1]), "source": src.name}


def faces_per_bin(faces: int) -> int:
    """Room per 64 px raster bin: every face for ordinary meshes (nothing can be dropped), a quarter of them for very
    big ones (the model fills the 512 px frame, so one bin never holds that many; keeps the bin buffers under ~2 GB)."""
    return max(1000, faces if faces <= 40000 else max(40000, faces // 4))


def do_animate(spec: dict) -> dict:
    ensure_checkpoints("animate")
    rig_seq = ROOT / "work" / spec["rig_job"] / "seq"
    if not (rig_seq / "objs" / "rig.txt").is_file():
        raise RuntimeError("the rigged model from the first step is gone (was the puppet service's work folder "
                           "cleared?); run the job again")
    seq = WORK / "seq"
    if seq.exists():
        shutil.rmtree(seq)
    shutil.copytree(rig_seq, seq)
    size = int(spec.get("size") or 512)
    view = spec.get("view") if spec.get("view") in VIEWS else "front"
    video = WORK / spec["video"]
    # Puppeteer reads square frames at the render size, 10 per second
    vf = f"fps=10,scale={size}:{size}:force_original_aspect_ratio=increase,crop={size}:{size}"
    trim = ["-t", f"{float(spec['seconds']):.3f}"] if spec.get("seconds") else []
    # 5.63.0: the frames are cut from the guide video itself. They were cut from input.mp4, a default (CRF 23) encode
    # of it, so the tracker followed compression noise too; input.mp4 is still written (CRF 10) for anything that reads it
    step("cutting the guide video into frames", ["ffmpeg", "-y", "-v", "error", "-i", str(video), *trim, "-vf", vf, "-an",
                                                 "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p",
                                                 str(seq / "input.mp4")],
         cwd=WORK, timeout=600)
    (seq / "imgs").mkdir(exist_ok=True)
    step("cutting the guide video into frames", ["ffmpeg", "-y", "-v", "error", "-i", str(video), *trim, "-vf", vf,
                                                 str(seq / "imgs" / "frame_%04d.png")], cwd=WORK, timeout=600)
    n = len(list((seq / "imgs").glob("frame_*.png")))
    if n < 4:
        raise RuntimeError(f"the guide video gave only {n} frames; it needs at least 0.4 s")
    step("estimating optical flow (DPFlow; the first run downloads it)",
         [sys.executable, "utils/save_flow.py", "--input_path", str(WORK), "--seq_name", "seq"],
         cwd=PUP / "animation", timeout=3600)
    others = [OPPOSITE[view], *SIDES[view]]
    args = [sys.executable, "optimization.py", "--save_path", str(WORK / "results"), "--iter",
            str(int(spec.get("iters") or 200)), "--input_path", str(WORK), "--img_size", str(size), "--seq_name",
            "seq", "--save_name", "anim", "--main_renderer", view, "--additional_renderers", ",".join(others),
            "--img_fps", "10"]
    if spec.get("smooth", True):
        args.append("--gauss_filter")
    faces = int(len(read_obj(seq / "objs" / "mesh.obj")[1]))
    iters = int(spec.get("iters") or 200)
    label = "fitting the skeleton to the video (tracking and depth first, then the iterations)"
    t_fit = time.time()
    seen = {"first": None, "last": None, "n": 0}

    def on_line(ln: str) -> None:
        i = ln.find("MG_ITER ")                     # tqdm's carriage-return updates can share the line
        if i < 0:
            return
        done_total, el = ln[i:].split()[1:3]
        k, total = (int(x) for x in done_total.split("/"))
        el = float(el)
        if seen["first"] is None:
            seen["first"] = time.time() - t_fit - el          # tracking, depth and setup before iteration 1
        seen["last"], seen["n"] = el, k
        if k == 1 or k % 5 == 0 or k == total:
            left = el / k * (total - k)
            status(state="running", progress=f"fitting the skeleton: iteration {k} of {total}, about "
                                             f"{max(1, round(left / 60))} min left")
    step(label, args, cwd=PUP / "animation", timeout=int(spec.get("fit_timeout") or 4 * 3600), on_line=on_line,
         env_extra={"PUPPET_MAX_FACES_PER_BIN": str(faces_per_bin(faces))})
    fit = {"frames": n, "iters": iters, "faces": faces, "total_s": round(time.time() - t_fit, 1),
           "prep_s": round(seen["first"] or 0.0, 1),
           "iter_s": round((seen["last"] or 0.0) / max(1, seen["n"]), 3), "speed_patch": SPEED_PATCH}
    log("fit timing:", json.dumps(fit))
    out_dir = WORK / "results" / "seq" / "anim"
    if not (out_dir / "raw" / "local_quats.pt").is_file():
        raise RuntimeError("Puppeteer saved no motion")
    status(state="running", progress="saving the motion")
    rig = read_rig(seq / "objs" / "rig.txt")
    info = motion_matrices(seq, out_dir, rig)
    files = {"motion": "motion.npz"}
    sub = "smoothed" if (out_dir / "smoothed").is_dir() else "raw"
    render = out_dir / sub / f"{view}_output_video.mp4"
    if render.is_file():
        files["render"] = f"results/seq/anim/{sub}/{view}_output_video.mp4"
        # the guide next to the fitted motion, both at 10 fps (Puppeteer's own side-by-side joined two frame rates
        # and came out at 61440 fps and 41 MB)
        font = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
        lab = ""
        if font.is_file():
            lab = ("," + ",".join(f"drawtext=fontfile={font}:text='{t}':x=({x}*w/4-text_w/2):y=16:fontsize=22:"
                                  "fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=8"
                                  for t, x in (("guide", 1), ("fitted", 3))))
        try:
            step("joining the comparison video",
                 ["ffmpeg", "-y", "-v", "error", "-i", str(seq / "input.mp4"), "-i", str(render), "-filter_complex",
                  f"[0:v]fps=10,scale={size}:{size},setsar=1[a];[1:v]fps=10,scale={size}:{size},setsar=1[b];"
                  f"[a][b]hstack=inputs=2{lab}[v]", "-map", "[v]", "-r", "10", "-c:v", "libx264", "-preset", "medium",
                  "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_dir / "compare.mp4")],
                 cwd=WORK, timeout=600)
            files["compare"] = "results/seq/anim/compare.mp4"
        except RuntimeError as exc:
            log("comparison video:", exc)
    if "compare" not in files and (out_dir / "concat_output.mp4").is_file():
        files["compare"] = "results/seq/anim/concat_output.mp4"
    return {"files": files, **info, "view": view, "frames_in": n, "fit": fit}


def main() -> None:
    signal.signal(signal.SIGTERM, on_term)
    spec = json.loads((WORK / "spec.json").read_text())
    status(state="running", progress="starting", started=time.time())
    try:
        result = {"rig": do_rig, "animate": do_animate}[spec["kind"]](spec)
    except Exception as exc:  # noqa: BLE001
        log("failed:", exc)
        status(state="failed", error=str(exc)[:1000], progress=None)
        sys.exit(1)
    status(state="done", progress=None, result=result)
    log("done")


if __name__ == "__main__":
    main()
