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
    status(state="cancelled", progress="cancelled")
    os._exit(1)


def step(label: str, args: list[str], cwd: Path, timeout: int = 3600) -> None:
    """Run one command in its own process group (a cancel stops everything it started)."""
    status(state="running", progress=label)
    log("step:", label, "|", " ".join(args))
    # Puppeteer runs its utils/ scripts from the stage folder and imports from there (third_partys, renderer)
    env = dict(os.environ, PYTHONPATH=str(cwd) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    p = subprocess.Popen(args, cwd=str(cwd), start_new_session=True, env=env)
    _child["p"] = p
    try:
        rc = p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        raise RuntimeError(f"{label}: took longer than {timeout // 60} minutes")
    finally:
        _child["p"] = None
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
    objs.mkdir(parents=True, exist_ok=True)
    text, tex = export_obj(mesh, include_normals=False, include_color=False, include_texture=True,
                           return_texture=True, mtl_name="material.mtl", write_texture=True)
    (objs / "mesh.obj").write_text(text)
    for name, data in (tex or {}).items():
        (objs / name).write_bytes(data)
    return {"vertices": int(len(mesh.vertices)), "faces": int(len(mesh.faces)),
            "textured": any(n.lower().endswith((".png", ".jpg", ".jpeg")) for n in (tex or {}))}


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
    merged_skin = rig["skin"]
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
            "skinned_vertices": len(skin)}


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
    vf = f"scale={size}:{size}:force_original_aspect_ratio=increase,crop={size}:{size}"
    trim = ["-t", f"{float(spec['seconds']):.3f}"] if spec.get("seconds") else []
    step("cutting the guide video into frames", ["ffmpeg", "-y", "-v", "error", "-i", str(video), *trim, "-vf", vf, "-an",
                                                 "-c:v", "libx264", "-pix_fmt", "yuv420p", str(seq / "input.mp4")],
         cwd=WORK, timeout=600)
    (seq / "imgs").mkdir(exist_ok=True)
    step("cutting the guide video into frames", ["ffmpeg", "-y", "-v", "error", "-i", str(seq / "input.mp4"), "-vf",
                                                 "fps=10", str(seq / "imgs" / "frame_%04d.png")], cwd=WORK, timeout=600)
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
    step("fitting the skeleton to the video (depth, tracking and flow; the slow part)", args,
         cwd=PUP / "animation", timeout=4 * 3600)
    out_dir = WORK / "results" / "seq" / "anim"
    if not (out_dir / "raw" / "local_quats.pt").is_file():
        raise RuntimeError("Puppeteer saved no motion")
    status(state="running", progress="saving the motion")
    rig = read_rig(seq / "objs" / "rig.txt")
    info = motion_matrices(seq, out_dir, rig)
    files = {"motion": "motion.npz"}
    sub = "smoothed" if (out_dir / "smoothed").is_dir() else "raw"
    if (out_dir / "concat_output.mp4").is_file():
        files["compare"] = "results/seq/anim/concat_output.mp4"
    if (out_dir / sub / f"{view}_output_video.mp4").is_file():
        files["render"] = f"results/seq/anim/{sub}/{view}_output_video.mp4"
    return {"files": files, **info, "view": view, "frames_in": n}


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
