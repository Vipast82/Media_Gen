"""One rig-service job, run as its own process by rig_api.py:  python rig_job.py /rig/work/<id>

spec.json kinds:
  rig      {"input": file name in the work folder, "base": output name, "seed": int, "formats": ["glb", "fbx"],
            "faces_target": 50000, "keep_animations": false}
           UniRig (MIT, VAST-AI-Research/UniRig): mesh extract -> skeleton prediction -> extract -> skin weights ->
           merge onto the original textured model; then rig_blender.py "finish" (<= 4 influences per vertex,
           frozen transforms, root at the origin) writes <base>_rigged.glb / .fbx and a report.
  convert  {"input", "base", "formats": ["fbx", "glb", "obj", "stl"]}   Blender only (no GPU).
  animate  {"input": a .zip from the puppet service (mesh.obj + material + texture, rig.txt, motion.npz), "base",
            "formats": ["glb", "fbx"]}   Blender only: an armature keyed with Puppeteer's motion, <base>_animated.*
status.json: {"state": queued|running|done|failed|cancelled, "progress", "error", "result": {"files": {...}, ...}}"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

WORK = Path(sys.argv[1])
UNIRIG = Path(os.environ.get("UNIRIG_DIR", "/opt/unirig"))
APP = Path(__file__).resolve().parent
SUFFIXES = "obj,fbx,FBX,dae,glb,gltf,vrm"
SKELETON_TASK = "configs/task/quick_inference_skeleton_articulationxl_ar_256.yaml"
SKIN_TASK = "configs/task/quick_inference_unirig_skin.yaml"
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


def step(label: str, args: list[str], cwd: Path = UNIRIG, timeout: int = 3600) -> None:
    """Run one command (its own process group, so a cancel stops everything it started)."""
    status(state="running", progress=label)
    log("step:", label, "|", " ".join(args))
    p = subprocess.Popen(args, cwd=str(cwd), start_new_session=True)
    _child["p"] = p
    try:
        rc = p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        raise RuntimeError(f"{label}: took longer than {timeout // 60} minutes")
    finally:
        _child["p"] = None
    if rc != 0:
        raise RuntimeError(f"{label} failed (exit {rc}); see the rig service log for details")


def blender(mode: str, src: Path, out: Path, base: str, opts: dict) -> dict:
    step({"finish": "Blender: game clean-up and export", "convert": "Blender: converting",
          "animate": "Blender: building the animated model"}[mode],
         [sys.executable, str(APP / "rig_blender.py"), mode, str(src), str(out), base, json.dumps(opts)], cwd=WORK,
         timeout=1800)
    rep = out / f"{base}_blender.json"
    if not rep.is_file():
        raise RuntimeError("Blender wrote no result (see the rig service log)")
    return json.loads(rep.read_text())


def extract(path: Path, faces: int) -> None:
    step(f"reading the mesh ({path.name})",
         [sys.executable, "-m", "src.data.extract", "--config=configs/data/quick_inference.yaml",
          f"--require_suffix={SUFFIXES}", "--force_override=true", "--num_runs=1", "--id=0",
          f"--time={int(time.time())}", f"--faces_target_count={faces}", f"--input={path}",
          f"--output_dir={WORK / 'npz'}"], timeout=1800)


def has_skin(path: Path) -> bool:
    """A GLB with a skeleton (glTF "skins"), read from its JSON chunk without loading the model."""
    import struct
    try:
        with open(path, "rb") as fh:
            head = fh.read(20)
            if head[:4] != b"glTF":
                return False
            length = struct.unpack_from("<I", head, 12)[0]
            return bool(json.loads(fh.read(length)).get("skins"))
    except (OSError, ValueError, struct.error):
        return False


def do_rig(spec: dict) -> dict:
    src = WORK / spec["input"]
    base = spec.get("base") or "model"
    seed = int(spec.get("seed") or 12345)
    faces = int(spec.get("faces_target") or 50000)
    out = WORK / "out"
    notes: list[str] = []
    # UniRig reads glb/fbx/obj: an STL goes through Blender first, and so does a model that already has a skeleton
    # (UniRig would read the old bones as part of the input); an FBX always does, to find out
    if src.suffix.lower() in (".stl", ".fbx") or (src.suffix.lower() == ".glb" and has_skin(src)):
        rep = blender("convert", src, WORK, "input_conv", {"formats": ["glb"], "strip_rig": True})
        notes += rep.get("notes") or []
        src = WORK / "input_conv.glb"
    extract(src, faces)
    skel = WORK / "skeleton.fbx"
    step("predicting the skeleton (UniRig; the first run downloads its models)",
         [sys.executable, "run.py", f"--task={SKELETON_TASK}", f"--seed={seed}", f"--input={src}",
          f"--output={skel}", f"--npz_dir={WORK / 'npz'}"])
    if not skel.is_file():
        raise RuntimeError("UniRig wrote no skeleton (the model may not have found one for this shape)")
    extract(skel, faces)
    skin = WORK / "skin.fbx"
    step("predicting the skin weights (UniRig)",
         [sys.executable, "run.py", f"--task={SKIN_TASK}", f"--seed={seed}", f"--input={skel}",
          f"--output={skin}", f"--npz_dir={WORK / 'npz'}", "--data_name=raw_data.npz"])
    if not skin.is_file():
        raise RuntimeError("UniRig wrote no skin weights")
    merged = WORK / "rigged_raw.glb"
    step("putting the skeleton and weights on the textured model",
         [sys.executable, "-m", "src.inference.merge", f"--require_suffix={SUFFIXES}", "--num_runs=1", "--id=0",
          f"--source={skin}", f"--target={src}", f"--output={merged}"], timeout=1800)
    if not merged.is_file():
        raise RuntimeError("the merge step wrote no rigged model")
    rep = blender("finish", merged, out, base, {"formats": spec.get("formats") or ["glb", "fbx"],
                                                "keep_animations": bool(spec.get("keep_animations"))})
    return {"files": {k: str(Path("out") / v) for k, v in rep["files"].items()}, "report": rep.get("after"),
            "notes": notes + (rep.get("notes") or []), "seed": seed, "skeleton_fit": rep.get("skeleton_fit")}


def do_convert(spec: dict) -> dict:
    out = WORK / "out"
    rep = blender("convert", WORK / spec["input"], out, spec.get("base") or "model",
                  {"formats": spec.get("formats") or ["fbx"]})
    return {"files": {k: str(Path("out") / v) for k, v in rep["files"].items()}, "report": rep.get("after")}


def do_animate(spec: dict) -> dict:
    import zipfile
    folder = WORK / "anim"
    with zipfile.ZipFile(WORK / spec["input"]) as z:
        for m in z.namelist():                     # flat bundle: no folders, no absolute paths
            if "/" in m or "\\" in m or m.startswith(".."):
                raise RuntimeError(f"unexpected file in the animation bundle: {m}")
        z.extractall(folder)
    for need in ("mesh.obj", "rig.txt", "motion.npz"):
        if not (folder / need).is_file():
            raise RuntimeError(f"the animation bundle has no {need}")
    out = WORK / "out"
    rep = blender("animate", folder, out, spec.get("base") or "model", {"formats": spec.get("formats") or ["glb", "fbx"]})
    return {"files": {k: str(Path("out") / v) for k, v in rep["files"].items()}, "report": rep.get("after"),
            "notes": rep.get("notes") or [], "motion_error": rep.get("motion_error"), "frames": rep.get("frames")}


def main() -> None:
    signal.signal(signal.SIGTERM, on_term)
    spec = json.loads((WORK / "spec.json").read_text())
    status(state="running", progress="starting", started=time.time())
    try:
        result = {"rig": do_rig, "convert": do_convert, "animate": do_animate}[spec["kind"]](spec)
    except Exception as exc:  # noqa: BLE001
        log("failed:", exc)
        status(state="failed", error=str(exc)[:1000], progress=None)
        sys.exit(1)
    status(state="done", progress=None, result=result)
    log("done")


if __name__ == "__main__":
    main()
