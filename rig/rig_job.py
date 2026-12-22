"""One rig-service job, run as its own process by rig_api.py:  python rig_job.py /rig/work/<id>

spec.json kinds:
  rig      {"input": file name in the work folder, "base": output name, "seed": int, "formats": ["glb", "fbx"],
            "faces_target": 50000, "keep_animations": false, "skeleton": "auto" | "r15", "split": true}
           UniRig (MIT, VAST-AI-Research/UniRig): mesh extract -> skeleton prediction -> extract -> skin weights ->
           merge onto the original textured model; then rig_blender.py "finish" (<= 4 influences per vertex,
           frozen transforms, root at the origin) writes <base>_rigged.glb / .fbx and a report.
  convert  {"input", "base", "formats": ["fbx", "glb", "obj", "stl"], "remesh": "none" | "quad", "target_faces": 10000,
            "bake_size": 1024}   Blender only (no GPU); "quad" = QuadriFlow all-quad remesh with a texture rebake.
  vehicle  {"input", "base", "formats": ["glb", "fbx"], "length", "front_axle", "rear_axle", "wheel_radius",
            "wheel_width", "cut_arches", "symmetrize", "rim_color", "tyre_color", "spokes", "flip"}   Blender only:
           separate wheels + arches + a Roblox CarSetup.lua (rig_vehicle.py)
  animate  {"input": a .zip from the puppet service (mesh.obj + material + texture, rig.txt, motion.npz), "base",
            "formats": ["glb", "fbx"]}   Blender only: an armature keyed with Puppeteer's motion, <base>_animated.*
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


def step(label: str, args: list[str], cwd: Path = UNIRIG, timeout: int = 3600, env: dict = None) -> None:
    """Run one command (its own process group, so a cancel stops everything it started)."""
    status(state="running", progress=label)
    log("step:", label, "|", " ".join(args))
    p = subprocess.Popen(args, cwd=str(cwd), start_new_session=True, env={**os.environ, **(env or {})})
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
    err = WORK / "blender_error.txt"
    err.unlink(missing_ok=True)
    label = {"finish": "Blender: game clean-up and export" + (" (R15 skeleton)" if opts.get("skeleton") == "r15" else ""),
             "convert": "Blender: quad remesh and texture bake" if opts.get("remesh") == "quad" else "Blender: converting", "animate": "Blender: building the animated model",
             "vehicle": "Blender: building the vehicle (wheels, arches, Roblox setup)",
             "assembly": "Blender: assembling the parts, their hinges and motions",
             "faceviews": "Blender: drawing the model and its face map from a few sides"}[mode]
    try:
        step(label, [sys.executable, str(APP / "rig_blender.py"), mode, str(src), str(out), base, json.dumps(opts)],
             cwd=WORK, timeout=1800, env={"RIG_ERROR_FILE": str(err)})
    except RuntimeError:
        if err.is_file() and err.read_text().strip():          # Blender's own reason (e.g. not a humanoid for R15)
            raise RuntimeError(err.read_text().strip()[:800]) from None
        raise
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
    skeleton = spec.get("skeleton") or "auto"
    rep = blender("finish", merged, out, base, {"formats": spec.get("formats") or ["glb", "fbx"],
                                                "keep_animations": bool(spec.get("keep_animations")),
                                                "skeleton": skeleton, "split": spec.get("split", True)})
    return {"files": {k: str(Path("out") / v) for k, v in rep["files"].items()}, "report": rep.get("after"),
            "notes": notes + (rep.get("notes") or []), "seed": seed, "skeleton_fit": rep.get("skeleton_fit"),
            "skeleton": skeleton, "r15": rep.get("r15")}


def do_finish(spec: dict) -> dict:
    """5.47.0: a model rigged elsewhere (SkinTokens in ComfyUI) made game-ready by Blender: at most 4 influences,
    frozen transforms, root at the origin, optionally read as R15; the same "finish" step UniRig's rigs get."""
    src = WORK / spec["input"]
    out = WORK / "out"
    skeleton = spec.get("skeleton") or "auto"
    rep = blender("finish", src, out, spec.get("base") or "model",
                  {"formats": spec.get("formats") or ["glb", "fbx"], "keep_animations": False,
                   "skeleton": skeleton, "split": spec.get("split", True)})
    return {"files": {k: str(Path("out") / v) for k, v in rep["files"].items()}, "report": rep.get("after"),
            "notes": rep.get("notes") or [], "skeleton_fit": rep.get("skeleton_fit"), "skeleton": skeleton,
            "r15": rep.get("r15")}


def do_template(spec: dict) -> dict:
    """A fixed-name template skeleton fitted to the model, with its clip library (rig_template.py): CPU only, no
    UniRig. A model with a skeleton already, an STL or an FBX goes through Blender first, as for UniRig."""
    src = WORK / spec["input"]
    base = spec.get("base") or "model"
    notes: list[str] = []
    if src.suffix.lower() in (".stl", ".fbx", ".obj") or (src.suffix.lower() == ".glb" and has_skin(src)):
        rep0 = blender("convert", src, WORK, "input_conv", {"formats": ["glb"], "strip_rig": True})
        notes += rep0.get("notes") or []
        src = WORK / "input_conv.glb"
    out = WORK / "out"
    err = WORK / "blender_error.txt"
    err.unlink(missing_ok=True)
    clips = spec.get("clips")
    args = [sys.executable, str(APP / "rig_template.py"), str(src), str(out), "--base", base,
            "--type", spec.get("body_type") or "auto",
            "--clips", ",".join(clips) if isinstance(clips, list) and clips else (clips or "all"),
            "--formats", ",".join(spec.get("formats") or ["glb", "fbx"]),
            "--clip-mesh", spec.get("clip_mesh") or "plain"]
    if spec.get("custom"):                     # 5.47.0: described clips, keyframes written by media-gen's prompt LLM
        cj = WORK / "custom_clips.json"
        cj.write_text(json.dumps(spec["custom"]))
        args += ["--custom", str(cj)]
    rep = out / f"{base}_template.json"
    try:
        step("template rig: fitting the skeleton, skin weights, clips, export", args, cwd=WORK, timeout=1800,
             env={"RIG_ERROR_FILE": str(err)})
    except RuntimeError:
        if not rep.is_file():            # exit 2 with a report = no rig could be made; the report says why
            raise RuntimeError(err.read_text().strip()[:800] if err.is_file() and err.read_text().strip()
                               else "the template rig failed (see the rig service log)") from None
    if not rep.is_file():
        raise RuntimeError("the template rig wrote no result (see the rig service log)")
    r = json.loads(rep.read_text())
    if not r.get("ok"):
        raise RuntimeError("no skeleton could be fitted: " + "; ".join(r.get("problems") or ["unknown reason"]))
    return {"files": {k: str(Path("out") / v) for k, v in (r.get("files") or {}).items()},
            "report": r.get("report"), "notes": notes + list(r.get("notes") or []), "method": "template",
            "body_type": r.get("body_type"), "bones": r.get("bones"), "clips": r.get("clips"),
            "problems": r.get("problems") or [], "warnings": r.get("warnings") or []}


def do_assembly(spec: dict) -> dict:
    """5.48.0, create_3d_assembly: a zip of part GLBs plus assembly.json -> one GLB with a pivot per moving part and
    one animation per motion (rig_assembly.py)."""
    import zipfile
    src = WORK / spec["input"]
    root = WORK / "assembly"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    with zipfile.ZipFile(src) as z:
        for m in z.namelist():
            dest = (root / m).resolve()
            # 5.63.0: a real path test (a bare prefix let /work/assembly_x pass as inside /work/assembly)
            if not dest.is_relative_to(root.resolve()):
                raise RuntimeError(f"unsafe path in the parts archive: {m}")
        z.extractall(root)
    out = WORK / "out"
    rep = blender("assembly", root / "assembly.json", out, spec.get("base") or "model",
                  {"formats": spec.get("formats") or ["glb"]})
    return {"files": {k: str(Path("out") / v) for k, v in rep["files"].items()}, "parts": rep.get("parts"),
            "motions": rep.get("motions"), "report": rep.get("after")}


def do_faceviews(spec: dict) -> dict:
    """5.49.0, create_3d_assembly part naming: a zip of model.glb + ids.glb -> view_<i>.png and id_<i>.png per view
    (rig_faceviews.py)."""
    import zipfile
    src = WORK / spec["input"]
    root = WORK / "faceviews"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    with zipfile.ZipFile(src) as z:
        for m in z.namelist():
            if m not in ("model.glb", "ids.glb"):
                raise RuntimeError(f"unexpected file in the face-view archive: {m}")
        z.extractall(root)
    out = WORK / "out"
    rep = blender("faceviews", root / "model.glb", out, spec.get("base") or "model",
                  {"views": spec.get("views"), "size": spec.get("size") or 768, "ids": "ids.glb"})
    return {"files": {k: str(Path("out") / v) for k, v in rep["files"].items()}, "views": rep.get("views"),
            "faces": rep.get("faces"), "size": rep.get("size")}


def do_clips(spec: dict) -> dict:
    """The template rig with described clips added (the library clips too unless clips is "none")."""
    return do_template(spec)


def do_convert(spec: dict) -> dict:
    out = WORK / "out"
    opts = {"formats": spec.get("formats") or ["fbx"]}
    if spec.get("remesh") == "quad":
        opts.update(remesh="quad", target_faces=int(spec.get("target_faces") or 10000),
                    bake_size=int(spec.get("bake_size") or 1024))
    rep = blender("convert", WORK / spec["input"], out, spec.get("base") or "model", opts)
    return {"files": {k: str(Path("out") / v) for k, v in rep["files"].items()}, "report": rep.get("after"),
            "notes": rep.get("notes") or []}


VEHICLE_OPTS = ("length", "front_axle", "rear_axle", "wheel_radius", "wheel_width", "cut_arches", "symmetrize",
                "rim_color", "tyre_color", "hub_color", "spokes", "flip")


def do_vehicle(spec: dict) -> dict:
    out = WORK / "out"
    opts = {"formats": spec.get("formats") or ["glb", "fbx"], **{k: spec[k] for k in VEHICLE_OPTS if k in spec}}
    rep = blender("vehicle", WORK / spec["input"], out, spec.get("base") or "model", opts)
    return {"files": {k: str(Path("out") / v) for k, v in rep["files"].items()}, "report": rep.get("after"),
            "notes": rep.get("notes") or [], "vehicle": rep.get("vehicle")}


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
        result = {"rig": do_rig, "convert": do_convert, "animate": do_animate,
                  "vehicle": do_vehicle, "template": do_template, "finish": do_finish,
                  "clips": do_clips, "assembly": do_assembly, "faceviews": do_faceviews}[spec["kind"]](spec)
    except Exception as exc:  # noqa: BLE001
        log("failed:", exc)
        status(state="failed", error=str(exc)[:1000], progress=None)
        sys.exit(1)
    status(state="done", progress=None, result=result)
    log("done")


if __name__ == "__main__":
    main()
