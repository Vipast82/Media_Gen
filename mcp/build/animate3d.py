"""animate_3d_model (v5.27): rig a 3D model and animate it from a short video, with Puppeteer (Seed3D, NeurIPS 2025).

The pipeline, one job:
  1. the puppet service rigs the model (Puppeteer's skeleton and skin weights) and renders it from 8 fixed cameras;
  2. the guide video: the user's own, or LTX image-to-video from the chosen camera's render, with a still camera
     (a child generate_video job);
  3. the puppet service fits the skeleton's motion to the video (optical flow, depth and point tracking);
  4. the rig service (Blender) builds an armature keyed with exactly that motion and writes an animated .glb and .fbx
     (at most 4 bone influences per vertex, Roblox's limit).
Puppeteer's own code and weights are Apache-2.0, but the animation step uses CoTracker3 and Video Depth Anything
Large, which are CC-BY-NC-4.0, so results go to a personal library only."""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import time
import zipfile
from pathlib import Path
from typing import Literal, Optional

import httpx

S = None
log = logging.getLogger("media-mcp")

PUPPET_URL = os.environ.get("PUPPET_URL", "").rstrip("/")            # e.g. http://puppet:8199 (Puppeteer)
PUPPET_DIR = Path(os.environ.get("PUPPET_DIR", "/puppet"))             # folder shared with the puppet container
VIEWS = ("front", "back", "left", "right", "front_left", "front_right", "back_left", "back_right")
_HEALTH: dict = {"at": 0.0, "v": None}


def _studio():
    import studio
    return studio


def _mt():
    return S.mesh_tools


# ================================================================== puppet service client
def health() -> Optional[dict]:
    """The puppet service's /health (cached 30 s); None when it isn't installed."""
    if not PUPPET_URL:
        return None
    if time.time() - _HEALTH["at"] < 30:
        return _HEALTH["v"]
    try:
        v = httpx.get(f"{PUPPET_URL}/health", timeout=5).json()
    except Exception:  # noqa: BLE001
        v = {"ok": False}
    _HEALTH.update(at=time.time(), v=v)
    return v


def status_line() -> str:
    h = health()
    if h is None:
        return "animate_3d_model: not installed (no puppet service; PUPPET_URL is not set)"
    if not h.get("ok"):
        return "animate_3d_model: the puppet service is not answering right now"
    rig_ok = bool((_mt().rig_health() or {}).get("ok")) if _mt() else False
    models = h.get("models") or {}
    missing = [k for k, v in models.items() if not v]
    return ("animate_3d_model: ready (Puppeteer " + str(h.get("puppeteer", "?"))[:7] + "; " + speed_line() + ")"
            + ("" if rig_ok else "; but the rig service (Blender, for the animated .glb/.fbx) is not answering")
            + (f"; {len(missing)} of its model files download on the first job (about 9.5 GB in all)" if missing else "")
            + (f"; busy with job {h['busy']}" if h.get("busy") else ""))


# ================================================================== timing (measured, so the estimate is honest)
SPEED_PATCH = 2            # the puppet image's patch level that made fitting fast; older timings are not used
FIT_LIMIT_S = 5 * 3600     # the longest a fit may run
# before anything is measured on this server: the times measured on the RTX 4060 Ti with this image (chat test round
# 3: fitting 6 min for 50 frames x 200 iterations, 12 min at 400; a 5 s wave 17 min in all)
DEFAULTS = {"prep_s": 60.0, "iter_frame_s": 0.035, "guide_s": 540.0, "rig_s": 120.0, "build_s": 60.0}


def _timing_file() -> Path:
    return S.STATE_DIR / "animate_timing.json"


def _timings() -> list[dict]:
    try:
        rows = json.loads(_timing_file().read_text())
        return [r for r in rows if isinstance(r, dict) and int(r.get("speed_patch") or 0) >= SPEED_PATCH]
    except Exception:  # noqa: BLE001
        return []


def _record_timing(row: dict) -> None:
    try:
        rows = json.loads(_timing_file().read_text()) if _timing_file().is_file() else []
    except Exception:  # noqa: BLE001
        rows = []
    rows = [r for r in rows if isinstance(r, dict)][-29:] + [row]
    try:
        _timing_file().write_text(json.dumps(rows, indent=0))
    except OSError:
        pass


def _median(xs: list[float]) -> Optional[float]:
    xs = sorted(x for x in xs if x and x > 0)
    return xs[len(xs) // 2] if xs else None


def rates() -> tuple[dict, bool]:
    """Seconds for each part, from the last measured jobs (medians), else the defaults; and whether measured."""
    rows = _timings()
    out = dict(DEFAULTS)
    measured = False
    for key, f in (("prep_s", lambda r: r.get("prep_s")),
                   ("iter_frame_s", lambda r: (r.get("iter_s") or 0) / max(1, r.get("frames") or 0)),
                   ("guide_s", lambda r: r.get("guide_s")), ("rig_s", lambda r: r.get("rig_s")),
                   ("build_s", lambda r: r.get("build_s"))):
        m = _median([f(r) for r in rows])
        if m:
            out[key] = m
            measured = measured or key == "iter_frame_s"
    return out, measured


def estimate(seconds: float, iters: int, own_video: bool) -> dict:
    """{fit_s, total_s, measured}: the fitting step and the whole job, for this clip length and iteration count."""
    r, measured = rates()
    frames = max(4, int(round(float(seconds) * 10)))
    fit = r["prep_s"] + r["iter_frame_s"] * frames * int(iters)
    total = fit + r["rig_s"] + r["build_s"] + (0 if own_video else r["guide_s"])
    return {"fit_s": fit, "total_s": total, "measured": measured, "frames": frames}


def eta_text(est: dict) -> str:
    m = est["total_s"] / 60
    if est["measured"]:
        lo = max(5, int(m * 0.8 // 5 * 5))
        hi = max(lo + 5, int(-(-m * 1.25 // 5) * 5))
        return f"roughly {lo}-{hi} minutes (from the measured speed of earlier jobs)"
    lo = max(5, int(m * 0.75 // 5 * 5))
    hi = max(lo + 5, int(-(-m * 1.4 // 5) * 5))
    return f"roughly {lo}-{hi} minutes (from reference timings; measured on this server from this job on)"


def speed_line() -> str:
    r, measured = rates()
    est = estimate(5, 200, False)
    return (f"a 5 s clip at 200 iterations takes about {max(1, round(est['total_s'] / 60))} minute{'' if round(est['total_s'] / 60) <= 1 else 's'}"
            + (" (measured)" if measured else " (estimate; measured after the first job)"))


def cleanup(sid: str) -> None:
    try:
        httpx.delete(f"{PUPPET_URL}/job/{sid}", timeout=20)
    except Exception:  # noqa: BLE001
        pass
    shutil.rmtree(PUPPET_DIR / "work" / sid, ignore_errors=True)


def puppet_run(client, jid: str, sid: str, spec: dict, inputs: dict) -> dict:
    """One puppet-service job (same protocol as the rig service). inputs: {file name in the work folder: source}.
    Returns the result with absolute paths in result["local"]."""
    if not PUPPET_URL:
        raise RuntimeError("the puppet service is not installed on the media server (PUPPET_URL is not set)")
    work = PUPPET_DIR / "work" / sid
    work.mkdir(parents=True, exist_ok=True)
    for name, src in inputs.items():
        shutil.copyfile(src, work / name)
    pc = httpx.Client(base_url=PUPPET_URL, timeout=60)
    try:
        st = pc.get(f"/status/{sid}")
        known = st.status_code == 200 and st.json().get("state") not in ("failed", "cancelled")
        if not known:
            while True:
                if client is not None:
                    S._comfy_free(client)                 # Puppeteer needs most of the card
                r = pc.post("/jobs", json={"id": sid, **spec})
                if r.status_code != 409:
                    break
                if (S._get(jid) or {}).get("status") == "cancelled":
                    raise S.JobCancelled()
                S._update(jid, progress="waiting for the puppet service to finish another job")
                time.sleep(8)
            if r.status_code not in (200, 202):
                raise RuntimeError(f"the puppet service refused the job: HTTP {r.status_code} {r.text[:300]}")
        limit = int(spec.get("fit_timeout") or 4 * 3600) + 3600
        deadline = time.time() + limit
        while True:
            job = S._get(jid)
            if job and job.get("status") == "cancelled":
                pc.post(f"/cancel/{sid}")
                # the next job must not start while Puppeteer's processes still hold the card
                end = time.time() + 90
                while time.time() < end:
                    try:
                        if pc.get(f"/status/{sid}").json().get("state") in ("cancelled", "failed", "done") and \
                                not (pc.get("/health").json() or {}).get("busy"):
                            break
                    except Exception:  # noqa: BLE001
                        break
                    time.sleep(2)
                if client is not None:
                    S._wait_vram(client)
                raise S.JobCancelled()
            st = pc.get(f"/status/{sid}")
            if st.status_code != 200:
                raise RuntimeError("the puppet service lost this job (was it restarted?)")
            s = st.json()
            if s.get("state") == "done":
                res = s.get("result") or {}
                res["local"] = {k: str(work / v) for k, v in (res.get("files") or {}).items()}
                return res
            if s.get("state") in ("failed", "cancelled"):
                tail = _mt()._log_tail(work / "job.log") if _mt() else ""
                raise RuntimeError("puppet service: " + (s.get("error") or s.get("state"))
                                   + (f". Last log lines: {tail}" if tail else ""))
            if job and s.get("progress"):
                S._update(jid, progress=str(s["progress"])[:300])
            if time.time() > deadline:
                pc.post(f"/cancel/{sid}")
                raise RuntimeError(f"the puppet job took longer than {limit // 3600} hours")
            time.sleep(4)
    except httpx.TransportError as exc:
        raise RuntimeError(f"the puppet service stopped answering ({type(exc).__name__}); is the media-puppet "
                           "container running?") from exc
    finally:
        pc.close()


# ================================================================== the job
GUIDE_PROMPT = ("{motion}. Locked-off static camera, the camera does not move or zoom; the whole {subject} stays in "
                "frame, same plain background, same lighting.")


def _steps(jid: str) -> dict:
    return dict((S._get(jid) or {}).get("steps") or {})


def _remember(jid: str, **kv) -> None:
    st = _steps(jid)
    st.update(kv)
    S._update(jid, steps=st)


def run_animate(client, jid: str) -> None:
    job = S._get(jid)
    p = job["params"]
    if job["status"] != "running":
        S._update(jid, status="running", started=S.now(), progress="getting the model ready")
    st = _studio()
    work = st._work(jid)
    view = p["view"]
    rig_sid, anim_sid = f"{jid}r", f"{jid}a"
    steps = _steps(jid)

    timing = dict(steps.get("timing") or {})
    # 1. Puppeteer rig + first-frame renders
    if not steps.get("rig"):
        t0 = time.time()
        src = Path(p["inputs"]["model"])
        glb = _mt()._as_glb(src, work) if src.suffix.lower() != ".glb" else src
        res = puppet_run(client, jid, rig_sid, {"kind": "rig", "input": "model.glb", "size": p["size"]},
                         {"model.glb": glb})
        first = work / f"first_{view}.png"
        shutil.copyfile(res["local"][f"first_{view}"], first)
        timing["rig_s"] = round(time.time() - t0, 1)
        _remember(jid, rig={"joints": res.get("joints"), "bones": res.get("bones"), "mesh": res.get("mesh"),
                            "skin_cleanup": res.get("skin_cleanup")},
                  first=str(first), timing=timing)
        steps = _steps(jid)
    if st._cancelled(jid):
        raise S.JobCancelled()

    # 2. the guide video
    guide = Path(steps["guide"]) if steps.get("guide") else None
    if guide is None or not guide.is_file():
        if p["inputs"].get("video"):
            guide = Path(p["inputs"]["video"])
        else:
            S._update(jid, progress="making the guide video (LTX, from the model's render)")
            t0 = time.time()
            prod = dict((S._get(jid) or {}).get("prod") or {})
            if not prod.get("guide"):
                ref = f"upload:{_upload_copy(Path(steps['first']), f'puppet_{jid}_{view}.png')}"
                kw = dict(prompt=GUIDE_PROMPT.format(motion=p["prompt"].rstrip(". "), subject=p["subject"]),
                          image=ref, library=job["library"], duration_seconds=p["seconds"], resolution="square",
                          seed=p["seed"], name=f"{job['name']}_guide")
                prod["guide"] = S.create_child(jid, S.capture_job("generate_video", **kw))
                kids = list((S._get(jid) or {}).get("children") or [])
                S._update(jid, prod=prod, children=kids + [prod["guide"]])
            cj = S.run_child(client, prod["guide"], "the guide video")
            path = S._url_to_path((cj.get("files") or {}).get("mp4") or "")
            if not path or not path.is_file():
                raise RuntimeError("the guide video job saved no video")
            guide = path
            timing["guide_s"] = round(time.time() - t0, 1)
        _remember(jid, guide=str(guide), timing=timing)
    if st._cancelled(jid):
        raise S.JobCancelled()

    # 3. Puppeteer animation
    if not steps.get("motion"):
        S._update(jid, progress="fitting the skeleton to the video")
        est = estimate(p["seconds"], p["iterations"], bool(p["inputs"].get("video")))
        fit_timeout = int(min(FIT_LIMIT_S, max(3600, 3 * est["fit_s"])))
        res = puppet_run(client, jid, anim_sid, {"kind": "animate", "rig_job": rig_sid, "video": "guide.mp4",
                                                 "view": view, "iters": p["iterations"], "size": p["size"],
                                                 "smooth": p["smooth"], "seconds": p["seconds"],
                                                 "fit_timeout": fit_timeout}, {"guide.mp4": guide})
        if isinstance(res.get("fit"), dict):
            timing.update({k: v for k, v in res["fit"].items() if k in ("frames", "iters", "faces", "prep_s", "iter_s",
                                                                        "total_s", "speed_patch")})
        keep = {}
        for k in ("motion", "compare", "render"):
            if res["local"].get(k):
                dst = work / Path(res["local"][k]).name.replace("concat_output", "compare")
                shutil.copyfile(res["local"][k], dst)
                keep[k] = str(dst)
        _remember(jid, motion=keep, anim={"frames": res.get("frames"), "joints": res.get("joints")}, timing=timing)
        steps = _steps(jid)

    # 4. Blender: the animated model
    S._update(jid, progress="building the animated .glb and .fbx (Blender)")
    t_build = time.time()
    objs = PUPPET_DIR / "work" / rig_sid / "seq" / "objs"
    bundle = work / "bundle.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
        for f in objs.iterdir():
            if f.is_file():
                z.write(f, f.name)
        z.write(steps["motion"]["motion"], "motion.npz")
    base = f"{job['name']}_{jid[:8]}"
    res = _mt().rig_run(client, jid, {"kind": "animate", "base": base, "formats": p["formats"]}, bundle)
    folder = S._dest(job["library"], "3d")
    files = {}
    for key, path in sorted(res["local"].items(), key=lambda kv: kv[0] != "animated_glb"):   # the .glb first
        out = folder / Path(path).name
        shutil.copyfile(path, out)
        files[key] = S._url(out)
    vfolder = S._dest(job["library"], "video")
    if steps["motion"].get("compare"):
        out = vfolder / f"{base}_compare.mp4"
        shutil.copyfile(steps["motion"]["compare"], out)
        files["compare_mp4"] = S._url(out)
    elif steps["motion"].get("render"):
        out = vfolder / f"{base}_render.mp4"
        shutil.copyfile(steps["motion"]["render"], out)
        files["render_mp4"] = S._url(out)
    if p["inputs"].get("video") is None:
        files["guide_mp4"] = S._url(Path(steps["guide"]))
    first = folder / f"{base}_{view}.png"
    shutil.copyfile(steps["first"], first)
    files["first_frame_png"] = S._url(first)
    rig_txt = objs / "rig.txt"
    if rig_txt.is_file():
        out = folder / f"{base}_rig.txt"
        shutil.copyfile(rig_txt, out)
        files["rig_txt"] = S._url(out)
    if res["local"].get("animated_glb"):
        S._update(jid, progress="drawing a thumbnail")
        th = _mt().thumbnail(Path(res["local"]["animated_glb"]), work, folder / f"{base}_animated.png")
        if th:
            files["preview_png"] = S._url(th)
    rep = res.get("report") or {}
    report = folder / f"{base}_animation.json"
    report.write_text(json.dumps({"puppeteer": {"rig": steps.get("rig"), "motion": steps.get("anim")},
                                  "blender": res}, indent=1, default=str))
    files["report_json"] = S._url(report)
    _mt()._records(job, files, rig=rep)
    _mt().rig_cleanup(jid)
    cleanup(rig_sid)
    cleanup(anim_sid)
    frames = res.get("frames") or (steps.get("anim") or {}).get("frames") or 0
    notes = [f"{(steps.get('rig') or {}).get('joints', '?')} bones (Puppeteer), {frames} frames at 10 fps "
             f"({frames / 10:.1f} s); at most 4 bone influences per vertex"] + \
        [n for n in res.get("notes") or [] if not re.match(r"^\d+ bones, ", n)]
    sc = (steps.get("rig") or {}).get("skin_cleanup") or {}
    if any(sc.get(k) for k in ("islands_fixed", "outliers_fixed", "reach_fixed", "behind_joint_fixed", "parts_rigid")):
        notes.append(f"Skin weights tidied: {sc.get('reach_fixed', 0)} vertices kept to the bones they reach along the "
                     f"surface, {sc.get('behind_joint_fixed', 0)} kept off a limb's bone when beside or behind its joint "
                     f"(no chest pulled into a raised shoulder), {sc.get('parts_rigid', 0)} separate part(s) that don't "
                     f"bend move as one piece, {sc.get('islands_fixed', 0)} loose piece(s) follow the body next to them, "
                     f"{sc.get('outliers_fixed', 0)} stray vertices follow their neighbours.")
    notes.append("For Roblox: import the animated .fbx with the 3D Importer; the animation comes in with the rig "
                 "(an AnimationClip you can publish from the Animation Editor). The _compare video shows the guide "
                 "next to the fitted motion: if a limb drifts, try another view, a clearer motion prompt, or more "
                 "iterations.")
    timing["build_s"] = round(time.time() - t_build, 1)
    if timing.get("speed_patch") and not (S._get(jid) or {}).get("resumed"):
        _record_timing({"job": jid, "seconds": p["seconds"], **timing})
    if timing.get("total_s"):
        ft = float(timing["total_s"])
        notes.append(f"Fitting took {f'{round(ft / 60)} min' if ft >= 90 else f'{ft:.0f} s'} ({timing.get('iters')} "
                     f"iterations, {timing.get('frames')} frames).")
    S._update(jid, status="done", finished=S.now(), files=files, progress=None, notes=notes, rig=rep)
    shutil.rmtree(work, ignore_errors=True)


def _upload_copy(src: Path, name: str) -> str:
    S.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    dest = S.UPLOAD_DIR / name
    shutil.copyfile(src, dest)
    return dest.name


# ================================================================== tool
DOC = """Animate a 3D model: Puppeteer (Seed3D) adds a skeleton and skin weights, then fits the skeleton's motion to a
short video, and Blender writes an animated .glb and .fbx (at most 4 bone influences per vertex, for Roblox).
Without a video, LTX makes the guide video from a render of the model with a still camera; the motion is described
by prompt. Works best on one character or animal in a neutral pose, with a clear, simple motion.
model: the model (a generate_3d_model or rig_3d_model job_id, an upload:, a /files/ link or a URL; .glb best, .obj,
  .stl or .fbx too). Any skeleton it already has is replaced.
prompt: the motion, e.g. "the fox trots forward and looks left", "the robot waves its right arm". Needed unless video
  is given.
video: optional guide video instead of LTX. It must start from this model's render from the chosen view (run once
  with a prompt to get the first frame, or use your own video made from that frame) and keep the camera still.
view: the camera the guide is seen from: "front" (default), "back", "left", "right", "front_left", "front_right",
  "back_left", "back_right". Pick the view that shows the moving parts best.
seconds: 2-8 (default 5): the length of the guide video and the animation (10 keyframes per second); with your own
  video, its first N seconds are used.
iterations: 100-600 (default 200): longer fits follow the video more closely.
smooth: true (default) smooths the motion over time.
Uses non-commercial models (CoTracker3 and Video Depth Anything are CC-BY-NC): fine in any library while COMMERCIAL_LIMITS is off (an in-house project that makes no money); the job notes say so.
Slow: the queued reply gives the time for this clip and iteration count (measured from earlier jobs; a 5 s clip at
200 iterations is the usual case), and the first job downloads about 9.5 GB of models.
If the user did not say what motion they want (and gave no video), ask them; never make one up."""


def register(server) -> None:
    global S
    S = server
    S.LOCAL_RUNNERS["animate3d"] = run_animate
    S.RUN_TIMEOUTS["animate3d"] = 7 * 3600
    S.MODEL_LICENSES.update({"Puppeteer": "Apache-2.0 (code and weights); its animation step uses CoTracker3 and Video "
                                          "Depth Anything Large (CC-BY-NC-4.0): non-commercial"})
    mcp = S.mcp

    def _stem(path: str) -> str:
        return re.sub(r"_[0-9a-f]{8}(?:_[a-z]+)*$", "", Path(path).stem) or "model"

    @mcp.tool(description=DOC + "\n" + S.LIBRARY_NOTE + "\nsubject: optional word for what the model is, for the guide "
                                                       "video prompt (default from the file name).\nname: optional.")
    def animate_3d_model(model: str, library: str, prompt: Optional[str] = None, video: Optional[str] = None,
                         view: Literal["front", "back", "left", "right", "front_left", "front_right", "back_left",
                                       "back_right"] = "front",
                         seconds: float = 5, iterations: int = 200, smooth: bool = True,
                         formats: Optional[list[Literal["fbx", "glb"]]] = None, subject: Optional[str] = None,
                         seed: Optional[int] = None, name: Optional[str] = None) -> str:
        lib = S._check_library(library, personal_only=True)
        if not S.install_check_off():
            if not PUPPET_URL:
                raise ValueError("Animating is not installed on the media server: the puppet service (Puppeteer) is not "
                                 "set up (no PUPPET_URL). Tell the user to add the media-puppet container from the "
                                 "media-gen install notes. Nothing was queued.")
            if not (health() or {}).get("ok"):
                _HEALTH["at"] = 0.0
                raise ValueError("The puppet service (Puppeteer) is not answering right now; check that the media-puppet "
                                 "container is running. Nothing was queued.")
            if not _mt() or not _mt().RIG_URL or not (_mt().rig_health() or {}).get("ok"):
                raise ValueError("animate_3d_model writes the animated model with Blender in the rig service, which is "
                                 "not answering (or not installed); check the media-rig container. Nothing was queued.")
        path = S._media(model, "model", "model")
        if Path(path).suffix.lower() == ".fbx" and not (_mt() and _mt().RIG_URL):
            raise ValueError("model: reading an FBX needs the rig service. Use the .glb. Nothing was queued.")
        if view not in VIEWS:
            raise ValueError("view must be one of " + ", ".join(VIEWS))
        vid = S._media(video, "video", "video") if video else None
        motion = (prompt or "").strip()
        if not vid and len(motion) < 4:
            raise ValueError("prompt: describe the motion (e.g. 'the fox trots forward'), or pass a guide video. "
                             "Nothing was queued.")
        fmts = list(dict.fromkeys(str(f).lower() for f in (formats or ["fbx", "glb"])))
        if any(f not in ("fbx", "glb") for f in fmts):
            raise ValueError('formats must be "fbx" and/or "glb"')
        secs = float(S._check_range("seconds", seconds, 2, 8))
        if vid:
            info = S._probe(Path(vid))
            if not info.get("has_video"):
                raise ValueError("video: that file has no video stream")
            if float(info.get("duration") or 0) < 1:
                raise ValueError("video: the guide video must be at least 1 second long")
        params = {"inputs": {"model": path, "video": vid}, "prompt": motion, "view": view, "seconds": secs,
                  "iterations": int(S._check_range("iterations", iterations, 100, 600)), "smooth": bool(smooth),
                  "formats": fmts, "size": 512, "seed": S._seed(seed),
                  "subject": (subject or _stem(path).replace("_3d", "").replace("_", " ")).strip()[:60] or "model"}
        if not vid and not S.install_check_off():
            # the guide video is LTX image-to-video: refuse now if its models aren't installed (same files as text-to-video)
            g = S.capture_job("generate_video", prompt=motion, library=lib, duration_seconds=secs, resolution="square")
            rq = __import__("sys").modules.get("requirements")
            if rq is not None and getattr(rq, "S", None) is not None:
                try:
                    rq.check_job("generate_video", g["workflow"], g["params"])
                except ValueError as exc:
                    raise ValueError(f"the guide video (made with LTX): {exc} Or pass your own guide video.") from exc
        h = health() or {}
        first = not all((h.get("models") or {"x": False}).values())
        est = estimate(secs, params["iterations"], bool(vid))
        if est["measured"] and est["fit_s"] > FIT_LIMIT_S * 0.85:
            per = (est["fit_s"] - rates()[0]["prep_s"]) / params["iterations"]
            most = int(max(100, (FIT_LIMIT_S * 0.8 - rates()[0]["prep_s"]) / max(per, 1e-6)) // 50 * 50)
            raise ValueError(f"iterations={params['iterations']} for a {secs:g} s clip would take about "
                             f"{est['fit_s'] / 3600:.1f} hours to fit on this server (measured), over the "
                             f"{FIT_LIMIT_S // 3600}-hour limit. Use at most {most} iterations or a shorter clip; tell "
                             "the user. Nothing was queued.")
        return S.submit(tool="animate_3d_model", workflow="animate3d", kind="model3d_rig", library=lib,
                        name=S.slug(name or _stem(path) + "_anim", "anim"), params=params,
                        model_label="Puppeteer + " + ("your video" if vid else "LTX-2.5") + " + Blender",
                        eta=eta_text(est) + (" (this first job also downloads about 9.5 GB of models)"
                                             if first else ""))
