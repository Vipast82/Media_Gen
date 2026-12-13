"""5.46.1: out-of-memory fallbacks (bodymotion), failed shots become close-ups (clonevideo), longer upscales,
stitch time bases, health memory line."""
import json, os, sys, tempfile, subprocess
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "build"))
from pathlib import Path
from PIL import Image
import server as S
import bodymotion as B
import clonevideo as C
import gameassets as GA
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
S.fit_picture = lambda *a, **k: None
S._comfy_free = lambda client: None
Image.new("RGB", (600, 1000), (120, 90, 60)).save(tmp / "me.png")
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=d=20", str(tmp / "song.wav")], check=True)
sizes = []
def step(client, jid, key, builder, params, inputs, kind="images", suffix=".png"):
    sizes.append((params["width"], params["height"]))
    if len(sizes) == 1:
        raise RuntimeError("ComfyUI: torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB")
    out = tmp / f"{jid}_{key}_{len(sizes)}.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=red:s={params['width']}x{params['height']}:r=30:d={params['seconds']}",
                    "-pix_fmt", "yuv420p", str(out)], check=True)
    return out
GA._comfy_step = step
store["j1"] = {"id": "j1", "name": "d", "library": "personal", "status": "queued", "tool": "generate_dance_video",
               "params": {"prompt": "x", "width": 480, "height": 832, "seconds": 5, "music_start": 0, "style": "street",
                          "energy": "medium", "seed": 1, "inputs": {"image": str(tmp / "me.png"), "music": str(tmp / "song.wav")}}}
B.run_dance_music(None, "j1")
check(sizes == [(480, 832), (384, 672)] and store["j1"]["status"] == "done", f"out of memory: one size down {sizes}")
check(any("ran out of memory" in n for n in store["j1"]["notes"]), "the note says so")
sizes.clear()
def step2(client, jid, key, builder, params, inputs, kind="images", suffix=".png"):
    raise RuntimeError("CUDA out of memory")
GA._comfy_step = step2
store["j2"] = {"id": "j2", "name": "d", "library": "personal", "status": "queued", "tool": "generate_dance_video",
               "params": dict(store["j1"]["params"], width=384, height=672, shrunk=False)}
try:
    B.run_dance_music(None, "j2")
    check(False, "no loop")
except RuntimeError:
    check(True, "already small: the error stands")
check(not B._smaller(None, "j2", {"width": 480, "height": 832}, RuntimeError("a node error")), "other errors: no retry")
# clone video: a failing full-body shot becomes a close-up
kids = {}
def cap(tool, **kw):
    return {"tool": tool, "params": kw}
def create_child(jid, spec):
    cid = f"k{len(kids):03d}"
    kids[cid] = spec
    return cid
def run_child(client, cid, label):
    t, kw = kids[cid]["tool"], kids[cid]["params"]
    if t == "generate_singing_video":
        raise RuntimeError("the S2V model is not installed")
    out = tmp / f"{cid}.mp4"
    secs = float(kw.get("seconds") or kw.get("duration_seconds") or 5)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=blue:s=480x832:r=25:d={secs}",
                    "-pix_fmt", "yuv420p", str(out)], check=True)
    return {"id": cid, "files": {"mp4": str(out)}}
S.capture_job, S.create_child, S.run_child = cap, create_child, run_child
S._url_to_path = lambda u: Path(u)
import reuse as R
R._as_upload = lambda src, name: str(src)
store["v1"] = {"id": "v1", "tool": "create_clone_music_video", "name": "mv", "library": "personal", "status": "queued",
               "params": {"characters": [{"name": "Ann", "key": "ann", "photo": str(tmp / "me.png"),
                                          "body_photo": str(tmp / "me.png"), "look": ""}],
                          "duration": 20.0, "size": "vertical", "sharpen": False, "seed": 3, "prompt": "",
                          "parts": [{"start": 0, "end": 20, "who": "Ann"}],
                          "duet": {}, "inputs": {"song": str(tmp / "song.wav")}}}
store["v1"]["params"]["inputs"]["song"] = str(tmp / "song.wav")
# vocals come from separate_stems: fake it
orig = run_child
def run_child2(client, cid, label):
    if kids[cid]["tool"] == "separate_stems":
        return {"id": cid, "files": {"vocals_flac": str(tmp / "song.wav")}}
    return orig(client, cid, label)
S.run_child = run_child2
C.run_clone_video(None, "v1")
d = store["v1"]
check(d["status"] == "done", "the video still finishes")
check(any("became a close-up" in n for n in d["notes"]), "the note names the swapped shot")
check(sum(1 for k in kids.values() if k["tool"] == "generate_video") == 2, "both shots ended up as close-ups")
# upscale_video: up to 600 s now
check(GA.UPSCALE_VIDEO_MAX_SECONDS >= 600, "longer videos are upscaled in parts")
print(f"check_5461: {ok} checks passed")
