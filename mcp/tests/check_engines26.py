"""engines26 (5.43.0): the new engines route, build and check their inputs as the templates do.
python3 mcp/tests/check_engines26.py"""
import os
import sys
import tempfile
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "build"))
os.environ.setdefault("WORKFLOW_DIR", str(HERE.parent / "workflows"))
tmp = Path(tempfile.mkdtemp())
os.environ.setdefault("STATE_DIR", str(tmp / "state"))
os.environ.setdefault("OUTPUT_ROOT", str(tmp / "out"))
os.environ.setdefault("UPLOAD_DIR", str(tmp / "up"))
import server as S          # noqa: E402
import engines26 as E       # noqa: E402
import requirements as RQ   # noqa: E402

assert "qwen21_t2i" in S.BUILDERS and "it_long" in S.LOCAL_RUNNERS and "it_frames" in S.FINISHERS
S.install_check_off = lambda: True           # no ComfyUI here: skip install checks
S._CAPTURE.on = True

up = Path(S.UPLOAD_DIR)
up.mkdir(parents=True, exist_ok=True)
from PIL import Image  # noqa: E402
Image.new("RGB", (64, 64), (200, 100, 50)).save(up / "e26.png")
with wave.open(str(up / "e26.wav"), "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(b"\0\0" * 16000 * 30)
IMG, AUD = "upload:e26.png", "upload:e26.wav"


def cap(tool, **kw):
    return S.capture_job(tool, **kw)


# images
j = cap("generate_image", prompt="a fox", library="game", model="qwen")
assert j["workflow"] == "qwen21_t2i" and j["params"]["variant"] == "turbo", j
g = S.BUILDERS["qwen21_t2i"](j["params"], "x", {})
assert g["1"]["inputs"]["unet_name"] == E.QWEN21["turbo"] and g["20"]["class_type"] == "ManualSigmas"
j = cap("generate_image", prompt="a fox", library="game", model="qwen_hq")
g = S.BUILDERS["qwen21_t2i"](j["params"], "x", {})
assert g["24"]["class_type"] == "KSampler" and g["24"]["inputs"]["steps"] == E.QWEN21_BASE_STEPS
j = cap("edit_image", prompt="x", images=[IMG] * 7, library="game", model="qwen")
assert j["workflow"] == "qwen21_edit" and len(j["params"]["inputs"]) == 7
g = S.BUILDERS["qwen21_edit"](j["params"], "x", {f"image{i}": f"f{i}.png" for i in range(7)})
enc = g["5"]["inputs"]
assert [enc[f"images.image_{i}"] for i in range(1, 8)] == [[f"4{i:02d}", 0] for i in range(1, 8)] and g["24"]["inputs"]["latent_image"] == ["5", 2]
try:
    cap("edit_image", prompt="x", images=[IMG] * 5, library="game")
    raise AssertionError("klein took 5 references")
except ValueError:
    pass
# the reference order follows image0, image1, ... image10 (not text order: image10 after image9)
g = S.BUILDERS["qwen21_edit"](dict(j["params"], aspect=None), "x", {f"image{i}": f"f{i}.png" for i in range(10, -1, -1)})
assert [g[f"4{i:02d}"]["inputs"]["image"] for i in range(1, 11)] == [f"f{i}.png" for i in range(10)]

# Ideogram: refused on a ComfyUI older than 0.48 (and only then)
S.install_check_off = lambda: False
E.comfy_at_least = lambda need: False
try:
    cap("generate_image", prompt="a sign that says HI", library="game", model="ideogram")
    raise AssertionError("ideogram queued on an old ComfyUI")
except ValueError as exc:
    assert "0.48" in str(exc)
E.comfy_at_least = lambda need: True
j = cap("generate_image", prompt="a sign that says HI", library="game", model="ideogram")
assert j["workflow"] == "ideogram"
g = S.BUILDERS["ideogram"](j["params"], "x", {})
assert g["7"]["class_type"] == "Ideogram46MagicPrompt" and g["17"]["class_type"] == "EmptyFlux2LatentImage"
g = S.BUILDERS["ideogram"](dict(j["params"], enhance=False), "x", {"image0": "a.png"})
assert "7" not in g and g["61"]["class_type"] == "Ideogram46Snapback" and g["13"]["inputs"]["latent_image"] == ["59", 2]
S.install_check_off = lambda: True

# BiRefNet v2 only when installed AND ComfyUI 0.48+
E.installed = lambda name, folder: True
assert E.birefnet_file() == E.BIREFNET_V2
E.comfy_at_least = lambda need: False
assert E.birefnet_file() == E.BIREFNET_V1
E.comfy_at_least = lambda need: True

# music
j = cap("generate_music", caption="lofi hip hop", lyrics="[Verse]\nla", engine="minimax", duration_seconds=90, bpm=80,
        library="game")
assert j["workflow"] == "minimax_music" and j["params"]["bpm"] == 80, j["params"]
g = S.BUILDERS["minimax_music"](j["params"], "x", {})
assert "80 BPM" in g["13"]["inputs"]["caption"] and g["13"]["inputs"]["caption"].startswith("Global Metadata:")
assert g["13"]["inputs"]["max_duration"] == 90 and g["35"]["inputs"]["format"] == "flac"
try:
    cap("generate_music", caption="x", engine="minimax", duration_seconds=300, library="game")
    raise AssertionError("minimax took 300 s")
except ValueError:
    pass
j = cap("generate_music", caption="English, male vocal, jazz", lyrics="[Verse]\nla", engine="yue2", cover_of=AUD,
        library="game")
assert j["workflow"] == "yue2" and j["params"]["inputs"]["cover"]
g = S.BUILDERS["yue2"](j["params"], "x", {"cover": "c.wav"})
assert g["41"]["class_type"] == "SheetSage2AudioToABC" and g["25"]["inputs"]["mode"] == "melody" and "24" not in g
g = S.BUILDERS["yue2"](dict(j["params"], inputs={}), "x", {})
assert g["25"]["inputs"]["abc"] == ["24", 0] and g["25"]["inputs"]["mode"] == "full"
j = cap("generate_music", caption="instrumental chill", engine="yue2", library="game")
assert j["params"]["lyrics"] == "[Instrumental]"
try:
    cap("generate_music", caption="x", engine="ace", cover_of=AUD, library="game")
    raise AssertionError("cover_of with ace")
except ValueError:
    pass

# InfiniteTalk: windows cover the length exactly once (first window whole, the rest minus the carried frames)
for frames in (5, 60, 81, 82, 300, 4500):
    w = E.it_windows(frames)
    assert all(x % 4 == 1 and x <= E.IT_WINDOW for x in w), w
    made = w[0] + sum(x - E.IT_MOTION for x in w[1:])
    assert frames <= made < frames + 4 + E.IT_MOTION, (frames, w, made)
j = cap("generate_video", prompt="she sings", image=IMG, audio=AUD, duration_seconds=20, engine="infinitetalk",
        library="personal")
assert j["workflow"] == "it_long" and j["params"]["resolution"] == "480p" and j["params"]["duration"] == 20, j
try:
    cap("generate_video", prompt="she sings", image=IMG, audio=AUD, duration_seconds=40, engine="infinitetalk",
        library="personal")
    raise AssertionError("longer than the audio")
except ValueError:
    pass
g = S.BUILDERS["infinitetalk"]({"prompt": "x", "length": 81, "seed": 1}, "x",
                               dict({"audio": "a.wav", "image": "i.png"}, **{f"prev{i}": f"p{i}.png" for i in range(9)}))
assert g["129"]["inputs"]["previous_frames"] == ["70", 0] and g["120"]["inputs"]["batch_index"] == E.IT_MOTION
g = S.BUILDERS["infinitetalk"]({"prompt": "x", "length": 81, "seed": 1}, "x", {"audio": "a.wav", "image": "i.png"})
assert "previous_frames" not in g["129"]["inputs"] and "120" not in g

# requirements: each choice asks for its own files
need = lambda tool, **a: RQ.needs(tool, a)["required"]   # noqa: E731
assert need("generate_image", model="qwen") == ["qwen21_turbo"]
assert need("edit_image", model="ideogram") == ["ideogram46"]
assert need("generate_music", engine="yue2", cover_of="x") == ["yue2_cover"]
assert need("generate_music", engine="minimax") == ["minimax_music3"]
assert need("generate_video", engine="infinitetalk", image="x", audio="y") == ["infinitetalk"]
assert all(f in RQ.SOURCES or f in ("flux2-vae.safetensors", "umt5_xxl_fp8_e4m3fn_scaled.safetensors")
           for s in E.SETS.values() for f in s)
# the runner: windows as child jobs, frames joined with the original audio, windows' frames removed afterwards
jobs = {}
made = []


def create_child(parent, job):
    cid = f"c{len(jobs):011d}"
    jobs[cid] = dict(job, id=cid, status="queued")
    return cid


def run_child(client, cid, label):
    c = jobs[cid]
    n = c["params"]["length"] - (E.IT_MOTION if "prev0" in c["params"]["inputs"] else 0)
    assert Path(c["params"]["inputs"]["audio"]).is_file()
    frames = []
    for i in range(n):
        f = tmp / f"{cid}_{i:03d}.png"
        Image.new("RGB", (64, 48), (i % 255, 0, 0)).save(f)
        frames.append(str(f))
    made.extend(frames)
    c.update(status="done", frames=frames)
    return c


S.create_child, S.run_child = create_child, run_child
_store = {}
S._get = lambda jid: jobs.get(jid) or _store.get(jid)
S._update = lambda jid, **kw: (jobs.get(jid) or _store.setdefault(jid, {})).update(kw)
S._sidecar = lambda *a, **k: None
_store["p" * 12] = {"id": "p" * 12, "tool": "generate_video", "name": "perf", "library": "personal", "status": "queued",
                    "params": {"prompt": "x", "duration": 7.0, "audio_start": 2.0, "seed": 3, "resolution": "480p",
                               "inputs": {"image": str(up / "e26.png"), "audio": str(up / "e26.wav")}}}
E.run_it_long(None, "p" * 12)
done = _store["p" * 12]
assert done["status"] == "done", done
assert len([k for k in done["prod"] if k.startswith("win")]) == len(E.it_windows(175)) == 3
out = S._url_to_path(done["files"]["mp4"])
info = S._probe(out)
assert abs(float(info.get("duration") or 0) - 7.0) < 0.2 and info.get("has_audio"), info
assert not any(Path(f).exists() for f in made), "window frames were kept"
print("engines26 ok")
