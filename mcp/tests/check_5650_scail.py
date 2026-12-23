"""5.65.0: SCAIL-2 as a second copier for generate_dance_video. The graph uses only node inputs read from the
running ComfyUI 0.49.0 (/object_info); the chunking is checked frame by frame."""
import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build"))
d = tempfile.mkdtemp()
os.makedirs(d + "/st/jobs", exist_ok=True); os.makedirs(d + "/out", exist_ok=True)
os.environ.setdefault("STATE_DIR", d + "/st"); os.environ.setdefault("OUTPUT_ROOT", d + "/out")
import server as S  # noqa: E402
import bodymotion as B  # noqa: E402
import requirements as R  # noqa: E402

# ---- chunks: every frame made once, each chunk 4k+1 and at most 81, each next one starting 5 frames back
for n in (5, 6, 17, 80, 81, 82, 86, 157, 158, 160, 240, 321, 1920):
    wins = B.scail_windows(n)
    made = wins[0]
    assert all((w - 1) % 4 == 0 and 5 <= w <= B.SCAIL_WINDOW for w in wins), (n, wins)
    for w in wins[1:]:
        assert w - B.SCAIL_OVERLAP >= 8, (n, wins)
        made += w - B.SCAIL_OVERLAP
    assert made >= n and made - n < 12, (n, wins, made)
    assert len(wins) == 1 or all(w == B.SCAIL_WINDOW for w in wins[:-1]), (n, wins)
assert B.scail_windows(81) == [81] and B.scail_windows(157) == [81, 81] and B.scail_windows(82) == [81, 13]

# ---- the graph of a first chunk and of a later one
base = {"prompt": "a woman dancing in a studio", "width": 480, "height": 832, "length": 81, "seed": 3, "plan": "quick"}
g = B.build_scail2(base, "mcp/x/w1", {"image": "p.png", "pose": "c.mp4"})
cls = {k: v["class_type"] for k, v in g.items()}
assert g["1"]["inputs"]["unet_name"] == B.SCAIL_UNET and g["2"]["inputs"] == {"model": ["1", 0], "lora_name": B.SCAIL_DPO, "strength_model": 1.0}
assert g["2b"]["inputs"]["lora_name"] == B.I2V_LORA and g["2b"]["inputs"]["strength_model"] == 0.8
assert g["3"]["inputs"] == {"model": ["2b", 0], "shift": 5.0}
n = g["20"]["inputs"]
want = {"positive", "negative", "vae", "width", "height", "length", "batch_size", "pose_strength", "pose_start", "pose_end",
        "video_frame_offset", "previous_frame_count", "pose_video", "pose_video_mask", "replacement_mode",
        "reference_image", "reference_image_mask", "clip_vision_output"}
assert set(n) == want, set(n) ^ want
assert n["video_frame_offset"] == 0 and n["replacement_mode"] is False and n["previous_frame_count"] == 5
assert n["pose_video_mask"] == ["s5", 0] and n["reference_image_mask"] == ["s5", 1] and n["pose_video"] == ["8", 0]
assert g["s3"]["inputs"]["images"] == ["8", 0] and g["s4"]["inputs"]["images"] == ["6", 0], "the clip and the photo are both tracked"
assert set(g["s3"]["inputs"]) == {"images", "model", "detection_threshold", "max_objects", "detect_interval", "conditioning"}
assert g["s2"]["inputs"] == {"clip": ["s1", 1], "text": "human"} and g["s1"]["inputs"]["ckpt_name"] == B.SAM31
assert g["s5"]["inputs"] == {"driving_track_data": ["s3", 0], "ref_track_data": ["s4", 0], "object_indices": "",
                             "sort_by": "left_to_right", "replacement_mode": False}
assert g["21"]["inputs"]["sampler_name"] == "euler" and g["22"]["inputs"]["steps"] == 6 and g["23"]["inputs"]["cfg"] == 1.0
assert g["30"]["inputs"]["images"] == ["25", 0] and "26" not in g, "a first chunk keeps all its frames"

prev = {f"prev{i}": f"f{i}.png" for i in range(5)}
g2 = B.build_scail2(dict(base, plan="careful"), "mcp/x/w2", {"image": "p.png", "pose": "c.mp4", **prev})
assert "2b" not in g2 and g2["3"]["inputs"]["model"] == ["2", 0], "careful: no distillation LoRA"
assert g2["22"]["inputs"]["steps"] == 40 and g2["23"]["inputs"]["cfg"] == 5.0
n2 = g2["20"]["inputs"]
assert n2["video_frame_offset"] == 5, "the node takes the overlap off again and reads the chunk's clip from its start"
loads = [g2[f"p{i}"]["inputs"]["image"] for i in range(5)]
assert loads == [f"f{i}.png" for i in range(5)], "the five frames, oldest first"
assert n2["previous_frames"] == ["pb4", 0] and g2["pb1"]["inputs"] == {"image1": ["p0", 0], "image2": ["p1", 0]}
assert g2["pb4"]["inputs"] == {"image1": ["pb3", 0], "image2": ["p4", 0]}
assert g2["26"]["inputs"] == {"image": ["25", 0], "batch_index": 5, "length": 4096} and g2["30"]["inputs"]["images"] == ["26", 0]
g3 = B.build_scail2(base, "x", {"image": "p.png", "pose": "c.mp4", "prev0": "a.png"})
assert "previous_frames" not in g3["20"]["inputs"], "fewer than five frames are not a continuation"
for graph in (g, g2):
    for node in graph.values():
        for v in node["inputs"].values():
            assert not (isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and isinstance(v[1], int)) or v[0] in graph, v

# ---- what it needs, and the tool
assert S.BUILDERS["scail2"] is B.build_scail2 and S.RUN_TIMEOUTS["scail2"] >= 3 * 3600
assert R.SETS["scail2"] == [B.SCAIL_UNET, B.SCAIL_DPO, B.I2V_LORA, B.WAN_CLIP, B.CLIP_VISION, B.WAN_VAE, B.SAM31]
for f in R.SETS["scail2"]:
    assert f in R.SOURCES, f"{f} has no download source"
assert R.SOURCES[B.SCAIL_UNET][1:] == ("Comfy-Org/SCAIL-2", "diffusion_models/" + B.SCAIL_UNET)
assert "scail2" in R.needs("generate_dance_video", {"copier": "scail2", "music": "x"})["required"]
assert "wan_animate2" in R.needs("generate_dance_video", {"dance_video": "x"})["required"]
assert R.job_args("generate_dance_video", "dance_copy", {"copier": "scail2"})["copier"] == "scail2"
assert "copier" in S.ETA_KEYS
sig = lambda c: S._eta_signature({"tool": "generate_dance_video", "workflow": "dance_copy", "params": {"copier": c}})  # noqa: E731
assert sig("scail2") != sig(None), "SCAIL-2 runs are timed apart from Wan Animate 2 runs"
src = open(B.__file__).read()
assert 'copier: Literal["auto", "animate2", "scail2"] = "auto"' in src and 'params["width"] // 32 * 32' in src
assert '"scail2" if scail else "animate2"' in src and "frames[-SCAIL_OVERLAP:]" in src
print("check_5650_scail: all passed")

# ---- the copy runner with SCAIL-2, on a real clip, with a stand-in for the GPU step: which clip frames each chunk
# is given, which frames it is told to continue from, and that the joined video is the clip frame for frame
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402
from PIL import Image  # noqa: E402
import engines26 as E26  # noqa: E402

E26.IT_COLOR_ANCHOR = False
clip = Path(d) / "moves.mp4"
subprocess.run([S.FFMPEG, "-hide_banner", "-nostdin", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                "testsrc=s=64x96:r=16:d=11", "-pix_fmt", "yuv420p", str(clip)], check=True)
photo = Path(d) / "who.png"; Image.new("RGB", (64, 96), (90, 90, 90)).save(photo)
store = {"J": {"id": "J", "tool": "generate_dance_video", "workflow": "dance_copy", "status": "running", "library": "personal",
               "name": "t", "params": {"prompt": "x", "width": 64, "height": 96, "seconds": 10.0, "seed": 1, "smooth": False,
                                       "copier": "scail2", "plan": "quick", "keep_clip_audio": False,
                                       "inputs": {"image": str(photo), "dance": str(clip)}}}}
kids, done = [], {}


def fake_child(parent, spec):
    cid = f"C{len(kids)}"; kids.append(cid); store[cid] = dict(spec, id=cid, status="queued"); return cid


def fake_run(client, cid, label):
    c = store[cid]; p = c["params"]
    assert c["workflow"] == "scail2" and c["kind"] == "it_frames" and p["plan"] == "quick"
    k = kids.index(cid)
    listed = [ln.split("'")[1] for ln in (B._work("J") / f"pose{k:03d}.txt").read_text().splitlines() if ln.startswith("file")]
    assert len(listed) == p["length"], (k, len(listed), p["length"])
    prev = [p["inputs"].get(f"prev{i}") for i in range(5)]
    assert all(prev) == bool(k) and ("prev" not in p["inputs"]), (k, prev)
    if k:                                      # the frames to continue from are the last five made, oldest first,
        assert [Path(f).stem.split("__")[1] for f in prev] == [Path(f).stem for f in listed[:5]], (k, prev, listed[:5])   # = the chunk's first five
    out = []
    for f in listed[5 if k else 0:]:
        o = B._work("J") / f"out_{k}_{len(out):03d}__{Path(f).stem}.png"
        Image.new("RGB", (8, 8)).save(o); out.append(str(o))
    c.update(status="done", frames=out); return c


fin = {}
keep = (S._get, S._update, S.create_child, S.run_child, B._prep_photo, B._finish)
S._get = lambda j: store.get(j)
S._update = lambda j, **kw: store[j].update(kw)
S.create_child, S.run_child = fake_child, fake_run
B._prep_photo = lambda client, jid, p: p["inputs"]["image"]


def fake_finish(jid, job, src, notes, sound=None, sound_start=0.0, seconds=None, *a, **k):
    seq = (B._work(jid) / "frames.txt").read_text().splitlines()
    fin.update(notes=notes, seconds=seconds, stems=[ln.split("__")[1].split(".png")[0] for ln in seq if ln.startswith("file")])


B._finish = fake_finish
try:
    B.run_dance_copy(None, "J")
finally:
    S._get, S._update, S.create_child, S.run_child, B._prep_photo, B._finish = keep
assert len(kids) == 3 and [store[c]["params"]["length"] for c in kids] == [81, 81, 13], [store[c]["params"]["length"] for c in kids]
assert fin["stems"] == [f"{i:06d}" for i in range(1, 161)], "160 frames, each clip frame once and in order"
assert abs(fin["seconds"] - 10.0) < 1e-6 and "SCAIL-2 (quick): 3 chunk(s)" in fin["notes"][0] and "SAM 3.1" in fin["notes"][0]
print("check_5650_scail: the runner passed")
