"""5.59.0: start-picture extension checked and retried; automatic Retake repair of a faulty stretch at the best level;
DFR for text to video; colour matching of film and music-video shots to their keyframes; the face and hand detail
pass and the SeedVR2 x2 copy for big best-level pictures."""
import json, os, subprocess, sys, tempfile
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
tmp = Path(tempfile.mkdtemp(prefix="mg559_"))
os.environ.update(STATE_DIR=str(tmp / "state"), OUTPUT_ROOT=str(tmp / "out"), WORKFLOW_DIR=str(REPO / "mcp" / "workflows"))
(tmp / "state" / "jobs").mkdir(parents=True)
(tmp / "out").mkdir()
sys.path.insert(0, str(REPO / "mcp" / "build"))
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import server as S  # noqa: E402
import engines29 as E  # noqa: E402
import gameassets as GA  # noqa: E402
import quality as Q  # noqa: E402
import colormatch as CM  # noqa: E402
import detail as D  # noqa: E402

ok = 0


def check(c, msg):
    global ok
    assert c, msg
    ok += 1


def ff(*a):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *a], check=True)


S.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
S._jobs["e1"] = {"id": "e1", "tool": "generate_video", "status": "running", "notes": [], "params": {}}

# ---- 1. the start picture's widening is checked and painted again
src = tmp / "sq.png"
Image.new("RGB", (512, 512), (90, 120, 160)).save(src)
asks, steps = [], []


def fake_step(client, jid, key, builder, params, inputs, kind="images", suffix=".png"):
    steps.append((key, params))
    out = tmp / f"{key}{suffix}"
    Image.open(inputs["image"]).save(out) if suffix == ".png" else None
    return out


GA._comfy_step = fake_step
verdicts = iter([{"clean": False, "problem": "a second teal sleeve on the right"}, {"clean": True, "problem": ""}])
S._vision_ask = lambda: (lambda system, content, n: asks.append(system) or next(verdicts))
out = S.fit_picture(None, "e1", str(src), 1280, 704, "the woman in the teal blazer waves", 5)
check(out and out.endswith("_extended1.png") and len(steps) == 2, f"a flawed widening is painted again: {out} {steps}")
check("teal blazer" not in steps[0][1]["prompt"] and "no people" in steps[0][1]["prompt"],
      "the widening prompt asks for background only, without the video prompt")
check(steps[1][1]["seed"] == steps[0][1]["seed"] + 101, "the second try has a new seed")
check(any("on try 2" in n and "teal sleeve" in n for n in S._get("e1")["notes"]), S._get("e1")["notes"])
steps.clear()
S._vision_ask = lambda: (lambda system, content, n: {"clean": False, "problem": "an extra arm"})
check(S.fit_picture(None, "e1", str(src), 1280, 704, "", 5) is None and len(steps) == S.EXTEND_TRIES,
      "three flawed widenings: the picture is only cropped")
check("cropped" in S._get("e1")["notes"][-1], S._get("e1")["notes"][-1])
steps.clear()
S._vision_ask = lambda: None
check(S.fit_picture(None, "e1", str(src), 1280, 704, "", 5) and len(steps) == 1, "no judge: the first widening is kept")
view = Q.extension_view(tmp / "extend_start.png" if (tmp / "extend_start.png").exists() else src, (100, 0, 400, 512))
check(np.asarray(view)[256, 100][0] > 200 and np.asarray(view)[256, 100][1] < 60, "the original area is framed in red")

# ---- 2. the flaw finder and the repair
fr = []
for k in range(4):
    f = tmp / f"fr{k}.jpg"
    Image.new("RGB", (160, 90), (k * 40, 50, 50)).save(f)
    fr.append(f)
bad = lambda system, content, n: {"flaw": "true", "severity": 7, "start": 2.0, "end": 2.6, "what": "the hand smears"}
minor = lambda system, content, n: {"flaw": True, "severity": 3, "start": 1, "end": 2, "what": "slightly soft"}
check(Q.find_flaw(fr, [0.5, 1.5, 2.5, 3.5], "a fox waves", bad) == {"start": 2.0, "end": 2.6, "what": "the hand smears",
                                                                   "severity": 7.0}, "an obvious fault is named")
check(Q.find_flaw(fr, [0.5, 1.5, 2.5, 3.5], "x", minor) is None and Q.find_flaw(fr, [0.5], "x", None) is None,
      "a small fault, or no judge: no repair")

clip_dir = S.OUTPUT_ROOT / S.COMFY_OUTPUT_SUBDIR / "mcp" / "r1"
clip_dir.mkdir(parents=True)
clip = clip_dir / "video_00001_.mp4"
ff("-f", "lavfi", "-i", "testsrc2=s=320x192:d=4:r=24", "-f", "lavfi", "-i", "sine=d=4", "-shortest", "-c:v", "libx264",
   "-preset", "ultrafast", "-c:a", "aac", str(clip))
fixed = tmp / "fixed.mp4"
ff("-f", "lavfi", "-i", "color=red:s=320x192:d=4:r=24", "-f", "lavfi", "-i", "sine=d=4", "-shortest", "-c:v", "libx264",
   "-preset", "ultrafast", "-c:a", "aac", str(fixed))
entry = {"outputs": {"9": {"images": [{"filename": clip.name, "subfolder": "mcp/r1", "type": "output"}]}}}
job = {"id": "r1", "tool": "generate_video", "params": {"engine": "ltx2.5", "mode": "t2v", "duration": 4, "seed": 3,
                                                         "prompt": "a fox waves", "quality_level": "best"}}
S._jobs["r1"] = dict(job, status="running", notes=[])
E.nodes_ready = lambda *n: []
ran = []
GA._comfy_step = lambda client, jid, key, builder, params, inputs, kind="images", suffix=".png": ran.append(
    (key, builder, params)) or fixed
answers = iter([bad(0, 0, 0), {"better": "right", "why": "the hand is whole"},       # 5.61.2: asked both
                {"better": "left", "why": "the hand is whole"}])                     # ways round
S._vision_ask = lambda: (lambda system, content, n: next(answers))
alts, rep = S._repair_video(None, "r1", job, entry, [], {"level": "best", "candidates": 2})
check(ran and ran[0][1] is E.build_retake and ran[0][2]["mode"] == "video_only"
      and abs(ran[0][2]["start"] - 1.7) < 0.01 and abs(ran[0][2]["end"] - 2.9) < 0.01,
      f"Retake renders the named stretch (padded 0.3 s), keeping the sound: {ran[0][2] if ran else None}")
check(rep["repair"]["kept"] and alts and alts[0]["filename"].endswith("_before_repair.mp4"),
      "the repaired clip is kept and the clip before it is an alternate")
check(S._probe(clip)["duration"] > 3 and (clip_dir / "video_00001__before_repair.mp4").is_file(),
      "the winner file now holds the repaired clip")
check(any("Repaired 1.7-2.9 s" in n for n in S._get("r1")["notes"]), S._get("r1")["notes"])
answers = iter([bad(0, 0, 0), {"better": "left", "why": "the original reads better"},
                {"better": "right", "why": "the original reads better"}])
alts, rep = S._repair_video(None, "r1", dict(job), entry, [], None)
check(rep["repair"]["kept"] is False and rep["repair"]["verdict"] == "before" and len(alts) == 1
      and alts[0]["filename"].endswith("_repair_try.mp4"),
      ("the judge prefers the original: the clip stays, the attempt is kept as an alternate", rep, alts))
check(any("judge preferred the original" in n for n in S._get("r1")["notes"]), S._get("r1")["notes"])
check(S._repair_video(None, "r1", dict(job, params=dict(job["params"], quality_level="standard")), entry, [], None)
      == ([], None), "standard level: no repair")
check(not S._repair_wanted(dict(job, params=dict(job["params"], mode="ia2v"))), "lip-sync clips are not repaired")
i2v = dict(job, params=dict(job["params"], mode="i2v"))
answers = iter([{"flaw": True, "severity": 8, "start": 0.0, "end": 0.2, "what": "a flicker"}])
alts, rep = S._repair_video(None, "r1", i2v, entry, [], None)
check(rep["repair"].get("skipped"), "a fault inside the first half second of an image-to-video clip is left alone")

# ---- 5.61.1: the frame-jump scan notes a flash frame and puts it in front of the judge
flash = clip_dir / "video_00001_.mp4"
ff("-f", "lavfi", "-i", "testsrc2=s=320x192:d=4:r=24", "-f", "lavfi", "-i", "sine=d=4", "-shortest", "-vf",
   "drawbox=enable='eq(n,48)':x=0:y=0:w=iw:h=ih:color=white@1:t=fill", "-c:v", "libx264", "-preset", "ultrafast",
   "-c:a", "aac", str(flash))
jm = Q.frame_jumps(flash)
check(jm and abs(jm[0]["t"] - 2.0) < 0.1 and jm[0]["snap_back"], ("the flash frame is found", jm))
seen_times = []
real_find = Q.find_flaw
Q.find_flaw = lambda frames, times, *a, **k: seen_times.extend(times) or None
S._jobs["r1"]["notes"] = []
alts, rep = S._repair_video(None, "r1", dict(job), entry, [], None)
Q.find_flaw = real_find
check(rep.get("jumps") and any(abs(t - jm[0]["t"]) < 0.01 for t in seen_times), ("the judge sees the jump", seen_times))
check(any("frame jump" in n for n in S._get("r1")["notes"]) and any("none found" in n for n in S._get("r1")["notes"]),
      S._get("r1")["notes"])

# ---- 3. DFR text to video
S._available_models = lambda folder: {"loras": [E.DFR_LORA], "latent_upscale_models": [E.DFR_SPATIAL, E.DFR_TEMPORAL],
                                      "diffusion_models": [E.LTX25_UNET], "text_encoders": [E.LTX25_TE]}.get(folder, [])
g = S.build_ltx25({"dfr": True, "engine": "ltx2.5", "prompt": "a lighthouse at dusk", "duration": 5, "fps": 24,
                   "seed": 1, "resolution": "720p"}, "x", {"blank": "blank.png"})
check(g["5767"]["inputs"]["value"] is True and g["1"]["inputs"]["image"] == "blank.png", "text to video: switch on, blank")
g = E.build_ltx25_dfr({"prompt": "p", "duration": 5, "fps": 24, "seed": 1}, "x", {"image": "pic.png"})
check(g["5767"]["inputs"]["value"] is False, "image to video: switch off")
check(E.dfr_wanted({"mode": "t2v", "engine": "ltx2.5", "duration": 5}, "best", False), "best text to video wants DFR")

# ---- 4. colour matching
kf = tmp / "kf.png"
Image.new("RGB", (320, 192), (120, 110, 100)).save(kf)
warm = tmp / "warm.mp4"
ff("-f", "lavfi", "-i", "color=0x9a6e50:s=320x192:d=2:r=24", "-c:v", "libx264", "-preset", "ultrafast", str(warm))
before = CM._stats(CM._frames(warm))[0]
c = CM.match_clip(warm, kf)
after = CM._stats(CM._frames(warm))[0]
check(c and c["drift"] > CM.MIN_DRIFT, f"a warm clip is graded: {c}")
target = np.array([120, 110, 100])
check(np.abs(after - target).mean() < np.abs(before - target).mean() * 0.7,
      f"the clip moved toward the keyframe: {before} -> {after}")
same = tmp / "same.mp4"
ff("-f", "lavfi", "-i", "color=0x786e64:s=320x192:d=2:r=24", "-c:v", "libx264", "-preset", "ultrafast", str(same))
check(CM.match_clip(same, kf) is None, "a clip that already matches is left alone")
check("lutrgb=r='clip(val*1.1000+2.00,0,255)'" in CM.lut_filter({"gain": [1.1, 1, 1], "offset": [2, 0, 0]}), "filter text")

# ---- 5. the detail pass and the x2 copy
check(D.detect_faces(kf) == [], "no face in a flat picture")
check(D.crop_box((100, 100, 50, 60), 400, 300, 1.8) == (71, 76, 179, 184), D.crop_box((100, 100, 50, 60), 400, 300, 1.8))
pic_dir = S.OUTPUT_ROOT / S.COMFY_OUTPUT_SUBDIR / "mcp" / "d1"
pic_dir.mkdir(parents=True)
pic = pic_dir / "image_00001_.png"
Image.new("RGB", (512, 512), (200, 180, 160)).save(pic)
ientry = {"outputs": {"9": {"images": [{"filename": pic.name, "subfolder": "mcp/d1", "type": "output"}]}}}
ijob = {"id": "d1", "tool": "generate_image", "workflow": "klein_t2i",
        "params": {"prompt": "a portrait", "seed": 2, "quality_level": "best", "megapixels": 2.0}}
S._jobs["d1"] = dict(ijob, status="running", notes=[])
D.regions = lambda path, ask: [("face", (100, 100, 300, 300)), ("hand", (300, 300, 420, 420))]


def paint(client, jid, key, builder, params, inputs, kind="images", suffix=".png"):
    ran.append((key, builder, params))
    out = tmp / f"{key}.png"
    Image.new("RGB", Image.open(inputs["image"]).size, (20, 200, 20)).save(out)
    return out


ran.clear()
GA._comfy_step = paint
import itertools  # noqa: E402
flip = itertools.cycle([{"better": "right"}, {"better": "left"}])        # 5.61.2: the after side, both ways round
S._vision_ask = lambda: (lambda system, content, n: next(flip))
alts, rep = S._detail_image(None, "d1", ijob, ientry, [], {"level": "best", "candidates": 4})
check([r[2]["denoise"] for r in ran] == [D.DENOISE["face"], D.DENOISE["hand"]] and ran[0][1] is GA.build_klein_inpaint,
      f"one light Klein repaint per region: {[r[2] for r in ran]}")
px = np.asarray(Image.open(pic))
check(px[200, 200][1] > 150 and tuple(px[10, 10]) == (200, 180, 160), "the regions are blended back, the rest untouched")
check(rep["detail"]["kept"] and alts[0]["filename"].endswith("_before_detail.png"), rep)
Image.new("RGB", (512, 512), (200, 180, 160)).save(pic)
flip = itertools.cycle([{"better": "left"}, {"better": "right"}])
S._vision_ask = lambda: (lambda system, content, n: next(flip))
alts, rep = S._detail_image(None, "d1", ijob, ientry, [], None)
check(not rep["detail"]["kept"] and tuple(np.asarray(Image.open(pic))[200, 200]) == (200, 180, 160),
      "the judge prefers the original: the picture is unchanged")
S._vision_ask = lambda: (lambda system, content, n: {"better": "right"})
alts, rep = S._detail_image(None, "d1", ijob, ientry, [], None)
check(not rep["detail"]["kept"], "a judge that always says right (side bias) does not get the touch-up kept")
check(rep["detail"]["verdict"] == "undecided" and any("could not tell" in n for n in S._get("d1")["notes"]),
      "5.61.3: a split is noted as undecided, not as a preference")
check(S._detail_image(None, "d1", dict(ijob, params=dict(ijob["params"], cutout=True)), ientry, [], None) == ([], None),
      "cut-out pictures are not touched up")
ran.clear()
ex = S._hires_image(None, "d1", ijob, ientry)
check(ex and ran[0][1] is S.build_seedvr2 and ran[0][2]["scale"] == 2, f"a 2 MP best picture gets a x2 copy: {ex}")
check(any("1024x1024 copy upscaled 2x" in n for n in S._jobs["d1"].get("notes") or []), "the copy is noted on the job")
check(S._hires_image(None, "d1", dict(ijob, params=dict(ijob["params"], megapixels=1.0)), ientry) is None,
      "1 MP: no x2 copy")
S._jobs["d1"]["name"] = "portrait"
S._jobs["d1"]["library"] = "personal"
S._jobs["d1"]["model"] = "test"
S._jobs["d1"]["created"] = "2026-12-19T00:00:00+00:00"
S.finish_image("d1", ientry, extras=ex)
f = S._get("d1")["files"]
check("hires" in f and S._url_to_path(f["hires"]).name == "portrait_d1_hires.png", f)
print(f"check_559: {ok} checks passed")

# ---- 5.61.2: pairwise judgements asked both ways round
seq = iter([{"better": "right"}, {"better": "left"}])
check(Q.both_orders(lambda sw: next(seq))[0] == "b", "B wins both ways round")
seq = iter([{"better": "right"}, {"better": "right"}])
check(Q.both_orders(lambda sw: next(seq))[0] is None, "a side-biased judge (always right) decides nothing")
calls = []
check(Q.both_orders(lambda sw: calls.append(sw) or {"better": "same"}) == (None, "") and calls == [False],
      "a tie is not asked again")
fr2 = [tmp / "fr0.jpg"]
Image.new("RGB", (64, 36), (10, 10, 10)).save(fr2[0])
check(Q.compare_clips(fr2, fr2, "x", lambda s, c, n: {"better": "right"}) == "undecided",
      "a repair is not kept on a right-leaning judge's word alone")
Q.BIAS_FILE = tmp / "order.json"
seq = iter([{"better": "right"}, {"better": "right"}, {"better": "left"}, {"better": "right"}])
Q.both_orders(lambda sw: next(seq), "video repair")
Q.both_orders(lambda sw: next(seq), "video repair")
import json as _json  # noqa: E402
rowv = _json.loads((tmp / "order.json").read_text())["video repair"]
check(rowv["split"] == 1 and rowv["agree"] == 1, ("the split rate is logged per kind", rowv))
Q.BIAS_FILE = None
print("check_559 (5.61.2 additions) ok")
