"""5.63.0 media audit: output-quality fixes, checked offline with ffmpeg on tiny synthetic clips.
  M-01 LongCat videos get the full-quality narration back (generate_video and the presenter)
  M-02 colour match offset; M-03 BT.601 clips converted and every re-encode tagged
  M-04 / M-07 / M-17 lossless work files, one lossy picture encode, sound-only changes copy the picture
  M-05 timeline rate from the clips; M-06 a kept repair is spliced in; M-08 / M-16 upscale join and RelayVSR sizes
  M-12 / M-13 dub takes and two-pass levelling; M-14 branding loudness; L-03, L-08
d=$(mktemp -d); STATE_DIR=$d/st OUTPUT_ROOT=$d/out python3 mcp/tests/check_5630_media.py"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "build"))
os.environ.setdefault("WORKFLOW_DIR", str(HERE.parent / "workflows"))
tmp = Path(tempfile.mkdtemp())
os.environ.setdefault("STATE_DIR", str(tmp / "state"))
os.environ.setdefault("OUTPUT_ROOT", str(tmp / "out"))
os.environ.setdefault("UPLOAD_DIR", str(tmp / "up"))
import numpy as np            # noqa: E402
from PIL import Image         # noqa: E402
import server as S            # noqa: E402
import studio                 # noqa: E402
import colormatch             # noqa: E402
import engines27 as E27       # noqa: E402
import engines29 as E29       # noqa: E402
import gameassets as GA       # noqa: E402
import reuse                  # noqa: E402
import story                  # noqa: E402
import finish                 # noqa: E402

S.install_check_off = lambda: True
S.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
S._job_file("x").parent.mkdir(parents=True, exist_ok=True)
W = tmp / "w"
W.mkdir()
TAGS = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]


def ff(*a):
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", *a], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]


def streams(path) -> dict:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "stream=codec_type,codec_name,profile,width,height,pix_fmt,color_space,color_primaries,"
                        "color_transfer,color_range,r_frame_rate,sample_rate,channels", "-of", "json", str(path)],
                       capture_output=True, text=True)
    out = {}
    for s in json.loads(r.stdout)["streams"]:
        out.setdefault(s["codec_type"], s)
    return out


def tagged709(path) -> bool:
    v = streams(path)["video"]
    return (v.get("color_space"), v.get("color_primaries"), v.get("color_transfer"), v.get("color_range"),
            v.get("pix_fmt")) == ("bt709", "bt709", "bt709", "tv", "yuv420p")


def rgb(path, x, y, t=0.2) -> tuple:
    """One pixel of a frame, read the way a player reads the file (its tags; BT.709 for HD without tags)."""
    v = streams(path)["video"]
    m = {"bt709": "bt709", "smpte170m": "bt601", "bt470bg": "bt601"}.get(v.get("color_space") or "", "bt709")
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", str(path), "-frames:v", "1", "-vf",
                        f"scale=in_color_matrix={m},format=rgb24,crop=2:2:{x}:{y}", "-f", "rawvideo", "-"],
                       capture_output=True)
    return tuple(r.stdout[:3])


def pcm(path, rate=8000, seconds=None):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), *(["-t", str(seconds)] if seconds else []), "-vn",
                        "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"], capture_output=True)
    return np.frombuffer(r.stdout, np.float32)


def band_energy(path, lo, hi, rate=48000) -> float:
    """Share of a file's sound energy between lo and hi Hz (read at 48 kHz)."""
    x = pcm(path, rate)
    sp = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / rate)
    return float(sp[(f >= lo) & (f < hi)].sum() / (sp.sum() + 1e-12))


def near(a, b, tol=8) -> bool:
    return all(abs(int(x) - int(y)) <= tol for x, y in zip(a, b))


def job(jid, **kw):
    rec = {"id": jid, "status": "running", "library": "personal", "name": "t", "notes": [], "files": {},
           "kind": "video", "model": "x", "created": S.now(), "params": {}}
    rec.update(kw)
    S._jobs[jid] = rec
    return rec


spy_calls = []
_real_ok = S._ffmpeg_ok


def _spy(*a, **k):
    spy_calls.append((k.get("what"), list(a)))
    return _real_ok(*a, **k)


S._ffmpeg_ok = _spy


def lossy_video(calls) -> list:
    """The steps that encoded a picture with loss (libx264 without qp 0)."""
    return [w for w, a in calls if "libx264" in a and not ("-qp" in a and a[a.index("-qp") + 1] == "0")]


def aac_encodes(calls) -> list:
    return [w for w, a in calls if "aac" in a]


# ------------------------------------------------------------------ fixtures
bars = Image.new("RGB", (832, 480), (40, 180, 60))
bars.paste((200, 40, 40), (416, 0, 832, 480))
bars.save(W / "bars.png")
# an SD clip the way the server made them from PNG frames: ffmpeg's BT.601, no tags, 25 fps, a 440 Hz tone
ff("-loop", "1", "-framerate", "25", "-t", "2", "-i", str(W / "bars.png"), "-f", "lavfi", "-t", "2", "-i",
   "sine=frequency=440:sample_rate=48000", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "12", "-c:a", "aac",
   "-shortest", str(W / "sd601.mp4"))
ff("-f", "lavfi", "-t", "2", "-i", "testsrc2=s=1280x720:r=24", "-f", "lavfi", "-t", "2", "-i",
   "sine=frequency=880:sample_rate=48000", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16",
   *TAGS, "-c:a", "aac", "-shortest", str(W / "hd709.mp4"))
# narration: 48 kHz noise (so its place in time is unmistakable) with a tone at 11 kHz, which a 16 kHz copy cannot hold
ff("-f", "lavfi", "-t", "6", "-i", "anoisesrc=color=pink:seed=3:sample_rate=48000:amplitude=0.4", "-f", "lavfi", "-t", "6",
   "-i", "aevalsrc=0.15*sin(2*PI*11000*t):s=48000", "-filter_complex", "[0:a][1:a]amix=inputs=2:normalize=0",
   "-ac", "1", "-c:a", "flac", str(W / "narration.flac"))
TOP = band_energy(W / "narration.flac", 9000, 13000)
assert TOP > 0.05, TOP


def where(clip, whole, seconds=2.0, rate=8000) -> tuple:
    """(seconds into `whole` at which the start of `clip` sits, correlation there)."""
    x, y = pcm(clip, rate, seconds), pcm(whole, rate)
    corr = np.correlate(y, x, "valid")
    lag = int(np.argmax(corr))
    seg = y[lag:lag + len(x)]
    return lag / rate, float(np.corrcoef(x, seg)[0, 1])

# ------------------------------------------------------------------ M-02 colour match
rng = np.random.default_rng(1)
ref = np.clip(rng.normal(120, 50, (64, 64, 3)), 0, 255)
flat = np.clip(120 + (ref - 120) * 0.7, 0, 255)                # the keyframe's mean, less contrast
c = colormatch.plan([flat.astype(np.uint8)], ref.astype(np.uint8))
graded = flat * np.array(c["gain"]) + np.array(c["offset"])
assert abs(graded.mean() - 120) < 1.5, graded.mean()           # was 128.5: pushed brighter than the ungraded clip
lifted = np.clip(130 + (ref - 120) * 0.87, 0, 255)             # the documented case: lifted and flatter
c = colormatch.plan([lifted.astype(np.uint8)], ref.astype(np.uint8))
g2 = (lifted * np.array(c["gain"]) + np.array(c["offset"])).mean()
assert 120 < g2 < 127 and abs(g2 - 124) < 1.5, g2              # (1-s)*130 + s*120 = 124; was 131.8
# a graded clip moves toward its reference, and the grade costs no encode of its own in a timeline
blocks = np.clip(rng.normal(120, 40, (15, 26, 1)) + np.array([10, 0, -10]), 20, 215).astype(np.uint8)   # a mild tint
kf_img = Image.fromarray(blocks).resize((832, 480), Image.NEAREST)
kf_img.save(W / "kf.png")
Image.fromarray(np.clip(np.asarray(kf_img).astype(int) + 20, 0, 255).astype(np.uint8)).save(W / "drift.png")
ff("-loop", "1", "-framerate", "24", "-t", "1", "-i", str(W / "drift.png"), "-pix_fmt", "yuv420p", "-c:v", "libx264",
   "-crf", "12", str(W / "drift.mp4"))


def mean_rgb(path, t=0.2):
    v = streams(path)["video"]
    m = {"bt709": "bt709", "smpte170m": "bt601"}.get(v.get("color_space") or "", "bt601" if v["height"] < 720 else "bt709")
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", str(path), "-frames:v", "1", "-vf",
                        f"scale=in_color_matrix={m},format=rgb24", "-f", "rawvideo", "-"], capture_output=True)
    return np.frombuffer(r.stdout, np.uint8).reshape(-1, 3).mean(0)


kf_mean = np.asarray(kf_img).reshape(-1, 3).mean(0)
before = mean_rgb(W / "drift.mp4")
assert np.abs(before - kf_mean - 20).max() < 2.5, (before, kf_mean)    # (ffmpeg's RGB/YUV round trip costs 1-2 levels)
corr = colormatch.plan_clip(W / "drift.mp4", W / "kf.png")
assert corr and all(o < -5 for o in corr["offset"]), corr
shutil.copyfile(W / "drift.mp4", W / "drift_g.mp4")
assert colormatch.match_clip(W / "drift_g.mp4", W / "kf.png")
after = mean_rgb(W / "drift_g.mp4")
assert tagged709(W / "drift_g.mp4")
gone = before - after                                                    # strength 0.6: 60 % of the drift is taken off
assert gone.min() > 9 and gone.max() < 14.5 and (after - kf_mean).min() > 3, (gone, after - kf_mean)
print("  M-02 colour match: offset right, a graded clip moves toward its keyframe, tagged BT.709")

# ------------------------------------------------------------------ M-03 colour: BT.601 in, BT.709 out, tagged
ci = studio.color_info(W / "sd601.mp4")
assert ci["matrix"] == "bt601" and not ci["tagged"] and ci["codec"] == "h264", ci
pre, tags = studio.to709(W / "sd601.mp4")
assert "in_color_matrix=bt601" in pre and "out_color_matrix=bt709" in pre and tags == studio.TAG709
assert studio.to709(W / "hd709.mp4") == ("", studio.TAG709)
assert "-color_range" in studio.TAG709 and studio.TAG601[1] == "smpte170m"
work = W / "tl"
work.mkdir()
tl = {"size": "hd", "fps": 25, "overlays": [], "texts": [], "audio": [], "keep_clip_audio": True, "loudness": "youtube",
      "clips": [{"src": str(W / "sd601.mp4"), "kind": "video", "duration": 2.0, "fit": "cover", "volume": 1.0},
                {"src": str(W / "hd709.mp4"), "kind": "video", "duration": 2.0, "fit": "cover", "volume": 0.5,
                 "transition": "cut"}]}
spy_calls.clear()
r1 = studio.render_timeline(tl, W / "edit.mp4", work)
first = list(spy_calls)
assert tagged709(W / "edit.mp4"), streams(W / "edit.mp4")["video"]
# the SD clip's green and red survive the trip into HD (as BT.709 they read (28,158,56) and (212,54,36) before)
assert near(rgb(W / "edit.mp4", 100, 100), (40, 180, 60)) and near(rgb(W / "edit.mp4", 1000, 100), (200, 40, 40)), \
    (rgb(W / "edit.mp4", 100, 100), rgb(W / "edit.mp4", 1000, 100))
print("  M-03 timeline: an untagged SD clip is converted to BT.709, the edit is tagged")

# ------------------------------------------------------------------ M-04 / M-17: one lossy generation
assert lossy_video(first) == ["final render"], lossy_video(first)             # was: clip 1, clip 2, joining, final
assert aac_encodes(first) == ["final sound"], aac_encodes(first)              # was AAC in every segment and the join
assert streams(work / "seg000.mkv")["audio"]["codec_name"] == "pcm_s24le"
assert streams(work / "joined.mkv")["video"]["profile"] == "High 4:4:4 Predictive"        # lossless
a = streams(W / "edit.mp4")
assert a["video"]["profile"] == "High" and a["audio"]["codec_name"] == "aac" and a["audio"]["sample_rate"] == "48000"
# M-05: a clip at another rate is named, not fitted in silence
assert r1["fps"] == 25 and any("24 fps" in n and "fitted" in n for n in r1["notes"]), r1["notes"]
# ------------------------------------------------------------------ M-07: a sound-only change copies the picture
tl["clips"][1]["volume"] = 0.0
tl["audio"] = [{"src": str(W / "narration.flac"), "role": "voice", "start": 0, "volume": 1.0}]
spy_calls.clear()
studio.render_timeline(tl, W / "edit2.mp4", work)
second = [w for w, _ in spy_calls]
assert not lossy_video(spy_calls) and not any(w and (w.startswith("clip ") or w == "joining clips") for w in second), second
assert band_energy(W / "edit2.mp4", 800, 960) < 0.01 < band_energy(W / "edit.mp4", 800, 960)   # clip 2's 880 Hz is muted
assert tagged709(W / "edit2.mp4")
# a picture change does render again
tl["clips"][1]["duration"] = 1.5
spy_calls.clear()
studio.render_timeline(tl, W / "edit3.mp4", work)
assert "clip 2" in [w for w, _ in spy_calls] and "clip 1" not in [w for w, _ in spy_calls]
# master: the picture stays lossless for the caller's burn-in; deliver() makes the one lossy encode
tl["master"] = True
spy_calls.clear()
studio.render_timeline(tl, W / "master.mp4", work)
assert not lossy_video(spy_calls) and str(W / "master.mp4") in studio.MASTERS
assert streams(W / "master.mp4")["video"]["profile"] == "High 4:4:4 Predictive"
spy_calls.clear()
studio.deliver(W / "master.mp4", W / "delivered.mp4")
assert lossy_video(spy_calls) == ["final encode"] and not aac_encodes(spy_calls)
assert tagged709(W / "delivered.mp4") and streams(W / "delivered.mp4")["video"]["profile"] == "High"
assert not (W / "master.mp4").exists() and str(W / "master.mp4") not in studio.MASTERS
shutil.copyfile(W / "edit.mp4", W / "plain.mp4")
studio.deliver(W / "plain.mp4", W / "moved.mp4")               # anything else is only moved
assert (W / "moved.mp4").is_file() and not (W / "plain.mp4").exists()
# L-03: the first clip's transition is a fade-in from black
tl2 = dict(tl, master=False, audio=[], clips=[dict(tl["clips"][0], transition="fadeblack", transition_seconds=0.4)])
studio.render_timeline(tl2, W / "fade.mp4", W / "tl")
assert max(rgb(W / "fade.mp4", 100, 100, t=0.0)) < 12 and near(rgb(W / "fade.mp4", 100, 100, t=1.0), (40, 180, 60))
shutil.rmtree(work)
print("  M-04/M-07/M-17 timeline: lossless work files, one lossy picture encode, one AAC encode, sound-only changes "
      "copy the picture; L-03 opening fade")

# M-17: the peak correction is made from the uncompressed mix, not by decoding the AAC
ff("-f", "lavfi", "-t", "2", "-i", "testsrc2=s=320x192:r=24", "-f", "lavfi", "-t", "2", "-i",
   "aevalsrc=0.98*sin(2*PI*1000*t)|0.98*sin(2*PI*1000*t):s=48000", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-c:a",
   "pcm_s24le", str(W / "mix.mkv"))
ff("-i", str(W / "mix.mkv"), "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", str(W / "hot.mp4"))
assert studio._true_peak(W / "hot.mp4") > -1.0
spy_calls.clear()
studio._peak_guard(W / "hot.mp4", "peak test", W / "mix.mkv", "volume=1.0")
assert spy_calls and str(W / "mix.mkv") in spy_calls[0][1] and str(W / "hot.mp4") not in spy_calls[0][1][:2]
assert studio._true_peak(W / "hot.mp4") <= -1.0
print("  M-17 peak guard: encoded again from the uncompressed mix")

# ------------------------------------------------------------------ M-03: the other re-encodes are tagged too
S._normalize_clip(str(W / "sd601.mp4"), W / "norm.mp4", 1280, 720, 24, frames=24, keep_audio=False)
assert tagged709(W / "norm.mp4") and near(rgb(W / "norm.mp4", 100, 100), (40, 180, 60))
S._normalize_clip(str(W / "drift.mp4"), W / "norm_g.mp4", 832, 480, 24, frames=12, keep_audio=False, grade=corr)
assert np.abs(mean_rgb(W / "norm_g.mp4") - after).max() < 2.5                # the grade inside the normalise encode
spy_calls.clear()
S._normalize_clip(str(W / "sd601.mp4"), W / "norm.mkv", 832, 480, 25, keep_audio=True, lossless=True)
assert not lossy_video(spy_calls) and streams(W / "norm.mkv")["audio"]["codec_name"] == "pcm_s24le"
# a clip made from PNG frames says it is BT.601 (TAG601) and is then converted whatever its size
ff("-loop", "1", "-framerate", "25", "-t", "1", "-i", str(W / "bars.png"), "-vf", "scale=1248:720", "-pix_fmt", "yuv420p",
   "-c:v", "libx264", "-crf", "12", *studio.TAG601, str(W / "it720.mp4"))
assert studio.color_info(W / "it720.mp4")["matrix"] == "bt601" and "bt601" in studio.to709(W / "it720.mp4")[0]
# stream copies of an untagged H.264 clip get their tags written in, without re-encoding
t = studio.copy_tags(W / "sd601.mp4")
assert t and "matrix_coefficients=6" in t[1] and studio.copy_tags(W / "hd709.mp4") == []
ff("-i", str(W / "sd601.mp4"), "-c", "copy", *t, str(W / "sd_tagged.mp4"))
assert streams(W / "sd_tagged.mp4")["video"]["color_space"] == "smpte170m"
assert studio.keep_tags(W / "hd709.mp4")[:2] == ["-colorspace", "bt709"] and studio.keep_tags(W / "sd601.mp4") == []
print("  M-03 normalise, grade, TAG601, copy_tags, keep_tags")

# captions burned into an untagged SD clip: converted and tagged, the sound copied (skipped without libass)
if "ass" in subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True).stdout:
    words = [{"w": "hello", "s": 0.2, "e": 0.8, "br": True}, {"w": "there", "s": 0.8, "e": 1.4}]
    spy_calls.clear()
    paths = studio.burn_captions(str(W / "sd601.mp4"), words, W / "capt", "clean")
    assert tagged709(paths["mp4"]) and near(rgb(paths["mp4"], 100, 100), (40, 180, 60)), streams(paths["mp4"])["video"]
    assert not aac_encodes(spy_calls) and paths["srt"].is_file()
    print("  M-03 captions: an untagged SD clip is converted to BT.709 and tagged")

# ------------------------------------------------------------------ M-01 LongCat: the narration goes back on
calls = {}
S._media = lambda refv, kind, label: str(refv)
S._seed = lambda s: 7
E29.longcat_unet = lambda: E29.LONGCAT_VARIANTS["w6a8"]
S.submit = lambda **kw: calls.update(kw) or "queued"
E29.longcat_submit("talks", "personal", str(W / "bars.png"), str(W / "narration.flac"), 1.0, 4.0, "480p", 7, "talk")
lp = calls["params"]
assert lp["restore_audio"] and lp["audio_source"] == str(W / "narration.flac") and lp["audio_start"] == 1.0
drive = streams(lp["inputs"]["audio"])["audio"]
assert drive["sample_rate"] == "16000" and drive["channels"] == 1               # the drive copy is unchanged
# what ComfyUI's LongCat node saves: the picture with the 16 kHz mono drive as its sound
out_dir = S.OUTPUT_ROOT / S.COMFY_OUTPUT_SUBDIR / "mcp" / "lc1"
out_dir.mkdir(parents=True)
ff("-f", "lavfi", "-t", "4", "-i", "testsrc2=s=832x480:r=25", "-i", lp["inputs"]["audio"], "-pix_fmt", "yuv420p",
   "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-c:a", "aac", "-shortest", str(out_dir / "video_00001_.mp4"))
shutil.copyfile(out_dir / "video_00001_.mp4", W / "longcat_raw.mp4")
assert streams(W / "longcat_raw.mp4")["audio"]["sample_rate"] == "16000"
job("lc1lc1lc1lc1", tool="generate_video", workflow="longcat", name="talk", params=lp)
S.finish_video("lc1lc1lc1lc1", {"outputs": {"11": {"images": [{"filename": "video_00001_.mp4", "subfolder": "mcp/lc1",
                                                                  "type": "output"}]}}})
done = S._url_to_path(S._jobs["lc1lc1lc1lc1"]["files"]["mp4"])
au = streams(done)["audio"]
assert au["sample_rate"] == "48000", au                                         # was 16000
assert band_energy(done, 9000, 13000) > 0.5 * TOP and band_energy(W / "longcat_raw.mp4", 9000, 13000) < 0.001
at, cc = where(done, W / "narration.flac")
assert abs(at - 1.0) < 0.01 and cc > 0.9, (at, cc)                              # from audio_start, in sync
vt = streams(done)["video"]
assert vt.get("color_space") == "smpte170m" and vt.get("color_range") == "tv", vt   # an untagged SD clip now says what it is
print("  M-01 generate_video engine=longcat: 48 kHz narration from audio_start, in sync; colours tagged")

# the presenter: no music (picture copied, narration laid on), and with a music bed (timeline at the clip's 25 fps)
import producer               # noqa: E402
producer._progress = lambda jid: (lambda m: None)
producer.sound_note = lambda prod, asked: []
done_files = {}
studio._done = lambda jid, job_, files, main, notes=None, **kw: done_files.update(jid=jid, files=dict(files), notes=notes)
ff("-i", str(W / "narration.flac"), "-ac", "1", "-ar", "16000", str(W / "cut0.wav"))
ff("-f", "lavfi", "-t", "6", "-i", "testsrc2=s=832x480:r=25", "-i", str(W / "cut0.wav"), "-pix_fmt", "yuv420p",
   "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-c:a", "aac", "-shortest", str(W / "child.mp4"))
ff("-f", "lavfi", "-t", "8", "-i", "sine=frequency=150:sample_rate=48000", "-af", "volume=0.3", "-c:a", "flac",
   str(W / "music.flac"))
nar_lib = S._dest("personal", "video") / "pres_parts_narration.flac"                 # in the library, as the pipeline keeps it
shutil.copyfile(W / "narration.flac", nar_lib)
story._prod = lambda jid: {"video_job": "kidkidkidkid", "narration": str(nar_lib)}
for jid, extra in (("pr1pr1pr1pr1", {}), ("pr2pr2pr2pr2", {"inputs": {"music": str(W / "music.flac")}})):
    kid_dir = S._dest("personal", "video")
    shutil.copyfile(W / "child.mp4", kid_dir / "child_kid.mp4")
    job("kidkidkidkid", tool="generate_video", status="done", files={"mp4": S._url(kid_dir / "child_kid.mp4")})
    job(jid, tool="create_presenter_video", workflow="presenter", name="pres",
        params=dict({"video_engine": "longcat", "resolution": "480p", "captions": "none"}, **extra))
    spy_calls.clear()
    story.finish_presenter(None, jid)
    res = S._url_to_path(done_files["files"]["mp4"])
    au = streams(res)["audio"]
    assert au["sample_rate"] == "48000", (jid, au)
    assert band_energy(res, 9000, 13000) > 0.3 * TOP, (jid, band_energy(res, 9000, 13000))    # the narration's own top end
    at, cc = where(res, W / "narration.flac")
    # in sync from the first frame (with a bed, the levelling's limiter reshapes the noise: a lower, still single, peak)
    assert abs(at) < 0.01 and cc > (0.4 if extra else 0.9), (jid, at, cc)
    if extra:
        # M-05: the music-bed timeline runs at the clip's 25 fps (it was fixed at 24: one frame a second dropped)
        assert streams(res)["video"]["r_frame_rate"] == "25/1", streams(res)["video"]
        assert tagged709(res) and lossy_video(spy_calls) == ["final render"], lossy_video(spy_calls)
        assert band_energy(res, 100, 200) > 0.001                                         # the music bed is there
    else:
        assert not lossy_video(spy_calls)                                                 # the picture is copied
print("  M-01 presenter: narration at 48 kHz with and without a music bed; M-05 the bed's timeline runs at 25 fps")
assert studio._timeline_fps([{"src": str(W / "child.mp4"), "kind": "video"}]) == 25
ff("-f", "lavfi", "-t", "1", "-i", "testsrc2=s=320x192:r=32", "-pix_fmt", "yuv420p", "-c:v", "libx264", str(W / "f32.mp4"))
ff("-f", "lavfi", "-t", "1", "-i", "testsrc2=s=320x192:r=48", "-pix_fmt", "yuv420p", "-c:v", "libx264", str(W / "f48.mp4"))
assert studio._timeline_fps([{"src": str(W / "f32.mp4"), "kind": "video"}]) == 32      # was snapped to 30
assert studio._timeline_fps([{"src": str(W / "f48.mp4"), "kind": "video"}]) == 48
assert studio._timeline_fps([{"src": str(W / "bars.png"), "kind": "image"}]) == 30
import clonevideo             # noqa: E402
import inspect                # noqa: E402
assert "fps=25" not in inspect.getsource(clonevideo.run_clone_video)                     # the edit takes the clips' rate
print("  M-05 timeline rate: 25, 32 and 48 fps clips keep their rate")

# ------------------------------------------------------------------ M-06 a kept repair is spliced in
ff("-f", "lavfi", "-t", "5", "-i", "testsrc2=s=320x192:r=24", "-f", "lavfi", "-t", "5", "-i", "sine=frequency=440",
   "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "14", *TAGS, "-c:a", "aac", "-shortest", str(W / "orig.mp4"))
ff("-i", str(W / "orig.mp4"), "-vf", "negate", "-frames:v", "113", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "14",
   *TAGS, "-an", str(W / "fixed.mp4"))                                                    # 8k+1 frames, another picture


def grey(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", "scale=64:36,format=gray", "-f", "rawvideo",
                          "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, 36, 64).astype(float)


cut = E29.splice_retake(W / "orig.mp4", W / "fixed.mp4", 2.0, 3.0, W / "spliced.mp4")
f0, f1 = cut["frames"]
assert f0 == 40 and f1 == 81 and f0 % 8 == 0, cut                # one latent step (8 frames) either side of 48..72
o, f, s = grey(W / "orig.mp4"), grey(W / "fixed.mp4"), grey(W / "spliced.mp4")
assert len(s) == len(o) == 120
d_orig = np.abs(s - o).mean(axis=(1, 2))
d_fix = np.abs(s[:len(f)] - f).mean(axis=(1, 2))
x = E29.SPLICE_FADE
assert d_orig[:f0 - x + 1].max() < 2 and d_orig[f1 + x:].max() < 2, (d_orig[:f0].max(), d_orig[f1 + x:].max())
assert d_fix[f0:f1].max() < 2 and d_orig[f0:f1].min() > 50       # the window is the repair, and only the window
assert 5 < d_orig[f0 - 2] < d_orig[f0 - 1] < d_orig[f0]          # a short crossfade at the edge
assert tagged709(W / "spliced.mp4") and streams(W / "spliced.mp4")["audio"]["codec_name"] == "aac"
ff("-i", str(W / "fixed.mp4"), "-vf", "scale=256:160", "-pix_fmt", "yuv420p", "-c:v", "libx264", str(W / "small.mp4"))
assert E29.splice_retake(W / "orig.mp4", W / "small.mp4", 2.0, 3.0, W / "no.mp4") is None and not (W / "no.mp4").exists()
info = E29.prepare_retake(W / "orig.mp4", W / "rsrc.mp4")
assert (info["width"], info["height"], info["frames"]) == (320, 192, 113)
assert streams(W / "rsrc.mp4")["video"]["color_space"] == "bt709"                         # the work copy keeps the tags
print("  M-06 Retake repair: only the window (plus one latent step) is replaced, 3-frame crossfades, sound copied")

# ------------------------------------------------------------------ M-08 / M-16 upscale_video
sizes = {}


def fake_step(client, jid, key, builder, params, inputs, kind="images", suffix=".png"):
    piece = Path(inputs["video"])
    v = streams(piece)["video"]
    sizes[key] = (v["width"], v["height"], v.get("color_space"))
    k = int(params.get("scale") or params.get("multiplier"))
    out = W / f"up_{jid}_{key}.mp4"
    ff("-i", str(piece), "-vf", f"scale=iw*{k}:ih*{k}:flags=neighbor", "-pix_fmt", "yuv420p", "-c:v", "libx264",
       "-preset", "ultrafast", "-crf", "18", *TAGS, str(out))
    return out


GA._comfy_step = fake_step
GA._steps = lambda jid: {}
GA._progress = lambda jid, m: None
GA._records = lambda job_, files: None
up_done = {}
studio._done = lambda jid, job_, files, main, notes=None, **kw: up_done.update(files=dict(files), notes=notes)
ff("-f", "lavfi", "-t", "2", "-i", "testsrc2=s=320x192:r=24", "-f", "lavfi", "-t", "2", "-i", "sine=frequency=440",
   "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "14", *TAGS, "-c:a", "aac", "-shortest", str(W / "small_src.mp4"))
# 2x: the parts already are the asked size, so they are joined by copying (was a CRF 16 encode through a no-op scale)
job("up1up1up1up1", tool="upscale_video", name="up", params={"inputs": {"video": str(W / "small_src.mp4")},
                                                              "multiplier": 2.0, "engine": "seedvr2", "seed": 1})
spy_calls.clear()
GA.run_upscale_video(None, "up1up1up1up1")
res = S._url_to_path(up_done["files"]["mp4"])
join = [a for w, a in spy_calls if w == "joining the upscaled video"]
assert len(join) == 1 and "copy" in join[0] and "libx264" not in join[0], join
assert join[0][join[0].index("-c:a") + 1] == "copy"                                       # the AAC sound is copied too
v = streams(res)["video"]
assert (v["width"], v["height"]) == (640, 384) and streams(res)["audio"]["codec_name"] == "aac"
assert sizes["seg0"][2] == "bt709"                                                         # the part kept the tags
# RelayVSR at 1.5x: the 2x model reads the full-size source (it was shrunk to 240x144 first); the join resizes
job("up2up2up2up2", tool="upscale_video", name="up", params={"inputs": {"video": str(W / "small_src.mp4")},
                                                              "multiplier": 1.5, "engine": "relayvsr", "ckpt": 2, "seed": 1})
sizes.clear()
spy_calls.clear()
GA.run_upscale_video(None, "up2up2up2up2")
assert sizes["seg0"][:2] == (320, 192), sizes
res = S._url_to_path(up_done["files"]["mp4"])
v = streams(res)["video"]
assert (v["width"], v["height"]) == (480, 288) and tagged709(res)
assert lossy_video(spy_calls).count("joining the upscaled video") == 1                    # one encode, for the resize
print("  M-08 upscale join by copying when the size matches; M-16 RelayVSR reads the full-size source below 2x")

# ------------------------------------------------------------------ M-12 / M-13 dub takes and two-pass levelling
ff("-f", "lavfi", "-t", "1.0", "-i", "anullsrc=r=48000:cl=mono", "-f", "lavfi", "-t", "1.5", "-i",
   "aevalsrc=0.02*sin(2*PI*500*t):s=48000", "-f", "lavfi", "-t", "0.8", "-i", "anullsrc=r=48000:cl=mono",
   "-filter_complex", "[0:a][1:a][2:a]concat=n=3:v=0:a=1", "-c:a", "flac", str(W / "take_raw.flac"))
ready = reuse._ready_take(W / "take_raw.flac", W / "take_ready.flac")
raw_len, got_len = reuse._dur(W / "take_raw.flac"), reuse._dur(ready)
assert abs(raw_len - 3.3) < 0.05 and 1.5 <= got_len < 1.8, (raw_len, got_len)             # the silence is gone
lv_raw, lv_new = studio._integrated(W / "take_raw.flac"), studio._integrated(ready)
assert lv_new > lv_raw + 10, (lv_raw, lv_new)                                             # and the quiet take is levelled
# two-pass levelling: one gain for the whole programme (a quiet half stays quieter than a loud half)
ff("-f", "lavfi", "-t", "6", "-i", "sine=frequency=400:sample_rate=48000", "-f", "lavfi", "-t", "6", "-i",
   "sine=frequency=400:sample_rate=48000", "-filter_complex", "[0:a]volume=0.02[a];[1:a]volume=0.2[b];[a][b]concat=n=2:v=0:a=1",
   str(W / "prog.wav"))
m = reuse._level_two_pass(W / "prog.wav", W / "prog_lev.wav", -16.0, "test levelling")
assert m is not None and abs(studio._integrated(W / "prog_lev.wav") - (-16.0)) < 1.5, studio._integrated(W / "prog_lev.wav")


def rms_db(path, a, b):
    x = pcm(path, 48000)[int(a * 48000):int(b * 48000)]
    return 20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-9)


gap_in = rms_db(W / "prog.wav", 7, 11) - rms_db(W / "prog.wav", 1, 5)
gap_out = rms_db(W / "prog_lev.wav", 7, 11) - rms_db(W / "prog_lev.wav", 1, 5)
assert abs(gap_in - 20) < 0.5 and gap_out > 17, (gap_in, gap_out)     # one-pass loudnorm rides this 20 dB step down
ff("-i", str(W / "prog.wav"), "-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-ar", "48000", str(W / "prog_1pass.wav"))
assert rms_db(W / "prog_1pass.wav", 7, 11) - rms_db(W / "prog_1pass.wav", 1, 5) < gap_out - 3   # what it did before
src_txt = inspect.getsource(reuse)
assert 'loudnorm=I=-16:TP=-1.5:LRA=11"' not in src_txt and "_ready_take(f," in src_txt
print("  M-12 dub takes trimmed and levelled; M-13 two-pass levelling keeps the programme's dynamics")

# ------------------------------------------------------------------ M-03: a branded SD video is converted and tagged
Image.new("RGBA", (64, 64), (255, 255, 255, 255)).save(S.UPLOAD_DIR / "logo.png")
bv = S._dest("personal", "video") / "brandme.mp4"
shutil.copyfile(W / "sd601.mp4", bv)
bfiles = {}
finish.apply_brand_video(bv, {"name": "kit", "logo": {"file": "logo.png"},
                              "watermark": {"videos": True, "position": "top_right", "size": 0.12, "opacity": 0.85}},
                         bfiles, None)
assert tagged709(bv) and near(rgb(bv, 100, 100), (40, 180, 60)) and near(rgb(bv, 500, 400), (200, 40, 40)), \
    (streams(bv)["video"], rgb(bv, 100, 100))
assert "unbranded_mp4" in bfiles
print("  M-03 brand kit: an untagged SD video comes out BT.709, tagged, colours kept")

# ------------------------------------------------------------------ M-14 branding keeps an unlevelled video's loudness
seen = []
finish.brand_for_job = lambda j: {"name": "kit"}
finish.apply_brand_video = lambda video, brand, files, lufs, *a, **k: seen.append(lufs) or 0.0
finish.QC_ENABLED = False
ff("-f", "lavfi", "-t", "3", "-i", "testsrc2=s=320x192:r=24", "-f", "lavfi", "-t", "3", "-i",
   "sine=frequency=440:sample_rate=48000", "-af", "volume=0.5", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-c:a", "aac",
   "-shortest", str(S._dest("personal", "video") / "mv.mp4"))
mv = S._dest("personal", "video") / "mv.mp4"
own = studio._integrated(mv)
for tool, want_target in (("create_music_video", own), ("create_presenter_video", own), ("edit_video", -14.0),
                          ("create_short_film", -14.0)):
    job("br1br1br1br1", tool=tool, status="done", files={"mp4": S._url(mv)})
    seen.clear()
    finish.run(None, "br1br1br1br1")
    assert len(seen) == 1 and abs(seen[0] - want_target) < 0.2, (tool, seen, want_target)
job("br1br1br1br1", tool="create_music_video", status="done", files={"mp4": S._url(mv)}, params={"loudness": "broadcast"})
seen.clear()
finish.run(None, "br1br1br1br1")
assert seen == [-23.0], seen
assert abs(own - (-14.0)) > 2                                    # the test video is not at the old fixed target
print("  M-14 branding: music and presenter videos keep their own loudness; levelled tools keep their target")

# ------------------------------------------------------------------ L-08 foley work files are float
ff("-f", "lavfi", "-t", "2", "-i", "sine=frequency=300:sample_rate=44100", "-af", "volume=0.004", str(W / "fp0.wav"))
ff("-f", "lavfi", "-t", "2", "-i", "sine=frequency=300:sample_rate=44100", "-af", "volume=0.004", str(W / "fp1.wav"))
(W / "fol").mkdir()
joined = E27.join_parts([W / "fp0.wav", W / "fp1.wav"], [(0.0, 2.0), (1.5, 2.0)], W / "fol" / "foley_raw.wav")
assert streams(joined)["audio"]["codec_name"] == "pcm_f32le", streams(joined)["audio"]    # was pcm_s16le before +32 dB
print("  L-08 foley work files are 32-bit float")

shutil.rmtree(tmp, ignore_errors=True)
print("check_5630_media: all passed")
