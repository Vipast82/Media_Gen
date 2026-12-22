"""5.63.0 media audit: best-of ranking and checks, offline (no GPU, no judges, no network).
  M-09 audio takes are compared on the terms every take has; M-10 clipping / dropout checks run without the judges
  M-11 generate_video says that negative_prompt does nothing on the distilled LTX graphs
  A    keyframe pictures inside pipelines get best-of at the best level (one take at standard / fast)
  B    model-free picture warnings (flat, clipped, oversaturated, empty cut-out)
  L-01 kept_seed after a failed candidate; L-05 cut-outs judged as cut-outs; L-06 a take with a frame jump loses
d=$(mktemp -d); STATE_DIR=$d/st OUTPUT_ROOT=$d/out python3 mcp/tests/check_5630_quality.py"""
import os
import shutil
import subprocess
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
import numpy as np            # noqa: E402
from PIL import Image         # noqa: E402
import server as S            # noqa: E402
import quality as Q           # noqa: E402
import finish                 # noqa: E402

S._job_file("x").parent.mkdir(parents=True, exist_ok=True)
S.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUT = S.OUTPUT_ROOT / S.COMFY_OUTPUT_SUBDIR / "mcp"
W = tmp / "w"
W.mkdir()


def job(jid, **kw):
    rec = {"id": jid, "status": "running", "library": "personal", "name": "t", "notes": [], "files": {},
           "kind": "image", "model": "x", "created": S.now(), "params": {}}
    rec.update(kw)
    S._jobs[jid] = rec
    return rec


def entry(sub, name, key="images"):
    return {"outputs": {"9": {key: [{"filename": name, "subfolder": f"mcp/{sub}", "type": "output"}]}}}


# ------------------------------------------------------------------ M-09 ranking on the terms every take has
full = {"aes": {"PQ": 7.5, "CE": 7.0}, "song": {"mean": 3.2}, "lyrics": 0.75}
part = {"aes": {"PQ": 7.2, "CE": 6.5}, "song": {"mean": 3.1}, "errors": ["lyrics: timeout"]}
assert Q.audio_score("music", part) > Q.audio_score("music", full)          # the sum of what came back: 13.9 > 13.4
assert Q.rank_takes("music", [full, part]) == [0, 1] and Q.rank_takes("music", [part, full]) == [1, 0]
assert Q.uneven_terms("music", [full, part]) == ["lyrics"] and Q.uneven_terms("music", [full, full]) == []
# the judge that failed does not decide: a clearly better take still wins, by more than the penalty for the missing check
strong = {"aes": {"PQ": 9.0, "CE": 8.5}, "song": {"mean": 4.0}}
assert Q.rank_takes("music", [full, strong]) == [1, 0]
# a term every take has still counts in full
garbled = dict(full, lyrics=0.2)
assert Q.rank_takes("music", [garbled, full]) == [1, 0]
# speech: a take without its speaker score no longer loses 20 x speaker to a clone that has it ...
a = {"speaker": 0.45, "aes": {"PQ": 6.0}}
b = {"aes": {"PQ": 9.0}}
assert Q.audio_score("speech", a) > Q.audio_score("speech", b)              # 15.0 against 9.0 on the old sum
assert Q.rank_takes("speech", [a, b]) == [1, 0]
# ... but with equal quality the take whose check failed is the worse choice
assert Q.rank_takes("speech", [{"aes": {"PQ": 7.0}}, {"speaker": 0.5, "aes": {"PQ": 7.0}}]) == [1, 0]
# the words check keeps its rule (a take over the limit only wins when every take is), and ties keep the first take
assert Q.rank_takes("speech", [dict(a), dict(a)], [0.4, 0.0]) == [1, 0]
assert Q.rank_takes("speech", [dict(a), dict(a)], [0.0, 0.0]) == [0, 1]
assert Q.rank_takes("sfx", [{"clap": 0.3, "aes": {"PQ": 6}}, {"clap": 0.5, "aes": {"PQ": 6}}]) == [1, 0]
# fully judged takes rank as before
x1, x2 = {"aes": {"PQ": 7, "CE": 7}, "song": {"mean": 3.5}, "lyrics": 0.9}, {"aes": {"PQ": 7, "CE": 7}, "song": {"mean": 3.0}, "lyrics": 0.9}
assert Q.rank_takes("music", [x2, x1]) == [1, 0] and Q.audio_score("music", x1) == 7 + 7 + 1.0 - 0.6
# M-10: defects rank when nothing was judged
assert Q.rank_takes("music", [{"defects": ["clipped"]}, {}]) == [1, 0] and Q.rank_takes("music", [{}, {}]) == [0, 1]
print("  M-09 ranking: common terms only, a failed check costs a take 2 points, defects rank without judges")


# ------------------------------------------------------------------ M-10 _best_of_audio with the judges down
def tone(path, clip=False):
    t = np.arange(48000 * 3) / 48000
    x = np.sin(2 * np.pi * 220 * t) * (3.0 if clip else 0.3)
    x = np.clip(x, -1, 1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(48000)
        w.writeframes((x * 32767).astype("<i2").tobytes())


(OUT / "au1").mkdir(parents=True)
tone(OUT / "au1" / "take1.wav", clip=True)
tone(OUT / "au1" / "take2.wav")
assert Q.audio_defects(OUT / "au1" / "take1.wav", "music").get("defects") == ["clipped"]
job("au1au1au1au1", tool="generate_music", workflow="ace", kind="music",
    params={"seed": 5, "caption": "calm piano", "duration": 3, "quality_level": "best", "instrumental": True})
S._render_takes = lambda client, jid, j, n, what: [(5 + 7919, entry("au1", "take2.wav", "audio"))]
S._singer_score = lambda jid, items, tag="score": None                       # the judge service is unreachable
kept, alts, rep = S._best_of_audio(None, "au1au1au1au1", S._jobs["au1au1au1au1"], entry("au1", "take1.wav", "audio"))
assert S._outputs(kept, "audio")[0]["filename"] == "take2.wav", rep          # was: take 1 kept unjudged, clipped
assert rep["kept_seed"] == 5 + 7919 and "clipping" in rep["judge"] and rep["takes"][1]["defects"] == ["clipped"]
assert any("take 1 clipped" in n for n in S._jobs["au1au1au1au1"]["notes"]), S._jobs["au1au1au1au1"]["notes"]
# both clean and no judges: the first take, said plainly
tone(OUT / "au1" / "take1.wav")
kept, alts, rep = S._best_of_audio(None, "au1au1au1au1", S._jobs["au1au1au1au1"], entry("au1", "take1.wav", "audio"))
assert S._outputs(kept, "audio")[0]["filename"] == "take1.wav" and rep["judge"].startswith("unjudged")
# a judge that failed on one take only: named in the note, and it does not pick the winner
S._singer_score = lambda jid, items, tag="score": [dict(part), dict(full)]
job("au2au2au2au2", tool="generate_music", workflow="ace", kind="music",
    params={"seed": 5, "caption": "pop", "lyrics": "la la la love\nla la la light", "duration": 3, "quality_level": "best"})
kept, alts, rep = S._best_of_audio(None, "au2au2au2au2", S._jobs["au2au2au2au2"], entry("au1", "take1.wav", "audio"))
assert S._outputs(kept, "audio")[0]["filename"] == "take2.wav" and rep["not_ranked_on"] == ["lyrics"], rep
assert any("ranked without the word check" in n for n in S._jobs["au2au2au2au2"]["notes"])
print("  M-10 best-of audio: the clean take wins with the judges down; a judge that failed on one take is named")

# ------------------------------------------------------------------ B picture warnings (never a rejection)
rng = np.random.default_rng(2)


def save(arr, name, mode="RGB"):
    Image.fromarray(arr.astype(np.uint8), mode).save(W / name)
    return W / name


def kinds(path):
    return sorted({c["check"] for c in Q.picture_checks(path)})


photo = np.clip(rng.normal(120, 45, (40, 64, 3)).repeat(8, 0).repeat(8, 1) + rng.normal(0, 6, (320, 512, 3)), 0, 255)
assert kinds(save(photo, "photo.png")) == []                                          # an ordinary picture: nothing
assert kinds(save(np.full((256, 256, 3), (37, 37, 39)), "blank.png")) == ["flat"]     # a blank frame
assert kinds(save(np.full((256, 256, 3), 128) + rng.normal(0, 1.0, (256, 256, 3)), "grey.png")) == ["flat"]
white_bg = np.full((320, 320, 3), 255.0)
white_bg[90:230, 90:230] = photo[:140, :140]
assert kinds(save(white_bg, "product.png")) == []                                     # a subject on white: not clipping
blown = photo.copy()
blown[:, 100:] = 255                                                                  # 80 % blown, corners not all white
blown[0:8, 0:8] = photo[0:8, 0:8]
assert kinds(save(blown, "blown.png")) == ["clipping"]
dark = photo.copy() * 0.5
dark[40:, :] = 0
dark[-4:, :] = 30
assert kinds(save(dark, "crushed.png")) == ["clipping"]
night = np.clip(photo * 0.25, 0, 255)
assert kinds(save(night, "night.png")) == []                                          # a dark scene is not crushed
neon = photo.copy()
neon[:, :300] = (255, 0, 255)
assert "saturation" in kinds(save(neon, "neon.png"))
cut = np.zeros((256, 256, 4))
cut[..., :3] = photo[:256, :256]
assert kinds(save(cut, "empty_cut.png", "RGBA")) == ["cutout"]                        # nothing left of the subject
cut[60:200, 60:200, 3] = 255
assert kinds(save(cut, "good_cut.png", "RGBA")) == []
assert Q.picture_checks(W / "missing.png") == []
# attached to the job's checks as warnings
finish.S = S
res = finish.run_checks({"id": "x", "tool": "generate_image", "kind": "image", "params": {}},
                        {"png": S._url(shutil.copyfile(W / "blank.png", S._dest("personal", "image") / "blank.png"))})
assert res["summary"] == "warn" and [(i["check"], i["level"]) for i in res["items"]] == [("flat", "warn")], res
res = finish.run_checks({"id": "x", "tool": "generate_image", "kind": "image", "params": {}},
                        {"png": S._url(shutil.copyfile(W / "photo.png", S._dest("personal", "image") / "photo.png"))})
assert res["summary"] == "ok" and not res["items"], res
res = finish.run_checks({"id": "x", "tool": "generate_texture", "kind": "image", "params": {}},
                        {"png": S._url(S._dest("personal", "image") / "blank.png")})
assert not res["items"], res                                                          # a texture may be flat on purpose
shutil.copyfile(W / "empty_cut.png", S._dest("personal", "image") / "empty_cut.png")
res = finish.run_checks({"id": "x", "tool": "make_icon", "kind": "image", "params": {"cutout": True}},
                        {"png": S._url(S._dest("personal", "image") / "empty_cut.png")})
assert [(i["check"], i["level"]) for i in res["items"]] == [("cutout", "warn")], res  # an empty cut-out always warns
print("  B picture checks: flat, blown, crushed, oversaturated, empty cut-out warn; ordinary pictures do not")

# ------------------------------------------------------------------ L-05 the judge sees a cut-out as a cut-out
red = np.zeros((128, 128, 4))
red[..., 0] = 255                                     # red everywhere under the alpha ...
red[32:96, 32:96, 3] = 255                            # ... but only the middle square is visible
save(red, "cut_red.png", "RGBA")


def red_share(arr):
    arr = np.asarray(arr)
    return float(((arr[..., 0] > 200) & (arr[..., 1] < 60) & (arr[..., 2] < 60)).mean())


assert abs(red_share(Q._open_rgb(W / "cut_red.png")) - 0.25) < 0.01              # convert("RGB") alone gave 1.0
sheet = Q.contact_sheet([W / "cut_red.png", W / "cut_red.png"])
assert 0.1 < red_share(sheet) < 0.25, red_share(sheet)                           # was about 0.75 of the sheet
assert 0.05 < red_share(Q.pair_view(W / "cut_red.png", W / "cut_red.png")) < 0.25
print("  L-05 cut-outs are laid on grey for the judge")


# ------------------------------------------------------------------ A keyframe best-of inside pipelines
def picture(path, sharp):
    base = rng.normal(120, 40, (64, 64, 3)) if sharp else np.full((64, 64, 3), 120.0)
    Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).resize((256, 256), Image.NEAREST).save(path)


made = []


def fake_exec(client, jid, key, make_graph):
    g = make_graph()
    made.append((key, g["seed"]))
    d = OUT / jid
    d.mkdir(parents=True, exist_ok=True)
    name = f"{key}.png"
    picture(d / name, sharp=True)
    return entry(jid, name)


S._comfy_exec = fake_exec
asked = []


def judge(system, content, max_tokens):
    asked.append(system[:40])
    n = system.count("yellow letter") and 4
    pics = {L: {"match": 6, "flaws": [], "severity": 2, "look": 6} for L in "ABCD"[:n]}
    pics["C"] = {"match": 9, "flaws": [], "severity": 0, "look": 9}
    return {"pictures": pics, "ranking": ["C", "A", "B", "D"], "best": "C", "why": "C shows the brief best"}


S._vision_ask = lambda: judge
job("top1top1top1", tool="create_short_film", workflow="short_film", params={"quality_level": "best"})
(OUT / "top1top1top1").mkdir(parents=True)
picture(OUT / "top1top1top1" / "kf_first.png", sharp=True)
first = entry("top1top1top1", "kf_first.png")
win = S.keyframe_best(None, "top1top1top1", "kf0_0", first, lambda sd: {"seed": sd}, 100, "a fox by a river")
assert [k for k, _ in made] == ["kf0_0_c1", "kf0_0_c2", "kf0_0_c3"], made          # three more: best of 4, as generate_image
assert [s for _, s in made] == [100 + 7919, 100 + 2 * 7919, 100 + 3 * 7919]
assert S._outputs(win, "images")[0]["filename"] == "kf0_0_c2.png"                  # the judge's pick (letter C)
left = sorted(p.name for p in (OUT / "top1top1top1").iterdir())
assert left == ["kf0_0_c2.png"], left                                              # the losers are deleted
rec = S._jobs["top1top1top1"]
assert rec["keyframe_picks"]["kf0_0"] == {"candidates": 4, "kept": 3, "judge": "vision rubric"}
assert sum("keyframe picture" in n for n in rec["notes"]) == 1
# an edit (drawn from a reference): best of 3, and the note is not repeated
made.clear()
picture(OUT / "top1top1top1" / "kf_second.png", sharp=True)
S.keyframe_best(None, "top1top1top1", "kf1_0", entry("top1top1top1", "kf_second.png"), lambda sd: {"seed": sd}, 5, "x",
                refs=[str(W / "photo.png")], edit=True)
assert len(made) == 2 and sum("keyframe picture" in n for n in S._jobs["top1top1top1"]["notes"]) == 1
# standard and fast: one take, nothing rendered or asked
for level in ("standard", "fast"):
    job("top2top2top2", tool="create_music_video", workflow="music_video", params={"quality_level": level})
    made.clear()
    asked.clear()
    assert S.keyframe_best(None, "top2top2top2", "kf0_0", first, lambda sd: {"seed": sd}, 1, "x") is first
    assert not made and not asked
# a pipeline running as a step of another takes the top job's level (a presenter's music-video step)
job("kid3kid3kid3", tool="create_music_video", workflow="music_video", parent="top1top1top1", params={})
job("kid4kid4kid4", tool="create_music_video", workflow="music_video", parent="top2top2top2", params={})
assert S._keyframe_level(S._jobs["kid3kid3kid3"]) == "best" and S._keyframe_level(S._jobs["kid4kid4kid4"]) == "fast"
assert S._job_level(S._jobs["kid3kid3kid3"]) == "standard"                         # other child pictures: as before
# no vision judge: one take (sharpness alone is not worth the renders); a failing candidate is skipped
S._vision_ask = lambda: None
made.clear()
assert S.keyframe_best(None, "top1top1top1", "kf2_0", first, lambda sd: {"seed": sd}, 1, "x") is first and not made
S._vision_ask = lambda: judge


def flaky(client, jid, key, make_graph):
    if key.endswith("_c1"):
        raise RuntimeError("out of memory")
    return fake_exec(client, jid, key, make_graph)


S._comfy_exec = flaky
picture(OUT / "top1top1top1" / "kf_third.png", sharp=True)
win = S.keyframe_best(None, "top1top1top1", "kf3_0", entry("top1top1top1", "kf_third.png"), lambda sd: {"seed": sd}, 1, "x")
assert S._jobs["top1top1top1"]["keyframe_picks"]["kf3_0"]["candidates"] == 3 and S._outputs(win, "images")
import inspect                # noqa: E402
import kit                    # noqa: E402
import producer               # noqa: E402
for fn in (S.run_music_video, producer.gen_image, kit._draw_panel):
    assert "keyframe_best(" in inspect.getsource(fn), fn.__name__
print("  A keyframe best-of: 4 candidates (3 for edits) at best, judge's pick kept, one take at standard / fast")

# ------------------------------------------------------------------ L-01 kept_seed when a candidate failed
S.BUILDERS["fake_t2i"] = lambda params, prefix, names: {"seed": params["seed"]}
S.finisher = None


def flaky2(client, jid, key, make_graph):
    if key == "cand1":
        raise RuntimeError("out of memory")
    return fake_exec(client, jid, key, make_graph)


S._comfy_exec = flaky2
made.clear()
job("im1im1im1im1", tool="generate_image", workflow="fake_t2i", params={"seed": 1000, "prompt": "a fox", "quality_level": "best"})
(OUT / "im1im1im1im1").mkdir(parents=True)
picture(OUT / "im1im1im1im1" / "first.png", sharp=True)
win, alts, rep = S._best_of_images(None, "im1im1im1im1", S._jobs["im1im1im1im1"], entry("im1im1im1im1", "first.png"))
assert rep["candidates"] == 3 and S._outputs(win, "images")[0]["filename"] == "cand3.png"   # letter C of first, cand2, cand3
assert rep["kept_seed"] == 1000 + 3 * 7919, rep["kept_seed"]                       # was 1000 + 2 * 7919: cand2's seed
assert sorted(s["seed"] for s in rep["scores"]) == [1000, 1000 + 2 * 7919, 1000 + 3 * 7919]
print("  L-01 kept_seed is the kept candidate's own seed after another candidate failed")

# ------------------------------------------------------------------ L-06 a take with a frame jump is ranked last
vd = OUT / "vv1"
vd.mkdir(parents=True)


def clip(path, flash):
    vf = "drawbox=enable='eq(n,30)':color=white:t=fill" if flash else "null"
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-t", "3", "-i", "testsrc2=s=320x192:r=24", "-vf", vf,
                        "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "ultrafast", str(path)], capture_output=True)
    assert r.returncode == 0, r.stderr[-300:]


clip(vd / "take1.mp4", flash=True)
clip(vd / "take2.mp4", flash=False)
assert Q.frame_jumps(vd / "take1.mp4") and not Q.frame_jumps(vd / "take2.mp4")
S._vision_ask = lambda: None                                                        # sharpness alone would keep take 1
S._render_takes = lambda client, jid, j, n, what: [(8, entry("vv1", "take2.mp4"))]
job("vv1vv1vv1vv1", tool="generate_video", workflow="ltx", kind="video",
    params={"seed": 1, "prompt": "x", "duration": 3, "quality_level": "best", "mode": "t2v"})
win, alts, rep = S._best_of_video(None, "vv1vv1vv1vv1", S._jobs["vv1vv1vv1vv1"], entry("vv1", "take1.mp4"))
assert S._outputs(win, "images")[0]["filename"] == "take2.mp4", rep
assert rep["takes"][-1].get("frame_jump") and "frame jump" in S._jobs["vv1vv1vv1vv1"]["notes"][-1]
print("  L-06 best-of video: the take with a flash frame is ranked last")

# ------------------------------------------------------------------ M-11 negative_prompt is said to be inert
assert "NO effect" in S.DOC_GENERATE_VIDEO and "cfg 1.0" in S.DOC_GENERATE_VIDEO
assert "things to avoid" not in S.DOC_GENERATE_VIDEO
job("ng1ng1ng1ng1", tool="generate_video", workflow="ltx", kind="video",
    params={"negative": "people", "mode": "t2v", "engine": "ltx2.5", "enhance": False})
S._unused_inputs_note("ng1ng1ng1ng1", S._jobs["ng1ng1ng1ng1"])
S._unused_inputs_note("ng1ng1ng1ng1", S._jobs["ng1ng1ng1ng1"])
notes = S._jobs["ng1ng1ng1ng1"]["notes"]
assert len(notes) == 1 and "negative_prompt was not used" in notes[0], notes
job("ng2ng2ng2ng2", tool="generate_video", workflow="ltx", kind="video", params={"mode": "t2v", "engine": "ltx2.5"})
S._unused_inputs_note("ng2ng2ng2ng2", S._jobs["ng2ng2ng2ng2"])
assert not S._jobs["ng2ng2ng2ng2"]["notes"]                                       # nothing passed: nothing said
job("ng3ng3ng3ng3", tool="generate_video", workflow="ltx", kind="video",
    params={"negative": "people", "mode": "t2v", "engine": "ltx2.5", "ltx_cfg": 3.0})
S._unused_inputs_note("ng3ng3ng3ng3", S._jobs["ng3ng3ng3ng3"])
assert not S._jobs["ng3ng3ng3ng3"]["notes"]                                       # guidance above 1: the negative is read
# the sampling itself is untouched: every LTX graph still runs at cfg 1.0, and the negative text still goes where it went
import json                   # noqa: E402
for f in ("ltx_t2v.json", "ltx_i2v.json", "ltx_ia2v.json", "ltx25_dfr_i2v.json"):
    g = json.loads((HERE.parent / "workflows" / f).read_text())
    cfgs = [n["inputs"]["cfg"] for n in g.values() if isinstance(n, dict) and "cfg" in (n.get("inputs") or {})]
    assert cfgs and all(float(c) == 1.0 for c in cfgs), (f, cfgs)
# L-10: an enhance_prompt that could not run is said (LTX-2.5 has no prompt writer of its own)
S._llm_ready = lambda: False
job("en1en1en1en1", tool="generate_video", workflow="ltx", kind="video", params={"mode": "t2v", "engine": "ltx2.5", "enhance": True})
S._unused_inputs_note("en1en1en1en1", S._jobs["en1en1en1en1"])
assert any("enhance_prompt had no effect" in n for n in S._jobs["en1en1en1en1"]["notes"])
job("en2en2en2en2", tool="generate_video", workflow="ltx", kind="video",
    params={"mode": "ia2v", "engine": "ltx2.3", "enhance": True})
S._unused_inputs_note("en2en2en2en2", S._jobs["en2en2en2en2"])
assert not S._jobs["en2en2en2en2"]["notes"]                                       # LTX-2.3 runs its own enhancer
print("  M-11 negative_prompt: documented as inert, a job note when one is passed; L-10 enhance_prompt note")

# ------------------------------------------------------------------ M-15 the cast check's remake is listened to again
import story                  # noqa: E402
src = inspect.getsource(story.run_film) if hasattr(story, "run_film") else inspect.getsource(story)
i = src.index("cnote = check_clip_cast(")
assert "st_mtime_ns != stamp" in src[i:i + 900] and "_clip_voices(str(clip)" in src[i:i + 900]

shutil.rmtree(tmp, ignore_errors=True)
print("check_5630_quality: all passed")
