"""5.63.1, from the live checks of 5.63.0: the front/back decision is checked against the shape, retake_video is
spliced like the automatic repair, and dubbed lines get the speaker's own time."""
import json, os, pathlib, subprocess, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build"))
import numpy as np, trimesh
import assembly3d as A
TM = trimesh.transformations


def cart(handle_front=True, handle_len=0.45):
    """A body 0.5 long, four wheels, and a handle rising out past one end (+Z = front)."""
    parts = [trimesh.creation.box(extents=(0.30, 0.12, 0.50), transform=TM.translation_matrix((0, 0.16, 0)))]
    for x in (-0.17, 0.17):
        for z in (-0.18, 0.18):
            w = trimesh.creation.cylinder(radius=0.08, height=0.04, sections=24)
            w.apply_transform(TM.rotation_matrix(np.pi / 2, (0, 1, 0)))
            w.apply_translation((x, 0.08, z))
            parts.append(w)
    h = trimesh.creation.box(extents=(0.03, 0.03, handle_len))
    h.apply_transform(TM.rotation_matrix(-0.7, (1, 0, 0)))
    h.apply_translation((0, 0.22 + 0.32 * handle_len, 0.25 + 0.38 * handle_len))
    parts.append(h)
    m = trimesh.util.concatenate(parts)
    if not handle_front:
        m.apply_transform(TM.rotation_matrix(np.pi, (0, 1, 0)))
    return m


def reg(lr, bt, bf):
    return {"left_right": lr, "bottom_top": bt, "back_front": bf}


# the plan the planner wrote for the live cart: a short handle at the front, the body over the rest
P = [{"id": "body", "region": reg([0.15, 0.85], [0.2, 0.6], [0.1, 0.9])},
     {"id": "handle", "region": reg([0.45, 0.55], [0.3, 1.0], [0.8, 1.0])},
     {"id": "wheel_fl", "region": reg([0.1, 0.3], [0.0, 0.4], [0.7, 0.9])},
     {"id": "wheel_rl", "region": reg([0.1, 0.3], [0.0, 0.4], [0.1, 0.3])}]
assert np.allclose(A._plan_profile(P), [0, .6, .6, .6, .6, .6, .6, .6, 1, 1])        # as measured on the live plan
for length in (0.2, 0.45, 0.7):                    # however long the model's handle came out against the plan's guess
    assert A.profile_says_turn(cart(True, length), P) is False, length
    assert A.profile_says_turn(cart(False, length), P) is True, length
# the live model's own profile (handle at the back after the wrong turn): -0.74 one way, +0.78 the other
live_p = np.array([1.0, .87, .73, .58, .52, .52, .52, .52, .52, .46])
hp = A._plan_profile(P)
assert np.corrcoef(live_p, hp)[0, 1] < -0.5 and np.corrcoef(live_p[::-1], hp)[0, 1] > 0.5
# a plan that is as tall at both ends says nothing (a car: roof in the middle), nor does a flat one
car = [{"id": "body", "region": reg([0, 1], [0, 0.6], [0, 1])}, {"id": "roof", "region": reg([0, 1], [0.6, 1.0], [0.3, 0.7])}]
assert A.profile_says_turn(cart(True), car) is None and A.profile_says_turn(cart(False), car) is None
assert A.profile_says_turn(cart(True), [{"id": "body", "region": reg([0, 1], [0, 1], [0, 1])}]) is None
assert A.profile_says_turn(trimesh.creation.box(extents=(0.3, 0.1, 0.5)), P) is None   # a model without a tall end
print("5.63.1 front/back shape checks ok")

# ---- retake_video: only the stretch is replaced, picture and sound (engines29.splice_retake_tool)
import server as S, engines29 as E
tmp = pathlib.Path(tempfile.mkdtemp())
orig, fixed = tmp / "orig.mp4", tmp / "fixed.mp4"
ff = lambda *a: subprocess.run(["ffmpeg", "-y", "-v", "error", *a], check=True)
T709 = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
ff("-f", "lavfi", "-i", "testsrc2=size=320x192:rate=48:duration=5", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=5",
   "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", *T709, "-c:a", "aac", "-b:a", "192k", "-ac", "2", str(orig))
# the "Retake render": the whole clip softened, another picture and an 880 Hz tone between 1 and 2 s
ff("-i", str(orig), "-f", "lavfi", "-i", "smptebars=size=320x192:rate=48:duration=5", "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=48000:duration=5",
   "-filter_complex", "[0:v]gblur=sigma=1.2[s];[s][1:v]overlay=enable='between(t,1,2)'[v];"
   "[0:a]volume=enable='between(t,1,2)':volume=0[a0];[2:a]volume=enable='lt(t,1)+gt(t,2)':volume=0[a1];[a0][a1]amix=inputs=2:normalize=0[a]",
   "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", *T709, "-c:a", "aac", "-b:a", "192k", "-ac", "2", str(fixed))


def gray(f):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-vf", "format=gray", "-f", "rawvideo", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, 192, 320).astype(np.float32)


def psnr(a, b, f0, f1):
    return 10 * np.log10(255 ** 2 / max(float(((a[f0:f1] - b[f0:f1]) ** 2).mean()), 1e-6))


def tone(f, t0, t1):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t0), "-t", str(t1 - t0), "-i", str(f), "-ac", "1", "-ar", "48000", "-f", "f32le", "-"],
                         capture_output=True).stdout
    x = np.frombuffer(raw, np.float32)
    return float(np.fft.rfftfreq(len(x), 1 / 48000)[np.argmax(np.abs(np.fft.rfft(x * np.hanning(len(x)))))])


O, F = gray(orig), gray(fixed)
assert psnr(O, F, 150, 230) < 40                                   # the render is softer outside the stretch
for mode in ("video_and_audio", "video_only", "audio_only"):
    out = tmp / f"out_{mode}.mp4"
    cut = E.splice_retake_tool(orig, fixed, 1.0, 2.0, mode, out)
    assert cut and out.is_file(), mode
    X = gray(out)
    assert len(X) == len(O) == 240, (mode, len(X))
    assert psnr(O, X, 0, 30) > psnr(O, F, 0, 30) + 4 and psnr(O, X, 150, 230) > psnr(O, F, 150, 230) + 4, mode   # the original's
    if mode == "audio_only":
        assert psnr(O, X, 0, 240) > 60, "the picture is copied untouched"
    else:
        assert psnr(F, X, 60, 84) > 30 and psnr(O, X, 60, 84) < 20, mode                # the redone stretch is in
    inside, before, after = tone(out, 1.2, 1.8), tone(out, 0.2, 0.8), tone(out, 2.4, 4.5)
    assert abs(before - 440) < 15 and abs(after - 440) < 15, (mode, before, after)
    assert abs(inside - (440 if mode == "video_only" else 880)) < 15, (mode, inside)
    d = float(json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(out)],
                                        capture_output=True, text=True).stdout)["format"]["duration"])
    assert abs(d - 5.0) < 0.06, (mode, d)
    assert cut["sound"] == ("original" if mode == "video_only" else "redone inside the stretch")
    print(f"  {mode}: outside the stretch {psnr(O, X, 150, 230):.1f} dB from the original (the render: {psnr(O, F, 150, 230):.1f})")
# another size cannot be spliced frame by frame: nothing is written, the caller keeps the render and says so
small = tmp / "small.mp4"
ff("-i", str(fixed), "-vf", "scale=160:96", *T709, "-c:a", "copy", str(small))
assert E.splice_retake_tool(orig, small, 1.0, 2.0, "video_and_audio", tmp / "no.mp4") is None and not (tmp / "no.mp4").exists()
assert "splice_retake_tool" in open(os.path.join(os.path.dirname(os.path.abspath(S.__file__)), "server.py")).read()
print("5.63.1 retake splice checks ok")

# ---- dub: a line gets the speaker's own time (live: a 4.3 s line for 2.9 s of speech ran on after the mouth closed)
import reuse as R
_real = (S._llm_json, S._ffmpeg_ok)
live = [{"start": 0.34, "end": 1.68}, {"start": 2.2, "end": 5.12}]
pl = R.place_lines(live, [1.98, 4.26], 6.7)
assert pl[1]["tempo"] == R.DUB_MAX_TEMPO and pl[1]["over"] < 0.35, pl                       # was tempo 1.0, length 4.26
assert pl[1]["start"] + pl[1]["length"] < 5.12 + 0.75, pl                                   # ended at 6.65 before
assert pl[0]["tempo"] > 1.0 and pl[0]["start"] == 0.34 and pl[1]["start"] >= pl[0]["start"] + pl[0]["length"]
assert all(x["tempo"] == 1.0 and x["over"] == 0 for x in R.place_lines(live, [1.2, 2.8], 6.7))
far = R.place_lines(live, [1.2, 6.0], 6.7)                                                   # hopeless: fastest, and said
assert far[1]["tempo"] == R.DUB_MAX_TEMPO and far[1]["over"] > 0.3
tight = R.place_lines([{"start": 0.0, "end": 2.0}, {"start": 2.1, "end": 4.0}], [2.6, 1.5], 5.0)
assert tight[0]["start"] + tight[0]["length"] <= 2.1 + 0.3 and tight[1]["start"] >= tight[0]["start"] + tight[0]["length"]
# syllables: enough to compare two lines of one language
assert R.syllables("Hoy arreglamos una silla que ha sobrevivido a tres dueños") > R.syllables("Hoy reparamos una silla de tres dueños")
assert R.syllables("今日は椅子を直します") == 10 and R.syllables("") == 1
assert R._budget(2.92) == 19 and R._budget(0.2) == 3                    # 5.63.3: a target of 6.5 a second
# the translator is given the limit; a shorter second version is asked for and only kept when it is shorter
seen = {}


def fake(system, user, **k):
    seen["system"], seen["user"] = system, json.loads(user)
    if "too long" in system:
        return {"lines": [{"n": 1, "text": "Hoy reparamos una silla de tres dueños"},
                          {"n": 2, "text": seen["user"]["lines"][1]["text"] + " y mucho más"}]}
    return {"lines": [{"n": x["n"], "text": "x"} for x in seen["user"]["lines"]]}


S._llm_json = fake
R.translate_lines([{"start": 2.2, "end": 5.12, "text": "Today we fix a chair."}], "Spanish")
assert seen["user"]["lines"][0]["max_syllables"] == 19 and "max_syllables" in seen["system"]
assert "Every fact stays" in seen["system"]                             # 5.63.3: fitting never drops a fact
got = R.shorten_lines([{"n": 1, "text": "Hoy arreglamos una silla que ha sobrevivido a tres dueños", "original": "o", "max_syllables": 15},
                       {"n": 2, "text": "Bienvenidos al taller", "original": "o", "max_syllables": 5}], "Spanish")
assert got == {1: "Hoy reparamos una silla de tres dueños"}, got                             # the longer "shortening" is dropped
S._llm_json = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("down"))
assert R.shorten_lines([{"n": 1, "text": "a b", "original": "o", "max_syllables": 1}], "Spanish") == {}
# where the voice is first heard: silence, then a tone from 0.7 s (the transcript said 0.34)
wav = tmp / "speech.wav"
ff("-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono:d=0.7", "-f", "lavfi", "-i", "sine=frequency=220:sample_rate=16000:duration=1.2",
   "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono:d=0.3", "-f", "lavfi", "-i", "sine=frequency=220:sample_rate=16000:duration=3.0",
   "-filter_complex", "[0][1][2][3]concat=n=4:v=0:a=1[a]", "-map", "[a]", str(wav))
on = R.speech_onsets(wav, [{"start": 0.34, "end": 1.9}, {"start": 2.2, "end": 5.2}])
assert abs(on[0] - 0.7) < 0.05 and abs(on[1] - 2.2) < 0.05, on
assert R.speech_onsets(tmp / "missing.wav", [{"start": 1.0, "end": 2.0}]) == [1.0]
print("5.63.1 dub timing checks ok")

# ---- 5.63.2: the voice sample goes by the transcript's own times (5.63.1 refused a clip with 4.3 s of speech)
calls = []
S._ffmpeg_ok = lambda *a, **k: calls.append(a)
moved = [{"start": 0.7, "said_from": 0.34, "end": 1.68, "text": "Welcome to the workshop."},
         {"start": 2.2, "end": 5.12, "text": "Today we fix a chair that has outlived three owners."}]
ref, said = R._voice_reference(tmp / "a.wav", moved, tmp)
cuts = [(float(a[1]), float(a[5])) for a in calls if a[0] == "-ss"]
assert len(cuts) == 2 and abs(cuts[0][0] - 0.29) < 0.01 and abs(cuts[0][1] - 1.44) < 0.01, cuts      # from 0.34, not 0.7
assert said.startswith("Welcome") and said.endswith("owners.")
try:
    R._voice_reference(tmp / "a.wav", [{"start": 0.0, "end": 1.0, "text": "x"}, {"start": 2.0, "end": 3.5, "text": "y"}], tmp)
    raise SystemExit("a clip with under 3 s of usable speech must still be refused")
except RuntimeError as exc:
    assert "under 3 s" in str(exc)
print("5.63.2 voice sample checks ok")

# ---- 5.63.3: the line's heard end, and pauses inside a take are shortened before any word is cut
S._llm_json, S._ffmpeg_ok = _real                                       # the stubs above are gone
ends = R.speech_ends(wav, [{"start": 0.7, "end": 1.68}, {"start": 2.2, "end": 5.0}])
assert abs(ends[0] - 1.9) < 0.06 and abs(ends[1] - 5.2) < 0.06, ends     # the tones end at 1.9 and 5.2
assert R.speech_ends(wav, [{"start": 0.7, "end": 1.9}, {"start": 2.2, "end": 5.2}])[0] <= 1.92     # nothing after it: unchanged
assert R.speech_ends(tmp / "missing.wav", [{"start": 1.0, "end": 2.0}]) == [2.0]
gappy = tmp / "gappy.flac"                                              # 0.5 s of voice, 0.7 s pause, 0.8 s of voice
ff("-f", "lavfi", "-i", "sine=frequency=220:sample_rate=48000:duration=0.5", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono:d=0.7",
   "-f", "lavfi", "-i", "sine=frequency=330:sample_rate=48000:duration=0.8", "-filter_complex", "[0][1][2]concat=n=3:v=0:a=1[a]", "-map", "[a]", str(gappy))
tight = R.tighten_take(gappy, tmp / "tight.flac")
assert tight and 1.3 < R._dur(tight) < 1.75, (tight, tight and R._dur(tight))    # 2.0 s -> about 1.64 s, the tones whole
steady = tmp / "steady.flac"
ff("-f", "lavfi", "-i", "sine=frequency=220:sample_rate=48000:duration=1.5", str(steady))
assert R.tighten_take(steady, tmp / "steady_t.flac") is None and not (tmp / "steady_t.flac").exists()   # nothing to gain
src_r = open(os.path.join(os.path.dirname(os.path.abspath(S.__file__)), "reuse.py")).read()
assert src_r.index("tighten_take(takes[i]") < src_r.index("short = shorten_lines(") and "SHORTEN_FLOOR)" in src_r
print("5.63.3 dub fitting checks ok")

# ---- 5.63.3: the plan's places along the length are fitted to the model that was built (the cart, live)
def share(m, q):
    lo, hi = m.bounds
    blo, bhi = A._box_of(q["region"], lo, hi)
    c = trimesh.sample.sample_surface(m, 40000, seed=0)[0]
    return float(np.all((c >= blo) & (c <= bhi), axis=1).mean())


def planned():                                        # as the planner wrote it: the handle is the last tenth
    return [{"id": "body", "region": reg([0.1, 0.9], [0.15, 0.7], [0.05, 0.9])},
            {"id": "handle", "region": reg([0.45, 0.55], [0.3, 1.0], [0.9, 1.0])},
            {"id": "wheel_fl", "region": reg([0.0, 0.3], [0.0, 0.45], [0.7, 0.9])},
            {"id": "wheel_fr", "region": reg([0.7, 1.0], [0.0, 0.45], [0.7, 0.9])},
            {"id": "wheel_rl", "region": reg([0.0, 0.3], [0.0, 0.45], [0.05, 0.25])},
            {"id": "wheel_rr", "region": reg([0.7, 1.0], [0.0, 0.45], [0.05, 0.25])}]


long_cart = cart(True, 0.9)                           # a handle as long as the body, and off to one side
long_cart = trimesh.util.concatenate([g for g in [long_cart]])
b0, b1 = A.bulk_range(long_cart)
assert b0 == 0.0 and 0.35 < b1 < 0.75, (b0, b1)
Q = planned()
before = {q["id"]: share(long_cart, q) for q in Q}
assert before["wheel_fl"] < 0.002 and before["wheel_fr"] < 0.002, before      # under the handle, in empty air
note = A.fit_plan_length(long_cart, Q, "body")
after = {q["id"]: share(long_cart, q) for q in Q}
assert note and "thin part" in note and all(after[k] > 0.01 for k in after), (note, after)
assert next(q for q in Q if q["id"] == "handle")["region"]["left_right"] == [0.0, 1.0]
assert A.fit_plan_length(long_cart, Q, "body") is None                         # once is enough
# nothing sticks out: the plan is left alone; so is a plan whose body runs the whole length (an aircraft, a car)
Q2 = planned()
keep = json.dumps(Q2)
assert A.fit_plan_length(trimesh.creation.box(extents=(0.3, 0.2, 0.5)), Q2, "body") is None and json.dumps(Q2) == keep
whole_len = [{"id": "body", "region": reg([0, 1], [0, 1], [0.0, 1.0])}, {"id": "handle", "region": reg([0.45, 0.55], [0.3, 1.0], [0.9, 1.0])}]
assert A.fit_plan_length(long_cart, whole_len, "body") is None
print("5.63.3 plan length checks ok")

# ---- 5.63.4: an end the plan leaves empty is the body's (live: the rear wheels' places took a bump under the floor)
def zmid(m, q):
    lo, hi = m.bounds
    blo, bhi = A._box_of(q["region"], lo, hi)
    return float((blo[2] + bhi[2]) / 2)


def live_plan():                                      # as the planner wrote it for the 5.63.3 run: 27 % empty behind
    return [{"id": "body", "region": reg([0.05, 0.95], [0.15, 0.7], [0.27, 0.8])},
            {"id": "handle", "region": reg([0.45, 0.55], [0.3, 1.0], [0.8, 1.0])},
            {"id": "wheel_fl", "region": reg([0.0, 0.3], [0.0, 0.45], [0.62, 0.76])},
            {"id": "wheel_fr", "region": reg([0.7, 1.0], [0.0, 0.45], [0.62, 0.76])},
            {"id": "wheel_rl", "region": reg([0.0, 0.3], [0.0, 0.45], [0.31, 0.44])},
            {"id": "wheel_rr", "region": reg([0.7, 1.0], [0.0, 0.45], [0.31, 0.44])}]


Q = live_plan()
was = {q["id"]: zmid(long_cart, q) for q in Q}
assert was["wheel_rl"] > -0.02, was                    # between the axles (the real rear wheels are at z = -0.18)
note = A.fit_plan_length(long_cart, Q, "body")
now = {q["id"]: zmid(long_cart, q) for q in Q}
assert note and "empty" in note and "thin part" in note, note
assert Q[0]["region"]["back_front"][0] == 0.0
assert abs(now["wheel_rl"] + 0.18) < 0.06 and abs(now["wheel_fl"] - 0.18) < 0.06, now
assert all(share(long_cart, q) > 0.01 for q in Q), {q["id"]: share(long_cart, q) for q in Q}
assert A.fit_plan_length(long_cart, Q, "body") is None
# a part of its own behind the body: that part goes to the model's end, and the body starts after it
Q = live_plan() + [{"id": "tow_hook", "region": reg([0.4, 0.6], [0.2, 0.4], [0.1, 0.27])}]
A.fit_plan_length(long_cart, Q, "body")
assert Q[-1]["region"]["back_front"][0] == 0.0 and Q[0]["region"]["back_front"][0] > 0.08, (Q[0], Q[-1])

# ---- 5.63.5: one rule for every plan (live, 5.63.4: the handle overlapped the body in the plan and the wheels poked
# out past both of its ends; neither of the two earlier rules applied, and only the rear wheels were found)
def plan_5634():
    return [{"id": "body", "region": reg([0.1, 0.9], [0.15, 0.45], [0.2, 0.8])},
            {"id": "handle", "name": "Handle", "region": reg([0.45, 0.55], [0.4, 1.0], [0.75, 1.0])},
            {"id": "wheel_fl", "region": reg([0.0, 0.3], [0.0, 0.45], [0.7, 0.9])},
            {"id": "wheel_fr", "region": reg([0.7, 1.0], [0.0, 0.45], [0.7, 0.9])},
            {"id": "wheel_rl", "region": reg([0.0, 0.3], [0.0, 0.45], [0.1, 0.3])},
            {"id": "wheel_rr", "region": reg([0.7, 1.0], [0.0, 0.45], [0.1, 0.3])}]


Q = plan_5634()
assert share(long_cart, Q[2]) < 0.002                  # the front wheels' places: under the handle, in empty air
note = A.fit_plan_length(long_cart, Q, "body")
now = {q["id"]: zmid(long_cart, q) for q in Q}
assert note and "goes to Handle" in note, note
assert abs(now["wheel_rl"] + 0.18) < 0.06 and abs(now["wheel_fl"] - 0.18) < 0.06, now
assert all(share(long_cart, q) > 0.01 for q in Q), {q["id"]: share(long_cart, q) for q in Q}
h = next(q for q in Q if q["id"] == "handle")["region"]
assert h["left_right"] == [0.0, 1.0] and h["bottom_top"] == [0.0, 1.0] and h["back_front"][1] == 1.0
assert max(q["region"]["back_front"][1] for q in Q if q["id"] != "handle") <= h["back_front"][0] + 1e-6   # nothing else there
assert A.fit_plan_length(long_cart, Q, "body") is None
# the handle at the back of the model, the plan the other way round too
back_cart = cart(False, 0.9)
Q = plan_5634()
for q in Q:
    a, b = q["region"]["back_front"]
    q["region"]["back_front"] = [round(1 - b, 4), round(1 - a, 4)]
note = A.fit_plan_length(back_cart, Q, "body")
assert note and "back" in note and all(share(back_cart, q) > 0.01 for q in Q), (note, {q["id"]: share(back_cart, q) for q in Q})
# a model with a thin end that the plan has no part for: that end is left as planned
Q = [{"id": "body", "region": reg([0, 1], [0, 1], [0.0, 1.0])}, {"id": "lid", "region": reg([0.1, 0.9], [0.6, 0.7], [0.1, 0.5])}]
keep = json.dumps(Q)
assert A.fit_plan_length(long_cart, Q, "body") is None and json.dumps(Q) == keep
print("5.63.5 plan fit checks ok")
# a body that already runs to both ends: nothing to do
Q = [{"id": "body", "region": reg([0, 1], [0, 1], [0.03, 0.97])}, {"id": "door", "region": reg([0.9, 1.0], [0.3, 0.8], [0.4, 0.6])}]
assert A.fit_plan_length(trimesh.creation.box(extents=(0.3, 0.2, 0.5)), Q, "body") is None
print("5.63.4 empty end checks ok")

# ---- 5.63.4: a hinge lies where the part meets its parent (live: the cart's handle was hinged at its far tip)
body_m = trimesh.creation.box(extents=(0.30, 0.12, 0.50), transform=TM.translation_matrix((0, 0.16, 0)))
body_m = body_m.subdivide().subdivide().subdivide()
pole = trimesh.creation.box(extents=(0.03, 0.03, 0.4), transform=TM.translation_matrix((0, 0.2, 0.45))).subdivide().subdivide()
diag = float(np.linalg.norm(trimesh.util.concatenate([body_m, pole]).extents))
tip = np.array([0.0, 0.185, 0.65])                    # "front bottom" of the pole's own box: its free end
at = A.hinge_at_contact(pole, body_m, tip, np.array([1.0, 0, 0]), diag)
assert at is not None and abs(at[2] - 0.25) < 0.03 and abs(at[1] - 0.2) < 0.03, at
assert A.hinge_at_contact(pole, body_m, np.array([0.0, 0.185, 0.25]), np.array([1.0, 0, 0]), diag) is None   # there already
# a lid lies on the body along its whole rim: whichever edge the plan names is near a touching point
lid = trimesh.creation.box(extents=(0.30, 0.01, 0.50), transform=TM.translation_matrix((0, 0.225, 0))).subdivide().subdivide().subdivide()
for edge_z in (-0.25, 0.25):
    assert A.hinge_at_contact(lid, body_m, np.array([0.0, 0.22, edge_z]), np.array([1.0, 0, 0]), diag) is None
# a part that touches nothing keeps the plan's hinge
far_part = pole.copy(); far_part.apply_translation((0, 0.5, 0))
assert A.hinge_at_contact(far_part, body_m, tip + (0, 0.5, 0), np.array([1.0, 0, 0]), diag) is None
# the pivot that was found is used, and the part turns about it
piv, tr, pose, info = A.joint_track({"joint": {"type": "hinge", "axis": "left_right", "edge": "front bottom", "opens": "up",
                                               "degrees": 60.0}}, *pole.bounds, pole.centroid, *body_m.bounds, pivot_at=at)
assert np.allclose(piv, at) and np.allclose(pose[:3, :3] @ at + pose[:3, 3], at, atol=1e-9)
print("5.63.4 hinge checks ok")

# ---- 5.63.4: a slow take may be brought up to a normal pace (live: line 1 ended 0.4 s after the speaker)
assert R.tempo_cap("Bienvenidos al taller.", 2.09) == R.DUB_SLOW_TEMPO                    # under 4 syllables a second
assert R.tempo_cap("Hoy arreglamos una silla que ha sobrevivido a tres dueños.", 2.9) == R.DUB_MAX_TEMPO   # a normal pace
mid = R.tempo_cap("Hoy arreglamos una silla que ha sobrevivido a tres dueños.", 4.1)
assert R.DUB_MAX_TEMPO < mid < R.DUB_SLOW_TEMPO, mid
heard = [{"start": 0.74, "end": 1.9}, {"start": 2.26, "end": 5.3}]                        # the live clip, as heard
takes_s = [2.09, 4.1]                                                                       # the live takes, pauses shortened
texts = ["Bienvenidos al taller.", "Hoy arreglamos una silla que ha sobrevivido a tres dueños."]
old = R.place_lines(heard, takes_s, 6.734)
new = R.place_lines(heard, takes_s, 6.734, caps=[R.tempo_cap(t, d) for t, d in zip(texts, takes_s)])
end = lambda pl: pl["start"] + pl["length"]
assert end(new[0]) <= 1.9 + 0.3 and new[1]["start"] <= 2.3 and end(new[1]) <= 5.3 + 0.3, new
assert end(old[1]) > end(new[1]) + 0.2, (old, new)
assert R.own_room({"start": 1.0, "end": 3.0}) == 2.2
print("5.63.4 dub pace checks ok")
