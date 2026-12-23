"""5.64.0: several shots in one LTX-2.5 clip: one paragraph, each cut said in words, the prompt used as written."""
import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build"))
d = tempfile.mkdtemp()
os.makedirs(d + "/st/jobs", exist_ok=True); os.makedirs(d + "/out", exist_ok=True)
os.environ.setdefault("STATE_DIR", d + "/st"); os.environ.setdefault("OUTPUT_ROOT", d + "/out")
import server as S  # noqa: E402

base = "Mara, a keeper in a yellow oilskin, in a stone lighthouse at night, storm light"
two = S.multishot_prompt(base, ["Wide shot of Mara climbing the spiral stairs, boots ringing on iron", "Close-up of Mara's hands lighting the lamp; the flame hisses."])
assert two.startswith(base + ". Wide shot of Mara climbing") and two.count("cuts hard to a new shot") == 1
assert two.endswith("the flame hisses.") and "\n" not in two and "1." not in two            # prose, no list
four = S.multishot_prompt(base + ".", ["A.", "B!", "C", 'D says "go"'])
assert four == base + '. A. The view cuts hard to a new shot. B! A hard cut follows. C. The view cuts one last time. D says "go"'
three = S.multishot_prompt(base, ["A", "B", "C"])
assert three.count("The view cuts hard to a new shot.") == 1 and three.count("The view cuts one last time.") == 1
for bad in (["one"], ["a", "b", "c", "d", "e"], "a string", []):
    try:
        S.multishot_prompt(base, bad); raise SystemExit("accepted " + repr(bad))
    except ValueError:
        pass
# through the tool: the rewriter is off, no DFR (its frame-doubling would blend the cuts), room for every shot
S.load_state()
lib = "personal"
got = {}
real = (S.submit, S._check_library, S.video_engine, S._llm_ready)
S.submit = lambda **k: got.update(k) or "queued"
S._check_library = lambda x: x
S.video_engine = lambda p: "ltx2.5"
S._llm_ready = lambda: True
try:
    S.generate_video(base, lib, multi_shot=["Wide shot of Mara on the stairs", "Close-up of the lamp", "Wide shot of the beam over the sea"], quality_level="best")
    p = got["params"]
    assert p["enhance"] is False and p.get("dfr") is None and p["multi_shots"] == 3 and p["mode"] == "t2v"
    assert p["duration"] == 9.9 and "The view cuts one last time." in p["prompt"] and "3 shots" in got["model_label"]
    S.generate_video(base, lib, multi_shot=["A", "B"], duration_seconds=8)
    assert got["params"]["duration"] == 8.0 and got["params"]["multi_shots"] == 2
    S.generate_video(base, lib)                                    # an ordinary clip is as it was
    assert "multi_shots" not in got["params"] and got["params"]["enhance"] is True and got["params"]["duration"] == 5.0
    for kw in ({"engine": "longcat"}, {"engine": "infinitetalk"}, {"engine": "ltx2.3"}):
        try:
            S.generate_video(base, lib, multi_shot=["A", "B"], **kw); raise SystemExit("accepted " + repr(kw))
        except ValueError as e:
            assert "multi_shot" in str(e)
    S.video_engine = lambda p: "ltx2.3"
    try:
        S.generate_video(base, lib, multi_shot=["A", "B"]); raise SystemExit("accepted without LTX-2.5")
    except ValueError as e:
        assert "LTX-2.5" in str(e)
finally:
    S.submit, S._check_library, S.video_engine, S._llm_ready = real
print("check_5640_multishot: all passed")
