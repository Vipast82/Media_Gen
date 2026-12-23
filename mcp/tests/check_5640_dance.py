"""5.64.0: Wan Dancer. Energy reaches the pass that decides the dance, and the plan can be made in full steps."""
import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build"))
d = tempfile.mkdtemp()
os.environ.setdefault("STATE_DIR", d + "/st"); os.environ.setdefault("OUTPUT_ROOT", d + "/out")
import server as S  # noqa: E402,F401
import bodymotion as B  # noqa: E402

names = {"image": "p.png", "audio": "s.wav"}
base = {"width": 480, "height": 832, "seconds": 5, "style": "street", "seed": 7}
by = lambda g, cls: [(k, v) for k, v in g.items() if v["class_type"] == cls]

# the quick plan is ComfyUI's template as before: lightx2v at 3, 6 steps, CFG 1
q = B.build_dancer(dict(base, energy="medium"), "pre", names)
assert q["11"]["inputs"]["strength_model"] == 3.0 and q["12"]["inputs"]["model"] == ["11", 0]
assert q["20"]["inputs"]["steps"] == 6 and q["18"]["inputs"]["cfg"] == 1.0
assert B.build_dancer(dict(base, energy="medium", plan="quick"), "pre", names) == q
# the careful plan: no speed-up LoRA on the global model, 25 steps, CFG 5 (the negative prompt applies again)
c = B.build_dancer(dict(base, energy="medium", plan="careful"), "pre", names)
assert "11" not in c and c["12"]["inputs"]["model"] == ["10", 0] and c["13"]["inputs"]["model"] == ["12", 0]
assert c["20"]["inputs"]["steps"] == 25 and c["18"]["inputs"]["cfg"] == 5.0 and c["12"]["inputs"]["shift"] == 5.0
assert "静" in c["t3"]["inputs"]["text"]                       # "static" is in the negative prompt the plan now hears
# the local pass is the same in both: lightx2v at 1.03, 6 steps, CFG 1, its own cut of the song
for g in (q, c):
    assert g["32"]["inputs"]["strength_model"] == 1.03 and g["40"]["inputs"]["steps"] == 6 and g["41"]["inputs"]["cfg"] == 1.0
    assert g["37"]["inputs"]["audio_inject_scale"] == 1.0 and g["37"]["inputs"]["audio"] == ["30", 2]
    assert len(by(g, "WanDancerVideo")) == 2 and all(v["inputs"]["length"] == 149 for _, v in by(g, "WanDancerVideo"))
# energy: how hard the music drives the plan (it was 1.0 at every setting), rising with the setting
drive = [B.build_dancer(dict(base, energy=e), "pre", names)["14"]["inputs"]["audio_inject_scale"] for e in ("low", "medium", "high", "max")]
assert drive == sorted(drive) and drive[1] == 1.0 and drive[0] < 1.0 < drive[2] < drive[3] <= 2.0, drive
# ... and the local prompt in the wording of the model's own captions: average and largest amplitude, frame rate
texts = {e: B.build_dancer(dict(base, energy=e), "pre", names)["33"]["inputs"]["text"] for e in ("low", "medium", "high", "max")}
assert texts["medium"].endswith(",图像清晰程度高,人物动作平均幅度中等,人物动作最大幅度中等。, 帧率是30fps。"), texts["medium"]
assert "最大幅度最大" in texts["max"] and "平均幅度低" in texts["low"] and len(set(texts.values())) == 4
assert texts["medium"].startswith("一个人正在跳舞，舞蹈种类是街舞")
# the global prompt carries the style and the node's own frame-rate words, as before
assert q["15"]["inputs"]["string_a"] == "一个人正在跳舞，舞蹈种类是街舞" and q["15"]["inputs"]["string_b"] == ["14", 1]
# two jobs that differ in the plan are not timed as one kind of job
a = {"tool": "generate_dance_video", "workflow": "dance_music", "params": {"plan": "quick"}}
b = {"tool": "generate_dance_video", "workflow": "dance_music", "params": {"plan": "careful"}}
assert S._eta_signature(a) != S._eta_signature(b)
print("check_5640_dance: all passed")
