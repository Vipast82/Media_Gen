"""5.46.0: bodymotion.py - Wan Animate 2 / Wan Dancer / Wan 2.2 S2V graphs, windows, tools, runners (faked steps)."""
import json, os, sys, tempfile, subprocess
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "build"))
from pathlib import Path
import server as S
import bodymotion as B

ok = 0
def check(c, msg):
    global ok
    assert c, msg
    ok += 1

def links_ok(g):
    for nid, node in g.items():
        for k, v in node["inputs"].items():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[1], int):
                assert str(v[0]) in g, (nid, k, v)
    return True

names = {"image": "a.png", "pose": "p.mp4", "prev": "b.png", "audio": "s.wav", "soundtrack": "s.wav"}
ga = B.build_animate2({"prompt": "x", "length": 77, "width": 480, "height": 832, "seed": 1}, "pre", names)
g1 = B.build_animate2({"prompt": "x", "length": 77, "width": 480, "height": 832, "seed": 1}, "pre",
                      {"image": "a.png", "pose": "p.mp4"})
gd = B.build_dancer({"width": 480, "height": 832, "seconds": 15, "style": "latin", "energy": "high", "seed": 1}, "pre", names)
gs = B.build_s2v({"prompt": "x", "width": 480, "height": 832, "seconds": 20, "seed": 1}, "pre", names)
for g in (ga, g1, gd, gs):
    check(links_ok(g), "links point at nodes")
check("continue_motion" in ga["20"]["inputs"] and "26" in ga, "later windows continue and drop the repeated frame")
check("continue_motion" not in g1["20"]["inputs"] and "26" not in g1, "the first window starts fresh")
check(gd["30"]["inputs"]["num_segments"] == 3 and "拉丁舞" in gd["33"]["inputs"]["text"], "dancer: 15 s = 3 pieces, latin")
ext = [k for k, v in gs.items() if v["class_type"] == "WanSoundImageToVideoExtend"]
check(len(ext) == B.s2v_chunks(20) - 1 == 4, f"s2v: 20 s = 5 chunks ({len(ext)} extends)")
check(B.a2_windows(77) == [77] and sum(B.a2_windows(320)) - (len(B.a2_windows(320)) - 1) >= 320, "animate windows cover")
check(all((n - 1) % 4 == 0 for n in B.a2_windows(333)), "windows are 4k+1")

# static schema check against the 0.47.3 source (when the dump is present)
oi_path = Path(os.environ.get("OI_STATIC", "") or "/nonexistent")   # a static dump of node inputs
if oi_path.is_file():
    oi = json.loads(oi_path.read_text())
    for g in (ga, gd, gs):
        for nid, node in g.items():
            spec = oi.get(node["class_type"])
            classic = {"ModelSamplingSD3", "CLIPLoader", "CLIPTextEncode", "VAELoader", "CLIPVisionLoader", "LoadImage",
                       "CLIPVisionEncode", "KSamplerSelect", "VAEDecode", "SaveImage", "KSampler", "LoraLoaderModelOnly",
                       "UNETLoader", "ConditioningZeroOut", "LatentCut", "LatentConcat", "SaveVideo"}
            assert spec is not None or node["class_type"] in classic, f"unknown node {node['class_type']}"
            if not spec or node["class_type"] in classic:
                continue                                  # classic node: not parsed statically
            for k in node["inputs"]:
                base = k.split(".")[0]
                assert base in spec, (node["class_type"], k)
            if node["class_type"].startswith("Wan"):
                for k, d in spec.items():
                    assert d["optional"] or k in node["inputs"] or k in ("batch_size",) and node["class_type"].startswith("WanDancer"), \
                        (node["class_type"], "missing", k)
    print("  graphs checked against the 0.47.3 node definitions")

# tools: consent and the likeness check
tool = lambda n: getattr(S.mcp._tool_manager.get_tool(n).fn, "__wrapped__", S.mcp._tool_manager.get_tool(n).fn)
tmp = Path(tempfile.mkdtemp())
from PIL import Image
Image.new("RGB", (600, 1000), (120, 90, 60)).save(tmp / "me.png")
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=320x240:r=24:d=6", "-f", "lavfi", "-i",
                "sine=d=6", "-shortest", "-pix_fmt", "yuv420p", str(tmp / "dance.mp4")], check=True)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=d=40", str(tmp / "song.wav")], check=True)
S._media = lambda ref, kind, what: str(ref)
try:
    tool("generate_dance_video")(photo=str(tmp / "me.png"), library="personal", music=str(tmp / "song.wav"),
                                 likeness_consent=False)
    check(False, "consent")
except ValueError as e:
    check("likeness_consent" in str(e), "consent required")
B.likeness_check = lambda p: "the photo looks like it shows someone under 18"
try:
    tool("generate_singing_video")(photo=str(tmp / "me.png"), audio=str(tmp / "song.wav"), library="personal",
                                   likeness_consent=True)
    check(False, "minor")
except ValueError as e:
    check("under 18" in str(e), "a minor is refused")
B.likeness_check = lambda p: None
B.full_body = lambda p: True
j = S.capture_job("generate_dance_video", photo=str(tmp / "me.png"), library="personal", likeness_consent=True,
                  dance_video=str(tmp / "dance.mp4"))
check(j["workflow"] == "dance_copy" and abs(j["params"]["seconds"] - 6) < 0.3, "copy mode takes the clip's length")
j = S.capture_job("generate_dance_video", photo=str(tmp / "me.png"), library="personal", likeness_consent=True,
                  music=str(tmp / "song.wav"), seconds=12, style="tap", engine="dancer")     # 5.65.1: by request only
check(j["workflow"] == "dance_music" and j["params"]["seconds"] == 10, "music mode rounds to 5 s")
j = S.capture_job("generate_singing_video", photo=str(tmp / "me.png"), audio=str(tmp / "song.wav"),
                  library="personal", likeness_consent=True, audio_start_seconds=30)
check(j["workflow"] == "s2v_long" and abs(j["params"]["seconds"] - 10) < 0.6, "singing: the rest of the audio")

# runners with the ComfyUI steps faked
store = {}
S._get = lambda jid: store.get(jid)
S._update = lambda jid, **kw: store.setdefault(jid, {}).update(kw)
S.STATE_DIR = tmp
S._dest = lambda lib, kind: tmp
S._url = lambda p: str(p)
S._sidecar = lambda *a, **k: None
S.fit_picture = lambda *a, **k: None
import gameassets as GA
def fake_step(client, jid, key, builder, params, inputs, kind="images", suffix=".png"):
    out = tmp / f"{jid}_{key}{suffix}"
    secs = float(params.get("seconds") or 3)
    if suffix == ".mp4":
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=red:s=480x832:r=16:d={secs}",
                        "-pix_fmt", "yuv420p", str(out)], check=True)
    return out
GA._comfy_step = fake_step
kids = {}
def create_child(jid, spec):
    cid = f"c{len(kids)}"
    kids[cid] = spec
    store[cid] = {"id": cid, **spec, "status": "queued"}
    return cid
def run_child(client, cid, label):
    spec = kids[cid]
    if spec["tool"] == "generate_video":            # the LTX reference dance (5.46.3)
        store[cid].update(status="done", files={"mp4": str(tmp / "dance.mp4")})
        return store[cid]
    ln = spec["params"]["length"]
    fr = []
    for i in range(ln - (1 if spec["params"]["inputs"].get("prev") else 0)):
        f = tmp / f"{cid}_{i:04d}.png"
        Image.new("RGB", (480, 832), (10, 20, 30)).save(f)
        fr.append(str(f))
    store[cid].update(status="done", frames=fr)
    return store[cid]
S.create_child, S.run_child = create_child, run_child
for jid, wf, p in (("d1", "dance_copy", S.capture_job("generate_dance_video", photo=str(tmp / "me.png"), library="personal",
                                                   likeness_consent=True, dance_video=str(tmp / "dance.mp4"), smooth=False)["params"]),
                   ("d2", "dance_music", S.capture_job("generate_dance_video", photo=str(tmp / "me.png"), library="personal",
                                                    likeness_consent=True, music=str(tmp / "song.wav"), seconds=5)["params"]),
                   ("d3", "s2v_long", dict(S.capture_job("generate_singing_video", photo=str(tmp / "me.png"),
                                                       audio=str(tmp / "song.wav"), library="personal", likeness_consent=True,
                                                       seconds=4, vocal_stem="off", smooth=False)["params"]))):
    store[jid] = {"id": jid, "tool": "x", "name": jid, "library": "personal", "status": "queued", "params": p}
    S.LOCAL_RUNNERS[wf](None, jid)
    d = store[jid]
    check(d["status"] == "done" and Path(d["files"]["mp4"]).is_file(), f"{wf} finishes")
    dur = float(S._probe(d["files"]["mp4"]).get("duration") or 0)
    check(abs(dur - float(p["seconds"])) < 0.5, f"{wf}: {dur:.2f} s for {p['seconds']} s")
check(len([k for k in kids]) == len(B.a2_windows(round(6 * 16))), "one child per window")
# 5.46.3: a close-up photo (or a style Wan Dancer does not know) dances by copying an LTX reference dance
B.full_body = lambda p: False
S.capture_job = S.capture_job
j = S.capture_job("generate_dance_video", photo=str(tmp / "me.png"), library="personal", likeness_consent=True,
                  music=str(tmp / "song.wav"), seconds=6, style="latin", smooth=False)
check(j["workflow"] == "dance_copy" and "dance" not in j["params"]["inputs"], "close-up photo: the copy route")
B.full_body = lambda p: True
j2 = S.capture_job("generate_dance_video", photo=str(tmp / "me.png"), library="personal", likeness_consent=True,
                   music=str(tmp / "song.wav"), seconds=6, style="country")
check(j2["workflow"] == "dance_copy", "a style Wan Dancer does not know: the copy route")
try:
    S.capture_job("generate_dance_video", photo=str(tmp / "me.png"), library="personal", likeness_consent=True,
                  music=str(tmp / "song.wav"), style="country", engine="dancer")
    check(False, "dancer style")
except ValueError as e:
    check("Wan Dancer knows" in str(e), "dancer refuses an unknown style")
check("line dance" in B.reference_dance_prompt("country") and "head to feet" in B.reference_dance_prompt("latin"),
      "reference prompts")
_u2p = S._url_to_path
S._url_to_path = lambda u: Path(u) if str(u).startswith("/") and Path(u).is_file() else _u2p(u)
store["d4"] = {"id": "d4", "tool": "x", "name": "d4", "library": "personal", "status": "queued", "params": j["params"]}
kids_before = set(kids)
S.LOCAL_RUNNERS["dance_copy"](None, "d4")
d = store["d4"]
new = [kids[k]["tool"] for k in kids if k not in kids_before]
check(d["status"] == "done" and new[0] == "generate_video" and all(t != "generate_video" for t in new[1:]),
      f"the reference is made first, then copied ({new})")
check(any("LTX made a latin dance" in n for n in d["notes"]), "the note says so")
print(f"check_bodymotion: {ok} checks passed")

# create_clone_music_video: parts, shot list, and the whole job with every step faked
import clonevideo as C
words = [{"w": "la", "s": 17.1, "e": 17.5}, {"w": "la", "s": 18.0, "e": 30.0}, {"w": "da", "s": 37.0, "e": 55.0},
         {"w": "oh", "s": 56.0, "e": 75.0}]
pts = C.parts_from_words(words, 90.0, ["Sherry", "Rodney"])
check([p["who"] for p in pts] == ["dance", "Sherry", "dance", "Rodney", "dance"], f"parts from words {pts}")
check(pts[0]["start"] == 0 and pts[-1]["end"] == 90.0 and all(a["end"] == b["start"] for a, b in zip(pts, pts[1:])),
      "the parts cover the song without gaps")
sl = C.shot_list([{"start": 0, "end": 17, "who": "dance"}, {"start": 17, "end": 37, "who": "Sherry"},
                  {"start": 37, "end": 47, "who": "both"}], ["Sherry", "Rodney"], ["a snowy barn"])
check(all(C.SHOT_MIN - 0.01 <= s["end"] - s["start"] <= C.SHOT_MAX + 0.01 for s in sl), "shot lengths 3-10 s")
check({s["kind"] for s in sl} == {"dance", "broll", "close", "body"}, f"every kind used {[s['kind'] for s in sl]}")
check([s["who"] for s in sl if s["start"] >= 37] == ["Sherry", "Rodney"], "shared parts alternate the singers")
check(abs(sum(s["end"] - s["start"] for s in sl) - 47) < 0.01, "the shots cover the song")
# the job
store.clear(); kids.clear()
Image.new("RGB", (600, 1000), (90, 60, 40)).save(tmp / "him.png")
fake_jobs = {}
def cap(tool, **kw):
    return {"tool": tool, "workflow": tool, "kind": "x", "library": "personal", "name": kw.get("name") or tool,
            "model_label": "x", "params": kw}
def create_child2(jid, spec):
    cid = f"k{len(kids):03d}"
    kids[cid] = spec
    return cid
def run_child2(client, cid, label):
    spec = kids[cid]
    t, kw = spec["tool"], spec["params"]
    out = tmp / f"{cid}.mp4"
    if t == "separate_stems":
        return {"id": cid, "files": {"vocals_flac": str(tmp / "song.wav")}}
    if t == "transcribe_media":
        wf = tmp / f"{cid}.json"
        wf.write_text(json.dumps({"words": [{"w": "hey", "s": 5.0, "e": 14.0}, {"w": "ho", "s": 20.0, "e": 34.0}]}))
        return {"id": cid, "files": {"words_json": str(wf)}}
    secs = float(kw.get("seconds") or kw.get("duration_seconds") or 5)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=blue:s=480x832:r=25:d={secs}",
                    "-pix_fmt", "yuv420p", str(out)], check=True)
    return {"id": cid, "files": {"mp4": str(out)}}
S.capture_job, S.create_child, S.run_child = cap, create_child2, run_child2
S._url_to_path = lambda u: Path(u)
import reuse as R
R._as_upload = lambda src, name: str(src)
store["v1"] = {"id": "v1", "tool": "create_clone_music_video", "name": "mv", "library": "personal", "status": "queued",
               "params": {"characters": [{"name": "Sherry", "key": "sherry", "photo": str(tmp / "me.png"),
                                          "body_photo": str(tmp / "me.png"), "look": ""},
                                         {"name": "Rodney", "key": "rodney", "photo": str(tmp / "him.png"),
                                          "body_photo": str(tmp / "him.png"), "look": ""}],
                          "duration": 40.0, "size": "vertical", "sharpen": True, "dance_style": "street",
                          "dance_energy": "medium", "seed": 3, "prompt": "", "inputs": {"song": str(tmp / "song.wav")}}}
C.run_clone_video(None, "v1")
d = store["v1"]
check(d["status"] == "done" and "mp4" in d["files"], "the clone video job finishes")
tools = [k["tool"] for k in kids.values()]
check(tools[0] == "separate_stems" and tools[1] == "transcribe_media" and tools[-1] == "edit_video", f"step order {tools}")
check({"generate_video", "generate_singing_video", "generate_dance_video", "upscale_video"} <= set(tools), "every engine used")
ed = [k for k in kids.values() if k["tool"] == "edit_video"][0]["params"]
check(abs(sum(c["duration"] for c in ed["clips"]) - 40.0) < 0.01 and ed["keep_clip_audio"] is False, "the edit covers the song")
sh = d["prod"]["shots"]
check(sh[0]["kind"] == "dance" and sh[0]["start"] == 0, "the intro is danced")
check(all(k["params"].get("likeness_consent") for k in kids.values() if k["tool"] in ("generate_singing_video", "generate_dance_video")),
      "consent passed to the steps")
check(any(k["tool"] == "generate_video" and str(k["params"].get("name", "")).endswith("_moves") for k in kids.values())
      and all(k["params"].get("dance_video") for k in kids.values() if k["tool"] == "generate_dance_video"),
      "5.46.3: dance shots copy one LTX reference dance")
print(f"check_bodymotion (with clone video): {ok} checks passed")
