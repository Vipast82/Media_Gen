"""5.63.0 (code review of the server, findings S-03, S-04, S-05, S-06, S-07, S-11, S-12, S-13, S-15 and the low
ones S-17, S-18, S-19, S-22, S-30): the job store, the finishers, the idle release, the singer and LeVo clients, the
model download list, link fetches and the tool-argument layer.
No network, no GPU (ffmpeg makes two small test files). Run:
d=$(mktemp -d); STATE_DIR=$d/st OUTPUT_ROOT=$d/out python3 mcp/tests/check_5630_server.py"""
import asyncio, importlib.util, json, logging, os, queue, shutil, subprocess, sys, tempfile, threading, time, types
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
tmp = Path(tempfile.mkdtemp(prefix="mg5630_"))
os.environ.update(COMFY_URL="http://127.0.0.1:9", PUBLIC_BASE_URL="http://192.0.2.9:8190", PROMPT_LLM_URL="",
                  SINGER_URL="", LEVO_URL="", SINGER_DIR=str(tmp / "singer"), COMFY_MODELS_DIR=str(tmp / "models"),
                  WORKFLOW_DIR=str(REPO / "mcp" / "workflows"), COMFY_IDLE_FREE_SECONDS="600")
os.environ.pop("ALLOWED_HOSTS", None)
sys.path.insert(0, str(REPO / "mcp" / "build"))
import httpx  # noqa: E402
from PIL import Image  # noqa: E402
import server as S  # noqa: E402
import private as P  # noqa: E402
import mcp_compat as MC  # noqa: E402
import models as M  # noqa: E402
import bench  # noqa: E402
from mcp.server.fastmcp.exceptions import ToolError  # noqa: E402

ok = 0


def check(cond, msg):
    global ok
    assert cond, msg
    ok += 1


# ---------------------------------------------------------------- S-11: the idle timer counts from the start
check(isinstance(S._gpu_last_used["t"], float) and time.time() - S._gpu_last_used["t"] < 600,
      "the idle release is armed at start, not only after the first GPU job")

logging.disable(logging.CRITICAL)
S.load_state()
S.finisher = None                  # no brand kit / quality hand-off in these checks
S.MIN_FREE_GB = 0
S.create_library("vault", "private", "x")
COMFY_OUT = S.OUTPUT_ROOT / S.COMFY_OUTPUT_SUBDIR
_seq = [0]


def new_job(jid, tool="generate_image", library="vault", kind="image", workflow="klein_t2i", name="pic", **extra):
    _seq[0] += 1
    job = {"id": jid, "tool": tool, "workflow": workflow, "kind": kind, "library": library, "name": name,
           "model": "FLUX 3 Klein", "params": {"prompt": "p", "seed": 1}, "status": "running", "created": S.now(),
           "seq": _seq[0], "files": {}, "error": None, **extra}
    with S._lock:
        S._jobs[jid] = job
        S._save(job)
    return job


def comfy_pictures(jid, n):
    src = COMFY_OUT / "mcp" / jid
    src.mkdir(parents=True, exist_ok=True)
    items = []
    for k in range(n):
        Image.new("RGB", (64, 64), (k * 50 + 5, int(jid[-2:], 16), 30)).save(src / f"image_{k:05d}_.png")
        items.append({"filename": f"image_{k:05d}_.png", "subfolder": f"mcp/{jid}", "type": "output"})
    return items


def lib_files(jid):
    return sorted(f.name for f in (S.OUTPUT_ROOT / "vault").rglob("*") if f.is_file() and jid[:8] in f.name)


# ---------------------------------------------------------------- S-03: every kept picture and clip is age-checked
seen, bad = [], set()
real_picture_minor, real_video_minor = P.picture_minor, P.video_minor
P.picture_minor = lambda path, fail_closed=True: (seen.append(Path(path).name), Path(path).name in bad)[1]
tok = S.PRIVATE_OK.set(True)

# 1. a picture job at the best level: the main picture and its three alternates are all asked about
it = comfy_pictures("b00000000001", 4)
new_job("b00000000001")
S.finish_image("b00000000001", {"outputs": {"9": {"images": [it[0]]}}}, alternates=it[1:4])
j = S._get("b00000000001")
check(j["status"] == "done" and sorted(j["files"]) == ["alt1", "alt2", "alt3", "png"], f"all kept: {j['files']}")
check(sorted(seen) == ["pic_b0000000.png", "pic_b0000000_alt1.png", "pic_b0000000_alt2.png", "pic_b0000000_alt3.png"],
      f"the age check saw the main picture and every alternate: {seen}")

# 2. an alternate that does not pass is deleted and left out, with a note; the job itself is done
seen.clear(); bad.add("pic_b0000002_alt2.png")
it = comfy_pictures("b00000020002", 4)
new_job("b00000020002")
S.finish_image("b00000020002", {"outputs": {"9": {"images": [it[0]]}}}, alternates=it[1:4])
j = S._get("b00000020002")
check(j["status"] == "done" and sorted(j["files"]) == ["alt1", "alt3", "png"], f"the failed alternate is not listed: {j['files']}")
check("pic_b0000002_alt2.png" not in lib_files("b00000020002"), "and it is not on disk")
check(any("pic_b0000002_alt2.png" in n and "age check" in n for n in j.get("notes") or []), f"the job says so: {j.get('notes')}")

# 3. the main picture does not pass: the job fails and nothing of it stays (files, sidecar, unmoved takes)
seen.clear(); bad.add("pic_b0000003.png")
it = comfy_pictures("b00000030003", 5)             # the fifth take is never moved: it must not stay in ComfyUI's folder
new_job("b00000030003")
S.finish_image("b00000030003", {"outputs": {"9": {"images": [it[0]]}}}, alternates=it[1:4])
j = S._get("b00000030003")
check(j["status"] == "failed" and "not kept" in (j.get("error") or "") and j["files"] == {}, f"refused: {j['status']} {j.get('error')}")
check(lib_files("b00000030003") == [], f"nothing of the job is left in the library: {lib_files('b00000030003')}")
check(not (COMFY_OUT / "mcp" / "b00000030003").exists(), "nor in ComfyUI's output folder")
check(any("age check" in n for n in j.get("notes") or []), "with a note")

# 4. the check cannot run (no vision model): fail closed, nothing is kept
P.picture_minor = real_picture_minor
S._llm_ready = lambda: False
it = comfy_pictures("b00000040004", 2)
new_job("b00000040004")
S.finish_image("b00000040004", {"outputs": {"9": {"images": [it[0]]}}}, alternates=it[1:2])
j = S._get("b00000040004")
check(j["status"] == "failed" and lib_files("b00000040004") == [], f"a file that cannot be checked is not kept: {j['status']} {lib_files('b00000040004')}")
P.picture_minor = lambda path, fail_closed=True: (seen.append(Path(path).name), Path(path).name in bad)[1]

# 5. a pipeline's step (a job with a parent) is checked like any other job
seen.clear()
it = comfy_pictures("b00000050005", 1)
new_job("b00000050005", parent="b00000000001")
S.finish_image("b00000050005", {"outputs": {"9": {"images": [it[0]]}}})
check(seen == ["pic_b0000005.png"] and S._get("b00000050005")["status"] == "done", f"a step's picture is checked: {seen}")
seen.clear(); bad.add("pic_b0000006.png")
it = comfy_pictures("b00000060006", 1)
new_job("b00000060006", parent="b00000000001")
S.finish_image("b00000060006", {"outputs": {"9": {"images": [it[0]]}}})
j = S._get("b00000060006")
check(j["status"] == "failed" and j.get("age_gate") == "failed" and lib_files("b00000060006") == [], "a step that fails the check is not kept")
try:
    S.run_child(None, "b00000060006", "candidate 1")
    check(False, "its pipeline must hear about it")
except RuntimeError as exc:
    check("not kept" in str(exc), f"the pipeline gets the reason: {exc}")

# 6. an unchanged file, or a copy of one that passed, is not asked about again; a new file is
seen.clear()
src = S._url_to_path(S._get("b00000000001")["files"]["png"])
cp = src.with_name("pic_b0000007.png")
shutil.copy2(src, cp)
fresh = src.with_name("pic_b0000007_new.png")
Image.new("RGB", (48, 48), (7, 7, 7)).save(fresh)
new_job("b00000070007")
S._update("b00000070007", status="done", files={"png": S._url(cp), "extra": S._url(fresh)})
check(seen == ["pic_b0000007_new.png"], f"only the new file is asked about: {seen}")
seen.clear()
sheet = src.with_name("pic_b0000007_sheet.jpg")
Image.new("RGB", (48, 48), (9, 1, 1)).save(sheet)
S.age_mark_ok(sheet)
check(S.age_check_file(sheet) and seen == [], "a sheet made of passed pictures can be marked as passed")

# 7. an ordinary library is not checked at all, and files that are not pictures or clips are left alone
seen.clear()
it = comfy_pictures("b00000080008", 2)
new_job("b00000080008", library="personal")
S.finish_image("b00000080008", {"outputs": {"9": {"images": [it[0]]}}}, alternates=it[1:2])
check(seen == [] and S._get("b00000080008")["status"] == "done", "no age check outside private libraries")
txt = S._dest("vault", "image") / "pic_b0000009_prompt.txt"
txt.write_text("words")
new_job("b00000090009")
S._update("b00000090009", status="done", files={"prompt_txt": S._url(txt)})
check(seen == [] and S._get("b00000090009")["files"] == {"prompt_txt": S._url(txt)}, "a text file is not a picture")

# 8. clips: the main clip and its alternate; a long (joined) video is looked at on more frames
clip_src = tmp / "clip.mp4"
r = subprocess.run([S.FFMPEG, "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=160x96:rate=8:duration=1",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-shortest", str(clip_src)], capture_output=True, text=True)
check(r.returncode == 0 and clip_src.is_file(), f"ffmpeg made the test clip: {r.stderr[-200:]}")
vseen = []
P.video_minor = lambda path, frames=3: (vseen.append((Path(path).name, frames)), Path(path).name in bad)[1]


def comfy_clips(jid, n):
    srcd = COMFY_OUT / "mcp" / jid
    srcd.mkdir(parents=True, exist_ok=True)
    items = []
    for k in range(n):
        data = clip_src.read_bytes() + jid.encode() + bytes([k])     # different bytes per take; ffprobe still reads it
        (srcd / f"video_{k:05d}_.mp4").write_bytes(data)
        items.append({"filename": f"video_{k:05d}_.mp4", "subfolder": f"mcp/{jid}", "type": "output"})
    return items


it = comfy_clips("c00000010001", 2)
new_job("c00000010001", tool="generate_video", kind="video", workflow="ltx", name="clip")
S.finish_video("c00000010001", {"outputs": {"9": {"images": [it[0]]}}}, alternates=it[1:2])
j = S._get("c00000010001")
check(j["status"] == "done" and sorted(n for n, _ in vseen) == ["clip_c0000001.mp4", "clip_c0000001_alt1.mp4"],
      f"the clip and its alternate are both checked: {vseen}")
check(all(fr == 3 for _, fr in vseen), "a short clip is looked at on three frames")
vseen.clear(); bad.add("clip_c0000002_alt1.mp4")
it = comfy_clips("c00000020002", 2)
new_job("c00000020002", tool="generate_video", kind="video", workflow="ltx", name="clip")
S.finish_video("c00000020002", {"outputs": {"9": {"images": [it[0]]}}}, alternates=it[1:2])
j = S._get("c00000020002")
check(j["status"] == "done" and sorted(j["files"]) == ["mp4"] and "clip_c0000002_alt1.mp4" not in lib_files("c00000020002"),
      f"a runner-up clip that fails is dropped: {j['files']}")
# the joined result of a long video (run_long_video records it like this), at 60 s
vseen.clear()
joined = S._dest("vault", "video") / "long_c0000003.mp4"
joined.write_bytes(clip_src.read_bytes() + b"long")
real_probe = S._probe
S._probe = lambda p: {**real_probe(p), "duration": 60.0} if Path(p).name == "long_c0000003.mp4" else real_probe(p)
new_job("c00000030003", tool="generate_video", kind="video", workflow="long_video", name="long")
S._update("c00000030003", status="done", finished=S.now(), files={"mp4": S._url(joined)}, notes=["6 clips"])
check(vseen == [("long_c0000003.mp4", 12)], f"a long video is checked, on more frames: {vseen}")
vseen.clear(); bad.add("long_c0000004.mp4")
joined = S._dest("vault", "video") / "long_c0000004.mp4"
joined.write_bytes(clip_src.read_bytes() + b"long4")
new_job("c00000040004", tool="generate_video", kind="video", workflow="long_video", name="long")
S._update("c00000040004", status="done", finished=S.now(), files={"mp4": S._url(joined)}, notes=["6 clips"], warning=None)
j = S._get("c00000040004")
check(j["status"] == "failed" and not joined.exists() and "6 clips" in j["notes"], f"a long video that fails the check is not kept: {j['status']}")
S._probe = real_probe

# 9. the private picture pipeline: a candidate set aside by the check when it was saved does not stop the others
kids = {}


def fake_child(jid, prod, key, tool, **kw):
    if not prod.get(key):
        cid = f"d{len(kids) + 1:011d}"
        new_job(cid, tool=tool, parent=jid, name=kw.get("name") or "take", status="queued")
        with S._lock:
            S._jobs[cid]["params"].update(width=1024, height=1024, prompt=kw.get("prompt"))
        kids[key] = prod[key] = cid
        S._update(jid, prod=prod, children=list((S._get(jid) or {}).get("children") or []) + [cid])
    return prod[key]


def fake_run_child(client, cid, label):
    if cid == kids.get("cand_0_0"):                # what _private_gate leaves behind for a refused step
        S._update(cid, status="failed", files={}, age_gate="failed", error=S.AGE_REFUSED)
        raise RuntimeError(f"{label} did not finish (job {cid} is failed): {S.AGE_REFUSED}")
    f = S._dest("vault", "image") / f"take_{cid[:8]}.png"
    Image.new("RGB", (64, 64), (int(cid[-1]) * 20, 90, 90)).save(f)
    S._update(cid, status="done", files={"png": S._url(f)})
    return S._get(cid)


real_child, real_run_child, real_grade, real_adult = P._child, S.run_child, P.grade, P.adult_check
P._child, S.run_child, P.adult_check = fake_child, fake_run_child, lambda idea: None
P.grade = lambda path, prompt: {"tech": 6.0, "score": 7.0, "blank": False}
new_job("d00000000000", tool="create_private_image", workflow="private_picture", name="portrait")
with S._lock:
    S._jobs["d00000000000"]["params"] = {"idea": "an adult at a desk", "candidates": 2, "preset": "x", "seed": 5,
                                         "write_prompt": False, "refine": False}
P.run_picture(None, "d00000000000")
j = S._get("d00000000000")
check(j["status"] == "done" and S._url_to_path(j["files"]["png"]).is_file(), f"the pipeline finished with the other candidate: {j['status']} {j.get('error')}")
check(any("set aside" in n for n in j.get("notes") or []), f"and says one was set aside: {j.get('notes')}")
P._child, S.run_child, P.grade, P.adult_check = real_child, real_run_child, real_grade, real_adult
P.picture_minor, P.video_minor = real_picture_minor, real_video_minor
S.PRIVATE_OK.reset(tok)

# ---------------------------------------------------------------- S-04: a weaker result is said on the job
# audio: the loop, the trim and the MP3 copy all fail; the job still finishes and says each of them
flac_src = COMFY_OUT / "mcp" / "e00000010001"
flac_src.mkdir(parents=True)
r = subprocess.run([S.FFMPEG, "-y", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=330:duration=3",
                    "-ac", "2", "-ar", "48000", "-c:a", "flac", str(flac_src / "audio_00001_.flac")], capture_output=True, text=True)
check(r.returncode == 0, f"ffmpeg made the test audio: {r.stderr[-200:]}")
new_job("e00000010001", tool="generate_bgm", library="personal", kind="music", workflow="ace", name="tune")
with S._lock:
    S._jobs["e00000010001"]["params"].update(tail_pad=1, duration=2, post={"loop": {"bpm": 120, "seconds": 2}})
real_loop, real_copy, real_ffmpeg = S.make_loop, S._game_copy, S._ffmpeg


def no_loop(*a, **k):
    raise RuntimeError("loop: needs 3.00 s of audio, got 2.00 s")


def ffmpeg_no_trim(*args, **k):
    if any(str(a).startswith("afade=t=out") for a in args):
        return types.SimpleNamespace(returncode=1, stderr="trim: boom", stdout="")
    return real_ffmpeg(*args, **k)


S.make_loop, S._ffmpeg = no_loop, ffmpeg_no_trim
S._game_copy = lambda src, out, ext, fallback=None: False if ext == "mp3" else real_copy(src, out, ext, fallback)
S.finish_audio("e00000010001", {"outputs": {"3": {"audio": [{"filename": "audio_00001_.flac", "subfolder": "mcp/e00000010001", "type": "output"}]}}})
S.make_loop, S._game_copy, S._ffmpeg = real_loop, real_copy, real_ffmpeg
j = S._get("e00000010001")
notes, warn = " | ".join(j.get("notes") or []), j.get("warning") or ""
check(j["status"] == "done" and "flac" in j["files"] and "mp3" not in j["files"], f"the job still finishes: {j['status']} {sorted(j['files'])}")
for words in ("seamless loop", "could not be trimmed", "MP3 copy"):
    check(words in notes and words in warn, f"'{words}' is said in the notes and the warning: notes={notes!r} warning={warn!r}")

# video: the original audio cannot be put back
it = comfy_clips("e00000020002", 1)
new_job("e00000020002", tool="generate_video", library="personal", kind="video", workflow="ltx", name="talk")
with S._lock:
    S._jobs["e00000020002"]["params"].update(restore_audio=True, inputs={"audio": str(tmp / "missing.wav")}, duration=1)
S.finish_video("e00000020002", {"outputs": {"9": {"images": [it[0]]}}})
j = S._get("e00000020002")
check(j["status"] == "done" and "original audio could not be put back" in (j.get("warning") or "")
      and any("original audio" in n for n in j.get("notes") or []), f"a failed audio restore is said: {j.get('warning')} {j.get('notes')}")

# the per-model quality settings fail for a step
if S.polish is not None:
    new_job("e00000030003", library="personal")
    real_polish = S.polish.polish
    S.polish.polish = lambda *a, **k: (_ for _ in ()).throw(ValueError("no such node"))
    S._polish_graph(None, "e00000030003", {})
    S._polish_graph(None, "e00000030003", {})          # a second step: the same note is not repeated
    S.polish.polish = real_polish
    n = S._get("e00000030003").get("notes") or []
    check(len(n) == 1 and "quality settings" in n[0], f"a failed quality setting is said once: {n}")

# the finishing step (brand kit, quality checks) crashes: done, and said
new_job("e00000040004", library="personal", phase="finish", warning="quiet audio")
S.finisher = types.SimpleNamespace(run=lambda client, jid: (_ for _ in ()).throw(KeyError("logo")),
                                   brand_for_job=lambda job: None, wants=lambda job: False)
S._run_job(None, "e00000040004", S._get("e00000040004"))
S.finisher = None
j = S._get("e00000040004")
check(j["status"] == "done" and "finishing step failed" in j["warning"] and j["warning"].startswith("quiet audio")
      and any("brand kit" in n for n in j.get("notes") or []), f"a crashed finishing step is said: {j.get('warning')}")

# the start picture cannot be extended; the text read-back cannot run
if "gameassets" in sys.modules:
    new_job("e00000050005", library="personal")
    check(S.fit_picture(None, "e00000050005", str(tmp / "no_such_picture.png"), 1280, 720) is None, "falls back to the crop")
    n = S._get("e00000050005").get("notes") or []
    check(len(n) == 1 and "could not be extended" in n[0] and "cropped" in n[0], f"and says so: {n}")
import studio  # noqa: E402
import quality as Q  # noqa: E402
it = comfy_pictures("e00000060006", 1)
job = new_job("e00000060006", library="personal")
real_ocr, real_count = studio.ocr_lines, Q.candidate_count
try:
    studio.ocr_lines = lambda path: (_ for _ in ()).throw(RuntimeError("no OCR model"))
    Q.candidate_count = lambda tool, level: 1
    S.finisher = types.SimpleNamespace(_expected_text=lambda job: ["HELLO"])
    entry = {"outputs": {"9": {"images": [it[0]]}}}
    check(S._retry_for_text(None, "e00000060006", job, entry, None) is entry, "the take is kept")
    n = S._get("e00000060006").get("notes") or []
    check(any("Text check skipped" in x for x in n), f"a text check that cannot run is said: {n}")
finally:
    S.finisher = None
    studio.ocr_lines, Q.candidate_count = real_ocr, real_count

# ---------------------------------------------------------------- S-15, S-30: records deleted under a running thread
try:
    S._update("ffffffffffff", progress="late step")
    check(False, "an unknown job id must not pass")
except S.JobCancelled:
    check(True, "a step of a deleted job stops like a cancelled one (it was a KeyError)")
S._finish_quietly(None, "ffffffffffff", "failed", "x")
check("ffffffffffff" not in S._jobs, "and nothing is recorded for it")
S.create_library("shelf", "personal", "x")
new_job("f00000010001", library="shelf", status="cancelled")
S.CURRENT_JOB["id"] = "f00000010001"                 # cancelled, but its worker is still inside a step
try:
    S.delete_library("shelf", delete_files=True)
    check(False, "the library must not be deleted under a working job")
except ValueError as exc:
    check("cancelled job stops at its next step" in str(exc), str(exc))
finally:
    S.CURRENT_JOB["id"] = None
check(S.delete_library("shelf", delete_files=True)["jobs"] == 1, "once the worker has left the job it can be deleted")

before = set(S._jobs)
real_save = S._save
S._save = lambda job: (_ for _ in ()).throw(OSError(28, "No space left on device"))
try:
    S._enqueue(tool="generate_image", workflow="klein_t2i", kind="image", library="personal", name="x",
               params={"prompt": "p", "seed": 1}, model_label="FLUX")
    check(False, "the write error must surface")
except OSError:
    check(set(S._jobs) == before, "a job whose record could not be written is not left counted in memory")
finally:
    S._save = real_save

# ---------------------------------------------------------------- S-13: unknown tool arguments are refused by name
MC.FULL_SCHEMAS["_t5630"] = {"properties": {"prompt": {"type": "string"}, "duration_seconds": {"type": "number"}}, "required": ["prompt"]}
try:
    MC.loosen("_t5630", {"prompt": "x", "steps": 40, "upscale": True})
    check(False, "unknown arguments must be refused")
except ToolError as exc:
    check("'steps'" in str(exc) and "'upscale'" in str(exc) and "duration_seconds" in str(exc) and "Nothing was queued" in str(exc), str(exc))
check(MC.loosen("_t5630", {"prompt": "x", "duration_seconds": "5"})["prompt"] == "x", "known arguments pass as before")
try:
    MC.loosen("_t5630", {"prompt": "x", "duration": 5})
    check(False, "a near miss is refused")
except ToolError as exc:
    check("Did you mean 'duration_seconds'" in str(exc), "with the hint, as before")
queued = len(S._jobs)
try:
    asyncio.run(S.mcp._tool_manager.call_tool("generate_sfx", {"prompt": "a door creaks", "library": "personal", "project": "launch"}))
    check(False, "project on a tool that cannot be filed must be refused")
except ToolError as exc:
    check("can't be filed in a project" in str(exc) and len(S._jobs) == queued, str(exc))

# ---------------------------------------------------------------- S-05: the download list is saved by one thread at a time
M.S = S
(tmp / "models").mkdir(exist_ok=True)
M._items[:] = [{"id": f"{i:010d}", "dest": f"loras/x{i}.safetensors", "status": "done", "url": "https://e/x", "pad": "y" * 2000} for i in range(200)]
errs = []


def spin(n):
    for _ in range(n):
        try:
            M._persist()
        except Exception as exc:  # noqa: BLE001
            errs.append(f"{type(exc).__name__}: {exc}"[:120])


ts = [threading.Thread(target=spin, args=(300,)) for _ in range(3)]
[t.start() for t in ts]
[t.join() for t in ts]
check(not errs, f"saving the download list from three threads: {len(errs)} errors, e.g. {errs[:1]}")
check(len(json.loads((S.STATE_DIR / "downloads.json").read_text())) == 200, "and the file is whole")
M._items[:] = []

# ---------------------------------------------------------------- S-06: singer and LeVo waits end; jobs are cancelled
real_client, real_sleep = httpx.Client, time.sleep


class Resp:
    def __init__(self, code, js=None):
        self.status_code, self._js, self.text = code, js or {}, json.dumps(js or {})

    def json(self):
        return self._js


class FakeService:
    """Stands in for httpx.Client(base_url=SINGER_URL / LEVO_URL)."""
    script: dict = {}
    calls: list = []

    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def close(self):
        pass

    def _do(self, method, path, **k):
        FakeService.calls.append((method, path))
        if len(FakeService.calls) > 400:
            raise AssertionError("still waiting after 400 calls: the wait has no end")
        act = FakeService.script.get((method, path.split("/")[1]))
        if isinstance(act, Exception):
            raise act
        return act(path) if callable(act) else act

    def get(self, path, **k):
        return self._do("GET", path, **k)

    def post(self, path, **k):
        return self._do("POST", path, **k)

    def delete(self, path, **k):
        return self._do("DELETE", path, **k)


free_calls = []
real_free = S._comfy_free
S._comfy_free = lambda client, release_ram=False: free_calls.append(1)
httpx.Client = FakeService
time.sleep = lambda s: real_sleep(min(s, 0.01))
S.SINGER_URL, S.LEVO_URL, S.SERVICE_BUSY_WAIT = "http://singer.test", "http://levo.test", 0.05
try:
    # the service stays busy with another job: the wait ends with a plain message naming it
    new_job("a10000000001", tool="generate_parody_song", library="personal", kind="music", workflow="singer")
    FakeService.calls = []
    FakeService.script = {("GET", "status"): Resp(404), ("POST", "jobs"): Resp(409, {"error": "busy", "busy": "other_score"})}
    try:
        S._singer_run(None, "a10000000001", {"kind": "sing"})
        check(False, "a busy singer must not be waited for without end")
    except RuntimeError as exc:
        check("singer service has been busy" in str(exc) and "other_score" in str(exc), str(exc))
    # an HTTP error while polling: the remote job is cancelled before this job fails
    FakeService.calls = []
    FakeService.script = {("GET", "status"): lambda path, n=[0]: (n.__setitem__(0, n[0] + 1), Resp(404) if n[0] == 1 else (_ for _ in ()).throw(httpx.ReadTimeout("timed out")))[1],
                          ("POST", "jobs"): Resp(202, {"state": "queued"}), ("POST", "cancel"): Resp(200, {"cancelled": True})}
    try:
        S._singer_run(None, "a10000000001", {"kind": "sing"})
        check(False, "the HTTP error must surface")
    except httpx.ReadTimeout:
        check(("POST", "/cancel/a10000000001") in FakeService.calls, f"the singer job is cancelled when polling fails: {FakeService.calls}")
    # LeVo: the same two
    new_job("a10000000002", tool="generate_song", library="personal", kind="music", workflow="levo")
    with S._lock:
        S._jobs["a10000000002"]["params"].update(levo_lyrics="[verse] la", duration=30, steps=20, cfg=3.0, model="large")
    FakeService.calls = []
    FakeService.script = {("GET", "status"): Resp(404), ("POST", "generate"): Resp(409, {"error": "busy"})}
    try:
        S.run_levo(None, "a10000000002")
        check(False, "a busy LeVo must not be waited for without end")
    except RuntimeError as exc:
        check("LeVo service has been busy" in str(exc), str(exc))
    FakeService.calls = []
    FakeService.script = {("GET", "status"): lambda path, n=[0]: (n.__setitem__(0, n[0] + 1), Resp(404) if n[0] == 1 else (_ for _ in ()).throw(httpx.ReadTimeout("timed out")))[1],
                          ("POST", "generate"): Resp(202, {"state": "queued"}), ("POST", "cancel"): Resp(200)}
    try:
        S.run_levo(None, "a10000000002")
        check(False, "the HTTP error must surface")
    except httpx.ReadTimeout:
        check(("POST", "/cancel/a10000000002") in FakeService.calls, "the LeVo song is cancelled when polling fails")
    # the audio judges: a score job that media-mcp gives up on is cancelled, then removed
    take = S._url_to_path(S._get("e00000010001")["files"]["flac"])
    order = []
    real_post, real_delete = httpx.post, httpx.delete
    httpx.post = lambda url, **k: (order.append("POST " + url.split("singer.test")[1]), Resp(200))[1]
    httpx.delete = lambda url, **k: (order.append("DELETE " + url.split("singer.test")[1]), Resp(409))[1]
    FakeService.calls = []
    FakeService.script = {("POST", "jobs"): Resp(202, {"state": "queued"}), ("GET", "status"): httpx.ReadTimeout("timed out")}
    try:
        check(S._singer_score("a10000000001", [{"file": str(take), "want": ["aes"]}]) is None, "the caller falls back")
    finally:
        httpx.post, httpx.delete = real_post, real_delete
    check(order == ["POST /cancel/a10000000001_score", "DELETE /job/a10000000001_score"], f"cancel first, then delete: {order}")
finally:
    httpx.Client, time.sleep, S._comfy_free = real_client, real_sleep, real_free
    S.SINGER_URL, S.LEVO_URL = "", ""

# the singer service: a score job that hangs is stopped and reported; the next one gets a new scoring process
stmp = Path(tempfile.mkdtemp(prefix="mg5630s_"))
shutil.copy(REPO / "singer" / "singer_api.py", stmp / "singer_api.py")
(stmp / "singer_job.py").write_text('''
import json, os, sys, time, pathlib
assert sys.argv[1:] == ["--serve-score"]
for line in sys.stdin:
    d = pathlib.Path(line.strip())
    spec = json.loads((d / "spec.json").read_text())
    if spec.get("hang"):
        time.sleep(600)
    st = json.loads((d / "status.json").read_text())
    st.update(state="done", result={"scores": [{"aes": 1}] * len(spec["items"]), "pid": os.getpid()})
    (d / "status.json").write_text(json.dumps(st))
''')
os.environ.update(SINGER_DIR=str(stmp / "root"), SOULX_DIR=str(stmp), SCORE_KEEP_SECONDS="60", SCORE_JOB_SECONDS="1")
spec_ = importlib.util.spec_from_file_location("singer_api_5630", stmp / "singer_api.py")
api = importlib.util.module_from_spec(spec_)
spec_.loader.exec_module(api)
api.WORK = stmp / "work"
api.WORK.mkdir(parents=True)
api.log = lambda *a: None


def score_job(j, **extra):
    d = api.WORK / j
    d.mkdir()
    (d / "spec.json").write_text(json.dumps({"id": j, "kind": "score", "items": [{}], **extra}))
    api.write_status(j, state="queued")
    api._busy["id"] = j
    t = threading.Thread(target=api.run, args=(j,), daemon=True)
    t.start()
    t.join(15)
    return t, api.read_status(j)


t, st = score_job("h1", hang=True)
first = api._scorer["proc"]
check(not t.is_alive() and st["state"] == "failed" and "did not finish" in st["error"], f"a hung score job ends after SCORE_JOB_SECONDS: {st}")
check(api._busy["id"] is None, "and the service is free for the next job")
t, st = score_job("h2")
check(st["state"] == "done", f"the next score job runs on a new scoring process: {st}")
for proc in (first, api._scorer["proc"]):
    if proc is not None and proc.poll() is None:
        proc.kill()

# ---------------------------------------------------------------- S-07, S-11, S-17: the idle release
class IdleClient:
    def __init__(self, code=200):
        self.code, self.paths, self.locked = code, [], []

    def post(self, path, **k):
        self.paths.append(path)
        self.locked.append(S._idle_free_lock.locked())
        return Resp(self.code, {"rss_before_gb": 27.0, "rss_after_gb": 3.0})


S._gpu_last_used["t"] = time.time() - 30
c = IdleClient()
check(S.idle_free_once(c) is False and c.paths == [], "not yet idle long enough: nothing is asked")
S._gpu_last_used["t"] = time.time() - 601
c = IdleClient()
check(S.idle_free_once(c) is True and c.paths == ["/mediagen/release_ram"], f"idle since the start with no job: released ({c.paths})")
check(c.locked == [True], "the release runs under the lock the GPU worker takes before a job")
check(S._gpu_last_used["t"] is None and S.idle_free_once(IdleClient()) is False, "once per idle period")
S._gpu_last_used["t"] = time.time() - 601
c = IdleClient(409)
check(S.idle_free_once(c) is False and c.paths == ["/mediagen/release_ram"], "ComfyUI is busy with a prompt of its own")
check(isinstance(S._gpu_last_used["t"], float), "the timer is set again, so the release is tried later (it was dropped)")
S._gpu_last_used["t"] = time.time() - 601
S.CURRENT_JOB["id"] = "b00000000001"
c = IdleClient()
check(S.idle_free_once(c) is False and c.paths == [], "never while a GPU job is at work")
S.CURRENT_JOB["id"] = None
# the GPU worker waits for a release in flight before it starts a job
wq: "queue.Queue[str]" = queue.Queue()
new_job("a20000000001", library="personal", status="done")
S._idle_free_lock.acquire()
threading.Thread(target=S.worker, args=(wq, "id"), daemon=True).start()
wq.put("a20000000001")
time.sleep(0.5)
held = wq.unfinished_tasks
S._idle_free_lock.release()
t0 = time.time()
while wq.unfinished_tasks and time.time() - t0 < 10:
    time.sleep(0.05)
check(held == 1 and wq.unfinished_tasks == 0, f"the worker starts its job only after the release ends (waiting: {held}, then {wq.unfinished_tasks})")

# the add-on: a prompt that starts while the release waits is left alone; other errors are not reported as "busy"
calls = []
keep_mods = {m: sys.modules.get(m) for m in ("torch", "comfy_api", "comfy_api.latest", "typing_extensions", "comfy",
                                             "comfy.model_management", "server", "aiohttp")}
torch = types.ModuleType("torch"); torch.Tensor = object
torch.cuda = types.SimpleNamespace(is_available=lambda: True, empty_cache=lambda: calls.append("empty_cache"))
torch._C = types.SimpleNamespace(_host_emptyCache=lambda: calls.append("host_empty"))
capi = types.ModuleType("comfy_api.latest")


class _IO:
    ComfyNode = object

    class Schema:
        def __init__(self, **k):
            pass
    AnyType = types.SimpleNamespace(Input=lambda *a, **k: None, Output=lambda *a, **k: None)


capi.IO, capi.ComfyExtension, capi.Types = _IO, object, types.SimpleNamespace()
te = types.ModuleType("typing_extensions"); te.override = lambda f: f
mm = types.ModuleType("comfy.model_management")
mm.unload_all_models = lambda: calls.append("unload_here"); mm.soft_empty_cache = lambda *a: calls.append("soft_empty")


class Q:
    def __init__(self):
        self.flags, self.running = {}, []

    def get_current_queue(self):
        return self.running, []

    def set_flag(self, k, v):
        self.flags[k] = v


class Routes:
    def __init__(self):
        self.paths = {}

    def post(self, path):
        def deco(f):
            self.paths[path] = f
            return f
        return deco


q, routes = Q(), Routes()
srv = types.ModuleType("server"); srv.PromptServer = types.SimpleNamespace(instance=types.SimpleNamespace(prompt_queue=q, routes=routes))
aio = types.ModuleType("aiohttp"); aio.web = types.SimpleNamespace(json_response=lambda d, status=200: (status, d))
sys.modules.update({"torch": torch, "comfy_api": types.ModuleType("comfy_api"), "comfy_api.latest": capi,
                    "typing_extensions": te, "comfy": types.ModuleType("comfy"), "comfy.model_management": mm,
                    "server": srv, "aiohttp": aio})
try:
    pth = REPO / "comfyui" / "addons" / "ComfyUI-MediaGen" / "__init__.py"
    spec2 = importlib.util.spec_from_file_location("cmg5630", pth)
    cmg = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(cmg)
    threading.Timer(0.2, lambda: setattr(q, "running", [("a new prompt",)])).start()     # the worker is busy: flags stay
    try:
        cmg.release_ram(wait_s=1.0)
        check(False, "must refuse once a prompt runs")
    except RuntimeError as exc:
        check(type(exc).__name__ == "Busy", f"refused as busy: {exc!r}")
    check("unload_here" not in calls and "soft_empty" not in calls and "empty_cache" not in calls,
          f"nothing is unloaded from under the prompt that started: {calls}")
    check(q.flags == {"unload_models": True, "free_memory": True}, "the flags stay for the prompt worker")
    status, body = asyncio.run(routes.paths["/mediagen/release_ram"](None))
    check(status == 409 and not body["ok"], f"busy answers 409: {status}")
    q.running = []
    q.flags.clear()
    threading.Timer(0.3, q.flags.clear).start()        # the prompt worker takes the flags, as ComfyUI's does when idle
    torch.cuda.empty_cache = lambda: (_ for _ in ()).throw(RuntimeError("CUDA error: device-side assert"))
    status, body = asyncio.run(routes.paths["/mediagen/release_ram"](None))
    check(status == 500 and "CUDA error" in body["error"], f"another error is said as it is, not as 'a prompt is running': {status} {body}")
finally:
    for name, mod in keep_mods.items():
        if mod is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = mod

# media-mcp's side of that: a 5xx from the add-on is logged and /free is used
c = IdleClient(500)
S._comfy_free(c, release_ram=True)
check(c.paths == ["/mediagen/release_ram", "/free"], f"after the add-on's own error, the plain /free: {c.paths}")
c = IdleClient(409)
check(S._comfy_free(c, release_ram=True) is False and c.paths == ["/mediagen/release_ram"], "409 says nothing was released")

# ---------------------------------------------------------------- S-18: log lines about a private job by file name or path
new_job("cccccccc0001", name="secret_words")
S._redact_cache["t"] = 0.0
line = S._redact("ogg encode of secret_words_cccccccc.ogg bad (try 1): boom")
check("secret" not in line and "cccccccc0001" in line, f"a line naming a private job's file by its short id: {line}")
line = S._redact(f"trim failed: {S.OUTPUT_ROOT}/vault/music/secret_words_take.flac: Invalid data")
check("secret" not in line, f"a path inside a private library: {line}")
line = S._redact("ogg encode of tune_e0000001.ogg bad (try 1)")
check("tune_e0000001.ogg" in line, "other libraries' lines are unchanged")

# ---------------------------------------------------------------- S-12: a link is not fetched from an inside address
import socket  # noqa: E402
real_gai, real_stream = socket.getaddrinfo, httpx.stream
proxies = {k: os.environ.pop(k) for k in list(os.environ) if k.lower() in ("http_proxy", "https_proxy", "all_proxy")}


class FakeStream:
    status_code, headers = 200, {"content-type": "image/png"}

    def __init__(self, addr):
        self.extensions = {"network_stream": types.SimpleNamespace(get_extra_info=lambda k: addr if k == "server_addr" else None)}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def iter_bytes(self):
        yield b"PNG-bytes"


socket.getaddrinfo = lambda host, port, **k: [(2, 1, 6, "", ("93.184.216.34", port))]      # the check sees a public address
try:
    httpx.stream = lambda method, url, **k: FakeStream(("192.168.1.1", 80))               # the connection went inside
    try:
        S.safe_fetch("http://rebind.example/x.png")
        check(False, "a connection that ended at an inside address must be refused")
    except ValueError as exc:
        check("inside addresses" in str(exc), str(exc))
    httpx.stream = lambda method, url, **k: FakeStream(("93.184.216.34", 80))
    check(S.safe_fetch("http://rebind.example/x.png") == (b"PNG-bytes", "image/png"), "a public address is fetched as before")
    httpx.stream = lambda method, url, **k: FakeStream(None)
    check(S.safe_fetch("http://rebind.example/x.png")[0] == b"PNG-bytes", "no address to read: as before")
    os.environ["HTTPS_PROXY"] = "http://proxy.example:3128"
    httpx.stream = lambda method, url, **k: FakeStream(("192.168.1.1", 3128))
    check(S.safe_fetch("http://rebind.example/x.png")[0] == b"PNG-bytes", "through a proxy the peer is the proxy: not judged")
finally:
    socket.getaddrinfo, httpx.stream = real_gai, real_stream
    os.environ.pop("HTTPS_PROXY", None)
    os.environ.update(proxies)

# ---------------------------------------------------------------- S-19: /health is probed once per HEALTH_CACHE_SECONDS
probes = []


async def fake_health():
    probes.append(1)
    return {"ok": True}, True

real_health = S.health_info
S.health_info = fake_health
S._HEALTH_ANSWER.update(t=0.0, res=None)


async def twice():
    a = await S.health(None)
    b = await S.health(None)
    return a.status_code, b.status_code

check(asyncio.run(twice()) == (200, 200) and len(probes) == 1, f"two calls in a row, one probe: {len(probes)}")
S._HEALTH_ANSWER["t"] = time.time() - S.HEALTH_CACHE_SECONDS - 1
asyncio.run(S.health(None))
check(len(probes) == 2, "probed again after the cache time")
S.health_info = real_health

# ---------------------------------------------------------------- S-22: one bench feeder at a time
running, peak = [0], [0]


def slow_feed():
    running[0] += 1
    peak[0] = max(peak[0], running[0])
    time.sleep(0.3)
    running[0] -= 1
    return 1


real_feed = bench._feed_waiting
bench._feed_waiting = slow_feed
res = []
ts = [threading.Thread(target=lambda: res.append(bench.feed_once())) for _ in range(2)]
[t.start() for t in ts]
[t.join() for t in ts]
bench._feed_waiting = real_feed
check(peak[0] == 1 and sorted(res) == [0, 1], f"two feeders at once: one works, the other steps back ({res})")

shutil.rmtree(tmp, ignore_errors=True)
shutil.rmtree(stmp, ignore_errors=True)
print(f"check_5630_server: {ok} checks passed ... ok")
