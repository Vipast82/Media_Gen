"""5.45.2 pre-deploy audit fixes: link fetching (SSRF guard), the up-front model check per engine, foley timing,
ACE caption metadata, MCP argument handling, free-VRAM rules, cancel races, file references by name and timeouts.
No GPU, no ComfyUI.   python3 mcp/tests/check_audit5452.py"""
import os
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
import server as S          # noqa: E402
import engines27 as E27     # noqa: E402
import requirements as RQ   # noqa: E402
import freevram as F        # noqa: E402
import mcp_compat as MC     # noqa: E402

ok = 0


def check(cond, what):
    global ok
    if not cond:
        raise SystemExit("FAIL: " + what)
    ok += 1


# ---------------------------------------------------------------- SSRF guard
for bad in ("http://127.0.0.1/x", "http://comfyui:8188/view", "http://172.16.4.10/a", "http://[::1]/",
            "http://10.0.0.5/", "https://example.com:8080/", "file:///etc/passwd", "ftp://example.com/a"):
    check(not S._fetch_host_ok(bad)[0], f"refused {bad}")

# ---------------------------------------------------------------- job_args routes each engine to its own models
ja = RQ.job_args
check(ja("generate_image", "qwen21_t2i", {"variant": "turbo"})["model"] == "qwen", "qwen turbo")
check(ja("generate_image", "qwen21_t2i", {"variant": "base"})["model"] == "qwen_hq", "qwen base")
check(ja("generate_image", "ideogram", {})["model"] == "ideogram", "ideogram")
check(ja("generate_music", "minimax_music", {})["engine"] == "minimax", "minimax")
check(ja("generate_music", "yue2", {"cover_of": "x"})["cover_of"] == "x", "yue2 cover")
check(ja("generate_video", "it_long", {})["engine"] == "infinitetalk", "infinitetalk")
check(ja("generate_speech", "speech", {"engine": "drama"})["engine"] == "drama", "drama")
check(ja("dub_video", "dub", {"lip_sync": True}) == {"lip_sync": True}, "dub_video lip_sync reaches needs()")
check("infinitetalk" in RQ.needs("dub_video", ja("dub_video", "dub", {"lip_sync": True}))["required"], "dub needs IT")

# node packs: only the missing classes are listed, and an unreachable ComfyUI lists none
RQ._PACK_CACHE.clear()
check(RQ._pack_missing(["MingTTS"]) == [], "ComfyUI down: no node is reported missing")
n = RQ.needs("generate_speech", {"engine": "ming"})
check(n["pack_nodes"] == [] and n["nodes"] == [], "ming lists no nodes when they can't be checked")
check("36 GB" in " ".join(RQ.needs("generate_speech", {"engine": "drama"})["notes"]), "drama RAM note")

# ---------------------------------------------------------------- foley windows on whole frames, parts fitted
for total in (34.0, 120.7, 299.9):
    w = E27.foley_windows(total)
    check(abs(w[-1][0] + w[-1][1] - total) < 1e-6, f"foley windows reach the end ({total})")
    for a, ln in w[:-1]:
        check(abs(a / 0.04 - round(a / 0.04)) < 1e-6 and abs(ln / 0.04 - round(ln / 0.04)) < 1e-6,
              f"foley window on the 25 fps grid ({a}, {ln})")
    check(all(w[i][0] + w[i][1] - w[i + 1][0] >= E27.FOLEY_OVERLAP - 0.05 for i in range(len(w) - 1)), "overlaps")


def ff(*a):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *a], check=True)


def dur(p):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                         capture_output=True, text=True).stdout
    return float(out)


wd = tmp / "foley"
wd.mkdir()
total = 40.0
w = E27.foley_windows(total)
parts = []
for k, (a, ln) in enumerate(w):              # each pass comes back short, as HVF's does
    f = wd / f"p{k}.flac"
    ff("-f", "lavfi", "-i", f"sine=frequency={300 + 50 * k}:duration={ln - 0.05:.3f}", "-ar", "48000", str(f))
    parts.append(f)
out = E27.join_parts(parts, w, wd / "joined.wav")
check(abs(dur(out) - total) < 0.03, f"joined foley is as long as the video ({dur(out):.3f} vs {total})")

# ---------------------------------------------------------------- ACE caption / key
check(S.ace_caption("indie pop in D sharp minor, 96 BPM, 7/8 groove") == "indie pop, 7/8 groove", "7/8 stays")
check(S._norm_key(None, "indie pop in D sharp minor") == "D# minor", "D sharp minor is read")
check(S._norm_key(None, "a major hit with piano") == "C major", "'a major' is not A major")
check("a major hit" in S.ace_caption("a major hit with piano, 3/4"), "'a major' stays in the caption")

# ---------------------------------------------------------------- MCP argument handling
from mcp.server.fastmcp.exceptions import ToolError  # noqa: E402
MC.FULL_SCHEMAS["_t"] = {"properties": {"detail": {"type": "string", "enum": ["512", "1024", "1536"]},
                                        "duration_seconds": {"type": "number"}}, "required": []}
check(MC.loosen("_t", {"detail": 1536})["detail"] == "1536", "a number reaches a string enum")
try:
    MC.loosen("_t", {"duration": 5})
    check(False, "unknown argument refused")
except ToolError as exc:
    check("duration_seconds" in str(exc), "unknown argument hint")
MC.FULL_SCHEMAS["create_comic"] = {"properties": {"title": {"anyOf": [{"type": "string"}, {"type": "null"}],
                                                            "default": None}}, "required": []}
check(MC.loosen("create_comic", {"title": ""}).get("title") == "", 'create_comic title="" means no title')
check("list_recordings" in MC.READ_ONLY, "list_recordings is read-only")

# ---------------------------------------------------------------- free VRAM rules
g = {"1": {"class_type": "MingTTS", "inputs": {}}, "2": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["1", 0]}},
     "3": {"class_type": "HunyuanModelLoader", "inputs": {}},
     "4": {"class_type": "HunyuanFoleySampler", "inputs": {"hunyuan_model": ["3", 0]}},
     "5": {"class_type": "KSampler", "inputs": {}}, "6": {"class_type": "Direct3DV3Decode", "inputs": {"samples": ["5", 0]}}}
F.add_free_vram(g)
check(g["2"]["inputs"]["samples"] == ["1", 0], "no unload before each Ming line's decode")
check(g[g["4"]["inputs"]["hunyuan_model"][0]]["class_type"] == F.NODE, "unload before HunyuanVideo-Foley")
check(g[g["6"]["inputs"]["samples"][0]]["class_type"] == F.NODE, "unload before the native Direct3D-V3 decode")

# ---------------------------------------------------------------- a cancel that races the job's end
jid = "a" * 12
S._job_file(jid).parent.mkdir(parents=True, exist_ok=True)
with S._lock:
    S._jobs[jid] = {"id": jid, "status": "done", "tool": "x", "workflow": "x", "library": "personal", "name": "t",
                    "created": S.now(), "files": {}, "params": {}}
S._update(jid, status="cancelled", finished=S.now())
check(S._get(jid)["status"] == "done", "a finished job stays done when a late cancel arrives")

# ---------------------------------------------------------------- id#<file name>
lib = S._dest("personal", "sfx")
mp3 = lib / "t.mp3"
ff("-f", "lavfi", "-i", "sine=duration=1", str(mp3))
ogg = lib / "t.ogg"
ff("-f", "lavfi", "-i", "sine=duration=1", "-c:a", "libvorbis", str(ogg))
S._update(jid, files={"ogg": S._url(ogg), "mp3": S._url(mp3)})
check(S._media(f"{jid}#mp3", "audio", "audio").endswith("t.mp3"), "id#mp3 picks the mp3")
check(S._media(f"{jid}#1", "audio", "audio").endswith("t.mp3"), "id#1 still works")
try:
    S._media(f"{jid}#flac", "audio", "audio")
    check(False, "unknown file name refused")
except ValueError as exc:
    check("ogg" in str(exc) and "mp3" in str(exc), "the error lists the job's files")

# ---------------------------------------------------------------- Drama gets a timeout for its length
long_lines = [{"text": "x" * 2000}] * 30
check(S._run_timeout({"workflow": "speech", "params": {"engine": "drama", "lines": long_lines}}) > S.JOB_TIMEOUT,
      "a long Drama dialogue gets more than the default timeout")
check(S._run_timeout({"workflow": "speech", "params": {"engine": "voxcpm", "lines": long_lines}}) == S.JOB_TIMEOUT,
      "VoxCPM keeps the default")

# ---------------------------------------------------------------- the work sweep
wdir = S.STATE_DIR / "work" / ("b" * 12)
wdir.mkdir(parents=True)
(wdir / "f.png").write_bytes(b"x")
S.sweep_work()
check(not wdir.exists(), "a work folder of a job that no longer exists is removed")

print(f"check_audit5452: {ok} checks passed")
