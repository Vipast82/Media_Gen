"""Checks for pt_evidence (review_playthrough part C). No GPU, no network: test videos are made with ffmpeg.

Run: python mcp/tests/check_pt_evidence.py
Each test video (320x180) is: 4 s moving pattern, 2 s black, 3 s moving with a one-frame white flash at 7.0 s, 3 s
frozen frame, 1 s moving, 0.3 s repeated frame (a hitch), 1.5 s moving; two audio tracks (mic 440 Hz, game 880 Hz with
the last 4 s silent). Made at 30 fps, 60 fps and with variable frame rate.
"""
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build"))
import pt_evidence as ev  # noqa: E402

FF = shutil.which("ffmpeg") or "ffmpeg"
W, H = 320, 180
FLASH_T = 7.0


def make_video(path: Path, fps: int, vfr: bool = False) -> Path:
    k = fps * 1                                     # flash 1.0 s into the third segment (4 + 2 + 1 = 7.0 s)
    segs = [
        f"testsrc2=s={W}x{H}:r={fps}:d=4[s0]",
        f"color=black:s={W}x{H}:r={fps}:d=2,format=yuv420p[s1]",
        f"testsrc2=s={W}x{H}:r={fps}:d=3,drawbox=x=0:y=0:w=iw:h=ih:color=white:t=fill:enable='eq(n\\,{k})'[s2]",
        f"testsrc2=s={W}x{H}:r={fps}:d=1,trim=end_frame=1,loop=loop={3 * fps - 1}:size=1,setpts=N/{fps}/TB[s3]",
        f"testsrc2=s={W}x{H}:r={fps}:d=1[s4]",
        f"testsrc2=s={W}x{H}:r={fps}:d=1,trim=end_frame=1,loop=loop={int(0.3 * fps) - 1}:size=1,setpts=N/{fps}/TB[s5]",
        f"testsrc2=s={W}x{H}:r={fps}:d=1.5[s6]",
    ]
    concat = "".join(f"[s{i}]" for i in range(7)) + "concat=n=7:v=1:a=0,format=yuv420p" + (
        f",setpts='(N/{fps}+0.011*mod(N\\,3))/TB'" if vfr else "") + "[v]"
    total = 4 + 2 + 3 + 3 + 1 + 0.3 + 1.5
    fg = ";".join(segs) + ";" + concat
    fg += f";sine=f=440:d={total}[a0];sine=f=880:d={total - 4},apad=whole_dur={total}[a1]"
    args = [FF, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "nullsrc", "-filter_complex", fg,
            "-map", "[v]", "-map", "[a0]", "-map", "[a1]", "-c:v", "libx264", "-preset", "veryfast", "-g",
            str(fps * 2), "-c:a", "aac"]
    if vfr:
        args += ["-fps_mode", "vfr"]
    args += [str(path)]
    subprocess.run(args, check=True, timeout=300)
    return path


def info_for(fps, vfr=False):
    return {"duration": 14.8, "video": {"w": W, "h": H, "fps": fps, "vfr": vfr},
            "audio": [{"n": 0}, {"n": 1}]}


def probe_dur(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type",
                        "-of", "json", str(p)], capture_output=True, text=True)
    d = json.loads(r.stdout)
    return float(d["format"]["duration"]), [s["codec_type"] for s in d["streams"]]


def main():
    tmp = Path(tempfile.mkdtemp(prefix="ptc_"))
    t_start = time.time()
    try:
        for fps, vfr in ((30, False), (60, False), (30, True)):
            tag = f"{fps}{'vfr' if vfr else ''}"
            vid = make_video(tmp / f"v{tag}.mkv", fps, vfr)
            info = info_for(fps, vfr)
            out = tmp / f"out{tag}"
            # 1) a flicker issue spoken just after the flash: every_frame burst on the motion peak
            iss = {"id": "P-001", "start": 7.6, "end": 9.0, "said": "whoa it flickered right there", "raw": ""}
            bad = [(4.0, 6.0), (9.0, 12.0)]
            e = ev.capture(vid, info, iss, out, {"bad_ranges": bad, "ocr": lambda p: ["HP 100"],
                                                  "game_track": 1, "max_burst_frames": 30})
            assert e["burst"]["mode"] == "every_frame", e["burst"]
            assert e["motion_peak"] is not None and abs(e["motion_peak"] - FLASH_T) < 0.06, e["motion_peak"]
            bf = e["burst"]["frames"]
            assert len(bf) == 30, len(bf)
            span = bf[-1]["t"] - bf[0]["t"]
            want = 29 / fps
            assert abs(span - want) < (0.06 if vfr else 0.02), (tag, span, want)
            assert bf[0]["t"] <= FLASH_T <= bf[-1]["t"], (bf[0]["t"], bf[-1]["t"])
            assert f"{fps}" in e["burst"]["note"] and "s at" in e["burst"]["note"], e["burst"]["note"]
            for b in bf:
                assert (out / b["path"]).is_file(), b
                assert b["path"].startswith("P-001_burst/f") and "_t" in b["path"]
            # key frames: never inside the black stretch, files exist, full size png
            for f in e["frames"]:
                assert not (4.0 <= f["t"] <= 6.0), f
                assert (out / f["path"]).is_file() and f["path"].endswith(".png"), f
            assert len(e["frames"]) >= 2
            assert e["filmstrip"] and (out / e["filmstrip"]).is_file()
            assert e["diffstrip"] and (out / e["diffstrip"]).is_file()
            assert e["slowmo"] and (out / e["slowmo"]).is_file()
            d, kinds = probe_dur(out / e["clip"])
            assert abs(d - 10.0) < 0.35 and "audio" in kinds, (d, kinds)
            assert e["screen_text"] and e["screen_text"][0]["text"] == "HP 100"
            assert e["audio_series"] and e["audio_silent"] is False, e["audio_series"]
            # 2) an issue about the hitch: duplicates flagged in the burst, left out of the filmstrip
            iss2 = {"id": "P-002", "start": 13.6, "end": 14.2, "said": "it stuttered there", "raw": ""}
            e2 = ev.capture(vid, info, iss2, out, {"burst_mode": "every_frame", "max_burst_frames": 40,
                                                   "slowmo": False, "key_frames_full_size": False})
            nd = sum(1 for b in e2["burst"]["frames"] if b["dup"])
            assert nd >= int(0.3 * fps) - 3, (tag, nd)
            assert e2["duplicate_frame_ratio"] > 0
            assert e2["slowmo"] is None
            assert all(f["path"].endswith(".jpg") for f in e2["frames"])
            # 3) a slow issue (door): even burst across the window
            iss3 = {"id": "P-003", "start": 3.0, "end": 3.5, "said": "the door should open when I walk up",
                    "raw": ""}
            e3 = ev.capture(vid, info, iss3, out, {"max_burst_frames": 12, "clip_seconds": 4})
            assert e3["burst"]["mode"] == "even" and len(e3["burst"]["frames"]) == 12, e3["burst"]
            w0, w1 = e3["window"]
            bt = [b["t"] for b in e3["burst"]["frames"]]
            assert bt[0] - w0 < 0.1 and w1 - bt[-1] < 0.15 and bt[-1] - bt[0] > 0.8 * (w1 - w0) - 0.1, (bt, w0, w1)
            # 4) a spoken one-frame glitch where nothing changes: the note says it may be missing
            iss4 = {"id": "P-004", "start": 10.5, "end": 11.0, "said": "it flickered for a frame", "raw": ""}
            e4 = ev.capture(vid, info, iss4, out, {"lookback_seconds": 1.0, "after_seconds": 0.5, "slowmo": False})
            assert any("one-frame glitch may be missing" in n for n in e4["notes"]), e4["notes"]
            print(f"capture {tag}: ok (peak {e['motion_peak']}, burst {span:.3f} s, dups {nd})")
            # 5) whole-file scan and auto findings
            def fake_ocr(p):
                return ["Error code 277"] if "o00002" in str(p) else ["Score 10"]
            sc = ev.scan_file(vid, info, tmp / f"work{tag}", {"game_track": 1, "ocr": fake_ocr, "scan_text_every": 5})
            assert any(abs(a - 4.0) < 0.2 and abs(b - 6.0) < 0.2 for a, b in sc["black"]), sc["black"]
            assert any(a >= 8.8 and b - a >= 2.4 for a, b in sc["freeze"]), sc["freeze"]
            assert sc["hitches"], sc["hitches"]
            assert sc["silence"], sc["silence"]
            found = ev.auto_findings(vid, info, tmp / f"work{tag}", [(7.0, 8.0)],
                                     {"scan": sc, "out_dir": out, "max_auto": 20})
            kinds = {f["kind"] for f in found}
            assert {"black", "frozen", "hitch", "error_text", "silence"} <= kinds, kinds
            err = [f for f in found if f["kind"] == "error_text"][0]
            assert err["evidence"]["screen_text"][0]["text"] == "Error code 277"
            assert all(f["detected_by"] == "auto" and f["accepted"] is False and f["id"].startswith("A-")
                       for f in found)
            capped = ev.auto_findings(vid, info, tmp / f"work{tag}", [], {"scan": sc, "out_dir": out, "max_auto": 2})
            assert len(capped) == 2
            # spoken windows keep findings out
            none = ev.auto_findings(vid, info, tmp / f"work{tag}", [(0, 15)], {"scan": sc, "out_dir": out})
            assert none == [], none
            # 6) timeline
            segs = ev.timeline(info, sc["cuts"], sc["black"], [{"w": "level", "s": 1.0}, {"w": "2", "s": 1.2}],
                               sc["ocr"])
            assert segs and segs[0]["id"] == "S-01" and any(s["label"] == "black" or s["label"] == "loading"
                                                              or s["label"] == "gameplay" for s in segs), segs
            assert ev.assign({"start": 7.0}, segs) is not None
            print(f"scan {tag}: ok ({sorted(kinds)}, {len(segs)} segments)")
        # windows and anchors
        a = ev.anchor_time({"start": 10.0, "said": "this is wrong"})
        b = ev.anchor_time({"start": 10.0, "said": "the door didn't open"})
        assert a > b
        assert ev.mmss(75.25) == "01:15.2" and ev.mmss(3725) == "1:02:05"
        print(f"all ok in {time.time() - t_start:.0f} s")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
