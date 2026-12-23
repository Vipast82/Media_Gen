"""5.65.1: the clone music video's cuts land on the beat (snap_shots), within limits that keep the plan intact."""
import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build"))
d = tempfile.mkdtemp()
os.makedirs(d + "/st/jobs", exist_ok=True); os.makedirs(d + "/out", exist_ok=True)
os.environ.setdefault("STATE_DIR", d + "/st"); os.environ.setdefault("OUTPUT_ROOT", d + "/out")
import server as S  # noqa: E402
import clonevideo as C  # noqa: E402

# 120 BPM in 4/4: a beat every 0.5 s, a downbeat every 2 s
grid = {"beats": [round(i * 0.5, 3) for i in range(121)], "downbeats": [float(i * 2) for i in range(31)], "bpm": 120.0}
sh = lambda s, e, k: {"start": s, "end": e, "kind": k, "who": "ana"}     # noqa: E731
shots = [sh(0, 6.4, "dance"), sh(6.4, 12.7, "dance"), sh(12.7, 21.45, "close"), sh(21.45, 30.2, "body"), sh(30.2, 36.0, "dance")]
out, moved = C.snap_shots(shots, grid)
assert [x["end"] for x in out] == [6.0, 12.5, 22.0, 30.0, 36.0], [x["end"] for x in out]
#        dance|dance -> downbeat 6.0 (0.4 s);  dance|sung -> beat 12.5 (0.2 s; the downbeat 12.0 is too far for a cut
#        placed by the words);  sung|sung -> downbeat 22.0 (0.55 s);  sung|dance -> beat 30.0 (0.2 s);  the end stays
assert moved == 4 and all(a["end"] == b["start"] for a, b in zip(out, out[1:])), "the shots still meet"
assert out[0]["start"] == 0 and out[-1]["end"] == 36.0 and shots[0]["end"] == 6.4, "ends stay; the input is not changed"
assert [x["kind"] for x in out] == [x["kind"] for x in shots] and all(x["who"] == "ana" for x in out)

# a cut where singing starts that has no beat within a quarter second stays where the words put it
out, moved = C.snap_shots([sh(0, 12.27, "dance"), sh(12.27, 20, "close")], {"beats": [0, 4, 8, 12, 16, 20], "downbeats": [0, 8, 16]})
assert moved == 0 and out[0]["end"] == 12.27
# with no downbeat near, a cut inside a stretch still takes a beat a short way off, and nothing farther
out, moved = C.snap_shots([sh(0, 5.2, "close"), sh(5.2, 11, "body")], {"beats": [0, 1, 2, 3, 4, 5, 6, 7], "downbeats": [0, 4, 8]})
assert moved == 1 and out[0]["end"] == 5.0
out, moved = C.snap_shots([sh(0, 5.5, "close"), sh(5.5, 11, "body")], {"beats": [0, 1, 2, 3, 4, 5, 6, 7], "downbeats": [0, 8, 16]})
assert moved == 0, "half a second from any beat and far from a downbeat: it stays"
# a move never makes a shot shorter than BEAT_SHOT_MIN
out, moved = C.snap_shots([sh(0, 2.9, "dance"), sh(2.9, 9, "dance")], {"beats": [0, 0.6, 1.2, 1.8, 2.4, 3.0], "downbeats": [0, 2.4]})
assert moved == 1 and out[0]["end"] == 2.4, "the downbeat, which leaves exactly the shortest shot allowed"
out, moved = C.snap_shots([sh(0, 2.7, "dance"), sh(2.7, 9, "dance")], {"beats": [0, 0.7, 1.4, 2.1, 2.8], "downbeats": [0, 2.1]})
assert moved == 1 and out[0]["end"] == 2.8, "the downbeat at 2.1 would leave a 2.1 s shot, so the beat just after is taken"
out, moved = C.snap_shots([sh(0, 2.7, "dance"), sh(2.7, 9, "dance")], {"beats": [0, 0.7, 1.4, 2.1, 3.1], "downbeats": [0, 2.1]})
assert moved == 0 and out[0]["end"] == 2.7, "too short on one side, too far on the other: it stays"
out, moved = C.snap_shots([sh(0, 6.01, "dance"), sh(6.01, 12, "dance")], grid)
assert moved == 0 and out[0]["end"] == 6.01, "a cut already on the downbeat is left alone (and not sent to a beat)"
# nothing to go by: unchanged
for g in (None, {}, {"beats": [1.0, 2.0]}):
    out, moved = C.snap_shots(shots, g)
    assert moved == 0 and out == shots
assert C.snap_shots(shots[:1], grid) == (shots[:1], 0)
# a gap between two shots is not a shared cut
out, moved = C.snap_shots([sh(0, 6.4, "dance"), sh(7.0, 13, "dance")], grid)
assert moved == 0

src = open(C.__file__).read()
assert 'if p.get("beat_cuts", True):' in src and "gapfill.beat_grid(jid, song)" in src and "beat_cuts: bool = True" in src
assert src.index('shots = prod.get("shots")') < src.index("gapfill.beat_grid(jid, song)") < src.index('prod["shots"] = shots'), \
    "the grid is asked for once, when the plan is first made (a restarted job keeps its plan)"
print("check_5651_beatcuts: all passed")
