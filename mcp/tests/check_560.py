"""5.60.0: the golden-set bench, the blind compare page, judge weights fitted to Victor's picks, and quality_level on
the audio tools."""
import json, os, random, subprocess, sys, tempfile
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
tmp = Path(tempfile.mkdtemp(prefix="mg560_"))
os.environ.update(STATE_DIR=str(tmp / "state"), OUTPUT_ROOT=str(tmp / "out"), WORKFLOW_DIR=str(REPO / "mcp" / "workflows"),
                  UI_HOSTS="testserver")
(tmp / "state" / "jobs").mkdir(parents=True)
(tmp / "out").mkdir()
sys.path.insert(0, str(REPO / "mcp" / "build"))
import server as S  # noqa: E402
import bench as B  # noqa: E402
import quality as Q  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

ok = 0


def check(c, msg):
    global ok
    assert c, msg
    ok += 1


# ---- the golden set
ids = [c["id"] for c in B.GOLDEN]
check(len(ids) == len(set(ids)) and len({c["seed"] for c in B.GOLDEN}) == len(B.GOLDEN), "unique ids and seeds")
check(all(c.get("slow") for c in B.GOLDEN if c["tool"] == "generate_video") and len(B.cases()) == len(B.GOLDEN) - 2,
      "the video cases are left out unless asked for")
calls = B.plan_calls(B.cases(ids=["img_sign"]), "20261219_010203")
check([(c[1], c[3]["quality_level"], c[3]["seed"]) for c in calls] == [("standard", "standard", 1105), ("best", "best", 1105)]
      and calls[0][3]["library"] == "personal" and calls[1][3]["name"] == "bench_img_sign_best_0203", calls)

# ---- every tool of the set takes quality_level (the bench sets it per job)
got = []
S.submit = lambda **kw: got.append(kw) or "job_id: 0123456789ab  (queue position 1)"
S._enqueue = lambda **kw: got.append(kw) or "0123456789ab"
S._position = lambda jid: 1
S.generate_sfx(prompt="a door", quality_level="standard")
S.generate_bgm(prompt="calm flute", quality_level="best")
S.generate_music(caption="folk", instrumental=True, duration_seconds=30, quality_level="standard")
S.generate_speech(text="hello there", library="personal", voice_description="a calm voice", quality_level="standard")
S.generate_dialogue(script="A: hi there", cast={"A": "a calm voice"}, library="personal",
                    quality_level="best")
check([g["params"]["quality_level"] for g in got] == ["standard", "best", "standard", "standard", "best"],
      [g["params"].get("quality_level") for g in got])
S.set_prefs({"quality": "best"})
got.clear()
S.generate_sfx(prompt="a door")
check(got[0]["params"]["quality_level"] == "best" and got[0]["params"]["quality_asked"] is None, "the console decides")

# ---- runs, pairs and votes
lib = S._dest("personal", "image")


def job(jid, tool, files, quality=None, status="done"):
    from PIL import Image
    for f in files.values():
        Image.new("RGB", (64, 64), (len(f) * 20 % 255, 90, 120)).save(lib / Path(f).name)
    S._jobs[jid] = {"id": jid, "tool": tool, "status": status, "library": "personal", "name": jid,
                    "files": {k: S._url(lib / Path(v).name) for k, v in files.items()},
                    **({"quality": quality} if quality else {})}


rec = B.new_run(B.cases(ids=["img_sign", "img_hands"]))
q = lambda m1, s1, l1, m2, s2, l2: {"level": "best", "candidates": 2, "scores": [
    {"match": m1, "severity": s1, "look": l1}, {"match": m2, "severity": s2, "look": l2}]}
job("std000000001", "generate_image", {"png": "s1.png"})
job("bst000000001", "generate_image", {"png": "b1.png", "alt1": "b1a.png"}, q(8, 2, 6, 7, 3, 7))
job("std000000002", "generate_image", {"png": "s2.png"})
job("bst000000002", "generate_image", {"png": "b2.png"}, status="running")
for case, level, jid in (("img_sign", "standard", "std000000001"), ("img_sign", "best", "bst000000001"),
                         ("img_hands", "standard", "std000000002"), ("img_hands", "best", "bst000000002")):
    B.add_job(rec["id"], case, level, "generate_image", jid)
st = B.runs()[0]
check(st["done"] == 3 and st["active"] == 1 and st["planned"] == 4, st)
pairs = B.all_pairs()
check(sorted(p["type"] for p in pairs) == ["judge", "level"], f"a level pair and a judge pair for the finished case: {pairs}")
lv = next(p for p in pairs if p["type"] == "level")
check(lv["a"]["role"] == "standard" and lv["b"]["role"] == "best" and lv["kind"] == "image", lv)

seen_flip = set()
for seed in range(20):
    n = B.next_pair(random.Random(seed))
    seen_flip.add(n["flip"])
    if n["pair"] == lv["id"]:
        left_role = "best" if n["flip"] else "standard"
        check((S._url(lib / "b1.png") if n["flip"] else S._url(lib / "s1.png")) == n["left"], "flip swaps the sides")
check(seen_flip == {True, False}, "sides come in both orders")
check("OPEN LATE" in B.next_pair(random.Random(1))["brief"], "the request is shown with the pair")
r = B.vote(lv["id"], True, "left")          # flipped: left is the best job
check(r["picked"] == "best", r)
jd = next(p for p in pairs if p["type"] == "judge")
r = B.vote(jd["id"], False, "right")        # not flipped: right is the runner-up
check(r["picked"] == "runner-up", r)
check(B.next_pair() is None, "both pairs voted: nothing left")
s = B.stats()["tools"]["generate_image"]
check(s["best"] == 1 and s["disagree"] == 1 and s["agreement"] == 0.0 and s["best_share"] == 1.0, s)
try:
    B.vote(lv["id"], False, "maybe")
    check(False, "a bad pick is refused")
except ValueError:
    check(True, "a bad pick is refused")

# ---- fitting the judge's weights
x_look = [((1.0, 0.0, -2.0), 0.0), ((-1.0, 0.0, 2.0), 1.0), ((0.5, 0.5, -2.0), 0.0), ((0.0, -0.5, 2.5), 1.0)] * 4
w = B.fit(x_look, prior=(0.45, 0.35, 0.20))
check(w[2] > 0.20 and abs(sum(w) - 1) < 0.01 and min(w) > 0, f"picks that follow the look raise its weight: {w}")
check(B.fit([], prior=(0.45, 0.35, 0.20)) == (0.45, 0.35, 0.20), "no picks: the defaults")
for k in range(B.MIN_FIT_VOTES):            # 12 judge pairs where Victor prefers the runner-up with the better look
    jid = f"jw{k:010d}"
    job(jid, "generate_image", {"png": f"w{k}.png", "alt1": f"w{k}a.png"}, q(8, 2, 5, 7, 2, 8))
    with (B._root() / "votes.jsonl").open("a") as f:
        f.write(json.dumps({"pair": f"p{k}", "type": "judge", "kind": "image", "tool": "generate_image",
                            "picked": "runner-up", "a": {"job": jid, "role": "winner"}, "b": {"job": jid}}) + "\n")
fitted = B.refit("image")
check(fitted and fitted[2] > 0.20, f"refit after enough picks: {fitted}")
check(Q.weights("image") == fitted and Q.weights("video") == Q.DEFAULT_WEIGHTS["video"], "the judge reads its new weights")
rep = Q.judge_pictures([lib / "w0.png", lib / "w0a.png"], "x", ask=lambda sy, c, n: {
    "pictures": {"A": {"match": 8, "severity": 2, "look": 4}, "B": {"match": 7, "severity": 2, "look": 9}},
    "ranking": ["A", "B"], "best": "A"})
check(rep["details"][0]["look"] == 4, "the composite uses the fitted weights (judge ran)")

# ---- loudness matching for audio pairs
au = S._dest("personal", "sfx")
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=440:d=2", "-af", "volume=0.9", str(au / "loud.flac")], check=True)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=440:d=2", "-af", "volume=0.1", str(au / "soft.flac")], check=True)
ga, gb = B.loudness_gains(S._url(au / "loud.flac"), S._url(au / "soft.flac"))
check(gb == 1.0 and 0.08 < ga < 0.16, f"the louder side is turned down to match: {ga} {gb}")

# ---- the console endpoints
H = {"X-MG": "1", "Origin": "http://testserver"}
B.plan_calls = lambda chosen, run_id: [("img_sign", "standard", "generate_image",
                                        {"prompt": "a sign", "library": "personal", "seed": 1, "quality_level": "standard"})]
S.submit = lambda **kw: "job_id: fedcba987654  (queue position 1)"
with TestClient(S.mcp.streamable_http_app()) as c:
    check(len(c.get("/api/bench/cases", headers=H).json()["cases"]) == len(B.GOLDEN), "cases listed")
    r = c.post("/api/bench/run", headers=H, json={"cases": ["img_sign"]}).json()
    check(r["queued"] == 1 and r["planned"] == 2, r)
    check(any(row["job_id"] == "fedcba987654" for row in c.get("/api/bench/runs", headers=H).json()["runs"][0]["rows"]),
          "the run records its job")
    check(c.get("/api/compare/next", headers=H).json()["pair"] is None, "no pair left")
    real_next = B.next_pair
    B.next_pair = lambda *a: {"pair": "p1", "left": S.PUBLIC_BASE_URL + "/files/personal/image/a.png",
                              "right": S.PUBLIC_BASE_URL + "/files/personal/image/b.png"}
    pr = c.get("/api/compare/next", headers=H).json()["pair"]
    check(pr["left"] == "/files/personal/image/a.png" and pr["right"].startswith("/files/"), ("same-origin pair", pr))
    B.next_pair = real_next
    check(c.post("/api/compare/vote", headers=H, json={"pair": "nope", "pick": "left"}).status_code == 400, "unknown pair")
    st = c.get("/api/compare/stats", headers=H).json()
    check("image" in st["weights"] and st["votes"] >= 14, st)
# ---- 5.61.1: a run bigger than the queue waits and is fed in
S.MAX_QUEUE = 5
B.FEED_HEADROOM = 0
S._jobs.clear()
fed = []
def fake_image(**kw):
    fed.append(kw)
    jid = f"{len(fed):012d}"
    S._jobs[jid] = {"id": jid, "status": "queued"}
    return f"job_id: {jid}"


S.generate_image = fake_image
r2 = B.new_run(B.cases(ids=["img_sign"]))
B.queue_run(r2["id"], [("img_sign", "standard", "generate_image", {"prompt": "a"}),
                       ("img_sign", "best", "generate_image", {"prompt": "b"})])
for k in range(4):
    S._jobs[f"busy{k:08d}"] = {"id": f"busy{k:08d}", "status": "queued"}
n1 = B.feed_once()
check(n1 == 1 and B.runs()[0]["waiting"] == 1, "one place free: one job sent, one waits")
check(B.feed_once() == 0, "a full queue sends nothing")
S._jobs.pop("busy00000000")
check(B.feed_once() == 1 and B.runs()[0]["waiting"] == 0 and len(B.runs()[0]["rows"]) == 2, "the rest follow")
html = (REPO / "mcp" / "build" / "ui" / "index.html").read_text()
check('["compare","Compare"]' in html and "compare: pgCompare" in html and "/api/compare/vote" in html, "the page")
print(f"check_560: {ok} checks passed")
