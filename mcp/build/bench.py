"""5.60: the golden-set bench and the blind compare page.

A fixed set of cases (invented subjects, fixed seeds) runs at the standard and the best level. Two kinds of blind pairs
come out of a run, shown side by side in random order on the console's Compare page:
  level: the standard job's result against the best job's result for the same case (is best really better?)
  judge: the best job's winner against its runner-up (does the judge pick what Victor would?)
Votes are stored; the stats say how often best wins and how often Victor agrees with the judge, and once there are
enough judge votes on pictures or videos, the judge's weights for match, cleanness and look are fitted to them
(quality.weights reads them).
"""
import hashlib
import json
import logging
import math
import random
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Optional

log = logging.getLogger("media-mcp.bench")
S = None
_lock = threading.Lock()

LEVELS = ("standard", "best")
MIN_FIT_VOTES = 12          # judge votes (not ties) on one kind before its weights are fitted

# Invented subjects only (no real people, no public figures, nobody under 18). Seeds are fixed so reruns compare.
GOLDEN = [
    {"id": "img_portrait", "tool": "generate_image", "seed": 1101,
     "args": {"prompt": "Photo portrait of an invented woman in her forties with short silver hair and a green "
                        "linen shirt, laughing on a balcony at golden hour, 85 mm lens, natural skin"}},
    {"id": "img_product", "tool": "generate_image", "seed": 1102,
     "args": {"prompt": "Studio product photo of a matte black ceramic coffee mug with steam rising, on a walnut "
                        "board, soft window light, shallow depth of field"}},
    {"id": "img_landscape", "tool": "generate_image", "seed": 1103, "args": {
        "prompt": "Wide landscape photo of a misty pine valley at sunrise with a winding river, dramatic light rays",
        "aspect_ratio": "16:9"}},
    {"id": "img_cartoon", "tool": "generate_image", "seed": 1104,
     "args": {"prompt": "Cartoon game character: a plump orange cat knight in dented silver armour holding a wooden "
                        "spoon as a sword, full body, clean outlines, flat colours, white background"}},
    {"id": "img_sign", "tool": "generate_image", "seed": 1105,
     "args": {"prompt": 'A hand-painted wooden shop sign that reads "OPEN LATE" hanging above a bakery door at night, '
                        "warm light"}},
    {"id": "img_hands", "tool": "generate_image", "seed": 1106,
     "args": {"prompt": "Close photo of an invented elderly man's hands shaping clay on a potter's wheel, workshop "
                        "light, detailed fingers"}},
    {"id": "vid_t2v_city", "tool": "generate_video", "seed": 1201, "slow": True,
     "args": {"prompt": "A slow dolly shot along a rainy neon-lit city street at night, reflections on the wet road, "
                        "people with umbrellas walking past", "duration_seconds": 5}},
    {"id": "vid_t2v_dog", "tool": "generate_video", "seed": 1202, "slow": True,
     "args": {"prompt": "A golden retriever runs toward the camera across a sunny meadow and jumps to catch a red "
                        "frisbee, slow motion", "duration_seconds": 5}},
    {"id": "sp_clone", "tool": "generate_speech", "seed": 1301,
     "args": {"text": "The lighthouse keeper climbed the stairs one last time, counting every step out loud.",
              "voice": "sw_her"}},
    {"id": "sp_design_old", "tool": "generate_speech", "seed": 1302,
     "args": {"text": "Back in my day, we fixed the tractor with wire, patience, and a very loud song.",
              "voice_description": "a warm, gravelly elderly man with a slow country drawl"}},
    {"id": "sp_design_news", "tool": "generate_speech", "seed": 1303,
     "args": {"text": "Tonight's forecast: clear skies over the valley, with a light breeze from the west.",
              "voice_description": "a crisp, confident female news anchor in her thirties"}},
    {"id": "sfx_door", "tool": "generate_sfx", "seed": 1401, "args": {"prompt": "a heavy wooden door creaking open slowly"}},
    {"id": "sfx_glass", "tool": "generate_sfx", "seed": 1402, "args": {"prompt": "a glass bottle shattering on stone"}},
    {"id": "sfx_coin", "tool": "generate_sfx", "seed": 1403, "args": {"prompt": "a bright coin pickup chime for a game"}},
    {"id": "sfx_thunder", "tool": "generate_sfx", "seed": 1404,
     "args": {"prompt": "a distant thunder roll followed by heavy rain", "duration_seconds": 6}},
    {"id": "mus_folk", "tool": "generate_music", "seed": 1501,
     "args": {"caption": "upbeat acoustic folk instrumental with fiddle, banjo and stomping percussion",
              "instrumental": True, "duration_seconds": 40}},
    {"id": "mus_pop", "tool": "generate_music", "seed": 1502,
     "args": {"caption": "bright indie pop song, female vocal, jangly guitars", "duration_seconds": 45,
              "lyrics": "[verse]\nSunlight on the station wall\nI can hear the trains still call\n[chorus]\n"
                        "We were running, we were young\nEvery word was on our tongue"}},
    {"id": "bgm_calm", "tool": "generate_bgm", "seed": 1601,
     "args": {"prompt": "calm village theme with flute and harp", "duration_seconds": 40}},
]


FEED_SECONDS = 30           # 5.61.1: how often the feeder tops the queue up with a run's waiting jobs
FEED_HEADROOM = 3           # leave this many queue places free for Victor's own jobs


def init(server) -> None:
    global S
    S = server
    (_root() / "runs").mkdir(parents=True, exist_ok=True)
    threading.Thread(target=_feeder, name="bench-feeder", daemon=True).start()
    import quality as _q
    _q.WEIGHTS_FILE = _root() / "judge_weights.json"
    _q.BIAS_FILE = _root() / "judge_order.json"          # 5.61.2: how often swapped sides change the judge's pick


def _root() -> Path:
    return S.STATE_DIR / "bench"


def _read(path: Path, default):
    try:
        return json.loads(path.read_text())
    except Exception:  # noqa: BLE001
        return default


def _write(path: Path, data) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(path)


def cases(include_slow: bool = False, ids: Optional[list] = None) -> list:
    out = [c for c in GOLDEN if (include_slow or not c.get("slow"))]
    if ids:
        out = [c for c in GOLDEN if c["id"] in ids]
    return out


# ------------------------------------------------------------------ runs
def plan_calls(case_list: list, run_id: str) -> list:
    """The tool calls of a run: (case id, level, tool, args)."""
    calls = []
    for c in case_list:
        for level in LEVELS:
            args = dict(c["args"], library="personal", seed=c["seed"], quality_level=level,
                        name=f"bench_{c['id']}_{level}_{run_id[-4:]}")
            calls.append((c["id"], level, c["tool"], args))
    return calls


def new_run(case_list: list) -> dict:
    run_id = time.strftime("%Y%m%d_%H%M%S")
    k = 2
    while (_root() / "runs" / f"{run_id}.json").exists():       # two runs in one second
        run_id, k = f"{time.strftime('%Y%m%d_%H%M%S')}_{k}", k + 1
    rec = {"id": run_id, "created": S.now(), "cases": [], "planned": len(case_list) * len(LEVELS)}
    _write(_root() / "runs" / f"{run_id}.json", rec)
    return rec


def queue_run(run_id: str, calls: list) -> None:
    """5.61.1: a run's tool calls wait in its record; the feeder submits them as the job queue has room (the queue
    holds 20 jobs, and a full run is 36)."""
    with _lock:
        path = _root() / "runs" / f"{run_id}.json"
        rec = _read(path, None)
        if rec is None:
            return
        rec["waiting"] = [{"case": c, "level": lv, "tool": t, "args": a} for c, lv, t, a in calls]
        _write(path, rec)


def _queue_room() -> int:
    try:
        busy = sum(1 for j in list(S._jobs.values()) if j.get("status") in ("queued", "running") and not j.get("parent"))
        return max(0, int(getattr(S, "MAX_QUEUE", 20)) - busy - FEED_HEADROOM)
    except Exception:  # noqa: BLE001
        return 0


_feed_lock = threading.Lock()


def feed_once() -> int:
    """Submit waiting calls while the queue has room. Returns how many were submitted."""
    # 5.63.0: one feeder at a time. The 30 s feeder thread and POST /api/bench/run both call this; each read the run
    # file and called the tool outside the lock, so the same waiting case could be submitted twice.
    if not _feed_lock.acquire(blocking=False):
        return 0
    try:
        return _feed_waiting()
    finally:
        _feed_lock.release()


def _feed_waiting() -> int:
    sent = 0
    for f in sorted((_root() / "runs").glob("*.json")):
        rec = _read(f, None) or {}
        while rec.get("waiting") and _queue_room() > 0:
            call = rec["waiting"][0]
            try:
                text = str(getattr(S, call["tool"])(**call["args"]))
                m = re.search(r"job_id: ([0-9a-f]{12})", text)
                err = None if m else text[:300]
                if not m and "queue is full" in text.lower():
                    break
            except Exception as exc:  # noqa: BLE001
                if "queue is full" in str(exc).lower():
                    break
                m, err = None, str(exc)[:300]
            with _lock:
                cur = _read(f, None) or rec
                cur["waiting"] = [w for w in cur.get("waiting", []) if w != call]
                cur["cases"].append({"case": call["case"], "level": call["level"], "tool": call["tool"],
                                     "job_id": m.group(1) if m else None, **({"error": err} if err else {})})
                _write(f, cur)
                rec = cur
            sent += 1
    return sent


def _feeder() -> None:
    while True:
        time.sleep(FEED_SECONDS)
        try:
            feed_once()
        except Exception as exc:  # noqa: BLE001
            log.warning("bench feeder: %s", exc)


def add_job(run_id: str, case_id: str, level: str, tool: str, job_id: Optional[str], error: Optional[str] = None) -> None:
    with _lock:
        path = _root() / "runs" / f"{run_id}.json"
        rec = _read(path, None)
        if rec is None:
            return
        rec["cases"].append({"case": case_id, "level": level, "tool": tool, "job_id": job_id,
                             **({"error": error[:300]} if error else {})})
        _write(path, rec)


def runs() -> list:
    out = []
    for f in sorted((_root() / "runs").glob("*.json"), reverse=True):
        rec = _read(f, None)
        if rec:
            out.append(run_status(rec))
    return out


def run_status(rec: dict) -> dict:
    rows, done, failed, active = [], 0, 0, 0
    for c in rec["cases"]:
        j = S._get(c["job_id"]) if c.get("job_id") else None
        st = (j or {}).get("status") or ("failed" if c.get("error") else "missing")
        done += st == "done"
        failed += st in ("failed", "cancelled", "missing")
        active += st in ("queued", "running")
        q = (j or {}).get("quality") or {}
        rows.append({**c, "status": st, "seconds": _secs(j), "candidates": q.get("candidates"),
                     "note": ((j or {}).get("notes") or [""])[-1][:160] if j else c.get("error")})
    return {"id": rec["id"], "created": rec["created"], "planned": rec.get("planned"), "done": done,
            "failed": failed, "active": active + len(rec.get("waiting") or []),
            "waiting": len(rec.get("waiting") or []), "rows": rows}


def _secs(j: Optional[dict]) -> Optional[int]:
    if not j or not j.get("started") or not j.get("finished"):
        return None
    try:
        from datetime import datetime
        a = datetime.fromisoformat(j["started"])
        b = datetime.fromisoformat(j["finished"])
        return int((b - a).total_seconds())
    except Exception:  # noqa: BLE001
        return None


# ------------------------------------------------------------------ pairs and votes
MAIN_KEYS = ("png", "mp4", "flac", "mp3", "ogg", "wav", "scene_flac")
ALT_KEYS = ("alt1", "alt1_mp4", "alt1_flac")


def _main(files: dict) -> Optional[str]:
    return next((files[k] for k in MAIN_KEYS if files.get(k)), None)


def _alt(files: dict) -> Optional[str]:
    return next((files[k] for k in ALT_KEYS if files.get(k)), None)


def _kind(url: str) -> str:
    ext = Path(url).suffix.lower()
    return "image" if ext in (".png", ".jpg", ".webp") else "video" if ext in (".mp4", ".webm") else "audio"


def all_pairs() -> list:
    """Every pair the finished runs offer (newest run first)."""
    out = []
    for f in sorted((_root() / "runs").glob("*.json"), reverse=True):
        rec = _read(f, None) or {}
        by = {}
        for c in rec.get("cases", []):
            j = S._get(c["job_id"]) if c.get("job_id") else None
            if j and j.get("status") == "done":
                by.setdefault(c["case"], {})[c["level"]] = j
        for case_id, lv in by.items():
            std, best = lv.get("standard"), lv.get("best")
            if std and best and _main(std.get("files") or {}) and _main(best.get("files") or {}):
                a, b = _main(std["files"]), _main(best["files"])
                out.append({"id": _pid(rec["id"], case_id, "level"), "run": rec["id"], "case": case_id,
                            "tool": best["tool"], "type": "level", "kind": _kind(b),
                            "a": {"job": std["id"], "url": a, "role": "standard"},
                            "b": {"job": best["id"], "url": b, "role": "best"}})
            if best and _alt(best.get("files") or {}) and _main(best.get("files") or {}):
                out.append({"id": _pid(rec["id"], case_id, "judge"), "run": rec["id"], "case": case_id,
                            "tool": best["tool"], "type": "judge", "kind": _kind(_main(best["files"])),
                            "a": {"job": best["id"], "url": _main(best["files"]), "role": "winner"},
                            "b": {"job": best["id"], "url": _alt(best["files"]), "role": "runner-up"}})
    return out


def _pid(run_id: str, case_id: str, typ: str) -> str:
    return hashlib.sha1(f"{run_id}|{case_id}|{typ}".encode()).hexdigest()[:12]


def votes() -> list:
    path = _root() / "votes.jsonl"
    if not path.is_file():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except Exception:  # noqa: BLE001
            continue
    return out


def next_pair(rng: Optional[random.Random] = None) -> Optional[dict]:
    """A pair not voted on yet, sides in random order. Audio pairs carry a gain for each side so both play equally
    loud. The roles stay on the server; the page only sees left and right."""
    rng = rng or random.Random()
    voted = {v["pair"] for v in votes()}
    left = [p for p in all_pairs() if p["id"] not in voted]
    if not left:
        return None
    p = rng.choice(left)
    flip = rng.random() < 0.5
    l, r = (p["b"], p["a"]) if flip else (p["a"], p["b"])
    out = {"pair": p["id"], "flip": flip, "kind": p["kind"], "tool": p["tool"], "case": p["case"],
           "left": l["url"], "right": r["url"], "remaining": len(left)}
    if p["kind"] == "audio":
        gl, gr = loudness_gains(l["url"], r["url"])
        out.update(left_gain=gl, right_gain=gr)
    case = next((c for c in GOLDEN if c["id"] == p["case"]), None)
    if case:
        out["brief"] = case["args"].get("prompt") or case["args"].get("caption") or case["args"].get("text") or ""
    return out


def loudness_gains(url_a: str, url_b: str) -> tuple:
    """Volume (0-1) for each so both play at the quieter one's integrated loudness."""
    la, lb = _lufs(S._url_to_path(url_a)), _lufs(S._url_to_path(url_b))
    if la is None or lb is None:
        return 1.0, 1.0
    low = min(la, lb)
    return round(10 ** ((low - la) / 20), 3), round(10 ** ((low - lb) / 20), 3)


def _lufs(path) -> Optional[float]:
    try:
        r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af", "ebur128", "-f", "null", "-"],
                           capture_output=True, text=True, timeout=120)
        m = re.findall(r"I:\s+(-?[\d.]+) LUFS", r.stderr)
        return float(m[-1]) if m else None
    except Exception:  # noqa: BLE001
        return None


def vote(pair_id: str, flip: bool, pick: str) -> dict:
    if pick not in ("left", "right", "same"):
        raise ValueError('pick must be "left", "right" or "same"')
    p = next((x for x in all_pairs() if x["id"] == pair_id), None)
    if p is None:
        raise ValueError("unknown pair")
    chose = None
    if pick != "same":
        chose = ("b" if pick == "left" else "a") if flip else ("a" if pick == "left" else "b")
    rec = {"pair": pair_id, "time": S.now(), "type": p["type"], "case": p["case"], "tool": p["tool"],
           "kind": p["kind"], "picked": p[chose]["role"] if chose else "same", "a": p["a"], "b": p["b"]}
    with _lock:
        with (_root() / "votes.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
    if p["type"] == "judge" and p["kind"] in ("image", "video"):
        refit(p["kind"])
    return rec


def stats() -> dict:
    tools = {}
    for v in votes():
        t = tools.setdefault(v["tool"], {"best": 0, "standard": 0, "level_same": 0, "agree": 0, "disagree": 0,
                                         "judge_same": 0})
        if v["type"] == "level":
            t["best" if v["picked"] == "best" else "standard" if v["picked"] == "standard" else "level_same"] += 1
        else:
            t["agree" if v["picked"] == "winner" else "disagree" if v["picked"] == "runner-up" else "judge_same"] += 1
    for t in tools.values():
        n = t["agree"] + t["disagree"]
        t["agreement"] = round(t["agree"] / n, 2) if n else None
        m = t["best"] + t["standard"]
        t["best_share"] = round(t["best"] / m, 2) if m else None
    order = _read(_root() / "judge_order.json", {})
    for row in order.values():
        n = row.get("agree", 0) + row.get("split", 0)
        row["split_share"] = round(row.get("split", 0) / n, 2) if n else None
    return {"tools": tools, "weights": _read(_root() / "judge_weights.json", {}), "votes": len(votes()),
            "judge_order": order}


# ------------------------------------------------------------------ fitting the judge's weights
def _details(job_id: str, role: str) -> Optional[dict]:
    """The judge's scores for the winner (role winner) or the runner-up of a best job."""
    j = S._get(job_id) or {}
    q = j.get("quality") or {}
    takes = q.get("takes") or q.get("scores") or []          # video jobs keep "takes", picture jobs "scores"
    if isinstance(takes, list) and len(takes) >= 2:
        t = takes[0] if role == "winner" else takes[1]
        if all(k in t for k in ("match", "severity", "look")):
            return {"match": float(t["match"]), "clean": 10 - float(t["severity"]), "look": float(t["look"])}
    return None


def fit(samples: list, prior=(0.45, 0.35, 0.20), l2: float = 2.0, steps: int = 400) -> tuple:
    """Logistic regression without intercept on the score differences (winner minus runner-up) against Victor's
    pick, starting from and pulled toward the current weights; weights kept positive and summing to 1."""
    w = list(prior)
    if not samples:
        return tuple(w)
    for _ in range(steps):
        g = [0.0, 0.0, 0.0]
        for x, y in samples:
            z = sum(wi * xi for wi, xi in zip(w, x))
            pz = 1 / (1 + math.exp(-max(-30, min(30, z))))
            for i in range(3):
                g[i] += (pz - y) * x[i]
        for i in range(3):
            g[i] = g[i] / len(samples) + l2 * (w[i] - prior[i]) / len(samples)
            w[i] = max(0.02, w[i] - 0.05 * g[i])
        tot = sum(w)
        w = [wi / tot for wi in w]
    return tuple(round(wi, 3) for wi in w)


def refit(kind: str) -> Optional[tuple]:
    samples = []
    for v in votes():
        if v["type"] != "judge" or v["kind"] != kind or v["picked"] == "same":
            continue
        a, b = _details(v["a"]["job"], "winner"), _details(v["a"]["job"], "runner-up")
        if not a or not b:
            continue
        x = (a["match"] - b["match"], a["clean"] - b["clean"], a["look"] - b["look"])
        samples.append((x, 1.0 if v["picked"] == "winner" else 0.0))
    if len(samples) < MIN_FIT_VOTES:
        return None
    import quality as _q
    w = fit(samples, prior=_q.DEFAULT_WEIGHTS[kind])
    path = _root() / "judge_weights.json"
    with _lock:
        data = _read(path, {})
        data[kind] = {"match": w[0], "clean": w[1], "look": w[2], "votes": len(samples), "fitted": S.now()}
        _write(path, data)
    log.info("judge weights for %s fitted to %d votes: %s", kind, len(samples), w)
    return w
