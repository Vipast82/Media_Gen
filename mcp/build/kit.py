"""
kit: parody and comedy kit (v5.7).

  create_parody_music_video   one call: generate_parody_song -> create_music_video -> add_captions (karaoke). Each
                              step is a real job (listed, downloadable on its own); the parent job runs them in order
                              and resumes after a restart.
  convert_voice               say a line yourself, get it back in a registered voice with your timing and delivery
                              (Chatterbox VC in ComfyUI, MIT). Long clips are cut at pauses and put back on the
                              original timing.
  create_comic                comic page and/or motion comic: AI-drawn panels (characters kept consistent from
                              reference pictures), real-text speech bubbles, captions and sound-effect lettering;
                              the motion version voices every bubble in each character's voice, adds sound effects
                              and pops the bubbles in as they are spoken.
"""
from __future__ import annotations

import math
import re
import shutil
import subprocess
from pathlib import Path
from typing import Literal, Optional

import producer
import studio

S = None  # the server module, set by register()

VC_NODE = "FL_ChatterboxVC"
VC_PACK = "https://github.com/filliptm/ComfyUI_Fill-ChatterBox"
VC_CHUNK = 20.0                                    # seconds per conversion chunk (cut at pauses)
COMIC_PAGE = {"square": (2160, 2160), "portrait": (1800, 2400), "landscape": (2400, 1350), "vertical": (1350, 2400)}
MOTION_SIZE = {"landscape": "landscape", "vertical": "vertical", "square": "square", "portrait": "portrait"}
KIND_STYLE = {"shout": "shouting, loud and excited", "whisper": "whispering, quiet", "thought": "thinking aloud, soft"}
NO_TEXT = producer.NO_TEXT


def _prod(jid: str) -> dict:
    return (S._get(jid) or {}).get("prod") or {}


def _save_prod(jid: str, prod: dict) -> None:
    S._update(jid, prod=prod)


def _add_child(jid: str, cjid: str) -> None:
    kids = list((S._get(jid) or {}).get("children") or [])
    if cjid not in kids:
        S._update(jid, children=kids + [cjid])


def _path_of(url: Optional[str]) -> Optional[Path]:
    return S._url_to_path(url) if url else None


# ================================================================== create_parody_music_video
def run_parody_video(client, jid: str) -> None:
    job = S._get(jid)
    p = job["params"]
    if job["status"] != "running":
        S._update(jid, status="running", started=S.now())
    if producer._route(jid, job) == "cpu":
        return finish_parody_video(client, jid)
    if job.get("phase") == "assemble":
        return producer._hand_to_cpu(jid)
    prod = _prod(jid)
    prog = producer._progress(jid)
    # 1. the parody song (singer service)
    if not prod.get("song_job"):
        prod["song_job"] = S.create_child(jid, p["parody"])
        _save_prod(jid, prod)
        _add_child(jid, prod["song_job"])
    prog(f"step 1 of 3: singing the parody (job {prod['song_job']})")
    song = S.run_child(client, prod["song_job"], "the parody song")
    # 2. the music video, on the finished song
    if not prod.get("video_job"):
        v = dict(p["video"])
        song_len = float(S._probe(_path_of(song["files"].get("flac")) or "").get("duration") or 0)
        if v.get("shots") and song_len:
            last = v["shots"][-1]                      # the estimate at submit time can be a fraction of a second off
            if song_len < float(last["end"]) <= song_len + 1.5:
                last["end"] = round(song_len, 2)
        spec = S.capture_job("create_music_video", song=prod["song_job"], **v)
        prod["video_job"] = S.create_child(jid, spec)
        _save_prod(jid, prod)
        _add_child(jid, prod["video_job"])
    prog(f"step 2 of 3: making the music video (job {prod['video_job']})")
    S.run_child(client, prod["video_job"], "the music video")
    if p.get("captions", "karaoke") == "none":
        return finish_parody_video(client, jid)
    producer._hand_to_cpu(jid)


def finish_parody_video(client, jid: str) -> None:
    job = S._get(jid)
    p = job["params"]
    prod = _prod(jid)
    song = S._get(prod["song_job"])
    video = S._get(prod["video_job"])
    files, notes = {}, []
    main = None
    if p.get("captions", "karaoke") != "none":
        if not prod.get("captions_job"):
            spec = S.capture_job("add_captions", video=prod["video_job"], library="personal", style=p["captions"],
                                 parody_job=prod["song_job"], position=p.get("caption_position") or "auto",
                                 name=job["name"])
            prod["captions_job"] = S.create_child(jid, spec)
            _save_prod(jid, prod)
            _add_child(jid, prod["captions_job"])
        S._update(jid, progress=f"step 3 of 3: lyric captions (job {prod['captions_job']})")
        cap = S.run_child(client, prod["captions_job"], "the lyric captions")
        files.update({k: v for k, v in cap["files"].items() if k in ("mp4", "srt", "vtt")})
        main = _path_of(cap["files"].get("mp4"))
        files["uncaptioned_mp4"] = video["files"].get("mp4")
    else:
        files["mp4"] = video["files"].get("mp4")
        main = _path_of(files["mp4"])
    for k in ("flac", "mp3", "vocal_only_flac"):
        if song["files"].get(k):
            files[f"song_{k}"] = song["files"][k]
    rep = song.get("line_report") or []
    if rep:
        clear = [ln for ln in rep if isinstance(ln, dict) and ln.get("clarity") is not None]
        if clear:
            low = [ln for ln in clear if float(ln["clarity"]) < 0.7]
            notes.append(f"word check: {len(clear) - len(low)} of {len(clear)} lines clear"
                         + (f"; unclear lines: {', '.join(str(ln.get('n')) for ln in low[:12])}" if low else ""))
    notes.append(f"steps: song {prod['song_job']}, video {prod['video_job']}"
                 + (f", captions {prod['captions_job']}" if prod.get("captions_job") else ""))
    notes.append("Each step is its own job: retry the song or the video on its own and run add_captions again if one "
                 "part needs another take.")
    studio._done(jid, job, files, main, notes=notes)


# ================================================================== convert_voice
def vc_available() -> Optional[bool]:
    """True/False when ComfyUI answers, None when it can't be reached right now."""
    import httpx
    try:
        r = httpx.get(f"{S.COMFY_URL}/object_info/{VC_NODE}", timeout=6)
        return r.status_code == 200 and VC_NODE in (r.json() or {})
    except Exception:  # noqa: BLE001
        return None


def vc_missing_text() -> str:
    return (f"voice conversion needs the ComfyUI node pack ComfyUI_Fill-ChatterBox ({VC_PACK}, MIT), which is not "
            "installed in ComfyUI. Install it once (see the media-gen docs: clone into custom_nodes, pip install with "
            "the constraints file, restart ComfyUI), then try again.")


def split_at_pauses(path: str, total: float, limit: float = VC_CHUNK) -> list[tuple[float, float]]:
    """(start, end) chunks of at most `limit` seconds, cut in the middle of pauses where possible."""
    res = subprocess.run([S.FFMPEG, "-hide_banner", "-nostats", "-i", path, "-af",
                          "silencedetect=noise=-35dB:d=0.25", "-f", "null", "-"], capture_output=True, text=True)
    starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", res.stderr)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", res.stderr)]
    mids = [(a + b) / 2 for a, b in zip(starts, ends)]
    chunks, t = [], 0.0
    while total - t > limit:
        cands = [m for m in mids if t + 6 <= m <= t + limit]
        cut = max(cands) if cands else t + limit
        chunks.append((round(t, 3), round(cut, 3)))
        t = cut
    chunks.append((round(t, 3), round(total, 3)))
    return chunks


def _pcm16(path: str, seconds: Optional[float] = None):
    import numpy as np
    args = [S.FFMPEG, "-hide_banner", "-loglevel", "error", "-i", path]
    if seconds:
        args += ["-t", f"{seconds:.3f}"]
    raw = subprocess.run(args + ["-ac", "1", "-ar", "16000", "-f", "s16le", "-"], capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.int16).astype("float32") / 32768.0


def same_audio(a: str, b: str) -> bool:
    """True when b is (nearly) the same recording as a: the VC node hands the input back on some errors."""
    import numpy as np
    x, y = _pcm16(a), _pcm16(b)
    n = min(len(x), len(y))
    if n < 1600:
        return False
    x, y = x[:n] - x[:n].mean(), y[:n] - y[:n].mean()
    d = float(np.sqrt((x * x).sum() * (y * y).sum()))
    return d > 0 and float((x * y).sum()) / d > 0.9


def run_convert_voice(client, jid: str) -> None:
    job = S._get(jid)
    p = job["params"]
    S._update(jid, status="running", started=job.get("started") or S.now())
    if vc_available() is False:
        raise RuntimeError(vc_missing_text())
    work = studio._work(jid)
    prog = producer._progress(jid)
    try:
        src = work / "source.wav"
        S._ffmpeg_ok("-i", p["inputs"]["audio"], "-ac", "1", "-ar", "24000", str(src), what="reading the recording")
        total = float(S._probe(src).get("duration") or 0)
        chunks = split_at_pauses(str(src), total)
        target = work / "target.wav"
        S._ffmpeg_ok("-i", p["inputs"]["voice"], "-t", "12", "-ac", "1", "-ar", "24000", str(target), what="reading the voice")
        parts = []
        for i, (a, b) in enumerate(chunks):
            c = work / f"chunk{i:02d}.wav"
            S._ffmpeg_ok("-ss", f"{a:.3f}", "-to", f"{b:.3f}", "-i", str(src), str(c), what=f"cutting part {i + 1}")
            parts.append(c)
        prog(f"converting {total:.0f} s in {len(parts)} part(s)")

        def make_graph():
            names = {"target": S._comfy_upload(client, str(target), f"mcp_{jid}_target.wav")}
            for i, c in enumerate(parts):
                names[f"c{i}"] = S._comfy_upload(client, str(c), f"mcp_{jid}_part{i:02d}.wav")
            g = {"100": {"class_type": "LoadAudio", "inputs": {"audio": names["target"]}}}
            for i in range(len(parts)):
                g[str(110 + i)] = {"class_type": "LoadAudio", "inputs": {"audio": names[f"c{i}"]}}
                g[str(200 + i)] = {"class_type": VC_NODE, "inputs": {
                    "input_audio": [str(110 + i), 0], "target_voice": ["100", 0], "seed": int(p["seed"]) % 4294967295,
                    "use_cpu": False, "keep_model_loaded": False}}
                S._speech_save(g, str(300 + i), [str(200 + i), 0], f"mcp/{jid}/vc{i:02d}")
            return g
        entry = S._comfy_exec(client, jid, "vc", make_graph)
        prog("putting the parts back on your timing")
        fixed = []
        for i, (a, b) in enumerate(chunks):
            out = (entry.get("outputs", {}).get(str(300 + i)) or {}).get("audio") or []
            if not out:
                raise RuntimeError(f"ComfyUI returned no audio for part {i + 1}")
            got = S._take(out[0], work / f"vc{i:02d}.flac")
            if same_audio(str(parts[i]), str(got)):
                raise RuntimeError("the Chatterbox VC node returned the original recording unchanged (it does that "
                                   "when the conversion fails); see the ComfyUI log for the reason")
            f = work / f"fix{i:02d}.wav"
            S._ffmpeg_ok("-i", str(got), "-af", f"aresample=24000,aformat=sample_fmts=s16:channel_layouts=mono,apad,"
                         f"atrim=0:{b - a:.3f}", str(f), what=f"timing part {i + 1}")
            fixed.append(f)
        lst = work / "parts.txt"
        lst.write_text("".join(f"file '{x.resolve().as_posix()}'\n" for x in fixed))
        dest = S._dest(job["library"], "speech")
        base = f"{job['name']}_{jid[:8]}"
        master = dest / f"{base}.flac"
        S._ffmpeg_ok("-f", "concat", "-safe", "0", "-i", str(lst), "-c:a", "flac", str(master), what="joining the parts")
        game_src, steps = S._game_ready(master, "speech", True, False)   # no trimming: the timing is the point
        if Path(game_src) != master:
            # the converted voice comes out quiet (about -34 LUFS): level the master too, not only the game copies
            levelled = work / "levelled.flac"
            S._ffmpeg_ok("-i", str(game_src), "-c:a", "flac", str(levelled), what="levelling the voice")
            shutil.copyfile(levelled, master)
        levels = S._levels(master)
        files = {"flac": S._url(master)}
        for ext in ("mp3", "ogg"):
            o = dest / f"{base}.{ext}"
            if S._game_copy(game_src, o, ext, master):
                files[ext] = S._url(o)
        for tmp in (master.with_suffix(".work.wav"), master.with_suffix(".norm.wav")):
            tmp.unlink(missing_ok=True)
        S._sidecar(master, job, levels=levels, processing=steps)
        S._update(jid, status="done", finished=S.now(), files=files, levels=levels, progress=None,
                  notes=[f"{total:.1f} s converted in {len(parts)} part(s); same length and timing as your recording"])
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ================================================================== create_comic
def comic_rows(n: int, w: int, h: int, rows: Optional[list] = None) -> list[int]:
    if rows:
        return rows
    if w > h * 1.2:
        per = 3
    elif h > w * 1.5:
        per = 1 if n <= 4 else 2
    else:
        per = 2
    r = math.ceil(n / per)
    base, extra = divmod(n, r)
    return [base] * (r - extra) + [base + 1] * extra


def comic_cells(n: int, w: int, h: int, title: bool, rows: Optional[list] = None) -> tuple[list[dict], float, float]:
    """Panel rectangles as fractions of the page, plus the title band (y, height)."""
    rows = comic_rows(n, w, h, rows)
    m = min(w, h)
    margin, gut = 0.028 * m, 0.016 * m
    top = margin + (0.085 * h if title else 0)
    rh = (h - top - margin - gut * (len(rows) - 1)) / len(rows)
    cells = []
    for r, cnt in enumerate(rows):
        cw = (w - 2 * margin - gut * (cnt - 1)) / cnt
        for c in range(cnt):
            cells.append({"x": (margin + c * (cw + gut)) / w, "y": (top + r * (rh + gut)) / h, "w": cw / w, "h": rh / h})
    return cells[:n], margin / h, 0.07 if title else 0.0


def nearest_aspect(ratio: float) -> str:
    best = None
    for key in S.ASPECTS:
        a, b = (int(x) for x in key.split(":"))
        d = abs(math.log(ratio / (a / b)))
        if best is None or d < best[0]:
            best = (d, key)
    return best[1]


def panel_characters(panel: dict, chars: dict) -> list[str]:
    names = list(panel.get("characters") or [])
    for b in panel.get("bubbles") or []:
        if b.get("who") and b["who"] not in names:
            names.append(b["who"])
    scene = " " + (panel.get("scene") or "").lower() + " "
    for name in chars:
        if name not in names and re.search(rf"\b{re.escape(name.lower())}\b", scene):
            names.append(name)
    return [n for n in names if n in chars]


def panel_prompt(panel: dict, chars: dict, names: list[str], style: str, with_refs: list[str]) -> str:
    desc = [f"{n}: {chars[n]['description']}" for n in names if chars[n].get("description")]
    ref_txt = ""
    if with_refs:
        ref_txt = ("Keep each character exactly as in the reference pictures (" +
                   ", ".join(f"picture {k + 1} is {n}" for k, n in enumerate(with_refs)) + "). ")
    return (f"{ref_txt}Comic book panel in this style: {style}. {panel['scene']}. "
            + (f"Characters: {'; '.join(desc)}. " if desc else "")
            + "Clear, readable composition with expressive faces; keep the top of the frame fairly plain so "
              "speech bubbles can go there" + NO_TEXT)


def gen_panel(client, jid: str, i: int, panel: dict, chars: dict, style: str, aspect: str, seed: int, dest: Path) -> Optional[str]:
    if dest.is_file():
        return str(dest)
    names = panel_characters(panel, chars)
    refs = [n for n in names if chars[n].get("image")][:4]
    prompt = panel_prompt(panel, chars, names, style, refs)
    for attempt in range(2):
        sd = int(seed) + 31 * i + attempt * 1000
        try:
            if refs:
                kp = {"prompt": prompt[:1800], "enhance": True, "aspect": aspect, "megapixels": producer.SCENE_MEGAPIXELS, "seed": sd}

                def make_graph():
                    up = {f"image{k}": S._comfy_upload(client, chars[n]["image"], f"mcp_{jid}_ref{k}{Path(chars[n]['image']).suffix.lower()}")
                          for k, n in enumerate(refs)}
                    return S.BUILDERS["klein_edit"](kp, f"mcp/{jid}/panel{i:02d}", up)
                entry = S._comfy_exec(client, jid, f"panel{i}_{attempt}", make_graph)
                images = S._outputs(entry, "images")
                if images:
                    S._take(images[0], dest)
                    return str(dest)
            else:
                got = producer.gen_image(client, jid, f"panel{i:02d}_{attempt}", prompt, aspect, sd, dest)
                if got:
                    return got
        except S.JobCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            S.log.warning("job %s panel %d attempt %d failed: %s", jid, i + 1, attempt + 1, exc)
            _PANEL_ERR[jid] = str(exc)[:300]
    return None


_PANEL_ERR: dict = {}


def comic_lines(p: dict) -> list[dict]:
    """Every spoken thing in reading order: {panel, kind: caption|bubble, k, who, text, style}."""
    out = []
    for i, panel in enumerate(p["panels"]):
        if panel.get("caption") and p.get("narrate_captions", True):
            out.append({"panel": i, "kind": "caption", "k": 0, "who": "__narrator", "text": panel["caption"], "style": None})
        for k, b in enumerate(panel.get("bubbles") or []):
            out.append({"panel": i, "kind": "bubble", "k": k, "who": b.get("who") or "__narrator", "text": b["text"],
                        "style": b.get("delivery") or KIND_STYLE.get(b.get("kind") or "")})
    return out


def gen_cast(client, jid: str, lines: list[dict], cast: dict, engine: str, seed: int, parts: Path, prod: dict) -> list[dict]:
    """Voice every line in its character's voice -> [{path, dur}] per line. A designed (described) voice says its first
    line in batch 1; its other lines clone that take in batch 2, so each character keeps one voice."""
    if prod.get("speech") and all(Path(x["path"]).is_file() for x in prod["speech"] if x):
        return prod["speech"]
    common = S._speech_common(engine, producer.PIPELINE_SPEECH_QUALITY, 2.0)
    result: list = [None] * len(lines)
    first: dict = {}
    b1, b2 = [], []
    for i, ln in enumerate(lines):
        v = cast[ln["who"]]
        if v.get("path"):
            b1.append(i)
        elif ln["who"] not in first:
            first[ln["who"]] = i
            b1.append(i)
        else:
            b2.append(i)
    for b, idx in enumerate((b1, b2)):
        if not idx:
            continue
        glines, inputs = [], {}
        for i in idx:
            ln, v = lines[i], cast[lines[i]["who"]]
            line = {"text": ln["text"], "style": ln.get("style") or v.get("style")}
            if v.get("path"):
                line.update(voice_key=v["voice_key"], transcript=None if line["style"] else v.get("transcript"))
                inputs[v["voice_key"]] = v["path"]
            elif b == 1:
                f = first[ln["who"]]
                key = "take_" + re.sub(r"\W+", "_", ln["who"]).strip("_").lower()
                line.update(voice_key=key, transcript=None if line["style"] else lines[f]["text"])
                inputs[key] = result[f]["path"]
            else:
                line["description"] = v.get("description") or producer.DEFAULT_NARRATOR
            glines.append(line)
        params = dict(common, lines=glines, seed=int(seed) + b * 100, inputs=inputs)
        producer._progress(jid)(f"voices: {len(idx)} line(s)" + (" (each character's first line)" if b == 0 and b2 else ""))

        def make_graph(params=params, inputs=inputs, b=b):
            names = {k: S._comfy_upload(client, v, f"mcp_{jid}_{k}{Path(v).suffix.lower()}") for k, v in inputs.items()}
            return S.BUILDERS["speech"](params, f"mcp/{jid}/cast{b}", names)
        entry = S._comfy_exec(client, jid, f"cast{b}", make_graph)
        for k, i in enumerate(idx):
            out = (entry.get("outputs", {}).get(str(300 + k)) or {}).get("audio") or []
            if not out:
                raise RuntimeError(f"ComfyUI returned no audio for line {i + 1}")
            raw = S._take(out[0], parts / f"line{i + 1:02d}_raw.flac")
            fl = parts / f"line{i + 1:02d}.flac"
            S._ffmpeg_ok("-i", str(raw), "-af",
                         "silenceremove=start_periods=1:start_threshold=-50dB:start_silence=0.05,areverse,"
                         "silenceremove=start_periods=1:start_threshold=-50dB:start_silence=0.12,areverse,"
                         "aresample=48000,aformat=sample_fmts=s16:channel_layouts=mono", "-c:a", "flac", str(fl),
                         what="trimming a voice line")
            raw.unlink(missing_ok=True)
            result[i] = {"path": str(fl), "dur": round(float(S._probe(fl).get("duration") or 0), 3)}
    prod["speech"] = result
    _save_prod(jid, prod)
    return result


def motion_timing(p: dict, lines: list[dict], speech: Optional[list]) -> list[dict]:
    """Per panel: its length and when each caption / bubble / sound appears (seconds from the panel's start)."""
    plan = []
    for i, panel in enumerate(p["panels"]):
        t, bubbles, cap_t, voice = 0.5, [], None, []
        for li, ln in enumerate(lines):
            if ln["panel"] != i:
                continue
            d = (speech[li] or {}).get("dur") if speech else None
            if not d:
                d = 0.6 + 0.3 * len(ln["text"].split())      # reading time when there is no voice
            if ln["kind"] == "caption":
                cap_t = t
            else:
                bubbles.append(round(t, 2))
            if speech and speech[li]:
                voice.append((li, t))
            t += d + 0.3
        n_b = len(panel.get("bubbles") or [])
        while len(bubbles) < n_b:                            # silent bubbles (no voice): read time each
            bubbles.append(round(t, 2))
            t += 1.4
        length = max(t + 0.7, float(panel.get("duration") or 0), 2.5)
        plan.append({"length": round(length, 2), "bubbles": bubbles, "caption_t": cap_t if cap_t is not None else 0.15,
                     "sfx_t": float(panel.get("sfx_time") if panel.get("sfx_time") is not None else 0.35), "voice": voice})
    return plan


def run_comic(client, jid: str) -> None:
    job = S._get(jid)
    p = job["params"]
    if job["status"] != "running":
        S._update(jid, status="running", started=S.now())
    if producer._route(jid, job) == "cpu":
        return assemble_comic(jid)
    if job.get("phase") == "assemble":
        return producer._hand_to_cpu(jid)
    prod = _prod(jid)
    parts = producer._parts_dir(job)
    prog = producer._progress(jid)
    try:
        imgs = prod.setdefault("images", {})
        for i, panel in enumerate(p["panels"]):
            if imgs.get(str(i)) and Path(imgs[str(i)]).is_file():
                continue
            prog(f"drawing panel {i + 1} of {len(p['panels'])}")
            imgs[str(i)] = gen_panel(client, jid, i, panel, p["characters"], p["style"], p["aspects"][i], p["seed"],
                                     parts / f"panel{i + 1:02d}.png") or ""
            _save_prod(jid, prod)
        if not any(imgs.get(str(i)) for i in range(len(p["panels"]))):
            # not one picture: most often the card was still busy (another service had just stopped); wait for
            # it once and try again, and if that fails too, fail the job rather than deliver blank panels
            S._wait_vram(client)
            for i, panel in enumerate(p["panels"]):
                prog(f"drawing panel {i + 1} of {len(p['panels'])} (second round)")
                imgs[str(i)] = gen_panel(client, jid, i, panel, p["characters"], p["style"], p["aspects"][i],
                                         p["seed"] + 7, parts / f"panel{i + 1:02d}.png") or ""
                _save_prod(jid, prod)
            if not any(imgs.get(str(i)) for i in range(len(p["panels"]))):
                why = _PANEL_ERR.pop(jid, "")
                raise RuntimeError(f"none of the {len(p['panels'])} panel pictures could be drawn"
                                   + (f" (last error: {why})" if why else "") + "; nothing was assembled")
        _PANEL_ERR.pop(jid, None)
        if p["motion"]:
            lines = comic_lines(p)
            if lines and p.get("voices", True):
                gen_cast(client, jid, lines, p["cast"], p["engine"], p["seed"], parts, prod)
            sfx = prod.setdefault("sfx", {})
            for i, panel in enumerate(p["panels"]):
                if panel.get("sound") and str(i) not in sfx:
                    prog(f"sound effect for panel {i + 1}")
                    dest = parts / f"sfx{i + 1:02d}.flac"
                    params = S._sa3_params(panel["sound"], "SFX", float(panel.get("sound_seconds") or 2.5), S.pipeline_sfx_model(),
                                           None, None, p["seed"] + 500 + i, "sfx")
                    try:
                        entry = S._comfy_exec(client, jid, f"sfx{i}", lambda params=params, i=i: S.BUILDERS["sa3"](params, f"mcp/{jid}/sfx{i}", {}))
                        audio = S._outputs(entry, "audio")
                        sfx[str(i)] = str(S._take(audio[0], dest)) if audio else ""
                    except S.JobCancelled:
                        raise
                    except Exception as exc:  # noqa: BLE001
                        S.log.warning("job %s sfx %d failed: %s", jid, i, exc)
                        sfx[str(i)] = ""
                    _save_prod(jid, prod)
            if p.get("music") not in (None, "", "none") and not prod.get("music") and not (p.get("inputs") or {}).get("music"):
                plan = motion_timing(p, comic_lines(p), prod.get("speech"))
                total = sum(x["length"] for x in plan)
                prog("music bed")
                prod["music"] = producer.gen_music(client, jid, producer._music_prompt(p["music"], "funny playful"),
                                                   total, p["seed"] + 7, parts / "music.flac") or ""
                _save_prod(jid, prod)
    finally:
        S._comfy_free(client)
    producer._hand_to_cpu(jid)


def _panel_spec(p: dict, i: int, image: Optional[str], plan: Optional[dict] = None) -> dict:
    panel = p["panels"][i]
    bubbles = []
    for k, b in enumerate(panel.get("bubbles") or []):
        bb = {"text": b["text"], "kind": b.get("kind") or "speech", "at": b.get("at") or ""}
        for key in ("x", "y"):
            if b.get(key) is not None:
                bb[key] = b[key]
        if plan:
            bb["t"] = plan["bubbles"][k]
        bubbles.append(bb)
    out = {"image": image, "caption": panel.get("caption"), "sfx": panel.get("sfx"), "sfx_at": panel.get("sfx_at"),
           "bubbles": bubbles}
    if plan:
        out.update(caption_t=plan["caption_t"], sfx_t=plan["sfx_t"])
    return out


def assemble_comic(jid: str) -> None:
    job = S._get(jid)
    p = job["params"]
    prod = _prod(jid)
    parts = producer._parts_dir(job)
    work = studio._work(jid)
    prog = producer._progress(jid)
    imgs = prod.get("images") or {}
    notes, files = [], {}
    missing = [i + 1 for i in range(len(p["panels"])) if not imgs.get(str(i))]
    if len(missing) == len(p["panels"]):
        raise RuntimeError("none of the panel pictures could be drawn; nothing was assembled. Run it again")
    if missing:
        notes.append(f"panel(s) {', '.join(map(str, missing))}: the picture failed twice, so the panel is blank")
    local = {}
    for i in range(len(p["panels"])):                      # the page loads pictures from its own folder
        if imgs.get(str(i)):
            dst = work / f"panel{i:02d}{Path(imgs[str(i)]).suffix}"
            shutil.copyfile(imgs[str(i)], dst)
            local[i] = dst.name
    renderer = studio.Renderer()
    main = None
    try:
        dest = S._dest(job["library"], "image")
        base = f"{job['name']}_{jid[:8]}"
        if p["page"]:
            prog("lettering the page")
            w, h = COMIC_PAGE[p["layout_size"]]
            spec = {"template": "comic", "w": w, "h": h, "cells": p["cells"], "title": p.get("title"),
                    "title_y": p.get("title_y"), "title_h": p.get("title_h"), "accent": p.get("accent") or "#e8402a",
                    "panels": [_panel_spec(p, i, local.get(i)) for i in range(len(p["panels"]))]}
            png = dest / f"{base}.png"
            renderer.still(spec, work, png)
            notes += [n for n in getattr(renderer, "last_notes", []) if n not in notes]
            files["png"] = S._url(png)
            jpg = png.with_suffix(".jpg")
            if S._ffmpeg("-y", "-loglevel", "error", "-i", str(png), "-q:v", "2", str(jpg)).returncode == 0:
                files["jpg"] = S._url(jpg)
            main = png
        if p["motion"]:
            lines = comic_lines(p)
            speech = prod.get("speech") if p.get("voices", True) else None
            plan = motion_timing(p, lines, speech)
            size = MOTION_SIZE[p["motion_size"]]
            fw, fh = studio.SIZES[size]
            fps = 30
            clips, starts, t = [], [], 0.0
            xf = 0.35
            for i, pl in enumerate(plan):
                if studio._cancelled(jid):
                    raise S.JobCancelled()
                last = i == len(plan) - 1
                length = pl["length"] + (0 if last else xf)
                prog(f"motion comic: panel {i + 1} of {len(plan)}")
                spec = {"template": "comic", "w": fw, "h": fh, "single": True, "zoom": True, "duration": round(length, 3),
                        "accent": p.get("accent") or "#e8402a", "page": "#111",
                        "panels": [_panel_spec(p, i, local.get(i), pl)]}
                out = work / f"m{i:02d}.mp4"
                renderer.animation(spec, work, out, fps, progress=lambda m, i=i: prog(f"motion comic: panel {i + 1}, {m}"))
                clips.append({"src": str(out), "kind": "video", "duration": round(length, 3), "fit": "cover", "volume": 0.0,
                              "transition": "cut" if i == 0 else p.get("transition") or "slideleft", "transition_seconds": xf})
                starts.append(t)
                t += pl["length"]
            total = t
            audio = []
            voice_items = [(speech[li]["path"], starts[i] + vt) for i, pl in enumerate(plan) for li, vt in pl["voice"]]
            if voice_items:
                track = place_audio(voice_items, total, work / "voices.flac")
                audio.append({"src": str(track), "role": "voice", "start": 0, "volume": 1.0})
            for i, pl in enumerate(plan):
                fx = (prod.get("sfx") or {}).get(str(i))
                if fx:
                    audio.append({"src": fx, "role": "sfx", "start": round(starts[i] + pl["sfx_t"], 3),
                                  "volume": float(p.get("sfx_volume", 0.8))})
            music = (p.get("inputs") or {}).get("music") or prod.get("music")
            if music:
                audio.append({"src": music, "role": "music", "start": 0, "volume": float(p.get("music_volume", 0.2)),
                              "loop": True, "duck": True, "fade_in": 1.0, "fade_out": 2.0})
            tl = {"size": size, "fps": fps, "clips": clips, "overlays": [], "texts": [], "audio": audio,
                  "keep_clip_audio": True, "loudness": "youtube"}
            mp4 = S._dest(job["library"], "video") / f"{base}_motion.mp4"
            studio.render_timeline(tl, mp4, work, lambda m: prog(f"motion comic: {m}"), lambda: studio._cancelled(jid))
            files["mp4"] = S._url(mp4)
            main = main or mp4
            notes.append(f"motion comic: {len(plan)} panels, {total:.1f} s, {len(voice_items)} voiced line(s)")
        notes.insert(0, f"{len(p['panels'])} panel(s); panel pictures kept in the _parts folder")
        studio._done(jid, job, files, main, notes=notes)
    finally:
        renderer.close()
        shutil.rmtree(work, ignore_errors=True)


def place_audio(items: list[tuple[str, float]], total: float, out: Path) -> Path:
    ins, chains, labels = [], [], []
    for k, (path, start) in enumerate(items):
        ins += ["-i", path]
        chains.append(f"[{k}:a]aresample=48000,aformat=channel_layouts=mono,adelay={int(start * 1000)}:all=1[a{k}]")
        labels.append(f"[a{k}]")
    mix = "".join(labels) + (f"amix=inputs={len(labels)}:normalize=0:duration=longest," if len(labels) > 1 else "anull,")
    fc = ";".join(chains) + ";" + mix + f"apad,atrim=0:{total:.3f},aformat=sample_fmts=s16:channel_layouts=mono[out]"
    S._ffmpeg_ok(*ins, "-filter_complex", fc, "-map", "[out]", "-ar", "48000", "-c:a", "flac", str(out), what="voice track")
    return out


# ================================================================== tool definitions
PARODY_VIDEO_DOC = """Parody music video in one call: sings the new lyrics in a voice (generate_parody_song), makes a
lip-synced music video of singer_image on it (create_music_video), burns in karaoke lyric captions (add_captions).
Each step is also its own job (redo one alone). Personal library; needs an analyze_song job.
analysis, voice, lyrics, control, tune, pitch_shift, vocal_volume_db, word_check, section_start_seconds /
  section_end_seconds (a ~30 s test): as in generate_parody_song.
shots or concept: as in create_music_video (shot times from the start of the rendered song); neither = performance
  plus b-roll from the lyrics. style, resolution (720p_vertical for Shorts/Reels; 480p is faster).
captions: karaoke (default) | pop | clean | boxed | none. caption_position.
Voices and faces only of people who agreed."""

CONVERT_DOC = """Speech-to-speech voice conversion: say a line yourself (any mic recording, uploaded), get it back in a
registered voice with your exact timing, pauses and delivery. Good for comedy timing that text-to-speech can't hit.
audio: the recording (speech, little background noise; up to 10 minutes, long clips are cut at pauses).
voice: a registered voice name or a clip of the target voice (5-30 s, one person). Only voices of people who agreed.
library: game or personal (Chatterbox VC is MIT licensed). Result: FLAC + MP3 + OGG, same length as the recording.
Singing: use generate_parody_song mode "cover" instead. Needs the ComfyUI_Fill-ChatterBox node pack in ComfyUI."""

COMIC_DOC = """Comic page and/or voiced motion comic: AI-drawn panels with real lettering (speech, thought, shout,
whisper bubbles, captions, sound-effect words). The motion version voices each bubble in its character's voice and
pops it in as it is spoken, with sound effects.
panels (1-8): {"scene": what it shows (no text), "bubbles": [{"who", "text", "kind": speech|thought|shout|whisper,
  "at": left|center|right}] or ["Fox: line"], "caption", "sfx": drawn word, "sound": generated sound (motion),
  "characters", "duration"}. At most 6 bubbles per panel; if the user gave more lines, put them in another panel and
  say which lines moved.
characters: saved character names, {"Fox": "description"} or {"Fox": {"image": ref (keeps them the same in
  every panel), "description", "voice", "voice_description"}}; a list of {"name", "description", ...} works too.
  narrator_voice / narrator_description: for captions.
style (drawing style), output: page | motion | both, page_size: square | portrait | landscape | vertical, rows
  (e.g. [1, 2]), motion_size: vertical | landscape | square, voices, narrate_captions, music, transition, title,
  accent. Original characters, or people who agreed to appear."""


def _cast_entry(name, voice, desc, engine, library) -> dict:
    return producer._voice_params(voice, desc or (None if voice else f"a distinct, expressive voice for a comic character called {name}"),
                                  None, engine, library)


def register(server) -> None:
    global S
    S = server
    S.LOCAL_RUNNERS.update({"parody_video": run_parody_video, "vc": run_convert_voice, "comic": run_comic})
    S.MODEL_LICENSES.update({"Chatterbox VC (voice conversion)": "MIT (Resemble AI), via ComfyUI_Fill-ChatterBox (MIT)"})

    @S.mcp.tool(description=PARODY_VIDEO_DOC)
    def create_parody_music_video(
        analysis: str,
        voice: str,
        singer_image: str,
        lyrics: Optional[str] = None,
        shots: Optional[list[dict]] = None,
        concept: Optional[str] = None,
        style: Optional[str] = None,
        resolution: Literal["720p", "720p_vertical", "square", "480p", "480p_vertical"] = "720p",
        section_start_seconds: Optional[float] = None,
        section_end_seconds: Optional[float] = None,
        control: Literal["score", "smooth", "melody"] = "score",
        tune: float = 0.0,
        pitch_shift: Optional[int] = None,
        vocal_volume_db: float = 0.0,
        word_check: bool = True,
        captions: Literal["karaoke", "pop", "clean", "boxed", "none"] = "karaoke",
        caption_position: Literal["auto", "bottom", "middle", "top"] = "auto",
        seed: Optional[int] = None,
        name: Optional[str] = None,
    ) -> str:
        seed = S._seed(seed)
        nm = S.slug(name or "parody video", "parody_video")
        try:
            song = S.capture_job("generate_parody_song", analysis=analysis, voice=voice, lyrics=lyrics, mode="parody",
                                 section_start_seconds=section_start_seconds, section_end_seconds=section_end_seconds,
                                 pitch_shift=pitch_shift, vocal_volume_db=vocal_volume_db, control=control, tune=tune,
                                 word_check=word_check, seed=seed, name=nm)
        except ValueError as e:
            # generate_parody_song's advice names its own mode setting, which this tool doesn't have
            if 'mode "cover"' not in str(e):
                raise
            raise ValueError("create_parody_music_video sings NEW words, so it needs lyrics: one line per sung line "
                             "in order, or numbered '12: new words' lines (read the numbered lines with media_check_job "
                             "on the analysis). To re-sing the ORIGINAL words in the new voice, call generate_parody_song "
                             "with mode=\"cover\", then create_music_video with that job as the song. Nothing was queued.") from None
        S._media(singer_image, "image", "singer_image")     # checked now, used when the song is done
        an = S._get(song["params"]["analysis"]) or {}
        full = float((an.get("analysis") or {}).get("duration") or 0) or \
            float(S._probe((an.get("params") or {}).get("inputs", {}).get("song") or "").get("duration") or 0)
        rng = song["params"].get("range")
        est = (min(full, rng[1] + 0.5) - max(0.0, rng[0] - 0.5)) if rng else full
        if shots:
            S._check_shots(shots, est + 1.5)
        elif not concept:
            words = re.sub(r"^\s*\d+\s*:\s*", "", lyrics or "", flags=re.M)
            words = re.sub(r"[^\w\s',-]", " ", words).lower()     # no quotes or shouting: Klein would letter them
            concept = ("Funny parody music video: the singer performs the song to camera; b-roll scenes act out what "
                       "the song is about (" + " ".join(words.split())[:300] + ")")
        video = {"singer_image": singer_image, "shots": shots, "concept": concept, "style": style,
                 "resolution": resolution, "library": "personal", "seed": seed, "name": nm}
        params = {"parody": song, "video": video, "captions": captions, "caption_position": caption_position,
                  "seed": seed}
        return S.submit(tool="create_parody_music_video", workflow="parody_video", kind="video", library="personal",
                        name=nm, params=params, model_label="SoulX-Singer + FLUX 3 Klein + LTX-2.3 + studio",
                        eta="the song (minutes) plus the music video (about 1 minute per 2-3 s at 720p)")

    @S.mcp.tool(description=CONVERT_DOC)
    def convert_voice(
        audio: str,
        voice: str,
        library: str,
        seed: Optional[int] = None,
        name: Optional[str] = None,
    ) -> str:
        library = S._check_library(library)
        if vc_available() is False:
            raise ValueError(vc_missing_text())
        src = S._media(audio, "audio", "audio")
        dur = float(S._probe(src).get("duration") or 0)
        if not 0.5 <= dur <= 600:
            raise ValueError(f"audio must be 0.5 s to 10 minutes long (got {dur:.1f} s)")
        v = S._resolve_voice(voice.strip(), library, "voxcpm", None, "voice")
        params = {"inputs": {"audio": src, "voice": v["path"]}, "voice": voice.strip(), "seed": S._seed(seed),
                  "seconds": round(dur, 2)}
        return S.submit(tool="convert_voice", workflow="vc", kind="speech", library=library,
                        name=S.slug(name or f"{voice} converted", "converted"), params=params,
                        model_label="Chatterbox VC", eta=f"about {max(20, int(dur * 1.5) + 15)} seconds")

    @S.mcp.tool(description=COMIC_DOC)
    def create_comic(
        panels: list[dict],
        library: str,
        characters: Optional[dict | list] = None,
        style: Optional[str] = None,
        output: Literal["page", "motion", "both"] = "page",
        page_size: Literal["square", "portrait", "landscape", "vertical"] = "square",
        rows: Optional[list[int]] = None,
        title: Optional[str] = None,
        motion_size: Literal["landscape", "vertical", "square"] = "vertical",
        voices: bool = True,
        narrate_captions: bool = True,
        narrator_voice: Optional[str] = None,
        narrator_description: Optional[str] = None,
        engine: Literal["voxcpm", "breeze"] = "voxcpm",
        music: str = "none",
        transition: Literal["slideleft", "slideright", "fade", "cut", "wipeleft", "circleopen"] = "slideleft",
        accent: str = "#e8402a",
        seed: Optional[int] = None,
        name: Optional[str] = None,
    ) -> str:
        library = S._check_library(library)
        if not 1 <= len(panels or []) <= 8:
            raise ValueError("panels must hold 1 to 8 panels")
        import story
        chars = {k: {"description": v["description"], **({"image": v["image"]} if v.get("image") else {}),
                     "voice_ref": v.get("voice_ref"), "voice_description": v.get("voice_description")}
                 for k, v in story.resolve_characters(characters, library).items()}
        clean = []
        for i, pn in enumerate(panels):
            if isinstance(pn, str):
                pn = {"scene": pn}
            if not isinstance(pn, dict) or not str(pn.get("scene") or "").strip():
                raise ValueError(f"panels[{i}] needs a scene (what the panel shows)")
            item = {"scene": S._check_text(f"panels[{i}].scene", pn["scene"], 800)}
            for k, lim in (("caption", 200), ("sfx", 24), ("sound", 300)):
                if pn.get(k):
                    item[k] = S._check_text(f"panels[{i}].{k}", pn[k], lim)
            if pn.get("sfx_at"):
                item["sfx_at"] = str(pn["sfx_at"])[:20]
            for k in ("duration", "sound_seconds", "sfx_time"):
                if pn.get(k) is not None:
                    item[k] = float(S._check_range(f"panels[{i}].{k}", pn[k], 0, 60))
            if isinstance(pn.get("characters"), list):
                item["characters"] = [str(x).strip() for x in pn["characters"]][:6]
            bl = pn.get("bubbles") or pn.get("dialogue") or pn.get("lines") or []   # models often say "dialogue"
            if isinstance(bl, (str, dict)):
                bl = [bl]
            if len(bl) > 6:
                raise ValueError(f"panels[{i}]: at most 6 bubbles per panel (got {len(bl)}). Split the talk over more "
                                 "panels, and tell the user which lines moved to which panel.")
            bubbles = []
            for k, b in enumerate(bl):
                if isinstance(b, str):
                    m = re.match(r"^\s*([^:]{1,40}):\s*(.+)$", b)
                    b = {"who": m.group(1).strip(), "text": m.group(2)} if m else {"text": b}
                if not isinstance(b, dict):
                    b = {"text": str(b)}
                text = S._check_text(f"panels[{i}].bubbles[{k}].text", b.get("text") or b.get("line") or "", 220)
                kind = str(b.get("kind") or "speech").lower()
                if kind not in ("speech", "thought", "shout", "whisper"):
                    kind = "speech"
                bb = {"text": text, "kind": kind, "who": str(b.get("who") or b.get("speaker") or b.get("character") or "").strip()[:40] or None}
                at = str(b.get("at") or "").lower()
                if at in ("left", "center", "right"):
                    bb["at"] = at
                for key in ("x", "y"):
                    if b.get(key) is not None:
                        bb[key] = float(S._check_range(f"panels[{i}].bubbles[{k}].{key}", b[key], 0, 1))
                if b.get("delivery"):
                    bb["delivery"] = S._check_text("delivery", b["delivery"], 120)
                bubbles.append(bb)
            item["bubbles"] = bubbles
            clean.append(item)
        page = output in ("page", "both")
        motion = output in ("motion", "both")
        params = {"panels": clean, "characters": {k: {kk: vv for kk, vv in v.items() if kk in ("description", "image")}
                                                   for k, v in chars.items()},
                  "style": S._check_text("style", style or "", 300, required=False)
                  or "bold comic book ink lines, flat bright colours, halftone shading",
                  "page": page, "motion": motion, "layout_size": page_size, "motion_size": motion_size,
                  "voices": bool(voices), "narrate_captions": bool(narrate_captions), "engine": engine,
                  "transition": transition, "accent": studio._hex(accent, "#e8402a"), "seed": S._seed(seed)}
        if title:
            params["title"] = S._check_text("title", title, 80)
        pw, ph = COMIC_PAGE[page_size]
        if rows:
            if sum(int(r) for r in rows) != len(clean) or any(int(r) < 1 or int(r) > 4 for r in rows):
                raise ValueError("rows must add up to the number of panels, with 1-4 panels per row")
            rows = [int(r) for r in rows]
        cells, ty, th = comic_cells(len(clean), pw, ph, bool(title), rows)
        params.update(cells=cells, title_y=ty, title_h=th)
        if motion:
            fw, fh = studio.SIZES[MOTION_SIZE[motion_size]]
            params["aspects"] = [nearest_aspect(fw / fh)] * len(clean)
        else:
            params["aspects"] = [nearest_aspect(c["w"] * pw / (c["h"] * ph)) for c in cells]
        if motion and voices:
            S._check_engine(engine, library)
            cast = {}
            speakers = {b["who"] or "__narrator" for pn in clean for b in pn["bubbles"]}
            if narrate_captions and any(pn.get("caption") for pn in clean):
                speakers.add("__narrator")
            for who in sorted(speakers):
                if who == "__narrator":
                    cast[who] = producer._voice_params(narrator_voice, narrator_description, None, engine, library)
                else:
                    c = chars.get(who) or {}
                    cast[who] = _cast_entry(who, c.get("voice_ref"), c.get("voice_description"), engine, library)
            params["cast"] = cast
        producer._music_param(music, params)
        gpu = "FLUX 3 Klein" + (" + VoxCPM2" if motion and voices else "") + (" + Stable Audio" if motion else "")
        return S.submit(tool="create_comic", workflow="comic", kind="image" if not motion else "video", library=library,
                        name=S.slug(name or title or clean[0]["scene"][:40], "comic"), params=params,
                        model_label=gpu + " + studio",
                        eta="about 1 minute per panel" + (" plus voices and a few minutes of motion rendering" if motion else ""))
