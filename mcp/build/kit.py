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
import time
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
        vocal = song["files"].get("vocal_only_flac")
        if vocal and _path_of(vocal):
            # 5.51: the parody's own new vocal drives the lip-sync. Splitting the finished mix again found no voice
            # in the sweep (Mel-Band RoFormer gave -93 dB), so every shot was driven by silence
            v["vocals"] = f"{prod['song_job']}#vocal_only_flac"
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
    # 5.51: the song's and the video step's own findings (an unreliable analysis, shots fitted to the singing, the
    # lip check) belong on the result too
    for n_ in (song.get("notes") or []):
        if n_.startswith(("the analysis heard only", "the voice clip is speech")):
            notes.append(n_)
    for n_ in (video.get("notes") or []):
        if n_.startswith(("shots follow the singing", "lip check", "performance shot(s) fall")) or "listens there" in n_:
            notes.append(n_)
    warn = song.get("warning") or video.get("warning")
    if warn and not job.get("warning"):
        S._update(jid, warning=warn)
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


# The lettering is added afterwards, so the art must hold no writing at all. The words "comic panel" and "speech
# bubbles" in a picture prompt make the model draw its own bubbles and captions (round-4 chat test), so they are never
# used; the prompt describes a wordless picture, and the prompt enhancer is off for panels (it added dialogue).
PANEL_NO_TEXT = (" The picture is wordless: no lettering, no writing, no speech bubbles or word balloons (not even empty ones), no caption panels. Any papers, "
                 "letters, envelopes, parcels, books, signs, labels, cards and screens are blank and unmarked (cards "
                 "show only simple symbols). Leave the upper part of the picture as calm open background (sky, wall "
                 "or shadow).")
PANEL_NO_TEXT_STRONG = (" Strictly wordless art: absolutely no text, letters, numbers, scribbles that look like writing, "
                        "speech bubbles or word balloons (not even empty ones), caption panels or labels anywhere. Every sign, letter, envelope, parcel and "
                        "paper is completely blank. Plain open background in the upper third.")


def speaking_order(panel: dict, names: list[str]) -> list[str]:
    """The cast in the order the picture prompt places them (left to right): the first speaker on the left, the second
    on the right, anyone else between, so that the bubbles' default sides (first left, second right) match where
    the prompt asks for the speakers even when the picture can't be checked (round 7: the badger's line pointed at
    the hedgehog because the cast was listed the other way round)."""
    spk = []
    for b in panel.get("bubbles") or []:
        if b.get("who") in names and b["who"] not in spk:
            spk.append(b["who"])
    rest = [n for n in names if n not in spk]
    if len(spk) < 2:
        return spk + rest
    return [spk[0]] + spk[2:] + rest + [spk[1]]


SPOTS = {1: ["in the centre"], 2: ["on the left", "on the right"], 3: ["on the left", "in the middle", "on the right"],
         4: ["at the far left", "left of centre", "right of centre", "at the far right"]}


def cast_clause(names: list[str], chars: dict, actions: Optional[dict] = None) -> str:
    """The cast in a form the picture model keeps: a count, one place each, and each look in its own clause (round 6:
    "appears exactly once" still gave two hedgehogs, and a bat's wings ended up on a fox). A character with a big
    action gets that action instead of a place (round 18: "the Bat in the middle" plus "the bat dives" drew a sitting
    bat in the middle and a diving one)."""
    if not names:
        return ""
    actions = actions or {}
    spots = SPOTS.get(len(names)) or []
    parts = []
    for k, n in enumerate(names):
        d = (chars.get(n) or {}).get("description") or ""
        spot = f" {spots[k]}" if k < len(spots) else ""
        act = actions.get(n) or None
        # in the air: the action is its place; on the ground: its place and the action, tied together
        where = (f" ({act}, only there)" if act and act.split()[0] in _AERIAL
                 else f"{spot}, {act} there and nowhere else" if act else spot)
        parts.append(f"{n}" + (f" ({d})" if d else "") + where)
    count = {1: "one character", 2: "two characters", 3: "three characters", 4: "four characters"}.get(
        len(names), f"{len(names)} characters")
    return (f"Exactly {count}, one of each and never twice: " + "; ".join(parts) + ". Each keeps only its own look "
            "(no features swapped between them). No other characters apart from any the scene itself names. ")


_LETTERING_WORDS = re.compile(r"(?i)\b(?:speech|thought)?\s*(?:bubbles?|balloons?)\b|\bletter(?:ed|ing)\b|\bcaptions?\b|"
                             r"\btypograph\w*|\bfonts?\b|\bonomatopoei\w*|\bsound effects?\b|\bsfx\b|\btext\b|"
                             r"\bwords?\b|\bdialogue\b")


def art_style(style: str) -> tuple:
    """The style without the parts about lettering ("clearly lettered speech bubbles"), which the page adds itself:
    in the picture prompt they make the picture model draw balloons (round 18: two empty balloons in
    f02da5dd360f panel 3, whose style ended "clearly lettered speech bubbles"). -> (style, [the parts left out])."""
    parts = [x.strip() for x in re.split(r"[,;]", style or "")]
    keep = [x for x in parts if x and not _LETTERING_WORDS.search(x)]
    gone = [x for x in parts if x and _LETTERING_WORDS.search(x)]
    return ", ".join(keep), gone


# a character's big action in a scene: drawn once doing it and once in its usual pose (round 18: a diving bat and a
# sitting bat on 5 of 8 panels, a lunging fox and a lying fox, a flying owl and a sitting owl)
_ACTIONS = {"dive": "diving", "dive-bomb": "dive-bombing", "swoop": "swooping", "fly": "flying", "flies": "flying",
            "flew": "flying", "loop": "looping", "glide": "gliding", "soar": "soaring", "flutter": "fluttering",
            "flap": "flapping", "hang": "hanging", "hung": "hanging", "lunge": "lunging", "leap": "leaping",
            "jump": "jumping", "pounce": "pouncing", "tumble": "tumbling", "fall": "falling", "fell": "falling",
            "run": "running", "ran": "running", "chase": "chasing", "race": "racing", "dash": "dashing",
            "spring": "springing", "sprang": "springing", "climb": "climbing", "swing": "swinging",
            "snatch": "snatching", "grab": "grabbing", "flee": "fleeing", "fled": "fleeing", "charge": "charging",
            "crash": "crashing", "spin": "spinning", "roll": "rolling", "skid": "skidding", "slide": "sliding",
            "walk away": "walking away", "walks away": "walking away", "walk": "walking", "trot": "trotting", "flare": "flaring its wings",
            "perch": "perched", "perched": "perched", "sit": "sitting", "sat": "sitting", "stand": "standing",
            "stood": "standing", "lie": "lying", "lay": "lying", "crouch": "crouching"}
_BIG = {"diving", "dive-bombing", "swooping", "flying", "looping", "gliding", "soaring", "fluttering", "flapping",
        "hanging", "lunging", "leaping", "jumping", "pouncing", "tumbling", "falling", "running", "chasing", "racing",
        "dashing", "springing", "climbing", "swinging", "snatching", "grabbing", "fleeing", "charging", "crashing",
        "spinning", "rolling", "skidding", "sliding", "walking away", "running off", "flaring its wings"}


_AERIAL = {"diving", "dive-bombing", "swooping", "flying", "looping", "gliding", "soaring", "fluttering", "flapping",
           "hanging", "falling"}


def _gerund(word: str) -> Optional[str]:
    w = word.lower()
    if w in _ACTIONS:
        return _ACTIONS[w]
    for stem in (w[:-1] if w.endswith("s") else None,
                 w[:-2] if w.endswith(("shes", "ches", "sses", "xes", "zes")) else None,
                 w[:-3] if w.endswith("ing") else None, (w[:-3] + "e") if w.endswith("ing") else None,
                 w[:-4] if w.endswith("ing") and len(w) > 5 and w[-4] == w[-5] else None,
                 w[:-2] if w.endswith("ed") else None, w[:-1] if w.endswith("ed") else None,
                 w[:-3] if w.endswith("ies") else None):
        if stem and stem in _ACTIONS:
            return _ACTIONS[stem]
    if w.endswith("ies") and (w[:-3] + "y") in _ACTIONS:
        return _ACTIONS[w[:-3] + "y"]
    return None


def scene_actions(scene: str, names: list[str], chars: dict) -> dict:
    """{name: what it does} for cast members the scene gives a big action (diving, flying, lunging, hanging): the verb
    in the same clause, a few words after the character's name ("the bat dive-bombs", "the owl glides low over them",
    "the bat hangs upside down"). Only big actions count; a plain pose (sits, stands) doesn't."""
    out = {}
    clauses = re.split(r"[.;!?]|,\s*(?:and|while|as|then)\b|\band\s+(?=the\s)", scene or "")
    for n in names:
        al = sorted(_aliases(n, (chars.get(n) or {}).get("description", "")), key=len, reverse=True)
        if not al:
            continue
        rx = re.compile(rf"(?i)\b(?:{'|'.join(re.escape(a) for a in al)})(?:'s|s)?\b((?:\s+[\w-]+){{1,6}})")
        for cl in clauses:
            m = rx.search(cl)
            if not m:
                continue
            words = re.findall(r"[\w-]+", m.group(1))
            for k, w in enumerate(words):
                if w.lower() in ("away",) or w.lower() in ("and",):
                    continue
                g = _gerund(w)
                if g == "walking" or (w.lower() in ("walks", "walk", "walking") and k + 1 < len(words)
                                      and words[k + 1].lower() == "away"):
                    g = "walking away"
                if g in _BIG:
                    extra = ""
                    rest = [x.lower() for x in words[k + 1:k + 3]]
                    if rest[:2] == ["upside", "down"]:
                        extra = " upside down"
                    out.setdefault(n, g + extra)
                    break
                if g:                                      # its verb is a plain pose: not a big action
                    break
            if n in out:
                break
        if n in out:
            continue
        # a verb with no subject of its own later in the sentence: "The fox looks at the camera, blinks once, and
        # walks away" (round 18 shot 7: the second fox came with "walks away")
        others = [re.escape(a) for m in names if m != n for a in _aliases(m, (chars.get(m) or {}).get("description", ""))]
        for sent in re.split(r"[.;!?]", scene or ""):
            m = rx.search(sent)
            if not m:
                continue
            tail = sent[m.start():]
            if others:
                cut = re.search(rf"(?i)\b(?:{'|'.join(others)})\b", tail)
                tail = tail[:cut.start()] if cut else tail
            for v in re.finditer(r"(?i)(?:,\s*(?:and\s+)?|\band\s+)(?:then\s+)?([a-z-]+)(\s+(?:away|off))?\b", tail):
                g = _gerund(v.group(1))
                if g in ("walking", "running") and v.group(2):
                    g = "walking away" if g == "walking" else "running off"
                if g in _BIG or g == "running off":
                    out[n] = g
                    break
            if n in out:
                break
    return out


def action_clause(actions: dict) -> str:
    """'The Bat appears only once, diving: no other bat anywhere in the picture, not sitting, standing or watching.'
    An action of None gives the count alone."""
    return "".join((f"The {n} appears only once, {a}: " if a else f"The {n} appears only once: ")
                   + f"no other {n.lower()} anywhere in the picture, not sitting, standing, perched or watching "
                   "somewhere else. " for n, a in actions.items())


PROP_HINTS = ((r"\bcards?\b", "The cards are playing cards with suit symbols (hearts, spades), not envelopes or "
                                "letters."),)


PROMPT_MAX = 1800            # the picture prompt's length limit (_draw_panel cuts there)


def _short_desc(d: str, words: int = 6) -> str:
    head = re.split(r",|;|\bwith\b|\bwearing\b|\bwho\b", d or "")[0].split()
    return " ".join(head[:words])


def action_clause_short(actions: dict) -> str:
    """The count and the actions in one sentence, for a long prompt."""
    if not actions:
        return ""
    each = ", ".join(f"one {n}" + (f" ({a})" if a else "") for n, a in actions.items())
    kinds = " or ".join(n.lower() for n in actions)
    return f"Only {each}: no second {kinds} anywhere, sitting, standing, perched or watching. "


def panel_prompt(panel: dict, chars: dict, names: list[str], style: str, with_refs: list[str],
                 strong: bool = False, recount: Optional[dict] = None, no_others: bool = False) -> str:
    """The picture prompt. Kept under PROMPT_MAX by shortening the least needed parts first, so the count and the
    no-text wording at its end are never cut off (round 18: every prompt ran 1900-2600 characters, and the cut at 1800
    took "no word balloons" and the no-text line off all of them; two empty balloons were drawn)."""
    ref_txt = ""
    if with_refs:
        ref_txt = ("Keep each character exactly as in the reference pictures (" +
                   ", ".join(f"picture {k + 1} is {n}" for k, n in enumerate(with_refs)) + "). ")
    acts = scene_actions(panel.get("scene") or "", names, chars)
    if panel.get("keyframe"):
        # a film shot's first frame shows its first moment; the action comes in the clip (round 18 shot 7: "opens
        # the tin ... and walks away" drew the fox twice, holding the tin and walking off)
        acts = {n: None for n in acts}
        if len(names) <= 1:
            acts = {n: None for n in names}
    scene = (panel.get("scene") or "").strip().rstrip(".")
    key = ("This is the opening frame of a film shot: show only the first moment of the action, each character "
           "once; what happens next comes later in the clip. " if panel.get("keyframe") else "")
    rec = ("" if not recount else
           "Draw " + " and ".join(f"the {n}" for n in recount) + " only once each: no second, smaller or "
           "background copy, none in a fire, a reflection, a picture or a crowd, and no look-alike animals. ")
    oth = "" if not no_others else "Nobody else is in the picture: no other person, animal or figure anywhere. "
    hints = "".join(h + " " for rx, h in PROP_HINTS if re.search(rx, scene, re.I) and "card" not in " ".join(names).lower())
    comp = ("Clear, readable composition with expressive faces. The scene fills the whole picture edge to edge "
            "(full bleed): no border, no frame, no margin, no blank paper around it.")
    tail = (PANEL_NO_TEXT_STRONG if strong else PANEL_NO_TEXT) + NO_TEXT
    cchars = chars
    act_txt = action_clause(acts)

    def build():
        return (f"{ref_txt}A single illustration in this style: {style}. {scene}. " + key
                + cast_clause(names, cchars, acts) + act_txt + rec + oth + hints + comp + tail)
    out = build()
    # shorten, least needed first: the composition line, the action wording, the looks of characters with a
    # reference picture (the picture carries the look), the prop hints, the style, the looks of the rest, the scene
    steps = [
        lambda: ("comp", "Full bleed: no border or frame."),
        lambda: ("act_txt", action_clause_short(acts)),
        lambda: ("cchars", {n: dict(c, description=_short_desc(c.get("description") or "")) if n in with_refs else c
                            for n, c in cchars.items()}),
        lambda: ("hints", ""),
        lambda: ("style", style[:140].rsplit(",", 1)[0] if len(style) > 140 else style),
        lambda: ("cchars", {n: dict(c, description=_short_desc(c.get("description") or "", 4)) for n, c in cchars.items()}),
    ]
    for st in steps:
        if len(out) <= PROMPT_MAX:
            break
        k, v = st()
        if k == "comp":
            comp = v
        elif k == "act_txt":
            act_txt = v
        elif k == "cchars":
            cchars = v
        elif k == "hints":
            hints = v
        elif k == "style":
            style = v
        out = build()
    if len(out) > PROMPT_MAX:                      # the scene, cut at a sentence (or a word) to fit
        room = len(scene) - (len(out) - PROMPT_MAX) - 4
        cut = scene[:max(80, room)]
        scene = (cut.rsplit(". ", 1)[0] if ". " in cut[40:] else cut.rsplit(" ", 1)[0]).rstrip(".,;")
        out = build()
    return out


def ocr_multi(path: str) -> list[dict]:
    """OCR lines at more than one scale: as drawn, at half size (big letters, which the detector misses at full size),
    and with local contrast raised (pale or chalky letters on a dark, textured board; round 7 missed "BE" on a sign).
    The extra passes only add lines they read with good confidence that the first pass didn't find."""
    import tempfile
    import numpy as np
    from PIL import Image
    lines = list(studio.ocr_lines(path))
    try:
        import cv2
    except ImportError:
        return lines
    src = cv2.imread(path)
    if src is None:
        return lines
    H, W = src.shape[:2]
    lab = cv2.cvtColor(src, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    boosted = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def half(img):
        # the detector scales a small picture back up, so the half-size copy goes on a full-size grey canvas
        sm = cv2.resize(img, (max(32, W // 2), max(32, H // 2)), interpolation=cv2.INTER_AREA)
        canvas = np.full_like(img, 128)
        canvas[:sm.shape[0], :sm.shape[1]] = sm
        return canvas
    variants = [(half(src), 2.0), (boosted, 1.0), (half(boosted), 2.0)]

    def nlet(ln):
        return len(re.sub(r"[^A-Za-z0-9]", "", str(ln.get("text") or "")))

    def overlaps(a, b):
        ix = max(0, min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"]))
        iy = max(0, min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"]))
        return ix * iy > 0.3 * min(a["w"] * a["h"], b["w"] * b["h"])
    with tempfile.TemporaryDirectory() as td:
        for k, (img, f) in enumerate(variants):
            tp = str(Path(td) / f"v{k}.png")
            cv2.imwrite(tp, img)
            for ln in studio.ocr_lines(tp):
                if ln.get("score", 0) < 0.75:
                    continue
                ln = dict(ln, x=ln["x"] * f, y=ln["y"] * f, w=ln["w"] * f, h=ln["h"] * f)
                if ln["x"] >= W or ln["y"] >= H:
                    continue
                same = [o for o in lines if overlaps(ln, o)]
                if not same:
                    lines.append(ln)
                elif all(ln["score"] > o.get("score", 0) + 0.1 or (ln["score"] >= 0.85 and nlet(ln) > nlet(o))
                         for o in same):                                    # a clearer or fuller reading of it
                    allb = same + [ln]
                    x0, y0 = min(o["x"] for o in allb), min(o["y"] for o in allb)
                    x1, y1 = max(o["x"] + o["w"] for o in allb), max(o["y"] + o["h"] for o in allb)
                    lines = [o for o in lines if o not in same] + [dict(ln, x=x0, y=y0, w=x1 - x0, h=y1 - y0)]
    return lines


def panel_check(path: str) -> dict:
    """What the picture model drew that the lettering would collide with:
    words: text OCR reads with some confidence (the same engine as check_text; a card symbol or a texture read as one
           letter doesn't count);
    boxes: the areas to paint over: each word's box, grown, plus the pale balloon or sign it sits on;
    balloons: drawn balloons found by shape (a flat white rounded region with a dark outline), with or without words.
    """
    out = {"words": [], "boxes": [], "balloons": 0, "mask": None}
    try:
        lines = ocr_multi(path)
    except Exception as exc:  # noqa: BLE001
        S.log.warning("panel text check skipped: %s", exc)
        return out
    try:
        import numpy as np
        from PIL import Image
        from scipy import ndimage
        im = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
        H, W = im.shape[:2]
        L = im.mean(2)
        sat = (im.max(2) - im.min(2)) / np.maximum(im.max(2), 1)
        pale = (L > 205) & (sat < 0.2)
        lab, n = ndimage.label(pale)
        sizes = ndimage.sum(np.ones_like(L), lab, range(1, n + 1)) if n else []
        mask = np.zeros((H, W), bool)
        for ln in lines:
            t = str(ln.get("text") or "").strip()
            letters = len(re.sub(r"[^A-Za-z0-9]", "", t))
            if ln.get("score", 0) < 0.5 or letters < 2:
                continue
            # a word: three letters or more, or two big clear ones (sign lettering, like "BE" on a board)
            if (ln.get("score", 0) >= 0.7 and letters >= 3) or \
                    (ln.get("score", 0) >= 0.85 and letters >= 2 and ln["h"] >= 0.05 * H):
                out["words"].append(t)
            x0, y0, w, h = ln["x"], ln["y"], ln["w"], ln["h"]
            g = 0.5 * h
            box = (max(0, int(x0 - g)), max(0, int(y0 - g)), min(W, int(x0 + w + g)), min(H, int(y0 + h + g)))
            mask[box[1]:box[3], box[0]:box[2]] = True
            # the surface the words sit on (a balloon, a note, a chalkboard, a sign board), light or dark: the pixels
            # around the box in that surface's colour, joined to it, unless that is half the picture (the sky)
            ring = np.zeros((H, W), bool)
            ring[box[1]:box[3], box[0]:box[2]] = True
            inner = np.zeros((H, W), bool)
            inner[min(H, box[1] + 2):max(0, box[3] - 2), min(W, box[0] + 2):max(0, box[2] - 2)] = True
            ring &= ~inner
            if ring.any():
                med = np.median(im[ring], axis=0)
                same = np.linalg.norm(im - med, axis=2) < 32
                slab, sn = ndimage.label(same)
                for k in np.unique(slab[ring & same]):
                    if k and (slab == k).sum() < 0.2 * H * W:
                        surf = ndimage.binary_closing(slab == k, iterations=3)
                        if med.mean() > 200 and surf.sum() < 0.12 * H * W:
                            # a pale surface: a balloon (or a note); its outline and tail go too, or the repaint
                            # draws the balloon back from the outline left around it (round 13 panel 4)
                            surf = ndimage.binary_dilation(ndimage.binary_fill_holes(surf),
                                                           iterations=max(4, int(0.012 * max(H, W))))
                        mask |= surf
            out["boxes"].append(box)
        # drawn balloons by shape: flat white, rounded (ellipse-like fill of its box), a dark outline around it
        for k in range(1, n + 1):
            a = sizes[k - 1]
            if not (0.008 * H * W <= a <= 0.12 * H * W):
                continue
            ys, xs = np.nonzero(lab == k)
            bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
            fill = a / float(bw * bh)
            if not (0.66 <= fill <= 0.88) or not (0.3 <= bw / bh <= 3.5):
                continue
            region = lab == k
            if ys.mean() > 0.75 * H:                        # balloons sit high; low white shapes are props
                continue
            filled = ndimage.binary_fill_holes(region)
            if (filled & ~region).sum() > 0.01 * a:         # something dark inside (an eye's pupil, a pattern)
                continue
            inside = L[region]
            if inside.mean() < 232 or inside.std() > 14:
                continue
            # a drawn outline: a thin dark line between the white inside and what lies beyond it (a plain white
            # cloud or moon on a darker sky has no such line)
            near = ndimage.binary_dilation(region, iterations=4)
            ring = near & ~region
            outer = ndimage.binary_dilation(near, iterations=6) & ~near
            if not ring.any() or not outer.any():
                continue
            if L[ring].mean() > 110 or L[ring].mean() > L[outer].mean() - 35:
                continue
            out["balloons"] += 1
            mask |= region
        # empty balloons the strict test above misses: small, tinted by the watercolour wash (round 18: two blank
        # balloons in f02da5dd360f panel 3, 0.3-0.4 % of the picture, inside 205-219 bright)
        for bm, bb in blank_balloons(path):
            if (bm & mask).sum() > 0.3 * bm.sum():
                continue
            out["balloons"] += 1
            out["blank"] = out.get("blank", 0) + 1
            mask |= ndimage.binary_dilation(bm, iterations=max(4, int(0.012 * max(H, W))))
        if mask.any():
            mask = ndimage.binary_dilation(mask, iterations=max(2, int(0.006 * max(H, W))))
            out["mask"] = mask
    except Exception as exc:  # noqa: BLE001
        S.log.warning("panel balloon check skipped: %s", exc)
    return out


def blank_balloons(path: str) -> list:
    """Empty speech balloons the picture model drew: a flat pale shape with no marks inside (a card has its pips, a
    note its lines), close to an ellipse, with a dark inked outline (a moon or a cloud has none), not touching the
    picture's edge and not low in it. Tuned on the round 15-18 fox panels and film keyframes: it finds the two in
    f02da5dd360f panel 3 and nothing in the other 17. -> [(mask, box as fractions)]."""
    import cv2
    import numpy as np
    from PIL import Image
    rgb = np.asarray(Image.open(path).convert("RGB"))
    H, W = rgb.shape[:2]
    sm = cv2.medianBlur(rgb, 7).astype(np.float32)
    L = sm.mean(2)
    sat = (sm.max(2) - sm.min(2)) / np.maximum(sm.max(2), 1)
    pale = cv2.morphologyEx(((L > 190) & (sat < 0.25)).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(pale, 8)
    out = []
    for k in range(1, n):
        x, y, bw, bh, a = (int(v) for v in st[k])
        if a < 0.0015 * H * W or a > 0.06 * H * W:
            continue
        if x <= 1 or y <= 1 or x + bw >= W - 1 or y + bh >= H - 1 or not 0.4 <= bw / bh <= 3.0:
            continue
        region = (lab == k).astype(np.uint8)
        cnts, hier = cv2.findContours(region, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        outer_c = [c for c, h in zip(cnts, hier[0]) if h[3] < 0]
        if not outer_c:
            continue
        oc = max(outer_c, key=cv2.contourArea)
        if len(oc) < 5:
            continue
        filled = np.zeros_like(region)
        cv2.drawContours(filled, [oc], -1, 1, -1)
        fa = int(filled.sum())
        if not 0.002 * H * W <= fa <= 0.06 * H * W:
            continue
        ys = np.nonzero(filled)[0]
        if ys.mean() > 0.8 * H:
            continue
        if (filled.astype(bool) & ~region.astype(bool)).sum() > 0.02 * fa:      # marks inside: a card, a note
            continue
        em = np.zeros_like(region)
        cv2.ellipse(em, cv2.fitEllipse(oc), 1, -1)
        if (em & filled).sum() / max(1, int((em | filled).sum())) < 0.78:
            continue
        ins = L[region > 0]
        if ins.std() > 6:
            continue
        near = cv2.dilate(filled, np.ones((9, 9), np.uint8))
        ring = (near > 0) & (filled == 0)
        if not ring.any() or L[ring].mean() > 110 or L[ring].mean() > ins.mean() - 90:
            continue
        out.append((filled.astype(bool), (x / W, y / H, (x + bw) / W, (y + bh) / H)))
    return out


def balloon_shapes(path: str, within=None) -> list:
    """Drawn balloon shapes left in a picture, also blank or with blurred letters (round 13: after the words were
    painted over, panel 4 kept two balloon shapes, one empty, one with blurred letters; the outline check missed them
    because their outlines were blurred too). A pale flat rounded shape, not a card or a sign (a rectangle), not a
    moon (a full disc), high in the picture, standing out from what is around it. With `within` (the areas first
    masked for words and balloons) only shapes mostly inside it count. -> [(mask, box)]."""
    import cv2
    import numpy as np
    from PIL import Image
    rgb = np.asarray(Image.open(path).convert("RGB"))
    H, W = rgb.shape[:2]
    sm = cv2.medianBlur(rgb, 7).astype(np.float32)
    L = sm.mean(2)
    sat = (sm.max(2) - sm.min(2)) / np.maximum(sm.max(2), 1)
    pale = cv2.morphologyEx(((L > 195) & (sat < 0.22)).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(pale, 8)
    out = []
    for k in range(1, n):
        x, y, bw, bh, a = (int(v) for v in st[k])
        if a < 0.003 * H * W or a > 0.12 * H * W:
            continue
        region = (lab == k).astype(np.uint8)
        cnts, hier = cv2.findContours(region, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        outer_c = [c for c, h in zip(cnts, hier[0]) if h[3] < 0]
        filled = np.zeros_like(region)
        cv2.drawContours(filled, outer_c, -1, 1, -1)
        fa = int(filled.sum())
        if not (0.004 * H * W <= fa <= 0.12 * H * W):
            continue
        if within is not None and (filled.astype(bool) & within).sum() < 0.3 * fa:
            continue
        (_, _), (rw, rh), _ = cv2.minAreaRect(max(outer_c, key=cv2.contourArea))
        rect = fa / max(1.0, rw * rh)              # 1.0 a card or a sign, about 0.79 an oval, less with a tail
        fill = fa / float(bw * bh)
        if (rect > 0.88 or fill < 0.35 or not 0.3 <= bw / bh <= 3.5 or np.nonzero(filled)[0].mean() > 0.75 * H
                or x <= 1 or y <= 1 or x + bw >= W - 1 or y + bh >= H - 1):
            continue
        ins = L[region > 0]
        if ins.mean() < 205 or ins.std() > 25:
            continue
        near = cv2.dilate(filled, np.ones((9, 9), np.uint8))
        ring = (near > 0) & (filled == 0)
        outer = (cv2.dilate(near, np.ones((25, 25), np.uint8)) > 0) & (near == 0)
        if not ring.any() or not outer.any():
            continue
        outline = L[ring].mean() <= 110 and L[ring].mean() <= L[outer].mean() - 35
        stands_out = L[outer].mean() <= ins.mean() - 70
        disc = 0.82 <= bw / bh <= 1.22 and fill >= 0.7
        if outline or (stands_out and not disc):
            out.append((filled.astype(bool), (x / W, y / H, (x + bw) / W, (y + bh) / H)))
    return out


def drawn_text(path: str) -> list[str]:
    """Words the picture model drew into a panel."""
    return panel_check(path)["words"]


LOOK_SYSTEM = """You check a picture for a comic. You get the cast list. For each cast member give:
- how many times it is drawn in the picture. A duplicate is the same character drawn twice, also as a smaller copy in
  the background, in a fire, in a reflection or in a picture on the wall;
- where its head is: a box [left, top, right, bottom] in percent of the picture's width and height (0-100), for its
  largest copy, or null if it is not in the picture;
- for a character drawn more than once, a box around each extra (smaller) copy's whole body, under "extra";
- any other person, animal or figure in the picture that is not in the cast and not named in the scene (a crowd the
  scene asks for doesn't count), with a few words saying what it is and a box around its whole body, under "others".
Answer only with JSON: {"counts": {"<name>": <number>}, "heads": {"<name>": [left, top, right, bottom] or null},
"extra": [{"name": "<name>", "box": [left, top, right, bottom]}], "others": [{"what": "...", "box": [...]}]}"""


def _head_boxes(raw: dict, names: list[str], W: int, H: int) -> dict:
    """{name: [l, t, r, b] as fractions of the picture} from the model's boxes (percent asked; fractions, 0-1000 and
    pixels are recognised too). Implausible boxes, and two characters given the same place, are left out."""
    vals = {}
    for n in names:
        b = raw.get(n) if isinstance(raw, dict) else None
        if isinstance(b, dict):
            b = [b.get(k) for k in ("left", "top", "right", "bottom")]
        try:
            b = [float(v) for v in b][:4] if isinstance(b, (list, tuple)) and len(b) >= 4 else None
        except (TypeError, ValueError):
            b = None
        if b:
            vals[n] = b
    if not vals:
        return {}
    top = max(max(b) for b in vals.values())
    out = {}
    for n, (l, t, r, bt) in vals.items():
        if top <= 1.0:
            f = (l, t, r, bt)
        elif top <= 100.0:
            f = (l / 100, t / 100, r / 100, bt / 100)
        elif top <= 1000.0 and max(W, H) < 1000:
            f = (l / W, t / H, r / W, bt / H)
        elif top <= 1000.0:
            f = (l / 1000, t / 1000, r / 1000, bt / 1000)
        else:
            f = (l / W, t / H, r / W, bt / H)
        l, t, r, bt = (min(1.0, max(0.0, v)) for v in f)
        if r - l < 0.02 or bt - t < 0.02 or (r - l) * (bt - t) > 0.5:
            continue
        out[n] = [round(l, 4), round(t, 4), round(r, 4), round(bt, 4)]
    for a in list(out):
        for b in list(out):
            if a < b and a in out and b in out:
                ca = ((out[a][0] + out[a][2]) / 2, (out[a][1] + out[a][3]) / 2)
                cb = ((out[b][0] + out[b][2]) / 2, (out[b][1] + out[b][3]) / 2)
                if abs(ca[0] - cb[0]) < 0.05 and abs(ca[1] - cb[1]) < 0.05:
                    out.pop(a, None)
                    out.pop(b, None)
    return out


_LOOK_ERR: dict = {}          # path -> why the last cast check of it got no answer


def look_cast(path: str, names: list[str], chars: dict, scene: str = "") -> Optional[dict]:
    """{"counts": {name: times drawn}, "heads": {name: [l, t, r, b]}, "extra": [...], "others": [...]} from the local
    vision LLM, or None when there is none or it doesn't answer (asked twice; why is kept in _LOOK_ERR)."""
    if not names or not (S._llm_ready() and S.PROMPT_LLM_VISION):
        return None
    for attempt in range(2):
        got = _look_cast_once(path, names, chars, scene)
        if got is not None:
            _LOOK_ERR.pop(path, None)
            return got
        if attempt == 0:
            time.sleep(15)                  # a model that is loading or swapping often answers a little later
    return None


def _look_cast_once(path: str, names: list[str], chars: dict, scene: str) -> Optional[dict]:
    import base64
    import mimetypes
    try:
        from PIL import Image
        W, H = Image.open(path).size
        mime = mimetypes.guess_type(path)[0] or "image/png"
        b64 = base64.b64encode(Path(path).read_bytes()).decode()
        cast = "; ".join(f"{n}: {(chars.get(n) or {}).get('description') or n}" for n in names)
        data = producer._llm_json(LOOK_SYSTEM, [{"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                                                {"type": "text", "text": f"Cast: {cast}"
                                                 + (f"\nScene: {scene}" if scene else "")}], 800, 0.0)
        got = data.get("counts") or {}
        heads = data.get("heads")
        boxes = _head_boxes(heads, names, W, H) if isinstance(heads, dict) else None
        moved = False
        if boxes and len(names) >= 3:           # crowded panels: check each head against the cast once more
            boxes, moved = verify_heads(path, boxes, names, chars)
        extra = []
        for b in data.get("extra") or []:       # the second copies of a character drawn twice
            if isinstance(b, dict) and b.get("name") in names:
                eb = _head_boxes({"x": b.get("box")}, ["x"], W, H).get("x")
                if eb:
                    extra.append({"name": b["name"], "box": eb})
        others = []
        for b in data.get("others") or []:      # people or animals outside the cast (round 9: a figure in a hoodie)
            if isinstance(b, dict):
                ob = _head_boxes({"x": b.get("box")}, ["x"], W, H).get("x")
                if ob:
                    others.append({"what": str(b.get("what") or "a figure")[:40], "box": ob})
        return {"counts": {n: int(got.get(n, 1) or 0) for n in names}, "heads": boxes, "checked": moved,
                "extra": extra, "others": others}
    except Exception as exc:  # noqa: BLE001
        S.log.warning("panel cast check got no answer: %s", exc)
        _LOOK_ERR[path] = (str(exc) or type(exc).__name__)[:160]
        return None


VERIFY_SYSTEM = """You check where the characters of a comic panel are. You get a sheet of squares, each cut from the
panel around a head and labelled with a letter, and the cast list. For each letter, say which cast member's head
that square shows, by its look and kind of animal. Answer "none" if it shows none of them, or several heads equally.
Answer only with JSON: {"A": "<cast name or none>", "B": ...}"""


def _head_sheet(path: str, heads: dict) -> tuple:
    """A sheet of the head crops (each grown 40 %, labelled A, B, ...) for the check; (png bytes, [names in order])."""
    import io
    from PIL import Image, ImageDraw, ImageFont
    im = Image.open(path).convert("RGB")
    W, H = im.size
    order = list(heads)
    cell, strip = 256, 44
    sheet = Image.new("RGB", (cell * len(order), cell + strip), "white")
    d = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype(str(Path(__file__).with_name("fonts") / "Inter[opsz,wght].ttf"), 34)
    except Exception:  # noqa: BLE001
        font = ImageFont.load_default()
    for k, n in enumerate(order):
        l, t, r, b = heads[n]
        gw, gh = (r - l) * 0.4, (b - t) * 0.4
        box = (max(0, int((l - gw) * W)), max(0, int((t - gh) * H)), min(W, int((r + gw) * W)), min(H, int((b + gh) * H)))
        crop = im.crop(box)
        crop.thumbnail((cell, cell))
        sheet.paste(crop, (k * cell + (cell - crop.width) // 2, strip + (cell - crop.height) // 2))
        d.text((k * cell + 10, 4), chr(65 + k), fill="black", font=font)
        if k:
            d.line([(k * cell, 0), (k * cell, cell + strip)], fill="black", width=3)
    buf = io.BytesIO()
    sheet.save(buf, "PNG")
    return buf.getvalue(), order


def verify_heads(path: str, heads: dict, names: list[str], chars: dict) -> tuple:
    """Check each head box against the cast with a second look at the crops (round 8: with four characters the first
    answer mixed up the owl and the hedgehog). A head the check names as someone else moves to that name if no other
    crop claims it; a head it can't place is dropped. Returns (heads, changed)."""
    if len(heads) < 2:
        return heads, False
    import base64
    try:
        png, order = _head_sheet(path, heads)
        cast = "; ".join(f"{n}: {(chars.get(n) or {}).get('description') or n}" for n in names)
        data = producer._llm_json(VERIFY_SYSTEM, [{"type": "image_url", "image_url": {"url": "data:image/png;base64,"
                                                   + base64.b64encode(png).decode()}},
                                                  {"type": "text", "text": f"Cast: {cast}"}], 300, 0.0)
    except Exception as exc:  # noqa: BLE001
        S.log.warning("head check skipped: %s", exc)
        return heads, False
    if not isinstance(data, dict) or not any(chr(65 + k) in data for k in range(len(order))):
        return heads, False                     # no usable answer: keep the first look's places
    low = {n.lower(): n for n in names}
    said = {}
    for k, n in enumerate(order):
        a = str(data.get(chr(65 + k)) or "").strip().lower()
        said[n] = low.get(a) or next((low[x] for x in low if x and x in a), None)
    out, claims = {}, {}
    for n, who in said.items():
        if who:
            claims.setdefault(who, []).append(n)
    for who, srcs in claims.items():
        src = who if who in srcs else (srcs[0] if len(srcs) == 1 else None)
        if src:
            out[who] = heads[src]
    return out, out != heads


def count_cast(path: str, names: list[str], chars: dict) -> Optional[dict]:
    """{name: times drawn}, or None."""
    got = look_cast(path, names, chars)
    return got["counts"] if got else None


def _extras(look: Optional[dict]) -> dict:
    return {n: c for n, c in ((look or {}).get("counts") or {}).items() if c > 1}


def _others(look: Optional[dict]) -> list:
    return list((look or {}).get("others") or [])


def _surplus(look: Optional[dict]) -> int:
    """figures that shouldn't be there: extra copies of cast members plus anyone outside the cast"""
    return sum(c - 1 for c in _extras(look).values()) + len(_others(look))


_VISION_MISS: dict = {}       # job id -> [(panel, why)] where the cast check got no answer


def _issues(chk: dict) -> int:
    return len(chk["words"]) + chk["balloons"]


def fill_words(path: str, chk: dict) -> Optional[str]:
    """Last resort for words that three repaints left: fill each word box from the picture around it (diffused in from
    the edges rather than one flat colour), with the surroundings' grain added and soft edges, so it doesn't show as
    a box (round 7: flat beige rectangles)."""
    import numpy as np
    from PIL import Image
    if not chk.get("boxes"):
        return None
    import cv2
    src = cv2.imread(path)
    if src is None:
        return None
    H, W = src.shape[:2]
    mask = np.zeros((H, W), np.uint8)
    for x0, y0, x1, y1 in chk["boxes"]:
        g = max(2, int(0.15 * (y1 - y0)))
        mask[max(0, y0 - g):min(H, y1 + g), max(0, x0 - g):min(W, x1 + g)] = 255
    hmax = max(y1 - y0 for x0, y0, x1, y1 in chk["boxes"])
    filled = cv2.inpaint(src, mask, max(3, int(0.3 * hmax)), cv2.INPAINT_TELEA).astype(np.float32)
    # the fill is diffused from the box's edges, so it meets the picture without a seam; add the grain of the
    # surroundings, fading in from the edge, so it doesn't read as a flat patch
    ring = (cv2.dilate(mask, np.ones((9, 9), np.uint8), iterations=2) > 0) & (mask == 0)
    res = filled
    if ring.any():
        grain = np.clip(src[ring].astype(np.float32).std(axis=0) * 0.8, 0, 12)
        k = max(3, int(0.2 * hmax)) | 1
        fade = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (k, k), 0)[..., None] * (mask[..., None] > 0)
        res = filled + np.random.default_rng(7).normal(0, 1, (H, W, 1)).astype(np.float32) * grain * fade
    dest = Path(path).with_name(Path(path).stem + "_filled.png")
    cv2.imwrite(str(dest), np.clip(res + 0.5, 0, 255).astype(np.uint8))
    return str(dest)


def repair_panel(client, jid: str, i: int, path: str, chk: dict, style: str, seed: int, grow: int = 0,
                 prompt: Optional[str] = None, tag: str = "", prefill: bool = False,
                 denoise: float = 1.0) -> Optional[str]:
    """Paint over the drawn words and balloons only (FLUX Klein masked repaint, the paint_image graph): everything
    outside the mask stays as drawn. Returns the repaired picture, or None if the repaint failed."""
    import numpy as np
    from PIL import Image, ImageFilter
    ga = __import__("sys").modules.get("gameassets")
    if ga is None or chk.get("mask") is None:
        return None
    src = Image.open(path).convert("RGB")
    W, H = src.size
    gw, gh = max(16, W // 16 * 16), max(16, H // 16 * 16)
    work = studio._work(jid)
    gin, gm = work / f"panelfix{i}_in.png", work / f"panelfix{i}_mask.png"
    mk = chk["mask"]
    if grow:
        from scipy import ndimage
        mk = ndimage.binary_dilation(mk, iterations=int(grow))
    start = src
    if prefill:
        # the area starts as the scene around it, smeared in (round 15: from the picture as drawn, the fill kept
        # drawing the character it was meant to remove, an owl, a hedgehog in a sweater); a partial repaint then
        # turns the smear into scenery instead of growing a figure from what was there
        import cv2
        a = np.asarray(src)
        m8 = (np.asarray(Image.fromarray((mk * 255).astype(np.uint8)).resize((W, H))) > 127).astype(np.uint8) * 255
        filled = cv2.inpaint(a, m8, max(3, int(0.01 * max(W, H))), cv2.INPAINT_TELEA)
        blurred = cv2.GaussianBlur(filled, (0, 0), max(4, 0.012 * max(W, H)))
        soft0 = cv2.GaussianBlur(m8.astype(np.float32) / 255.0, (0, 0), 4)[..., None]
        start = Image.fromarray(np.clip(blurred * soft0 + a * (1 - soft0), 0, 255).astype(np.uint8))
    start.resize((gw, gh), Image.LANCZOS).save(gin)
    m = Image.fromarray((mk * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(3))
    m.resize((gw, gh), Image.BILINEAR).save(gm)
    try:
        got = ga._comfy_step(client, jid, f"panelfix{i}_{seed}", ga.build_klein_inpaint,
                             {"prompt": prompt or (f"Continue the surrounding picture seamlessly in this style: {style}. "
                                        "Plain background; any board, sign, paper or label here is completely blank (a "
                                        "blank dark wooden board, a blank card); no text, no letters, no word balloon."),
                              "seed": int(seed), "denoise": float(denoise)}, {"image": str(gin), "mask": str(gm)})
    except S.JobCancelled:
        raise
    except Exception as exc:  # noqa: BLE001
        S.log.warning("job %s panel %d: repaint failed: %s", jid, i + 1, exc)
        return None
    gen = Image.open(got).convert("RGB").resize((W, H), Image.LANCZOS)
    soft = np.asarray(m.resize((W, H), Image.BILINEAR), dtype=np.float32)[..., None] / 255.0
    final = np.asarray(gen, dtype=np.float32) * soft + np.asarray(src, dtype=np.float32) * (1 - soft)
    out = Path(path).with_name(Path(path).stem + f"_fixed{tag}{grow}.png")
    Image.fromarray(np.clip(final + 0.5, 0, 255).astype(np.uint8)).save(out)
    return str(out)


ONE_PLACE_SYSTEM = """You rewrite one comic panel's scene description for a picture model. Each cast member must be in
the picture exactly once: in one place, doing one thing. If the scene describes a character in two places or doing two
separate things (for example diving, and then over the fire), keep its single most important moment. Keep the
setting, the props and the mood; don't add characters; don't mention any character twice. A figure the scene doesn't
name ("a black shape", "a shadow", "something") is never one of the named cast: name it as the member of "Other cast"
it fits, or leave it unnamed. Never give a named character a second action that is really another figure's (round 17:
"a black shape dives from above" became the owl diving, so the owl was drawn twice and the bat not at all). When a
character does something big (dives, flies, swoops, lunges, hangs, runs), say plainly that it appears only doing that,
for example "the bat appears once, diving; no other bat in the picture", and don't give it a place among the others
(not "beside the fox", not "on the stump"): a character given an action and a place is drawn twice (round 18). One to
three sentences. Never ask for speech bubbles, captions or lettering. Answer only with JSON: {"scene": "..."}"""

# a figure a scene doesn't name: "a black shape dives in", "a shadow sweeps over", "something swoops"
_UNNAMED = re.compile(r"(?i)\b(?:a|an|the|some)\s+(?:[a-z-]+\s+){0,3}?(?:shape|shadow|figure|silhouette|form|creature|"
                      r"blur|thing)s?\b|\bsomething\b|\bsomeone\b")

UNNAMED_SYSTEM = """A comic panel's scene names some of the comic's cast and also has a figure it doesn't name (for
example "a black shape dives in from above"). Say which member of "Other cast" that figure is, going by the scene and the
descriptions, or null if it isn't one of them (it may be scenery, a shadow cast by someone off the picture, or a cast
member already named). Answer only with JSON: {"who": "<name or null>", "phrase": "<the exact words that name the figure,
as in the scene>"}"""


def unnamed_figure(scene: str, names: list[str], chars: dict) -> Optional[tuple]:
    """(who, phrase, new scene) when the scene's unnamed figure is a cast member who isn't named in it (local LLM):
    the phrase is replaced by the name, so the figure is drawn as that character and the cast check expects it."""
    others = [n for n in chars if n not in names]
    if not (scene and others and _UNNAMED.search(scene) and S._llm_ready()):
        return None
    try:
        data = producer._llm_json(UNNAMED_SYSTEM, "Named cast: " + "; ".join(names) + "\nOther cast: " + "; ".join(
            f"{n}: {(chars.get(n) or {}).get('description') or n}" for n in others) + f"\nScene: {scene}", 200, 0.0)
        who, phrase = str(data.get("who") or "").strip(), str(data.get("phrase") or "").strip()
    except Exception as exc:  # noqa: BLE001
        S.log.warning("unnamed figure check skipped: %s", exc)
        return None
    who = next((n for n in others if n.lower() == who.lower()), None)
    k = scene.lower().find(phrase.lower()) if phrase else -1
    if not who or k < 0 or not _UNNAMED.search(phrase):
        return None
    sub = ("The " if k == 0 or scene[:k].rstrip().endswith((".", "!", "?", ":")) else "the ") + who
    return who, phrase, scene[:k] + sub + scene[k + len(phrase):]


BUSY_PROPS = ("sign", "book", "shelf", "paper", "letter", "map", "card", "label", "poster", "menu", "newspaper",
              "note", "chalkboard", "board", "scroll", "parcel", "envelope", "shop", "library", "post office")


_SOUND_THINGS = set("""bell bells doorbell door phone telephone clock alarm kettle radio tv television bus train car horn
engine siren whistle buzzer timer oven microwave toaster speaker intercom drum drums thunder wind rain sea waves
fire printer computer machine register till""".split())
_ONOMATOPOEIA = re.compile(r"(?i)^[\W_]*(?:[a-z]+(?:-[a-z]+)+|(?:ding|dong|ting|ring|bong|beep|boop|buzz|bzz+|tick|tock|"
                           r"knock|bang|boom|crash|clang|clank|honk|toot|whoosh|swoosh|splash|thud|thump|pop|"
                           r"creak|squeak|hiss|rumble|crack|zap|zoom|vroom|ping|plink|clink|chime)\w*)"
                           r"(?:[\s!.,-]+(?:[a-z]+(?:-[a-z]+)*))*[\W_]*$")


def sound_speaker(who: str, text: str) -> bool:
    """A bubble that is a thing's sound (a bell's "TING-A-LING!", a phone's "RING RING"), not a character's line."""
    w = re.sub(r"(?i)^(?:the|a|an)\s+", "", who.strip()).lower()
    thing = w in _SOUND_THINGS or w.split()[-1:] and w.split()[-1] in _SOUND_THINGS
    # only a thing (a bell, a phone, a door), with a short line that is a sound word or all capitals; a character
    # shouting "BANG!" keeps its line
    return bool(thing and len(text.split()) <= 4 and (_ONOMATOPOEIA.match(text.strip()) or text.upper() == text))


def guess_description(name: str, scenes: list) -> str:
    """A look for a cast member named only as a speaker: "Fox" -> "a fox"; "Finnick" -> what the scenes call him
    ("Finnick the fox" / "Finnick, a young fox"), else the name."""
    for sc in scenes:
        m = re.search(rf"\b{re.escape(name)}\b\s*(?:,\s*|\s+the\s+|\s+is\s+)(an?\s+)?((?:[a-z]+\s+){{0,2}}[a-z]+)",
                      sc or "", re.I)
        if m and not re.match(r"(?i)(?:who|and|with|is|was|in|at|on)\b", m.group(2)):
            words = m.group(2).split()
            k = next((j for j, w in enumerate(words) if w.lower().rstrip("s") in COMMON_KINDS or w.lower() in COMMON_KINDS), 0)
            return ((m.group(1) or "a ") + " ".join(words[:k + 1])).strip()
    if re.fullmatch(r"[A-Za-z]+", name) and name.lower() in COMMON_KINDS:
        return f"{'an' if name[:1].lower() in 'aeiou' else 'a'} {name.lower()}"
    return name


COMMON_KINDS = set("""fox owl hedgehog badger bat bear wolf rabbit bunny hare mouse rat cat dog puppy kitten squirrel
raccoon otter beaver deer moose frog toad turtle tortoise snake lizard dragon unicorn horse pony donkey cow pig sheep
goat chicken hen rooster duck goose swan crow raven robin sparrow eagle hawk penguin parrot seal walrus whale dolphin
shark octopus crab lobster fish bee ant spider snail beetle butterfly moth monkey gorilla elephant giraffe lion tiger
leopard cheetah zebra hippo rhino kangaroo koala panda sloth camel llama alpaca yak boar mole hamster ferret weasel
skunk porcupine armadillo platypus robot ghost wizard witch knight pirate astronaut chef baker teacher farmer""".split())


def line_count_note(panels: list) -> Optional[str]:
    """When all panels but one or two share a line count and those differ (round 9: one line in panel 1 where two per
    panel were asked), say so, so the chat model can check it against the request."""
    from collections import Counter
    counts = [len(pn.get("bubbles") or []) for pn in panels]
    if len(counts) < 3:
        return None
    common, n = Counter(counts).most_common(1)[0]
    odd = [k for k, c in enumerate(counts) if c < common]           # only panels short of the rest
    if not odd or n < len(counts) - 2 or common == 0:
        return None
    return ("; ".join(f"panel {k + 1} has {counts[k]} spoken line(s)" for k in odd) + f" where the other panels have "
            f"{common}. If the request asked for {common} per panel, send it again with the missing lines.")


TITLE_SYSTEM = """You title a short comic. Give it a title of two to five words that fits the story, in title case,
no quotes, no subtitle. Answer only with JSON: {"title": "..."}"""


def comic_title(p: dict) -> Optional[str]:
    try:
        lines = [f"- {pn.get('scene', '')} " + " ".join(f"{b.get('who') or ''}: {b['text']}" for b in pn.get("bubbles") or [])
                 for pn in p["panels"]]
        t = str(producer._llm_json(TITLE_SYSTEM, "Panels:\n" + "\n".join(lines)[:3000], 60, 0.4).get("title") or "")
        t = re.sub(r"[\"\u201c\u201d]", "", t).strip()
        return t[:60] if 2 <= len(t) <= 60 else None
    except Exception as exc:  # noqa: BLE001
        S.log.warning("comic title skipped: %s", exc)
        return None


REDRAW_MIN = 5.0              # minutes a redrawn panel adds (redraw, paint-outs, a third drawing)


def comic_eta(panels: list, chars: dict) -> str:
    """The queued estimate: 1-2 minutes a panel, up to about 5 for a panel that is likely to be drawn again or
    repainted (props that invite drawn words, three or more characters). Round 8: 13.7 min for a 3-panel bookshop."""
    # round 11, with the picture check and references running: fox 4 busy panels + 4 refs 27.8 min, bookshop 3 + 2
    # 21.3 min, post office 3 + 2 8.0 min; about 6 min a busy panel, 2.5 a plain one, 1 a reference
    typ = 0.0
    for pn in panels:
        busy = any(w in (pn.get("scene") or "").lower() for w in BUSY_PROPS) or len(panel_characters(pn, chars)) >= 3
        typ += 6.0 if busy else 2.5
    nref = len([n for n in chars if not chars[n].get("image") and any(n in panel_characters(pn, chars) for pn in panels)])
    typ += 1.0 * nref                                  # a reference picture for each character without one
    # round 18: 48.5 and 46.5 min against "about 10-36" for 4 panels whose cast dives, flies and lunges: those
    # panels went through the redraw, the paint-outs and a third drawing (about 5 min more each)
    act = sum(1 for pn in panels if scene_actions(pn.get("scene") or "", panel_characters(pn, chars), chars))
    typ += REDRAW_MIN * act
    lo, hi = max(2, round(typ * 0.35)), max(4, round(typ * 1.3))
    return (f"about {lo}-{hi} minutes for {len(panels)} panel(s)" + (f" and {nref} character reference(s)" if nref else "")
            + (f", {act} of them with a character flying, diving or doing something big" if act else "")
            + f" (longer if panels are redrawn: about {REDRAW_MIN:.0f} more minutes for each panel drawn again or "
            "repainted, which signs, papers, several characters and big moves make likely; the job's progress says when)")


def _clip(text: str, n: int = 90) -> str:
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + "..."


def _aliases(name: str, desc: str) -> set:
    """words that name a character in a scene: its name and the animal or person its description ends on
    ("a small black bat" -> bat, "a red fox in a green scarf" -> fox)."""
    import re
    out = {w.lower() for w in re.findall(r"[A-Za-z]+", name) if len(w) > 2}
    head = re.split(r"\b(?:in|with|wearing|holding|who|that|on|at)\b|,", (desc or "").lower())[0]
    words = re.findall(r"[a-z]+", head)
    if words:
        out.add(words[-1])
    return out


def _names_in(scene: str, name: str, chars: dict) -> bool:
    import re
    low = (scene or "").lower()
    return any(re.search(rf"\b{re.escape(a)}(?:'s|s)?\b", low)
               for a in _aliases(name, (chars.get(name) or {}).get("description", "")))


def mentioned_twice(scene: str, names: list[str], chars: dict) -> list[str]:
    """cast members the scene text names more than once (the picture model tends to draw each mention)."""
    import re
    low = (scene or "").lower()
    out = []
    for n in names:
        al = "|".join(sorted((re.escape(a) for a in _aliases(n, (chars.get(n) or {}).get("description", ""))), key=len,
                             reverse=True))
        # "the hedgehog shopkeeper" is one mention: a run of its words counts once
        hits = len(re.findall(rf"\b(?:{al})s?(?:\s+(?:{al})s?)*\b", low)) if al else 0
        if hits >= 2:
            out.append(n)
    return out


def one_place_scene(scene: str, names: list[str], chars: dict, focus: list[str]) -> Optional[str]:
    """The scene rewritten so each character is in one place doing one thing (local LLM), or None. A figure the
    scene doesn't name goes to the other cast member it fits, or stays unnamed; a rewrite that drops it without naming
    one of them (its action went to a named character) is turned down."""
    if not (scene and S._llm_ready()):
        return None
    others = [n for n in chars if n not in names]
    try:
        cast = "; ".join(f"{n}: {(chars.get(n) or {}).get('description') or n}" for n in names)
        other = "; ".join(f"{n}: {(chars.get(n) or {}).get('description') or n}" for n in others)
        data = producer._llm_json(ONE_PLACE_SYSTEM, f"Cast: {cast}" + (f"\nOther cast: {other}" if other else "")
                                  + f"\nDrawn or described more than once: {', '.join(focus)}\nScene: {scene}", 300, 0.2)
        new = str(data.get("scene") or "").strip()
        lost = (others and _UNNAMED.search(scene) and not _UNNAMED.search(new)
                and not any(re.search(rf"\b{re.escape(n.lower())}\b", new.lower()) for n in others))
        if lost:
            S.log.info("scene rewrite turned down: the unnamed figure in %r is gone from %r", scene[:80], new[:80])
            return None
        if 10 < len(new) <= max(400, 2 * len(scene)) and not mentioned_twice(new, focus, chars):
            return new
    except Exception as exc:  # noqa: BLE001
        S.log.warning("scene rewrite skipped: %s", exc)
    return None


_PAINT_SKIP: dict = {}         # picture path -> why an extra copy wasn't painted out


_PAINT_MASK: dict = {}      # picture -> the mask its last paint-out used
PAINT_DENOISE = 0.8         # a paint-out repaints a pre-filled area this far (1.0 = from noise)


def paint_out_extras(client, jid: str, i: int, path: str, look: dict, style: str, seed: int, grow: float = 0.22,
                     head_keep: float = 0.12) -> Optional[str]:
    """Paint the extra copies the cast check boxed out of the picture (masked repaint with the background). The main
    characters' heads are kept out of the mask (round 11: a big extra-bat box reached the hedgehog's head, so the
    whole paint-out was skipped); a box that covers most of the same character's main head is left alone (it would
    paint out the one meant to stay). Returns the new picture or None (why goes to _PAINT_SKIP)."""
    import numpy as np
    from PIL import Image
    look = look or {}
    items = [(e.get("name"), e["box"]) for e in look.get("extra") or []] + [(None, e["box"]) for e in look.get("others") or []]
    heads = look.get("heads") or {}

    def overlap(a, b):
        ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        return ix * iy / max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    W, H = Image.open(path).size
    mask = np.zeros((H, W), bool)
    skipped = []
    for name, (l, t, r, b) in items:
        if name and name in heads and overlap((l, t, r, b), heads[name]) > 0.5:
            skipped.append(f"the extra {name}'s box covers the {name} that should stay")
            continue
        gw, gh = (r - l) * grow, (b - t) * grow
        box = np.zeros((H, W), bool)
        box[max(0, int((t - gh) * H)):min(H, int((b + gh) * H)), max(0, int((l - gw) * W)):min(W, int((r + gw) * W))] = True
        area = box.sum()
        for hn, (hl, ht, hr, hb) in heads.items():           # keep everyone's head out of the mask
            g2w, g2h = (hr - hl) * head_keep, (hb - ht) * head_keep
            box[max(0, int((ht - g2h) * H)):min(H, int((hb + g2h) * H)), max(0, int((hl - g2w) * W)):min(W, int((hr + g2w) * W))] = False
        if area and box.sum() < 0.3 * area:
            skipped.append(f"the {'extra ' + name if name else 'extra figure'} sits over other characters' heads")
            continue
        mask |= box
    if skipped:
        _PAINT_SKIP[path] = "; ".join(skipped)
    if not mask.any():
        return None
    _PAINT_MASK[path] = mask
    return repair_panel(client, jid, i, path, {"mask": mask}, style, seed, prompt=(
        f"Only the scene's background, in this style: {style}: the ground, plants, trees, rocks, sky, walls or "
        "firelight that surround this area, continued. Nothing here: no animal, no person, no character, no creature, "
        "no face, no body, no fur, feathers or wings."), tag="x", prefill=True, denoise=PAINT_DENOISE,
        grow=max(4, int(0.012 * max(mask.shape))))


_STYLE_NOTED: set = set()     # jobs whose style note was given
_CROP_WHY: dict = {}          # picture path -> why no crop could leave the extra out
EDGE = 0.15                   # an extra whose box reaches within this of a side is "at the edge"
HEAD_SLACK = 0.12             # a crop may shave this much of a kept head's box (the boxes are loose: ears, a hat)


def _extra_at_edge(look: dict) -> bool:
    return any(e.get("box") and (e["box"][0] < EDGE or e["box"][1] < EDGE or e["box"][2] > 1 - EDGE
                                 or e["box"][3] > 1 - EDGE)
               for e in (look.get("extra") or []) + (look.get("others") or []))


def crop_away_extras(path: str, look: dict) -> Optional[str]:
    """Crop a panel picture so the extra copies at its edges fall outside it, when no main character's head would go
    and at least 65 % of the width and height stays (round 15: a second owl on a branch at the top right). The page
    fills the panel box from what is left. None when no extra can go that way; why goes to _CROP_WHY[path]
    (round 18: take 1 panel 4's extra bat touched the top edge, and no note said whether a crop was tried)."""
    from PIL import Image
    heads = {n: h for n, h in (look.get("heads") or {}).items() if h}
    extras = [(e.get("name") or e.get("what") or "extra", e["box"])
              for e in (look.get("extra") or []) + (look.get("others") or []) if e.get("box")]
    if not extras:
        _CROP_WHY[path] = "the cast check gave no box for it"
        return None
    l, t, r, b = 0.0, 0.0, 1.0, 1.0
    for who, (x0, y0, x1, y1) in extras:
        options = []
        if x1 > 1 - EDGE:
            options.append(("r", x0 - 0.01))
        if x0 < EDGE:
            options.append(("l", x1 + 0.01))
        if y1 > 1 - EDGE:
            options.append(("b", y0 - 0.01))
        if y0 < EDGE:
            options.append(("t", y1 + 0.01))
        if not options:
            _CROP_WHY[path] = f"the extra {who} isn't at an edge"
            return None
        best, why = None, None
        for side, v in options:
            nl, nt, nr, nb = (v if side == "l" else l, v if side == "t" else t, v if side == "r" else r,
                              v if side == "b" else b)
            if nr - nl < 0.65 or nb - nt < 0.65:
                why = why or "cropping it off would leave less than 65 % of the picture"
                continue
            # every kept head stays (nearly) whole (round 16: a crop line would have run through the kept bat's head)
            cut = [n for n, h in heads.items()
                   if not (nl <= h[0] + HEAD_SLACK * (h[2] - h[0]) and h[2] - HEAD_SLACK * (h[2] - h[0]) <= nr
                           and nt <= h[1] + HEAD_SLACK * (h[3] - h[1]) and h[3] - HEAD_SLACK * (h[3] - h[1]) <= nb)]
            if cut:
                why = f"cropping it off would cut into the {' and the '.join(cut)}'s head"
                continue
            keep = (nr - nl) * (nb - nt)
            if best is None or keep > best[0]:
                best = (keep, nl, nt, nr, nb)
        if best is None:
            _CROP_WHY[path] = why or "no crop leaves it out"
            return None
        _k, l, t, r, b = best
    im = Image.open(path)
    W, H = im.size
    out = Path(path).with_name(Path(path).stem + "_crop.png")
    im.crop((int(l * W), int(t * H), int(r * W), int(b * H))).save(out)
    S.log.info("panel picture cropped to %.2f-%.2f x %.2f-%.2f to leave out the extra(s) at its edge", l, r, t, b)
    return str(out)


def figure_in_fill(path: str, mask) -> Optional[str]:
    """What the vision model sees in a painted-out area, if it is a figure (round 14: a paint-out made a grey,
    seal-like creature with a face where the extra bat was). None when the area is plain scene, or no answer."""
    import base64
    import io
    import numpy as np
    from PIL import Image
    if mask is None or not mask.any() or not (S._llm_ready() and getattr(S, "PROMPT_LLM_VISION", "")):
        return None
    ys, xs = np.nonzero(mask)
    im = Image.open(path).convert("RGB")
    W, H = im.size
    sy, sx = H / mask.shape[0], W / mask.shape[1]
    x0, x1, y0, y1 = xs.min() * sx, xs.max() * sx, ys.min() * sy, ys.max() * sy
    gx, gy = (x1 - x0) * 0.15, (y1 - y0) * 0.15
    crop = im.crop((int(max(0, x0 - gx)), int(max(0, y0 - gy)), int(min(W, x1 + gx)), int(min(H, y1 + gy))))
    buf = io.BytesIO()
    crop.save(buf, "PNG")
    try:
        data = producer._llm_json(
            "You look at a small part of an illustration. Answer with one JSON object only: "
            '{"figure": true or false, "what": "a few words"}. figure is true when the part shows an animal, a person, '
            "a creature, a face or a body, even a partial or blurred one; false for plain scenery (sky, trees, "
            "ground, fire, rocks, objects).",
            [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}},
             {"type": "text", "text": "Is there a figure here?"}], 200, 0.0)
    except Exception as exc:  # noqa: BLE001
        S.log.warning("painted-out area check skipped: %s", exc)
        return None
    if isinstance(data, dict) and data.get("figure") is True:
        return str(data.get("what") or "a figure")[:60]
    return None


def trim_bands(path: str) -> Optional[str]:
    """Crop plain bands off a panel picture's edges (round 8: the picture model drew a square scene with blank paper
    above and below inside a tall picture, which left bare bands in the panel). A band is a run of edge rows (or
    columns) of one flat colour covering at least 4 % of the picture; the picture is then cropped to the scene and
    the page's cover fit fills the panel. Returns the cropped file, or None when there are no bands."""
    import numpy as np
    from PIL import Image
    im = Image.open(path).convert("RGB")
    a = np.asarray(im, np.float32)
    H, W = a.shape[:2]

    def run(lines, ref):
        n = 0
        for ln in lines:
            if ln.std(axis=0).max() < 7 and np.abs(ln.mean(axis=0) - ref).max() < 14:
                n += 1
            else:
                break
        return n
    top = run(a, a[0].mean(axis=0))
    bot = run(a[::-1], a[-1].mean(axis=0))
    left = run(a.transpose(1, 0, 2), a[:, 0].mean(axis=0))
    right = run(a.transpose(1, 0, 2)[::-1], a[:, -1].mean(axis=0))
    # a framed picture has matching bands on opposite edges; one flat edge alone is sky or ground, not a band
    same = lambda c1, c2: np.abs(c1 - c2).max() < 20
    t = b = l = r = 0
    if top >= 0.04 * H and bot >= 0.04 * H and same(a[0].mean(axis=0), a[-1].mean(axis=0)):
        t, b = top, bot
    if left >= 0.04 * W and right >= 0.04 * W and same(a[:, 0].mean(axis=0), a[:, -1].mean(axis=0)):
        l, r = left, right
    # a thin paper-coloured strip on one edge (round 11: post office panels 1-2), up to a tenth of the picture
    light = lambda c: c.min() > 185
    for name, n, lim, col in (("t", top, H, a[0].mean(axis=0)), ("b", bot, H, a[-1].mean(axis=0)),
                              ("l", left, W, a[:, 0].mean(axis=0)), ("r", right, W, a[:, -1].mean(axis=0))):
        if 0.008 * lim <= n <= 0.1 * lim and light(col):
            if name == "t" and not t: t = n
            if name == "b" and not b: b = n
            if name == "l" and not l: l = n
            if name == "r" and not r: r = n

    # a drawn frame line just inside a trimmed band goes too (round 11: post office panel 3's own frame)
    def frame(lines, start):
        k = 0
        while start + k < len(lines) and k < 0.025 * len(lines):
            ln = lines[start + k]
            if ln.mean() < 80 and ln.std(axis=0).max() < 40:
                k += 1
            else:
                break
        return k
    if t: t += frame(a, t)
    if b: b += frame(a[::-1], b)
    if l: l += frame(a.transpose(1, 0, 2), l)
    if r: r += frame(a.transpose(1, 0, 2)[::-1], r)
    if not (t or b or l or r) or H - t - b < 0.5 * H or W - l - r < 0.5 * W:
        return None
    out = Path(path).with_name(Path(path).stem + "_trim.png")
    im.crop((l, t, W - r, H - b)).save(out)
    return str(out)


def _height(path: str) -> int:
    from PIL import Image
    try:
        return Image.open(path).height
    except Exception:  # noqa: BLE001
        return 1000


FILL_MIN_PX = 16        # drawn words at least this tall where the page shows them are blended away


def panel_shown_px(p: dict, i: int) -> Optional[float]:
    """How many pixels tall panel i's picture is where it is shown (the page's panel box, which the picture fills;
    or the motion comic's frame)."""
    try:
        a, b = (int(x) for x in p["aspects"][i].split(":"))
        ar = a / b
        if p.get("motion") and not p.get("page"):
            fw, fh = studio.SIZES[MOTION_SIZE[p["motion_size"]]]
            return float(max(fh, fw / ar))
        pw, ph = COMIC_PAGE[p.get("layout_size") or "square"]
        c = p["cells"][i]
        return float(max(c["h"] * ph, c["w"] * pw / ar))
    except Exception:  # noqa: BLE001
        return None


SCENE_FILL = ("Only the scene's own background continues here: the same sky, trees, wall or ground as around it. "
              "Nothing new: no animals, people, faces, figures, balloons, signs, lights, moons or text.")


def pale_leftovers(path: str, boxes: list) -> list:
    """Pale blurred patches left where words were filled (boxes in pixels, as panel_check gives them): the patch
    around a box that stays much brighter than what is around it. -> [(mask, box as fractions, contrast)]."""
    import cv2
    import numpy as np
    from PIL import Image
    rgb = np.asarray(Image.open(path).convert("RGB"))
    H, W = rgb.shape[:2]
    L = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 3)
    out, seen = [], np.zeros((H, W), bool)
    for x0, y0, x1, y1 in boxes:
        x0, y0, x1, y1 = (max(0, int(v)) for v in (x0, y0, x1, y1))
        bw, bh = max(2, x1 - x0), max(2, y1 - y0)
        core = np.zeros((H, W), bool)
        core[y0:y1, x0:x1] = True
        if not core.any() or (core & seen).sum() > 0.5 * core.sum():
            continue
        ring = np.zeros((H, W), bool)
        ring[max(0, y0 - 2 * bh):min(H, y1 + 2 * bh), max(0, x0 - bw):min(W, x1 + bw)] = True
        ring &= ~cv2.dilate(core.astype(np.uint8), np.ones((bh | 1, int(bw * 0.3) | 1), np.uint8)).astype(bool)
        if not ring.any():
            continue
        inside, around = float(np.median(L[core])), float(np.percentile(L[ring], 40))
        c = inside - around
        if c < 30:
            continue
        pale = (L > around + 0.5 * c).astype(np.uint8)
        _n, lab = cv2.connectedComponents(pale, 8)
        ks = np.unique(lab[core & (pale > 0)])
        m = np.isin(lab, ks[ks > 0])
        if not m.any() or m.sum() > 0.15 * H * W:          # a sky or a lit wall, not a patch
            continue
        seen |= m
        ys, xs = np.nonzero(m)
        out.append((m, (xs.min() / W, ys.min() / H, xs.max() / W, ys.max() / H), round(c)))
    return out


def _pale_left(path: str, boxes: list) -> list:
    if not boxes:
        return []
    try:
        return pale_leftovers(path, boxes)
    except Exception as exc:  # noqa: BLE001
        S.log.warning("pale patch check skipped: %s", exc)
        return []


def _balloons_left(path: str, first_mask) -> list:
    if first_mask is None:                          # only where words or balloons were first found
        return []
    try:
        return balloon_shapes(path, first_mask)
    except Exception as exc:  # noqa: BLE001
        S.log.warning("balloon shape check skipped: %s", exc)
        return []


def _clean_text(client, jid: str, i: int, best: str, chk: dict, style: str, seed: int,
                shown_px: Optional[float] = None) -> tuple:
    """Paint over drawn words and balloons: a repaint, one with a bigger mask, one bigger again on a new seed; words
    still legible after that are covered with the surrounding colour, blended in. Returns (picture, check, note)."""
    if not _issues(chk):
        return best, chk, None
    start = _issues(chk)
    first_blank = chk.get("blank") or 0
    first_mask = chk.get("mask")
    first_boxes = list(chk.get("boxes") or [])
    how = "painted over"
    for k, grow in enumerate((0, max(8, int(0.02 * 1024)), max(20, int(0.05 * 1024)))):
        fixed = repair_panel(client, jid, i, best, chk, style, seed + 2500 + 97 * k, grow=grow)
        if not fixed:
            break
        after = panel_check(fixed)
        if _issues(after) < _issues(chk) or (_issues(after) == _issues(chk) and k == 0):
            Path(best).unlink(missing_ok=True)
            best, chk = fixed, after
        else:
            Path(fixed).unlink(missing_ok=True)
        if not _issues(chk):
            break
    # how tall the words will be on the page decides (round 12: words 1 % of the picture height were left, but the
    # tall narrow panel showed the picture 2100 px high, so they still read as letters)
    lim = (FILL_MIN_PX / shown_px) if shown_px else 0.015
    # words inside a drawn balloon aren't blended: the balloon goes as a whole (below); blending left an empty
    # balloon in round 13
    shapes = _balloons_left(best, first_mask)
    in_shape = lambda b: any(sm[int((b[1] + b[3]) / 2), int((b[0] + b[2]) / 2)] for sm, _ in shapes
                             if 0 <= int((b[1] + b[3]) / 2) < sm.shape[0] and 0 <= int((b[0] + b[2]) / 2) < sm.shape[1])
    big = [b for b in chk.get("boxes") or [] if (b[3] - b[1]) >= lim * _height(best) and not in_shape(b)]
    if chk["words"] and big:          # still legible at page size: blend it away (small ones aren't, and their fill
        filled = fill_words(best, dict(chk, boxes=big))          # left dark smudges in round 11)
        if filled:
            after = panel_check(filled)
            if len(after["words"]) < len(chk["words"]):
                Path(best).unlink(missing_ok=True)
                best, chk, how = filled, after, "painted over (the last words blended into the background)"
    # balloon shapes still there, blank or with blurred letters: repainted as a whole, outline and tail included
    shapes = _balloons_left(best, first_mask)
    if shapes:
        import numpy as np
        from scipy import ndimage
        m = np.zeros_like(shapes[0][0])
        for sm, _ in shapes:
            m |= sm
        m = ndimage.binary_dilation(m, iterations=max(8, int(0.025 * max(m.shape))))
        S.log.info("job %s panel %d: %d drawn balloon shape(s) left after the words were painted over: %s; "
                   "painting them out whole", jid, i + 1, len(shapes), [tuple(round(v, 2) for v in b) for _, b in shapes])
        fixed = repair_panel(client, jid, i, best, dict(chk, mask=m), style, seed + 2900, tag="b")
        if fixed:
            left = _balloons_left(fixed, first_mask)
            after = panel_check(fixed)
            if len(left) < len(shapes) and _issues(after) <= _issues(chk):
                Path(best).unlink(missing_ok=True)
                best, chk, shapes = fixed, after, left
                how = "painted over (drawn balloons removed whole)"
            else:
                Path(fixed).unlink(missing_ok=True)
        if shapes:
            chk = dict(chk, balloons=max(chk.get("balloons") or 0, len(shapes)))
    # pale blurred patches where words were (round 14: blended balloons left moon-like blobs, a grey patch on the
    # trees): repainted from the scene around them
    blobs = _pale_left(best, first_boxes)
    if blobs:
        import numpy as np
        from scipy import ndimage
        m = np.zeros_like(blobs[0][0])
        for bm, _b, _c in blobs:
            m |= bm
        m = ndimage.binary_dilation(m, iterations=max(6, int(0.015 * max(m.shape))))
        S.log.info("job %s panel %d: %d pale patch(es) left where words were: %s; repainting them from the scene",
                   jid, i + 1, len(blobs), [(tuple(round(v, 2) for v in b), c) for _m, b, c in blobs])
        fixed = repair_panel(client, jid, i, best, dict(chk, mask=m), style, seed + 2950, tag="p",
                             prompt=SCENE_FILL)
        if fixed:
            left = _pale_left(fixed, first_boxes)
            after = panel_check(fixed)
            if len(left) < len(blobs) and _issues(after) <= _issues(chk):
                Path(best).unlink(missing_ok=True)
                best, chk = fixed, after
                how += "; pale patches left by the fill repainted from the scene"
                blobs = left
            else:
                Path(fixed).unlink(missing_ok=True)
        if blobs:
            S.log.info("job %s panel %d: pale patch(es) still there: %s", jid, i + 1,
                       [tuple(round(v, 2) for v in b) for _m, b, _c in blobs])
            how += f"; {len(blobs)} pale patch(es) where words were may still show"
    if first_blank:
        how += f" ({first_blank} of them empty speech balloon{'s' if first_blank > 1 else ''})"
    if _issues(chk) < start:
        note = (f"panel {i + 1}: the picture model drew words or balloons in it; those areas were {how}"
                + ("" if not _issues(chk) else f", some remain ({', '.join(chk['words'][:3]) or 'a drawn balloon'})"))
    else:
        what = ", ".join(chk["words"][:3]) or f"{chk['balloons']} drawn balloon(s)"
        note = (f"panel {i + 1}: the picture still has drawn words or balloons in it ({what}) after three tries and "
                "the repaints; run again to redraw")
    return best, chk, note


def gen_panel(client, jid: str, i: int, panel: dict, chars: dict, style: str, aspect: str, seed: int, dest: Path,
              check_text: bool = True, enhance: bool = False, look_out: Optional[dict] = None,
              shown_px: Optional[float] = None) -> Optional[str]:
    """Draw one panel picture. With check_text, a picture with drawn words or balloons is drawn again (a stricter
    wordless prompt, then a new seed); if the best one still has some, just those areas are painted over. Then the
    cast is checked (vision LLM): a character drawn twice gets one redraw with a stricter count, and the picture with
    fewer extra characters is kept. look_out[i] gets the check (counts and where each head is) for the lettering."""
    if dest.is_file():
        return str(dest)
    style, gone = art_style(style)
    if gone and jid not in _STYLE_NOTED:
        _STYLE_NOTED.add(jid)
        _PANEL_TEXT.setdefault(jid, []).append(
            "the style's \"" + ", ".join(gone) + "\" was left out of the picture prompts: the bubbles are lettered on "
            "the page, and asked for in the picture the model draws empty balloons")
    names = speaking_order(panel, panel_characters(panel, chars))
    snote = None
    fig = unnamed_figure(panel.get("scene", ""), names, chars) if check_text else None
    if fig:                           # "a black shape dives in" was the bat (round 17: it was drawn as the owl)
        who, phrase, new_scene = fig
        panel = dict(panel, scene=new_scene)
        names = speaking_order(panel, panel_characters(panel, chars))
        _PANEL_TEXT.setdefault(jid, []).append(f"panel {i + 1}: \"{phrase}\" in the scene was taken to be the {who}, "
                                               f"so it is drawn as the {who}")
    refs = [n for n in names if chars[n].get("image")][:4]
    twice = mentioned_twice(panel.get("scene", ""), names, chars) if check_text else []
    if twice:                         # "the bat dives ... the bat over the fire" draws two bats (round 8)
        new_scene = one_place_scene(panel["scene"], names, chars, twice)
        if new_scene:
            snote = (f"panel {i + 1}: the scene described the {' and the '.join(twice)} more than once; it was "
                     f"rewritten so each character appears once (\"{_clip(new_scene)}\")")
            panel = dict(panel, scene=new_scene)
    tries = [(False, 0), (True, 500), (True, 1500)] if check_text else [(False, 0)]
    best, best_chk = None, None
    for k, (strong, ds) in enumerate(tries):
        prompt = panel_prompt(panel, chars, names, style, refs, strong=strong)
        tmp = dest.with_name(f"{dest.stem}_{'abc'[k]}{dest.suffix}")
        got = _draw_panel(client, jid, i, prompt, refs, chars, aspect, seed + ds, tmp, enhance)
        if not got:
            continue
        chk = panel_check(got) if check_text else {"words": [], "boxes": [], "balloons": 0, "mask": None}
        if best is None or _issues(chk) < _issues(best_chk):
            if best:
                Path(best).unlink(missing_ok=True)
            best, best_chk = got, chk
        else:
            Path(got).unlink(missing_ok=True)
        if not _issues(chk):
            break
        S.log.info("job %s panel %d: drawn words %s, %d drawn balloon(s); drawing it again", jid, i + 1,
                   chk["words"][:4], chk["balloons"])
    if not best:
        return None
    note = None
    trimmed = trim_bands(best) if check_text else None
    if trimmed:
        Path(best).unlink(missing_ok=True)
        best, best_chk = trimmed, panel_check(trimmed)
        _PANEL_TEXT.setdefault(jid, []).append(f"panel {i + 1}: the picture had blank bands at its edges; they were "
                                               "cropped off so it fills the panel")
    if check_text:
        S._update(jid, progress=f"panel {i + 1}: checking the picture for drawn words and the cast") if _issues(best_chk) else None
        best, best_chk, note = _clean_text(client, jid, i, best, best_chk, style, seed, shown_px)
    scene = panel.get("scene", "")
    look = look_cast(best, names, chars, scene) if check_text else None
    if check_text and names and look is None and S._llm_ready() and S.PROMPT_LLM_VISION:
        _VISION_MISS.setdefault(jid, []).append((i, _LOOK_ERR.get(best, "no answer")))
    dups, others = _extras(look), _others(look)
    dnote = None
    if dups or others:
        # one redraw on a new seed with the stricter count, cleaned the same way; keep whichever has fewer extras
        what = ("a character was drawn twice" if dups else f"the picture has {others[0]['what']}, who isn't in the cast")
        S.log.info("job %s panel %d: %s (%s %s); drawing it again", jid, i + 1, what, dups, [o["what"] for o in others])
        S._update(jid, progress=f"panel {i + 1}: {what}; drawing the panel again (about 1-2 more minutes)")
        rp = panel
        if not snote and dups:
            new_scene = one_place_scene(scene, names, chars, list(dups))
            if new_scene:
                rp = dict(panel, scene=new_scene)
                names = speaking_order(rp, panel_characters(rp, chars))      # the figure named by the rewrite
                refs = [n for n in names if chars[n].get("image")][:4]
                snote = (f"panel {i + 1}: the scene was rewritten for the redraw so each character appears once "
                         f"(\"{_clip(new_scene)}\")")
        tmp = dest.with_name(f"{dest.stem}_d{dest.suffix}")
        got = _draw_panel(client, jid, i, panel_prompt(rp, chars, names, style, refs, strong=True, recount=dups or None,
                                                       no_others=bool(others)),
                          refs, chars, aspect, seed + 3000, tmp, enhance)
        kept = False
        if got:
            tg = trim_bands(got)
            if tg:
                Path(got).unlink(missing_ok=True)
                got = tg
            chk2 = panel_check(got)
            got, chk2, note2 = _clean_text(client, jid, i, got, chk2, style, seed + 3100, shown_px)
            look2 = look_cast(got, names, chars, scene)
            if look2 is not None:
                if (_surplus(look2), _issues(chk2)) < (_surplus(look), _issues(best_chk)):
                    Path(best).unlink(missing_ok=True)
                    best, best_chk, note, look, kept = got, chk2, note2, look2, True
            if not kept:
                Path(got).unlink(missing_ok=True)
        before = (_extras(look), [o["what"] for o in _others(look)])
        painted = False
        why_left = None
        tried: list = []              # what was tried after the redraw and why it didn't do it, for the note
        gone_how = "painted out after the redraw"
        if _surplus(look) and not ((look or {}).get("extra") or (look or {}).get("others")):
            tried.append("not painted out: the cast check gave no box for the extra copy")
        if _surplus(look) and ((look or {}).get("extra") or (look or {}).get("others")):
            # still there: paint the extra copies and the uncast figures out where the check boxed them, look again.
            # A second try grows the extra's box and keeps more room around the main heads (round 13: two tries'
            # worth of extras stayed and no note said why)
            S.log.info("job %s panel %d: kept %s; extra copies boxed at %s", jid, i + 1,
                       {n: [round(v, 2) for v in b] for n, b in (look.get("heads") or {}).items()},
                       [(e.get("name") or e.get("what"), [round(v, 2) for v in e["box"]])
                        for e in (look.get("extra") or []) + (look.get("others") or [])])
            S._update(jid, progress=f"panel {i + 1}: painting out what shouldn't be there")
            for attempt, (gr, hk) in enumerate(((0.22, 0.12), (0.35, 0.45))):
                fixed = paint_out_extras(client, jid, i, best, look, style, seed + 3300 + 41 * attempt, gr, hk)
                if not fixed:
                    why_left = _PAINT_SKIP.pop(best, None) or "the repaint didn't come back"
                    break
                look3 = look_cast(fixed, names, chars, scene)
                lost = [n for n in names if look3 is not None and look3["counts"].get(n, 1) < 1]
                after = panel_check(fixed) if look3 is not None and not lost and _surplus(look3) < _surplus(look) else None
                if after is not None and _issues(after) > _issues(best_chk):
                    fixed2, after2, _n = _clean_text(client, jid, i, fixed, after, style, seed + 3350, shown_px)
                    fixed, after = fixed2, after2
                if look3 is None:
                    why_left = "the cast check didn't answer after the paint-out"
                elif lost:
                    why_left = "painting it out also took the " + ", ".join(lost) + " away"
                elif _surplus(look3) >= _surplus(look):
                    why_left = ("the cast check still counted " + ", ".join(f"{n} x{c}" for n, c in _extras(look3).items())
                                + " after the paint-out") if _extras(look3) else "the paint-out didn't remove it"
                elif after is not None and _issues(after) > _issues(best_chk):
                    why_left = "the paint-out drew words or balloons in their place"
                else:
                    # the filled area is scenery, not a new creature (round 14 panel 3); one more fill if it isn't
                    pm = _PAINT_MASK.pop(best, None)
                    made = figure_in_fill(fixed, pm)
                    if made:
                        S.log.info("job %s panel %d: the paint-out drew %s; filling again", jid, i + 1, made)
                        again = repair_panel(client, jid, i, fixed, {"mask": pm}, style, seed + 3390 + attempt,
                                             prompt=SCENE_FILL, tag="y")
                        if again and not figure_in_fill(again, pm):
                            Path(fixed).unlink(missing_ok=True)
                            fixed, after = again, panel_check(again)
                        else:
                            if again:
                                Path(again).unlink(missing_ok=True)
                            why_left = f"the paint-out drew {made} in its place"
                            Path(fixed).unlink(missing_ok=True)
                            S.log.info("job %s panel %d: paint-out %d not kept: %s", jid, i + 1, attempt + 1, why_left)
                            continue
                    Path(best).unlink(missing_ok=True)
                    best, best_chk, look, painted = fixed, after, look3, True
                    _PAINT_SKIP.pop(best, None)
                    break
                Path(fixed).unlink(missing_ok=True)
                S.log.info("job %s panel %d: paint-out %d not kept: %s", jid, i + 1, attempt + 1, why_left)
                if not _surplus(look) or attempt == 1:
                    break
            if not painted:
                tried.append(f"not painted out: {why_left or 'the paint-out did not remove it'}")
            elif _surplus(look):
                tried.append("painted out in part: " + ", ".join(f"{n} x{c}" for n, c in _extras(look).items())
                             + " still counted")
        # still there (refused paint-out, a paint-out that removed only some, or no box at all): crop it off when it
        # sits at an edge, then draw the panel a third time. Every panel gets both steps (round 18: f02da5dd360f
        # panel 2 kept its second owl after a refused paint-out with no third drawing and no word about one)
        if _surplus(look):
            at_edge = _extra_at_edge(look)
            cut = crop_away_extras(best, look)
            if not cut:
                why_c = _CROP_WHY.pop(best, None) or "no crop leaves it out"
                S.log.info("job %s panel %d: not cropped: %s", jid, i + 1, why_c)
                if at_edge:
                    tried.append(f"not cropped: {why_c}")
            else:
                look4 = look_cast(cut, names, chars, scene)
                if (look4 is not None and _surplus(look4) < _surplus(look)
                        and all(look4["counts"].get(n, 1) >= 1 for n in names)):
                    Path(best).unlink(missing_ok=True)
                    best, best_chk, look = cut, panel_check(cut), look4
                    painted = not _surplus(look4)
                    gone_how = "cropped off at the panel's edge"
                    tried.append("cropped off at the edge" + ("" if painted else ", but more copies are left"))
                else:
                    Path(cut).unlink(missing_ok=True)
                    S.log.info("job %s panel %d: cropping the extra off didn't fix the count", jid, i + 1)
                    tried.append("not cropped: the cast check still counted the extra after the crop")
        if _surplus(look):
            S._update(jid, progress=f"panel {i + 1}: drawing it a third time with one of each character")
            tmp3 = dest.with_name(f"{dest.stem}_t{dest.suffix}")
            got3 = _draw_panel(client, jid, i, panel_prompt(rp, chars, names, style, refs, strong=True,
                                                            recount=_extras(look) or None,
                                                            no_others=bool(_others(look))),
                               refs, chars, aspect, seed + 5000, tmp3, enhance)
            if got3:
                tg = trim_bands(got3)
                if tg:
                    Path(got3).unlink(missing_ok=True)
                    got3 = tg
                chk3 = panel_check(got3)
                got3, chk3, note3 = _clean_text(client, jid, i, got3, chk3, style, seed + 5100, shown_px)
                look5 = look_cast(got3, names, chars, scene)
                # strictly fewer extras (round 16: an equal count was taken as better, so the third drawing
                # replaced the panel with the same problem and no note said so)
                if (look5 is not None and _surplus(look5) < _surplus(look)
                        and _issues(chk3) <= _issues(best_chk) + 1
                        and all(look5["counts"].get(n, 1) >= 1 for n in names)):
                    Path(best).unlink(missing_ok=True)
                    best, best_chk, note, look = got3, chk3, note3, look5
                    painted = not _surplus(look5)
                    gone_how = "the panel was drawn a third time"
                    if not painted:
                        tried.append("a third drawing was kept with fewer copies, "
                                     + ", ".join(f"{n} x{c}" for n, c in _extras(look5).items()) + " still counted")
                else:
                    Path(got3).unlink(missing_ok=True)
                    S.log.info("job %s panel %d: third drawing not kept (extras %s, words or balloons %d)", jid,
                               i + 1, _extras(look5) if look5 else "no answer", _issues(chk3))
                    tried.append("a third drawing had it too" if look5 is not None and _surplus(look5) >= _surplus(look)
                                 else "a third drawing wasn't kept (" + ("the cast check didn't answer" if look5 is None
                                 else "it lost a character" if not all(look5["counts"].get(n, 1) >= 1 for n in names)
                                 else "it had more drawn words or balloons") + ")")
            else:
                tried.append("the third drawing failed")
        if painted:
            tried = []
        if tried:
            S.log.info("job %s panel %d: extras left after every step: %s", jid, i + 1, "; ".join(tried))
        left, left_o = _extras(look), [o["what"] for o in _others(look)]
        gone = [n for n in before[0] if n not in left] + [w for w in before[1] if w not in left_o]
        bits = []
        if left:
            bits.append("drawn more than once even after a redraw: " + ", ".join(f"{n} x{c}" for n, c in left.items())
                        + (f" ({'; '.join(tried)})" if tried else ""))
        if left_o:
            bits.append("a figure that isn't in the cast is still in the picture after a redraw: " + ", ".join(left_o)
                        + (f" ({'; '.join(tried)})" if tried and not left else ""))
        if bits:
            dnote = f"panel {i + 1}: " + "; ".join(bits)
        elif painted:
            what_gone = ", ".join(f"the extra {g}" if g in names else g for g in gone)
            dnote = (f"panel {i + 1}: {what_gone} cropped off at the panel's edge" if gone_how.startswith("cropped")
                     else f"panel {i + 1}: drawn a third time to get rid of {what_gone}" if "third" in gone_how
                     else f"panel {i + 1}: {gone_how}, as not in the cast or drawn twice: {what_gone}")
        elif kept:
            dnote = f"panel {i + 1}: {what}; the panel was drawn again and the new one is right"
    for n in (snote, note, dnote):
        if n:
            _PANEL_TEXT.setdefault(jid, []).append(n)
    if look_out is not None and look is not None:
        look_out[i] = dict(look, cast=list(names))
    Path(best).replace(dest)
    return str(dest)


def _draw_panel(client, jid: str, i: int, prompt: str, refs: list, chars: dict, aspect: str, seed: int,
                dest: Path, enhance: bool = False) -> Optional[str]:
    for attempt in range(2):
        sd = int(seed) + 31 * i + attempt * 1000
        try:
            kp = {"prompt": prompt[:1800], "enhance": bool(enhance), "aspect": aspect, "megapixels": producer.SCENE_MEGAPIXELS,
                  "seed": sd}
            if refs:
                def make_graph():
                    up = {f"image{k}": S._comfy_upload(client, chars[n]["image"], f"mcp_{jid}_ref{k}{Path(chars[n]['image']).suffix.lower()}")
                          for k, n in enumerate(refs)}
                    return S.BUILDERS["klein_edit"](kp, f"mcp/{jid}/panel{i:02d}", up)
                entry = S._comfy_exec(client, jid, f"panel{i}_{dest.stem[-1]}{attempt}", make_graph)
            else:
                entry = S._comfy_exec(client, jid, f"panel{i}_{dest.stem[-1]}{attempt}",
                                      lambda: S.BUILDERS["klein_t2i"](kp, f"mcp/{jid}/panel{i:02d}", {}))
            if S._outputs(entry, "images") and (S._get(jid) or {}).get("tool") == "create_short_film":
                # 5.63.0: a film's keyframe (a clip of 8-14 minutes is animated from it): at the best level the
                # judge's pick of several, shown the character references (server.keyframe_best). Comic panels: as before
                def graph_for(sd, kp=kp):
                    kq = dict(kp, seed=sd)
                    if not refs:
                        return S.BUILDERS["klein_t2i"](kq, f"mcp/{jid}/panel{i:02d}", {})
                    up = {f"image{k}": S._comfy_upload(client, chars[n]["image"], f"mcp_{jid}_ref{k}{Path(chars[n]['image']).suffix.lower()}")
                          for k, n in enumerate(refs)}
                    return S.BUILDERS["klein_edit"](kq, f"mcp/{jid}/panel{i:02d}", up)
                entry = S.keyframe_best(client, jid, f"panel{i}_{dest.stem[-1]}{attempt}", entry, graph_for, sd, prompt,
                                        refs=[chars[n]["image"] for n in refs], edit=bool(refs))
            images = S._outputs(entry, "images")
            if images:
                S._take(images[0], dest)
                return str(dest)
        except S.JobCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            S.log.warning("job %s panel %d attempt %d failed: %s", jid, i + 1, attempt + 1, exc)
            _PANEL_ERR[jid] = str(exc)[:300]
    return None


_PANEL_TEXT: dict = {}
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
    fixes: dict = {}
    batches = [b1, b2]

    def queue_retakes():
        # a take that left out scripted words is made once more on another seed (round 13: the film's "Look! It
        # leads to treasure!" came out without "Look!"); a designed voice's first take is that voice, so it stays
        again = [i for i in range(len(lines)) if producer.missing_matters(fixes.get(i))
                 and (cast[lines[i]["who"]].get("path") or first.get(lines[i]["who"]) != i)]
        if again:
            batches.append(again)
    b = -1
    while b + 1 < len(batches):
        b += 1
        idx = batches[b]
        retake = b >= 2
        if not idx:
            if b == 1:
                queue_retakes()
            continue
        glines, inputs = [], {}
        for i in idx:
            ln, v = lines[i], cast[lines[i]["who"]]
            line = {"text": ln["text"], "style": producer.plain_voice(ln.get("style") or v.get("style"))}
            if v.get("path"):
                line.update(voice_key=v["voice_key"], transcript=None if line["style"] else v.get("transcript"))
                inputs[v["voice_key"]] = v["path"]
            elif b >= 1:
                f = first[ln["who"]]
                key = "take_" + re.sub(r"\W+", "_", ln["who"]).strip("_").lower()
                line.update(voice_key=key, transcript=None if line["style"] else lines[f]["text"])
                inputs[key] = producer.clone_reference(result[f]["path"])
            else:
                line["description"] = producer.plain_voice(v.get("description")) or producer.DEFAULT_NARRATOR
            glines.append(line)
        params = dict(common, lines=glines, seed=int(seed) + b * 100 + (900 if retake else 0), inputs=inputs)
        producer._progress(jid)(f"voices: {len(idx)} line(s)" + (" (each character's first line)" if b == 0 and b2 else
                                                                 " again (a take left out scripted words)" if retake else ""))

        def make_graph(params=params, inputs=inputs, b=b):
            names = {k: S._comfy_upload(client, v, f"mcp_{jid}_{k}{Path(v).suffix.lower()}") for k, v in inputs.items()}
            return S.BUILDERS["speech"](params, f"mcp/{jid}/cast{b}", names)
        entry = S._comfy_exec(client, jid, f"cast{b}", make_graph)
        for k, i in enumerate(idx):
            out = (entry.get("outputs", {}).get(str(300 + k)) or {}).get("audio") or []
            if not out:
                raise RuntimeError(f"ComfyUI returned no audio for line {i + 1}")
            fl = parts / (f"line{i + 1:02d}_retake.flac" if retake else f"line{i + 1:02d}.flac")
            producer.take_line(out[0], fl)
            if not retake:
                fixes[i] = producer.tidy_spoken_line(fl, lines[i]["text"], parts)
                producer.record_line(prod, i + 1, fixes[i])
            else:
                fixes[i], kept = producer.keep_better_take(parts / f"line{i + 1:02d}.flac", fl, lines[i]["text"], parts,
                                                           fixes[i])
                producer.record_line(prod, i + 1, fixes[i], kept)
                fl = parts / f"line{i + 1:02d}.flac"
            result[i] = {"path": str(fl), "dur": round(float(S._probe(fl).get("duration") or 0), 3)}
        if b == 1:
            queue_retakes()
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
    if p.get("title_auto") and not p.get("title"):
        # no title given (round 9's bookshop page had none): a short one from the script, or the space goes back
        t = comic_title(p)
        if t:
            p["title"] = t
            prod.setdefault("text_notes_pre", []).append(f"no title was given; the page is titled \"{t}\" from the script")
        else:
            pw, ph = COMIC_PAGE[p.get("layout_size") or "square"]
            cells, ty, th = comic_cells(len(p["panels"]), pw, ph, False, None)
            p.update(cells=cells, title_y=ty, title_h=th)
            if not p.get("motion"):
                p["aspects"] = [nearest_aspect(c["w"] * pw / (c["h"] * ph)) for c in cells]
        p.pop("title_auto", None)
        S._update(jid, params=p)
        _save_prod(jid, prod)
    try:
        # a reference portrait for each character without a picture, so every panel draws the same fox from it
        # (round 10: without a cast check the pictures drifted to dogs and raccoons). The panels then use them.
        if p.get("character_refs", True):
            import story
            refs = prod.setdefault("refs", {})
            cast = [n for n in p["characters"] if any(n in panel_characters(pn, p["characters"]) for pn in p["panels"])]
            for k, n in enumerate(cast):
                c = p["characters"][n]
                if c.get("image") or refs.get(n) is not None:
                    continue
                prog(f"character reference: {n}")
                dest = parts / f"character_{story.character_key(n)}.png"
                prompt = (f"Character reference portrait of {n}: {c.get('description') or n}. One character only, full "
                          f"body and face clearly visible, neutral pose, plain light grey background, in this style: "
                          f"{art_style(p['style'])[0]}" + producer.NO_TEXT)
                refs[n] = producer.gen_image(client, jid, f"ref_{story.character_key(n)}", prompt, "3:4",
                                             p["seed"] + 900 + k, dest, megapixels=1.0) or ""
                _save_prod(jid, prod)
            for n, path in refs.items():
                if path and n in p["characters"] and Path(path).is_file():
                    p["characters"][n]["image"] = path
        imgs = prod.setdefault("images", {})
        looks = prod.setdefault("looks", {})
        got_look: dict = {}
        for i, panel in enumerate(p["panels"]):
            if imgs.get(str(i)) and Path(imgs[str(i)]).is_file():
                continue
            prog(f"drawing panel {i + 1} of {len(p['panels'])}")
            imgs[str(i)] = gen_panel(client, jid, i, panel, p["characters"], p["style"], p["aspects"][i], p["seed"],
                                     parts / f"panel{i + 1:02d}.png", look_out=got_look,
                                     shown_px=panel_shown_px(p, i)) or ""
            if i in got_look:
                looks[str(i)] = got_look[i]
            _save_prod(jid, prod)
        if not any(imgs.get(str(i)) for i in range(len(p["panels"]))):
            # not one picture: most often the card was still busy (another service had just stopped); wait for
            # it once and try again, and if that fails too, fail the job rather than deliver blank panels
            S._wait_vram(client)
            for i, panel in enumerate(p["panels"]):
                prog(f"drawing panel {i + 1} of {len(p['panels'])} (second round)")
                imgs[str(i)] = gen_panel(client, jid, i, panel, p["characters"], p["style"], p["aspects"][i],
                                         p["seed"] + 7, parts / f"panel{i + 1:02d}.png", look_out=got_look,
                                         shown_px=panel_shown_px(p, i)) or ""
                if i in got_look:
                    looks[str(i)] = got_look[i]
                _save_prod(jid, prod)
            if not any(imgs.get(str(i)) for i in range(len(p["panels"]))):
                why = _PANEL_ERR.pop(jid, "")
                raise RuntimeError(f"none of the {len(p['panels'])} panel pictures could be drawn"
                                   + (f" (last error: {why})" if why else "") + "; nothing was assembled")
        _PANEL_ERR.pop(jid, None)
        # where the speakers are, for the bubble tails: panels drawn before a restart are looked at now
        for i, panel in enumerate(p["panels"]):
            if str(i) not in looks and imgs.get(str(i)) and Path(imgs[str(i)]).is_file():
                prog(f"finding the speakers in panel {i + 1}")
                lk = look_cast(imgs[str(i)], speaking_order(panel, panel_characters(panel, p["characters"])),
                               p["characters"], panel.get("scene", ""))
                if lk is not None:
                    looks[str(i)] = lk
                    _save_prod(jid, prod)
                    _VISION_MISS[jid] = [m for m in _VISION_MISS.get(jid, []) if m[0] != i]
        miss = _VISION_MISS.pop(jid, [])
        try:
            S.note_comic_vision(len(miss), len(p["panels"]), miss[0][1] if miss else "")
        except AttributeError:
            pass
        if miss:
            # round 9: the vision model didn't answer, and the page was lettered blind without anyone being told
            _PANEL_TEXT.setdefault(jid, []).append(
                "the picture check (the local vision model) didn't answer for panel(s) "
                + ", ".join(str(m[0] + 1) for m in miss) + f" ({miss[0][1]}): there the bubbles were placed without "
                "knowing where the characters are (tails to the panel's sides, faces not kept clear), and twice-drawn or "
                "extra figures weren't checked. media_status says whether the picture check is answering")
        if _PANEL_TEXT.get(jid):
            prod["text_notes"] = list(_PANEL_TEXT[jid])
            _save_prod(jid, prod)
        if p["motion"]:
            lines = comic_lines(p)
            if lines and p.get("voices", True):
                gen_cast(client, jid, lines, p["cast"], p["engine"], p["seed"], parts, prod)
            sfx = prod.setdefault("sfx", {})
            for i, panel in enumerate(p["panels"]):
                if panel.get("sound") and str(i) not in sfx:
                    prog(f"sound effect for panel {i + 1}")
                    dest = parts / f"sfx{i + 1:02d}.flac"
                    path, note = producer.gen_sfx(client, jid, f"sfx{i}", panel["sound"],
                                                  float(panel.get("sound_seconds") or 2.5), p["seed"] + 500 + i, dest,
                                                  f"panel {i + 1}", names=list(p.get("characters") or {}))
                    sfx[str(i)] = path
                    if note:
                        prod.setdefault("text_notes_pre", []).append(note)
                    _save_prod(jid, prod)
            if p.get("music") not in (None, "", "none") and not prod.get("music") and not (p.get("inputs") or {}).get("music"):
                plan = motion_timing(p, comic_lines(p), prod.get("speech"))
                total = sum(x["length"] for x in plan)
                prog("music bed")
                prod["music"] = producer.gen_music(client, jid, producer._music_prompt(p["music"], "funny playful"),
                                                   total, p["seed"] + 7, parts / "music.flac",
                                                   notes=prod.setdefault("music_notes", []),
                                                   report=prod.setdefault("sound_report", {}).setdefault("music", {})) or ""
                _save_prod(jid, prod)
    finally:
        S._comfy_free(client)
    producer._hand_to_cpu(jid)


def crop_window(ar: float, box_ar: float, focus: Optional[list] = None) -> tuple:
    """The part of a picture (aspect ar) a panel box (aspect box_ar) shows when the picture fills it, as fractions of
    the picture (x0, y0, x1, y1), centred on focus (fractions of the picture) as far as the edges allow."""
    fx, fy = (focus or [0.5, 0.5])[:2]
    if ar > box_ar:                              # wider picture: a vertical strip shows
        vw = box_ar / ar
        x0 = min(max(fx - vw / 2, 0.0), 1.0 - vw)
        return (x0, 0.0, x0 + vw, 1.0)
    vh = ar / box_ar
    y0 = min(max(fy - vh / 2, 0.0), 1.0 - vh)
    return (0.0, y0, 1.0, y0 + vh)


def speaker_focus(panel: dict, heads: dict, ar: Optional[float] = None, box_ar: Optional[float] = None) -> Optional[list]:
    """Where a crop should centre: the middle of the speakers' heads (round 12: a narrow panel cut the speaking
    badger to a sliver because the crop was centred on the picture), else of everyone's heads. When the speakers
    are further apart than the panel shows, the first speaker."""
    who = [b.get("who") for b in panel.get("bubbles") or [] if b.get("who") in heads]
    boxes = [heads[w] for w in dict.fromkeys(who)] or list(heads.values())
    if not boxes:
        return None
    if ar and box_ar and len(boxes) > 1:
        vw, vh = (box_ar / ar, 1.0) if ar > box_ar else (1.0, ar / box_ar)
        if (max(b[2] for b in boxes) - min(b[0] for b in boxes) > vw * 0.95
                or max(b[3] for b in boxes) - min(b[1] for b in boxes) > vh * 0.95):
            boxes = boxes[:1]
    x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    return [round((x0 + x1) / 2, 4), round((y0 + y1) / 2 + 0.08, 4)]     # a little below the heads: bodies show


def crop_notes(p: dict, looks: dict, ars: dict, box_ars: dict) -> list[str]:
    """A note for each speaker whose head the panel's crop leaves out."""
    out = []
    for i, panel in enumerate(p["panels"]):
        heads = (looks.get(str(i)) or {}).get("heads") or {}
        if not heads or not ars.get(i) or not box_ars.get(i):
            continue
        x0, y0, x1, y1 = crop_window(ars[i], box_ars[i], speaker_focus(panel, heads, ars[i], box_ars[i]))
        for w in dict.fromkeys(b.get("who") for b in panel.get("bubbles") or []):
            hb = heads.get(w or "")
            if not hb:
                continue
            cx, cy = (hb[0] + hb[2]) / 2, (hb[1] + hb[3]) / 2
            if not (x0 <= cx <= x1 and y0 <= cy <= y1):
                out.append(f"panel {i + 1}: the {w} is outside the cropped panel (its picture is wider than the panel "
                           "box); its bubble points to the panel's edge. A page with rows instead of tall columns "
                           "keeps the cast in frame")
    return out


def _panel_spec(p: dict, i: int, image: Optional[str], plan: Optional[dict] = None, look: Optional[dict] = None,
                ar: Optional[float] = None, box_ar: Optional[float] = None) -> dict:
    """One panel for the renderer. With the cast check of the finished picture (look), each bubble's tail goes to
    where its speaker's head actually is (head box as fractions of the picture; the page works out where that lands
    in the cropped panel), and the bubbles keep off the faces."""
    panel = p["panels"][i]
    heads = (look or {}).get("heads") or {}
    bubbles = []
    for k, b in enumerate(panel.get("bubbles") or []):
        bb = {"text": b["text"], "kind": b.get("kind") or "speech", "at": b.get("at") or ""}
        hb = heads.get(b.get("who") or "")
        if hb:
            bb["head"] = hb
            bb["at"] = ""                       # the side follows the speaker, not a guess made before the picture
        else:
            for key in ("x", "y"):
                if b.get(key) is not None:
                    bb[key] = b[key]
        if plan:
            bb["t"] = plan["bubbles"][k]
        bubbles.append(bb)
    out = {"image": image, "caption": panel.get("caption"), "sfx": panel.get("sfx"), "sfx_at": panel.get("sfx_at"),
           "bubbles": bubbles, "faces": list(heads.values()),
           "hide": [e["box"] for e in (look or {}).get("extra") or [] if e.get("box")]}
    focus = speaker_focus(panel, heads, ar, box_ar)
    if focus:
        out["focus"] = focus
    if ar:
        out["ar"] = round(float(ar), 4)
    if plan:
        out.update(caption_t=plan["caption_t"], sfx_t=plan["sfx_t"])
    return out


def speaker_notes(p: dict, looks: dict) -> list[str]:
    """A note for each speaker the cast check couldn't find in its panel (its bubble keeps the default side)."""
    out = []
    for i, panel in enumerate(p["panels"]):
        lk = looks.get(str(i))
        if lk is None or lk.get("heads") is None:
            continue
        miss = []
        for b in panel.get("bubbles") or []:
            w = b.get("who")
            if w and w in p["characters"] and w not in (lk.get("heads") or {}) and w not in miss:
                miss.append(w)
        counts = lk.get("counts") or {}
        for w in miss:
            out.append((f"panel {i + 1}: the {w} is missing from the picture" if counts.get(w, 0) < 1 else
                        f"panel {i + 1}: couldn't find the {w} in the picture")
                       + "; its bubble's tail points to an empty part of the picture, away from the other characters")
        # in the panel's cast (named in the scene, or the scene's unnamed figure) but not drawn (round 17: the bat
        # of "a black shape dives in" was drawn as a second owl, and no note said the bat was missing)
        for w in lk.get("cast") or []:
            if w not in miss and w in p["characters"] and w in counts and counts.get(w, 0) < 1:
                out.append(f"panel {i + 1}: the {w} is missing from the picture")
    return out


def hidden_extras(looks: dict, bubbles: list) -> dict:
    """{panel index: names} of the extra copies that the lettering covers (each extra box at least 90 % under the
    bubbles), from the page's bubble boxes in picture fractions."""
    out = {}
    for rec in bubbles or []:
        i = rec.get("panel", 0) - 1
        lk = looks.get(str(i)) or {}
        rects = rec.get("rects") or []
        by = {}
        for e in lk.get("extra") or []:
            l, t, r, b = e["box"]
            pts = [(l + (r - l) * (a + 0.5) / 10, t + (b - t) * (c + 0.5) / 10) for a in range(10) for c in range(10)]
            inside = sum(any(R[0] <= x <= R[2] and R[1] <= y <= R[3] for R in rects) for x, y in pts) / len(pts)
            by.setdefault(e.get("name"), []).append(inside >= 0.9)
        hid = [n for n, v in by.items() if n and v and all(v)]
        if hid:
            out[i] = hid
    return out


def retell_hidden(notes: list, hidden: dict) -> list:
    """A "drawn more than once" note whose extras the lettering covers says so instead (round 17: "Bat x2" for an
    extra bat box fully under the "Same time tomorrow" bubble, with one bat on the page)."""
    out = []
    for n in notes:
        m = re.match(r"panel (\d+): drawn more than once even after a redraw: ([^(;]+?)(?: \(.*\))?(;[^()]*)?$", n)
        if m and int(m.group(1)) - 1 in hidden:
            names = [x.split(" x")[0] for x in m.group(2).split(", ")]
            if names and all(x in hidden[int(m.group(1)) - 1] for x in names):
                n = (f"panel {m.group(1)}: the extra {' and the extra '.join(names)} the picture model drew is hidden "
                     f"under a bubble" + (m.group(3) or ""))
        out.append(n)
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
    _PANEL_TEXT.pop(jid, None)
    notes += [n for n in (prod.get("text_notes_pre") or []) + (prod.get("text_notes") or []) if n not in notes]
    if p.get("layout_note"):
        notes.append(p["layout_note"])
    if p.get("sfx_from_speakers"):
        notes.append("a sound given as a speaker's line was lettered as the panel's sound effect instead: "
                     + "; ".join(p["sfx_from_speakers"]))
    if p.get("cast_from_speakers"):
        notes.append("no characters were given, so the cast was taken from the speakers: "
                     + ", ".join(p["cast_from_speakers"]) + " (looks guessed from the names and scenes)")
    made = [n for n, v in (prod.get("refs") or {}).items() if v]
    if made:
        notes.append(f"character references made for: {', '.join(made)} (in the _parts folder; every panel was drawn "
                     "from them; save the ones you like as characters in the console to reuse them)")
    local, ars = {}, {}
    looks = prod.get("looks") or {}
    notes += [n for n in speaker_notes(p, looks) if n not in notes]
    for i in range(len(p["panels"])):                      # the page loads pictures from its own folder
        if imgs.get(str(i)):
            dst = work / f"panel{i:02d}{Path(imgs[str(i)]).suffix}"
            shutil.copyfile(imgs[str(i)], dst)
            local[i] = dst.name
            try:
                from PIL import Image
                with Image.open(dst) as im:
                    ars[i] = im.width / im.height
            except Exception:  # noqa: BLE001
                pass
    renderer = studio.Renderer()
    main = None
    try:
        dest = S._dest(job["library"], "image")
        base = f"{job['name']}_{jid[:8]}"
        if p["page"]:
            prog("lettering the page")
            w, h = COMIC_PAGE[p["layout_size"]]
            box_ars = {i: c["w"] * w / (c["h"] * h) for i, c in enumerate(p["cells"])}
            spec = {"template": "comic", "w": w, "h": h, "cells": p["cells"], "title": p.get("title"),
                    "title_y": p.get("title_y"), "title_h": p.get("title_h"), "accent": p.get("accent") or "#e8402a",
                    "panels": [_panel_spec(p, i, local.get(i), None, looks.get(str(i)), ars.get(i), box_ars.get(i))
                               for i in range(len(p["panels"]))]}
            notes += [n for n in crop_notes(p, looks, ars, box_ars) if n not in notes]
            png = dest / f"{base}.png"
            renderer.still(spec, work, png)
            notes += [n for n in getattr(renderer, "last_notes", []) if n not in notes]
            notes = retell_hidden(notes, hidden_extras(looks, getattr(renderer, "last_bubbles", [])))
            tails = getattr(renderer, "last_tails", [])
            S.log.info("job %s tails (tip against the speaker's head box, gap as a share of the panel): %s", jid, tails)
            far = [t for t in tails if t.get("gap", 0) > 0.06]
            if far:
                notes.append("tails that end short of their speaker: " + ", ".join(
                    f"panel {t['panel']} bubble {t['bubble']}" for t in far))
            hid = [t for t in tails if t.get("hidden")]
            if hid:
                notes.append("tails mostly hidden behind other bubbles (under half showing, or the tip covered): "
                             + ", ".join(f"panel {t['panel']} bubble {t['bubble']}" for t in hid))
            for t in getattr(renderer, "last_taillog", []):
                S.log.info("job %s tail re-check: panel %s bubble %s (%s, pass %s) failed on %s; %s; after: %s", jid,
                           t.get("panel"), t.get("bubble"), t.get("kind"), t.get("pass"), t.get("failed"),
                           "moved" if t.get("moved") else "not moved", t.get("after"))
            ext = [t for t in tails if t.get("crosses_extra")]
            if ext:
                notes.append("tails that end on or run across an extra copy of a character (no free place for the "
                             "bubble that avoids it): " + ", ".join(f"panel {t['panel']} bubble {t['bubble']}" for t in ext))
            body = [t for t in tails if t.get("crosses_body") and not t.get("crosses_extra")]
            if body:
                notes.append("tails that run across another character's body (no free place for the bubble that "
                             "avoids it): " + ", ".join(f"panel {t['panel']} bubble {t['bubble']}" for t in body))
            face = [t for t in tails if t.get("crosses_face")]
            if face:
                notes.append("tails that cross another character's face: " + ", ".join(
                    f"panel {t['panel']} bubble {t['bubble']}" for t in face))
            near = [t for t in tails if t.get("no_speaker") and t.get("near_other")]
            if near:
                notes.append("tails of bubbles whose speaker wasn't found that couldn't be kept a head's width from the "
                             "others: " + ", ".join(f"panel {t['panel']} bubble {t['bubble']}" for t in near))
            other = [t for t in tails if t.get("reads_other")]
            if other:
                notes.append("bubbles left on another character's body (no free room beside their own speaker; they may "
                             "read as that character's): " + ", ".join(f"panel {t['panel']} bubble {t['bubble']}" for t in other))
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
                # 5.63.0: _mezz: each panel's animation is a lossless work file of the motion comic's timeline
                spec = {"template": "comic", "w": fw, "h": fh, "single": True, "zoom": True, "duration": round(length, 3),
                        "accent": p.get("accent") or "#e8402a", "page": "#111", "_mezz": True,
                        "panels": [_panel_spec(p, i, local.get(i), pl, looks.get(str(i)), ars.get(i), fw / fh)]}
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
            notes += producer.sound_note(prod, p.get("music") not in (None, "", "none"))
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
  method: as in generate_parody_song ("auto" sings in two stages when the voice clip is speech).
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
  (e.g. [1, 2]), motion_size: vertical | landscape | square, voices, narrate_captions, music, transition, title
  (left out: one is made from the script; "" for none), accent, character_refs (default true: a reference portrait
  for each character without a picture, and every panel drawn from them). Original characters, or people who agreed
  to appear."""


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
        method: Literal["auto", "direct", "two_stage"] = "auto",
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
                                 word_check=word_check, method=method, seed=seed, name=nm)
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
        broll = None
        if shots:
            S._check_shots(shots, est + 1.5)
        elif not concept:
            words = re.sub(r"^\s*\d+\s*:\s*", "", lyrics or "", flags=re.M)
            words = re.sub(r"[^\w\s',-]", " ", words).lower()     # no quotes or shouting: Klein would letter them
            # 5.51: the topic goes to the b-roll only; in the singer's own shots it made Klein draw a diptych (the
            # singer on one half, the lyric's cat on the other)
            concept = "fun, colourful parody music video, the singer performs to camera"
            broll = "a playful scene that acts out the lyrics: " + " ".join(words.split())[:300]
        video = {"singer_image": singer_image, "shots": shots, "concept": concept, "style": style,
                 **({"broll_concept": broll} if broll else {}),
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
        engine: Literal["voxcpm", "breeze", "ming", "drama"] = "voxcpm",
        music: str = "none",
        transition: Literal["slideleft", "slideright", "fade", "cut", "wipeleft", "circleopen"] = "slideleft",
        accent: str = "#e8402a",
        character_refs: bool = True,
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
            if isinstance(pn.get("characters"), str):          # "Fox, Owl" as one string
                pn = dict(pn, characters=[x for x in re.split(r"\s*(?:,|\band\b)\s*", pn["characters"]) if x.strip()])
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
                who = b.get("who") or b.get("speaker") or b.get("character") or ""
                if isinstance(who, (list, tuple)):              # ["Fox"]: the first name (a tail goes to one speaker)
                    who = next((str(x) for x in who if str(x).strip()), "")
                bb = {"text": text, "kind": kind, "who": str(who).strip()[:40] or None}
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
        # a "speaker" that is a thing making a sound, not in the cast (round 12: the shop bell said "TING-A-LING!",
        # and the cast step made a Bell character with guessed looks): its line becomes the panel's sound effect
        low = {k.lower(): k for k in chars}
        as_sfx = []
        for item in clean:
            keep = []
            for b in item.get("bubbles") or []:
                who = (b.get("who") or "").strip()
                if who and who.lower() not in low and sound_speaker(who, b["text"]):
                    if not item.get("sfx"):
                        item["sfx"] = re.sub(r"\s+", " ", b["text"]).strip()[:40]
                    item["characters"] = [c for c in item.get("characters") or [] if c.lower() != who.lower()]
                    as_sfx.append(f"{who}: \"{b['text']}\"")
                    continue
                keep.append(b)
            item["bubbles"] = keep
        # speakers and panel casts that aren't in characters (round 10: the chat model sent characters={} and only
        # named the speakers, so no panel had a cast: the picture model drew dogs and raccoons, and nothing could be
        # checked). Names match the cast without regard to case.
        added = []
        for item in clean:
            for b in item.get("bubbles") or []:
                if b.get("who"):
                    b["who"] = low.get(b["who"].lower(), b["who"])
            if item.get("characters"):
                item["characters"] = [low.get(x.lower(), x) for x in item["characters"]]
            for who in [b.get("who") for b in item.get("bubbles") or []] + list(item.get("characters") or []):
                if who and who.lower() not in low and not re.fullmatch(r"(?i)narrator|caption|sfx|sound|everyone|all", who):
                    name = who.title() if who.islower() else who
                    chars[name] = {"description": guess_description(name, [c["scene"] for c in clean])}
                    low[who.lower()] = name
                    added.append(name)
        for item in clean:                          # the speakers spelled as the cast is
            for b in item.get("bubbles") or []:
                if b.get("who"):
                    b["who"] = low.get(b["who"].lower(), b["who"])
            if item.get("characters"):
                item["characters"] = [low.get(x.lower(), x) for x in item["characters"]]
                # a cast member the scene names joins the panel's cast (round 11: "the bat's silhouette flies off
                # into the moon" in a panel cast without the bat came out as two bats, and nothing counted them)
                for n in chars:
                    if n not in item["characters"] and _names_in(item.get("scene", ""), n, chars):
                        item["characters"].append(n)
        page = output in ("page", "both")
        motion = output in ("motion", "both")
        params = {"panels": clean, "characters": {k: {kk: vv for kk, vv in v.items() if kk in ("description", "image")}
                                                   for k, v in chars.items()},
                  "style": S._check_text("style", style or "", 300, required=False)
                  or "bold comic book ink lines, flat bright colours, halftone shading",
                  "page": page, "motion": motion, "layout_size": page_size, "motion_size": motion_size,
                  "voices": bool(voices), "narrate_captions": bool(narrate_captions), "engine": engine,
                  "transition": transition, "accent": studio._hex(accent, "#e8402a"), "seed": S._seed(seed),
                  "character_refs": bool(character_refs)}
        if added:
            params["cast_from_speakers"] = added
        if as_sfx:
            params["sfx_from_speakers"] = as_sfx
        if title:
            params["title"] = S._check_text("title", title, 80)
        elif title is None and page and S._llm_ready():
            title = "(made from the story)"            # room for one; the job writes it (title="" means no title)
            params["title_auto"] = True
        pw, ph = COMIC_PAGE[page_size]
        if rows:
            if sum(int(r) for r in rows) != len(clean) or any(int(r) < 1 or int(r) > 4 for r in rows):
                raise ValueError("rows must add up to the number of panels, with 1-4 panels per row")
            rows = [int(r) for r in rows]
        cells, ty, th = comic_cells(len(clean), pw, ph, bool(title), rows)
        if rows:
            params["rows_asked"] = rows
            thin = [c for c in cells if not 0.5 <= c["w"] * pw / (c["h"] * ph) <= 3.2]
            if thin:
                # round 12: rows=[3] on a portrait page made three 1:4 columns; a shop scene cropped to a strip left
                # the speaking badger as a sliver at the edge
                auto = comic_rows(len(clean), pw, ph)
                cells, ty, th = comic_cells(len(clean), pw, ph, bool(title), auto)
                r = [c["w"] * pw / (c["h"] * ph) for c in thin]
                shape = (f"1:{1 / min(r):.0f} columns" if min(r) < 0.5 else f"{max(r):.0f}:1 strips")
                params["layout_note"] = (f"rows {rows} would make {shape} on a {page_size} page, too thin for a scene; "
                                         f"laid out as rows {auto} instead")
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
        reply = S.submit(tool="create_comic", workflow="comic", kind="image" if not motion else "video", library=library,
                         name=S.slug(name or params.get("title") or clean[0]["scene"][:40], "comic"), params=params,
                         model_label=gpu + " + studio",
                         eta=comic_eta(clean, chars) + (" plus voices and a few minutes of motion rendering" if motion else ""))
        odd = line_count_note(clean)
        extra = ""
        if added:
            extra += (f"\nNote: no characters were given, so the cast was taken from the speakers: {', '.join(added)} "
                      "(looks guessed from the names and scenes; pass characters with a description for a steadier look).")
        if odd:
            extra += f"\nNote for the user: {odd}"
        return reply + extra
