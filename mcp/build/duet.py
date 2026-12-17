"""make_duet_song (5.45.8): a two-singer song from one prompt.

The way the Sherry & Rodney song was made by hand on 5.45.6, as one job:
  1. MiniMax Music 3 sings the whole song with singer A's voice (the lyrics keep their section headers);
  2. analyze_song splits it (lead vocal, instrumental) and reads the melody;
  3. transcribe_media times every sung word (on the vocal stem);
  4. generate_parody_song mode="cover" re-sings the vocal in singer B's voice (SoulX-Singer), shifted by
     pitch_shift_b semitones (-12 for a male voice on a female song);
  5. the lyrics' section headers say who sings each part ("[Verse 2 - Male]", "[Chorus - Duet]", or the singers'
     names); the words are matched to the timed words to find where each part starts, and the two vocals are mixed
     over the instrumental with smooth (0.12 s) hand-overs, both at 0.8 on shared parts;
  6. the mix is set to -14 LUFS with a -1 dBTP ceiling (one gain, no compression).

Each step is a child job, so a restart resumes where it stopped.
"""
from __future__ import annotations

import difflib
import json
import logging
import re
from pathlib import Path
from typing import Literal, Optional

import numpy as np

log = logging.getLogger("media-mcp.duet")
S = None

HANDOVER = 0.12            # seconds of crossfade at each change of singer
BOTH_GAIN = 0.8            # each voice on a shared part
DUET_LUFS = -14.0
A_WORDS = {"female", "woman", "her", "she", "girl", "lady", "wife", "soprano", "alto"}
B_WORDS = {"male", "man", "him", "he", "guy", "husband", "baritone", "tenor", "bass"}
BOTH_WORDS = {"duet", "both", "together", "all", "harmony", "harmonies", "everyone", "group"}
_NUM = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven",
        "8": "eight", "9": "nine", "10": "ten", "11": "eleven", "12": "twelve", "13": "thirteen", "15": "fifteen",
        "20": "twenty", "30": "thirty", "40": "forty", "50": "fifty", "60": "sixty", "70": "seventy",
        "80": "eighty", "90": "ninety", "100": "hundred"}

DOC_DUET = """Make a DUET: one song sung by two different voices, each singing their own parts and both on shared parts.
MiniMax Music 3 writes and sings the song with singer A's voice, then singer B's parts are re-sung in voice_b
(SoulX-Singer) and the two vocals are mixed over the instrumental, switching at the section headers.
caption: the style, e.g. "upbeat country Christmas song, fiddle, steel guitar, warm female lead vocal".
lyrics: with section headers that say who sings each part, in square brackets: "[Verse 1 - Female]",
  "[Verse 2 - Male]", "[Chorus - Duet]" (or the singers' names: "[Verse 1 - Sherry]"). Headers with "duet", "both"
  or "together" are shared. A part with no singer in its header keeps the singer before it.
voice_b: singer B's voice, a registered voice name or an audio reference (5-30 s of one person; singing is best).
  a voice that is your own, of someone who agreed, or a generated/invented voice (voice_consent defaults to true).
singer_a / singer_b: "female" or "male" (who A and B are; A is the voice MiniMax sings in), and optional names
  name_a / name_b used in the headers.
pitch_shift_b: semitones for singer B (empty = -12 for female A to male B, +12 for male A to female B, else 0).
duration_seconds: 30-240 (default 150). Gives the duet (flac + mp3), each vocal on its own, the instrumental and
the parts with their times (parts_json). About 20-30 minutes."""


# ------------------------------------------------------------------ lyrics: parts and who sings them
def _tokens(text: str) -> list[str]:
    out = []
    for t in re.findall(r"[A-Za-z0-9']+", text.lower()):
        t = t.strip("'")
        if not t:
            continue
        t = _NUM.get(t, t)
        t = re.sub(r"ing$", "in", t)              # "turnin'" and "turning" are the same word
        out.append(t)
    return out


def _who(header: str, prev: str, name_a: Optional[str], name_b: Optional[str], a_is: str, b_is: str) -> str:
    words = set(re.findall(r"[a-z]+", header.lower()))
    a_set = (A_WORDS if a_is == "female" else B_WORDS) | ({name_a.lower()} if name_a else set())
    b_set = (B_WORDS if b_is == "male" else A_WORDS) | ({name_b.lower()} if name_b else set())
    if a_is == b_is:                               # two women or two men: only the names tell them apart
        a_set = {name_a.lower()} if name_a else set()
        b_set = {name_b.lower()} if name_b else set()
    if words & BOTH_WORDS or (words & a_set and words & b_set):
        return "both"
    if words & a_set:
        return "a"
    if words & b_set:
        return "b"
    return prev


def parse_parts(lyrics: str, name_a: Optional[str] = None, name_b: Optional[str] = None, a_is: str = "female",
                b_is: str = "male") -> list[dict]:
    """[{"header", "who": a|b|both, "text"}] for each section with words, in order."""
    parts, cur, who = [], None, "a"
    for raw in (lyrics or "").splitlines():
        line = raw.strip()
        m = re.fullmatch(r"\[([^\]]+)\]", line)
        if m:
            who = _who(m.group(1), who, name_a, name_b, a_is, b_is)
            cur = {"header": m.group(1), "who": who, "text": ""}
            parts.append(cur)
            continue
        if not line:
            continue
        if cur is None:
            cur = {"header": "", "who": who, "text": ""}
            parts.append(cur)
        cur["text"] += (" " if cur["text"] else "") + line
    return [p for p in parts if _tokens(p["text"])]


def align_parts(parts: list[dict], words: list[dict], duration: float) -> list[tuple[float, float, str]]:
    """(start, end, who) over the whole song. Each part's words are matched to the timed words (difflib); a part's
    start and end are its first and last matched word, moved out by the words before and after them that were not
    heard (at the song's own pace), and a part that was not heard at all gets the time between its neighbours, shared
    by word count. The change of singer is half way between one part's end and the next one's start. Neighbouring
    parts with the same singer are joined."""
    lt, owner, offs = [], [], []
    for k, p in enumerate(parts):
        for i, t in enumerate(_tokens(p["text"])):
            lt.append(t)
            owner.append(k)
            offs.append(i)
    sizes = [len(_tokens(p["text"])) for p in parts]
    ht, times = [], []
    for w in words:
        for t in _tokens(str(w.get("w") or w.get("word") or "")):
            ht.append(t)
            times.append((float(w.get("s", w.get("start", 0.0))), float(w.get("e", w.get("end", 0.0)))))
    hit: dict = {}                                 # part -> [(offset in part, start, end)]
    sm = difflib.SequenceMatcher(None, lt, ht, autojunk=False)
    for blk in sm.get_matching_blocks():
        for i in range(blk.size):
            k = owner[blk.a + i]
            s, e = times[blk.b + i]
            hit.setdefault(k, []).append((offs[blk.a + i], s, e))
    if not hit or not parts:
        return [(0.0, float(duration), parts[0]["who"] if parts else "a")]
    # the song's pace: seconds per word over the runs of matched words
    paces = []
    for k, h in hit.items():
        if len(h) >= 4:
            paces.append((h[-1][2] - h[0][1]) / max(1, h[-1][0] - h[0][0] + 1))
    pace = float(np.median(paces)) if paces else 0.4
    pace = min(max(pace, 0.2), 0.9)
    span: dict = {}
    for k, h in hit.items():
        span[k] = [max(0.0, h[0][1] - h[0][0] * pace), min(float(duration), h[-1][2] + (sizes[k] - 1 - h[-1][0]) * pace)]
    # unheard parts: the time between their heard neighbours, shared by word count
    k = 0
    n = len(parts)
    while k < n:
        if k in span:
            k += 1
            continue
        j = k
        while j < n and j not in span:
            j += 1
        lo = span[k - 1][1] if k > 0 else 0.0
        hi = span[j][0] if j < n else float(duration)
        tot = sum(sizes[k:j]) or 1
        t = lo
        for m in range(k, j):
            d = (hi - lo) * sizes[m] / tot
            span[m] = [t, t + d]
            t += d
        k = j
    # keep the order: a part never starts before the one before it
    for k in range(1, n):
        if span[k][0] < span[k - 1][0]:
            span[k][0] = span[k - 1][0]
        span[k][1] = max(span[k][1], span[k][0])
    cuts = [0.0]
    for k in range(n - 1):
        a_end, b_start = span[k][1], span[k + 1][0]
        cuts.append((a_end + b_start) / 2 if b_start > a_end else b_start)
    cuts.append(float(duration))
    out: list = []
    for k in range(n):
        s, e, who = cuts[k], cuts[k + 1], parts[k]["who"]
        if e <= s:
            continue
        if out and out[-1][2] == who:
            out[-1] = (out[-1][0], e, who)
        else:
            out.append((s, e, who))
    return [(round(a, 3), round(b, 3), w) for a, b, w in out]


# ------------------------------------------------------------------ the mix
def _load(path, sr: int):
    """Stereo float32 [2, n] at sr, decoded by ffmpeg (5.51: librosa is not in the media-mcp image)."""
    import subprocess
    pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels",
                         "-of", "csv=p=0", str(path)], capture_output=True, text=True, timeout=60)
    ch = 2 if (pr.stdout.strip() or "1").split(",")[0].strip() not in ("1",) else 1
    res = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", str(ch), "-ar", str(sr), "-f", "f32le", "-"],
                         capture_output=True, timeout=600)
    if res.returncode != 0 or not res.stdout:
        raise RuntimeError(f"could not read {Path(path).name}: " + res.stderr.decode(errors="ignore")[-200:])
    y = np.frombuffer(res.stdout, np.float32).reshape(-1, ch).T.astype(np.float64)
    return np.vstack([y, y]) if ch == 1 else y      # mono to both sides at full level (ffmpeg's upmix is -3 dB)


def _sung_rms(x) -> float:
    e = np.sqrt((x ** 2).mean(0))
    g = e > np.percentile(e, 70)
    return float(np.sqrt((x[:, g] ** 2).mean())) if g.any() else float(np.sqrt((x ** 2).mean()))


def mix_duet(instrumental, vocal_a, vocal_b, spans: list, out: Path, sr: int = 44100) -> dict:
    """The two vocals over the instrumental: singer B matched to A's sung level, each voice on its own parts, both
    at BOTH_GAIN on shared parts, HANDOVER s crossfades. Writes 24-bit WAV; returns the gains used."""
    inst, va, vb = _load(instrumental, sr), _load(vocal_a, sr), _load(vocal_b, sr)
    n = min(inst.shape[1], va.shape[1], vb.shape[1])
    inst, va, vb = inst[:, :n], va[:, :n], vb[:, :n]
    match = _sung_rms(va) / max(_sung_rms(vb), 1e-9)
    vb = vb * match
    t = np.arange(n) / sr
    ga, gb = np.zeros(n), np.zeros(n)
    for a, b, w in spans:
        m = (t >= a) & (t < b)
        ga[m] = {"a": 1.0, "b": 0.0, "both": BOTH_GAIN}[w]
        gb[m] = {"a": 0.0, "b": 1.0, "both": BOTH_GAIN}[w]
    k = max(1, int(HANDOVER * sr))
    win = np.hanning(2 * k + 1)
    win /= win.sum()
    ga, gb = np.convolve(ga, win, "same"), np.convolve(gb, win, "same")
    mix = inst + va * ga + vb * gb
    peak = float(np.abs(mix).max()) or 1.0
    mix = mix / peak * 0.89
    # 5.51: written through ffmpeg (24-bit WAV); soundfile is not in the media-mcp image ("No module named
    # 'soundfile'" failed every duet at the mixing step)
    import subprocess
    res = subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(sr), "-ac", "2", "-i", "-",
                          "-c:a", "pcm_s24le", str(out)], input=np.ascontiguousarray(mix.T, dtype=np.float32).tobytes(),
                         capture_output=True, timeout=600)
    if res.returncode != 0:
        raise RuntimeError("could not write the duet mix: " + res.stderr.decode(errors="ignore")[-300:])
    return {"b_level_db": round(20 * float(np.log10(max(match, 1e-9))), 1), "peak_before": round(peak, 3)}


# ------------------------------------------------------------------ the job
def _child(client, jid: str, prod: dict, key: str, tool: str, label: str, **kw) -> dict:
    job = S._get(jid)
    if not prod.get(key):
        spec = S.capture_job(tool, **kw)
        prod[key] = S.create_child(jid, spec)
        kids = list((S._get(jid) or {}).get("children") or [])
        S._update(jid, prod=prod, children=kids + [prod[key]])
    if (S._get(jid) or {}).get("status") == "cancelled":
        raise S.JobCancelled()
    S._update(jid, progress=label)
    del job
    return S.run_child(client, prod[key], label)


def _file(job: dict, *keys) -> Optional[Path]:
    for k in keys:
        url = (job.get("files") or {}).get(k)
        if url:
            p = S._url_to_path(url)
            if p and Path(p).is_file():
                return Path(p)
    return None


def run_duet(client, jid: str) -> None:
    job = S._get(jid)
    p = job["params"]
    if job["status"] != "running":
        S._update(jid, status="running", started=S.now())
    prod = dict(job.get("prod") or {})
    work = S.STATE_DIR / "work" / jid
    work.mkdir(parents=True, exist_ok=True)
    nm = job["name"]
    song = _child(client, jid, prod, "song", "generate_music", f"singing the song in singer A's voice (MiniMax)",
                  caption=p["caption"], lyrics=p["lyrics"], duration_seconds=p["duration"], engine="minimax",
                  library="personal", seed=p["seed"], name=f"{nm}_a")
    an = _child(client, jid, prod, "analysis", "analyze_song", "splitting the vocal and reading the melody",
                song=song["id"], name=f"{nm}_analysis")
    voc_key = "vocals_dry_flac" if (an.get("files") or {}).get("vocals_dry_flac") else "vocals_flac"
    tr = _child(client, jid, prod, "words", "transcribe_media", "timing every sung word",
                media=f"{an['id']}#{voc_key}", library="personal", language="en", name=f"{nm}_words")
    cover = _child(client, jid, prod, "b", "generate_parody_song", "re-singing the vocal in singer B's voice",
                   analysis=an["id"], voice=p["voice_b"], mode="cover", pitch_shift=p["pitch_shift_b"],
                   seed=p["seed"], name=f"{nm}_b")
    inst = _file(an, "instrumental_flac")
    va = _file(an, "vocals_flac", "vocals_dry_flac")
    vb = _file(cover, "vocal_only_flac")
    words_path = _file(tr, "words_json")
    if not (inst and va and vb and words_path):
        raise RuntimeError("a step left no file (instrumental, vocal A, vocal B or the word times)")
    words = json.loads(words_path.read_text()).get("words") or []
    parts = parse_parts(p["lyrics"], p.get("name_a"), p.get("name_b"), p["singer_a"], p["singer_b"])
    dur = float(S._probe(str(inst)).get("duration") or p["duration"])
    spans = align_parts(parts, words, dur)
    S._update(jid, progress="mixing the two voices")
    raw = work / "duet_raw.wav"
    info = mix_duet(inst, va, vb, spans, raw)
    gain = 0.0
    try:
        import engines27
        gain = engines27.level_gain(raw, DUET_LUFS, max_boost=12.0)
    except Exception as exc:  # noqa: BLE001
        log.info("duet %s: loudness gain not measured (%s)", jid, exc)
    dest = S._dest(job["library"], "music")
    base = f"{nm}_{jid[:8]}"
    flac = dest / f"{base}.flac"
    S._ffmpeg_ok("-i", str(raw), "-af", f"volume={gain}dB", "-c:a", "flac", "-sample_fmt", "s32", str(flac),
                 what="the duet FLAC")
    S._master_peak_safe(jid, flac)
    files = {"flac": S._url(flac)}
    mp3 = dest / f"{base}.mp3"
    try:
        S._ffmpeg_ok("-i", str(flac), "-c:a", "libmp3lame", "-b:a", "320k", str(mp3), what="the MP3 copy")
        files["mp3"] = S._url(mp3)
    except Exception:  # noqa: BLE001
        pass
    for key, src in (("vocal_a_flac", va), ("vocal_b_flac", vb), ("instrumental_flac", inst)):
        files[key] = S._url(src)
    pj = dest / f"{base}_parts.json"
    starts = [float(w.get("s", 0)) for w in words if str(w.get("w") or "").strip()]
    ends = [float(w.get("e", 0)) for w in words if str(w.get("w") or "").strip()]
    pj.write_text(json.dumps({"spans": [{"start": a, "end": b, "who": w} for a, b, w in spans],
                              "parts": parts, "sung": [round(min(starts), 2), round(max(ends), 2)] if starts else None},
                             indent=1))
    files["parts_json"] = S._url(pj)
    names = {"a": p.get("name_a") or f"singer A ({p['singer_a']})", "b": p.get("name_b") or f"singer B ({p['singer_b']})",
             "both": "both"}
    plan = "; ".join(f"{a:.1f}-{b:.1f} s {names[w]}" for a, b, w in spans)
    notes = [f"duet: MiniMax Music 3 sang the song, SoulX-Singer re-sang singer B's parts (pitch "
             f"{p['pitch_shift_b']:+d} semitones, level matched {info['b_level_db']:+.1f} dB), the vocals switch at the "
             f"section headers: {plan}",
             f"levelled to about {DUET_LUFS:g} LUFS (one gain of {gain:+g} dB), true peak at most -1 dBTP"]
    if len(spans) == 1:
        notes.append("the section headers could not be matched to the sung words, so one singer sings it all: check "
                     "the headers say who sings (Female / Male / Duet or the names)")
    levels = S._levels(flac)
    S._sidecar(flac, S._get(jid), levels=levels)
    S._update(jid, status="done", finished=S.now(), files=files, levels=levels, notes=notes, progress=None,
              duration=levels.get("duration"))


def register(server) -> None:
    global S
    S = server
    S.LOCAL_RUNNERS["duet"] = run_duet
    S.RUN_TIMEOUTS["duet"] = max(S.JOB_TIMEOUT, 3 * 3600)

    @S.mcp.tool(description=DOC_DUET + "\n" + S.LIBRARY_NOTE + "\nseed, name: optional.\n\n" + S.MEDIA_NOTE)
    def make_duet_song(caption: str, lyrics: str, voice_b: str, voice_consent: bool = True,
                       singer_a: Literal["female", "male"] = "female", singer_b: Literal["female", "male"] = "male",
                       name_a: Optional[str] = None, name_b: Optional[str] = None,
                       pitch_shift_b: Optional[int] = None, duration_seconds: float = 150,
                       library: str = "personal", seed: Optional[int] = None, name: Optional[str] = None) -> str:
        caption = S._check_text("caption", caption, 512)
        lyrics = S._check_text("lyrics", lyrics, 4096)
        if not voice_consent:
            raise ValueError("voice_b must be your own voice, someone who agreed, or a generated/invented voice: "
                             "say so with voice_consent=true")
        parts = parse_parts(lyrics, name_a, name_b, singer_a, singer_b)
        if not parts:
            raise ValueError("lyrics: no sung lines found")
        whos = {pp["who"] for pp in parts}
        if whos == {"a"}:
            raise ValueError("lyrics: no part is marked for singer B or for both. Put who sings in the section "
                             "headers, e.g. [Verse 2 - Male] and [Chorus - Duet]" + (f" (or {name_b})" if name_b else ""))
        if pitch_shift_b is None:
            pitch_shift_b = -12 if (singer_a, singer_b) == ("female", "male") else \
                12 if (singer_a, singer_b) == ("male", "female") else 0
        if not -24 <= int(pitch_shift_b) <= 24:
            raise ValueError("pitch_shift_b must be -24..24")
        if singer_a not in caption.lower():
            caption = f"{caption}, {singer_a} lead vocal"[:512]
        dur = round(S._check_range("duration_seconds", duration_seconds, 30, 240), 1)
        params = {"caption": caption, "lyrics": lyrics, "voice_b": voice_b, "singer_a": singer_a,
                  "singer_b": singer_b, "name_a": name_a, "name_b": name_b, "pitch_shift_b": int(pitch_shift_b),
                  "duration": dur, "seed": S._seed(seed)}
        return S.submit(tool="make_duet_song", workflow="duet", kind="duet", library=S._check_library(library),
                        name=S.slug(name or "duet", "duet"), params=params,
                        model_label="MiniMax Music 3 + SoulX-Singer", eta="about 20-30 minutes")
