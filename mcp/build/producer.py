"""
producer: script-to-video pipelines (v5.6). One call makes a finished, narrated video.

  create_explainer_video     topic (the local LLM writes the script and plans the scenes) or your own script / scenes
                             -> narration in a cloned or designed voice, animated infographics and AI pictures timed to
                             the voice, music bed ducked under it, word captions, 16:9 and/or 9:16, plus a thumbnail
  create_tutorial_video      screenshots or screen recordings + what to say per step -> narration, highlight boxes
                             (or "find this text on screen" with OCR), zoom-in on the part being explained, step
                             badges, captions

Each job runs in two parts. The GPU part (voice, pictures, music on ComfyUI) runs in the GPU queue; the job then
moves to the CPU editing lane for graphics, assembly and captions, so the GPU is free for the next job meanwhile.
Every finished step is remembered in the job, so a restart continues where it stopped.
"""
from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Literal, Optional

import studio

S = None  # the server module, set by register()

FORMATS = {"landscape": ["landscape"], "vertical": ["vertical"], "square": ["square"], "both": ["landscape", "vertical"]}
ASPECT_OF = {"landscape": "16:9", "vertical": "9:16", "square": "1:1"}
SCENE_TEMPLATES = ("title", "list", "steps", "stats", "chart", "timeline", "comparison", "quote", "text", "kinetic",
                   "code", "end_card")
CAPTION_STYLES = ("auto", "pop", "karaoke", "clean", "boxed", "none")
DEFAULT_NARRATOR = "a clear, friendly, confident narrator with a warm mid-range voice, natural pace, studio quality"
MUSIC_BY_TONE = [
    (r"fun|funny|comed|silly|playful", "playful quirky light background music, pizzicato and marimba, bouncy, no vocals"),
    (r"dramatic|epic|serious|documentary", "cinematic documentary background music, warm strings and soft piano, no vocals"),
    (r"calm|relax|gentle|soft", "calm ambient background music, soft piano and pads, no vocals"),
    (r"tech|futur|ai|code|science", "modern electronic background music, light pulsing synths, positive, no vocals"),
]
DEFAULT_MUSIC = "light upbeat background music for an explainer video, positive, soft drums and plucks, no vocals"
NO_TEXT = ", no text, no letters, no words, no captions, no watermark"
LEAD, TAIL, XFADE = 0.3, 0.5, 0.4                 # seconds around each narration line; crossfade between scenes


# ------------------------------------------------------------------ small helpers
def _say_ok(text: Optional[str], label: str) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(text) > 1200:
        raise ValueError(f"{label}: at most 1200 characters per scene (split it into two scenes)")
    return text


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", re.sub(r"\s+", " ", text).strip())
    return [p.strip() for p in parts if p.strip()]


def split_script(script: str, max_words: int = 34) -> list[str]:
    """Scenes from a written script: paragraphs first, then groups of sentences up to about max_words."""
    chunks = []
    for para in re.split(r"\n\s*\n", script.strip()):
        cur = ""
        sents = []
        for s in _sentences(para):                 # 5.51: a run-on sentence is cut at commas, then by words
            words = s.split()
            while len(words) > max_words * 2:
                cut = next((i + 1 for i in range(max_words, min(len(words) - 1, max_words * 2))
                            if words[i].endswith((",", ";", ":"))), max_words)
                sents.append(" ".join(words[:cut]))
                words = words[cut:]
            sents.append(" ".join(words))
        for s in sents:
            if cur and len((cur + " " + s).split()) > max_words:
                chunks.append(cur)
                cur = s
            else:
                cur = (cur + " " + s).strip()
        if cur:
            chunks.append(cur)
    return chunks


def _work(jid: str) -> Path:
    return studio._work(jid)


def _progress(jid: str):
    return lambda msg: S._update(jid, progress=msg)


def _prod(jid: str) -> dict:
    return (S._get(jid) or {}).get("prod") or {}


def _save_prod(jid: str, prod: dict) -> None:
    S._update(jid, prod=prod)


def _parts_dir(job: dict) -> Path:
    d = S._dest(job["library"], "video") / f"{job['name']}_{job['id'][:8]}_parts"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _llm_json(system: str, user: str, max_tokens: int = 5000, temperature: float = 0.6, _retry: bool = True) -> dict:
    import httpx
    body = {"model": S.PROMPT_LLM_MODEL, "temperature": temperature, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    try:
        body.update(S.llm_extra())                 # 5.51: only a JSON object, never the messages
    except json.JSONDecodeError:
        pass
    headers = {"Authorization": f"Bearer {S.PROMPT_LLM_KEY}"} if S.PROMPT_LLM_KEY else {}
    resp = httpx.post(f"{S.PROMPT_LLM_URL}/chat/completions", json=body, headers=headers, timeout=max(S.PROMPT_LLM_TIMEOUT, 300))
    if resp.status_code != 200:
        raise RuntimeError(f"local LLM HTTP {resp.status_code}: {resp.text[:200]}")
    out = resp.json()["choices"][0]["message"].get("content") or ""
    try:
        return S.parse_llm_json(out)
    except ValueError as exc:
        if _retry:
            return _llm_json(system + "\nAnswer with one valid JSON object only: double quotes, commas between "
                             "items, no comments.", user, max_tokens, min(temperature, 0.3), _retry=False)
        raise RuntimeError("the local LLM did not answer with valid JSON") from exc


# ------------------------------------------------------------------ explainer planning
PLAN_RULES = """Scene fields:
  say: the narration for this scene, 1-3 short spoken sentences (about 8-40 words). Plain words, no stage directions,
       no emojis, numbers written the way they are said.
  visual: "graphic" (an animated infographic slide, drawn as real text) or "image" (an AI picture; it can never show
       readable text, so describe only things, people, places, scenes).
  For "graphic", pick template and fill its fields:
    title       title card: title (max 8 words), subtitle (optional). First scene only; never a sentence of the narration
    list        title + items ["Short point: detail", ...] (3-6 items)
    steps       title + items ["Step: detail", ...] (numbered, 3-6)
    stats       title + items ["42%: what it measures", ...] (2-4 big numbers)
    chart       title + items ["Label: 42", ...] + chart ("bar", "column", "line", "pie", "donut") + unit (e.g. "%")
    timeline    title + items ["1969: what happened", ...] (3-6)
    comparison  title + columns ["Left", "Right"] + items ["Row | left value | right value", ...] (2-5 rows)
    quote       text (the quote) + footer (who said it)
    text        title + text (one short paragraph)
    kinetic     text (6-14 punchy words that pop on one by one)
    end_card    title (e.g. "Thanks for watching") + subtitle (one line call to action)
  On-screen text is short: headlines up to 8 words, items up to 9 words. Mark one key word in a title with *word*.
  For "image": prompt = a vivid, concrete picture description (subject, setting, light, composition) in the
       picture style; title = an optional on-screen headline (up to 6 words).
Rules: never invent statistics, figures, quotes, dates or studies. Use numbers only when the user's topic or notes give
them or they are common knowledge; otherwise use list, steps, text, comparison or kinetic instead of stats/chart.
Vary the visuals: do not put three of the same template in a row."""


def plan_from_topic(topic: str, notes: str, seconds: int, tone: str, visuals: str, fmt: str) -> dict:
    words = int(seconds * 2.5)
    n = max(3, min(24, round(seconds / 7)))
    mix = {"mixed": "Mix graphics and images, about half each.",
           "graphics": "Use only visual \"graphic\".",
           "images": "Use mostly visual \"image\" (graphics only for the title, numbers and the end)."}[visuals]
    system = ("You are a video producer who writes and plans short narrated explainer videos. Answer with one JSON "
              "object only: {\"title\": \"video title\", \"image_style\": \"one consistent picture style for every "
              "AI image\", \"scenes\": [ ... ]}.\n" + PLAN_RULES)
    user = (f"Topic: {topic}\n" + (f"Notes and facts to use: {notes}\n" if notes else "")
            + f"Tone: {tone}. Length: about {seconds} seconds of narration, about {words} words in total, in about {n} "
            f"scenes. Format: {'vertical 9:16 short' if fmt == 'vertical' else 'widescreen 16:9'}. {mix} Start with a "
            "hook on a title card and end with a short wrap-up on an end_card.")
    return _llm_json(system, user)


def plan_visuals(chunks: list[str], title: str, tone: str, visuals: str) -> dict:
    """The narration is fixed (the user's script); the LLM only chooses a visual per numbered chunk."""
    mix = {"mixed": "Mix graphics and images.", "graphics": "Use only visual \"graphic\".",
           "images": "Use mostly visual \"image\"."}[visuals]
    system = ("You are a video producer. The narration is already written and split into numbered scenes; plan the "
              "visual for each. Answer with one JSON object only: {\"title\": \"video title\", \"image_style\": \"one "
              "picture style for every AI image\", \"scenes\": [{\"n\": 1, ...visual fields...}, ...]} with exactly "
              "one entry per scene number. Do not include or change the narration (no say field).\n" + PLAN_RULES)
    user = (f"Video title: {title or 'choose one'}. Tone: {tone}. {mix}\nScenes:\n"
            + "\n".join(f"{i + 1}. {c}" for i, c in enumerate(chunks)))
    return _llm_json(system, user)


_TAIL_WORDS = {"a", "an", "the", "of", "in", "on", "at", "to", "for", "and", "or", "but", "with", "as", "by", "from",
               "into", "that", "which", "is", "are", "was", "be", "its", "their", "your", "our", "this", "these"}


def short_line(text: str, n: int) -> str:
    """At most n words of narration for on-screen text: the whole first clause when it fits, otherwise the first n
    words without a dangling 'in'/'the'/'and', with an ellipsis, so a headline never stops mid-sentence unmarked."""
    words = (text or "").split()
    if not words:
        return ""
    if len(words) <= n:
        return " ".join(words).rstrip(",;:")
    for i in range(min(n, len(words)) - 1, 1, -1):           # end at the last clause break inside the first n words
        if re.search(r"[.!?;:,\u2014]$", words[i]):
            return " ".join(words[:i + 1]).rstrip(",;:\u2014")
    cut = words[:n]
    while len(cut) > 2 and cut[-1].lower().strip(",;:") in _TAIL_WORDS:
        cut.pop()
    return " ".join(cut).rstrip(",;:.") + "\u2026"


def clean_scene(sc: dict, i: int, visuals: str = "mixed", title_hint: str = "") -> dict:
    """Normalise one scene (from the LLM or the user) to {say, visual, ...}. Raises ValueError on user errors."""
    if not isinstance(sc, dict):
        raise ValueError(f"scenes[{i}] must be an object")
    out = {"say": _say_ok(sc.get("say") or sc.get("narration") or sc.get("voiceover"), f"scenes[{i}].say")}
    vis = str(sc.get("visual") or "").strip().lower()
    if sc.get("media"):
        vis = "media"
    elif vis not in ("graphic", "image", "media"):
        vis = "image" if sc.get("prompt") else "graphic"
    if vis == "image" and visuals == "graphics":
        vis = "graphic"
    out["visual"] = vis
    for k in ("title", "subtitle", "text", "footer", "unit", "prompt", "chart"):
        if sc.get(k) not in (None, ""):
            out[k] = str(sc[k]).strip()[:600]
    if isinstance(sc.get("items"), list):
        out["items"] = [str(x).strip()[:160] for x in sc["items"] if str(x).strip()][:12]
    if isinstance(sc.get("columns"), list) and len(sc["columns"]) == 2:
        out["columns"] = [str(x)[:40] for x in sc["columns"]]
    if sc.get("media"):
        out["media"] = str(sc["media"]).strip()
    for k in ("duration", "trim_start"):
        if sc.get(k) is not None:
            out[k] = float(S._check_range(f"scenes[{i}].{k}", sc[k], 0, 600))
    if sc.get("keep_audio"):
        out["keep_audio"] = True
    if vis == "graphic":
        tpl = str(sc.get("template") or "").strip().lower()
        if tpl not in SCENE_TEMPLATES:
            tpl = ("chart" if out.get("chart") else "list" if out.get("items") else
                   "quote" if out.get("footer") and out.get("text") else "text" if out.get("text") else "title")
        out["template"] = tpl
        if tpl in ("list", "steps", "stats", "chart", "timeline", "comparison") and not out.get("items"):
            out["template"] = "text" if out.get("text") else "title"
        if tpl == "kinetic" and not out.get("text"):
            out["text"] = out.get("title") or short_line(out["say"], 10)
        if not any(out.get(k) for k in ("title", "text", "items")):
            # 5.45.3: a graphic with nothing to show used to become a title card of the narration cut off with "...",
            # three times in a 4-scene explainer. After the first scene, show a picture of what is said instead (or the
            # words as kinetic text when only graphics are allowed)
            if i > 0 and visuals != "graphics" and out["say"]:
                out["visual"] = "image"
                out["prompt"] = out["say"]
                out.pop("template", None)
            elif i > 0 and out["say"]:
                out["template"] = "kinetic"
                out["text"] = short_line(out["say"], 12)
            else:
                out["title"] = short_line(out["say"], 8) or "..."
    if vis == "image" and not out.get("prompt"):
        out["prompt"] = out["say"] or out.get("title") or "an abstract colourful background"
    if (i == 0 and title_hint and out.get("template") == "title" and (not out.get("title") or str(out["title"])
            .rstrip(".\u2026 ").lower() in out["say"].lower() or str(out["title"]).endswith(("...", "\u2026")))):
        out["title"] = title_hint          # the plan's title, not the narration cut off with "..." (5.45.4 retest)
    if not out["say"] and not out.get("duration"):
        out["duration"] = 4.0
    return out


def make_plan(p: dict) -> dict:
    """Scenes for an explainer: the user's scenes as given, the user's script with LLM-chosen visuals, or a full plan
    from a topic. Returns {"title", "image_style", "scenes", "notes": [...]}."""
    notes = []
    visuals = p["visuals"]
    if p.get("scenes"):                             # checked when the job was submitted
        scenes = [dict(s) for s in p["scenes"]]
        return {"title": p.get("title") or "", "image_style": p.get("image_style") or "", "scenes": scenes, "notes": notes}
    if p.get("script"):
        chunks = split_script(p["script"])
        plan = {}
        if S._llm_ready():
            try:
                plan = plan_visuals(chunks, p.get("title") or "", p["tone"], visuals)
            except Exception as exc:  # noqa: BLE001
                notes.append(f"the local LLM could not plan visuals ({str(exc)[:100]}); used simple visuals")
        by_n = {}
        for k, sc in enumerate(plan.get("scenes") or []):
            if isinstance(sc, dict):
                try:
                    by_n[int(sc.get("n") or k + 1)] = sc
                except (TypeError, ValueError):
                    pass
        scenes = []
        for i, chunk in enumerate(chunks):
            sc = dict(by_n.get(i + 1) or _fallback_visual(chunk, i, len(chunks), p, visuals))
            sc["say"] = chunk
            scenes.append(clean_scene(sc, i, visuals))
        return {"title": p.get("title") or plan.get("title") or "", "scenes": scenes, "notes": notes,
                "image_style": p.get("image_style") or plan.get("image_style") or ""}
    if not S._llm_ready():
        raise RuntimeError("writing a script from a topic needs the local LLM (PROMPT_LLM_URL / PROMPT_LLM_MODEL); "
                           "or pass script or scenes")
    last = None
    for attempt in range(2):
        try:
            plan = plan_from_topic(p["topic"], p.get("notes") or "", p["length"], p["tone"], visuals, p["formats"][0])
            raw = [s for s in plan.get("scenes") or [] if isinstance(s, dict)]
            scenes = [clean_scene(s, i, visuals, title_hint=str(p.get("title") or plan.get("title") or "")[:80])
                      for i, s in enumerate(raw)]
            scenes = [s for s in scenes if s["say"]]
            if len(scenes) >= 2:
                notes.append("The script was written by the local LLM: check names, facts and numbers before publishing.")
                return {"title": p.get("title") or plan.get("title") or "", "scenes": scenes[:30], "notes": notes,
                        "image_style": p.get("image_style") or plan.get("image_style") or ""}
            last = "the plan had fewer than 2 scenes"
        except Exception as exc:  # noqa: BLE001
            last = str(exc)[:200]
    raise RuntimeError(f"the local LLM could not plan the video ({last}); try again or pass script or scenes")


def _fallback_visual(chunk: str, i: int, n: int, p: dict, visuals: str) -> dict:
    if i == 0:
        return {"visual": "graphic", "template": "title", "title": p.get("title") or short_line(chunk, 7)}
    if i == n - 1 and n > 2:
        return {"visual": "graphic", "template": "end_card", "title": "Thanks for watching"}
    if visuals != "graphics" and i % 2 == 1:
        return {"visual": "image", "prompt": f"{p.get('title') or p.get('topic') or ''}: {chunk}"[:500]}
    return {"visual": "graphic", "template": "kinetic", "text": short_line(chunk, 12)}


# ------------------------------------------------------------------ GPU steps (ComfyUI)
def gen_speech(client, jid: str, texts: list[str], voice: dict, seed: int, parts: Path, prod: dict) -> list[dict]:
    """Narration lines -> [{path, dur}] (trimmed, 48 kHz mono WAV). A designed voice speaks line 1 first and the
    rest clone that take, so the narrator stays the same person all the way through."""
    if prod.get("speech") and all(Path(x["path"]).is_file() for x in prod["speech"] if x):
        return prod["speech"]
    prog = _progress(jid)
    result: list = [None] * len(texts)
    todo = [i for i, t in enumerate(texts) if t]
    if not todo:
        return result
    common = S._speech_common(voice["engine"], voice.get("quality") or PIPELINE_SPEECH_QUALITY, 2.0)
    ref = None
    if voice.get("path"):
        ref = {"voice_key": voice["voice_key"], "path": voice["path"], "transcript": voice.get("transcript")}
    batches = []
    if ref is None:
        batches.append(([todo[0]], None))
        if len(todo) > 1:
            batches.append((todo[1:], "first"))
    else:
        batches.append((todo, ref))
    fixes: dict = {}
    retake_from = None
    b = 0
    while b < len(batches):
        idx, r = batches[b]
        retake = b if retake_from is not None and b >= retake_from else None
        b += 1
        if r == "first":
            first = result[todo[0]]
            r = {"voice_key": "voice_narrator", "path": clone_reference(first["path"]), "transcript": texts[todo[0]]}
        lines, inputs = [], {}
        for i in idx:
            line = {"text": texts[i], "style": plain_voice(voice.get("style")) or None}
            if r:
                line.update(voice_key=r["voice_key"], transcript=r.get("transcript"))
                inputs[r["voice_key"]] = r["path"]
            else:
                line["description"] = plain_voice(voice.get("description")) or DEFAULT_NARRATOR
            lines.append(line)
        bb = b - 1
        params = dict(common, lines=lines, seed=int(seed) + bb * 100 + (900 if retake is not None else 0), inputs=inputs)
        prog(f"voice: {len(idx)} line(s)" + (" (designing the narrator's voice first)" if r is None and len(todo) > 1
                                             else " again (a take left out scripted words)" if retake is not None else ""))

        def make_graph(params=params, inputs=inputs, bb=bb):
            names = {k: S._comfy_upload(client, v, f"mcp_{jid}_{k}{Path(v).suffix.lower()}") for k, v in inputs.items()}
            return S.BUILDERS["speech"](params, f"mcp/{jid}/speech{bb}", names)
        entry = S._comfy_exec(client, jid, f"speech{bb}", make_graph)
        for k, i in enumerate(idx):
            out = (entry.get("outputs", {}).get(str(300 + k)) or {}).get("audio") or []
            if not out:
                raise RuntimeError(f"ComfyUI returned no audio for narration line {i + 1}")
            wav = parts / (f"line{i + 1:02d}.flac" if retake is None else f"line{i + 1:02d}_retake.flac")
            take_line(out[0], wav)
            if retake is None:
                fixes[i] = tidy_spoken_line(wav, texts[i], parts)
                record_line(prod, i + 1, fixes[i])
            else:
                fixes[i], kept = keep_better_take(parts / f"line{i + 1:02d}.flac", wav, texts[i], parts, fixes[i])
                record_line(prod, i + 1, fixes[i], kept)
                wav = parts / f"line{i + 1:02d}.flac"
            result[i] = {"path": str(wav), "dur": round(float(S._probe(wav).get("duration") or 0), 3)}
        # a take that left out scripted words is made once more on another seed (round 13: "Look!" was never said);
        # the designed narrator's first take is the voice itself, so it stays
        if retake is None and b == len(batches):
            again = [i for i in todo if missing_matters(fixes.get(i)) and not (ref is None and i == todo[0])]
            if again:
                rr = ref or {"voice_key": "voice_narrator", "path": clone_reference(result[todo[0]]["path"]),
                             "transcript": texts[todo[0]]}
                batches.append((again, rr))
                retake_from = len(batches) - 1
    prod["speech"] = result
    _save_prod(jid, prod)
    return result


LINE_MEAN_DB = -20.0        # every voice line is brought to this mean level (round 15: a deadpan line sat 15 dB
                            # under an excited one, and 8 dB under it in the film); now only the fallback
LINE_LUFS = -20.0           # ... and now to this loudness (round 18: one mean level gave -19.9, -18.5 and -17.8 LUFS,
                            # a 2.1 LU spread: a line with long pauses has a low mean but sounds as loud)
LINE_PEAK_DB = -1.5
LIMIT_MAX_DB = 6.0          # a line short of its loudness by up to this much over the peak limit gets a limiter


def _lufs_peak(path: Path) -> tuple:
    """(integrated loudness in LUFS, true peak in dBFS) by EBU R128; (None, None) when too short to measure."""
    r = S._ffmpeg("-nostats", "-i", str(path), "-af", "ebur128=peak=true", "-f", "null", "-")
    txt = (r.stderr or "").split("Summary:")[-1]
    i = re.search(r"\bI:\s+(-?[\d.]+) LUFS", txt)
    pk = re.search(r"\bPeak:\s+(-?[\d.]+|-inf) dBFS", txt)
    lufs = float(i.group(1)) if i else None
    if lufs is not None and lufs <= -69.0:           # all gated out: too short or too quiet to measure
        lufs = None
    peak = float(pk.group(1)) if pk and pk.group(1) != "-inf" else None
    return lufs, peak


def level_filter(lufs: Optional[float], peak: Optional[float], mean: Optional[float] = None,
                 mean_peak: Optional[float] = None) -> tuple:
    """(ffmpeg filter or None, gain in dB, how): to LINE_LUFS by loudness, keeping the peak under LINE_PEAK_DB, with a
    limiter when the peak would stop it short by no more than LIMIT_MAX_DB; by mean level when loudness can't be
    measured."""
    if lufs is not None and peak is not None:
        gain = max(-12.0, min(LINE_LUFS - lufs, 18.0))
        over = peak + gain - LINE_PEAK_DB
        if over > LIMIT_MAX_DB:
            gain -= over - LIMIT_MAX_DB
            over = LIMIT_MAX_DB
        if abs(gain) < 0.3:
            return None, 0.0, "loudness"
        if over > 0:
            lim = 10 ** (LINE_PEAK_DB / 20)
            return f"volume={gain:.2f}dB,alimiter=limit={lim:.4f}:level=false:attack=2:release=60", gain, "loudness+limiter"
        return f"volume={gain:.2f}dB", gain, "loudness"
    if mean is not None and mean_peak is not None:
        gain = max(-12.0, min(LINE_MEAN_DB - mean, LINE_PEAK_DB - mean_peak, 18.0))
        return (f"volume={gain:.2f}dB" if abs(gain) >= 0.5 else None), gain, "mean level"
    return None, 0.0, "not measured"


def _mean_peak_db(path: Path) -> tuple:
    r = S._ffmpeg("-i", str(path), "-af", "volumedetect", "-f", "null", "-")
    mean = re.search(r"mean_volume: (-?[\d.]+) dB", r.stderr or "")
    peak = re.search(r"max_volume: (-?[\d.]+) dB", r.stderr or "")
    return (float(mean.group(1)) if mean else None, float(peak.group(1)) if peak else None)


def take_line(out: dict, wav: Path) -> None:
    """A voice take from ComfyUI -> wav: silence trimmed off both ends (keeping 0.15 s before the first sound, and a
    soft 0.1 s lead-in, so a word's first consonant isn't clipped: round 15's "Jackpot!" began at "pot"), 48 kHz
    mono, brought to one mean level with its peak kept under -1.5 dB."""
    raw = S._take(out, wav.with_name(wav.stem + "_raw.flac"))
    trimmed = wav.with_name(wav.stem + "_trim.flac")
    # 5.51: the ends are found in Python and cut with atrim; ffmpeg 5.1's silenceremove also cut at pauses inside a
    # line (so a line could start mid-sentence)
    span = S._sound_span(raw, -50.0, 0.15, 0.15)
    cut = f"atrim=start={span[0]:.3f}:end={span[1]:.3f},asetpts=PTS-STARTPTS," if span else ""
    S._ffmpeg_ok("-i", str(raw), "-af",
                 cut + "adelay=100:all=1,afade=t=in:d=0.01,"
                 "aresample=48000,aformat=sample_fmts=s16:channel_layouts=mono", "-c:a", "flac", str(trimmed),
                 what="trimming a voice line")
    raw.unlink(missing_ok=True)
    flt, gain, how = None, 0.0, "not measured"
    try:
        lufs, tp = _lufs_peak(trimmed)
        mean = mpk = None
        if lufs is None:
            mean, mpk = _mean_peak_db(trimmed)
        flt, gain, how = level_filter(lufs, tp, mean, mpk)
    except Exception as exc:  # noqa: BLE001
        S.log.warning("level check of %s skipped: %s", wav, exc)
    if flt:
        S._ffmpeg_ok("-i", str(trimmed), "-af", flt, "-c:a", "flac", str(wav), what="levelling a voice line")
        trimmed.unlink(missing_ok=True)
        S.log.info("voice line %s levelled by %+.1f dB (%s)", wav.name, gain, how)
    else:
        trimmed.replace(wav)


LINE_TAIL_PAD_S = 0.18       # kept after a spoken line's last scripted word
REF_PAD_S = 0.5              # silence after a take used as a voice reference


def clone_reference(path: str) -> str:
    """A copy of a take with half a second of silence after it, for the voice engine to clone. Round 12: the
    explainer's lines 2-4 cloned line 1's take, trimmed tight after its last word ("...Fuel, Heat, and Air."), and each
    began by saying "Air." again: the engine carries on from the end of the reference."""
    out = Path(path).with_name(Path(path).stem + "_ref.flac")
    if not out.is_file():
        try:
            S._ffmpeg_ok("-i", str(path), "-af", f"apad=pad_dur={REF_PAD_S}", "-c:a", "flac", str(out),
                         what="voice reference")
        except Exception as exc:  # noqa: BLE001
            S.log.warning("voice reference padding skipped: %s", exc)
            return str(path)
    return str(out)


def _silences(wav: Path) -> list:
    """[(start, end)] of the quiet stretches (under -40 dB for 0.08 s or more) in a voice line."""
    r = S._ffmpeg("-i", str(wav), "-af", "silencedetect=noise=-40dB:d=0.08", "-f", "null", "-")
    out, st = [], None
    for ln in (r.stderr or "").splitlines():
        m = re.search(r"silence_start: (-?[\d.]+)", ln)
        if m:
            st = max(0.0, float(m.group(1)))
        m = re.search(r"silence_end: ([\d.]+)", ln)
        if m and st is not None:
            out.append((st, float(m.group(1))))
            st = None
    return out


def _starts_with(wav: Path, at: float, want: list, work: Path) -> bool:
    """Does the line, played from `at` seconds, still say all of its script, from its first word?"""
    import tempfile
    import studio
    try:
        with tempfile.TemporaryDirectory(prefix="linehead_", dir=str(work)) as tmp:
            part = Path(tmp) / "rest.flac"
            S._ffmpeg_ok("-ss", f"{at:.3f}", "-i", str(wav), "-c:a", "flac", str(part), what="line head check")
            heard = studio.transcribe_words(str(part), Path(tmp), vad=False)
    except Exception as exc:  # noqa: BLE001
        S.log.warning("line head check of %s skipped: %s", wav, exc)
        return False
    import difflib
    toks = [t for w in heard for t in S._spoken_words(w["w"])]
    if not toks or toks[0] != want[0]:
        return False
    # every scripted word is still there without the sound (a line opening "No, no, ..." loses one: not cut)
    sm = difflib.SequenceMatcher(a=want, b=toks, autojunk=False)
    return sum(m.size for m in sm.get_matching_blocks()) == len(want)


def tidy_spoken_line(wav: Path, text: str, work: Path) -> Optional[dict]:
    """Speech recognition reads a voice line back and words it says that aren't in the line are taken out. Round 12:
    the explainer's narration said "Air." at the start of three cloned lines (the end of the reference take). Words
    before the line's first scripted word or after its last are cut off at the pause between them; an added word
    after one of the line's sentence ends, or two or more added words together, are silenced. Returns
    {"extra": [...], "cut": [...]} when it heard added words, else None."""
    import difflib
    import tempfile
    import studio
    want, ends = [], []
    for raw in (text or "").split():
        toks = S._spoken_words(raw)
        want += toks
        ends += [False] * (len(toks) - 1) + ([bool(re.search(r"[.!?\u2026]['\")\]]*$", raw))] if toks else [])
    try:
        with tempfile.TemporaryDirectory(prefix="linecheck_", dir=str(work)) as tmp:
            # no voice filter: it drops a short word at the very start (round 12's leading "air.")
            heard = studio.transcribe_words(str(wav), Path(tmp), vad=False)
    except Exception as exc:  # noqa: BLE001
        S.log.warning("line check of %s skipped: %s", wav, exc)
        return None
    toks, owner = [], []
    for k, w in enumerate(heard):
        for t in S._spoken_words(w["w"]):
            toks.append(t)
            owner.append(k)
    if len(want) < 2:
        return None
    if not toks:
        # nothing heard is every scripted word missing, not a pass (round 14)
        S.log.info("line %s: no speech heard in the take", Path(wav).name)
        return {"extra": [], "cut": [], "missing": list(want), "heard_share": 0.0}
    sm = difflib.SequenceMatcher(a=want, b=toks, autojunk=False)
    blocks = [m for m in sm.get_matching_blocks() if m.size]
    share = round(sum(m.size for m in blocks) / len(want), 2)
    if not blocks:
        return {"extra": [], "cut": [], "missing": list(want), "heard_share": 0.0}
    first_hit, last_hit = blocks[0].b, blocks[-1].b + blocks[-1].size - 1
    extra, silence, head_to, tail_from = [], [], None, None
    # scripted words not heard at all (round 13: the take of "Look! It leads to treasure! ..." never said "Look!");
    # a word heard differently ("douse" as "gouse") is the recogniser, not a missing word
    missing = [w for tag, i1, i2, _j1, _j2 in sm.get_opcodes() if tag == "delete" for w in want[i1:i2]]
    # the first and last words are where a cut shows (round 15: "Jackpot!" heard as "Pot!"): one heard wrong or
    # missing counts as missing
    edge_words = []
    if blocks and blocks[0].a > 0:
        edge_words.append(want[0])
    if blocks and blocks[-1].a + blocks[-1].size < len(want):
        edge_words.append(want[-1])
    missing += [w for w in edge_words if w not in missing and len(w) >= 4]     # not "Ooh" heard as "Oh"
    if missing:
        S.log.info("line %s: scripted word(s) not heard: %s", Path(wav).name, missing)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "insert":
            continue
        words = sorted({owner[j] for j in range(j1, j2)})
        extra.append(" ".join(heard[k]["w"].strip() for k in words))
        if j2 <= first_hit:
            head_to = owner[first_hit]
        elif j1 > last_hit:
            tail_from = words[0]
        elif (i1 > 0 and ends[i1 - 1]) or len(words) >= 2:
            a = heard[words[0]]["s"] - 0.04
            b = heard[words[-1]]["e"] + 0.04
            if words[0] > 0:
                a = max(a, heard[words[0] - 1]["e"] + 0.03)
            if words[-1] + 1 < len(heard):
                b = min(b, heard[words[-1] + 1]["s"] - 0.03)
            if b > a:
                silence.append((a, b))
    dur = float(S._probe(wav).get("duration") or 0)
    quiet = _silences(wav)
    cut, filt = [], []
    start, end = 0.0, dur
    if head_to is None and first_hit == 0:
        # a short sound, a pause, then the line: the recogniser may not hear the added word at all (round 12 line 2,
        # "Air." then "First, fuel."). If the line read from after the pause still starts with its first word, the
        # sound before the pause wasn't part of it.
        gap = next(((a, b) for a, b in quiet if 0.1 < a < 0.8 and b - a >= 0.2 and b < 1.4), None)
        if gap and _starts_with(wav, gap[1], want, work):
            start = max(0.0, gap[1] - 0.04)
            extra.append("(a short sound before the first word)")
            cut.append("(the sound before the first word)")
    if not extra:
        return {"extra": [], "cut": [], "missing": missing, "heard_share": share}     # read back: nothing added
    if head_to is not None and head_to > 0:
        # the pause between the added words and the first scripted word (recogniser timings at a file's start are
        # loose, so the pause is found in the sound itself)
        lo, hi = heard[0]["s"], heard[head_to]["e"]
        gaps = [(a, b) for a, b in quiet if lo < b < hi and a > 0.05]
        if gaps:
            start = max(0.0, gaps[-1][1] - 0.04)
            cut += [heard[k]["w"].strip() for k in range(head_to)]
    if tail_from is not None and tail_from > 0:
        lo, hi = heard[tail_from - 1]["s"], heard[tail_from]["e"]
        gaps = [(a, b) for a, b in quiet if lo < a < hi]
        if gaps:
            end = min(dur, gaps[0][0] + LINE_TAIL_PAD_S)
        elif heard[tail_from]["s"] > heard[tail_from - 1]["e"] - 0.05:
            end = min(dur, heard[tail_from - 1]["e"] + LINE_TAIL_PAD_S)
        if end < dur - 0.05:
            cut += [heard[k]["w"].strip() for k in range(tail_from, len(heard))]
        else:
            end = dur
    if silence:
        expr = "+".join(f"between(t,{a:.3f},{b:.3f})" for a, b in silence)
        filt.append(f"volume='if(gt({expr},0),0,1)':eval=frame")
        cut += [heard[k]["w"].strip() for k in range(len(heard))
                if any(a <= (heard[k]["s"] + heard[k]["e"]) / 2 <= b for a, b in silence)]
    if start > 0 or end < dur:
        filt.append(f"atrim={start:.3f}:{end:.3f},asetpts=PTS-STARTPTS,afade=t=in:d=0.02,"
                    f"afade=t=out:st={max(0.0, end - start - 0.06):.3f}:d=0.06")
    if filt:
        tmp = Path(wav).with_name(Path(wav).stem + "_tidy" + Path(wav).suffix)
        r = S._ffmpeg("-y", "-loglevel", "error", "-i", str(wav), "-af", ",".join(filt), "-c:a", "flac", str(tmp))
        if r.returncode == 0 and tmp.is_file():
            tmp.replace(wav)
        else:
            cut = []
    S.log.info("line %s: added word(s) heard %s; taken out: %s", Path(wav).name, extra, cut)
    return {"extra": extra, "cut": cut, "missing": missing, "heard_share": share}


def missing_matters(fix: Optional[dict]) -> bool:
    """A take worth making again: a scripted word of three letters or more, or two words, not said; or a take the
    recogniser heard nothing (or under half the script) in."""
    m = (fix or {}).get("missing") or []
    return bool(fix) and (len(m) >= 2 or any(len(w) >= 3 for w in m) or (fix.get("heard_share", 1.0) < 0.5))


_HARD_VOICE = re.compile(r"(?i)\b(?:squeak\w*|shrill\w*|screech\w*|scratch\w*|rasp\w*|croak\w*|gravel\w*|"
                         r"breathless\w*|wheez\w*|hoarse\w*|crackl\w*)\b")


def plain_voice(text: Optional[str]) -> Optional[str]:
    """A voice description or delivery without the words that make the voice engine's takes rough or hard to make out
    (round 14: "High-pitched, energetic, squeaky but clear" with "Excited and breathless" came out scratchy, and the
    speech detector didn't take two of the three lines for speech). "hushed" becomes "softly"."""
    if not text:
        return text
    t = re.sub(r"(?i)\bhushed\b", "softly", text)
    t = _HARD_VOICE.sub("", t)
    t = re.sub(r"\s*(?:,\s*)+", ", ", re.sub(r"\b(?:but|and)\s*(?=,|$)", "", t)).strip(" ,;")
    t = re.sub(r"\s{2,}", " ", t)
    t = re.sub(r"(?i)\b(a)\s+(?=[aeiou])", lambda m: m.group(1) + "n ", t)
    return t or None


def keep_better_take(path: Path, new: Path, text: str, work: Path, old_fix: Optional[dict]) -> tuple:
    """Read a second take back and keep it if it says more of the script; -> (fix of the kept take, kept new?)."""
    fix2 = tidy_spoken_line(new, text, work)
    score = lambda f: (f.get("heard_share", 1.0), -len(f.get("missing") or []))
    if fix2 is not None and score(fix2) > score(old_fix or {}):
        new.replace(path)
        return fix2, True
    new.unlink(missing_ok=True)
    return old_fix, False


def record_line(prod: dict, n: int, fix: Optional[dict], retaken: Optional[bool] = None) -> None:
    """Keep what reading line n back found, for the notes."""
    if fix is not None and n not in (prod.get("lines_read") or []):
        prod.setdefault("lines_read", []).append(n)
    fixes = prod.setdefault("line_fixes", {})
    if fix and (fix.get("extra") or fix.get("missing") or retaken is not None):
        fixes[str(n)] = dict(fix, **({} if retaken is None else {"retaken": retaken}))
    else:
        fixes.pop(str(n), None)


def line_check_note(fixed: dict) -> Optional[str]:
    """One note for what reading the voice lines back found: {line number: its result}."""
    if not fixed:
        return None
    done = {n: r for n, r in fixed.items() if r.get("cut")}
    left = {n: r for n, r in fixed.items() if r.get("extra") and not r.get("cut")}
    again = {n: r for n, r in fixed.items() if r.get("retaken")}
    short = {n: r for n, r in fixed.items() if r.get("missing") and missing_matters(r)}
    out = []
    if done:
        out.append("the voice engine added words the script doesn't have; they were taken out: "
                   + "; ".join(f'line {n}: "{" ".join(r["cut"])}"' for n, r in sorted(done.items())))
    if left:
        out.append("speech recognition heard words that aren't in the script (left in, listen there): "
                   + "; ".join(f'line {n}: "{" / ".join(r["extra"])}"' for n, r in sorted(left.items())))
    if again:
        out.append("a take that left out scripted words was made again: line(s) " + ", ".join(sorted(again, key=int)))
    lost = {n: r for n, r in short.items() if r.get("heard_share", 1.0) < 0.5}
    short = {n: r for n, r in short.items() if n not in lost}
    if lost:
        out.append("speech recognition couldn't make out line(s) " + ", ".join(sorted(lost, key=int))
                   + (" even after making them again" if any(r.get("retaken") is not None for r in lost.values()) else "")
                   + "; they may still be audible: listen there")
    if short:
        out.append("scripted words not heard in the take (listen there): "
                   + "; ".join(f'line {n}: "{" ".join(r["missing"])}"' for n, r in sorted(short.items())))
    return "; ".join(out)


def sound_note(prod: dict, music_asked: bool) -> list:
    """Notes on a voiced video's sound (explainers, tutorials, presenters, motion comics): the music's check, words
    the voice engine added, as the film's "sound:" note does."""
    out = list(prod.get("music_notes") or [])
    m = (prod.get("sound_report") or {}).get("music") or {}
    if prod.get("music") and m:
        out.append("sound: music instrumental, checked: " + (
            "no singing" if (m.get("voice_s") or 0) <= SCORE_VOICE_LIMIT_S else
            "vocals split off" if m.get("split") else "some singing left, kept quieter")
            + f" (voice-like {m.get('voice_s')} s after {m.get('takes')} take(s))")
    elif music_asked and not prod.get("music"):
        out.append("the music couldn't be made (see the job log); the video has no music")
    ln = lines_note(prod)
    if ln:
        out.append(ln)
    return out


def lines_note(prod: dict) -> Optional[str]:
    """What reading the voice lines back found: words taken out, or that nothing was added."""
    ln = line_check_note(prod.get("line_fixes") or {})
    if ln:
        return ln
    said = [x for x in prod.get("speech") or [] if x]
    read = len(set(prod.get("lines_read") or []))
    if said and read:
        return f"voice lines read back: no words outside the script ({read} of {len(said)} line(s) checked)"
    return None

def _env_float(name: str, default: float, low: float, high: float) -> float:
    try:
        return min(high, max(low, float(os.environ.get(name, "") or default)))
    except ValueError:
        return default


# Pictures that fill a 1920x1080 frame (explainer scenes, comic panels) are generated at about that size instead of
# being enlarged from 1 megapixel. 1.0 = the old, faster behaviour.
SCENE_MEGAPIXELS = _env_float("PIPELINE_IMAGE_MEGAPIXELS", 2.0, 1.0, 2.0)
# Narration and dialogue inside finished videos: VoxCPM's higher-quality setting (25 steps instead of 10).
PIPELINE_SPEECH_QUALITY = "standard" if os.environ.get("PIPELINE_SPEECH_QUALITY", "high").strip().lower() == "standard" else "high"


def gen_image(client, jid: str, key: str, prompt: str, aspect: str, seed: int, dest: Path,
              megapixels: Optional[float] = None) -> Optional[str]:
    if dest.is_file():
        return str(dest)
    for attempt in range(2):
        kp = {"prompt": prompt[:1800], "enhance": True, "aspect": aspect, "megapixels": float(megapixels or SCENE_MEGAPIXELS),
              "seed": int(seed) + attempt * 1000}
        try:
            entry = S._comfy_exec(client, jid, f"{key}_{attempt}", lambda: S.BUILDERS["klein_t2i"](kp, f"mcp/{jid}/{key}", {}))
            if S._outputs(entry, "images"):
                # 5.63.0: at the best level the picture is the judge's pick of several (server.keyframe_best)
                entry = S.keyframe_best(client, jid, f"{key}_{attempt}", entry,
                                        lambda sd, kp=kp: S.BUILDERS["klein_t2i"](dict(kp, seed=sd), f"mcp/{jid}/{key}", {}),
                                        kp["seed"], kp["prompt"])
            images = S._outputs(entry, "images")
            if images:
                S._take(images[0], dest)
                return str(dest)
        except S.JobCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            S.log.warning("job %s image %s attempt %d failed: %s", jid, key, attempt + 1, exc)
    return None


SFX_VOICE_LIMIT_S = 0.4       # voice-like sound in a sound effect that makes it be made again
_NOT_FOLEY = re.compile(r"\b(?:music|musical|melody|song|singing|sings?|vocals?|voices?|talk(?:s|ing)?|speech|speak(?:s|ing)?|"
                        r"dialogue|says?|saying|shout(?:s|ing|ed)?|yell(?:s|ing|ed)?|whisper(?:s|ing|ed)?|laugh(?:s|ing|ter)?|"
                        r"giggl(?:e|es|ing)|chatter(?:ing)?|scream(?:s|ing)?|cheer(?:s|ing)?|narrat\w*|comedic|"
                        r"cartoon(?:ish|y)?|character)\b", re.I)


_VOICE_PART = re.compile(r"\b(?:music|musical|melody|song|singing|sings?|vocals?|voices?|speech|dialogue|talk\w*|"
                         r"laugh\w*|chuckl\w*|giggl\w*|snicker\w*|snort\w*|sob(?:s|bing)?|weep\w*|scream\w*|"
                         r"shout\w*|yell\w*|whisper\w*|sigh\w*|cheer\w*|hum(?:s|ming)?|mutter\w*|mumbl\w*|"
                         r"grumbl\w*|groan\w*|moan\w*|gasp\w*|says?|said|saying|calls? out|exclaim\w*|"
                         r"breath\w*|panting|wheez\w*|snor\w*|sniff\w*|cough\w*|hiccup\w*)\b", re.I)


def foley_prompt(sound: str, seconds: float, names: Optional[list] = None) -> str:
    """A pipeline's sound note as a literal Stable Audio prompt for a sound effect only. Round 10: notes like "rustling
    leaves and upbeat pizzicato music" or "comedic running sound" went through the model's prompt expander and came
    back with voices in them (2.5-3 s of babble in every effect). Parts about music or voices are dropped (the score
    and the dubbed lines cover those), and so are parts naming a character (round 12: "soft chuckle from Barnaby"
    went in as an effect, and its voice was cut out of both takes); the expander is off, and the prompt asks for the
    sound alone."""
    parts = [x.strip(" .,;") for x in re.split(r"\band\b|,|;|\bwith\b|\bthen\b", sound or "") if x.strip(" .,;")]
    names = [n for n in (names or []) if n and len(n) > 1]
    keep = [x for x in parts if not _VOICE_PART.search(x)
            and not any(re.search(rf"\b{re.escape(n)}\b", x, re.I) for n in names)]
    text = _NOT_FOLEY.sub("", ", ".join(keep or parts)).strip(" ,.")
    text = re.sub(r"\s+,", ",", re.sub(r"\s{2,}", " ", text)).strip(" ,.") or "soft ambient room tone"
    return (f"Foley sound effect: {text}. Natural sound only, recorded without people: no voices, no speech, no "
            f"singing, no music. Length: {max(1, round(seconds))} seconds.")


def gen_sfx(client, jid: str, key: str, sound: str, seconds: float, seed: int, dest: Path, label: str,
            report: Optional[dict] = None, names: Optional[list] = None) -> tuple:
    """A sound effect for a pipeline (film shot, comic panel), checked for voices: made once more on a new seed when
    it has voice-like sound, and if that one has it too, the voice-like parts are cut out. Trimmed to the length asked
    plus a short tail. Returns (path or "", note or None)."""
    work = studio._work(jid)
    best, best_v = None, None
    rep = report if report is not None else {}
    rep.update(prompt=foley_prompt(sound, seconds, names), takes=0)
    for attempt, sd in enumerate((seed, seed + 50)):
        rep["takes"] = attempt + 1
        params = S._sa3_params(foley_prompt(sound, seconds, names), "SFX", seconds, S.pipeline_sfx_model(), False, None, sd, "sfx")
        try:
            entry = S._comfy_exec(client, jid, f"{key}_{attempt}" if attempt else key,
                                  lambda params=params: S.BUILDERS["sa3"](params, f"mcp/{jid}/{key}_{attempt}", {}))
            audio = S._outputs(entry, "audio")
        except S.JobCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            S.log.warning("job %s %s failed: %s", jid, key, exc)
            audio = None
        if not audio:
            continue
        raw = S._take(audio[0], dest.with_name(f"{dest.stem}_{attempt}{dest.suffix}"))
        trimmed = dest.with_name(f"{dest.stem}_{attempt}t{dest.suffix}")
        keep_s = seconds + 0.6
        r = S._ffmpeg("-y", "-loglevel", "error", "-i", str(raw), "-t", f"{keep_s}",
                      "-af", f"afade=t=out:st={max(0.0, keep_s - 0.4)}:d=0.4", str(trimmed))
        cand = trimmed if r.returncode == 0 else Path(raw)
        if cand != Path(raw):
            Path(raw).unlink(missing_ok=True)
        try:
            v = studio.voice_seconds(str(cand), work)
        except Exception as exc:  # noqa: BLE001
            S.log.warning("job %s %s voice check skipped: %s", jid, key, exc)
            v = 0.0
        S.log.info("job %s %s: voice-like %.2f s (attempt %d)", jid, key, v, attempt + 1)
        if best is None or v < best_v:
            if best:
                Path(best).unlink(missing_ok=True)
            best, best_v = cand, v
        else:
            Path(cand).unlink(missing_ok=True)
        if v <= SFX_VOICE_LIMIT_S:
            break
    if best is None:
        return "", None
    rep["voice_s"] = round(best_v or 0.0, 2)
    note = None
    if best_v > SFX_VOICE_LIMIT_S:
        gated = studio.cut_voices(str(best), work, dest)
        if gated:
            Path(best).unlink(missing_ok=True)
            best = Path(gated)
            rep["cut"] = True
            note = f"{label}: its sound effect had voice-like babble in both tries; the voice-like parts were cut out"
    if Path(best) != dest:
        Path(best).replace(dest)
    return str(dest), note


SCORE_VOICE_LIMIT_S = 1.5     # voice-like seconds in a score that make it be made again


def instrumental_prompt(prompt: str) -> str:
    """A music prompt for an instrumental: the words about vocals taken out (an encoder reads "no vocals" as vocals)
    and the instruments asked for in plain words. Round 11's film score had 25 s of voice-like sound in 38 s."""
    text = re.sub(r"(?i)\b(?:no|without|zero)\s+(?:vocals?|voices?|singing|choir|lyrics)\b", "", prompt or "")
    text = re.sub(r"(?i)\b(?:vocals?|voices?|singing|singer|choir|choral|humming|chant(?:ing)?|lyrics|a cappella)\b", "", text)
    text = re.sub(r"\s+,", ",", re.sub(r"\s{2,}", " ", text)).strip(" ,.") or "gentle background music"
    return (f"Instrumental music: {text}. Played only on instruments (strings, piano, woodwinds, plucked strings, light "
            "percussion); a purely instrumental track.")


def gen_music(client, jid: str, prompt: str, seconds: float, seed: int, dest: Path,
              notes: Optional[list] = None, report: Optional[dict] = None) -> Optional[str]:
    """Background music or a film score, made as an instrumental and checked for voices: one more take on a new seed
    when it has voice-like sound; if that one has it too, the vocals are split off with the singer service (when there
    is one) and only the instrumental is kept. What happened goes into notes."""
    if dest.is_file():
        return str(dest)
    hi = S.SA3_MAX["medium"] - max(0.0, S.SA3_TAIL_PAD)
    length = round(min(hi, max(12.0, seconds + 1.5)), 2)
    work = studio._work(jid)
    best, best_v = None, None
    rep = report if report is not None else {}
    rep.update(prompt=instrumental_prompt(prompt), takes=0)
    for attempt, sd in enumerate((seed, seed + 61)):
        rep["takes"] = attempt + 1
        params = S._sa3_params(instrumental_prompt(prompt), "Music", length, "medium", False, None, sd, "bgm")
        key = "music" if not attempt else f"music_{attempt}"
        try:
            entry = S._comfy_exec(client, jid, key, lambda params=params, key=key: S.BUILDERS["sa3"](params, f"mcp/{jid}/{key}", {}))
            audio = S._outputs(entry, "audio")
        except S.JobCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            S.log.warning("job %s music failed: %s", jid, exc)
            audio = None
        if not audio:
            continue
        cand = S._take(audio[0], dest.with_name(f"{dest.stem}_{attempt}{dest.suffix}"))
        try:
            v = studio.voice_seconds(str(cand), work)
        except Exception as exc:  # noqa: BLE001
            S.log.warning("job %s music voice check skipped: %s", jid, exc)
            v = 0.0
        S.log.info("job %s %s: voice-like %.2f s in %.0f s of music (take %d)", jid, key, v, length, attempt + 1)
        if best is None or v < best_v:
            if best:
                Path(best).unlink(missing_ok=True)
            best, best_v = Path(cand), v
        else:
            Path(cand).unlink(missing_ok=True)
        if v <= SCORE_VOICE_LIMIT_S:
            break
    if best is None:
        return None
    rep["voice_s"] = round(best_v or 0.0, 2)
    if best_v > SCORE_VOICE_LIMIT_S:
        inst = _split_off_vocals(client, jid, best)
        if inst:
            Path(best).unlink(missing_ok=True)
            best = inst
            rep["split"] = True
            if notes is not None:
                notes.append(f"the music had voice-like singing in both takes ({best_v:.0f} s); the vocals were split "
                             "off and only the instrumental was kept")
        elif notes is not None:
            notes.append(f"the music has voice-like singing in both takes ({best_v:.0f} s of {length:.0f} s); there was no "
                         "way to split it off here (no singer service), so it was kept quieter")
            try:
                quiet = dest.with_name(dest.stem + "_quiet" + dest.suffix)
                if S._ffmpeg("-y", "-loglevel", "error", "-i", str(best), "-af", "volume=-8dB", str(quiet)).returncode == 0:
                    Path(best).unlink(missing_ok=True)
                    best = quiet
                    rep["quieter"] = True
            except Exception:  # noqa: BLE001
                pass
    Path(best).replace(dest)
    return str(dest)


def _split_off_vocals(client, jid: str, path: Path) -> Optional[Path]:
    """The instrumental of a music file, by the singer service's stem split (Mel-Band RoFormer), or None."""
    if not S.SINGER_URL:
        return None
    import reuse
    try:
        job = S._get(jid) or {}
        cid = reuse._child(jid, "music_stems", "separate_stems", song=reuse._as_upload(path, f"{jid}_score.wav"),
                           library=job.get("library") or "personal", name=(job.get("name") or "music") + "_score_stems")
        sj = reuse._run(client, jid, cid, "the music's vocal split")
        inst = reuse._file(sj, "instrumental_flac")
        if inst and Path(inst).is_file():
            out = path.with_name(path.stem + "_inst.flac")
            shutil.copyfile(inst, out)
            return out
    except S.JobCancelled:
        raise
    except Exception as exc:  # noqa: BLE001
        S.log.warning("job %s: vocal split of the music failed: %s", jid, exc)
    return None


def _music_prompt(music: str, tone: str) -> str:
    if music and music not in ("auto",):
        return music
    for pat, prompt in MUSIC_BY_TONE:
        if re.search(pat, tone or "", re.I):
            return prompt
    return DEFAULT_MUSIC


# ------------------------------------------------------------------ CPU steps (assembly)
def slot_times(speech: list, scenes: list[dict], intro: float = 0.0) -> list[tuple[float, float]]:
    """(start, length) of every scene's slot on the final timeline; the narration line starts LEAD after the start."""
    out, t = [], intro
    for i, sc in enumerate(scenes):
        d = (speech[i] or {}).get("dur") or 0
        slot = (LEAD + d + TAIL) if d else 0
        slot = max(slot, float(sc.get("duration") or 0), 1.5)
        out.append((round(t, 3), round(slot, 3)))
        t += slot
    return out


def narration_track(speech: list, slots: list, total: float, out: Path) -> Optional[Path]:
    ins, chains, labels = [], [], []
    for i, s in enumerate(speech):
        if not s:
            continue
        k = len(labels)
        ins += ["-i", s["path"]]
        chains.append(f"[{k}:a]aresample=48000,aformat=channel_layouts=mono,adelay={int((slots[i][0] + LEAD) * 1000)}:all=1[n{k}]")
        labels.append(f"[n{k}]")
    if not labels:
        return None
    mix = "".join(labels) + (f"amix=inputs={len(labels)}:normalize=0:duration=longest," if len(labels) > 1 else "anull,")
    fc = ";".join(chains) + ";" + mix + f"apad,atrim=0:{total:.3f},aformat=sample_fmts=s16:channel_layouts=mono[out]"
    S._ffmpeg_ok(*ins, "-filter_complex", fc, "-map", "[out]", "-ar", "48000", "-c:a", "flac", str(out),
                 what="narration track")
    return out


def caption_words(speech: list, texts: list[str], slots: list, work: Path) -> list[dict]:
    """Exact script words, timed by listening to each narration line (faster-whisper), offset onto the timeline."""
    words = []
    for i, s in enumerate(speech):
        if not s or not texts[i]:
            continue
        heard = []
        try:
            heard = studio.transcribe_words(s["path"], work)
        except Exception as exc:  # noqa: BLE001
            S.log.warning("caption timing for line %d failed: %s", i + 1, exc)
        if heard:
            toks = studio.align_lyrics(texts[i], heard)
        else:                                     # spread the words over the line by syllables
            toks = [{"w": w} for w in texts[i].split()]
            total = sum(studio._syl(t["w"]) for t in toks) or 1
            t = 0.0
            for tk in toks:
                d = s["dur"] * studio._syl(tk["w"]) / total
                tk["s"], tk["e"] = t, t + d
                t += d
        off = slots[i][0] + LEAD
        for k, tk in enumerate(toks):
            words.append({"w": tk["w"], "s": round(tk["s"] + off, 3), "e": round(tk["e"] + off, 3), "br": k == 0})
    return words


def headline_png(renderer, text: str, w: int, h: int, work: Path, key: str, p: dict, step: Optional[str] = None) -> Path:
    """A headline chip in the top-left corner (transparent PNG), kept clear of the captions at the bottom."""
    out = work / f"chip_{key}_{w}x{h}.png"
    renderer.still({"template": "callout", "transparent": True, "w": w, "h": h, "title": text, "step": step,
                    "boxes": [], "font": p.get("font"), "accent": p.get("accent")}, work, out)
    return out


def scene_graphic(renderer, sc: dict, w: int, h: int, slot: float, work: Path, key: str, p: dict, image=None) -> Path:
    """Animate the scene's slide. Entrances finish within a few seconds, so only those seconds are captured and the
    last frame is held (much faster); kinetic text, typed code and photo backgrounds animate the whole scene."""
    full = sc["template"] in ("kinetic", "code") or bool(image)
    anim = slot + XFADE if full else min(slot + XFADE, 4.5)
    spec = {"template": sc["template"], "w": w, "h": h, "duration": round(anim, 3), "theme": p.get("theme") or "dark",
            "font": p.get("font") or "modern", "accent": p.get("accent") or "#f5b700",
            "align": "center" if sc["template"] in ("title",) and h > w else "left"}
    for k in ("title", "subtitle", "text", "footer", "items", "columns", "chart", "unit"):
        if sc.get(k):
            spec[k] = sc[k]
    if image:
        spec["image"] = image
    if (p.get("captions") or "auto") != "none" and sc["template"] != "end_card":
        spec["safe_bottom"] = 0.3 if h > w else 0.18           # keep the slide's text clear of the captions
    out = work / f"g_{key}_{w}x{h}.mp4"
    spec["_mezz"] = True                 # 5.63.0: a scene of a longer video: a lossless work file (was x264 CRF 16)
    renderer.animation(spec, work, out, int(p.get("fps") or 30), progress=None)
    return out


def finish_outputs(jid: str, job: dict, fmt_files: dict, words: list[dict], p: dict, work: Path, notes: list,
                   extra_files: Optional[dict] = None) -> None:
    """Burn captions (per format), move the videos into the library and mark the job done."""
    dest = S._dest(job["library"], "video")
    base0 = f"{job['name']}_{jid[:8]}"
    files: dict = {}
    main = None
    style = p.get("captions") or "auto"
    for k, (fmt, raw) in enumerate(fmt_files.items()):
        key = "mp4" if k == 0 else f"{fmt}_mp4"
        base = dest / (base0 if k == 0 else f"{base0}_{fmt}")
        if style != "none" and words:
            st = style if style != "auto" else ("pop" if fmt == "vertical" else "clean")
            S._update(jid, progress=f"captions ({fmt})")
            paths = studio.burn_captions(str(raw), words, base, st, p.get("caption_font") or "bold",
                                         highlight=p.get("accent") or "#f5b700", position="bottom")
            out = paths["mp4"]
            if k == 0:
                files.update(srt=S._url(paths["srt"]), vtt=S._url(paths["vtt"]))
            else:                                      # same words and timing as the first format
                paths["srt"].unlink(missing_ok=True)
                paths["vtt"].unlink(missing_ok=True)
            paths["ass"].unlink(missing_ok=True)
            (base.parent / (base.name + "_words.json")).unlink(missing_ok=True)
        else:
            out = base.with_suffix(".mp4")
            studio.deliver(raw, out)             # 5.63.0: a lossless master is encoded here; anything else is moved
        files[key] = S._url(out)
        main = main or out
    files.update(extra_files or {})
    studio._done(jid, job, files, main, notes=notes)


def _route(jid: str, job: dict) -> str:
    """'gpu' or 'cpu': which part of the job this worker should run now."""
    return "cpu" if S.CURRENT_JOB.get("light") == jid else "gpu"


def _hand_to_cpu(jid: str) -> None:
    S._update(jid, phase="assemble", progress="waiting for the editing lane (CPU)")
    S._light_queue.put(jid)


# ------------------------------------------------------------------ create_explainer_video runner
def run_explainer(client, jid: str) -> None:
    job = S._get(jid)
    p = job["params"]
    if job["status"] != "running":
        S._update(jid, status="running", started=S.now())
    if _route(jid, job) == "cpu":
        return assemble_explainer(jid)
    if job.get("phase") == "assemble":           # resumed after a restart: the GPU part is already done
        return _hand_to_cpu(jid)
    prog = _progress(jid)
    prod = _prod(jid)
    parts = _parts_dir(job)
    if not prod.get("plan"):
        prog("writing the script and planning the scenes (local LLM)" if not p.get("scenes") else "checking the scenes")
        prod["plan"] = make_plan(p)
        _save_prod(jid, prod)
        (parts / "plan.json").write_text(json.dumps(prod["plan"], indent=1))
    plan = prod["plan"]
    scenes = plan["scenes"]
    try:
        speech = gen_speech(client, jid, [s["say"] for s in scenes], p["voice"], p["seed"], parts, prod)
        style = (plan.get("image_style") or "clean modern editorial illustration, soft light, rich colour").strip()
        imgs = prod.setdefault("images", {})
        todo = [(i, fmt) for i, sc in enumerate(scenes) if sc["visual"] == "image" for fmt in p["formats"]
                if f"{i}_{fmt}" not in imgs]
        for n, (i, fmt) in enumerate(todo):
            prog(f"pictures: {n + 1} of {len(todo)}")
            path = gen_image(client, jid, f"img{i:02d}{fmt[0]}", f"{scenes[i]['prompt']}. Style: {style}{NO_TEXT}",
                             ASPECT_OF[fmt], p["seed"] + 100 + i, parts / f"scene{i + 1:02d}_{fmt}.png")
            imgs[f"{i}_{fmt}"] = path
            _save_prod(jid, prod)
        if p.get("music") not in (None, "", "none") and not prod.get("music") and not p.get("inputs", {}).get("music"):
            slots = slot_times(speech, scenes)
            total = slots[-1][0] + slots[-1][1]
            prog("music bed")
            prod["music"] = gen_music(client, jid, _music_prompt(p["music"], p["tone"]), total, p["seed"] + 7,
                                      parts / "music.flac", notes=prod.setdefault("music_notes", []),
                                      report=prod.setdefault("sound_report", {}).setdefault("music", {})) or ""
            _save_prod(jid, prod)
    finally:
        S._comfy_free(client)   # voice, image and music models out of VRAM/RAM before the next GPU job
    _hand_to_cpu(jid)


def assemble_explainer(jid: str) -> None:
    job = S._get(jid)
    p = job["params"]
    prod = _prod(jid)
    plan = prod["plan"]
    scenes = plan["scenes"]
    speech = prod.get("speech") or [None] * len(scenes)
    slots = slot_times(speech, scenes)
    total = slots[-1][0] + slots[-1][1]
    prog = _progress(jid)
    work = _work(jid)
    notes = list(plan.get("notes") or [])
    renderer = studio.Renderer()
    try:
        narration = narration_track(speech, slots, total, work / "narration.flac")
        music = (p.get("inputs") or {}).get("music") or prod.get("music") or None
        if p.get("music") not in (None, "", "none") and not music:
            notes.append("The music bed could not be generated; the video has narration only.")
        fmt_files = {}
        fps = int(p.get("fps") or 30)
        for fmt in p["formats"]:
            w, h = studio.SIZES[fmt]
            clips, overlays = [], []
            for i, sc in enumerate(scenes):
                if studio._cancelled(jid):
                    raise S.JobCancelled()
                st, slot = slots[i]
                last = i == len(scenes) - 1
                length = slot + (0 if last else XFADE)          # the crossfade overlaps the next scene
                clip = {"duration": round(length, 3), "transition": "cut" if i == 0 else "fade",
                        "transition_seconds": XFADE, "volume": 0.0, "fit": "cover"}
                img = (prod.get("images") or {}).get(f"{i}_{fmt}") if sc["visual"] == "image" else None
                if sc["visual"] == "image" and not img:
                    sc = dict(sc, visual="graphic", template="kinetic" if not sc.get("title") else "title",
                              text=short_line(sc["say"], 12))
                    notes.append(f"scene {i + 1}: the picture failed twice, so a text slide is shown instead")
                prog(f"{fmt}: scene {i + 1} of {len(scenes)} ({sc['visual']})")
                if sc["visual"] == "graphic":
                    clip.update(src=str(scene_graphic(renderer, sc, w, h, slot, work, f"s{i}", p)), kind="video")
                elif sc["visual"] == "image":
                    clip.update(src=img, kind="image", motion=("zoom_in", "pan_right", "zoom_out", "pan_left")[i % 4])
                    if sc.get("title"):
                        overlays.append({"src": str(headline_png(renderer, sc["title"], w, h, work, f"s{i}", p)),
                                         "kind": "image", "start": st + 0.3, "end": st + slot - 0.1, "position": "full",
                                         "width": 1.0, "fade": 0.3})
                else:                                   # the user's own picture or clip
                    src, kind = sc["media_path"], sc["media_kind"]
                    clip.update(src=src, kind=kind, fit=p.get("media_fit") or "cover")
                    if kind == "video":
                        clip.update(trim_start=sc.get("trim_start") or 0, volume=0.8 if sc.get("keep_audio") else 0.0)
                    else:
                        clip["motion"] = "zoom_in"
                    if sc.get("title"):
                        overlays.append({"src": str(headline_png(renderer, sc["title"], w, h, work, f"s{i}", p)),
                                         "kind": "image", "start": st + 0.3, "end": st + slot - 0.1, "position": "full",
                                         "width": 1.0, "fade": 0.3})
                clips.append(clip)
            audio = []
            if narration:
                audio.append({"src": str(narration), "role": "voice", "start": 0, "volume": 1.0})
            if music:
                audio.append({"src": music, "role": "music", "start": 0, "volume": float(p.get("music_volume", 0.25)),
                              "loop": True, "duck": True, "fade_in": 1.0, "fade_out": 2.0})
            tl = {"size": fmt, "fps": fps, "clips": clips, "overlays": overlays, "texts": [], "audio": audio,
                  "keep_clip_audio": True, "loudness": "youtube", "font": p.get("font"), "accent": p.get("accent"),
                  # 5.63.0: with captions to burn in, the edit stays lossless and the burn-in is the one lossy encode
                  "master": (p.get("captions") or "auto") != "none"}
            raw = work / f"render_{fmt}.mp4"
            studio.render_timeline(tl, raw, work, lambda m, fmt=fmt: prog(f"{fmt}: {m}"), lambda: studio._cancelled(jid))
            fmt_files[fmt] = raw
        words = []
        if (p.get("captions") or "auto") != "none":
            prog("timing the captions")
            words = caption_words(speech, [s["say"] for s in scenes], slots, work)
        extra = {}
        parts = _parts_dir(job)
        if "landscape" in p["formats"] or "square" in p["formats"]:
            prog("thumbnail")
            first_img = next((v for k, v in sorted((prod.get("images") or {}).items()) if v and k.endswith("landscape")), None)
            title = plan.get("title") or scenes[0].get("title") or job["name"]
            thumb = parts / "thumbnail.png"
            renderer.still({"template": "thumbnail", "w": 1280, "h": 720, "title": title, "font": "bold",
                            "accent": p.get("accent") or "#f5b700", **({"image": first_img, "image_mode": "side"} if first_img else {})},
                           work, thumb)
            jpg = thumb.with_suffix(".jpg")
            S._ffmpeg_ok("-i", str(thumb), "-q:v", "3", str(jpg), what="thumbnail jpeg")
            extra["thumbnail_jpg"] = S._url(jpg)
        script_txt = parts / "script.txt"
        script_txt.write_text((plan.get("title") or "") + "\n\n" + "\n\n".join(s["say"] for s in scenes if s["say"]) + "\n")
        extra["script_txt"] = S._url(script_txt)
        if narration:
            nar = parts / "narration.flac"
            shutil.copyfile(narration, nar)
            extra["narration_flac"] = S._url(nar)
        kinds = {}
        for sc in scenes:
            kinds[sc.get("template") or sc["visual"]] = kinds.get(sc.get("template") or sc["visual"], 0) + 1
        notes.insert(0, f"{len(scenes)} scenes, {total:.0f} s, " + ", ".join(p["formats"]) + "; visuals: "
                     + ", ".join(f"{v} {k}" for k, v in kinds.items()))
        if plan.get("title"):
            notes.insert(1, f"title: {plan['title']}")
        notes += sound_note(prod, p.get("music") not in (None, "", "none"))
        notes.append("Parts (narration lines, pictures, plan.json, script) are kept in the _parts folder for re-edits "
                     "with edit_video.")
        finish_outputs(jid, job, fmt_files, words, p, work, notes, extra)
    finally:
        renderer.close()
        shutil.rmtree(work, ignore_errors=True)


# ------------------------------------------------------------------ create_tutorial_video
def _ease(t0: float, t1: float) -> str:
    """ffmpeg expression: 0 before t0, a smooth S-curve to 1 at t1."""
    u = f"clip((t-{t0:.3f})/{max(0.05, t1 - t0):.3f},0,1)"
    return f"({u}*{u}*(3-2*{u}))"


def _zoom_graph(inp: str, out: str, w: int, h: int, box: tuple, dur: float, fps: int, tag: str,
                z_in: float = 0.7, z_len: float = 0.9) -> Optional[str]:
    """Zoom smoothly towards box (fractions x, y, w, h of the frame) from z_in to z_in+z_len, hold, and back out over
    the last 0.8 s. None when the box is already big enough."""
    bx, by, bw, bh = box
    zmax = max(1.0, min(2.4, 0.62 / max(bw, 1e-3), 0.62 / max(bh, 1e-3)))
    if zmax < 1.08:
        return None
    out0 = max(z_in + z_len + 0.3, dur - 0.8)
    e = f"({_ease(z_in, z_in + z_len)}*(1-{_ease(out0, dur)}))"
    z = f"(1+{zmax - 1:.4f}*{e})"
    cx, cy = bx + bw / 2, by + bh / 2
    return studio.zoom_graph(inp, out, w, h, z, f"(SW*{cx:.4f}-{w}/2)", f"(SH*{cy:.4f}-{h}/2)", fps, dur, tag)


def map_box(b: dict, sw: int, sh: int, w: int, h: int, fit: str) -> dict:
    """A box in source fractions -> frame fractions after fitting the source into w x h (contain or cover)."""
    s = (min if fit != "cover" else max)(w / sw, h / sh)
    ox, oy = (w - sw * s) / 2, (h - sh * s) / 2
    return {"x": (ox + b["x"] * sw * s) / w, "y": (oy + b["y"] * sh * s) / h, "w": b["w"] * sw * s / w,
            "h": b["h"] * sh * s / h, "label": b.get("label")}


def find_text_box(image: str, query: str) -> Optional[dict]:
    """Where a piece of on-screen text is (OCR): the shortest line that contains it, as fractions of the picture."""
    info = S._probe(image)
    sw, sh = int(info.get("width") or 0), int(info.get("height") or 0)
    if not sw or not sh:
        return None
    best = None
    for ln in studio.ocr_lines(image):
        score = studio.text_match(query, ln["text"])
        if score >= 0.8:
            key = (-score, len(ln["text"]))
            if best is None or key < best[0]:
                best = (key, ln)
    if not best:
        return None
    ln = best[1]
    padx, pady = ln["h"] * 0.35, ln["h"] * 0.25
    return {"x": max(0, ln["x"] - padx) / sw, "y": max(0, ln["y"] - pady) / sh,
            "w": min(sw, ln["w"] + 2 * padx) / sw, "h": min(sh, ln["h"] + 2 * pady) / sh}


def tutorial_segment(step: dict, i: int, w: int, h: int, fps: int, dur: float, work: Path, renderer, p: dict) -> tuple[Path, list]:
    """One step: the screenshot/recording fitted to the frame, highlight boxes faded in, zoom to them, step badge."""
    src, kind = step["src_path"], step["src_kind"]
    warn = []
    fit = p.get("fit") or "contain"
    bg = "#0e1117"
    probe_src = src
    if kind == "video":                                       # boxes and OCR work on one frame of the recording
        probe_src = str(work / f"frame{i:02d}.png")
        S._ffmpeg_ok("-ss", f"{float(step.get('trim_start') or 0) + 0.5:.3f}", "-i", src, "-frames:v", "1", probe_src,
                     what=f"step {i + 1} frame")
    info = S._probe(probe_src)
    sw, sh = int(info.get("width") or w), int(info.get("height") or h)
    boxes = []
    for b in step.get("highlight") or []:
        if b.get("find"):
            fb = find_text_box(probe_src, b["find"])
            if not fb:
                warn.append(f"step {i + 1}: could not find \"{b['find']}\" on screen (no box drawn)")
                continue
            b = dict(fb, label=b.get("label"))
        boxes.append(map_box(b, sw, sh, w, h, fit))
    inputs, fc = [], []
    if kind == "image":
        inputs += ["-loop", "1", "-framerate", str(fps), "-t", f"{dur:.3f}", "-i", src]
        fc.append(f"[0:v]{studio.TO709},format=yuv444p,{studio._fit_filter(fit if fit != 'contain' else 'blur', w, h, bg)},fps={fps}[b0]")
    else:
        start = float(step.get("trim_start") or 0)
        length = (float(step["trim_end"]) - start) if step.get("trim_end") is not None else dur
        inputs += ["-ss", f"{start:.3f}", "-t", f"{min(length, dur) + 0.05:.3f}", "-i", src]
        vpre, _vtags = studio.to709(src)       # 5.63.0: an untagged SD recording is BT.601; the step is BT.709
        fc.append(f"[0:v]{vpre}{studio._fit_filter(fit if fit != 'contain' else 'blur', w, h, bg)},fps={fps},"
                  f"tpad=stop_mode=clone:stop_duration={dur + 1:.2f}[b0]")
    cur, n = "[b0]", 1
    if boxes:
        png = work / f"boxes{i:02d}_{w}x{h}.png"
        renderer.still({"template": "callout", "transparent": True, "w": w, "h": h, "boxes": boxes,
                        "shape": step.get("shape") or "box", "spotlight": step.get("spotlight", True),
                        "font": p.get("font"), "accent": p.get("accent")}, work, png)
        inputs += ["-loop", "1", "-framerate", str(fps), "-t", f"{dur:.3f}", "-i", str(png)]
        fc.append(f"[{n}:v]format=rgba,fade=t=in:st=0.35:d=0.35:alpha=1,{studio.TO709},format=yuva420p[cb]")
        fc.append(f"{cur}[cb]overlay=0:0:format=auto[b1]")
        cur, n = "[b1]", n + 1
        if step.get("zoom", True):
            u = min(w, h) / 100
            fpx = u * (4.4 if h > w * 1.1 else 3.6)                 # label font size (see the callout template)
            x0, y0, x1, y1 = 1.0, 1.0, 0.0, 0.0
            for b in boxes:                                        # each box plus where its label is drawn
                bx0, by0, bx1, by1 = b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]
                if b.get("label"):
                    lw = (len(b["label"]) * 0.62 * fpx + 1.2 * fpx) / w
                    lh = (2.1 * fpx + 2.5 * u) / h
                    if b["x"] + b["w"] / 2 > 0.5:
                        bx0 = min(bx0, bx1 - lw)
                    else:
                        bx1 = max(bx1, bx0 + lw)
                    if by1 + lh + 9 * u / h < (0.8 if h > w * 1.1 else 0.9):
                        by1 += lh
                    else:
                        by0 -= lh
                x0, y0, x1, y1 = min(x0, bx0), min(y0, by0), max(x1, bx1), max(y1, by1)
            m = 0.03
            x0, y0, x1, y1 = max(0, x0 - m), max(0, y0 - m), min(1, x1 + m), min(1, y1 + m)
            box = (x0, y0, x1 - x0, y1 - y0)
            g = _zoom_graph(cur, "[b2]", w, h, box, dur, fps, f"zm{i}")
            if g:
                fc.append(g)
                cur = "[b2]"
    if step.get("title"):
        chip = headline_png(renderer, step["title"], w, h, work, f"t{i}", p, step=str(step.get("number") or "") or None)
        inputs += ["-loop", "1", "-framerate", str(fps), "-t", f"{dur:.3f}", "-i", str(chip)]
        fc.append(f"[{n}:v]format=rgba,fade=t=in:st=0.1:d=0.35:alpha=1,{studio.TO709},format=yuva420p[ch]")
        fc.append(f"{cur}[ch]overlay=0:0:format=auto[b3]")
        cur, n = "[b3]", n + 1
    fc.append(f"{cur}setsar=1,format=yuv420p[v]")
    out = work / f"step{i:02d}_{w}x{h}.mp4"
    # 5.63.0: a step is a work file of the tutorial's timeline: lossless (was x264 CRF 17), always tagged BT.709
    S._ffmpeg_ok(*inputs, "-filter_complex", ";".join(fc), "-map", "[v]", "-t", f"{dur:.3f}", "-an", *studio.MEZZ_V,
                 *studio.TAG709, "-r", str(fps), str(out), what=f"step {i + 1}")
    return out, warn


def tutorial_scenes(p: dict) -> list[dict]:
    """Steps plus the optional intro title and outro end card, as scenes with say/duration."""
    scenes = []
    if p.get("title"):
        scenes.append({"kind": "intro", "say": p.get("intro") or "", "duration": 3.5 if not p.get("intro") else 0})
    for k, st in enumerate(p["steps"]):
        scenes.append(dict(st, kind="step", number=k + 1 if p.get("number_steps", True) else None))
    if p.get("outro"):
        scenes.append({"kind": "outro", "say": p.get("outro_say") or "", "duration": 3.5 if not p.get("outro_say") else 0})
    return scenes


def run_tutorial(client, jid: str) -> None:
    job = S._get(jid)
    p = job["params"]
    if job["status"] != "running":
        S._update(jid, status="running", started=S.now())
    if _route(jid, job) == "cpu":
        return assemble_tutorial(jid)
    if job.get("phase") == "assemble":
        return _hand_to_cpu(jid)
    prod = _prod(jid)
    parts = _parts_dir(job)
    scenes = tutorial_scenes(p)
    texts = [s.get("say") or "" for s in scenes]
    try:
        if any(texts):
            gen_speech(client, jid, texts, p["voice"], p["seed"], parts, prod)
        if p.get("music") not in (None, "", "none") and not prod.get("music") and not p.get("inputs", {}).get("music"):
            speech = prod.get("speech") or [None] * len(scenes)
            slots = slot_times(speech, scenes)
            _progress(jid)("music bed")
            prod["music"] = gen_music(client, jid, _music_prompt(p["music"], "calm"), slots[-1][0] + slots[-1][1] + 2,
                                      p["seed"] + 7, parts / "music.flac", notes=prod.setdefault("music_notes", []),
                                      report=prod.setdefault("sound_report", {}).setdefault("music", {})) or ""
            _save_prod(jid, prod)
    finally:
        if any(texts) or p.get("music") not in (None, "", "none"):
            S._comfy_free(client)
    _hand_to_cpu(jid)


def assemble_tutorial(jid: str) -> None:
    job = S._get(jid)
    p = job["params"]
    prod = _prod(jid)
    scenes = tutorial_scenes(p)
    speech = prod.get("speech") or [None] * len(scenes)
    fps = int(p.get("fps") or 30)
    # a recording sets its step's length when it is longer than what is said over it
    for i, sc in enumerate(scenes):
        if sc["kind"] == "step" and sc["src_kind"] == "video" and not sc.get("duration"):
            full = float(S._probe(sc["src_path"]).get("duration") or 0)
            end = float(sc["trim_end"]) if sc.get("trim_end") is not None else full
            sc["duration"] = max(0.5, end - float(sc.get("trim_start") or 0))
    slots = slot_times(speech, scenes)
    total = slots[-1][0] + slots[-1][1]
    prog = _progress(jid)
    work = _work(jid)
    notes = []
    renderer = studio.Renderer()
    try:
        narration = narration_track(speech, slots, total, work / "narration.flac")
        music = (p.get("inputs") or {}).get("music") or prod.get("music") or None
        fmt_files = {}
        for fmt in p["formats"]:
            w, h = studio.SIZES[fmt]
            clips = []
            for i, sc in enumerate(scenes):
                if studio._cancelled(jid):
                    raise S.JobCancelled()
                st, slot = slots[i]
                last = i == len(scenes) - 1
                length = slot + (0 if last else XFADE)
                prog(f"{fmt}: part {i + 1} of {len(scenes)}")
                clip = {"duration": round(length, 3), "transition": "cut" if i == 0 else "fade",
                        "transition_seconds": XFADE, "volume": 0.0, "fit": "cover", "kind": "video"}
                if sc["kind"] == "intro":
                    gs = {"template": "title", "title": p["title"], "subtitle": p.get("subtitle")}
                    clip["src"] = str(scene_graphic(renderer, gs, w, h, slot, work, "intro", p))
                elif sc["kind"] == "outro":
                    gs = {"template": "end_card", "title": p["outro"], "subtitle": p.get("outro_subtitle")}
                    clip["src"] = str(scene_graphic(renderer, gs, w, h, slot, work, "outro", p))
                else:
                    seg, warn = tutorial_segment(sc, i, w, h, fps, length, work, renderer, p)
                    if fmt == p["formats"][0]:
                        notes.extend(warn)
                    clip["src"] = str(seg)
                clips.append(clip)
            audio = []
            if narration:
                audio.append({"src": str(narration), "role": "voice", "start": 0, "volume": 1.0})
            if music:
                audio.append({"src": music, "role": "music", "start": 0, "volume": float(p.get("music_volume", 0.18)),
                              "loop": True, "duck": True, "fade_in": 1.0, "fade_out": 2.0})
            tl = {"size": fmt, "fps": fps, "clips": clips, "overlays": [], "texts": [], "audio": audio,
                  "keep_clip_audio": True, "loudness": "youtube", "font": p.get("font"), "accent": p.get("accent"),
                  # 5.63.0: with captions to burn in, the edit stays lossless and the burn-in is the one lossy encode
                  "master": (p.get("captions") or "auto") != "none"}
            raw = work / f"render_{fmt}.mp4"
            studio.render_timeline(tl, raw, work, lambda m, fmt=fmt: prog(f"{fmt}: {m}"), lambda: studio._cancelled(jid))
            fmt_files[fmt] = raw
        words = []
        texts = [s.get("say") or "" for s in scenes]
        if (p.get("captions") or "auto") != "none" and any(texts):
            prog("timing the captions")
            words = caption_words(speech, texts, slots, work)
        steps_n = sum(1 for s in scenes if s["kind"] == "step")
        notes.insert(0, f"{steps_n} step(s), {total:.0f} s, " + ", ".join(p["formats"]))
        notes += sound_note(prod, p.get("music") not in (None, "", "none"))
        extra = {}
        if narration:
            nar = _parts_dir(job) / "narration.flac"
            shutil.copyfile(narration, nar)
            extra["narration_flac"] = S._url(nar)
        finish_outputs(jid, job, fmt_files, words, p, work, notes, extra)
    finally:
        renderer.close()
        shutil.rmtree(work, ignore_errors=True)


# ------------------------------------------------------------------ tool definitions
VOICE_FIELDS = """voice: registered voice name or audio reference to clone (only people who agreed); or voice_description
  to design one (default: a clear, friendly narrator; it stays the same voice throughout). delivery: speaking style.
engine: voxcpm (default), breeze, ming or drama (see generate_speech)."""

EXPLAINER_DOC = """Finished narrated explainer / information video in one call: voiceover, animated slides with real
readable text (titles, lists, steps, numbers, charts, timelines, comparisons, quotes) and AI pictures timed to the
narration, ducked music bed, word captions, thumbnail. 16:9, 9:16 (Shorts/Reels) or both from one job.
Give ONE of: topic (the local LLM writes the script; put must-be-right facts in notes, and check script_txt),
  script (your narration word for word; the LLM picks visuals), or scenes: [{"say", "visual": "graphic" | "image" |
  "media", ...}] (graphic: template title|list|steps|stats|chart|timeline|comparison|quote|text|kinetic|code|end_card
  + make_graphic fields; image: prompt + optional title; media: media ref + optional title, trim_start, keep_audio;
  any: duration).
length: seconds for topic mode (15-600, 60). tone. format: landscape | vertical | square | both.
visuals: mixed | graphics (fastest) | images. image_style: one look for all pictures.
""" + VOICE_FIELDS + """
music: auto (default), none, a prompt, or an audio ref; music_volume 0.25. captions: auto | pop | karaoke | clean |
  boxed | none. theme, font, accent: slide look.
Result: mp4 (+ vertical_mp4), srt, vtt, thumbnail_jpg, script_txt, narration_flac; parts kept for edit_video."""

TUTORIAL_DOC = """Narrated tutorial / how-to video from screenshots or screen recordings (or slides + speaker notes):
per step narration, highlight boxes with labels, smooth zoom onto them, numbered step badges, captions, optional
title and end card.
steps: [{"src": image/video ref, "say": narration, "title": step headline, "highlight": [{"find": "Save"} (OCR finds
  the text on screen) or {"x", "y", "w", "h"} fractions 0-1, + "label"], "zoom" (true), "shape" box|circle,
  "spotlight" (true), "trim_start"/"trim_end", "duration"}] or plain refs.
title, subtitle, intro (narration over the title), outro, outro_subtitle, outro_say. number_steps (true).
fit: contain (default, whole screen) | cover. format: landscape | vertical | square | both.
""" + VOICE_FIELDS + """
music: none (default), auto, a prompt or a ref (music_volume 0.18). captions: auto | pop | karaoke | clean | boxed | none.
Recordings keep their own length when longer than the narration."""


def _voice_params(voice, voice_description, delivery, engine, library) -> dict:
    S._check_engine(engine, library)
    out = {"engine": engine, "style": S._check_text("delivery", delivery or "", 300, required=False) or None}
    if voice:
        v = S._resolve_voice(voice.strip(), library, engine, None, "voice")
        out.update(voice_key=v["voice_key"], path=v["path"], transcript=v["transcript"])
    else:
        out["description"] = S._check_text("voice_description", voice_description or "", 500, required=False) or DEFAULT_NARRATOR
    return out


def _music_param(music, params: dict) -> None:
    music = (music or "none").strip()
    if music.lower() in ("none", "off", "no", "false", ""):
        params["music"] = "none"
    elif music.lower() == "auto":
        params["music"] = "auto"
    elif S._is_media_ref(music):
        params["music"] = "file"
        params.setdefault("inputs", {})["music"] = S._media(music, "audio", "music")
    else:
        params["music"] = S._check_text("music", music, 500)


def register(server) -> None:
    global S
    S = server
    S.LOCAL_RUNNERS.update({"explainer": run_explainer, "tutorial": run_tutorial})
    S.MODEL_LICENSES.update({"Explainer / tutorial pipelines": "media-gen (uses VoxCPM2 / Breeze, FLUX 3 Klein, "
                                                               "Stable Audio, faster-whisper and the studio templates)"})

    @S.mcp.tool(description=EXPLAINER_DOC)
    def create_explainer_video(
        library: str,
        topic: Optional[str] = None,
        script: Optional[str] = None,
        scenes: Optional[list[dict | str]] = None,
        notes: Optional[str] = None,
        title: Optional[str] = None,
        length: int = 60,
        tone: str = "friendly and clear",
        format: Literal["landscape", "vertical", "square", "both"] = "landscape",
        visuals: Literal["mixed", "graphics", "images"] = "mixed",
        image_style: Optional[str] = None,
        voice: Optional[str] = None,
        voice_description: Optional[str] = None,
        delivery: Optional[str] = None,
        engine: Literal["voxcpm", "breeze", "ming", "drama"] = "voxcpm",
        music: str = "auto",
        music_volume: float = 0.25,
        captions: Literal["auto", "pop", "karaoke", "clean", "boxed", "none"] = "auto",
        theme: Literal["dark", "light", "bold"] = "dark",
        font: Literal["modern", "bold", "condensed", "elegant", "tech", "comic"] = "modern",
        accent: str = "#f5b700",
        seed: Optional[int] = None,
        name: Optional[str] = None,
    ) -> str:
        library = S._check_library(library)
        given = [k for k, v in (("topic", topic), ("script", script), ("scenes", scenes)) if v]
        if len(given) != 1:
            raise ValueError("give exactly one of topic, script or scenes")
        params = {"length": int(S._check_range("length", length, 15, 600)), "tone": S._check_text("tone", tone, 200),
                  "formats": FORMATS[format], "visuals": visuals, "captions": captions, "theme": theme, "font": font,
                  "accent": studio._hex(accent, "#f5b700"), "music_volume": float(S._check_range("music_volume", music_volume, 0, 1)),
                  "seed": S._seed(seed), "fps": 30,
                  "voice": _voice_params(voice, voice_description, delivery, engine, library)}
        for k, v in (("title", title), ("image_style", image_style), ("notes", notes)):
            if v:
                params[k] = S._check_text(k, v, 4000 if k == "notes" else 300)
        if topic:
            params["topic"] = S._check_text("topic", topic, 1000)
        if script:
            params["script"] = S._check_text("script", script, 12000)
        if scenes:
            if not 1 <= len(scenes) <= 40:
                raise ValueError("scenes must hold 1 to 40 entries")
            out = []
            for i, sc in enumerate(scenes):
                if isinstance(sc, str):
                    sc = {"say": sc}
                sc = clean_scene(sc, i, visuals)
                if sc["visual"] == "media":
                    sc["media_path"], sc["media_kind"] = studio._media_any(sc["media"], f"scenes[{i}].media")
                out.append(sc)
            params["scenes"] = out
        _music_param(music, params)
        label = S.SPEECH_LABELS.get(engine, engine)
        return S.submit(tool="create_explainer_video", workflow="explainer", kind="video", library=library,
                        name=S.slug(name or title or topic or " ".join((script or (params.get("scenes") or [{}])[0].get("say")
                                                                    or "").split()[:6]) or "explainer", "explainer"), params=params,
                        model_label=f"{label} + FLUX 3 Klein + Stable Audio + studio",
                        eta="about 3-10 minutes (voice and pictures on the GPU, then assembly on the CPU)")

    @S.mcp.tool(description=TUTORIAL_DOC)
    def create_tutorial_video(
        steps: list[dict | str],
        library: str,
        title: Optional[str] = None,
        subtitle: Optional[str] = None,
        intro: Optional[str] = None,
        outro: Optional[str] = None,
        outro_subtitle: Optional[str] = None,
        outro_say: Optional[str] = None,
        number_steps: bool = True,
        fit: Literal["contain", "cover"] = "contain",
        format: Literal["landscape", "vertical", "square", "both"] = "landscape",
        voice: Optional[str] = None,
        voice_description: Optional[str] = None,
        delivery: Optional[str] = None,
        engine: Literal["voxcpm", "breeze", "ming", "drama"] = "voxcpm",
        music: str = "none",
        music_volume: float = 0.18,
        captions: Literal["auto", "pop", "karaoke", "clean", "boxed", "none"] = "auto",
        font: Literal["modern", "bold", "condensed", "elegant", "tech", "comic"] = "modern",
        accent: str = "#f5b700",
        seed: Optional[int] = None,
        name: Optional[str] = None,
    ) -> str:
        library = S._check_library(library)
        if not 1 <= len(steps or []) <= 40:
            raise ValueError("steps must hold 1 to 40 entries")
        out = []
        for i, st in enumerate(steps):
            if isinstance(st, str):
                st = {"src": st}
            if not isinstance(st, dict) or not st.get("src"):
                raise ValueError(f"steps[{i}] needs a src (a screenshot, slide or screen recording)")
            path, kind = studio._media_any(st["src"], f"steps[{i}].src")
            item = {"src_path": path, "src_kind": kind, "say": _say_ok(st.get("say"), f"steps[{i}].say"),
                    "zoom": bool(st.get("zoom", True)), "spotlight": bool(st.get("spotlight", True)),
                    "shape": "circle" if str(st.get("shape") or "").lower() == "circle" else "box"}
            if st.get("title"):
                item["title"] = S._check_text(f"steps[{i}].title", st["title"], 120)
            for k in ("trim_start", "trim_end", "duration"):
                if st.get(k) is not None:
                    item[k] = float(S._check_range(f"steps[{i}].{k}", st[k], 0, 7200))
            hl = st.get("highlight") or st.get("highlights") or []
            if isinstance(hl, (dict, str)):
                hl = [hl]
            boxes = []
            for j, b in enumerate(hl[:6]):
                if isinstance(b, str):
                    b = {"find": b}
                if not isinstance(b, dict):
                    raise ValueError(f"steps[{i}].highlight[{j}] must be an object")
                lab = S._check_text("label", b.get("label") or "", 80, required=False) or None
                if b.get("find") or b.get("text"):
                    boxes.append({"find": str(b.get("find") or b.get("text"))[:120], "label": lab})
                    continue
                try:
                    x, y, w, h = (float(b[k]) for k in ("x", "y", "w", "h"))
                except (KeyError, TypeError, ValueError):
                    raise ValueError(f"steps[{i}].highlight[{j}] needs find, or x, y, w, h (fractions 0-1)")
                if max(x, y, w, h) > 1.0:          # pixels: convert using the source size
                    info = S._probe(path) if kind == "image" else S._probe(path)
                    sw, sh = float(info.get("width") or 1), float(info.get("height") or 1)
                    x, w, y, h = x / sw, w / sw, y / sh, h / sh
                if not (0 <= x < 1 and 0 <= y < 1 and 0 < w <= 1 and 0 < h <= 1):
                    raise ValueError(f"steps[{i}].highlight[{j}]: x, y, w, h must be fractions of the picture (0-1)")
                boxes.append({"x": x, "y": y, "w": w, "h": h, "label": lab})
            item["highlight"] = boxes
            out.append(item)
        params = {"steps": out, "number_steps": bool(number_steps), "fit": fit, "formats": FORMATS[format],
                  "captions": captions, "font": font, "accent": studio._hex(accent, "#f5b700"),
                  "music_volume": float(S._check_range("music_volume", music_volume, 0, 1)), "seed": S._seed(seed),
                  "fps": 30, "voice": _voice_params(voice, voice_description, delivery, engine, library)}
        for k, v in (("title", title), ("subtitle", subtitle), ("outro", outro), ("outro_subtitle", outro_subtitle)):
            if v:
                params[k] = S._check_text(k, v, 160)
        for k, v in (("intro", intro), ("outro_say", outro_say)):
            if v:
                params[k] = _say_ok(v, k)
        _music_param(music, params)
        return S.submit(tool="create_tutorial_video", workflow="tutorial", kind="video", library=library,
                        name=S.slug(name or title or "tutorial", "tutorial"), params=params,
                        model_label=S.SPEECH_LABELS.get(engine, engine) + " + studio",
                        eta="about 2-6 minutes (narration on the GPU, then assembly on the CPU)")
