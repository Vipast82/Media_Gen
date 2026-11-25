"""
story: Phase 3 (v5.8) - characters, talking presenters and short films.

  saved characters        per library: name, description, reference picture, voice. Used by name in create_comic,
                          create_short_film and create_presenter_video (the console's Characters page manages them).
  create_presenter_video  a talking host from one photo: narration in a voice, cut at pauses into <=9 s segments,
                          alternating medium / close-up framing, lip-synced with LTX-2.3 (a create_music_video step on
                          the narration), then optional music and captions.
  create_short_film       idea, script or shot list -> character bible (reference portraits made for characters
                          without one) -> voiced dialogue -> keyframes from the references -> lip-synced dialogue
                          shots + animated action shots (LTX-2.3) -> sound effects + score -> edit + subtitles.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Literal, Optional

import kit
import producer
import studio

S = None  # the server module, set by register()

ANGLES = ["medium shot from the waist up", "close-up on the face and shoulders"]
TIMELINE_SIZE = {"720p": "hd", "720p_vertical": "hd_vertical", "480p": "sd", "480p_vertical": "sd_vertical", "square": "sd_square"}
FILM_LOOK = "cinematic film still, natural light, shallow depth of field, rich colour"


# ================================================================== saved characters
def _char_dir(library: str) -> Path:
    d = S.STATE_DIR / "characters" / library
    d.mkdir(parents=True, exist_ok=True)
    return d


def character_key(name: str) -> str:
    return S.slug(name, "character")[:40]


def list_characters(library: Optional[str] = None) -> list[dict]:
    out = []
    for lib in ([library] if library else S.library_names()):
        d = S.STATE_DIR / "characters" / lib
        if not d.is_dir():
            continue
        for f in sorted(d.glob("*.json")):
            try:
                rec = json.loads(f.read_text())
            except json.JSONDecodeError:
                continue
            rec["library"] = lib
            out.append(rec)
    return out


def load_character(library: str, name: str) -> Optional[dict]:
    f = _char_dir(library) / f"{character_key(name)}.json"
    if not f.is_file():
        return None
    rec = json.loads(f.read_text())
    rec["library"] = library
    return rec


def save_character(library: str, name: str, description: str = "", image: Optional[str] = None,
                   voice: Optional[str] = None, voice_description: Optional[str] = None) -> dict:
    """Create or update a saved character. image: any media reference (copied into the character store)."""
    library = S._check_library(library)
    name = re.sub(r"\s+", " ", str(name or "")).strip()[:40]
    if not name:
        raise ValueError("a character needs a name")
    key = character_key(name)
    d = _char_dir(library)
    old = load_character(library, name) or {}
    rec = {"name": name, "key": key, "description": S._check_text("description", description or "", 600, required=False)
           or old.get("description", ""), "created": old.get("created") or S.now(), "updated": S.now()}
    if image:
        src = Path(S._media(image, "image", "image"))
        for f in d.glob(f"{key}.*"):
            if f.suffix != ".json":
                f.unlink()
        dst = d / f"{key}{src.suffix.lower() or '.png'}"
        shutil.copyfile(src, dst)
        rec["image"] = str(dst)
    elif old.get("image"):
        rec["image"] = old["image"]
    if voice is not None:
        voice = voice.strip()
        if voice and not S._load_voice(library, voice):
            raise ValueError(f"no voice named '{voice}' in the {library} library (register it first)")
        rec["voice"] = voice
    else:
        rec["voice"] = old.get("voice", "")
    rec["voice_description"] = (voice_description if voice_description is not None else old.get("voice_description", "")) or ""
    (d / f"{key}.json").write_text(json.dumps(rec, indent=1))
    rec["library"] = library
    return rec


def delete_character(library: str, name: str) -> bool:
    d = _char_dir(library)
    key = character_key(name)
    hit = False
    for f in d.glob(f"{key}.*"):
        f.unlink()
        hit = True
    return hit


def resolve_characters(spec, library: str) -> dict:
    """characters as given to a tool -> {name: {description, image (path or None), voice_ref, voice_description}}.
    Accepts a list of saved character names, or {name: description | saved name | {image, description, voice,
    voice_description}}. A bare name that matches a saved character uses everything saved for it."""
    out = {}
    if not spec:
        return out
    if isinstance(spec, str):
        spec = [x.strip() for x in spec.split(",") if x.strip()]
    if isinstance(spec, list):
        # names, or [{"name": "Fox", "description": ...}] (a shape chat models often send)
        spec = {(str(x.get("name") or "").strip() if isinstance(x, dict) else str(x)):
                ({k: v for k, v in x.items() if k != "name"} if isinstance(x, dict) else "") for x in spec}
        if "" in spec:
            raise ValueError('characters: each entry in the list needs a "name"')
    if not isinstance(spec, dict):
        raise ValueError("characters must be a list of saved character names or an object of name -> description")
    for name, val in spec.items():
        name = str(name).strip()[:40]
        saved = load_character(library, name)
        if isinstance(val, str) and val.strip() and not saved:
            saved = load_character(library, val.strip())          # {"Hero": "fox"} -> the saved character "fox"
        entry = {"description": "", "image": None, "voice_ref": None, "voice_description": None}
        if saved:
            entry.update(description=saved.get("description", ""), image=saved.get("image"),
                         voice_ref=saved.get("voice") or None, voice_description=saved.get("voice_description") or None)
        if isinstance(val, str) and val.strip() and not (saved and val.strip().lower() in (name.lower(), saved["name"].lower())):
            if not (saved and load_character(library, val.strip())):
                entry["description"] = S._check_text(f"characters.{name}", val, 400)
        elif isinstance(val, dict):
            if val.get("description"):
                entry["description"] = S._check_text(f"characters.{name}.description", val["description"], 400)
            if val.get("image"):
                entry["image"] = S._media(val["image"], "image", f"characters.{name}.image")
            if val.get("voice"):
                entry["voice_ref"] = str(val["voice"])
            if val.get("voice_description"):
                entry["voice_description"] = str(val["voice_description"])[:300]
        elif not saved and not (isinstance(val, str) and val.strip()):
            raise ValueError(f"characters: '{name}' is not a saved character in the {library} library; give a "
                             "description or save the character first")
        out[name] = entry
    return out


def cast_for(chars: dict, speakers: set, engine: str, library: str, narrator: Optional[dict] = None) -> dict:
    cast = {}
    for who in sorted(speakers):
        if who == "__narrator":
            cast[who] = narrator or producer._voice_params(None, None, None, engine, library)
            continue
        c = chars.get(who) or {}
        cast[who] = producer._voice_params(c.get("voice_ref"), c.get("voice_description") or (
            None if c.get("voice_ref") else f"a natural, distinct voice that suits {who}: {(c.get('description') or '')[:200]}"),
            None, engine, library)
    return cast


# ================================================================== create_presenter_video
def presenter_segments(path: str, total: float) -> list[tuple[float, float]]:
    segs = kit.split_at_pauses(path, total, limit=8.6)
    out = []
    for a, b in segs:                      # LTX shots are 1-10 s; fold a tiny last piece into the one before
        if out and b - a < 1.2:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def run_presenter(client, jid: str) -> None:
    job = S._get(jid)
    p = job["params"]
    if job["status"] != "running":
        S._update(jid, status="running", started=S.now())
    if producer._route(jid, job) == "cpu":
        return finish_presenter(client, jid)
    if job.get("phase") == "assemble":
        return producer._hand_to_cpu(jid)
    prod = _prod(jid)
    parts = producer._parts_dir(job)
    prog = producer._progress(jid)
    # 1. the narration
    if not prod.get("narration"):
        if p.get("inputs", {}).get("audio"):
            nar = parts / "narration.flac"
            S._ffmpeg_ok("-i", p["inputs"]["audio"], "-ac", "1", "-ar", "48000", "-c:a", "flac", str(nar), what="narration")
        else:
            lines = p["lines"]
            speech = producer.gen_speech(client, jid, lines, p["voice"], p["seed"], parts, prod)
            items, t = [], 0.4
            for s in speech:
                items.append((s["path"], t))
                t += s["dur"] + 0.35
            nar = kit.place_audio(items, t + 0.9, parts / "narration.flac")
            S._comfy_free(client)
        if float(S._probe(nar).get("duration") or 0) < 5.5:      # the lip-sync step needs at least 5 s of audio
            padded = parts / "narration_padded.flac"
            S._ffmpeg_ok("-y", "-i", str(nar), "-af", "apad=whole_dur=5.5", "-c:a", "flac", str(padded), what="narration pad")
            nar = padded
        prod["narration"] = str(nar)
        _save(jid, prod)
    nar = prod["narration"]
    total = float(S._probe(nar).get("duration") or 0)
    # 2. the lip-synced video: a create_music_video step on the narration
    if not prod.get("video_job"):
        segs = presenter_segments(nar, total)
        shots = []
        for i, (a, b) in enumerate(segs):
            angle = ANGLES[i % 2] if p.get("angles", True) else ANGLES[0]
            shots.append({"start": round(a, 3), "end": round(b, 3), "type": "performance",
                          "scene": f"talking directly to the camera, {angle}, {p['setting']}",
                          "motion": "The person speaks directly to the camera with natural expressions and small hand "
                                    "gestures, lips perfectly synced to the speech, steady camera"})
        spec = S.capture_job("create_music_video", song=S._url(Path(nar)), singer_image=p["photo_ref"], shots=shots,
                             style=p.get("style"), resolution=p["resolution"], library=job["library"], seed=p["seed"],
                             name=job["name"])
        prod["video_job"] = S.create_child(jid, spec)
        _save(jid, prod)
        kit._add_child(jid, prod["video_job"])
    prog(f"lip-synced video (job {prod['video_job']})")
    S.run_child(client, prod["video_job"], "the presenter video")
    if p.get("music") not in (None, "", "none") and not prod.get("music") and not (p.get("inputs") or {}).get("music"):
        prog("music bed")
        prod["music"] = producer.gen_music(client, jid, producer._music_prompt(p["music"], "calm"), total + 2,
                                           p["seed"] + 7, parts / "music.flac") or ""
        _save(jid, prod)
        S._comfy_free(client)
    producer._hand_to_cpu(jid)


def finish_presenter(client, jid: str) -> None:
    job = S._get(jid)
    p = job["params"]
    prod = _prod(jid)
    video = S._get(prod["video_job"])
    work = studio._work(jid)
    prog = producer._progress(jid)
    notes, files = [], {}
    try:
        src = S._url_to_path(video["files"]["mp4"])
        cur = src
        music = (p.get("inputs") or {}).get("music") or prod.get("music")
        if music:
            prog("adding the music bed")
            dur = float(S._probe(src).get("duration") or 0)
            tl = {"size": TIMELINE_SIZE[p["resolution"]],
                  "fps": 24, "clips": [{"src": str(src), "kind": "video", "duration": dur, "fit": "cover", "volume": 1.0}],
                  "overlays": [], "texts": [], "keep_clip_audio": True, "loudness": "youtube",
                  "audio": [{"src": music, "role": "music", "start": 0, "volume": float(p.get("music_volume", 0.18)),
                             "loop": True, "duck": True, "fade_in": 1.0, "fade_out": 2.0}]}
            cur = work / "with_music.mp4"
            studio.render_timeline(tl, cur, work, prog, lambda: studio._cancelled(jid))
        base = S._dest(job["library"], "video") / f"{job['name']}_{jid[:8]}"
        if p.get("captions", "auto") != "none":
            prog("captions")
            heard = studio.transcribe_words(prod["narration"], work)
            words = studio.align_lyrics(p["script"], heard) if p.get("script") and heard else heard
            if words:
                vertical = "vertical" in p["resolution"]
                style = p["captions"] if p["captions"] != "auto" else ("pop" if vertical else "clean")
                paths = studio.burn_captions(str(cur), words, base, style, highlight=p.get("accent") or "#f5b700",
                                             position="bottom")
                files.update(mp4=S._url(paths["mp4"]), srt=S._url(paths["srt"]), vtt=S._url(paths["vtt"]))
                paths["ass"].unlink(missing_ok=True)
                (base.parent / (base.name + "_words.json")).unlink(missing_ok=True)
            else:
                notes.append("no words were heard in the narration, so there are no captions")
        if "mp4" not in files:
            out = base.with_suffix(".mp4")
            shutil.copyfile(cur, out)
            files["mp4"] = S._url(out)
        files["uncaptioned_mp4"] = video["files"]["mp4"]
        files["narration_flac"] = S._url(Path(prod["narration"]))
        n = sum(1 for k in video["files"] if k.endswith("_keyframe"))
        notes.insert(0, f"{n} segment(s), {float(S._probe(S._url_to_path(files['mp4'])).get('duration') or 0):.0f} s; "
                        f"lip-sync step {prod['video_job']}")
        studio._done(jid, job, files, S._url_to_path(files["mp4"]), notes=notes)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _prod(jid: str) -> dict:
    return (S._get(jid) or {}).get("prod") or {}


def _save(jid: str, prod: dict) -> None:
    S._update(jid, prod=prod)


# ================================================================== create_short_film
FILM_RULES = """Shot fields: "scene" (what the camera sees: setting, who, what they do; no text on screen),
"characters" (names in the shot), "speaker" (name or null), "line" (what the speaker says, <= 20 words, or null),
"delivery" (how it is said), "camera" (e.g. "slow push in", "static wide", "handheld close-up"), "duration"
(seconds, 2-8; a dialogue shot must fit its line), "sound" (a sound effect, or null).
Rules: only the speaker talks in a dialogue shot and is clearly visible (medium or close-up); open with an
establishing shot; vary shot sizes; keep every character's look the same; total close to the target length."""


def plan_film(p: dict) -> dict:
    sec = p["length"]
    names = ", ".join(f"{n}: {c.get('description') or 'as saved'}" for n, c in p["characters"].items()) or "invent them"
    system = ("You are a film director planning a short film shot by shot. Answer with one JSON object only: "
              '{"title", "style": one visual style for every shot, "characters": [{"name", "description": looks, '
              'clothes, age, species, "voice_description"}], "shots": [...]}.\n' + FILM_RULES)
    if p.get("script"):
        user = (f"Turn this script into shots, keeping every spoken line word for word:\n{p['script']}\n"
                f"Characters: {names}. Tone: {p['tone']}.")
    else:
        n_shots = max(3, round(sec / 4.5))
        silent = bool(re.search(r"\b(silent|no (dialogue|talking|words|lines)|without (dialogue|words))\b",
                                str(p["story"]), re.I))
        talk = ("It is a silent film: no spoken lines." if silent else
                f"The characters talk: about {max(1, round(n_shots * 0.4))} of the shots are dialogue shots with a "
                "spoken line (speaker and line set), the rest are action or reaction shots.")
        user = (f"Story idea: {p['story']}\nCharacters: {names}. Tone: {p['tone']}. Length: about {sec} seconds, "
                f"about {n_shots} shots. {talk}")
        plan = producer._llm_json(system, user, max_tokens=6000, temperature=0.7)
        spoken = [sh for sh in (plan or {}).get("shots") or [] if isinstance(sh, dict) and sh.get("speaker")
                  and str(sh.get("line") or "").strip()]
        if not silent and not spoken:                  # the writer left everyone mute: ask once more, firmly
            plan = producer._llm_json(system, user + " The first answer had no spoken lines at all; this time give "
                                      "the dialogue shots a speaker and a line.", max_tokens=6000, temperature=0.7)
        return plan
    return producer._llm_json(system, user, max_tokens=6000, temperature=0.7)


def parse_script(text: str) -> list[dict]:
    """Plain script without the LLM: 'NAME: line' -> dialogue shots, other lines -> action shots."""
    shots, ctx = [], ""
    for raw in text.splitlines():
        ln = raw.strip()
        if not ln:
            continue
        m = re.match(r"^([A-Z][\w .'-]{0,30}):\s*(.+)$", ln)
        if m:
            who, line = m.group(1).strip(), m.group(2).strip()
            delivery = None
            dm = re.match(r"^\(([^)]{1,60})\)\s*(.+)$", line)
            if dm:
                delivery, line = dm.group(1), dm.group(2)
            shots.append({"scene": f"{who} speaking. {ctx}".strip(), "characters": [who], "speaker": who, "line": line,
                          "delivery": delivery, "camera": "medium close-up", "duration": 4})
        else:
            ctx = ln.strip("()[]")
            shots.append({"scene": ctx, "characters": [], "camera": "slow cinematic camera move", "duration": 4})
    return shots


def clean_shot(s: dict, i: int, chars: dict) -> dict:
    if not isinstance(s, dict):
        raise ValueError(f"shots[{i}] must be an object")
    out = {"scene": S._check_text(f"shots[{i}].scene", s.get("scene") or s.get("action") or "", 800)}
    names = [str(x).strip() for x in (s.get("characters") or []) if str(x).strip()][:4]
    sp = str(s.get("speaker") or "").strip() or None
    line = str(s.get("line") or "").strip() or None
    if line and not sp:
        sp = names[0] if names else None
    if sp and sp not in names:
        names.insert(0, sp)
    out.update(characters=names, speaker=sp if line else None, line=line[:300] if line else None,
               delivery=(str(s.get("delivery") or "").strip()[:100] or None),
               camera=(str(s.get("camera") or "").strip()[:120] or None),
               sound=(str(s.get("sound") or "").strip()[:200] or None))
    try:
        out["duration"] = max(2.0, min(8.0, float(s.get("duration") or 4)))
    except (TypeError, ValueError):
        out["duration"] = 4.0
    return out


def film_plan(p: dict) -> dict:
    notes = []
    if p.get("shots"):
        return {"title": p.get("title") or "", "style": p.get("style") or "", "characters": {}, "shots": p["shots"], "notes": notes}
    raw = None
    if S._llm_ready():
        for attempt in range(2):
            try:
                raw = plan_film(p)
                if raw.get("shots"):
                    break
            except Exception as exc:  # noqa: BLE001
                notes.append(f"the local LLM could not plan the film ({str(exc)[:100]})")
                raw = None
    if not raw:
        if not p.get("script"):
            raise RuntimeError("planning a film from an idea needs the local LLM; pass script or shots instead")
        raw = {"shots": parse_script(p["script"])}
        notes.append("planned from the script without the LLM: simple framing")
    canon = {n.lower(): n for n in p["characters"]}     # "BADGER" in the script and "Badger" from the LLM are one

    def name_of(n):
        n = str(n).strip()[:40]
        return canon.setdefault(n.lower(), n)
    chars_new = {}
    for c in raw.get("characters") or []:
        if isinstance(c, dict) and c.get("name"):
            n = name_of(c["name"])
            if n not in p["characters"]:
                chars_new[n] = {"description": str(c.get("description") or "")[:400], "image": None,
                                "voice_ref": None, "voice_description": str(c.get("voice_description") or "")[:300] or None}
    known = set(p["characters"]) | set(chars_new)
    shots = []
    for i, s in enumerate(raw.get("shots") or []):
        try:
            sh = clean_shot(s, i, known)
        except ValueError:
            continue
        sh["characters"] = list(dict.fromkeys(name_of(n) for n in sh["characters"]))
        if sh.get("speaker"):
            sh["speaker"] = name_of(sh["speaker"])
        for n in sh["characters"]:
            if n not in known:
                chars_new[n] = {"description": "", "image": None, "voice_ref": None, "voice_description": None}
                known.add(n)
        shots.append(sh)
    if not shots:
        raise RuntimeError("the film plan has no usable shots")
    if p.get("story"):
        notes.append("The script was written by the local LLM: read it in plan.json / script.txt.")
    return {"title": p.get("title") or raw.get("title") or "", "style": p.get("style") or raw.get("style") or "",
            "characters": chars_new, "shots": shots[:30], "notes": notes}


def run_film(client, jid: str) -> None:
    job = S._get(jid)
    p = job["params"]
    if job["status"] != "running":
        S._update(jid, status="running", started=S.now())
    if producer._route(jid, job) == "cpu":
        return assemble_film(jid)
    if job.get("phase") == "assemble":
        return producer._hand_to_cpu(jid)
    prod = _prod(jid)
    parts = producer._parts_dir(job)
    prog = producer._progress(jid)
    if not prod.get("plan"):
        prog("planning the shots" + (" (local LLM)" if not p.get("shots") else ""))
        prod["plan"] = film_plan(p)
        _save(jid, prod)
        (parts / "plan.json").write_text(json.dumps(prod["plan"], indent=1))
    plan = prod["plan"]
    shots = plan["shots"]
    chars = dict(p["characters"])
    chars.update(plan.get("characters") or {})
    style = plan.get("style") or FILM_LOOK
    aspect = S.VIDEO_ASPECT[p["resolution"]]
    try:
        # 1. character bible: a reference portrait for every character without a picture
        refs = prod.setdefault("refs", {})
        for n, c in chars.items():
            if c.get("image") or refs.get(n):
                continue
            prog(f"character reference: {n}")
            dest = parts / f"character_{character_key(n)}.png"
            prompt = (f"Character reference portrait of {n}: {c.get('description') or n}. Full body and face clearly "
                      f"visible, neutral pose, plain light grey background, {style}" + producer.NO_TEXT)
            refs[n] = producer.gen_image(client, jid, f"ref_{character_key(n)}", prompt, "3:4", p["seed"] + 900 + len(refs), dest, megapixels=1.0) or ""
            _save(jid, prod)
        for n, path in refs.items():
            if path:
                chars.setdefault(n, {})["image"] = path
        # 2. voices for every line
        lines = [{"panel": i, "kind": "bubble", "k": 0, "who": s["speaker"], "text": s["line"], "style": s.get("delivery")}
                 for i, s in enumerate(shots) if s.get("line")]
        speech = []
        if lines:
            cast = cast_for(chars, {ln["who"] for ln in lines}, p["engine"], job["library"])
            speech = kit.gen_cast(client, jid, lines, cast, p["engine"], p["seed"], parts, prod)
        by_shot = {ln["panel"]: speech[k] for k, ln in enumerate(lines)}
        # 3. keyframes (Klein, with the characters' references) - all first, so the video model loads once
        steps = prod.setdefault("shots", [{} for _ in shots])
        for i, s in enumerate(shots):
            dur = s["duration"]
            if by_shot.get(i):                         # a dialogue shot lasts at least as long as its line
                dur = max(dur, min(S.LTX_MAX_SECONDS, by_shot[i]["dur"] + 0.8))
            steps[i]["duration"] = round(dur, 2)
            if steps[i].get("keyframe") and Path(steps[i]["keyframe"]).is_file():
                continue
            prog(f"keyframes: {i + 1} of {len(shots)}")
            panel = {"scene": f"{s['scene']}. Framing: {s.get('camera') or 'cinematic'}", "characters": s["characters"]}
            kp = {k: {"description": v.get("description") or k, "image": v.get("image")} for k, v in chars.items()}
            steps[i]["keyframe"] = kit.gen_panel(client, jid, i, panel, kp, style + ", " + FILM_LOOK, aspect, p["seed"],
                                                 parts / f"shot{i + 1:02d}_keyframe.png") or ""
            if not steps[i]["keyframe"]:
                raise RuntimeError(f"the keyframe for shot {i + 1} failed twice")
            _save(jid, prod)
        # 4. clips: dialogue shots lip-sync to their line (LTX-2.3), the others animate their keyframe (LTX-2.5 when
        # installed). Dialogue shots go first so the big model family switches only once.
        for i in sorted(range(len(shots)), key=lambda k: not by_shot.get(k)):
            s = shots[i]
            if steps[i].get("clip") and Path(steps[i]["clip"]).is_file():
                continue
            if studio._cancelled(jid):
                raise S.JobCancelled()
            prog(f"video clips: {i + 1} of {len(shots)}" + (" (dialogue, lip-sync)" if by_shot.get(i) else ""))
            dur = steps[i]["duration"]
            kf = S._comfy_upload(client, steps[i]["keyframe"], f"mcp_{jid}_kf{i:02d}.png")
            names = {"image": kf}
            cam = s.get("camera") or "subtle cinematic camera movement"
            if by_shot.get(i):
                line_wav = parts / f"shot{i + 1:02d}_line.wav"
                S._ffmpeg_ok("-i", by_shot[i]["path"], "-af", f"adelay=250:all=1,apad=pad_dur={S.AUDIO_PAD_SECONDS}",
                             "-ar", "48000", "-ac", "2", str(line_wav), what="dialogue audio")
                names["audio"] = S._comfy_upload(client, str(line_wav), f"mcp_{jid}_line{i:02d}.wav")
                prompt = (f"{s['speaker']} speaks to the other person{(' ' + s['delivery']) if s.get('delivery') else ''}, "
                          f"lips perfectly synced to the speech, natural expressions. {s['scene']}. {cam}. {style}")
                cp = {"mode": "ia2v", "prompt": prompt, "enhance": False, "audio_start": 0.0}
            else:
                cp = {"mode": "i2v", "prompt": f"{s['scene']}. {cam}. {style}", "enhance": False}
            cp.update(resolution=p["resolution"], fps=24, duration=dur, seed=int(p["seed"]) + 77 * i)
            if S._llm_ready():
                try:
                    text, _ = S._video_prompt(jid, f"clip{i}", cp["prompt"], steps[i]["keyframe"])
                    cp["prompt"] = text
                except Exception:  # noqa: BLE001
                    pass
            clip = parts / f"shot{i + 1:02d}.mp4"
            for attempt in range(2):
                try:
                    cpa = dict(cp, seed=cp["seed"] + attempt * 1000)
                    entry = S._comfy_exec(client, jid, f"clip{i}_{attempt}",
                                          lambda cpa=cpa: S.build_ltx(cpa, f"mcp/{jid}/clip{i:02d}", names))
                    vids = S._outputs(entry, "images")
                    if not vids:
                        raise RuntimeError("no video returned")
                    S._take(vids[0], clip)
                    steps[i]["clip"] = str(clip)
                    break
                except S.JobCancelled:
                    raise
                except Exception as exc:  # noqa: BLE001
                    if attempt == 1:
                        raise RuntimeError(f"video clip for shot {i + 1} failed twice: {exc}")
            _save(jid, prod)
        # 5. sound effects and the score
        sfx = prod.setdefault("sfx", {})
        for i, s in enumerate(shots):
            if s.get("sound") and str(i) not in sfx:
                prog(f"sound effect for shot {i + 1}")
                params = S._sa3_params(s["sound"], "SFX", min(6.0, steps[i]["duration"]), S.pipeline_sfx_model(), None, None,
                                       p["seed"] + 500 + i, "sfx")
                try:
                    entry = S._comfy_exec(client, jid, f"sfx{i}", lambda params=params, i=i: S.BUILDERS["sa3"](params, f"mcp/{jid}/sfx{i}", {}))
                    audio = S._outputs(entry, "audio")
                    sfx[str(i)] = str(S._take(audio[0], parts / f"sfx{i + 1:02d}.flac")) if audio else ""
                except S.JobCancelled:
                    raise
                except Exception as exc:  # noqa: BLE001
                    S.log.warning("job %s sfx %d failed: %s", jid, i, exc)
                    sfx[str(i)] = ""
                _save(jid, prod)
        if p.get("music") not in (None, "", "none") and not prod.get("music") and not (p.get("inputs") or {}).get("music"):
            total = sum(st["duration"] for st in steps)
            prog("film score")
            prompt = p["music"] if p["music"] != "auto" else f"cinematic film score, {p['tone']}, emotional, no vocals"
            prod["music"] = producer.gen_music(client, jid, prompt, total + 2, p["seed"] + 7, parts / "score.flac") or ""
            _save(jid, prod)
    finally:
        S._comfy_free(client)
    producer._hand_to_cpu(jid)


def assemble_film(jid: str) -> None:
    job = S._get(jid)
    p = job["params"]
    prod = _prod(jid)
    plan = prod["plan"]
    shots, steps = plan["shots"], prod["shots"]
    speech = prod.get("speech") or []
    line_of = {}
    k = 0
    for i, s in enumerate(shots):
        if s.get("line"):
            line_of[i] = speech[k] if k < len(speech) else None
            k += 1
    work = studio._work(jid)
    prog = producer._progress(jid)
    size = TIMELINE_SIZE[p["resolution"]]
    try:
        clips, starts, t = [], [], 0.0
        for i, s in enumerate(shots):
            d = steps[i]["duration"]
            clips.append({"src": steps[i]["clip"], "kind": "video", "duration": d, "fit": "cover",
                          "volume": 0.0 if line_of.get(i) else float(p.get("ambience", 0.35)),
                          "transition": "fadeblack" if i == 0 else "cut", "transition_seconds": 0.4})
            starts.append(t)
            t += d
        total = t
        audio = []
        items = [(line_of[i]["path"], starts[i] + 0.25) for i in line_of if line_of[i]]
        if items:
            audio.append({"src": str(kit.place_audio(items, total, work / "dialogue.flac")), "role": "voice", "start": 0,
                          "volume": 1.0})
        for i, path in (prod.get("sfx") or {}).items():
            if path:
                audio.append({"src": path, "role": "sfx", "start": round(starts[int(i)] + 0.2, 3), "volume": 0.8})
        music = (p.get("inputs") or {}).get("music") or prod.get("music")
        if music:
            audio.append({"src": music, "role": "music", "start": 0, "volume": float(p.get("music_volume", 0.3)),
                          "loop": True, "duck": True, "fade_in": 2.0, "fade_out": 3.0})
        tl = {"size": size, "fps": 24, "clips": clips, "overlays": [], "texts": [], "audio": audio,
              "keep_clip_audio": True, "loudness": "youtube"}
        raw = work / "film.mp4"
        studio.render_timeline(tl, raw, work, lambda m: prog(f"editing: {m}"), lambda: studio._cancelled(jid))
        words = []
        for i, s in enumerate(shots):
            if line_of.get(i):
                toks = s["line"].split()
                a = starts[i] + 0.25
                dur = line_of[i]["dur"]
                tot = sum(studio._syl(w) for w in toks) or 1
                for n, w in enumerate(toks):
                    d = dur * studio._syl(w) / tot
                    words.append({"w": w, "s": round(a, 3), "e": round(a + d, 3), "br": n == 0})
                    a += d
        base = S._dest(job["library"], "video") / f"{job['name']}_{jid[:8]}"
        files = {}
        if words and p.get("captions", "none") != "none":
            prog("subtitles")
            paths = studio.burn_captions(str(raw), words, base, p["captions"], position="bottom")
            paths["ass"].unlink(missing_ok=True)
            (base.parent / (base.name + "_words.json")).unlink(missing_ok=True)
            files.update(mp4=S._url(paths["mp4"]), srt=S._url(paths["srt"]), vtt=S._url(paths["vtt"]))
        else:
            out = base.with_suffix(".mp4")
            shutil.move(str(raw), out)
            files["mp4"] = S._url(out)
            if words:
                srt, vtt = studio.subtitle_files(words, base, total)
                files.update(srt=S._url(srt), vtt=S._url(vtt))
        parts = producer._parts_dir(job)
        script = parts / "script.txt"
        script.write_text((plan.get("title") or "") + "\n\n" + "\n".join(
            (f"{s['speaker']}: {s['line']}" if s.get("line") else f"[{s['scene']}]") for s in shots) + "\n")
        files["script_txt"] = S._url(script)
        notes = list(plan.get("notes") or [])
        notes.insert(0, f"{len(shots)} shots, {total:.0f} s, {len(items)} spoken line(s)"
                     + (f"; title: {plan['title']}" if plan.get("title") else ""))
        made = [n for n, v in (prod.get("refs") or {}).items() if v]
        if made:
            notes.append(f"character references made for: {', '.join(made)} (in the _parts folder; save the ones you "
                         "like as characters in the console to reuse them)")
        studio._done(jid, job, files, S._url_to_path(files["mp4"]), notes=notes)
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ================================================================== tool definitions
PRESENTER_DOC = """A talking presenter video from one photo: the script is spoken in a voice, cut at pauses into short
segments with alternating medium / close-up framing, lip-synced (LTX-2.3), with captions and optional music.
photo: picture of the presenter, or character: a saved character with a picture. Only people who agreed.
script: what they say (or audio: a finished narration recording instead).
voice: as in create_explainer_video; a saved character brings its own voice.
setting: where they are (default "a bright modern studio"). angles: alternate framing (true).
resolution: 720p | 720p_vertical (Shorts/Reels) | 480p (faster) | 480p_vertical | square.
captions: auto | pop | clean | boxed | none. music: none (default) | auto | a prompt | an audio ref.
Time: about 1 minute of rendering per 2-3 s of video at 720p."""

FILM_DOC = """A short film in one call: story idea (the local LLM writes it), script ("NAME: line" for dialogue,
other lines are action) or shots. Makes a reference portrait for each character without a picture, voices every line,
draws each shot's keyframe from the character references, lip-syncs dialogue shots (LTX-2.3), animates the rest (LTX-2.5),
adds sound effects and a score, then edits it together with subtitles.
characters: saved character names, or {"Name": "description"} / {"Name": {"image", "description", "voice",
  "voice_description"}}, or a list of {"name", "description", ...}. Original characters, or people who agreed.
shots: [{"scene", "characters", "speaker", "line", "delivery", "camera", "duration" (2-8 s), "sound"}].
length: target seconds for an idea (15-180). style: one look for every shot.
resolution: 720p | 720p_vertical | 480p (half the time) | 480p_vertical | square. music: auto | none | prompt | ref.
captions: none (default; .srt still made) | clean | boxed | pop. engine: voxcpm | breeze (personal only).
Time: roughly 1 minute per 2-3 s of film at 720p, plus voices and keyframes."""


def register(server) -> None:
    global S
    S = server
    S.LOCAL_RUNNERS.update({"presenter": run_presenter, "short_film": run_film})

    @S.mcp.tool(description=PRESENTER_DOC)
    def create_presenter_video(
        library: str,
        photo: Optional[str] = None,
        character: Optional[str] = None,
        script: Optional[str] = None,
        audio: Optional[str] = None,
        voice: Optional[str] = None,
        voice_description: Optional[str] = None,
        delivery: Optional[str] = None,
        engine: Literal["voxcpm", "breeze"] = "voxcpm",
        setting: str = "a bright modern studio",
        angles: bool = True,
        style: Optional[str] = None,
        resolution: Literal["720p", "720p_vertical", "480p", "480p_vertical", "square"] = "720p",
        captions: Literal["auto", "pop", "clean", "boxed", "none"] = "auto",
        music: str = "none",
        seed: Optional[int] = None,
        name: Optional[str] = None,
    ) -> str:
        library = S._check_library(library)
        ch = None
        if character:
            ch = load_character(library, character)
            if not ch:
                raise ValueError(f"no saved character '{character}' in the {library} library")
            if not ch.get("image") and not photo:
                raise ValueError(f"the character '{ch['name']}' has no picture; add one in the console or pass photo")
        if not photo and not ch:
            raise ValueError("give photo (a picture of the presenter) or character (a saved character)")
        if bool(script) == bool(audio):
            raise ValueError("give exactly one of script (text to speak) or audio (a narration recording)")
        if photo:
            photo_ref = photo
        else:                                          # a saved character's picture lives in the state folder: copy it out
            dst = S._dest(library, "image") / f"character_{ch['key']}{Path(ch['image']).suffix}"
            shutil.copyfile(ch["image"], dst)
            photo_ref = S._url(dst)
        S._media(photo_ref, "image", "photo")
        params = {"photo_ref": photo_ref, "setting": S._check_text("setting", setting, 300), "angles": bool(angles),
                  "resolution": resolution, "captions": captions, "seed": S._seed(seed),
                  "style": S._check_text("style", style or "", 300, required=False) or None}
        if script:
            text = S._check_text("script", script, 8000)
            params["script"] = text
            params["lines"] = [c for c in producer.split_script(text, max_words=40) if c]
            v_ref = voice or (ch.get("voice") if ch else None)
            v_desc = voice_description or (ch.get("voice_description") if ch else None)
            params["voice"] = producer._voice_params(v_ref, v_desc, delivery, engine, library)
        else:
            src = S._media(audio, "audio", "audio")
            dur = float(S._probe(src).get("duration") or 0)
            if not 2 <= dur <= 300:
                raise ValueError(f"audio must be 2-300 s long (got {dur:.1f} s)")
            params["inputs"] = {"audio": src}
        producer._music_param(music, params)
        return S.submit(tool="create_presenter_video", workflow="presenter", kind="video", library=library,
                        name=S.slug(name or (ch["name"] if ch else "presenter"), "presenter"), params=params,
                        model_label="VoxCPM2 + FLUX 3 Klein + LTX-2.3 + studio",
                        eta="about 1 minute per 2-3 s of video at 720p (half at 480p)")

    @S.mcp.tool(description=FILM_DOC)
    def create_short_film(
        library: str,
        story: Optional[str] = None,
        script: Optional[str] = None,
        shots: Optional[list[dict]] = None,
        characters: Optional[dict | list] = None,
        title: Optional[str] = None,
        length: int = 45,
        tone: str = "warm and funny",
        style: Optional[str] = None,
        resolution: Literal["720p", "720p_vertical", "480p", "480p_vertical", "square"] = "720p",
        music: str = "auto",
        captions: Literal["none", "clean", "boxed", "pop"] = "none",
        engine: Literal["voxcpm", "breeze"] = "voxcpm",
        seed: Optional[int] = None,
        name: Optional[str] = None,
    ) -> str:
        library = S._check_library(library)
        given = [k for k, v in (("story", story), ("script", script), ("shots", shots)) if v]
        if len(given) != 1:
            raise ValueError("give exactly one of story (an idea), script or shots")
        S._check_engine(engine, library)
        chars = resolve_characters(characters, library)
        params = {"characters": chars, "length": int(S._check_range("length", length, 15, 180)),
                  "tone": S._check_text("tone", tone, 200), "resolution": resolution, "captions": captions,
                  "engine": engine, "seed": S._seed(seed)}
        for k, v, lim in (("title", title, 120), ("style", style, 300), ("story", story, 2000), ("script", script, 12000)):
            if v:
                params[k] = S._check_text(k, v, lim)
        if shots:
            if not 1 <= len(shots) <= 30:
                raise ValueError("shots must hold 1 to 30 shots")
            params["shots"] = [clean_shot(s, i, chars) for i, s in enumerate(shots)]
            for s in params["shots"]:
                for n in s["characters"]:
                    if n not in chars:
                        chars[n] = {"description": "", "image": None, "voice_ref": None, "voice_description": None}
        if not S._llm_ready() and story:
            raise ValueError("writing a film from an idea needs the local LLM; give script or shots instead")
        producer._music_param(music, params)
        n_est = len(params.get("shots") or []) or max(3, round(params["length"] / 4.5))
        secs = n_est * (45 + 60 + 30 * 4.5) * (0.5 if resolution.startswith("480p") else 1.0) + 180
        return S.submit(tool="create_short_film", workflow="short_film", kind="video", library=library,
                        name=S.slug(name or title or (story or script or "short film")[:40], "film"), params=params,
                        model_label="FLUX 3 Klein + VoxCPM2 + LTX-2.3/2.5 + Stable Audio + studio",
                        eta=f"roughly {secs / 60:.0f} minutes")
