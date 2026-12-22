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

import copy
import json
import re
import shutil
import sys
from pathlib import Path
import difflib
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
                   voice: Optional[str] = None, voice_description: Optional[str] = None,
                   body_image: Optional[str] = None, real_person: Optional[bool] = None,
                   likeness_consent: Optional[bool] = None) -> dict:
    """Create or update a saved character. image: any media reference (copied into the character store).
    body_image (5.46.0): a full-body photo for dance and full-body singing shots. real_person + likeness_consent:
    a real person's photo is kept only with the statement that they are you or an adult who agreed."""
    library = S._check_library(library)
    name = re.sub(r"\s+", " ", str(name or "")).strip()[:40]
    if not name:
        raise ValueError("a character needs a name")
    key = character_key(name)
    d = _char_dir(library)
    old = load_character(library, name) or {}
    rec = {"name": name, "key": key, "description": S._check_text("description", description or "", 600, required=False)
           or old.get("description", ""), "created": old.get("created") or S.now(), "updated": S.now()}
    rec["real_person"] = bool(real_person) if real_person is not None else bool(old.get("real_person"))
    # 5.51: consent defaults to given (the owner's own uploads, for personal use); false still refuses
    rec["likeness_consent"] = (bool(likeness_consent) if likeness_consent is not None
                               else bool(old.get("likeness_consent", True)))
    if rec["real_person"] and not rec["likeness_consent"] and (image or body_image):
        raise ValueError("a real person's photo needs the statement that it shows you, or an adult who agreed "
                         "(likeness_consent)")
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
    if body_image:
        src = Path(S._media(body_image, "image", "body_image"))
        for f in d.glob(f"{key}_body.*"):
            f.unlink()
        dst = d / f"{key}_body{src.suffix.lower() or '.png'}"
        shutil.copyfile(src, dst)
        rec["body_image"] = str(dst)
    elif old.get("body_image") and Path(old["body_image"]).is_file():
        rec["body_image"] = old["body_image"]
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


def presenter_engine(asked: str) -> str:
    """5.56: "longcat" (one continuous LongCat-Video-Avatar 1.6 take that holds the face, upscaled to 720p when asked)
    or "shots" (narration cut at pauses into LTX-2.3 lip-sync shots with alternating framing). auto = LongCat at the
    best quality level when its nodes and model are on the server, otherwise shots."""
    if asked in ("longcat", "shots"):
        if asked == "longcat":
            e29 = sys.modules.get("engines29")
            if e29 is None:
                raise ValueError('video_engine "longcat" is not available in this build')
            e29._need_nodes('video_engine "longcat"', "LongCatAvatarVideo")
        return asked
    e29 = sys.modules.get("engines29")
    if e29 is None or S.quality_for() != "best":
        return "shots"
    return "longcat" if e29.longcat_ready() else "shots"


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
    # 2. the lip-synced video: one LongCat take (5.56), or a create_music_video step on the narration
    if p.get("video_engine") == "longcat":
        if not prod.get("video_job"):
            look = f", {p['style']}" if p.get("style") else ""
            spec = S.capture_job("generate_video", engine="longcat", image=p["photo_ref"], audio=S._url(Path(nar)),
                                 prompt=f"The person talks directly to the camera with natural expressions and small "
                                        f"hand gestures, {p['setting']}{look}, steady camera.",
                                 resolution=p["resolution"], library=job["library"], seed=p["seed"],
                                 name=job["name"])
            prod["video_job"] = S.create_child(jid, spec)
            _save(jid, prod)
            kit._add_child(jid, prod["video_job"])
        prog(f"talking video, one continuous take (LongCat, job {prod['video_job']})")
        S.run_child(client, prod["video_job"], "the presenter video")
        if p["resolution"] in ("720p", "720p_vertical") and not prod.get("upscale_job"):
            vid = S._get(prod["video_job"])
            src = S._url_to_path(vid["files"]["mp4"])
            if float(S._probe(src).get("duration") or 0) <= getattr(sys.modules.get("gameassets"),
                                                                     "UPSCALE_VIDEO_MAX_SECONDS", 600):
                spec = S.capture_job("upscale_video", video=vid["files"]["mp4"], scale=2, library=job["library"],
                                     name=job["name"] + "_hd")
                prod["upscale_job"] = S.create_child(jid, spec)
                _save(jid, prod)
                kit._add_child(jid, prod["upscale_job"])
        if prod.get("upscale_job"):
            prog(f"upscaling the 480p take (job {prod['upscale_job']})")
            S.run_child(client, prod["upscale_job"], "the upscale")
    elif not prod.get("video_job"):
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
    if p.get("video_engine") != "longcat":
        prog(f"lip-synced video (job {prod['video_job']})")
        S.run_child(client, prod["video_job"], "the presenter video")
    if p.get("music") not in (None, "", "none") and not prod.get("music") and not (p.get("inputs") or {}).get("music"):
        prog("music bed")
        prod["music"] = producer.gen_music(client, jid, producer._music_prompt(p["music"], "calm"), total + 2,
                                           p["seed"] + 7, parts / "music.flac", notes=prod.setdefault("music_notes", []),
                                           report=prod.setdefault("sound_report", {}).setdefault("music", {})) or ""
        _save(jid, prod)
        S._comfy_free(client)
    producer._hand_to_cpu(jid)


def _presenter_longcat_eta(params: dict) -> str:
    """5.57.2: measured on the 4060 Ti (18.9 s of speech: 32 min of LongCat, 4 min of 2x upscale)."""
    e29 = sys.modules.get("engines29")
    if params.get("script") and e29:
        secs = len(params["script"].split()) / 2.6 + 1.5          # VoxCPM2 speaks about 2.6 words a second
        lo, hi = e29.longcat_minutes(secs)
        up = 2 + round(secs / 6) if params.get("resolution") in ("720p", "720p_vertical") else 0
        return (f"about {lo + up}-{hi + up} minutes for about {secs:.0f} s of speech (LongCat renders 3.7 s in about "
                f"5-6 minutes" + (", plus the 720p upscale)" if up else ")"))
    return "about 15-20 minutes per 10 s of speech, plus about 4 minutes for the 720p upscale"


PRESENTER_SIZE = {"720p": (1280, 720), "720p_vertical": (720, 1280)}


def finish_presenter(client, jid: str) -> None:
    job = S._get(jid)
    p = job["params"]
    prod = _prod(jid)
    video = S._get(prod.get("upscale_job") or prod["video_job"])
    work = studio._work(jid)
    prog = producer._progress(jid)
    notes, files = [], {}
    try:
        src = S._url_to_path(video["files"]["mp4"])
        cur = src
        want, sized = PRESENTER_SIZE.get(p["resolution"]), None
        info = S._probe(src)
        base = S._dest(job["library"], "video") / f"{job['name']}_{jid[:8]}"
        # 5.63.0: the captions' words first, so the steps before the burn-in can stay lossless (the picture was
        # encoded at each of: sizing, music bed, captions)
        words = []
        if p.get("captions", "auto") != "none":
            prog("captions: listening to the narration")
            heard = studio.transcribe_words(prod["narration"], work)
            words = studio.align_lyrics(p["script"], heard) if p.get("script") and heard else heard
            if not words:
                notes.append("no words were heard in the narration, so there are no captions")
        mezz = bool(words)                    # a burn-in follows: what is made before it is a lossless work file
        # 5.63.0: LongCat is driven by a 16 kHz mono copy of the narration and saves that copy as the clip's sound.
        # The finished video takes its voice from the narration itself (48 kHz), in sync from the first frame.
        nar = prod.get("narration") if p.get("video_engine") == "longcat" else None
        nar = nar if nar and Path(nar).is_file() else None
        music = (p.get("inputs") or {}).get("music") or prod.get("music")
        resize = bool(want and (info.get("width"), info.get("height")) != want)
        pre, tags = studio.to709(src)
        if music:
            prog("adding the music bed")
            dur = float(info.get("duration") or 0)
            clip = {"src": str(src), "kind": "video", "duration": dur, "fit": "cover", "volume": 0.0 if nar else 1.0}
            # 5.63.0: the timeline runs at the clip's own rate (it was fixed at 24 fps, so LongCat's 25 fps lost a
            # frame every second) and fits the picture to the asked size itself (no sizing encode before it)
            tl = {"size": TIMELINE_SIZE[p["resolution"]], "fps": studio._timeline_fps([clip]), "clips": [clip],
                  "overlays": [], "texts": [], "keep_clip_audio": True, "loudness": "youtube", "master": mezz,
                  "audio": ([{"src": nar, "role": "voice", "start": 0, "volume": 1.0}] if nar else []) +
                           [{"src": music, "role": "music", "start": 0, "volume": float(p.get("music_volume", 0.18)),
                             "loop": True, "duck": True, "fade_in": 1.0, "fade_out": 2.0}]}
            cur = work / "with_music.mp4"
            studio.render_timeline(tl, cur, work, prog, lambda: studio._cancelled(jid))
            sized = cur if resize else None
        elif resize or nar:
            # 5.57.2: LongCat renders 832x480 and the 2x upscale makes 1664x960; fit the asked 720p frame (cover, centred)
            if resize:
                prog(f"fitting {info.get('width')}x{info.get('height')} to {want[0]}x{want[1]}")
            cur = work / "sized.mp4"
            vcodec = ["-c:v", "copy"]
            if resize:
                vcodec = ["-vf", f"{pre}scale={want[0]}:{want[1]}:force_original_aspect_ratio=increase:flags=lanczos,"
                                 f"crop={want[0]}:{want[1]},setsar=1",
                          *(studio.MEZZ_V if mezz else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
                                                        "-pix_fmt", "yuv420p"]), *tags]
            S._ffmpeg_ok("-y", "-i", str(src), *(["-i", nar] if nar else []), "-map", "0:v:0",
                         "-map", "1:a:0" if nar else "0:a?", *vcodec,
                         *(["-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-t", f"{float(info.get('duration') or 0):.3f}"]
                           if nar else ["-c:a", "copy"]), "-movflags", "+faststart", str(cur), what="presenter size")
            sized = cur if resize else None
            mezz = mezz and resize
        else:
            mezz = False
        if words:
            prog("captions")
            vertical = "vertical" in p["resolution"]
            style = p["captions"] if p["captions"] != "auto" else ("pop" if vertical else "clean")
            paths = studio.burn_captions(str(cur), words, base, style, highlight=p.get("accent") or "#f5b700",
                                         position="bottom")
            files.update(mp4=S._url(paths["mp4"]), srt=S._url(paths["srt"]), vtt=S._url(paths["vtt"]))
            paths["ass"].unlink(missing_ok=True)
            (base.parent / (base.name + "_words.json")).unlink(missing_ok=True)
        if "mp4" not in files:
            out = base.with_suffix(".mp4")
            shutil.copyfile(cur, out)
            files["mp4"] = S._url(out)
        files["uncaptioned_mp4"] = video["files"]["mp4"]
        if sized is not None and files["mp4"] != S._url(base.with_suffix(".mp4")):
            clean = base.parent / (base.name + "_uncaptioned.mp4")      # the uncaptioned take at the asked size
            if mezz:                                                    # (with the music bed, if any)
                studio.encode_delivery(cur, clean, what="uncaptioned video")
            else:
                shutil.copyfile(cur, clean)
            files["uncaptioned_mp4"] = S._url(clean)
        files["narration_flac"] = S._url(Path(prod["narration"]))
        n = sum(1 for k in video["files"] if k.endswith("_keyframe"))
        notes.insert(0, f"{n} segment(s), {float(S._probe(S._url_to_path(files['mp4'])).get('duration') or 0):.0f} s; "
                        f"lip-sync step {prod['video_job']}")
        notes += producer.sound_note(prod, p.get("music") not in (None, "", "none"))
        studio._done(jid, job, files, S._url_to_path(files["mp4"]), notes=notes)
    finally:
        shutil.rmtree(work, ignore_errors=True)


FILM_SAME = ("story", "script", "shots", "length", "tone", "resolution", "captions", "engine", "title", "style",
             "characters", "music")


def _resume_source(job: dict) -> Optional[dict]:
    """A failed run of the same film (the console's Retry, or the same request sent again within two days) whose
    plan and finished steps can be reused."""
    from datetime import datetime, timedelta, timezone
    p = job.get("params") or {}
    cands = []
    rid = job.get("retry_of")
    if rid and S._get(rid):
        cands.append(S._get(rid))
    cut = datetime.now(timezone.utc) - timedelta(days=2)
    for j in list(S._jobs.values()):
        if j.get("tool") != "create_short_film" or j.get("id") == job.get("id") or j.get("library") != job.get("library"):
            continue
        try:
            t = datetime.fromisoformat(str(j.get("finished") or j.get("created")))
            t = t if t.tzinfo else t.replace(tzinfo=timezone.utc)
        except Exception:  # noqa: BLE001
            continue
        if t >= cut:
            cands.append(j)
    cands.sort(key=lambda j: str(j.get("finished") or ""), reverse=True)
    for j in cands:
        jp = j.get("params") or {}
        if j.get("status") != "failed" or not (j.get("prod") or {}).get("plan") or j.get("resumed_by"):
            continue
        if all(jp.get(k) == p.get(k) for k in FILM_SAME):
            S._update(j["id"], resumed_by=job.get("id"))
            return j
    return None


def _prod(jid: str) -> dict:
    return (S._get(jid) or {}).get("prod") or {}


def _save(jid: str, prod: dict) -> None:
    S._update(jid, prod=prod)


# ================================================================== create_short_film
FILM_RULES = """Shot fields: "scene" (what the camera sees: setting, who, what they do; no text on screen),
"characters" (names in the shot), "speaker" (name or null), "line" (what the speaker says, <= 20 words, or null),
"delivery" (how it is said), "camera" (e.g. "slow push in", "static wide", "handheld close-up"), "duration"
(seconds, 2-8; a dialogue shot must fit its line), "sound" (what we hear in the shot besides the line: the
place's own sound and any action, e.g. "rain on leaves, a twig snaps"; every shot has one; never music, voices,
laughs, chuckles or any sound a character makes with its voice: the score and the lines cover those).
Rules: only the speaker talks in a dialogue shot and is clearly visible (medium or close-up); open with an
establishing shot; vary shot sizes; keep every character's look the same; total close to the target length.
A speaker faces the camera with its mouth free while it says its line (nothing held in its mouth, not walking away
or turning its back); a line takes about 2.5 words a second, so a dialogue shot is long enough for its line; a shot
with only one character in it is never framed over someone's shoulder."""


_SILENT = re.compile(r"\b(silent|wordless|no (dialogue|talking|words|lines|speech)|without (dialogue|words|speech))\b",
                     re.I)


def _silent_ask(p: dict) -> bool:
    """A film asked to have no spoken lines, in the story idea or the tone (round 14: the tone "warm and whimsical,
    wordless, playful" got three spoken lines, and "wordless" went into the score's prompt)."""
    return bool(_SILENT.search(str(p.get("story") or "")) or _SILENT.search(str(p.get("tone") or "")))


def music_tone(tone: str) -> str:
    """The tone for the score's prompt, without the words about speech (a silent film's "wordless" isn't music)."""
    t = _SILENT.sub("", tone or "")
    t = re.sub(r"\s*,\s*(,\s*)+", ", ", t).strip(" ,;")
    return t or "gentle"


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
        silent = _silent_ask(p)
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


_NARRATOR = re.compile(r"(?i)\b(narrator|narration|voice[- ]?over|storyteller|announcer|off[- ]?screen|unseen)\b")


def off_screen(shot: dict) -> bool:
    """A shot whose line is spoken by someone not in it: a narrator, or a character the shot doesn't show. Its clip
    is made like a shot without a line (no lip-sync, mouths closed), and the line plays over it."""
    who = str(shot.get("speaker") or "")
    if not who or not shot.get("line"):
        return False
    if _NARRATOR.search(who):
        return True
    cast = [str(c).lower() for c in shot.get("characters") or []]
    return bool(cast) and who.lower() not in cast


_MOUTH_FULL = re.compile(r"(?i)\b(in|between|with)\s+(its|his|her|their)\s+(teeth|jaws|mouth|beak|muzzle)\b")
_TURNS_AWAY = re.compile(r"(?i)\b(?:(?:walks|trots|pads|wanders|runs|scampers|heads|slinks|strolls|turns|hurries)\s+"
                         r"(?:off|away)|turns (?:its|his|her|their) back|with (?:its|his|her|their) back to (?:the )?camera|"
                         r"leaves the (?:frame|shot)|disappears into)\b[^,.;]*")
_OVER_SHOULDER = re.compile(r"(?i)\bover[- ]?(?:the[- ])?shoulders?\b(?:\s+(?:close[- ]?up|shot|view|angle|wide|medium))?")
_COMMON = set("""fox owl bat hedgehog badger raccoon rabbit hare cat dog bear mouse rat squirrel deer wolf otter mole frog toad
duck goose hen crow raven robin sparrow bird pig cow horse goat sheep lamb lion tiger monkey robot dragon girl boy man woman
child knight wizard narrator""".split())


def _the(name: str, chars: dict) -> str:
    """"the Fox" for a cast member named for what it is, "Mia" for a proper name."""
    desc = str((chars.get(name) or {}).get("description") or "").lower()
    return f"the {name}" if name.lower() in _COMMON or (name.lower() in desc.split()) else name
_HUMAN = re.compile(r"(?i)\b(man|woman|girl|boy|person|child|kid|lady|gentleman|human|knight|wizard|king|queen|robot)\b")


def visible_cast(shot: dict) -> list:
    """The characters the shot shows: its cast without a narrator, and without an off-screen speaker."""
    out = [c for c in shot.get("characters") or [] if not _NARRATOR.search(str(c))]
    if off_screen(shot) and shot.get("speaker") in out and len(out) > 1:
        out.remove(shot["speaker"])
    return out


def fix_framing(shot: dict, i: int, chars: dict) -> list:
    """Fixes the shot in place and returns notes. An on-screen speaker keeps its mouth free and faces the camera for
    its line (round 17: the fox said its last line with a map in its teeth while walking away), and a shot with one
    character isn't framed over someone's shoulder (round 17: "over-shoulder close-up on the paws" of a lone fox drew
    a second pair of paws from the camera side)."""
    notes = []
    sp = shot.get("speaker")
    if sp and shot.get("line") and not off_screen(shot):
        scene = shot.get("scene") or ""
        hands = "hands" if _HUMAN.search(f"{sp} {(chars.get(sp) or {}).get('description') or ''}") else "paws"
        new = _MOUTH_FULL.sub(lambda m: f"{m.group(1)} {m.group(2)} {hands}", scene)
        new = _TURNS_AWAY.sub("faces the camera", new)
        if new != scene:
            shot["scene"] = new
            notes.append(f"shot {i + 1}: {_the(sp, chars)} speaks here, so it keeps its mouth free and faces the camera for its "
                         f"line (\"{new[:90]}{'...' if len(new) > 90 else ''}\")")
    vis = visible_cast(shot)
    if len(vis) <= 1:
        talks = bool(vis and sp == vis[0] and shot.get("line") and not off_screen(shot))     # it faces the camera
        who = "medium close-up" if talks else f"close-up from behind {_the(vis[0], chars)}" if vis else "close-up"
        hit = False
        for k in ("camera", "scene"):
            v = shot.get(k) or ""
            if _OVER_SHOULDER.search(v):
                shot[k] = _OVER_SHOULDER.sub(who if k == "camera" else "close", v)
                hit = True
        if hit:
            notes.append(f"shot {i + 1}: \"over-shoulder\" framing with "
                         + (f"only {_the(vis[0], chars)} in the shot" if vis else "no character in the shot")
                         + f" became \"{who}\", so no one else is drawn into it")
    return notes


WORDS_PER_S = 2.5            # about how fast a line is said, for fitting a written line to its shot


def fit_lines(shots: list, want: float) -> Optional[str]:
    """When media-gen writes the script: each dialogue shot long enough for its line, the other shots shortened to
    keep the length asked for (round 17: lines of 4.4-6.9 s in 5 s shots made a 30 s film 40 s long)."""
    longer = 0
    for sh in shots:
        if sh.get("line") and str(sh["line"]).strip():
            need = round(len(str(sh["line"]).split()) / WORDS_PER_S + 0.8, 2)
            if need > sh["duration"]:
                sh["duration"] = min(8.0, need)
                longer += 1
    if not (longer and want):
        return None
    total = sum(sh["duration"] for sh in shots)
    spare = [sh for sh in shots if not sh.get("line")]
    over = total - want
    room = sum(sh["duration"] - 2.0 for sh in spare)
    if over > 0 and room > 0:
        k = min(1.0, over / room)
        for sh in spare:
            sh["duration"] = round(sh["duration"] - (sh["duration"] - 2.0) * k, 2)
    return f"{longer} dialogue shot(s) lengthened to fit their lines"


def ambience_from_scene(scene: str) -> str:
    """A shot with no sound note gets the place's own sound (a gap filled, not silence): from the scene's first
    sentence, e.g. "natural ambience of an autumn forest clearing, leaves underfoot"."""
    first = re.split(r"(?<=[.!?;])\s", (scene or "").strip())[0][:120].rstrip(".!?;")
    return f"natural ambience of the place: {first}" if first else "quiet natural outdoor ambience, a light breeze"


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
               sound=(str(s.get("sound") or "").strip()[:200] or ambience_from_scene(out["scene"])))
    try:
        out["duration"] = max(2.0, min(8.0, float(s.get("duration") or 4)))
    except (TypeError, ValueError):
        out["duration"] = 4.0
    return out


def film_plan(p: dict) -> dict:
    notes = []
    if p.get("shots"):
        shots = [dict(sh) for sh in p["shots"]]
        for i, sh in enumerate(shots):
            notes += fix_framing(sh, i, p.get("characters") or {})
        return {"title": p.get("title") or "", "style": p.get("style") or "", "characters": {}, "shots": shots, "notes": notes}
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

    def alias(n):
        """A short name in a shot ("Finnegan") for a defined character ("Finnegan the Fox"), or a defined short name
        for a longer one: the same character, not a new one drawn from its name alone (5.45.3 test: "Finnegan" with no
        description came out as a boy in a green jacket, "Barnaby" as a bear)."""
        if n in known:
            return n
        low = n.lower()
        hits = [k for k in known if k.lower().split()[0] == low.split()[0] and (k.lower().startswith(low + " ")
                or low.startswith(k.lower() + " ") or k.lower().split()[0] == low)]
        return hits[0] if len(hits) == 1 else n
    shots = []
    for i, s in enumerate(raw.get("shots") or []):
        try:
            sh = clean_shot(s, i, known)
        except ValueError:
            continue
        sh["characters"] = list(dict.fromkeys(alias(name_of(n)) for n in sh["characters"]))
        if sh.get("speaker"):
            sh["speaker"] = alias(name_of(sh["speaker"]))
        for n in sh["characters"]:
            if n not in known:
                chars_new[n] = {"description": "", "image": None, "voice_ref": None, "voice_description": None}
                known.add(n)
        shots.append(sh)
    if not shots:
        raise RuntimeError("the film plan has no usable shots")
    if p.get("story"):
        notes.append("The script was written by the local LLM: read it in plan.json / script.txt.")
        if _silent_ask(p):
            dropped = sum(1 for sh in shots if sh.get("line"))
            for sh in shots:                            # a silent film asked for: no spoken lines, whatever was written
                sh.pop("speaker", None), sh.pop("line", None), sh.pop("delivery", None)
            notes.append("the story or tone asks for a film without words (" + _SILENT.search(
                f"{p.get('story') or ''} {p.get('tone') or ''}").group(0) + "), so it has no spoken lines"
                + (f" ({dropped} written line(s) left out)" if dropped else ""))
        # the shots fill the length asked for (round 14: 24 s of shots for a 30 s request)
        want, have = float(p.get("length") or 0), sum(sh["duration"] for sh in shots[:30])
        if want and have and abs(have - want) > 0.1 * want:
            k = want / have
            for sh in shots[:30]:
                sh["duration"] = round(max(2.0, min(8.0, sh["duration"] * k)), 2)
            got = sum(sh["duration"] for sh in shots[:30])
            S.log.info("film plan: shots %.1f s for %.0f s asked; scaled to %.1f s", have, want, got)
        fitted = fit_lines(shots[:30], want)
        if fitted:
            S.log.info("film plan: %s; shots now %.1f s", fitted, sum(sh["duration"] for sh in shots[:30]))
    for i, sh in enumerate(shots[:30]):
        notes += fix_framing(sh, i, {**p["characters"], **chars_new})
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
        prev = _resume_source(job)
        if prev:
            # the same film failed earlier (ComfyUI went away, ...): continue from its plan, voices, keyframes and
            # clips instead of starting over; the loops below skip every step whose file is still there
            prod = copy.deepcopy(prev["prod"])
            prod["resumed_from"] = prev["id"]
            _save(jid, prod)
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
        seen_in = {str(c).lower() for sh in shots for c in (sh.get("characters") or [])}
        for n, c in chars.items():
            if c.get("image") or refs.get(n):
                continue
            if _NARRATOR.search(n) or (seen_in and n.lower() not in seen_in):
                continue                            # never on screen (a narrator): only a voice, no picture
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
            # only who is on screen (round 18 shot 7: the cast had the Narrator, so the cast check expected him and
            # turned down every fix for the second fox)
            panel = {"scene": f"{s['scene']}. Framing: {s.get('camera') or 'cinematic'}",
                     "characters": visible_cast(s), "keyframe": True}
            kp = {k: {"description": v.get("description") or k, "image": v.get("image")} for k, v in chars.items()}
            kl: dict = {}
            steps[i]["keyframe"] = kit.gen_panel(client, jid, i, panel, kp, style + ", " + FILM_LOOK, aspect, p["seed"],
                                                 parts / f"shot{i + 1:02d}_keyframe.png", enhance=True,
                                                 look_out=kl) or ""
            if kl.get(i):
                steps[i]["look"] = {k: kl[i].get(k) for k in ("counts", "extra", "others", "cast")}
            for n in kit._PANEL_TEXT.pop(jid, []):
                n = re.sub(rf"^panel {i + 1}:", f"shot {i + 1} keyframe:", n)
                if n not in prod.setdefault("frame_notes", []):
                    prod["frame_notes"].append(n)
            kit._VISION_MISS.pop(jid, None)
            if not steps[i]["keyframe"]:
                why = kit._PANEL_ERR.pop(jid, "")
                raise RuntimeError(f"the keyframe for shot {i + 1} failed" + (f" ({why})" if why else "")
                                   + ". The finished steps are kept: send the same film request again (or Retry) to "
                                   "continue from here")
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
            quiet = not by_shot.get(i) or off_screen(s)
            if by_shot.get(i) and quiet:
                prod.setdefault("off_screen", [])
                if i + 1 not in prod["off_screen"]:
                    prod["off_screen"].append(i + 1)
            if by_shot.get(i) and not quiet:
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
            vis = visible_cast(s)
            if len(vis) == 1:
                cp["prompt"] = cp["prompt"].rstrip() + " " + one_subject(vis[0], chars)
            if quiet:
                # the video model makes its own sound; with a character on screen it babbles speech-like gibberish
                # unless told not to (round 8). Only the scene's own sounds, and nobody's mouth moving (round 15:
                # the badger talked without a line, and with its babble muted his lips moved in silence)
                cp["prompt"] = cp["prompt"].rstrip() + " " + SILENT_SHOT_SOUND + " " + SILENT_SHOT_FACES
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
                        raise RuntimeError(f"video clip for shot {i + 1} failed twice: {exc}. The finished shots are "
                                           "kept: send the same film request again (or Retry) to continue from here")
            if quiet:
                # voice-like sound in a shot with no line (or a line spoken off screen, round 16: an unseen narrator
                # over Rusty the fox) means the video model made someone talk: their mouth moves.
                # One more take on another seed with the closed-mouth wording first; the take with less of it is kept
                v1 = round(_clip_voices(str(clip), studio._work(jid)), 2)
                prod.setdefault("voices", {})[str(i)] = v1
                vc = prod.setdefault("voice_checks", {})[str(i)] = {"first": v1}      # for sound.txt (round 17)
                if v1 > VOICE_LIMIT_S:
                    prog(f"video clips: shot {i + 1} again (someone talked where the script has no line)")
                    S.log.info("job %s shot %d: %.2f s of voice-like sound with no line; making the clip again",
                               jid, i + 1, v1)
                    clip2 = parts / f"shot{i + 1:02d}_b.mp4"
                    try:
                        cpb = dict(cp, seed=cp["seed"] + 2000,
                                   prompt=SILENT_SHOT_FACES + " " + cp["prompt"])
                        entry = S._comfy_exec(client, jid, f"clip{i}_quiet",
                                              lambda cpb=cpb: S.build_ltx(cpb, f"mcp/{jid}/clip{i:02d}q", names))
                        vids = S._outputs(entry, "images")
                        if vids:
                            S._take(vids[0], clip2)
                            v2 = round(_clip_voices(str(clip2), studio._work(jid)), 2)
                            S.log.info("job %s shot %d: the second take has %.2f s of voice-like sound", jid, i + 1, v2)
                            vc.update(second=v2, kept="second" if v2 < v1 else "first")
                            if v2 < v1:
                                clip2.replace(clip)
                                prod["voices"][str(i)] = v2
                                prod.setdefault("talk_retakes", []).append(i + 1)
                            else:
                                clip2.unlink(missing_ok=True)
                    except S.JobCancelled:
                        raise
                    except Exception as exc:  # noqa: BLE001
                        S.log.warning("job %s shot %d: second take failed: %s", jid, i + 1, exc)
                        vc.update(second_failed=True)
            # someone drawn twice in the clip itself (round 18 shot 7: a second fox stood in the background for the
            # whole shot): count the cast in a late frame, remake the clip once, keep the take with fewer
            stamp = clip.stat().st_mtime_ns
            cnote = check_clip_cast(client, jid, i, s, chars, clip, cp, names, prod)
            if cnote:
                prod.setdefault("frame_notes", []).append(cnote)
            if quiet and clip.stat().st_mtime_ns != stamp:
                # 5.63.0: the cast check kept its remake, so the sound is another take's: listen again (the old
                # take's measurement decided whether this one's own sound is kept as ambience or muted)
                prod.setdefault("voices", {})[str(i)] = round(_clip_voices(str(clip), studio._work(jid)), 2)
            if not steps[i].get("graded"):          # 5.59: pull the clip's colours back toward its keyframe
                # 5.63.0: only measured here and applied when the film is edited, inside the timeline's own encode
                # of the shot (it was a CRF 16 pass over the clip). The shot's file in _parts stays as rendered.
                import colormatch
                c = colormatch.plan_clip(clip, Path(steps[i]["keyframe"]))
                steps[i]["grade"] = c
                steps[i]["graded"] = "in the film" if c else "close enough"
                if c:
                    prod.setdefault("graded", {})[str(i + 1)] = c
            _save(jid, prod)
        # 5. sound effects and the score
        sfx = prod.setdefault("sfx", {})
        cast_names = sorted({str(c) for sh in shots for c in (sh.get("characters") or []) if isinstance(c, str)}
                            | {str(sh["speaker"]) for sh in shots if sh.get("speaker")})
        for i, s in enumerate(shots):
            sound = s.get("sound") or ambience_from_scene(s.get("scene", ""))     # every shot gets its sound
            if str(i) not in sfx:
                prog(f"sound effect for shot {i + 1}")
                # a sound effect only, checked for voices (round 10: every effect had 2.5-3 s of babble)
                rep = prod.setdefault("sound_report", {}).setdefault(f"sfx{i}", {})
                path, note = producer.gen_sfx(client, jid, f"sfx{i}", sound, min(6.0, steps[i]["duration"]),
                                              p["seed"] + 500 + i, parts / f"sfx{i + 1:02d}.flac", f"shot {i + 1}",
                                              report=rep, names=cast_names)
                sfx[str(i)] = path
                if note:
                    prod.setdefault("sfx_notes", []).append(note)
                _save(jid, prod)
        if p.get("music") not in (None, "", "none") and not prod.get("music") and not (p.get("inputs") or {}).get("music"):
            total = sum(st["duration"] for st in steps)
            prog("film score")
            prompt = p["music"] if p["music"] != "auto" else f"cinematic film score, {music_tone(p.get('tone'))}, emotional"
            rep = prod.setdefault("sound_report", {}).setdefault("music", {})
            prod["music"] = producer.gen_music(client, jid, prompt, total + 2, p["seed"] + 7, parts / "score.flac",
                                               notes=prod.setdefault("sfx_notes", []), report=rep) or ""
            if not prod["music"]:
                prod["sfx_notes"].append("the score couldn't be made (see the job log); the film has no music")
            _save(jid, prod)
    finally:
        S._comfy_free(client)
    producer._hand_to_cpu(jid)


def one_subject(name: str, chars: dict) -> str:
    """For a shot with one character on screen: the same one the whole time (round 18 shot 7: "walks away" from a
    close shot brought a second fox in)."""
    words = [w.lower() for w in re.findall(r"[A-Za-z]+", name)]
    k = next((w for w in reversed(words) if w in kit.COMMON_KINDS), None)
    if not k:
        head = re.split(r"\b(?:in|with|wearing|holding|who|that|on|at)\b|,", str((chars.get(name) or {}).get("description")
                                                                                 or "").lower())[0]
        hw = re.findall(r"[a-z]+", head)
        k = hw[-1] if hw else (words[-1] if words else "character")
    return (f"Only one {k} in the whole shot: the same {name} from start to end; no second {k} appears, also not in "
            f"the background or at the edge of the frame.")


def script_text(plan: dict, shots: list, steps: Optional[list] = None) -> str:
    """script.txt from the final plan: one block per shot, its scene, then its line under it (round 18: dialogue
    shots had only their line, so the scene descriptions were 7 for 8 shots and a line sat under the wrong shot)."""
    out = [plan.get("title") or "", ""]
    for k, sh in enumerate(shots):
        dur = (steps[k].get("duration") if steps and k < len(steps) else None) or sh.get("duration")
        cam = f" ({sh['camera']})" if sh.get("camera") else ""
        out.append(f"Shot {k + 1}" + (f", {float(dur):.1f} s" if dur else "") + f"{cam}")
        out.append(f"  [{sh.get('scene') or ''}]")
        if sh.get("line"):
            out.append(f"  {sh.get('speaker') or '?'}: {sh['line']}" + (f"  ({sh['delivery']})" if sh.get("delivery") else ""))
        out.append("")
    return "\n".join(out).rstrip() + "\n"


CLIP_CHECK_AT = 0.8          # how far into a clip the cast is counted (late: a figure walks in, or one is left behind)


def check_clip_cast(client, jid: str, i: int, s: dict, chars: dict, clip: Path, cp: dict, names: dict,
                    prod: dict) -> Optional[str]:
    """Counts the on-screen cast in a late frame of the clip (vision LLM, the comics' cast check); a character drawn
    twice or a figure outside the cast gets one remake on a new seed with the one-of-each wording, and the take with
    fewer extras is kept. Returns a note, or None when the clip is right or couldn't be checked."""
    vis = visible_cast(s)
    if not vis or not clip.is_file():
        return None
    work = studio._work(jid)

    def count(path: Path) -> Optional[dict]:
        try:
            dur = float(S._probe(str(path)).get("duration") or 0)
            fr = work / f"castcheck_{i:02d}.png"
            S._ffmpeg_ok("-ss", f"{max(0.0, dur * CLIP_CHECK_AT):.2f}", "-i", str(path), "-frames:v", "1", str(fr),
                         what="clip frame")
            return kit.look_cast(str(fr), vis, chars, s.get("scene") or "")
        except S.JobCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            S.log.warning("job %s shot %d: clip cast check skipped: %s", jid, i + 1, exc)
            return None
    look = count(clip)
    rec = prod.setdefault("clip_checks", {})
    if look is None:
        return None
    rec[str(i)] = {"first": {k: look.get(k) for k in ("counts", "others")}}
    if not kit._surplus(look):
        return None
    what = ", ".join([f"{n} x{c}" for n, c in kit._extras(look).items()] + [o["what"] for o in kit._others(look)])
    S.log.info("job %s shot %d: the clip has %s; making it again", jid, i + 1, what)
    producer._progress(jid)(f"video clips: shot {i + 1} again (someone was drawn twice)")
    clip2 = clip.with_name(clip.stem + "_c.mp4")
    try:
        extra = ("Exactly " + ", ".join(f"one {n}" for n in vis) + " on screen for the whole shot, never two; nobody "
                 "else appears. ")
        cpc = dict(cp, seed=cp["seed"] + 3000, prompt=extra + cp["prompt"])
        entry = S._comfy_exec(client, jid, f"clip{i}_cast", lambda cpc=cpc: S.build_ltx(cpc, f"mcp/{jid}/clip{i:02d}c", names))
        vids = S._outputs(entry, "images")
        if not vids:
            raise RuntimeError("no video returned")
        S._take(vids[0], clip2)
    except S.JobCancelled:
        raise
    except Exception as exc:  # noqa: BLE001
        S.log.warning("job %s shot %d: the remake failed: %s", jid, i + 1, exc)
        return f"shot {i + 1}: the clip has {what}; the remake failed, so it was kept"
    look2 = count(clip2)
    rec[str(i)]["second"] = {k: look2.get(k) for k in ("counts", "others")} if look2 else None
    if look2 is not None and kit._surplus(look2) < kit._surplus(look):
        clip2.replace(clip)
        if kit._surplus(look2):
            return f"shot {i + 1}: the clip had {what}; it was made again and the new one has fewer, but not none"
        return f"shot {i + 1}: the clip had {what}; it was made again and the new one is right"
    clip2.unlink(missing_ok=True)
    return f"shot {i + 1}: the clip has {what}, and a remake had it too (or couldn't be checked); the first take was kept"


SILENT_SHOT_SOUND = ("Sound: only the natural ambient sound of the scene (wind, leaves, footsteps, water); nobody "
                     "speaks, no voices, no talking, no murmuring, no singing.")
VOICE_LIMIT_S = 0.6          # seconds of voice-like sound in a shot without a line that mutes its sound
SILENT_SHOT_FACES = ("Nobody talks in this shot: every character keeps its mouth closed, no lip movement, no "
                     "speaking; only gestures and expressions.")


def _sound_sheet(parts: Path, shots: list, line_of: dict, prod: dict, muted: list, voices: dict, p: dict,
                 heard_in: list = ()) -> str:
    """sound.txt in the parts folder: for each shot what was asked for and what came back (line, effect prompt and its
    voice check, the clip's own sound), and the score's prompt and check. Returns the one-line summary for the notes."""
    rep = prod.get("sound_report") or {}
    sfx = prod.get("sfx") or {}
    rows = []
    for i, s in enumerate(shots):
        r = rep.get(f"sfx{i}") or {}
        ln = line_of.get(i)
        rows.append(f"shot {i + 1}:")
        rows.append(f"  line: {s.get('speaker')}: {s.get('line')}" if ln else "  line: none")
        rows.append("  sound note: " + (s.get("sound") or "(none: the place's ambience was used)"))
        rows.append(f"  effect prompt sent: {r.get('prompt', '?')}")
        rows.append(f"  effect: {'made' if sfx.get(str(i)) else 'NOT MADE'}"
                    + (f", voice-like {r.get('voice_s')} s after {r.get('takes')} take(s)" if r else "")
                    + (", voice parts cut" if r.get("cut") else ""))
        vc = (prod.get("voice_checks") or {}).get(str(i)) or {}
        # the clip's own voice check, for an off-screen line's clip too (round 17: only "off (the line plays)" showed)
        check = ""
        if vc:
            check = f"checked first: voice-like {vc.get('first', 0)} s"
            if "second" in vc:
                check += (f"; made again with mouths closed: voice-like {vc['second']} s, "
                          + ("the second take kept" if vc.get("kept") == "second" else "the first take kept"))
            elif vc.get("second_failed"):
                check += "; the second take failed, the first kept"
        rows.append("  clip's own sound: " + (("off (the line plays)" + (f"; {check}" if check else "")) if ln else
                                              f"{'muted (words heard there in the finished film)' if i in heard_in else 'muted' if i in muted else 'kept as ambience'}"
                                              f", voice-like {voices.get(str(i), 0)} s" + (f" ({check})" if "second" in vc else "")))
    m = rep.get("music") or {}
    rows.append("score:")
    rows.append(f"  prompt sent: {m.get('prompt', '(none)' if not prod.get('music') else '?')}")
    rows.append(f"  {'made' if prod.get('music') else 'NOT MADE'}"
                + (f", voice-like {m.get('voice_s')} s after {m.get('takes')} take(s)" if m else "")
                + (", vocals split off" if m.get("split") else "") + (", kept quieter" if m.get("quieter") else ""))
    try:
        (parts / "sound.txt").write_text("\n".join(rows) + "\n")
    except OSError:
        pass
    n_fx = len([v for v in sfx.values() if v])
    music = ("no music" if not prod.get("music") else
             "instrumental score, checked: " + ("no singing" if (m.get("voice_s") or 0) <= producer.SCORE_VOICE_LIMIT_S
                                                else "vocals split off" if m.get("split") else "some singing left"))
    return (f"sound: {len(line_of and [k for k in line_of if line_of[k]])} spoken line(s), {n_fx} of {len(shots)} sound "
            f"effects, {music}; every shot's prompts and checks are in sound.txt in the _parts folder")


def _stray_words(media: Path, work: Path, windows: list, starts: list, total: float,
                 lines_at: Optional[dict] = None) -> tuple:
    """([(word, shot index)] the recogniser hears outside the scripted lines' time windows, [shot indexes whose
    scripted line it doesn't hear: under half of the line's words in its window])."""
    try:
        heard = studio.transcribe_words(str(media), work, vad=False)
    except Exception as exc:  # noqa: BLE001
        S.log.warning("film transcript check skipped: %s", exc)
        return [], []
    unheard = []
    for i, (a, b, text) in (lines_at or {}).items():
        want = S._spoken_words(text)
        got = [t for w in heard if a <= (w["s"] + w["e"]) / 2 <= b for t in S._spoken_words(w["w"])]
        hit = sum(m.size for m in difflib.SequenceMatcher(a=want, b=got, autojunk=False).get_matching_blocks())
        S.log.info("film transcript check: shot %d's line: %d of %d word(s) heard in the mix", i + 1, hit, len(want))
        if want and hit < len(want) / 2:
            unheard.append(i)
    # the recogniser invents words over music and noise ("You", "Thank you"): a word only counts where the speech
    # detector also hears voice-like sound (which is how babble shows up), so guesses over plain music are dropped
    try:
        voiced = studio.voice_segments(str(media))
    except Exception as exc:  # noqa: BLE001
        S.log.warning("film transcript check: speech detector skipped: %s", exc)
        voiced = None
    out, guesses = [], []
    for w in heard:
        mid = (w["s"] + w["e"]) / 2
        if mid > total or any(a <= mid <= b for a, b in windows) or len(re.sub(r"\W", "", w["w"])) < 2:
            continue
        shot = max((k for k, st in enumerate(starts) if st <= mid), default=0)
        if voiced is not None and not any(a - 0.3 <= mid <= b + 0.3 for a, b in voiced):
            guesses.append((w["w"].strip(), shot))
            continue
        out.append((w["w"].strip(), shot))
    S.log.info("film transcript check: %d word(s) outside the lines: %s; %d recogniser guess(es) over sound with no "
               "voice in it, ignored: %s", len(out), out[:12], len(guesses), guesses[:12])
    return out, unheard


def _clip_voices(clip: str, work: Path) -> float:
    """Seconds of voice-like sound in a clip's own audio (the speech detector, which also hears babble that has no
    real words), 0 when it has no sound."""
    try:
        if not S._probe(clip).get("has_audio"):
            return 0.0
        return studio.voice_seconds(clip, work)
    except Exception as exc:  # noqa: BLE001
        S.log.warning("voice check of %s skipped: %s", clip, exc)
        return 0.0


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
    parts = producer._parts_dir(job)
    prog = producer._progress(jid)
    size = TIMELINE_SIZE[p["resolution"]]
    # shots without a line keep the video model's own sound as ambience, unless it has voices in it (babble)
    voices = prod.setdefault("voices", {})
    for i, s in enumerate(shots):
        if not line_of.get(i) and str(i) not in voices and Path(steps[i]["clip"]).is_file():
            prog(f"listening to shot {i + 1}'s sound")
            voices[str(i)] = round(_clip_voices(steps[i]["clip"], work), 2)
            S.log.info("job %s shot %d: the clip's own sound has %.2f s of voice-like sound%s", jid, i + 1,
                       voices[str(i)], " (muted)" if voices[str(i)] > VOICE_LIMIT_S else "")
    _save(jid, prod)
    muted = [i for i in range(len(shots)) if not line_of.get(i) and float(voices.get(str(i)) or 0) > VOICE_LIMIT_S]
    heard_in = []  # muted after the finished film's transcript heard words there
    try:
        clips, starts, t = [], [], 0.0
        for i, s in enumerate(shots):
            d = steps[i]["duration"]
            clips.append({"src": steps[i]["clip"], "kind": "video", "duration": d, "fit": "cover",
                          "volume": 0.0 if (line_of.get(i) or i in muted) else float(p.get("ambience", 0.35)),
                          "transition": "fadeblack" if i == 0 else "cut", "transition_seconds": 0.4,
                          **({"grade": steps[i]["grade"]} if steps[i].get("grade") else {})})
            starts.append(t)
            t += d
        total = t
        audio = []
        items = [(line_of[i]["path"], starts[i] + 0.25) for i in line_of if line_of[i]]
        if items:
            audio.append({"src": str(kit.place_audio(items, total, work / "dialogue.flac")), "role": "voice", "start": 0,
                          "volume": 1.0})
        # the sound effects dip about 8 dB under every spoken line (round 13: the last line played over a tin lid
        # popping open and the score, the loudest moment of the film, and the recogniser lost it there)
        spoken = {i: (starts[i] + 0.25 - 0.15, starts[i] + 0.25 + line_of[i]["dur"] + 0.15) for i in line_of if line_of[i]}
        for i, path in (prod.get("sfx") or {}).items():
            if path:
                audio.append({"src": path, "role": "sfx", "start": round(starts[int(i)] + 0.2, 3), "volume": 0.8,
                              "dips": [list(w) for w in spoken.values()], "dip_gain": 0.4})
        music = (p.get("inputs") or {}).get("music") or prod.get("music")
        if music:
            audio.append({"src": music, "role": "music", "start": 0, "volume": float(p.get("music_volume", 0.3)),
                          "loop": True, "duck": True, "fade_in": 2.0, "fade_out": 3.0})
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
        # 5.63.0: when subtitles are burned in next, the edit stays lossless and the burn-in is the one lossy encode
        # (it was CRF 18 twice); the mixes below that change only the sound copy the picture (studio.render_timeline)
        tl = {"size": size, "fps": 24, "clips": clips, "overlays": [], "texts": [], "audio": audio,
              "keep_clip_audio": True, "loudness": "youtube",
              "master": bool(words) and p.get("captions", "none") != "none"}
        raw = work / "film.mp4"
        studio.render_timeline(tl, raw, work, lambda m: prog(f"editing: {m}"), lambda: studio._cancelled(jid))
        # the last test, whatever the source: words heard outside the spoken lines (round 11: "I know." over shot 1)
        windows = [(starts[i] + 0.25 - 0.4, starts[i] + 0.25 + line_of[i]["dur"] + 0.4) for i in line_of if line_of[i]]
        lines_at = {i: (starts[i] + 0.25 - 0.4, starts[i] + 0.25 + line_of[i]["dur"] + 0.4, shots[i]["line"])
                    for i in line_of if line_of[i]}
        stray, unheard = _stray_words(raw, work, windows, starts, total, lines_at)
        if unheard:
            # a scripted line the recogniser can't pick out of the mix: the bed under it goes down further, once
            prog("lowering the sound effects and music under a line that was hard to hear, and mixing again")
            for t in audio:
                if t["role"] == "sfx":
                    t["dip_gain"] = 0.2
                elif t["role"] == "music":
                    t["dips"] = [list(spoken[i]) for i in unheard]
                    t["dip_gain"] = 0.45
            studio.render_timeline(tl, raw, work, lambda m: prog(f"editing: {m}"), lambda: studio._cancelled(jid))
            prod["lines_lowered_under"] = [i + 1 for i in unheard]
            stray, unheard = _stray_words(raw, work, windows, starts, total, lines_at)
            if unheard:
                prod.setdefault("sfx_notes", []).append(
                    "speech recognition couldn't pick out the line(s) in shot(s) " + ", ".join(str(k + 1) for k in unheard)
                    + " in the finished mix, even with the effects and music lowered under them (each is clear in its "
                    "own file in the _parts folder): listen there")
        if stray:
            shots_hit = sorted({k for _, k in stray})
            fixable = [k for k in shots_hit if not line_of.get(k) and k not in muted]
            if fixable:
                prog("muting the video model's own sound where words were heard, and mixing again")
                muted += fixable
                heard_in += fixable
                for k in fixable:
                    clips[k]["volume"] = 0.0
                studio.render_timeline(tl, raw, work, lambda m: prog(f"editing: {m}"), lambda: studio._cancelled(jid))
                stray, _unheard = _stray_words(raw, work, windows, starts, total, lines_at)
            if stray:
                prod.setdefault("sfx_notes", []).append(
                    "the finished film's transcript still hears words outside the spoken lines in shot(s) "
                    + ", ".join(str(k + 1) for k in sorted({k for _, k in stray})) + " (\""
                    + " ".join(w for w, _ in stray[:8]) + "\"): listen there; it may be the recogniser guessing over "
                    "music, or voice-like sound in the music")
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
        script.write_text(script_text(plan, shots, steps))
        files["script_txt"] = S._url(script)
        notes = list(plan.get("notes") or [])
        notes.insert(0, f"{len(shots)} shots, {total:.0f} s, {len(items)} spoken line(s)"
                     + (f"; title: {plan['title']}" if plan.get("title") else ""))
        want = float(p.get("length") or 0)
        if want and total > want * 1.1:
            planned = sum(float(s.get("duration") or 0) for s in shots)
            notes.insert(1, f"{total:.0f} s, {total - want:.0f} s over the {want:.0f} s asked: " + (
                "the spoken lines are longer than their shots" if planned <= want * 1.1 else
                f"the shots add up to {planned:.0f} s"))
        notes += [n for n in prod.get("sfx_notes") or [] if n not in notes]
        notes += [n for n in prod.get("frame_notes") or [] if n not in notes]
        ln = producer.lines_note(prod)
        if ln:
            notes.append(ln)
        if prod.get("lines_lowered_under") and not unheard:
            notes.append("the effects and music were lowered further under the line(s) in shot(s) "
                         + ", ".join(map(str, prod["lines_lowered_under"])) + " so they stand out in the mix")
        notes.append(_sound_sheet(parts, shots, line_of, prod, muted, voices, p, heard_in))
        babble = [i for i in muted if i not in heard_in]
        if prod.get("off_screen"):
            notes.append("the line in shot(s) " + ", ".join(map(str, prod["off_screen"])) + " is spoken off screen "
                         "(narrator or a character not in the shot): no lip-sync there, and the characters on screen "
                         "were asked to keep their mouths closed")
        if prod.get("talk_retakes"):
            notes.append("the video model made a character talk where the script has no line in shot(s) "
                         + ", ".join(map(str, prod["talk_retakes"])) + "; the clip was made again with mouths closed")
        if babble:
            notes.append("the video model's own sound had voice-like babble in shot(s) "
                         + ", ".join(str(i + 1) for i in babble) + "; their sound was muted (music and sound effects "
                         "kept), so a character there may move its lips without sound: listen and look there")
        if heard_in:
            notes.append("the finished film's transcript heard words in shot(s) " + ", ".join(str(i + 1) for i in heard_in)
                         + ", so the video model's own sound there was muted and the film mixed again")
        if prod.get("resumed_from"):
            notes.append(f"Continued from the failed run {prod['resumed_from']}: its plan and finished shots were reused.")
        made = [n for n, v in (prod.get("refs") or {}).items() if v]
        if made:
            notes.append(f"character references made for: {', '.join(made)} (in the _parts folder; save the ones you "
                         "like as characters in the console to reuse them)")
        if not prod.get("resumed_from"):
            _record_film(job, len(shots), total, len(items))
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
video_engine: auto (default: LongCat at the best quality level when installed, else shots) | longcat (one continuous
  take that holds the face and lip-sync past 10 minutes; renders 480p and is upscaled 2x for 720p; no angle cuts) |
  shots (cut at pauses into LTX-2.3 shots with alternating framing).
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
captions: none (default; .srt still made) | clean | boxed | pop. engine: voxcpm (default) | breeze | ming | drama.
Time: long. About 7 minutes per shot plus about 1 minute per second of film at 720p (half at 480p), and more for
spoken lines: a 30 s film takes about an hour. The queued reply gives the time for this film, measured from earlier
films on this server."""


# ================================================================== film timing (measured, so the estimate is honest)
# reference times on the RTX 4060 Ti at 720p (chat tests): 5 shots / 30 s with no speech took 66 min, 11 shots / 45 s
# took 121 min, so roughly 7 min per shot (keyframe, clip set-up) plus 52 s per second of film (LTX clips) and a few
# minutes for planning, music and editing; a spoken line adds its voice and a lip-synced clip
FILM_REF = {"shot_s": 420.0, "sec_s": 52.0, "line_s": 90.0, "fixed_s": 300.0}


def _film_file():
    return S.STATE_DIR / "film_timing.json"


def _film_rows() -> list:
    """Measured films: the timing file, plus finished films in the job history from before the file existed (the
    same runs media_status already counts)."""
    try:
        rows = [r for r in json.loads(_film_file().read_text()) if isinstance(r, dict) and r.get("total_s")]
    except Exception:  # noqa: BLE001
        rows = []
    seen = {r.get("job") for r in rows}
    from datetime import datetime
    for j in list(getattr(S, "_jobs", {}).values()):
        if j.get("tool") != "create_short_film" or j.get("status") != "done" or j.get("id") in seen \
                or j.get("resumed") or (j.get("prod") or {}).get("resumed_from"):
            continue
        try:
            total = (datetime.fromisoformat(str(j["finished"])) - datetime.fromisoformat(str(j["started"]))).total_seconds()
            shots = (j.get("prod") or {}).get("plan", {}).get("shots") or []
            secs = float((j.get("video") or {}).get("duration") or 0) or sum(float(x.get("duration") or 0) for x in shots)
        except Exception:  # noqa: BLE001
            continue
        if total > 60 and shots and secs:
            rows.append({"job": j["id"], "t": str(j["finished"]), "shots": len(shots), "seconds": secs, "total_s": total,
                         "lines": sum(1 for x in shots if x.get("line")),
                         "res": (j.get("params") or {}).get("resolution", "720p")})
    # oldest first (rows recorded before the time was kept count as oldest)
    return sorted(rows, key=lambda r: str(r.get("t") or ""))


def _film_ref(shots: int, seconds: float, lines: int, res: str) -> float:
    k = 0.5 if str(res).startswith("480p") else 1.0
    return FILM_REF["fixed_s"] + k * (FILM_REF["shot_s"] * shots + FILM_REF["sec_s"] * seconds) + FILM_REF["line_s"] * lines


def _film_ratios() -> list:
    """measured / reference for the most recent films on this server (newest last)."""
    rows = _film_rows()[-5:]                            # the newest films: the speed of the current setup
    return [r["total_s"] / max(60.0, _film_ref(r["shots"], r["seconds"], r.get("lines", 0), r.get("res", "720p")))
            for r in rows if r.get("shots") and r.get("seconds")]


def film_estimate(shots: int, seconds: float, lines: int, res: str) -> tuple[float, bool]:
    """Seconds for a film of this shape, and whether it comes from measured films on this server (the reference
    model scaled by the median of measured / reference) or from the reference times alone."""
    ratios = sorted(_film_ratios())
    base = _film_ref(shots, seconds, lines, res)
    if ratios:
        return base * __import__("statistics").median(ratios), True
    return base, False


def film_band() -> tuple[float, float]:
    """The range around the estimate, from how far the measured films spread around their median: wide with one or
    two films, narrowing as more are measured (round 5 ran 3x over a first estimate, round 7 15% under)."""
    r = sorted(_film_ratios())
    if len(r) < 2:
        return 0.8, 1.3
    med = __import__("statistics").median(r)
    if len(r) >= 4:                                     # drop the single most extreme film on each side
        r = r[1:-1]
    lo = min(0.9, max(0.6, r[0] / med * 0.95))
    hi = max(1.1, min(1.6, r[-1] / med * 1.05))
    return lo, hi


def film_eta_text(secs: float, measured: bool) -> str:
    m = secs / 60
    lo_f, hi_f = film_band() if measured else (0.8, 1.3)
    lo, hi = max(5, int(m * lo_f // 5 * 5)), int(-(-m * hi_f // 5) * 5)
    hi = max(hi, lo + 5)
    return f"roughly {lo}-{hi} minutes" + (" (from the measured times of earlier films)" if measured else
                                " (a first estimate from reference times; measured on this server from this film on)")


def film_speed_line() -> str:
    secs, measured = film_estimate(7, 30, 3, "720p")
    return (f"create_short_film: a 30 s film (7 shots, 3 spoken lines, 720p) takes about {round(secs / 60)} minutes"
            + (" (measured)" if measured else " (estimate)"))


def _record_film(job: dict, shots: int, seconds: float, lines: int) -> None:
    from datetime import datetime, timezone
    try:
        t0 = datetime.fromisoformat(str(job.get("started") or job.get("created")))
        total = (datetime.now(timezone.utc) - (t0 if t0.tzinfo else t0.replace(tzinfo=timezone.utc))).total_seconds()
    except Exception:  # noqa: BLE001
        return
    if total < 60 or job.get("resumed"):
        return
    try:
        rows = json.loads(_film_file().read_text()) if _film_file().is_file() else []
    except Exception:  # noqa: BLE001
        rows = []
    rows = [r for r in rows if isinstance(r, dict)][-29:] + [{
        "job": job.get("id"), "t": datetime.now(timezone.utc).isoformat(), "shots": int(shots), "seconds": round(float(seconds), 1), "lines": int(lines),
        "res": job["params"].get("resolution", "720p"), "total_s": round(total, 1)}]
    try:
        _film_file().write_text(json.dumps(rows, indent=0))
    except OSError:
        pass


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
        engine: Literal["voxcpm", "breeze", "ming", "drama"] = "voxcpm",
        setting: str = "a bright modern studio",
        angles: bool = True,
        style: Optional[str] = None,
        resolution: Literal["720p", "720p_vertical", "480p", "480p_vertical", "square"] = "720p",
        captions: Literal["auto", "pop", "clean", "boxed", "none"] = "auto",
        music: str = "none",
        video_engine: Literal["auto", "longcat", "shots"] = "auto",
        seed: Optional[int] = None,
        name: Optional[str] = None,
    ) -> str:
        library = S._check_library(library)
        if video_engine not in ("auto", "longcat", "shots"):
            raise ValueError('video_engine must be "auto", "longcat" or "shots"')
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
                  "style": S._check_text("style", style or "", 300, required=False) or None,
                  "video_engine": presenter_engine(video_engine)}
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
        lc = params["video_engine"] == "longcat"
        return S.submit(tool="create_presenter_video", workflow="presenter", kind="video", library=library,
                        name=S.slug(name or (ch["name"] if ch else "presenter"), "presenter"), params=params,
                        model_label=("VoxCPM2 + LongCat-Video-Avatar 1.6 + studio" if lc
                                     else "VoxCPM2 + FLUX 3 Klein + LTX-2.3 + studio"),
                        eta=(_presenter_longcat_eta(params) if lc
                             else "about 1 minute per 2-3 s of video at 720p (half at 480p)"))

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
        engine: Literal["voxcpm", "breeze", "ming", "drama"] = "voxcpm",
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
        if params.get("shots"):
            n_lines = sum(1 for sh in params["shots"] if sh.get("line"))
            film_s = sum(float(sh.get("duration") or 4.5) for sh in params["shots"])
        elif script:
            n_lines = sum(1 for ln in script.splitlines() if re.match(r"\s*[A-Za-z][\w .'-]{0,30}:\s*\S", ln))
            film_s = params["length"]
        else:
            n_lines = 0 if re.search(r"\b(silent|no (dialogue|talking|words))\b", story or "", re.I) \
                else max(1, round(n_est * 0.4))
            film_s = params["length"]
        secs, measured = film_estimate(n_est, film_s, n_lines, resolution)
        return S.submit(tool="create_short_film", workflow="short_film", kind="video", library=library,
                        name=S.slug(name or title or (story or script or "short film")[:40], "film"), params=params,
                        model_label="FLUX 3 Klein + VoxCPM2 + LTX-2.3/2.5 + Stable Audio + studio",
                        eta=film_eta_text(secs, measured))
