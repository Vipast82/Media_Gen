"""create_clone_music_video (5.46.0): a music or parody video of real people from their photos, in one job.

The Sherry & Rodney video of 2026-12-12, made by hand over an evening, as one call:
  1. the song's vocal stem (separate_stems), and who sings where: the parts of a make_duet_song job, parts given by
     the caller, or the sung stretches found in the word timing (transcribe_media), alternating singers;
  2. a shot list: sung parts cut into shots of up to 10 s that alternate a close-up (InfiniteTalk, the face photo)
     and a full-body shot (Wan 2.2 S2V, the full-body photo); shared parts alternate the singers every 5 s;
     stretches with no singing of 4 s or more become dance shots (Wan Animate 2 copying dance_video, else Wan Dancer
     dancing to the song), with optional b-roll prompts (LTX) mixed in;
  3. every shot as a child job (a restart resumes after the last finished one), each driven by its singer's own
     vocal so the mouths move with the right voice;
  4. optionally each performance shot upscaled 2x (RelayVSR), then edit_video lays them back to back under the
     song, frame-exact.
The photos need likeness_consent=true (the people themselves, or adults who agreed), and are refused when the vision
model reads them as someone under 18 or a well-known public figure (bodymotion.likeness_check).
"""
from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path
from typing import Literal, Optional

log = logging.getLogger("media-mcp.clonevideo")
S = None

SHOT_MAX = 10.0            # a sung shot is at most this long
SHOT_MIN = 3.0             # ... and at least this (shorter leftovers join the shot before)
BOTH_SHOT = 5.0            # shared parts switch singer this often
DANCE_GAP = 4.0            # no singing for this long: a dance (or b-roll) shot
WORD_JOIN = 2.5            # sung words closer than this belong to one sung stretch
SIZES = {"vertical": ("480p_vertical", "vertical", "vertical"), "landscape": ("480p", "landscape", "landscape")}

DOC = """Make a MUSIC VIDEO or PARODY VIDEO of real people from their photos, in one call: they sing their parts
(close-ups with InfiniteTalk alternating with full-body shots with Wan 2.2 S2V) and dance in the instrumental
stretches (copying dance_video with Wan Animate 2, or dancing to the beat with Wan Dancer), cut to the song.
song: the finished song (job_id, upload: or link): a make_duet_song or generate_parody_song job, generate_music, or
  any song. A make_duet_song job brings its two vocals and who-sings-where by itself.
characters: 1 or 2 people, in the order of the duet's singers A and B: each a saved character name, or
  {"name": "Sherry", "photo": <face or waist-up photo>, "body_photo": <full-body photo, optional>}.
likeness_consent: default true (the owner's photos, personal use); false refuses. Public figures and anyone under 18
  are refused either way.
parts: optional, who sings when: [{"start": 17, "end": 36.8, "who": "Sherry"}, {"start": 36.8, "end": 55.6,
  "who": "Rodney"}, {"start": 55.6, "end": 75.7, "who": "both"}, {"start": 0, "end": 17, "who": "dance"}].
  Without it: the duet's parts, else the sung stretches alternate between the characters.
dance_video: optional clip whose moves the dance shots copy. Without it, LTX first makes a reference dance in
  dance_style (street, kpop, latin, tap, classical, country, two_step, disco, swing, ballroom) at dance_energy (low,
  medium, high, max) and Wan Animate 2 copies it onto each person, which keeps their faces. dance_engine="dancer"
  uses Wan Dancer instead (only with full-body photos and its five styles).
broll: optional list of up to 8 prompts for scenery shots (LTX) mixed into the stretches without singing.
prompt: optional scene for all shots ("a cozy farmhouse decorated for Christmas").
size: vertical (default) or landscape. sharpen: upscale each performance shot 2x first (RelayVSR; default true).
beat_cuts: move the cuts between shots onto the song's beat (default true; Beat This! in the singer service).
This is long: about 1-2 hours per minute of song on a 16 GB card."""


# ------------------------------------------------------------------ the plan
def sung_stretches(words: list, join: float = WORD_JOIN) -> list[tuple[float, float]]:
    out: list = []
    for w in words:
        s, e = float(w.get("s", w.get("start", 0))), float(w.get("e", w.get("end", 0)))
        if out and s - out[-1][1] <= join:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(round(a, 2), round(b, 2)) for a, b in out]


def parts_from_words(words: list, duration: float, names: list[str]) -> list[dict]:
    """Sung stretches alternate between the characters; gaps of DANCE_GAP or more are dance parts, shorter gaps go to
    the stretch before (the singer holds the frame between lines)."""
    parts: list = []
    t = 0.0
    k = 0
    for a, b in sung_stretches(words):
        if a - t >= DANCE_GAP:
            parts.append({"start": t, "end": a, "who": "dance"})
        elif parts:
            parts[-1]["end"] = a
        else:
            a = 0.0
        parts.append({"start": a if parts or a else 0.0, "end": b, "who": names[k % len(names)]})
        k += 1
        t = b
    if duration - t >= DANCE_GAP:
        parts.append({"start": t, "end": duration, "who": "dance"})
    elif parts:
        parts[-1]["end"] = duration
    else:
        parts.append({"start": 0.0, "end": duration, "who": "dance"})
    return _tidy(parts, duration)


def _tidy(parts: list, duration: float) -> list:
    parts = sorted((dict(p) for p in parts if float(p["end"]) > float(p["start"])), key=lambda p: float(p["start"]))
    out: list = []
    t = 0.0
    for p in parts:
        s, e = max(float(p["start"]), t), min(float(p["end"]), duration)
        if s > t + 0.05:                       # a hole: the dancers fill it (or the shot before holds)
            if s - t >= DANCE_GAP or not out:
                out.append({"start": t, "end": s, "who": "dance"})
            else:
                out[-1]["end"] = s
        if e > s:
            if out and out[-1]["who"] == p["who"]:
                out[-1]["end"] = e
            else:
                out.append({"start": s, "end": e, "who": p["who"]})
            t = e
    if duration - t > 0.05:
        if out and (duration - t < DANCE_GAP):
            out[-1]["end"] = duration
        else:
            out.append({"start": t, "end": duration, "who": "dance"})
    return [{"start": round(p["start"], 2), "end": round(p["end"], 2), "who": p["who"]} for p in out]


def _cuts(length: float, size: float) -> list[float]:
    n = max(1, round(length / size + 0.49))
    while n > 1 and length / n < SHOT_MIN:
        n -= 1
    return [length / n] * n


def shot_list(parts: list, names: list[str], broll: list[str]) -> list[dict]:
    """[{start, end, kind: close|body|dance|broll, who}] covering the song, in order."""
    shots: list = []
    turn = 0
    dance_turn = 0
    broll = list(broll or [])
    for p in parts:
        s, e, who = float(p["start"]), float(p["end"]), p["who"]
        if who == "dance":
            for ln in _cuts(e - s, SHOT_MAX):
                if broll and dance_turn % 2 == 1:
                    shots.append({"start": s, "end": s + ln, "kind": "broll", "who": None, "prompt": broll.pop(0)})
                else:
                    shots.append({"start": s, "end": s + ln, "kind": "dance", "who": names[dance_turn % len(names)]})
                dance_turn += 1
                s += ln
        elif who == "both" and len(names) > 1:
            k = 0
            for ln in _cuts(e - s, BOTH_SHOT):
                shots.append({"start": s, "end": s + ln, "kind": "close" if k % 4 < 2 else "body",
                              "who": names[k % len(names)]})
                k += 1
                s += ln
        else:
            singer = names[0] if who == "both" else who
            for ln in _cuts(e - s, SHOT_MAX):
                shots.append({"start": s, "end": s + ln, "kind": "close" if turn % 2 == 0 else "body", "who": singer})
                turn += 1
                s += ln
    return [dict(x, start=round(x["start"], 3), end=round(x["end"], 3)) for x in shots]


BEAT_CUT_NEAR = 0.6         # a cut inside a sung or a danced stretch moves this far to land on a downbeat
BEAT_CUT_EDGE = 0.25        # a cut where singing starts or stops moves only this far, and to any beat
BEAT_SHOT_MIN = 2.4         # no shot is made shorter than this by moving a cut


def snap_shots(shots: list, grid: Optional[dict]) -> tuple[list, int]:
    """5.65.1: the cuts between shots moved onto the song's beat (find_beats' grid: {"beats", "downbeats"}). A cut
    between two shots of the same kind of stretch (both sung, or both without singing) goes to the nearest downbeat
    within BEAT_CUT_NEAR; a cut where the singing starts or stops goes to the nearest beat within BEAT_CUT_EDGE, since
    that cut is placed by the words. The first start and the last end stay. Returns (shots, cuts moved)."""
    grid = grid or {}
    beats = [float(t) for t in grid.get("beats") or []]
    downs = [float(t) for t in grid.get("downbeats") or []] or beats
    if len(shots) < 2 or len(beats) < 4:
        return shots, 0
    out = [dict(x) for x in shots]
    sung = lambda x: x["kind"] in ("close", "body")             # noqa: E731
    moved = 0
    for i in range(len(out) - 1):
        a, b = out[i], out[i + 1]
        cut = float(a["end"])
        if abs(float(b["start"]) - cut) > 0.01:                  # not a shared cut
            continue
        same = sung(a) == sung(b)
        tries = [(min(downs, key=lambda t: abs(t - cut)), BEAT_CUT_NEAR)] if same else []
        tries.append((min(beats, key=lambda t: abs(t - cut)), BEAT_CUT_EDGE))     # else a plain beat, a short way
        for near, reach in tries:
            if abs(near - cut) > reach + 1e-6:
                continue
            if abs(near - cut) < 0.02:                          # it is on the beat already
                break
            if near - float(a["start"]) < BEAT_SHOT_MIN - 1e-6 or float(b["end"]) - near < BEAT_SHOT_MIN - 1e-6:
                continue
            a["end"] = b["start"] = round(near, 3)
            moved += 1
            break
    return out, moved


# ------------------------------------------------------------------ the job
def _child(client, jid: str, prod: dict, key: str, tool: str, label: str, **kw) -> dict:
    if not prod.get(key):
        spec = S.capture_job(tool, **kw)
        prod[key] = S.create_child(jid, spec)
        kids = list((S._get(jid) or {}).get("children") or [])
        S._update(jid, prod=prod, children=kids + [prod[key]])
    if (S._get(jid) or {}).get("status") == "cancelled":
        raise S.JobCancelled()
    S._update(jid, progress=label)
    return S.run_child(client, prod[key], label)


def _file(job: dict, *keys) -> Optional[Path]:
    for k in keys:
        url = (job.get("files") or {}).get(k)
        if url:
            p = S._url_to_path(url)
            if p and Path(p).is_file():
                return Path(p)
    return None


def _up(path, name: str) -> str:
    import reuse
    return reuse._as_upload(Path(path), name)


def run_clone_video(client, jid: str) -> None:
    job = S._get(jid)
    p = job["params"]
    if job["status"] != "running":
        S._update(jid, status="running", started=S.now())
    prod = dict(job.get("prod") or {})
    lib = job["library"]
    nm = job["name"]
    chars = p["characters"]
    names = [c["name"] for c in chars]
    song = p["inputs"]["song"]
    duration = float(p["duration"])
    vocals: dict = {}
    # 1. the vocals and who sings where
    duet = p.get("duet") or {}
    if duet.get("vocal_a") and duet.get("vocal_b") and len(names) == 2:
        vocals = {names[0]: duet["vocal_a"], names[1]: duet["vocal_b"]}
    else:
        st = _child(client, jid, prod, "stems", "separate_stems", "splitting off the vocals",
                    song=_up(song, f"{jid}_song{Path(song).suffix}"), library=lib, name=f"{nm}_stems")
        v = _file(st, "vocals_dry_flac", "vocals_flac")
        if not v:
            raise RuntimeError("the vocal split left no vocal track")
        vocals = {n: str(v) for n in names}
    parts = p.get("parts")
    if not parts and duet.get("spans") and len(names) == 2:
        who = {"a": names[0], "b": names[1], "both": "both"}
        parts = _tidy([{"start": x["start"], "end": x["end"], "who": who.get(x["who"], "both")}
                       for x in duet["spans"]], duration)
        sung = duet.get("sung") or [0, duration]
        first, last = float(sung[0]), float(sung[1])
        if parts and first >= DANCE_GAP:          # the intro before the first word: dancing
            parts = [{"start": 0, "end": first - 0.3, "who": "dance"}] + \
                [dict(x, start=max(x["start"], first - 0.3)) for x in parts if x["end"] > first - 0.3]
        if parts and duration - last >= DANCE_GAP + 1:    # the outro after the last word
            parts = [dict(x, end=min(x["end"], last + 1.0)) for x in parts if x["start"] < last + 1.0] + \
                [{"start": last + 1.0, "end": duration, "who": "dance"}]
        parts = _tidy(parts, duration)
    if not parts:
        tr = _child(client, jid, prod, "words", "transcribe_media", "timing the sung words",
                    media=_up(vocals[names[0]], f"{jid}_vocals.flac"), library=lib, language="auto",
                    name=f"{nm}_words")
        wf = _file(tr, "words_json")
        words = json.loads(wf.read_text()).get("words") if wf else []
        parts = parts_from_words(words or [], duration, names)
    shots = prod.get("shots")
    if not shots:
        shots = shot_list(parts, names, p.get("broll") or [])
        if p.get("beat_cuts", True):           # 5.65.1: cuts on the beat, when the singer service can hear it
            try:
                import gapfill
                S._update(jid, progress="listening for the beat, to cut on it")
                grid = gapfill.beat_grid(jid, song)
            except S.JobCancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                log.warning("job %s: cuts not put on the beat: %s", jid, exc)
                grid = None
            if grid:
                shots, moved = snap_shots(shots, grid)
                prod["beat_cuts"] = {"bpm": grid.get("bpm"), "moved": moved, "cuts": max(0, len(shots) - 1)}
    prod["shots"] = shots
    prod["parts"] = parts
    S._update(jid, prod=prod)
    it_res, body_size = SIZES[p["size"]][0], SIZES[p["size"]][1]
    by_name = {c["name"]: c for c in chars}
    up_cache: dict = dict(prod.get("ups") or {})

    def ref(path: str, tag: str) -> str:
        if path not in up_cache:
            up_cache[path] = _up(path, f"{jid}_{tag}{Path(path).suffix or '.png'}")
            prod["ups"] = up_cache
            S._update(jid, prod=prod)
        return up_cache[path]
    scene = p.get("prompt") or ""
    if (any(x["kind"] == "dance" for x in shots) and not p["inputs"].get("dance")
            and p.get("dance_engine", "copy") == "copy"):
        # 5.46.3: one reference dance in the asked style (LTX), copied onto each person by Wan Animate 2. Wan Dancer
        # invented a different dancer from close-up photos in the first test (a stranger in front of Sherry's face).
        import bodymotion as B
        landscape = p["size"] == "landscape"
        ref_job = _child(client, jid, prod, "dance_ref", "generate_video", "making the reference dance (LTX)",
                         prompt=B.reference_dance_prompt(p.get("dance_style") or "street",
                                                         p.get("dance_energy") or "medium", landscape),
                         library=lib, resolution="480p" if landscape else "480p_vertical", duration_seconds=10,
                         quality_level="standard",       # 5.65.2: read for its motion only (see bodymotion)
                         seed=int(p["seed"]) + 999, name=f"{nm}_moves")
        rp = _file(ref_job, "mp4")
        if rp:
            p = dict(p, inputs=dict(p["inputs"], dance=str(rp)), dance_start=0.0,
                     dance_length=float(S._probe(rp).get("duration") or 10))
            S._update(jid, params=p)
    dance_at = float(p.get("dance_start") or 0)
    clips: list = []
    fallbacks: list = []
    vlen: dict = {}
    for i, sh in enumerate(shots):
        key = f"shot{i:03d}"
        ln = round(sh["end"] - sh["start"], 3)
        label = f"shot {i + 1} of {len(shots)} ({sh['kind']}{', ' + sh['who'] if sh.get('who') else ''})"
        c = by_name.get(sh.get("who") or "", chars[0])
        voice = vocals.get(c["name"]) or next(iter(vocals.values()))
        if voice not in vlen:
            vlen[voice] = float(S._probe(voice).get("duration") or 0)
        sln = ln
        if vlen[voice] and sh["kind"] in ("close", "body"):    # 5.46.4: never ask for more voice than is left
            sln = max(1.0, min(ln, math.floor((vlen[voice] - sh["start"]) * 100) / 100 - 0.01))
        try:
            out = _shot(client, jid, prod, key, label, sh, c, voice, sln, i, ref, scene, it_res, body_size, nm, lib, p,
                        dance_at)
        except S.JobCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            if sh["kind"] == "close":
                raise
            # 5.46.1: a full-body, dance or scenery shot that fails (out of memory, a missing model) becomes a
            # close-up of the singer (or the first person) instead of failing the whole video
            log.warning("job %s: %s failed (%s); a close-up instead", jid, key, exc)
            fallbacks.append(f"shot {i + 1} ({sh['kind']}) failed and became a close-up: {str(exc)[:120]}")
            alt = dict(sh, kind="close", who=c["name"])
            if vlen[voice]:
                sln = max(1.0, min(ln, math.floor((vlen[voice] - sh["start"]) * 100) / 100 - 0.01))
            out = _shot(client, jid, prod, key + "_alt", label + " (close-up instead)", alt, c, voice, sln, i, ref,
                        scene, it_res, body_size, nm, lib, p, dance_at)
        if sh["kind"] == "dance" and p["inputs"].get("dance"):
            dlen = float(p.get("dance_length") or 0)
            dance_at = (float(p.get("dance_start") or 0) if dlen and dance_at + ln > dlen else dance_at) + ln
        clip = out["id"]
        if p.get("sharpen", True) and sh["kind"] in ("close", "body", "dance"):
            try:
                up = _child(client, jid, prod, f"up{i:03d}", "upscale_video", f"sharpening {label}", video=clip,
                            library=lib, scale=2, engine="auto", name=f"{nm}_{key}_x2")
                clip = up["id"]
            except S.JobCancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                log.warning("job %s: %s not sharpened (%s)", jid, key, exc)
        clips.append({"src": clip, "duration": ln})
    # 4. the edit: back to back under the song
    # 5.63.0: no fps: the edit runs at the rate most of the footage has (it was fixed at 25, so 32 fps body shots lost
    # 7 of every 32 interpolated frames and 30 / 24 fps shots were dropped and repeated too); shots at another rate
    # are named in the edit's notes
    ed = _child(client, jid, prod, "edit", "edit_video", "cutting the video to the song", clips=clips, library=lib,
                audio=[{"src": ref(song, "song"), "role": "music", "duck": False}], size=p["size"],
                keep_clip_audio=False, loudness="none", name=nm)
    mp4 = _file(ed, "mp4")
    if not mp4:
        raise RuntimeError("the edit left no video")
    plan = S._dest(lib, "video") / f"{nm}_{jid[:8]}_shots.json"
    plan.write_text(json.dumps({"parts": parts, "shots": shots}, indent=1))
    counts = {k: sum(1 for x in shots if x["kind"] == k) for k in ("close", "body", "dance", "broll")}
    notes = [f"{len(shots)} shots cut to the song: {counts['close']} close-up(s) (InfiniteTalk), {counts['body']} "
             f"full-body singing (Wan 2.2 S2V), {counts['dance']} dance (" +
             ("Wan Animate 2 copying the dance clip" if p["inputs"].get("dance") else "Wan Dancer to the song") + ")"
             + (f", {counts['broll']} scenery (LTX)" if counts["broll"] else "")
             + ("; each performance shot upscaled 2x" if p.get("sharpen", True) else ""),
             "who sings when: " + "; ".join(f"{x['start']:.1f}-{x['end']:.1f} s {x['who']}" for x in parts)] + fallbacks
    notes += [n for n in (ed.get("notes") or []) if "fps" in str(n) and "fitted" in str(n)]     # 5.63.0
    bc = prod.get("beat_cuts") or {}
    if bc.get("cuts"):
        notes.append(f"{bc.get('moved', 0)} of {bc['cuts']} cuts were moved onto the beat"
                     + (f" ({bc['bpm']:g} BPM)" if bc.get("bpm") else "")
                     + "; a cut placed by where the singing starts or stops moves at most a quarter second")
    info = S._probe(mp4)
    S._update(jid, status="done", finished=S.now(), files={"mp4": S._url(mp4), "shots_json": S._url(plan)},
              video=info, duration=info.get("duration"), notes=notes, progress=None, prod=prod)


def _shot(client, jid, prod, key, label, sh, c, voice, ln, i, ref, scene, it_res, body_size, nm, lib, p, dance_at):
    if sh["kind"] == "close":
        return _child(client, jid, prod, key, "generate_video", label,
                     prompt=f"{c.get('look') or 'The person'} sings to the camera with feeling, expressive face, "
                            f"natural head movement. {scene}".strip(),
                     library=lib, image=ref(c["photo"], f"{c['key']}_face"), audio=ref(voice, f"{c['key']}_vocal"),
                     audio_start_seconds=sh["start"], duration_seconds=max(2.0, ln), resolution=it_res,
                     engine="infinitetalk", seed=int(p["seed"]) + i, name=f"{nm}_{key}")
    elif sh["kind"] == "body":
        return _child(client, jid, prod, key, "generate_singing_video", label,
                     photo=ref(c["body_photo"], f"{c['key']}_body"), audio=ref(voice, f"{c['key']}_vocal"),
                     library=lib, likeness_consent=True, audio_start_seconds=sh["start"], seconds=max(1.0, ln),
                     vocal_stem="off", size=body_size,
                     prompt=f"{c.get('look') or 'The person'} sings and moves with the music, full body in "
                            f"frame. {scene}".strip(), seed=int(p["seed"]) + i, name=f"{nm}_{key}")
    elif sh["kind"] == "dance":
        kw = dict(photo=ref(c["body_photo"], f"{c['key']}_body"), library=lib, likeness_consent=True,
                  size=body_size, prompt=f"{c.get('look') or 'A person'} dancing, full body in frame. "
                                          f"{scene}".strip(), seed=int(p["seed"]) + i, name=f"{nm}_{key}")
        if p["inputs"].get("dance"):
            dlen = float(p.get("dance_length") or 0)
            if dlen and dance_at + ln > dlen:
                dance_at = float(p.get("dance_start") or 0)        # back to the start of the clip's part
            return _child(client, jid, prod, key, "generate_dance_video", label,
                         dance_video=ref(p["inputs"]["dance"], "dance"), dance_start_seconds=dance_at,
                         seconds=max(1.0, ln), keep_clip_audio=False, **kw)
        else:
            return _child(client, jid, prod, key, "generate_dance_video", label,
                         music=ref(p["inputs"]["song"], "song"), music_start_seconds=sh["start"], seconds=max(5.0, ln),
                         style=p.get("dance_style") or "street", energy=p.get("dance_energy") or "medium",
                         engine="dancer" if p.get("dance_engine") == "dancer" else "auto", **kw)
    else:
        return _child(client, jid, prod, key, "generate_video", label, prompt=sh["prompt"], library=lib,
                     duration_seconds=min(10.0, max(2.0, ln)), resolution="720p_vertical" if p["size"] ==
                     "vertical" else "720p", seed=int(p["seed"]) + i, name=f"{nm}_{key}")


def _character(spec, library: str, k: int) -> dict:
    import story
    if isinstance(spec, str):
        saved = story.load_character(library, spec)
        if not saved or not saved.get("image"):
            raise ValueError(f"characters[{k}]: no saved character '{spec}' with a picture in the {library} library")
        spec = {"name": saved["name"], "photo": saved["image"], "body_photo": saved.get("body_image"),
                "look": saved.get("description")}
    if not isinstance(spec, dict):
        raise ValueError(f"characters[{k}] must be a saved character name or {{name, photo, body_photo}}")
    name = re.sub(r"\s+", " ", str(spec.get("name") or f"Singer {k + 1}")).strip()[:40]
    saved = story.load_character(library, name) or {}
    photo = spec.get("photo") or saved.get("image")
    if not photo:
        raise ValueError(f"characters[{k}] ({name}): a photo is needed")
    return {"name": name, "key": S.slug(name, "singer")[:20], "photo_ref": photo,
            "body_ref": spec.get("body_photo") or saved.get("body_image") or photo,
            "look": str(spec.get("look") or saved.get("description") or "")[:200]}


def register(server) -> None:
    global S
    S = server
    S.LOCAL_RUNNERS["clone_video"] = run_clone_video
    S.RUN_TIMEOUTS["clone_video"] = max(S.JOB_TIMEOUT, 24 * 3600)
    import bodymotion as B

    @S.mcp.tool(description=DOC + "\n" + S.LIBRARY_NOTE + "\nseed, name: optional.\n\n" + S.MEDIA_NOTE)
    def create_clone_music_video(song: str, characters: list, library: str, likeness_consent: bool = True,
                                 parts: Optional[list] = None, dance_video: Optional[str] = None,
                                 dance_start_seconds: float = 0.0,
                                 dance_style: Literal["street", "kpop", "latin", "tap", "classical", "country",
                                                      "two_step", "disco", "swing", "ballroom"] = "street",
                                 dance_engine: Literal["copy", "dancer"] = "copy",
                                 dance_energy: Literal["low", "medium", "high", "max"] = "medium",
                                 broll: Optional[list] = None, prompt: Optional[str] = None,
                                 size: Literal["vertical", "landscape"] = "vertical", sharpen: bool = True,
                                 beat_cuts: bool = True,
                                 seed: Optional[int] = None, name: Optional[str] = None) -> str:
        if not likeness_consent:
            raise ValueError(B.CONSENT_TEXT)
        lib = S._check_library(library)
        if not isinstance(characters, list) or not 1 <= len(characters) <= 2:
            raise ValueError("characters: 1 or 2 people")
        chars = [_character(c, lib, k) for k, c in enumerate(characters)]
        if len({c["name"].lower() for c in chars}) < len(chars):
            raise ValueError("characters: give each person a different name")
        for c in chars:
            c["photo"] = B._photo(c.pop("photo_ref"), f"{c['name']}'s photo", True)
            c["body_photo"] = B._photo(c.pop("body_ref"), f"{c['name']}'s full-body photo", True)
        song_path = S._media(song, "audio", "song")
        duration = float(S._probe(song_path).get("duration") or 0)
        if not 10 <= duration <= 600:
            raise ValueError(f"song: 10-600 s (got {duration:.0f} s)")
        params = {"characters": chars, "duration": round(duration, 3), "size": size, "sharpen": bool(sharpen),
                  "beat_cuts": bool(beat_cuts),
                  "dance_style": dance_style, "dance_energy": dance_energy, "seed": S._seed(seed),
                  "dance_engine": dance_engine,
                  "prompt": S._check_text("prompt", prompt or "", 400, required=False),
                  "inputs": {"song": song_path}, "likeness_consent": True}
        m = S.JOB_ID_RE.search((song or "").lower())
        src = S._get(m.group(1)) if m else None
        if src and src.get("tool") == "make_duet_song":
            files = src.get("files") or {}
            va, vb, pj = (S._url_to_path(files.get(k) or "") for k in ("vocal_a_flac", "vocal_b_flac", "parts_json"))
            if va and vb and Path(va).is_file() and Path(vb).is_file():
                params["duet"] = {"vocal_a": str(va), "vocal_b": str(vb)}
                if pj and Path(pj).is_file():
                    pdata = json.loads(Path(pj).read_text())
                    params["duet"]["spans"] = pdata.get("spans") or []
                    if pdata.get("sung"):
                        params["duet"]["sung"] = pdata["sung"]
        if parts:
            names = {c["name"].lower(): c["name"] for c in chars}
            clean = []
            for k, x in enumerate(parts):
                if not isinstance(x, dict):
                    raise ValueError(f"parts[{k}] must be {{start, end, who}}")
                who = str(x.get("who") or "").strip()
                w = names.get(who.lower()) or ("both" if who.lower() in ("both", "duet", "all") else
                                               "dance" if who.lower() in ("dance", "instrumental", "none") else None)
                if not w:
                    raise ValueError(f"parts[{k}].who must be one of {', '.join(names.values())}, both or dance")
                clean.append({"start": float(x.get("start") or 0), "end": float(x.get("end") or 0), "who": w})
            params["parts"] = _tidy(clean, duration)
        if dance_video:
            dv = S._media(dance_video, "video", "dance_video")
            params["inputs"]["dance"] = dv
            params["dance_start"] = float(S._check_range("dance_start_seconds", dance_start_seconds, 0, 36000))
            params["dance_length"] = float(S._probe(dv).get("duration") or 0)
        if broll:
            params["broll"] = [S._check_text("broll", str(b), 300) for b in list(broll)[:8]]
        hours = max(1, round(duration / 60 * 1.5))
        return S.submit(tool="create_clone_music_video", workflow="clone_video", kind="video", library=lib,
                        name=S.slug(name or "clone_music_video", "music_video"), params=params,
                        model_label="InfiniteTalk + Wan 2.2 S2V + Wan Animate 2 / Wan Dancer",
                        eta=f"about {hours} hour(s)")
