"""
One singer job, run in its own process by singer_api.py (so all GPU memory is returned when it ends).

    python singer_job.py /singer/work/<id>

reads   <dir>/spec.json   {"kind": "analyze" | "separate" | "sing", ...}
writes  <dir>/status.json {"state", "progress", "error", "result"} as it goes, and its outputs inside <dir>.

Runs inside the SoulX-Singer checkout (SOULX_DIR, default /opt/soulx), whose code expects its models under
./pretrained_models (a link to /singer/models). Models are downloaded on first use.
"""
from __future__ import annotations

import functools
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

SOULX_DIR = Path(os.environ.get("SOULX_DIR", "/opt/soulx"))
MODELS = Path(os.environ.get("SINGER_MODELS", "/singer/models"))
PROMPTS = Path(os.environ.get("SINGER_PROMPTS", "/singer/prompts"))
APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SOULX_DIR))
sys.path.insert(0, str(APP_DIR))
os.chdir(SOULX_DIR)

import parody_map as pm  # noqa: E402
import vocal_shape as vs  # noqa: E402

WORK: Path
STATUS: dict = {}
DEVICE = os.environ.get("SINGER_DEVICE", "cuda")
PREPROCESS_FILES = [
    "mel-band-roformer-karaoke/*", "dereverb_mel_band_roformer/*", "rmvpe/*", "rosvot/**",
    "parakeet-tdt-0.6b-v2/*", "speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch/**",
]


def status(**kw) -> None:
    try:   # keep fields the API added (cancel_requested)
        STATUS.update({k: v for k, v in json.loads((WORK / "status.json").read_text()).items() if k not in STATUS})
    except (OSError, json.JSONDecodeError):
        pass
    STATUS.update(kw, updated=time.time())
    tmp = WORK / "status.tmp"
    tmp.write_text(json.dumps(STATUS))
    tmp.replace(WORK / "status.json")
    if "progress" in kw:
        print(time.strftime("%H:%M:%S"), kw["progress"], flush=True)


def ffmpeg(*args: str) -> None:
    r = subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg: " + (r.stderr or "")[-400:])


def free_gpu() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


# ------------------------------------------------------------------ models
def ensure_models(svs: bool = False, svc: bool = False, preprocess: bool = True) -> None:
    from huggingface_hub import snapshot_download
    (SOULX_DIR / "pretrained_models").exists() or (SOULX_DIR / "pretrained_models").symlink_to(MODELS)
    want = []
    if preprocess:
        want.append(("Soul-AILab/SoulX-Singer-Preprocess", "SoulX-Singer-Preprocess", PREPROCESS_FILES, "rmvpe/rmvpe.pt"))
    if svs:
        want.append(("Soul-AILab/SoulX-Singer", "SoulX-Singer", ["model.pt", "*.json", "*.yaml", "*.md"], "model.pt"))
    if svc:
        want.append(("Soul-AILab/SoulX-Singer", "SoulX-Singer", ["model-svc.pt", "*.json", "*.yaml", "*.md"], "model-svc.pt"))
    for repo, folder, patterns, marker in want:
        dest = MODELS / folder
        if (dest / marker).is_file() and (dest / f".ok-{Path(marker).name}").is_file():
            continue
        status(state="downloading", progress=f"downloading {folder} models (first use only)")
        snapshot_download(repo_id=repo, local_dir=str(dest), allow_patterns=patterns)
        (dest / f".ok-{Path(marker).name}").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


@functools.lru_cache(maxsize=4096)
def g2p(word: str, language: str = "English") -> str:
    from preprocess.tools.g2p import g2p_transform
    return g2p_transform([word], language)[0]


@functools.lru_cache(maxsize=4096)
def syllables(word: str) -> int:
    if word == pm.SP:
        return 0
    try:
        ph = g2p(word)
    except Exception:  # noqa: BLE001
        return pm.rough_syllables(word)
    if ph.startswith("en_"):
        return max(1, sum(1 for p in ph[3:].split("-") if p and p[-1].isdigit()))
    return 1 if ph != pm.SP else pm.rough_syllables(word)


# ------------------------------------------------------------------ analysis helpers
def tempo_and_key(path: Path) -> dict:
    import librosa
    import numpy as np
    y, sr = librosa.load(str(path), sr=22050, mono=True, duration=240)
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr).mean(axis=1)
    major = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    minor = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
    best = max(((float(np.corrcoef(np.roll(prof, k), chroma)[0, 1]), f"{names[k]} {mode}")
                for prof, mode in ((major, "major"), (minor, "minor")) for k in range(12)))
    return {"bpm": round(float(np.atleast_1d(tempo)[0]), 1), "key": best[1], "key_confidence": round(best[0], 2)}


def to_wav(src: Path, dest: Path, sr: int = 44100, mono: bool = False, max_s: float | None = None) -> Path:
    args = ["-i", str(src)]
    if max_s:
        args += ["-t", str(max_s)]
    args += ["-ar", str(sr), "-ac", "1" if mono else "2", "-c:a", "pcm_s16le", str(dest)]
    ffmpeg(*args)
    return dest


def separator():
    from preprocess.tools import VocalSeparator
    root = "pretrained_models/SoulX-Singer-Preprocess"
    return VocalSeparator(
        sep_model_path=f"{root}/mel-band-roformer-karaoke/mel_band_roformer_karaoke_becruily.ckpt",
        sep_config_path=f"{root}/mel-band-roformer-karaoke/config_karaoke_becruily.yaml",
        der_model_path=f"{root}/dereverb_mel_band_roformer/dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt",
        der_config_path=f"{root}/dereverb_mel_band_roformer/dereverb_mel_band_roformer_anvuew.yaml",
        use_der=True, device=DEVICE)       # off by default in SoulX; without it the "dry" vocal keeps its reverb


def separate(src: Path, out: Path) -> dict:
    import soundfile as sf
    status(state="separating", progress="separating the lead vocal from the music (and removing reverb)")
    sep = separator().process(str(src))
    vocal, acc = out / "vocal.wav", out / "acc.wav"
    sf.write(vocal, sep.vocals_dereverbed.T, sep.sample_rate)          # dry lead vocal: what the models read
    # instrumental = mix minus the lead vocal *with* its reverb (SoulX's own "accompaniment" subtracts the dry vocal,
    # which would leave the original singer's reverb tail in the backing track)
    sf.write(acc, (sep.mix - sep.vocals).T, sep.sample_rate)
    sf.write(out / "vocal_with_reverb.wav", sep.vocals.T, sep.sample_rate)
    del sep
    free_gpu()
    return {"vocal": "vocal.wav", "instrumental": "acc.wav", "vocal_with_reverb": "vocal_with_reverb.wav"}


def transcribe(vocal: Path, out: Path, language: str, max_merge_ms: int = 30000) -> list[dict]:
    """SoulX's own preprocess steps (pipeline.run, minus separation), with progress per segment."""
    import librosa
    from preprocess.tools import F0Extractor, LyricTranscriber, NoteTranscriber, VocalDetector
    from preprocess.utils import convert_metadata, merge_short_segments
    root = "pretrained_models/SoulX-Singer-Preprocess"
    status(progress="finding the sung lines")
    # max_duration: SoulX's default (300 s) cuts the f0 curve at 5:00, so later lines would never be found
    f0x = F0Extractor(model_path=f"{root}/rmvpe/rmvpe.pt", device=DEVICE, max_duration=660)
    vocal_f0 = f0x.process(str(vocal), f0_path=str(vocal).replace(".wav", "_f0.npy"))
    segments = VocalDetector(cut_wavs_output_dir=str(out / "cut_wavs")).process(str(vocal), f0=vocal_f0)
    asr = LyricTranscriber(zh_model_path=f"{root}/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
                           en_model_path=f"{root}/parakeet-tdt-0.6b-v2/parakeet-tdt-0.6b-v2.nemo", device=DEVICE)
    notes = NoteTranscriber(rosvot_model_path=f"{root}/rosvot/rosvot/model.pt",
                            rwbd_model_path=f"{root}/rosvot/rwbd/model.pt", device=DEVICE)
    metadata = []
    for i, seg in enumerate(segments):
        status(progress=f"transcribing words and notes: part {i + 1} of {len(segments)}")
        f0x.process(seg["wav_fn"], f0_path=seg["wav_fn"].replace(".wav", "_f0.npy"))
        words, durs = asr.process(seg["wav_fn"], language)
        seg.update(words=words, word_durs=durs, language=language)
        metadata.append(notes.process(seg, segment_info=seg))
    audio, sr = librosa.load(str(vocal), sr=None, mono=True)
    merged = merge_short_segments(audio, sr, metadata, out / "long_cut_wavs", max_duration_ms=max_merge_ms)
    final = []
    for item in merged:
        f0x.process(item.wav_fn, f0_path=item.wav_fn.replace(".wav", "_f0.npy"))
        final.append(convert_metadata(item))
    (out / "metadata.json").write_text(json.dumps(final, ensure_ascii=False, indent=1))
    del asr, notes, f0x
    free_gpu()
    return final


# ------------------------------------------------------------------ kinds
def do_separate(spec: dict) -> dict:
    ensure_models(preprocess=True)
    src = to_wav(WORK / spec["input"], WORK / "input.wav")
    return separate(src, WORK)


def do_analyze(spec: dict) -> dict:
    ensure_models(preprocess=True)
    language = spec.get("language", "English")
    src = to_wav(WORK / spec["input"], WORK / "input.wav")
    stems = separate(src, WORK)
    meta = transcribe(WORK / "vocal.wav", WORK, language)
    status(progress="measuring tempo and key")
    try:
        tk = tempo_and_key(WORK / "acc.wav")
    except Exception as exc:  # noqa: BLE001
        tk = {"error": str(exc)[:200]}
    lines = pm.phrases(meta, syllables)
    import soundfile as sf
    info = sf.info(str(WORK / "input.wav"))
    fast = [p["n"] for p in lines if p["syl_per_s"] > 6.0]
    sung = sum(p["end"] - p["start"] for p in lines)
    analysis = {
        "language": language, "duration": round(info.duration, 2), **tk, "lines": lines, "stems": stems,
        "segments": len(meta), "sung_seconds": round(sung, 1),
        "checks": {
            "fast_lines": fast,
            "words_found": sum(p["words"] for p in lines),
            "note": ("few words were recognised: the vocal may be buried, effected or not in "
                     f"{language}" if sum(p["words"] for p in lines) < max(8, sung / 2) else None),
        },
    }
    (WORK / "analysis.json").write_text(json.dumps(analysis, ensure_ascii=False, indent=1))
    return analysis


def prepare_prompt(spec: dict) -> dict:
    """Timbre reference: transcribe the voice clip once and cache it by content."""
    src = Path(spec["voice_path"])
    sha = hashlib.sha1(src.read_bytes()).hexdigest()[:16]
    d = PROMPTS / f"{sha}_{spec.get('voice_language', 'English')}{'_sep' if spec.get('voice_has_music') else ''}"
    done = d / "prompt.json"
    if done.is_file():
        return json.loads(done.read_text())
    d.mkdir(parents=True, exist_ok=True)
    status(progress="learning the voice from its clip (first use of this voice only)")
    wav = to_wav(src, d / "clip.wav", mono=True, max_s=30)
    vocal = wav
    if spec.get("voice_has_music"):          # a clip of you singing over music: take the music out first
        separate(wav, d)
        vocal = d / "vocal.wav"
    meta = transcribe(vocal, d, spec.get("voice_language", "English"), max_merge_ms=30000)
    if not meta:
        raise RuntimeError("no voice was found in the voice clip; use 5-30 s of one person singing or speaking clearly")
    first = meta[0]
    cut = d / "long_cut_wavs" / f"{first['index']}.wav"
    rec = {"dir": str(d), "meta": first, "wav": str(cut), "f0": str(cut).replace(".wav", "_f0.npy"),
           "seconds": round((first["time"][1] - first["time"][0]) / 1000, 1)}
    done.write_text(json.dumps(rec))
    return rec


def voice_kind(f0_path: str) -> dict:
    """Is the voice clip sung or spoken? Sung notes hold a steady pitch; speech glides. Share of voiced 100 ms
    windows whose pitch stays within half a semitone."""
    import numpy as np
    try:
        f0 = np.load(f0_path).astype(float).ravel()
    except (OSError, ValueError):
        return {"kind": "unknown"}
    voiced = f0 > 40
    if voiced.sum() < 50:
        return {"kind": "unknown"}
    semis = np.where(voiced, 12 * np.log2(np.maximum(f0, 1) / 440.0), np.nan)
    # average over 180 ms first: vibrato (5-7 Hz) wobbles a held note but the note itself stays put
    k = 9
    smooth = np.convolve(np.nan_to_num(semis), np.ones(k) / k, mode="same")
    full = np.convolve(voiced.astype(float), np.ones(k), mode="same") >= k
    semis = np.where(full, smooth, np.nan)
    win, steady, total = 5, 0, 0                      # 5 frames = 100 ms
    for k in range(0, len(semis) - win, win):
        w = semis[k:k + win]
        if np.isnan(w).any():
            continue
        total += 1
        steady += float(np.nanmax(w) - np.nanmin(w)) < 0.5
    share = steady / total if total else 0.0
    return {"kind": "singing" if share >= 0.45 else "speech", "steady_share": round(share, 2)}


def conversion_octave(src_hz, tgt_hz, tgt_sung):
    """Octave shift for two-stage stage 2. People sing a few semitones above their speaking pitch (a spoken clip is
    counted 25 % higher); the clip's voice sits an octave away from the original singer when it is more than about
    5 semitones (1.34x) higher or lower. Otherwise 0, which keeps the original key."""
    import numpy as np
    if not src_hz or not tgt_hz:
        return 0
    gap = float(np.log2(tgt_hz * (1.0 if tgt_sung else 1.25) / src_hz))
    return 12 if gap > 0.42 else (-12 if gap < -0.42 else 0)


def original_singer_clip(an: Path, meta: list[dict], dest: Path, want_s: float = 18.0) -> Path | None:
    """5.51.7: up to ~18 s of the song's own lead vocal (its sung, de-reverbed lines), joined: the voice prompt for
    the first stage of a two-stage parody. Singing it in the original singer's voice keeps the model in its own
    domain (sung prompt, the song's own style); the second stage only swaps the timbre."""
    import numpy as np
    import soundfile as sf
    parts, total, rate = [], 0.0, None
    for seg in sorted(meta, key=lambda m: -(m["time"][1] - m["time"][0])):       # the longest lines first
        f = an / "long_cut_wavs" / f"{seg['index']}.wav"
        if not f.is_file():
            continue
        a, sr = sf.read(str(f), dtype="float32", always_2d=True)
        if rate is None:
            rate = sr
        if sr != rate:
            continue
        a = a.mean(axis=1)
        parts.append(a[: int(12 * sr)])
        total += min(len(a) / sr, 12.0)
        if total >= want_s:
            break
    if not parts or total < 4.0:
        return None
    gap = np.zeros(int(0.25 * rate), dtype=np.float32)
    joined = np.concatenate([x for p_ in parts for x in (p_, gap)])[: int(28 * rate)]
    sf.write(str(dest), joined, rate)
    return dest


def do_sing(spec: dict) -> dict:
    import numpy as np
    import soundfile as sf
    import torch
    mode = spec.get("mode", "parody")
    method = spec.get("method", "auto") if mode == "parody" else "direct"
    ensure_models(preprocess=True, svs=mode == "parody", svc=mode == "cover" or method != "direct")
    an = Path(spec["analysis_dir"])
    meta = json.loads((an / "metadata.json").read_text())
    rng = spec.get("range")
    keep = (float(rng[0]), float(rng[1])) if rng else None
    prompt = prepare_prompt(spec)
    prompt.setdefault("voice", voice_kind(prompt["f0"]))
    free_gpu()
    seed = int(spec.get("seed", 1234))
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32))
    from soulxsinger.utils.file_utils import load_config
    config = load_config("soulxsinger/config/soulxsinger.yaml")
    import soulx_compat
    if soulx_compat.patch():
        print(time.strftime("%H:%M:%S"), "decoder patched for this transformers version", flush=True)
    sr = config.audio.sample_rate
    total = sf.info(str(an / "vocal.wav")).duration
    out = np.zeros(int(total * sr) + sr, dtype=np.float32)
    shift = spec.get("pitch_shift", "auto")
    auto = shift in (None, "auto")
    shift_n = 0 if auto else int(shift)
    fp16 = spec.get("fp16", True)
    reports = []
    tune_strength = max(0.0, min(1.0, float(spec.get("tune", 0) or 0)))
    # 5.51.7: two-stage parody. "auto" uses it when the target voice clip is speech: a spoken prompt makes the
    # singing model sing like someone talking; singing in the original singer's voice and then converting the
    # timbre beat direct speech-prompted singing on naturalness and word errors at equal voice match (R2Sing, 2026)
    two_stage = mode == "parody" and (method == "two_stage" or
                                      (method == "auto" and (prompt.get("voice") or {}).get("kind") == "speech"))
    sing_prompt = prompt
    if two_stage:
        clip = original_singer_clip(an, meta, WORK / "stage1_voice.wav")
        if clip is None:
            print(time.strftime("%H:%M:%S"), "two-stage: no usable original vocal; singing directly", flush=True)
            two_stage = False
        else:
            status(progress="learning the original singer's voice (two-stage parody)")
            sing_prompt = prepare_prompt(dict(spec, voice_path=str(clip), voice_has_music=False))
            free_gpu()
    stage1: list = []                                # (segment, raw take) for the timbre conversion

    def shape(audio, seg, i, total_parts):
        """Pitch correction toward the notes (if asked), then short fades so part joins never click."""
        if tune_strength > 0:
            status(progress=f"tuning part {i + 1} of {total_parts}")
            try:
                audio = vs.tune(audio, sr, seg, tune_strength)
            except Exception as exc:  # noqa: BLE001 - an untuned part beats a failed song
                print(time.strftime("%H:%M:%S"), f"tuning part {i + 1} skipped:", exc, flush=True)
        return vs.edge_fade(audio, sr)
    if mode == "parody":
        lines = {int(k): v for k, v in (spec.get("lines") or {}).items()}
        new_meta, reports = pm.apply_lyrics(meta, lines, syllables, lambda w: g2p(w, meta[0].get("language", "English")),
                                            language=meta[0].get("language", "English"), keep_range=keep)
        control = spec.get("control") or "score"
        if control in ("score", "smooth") and spec.get("legato", True):
            new_meta = vs.legato(new_meta)              # tiny gaps inside a phrase: words join instead of stopping
        sing_control = control
        if control == "smooth":                          # the clear notes, sung along a natural pitch curve
            for seg in new_meta:
                seg["f0"] = vs.smooth_f0(seg)
            sing_control = "melody"
        (WORK / "target_metadata.json").write_text(json.dumps(new_meta, ensure_ascii=False, indent=1))
        from cli.inference import build_model
        from soulxsinger.utils.data_processor import DataProcessor
        status(state="singing", progress="loading the singing model")
        model = build_model(str(MODELS / "SoulX-Singer" / "model.pt"), config, device=DEVICE, use_fp16=fp16)
        dp = DataProcessor(hop_size=config.audio.hop_size, sample_rate=sr,
                           phoneset_path="soulxsinger/utils/phoneme/phone_set.json", device=DEVICE)
        prompt_data = dp.process(dict(sing_prompt["meta"]), sing_prompt["wav"])
        lang = meta[0].get("language", "English")
        listener = None
        if spec.get("word_check", True) and lang == "English":
            import word_check as wc
            status(progress="loading the word check (speech recognition)")
            try:
                listener = wc.Listener(f"{MODELS}/SoulX-Singer-Preprocess/parakeet-tdt-0.6b-v2/parakeet-tdt-0.6b-v2.nemo",
                                       DEVICE, WORK / "word_check")
            except Exception as exc:  # noqa: BLE001 - singing still works without the check
                print(time.strftime("%H:%M:%S"), "word check unavailable:", exc, flush=True)
        retries = max(0, min(4, int(spec.get("retries", 2)))) if listener else 0
        by_seg: dict[int, list[dict]] = {}
        for r in reports:
            if r.get("seg") is not None and r.get("text"):
                by_seg.setdefault(r["seg"], []).append(r)
        for i, seg in enumerate(new_meta):
            target = dp.process(dict(seg), None)
            seg_t0 = seg["time"][0] / 1000
            checks = by_seg.get(i, []) if listener else []
            spans = [(r["start"] - seg_t0, r["end"] - seg_t0) for r in checks]
            takes: list = []
            scores: list[list[dict]] = []
            choice: list[int] = []
            for attempt in range(1 + (retries if checks else 0)):
                status(progress=f"singing part {i + 1} of {len(new_meta)}" + (f", take {attempt + 1}" if attempt else ""))
                torch.manual_seed(seed + 1000 * attempt)
                with torch.no_grad():
                    # stage 1 of a two-stage parody sings in the original singer's own range (no shift)
                    take = model.infer({"prompt": prompt_data, "target": target},
                                       auto_shift=auto and not two_stage, pitch_shift=0 if two_stage else shift_n,
                                       n_steps=int(spec.get("steps", config.infer.n_steps)),
                                       cfg=float(spec.get("cfg", config.infer.cfg)), control=sing_control, use_fp16=fp16)
                takes.append(take.squeeze().float().cpu().numpy())
                if not checks:
                    break
                status(progress=f"checking the words of part {i + 1} of {len(new_meta)}")
                scores.append(listener.score(takes[-1], sr, spans, [r["text"] for r in checks]))
                choice = [max(range(len(scores)), key=lambda t, j=j: scores[t][j]["clarity"]) for j in range(len(checks))]
                if all(scores[choice[j]][j]["clarity"] >= wc.CLEAR for j in range(len(checks))):
                    break
            if checks:
                audio = wc.splice(takes, choice, spans, sr) if len(takes) > 1 else takes[0]
                for j, r in enumerate(checks):
                    best = scores[choice[j]][j]
                    r.update(clarity=best["clarity"], heard=best["heard"][:200], takes=len(takes))
            else:
                audio = takes[0]
            if two_stage:
                stage1.append((i, seg, audio))
                continue
            audio = shape(audio, seg, i, len(new_meta))
            s0 = int(seg["time"][0] / 1000 * sr)
            n = min(len(audio), len(out) - s0)
            out[s0:s0 + n] = audio[:n]
        if listener:
            del listener
        if two_stage:
            del model
            free_gpu()
            from cli.inference_svc import build_model as build_svc
            from soulxsinger.utils.audio_utils import load_wav
            from preprocess.tools import F0Extractor
            status(progress="loading the voice conversion model (two-stage parody)")
            model = build_svc(str(MODELS / "SoulX-Singer" / "model-svc.pt"), config, device=DEVICE, use_fp16=fp16)
            f0x = F0Extractor(model_path="pretrained_models/SoulX-Singer-Preprocess/rmvpe/rmvpe.pt", device=DEVICE,
                              max_duration=660)
            pt_wav = load_wav(prompt["wav"], sr).to(DEVICE)
            pt_f0 = torch.from_numpy(np.load(prompt["f0"])).unsqueeze(0).to(DEVICE)
            (WORK / "stage1").mkdir(exist_ok=True)
            # 5.51.8: the key for stage 2. SoulX's auto shift aims at the clip's SPEAKING pitch, so a woman's spoken
            # clip turned a man's sung line into a low voice (151 Hz median on the first live test). Cross-gender
            # conversions move a whole octave (it keeps the song's key, the usual choice in voice-conversion
            # covers); otherwise no shift. A pitch_shift the user gave is kept.
            conv_auto, conv_shift = auto, shift_n
            if auto:
                src = [np.load(str(an / "long_cut_wavs" / f"{m['index']}.wav").replace(".wav", "_f0.npy"))
                       for m in meta if (an / "long_cut_wavs" / f"{m['index']}_f0.npy").is_file()]
                src_f0 = np.concatenate([x.ravel() for x in src]) if src else np.zeros(1)
                tgt_f0 = np.load(prompt["f0"]).ravel()
                s_med = float(np.median(src_f0[src_f0 > 40])) if (src_f0 > 40).any() else 0.0
                t_med = float(np.median(tgt_f0[tgt_f0 > 40])) if (tgt_f0 > 40).any() else 0.0
                if s_med and t_med:
                    octave = conversion_octave(s_med, t_med, (prompt.get("voice") or {}).get("kind") == "singing")
                    conv_auto, conv_shift = False, octave
                    print(time.strftime("%H:%M:%S"), f"two-stage key: original {s_med:.0f} Hz, target {t_med:.0f} Hz "
                          f"-> {octave:+d} semitones", flush=True)
            for k, (i, seg, raw) in enumerate(stage1):
                status(progress=f"turning part {k + 1} of {len(stage1)} into the target voice")
                wav = WORK / "stage1" / f"{i}.wav"
                sf.write(str(wav), raw, sr)
                f0x.process(str(wav), f0_path=str(wav).replace(".wav", "_f0.npy"))
                gt_wav = load_wav(str(wav), sr).to(DEVICE)
                gt_f0 = torch.from_numpy(np.load(str(wav).replace(".wav", "_f0.npy"))).unsqueeze(0).to(DEVICE)
                with torch.no_grad():
                    conv, _ = model.infer(pt_wav=pt_wav, gt_wav=gt_wav, pt_f0=pt_f0, gt_f0=gt_f0, auto_shift=conv_auto,
                                          pitch_shift=conv_shift, n_steps=int(spec.get("steps", 32)),
                                          cfg=float(spec.get("cfg", 3.0)), use_fp16=fp16)
                audio = shape(conv.squeeze().float().cpu().numpy(), seg, i, len(new_meta))
                s0 = int(seg["time"][0] / 1000 * sr)
                n = min(len(audio), len(out) - s0)
                out[s0:s0 + n] = audio[:n]
            del f0x
    else:
        from cli.inference_svc import build_model as build_svc
        from soulxsinger.utils.audio_utils import load_wav
        status(state="singing", progress="loading the voice conversion model")
        model = build_svc(str(MODELS / "SoulX-Singer" / "model-svc.pt"), config, device=DEVICE, use_fp16=fp16)
        pt_wav = load_wav(prompt["wav"], sr).to(DEVICE)
        pt_f0 = torch.from_numpy(np.load(prompt["f0"])).unsqueeze(0).to(DEVICE)
        segs = [s for s in meta if not keep or not (s["time"][1] / 1000 <= keep[0] or s["time"][0] / 1000 >= keep[1])]
        for i, seg in enumerate(segs):
            status(progress=f"converting part {i + 1} of {len(segs)} to the new voice")
            wav = an / "long_cut_wavs" / f"{seg['index']}.wav"
            gt_wav = load_wav(str(wav), sr).to(DEVICE)
            gt_f0 = torch.from_numpy(np.load(str(wav).replace(".wav", "_f0.npy"))).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                audio, _ = model.infer(pt_wav=pt_wav, gt_wav=gt_wav, pt_f0=pt_f0, gt_f0=gt_f0, auto_shift=auto,
                                       pitch_shift=shift_n, n_steps=int(spec.get("steps", 32)),
                                       cfg=float(spec.get("cfg", 3.0)), use_fp16=fp16)
            audio = shape(audio.squeeze().float().cpu().numpy(), seg, i, len(segs))
            s0 = int(seg["time"][0] / 1000 * sr)
            n = min(len(audio), len(out) - s0)
            out[s0:s0 + n] = audio[:n]
    del model
    free_gpu()
    if keep:
        a, b = max(0, int((keep[0] - 0.5) * sr)), min(len(out), int((keep[1] + 0.5) * sr))
        out = out[a:b]
    sf.write(WORK / "vocal_new.wav", out[: int(total * sr)] if not keep else out, sr)
    for r in reports:            # keep the job record small: the timing fields were only for the word check
        for k in ("seg", "start", "end"):
            r.pop(k, None)
    return {"vocal": "vocal_new.wav", "sample_rate": sr, "lines": reports, "range": list(keep) if keep else None,
            "prompt_seconds": prompt.get("seconds"), "control": spec.get("control") or "score" if mode == "parody" else None,
            "tune": tune_strength,
            "legato": bool(spec.get("legato", True)) and (spec.get("control") or "score") != "melody" if mode == "parody" else None,
            "voice_clip": prompt.get("voice"), "method": "two_stage" if mode == "parody" and two_stage else "direct",
            "conversion_shift": conv_shift if mode == "parody" and two_stage else None}


def do_score(spec: dict) -> dict:
    """5.53: the audio judges for Media_Gen's quality system (audio_judge.py): speaker match, Audiobox Aesthetics,
    CLAP text match. CPU by default, so it never needs the GPU that ComfyUI or a singing job holds."""
    import audio_judge
    items = spec.get("items") or []
    status(progress=f"judging {len(items)} take(s)")
    t0 = time.time()
    scores = audio_judge.score(items, device=str(spec.get("device") or "cpu"))
    return {"scores": scores, "seconds": round(time.time() - t0, 1)}


_JUDGES: dict = {}


def serve_score() -> None:
    """5.62.4: a long-lived scoring worker (singer_api starts it with --serve-score). It reads one job folder per line
    on stdin, scores with judges it keeps loaded, and writes status.json as a job process does. Each score job used
    to start a new process that imported PyTorch and loaded every judge model again (12-14 s for three or four short
    takes, most of it start-up). singer_api stops the worker after SCORE_KEEP_SECONDS idle to give the RAM back."""
    global WORK
    import audio_judge
    for line in sys.stdin:
        d = line.strip()
        if not d:
            continue
        WORK = Path(d)
        STATUS.clear()
        try:
            spec = json.loads((WORK / "spec.json").read_text())
            status(state="starting", progress="starting", kind="score")
            dev = str(spec.get("device") or "cpu")
            warm = dev in _JUDGES
            j = _JUDGES.setdefault(dev, audio_judge.Judges(dev))
            j._ref_cache.clear()                    # reference clips are per job
            items = spec.get("items") or []
            status(progress=f"judging {len(items)} take(s)")
            t0 = time.time()
            scores = audio_judge.score(items, device=dev, judges=j)
            status(state="done", progress="done",
                   result={"scores": scores, "seconds": round(time.time() - t0, 1), "warm": warm})
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            status(state="failed", error=f"{type(exc).__name__}: {exc}"[:1500])


def main() -> None:
    global WORK
    if sys.argv[1:] == ["--serve-score"]:
        return serve_score()
    WORK = Path(sys.argv[1])
    spec = json.loads((WORK / "spec.json").read_text())
    status(state="starting", progress="starting", kind=spec.get("kind"))
    try:
        fn = {"analyze": do_analyze, "separate": do_separate, "sing": do_sing, "score": do_score}[spec["kind"]]
        result = fn(spec)
        status(state="done", progress="done", result=result)
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        status(state="failed", error=f"{type(exc).__name__}: {exc}"[:1500])
        sys.exit(1)


if __name__ == "__main__":
    main()
