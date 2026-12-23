"""5.53: audio judges for Media_Gen's quality system (claude/media-gen-quality-design-2026-12-18.md in the project).

Runs inside the singer container (it already has torch, torchaudio and transformers), on the CPU by default so a
judge never fights ComfyUI or SoulX for the 4060 Ti. Each model is loaded only when a request needs it:

  speaker  microsoft/wavlm-base-plus-sv (WavLM x-vector): cosine similarity of a take to the target voice's clip.
           The TTSDS2 study found speaker-embedding similarity among the metrics closest to listeners (~0.6 Spearman).
  aes      facebook/audiobox-aesthetics (CC-BY-4.0): production quality (PQ), content enjoyment (CE), usefulness (CU),
           complexity (PC), 1-10.
  clap     laion/larger_clap_general (Apache-2.0): how well a sound matches its text (cosine of the embeddings).

score(items) -> one dict per item: {"speaker": 0.83, "aes": {"PQ": 7.2, ...}, "clap": 0.41} (only what was asked).

5.65.0: two tools that are not judges ride the same worker (it is the one process here with torch that never takes
the GPU from ComfyUI):
  beats    Beat This! 1.1.0 (CPJKU, MIT): beat and downbeat times of a song, from its first second.
  isolate  Inworld Voice Isolator 1.5 (Apache-2.0): a recording split into the voice and the rest, 48 kHz. The item
           names where the two files go ("out", "out_rest") and the policy ("foreground", "both" or "vocals").
"""
from __future__ import annotations

import os
import subprocess
from typing import Optional

import numpy as np

SPEAKER_MODEL = os.environ.get("JUDGE_SPEAKER_MODEL", "microsoft/wavlm-base-plus-sv")
CLAP_MODEL = os.environ.get("JUDGE_CLAP_MODEL", "laion/larger_clap_general")
MAX_SECONDS = 30.0            # a judge listens to at most this much (the middle of a long file)
# 5.62: song-level judges. SongEval (ASLP-lab, CC BY-NC-SA 4.0: private use) scores coherence, musicality,
# memorability, clarity and naturalness 1-5 from MuQ-large features (OpenMuQ, CC BY-NC 4.0); Parakeet reads the
# words back for songs with lyrics (on the whole mix: the takes of one song are compared with each other).
SONGEVAL_DIR = os.environ.get("SONGEVAL_DIR", "/opt/songeval")
MUQ_MODEL = os.environ.get("JUDGE_MUQ_MODEL", "OpenMuQ/MuQ-large-msd-iter")
SONG_MAX_SECONDS = 120.0
PARAKEET = os.environ.get("JUDGE_PARAKEET",
                          "/singer/models/SoulX-Singer-Preprocess/parakeet-tdt-0.6b-v2/parakeet-tdt-0.6b-v2.nemo")
LYRIC_CHUNK_S = 20.0


def _xclip_stand_in() -> None:
    """MuQ's package imports x_clip's tokenizer for a text model SongEval never uses; a stand-in keeps x_clip (and
    its training dependencies) out of this image."""
    import sys
    import types
    if "x_clip" in sys.modules:
        return
    try:
        import x_clip  # noqa: F401
        return
    except Exception:  # noqa: BLE001
        pass
    m, t = types.ModuleType("x_clip"), types.ModuleType("x_clip.tokenizer")

    def _no_text(*_a, **_k):
        raise RuntimeError("the x_clip text tokenizer is not installed (SongEval needs only MuQ's audio model)")
    # muq_mulan/models/text.py reads tokenizer.vocab_size as a default argument when it is imported (5.61.1: the
    # None stand-in failed with "'NoneType' object has no attribute 'vocab_size'"); 49408 is x_clip's CLIP BPE size
    t.tokenizer = types.SimpleNamespace(vocab_size=49408, tokenize=_no_text, encode=_no_text, decode=_no_text)
    m.tokenizer = t
    sys.modules["x_clip"], sys.modules["x_clip.tokenizer"] = m, t


BEATS_MODEL = os.environ.get("JUDGE_BEATS_MODEL", "final0")       # "small0" is 8 MB and nearly as good
BEATS_MAX_SECONDS = 1200.0
ISOLATOR_MODEL = os.environ.get("JUDGE_ISOLATOR_MODEL", "inworld/voice-isolator-v1.5")
ISOLATE_MAX_SECONDS = 900.0
ISOLATE_POLICIES = ("foreground", "both", "vocals")


def load_start(path: str, rate: int, max_s: float, channels: int = 1) -> np.ndarray:
    """Float32 at rate from the first second on (ffmpeg, so any format): [n] mono, or [channels, n]."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-t", f"{max_s:.3f}", "-ac", str(channels), "-ar",
                          str(rate), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.float32).copy()
    return a if channels == 1 else np.ascontiguousarray(a[:len(a) // channels * channels].reshape(-1, channels).T)


def beat_summary(beats, downbeats) -> dict:
    """What a caller needs of a beat grid: the times (3 decimals), the tempo (from the median gap between beats) and
    the beats in a bar (the commonest count of beats from one downbeat to the next)."""
    b = [round(float(t), 3) for t in beats]
    d = [round(float(t), 3) for t in downbeats]
    out: dict = {"beats": b, "downbeats": d, "bpm": None, "beats_per_bar": None}
    gaps = [y - x for x, y in zip(b, b[1:]) if y - x > 0.05]
    if gaps:
        out["bpm"] = round(60.0 / float(np.median(gaps)), 1)
    counts = [sum(1 for t in b if x - 0.02 <= t < y - 0.02) for x, y in zip(d, d[1:])]
    counts = [c for c in counts if c > 0]
    if counts:
        out["beats_per_bar"] = int(max(set(counts), key=counts.count))
    return out


def load(path: str, rate: int, max_s: float = MAX_SECONDS) -> np.ndarray:
    """Mono float32 at rate (ffmpeg, so any format), the middle max_s seconds."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.float32).copy()
    n = int(max_s * rate)
    if len(a) > n:
        s = (len(a) - n) // 2
        a = a[s:s + n]
    return a


class Judges:
    def __init__(self, device: str = "cpu"):
        self.device = device
        self._spk = self._aes = self._clap = self._song = self._ears = None
        self._ref_cache: dict = {}
        self._beats = None
        self._iso: dict = {}

    # ---- 5.65.0: beat grid (Beat This!)
    def beat_grid(self, path: str) -> dict:
        if self._beats is None:
            from beat_this.inference import Audio2Beats
            self._beats = Audio2Beats(checkpoint_path=BEATS_MODEL, device=self.device, float16=False, dbn=False)
        wav = load_start(path, 22050, BEATS_MAX_SECONDS)
        if len(wav) < 22050:
            raise ValueError("under one second of sound")
        beats, downbeats = self._beats(wav, 22050)
        out = beat_summary(beats, downbeats)
        out["seconds"] = round(len(wav) / 22050, 2)
        return out

    # ---- 5.65.0: voice and the rest (Inworld Voice Isolator)
    def isolate(self, path: str, out: str, out_rest: Optional[str] = None, policy: str = "foreground") -> dict:
        from inworld import voice_isolation as vi
        if policy not in ISOLATE_POLICIES:
            raise ValueError(f"policy must be one of {ISOLATE_POLICIES}")
        iso = self._iso.get("model")
        if iso is None:
            iso = self._iso["model"] = vi.VoiceIsolator(ISOLATOR_MODEL, device=self.device)
        if iso.policies:                               # v1.5 has the knob; v1 has one policy in its weights
            iso.policy = policy
        elif policy != "foreground":
            raise ValueError(f"{ISOLATOR_MODEL} only keeps the main speaker")
        stereo = policy == "vocals"                    # sung voices keep their two channels
        wav = load_start(path, vi.SR, ISOLATE_MAX_SECONDS, 2 if stereo else 1)
        if wav.shape[-1] < vi.SR // 2:
            raise ValueError("under half a second of sound")
        voice, rest = iso.separate(wav, vi.SR)
        vi.save_audio(out, voice, vi.SR, subtype="PCM_24")
        if out_rest:
            vi.save_audio(out_rest, rest, vi.SR, subtype="PCM_24")
        level = lambda x: round(float(20 * np.log10(max(1e-9, float(np.sqrt(np.mean(np.square(np.asarray(x, np.float32)))))))), 1)  # noqa: E731
        return {"voice": out, "rest": out_rest, "rate": int(vi.SR), "seconds": round(wav.shape[-1] / vi.SR, 2),
                "policy": policy, "voice_db": level(voice), "rest_db": level(rest)}

    # ---- speaker similarity
    def _speaker(self):
        if self._spk is None:
            from transformers import AutoFeatureExtractor, WavLMForXVector
            fe = AutoFeatureExtractor.from_pretrained(SPEAKER_MODEL)
            model = WavLMForXVector.from_pretrained(SPEAKER_MODEL).to(self.device).eval()
            self._spk = (fe, model)
        return self._spk

    def embed(self, wav16: np.ndarray) -> np.ndarray:
        import torch
        fe, model = self._speaker()
        inp = fe([wav16], sampling_rate=16000, return_tensors="pt", padding=True)
        with torch.no_grad():
            e = model(**{k: v.to(self.device) for k, v in inp.items()}).embeddings
        e = torch.nn.functional.normalize(e, dim=-1)
        return e[0].cpu().numpy()

    def speaker_sim(self, path: str, ref: str) -> float:
        if ref not in self._ref_cache:
            self._ref_cache[ref] = self.embed(load(ref, 16000))
        return float(np.dot(self.embed(load(path, 16000)), self._ref_cache[ref]))

    # ---- production quality and enjoyment
    def aesthetics(self, path: str) -> dict:
        import torch
        if self._aes is None:
            from audiobox_aesthetics.infer import initialize_predictor
            self._aes = initialize_predictor()
        wav = torch.from_numpy(load(path, 16000)).unsqueeze(0)
        out = self._aes.forward([{"path": wav, "sample_rate": 16000}])[0]
        return {k: round(float(v), 3) for k, v in out.items()}

    # ---- song aesthetics (SongEval)
    def songeval(self, path: str) -> dict:
        import importlib.util
        import torch
        if self._song is None:
            _xclip_stand_in()
            from muq import MuQ
            from safetensors.torch import load_file
            spec = importlib.util.spec_from_file_location("songeval_model", f"{SONGEVAL_DIR}/model.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            gen = mod.Generator(in_features=1024, ffd_hidden_size=4096, num_classes=5, attn_layer_num=4)
            gen.load_state_dict(load_file(f"{SONGEVAL_DIR}/ckpt/model.safetensors", device="cpu"), strict=False)
            self._song = (MuQ.from_pretrained(MUQ_MODEL).to(self.device).eval(), gen.to(self.device).eval())
        muq, gen = self._song
        wav = torch.from_numpy(load(path, 24000, SONG_MAX_SECONDS)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feats = muq(wav, output_hidden_states=True)["hidden_states"][6]
            v = gen(feats).squeeze(0).cpu().tolist()
        names = ("coherence", "musicality", "memorability", "clarity", "naturalness")
        out = {n: round(float(x), 3) for n, x in zip(names, v)}
        out["mean"] = round(sum(out.values()) / len(names), 3)
        return out

    # ---- the words of a song read back
    def lyrics_clarity(self, path: str, lyrics: str) -> float:
        import word_check as wc
        import tempfile
        if self._ears is None:
            self._ears = wc.Listener(PARAKEET, self.device, tempfile.mkdtemp(prefix="judge_ears_"))
        a = load(path, 16000, 600.0)
        n = int(LYRIC_CHUNK_S * 16000)
        chunks = [a[i:i + n] for i in range(0, len(a), n) if len(a[i:i + n]) > 16000]
        heard = " ".join(self._ears.hear(chunks, 16000))
        sung = " ".join(l for l in str(lyrics).splitlines() if l.strip() and not l.strip().startswith("["))
        return wc.clarity(sung, heard)

    # ---- text-audio match
    def clap_sim(self, path: str, text: str) -> float:
        import torch
        if self._clap is None:
            from transformers import ClapModel, ClapProcessor
            self._clap = (ClapProcessor.from_pretrained(CLAP_MODEL),
                          ClapModel.from_pretrained(CLAP_MODEL).to(self.device).eval())
        proc, model = self._clap
        a = load(path, 48000, 10.0)
        with torch.no_grad():
            ai = proc(audios=[a], sampling_rate=48000, return_tensors="pt")
            ae = model.get_audio_features(**{k: v.to(self.device) for k, v in ai.items()})
            ti = proc(text=[text], return_tensors="pt", padding=True)
            te = model.get_text_features(**{k: v.to(self.device) for k, v in ti.items()})
        ae = torch.nn.functional.normalize(ae, dim=-1)
        te = torch.nn.functional.normalize(te, dim=-1)
        return float((ae * te).sum())


def score(items: list, device: str = "cpu", judges: Optional[Judges] = None) -> list:
    """items: [{"file": path, "ref": voice clip or None, "text": sound description or None, "lyrics": song words or
                None, "want": ["speaker", "aes", "clap", "song", "lyrics"]}] -> [{...scores...}] in the same order. A judge that fails on an
    item leaves its key out and adds "errors"."""
    j = judges or Judges(device)
    out = []
    for it in items:
        want = set(it.get("want") or ["aes"])
        r: dict = {}
        errs = []
        if "speaker" in want and it.get("ref"):
            try:
                r["speaker"] = round(j.speaker_sim(it["file"], it["ref"]), 4)
            except Exception as exc:  # noqa: BLE001
                errs.append(f"speaker: {str(exc)[:120]}")
        if "aes" in want:
            try:
                r["aes"] = j.aesthetics(it["file"])
            except Exception as exc:  # noqa: BLE001
                errs.append(f"aes: {str(exc)[:120]}")
        if "song" in want:
            try:
                r["song"] = j.songeval(it["file"])
            except Exception as exc:  # noqa: BLE001
                errs.append(f"song: {str(exc)[:120]}")
        if "lyrics" in want and it.get("lyrics"):
            try:
                r["lyrics"] = j.lyrics_clarity(it["file"], it["lyrics"])
            except Exception as exc:  # noqa: BLE001
                errs.append(f"lyrics: {str(exc)[:120]}")
        if "beats" in want:
            try:
                r["beats"] = j.beat_grid(it["file"])
            except Exception as exc:  # noqa: BLE001
                errs.append(f"beats: {str(exc)[:200]}")
        if "isolate" in want and it.get("out"):
            try:
                r["isolate"] = j.isolate(it["file"], it["out"], it.get("out_rest"), it.get("policy") or "foreground")
            except Exception as exc:  # noqa: BLE001
                errs.append(f"isolate: {str(exc)[:200]}")
        if "clap" in want and it.get("text"):
            try:
                r["clap"] = round(j.clap_sim(it["file"], it["text"]), 4)
            except Exception as exc:  # noqa: BLE001
                errs.append(f"clap: {str(exc)[:120]}")
        if errs:
            r["errors"] = errs
        out.append(r)
    return out
