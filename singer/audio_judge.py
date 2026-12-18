"""5.53: audio judges for Media_Gen's quality system (claude/media-gen-quality-design-2026-12-18.md in the project).

Runs inside the singer container (it already has torch, torchaudio and transformers), on the CPU by default so a
judge never fights ComfyUI or SoulX for the 4060 Ti. Each model is loaded only when a request needs it:

  speaker  microsoft/wavlm-base-plus-sv (WavLM x-vector): cosine similarity of a take to the target voice's clip.
           The TTSDS2 study found speaker-embedding similarity among the metrics closest to listeners (~0.6 Spearman).
  aes      facebook/audiobox-aesthetics (CC-BY-4.0): production quality (PQ), content enjoyment (CE), usefulness (CU),
           complexity (PC), 1-10.
  clap     laion/larger_clap_general (Apache-2.0): how well a sound matches its text (cosine of the embeddings).

score(items) -> one dict per item: {"speaker": 0.83, "aes": {"PQ": 7.2, ...}, "clap": 0.41} (only what was asked).
"""
from __future__ import annotations

import os
import subprocess
from typing import Optional

import numpy as np

SPEAKER_MODEL = os.environ.get("JUDGE_SPEAKER_MODEL", "microsoft/wavlm-base-plus-sv")
CLAP_MODEL = os.environ.get("JUDGE_CLAP_MODEL", "laion/larger_clap_general")
MAX_SECONDS = 30.0            # a judge listens to at most this much (the middle of a long file)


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
        self._spk = self._aes = self._clap = None
        self._ref_cache: dict = {}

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
    """items: [{"file": path, "ref": voice clip or None, "text": sound description or None,
                "want": ["speaker", "aes", "clap"]}] -> [{...scores...}] in the same order. A judge that fails on an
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
        if "clap" in want and it.get("text"):
            try:
                r["clap"] = round(j.clap_sim(it["file"], it["text"]), 4)
            except Exception as exc:  # noqa: BLE001
                errs.append(f"clap: {str(exc)[:120]}")
        if errs:
            r["errors"] = errs
        out.append(r)
    return out
