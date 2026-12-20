"""5.62: ACE-Step 1.5 repaint: render one stretch of a song again and keep the rest.

ComfyUI 0.49 has no repaint node for ACE-Step 1.5, and its noise masks do not reach ACE 1.5's one-dimensional audio
latent (SetLatentNoiseMask always makes an image-shaped mask: tested live, "Input and output must have the same number
of spatial dimensions"). So the whole song is rendered again from its own latent at partial strength, which keeps its
tempo and structure, and only the chosen stretch of the new render is spliced into the original with crossfades.
Live (40 s folk instrumental): strength 0.55 stayed on the beat (onset correlation 0.74 at zero lag); 0.75 rewrote
the rhythm (0.04). The splice is made only when the stretch still lines up with the original (ALIGN_MIN).
"""
import logging
from pathlib import Path
from typing import Optional

log = logging.getLogger("media-mcp.engines30")
S = None

DEFAULT_STRENGTH = 0.55
ALIGN_MIN = 0.4             # onset correlation of the stretch (with 1 s around it) needed before splicing
MASK_WIDTH = 2000           # px across the whole song: 2000 steps of time resolution for the mask
MASK_HEIGHT = 16            # ComfyUI 0.49's LoadImage decodes through PyAV, which refuses a 1 px tall picture; the
                            # rows are identical, so the mask still reshapes to the latent's time axis alone
FADE_S = 0.5                # the mask ramps over this many seconds at each edge, so the seams blend
REPAINT_MAX_S = 240.0

DOC_REPAINT = """Render one stretch of a song again (ACE-Step 1.5 repaint) and keep everything else: a verse with
garbled words, a clashing bar, a weak chorus. song: a job_id or file of the song (an ACE-Step song from this server
works best). start_seconds / end_seconds: the stretch to redo (at least 2 s; edges blend over 0.5 s). caption: the
style of the song (as for generate_music); lyrics: the song's full lyrics (the stretch's words are sung from them),
or empty for an instrumental. strength: how much changes (0.3-0.7, default 0.55; above about 0.6 the new render
drifts off the beat and is not spliced). About 1 minute for a 1-minute song."""


def register(server) -> None:
    global S
    S = server
    S.BUILDERS["ace_repaint"] = build_repaint

    @S.mcp.tool(description=DOC_REPAINT + "\n" + S.LIBRARY_NOTE + "\nseed, name: optional.\n\n" + S.MEDIA_NOTE)
    def repaint_music(song: str, start_seconds: float, end_seconds: float, caption: str, library: str,
                      lyrics: str = "", strength: float = DEFAULT_STRENGTH, seed: Optional[int] = None,
                      name: Optional[str] = None) -> str:
        return repaint_submit(song, start_seconds, end_seconds, caption, library, lyrics, strength, seed, name)


def mask_png(dest: Path, seconds: float, start: float, end: float, fade: float = FADE_S) -> Path:
    """A MASK_WIDTH x MASK_HEIGHT picture: white over start-end, ramps of fade seconds at both edges, black elsewhere."""
    import numpy as np
    from PIL import Image
    t = (np.arange(MASK_WIDTH) + 0.5) / MASK_WIDTH * seconds
    up = np.clip((t - (start - fade)) / max(fade, 1e-3), 0, 1)
    down = np.clip(((end + fade) - t) / max(fade, 1e-3), 0, 1)
    m = np.minimum(up, down)
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    row = (m * 255).astype(np.uint8)
    Image.fromarray(np.repeat(row[None, :, None], 3, axis=2).repeat(MASK_HEIGHT, axis=0), "RGB").save(dest)
    return dest


def build_repaint(p: dict, prefix: str, names: dict) -> dict:
    g = S.load_workflow(S.ACE_FILE)
    t = g["94"]["inputs"]
    t["tags"] = S.ace_caption(p["caption"])
    t["lyrics"] = p.get("lyrics") or ""
    t["duration"] = float(p["duration"])
    t["generate_audio_codes"] = False            # new codes would restructure the song
    t["bpm"] = int(p.get("bpm") or 120)
    t["keyscale"] = p.get("key") or "C major"
    t["timesignature"] = p.get("time_signature") or "4"
    t["language"] = p.get("language") or "en"
    g["109"]["inputs"]["value"] = int(p["seed"])
    mode = S.ACE_QUALITY.get(p.get("quality") or "fast", S.ACE_QUALITY["fast"])
    g["104"]["inputs"]["unet_name"] = mode["unet"]
    g["3"]["inputs"]["steps"] = mode["steps"]
    g["3"]["inputs"]["cfg"] = mode["cfg"]
    g.pop("98", None)                                           # the song's own latent instead of an empty one
    g["200"] = {"class_type": "LoadAudio", "inputs": {"audio": names["song"]}}
    g["201"] = {"class_type": "VAEEncodeAudio", "inputs": {"audio": ["200", 0], "vae": ["106", 0]}}
    g["3"]["inputs"]["latent_image"] = ["201", 0]
    g["3"]["inputs"]["denoise"] = float(p.get("strength") or DEFAULT_STRENGTH)
    S._set_save(g, "111", prefix)
    return g


def repaint_submit(song: str, start_seconds: float, end_seconds: float, caption: str, library: str,
                   lyrics: str = "", strength: float = DEFAULT_STRENGTH, seed: Optional[int] = None,
                   name: Optional[str] = None) -> str:
    src = Path(S._media(song, "audio", "song"))
    info = S._probe(src)
    dur = float(info.get("duration") or 0)
    if dur <= 0:
        raise ValueError("could not read the song's length")
    if dur > REPAINT_MAX_S:
        raise ValueError(f"the song is {dur:.0f} s long; repaint takes songs up to {REPAINT_MAX_S:.0f} s")
    start = float(S._check_range("start_seconds", start_seconds, 0, dur - 1))
    end = float(S._check_range("end_seconds", end_seconds, 0.5, dur))
    if end - start < 2.0:
        raise ValueError("the stretch must be at least 2 seconds long")
    strength = float(S._check_range("strength", strength, 0.3, 0.7))
    seed = S._seed(seed)
    src_job = None
    try:
        jid = song.split("#")[0].strip()
        src_job = S._get(jid) if len(jid) == 12 else None
    except Exception:  # noqa: BLE001
        src_job = None
    sp = (src_job or {}).get("params") or {}
    params = {"caption": S._check_text("caption", caption or sp.get("caption") or "", 1000),
              "lyrics": lyrics or sp.get("lyrics") or "", "duration": round(dur, 3), "start": round(start, 3),
              "end": round(end, 3), "strength": strength, "seed": seed, "bpm": sp.get("bpm"), "key": sp.get("key"),
              "time_signature": sp.get("time_signature"), "language": sp.get("language") or "en",
              "quality": sp.get("quality") or "fast", "inputs": {"song": str(src)},
              "post": {"normalize": True, "splice": {"original": str(src), "start": round(start, 3),
                                                     "end": round(end, 3), "fade": FADE_S}}}
    return S.submit(tool="repaint_music", workflow="ace_repaint", kind="music", library=S._check_library(library),
                    name=S.slug(name or f"{src.stem}_repaint", "repaint"), params=params,
                    model_label="ACE-Step 1.5 repaint", eta="about 1 minute per minute of song")


def _load(path, sr: int = 48000):
    import subprocess
    import numpy as np
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "2", "-ar", str(sr), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).copy()


def onset_corr(a, b, sr: int = 48000, hop: int = 1024) -> float:
    """How well two stretches of audio keep the same rhythm: correlation of their onset envelopes (0..1)."""
    import numpy as np

    def env(x):
        m = x.mean(1) if x.ndim == 2 else x
        n = len(m) // hop
        if n < 4:
            return np.zeros(1)
        e = np.log1p(100 * np.sqrt((m[:n * hop].reshape(n, hop) ** 2).mean(1)))
        o = np.maximum(0, np.diff(e))
        return (o - o.mean()) / (o.std() + 1e-6)
    ea, eb = env(a), env(b)
    k = min(len(ea), len(eb))
    if k < 4:
        return 0.0
    return float(max(0.0, np.corrcoef(ea[:k], eb[:k])[0, 1]))


def _true_peak(x) -> float:
    """Peak of x after 4x oversampling (close to the true peak an EBU R128 meter reports)."""
    import numpy as np
    try:
        from scipy.signal import resample_poly
        return float(np.abs(resample_poly(np.asarray(x, np.float64), 4, 1, axis=0)).max())
    except Exception:  # noqa: BLE001
        return float(np.abs(x).max()) * 1.12          # about 1 dB of margin without scipy


def splice(original, render, dest, start: float, end: float, fade: float = FADE_S, sr: int = 48000) -> dict:
    """The render's start-end stretch in the original, with equal-gain crossfades of fade seconds at both edges.
    Refused (ValueError) when the render no longer lines up with the original around the stretch."""
    import subprocess
    import numpy as np
    o, r = _load(original, sr), _load(render, sr)
    n = min(len(o), len(r))
    a, b = int(max(0, start - fade) * sr), int(min(n / sr, end + fade) * sr)
    pa, pb = int(max(0, start - 1.0) * sr), int(min(n / sr, end + 1.0) * sr)
    corr = onset_corr(o[pa:pb], r[pa:pb], sr)
    if corr < ALIGN_MIN:
        raise ValueError(f"the new render drifted off the beat (rhythm match {corr:.2f}); try a lower strength")
    # 5.61.1: the new stretch keeps the original's level, and never peaks above the original's own peak (a render
    # that clips made the finisher turn the whole song down 1.7 dB to stay under -1 dBTP; live run 8fdffe7cabe1)
    rms_o = float(np.sqrt((o[a:b] ** 2).mean())) if b > a else 0.0
    rms_r = float(np.sqrt((r[a:b] ** 2).mean())) if b > a else 0.0
    gain = min(2.0, max(0.5, rms_o / rms_r)) if rms_o > 1e-5 and rms_r > 1e-5 else 1.0
    # 5.61.3: true peaks (4x oversampled), as the finisher's -1 dBTP limiter measures them; a clipped render's
    # flattened tops overshoot between samples, and a sample-peak cap still let the finisher turn the song down 0.4 dB
    peak_o = _true_peak(o) if len(o) else 1.0
    peak_r = _true_peak(r[a:b]) * gain if b > a else 0.0
    if peak_o > 1e-3 and peak_r > peak_o:
        gain *= peak_o / peak_r
    r = r * np.float32(gain)
    out = o.copy()
    f = max(1, int(fade * sr))
    t = np.linspace(0, np.pi / 2, f, dtype=np.float32)[:, None]
    w = np.zeros((len(o), 1), np.float32)
    w[a:a + f] = np.sin(t) ** 2
    w[a + f:b - f] = 1.0
    w[b - f:b] = np.cos(t) ** 2
    out[:n] = o[:n] * (1 - w[:n]) + r[:n] * w[:n]
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(sr), "-ac", "2", "-i", "-", "-c:a", "flac",
                    str(dest)], input=np.clip(out, -1, 1).astype(np.float32).tobytes(), check=True)
    return {"rhythm_match": round(corr, 3), "start": start, "end": end, "gain_db": round(float(20 * np.log10(gain)), 2)}
