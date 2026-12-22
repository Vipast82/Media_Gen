"""5.59: colour matching of video clips to a reference picture.

LTX clips drift from the keyframe they animate (warmer or flatter, a lifted black level), so the shots of a film or a
music video stop matching each other. Each clip is pulled back toward its own keyframe: per-channel gain and offset
from the means and spreads of a few frames against the keyframe, at partial strength and clamped, so a deliberate
change of light inside the shot is kept. Matching to the shot's own keyframe (not to the first shot) keeps the look
each scene was drawn with.
"""
import logging
import subprocess
from pathlib import Path
from typing import Optional, Sequence

log = logging.getLogger("media-mcp.colormatch")

STRENGTH = 0.6          # how far toward the keyframe (1 = all the way)
MIN_DRIFT = 3.0         # mean channel drift (0-255) below which nothing is done
GAIN_RANGE = (0.85, 1.18)
MAX_OFFSET = 20.0


def _stats(arrs: Sequence) -> tuple:
    import numpy as np
    a = np.concatenate([x.reshape(-1, 3) for x in arrs]).astype(np.float32)
    return a.mean(0), a.std(0) + 1e-3


def _matrix(video) -> str:
    """5.63.0: "bt601" or "bt709": the matrix the clip's picture is in. What the file says; a file that does not say
    is BT.601 below 720 lines and BT.709 from there up (the same rule as studio.color_info)."""
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=height,color_space", "-of", "default=nk=0:nw=1", str(video)],
                           capture_output=True, text=True, timeout=60)
        kv = dict(line.split("=", 1) for line in r.stdout.splitlines() if "=" in line)
        m = kv.get("color_space", "").strip().lower()
        if m in ("smpte170m", "bt470bg"):
            return "bt601"
        if m in ("", "unknown", "unspecified", "n/a"):
            return "bt601" if 0 < int(kv.get("height") or 0) < 720 else "bt709"
        return "bt709"
    except Exception:  # noqa: BLE001
        return "bt709"


def _frames(video: Path, n: int = 4, side: int = 256) -> list:
    import numpy as np
    from PIL import Image
    import io
    m = _matrix(video)       # 5.63.0: read with the clip's own matrix (ffmpeg's default reads a BT.709 clip as BT.601)
    try:
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                                    "default=nk=1:nw=1", str(video)], capture_output=True, text=True,
                                   timeout=60).stdout.strip() or 0)
    except Exception:  # noqa: BLE001
        dur = 0.0
    out = []
    for k in range(n):
        t = dur * (0.1 + 0.8 * k / max(1, n - 1)) if dur > 0 else 0
        r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1",
                            "-vf", f"scale={side}:-2:in_color_matrix={m},format=rgb24", "-f", "image2pipe",
                            "-vcodec", "png", "-"],
                           capture_output=True, timeout=120)
        if r.returncode == 0 and r.stdout:
            out.append(np.asarray(Image.open(io.BytesIO(r.stdout)).convert("RGB")))
    return out


def plan(video_frames: Sequence, ref) -> Optional[dict]:
    """The correction for frames against a reference picture (arrays), or None when the drift is small."""
    import numpy as np
    if not video_frames:
        return None
    vm, vs = _stats(video_frames)
    rm, rs = _stats([np.asarray(ref)])
    drift = float(np.abs(vm - rm).mean() + 0.5 * np.abs(vs - rs).mean())
    if drift < MIN_DRIFT:
        return None
    gain = 1 + STRENGTH * (rs / vs - 1)
    gain = np.clip(gain, *GAIN_RANGE)
    # 5.63.0: the offset that goes with a partial-strength gain. The graded mean must land on (1-s)*vm + s*rm; the
    # old s*(rm - gain*vm) left it at (1-s)*gain*vm + s*rm, which pushed a flat clip with the right mean brighter
    # (keyframe 120, clip 130, gain 1.15: 131.8 where 124 was meant).
    off = STRENGTH * rm + (1 - STRENGTH) * vm - gain * vm
    off = np.clip(off, -MAX_OFFSET, MAX_OFFSET)
    return {"gain": [round(float(g), 4) for g in gain], "offset": [round(float(o), 2) for o in off],
            "drift": round(drift, 2)}


def lut_filter(c: dict) -> str:
    g, o = c["gain"], c["offset"]
    return ("lutrgb=" + ":".join(f"{ch}='clip(val*{g[i]:.4f}{o[i]:+.2f},0,255)'" for i, ch in enumerate("rgb")))


def grade_step(c: dict, matrix: str = "bt709") -> str:
    """5.63.0: the correction as one filter step (ending in a comma) for a picture in `matrix`, giving BT.709
    limited-range yuv420p. The matrices are spelled out: "lutrgb,format=yuv420p" alone read the clip with ffmpeg's
    guess and wrote it back with BT.601, so a BT.709 clip came out in the wrong matrix under its old tags.
    The timeline (studio._segment) and the music video's normalise pass apply it inside their own encode, so the grade
    costs no encode of its own (it was a CRF 16 pass over every drifting shot)."""
    return (f"scale=in_color_matrix={matrix},format=rgb24,{lut_filter(c)},"
            "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,")


def plan_clip(video: Path, ref_image: Path) -> Optional[dict]:
    """5.63.0: the correction for a clip against its reference picture, without touching the clip (the caller applies
    grade_step when it next encodes the clip). None when the drift is small or on any problem."""
    try:
        from PIL import Image
        ref = Image.open(ref_image).convert("RGB")
        ref.thumbnail((256, 256))
        return plan(_frames(Path(video)), ref)
    except Exception as exc:  # noqa: BLE001
        log.warning("colour match of %s skipped: %s", video, exc)
        return None


def match_clip(video: Path, ref_image: Path, out: Optional[Path] = None) -> Optional[dict]:
    """Grade video toward ref_image in place (or into out). Returns the correction, or None when nothing was done or
    on any problem (the clip is left as it was)."""
    try:
        from PIL import Image
        ref = Image.open(ref_image).convert("RGB")
        ref.thumbnail((256, 256))
        c = plan(_frames(Path(video)), ref)
        if not c:
            return None
        dest = Path(out) if out else Path(video).with_name(Path(video).stem + "_graded" + Path(video).suffix)
        # 5.63.0: explicit matrices and BT.709 tags on the result (see grade_step)
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vf",
                            grade_step(c, _matrix(video)).rstrip(","),
                            "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p",
                            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                            "-color_range", "tv", "-c:a", "copy", str(dest)],
                           capture_output=True, text=True, timeout=1800)
        if r.returncode != 0 or not dest.is_file():
            log.warning("colour match of %s failed: %s", video, r.stderr[-300:])
            return None
        if out is None:
            dest.replace(video)
        return c
    except Exception as exc:  # noqa: BLE001
        log.warning("colour match of %s skipped: %s", video, exc)
        return None
