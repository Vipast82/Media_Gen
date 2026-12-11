# Moving media-gen to the X299 platform (i9-10900X, quad-channel DDR4, 4060 Ti on PCIe 3.0 x8)

What changes for media-gen when the server moves from the Ryzen 9 5900X board (4060 Ti on PCIe 3.0 x4, dual-channel
DDR4-2400) to X299 (Core i9-10900X, 10 cores / 20 threads, AVX-512 + VNNI, quad-channel DDR4-2933, 48 PCIe 3.0 lanes,
4060 Ti on PCIe 3.0 x8). Nothing in media-gen has to change for the move; this page says what gets faster, what to
keep, and what is worth testing once the new board runs.

## What gets faster

| Part of the work | Why | Expected effect |
|---|---|---|
| Loading and swapping models (every job that changes model family: LTX <-> Wan <-> FLUX <-> audio) | PCIe 3.0 x8 is about 7.9 GB/s against about 3.9 GB/s on x4 | the 14-20 GB video models reach the card in about half the time; a music-video job that swaps LTX and the picture model several times saves minutes |
| Text encoders and models that live in system RAM between steps (Gemma 12B for LTX, Qwen3-VL 8B, UMT5) | quad-channel DDR4-2933 has 2-3x the bandwidth of dual-channel DDR4-2400 | faster offload and reload of the encoders; less time in "loading" between the stages of LTX two-stage runs |
| Partial loading when a model does not fit (LTX-2.5/2.3 22B, Wan 14B, Ideogram + its encoder at once) | weight streaming over PCIe each step | the per-step cost of streamed layers about halves; the 22B LTX models feel this the most |
| CPU work: ffmpeg (x264 joins, loudness passes, loops), faster-whisper captions, OpenCV (face follow, InfiniteTalk colour anchoring), trimesh / 3D checks | AVX-512 and the higher clocks; ffmpeg, CTranslate2 and OpenCV pick AVX-512 by themselves | modest, 10-30 %; nothing to configure |
| The ZFS ARC (model files read again after a swap) | more and faster RAM | more models stay cached; second loads come from RAM, not disk |

Two cores fewer (10 against 12) changes nothing for media-gen: the GPU is the bottleneck, CAPTION_THREADS stays 8,
and the CPU lanes (light, long) never use more than a few threads at once.

## What stays as it is

- ComfyUI's launch flags stay: `--disable-dynamic-vram --disable-async-offload --disable-pinned-memory` (the three
  memory paths that crash on driver 590.44, the reason media-gen frees VRAM before decodes) and
  `--bf16-text-enc --bf16-unet --fp32-vae --reserve-vram 2.5`.
- `--bf16-unet` and `--bf16-text-enc` do **not** undo the int8 / scaled-fp8 files: ComfyUI keeps layers that carry
  quantisation metadata (int8 convrot, scaled fp8) in their own format and uses the flag only for the plain layers
  and as the compute type (checked in comfy/sd.py on 0.48.2). A plain, unscaled fp8 file (no scale metadata) would be widened to bf16 by
  the flag; every built-in engine uses int8 convrot, scaled fp8, bf16 or fp16 files. A private preset with a plain
  `_fp8_e4m3fn` file is the one case to watch.
- `--fp32-vae` stays for the picture VAEs. Since 5.44.0 media-gen runs the **video** VAEs (LTX-2.5, LTX-2.3, Wan 2.1)
  in bf16 per graph (polish.py, `VAE_VIDEO_DTYPE`), so the flag no longer costs the video decodes twice the memory.

## Worth testing after the move (one at a time, with a smoke run after each)

1. **Pinned memory.** With x8 the gain from pinned (page-locked) transfers is larger. Remove
   `--disable-pinned-memory` only, run the smoke set (`smoke.py a`, `b`, `c`) and one 720p LTX clip; put it back at
   the first crash or "GPU is lost". Keep the other two disables until the NVIDIA driver is newer than 590.44.
2. **reserve-vram.** If the card drives no display on the new board, try `--reserve-vram 2.0`. Lower is not worth
   the risk on 16 GB.
3. **BIOS:** enable Above 4G Decoding and Resizable BAR if the board offers them, set the PCIe slot to Gen3, and
   check `nvidia-smi -q | grep -A3 "Link"` shows `Gen 3` and `Width x8` while a job runs (it drops to Gen 1 at idle).
4. **Memory:** run the DIMMs at their XMP speed in quad-channel (one DIMM per channel at least); if TrueNAS reserves
   most RAM for the ARC, keep at least 64 GB free for ComfyUI's offloaded models (`zfs_arc_max`).

## Hardware notes for the YAML

Nothing in the media-gen app YAML depends on the CPU or the PCIe link. After the move, check that the GPU is still
passed to the comfyui (and singer / levo / puppet) containers by its new PCI address: TrueNAS shows the GPU under
Apps > Settings > GPU, and the app's GPU selection may need picking again.
