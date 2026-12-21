# Moving media-gen to the X299 platform (i9-10900X, quad-channel DDR4, 4060 Ti on PCIe 3.0 x8)

What changes for media-gen when the server moves from the Ryzen 9 5900X board (4060 Ti on PCIe 3.0 x4, dual-channel
DDR4-2400) to X299 (Core i9-10900X, 10 cores / 20 threads, AVX-512 + VNNI, quad-channel DDR4-2933, 48 PCIe 3.0 lanes,
4060 Ti on PCIe 3.0 x8). Nothing in media-gen has to change for the move; this page says what gets faster, what to
keep, and what is worth testing once the new board runs. **Measured on the running box (2026-12-21): see the last
section - the big one was memory compaction, not the CPU.**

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

## Measured on the running box (2026-12-20/21, i9-10900X, 128 GB, driver 580.173.02)

- **Memory compaction was the bottleneck.** THP is `enabled=always`, `defrag=madvise`; NumPy madvises every large
  array, so each one waited for the kernel to build a 2 MB page. RAM is too fragmented for that (locked and pinned
  memory and the ZFS cache are the likely reasons, not proven), so 98.5 % of 1.2 million compactions failed and every task stalled (memory PSI "full" 40 %). The 3D
  texture clean-up took 30-60 minutes instead of 1-2. Inside media-mcp, `NUMPY_MADVISE_HUGEPAGE=0` took a k-d tree
  from 20.5 s to 4.3 s and a 4k matmul from 6.1 s to 0.15 s. 5.62.3 sets it in the media-mcp image and the ComfyUI
  entrypoint; Health shows a "memory compaction" line.
- **Host option:** `echo defer > /sys/kernel/mm/transparent_hugepage/defrag` (add it to the post-init script to keep
  it). Not `defer+madvise`, which an earlier version of this page said: that still compacts on the spot for programs
  that ask for huge pages, as NumPy does. media-mcp no longer needs it; whether it helps other programs is untested.
- **CPU:** AVX-512 + VNNI are on and used (PyTorch `AVX512`, NumPy `X86_V4`). CAPTION_THREADS 10 (one per core),
  GRAPHICS_WORKERS 6. The texture code's neighbour searches use every core (5.62.2/5.62.3).
- **RAM held by ComfyUI:** 27 GB idle after `/free`; "Release GPU and system memory" (5.62.2, also the idle timer)
  brought 18.0 GB down to 2.9 GB.
- **ZFS ARC** is allowed 24 GB (c_max). With 128 GB and Strata at 56 GB keep it at 15-24 GB.
- **Driver is 580.173.02 now, not 590.44.** The three ComfyUI disables (dynamic VRAM, async offload, pinned memory)
  were for 590.44's crashes; test them again one at a time (below), pinned memory first, with a smoke run each.
  Pinned memory adds unmovable RAM, so test it after the compaction fix is in.

## Adding RAM (planned: +32 to 64 GB)

- Keep the four channels even: add four sticks (4 x 8 GB = 160 GB, or 4 x 16 GB = 192 GB), same speed and timings
  as the sticks in now, ideally the same kit. Uneven channels fall back to slower interleaving.
- Check the chip layout before buying: X299 does not support 1Rx16 sticks, which many 8 GB (and some 16 GB) DDR4
  modules are. Look for 1Rx8 or 2Rx8.
- Two sticks per channel (8 in all) usually will not hold 3600 MT/s on a 10900X (its rated speed is 2933); expect to
  set 3200 or lower, then run a full memory test before putting jobs on it. The loss in bandwidth is small next to
  what the extra RAM buys.
- What the extra RAM buys media-gen: ComfyUI keeps more models cached between jobs (fewer reloads from disk), the ARC
  can go back to 24-32 GB, and Strata's pinned memory no longer squeezes the rest. `--cache-ram 14` (the headroom
  ComfyUI keeps free) can stay as it is.
