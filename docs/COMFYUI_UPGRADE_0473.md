# Moving ComfyUI from 0.42.0 to v0.47.3

## Why the earlier tries ran out of memory

Every failure was **GPU memory (VRAM)**, not system RAM:

| Try | What happened |
| --- | --- |
| dynamic VRAM on (the 0.46 default) | driver 590.44 crashed: Xid 32 / UVM fatal, then Xid 154 (node reboot needed) on every GPU |
| 0.46.3 with `--disable-dynamic-vram` | the legacy loader kept the ~14 GB LTX transformer on the card when `VAEDecodeTiled` started: VRAM OOM at the decode |
| TRELLIS.2 (BS-MATRIARCH sheet) | OOM in `VaeDecodeShapeTrellis` with 10 GB still held by the sampler's model |

So `--disable-dynamic-vram` stays (dynamic VRAM is what crashes this driver), and media-gen now frees the card itself
right before each big decode.

## What changed in media-gen

- **`MediaGenFreeVRAM` node** (ComfyUI-MediaGen pack, `comfyui/addons/ComfyUI-MediaGen`). It passes its input on
  unchanged after `unload_all_models()`, `soft_empty_cache(True)`, `gc.collect()` and `torch.cuda.empty_cache()`, and
  logs `MediaGenFreeVRAM: freed N MB of VRAM before the decode (M MB free now)`. It is never cached (it runs on every
  prompt). It works on 0.42.0 and 0.47.3.
- **media-mcp adds it to every graph it sends** (`mcp/build/freevram.py`, called at the one submit point in
  `server.py`). The latent (or mesh) link into each of these goes through one `MediaGenFreeVRAM` first:
  `VAEDecode`, `VAEDecodeTiled`, `VAEDecodeAudio`, `LTXVAudioVAEDecode`, `VSRDecode`, `VaeDecodeStructureTrellis2`,
  `VaeDecodeShapeTrellis`, `VaeDecodeTextureTrellis`, `VAEDecodeHi3D`, the first `Hi3DRefineStage`, and
  `Direct3DV3RefineMesh` / `Direct3DV3RefineMeshMultiview` (these load their own weights outside ComfyUI's memory
  manager, so the TRELLIS.2 model is unloaded first). Decodes of the same output share one step. Nodes that read the
  sampler's output for other reasons still read it directly.
- It is added **only when ComfyUI has the node** (checked through `/object_info`, again every 5 minutes), so an older
  pack never breaks a job. `FREE_BEFORE_DECODE=0` on media-mcp turns it off (on by default).
- Health shows `free_vram_before_decode: on` (or why it is off). The graph check (Health > Graph check) validates the
  graphs with the step added, the way they are sent.
- Test: `python mcp/tests/check_freevram.py`.

## What changed in ComfyUI between 0.42.0 and 0.47.3 (for media-gen's graphs)

Checked on the bench (CPU): every built-in graph (31 from the graph check plus 4 more pipeline shapes) through each
version's own `validate_prompt`, with and without the free steps, and media-gen's graph check against each live
server.

- No node or input that media-gen uses was removed or changed. `CreateVideo` gained an optional
  `chroma_subsampling` (default `auto`); our graphs don't set it.
- New in 0.47.3: `RelayVSRConditioning` and `VSRDecode`, so the RelayVSR video upscaler goes from "needs a newer
  ComfyUI" to usable (it still needs its model files).
- The HTTP routes media-mcp uses (`/prompt`, `/api/jobs/{id}`, `/history`, `/free`, `/object_info`, `/upload/image`,
  `/system_stats`) are the same.
- Python requirements: comfy-aimdo 0.6.0, comfy-kitchen 0.2.42 and newer frontend/templates/docs packages. torch is not
  pinned, so the venv keeps torch 2.14 / CUDA 13.0 (the add-on wheels still match).
- 0.47.3 prints at start: "Dynamic vram disabled with argument ... this argument will be removed soon." Expected.

No graph or builder needed a change for 0.47.3.

## Upgrade steps

1. Deploy this media-gen package as usual (the media-mcp image must include `freevram.py`).
2. Edit the comfyui service in the YAML. Only `COMFYUI_REF` changes; `COMFY_ARGS` stays as it is:

   ```yaml
       environment:
         COMFYUI_REF: 'v0.47.3'
         COMFY_ARGS: >-
           --disable-dynamic-vram --disable-async-offload --disable-pinned-memory
           --bf16-text-enc --bf16-unet --fp32-vae --reserve-vram 2.5
   ```

3. Recreate the comfyui container. The first start checks out v0.47.3 and reinstalls ComfyUI's requirements (a few
   minutes).
4. Re-run the add-on install, which copies the new ComfyUI-MediaGen pack (with `MediaGenFreeVRAM`) and restarts
   ComfyUI. From the unpacked package folder, the command in `comfyui/addons/README.md` ("Run it"):

   ```
   docker compose -p ix-media-gen -f /mnt/.ix-apps/app_configs/media-gen/versions/1.0.0/templates/rendered/docker-compose.yaml cp comfyui/addons/. comfyui:/data/media-gen-addons/ && docker compose -p ix-media-gen -f /mnt/.ix-apps/app_configs/media-gen/versions/1.0.0/templates/rendered/docker-compose.yaml exec -T comfyui bash /data/media-gen-addons/install.sh && docker compose -p ix-media-gen -f /mnt/.ix-apps/app_configs/media-gen/versions/1.0.0/templates/rendered/docker-compose.yaml restart comfyui
   ```

5. In the console: Health should show `free_vram_before_decode: on`; run Health > Graph check, which names ComfyUI 0.47.3.
   Expected: nothing newly "won't run"; RelayVSR moves from "needs a newer ComfyUI" to ok / missing files.

## Test list (one job each, in this order)

1. A 5 s LTX-2.5 video (generate_video, default engine).
2. An LTX-2.3 lip-sync (generate_video with a picture and an audio file, engine ltx2.3).
3. A picture (generate_image, Klein).
4. Speech (generate_speech, VoxCPM2).
5. A song (generate_music).
6. One 3D sheet job (generate_3d_model with texture and a game version).
7. The Matriarch sheet (the BS-MATRIARCH job that failed in `VaeDecodeShapeTrellis`).

## What to watch

The ComfyUI log has one line per free step, just before each decode:

```
docker compose -p ix-media-gen -f /mnt/.ix-apps/app_configs/media-gen/versions/1.0.0/templates/rendered/docker-compose.yaml logs --since 30m comfyui | grep MediaGenFreeVRAM
```

- Before an LTX decode the line should show several GB freed (the transformer) and well over 14 GB free on the
  card. Before `VaeDecodeShapeTrellis` it should show the ~10 GB the TRELLIS.2 model held.
- `freed 0 MB` before every decode of a large job means nothing was unloaded (a node that keeps its model outside
  ComfyUI's memory manager); note which decode and what failed.
- media-mcp logs `job <id>: N free-VRAM step(s) before the decodes` for each graph it changes.
- An OOM that still happens: the job's error names the node; compare with the freed/free numbers on the line before it.
- Jobs run a little longer when a model has to load again after a step (for example the TRELLIS.2 model for the
  texture stage after the shape decode, a few seconds from system RAM).

## Rollback

Set the comfyui service back and recreate the container:

```yaml
      COMFYUI_REF: 'v0.42.0'
```

`COMFY_ARGS` is the same on both. The new ComfyUI-MediaGen pack can stay: `MediaGenFreeVRAM` works on 0.42.0 too
(media-mcp adds it there as well). To stop media-mcp adding it on either version, set `FREE_BEFORE_DECODE=0` on
media-mcp and recreate that container.
