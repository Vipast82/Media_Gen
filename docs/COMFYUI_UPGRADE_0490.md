# Moving ComfyUI from 0.48.2 to v0.49.0

## Why

media-gen 5.49 adds engines that need 0.49:
- ACE-Music V1 Flash songs: native nodes, new in 0.49;
- object removal: core `LTXVAddGuide` takes IC-LoRA parameters since 0.49;
- RMBG 3.0 and WeVisOne-VL: these 5.49 graphs are checked against 0.49.

0.49 also extends Spark (sparse) attention to older GPUs and adds texture-tiling nodes. Neither is used yet.

## What was checked (2026-12-15, media-gen 5.49.0)

The built-in graphs were validated with ComfyUI 0.49.0's own `validate_prompt` on CPU, with stand-in input files and
any model name accepted:
- **Every graph that uses only core nodes passes**, including the four new 5.49 graphs and the speech words-check graph.
- Graphs that use custom node packs (Hi3D, the Direct3D-V3 pack, Ming, Drama 3, HunyuanVideo-Foley, LATO.2,
  SkinTokens, Hunyuan3D-Part, VoxCPM2, Breeze) were checked for their core parts only. Those packs are not installed on
  the bench, so their own code is untested here.

As before, the bench cannot show GPU memory behaviour. Run a few smoke tests before and after.

## Upgrade steps

1. Edit the comfyui service's environment in the app's YAML. Only `COMFYUI_REF` changes, and `COMFY_ARGS` stays as
   it is:

   ```yaml
       environment:
         COMFYUI_REF: 'v0.49.0'
   ```

2. Recreate the comfyui container. The first start checks out v0.49.0 and reinstalls ComfyUI's requirements:
   comfy-kitchen 0.2.44, frontend 1.61.21 and templates 0.11.136.
3. Re-run the add-on install (`bash deploy.sh addons`).
4. In the console, Health > Graph check should name ComfyUI 0.49.0, with the four 5.49 graphs no longer "won't run".
5. Smoke tests:
   - one picture;
   - one LTX-2.5 video;
   - one LTX-2.3 lip-sync;
   - one ACE-Step song;
   - then one of each new tool, after their files are downloaded (Models page): `generate_music(engine="ace_flash")`,
     `remove_background(engine="rmbg3")`, `segment_image` and `remove_object_from_video`.

## Rollback

Set `COMFYUI_REF: 'v0.48.2'` and recreate the container. The 5.49 tools refuse with a clear note on 0.48, and
everything else keeps working.
