# Moving ComfyUI from 0.47.3 to v0.48.2

## What was checked (2026-12-11, media-gen 5.42.x)

Every built-in graph (33 from the graph check plus 2 extra 3D shapes) was validated with ComfyUI 0.48.2's own
`validate_prompt` on CPU, as built and with the `MediaGenFreeVRAM` steps added, with the ComfyUI-MediaGen pack loaded:
**35 of 35 pass, 0 failures**. Custom packs that are not installed on the bench (VoxCPM2, Breeze TTS 2, Hi3D, the
Direct3D-V3 pack) were stood in by any-typed stubs, so their own code is not tested by this; the core part of those
graphs is.

- No node or input that media-gen uses was removed or renamed. "Bake Texture From Views" renamed its output's
  display name to "image"; UltraTex links it by index, so nothing changes.
- 0.48 adds native Direct3D-V3 nodes (`Direct3DV3Conditioning`, `Direct3DV3UpsampleStage`, `Direct3DV3Decode`). Their
  names differ from the Direct3D-V3 pack's (`Direct3DV3ModelLoader`, `Direct3DV3RefineMesh`,
  `Direct3DV3RefineMeshMultiview`), so there is no clash; the refiner keeps using the pack.
- Also new: the "Model Sparse Attention" node (Spark attention, a speed-up for long video sampling, not used yet),
  BiRefNet-v2 support, Ideogram 4.6 and a YuE2 38-layer loader fix.
- Python requirements: comfy-aimdo 0.6.2, comfy-kitchen 0.2.43, frontend 1.61.13, templates 0.11.132. torch is still
  not pinned.

What the bench cannot show is GPU memory behaviour (the 0.46/0.47 problems were all VRAM). So: run the smoke tests on
0.47.3 first, upgrade, run them again and compare.

## Upgrade steps

1. Edit the comfyui service in the YAML. Only `COMFYUI_REF` changes; `COMFY_ARGS` stays as it is:

   ```yaml
       environment:
         COMFYUI_REF: 'v0.48.2'
   ```

2. Recreate the comfyui container (the first start checks out v0.48.2 and reinstalls ComfyUI's requirements).
3. Re-run the add-on install (`comfyui/addons/README.md`, "Run it"), then restart comfyui.
4. Console: Health > Graph check should name ComfyUI 0.48.2 with nothing newly "won't run".
5. Smoke tests (the same list as before the upgrade), then one 3D sheet job and one LTX-2.3 lip-sync.

## Rollback

Set `COMFYUI_REF: 'v0.47.3'` and recreate the container.
