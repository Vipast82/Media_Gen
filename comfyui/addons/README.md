# ComfyUI add-ons for media-gen

`install.sh` adds what generate_3d_model's Direct3D-V3 refiner, the Ming-3.0 and Drama 3 voices and generate_foley need to
the ComfyUI container (refiner "direct3d_native" uses ComfyUI's built-in nodes and needs nothing here). Run it once after
unpacking a media-gen package that changed this folder, then restart ComfyUI. Running it again is harmless.

What it installs, inside the container (`/data` is ComfyUI's dataset):

| Piece | Where | Why |
| --- | --- | --- |
| ComfyUI-Direct3D-V3 (visualbruno, MIT) at commit `c7e412b` | `custom_nodes/ComfyUI-Direct3D-V3` | the Direct3D-V3 refine nodes |
| `fillhole_cpp`, `cudavoxelize` wheels | the ComfyUI venv | the node pack's two CUDA extensions, built by media-gen for Python 3.12, torch 2.14 and CUDA 13.0 (the node pack only ships builds for Python 3.13) |
| `flash_attn_shim.py` | `custom_nodes/ComfyUI-Direct3D-V3/direct3d/models/` | flash-attn has no build for torch 2.14 / CUDA 13; the stand-in runs the same attention on PyTorch's own `varlen_attn` (FlashAttention 2 inside torch) |
| the node pack's Python packages | the ComfyUI venv | transformers (DINOv3), trimesh, pyfqmr, timm, kornia, scikit-image, einops; torch, torchvision, torchaudio and numpy are held at their installed versions |
| ComfyUI-VoxCPM2 (Saganaki22) at `0e52a6c`, ComfyUI-Breeze-TTS-2 (Saganaki22) at `53d899b`, ComfyUI_Fill-ChatterBox (filliptm) at `f7d7a16`, ComfyUI-Hi3D (Aero-Ex) at `2593737` | `custom_nodes/` | 5.68.0: the default voice, Breeze voices, `convert_voice` and the default 3D refiner. A copy that is already there is not touched |
| ComfyUI-MediaGen | `custom_nodes/ComfyUI-MediaGen` | `MediaGenFitMeshBounds`: puts the refined mesh back in the frame the texture bake uses; `MediaGenFreeVRAM`: unloads every model before the big decodes (media-mcp inserts it, FREE_BEFORE_DECODE); `MediaGenD3DGuidance` (5.47.0): frequency-decoupled guidance for Direct3D-V3 |
| ComfyUI-Ming (Nynxz) at `45cb661` | `custom_nodes/ComfyUI-Ming` | 5.45.0: Ming-3.0 TTS (generate_speech engine "ming"); no extra Python packages |
| ComfyUI-Drama3 (PedroMarinhoDev) at `cb44d7c` | `custom_nodes/ComfyUI-Drama3` | 5.45.0: Fish Audio Drama 3 and Qwen3-ASR (engine "drama"); no extra Python packages |
| ComfyUI-GeometryPack (PozzettiAndrea) at `1cbd144` | `custom_nodes/ComfyUI-GeometryPack` | 5.48.0: mesh load/save for the part segmentation; its own comfy-env environment. `H3DPART=0` skips it |
| ComfyUI-Hunyuan3D-Part (PozzettiAndrea; Tencent Hunyuan licence) at `b9b151b` | `custom_nodes/ComfyUI-Hunyuan3D-Part` | 5.48.0: create_3d_assembly P3-SAM segmentation + X-Part closed parts; isolated environment; models download on the first run. `H3DPART=0` skips it |
| ComfyUI-SkinTokens (Aero-Ex) at `c02e935` | `custom_nodes/ComfyUI-SkinTokens` | 5.47.0: rig_3d_model method "skintokens"; no extra packages; its checkpoint comes from the Models page. `SKINTOKENS=0` skips it |
| ComfyUI-LATO2 (sakalond, GPL-3.0; LATO.2 MIT) at `b9056ca` | `custom_nodes/ComfyUI-LATO2` | 5.47.0: generate_3d_model game_mesh "lato2". Its installer builds its own Python environment (`envs/lato2`, PyTorch 2.8) and downloads 4.5 GB of weights into `models/lato2`; nothing changes in ComfyUI's own venv. Off since 5.49 (it lost the 5.47 A/B to decimation); `LATO2=1` installs it |
| ComfyUI-HunyuanVideo-Foley (phazei) at `afd2960` | `custom_nodes/ComfyUI-HunyuanVideo-Foley` | 5.45.0: generate_foley. Its two training-only imports (descript-audiotools, argbind) are made optional; diffusers, accelerate, loguru, omegaconf and sentencepiece are installed only if missing |
| ComfyUI-LongCat-Avatar (PedroMarinhoDev, GPL-3.0) at `31fbd22` | `custom_nodes/ComfyUI-LongCat-Avatar` | 5.55.0: LongCat-Video-Avatar 1.6 (long talking and presenter videos); no extra packages; its files come from the console's Models page. 5.57.1: the installer switches its clean-frame cache off so videos past 3.7 s fit a 16 GB card (`LONGCAT_KV_CACHE=1` keeps it). Skip with `LONGCAT=0` |
| ComfyUI-JoyLTX25 (jlucasmcrell, MIT) at `7aba929` | `custom_nodes/ComfyUI-JoyLTX25` | 5.55.0: the JoyLTX_Retake node (redo one stretch of an LTX-2.5 clip on the stock model); no extra packages; its import-time patch only moves an upsampler's blur kernel to the input's device. Skip with `JOYLTX=0` |

The model files are not installed here: the media-gen console downloads them into
`models/direct3d_v3/Direct3D-V3-INT8/` (the 3D model form with refiner `direct3d`, "Download the missing files").
The DINOv3 ViT-H+ encoder is a gated download: accept Meta's licence on
https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m first and add a Hugging Face token under
Models > Tokens.

An install made with `install.sh` or `install.bat` runs this by itself when ComfyUI starts (`MEDIA_GEN_ADDONS=auto` in `compose.yaml`).

## Run it (TrueNAS shell)

From the folder the package was unpacked in (one line; the TrueNAS shell is zsh, so the compose command is written
out each time instead of kept in a variable):

```
docker compose -p ix-media-gen -f /mnt/.ix-apps/app_configs/media-gen/versions/1.0.0/templates/rendered/docker-compose.yaml cp comfyui/addons/. comfyui:/data/media-gen-addons/ && docker compose -p ix-media-gen -f /mnt/.ix-apps/app_configs/media-gen/versions/1.0.0/templates/rendered/docker-compose.yaml exec -T comfyui bash /data/media-gen-addons/install.sh && docker compose -p ix-media-gen -f /mnt/.ix-apps/app_configs/media-gen/versions/1.0.0/templates/rendered/docker-compose.yaml restart comfyui
```

The last line of a good run starts with `[media-gen add-ons] check:` and names torch, transformers and the attention
path. If it says the bundled extensions are built for another torch, nothing was changed: media-gen keeps refining with
Hi3D until matching wheels are built.

## If ComfyUI's torch changes

The wheels match torch 2.14 / CUDA 13.0 / Python 3.12. After a torch upgrade the Direct3D-V3 nodes stop loading,
the graph check lists them under "optional, add-on nodes not installed", and generate_3d_model uses Hi3D. New wheels
are built from the node pack's `third_party/` sources with that torch and a matching CUDA toolkit, on Debian
bookworm (the ComfyUI image's glibc).
