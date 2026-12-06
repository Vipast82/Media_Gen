# ComfyUI add-ons for media-gen

`install.sh` adds what generate_3d_model's Direct3D-V3 refiner needs to the ComfyUI container. Run it once after
unpacking a media-gen package that changed this folder, then restart ComfyUI. Running it again is harmless.

What it installs, inside the container (`/data` is ComfyUI's dataset):

| Piece | Where | Why |
| --- | --- | --- |
| ComfyUI-Direct3D-V3 (visualbruno, MIT) at commit `c7e412b` | `custom_nodes/ComfyUI-Direct3D-V3` | the Direct3D-V3 refine nodes |
| `fillhole_cpp`, `cudavoxelize` wheels | the ComfyUI venv | the node pack's two CUDA extensions, built by media-gen for Python 3.12, torch 2.14 and CUDA 13.0 (the node pack only ships builds for Python 3.13) |
| `flash_attn_shim.py` | `custom_nodes/ComfyUI-Direct3D-V3/direct3d/models/` | flash-attn has no build for torch 2.14 / CUDA 13; the stand-in runs the same attention on PyTorch's own `varlen_attn` (FlashAttention 2 inside torch) |
| the node pack's Python packages | the ComfyUI venv | transformers (DINOv3), trimesh, pyfqmr, timm, kornia, scikit-image, einops; torch, torchvision, torchaudio and numpy are held at their installed versions |
| ComfyUI-MediaGen | `custom_nodes/ComfyUI-MediaGen` | `MediaGenFitMeshBounds`: puts the refined mesh back in the frame the texture bake uses; `MediaGenFreeVRAM`: unloads every model before the big decodes (media-mcp inserts it, FREE_BEFORE_DECODE) |

The model files are not installed here: the media-gen console downloads them into
`models/direct3d_v3/Direct3D-V3-INT8/` (the 3D model form with refiner `direct3d`, "Download the missing files").
The DINOv3 ViT-H+ encoder is a gated download: accept Meta's licence on
https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m first and add a Hugging Face token under
Models > Tokens.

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
