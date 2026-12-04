#!/usr/bin/env bash
# media-gen add-ons for the ComfyUI container (run inside it; see comfyui/addons/README.md):
#   - ComfyUI-Direct3D-V3 (visualbruno, MIT) at a tested commit, for generate_3d_model's Direct3D-V3 refiner
#   - its two CUDA extensions, built by media-gen for this ComfyUI (Python 3.12, torch 2.14, CUDA 13.0)
#   - a flash-attn stand-in on PyTorch's own attention (flash-attn has no build for torch 2.14 / CUDA 13)
#   - ComfyUI-MediaGen (media-gen's helper nodes)
# Safe to run again: it resets the node pack to the tested commit and reinstalls the pieces.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
APP="${COMFY_APP:-/data/ComfyUI}"
PY="${COMFY_PY:-/data/venv/bin/python}"
NODES="$APP/custom_nodes"
D3D="$NODES/ComfyUI-Direct3D-V3"
D3D_REPO="https://github.com/visualbruno/ComfyUI-Direct3D-V3"
D3D_REF="c7e412bef2f2a830cfb7dc043550a8254a4817ef"

say() { printf '[media-gen add-ons] %s\n' "$*"; }

[ -x "$PY" ] || { say "no ComfyUI Python at $PY"; exit 1; }
[ -d "$NODES" ] || { say "no custom_nodes folder at $NODES"; exit 1; }

TAG="$("$PY" -c 'import sys, torch; v=".".join(torch.__version__.split("+")[0].split(".")[:2]); c=(torch.version.cuda or "").replace(".",""); print(f"torch{v}.cu{c}-cp{sys.version_info[0]}{sys.version_info[1]}")')"
say "ComfyUI Python/torch: $TAG"
WHEELS=$(ls "$HERE"/wheels/*+"${TAG%-*}"-"${TAG##*-}"-"${TAG##*-}"-linux_x86_64.whl 2>/dev/null || true)
if [ "$(printf '%s\n' "$WHEELS" | grep -c whl || true)" != "2" ]; then
    say "the bundled CUDA extensions are built for torch 2.14 / CUDA 13.0 / Python 3.12, not $TAG."
    say "Nothing was changed. Tell Claude the line above so it can build matching ones."
    exit 1
fi

say "1/5 Direct3D-V3 nodes at ${D3D_REF:0:7}"
if [ ! -d "$D3D/.git" ]; then
    rm -rf "$D3D"
    git clone --quiet "$D3D_REPO" "$D3D"
fi
git -C "$D3D" fetch --quiet origin
git -C "$D3D" checkout --quiet --force "$D3D_REF"
git -C "$D3D" clean --quiet -fd

say "2/5 flash-attn stand-in"
cp "$HERE/flash_attn_shim.py" "$D3D/direct3d/models/flash_attn_shim.py"
"$PY" - "$D3D/direct3d/models/sparse_atten.py" <<'EOF'
import sys
path = sys.argv[1]
src = open(path, encoding="utf-8").read()
old = "import flash_attn\n"
new = ("try:\n    import flash_attn\nexcept ImportError:  # media-gen: no flash-attn build for this torch\n"
       "    from . import flash_attn_shim as flash_attn\n")
if new not in src:
    if src.count(old) != 1:
        sys.exit("sparse_atten.py has changed: can't add the flash-attn stand-in")
    src = src.replace(old, new, 1)
    open(path, "w", encoding="utf-8").write(src)
print("patched", path)
EOF

say "3/5 Python packages (torch, torchvision, torchaudio and numpy stay as they are)"
"$PY" -m pip freeze | grep -iE '^(torch|torchvision|torchaudio|numpy)==' > /tmp/media-gen-constraints.txt || true
"$PY" -m pip install --quiet --disable-pip-version-check -r "$D3D/requirements.txt" -c /tmp/media-gen-constraints.txt

say "4/5 CUDA extensions"
"$PY" -m pip install --quiet --disable-pip-version-check --no-deps --force-reinstall $WHEELS

say "5/5 media-gen helper nodes"
rm -rf "$NODES/ComfyUI-MediaGen"
cp -r "$HERE/ComfyUI-MediaGen" "$NODES/ComfyUI-MediaGen"

"$PY" - <<'EOF'
import torch, fillhole_cpp, cudavoxelize, pyfqmr, trimesh, kornia, timm, skimage, transformers
from transformers import DINOv3ViTModel
try:
    from torch.nn.attention.varlen import varlen_attn
    att = "torch varlen_attn"
except ImportError:
    att = "grouped SDPA"
print(f"[media-gen add-ons] check: torch {torch.__version__}, transformers {transformers.__version__}, "
      f"CUDA extensions ok, attention: {att}")
EOF
say "done. Restart ComfyUI so it loads the new nodes."
