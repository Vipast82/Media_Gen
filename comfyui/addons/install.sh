#!/usr/bin/env bash
# media-gen add-ons for the ComfyUI container (run inside it; see comfyui/addons/README.md):
#   - ComfyUI-Direct3D-V3 (visualbruno, MIT) at a tested commit, for generate_3d_model's Direct3D-V3 refiner
#   - its two CUDA extensions, built by media-gen for this ComfyUI (Python 3.12, torch 2.14, CUDA 13.0)
#   - a flash-attn stand-in on PyTorch's own attention (flash-attn has no build for torch 2.14 / CUDA 13)
#   - ComfyUI-MediaGen (media-gen's helper nodes)
#   - 5.55.0: ComfyUI-LongCat-Avatar (long talking videos) and ComfyUI-JoyLTX25 (Retake), each at a tested commit
#   - 5.45.0: ComfyUI-Ming (Nynxz, Ming-3.0 TTS), ComfyUI-Drama3 (PedroMarinhoDev, Fish Audio Drama 3 + Qwen3-ASR) and
#     ComfyUI-HunyuanVideo-Foley (phazei), each at a tested commit; ComfyUI's built-in Direct3D-V3 needs nothing here
#   - 5.68.0: the four packs that had been installed by hand on the first server, at the commits it runs: ComfyUI-VoxCPM2
#     (the default voice), ComfyUI-Breeze-TTS-2, ComfyUI_Fill-ChatterBox (convert_voice) and ComfyUI-Hi3D (3D models).
#     A copy that is already there is left as it is.
# Safe to run again: it resets the node pack to the tested commit and reinstalls the pieces.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
APP="${COMFY_APP:-/data/ComfyUI}"
PY="${COMFY_PY:-/data/venv/bin/python}"
NODES="$APP/custom_nodes"
D3D="$NODES/ComfyUI-Direct3D-V3"
D3D_REPO="https://github.com/visualbruno/ComfyUI-Direct3D-V3"
D3D_REF="c7e412bef2f2a830cfb7dc043550a8254a4817ef"
MING_REPO="https://github.com/Nynxz/ComfyUI-MingTTS"
MING_REF="45cb661354a1935563c1f599a784b85446824d85"
DRAMA_REPO="https://github.com/PedroMarinhoDev/ComfyUI-Drama3"
DRAMA_REF="cb44d7cbbe80f51611153579df58da69ee9dc01f"
HVF_REPO="https://github.com/phazei/ComfyUI-HunyuanVideo-Foley"
HVF_REF="afd2960b8ad9036a9f55a15daf514112ff68e010"
# 5.47.0 (SkinTokens on unless SKINTOKENS=0; LATO.2 off since 5.49 unless LATO2=1: it lost the 5.47 A/B to decimation): LATO.2 low-poly remesh for generate_3d_model game_mesh="lato2" (its own
# Python env and 4.5 GB of weights, set up by the pack's installer) and SkinTokens for rig_3d_model method="skintokens"
# (no extra packages; its 0.7 GB checkpoint comes from the console's Models page)
LATO2_REPO="https://github.com/sakalond/ComfyUI-LATO2"
LATO2_REF="b9056ca27e6dbdfe546de4700f98afe8c1e7bcf5"
SKT_REPO="https://github.com/Aero-Ex/ComfyUI-SkinTokens"
SKT_REF="c02e93548cc39fd09e5156e551d171b62e9c225f"
# 5.48.0 (on unless H3DPART=0): Hunyuan3D-Part (P3-SAM part segmentation + X-Part closed parts) for create_3d_assembly,
# with GeometryPack (its mesh loader/saver). Both set up their own isolated environments (comfy-env / pixi); the
# models (tencent/Hunyuan3D-Part, facebook/sonata) download on the first run into models/hunyuan3d-part and models/sonata
GPACK_REPO="https://github.com/PozzettiAndrea/ComfyUI-GeometryPack"
GPACK_REF="1cbd14431bc88df27e5368f3e375b6bafd09006e"
H3DP_REPO="https://github.com/PozzettiAndrea/ComfyUI-Hunyuan3D-Part"
H3DP_REF="b9b151be6e30a0c4186d97b35475dd14c73c8153"
# 5.55.0 (on unless LONGCAT=0 / JOYLTX=0; Victor approved both 2026-12-18): LongCat-Video-Avatar 1.6 native nodes
# (PedroMarinhoDev, GPLv3, no extra packages) for long presenter / talking videos, and the Joy-LTX 2.5 pack (MIT, no
# extra packages) for its JoyLTX_Retake node: regenerate one time window of a finished LTX-2.5 clip, the rest frozen
# as latents, on the stock LTX-2.5 model. Its import-time patch only moves the x1.5 upsampler's blur kernel to the
# input's device (a partial-load crash fix); the model files come from the console's Models page.
LONGCAT_REPO="https://github.com/PedroMarinhoDev/ComfyUI-LongCat-Avatar"
LONGCAT_REF="31fbd2209aeaa4c81534a23266f635832336d211"
JOYLTX_REPO="https://github.com/jlucasmcrell/ComfyUI-JoyLTX25"
JOYLTX_REF="7aba9294c2b3e2b1d04a36fbf0a774eb97f660e8"
VOX_REPO="https://github.com/Saganaki22/ComfyUI-VoxCPM2"
VOX_REF="0e52a6cd006769e030d0e1ae907ffebbbfac4f5f"
BREEZE_REPO="https://github.com/Saganaki22/ComfyUI-Breeze-TTS-2"
BREEZE_REF="53d899bfaa1ea37badc58f901900c068a9755116"
CHATTER_REPO="https://github.com/filliptm/ComfyUI_Fill-ChatterBox"
CHATTER_REF="f7d7a16187430abcaf91a3039b9c83aa9960816a"
HI3D_REPO="https://github.com/Aero-Ex/Aero-Ex-ComfyUI-Hi3D"
HI3D_REF="25937375c81beeee8ad16d8926f7604943651c06"

say() { printf '[media-gen add-ons] %s\n' "$*"; }

pack() {   # pack <folder> <repo> <commit>: clone once, then reset to the tested commit
    local dir="$NODES/$1"
    if [ ! -d "$dir/.git" ]; then
        rm -rf "$dir"
        git clone --quiet "$2" "$dir"
    fi
    git -C "$dir" fetch --quiet origin
    git -C "$dir" checkout --quiet --force "$3"
    git -C "$dir" clean --quiet -fd
}

[ -x "$PY" ] || { say "no ComfyUI Python at $PY"; exit 1; }
[ -d "$NODES" ] || { say "no custom_nodes folder at $NODES"; exit 1; }

# 5.62.5: comfy-env's environments (~/.ce) and pixi (~/.pixi) live on the data volume, not in the container, so they
# survive a rebuild of the ComfyUI image (the entrypoint makes the same links at every start)
for d in .ce:comfy-env .pixi:pixi; do
    src="$HOME/${d%%:*}"; dst="/data/${d##*:}"
    if [ -d "$src" ] && [ ! -L "$src" ]; then
        [ -e "$dst" ] && rm -rf "$src" || mv "$src" "$dst"
    fi
    mkdir -p "$dst"
    ln -sfn "$dst" "$src"
done

# Optional, off unless ULTRATEX=1: UltraTex (generate_3d_model texture_model="ultratex"). Its nodes are built into
# ComfyUI 0.46 and later, so there is no node pack to install; this only checks that the running ComfyUI has them.
# (The separate visualbruno/ComfyUI-UltraTex pack is not used: it duplicates the built-in nodes, needs Triton and
# loads a different, larger set of model files.) The model files (13 GB, FLUX Non-Commercial License, personal
# libraries only) are installed from the console's Models page.
if [ "${ULTRATEX:-0}" = "1" ]; then
    if [ -f "$APP/comfy_extras/nodes_ultratex.py" ]; then
        say "UltraTex: built into this ComfyUI ($(git -C "$APP" describe --tags 2>/dev/null || echo 'version unknown')); nothing to install"
    else
        say "UltraTex: this ComfyUI ($(git -C "$APP" describe --tags 2>/dev/null || echo 'version unknown')) has no UltraTex nodes; update ComfyUI to 0.46 or later"
    fi
fi

# pure-Python node packs first: they need no compiled extensions, so a torch mismatch below does not hold them back
if [ "${LONGCAT:-1}" = "1" ]; then
    say "LongCat-Video-Avatar 1.6 nodes at ${LONGCAT_REF:0:7} (long talking and presenter videos)"
    pack ComfyUI-LongCat-Avatar "$LONGCAT_REPO" "$LONGCAT_REF"
    # 5.57.1: this ComfyUI runs --disable-dynamic-vram, so the whole DiT sits on the card, and the clean-frame cache
    # of a continued segment (about 5 GB at 832x480) is more than ComfyUI plans room for: the second segment ran out
    # of memory on the 16 GB card. Off unless LONGCAT_KV_CACHE=1; each continued step then runs the 13 clean frames
    # again (the pack's README: about 10% slower). Re-applied on every run, since pack() resets the checkout.
    if [ "${LONGCAT_KV_CACHE:-0}" != "1" ]; then
        f="$NODES/ComfyUI-LongCat-Avatar/longcat_avatar/distill.py"
        if grep -q '\["longcat_clean_kv"\] = CleanKV()$' "$f"; then
            sed -i 's/^\([[:space:]]*\)extra_args\["model_options"\]\["transformer_options"\]\["longcat_clean_kv"\] = CleanKV()$/\1pass  # media-gen 5.57.1: clean-frame cache off (LONGCAT_KV_CACHE=1 keeps it)/' "$f"
            say "LongCat: clean-frame cache off, so long videos fit a 16 GB card (LONGCAT_KV_CACHE=1 keeps it)"
        else
            say "LongCat: could not switch the clean-frame cache off (the file changed); videos over 3.7 s may run out of memory"
        fi
    fi
fi
if [ "${JOYLTX:-1}" = "1" ]; then
    say "Joy-LTX 2.5 nodes at ${JOYLTX_REF:0:7} (JoyLTX_Retake: redo one stretch of an LTX-2.5 clip)"
    pack ComfyUI-JoyLTX25 "$JOYLTX_REPO" "$JOYLTX_REF"
fi
hold() {   # keep the big shared packages at their installed versions
    "$PY" -m pip freeze | grep -iE '^(torch|torchvision|torchaudio|numpy|transformers|tokenizers|huggingface[-_]hub|safetensors|accelerate|diffusers|einops|kornia|timm|scipy|av)==' > /tmp/media-gen-constraints.txt || true
}
# the voice and Hi3D packs. The list of unfinished ones tells an interrupted install from a pack put there by hand.
hold
CORE_FAILED=0
UNFINISHED="$NODES/.media-gen-unfinished"
touch "$UNFINISHED"
for pk in "ComfyUI-VoxCPM2 $VOX_REPO $VOX_REF" "ComfyUI-Breeze-TTS-2 $BREEZE_REPO $BREEZE_REF" \
          "ComfyUI_Fill-ChatterBox $CHATTER_REPO $CHATTER_REF" "ComfyUI-Hi3D $HI3D_REPO $HI3D_REF"; do
    set -- $pk
    if [ -d "$NODES/$1" ] && ! grep -qx "$1" "$UNFINISHED"; then continue; fi
    say "$1 at ${3:0:7}"
    grep -qx "$1" "$UNFINISHED" || echo "$1" >> "$UNFINISHED"
    if pack "$1" "$2" "$3" && [ "$(git -C "$NODES/$1" rev-parse HEAD)" = "$3" ] && { [ ! -f "$NODES/$1/requirements.txt" ] || "$PY" -m pip install --quiet \
            --disable-pip-version-check -r "$NODES/$1/requirements.txt" -c /tmp/media-gen-constraints.txt; }; then
        sed -i "/^$1\$/d" "$UNFINISHED"
    else
        say "  $1 could not be installed; run this again later"
        CORE_FAILED=1
    fi
done
TAG="$("$PY" -c 'import sys, torch; v=".".join(torch.__version__.split("+")[0].split(".")[:2]); c=(torch.version.cuda or "").replace(".",""); print(f"torch{v}.cu{c}-cp{sys.version_info[0]}{sys.version_info[1]}")')"
say "ComfyUI Python/torch: $TAG"
WHEELS=$(ls "$HERE"/wheels/*+"${TAG%-*}"-"${TAG##*-}"-"${TAG##*-}"-linux_x86_64.whl 2>/dev/null || true)
if [ "$(printf '%s\n' "$WHEELS" | grep -c whl || true)" != "2" ]; then
    say "the bundled CUDA extensions are built for torch 2.14 / CUDA 13.0 / Python 3.12, not $TAG."
    say "The LongCat and Joy-LTX node packs above are installed; nothing else was changed. Tell Claude the line above so it can build matching extensions."
    exit 1
fi

say "1/6 Direct3D-V3 nodes at ${D3D_REF:0:7}"
if [ ! -d "$D3D/.git" ]; then
    rm -rf "$D3D"
    git clone --quiet "$D3D_REPO" "$D3D"
fi
git -C "$D3D" fetch --quiet origin
git -C "$D3D" checkout --quiet --force "$D3D_REF"
git -C "$D3D" clean --quiet -fd

say "2/6 flash-attn stand-in"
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

say "3/6 Python packages (torch, torchvision, torchaudio and numpy stay as they are)"
hold
"$PY" -m pip install --quiet --disable-pip-version-check -r "$D3D/requirements.txt" -c /tmp/media-gen-constraints.txt

say "4/6 CUDA extensions"
"$PY" -m pip install --quiet --disable-pip-version-check --no-deps --force-reinstall $WHEELS

say "5/6 media-gen helper nodes"
rm -rf "$NODES/ComfyUI-MediaGen"
cp -r "$HERE/ComfyUI-MediaGen" "$NODES/ComfyUI-MediaGen"

say "6/6 voice and sound node packs (Ming-3.0, Drama 3, HunyuanVideo-Foley)"
pack ComfyUI-Ming "$MING_REPO" "$MING_REF"
pack ComfyUI-Drama3 "$DRAMA_REPO" "$DRAMA_REF"
pack ComfyUI-HunyuanVideo-Foley "$HVF_REPO" "$HVF_REF"
# ComfyUI-Ming wraps comfy.sd.VAE.__init__ to load its audio VAE, but its wrapper drops the no_init keyword that
# ComfyUI 0.48 uses to copy a VAE (VAE.clone: VAEComputeDtype and others), so every video job that copies its VAE
# failed with "vae_init() got an unexpected keyword argument 'no_init'". Pass every other keyword straight through.
"$PY" - "$NODES/ComfyUI-Ming/ming/integration.py" <<'PYEOF'
import sys, pathlib
path = pathlib.Path(sys.argv[1])
src = path.read_text(encoding="utf-8")
old = ("        def vae_init(self, sd=None, device=None, config=None, dtype=None, metadata=None):\n"
       "            if config is not None or not is_ming_vae(sd):\n"
       "                return init(self, sd=sd, device=device, config=config, dtype=dtype, metadata=metadata)\n")
new = ("        def vae_init(self, sd=None, device=None, config=None, dtype=None, metadata=None, **kwargs):\n"
       "            if kwargs or config is not None or sd is None or not is_ming_vae(sd):  # media-gen: keeps no_init\n"
       "                return init(self, sd=sd, device=device, config=config, dtype=dtype, metadata=metadata, **kwargs)\n")
if new not in src:
    if src.count(old) != 1:
        sys.exit(f"{path} has changed: can't fix its VAE wrapper")
    path.write_text(src.replace(old, new, 1), encoding="utf-8")
    print("patched", path)
PYEOF
# HunyuanVideo-Foley's DAC VAE package imports descript-audiotools and argbind only for training and its command line;
# ComfyUI uses the tensor encode/decode (the pack ships stubs for that). Make those two imports optional instead of
# pulling audiotools' long dependency list (protobuf, tensorboard, ...) into ComfyUI's shared venv.
"$PY" - "$NODES/ComfyUI-HunyuanVideo-Foley/hunyuanvideo_foley/models/dac_vae" <<'PYEOF'
import sys, pathlib
root = pathlib.Path(sys.argv[1])
edits = {
    root / "__init__.py": ("from . import utils\n",
                           "try:\n    from . import utils\nexcept ImportError:  # media-gen: training/CLI helpers only\n    utils = None\n"),
    root / "model" / "__init__.py": ("from .discriminator import Discriminator\n",
                                     "try:\n    from .discriminator import Discriminator\nexcept ImportError:  # media-gen: training only\n"
                                     "    Discriminator = None\n"),
}
for path, (old, new) in edits.items():
    src = path.read_text(encoding="utf-8")
    if new in src:
        continue
    if src.count(old) != 1:
        sys.exit(f"{path} has changed: can't make its training-only import optional")
    path.write_text(src.replace(old, new, 1), encoding="utf-8")
    print("patched", path)
PYEOF
for mod in diffusers accelerate loguru omegaconf sentencepiece einops; do
    "$PY" -c "import $mod" 2>/dev/null || {
        say "  installing $mod"
        "$PY" -m pip install --quiet --disable-pip-version-check "$mod" -c /tmp/media-gen-constraints.txt
    }
done
mkdir -p "$APP/models/foley" "$APP/models/asr"

if [ "${SKINTOKENS:-1}" = "1" ]; then
    say "SkinTokens rigging nodes at ${SKT_REF:0:7} (rig_3d_model method=\"skintokens\")"
    pack ComfyUI-SkinTokens "$SKT_REPO" "$SKT_REF"
fi
if [ "${H3DPART:-1}" = "1" ]; then
    say "Hunyuan3D-Part (P3-SAM + X-Part) and GeometryPack (create_3d_assembly part segmentation); isolated environments"
    for pk in "ComfyUI-GeometryPack $GPACK_REPO $GPACK_REF" "ComfyUI-Hunyuan3D-Part $H3DP_REPO $H3DP_REF"; do
        set -- $pk
        pack "$1" "$2" "$3"
        if "$PY" -m pip install -q -r "$NODES/$1/requirements.txt" && (cd "$NODES/$1" && "$PY" install.py); then
            say "  $1 ready"
            if [ "$1" = "ComfyUI-Hunyuan3D-Part" ]; then
                # 5.51: P3-SAM and X-Part run in their own worker process; its models stay on the card after a job
                # (7.1 GB seen on 12-16, starving every later ComfyUI job). The pack's Clear All Model Caches node only
                # drops its own list, so the worker's model manager kept them loaded: unload them there too.
                "$PY" - "$NODES/$1/nodes/memory.py" <<'PYEOF'
import sys, pathlib
path = pathlib.Path(sys.argv[1])
src = path.read_text(encoding="utf-8")
old = "            # Clear GPU cache\n            gc.collect()\n"
new = ("            # Clear GPU cache\n"
       "            comfy.model_management.unload_all_models()  # media-gen: the worker's loaded models too\n"
       "            gc.collect()\n")
if new not in src:
    if src.count(old) != 1:
        sys.exit(f"{path} has changed: can't make Clear All Model Caches unload the worker's models")
    path.write_text(src.replace(old, new, 1), encoding="utf-8")
    print("patched", path)
PYEOF
            fi
        else
            [ -z "${MEDIA_GEN_BOOT:-}" ] || CORE_FAILED=1       # the entrypoint tries again at the next start
            say "  $1 setup failed (the rest is installed); create_3d_assembly cuts parts by their place until it works."
            say "  Run it again later with: cd $NODES/$1 && $PY -m pip install -r requirements.txt && $PY install.py"
        fi
    done
fi
if [ "${LATO2:-0}" = "1" ]; then
    say "LATO.2 low-poly remesh at ${LATO2_REF:0:7} (generate_3d_model game_mesh=\"lato2\"): its own Python env in"
    say "  custom_nodes/ComfyUI-LATO2/envs and 4.5 GB of weights in models/lato2; a few minutes the first time"
    pack ComfyUI-LATO2 "$LATO2_REPO" "$LATO2_REF"
    if "$PY" "$NODES/ComfyUI-LATO2/install_lato2.py"; then
        say "  LATO.2 ready"
    else
        say "  LATO.2 setup failed (the rest is installed); generate_3d_model keeps decimating the game mesh."
        say "  Run it again later with: $PY $NODES/ComfyUI-LATO2/install_lato2.py"
    fi
fi

"$PY" - <<'EOF'
import torch, fillhole_cpp, cudavoxelize, pyfqmr, trimesh, kornia, timm, skimage, transformers
from transformers import DINOv3ViTModel
import diffusers, accelerate, loguru, omegaconf, sentencepiece, einops
try:
    from torch.nn.attention.varlen import varlen_attn
    att = "torch varlen_attn"
except ImportError:
    att = "grouped SDPA"
print(f"[media-gen add-ons] check: torch {torch.__version__}, transformers {transformers.__version__}, "
      f"CUDA extensions ok, attention: {att}")
EOF
[ "$CORE_FAILED" = 0 ] || { say "done, except for the pack(s) named above."; exit 1; }
say "done. Restart ComfyUI so it loads the new nodes."
