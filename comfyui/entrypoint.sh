#!/usr/bin/env bash
# ComfyUI bootstrap for foundry-media.
# First start: clones ComfyUI, builds a venv on the dataset, installs PyTorch + requirements.
# Later starts: only reinstalls requirements if requirements.txt changed (e.g. after a git pull).
set -euo pipefail

DATA=/data
APP="$DATA/ComfyUI"
VENV="$DATA/venv"
OUT=/outputs
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
TORCH_PACKAGES="${TORCH_PACKAGES:-torch torchvision torchaudio}"     # compose.yaml pins the version the add-ons need
COMFYUI_REPO="${COMFYUI_REPO:-https://github.com/Comfy-Org/ComfyUI.git}"
COMFYUI_REF="${COMFYUI_REF:-}"          # empty = stay on the default branch
COMFY_ARGS="${COMFY_ARGS:-}"

mkdir -p "$OUT" "${HF_HOME:-$DATA/hf-cache}"

# 5.62.5: comfy-env (Hunyuan3D-Part, GeometryPack) keeps its environments in ~/.ce and pixi in ~/.pixi, inside the
# container, so every rebuild of this image lost them: 3D assemblies then failed on "No module named 'spconv'" and cut
# their parts by boxes. Both now live on the data volume. A folder already in the container is moved over once.
for d in .ce:comfy-env .pixi:pixi; do
    src="$HOME/${d%%:*}"; dst="$DATA/${d##*:}"
    if [ -d "$src" ] && [ ! -L "$src" ]; then
        [ -e "$dst" ] && rm -rf "$src" || mv "$src" "$dst"
    fi
    mkdir -p "$dst"
    ln -sfn "$dst" "$src"
done
if [ -d "$APP/custom_nodes/ComfyUI-Hunyuan3D-Part" ] && [ -z "$(ls -A "$DATA/comfy-env")" ]; then
    echo "[boot] the 3D part-splitting environment is not installed: run  bash deploy.sh addons"
fi

# the data folder may have been made by another user on the host; git refuses such a folder unless told
git config --global --replace-all safe.directory '*'

# 1. ComfyUI source
# 5.68.0: the app folder is never empty on a new install (Docker makes ComfyUI/models and ComfyUI/input for the mounts),
# and "git clone" refuses a folder with something in it, so the first start failed. Clone beside it, then check the
# files out into the folder; .git moves over last, so an interrupted start begins again.
if [ ! -d "$APP/.git" ]; then
    echo "[boot] downloading ComfyUI..."
    CLONE="$(mktemp -d "$DATA/.comfyui-clone.XXXXXX")"
    git clone --quiet --no-checkout "$COMFYUI_REPO" "$CLONE"
    mkdir -p "$APP"
    git --git-dir="$CLONE/.git" --work-tree="$APP" reset --quiet --hard
    mv "$CLONE/.git" "$APP/.git"
    rmdir "$CLONE"
fi
if [ -n "$COMFYUI_REF" ]; then
    echo "[boot] checking out ComfyUI ref: $COMFYUI_REF"
    # no internet (GitHub or the WAN down, e.g. right after a hardware move) must not stop ComfyUI from starting:
    # the ref is usually already here from the last start
    git -C "$APP" fetch --tags --quiet || echo "[boot] could not reach $COMFYUI_REPO; using the refs already here"
    git -C "$APP" checkout --quiet "$COMFYUI_REF" || {
        echo "[boot] ComfyUI ref $COMFYUI_REF is not here and could not be fetched; starting what is checked out"; }
fi

# 1b. the GPU this container sees (EXPECT_GPU, e.g. "4060": refuse to start on another card, so a slot or driver
# change can't quietly put media-gen on a card another service owns)
# 5.61.4: check the card CUDA will use. nvidia-smi ignores CUDA_VISIBLE_DEVICES, so with NVIDIA_VISIBLE_DEVICES=all
# its first card is whatever sits in the lowest PCI slot (on the X299 board a 2080 Ti); ask for the CUDA_VISIBLE_DEVICES
# card itself (an index in PCI order, or a GPU-... UUID) when one is set
CUDA_PICK="${CUDA_VISIBLE_DEVICES%%,*}"
if [ -n "$CUDA_PICK" ]; then
    GPU_NAME=$(nvidia-smi -i "$CUDA_PICK" --query-gpu=name --format=csv,noheader 2>/dev/null | head -n1 || true)
else
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n1 || true)
fi
echo "[boot] GPU: ${GPU_NAME:-none found} (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset})"
if [ -n "${EXPECT_GPU:-}" ] && ! printf '%s' "$GPU_NAME" | grep -qi -- "$EXPECT_GPU"; then
    echo "[boot] EXPECT_GPU=$EXPECT_GPU but CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} is '${GPU_NAME:-no GPU}'."
    echo "[boot] Set CUDA_VISIBLE_DEVICES to the card's UUID (nvidia-smi --query-gpu=index,name,uuid --format=csv)"
    echo "[boot] and start again."
    nvidia-smi --query-gpu=index,name,uuid --format=csv 2>/dev/null | sed 's/^/[boot]   /' || true
    exit 1
fi

# 2. venv + PyTorch (once). 5.68.0: also when an earlier start was interrupted halfway through the download; before, the
# half-made venv counted as finished and the requirements below then pulled in another PyTorch.
if [ ! -x "$VENV/bin/python" ] || ! "$VENV/bin/python" -c \
        'from importlib.metadata import version as v; v("torch"); v("torchvision"); v("torchaudio")' 2>/dev/null; then
    echo "[boot] installing PyTorch from $TORCH_INDEX (a download of several GB, several minutes)..."
    [ -x "$VENV/bin/pip" ] || python -m venv --clear "$VENV"
    "$VENV/bin/pip" install --upgrade pip wheel setuptools
    # shellcheck disable=SC2086
    "$VENV/bin/pip" install $TORCH_PACKAGES --index-url "$TORCH_INDEX"
fi

# 3. ComfyUI requirements (reinstalled only when the file changes)
REQ_HASH=$(sha256sum "$APP/requirements.txt" | cut -d' ' -f1)
if [ "$(cat "$VENV/.req_hash" 2>/dev/null || true)" != "$REQ_HASH" ]; then
    echo "[boot] installing ComfyUI requirements..."
    "$VENV/bin/pip" install -r "$APP/requirements.txt"
    echo "$REQ_HASH" > "$VENV/.req_hash"
fi

# 4. ComfyUI-Manager (needed later for the Breeze TTS 2 node pack)
MANAGER_ARG=""
if [ -f "$APP/manager_requirements.txt" ]; then
    # Newer ComfyUI ships the manager as a pip package behind --enable-manager
    MREQ_HASH=$(sha256sum "$APP/manager_requirements.txt" | cut -d' ' -f1)
    if [ "$(cat "$VENV/.mreq_hash" 2>/dev/null || true)" != "$MREQ_HASH" ]; then
        echo "[boot] installing ComfyUI-Manager (pip)..."
        "$VENV/bin/pip" install -r "$APP/manager_requirements.txt"
        echo "$MREQ_HASH" > "$VENV/.mreq_hash"
    fi
    MANAGER_ARG="--enable-manager"
elif [ ! -d "$APP/custom_nodes/ComfyUI-Manager" ]; then
    echo "[boot] installing ComfyUI-Manager (custom node)..."
    git clone https://github.com/Comfy-Org/ComfyUI-Manager.git "$APP/custom_nodes/ComfyUI-Manager"
    "$VENV/bin/pip" install -r "$APP/custom_nodes/ComfyUI-Manager/requirements.txt"
fi

# Node packs that run in their own environment (comfy-env: Hunyuan3D-Part, GeometryPack) save into ComfyUI's default
# output folder, not the --output-directory below, so X-Part's parts landed in $APP/output where media-mcp cannot read
# them (5.48.3 Corvette test). Point that folder at $OUT. The old folder is kept, renamed, never deleted.
if [ -d "$APP/output" ] && [ ! -L "$APP/output" ]; then
    old="$APP/output.pre-5.48.4"
    [ -e "$old" ] && old="$APP/output.pre-5.48.4-$(date +%s)"
    mv "$APP/output" "$old" && echo "[boot] kept the old output folder as $old"
fi
[ -e "$APP/output" ] || ln -s "$OUT" "$APP/output"

# 5. The node packs (5.68.0; only with MEDIA_GEN_ADDONS=auto, as in compose.yaml. Elsewhere "deploy.sh addons" does it).
# Run again when an update changed them. A failure does not keep ComfyUI from starting; the next
# starts try again, three times in all, so a pack that can never be installed does not slow every start for ever.
ADDONS=/opt/media-gen-addons
if [ "${MEDIA_GEN_ADDONS:-off}" = "auto" ] && [ -f "$ADDONS/install.sh" ]; then
    ADD_HASH=$(cd "$ADDONS" && find . -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)
    ADD_FAILS=$(grep -cx "$ADD_HASH" "$DATA/.addons_failed" 2>/dev/null || true)
    if [ "$(cat "$DATA/.addons_hash" 2>/dev/null || true)" = "$ADD_HASH" ]; then
        :
    elif [ "${ADD_FAILS:-0}" -ge 3 ]; then
        echo "[boot] some node packs could not be installed in three tries. To try again:"
        echo "[boot]   docker compose exec comfyui bash /opt/media-gen-addons/install.sh   then restart comfyui"
    else
        echo "[boot] installing the node packs (voices, 3D and more; 10 minutes or longer the first time)..."
        if MEDIA_GEN_BOOT=1 COMFY_APP="$APP" COMFY_PY="$VENV/bin/python" bash "$ADDONS/install.sh"; then
            echo "$ADD_HASH" > "$DATA/.addons_hash"
        else
            echo "$ADD_HASH" >> "$DATA/.addons_failed"
            echo "[boot] not every node pack could be installed (see the lines above); the next start tries again"
        fi
    fi
fi

echo "[boot] starting ComfyUI"
cd "$APP"
# shellcheck disable=SC2086
# 5.62.3: NumPy without huge-page requests, so CPU-side mesh and audio work does not stall on the host's compaction
export NUMPY_MADVISE_HUGEPAGE="${NUMPY_MADVISE_HUGEPAGE:-0}"
exec "$VENV/bin/python" main.py \
    --listen 0.0.0.0 --port 8188 \
    --output-directory "$OUT" \
    $MANAGER_ARG $COMFY_ARGS
