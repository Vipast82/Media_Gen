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
COMFYUI_REPO="${COMFYUI_REPO:-https://github.com/Comfy-Org/ComfyUI.git}"
COMFYUI_REF="${COMFYUI_REF:-}"          # empty = stay on the default branch
COMFY_ARGS="${COMFY_ARGS:-}"

mkdir -p "$OUT" "${HF_HOME:-$DATA/hf-cache}"

# 1. ComfyUI source
if [ ! -d "$APP/.git" ]; then
    echo "[boot] cloning ComfyUI..."
    git clone "$COMFYUI_REPO" "$APP"
fi
if [ -n "$COMFYUI_REF" ]; then
    echo "[boot] checking out ComfyUI ref: $COMFYUI_REF"
    git -C "$APP" fetch --tags --quiet
    git -C "$APP" checkout --quiet "$COMFYUI_REF"
fi

# 2. venv + PyTorch (once)
if [ ! -x "$VENV/bin/python" ]; then
    echo "[boot] creating venv and installing PyTorch from $TORCH_INDEX (several minutes)..."
    python -m venv "$VENV"
    "$VENV/bin/pip" install --upgrade pip wheel setuptools
    "$VENV/bin/pip" install torch torchvision torchaudio --index-url "$TORCH_INDEX"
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

echo "[boot] starting ComfyUI"
cd "$APP"
# shellcheck disable=SC2086
exec "$VENV/bin/python" main.py \
    --listen 0.0.0.0 --port 8188 \
    --output-directory "$OUT" \
    $MANAGER_ARG $COMFY_ARGS
