# foundry/rig:local  -  rigging and 3D conversion for media-gen: UniRig (MIT, skeleton + skin weights) and Blender's
# Python module bpy 4.2 (GPL; used as a tool, nothing linked into media-gen) for clean-up and FBX/GLB/OBJ/STL export.
# Separate from ComfyUI on purpose: UniRig pins Python 3.11, torch 2.5, flash-attn and spconv.
FROM python:3.11-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 \
    HF_HOME=/rig/hf-cache MPLCONFIGDIR=/tmp/mpl UNIRIG_DIR=/opt/unirig
# git: the UniRig checkout; the X/GL libraries: bpy and open3d load them even when nothing is drawn
RUN apt-get update && apt-get install -y --no-install-recommends \
        git curl ca-certificates libgomp1 libgl1 libglib2.0-0 libegl1 libxrender1 libxi6 libxkbcommon0 libsm6 \
        libxext6 libxxf86vm1 libxfixes3 libx11-6 libxrandr2 libxinerama1 libxcursor1 \
    && rm -rf /var/lib/apt/lists/*

# pinned UniRig code (checkpoints download on the first job into /rig/hf-cache, about 2 GB)
ARG UNIRIG_COMMIT=6793c6640ff01c8fb389f3993434124bb43d2933
RUN git clone https://github.com/VAST-AI-Research/UniRig.git /opt/unirig \
    && cd /opt/unirig && git checkout "$UNIRIG_COMMIT" && echo "$UNIRIG_COMMIT" > UNIRIG_COMMIT && rm -rf .git

# exact versions (requirements.lock, resolved for Python 3.11 / linux): torch 2.5.1 + CUDA 12.4 (runs on the 4060 Ti's
# driver) with matching prebuilt spconv, PyG and flash-attn wheels, bpy 4.2.0, and UniRig's own requirements
# (wandb left out: it is only used for training)
COPY requirements.lock /tmp/requirements.lock
RUN pip install -r /tmp/requirements.lock --extra-index-url https://download.pytorch.org/whl/cu124 \
        -f https://data.pyg.org/whl/torch-2.5.1+cu124.html \
    && python -c "import bpy, torch, spconv, torch_scatter, flash_attn, open3d; print('bpy', bpy.app.version_string, 'torch', torch.__version__)" \
    && python -c "import bpy; print(bpy.app.version_string)" > /opt/unirig/BLENDER_VERSION

COPY rig_api.py rig_job.py rig_blender.py rig_vehicle.py rig_template.py rig_assembly.py rig_faceviews.py /app/
EXPOSE 8198
CMD ["python", "/app/rig_api.py"]
