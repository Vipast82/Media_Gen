# foundry/puppet:local  -  Puppeteer (Seed3D/Puppeteer, Apache-2.0; NeurIPS 2025) for media-gen's animate_3d_model:
# skeleton + skin prediction and video-guided 3D animation. Separate from ComfyUI and the rig container on purpose:
# Puppeteer pins Python 3.10, torch 2.1.1 + CUDA 11.8, flash-attn 2.6.3, xformers 0.0.23 and pytorch3d 0.7.5.
FROM python:3.10-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 PUPPET_DIR=/puppet \
    PUPPETEER_DIR=/opt/puppeteer HF_HOME=/puppet/hf-cache TORCH_HOME=/puppet/torch MPLCONFIGDIR=/tmp/mpl \
    PYOPENGL_PLATFORM=egl NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics
# git: the checkout; ffmpeg: Puppeteer cuts and joins videos with it; build-essential: mesh2sdf and tetgen build from
# source; the GL/EGL libraries: pyrender and pymeshlab load them even when nothing is drawn
RUN apt-get update && apt-get install -y --no-install-recommends \
        git curl ca-certificates ffmpeg build-essential libgomp1 libgl1 libegl1 libgles2 libglib2.0-0 libsm6 \
        libxext6 libxrender1 libx11-6 \
    && rm -rf /var/lib/apt/lists/*

# pinned Puppeteer code with its five submodules (their commits are fixed by the superproject's commit); the
# checkpoints (about 9.5 GB) download on the first jobs into /puppet/ckpt and are linked into place
ARG PUPPETEER_COMMIT=1c0f9fc6ad209667a0ec5ceac9b59964938a8b51
RUN git clone https://github.com/Seed3D/Puppeteer.git /opt/puppeteer \
    && cd /opt/puppeteer && git checkout "$PUPPETEER_COMMIT" && git submodule update --init --recursive \
    && echo "$PUPPETEER_COMMIT" > PUPPETEER_COMMIT \
    && find . -name .git -prune -exec rm -rf {} + \
    && ln -s ../../skeleton/third_partys/Michelangelo skinning/third_partys/Michelangelo \
    && ln -s . skinning/skinning

# exact versions (requirements.lock, resolved for Python 3.10 / linux with packages released before October 2025, when
# Puppeteer was published): torch 2.1.1 + cu118 (runs on newer drivers), the matching xformers, torch-scatter,
# pytorch3d and flash-attn wheels, and Puppeteer's own requirements
# (tetgen and mesh2sdf build from source and import cython / numpy / pybind11 while building, so those go in first)
COPY requirements.lock /tmp/requirements.lock
RUN pip install cython==0.29.36 numpy==1.26.4 setuptools==80.9.0 wheel==0.45.1 pybind11==2.13.6 \
    && pip install --no-build-isolation tetgen==0.5.2 mesh2sdf==1.1.0 \
    && pip install -r /tmp/requirements.lock --extra-index-url https://download.pytorch.org/whl/cu118 \
        -f https://data.pyg.org/whl/torch-2.1.1+cu118.html \
        -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu118_pyt211/download.html \
    && python -c "import torch, pytorch3d, torch_scatter, flash_attn, xformers, trimesh, pymeshlab; print('torch', torch.__version__, 'pytorch3d', pytorch3d.__version__)"

# media-gen's patches to that checkout (CoTracker tracks in chunks so a 16 GB card has room; see the file)
COPY patch_puppeteer.py /tmp/patch_puppeteer.py
RUN python /tmp/patch_puppeteer.py /opt/puppeteer
# fewer out-of-memory failures from a fragmented card; points CoTracker tracks per pass
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PUPPET_TRACK_CHUNK=1000
COPY puppet_api.py puppet_job.py /app/
EXPOSE 8199
CMD ["python", "/app/puppet_api.py"]
