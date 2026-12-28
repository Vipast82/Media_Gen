# foundry/comfyui:local
# Thin image: system packages only. ComfyUI code, the Python venv, models and
# custom nodes all live on the dataset (/data), so rebuilding or updating the
# image never wipes installed nodes or downloaded models.
FROM python:3.12-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
        git ffmpeg build-essential libgl1 libglib2.0-0 ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

COPY entrypoint.sh /entrypoint.sh
COPY addons/ /opt/media-gen-addons/
# a copy made on Windows can have Windows line endings, which bash does not accept
RUN sed -i 's/\r$//' /entrypoint.sh /opt/media-gen-addons/install.sh && chmod +x /entrypoint.sh

WORKDIR /data
EXPOSE 8188
ENTRYPOINT ["/entrypoint.sh"]
