# foundry/media-mcp:local  -  MCP front end + web console + studio (editing, captions, graphics) for the media-gen stack.
# CPU only: ffmpeg edits, headless Chromium draws text graphics, faster-whisper times captions, OpenCV follows faces.
FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg ca-certificates fontconfig \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "mcp>=1.29,<2" "httpx>=0.27" "python-multipart>=0.0.9" \
        "playwright==1.56.0" "faster-whisper>=1.2,<2" "rapidocr-onnxruntime>=1.3,<2" "opencv-python-headless>=4.10,<5" \
        "numpy>=1.26,<3" \
    && python -m playwright install --with-deps chromium \
    && rm -rf /var/lib/apt/lists/*
# open-licence fonts (SIL OFL) for graphics and burned-in captions
COPY fonts/ /usr/local/share/fonts/media-gen/
RUN fc-cache -f >/dev/null
ENV PYTHONUNBUFFERED=1 FONT_DIR=/usr/local/share/fonts/media-gen HF_HOME=/state/models/hf
WORKDIR /app
COPY server.py webui.py mcp_compat.py studio.py producer.py kit.py story.py models.py finish.py private.py mesh3d.py requirements.py graphics.html /app/
COPY ui/ /app/ui/
EXPOSE 8190
CMD ["python", "/app/server.py"]
