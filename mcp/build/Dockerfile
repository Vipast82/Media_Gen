# foundry/media-mcp:local  -  MCP front end + web console + studio (editing, captions, graphics) for the media-gen stack.
# CPU only: ffmpeg edits, headless Chromium draws text graphics and 3D turntables, faster-whisper times captions,
# OpenCV follows faces, trimesh checks and converts 3D models.
FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg ca-certificates fontconfig \
    && rm -rf /var/lib/apt/lists/*
# rtree (5.63.0): trimesh's nearest-surface-point search needs it (the 3D assembly colours rebuilt parts from the
# textured model with it); its wheel carries libspatialindex. Without it the code falls back to the nearest vertex.
# manifold3d, fonttools, scikit-image (5.69.0, 3D prints): exact cuts and joins of closed solids; the outlines of the
# letters; the closed skin (marching cubes) round a model whose surface is open.
# rapidocr pulls in opencv-python 5.x, which shadows the headless 4.x build and has no CascadeClassifier (the face
# follow in reformat_video's smart fit): remove it and keep only opencv-python-headless 4.x
RUN pip install --no-cache-dir "mcp>=1.30,<2" "httpx>=0.27" "python-multipart>=0.0.9" \
        "playwright==1.56.0" "faster-whisper>=1.2,<2" "rapidocr-onnxruntime>=1.3,<2" "opencv-python-headless>=4.10,<5" \
        "numpy>=1.26,<3" "trimesh>=4.5,<5" "scipy>=1.13,<2" "pillow>=10" "shapely>=2.0,<3" "mapbox_earcut>=1.0,<3" \
        "vtracer==0.6.15" "pypdf>=6,<7" "python-docx>=1.1,<2" "rtree>=1.2,<2" \
        "manifold3d>=4.0,<5" "fonttools>=4.50,<5" "scikit-image>=0.24,<1" \
    && pip uninstall -y opencv-python opencv-contrib-python \
    && pip install --no-cache-dir --force-reinstall --no-deps "opencv-python-headless>=4.10,<5" \
    && python -c "import cv2; assert hasattr(cv2, 'CascadeClassifier'), cv2.__version__" \
    && python -m playwright install --with-deps chromium \
    && rm -rf /var/lib/apt/lists/*
# open-licence fonts (SIL OFL) for graphics and burned-in captions
COPY fonts/ /usr/local/share/fonts/media-gen/
RUN fc-cache -f >/dev/null
# NUMPY_MADVISE_HUGEPAGE=0 (5.62.3): NumPy stops asking for huge pages, so its big arrays do not wait on the host's
# memory compaction (with pinned memory fragmenting RAM that made the 3D clean-up 20-50x slow)
ENV PYTHONUNBUFFERED=1 FONT_DIR=/usr/local/share/fonts/media-gen HF_HOME=/state/models/hf NUMPY_MADVISE_HUGEPAGE=0
WORKDIR /app
COPY server.py livesettings.py webui.py mcp_compat.py studio.py producer.py kit.py story.py models.py finish.py private.py mesh3d.py sheetviews.py texproject.py flatprop.py lathe.py legs.py qa3d.py partcheck.py geomcheck.py mesh_tools.py gameassets.py texture_ops.py reuse.py wfcheck.py animate3d.py requirements.py insight.py playthrough.py pt_ingest.py pt_issues.py pt_evidence.py pt_report.py freevram.py ultratex.py eyes.py glasses.py tailfix.py parts3d.py attach.py placefit.py engines26.py engines27.py polish.py duet.py bodymotion.py gapfill.py print3d.py printsetup.py printmix.py printpaint.py printoptions.py printshape.py printsize.py printparts.py printsplit.py printreview.py printmodel.py print3mf.py printcheck.py clonevideo.py bakecheck.py assembly3d.py engines28.py engines29.py engines30.py libtrash.py quality.py colormatch.py detail.py bench.py graphics.html /app/
# model-viewer 4.0.0 (Apache-2.0, Google): draws 3D models for preview_3d_model
COPY vendor/ /app/vendor/
COPY ui/ /app/ui/
EXPOSE 8190
CMD ["python", "/app/server.py"]
