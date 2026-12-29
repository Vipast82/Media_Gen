# foundry/slicer:local  -  Snapmaker Orca without a screen, for media-gen's 3D prints (5.69.0): puts the Snapmaker U1's
# own profiles into a 3MF and slices it as a test. CPU only. A container of its own because the program needs a newer
# system than media-mcp's, and because it is AGPL-3.0: it runs here unchanged, as its makers built it.
# 2.4.1 is the first version whose command line slices a several-colour project (2.4.0 and 2.3.6 crash): do not go back.
FROM ubuntu:24.04
ARG ORCA_VERSION=2.4.1
ARG ORCA_SHA256=2b5117e22d04a3a27bcdfc5a873c55d28ff3b7ce9721946de1f134fa97d2cc06
ENV DEBIAN_FRONTEND=noninteractive
# the program is linked against the web view and OpenGL even when it draws nothing; xvfb: a display for it to find
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl python3 xvfb xauth \
        libwebkit2gtk-4.1-0 libegl1 libgl1 libopengl0 libglu1-mesa libgtk-3-0t64 \
    && rm -rf /var/lib/apt/lists/*
RUN cd /opt && curl -fsSL -o orca.AppImage "https://github.com/Snapmaker/OrcaSlicer/releases/download/v${ORCA_VERSION}/Snapmaker_Orca_Linux_AppImage_Ubuntu2404_V${ORCA_VERSION}.AppImage" \
    && echo "${ORCA_SHA256}  orca.AppImage" | sha256sum -c - \
    && chmod +x orca.AppImage && ./orca.AppImage --appimage-extract >/dev/null && mv squashfs-root orca && rm orca.AppImage \
    && chmod -R a+rX orca && ! ldd orca/bin/snapmaker-orca | grep "not found"
RUN useradd -m slicer
COPY slicer_api.py /app/
USER slicer
ENV ORCA_DIR=/opt/orca ORCA_VERSION=${ORCA_VERSION} PORT=8196 PYTHONUNBUFFERED=1
EXPOSE 8196
CMD ["python3", "/app/slicer_api.py"]
