# foundry/singer:local  -  SoulX-Singer (Apache-2.0) for stem separation, song analysis and parody / cover singing.
# Separate from ComfyUI on purpose: it pins its own torch (2.8, CUDA 12.8) and numpy<2.
FROM python:3.10-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 \
    HF_HOME=/singer/hf-cache NLTK_DATA=/opt/nltk_data MPLCONFIGDIR=/tmp/mpl
RUN apt-get update && apt-get install -y --no-install-recommends \
        git ffmpeg libsndfile1 build-essential curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# pinned SoulX-Singer code (models are downloaded at first use into /singer/models, about 12.5 GB)
ARG SOULX_COMMIT=81aeb3ae772c70093c3de74dc23c92d983801ae4
RUN git clone https://github.com/Soul-AILab/SoulX-Singer.git /opt/soulx \
    && cd /opt/soulx && git checkout "$SOULX_COMMIT" && echo "$SOULX_COMMIT" > SOULX_COMMIT && rm -rf .git

# exact versions resolved from the project's own Hugging Face Space requirements (torch 2.8 cu128, numpy 1.26)
COPY requirements.lock /tmp/requirements.lock
RUN pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r /tmp/requirements.lock

# word -> phoneme dictionary data for g2p_en (otherwise it downloads at first import)
RUN python -c "import nltk; [nltk.download(p, download_dir='/opt/nltk_data', quiet=True) for p in ('averaged_perceptron_tagger_eng', 'averaged_perceptron_tagger', 'cmudict')]" \
    && python -c "import g2p_en; print('g2p ok')"

# 5.53: audio judges for the quality system (WavLM speaker match and CLAP load through transformers, already here;
# Audiobox Aesthetics is CC-BY-4.0 and needs only these small extras; --no-deps keeps torch 2.8 as it is)
RUN pip install --no-deps audiobox_aesthetics==0.0.4 && pip install submitit "rich>=13.9.4" tqdm \
    && python -c "import audiobox_aesthetics.infer, transformers; print('judges ok')"

# 5.62: song judges. SongEval toolkit (CC BY-NC-SA 4.0, private use) with its 100 MB checkpoint, pinned; MuQ
# (code MIT, weights CC BY-NC 4.0, about 1.3 GB, downloaded at first use into HF_HOME). --no-deps keeps torch 2.8;
# MuQ's import of x_clip is answered by a stand-in in audio_judge.py.
ARG SONGEVAL_COMMIT=848fb2ff3a2a9d64dcb20d46f07238c28abd7add
RUN git clone https://github.com/ASLP-lab/SongEval.git /opt/songeval \
    && cd /opt/songeval && git checkout "$SONGEVAL_COMMIT" && rm -rf .git \
    && pip install --no-deps muq==0.1.0 easydict==1.15 \
    && python -c "import easydict, safetensors; print('song judge ok')"

# 5.65.0: Beat This! (beat and downbeat times; MIT, code and weights) and Inworld Voice Isolator (voice / the rest at
# 48 kHz; Apache-2.0, code and weights). Everything they need (torch, torchaudio, einops, rotary-embedding-torch, soxr,
# soundfile, safetensors, huggingface-hub) is in requirements.lock already; --no-deps keeps torch 2.8 as it is.
# Beat This! keeps its checkpoint (78 MB) on a university share, so it is fetched here and not at the first request;
# the isolator's 524 MB come from Hugging Face at first use, into HF_HOME.
RUN pip install --no-deps beat-this==1.1.0 inworld-voice-isolation==1.5.0 \
    && python -c "import beat_this.inference, inworld.voice_isolation as v; print('beats and isolator ok', v.__version__)" \
    && (python -c "from beat_this.inference import load_checkpoint; load_checkpoint('final0'); print('beat checkpoint cached')" \
        || echo "beat checkpoint not fetched now; it downloads at the first request")

COPY singer_api.py singer_job.py parody_map.py soulx_compat.py word_check.py vocal_shape.py audio_judge.py /app/
EXPOSE 8197
CMD ["python", "/app/singer_api.py"]
