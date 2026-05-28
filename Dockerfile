# Optional Docker image. Native install is recommended (see README); this exists
# as a fallback (e.g. hermetic CI). Build is large and slow — it installs the full
# CUDA 13 PyTorch + NeMo stack.
#
#   docker build -t nemotron-asr-server .
#   docker run --gpus all -p 8080:8080 \
#     -v "$HOME/.cache/huggingface:/root/.cache/huggingface" nemotron-asr-server
FROM nvidia/cuda:13.0.0-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/root/.cache/huggingface \
    NEMOTRON_ASR_HOST=0.0.0.0 \
    NEMOTRON_ASR_PORT=8080 \
    NEMOTRON_ASR_PROFILE=ultra_low_80ms

# System deps: python + audio decoders (libsndfile, ffmpeg) + build basics for NeMo.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-dev \
        ffmpeg libsndfile1 git build-essential \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3 /usr/local/bin/python

WORKDIR /app
COPY . /app

# Server deps, then the CUDA 13 GPU stack, then NeMo (ASR).
RUN pip install --upgrade pip \
    && pip install -e . \
    && pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu13 \
    && pip install Cython packaging \
    && pip install "nemo-toolkit[asr]"

EXPOSE 8080
ENTRYPOINT ["nemotron-asr-server"]
