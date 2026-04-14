#
# Run https://github.com/Luce-Org/luce-megakernel in Docker to isolate dependencies
# and avoid conflicts with CUDA versions on a host system
#
# From this repository's root directory:
#
# # First, confirm a working nvidia container environment by running nvidia-smi
# # from a container and verify its output identifies the expected GPU(s).
# docker run --rm --gpus all nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04 nvidia-smi
#
# # Build the image (Warning: > 20GB)
# docker build . -t luce-megakernel
#
# # Cache the model
# hf download Qwen/Qwen3.5-0.8B
#
# # Run the image, mounting the huggingface cache directory into the container
# docker run --rm --gpus all -v ~/.cache/huggingface:/root/.cache/huggingface -e HF_HOME=/root/.cache/huggingface luce-megakernel:latest
#
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y \
    python3.12 \
    python3.12-dev \
    python3.12-venv \
    python3-pip \
    curl \
    git \
    pipx \
    && rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.12 1
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.12 1

WORKDIR /opt/luce-megakernel

RUN python3 -m venv /opt/luce-megakernel

RUN curl -sS https://bootstrap.pypa.io/get-pip.py | /opt/luce-megakernel/bin/python

RUN /opt/luce-megakernel/bin/pip install --upgrade pip setuptools transformers

RUN /opt/luce-megakernel/bin/pip install torch transformers --index-url https://download.pytorch.org/whl/cu128
RUN /opt/luce-megakernel/bin/pip install --verbose accelerate flash-linear-attention 
RUN /opt/luce-megakernel/bin/pip install --verbose causal-conv1d  --extra-index-url https://download.pytorch.org/whl/cu128

COPY . /opt/luce-megakernel/

RUN /opt/luce-megakernel/bin/pip install --no-build-isolation -e .

CMD ["/opt/luce-megakernel/bin/python", "final_bench.py"]
