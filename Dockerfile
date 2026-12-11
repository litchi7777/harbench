# HARBench Artifact Docker Image
# For paper reproducibility
# Use CUDA 12.8 for Blackwell (sm_120) GPU support
FROM nvidia/cuda:12.8.0-base-ubuntu22.04

# Set working directory
WORKDIR /workspace

# Install system dependencies
RUN apt-get update && \
    apt-get -y upgrade && \
    apt-get install -y \
        curl \
        python3 \
        python3-distutils \
        python3-dev \
        git \
        build-essential \
    && curl https://bootstrap.pypa.io/get-pip.py -o get-pip.py \
    && python3 get-pip.py \
    && rm get-pip.py \
    && ln -sf $(which python3) /usr/bin/python \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first (for Docker layer caching)
COPY requirements.txt /workspace/

# Install Python dependencies
# Pin a stable cu128 build (Blackwell sm_120 is supported since torch 2.7).
# Do not use nightly: nightly wheels are rotated daily, so the build breaks
# whenever torch/torchvision nightlies drift out of sync.
RUN pip install --upgrade pip && \
    pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128 && \
    pip install -r requirements.txt

# Copy the artifact source code
COPY . /workspace/

# Set environment variables
ENV PYTHONPATH=/workspace:$PYTHONPATH
ENV PYTHONUNBUFFERED=1

# Default command: show help
CMD ["python", "finetune.py", "--help"]
