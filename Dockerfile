# EAC: Edit-Aligned Capacity Curves — Reproducible Environment
# Build: docker build -t eac-kv .
# Run:   docker run --gpus all -v /path/to/data:/data -v $(pwd)/results:/results eac-kv

FROM pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime

WORKDIR /workspace

# System dependencies
RUN apt-get update && apt-get install -y \
    git \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies (pinned versions)
RUN pip install --no-cache-dir \
    transformers==4.47.1 \
    datasets==3.2.0 \
    numpy==1.26.4 \
    scipy==1.14.1 \
    matplotlib==3.9.3 \
    scienceplots==2.1.1 \
    pyarrow==18.1.0 \
    tqdm==4.67.1 \
    accelerate==1.2.1 \
    safetensors==0.4.5

# Copy source code
COPY src/ ./src/
COPY experiments/ ./experiments/
COPY scripts/ ./scripts/
COPY pyproject.toml .
COPY setup.py .
COPY README.md .

# Install the eac package
RUN pip install -e . --no-deps

# Set environment
ENV DATA_DIR=/data
ENV RESULT_DIR=/workspace/results
ENV HF_HUB_OFFLINE=0

RUN mkdir -p /workspace/results

ENTRYPOINT ["bash"]
