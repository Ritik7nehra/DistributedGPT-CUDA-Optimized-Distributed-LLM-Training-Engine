FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-dev build-essential git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/distributed-gpt

COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

COPY . .

# Fail the image build if the code does not import or the CPU tests fail
# (the multi-process tests are skipped here; scripts/gpu_verify.sh runs everything on a GPU host).
RUN python3 -m pytest -q -m "not slow"

CMD ["python3", "src/train.py", "--help"]
