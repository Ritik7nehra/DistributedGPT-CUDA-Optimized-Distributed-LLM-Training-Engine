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

# Fail the image build if the code does not import or the fast CPU tests fail. Tests that start
# several processes and depend on timing (DDP/FSDP equivalence, fault injection, the RL loop,
# the quick benchmark runs) are marked `slow` and skipped here; CI and scripts/gpu_verify.sh run them.
RUN python3 -m pytest -q -m "not slow"

CMD ["python3", "src/train.py", "--help"]
