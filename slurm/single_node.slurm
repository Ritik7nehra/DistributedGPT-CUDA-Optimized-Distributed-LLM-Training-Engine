#!/bin/bash
#SBATCH --job-name=distributed-gpt-1node
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err
set -euo pipefail
mkdir -p slurm_logs
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export NCCL_DEBUG=WARN
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
# STRATEGY=fsdp sbatch slurm/single_node.slurm   to run FSDP2 instead of DDP
STRATEGY=${STRATEGY:-ddp}
torchrun --standalone --nproc_per_node=4 distributed/${STRATEGY}_train.py \
  --data data/input.txt --config configs/distributed.yaml \
  --out-dir checkpoints_distributed/$SLURM_JOB_ID
