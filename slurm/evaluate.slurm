#!/bin/bash
#SBATCH --job-name=optiagent-eval
#SBATCH --partition=ailab-p
#SBATCH --account=ailab-p-ehazan
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Serve one model, then score it on the dev questions with and without thinking.
# From the repo folder: sbatch slurm/evaluate.slurm Qwen/Qwen3-8B [number of questions]
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
MODEL=$1
LIMIT=${2:-200}
NAME=$(basename "$MODEL")-$LIMIT
PORT=$((20000 + SLURM_JOB_ID % 20000))

export HF_HOME=/scratch/gpfs/EHAZAN/$USER/hf HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export VLLM_CACHE_ROOT=/scratch/gpfs/EHAZAN/$USER/cache/vllm
VLLM=/scratch/gpfs/EHAZAN/$USER/honeypots/env/bin/vllm     # only used, never changed

$VLLM serve "$MODEL" --host 127.0.0.1 --port $PORT --max-model-len 32768 --seed 0 > logs/server-$SLURM_JOB_ID.log 2>&1 &
SERVER=$!
trap 'kill $SERVER' EXIT
until curl -sf http://127.0.0.1:$PORT/health; do
    kill -0 $SERVER || { tail -30 logs/server-$SLURM_JOB_ID.log; exit 1; }
    sleep 3
done

for MODE in "" --thinking; do
    .venv/bin/python scripts/evaluate.py --model "$MODEL" --url http://127.0.0.1:$PORT \
        --limit $LIMIT $MODE --out results/$NAME$MODE
done
