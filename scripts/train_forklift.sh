#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo"
data=/mnt/data/EIC01/arena/dlc/26-12-17/preprocessed/20261217/container_unload_task
cache=/mnt/data/usr/yuanyh/cache/intact-forklift
output=/mnt/data/usr/yuanyh/runs/intact
run=intact-forklift-$(date +%Y%m%d-%H%M%S)
gpus=2
batch=128
workers=4
cache_workers=8
epochs=-1
steps=500000
save_steps=50000
max_episodes=0
smoke=()
while (($#)); do
  case "$1" in
    --data) data="${2:?missing data}"; shift 2 ;;
    --cache) cache="${2:?missing cache}"; shift 2 ;;
    --output) output="${2:?missing output}"; shift 2 ;;
    --run-name) run="${2:?missing run name}"; shift 2 ;;
    --gpus) gpus="${2:?missing GPUs}"; shift 2 ;;
    --batch) batch="${2:?missing per-GPU batch}"; shift 2 ;;
    --workers) workers="${2:?missing workers}"; shift 2 ;;
    --cache-workers) cache_workers="${2:?missing cache workers}"; shift 2 ;;
    --epochs) epochs="${2:?missing epochs}"; shift 2 ;;
    --steps) steps="${2:?missing steps}"; shift 2 ;;
    --save-steps) save_steps="${2:?missing checkpoint interval}"; shift 2 ;;
    --max-episodes) max_episodes="${2:?missing episode count}"; shift 2 ;;
    --smoke) smoke=(--smoke); shift ;;
    --help|-h) echo 'bash scripts/train_forklift.sh [--gpus 2] [--batch 128] [--epochs -1] [--steps 500000] [--save-steps 50000] [--smoke --max-episodes 4]'; exit 0 ;;
    *) echo "Unknown argument $1" >&2; exit 2 ;;
  esac
done
: "${MLFLOW_TRACKING_URI:?export MLFLOW_TRACKING_URI}"
: "${MLFLOW_EXPERIMENT_ID:?export MLFLOW_EXPERIMENT_ID}"
for number in "$gpus" "$batch" "$cache_workers" "$save_steps"; do
  [[ $number =~ ^[1-9][0-9]*$ ]] || { echo 'Expected positive integer' >&2; exit 2; }
done
[[ $epochs == -1 || $epochs =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid epochs' >&2; exit 2; }
[[ $steps == -1 || $steps =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid steps' >&2; exit 2; }
[[ $epochs != -1 || $steps != -1 ]] || { echo 'Expected a finite epochs or steps limit' >&2; exit 2; }
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
export NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0
export NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 NCCL_PROTO=LL
python -m forklift.prepare --data "$data" --cache "$cache" --workers "$cache_workers" --max-episodes "$max_episodes"
torchrun --standalone --nnodes=1 --nproc_per_node="$gpus" -m forklift.train --data "$data" --cache "$cache" --output "$output" --run-name "$run" --gpus "$gpus" --batch-size "$batch" --workers "$workers" --epochs "$epochs" --steps "$steps" --save-steps "$save_steps" --max-episodes "$max_episodes" "${smoke[@]}"
