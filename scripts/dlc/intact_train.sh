#!/usr/bin/env bash
set -euo pipefail
agent=/home/yyh/project/aliyun/aliyun_agent
repo=/mnt/data/usr/yuanyh/codes/runs/intact-forklift-20261217-v2/code
image=plane-gs-registry-vpc.cn-shanghai.cr.aliyuncs.com/eic01/vla:intact
label=intact-forklift
gpus=2
batch=128
epochs=-1
steps=500000
save_steps=50000
flags=()
while (($#)); do
  case "$1" in
    --preview|--dry-run) flags=(); shift ;;
    --submit|--yes) flags=(--yes); shift ;;
    --label) label="${2:?missing label}"; shift 2 ;;
    --gpus) gpus="${2:?missing GPU count}"; shift 2 ;;
    --batch) batch="${2:?missing batch}"; shift 2 ;;
    --epochs) epochs="${2:?missing epochs}"; shift 2 ;;
    --steps) steps="${2:?missing steps}"; shift 2 ;;
    --save-steps) save_steps="${2:?missing checkpoint interval}"; shift 2 ;;
    --image) image="${2:?missing image}"; shift 2 ;;
    --help|-h) echo 'bash intact_train.sh [--preview|--submit] [--gpus 2] [--batch 128] [--epochs -1] [--steps 500000] [--save-steps 50000] [--image IMAGE]'; exit 0 ;;
    *) echo "Unknown argument $1" >&2; exit 2 ;;
  esac
done
[[ $label =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] || { echo 'Invalid label' >&2; exit 2; }
for number in "$gpus" "$batch" "$save_steps"; do
  [[ $number =~ ^[1-9][0-9]*$ ]] || { echo 'Expected positive integer' >&2; exit 2; }
done
[[ $epochs == -1 || $epochs =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid epochs' >&2; exit 2; }
[[ $epochs != -1 || $steps != -1 ]] || { echo 'Expected a finite epochs or steps limit' >&2; exit 2; }
[[ $steps == -1 || $steps =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid steps' >&2; exit 2; }
run=$label-$(date +%Y%m%d-%H%M%S)
cmd=$(mktemp)
trap 'rm -f -- "$cmd"' EXIT
cat > "$cmd" <<EOF
set -euo pipefail
cd $repo
export PYTHONPATH="\$PWD/rolling_cache\${PYTHONPATH:+:\$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export MLFLOW_TRACKING_URI=https://mlflow.seer-robotics.cn
export MLFLOW_EXPERIMENT_ID=11
export OUTPUT_DIR=/mnt/data/usr/yuanyh/runs/intact
export NCCL_IB_DISABLE=1
bash scripts/train_forklift.sh --output "\$OUTPUT_DIR" --run-name '$run' --gpus '$gpus' --batch '$batch' --epochs '$epochs' --steps '$steps' --save-steps '$save_steps'
EOF
python_bin="${PAI_PYTHON:-$agent/.venv/bin/python}"
PYTHONPATH="$agent/src${PYTHONPATH:+:$PYTHONPATH}" "$python_bin" - "$run" "$cmd" "$image" "$gpus" "$batch" "$epochs" "$steps" "$save_steps" "${flags[@]}" <<'PY'
import os
from pathlib import Path
import shlex
import sys

from aliyun_agent.cli import main

run, command_file, image, gpus, batch, epochs, steps, save_steps, *flags = sys.argv[1:]
command_path = Path(command_file)
command = command_path.read_text()
command_path.write_text("exec /bin/bash -c " + shlex.quote(command) + "\n")
argv = [
    "dlc", "create", "--project", "opendm", "--name", run,
    "--description", f"INTACT / RGB8 action7 K1 / {gpus} GPUs / batch per GPU {batch} / epochs {epochs} / steps {steps} / checkpoint every {save_steps} steps",
    "--cmd-file", command_file, "--image", image, "--gpus", gpus,
    "--per-gpu-cpu", "8", "--per-gpu-mem", "48",
    "--shm", f"{48 * int(gpus)}Gi", "--priority", "9", *flags,
]
keys = ("MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD")
missing = [key for key in keys if not os.environ.get(key)]
if missing and "--yes" in flags:
    raise SystemExit("Set environment variables before submission: " + ", ".join(missing))
if "--yes" in flags:
    for key in keys:
        argv.extend(("--env", key + "=" + os.environ[key]))
if missing:
    print("Preview has no MLflow authentication. Set these environment variables before submission: " + ", ".join(missing))
raise SystemExit(main(argv))
PY
