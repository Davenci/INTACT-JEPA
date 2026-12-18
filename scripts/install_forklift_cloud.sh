#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo"
test -f rolling_cache/pyproject.toml
python -m pip install --timeout 60 --retries 3 torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install --timeout 60 --retries 3 -r requirements.txt av==16.1.0 mlflow-skinny==3.1.4
python -m pip install --no-deps --no-build-isolation --config-settings editable_mode=compat -e ./rolling_cache
python -m pip check
python - <<'PY'
import torch
if torch.__version__ != '2.7.1+cu128':
    raise RuntimeError(f'Expected torch 2.7.1+cu128, received {torch.__version__}')
for index in range(torch.cuda.device_count()):
    value = torch.ones((32, 32), device=f'cuda:{index}')
    assert (value @ value).sum().item() == 32768
    print(index, torch.cuda.get_device_name(index), 'CUDA computation PASS')
if not torch.cuda.device_count():
    raise RuntimeError('A CUDA GPU is required')
PY
