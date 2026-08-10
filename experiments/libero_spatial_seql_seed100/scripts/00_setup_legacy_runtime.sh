#!/usr/bin/env bash
set -euo pipefail

CONDA_ROOT=/raid/semin/miniconda3
ENV_DIR="$CONDA_ROOT/envs/libero-paper"
PRIVATE_MACROS="$ENV_DIR/lib/python3.8/site-packages/robosuite/macros_private.py"

source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate libero-paper
export LD_LIBRARY_PATH="$ENV_DIR/lib/python3.8/site-packages/torch/lib:/usr/local/cuda/compat/lib"
export GYM_DISABLE_NOTICES=1
export PYTHONWARNINGS="ignore::DeprecationWarning"

if [[ ! -f "$PRIVATE_MACROS" ]]; then
    python "$ENV_DIR/lib/python3.8/site-packages/robosuite/scripts/setup_macros.py"
fi

python -c 'import gym, robosuite, thop; print("legacy runtime setup: OK")'
