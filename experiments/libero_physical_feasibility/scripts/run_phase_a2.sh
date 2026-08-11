#!/usr/bin/env bash
set -euo pipefail

PROJECT=/workspace/VLA-RL-CL/experiments/libero_physical_feasibility
LIBERO=/workspace/libero_reproduction/source/LIBERO
CONDA_ROOT=/raid/semin/miniconda3
ENV_DIR="$CONDA_ROOT/envs/libero-paper"

source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate libero-paper
export CUDA_VISIBLE_DEVICES=""
export MUJOCO_GL=disable
export LIBERO_CONFIG_PATH=/workspace/libero_reproduction/config
export PYTHONPATH="$PROJECT/src:$LIBERO"
export LD_LIBRARY_PATH="$ENV_DIR/lib/python3.8/site-packages/torch/lib:/usr/local/cuda/compat/lib"
export GYM_DISABLE_NOTICES=1
export PYTHONWARNINGS="ignore::DeprecationWarning"
export PYTHONUNBUFFERED=1
python -u "$PROJECT/scripts/run_phase_a2.py" --config "$PROJECT/configs/phase_a2.json"
