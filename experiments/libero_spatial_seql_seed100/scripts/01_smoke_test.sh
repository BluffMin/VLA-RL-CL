#!/usr/bin/env bash
set -euo pipefail

CONDA_ROOT=/raid/semin/miniconda3
ENV_DIR="$CONDA_ROOT/envs/libero-paper"
PROJECT=/workspace/libero_reproduction
REPO="$PROJECT/source/LIBERO"
OUT=/semin/data/repro_outputs/libero_paper
exec > >(tee -a "$OUT/logs/smoke_terminal.log") 2>&1

source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate libero-paper
export CUDA_VISIBLE_DEVICES=3
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export MUJOCO_EGL_DEVICE_ID=0
export LIBERO_CONFIG_PATH="$PROJECT/config"
export LIBERO_PLAIN_LOG="$OUT/logs/smoke_plain.log"
export LIBERO_BATCH_PROGRESS=1
export PYTHONUNBUFFERED=1
export GYM_DISABLE_NOTICES=1
export PYTHONWARNINGS="ignore::DeprecationWarning"
export PYTHONPATH="$PROJECT/tools:$REPO${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$ENV_DIR/lib/python3.8/site-packages/torch/lib:/usr/local/cuda/compat/lib"

mkdir -p "$OUT/smoke"
cd "$OUT/smoke"
python -u "$REPO/libero/lifelong/main.py" \
  seed=100 benchmark_name=LIBERO_SPATIAL lifelong=base policy=bc_transformer_policy \
  max_tasks=1 train.n_epochs=1 train.max_batches=2 train.num_workers=0 \
  eval.n_eval=2 eval.eval_every=1 eval.max_steps=20 eval.use_mp=true eval.num_procs=2 eval.num_workers=0 \
  use_wandb=false
