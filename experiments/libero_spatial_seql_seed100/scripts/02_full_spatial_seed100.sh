#!/usr/bin/env bash
set -euo pipefail

CONDA_ROOT=/raid/semin/miniconda3
ENV_DIR="$CONDA_ROOT/envs/libero-paper"
PROJECT=/workspace/libero_reproduction
REPO="$PROJECT/source/LIBERO"
OUT=/semin/data/repro_outputs/libero_paper
exec > >(tee -a "$OUT/logs/spatial_bc_transformer_seql_seed100_terminal.log") 2>&1

source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate libero-paper
export CUDA_VISIBLE_DEVICES=3
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export MUJOCO_EGL_DEVICE_ID=0
export LIBERO_CONFIG_PATH="$PROJECT/config"
export LIBERO_PLAIN_LOG="$OUT/logs/spatial_bc_transformer_seql_seed100.log"
export LIBERO_BATCH_PROGRESS=0
export LIBERO_ROLLOUT_STEP_PROGRESS=1
export PYTHONUNBUFFERED=1
export GYM_DISABLE_NOTICES=1
export PYTHONWARNINGS="ignore::DeprecationWarning"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH="$PROJECT/tools:$REPO${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$ENV_DIR/lib/python3.8/site-packages/torch/lib:/usr/local/cuda/compat/lib"

mkdir -p "$OUT/full"
cd "$OUT/full"
python -u "$REPO/libero/lifelong/main.py" \
  seed=100 benchmark_name=LIBERO_SPATIAL lifelong=base policy=bc_transformer_policy \
  max_tasks=null train.n_epochs=50 train.max_batches=null train.batch_size=32 train.num_workers=0 \
  train.optimizer.kwargs.lr=1e-4 train.scheduler.kwargs.eta_min=1e-5 \
  eval.eval=true eval.n_eval=20 eval.eval_every=5 eval.max_steps=600 \
  eval.use_mp=true eval.num_procs=20 eval.num_workers=0 use_wandb=false
