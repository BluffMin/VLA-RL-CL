# LIBERO 간단 재현: Spatial / BC-Transformer / SEQL / seed 100

## Summary

This experiment reproduces the official LIBERO NeurIPS 2023 sequential
fine-tuning baseline on LIBERO-Spatial.

| Metric | Result |
|---|---:|
| Mean success immediately after learning each task | 77.5% |
| Mean forward success AUC (`S_fwd`) | 74.4% |
| Final average success after all tasks | 5.0% |
| Mean forgetting (immediate minus final) | 72.5 percentage points |
| Total wall-clock time | 30:41:38 |

After all ten tasks, Tasks 1–9 had 0% success and Task 10 retained 50%.
This is the expected failure mode of unprotected sequential fine-tuning: each
task is learned well in isolation, but later updates overwrite earlier skills.

![Immediate and final success](results/success_immediate_vs_final.png)

![Success confusion matrix](results/success_confusion_matrix.png)

## Model and learning strategy

- Policy: official `BCTransformerPolicy` (about 5.4M parameters, 13.2 GFLOPs)
- Vision: non-pretrained ResNet encoder over agent-view and wrist RGB, 128×128
- Language: `bert-base-cased` task embedding
- Transformer: 4 layers, 6 heads, sequence length 10, dropout 0.1
- Action head: five-component GMM over seven-dimensional actions
- Continual strategy: `Sequential` / SEQL
- Supervision: behavior cloning from 50 demonstrations per task
- No replay, regularization, parameter isolation, distillation, or adapters

The same model is fine-tuned on Tasks 1 through 10. The optimizer and scheduler
are reinitialized at each task. The best current-task checkpoint selected by
rollout success becomes the initialization for the next task.

## Training and evaluation configuration

| Setting | Value |
|---|---|
| Benchmark | LIBERO-Spatial, official task order 0 |
| Seed | 100 |
| Epochs | 50 per task |
| Batch size | 32 |
| Optimizer | AdamW, weight decay 1e-4 |
| Learning rate | 1e-4 to 1e-5, cosine annealing |
| Gradient clipping | 100 |
| Evaluation interval | Every 5 epochs |
| Evaluation | 20 fixed-state rollouts per task |
| Maximum rollout length | 600 steps |
| Evaluation processes | 20 |

The exact resolved configuration is in [`config/config.json`](config/config.json).

## Environment

- Date: 2026-08-07 to 2026-08-08 UTC
- GPU: NVIDIA Tesla V100-DGXS-32GB, physical GPU 3 only
- NVIDIA driver: 535.230.02
- Host CUDA toolkit at archival time: 12.8
- PyTorch CUDA runtime: 11.3 (`+cu113`), loaded through its bundled libraries
- Conda environment: `libero-paper`
- Python: 3.8.13
- PyTorch: 1.11.0+cu113
- torchvision: 0.12.0+cu113
- robosuite: 1.4.0
- NumPy: 1.22.4
- tqdm: 4.70.0
- OpenCV: 4.6.0 headless variant
- Official LIBERO source commit: `8f1084e3132a39270c3a13ebe37270a43ece2a01`

The complete exported environment is [`environment.yml`](environment.yml).
Legacy compatibility changes are documented under [`patches/`](patches/): EGL
local-device handling, clean Gym/THOP warnings, and the minimal tqdm/plain-log
instrumentation.

## Results and provenance

- [`results/result.pt`](results/result.pt): official raw result dictionary
- [`results/summary.json`](results/summary.json): derived summary and matrices
- [`results/task_metrics.csv`](results/task_metrics.csv): tidy task-level metrics
- `results/task*_auc.log`: official per-task learning curves
- [`logs/plain_events.log`](logs/plain_events.log): plain event log without tqdm escapes
- [`results/SHA256SUMS.server.txt`](results/SHA256SUMS.server.txt): hashes for the raw
  result and ten server-resident checkpoints

The ten model checkpoints total approximately 207 MB and are intentionally not
committed to ordinary Git. At the time of archival they were retained on the
experiment server at:

```text
/semin/data/repro_outputs/libero_paper/full/experiments/
LIBERO_SPATIAL/Sequential/BCTransformerPolicy_seed100/run_004/
```

The public LIBERO-Spatial dataset is also excluded. It contained ten HDF5 files,
50 demonstrations per task, and was loaded from
`/semin/data/datasets/libero/original/libero_spatial`.

## Reproduction

The scripts preserve the exact server layout used for this run. Adapt the three
storage roots when running elsewhere: code under `/workspace`, datasets/results
under `/semin/data`, and the Conda installation under `/raid`.

```bash
bash scripts/00_setup_legacy_runtime.sh
bash scripts/01_smoke_test.sh
bash scripts/02_full_spatial_seed100.sh
```

Summarize and plot an official `result.pt`:

```bash
python scripts/summarize_results.py results/result.pt --output-dir results
python scripts/plot_results.py results/result.pt --output-dir results
```

Only seed 100 was run; no multi-seed uncertainty estimate is claimed.
