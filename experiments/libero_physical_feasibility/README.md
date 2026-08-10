# LIBERO Physical-Adaptation Feasibility

CPU-first validation of whether controlled pad-object contact friction produces a
useful physical adaptation regime. This module is isolated from the completed
LIBERO baseline reproduction.

Phase A only:

```bash
bash experiments/libero_physical_feasibility/scripts/run_phase_a.sh
python experiments/libero_physical_feasibility/scripts/generate_report.py \
  --output-dir /semin/data/repro_outputs/libero_physical_feasibility/phase_a
```

The runner deliberately sets `CUDA_VISIBLE_DEVICES=""` and disables rendering.
No specialist, domain-randomized, RL, or appearance experiment is started.

Current outcome: **NO-GO for sliding friction on the LIBERO-Spatial black-bowl
rim grasp**. See the generated `physical_feasibility_report.md` in the output
directory.
