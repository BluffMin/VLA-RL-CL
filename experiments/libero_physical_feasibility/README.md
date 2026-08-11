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

Phase A-2 screens three box-like LIBERO-Object carriers with five paired initial
states. It conditionally runs action-recovery strategies only when a candidate
passes the preregistered friction-sensitivity gate:

```bash
bash experiments/libero_physical_feasibility/scripts/run_phase_a2.sh
```

Phase A-3 audits controller and gripper authority, then conditionally tests
friction × grip or a mass/inertia × motion fallback:

```bash
bash experiments/libero_physical_feasibility/scripts/run_phase_a3.sh
```

The runner deliberately sets `CUDA_VISIBLE_DEVICES=""` and disables rendering.
No specialist, domain-randomized, RL, or appearance experiment is started.

Current outcome: **NO-GO for sliding friction on the LIBERO-Spatial black-bowl
rim grasp**. See the generated `physical_feasibility_report.md` in the output
directory.

Archived results:

- [Full Phase A report](results/phase_a/physical_feasibility_report.md)
- [Contact validation CSV](results/phase_a/contact_validation.csv)
- [Scripted slip CSV](results/phase_a/scripted_slip.csv)
- [Slip curves](results/phase_a/scripted_slip_curves.png)
- [Machine-readable GO/NO-GO summary](results/phase_a/phase_a_summary.json)
