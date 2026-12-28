# SPOT5 Satellite Acquisition Plan Optimisation under Uncertainty

Case study for **AI Decision Making (2026)**: completing the Mixed-Integer Linear Programming (MILP) model for the SPOT5 optical Earth observation satellite acquisition planning problem under weather ambiguity (imprecise cloud probabilities) and instrument failure risk.

## Repository Contents

- **`SPOT5_Acquisition_Plan_Report.pdf`** — Complete mathematical formulation (MILP constraints, decision rules under certainty/risk/ambiguity, benchmark verification, sensitivity analysis, and optimal acquisition schedules with Gantt timelines for `spotProba4` and `spotProba5`).
- **`spotProbaSolver.py`** — Complete SCIP / PySCIPOpt MILP solver supporting `meu` (Maximin Expected Utility / $\Gamma$-Maximin), `hurwicz` ($\alpha$-MEU), `maximax`, and `deterministic` decision rules.
- **`spot-CSwithpartialmodel.pdf`** — Case study specification.
- **`spotProbaPartial.py`** — Starter partial PySCIPOpt model.
- **`spotProba1.py` – `spotProba5.py`** — Benchmark and target datasets (3, 20, and 40 images).

## Quick Start

```bash
# Run all 7 benchmark verifications + spotProba4 & spotProba5 multi-rule analysis
uv run --with pyscipopt python3 spotProbaSolver.py

# Or with an existing Python environment containing pyscipopt
python3 spotProbaSolver.py
```

## Summary of Results

| Dataset | Uncertainty Regime | Recommended Rule | Optimal MEU | Selected (Mono / Stereo) | Memory |
| :--- | :--- | :--- | ---: | :---: | :---: |
| `spotProba1`–`3` (7 cases) | Certainty / Risk / Ambiguity | Deterministic / EU / MEU | Exact match (7/7) | — | — |
| `spotProba4` (20 images) | Pure cloud ambiguity | Lexicographic MEU | **333.000** | 14 (13M / 1S) | 150 / 150 |
| `spotProba5` (40 images) | Cloud ambiguity + Inst. 2 failure ($F_2 = 0.7$) | MEU ($\Gamma$-Maximin) | **553.646** | 27 (24M / 3S) | 300 / 300 |
