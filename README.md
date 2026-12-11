# Zero-Gradient Subspace Surgery for 3D Molecular Neural Networks

[![License: GPL v2+](https://img.shields.io/badge/License-GPL%20v2%2B-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](requirements.txt)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c.svg)](requirements.txt)

Official reproducible code, frozen checkpoints, evaluation tensor bundles, verified results, and figure-generation pipeline for:

> **Zero-Gradient Subspace Surgery for 3D Molecular Neural Networks: When Algebraic Weight Geometry Outperforms Chemical Priors**  
> Ziyang You (`youziyang24@mails.ucas.ac.cn`), University of Chinese Academy of Sciences, Beijing, China (December 2026)

---

## Key Finding

Modifying only **1,024 / 211,395 parameters per seed (0.484%)** inside a single fusion weight matrix of a 3-seed dual-state 3D molecular neural network (2D GNN + 3D BAMBOO encoder predicting $\mathrm{LiPF_6}$-anchored B3LYP-D3(BJ)/6-31+G(d) $\Delta\Delta E$ for organic battery electrolyte additives), without backpropagation or gradient optimizers, achieves a **−10.28% blind MAE reduction** on 500 scaffold-isolated out-of-distribution (OOD) ZINC molecules (`final_500`) with **strictly 0.000 kcal/mol perturbation** on all 355 single/zero-contact molecules and zero-shot cross-domain transfer to **523 unseen real electrolyte literature molecules**.

The intervention (**Dual-Lock Subspace Surgery**) intersects two purely algebraic constraints:

1. **Lock 1 (Architectural Kernel Gate):** Antisymmetric rank-1 update across paired contact-sum (`cols 256:320`) and contact-mean (`cols 320:384`) channels, driving
   $$\Delta h(x) = \alpha\, q\,\langle p,\, s(x) - \bar{d}(x)\rangle = \alpha\, q\,\langle p,\, (k - 1)\bar{d}(x)\rangle \equiv 0 \quad \forall\, k \le 1.$$
2. **Lock 2 (Label-Free SVD Training Complement):** Right singular vector $p \in \mathcal{V}_{\mathrm{train},95\%}^{\perp}$ orthogonal to the top 95%-norm singular subspace of multi-contact training representations (zero target labels used to construct $p$).

### Summary Benchmark Table (Verified End-to-End)

| Method | Edited Params | Labels Used | Train (644) | Train-M (138) | Test82 (82) | Well30 Δ | F500 All (500) | F500-S (355) | F500-M (145) | Lit523 All (523) | Lit523-M (347) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Original (807 base) | 0% | 0 | 0.543 | 0.431 | 2.626 | +0.000 | 7.030 | 5.341 | 11.165 | 7.947 | 8.993 |
| V2 (val hill-climb) | 34.2% | 81 | 1.135 | 1.059 | 2.812 | +0.563 | 8.636 | 6.243 | 14.495 | — | — |
| V3 (spectator, physics) | 3.0% | 0 | 0.634 | 0.557 | 2.621 | +0.059 | 7.085 | 5.368 | 11.289 | — | — |
| V4 (Round 41 dev) | multi | 414 | 2.173 | 2.224 | 3.192 | +1.086 | 6.001 | 5.504 | 7.218 | — | — |
| Naive const ($k \ge 2$) | scalar | 0† | 1.130 | 3.170 | 2.776 | +0.532 | 6.463 | **5.341** | 9.207 | — | — |
| Naive linear ($k - 1$) | scalar | 0† | 1.205 | 3.520 | 2.849 | +0.532 | 6.358 | **5.341** | 8.847 | — | — |
| Gate only (no SVD) | 0.484% | 0† | 0.942 | 2.290 | 2.759 | +0.253 | 6.340 | **5.341** | 8.784 | — | — |
| SVD only (no Gate) | 0.484% | 0† | 1.352 | **0.804** | 3.113 | +0.481 | 6.443 | 5.507 | 8.736 | — | — |
| **Dual-Lock (Astra)** | **0.484%** | **0†** | **0.625** | 0.812 | **2.595** | **+0.055** | **6.308** | **5.341** | **8.673** | **7.673** | **8.581** |
| Grad-1 (AdamW, same 1,024) | 0.484% | 311 | 2.276 | 2.671 | 3.250 | +1.481 | 6.097 | 5.217 | 8.253 | 7.349 | 7.901 |
| Grad-2 (AdamW, full head) | 13.7% | 311 | 2.081 | 2.587 | 3.417 | +1.551 | 5.775 | 5.316 | 6.897 | 7.120 | 7.675 |
| Grad-3 (AdamW + Gate) | 0.484% | 311 | 1.029 | 2.696 | 2.678 | +0.285 | 6.182 | 5.341 | 8.241 | 7.321 | 8.050 |
| Grad-4 (Replay oracle) | 13.7% | 955 | 0.430 | 0.491 | 2.668 | +0.351 | 5.837 | 5.193 | 7.414 | 7.302 | 7.989 |

All errors are 3-seed ensemble MAE in kcal/mol (exact match to Table 1 of the paper). `Well30 Δ` denotes MAE degradation on originally well-predicted molecules ($|e_0| \le 1.0$ kcal/mol in `test_old`). †Direction $p_s$ and dose selection use zero target energy labels.

---

## Repository Structure & Scope

This repository is **100% self-contained (~65 MB, no Git LFS required)** and contains everything needed to reproduce every metric, ablation, statistical test, and publication vector figure in the paper on a standard CPU laptop:

```text
zero-gradient-subspace-surgery/
├── src/
│   ├── paths.py                         # Single-source path resolver and frozen checkpoint loaders
│   ├── dual_lock.py                     # Standalone algebraic Dual-Lock operator & invariant verifier
│   └── bamboo/                          # Unmodified pure-PyTorch dual-state BAMBOO modules (GPL-2.0+)
├── scripts/
│   ├── 01_dissect_wsp_mechanism.py      # 9-way benchmark, 2x2+naive ablations, spectral anatomy, 43-descriptor decoding, V3/V4 angles
│   ├── 02_benchmark_gradient_controls.py# Supervised AdamW fine-tuning controls (Grad-1..4) vs Dual-Lock
│   ├── 03_test_non_zinc_literature_blind.py # Zero-shot transfer of frozen ZINC edit to 523 unseen literature molecules (Regime B)
│   ├── 04_test_lit_native_duallock.py   # Scaffold-isolated 50/50 heterogeneous-literature replication (Regime C)
│   ├── 05_probe_model_2430_transfer.py  # 3x-scaled 2430-V1 (fresh) & 2430-V2 (warmStart) null-regime validation (Regime D)
│   ├── 06_generate_figures.py           # Generates all 4 vector PDF figures (Type-42 fonts)
│   └── run_all.py                       # Unified CLI: fast verification (--verify-only) or full end-to-end rerun (--full)
├── checkpoints/                         # All frozen 3-seed checkpoints (807 base, Dual-Lock, V2–V4, 2430-V1/V2, encoder)
├── data/
│   ├── wsp_807_zinc/                    # Practice (1,139), sealed blind holdout (test_old 82 + final_500 500), splits, sweep curves
│   └── cohort_2430/                     # 2,430-molecule dual-state graph/xTB bundle & scaffold train/val/test targets
├── results/                             # Reference verified JSON/CSV outputs matching the paper
├── figures/                             # 4 publication vector PDF figures (fig1..fig4)
├── paper/                               # Synchronized arXiv LaTeX source (main.tex + references.bib)
├── SHA256SUMS.txt                       # SHA-256 checksums for all 57 frozen checkpoints & data files
├── LICENSE                              # GNU GPL v2.0 or later
└── THIRD_PARTY_NOTICES.md               # Upstream BAMBOO attribution & dependency licenses
```

### What Is Included vs. Intentionally Excluded
- **Included:** Pure-PyTorch dual-state model code, all frozen checkpoints evaluated in the paper, pre-encoded dual-state graph/geometry evaluation tensors, scrubbed deterministic split indices, all 5 dissection/control/transfer scripts, figure generation code, verified reference JSON/CSV outputs, and paper LaTeX sources.
- **Excluded:** Raw Gaussian DFT log files, HPC cluster job scripts, and the external sandbox harness used to run the live LLM agent session (all 21-pass edit artifacts and resulting frozen weights are included directly under `checkpoints/model_807_duallock_astra/` and `data/wsp_807_zinc/`).

---

## Quickstart & Reproducibility

### 1. Environment Setup

```bash
git clone https://github.com/aybeering/zero-gradient-subspace-surgery.git
cd zero-gradient-subspace-surgery
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Fast Verification (~10 seconds on CPU)

Verifies SHA-256 checksums of all 57 frozen files, audits exact rank-1 antisymmetric 1,024-parameter Dual-Lock invariants across all 3 seeds, asserts all 15 headline paper metrics against `results/`, and regenerates all 4 vector PDF figures:

```bash
python scripts/run_all.py --verify-only
```

### 3. Full End-to-End Reproduction from Frozen Checkpoints (~2–3 minutes on CPU)

Re-executes all 5 evaluation & gradient-control scripts from scratch into an isolated temporary directory (add `--scratch-out` to avoid touching `results/`, or omit it to regenerate `results/` in place), validates all headline numbers, and rebuilds all 4 vector PDF figures:

```bash
python scripts/run_all.py --full --scratch-out
```

Individual stages can also be executed directly:

```bash
python scripts/01_dissect_wsp_mechanism.py
python scripts/02_benchmark_gradient_controls.py
python scripts/03_test_non_zinc_literature_blind.py
python scripts/04_test_lit_native_duallock.py
python scripts/05_probe_model_2430_transfer.py
python scripts/06_generate_figures.py --png
```

---

## License & Third-Party Attribution

This repository is licensed under the **GNU General Public License v2.0 or later (`GPL-2.0-or-later`)** to remain compliant with upstream **BAMBOO** (ByteDance AI Molecular Booster, `GPL-2.0-or-later`). See [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for details.

## Citation

```bibtex
@article{you2026subspacesurgery,
  title   = {Zero-Gradient Subspace Surgery for 3D Molecular Neural Networks:
             When Algebraic Weight Geometry Outperforms Chemical Priors},
  author  = {You, Ziyang},
  journal = {arXiv preprint},
  year    = {2026},
  url     = {https://github.com/aybeering/zero-gradient-subspace-surgery}
}
```
