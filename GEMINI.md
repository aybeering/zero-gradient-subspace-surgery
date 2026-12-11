# zero-gradient-subspace-surgery/
> L2 | Parent: ../GEMINI.md

Standalone reproducible repository for the arXiv preprint *Zero-Gradient Subspace Surgery for 3D Molecular Neural Networks: When Algebraic Weight Geometry Outperforms Chemical Priors*.

## Member List
- `README.md`: scientific overview, benchmark table, scope boundaries, quickstart, and citation.
- `LICENSE`: GNU GPL v2.0 or later (per upstream BAMBOO requirement).
- `THIRD_PARTY_NOTICES.md`: upstream BAMBOO attribution and scientific Python dependency licenses.
- `requirements.txt`: Python package dependencies (`torch`, `numpy`, `scipy`, `pandas`, `scikit-learn`, `rdkit`, `matplotlib`).
- `SHA256SUMS.txt`: cryptographic integrity manifest covering all 57 frozen checkpoint and data files.
- `src/paths.py`: canonical repository path constants and read-only loaders for 807 and 2,430 BAMBOO ensembles.
- `src/dual_lock.py`: standalone mathematical Dual-Lock subspace surgery operator and algebraic invariant auditor.
- `src/bamboo/`: six unmodified pure-PyTorch dual-state BAMBOO model modules (`bambooCore.py`, `bambooModel.py`, `complexCore.py`, `graphCore.py`, `nativeEncoder.py`, `responseModel.py`).
- `scripts/01_dissect_wsp_mechanism.py`: 9-way benchmark, 2x2 and naive ablations, spectral anatomy, 43-descriptor decoding, and V3/V4 subspace angles.
- `scripts/02_benchmark_gradient_controls.py`: supervised AdamW controls (`Grad-1` to `Grad-4`) versus Zero-Gradient Dual-Lock.
- `scripts/03_test_non_zinc_literature_blind.py`: zero-shot transfer of frozen ZINC-calibrated weights to 523 unseen literature molecules (Regime B).
- `scripts/04_test_lit_native_duallock.py`: scaffold-isolated 50/50 heterogeneous-literature replication (Regime C).
- `scripts/05_probe_model_2430_transfer.py`: 3x-scaled `2430-V1` fresh and `2430-V2` warmStart null-regime validation (Regime D).
- `scripts/06_generate_figures.py`: deterministic vector PDF figure generator (`fig1` to `fig4`).
- `scripts/run_all.py`: unified CLI for fast verification (`--verify-only`) and full end-to-end reproduction (`--full`).
- `checkpoints/`: frozen pretrained encoder and 3-seed model weights (`807` base, Astra Dual-Lock, V2–V4, `2430-V1/V2`).
- `data/`: `wsp_807_zinc/` evaluation tensors/splits/curves and `cohort_2430/` 2,430-molecule dual-state bundle.
- `results/`: reference verified JSON and CSV outputs matching all paper tables and figures.
- `figures/`: regenerated Type-42 vector PDF figures (`fig1` to `fig4`).
- `paper/`: synchronized LaTeX manuscript (`main.tex` and `references.bib`).

[PROTOCOL]: Update this header on change, then check GEMINI.md
