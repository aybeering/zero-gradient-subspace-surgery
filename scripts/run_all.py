"""
[INPUT]: depends on src.paths, src.dual_lock, SHA256SUMS.txt, and scripts/01..06
[OUTPUT]: verifies artifact integrity, Dual-Lock algebraic invariants, headline paper metrics, and optionally re-executes the full 5-stage evaluation + figure pipeline from scratch
[POS]: unified CLI entry point for fast verification (--verify-only) and full end-to-end reproduction (--full)
[PROTOCOL]: Update this header on change, then check GEMINI.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dual_lock import verify_dual_lock_invariants  # noqa: E402
from src.paths import CKPT_DIR, FIGURES_DIR, RESULTS_DIR, SEEDS_807  # noqa: E402


def verify_checksums() -> None:
    """Validate SHA-256 hashes recorded in SHA256SUMS.txt."""
    manifest = REPO_ROOT / "SHA256SUMS.txt"
    if not manifest.exists():
        raise FileNotFoundError(f"Missing checksum manifest: {manifest}")
    checked = 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split("  ", 1)
        path = REPO_ROOT / rel
        if not path.exists():
            raise FileNotFoundError(f"Missing tracked artifact: {rel}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise AssertionError(f"SHA-256 mismatch on {rel}: expected {expected[:12]}, got {actual[:12]}")
        checked += 1
    print(f"[PASS] SHA-256 checksums verified ({checked} frozen files)")


def verify_weight_invariants() -> None:
    """Confirm exact 1,024-parameter rank-1 antisymmetric Dual-Lock geometry on all 3 seeds."""
    ed_npz = np.load(CKPT_DIR / "model_807_duallock_astra/edit_directions.npz")
    for s in SEEDS_807:
        orig_sd = torch.load(CKPT_DIR / f"model_807_original/seed{s}.pt", map_location="cpu", weights_only=True)
        edit_sd = torch.load(CKPT_DIR / f"model_807_duallock_astra/seed{s}.pt", map_location="cpu", weights_only=True)
        for k in orig_sd:
            if k == "correction.0.weight":
                continue
            diff = float((edit_sd[k] - orig_sd[k]).abs().max().item())
            assert diff == 0.0, f"Unexpected edit outside correction.0.weight in {k}: {diff}"
        audit = verify_dual_lock_invariants(
            orig_sd["correction.0.weight"],
            edit_sd["correction.0.weight"],
            ed_npz[f"{s}_basis"],
            ed_npz[f"{s}_p"],
        )
        assert audit["passed"], f"Dual-Lock invariant failed for seed {s}: {audit}"
        assert audit["active_rows"] == 8 and audit["nonzero_params"] == 1024, f"Unexpected sparsity: {audit}"
    print("[PASS] Dual-Lock exact invariants verified across all 3 seeds (8 rows, 1,024 params, rank-1 antisymmetric, orth<=1e-5)")


def verify_headline_numbers(results_dir: Path) -> None:
    """Assert headline numbers in the paper match JSON outputs within numerical tolerance."""
    dissect = json.loads((results_dir / "dissection_results.json").read_text(encoding="utf-8"))
    grad = json.loads((results_dir / "gradient_controls_results.json").read_text(encoding="utf-8"))
    lit_zs = json.loads((results_dir / "non_zinc_literature_blind.json").read_text(encoding="utf-8"))
    lit_nat = json.loads((results_dir / "lit_native_duallock.json").read_text(encoding="utf-8"))
    tr2430 = json.loads((results_dir / "transfer_2430_results.json").read_text(encoding="utf-8"))

    v = dissect["ablations"]["variants"]
    f500_orig = v["original"]["final_500"]
    f500_astra = v["astra_dual_lock"]["final_500"]
    t82_astra = v["astra_dual_lock"]["test_old"]
    tr_astra = v["astra_dual_lock"]["train"]

    g1 = grad["grad1_same1024_adam"]["partitions"]
    g3 = grad["grad3_gated_same1024_adam"]["partitions"]
    g4 = grad["grad4_replay_full_head_adam"]["partitions"]

    checks = [
        ("final_500 orig MAE", f500_orig["edit_mae"], 7.030, 0.002),
        ("final_500 Dual-Lock MAE", f500_astra["edit_mae"], 6.308, 0.002),
        ("final_500 Dual-Lock single delta", f500_astra["single"]["delta_mae"], 0.000, 1e-6),
        ("final_500 Dual-Lock multi MAE", f500_astra["multi"]["edit_mae"], 8.673, 0.002),
        ("test_old Dual-Lock MAE", t82_astra["edit_mae"], 2.595, 0.002),
        ("test_old well_le1 delta", t82_astra["well_le1"]["delta_mae"], 0.055, 0.002),
        ("train Dual-Lock MAE", tr_astra["edit_mae"], 0.625, 0.002),
        ("Grad-1 final_500 MAE", g1["final_500"]["edit_mae"], 6.097, 0.015),
        ("Grad-1 test_old well_le1 delta", g1["test_old"]["well_dmae"], 1.481, 0.03),
        ("Grad-3 final_500 single MAE", g3["final_500"]["single_mae"], 5.341, 0.002),
        ("Grad-3 test_old well_le1 delta", g3["test_old"]["well_dmae"], 0.285, 0.02),
        ("Grad-4 final_500 MAE", g4["final_500"]["edit_mae"], 5.837, 0.015),
        ("Lit523 zero-shot MAE", lit_zs["overall"]["astra_mae"], 7.673, 0.002),
        ("Lit523 zero-shot multi MAE", lit_zs["multi"]["astra_mae"], 8.581, 0.002),
        ("Lit523 zero-shot single delta", lit_zs["single"]["delta_mae"], 0.000, 1e-6),
        ("Lit523 native blind delta", lit_nat["eval_lit_blind"]["delta_mae"], -0.196, 0.005),
        ("2430-V1 test delta", tr2430["bamboo2430_V1_fresh"]["nominated_eval"]["test"]["all"]["delta_mae"], 0.060, 0.005),
        ("2430-V2 test delta", tr2430["bamboo2430_V2_warmStart"]["nominated_eval"]["test"]["all"]["delta_mae"], -0.011, 0.005),
    ]
    for name, actual, expected, tol in checks:
        if abs(actual - expected) > tol:
            raise AssertionError(f"Metric mismatch for {name}: got {actual:.6f}, expected {expected:.6f} +/- {tol}")
    print(f"[PASS] All {len(checks)} headline paper metrics verified against {results_dir.name}/")


def run_step(cmd: list[str]) -> None:
    print(f"\n>>> Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True, cwd=str(REPO_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify or fully reproduce all experiments and figures.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true", help="Fast mode: verify hashes, invariants, reference metrics, and regenerate figures.")
    mode.add_argument("--full", action="store_true", help="Full mode: re-run all 5 experiments from frozen checkpoints and regenerate all 4 figures.")
    parser.add_argument("--scratch-out", action="store_true", help="With --full, write regenerated outputs to a temp directory instead of overwriting results/.")
    parser.add_argument("--png", action="store_true", help="Also emit 300-dpi PNG previews alongside vector PDFs.")
    args = parser.parse_args()

    py = sys.executable
    verify_checksums()
    verify_weight_invariants()

    if args.full:
        out_ctx = tempfile.TemporaryDirectory(prefix="duallock_repro_") if args.scratch_out else None
        out_dir = Path(out_ctx.name) if out_ctx is not None else RESULTS_DIR
        fig_dir = (out_dir / "figures") if out_ctx is not None else FIGURES_DIR
        try:
            for script in [
                "scripts/01_dissect_wsp_mechanism.py",
                "scripts/02_benchmark_gradient_controls.py",
                "scripts/03_test_non_zinc_literature_blind.py",
                "scripts/04_test_lit_native_duallock.py",
                "scripts/05_probe_model_2430_transfer.py",
            ]:
                run_step([py, script, "--out-dir", str(out_dir)])
            verify_headline_numbers(out_dir)
            fig_cmd = [py, "scripts/06_generate_figures.py", "--results-dir", str(out_dir), "--figures-dir", str(fig_dir)]
            if args.png:
                fig_cmd.append("--png")
            run_step(fig_cmd)
            print("\n[SUCCESS] Full end-to-end reproduction completed and verified.")
        finally:
            if out_ctx is not None:
                out_ctx.cleanup()
    else:
        verify_headline_numbers(RESULTS_DIR)
        fig_cmd = [py, "scripts/06_generate_figures.py", "--results-dir", str(RESULTS_DIR), "--figures-dir", str(FIGURES_DIR)]
        if args.png:
            fig_cmd.append("--png")
        run_step(fig_cmd)
        print("\n[SUCCESS] Fast verification and vector figure regeneration completed.")


if __name__ == "__main__":
    main()
