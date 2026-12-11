"""
[INPUT]: depends on frozen 807 original + Astra edited checkpoints and the 2,430 audited DFT bundle (specifically non-807, non-ZINC real electrolyte/fluorinated literature molecules)
[OUTPUT]: produces non_zinc_literature_blind.json evaluating cross-domain zero-shot transfer of the frozen ZINC-calibrated Astra edit onto unseen real electrolyte literature molecules
[POS]: standalone zero-shot non-ZINC literature transfer test (Stage 3, Regime B) under scripts/
[PROTOCOL]: Update this header on change, then check GEMINI.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats

import argparse

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.paths import (  # noqa: E402
    CKPT_DIR,
    COHORT_2430_DIR,
    RESULTS_DIR,
    SEEDS_807 as SEEDS,
    bambooCore as core2430,
    load_807_model,
    load_model_config,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate zero-shot transfer to 523 unseen literature molecules.")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Load 2,430 audited dataset + targets
    cfg = load_model_config()
    data = core2430.InputDataset(COHORT_2430_DIR / "data", cfg["group"], cfg["seeds_2430"][0])
    records = data.records
    labels = {}
    for part in ("train", "validation", "test"):
        for r in json.loads((COHORT_2430_DIR / f"targets/{part}.json").read_text()):
            labels[r["entityId"]] = float(r["targetKcalMol"])

    # Identify molecules completely outside old807 AND outside ZINC!
    # Check historicalExposure and sourceBatch fields
    sample_r = records[0]
    print("Sample record keys:", list(sample_r.keys()))
    batch_counts = {}
    for r in records:
        key = (r.get("sourceBatch", r.get("batch", "?")), str(r.get("historicalExposure", "")).split(":")[0])
        batch_counts[key] = batch_counts.get(key, 0) + 1
    print("2,430 breakdown by (batch, historicalExposure_prefix):")
    for k, v in sorted(batch_counts.items()):
        print(f"  {k}: {v}")

    # Select strictly unseen non-ZINC real electrolyte / fluorinated literature molecules
    # Exclude any record with historicalExposure starting with old807 or ZINC batch
    sel_idx = []
    for i, r in enumerate(records):
        b = str(r.get("sourceBatch", r.get("batch", "")))
        he = str(r.get("historicalExposure", ""))
        if he.startswith("old807:") or "ZINC" in b or "ZINC" in he:
            continue
        sel_idx.append(i)

    print(f"\nSelected strictly unseen non-807, non-ZINC literature/fluorinated molecules: n={len(sel_idx)}")
    y = np.array([labels[records[i]["entityId"]] for i in sel_idx], dtype=np.float64)
    batches = np.array([str(records[i].get("sourceBatch", records[i].get("batch", ""))) for i in sel_idx])
    raw_samples = [data.raw(i) for i in sel_idx]
    cc = np.array([int(np.asarray(s["contactHeavy"]).sum()) for s in raw_samples], dtype=np.int64)

    # Load frozen 807 Original + Astra checkpoints (ZERO retuning!)
    torch.set_num_threads(4)
    core807 = core2430
    ed_npz = np.load(CKPT_DIR / "model_807_duallock_astra/edit_directions.npz")

    orig_preds, astra_preds, scores, perp_fracs = [], [], [], []
    for s in SEEDS:
        orig_m, norm = load_807_model(s)
        orig_m.eval()
        astra_m, _ = load_807_model(s, weights_path=CKPT_DIR / f"model_807_duallock_astra/seed{s}.pt")
        astra_m.eval()

        enc = [core807.encodeSample(rs, norm) for rs in raw_samples]
        op, ap, cis = [], [], []
        cache = {}
        h = orig_m.correction[0].register_forward_hook(lambda _m, inp, _o: cache.__setitem__("ci", inp[0].detach().clone()))
        with torch.no_grad():
            for i0 in range(0, len(enc), 64):
                batch = core807.batchSamples(enc[i0 : i0 + 64], device="cpu")
                cache.clear()
                po, _ = orig_m(batch)
                pa, _ = astra_m(batch)
                op.append(po.numpy().astype(np.float64) * norm["energyStd"] + norm["energyMean"])
                ap.append(pa.numpy().astype(np.float64) * norm["energyStd"] + norm["energyMean"])
                cis.append(cache["ci"].numpy())
        h.remove()
        orig_preds.append(np.concatenate(op))
        astra_preds.append(np.concatenate(ap))
        ci = np.concatenate(cis, axis=0)
        z = ci[:, 256:320] - ci[:, 320:384]
        basis = ed_npz[f"{s}_basis"]
        p = ed_npz[f"{s}_p"]
        p = p / np.linalg.norm(p)
        z_perp = z - (z @ basis.T) @ basis
        perp_fracs.append(np.sum(z_perp ** 2, axis=1) / (np.sum(z ** 2, axis=1) + 1e-12))
        scores.append(z @ p)

    orig_ens = np.mean(orig_preds, axis=0)
    astra_ens = np.mean(astra_preds, axis=0)
    ens_score = np.mean(scores, axis=0)
    ens_perp = np.mean(perp_fracs, axis=0)

    def _stats(mask, label):
        if mask.sum() == 0:
            return None
        eo = np.abs(orig_ens[mask] - y[mask])
        ea = np.abs(astra_ens[mask] - y[mask])
        d = ea - eo
        rng = np.random.default_rng(20261127)
        idx = rng.integers(0, len(d), size=(5000, len(d)))
        ci_lo, ci_hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
        rho = float(stats.spearmanr(ens_score[mask], orig_ens[mask] - y[mask])[0]) if mask.sum() >= 5 and np.std(ens_score[mask]) > 1e-12 else None
        out = {
            "label": label,
            "n": int(mask.sum()),
            "orig_mae": float(eo.mean()),
            "astra_mae": float(ea.mean()),
            "delta_mae": float(d.mean()),
            "ci95": [float(ci_lo), float(ci_hi)],
            "orig_rmse": float(np.sqrt(np.mean((orig_ens[mask] - y[mask]) ** 2))),
            "astra_rmse": float(np.sqrt(np.mean((astra_ens[mask] - y[mask]) ** 2))),
            "orig_bias": float((orig_ens[mask] - y[mask]).mean()),
            "astra_bias": float((astra_ens[mask] - y[mask]).mean()),
            "mean_perp_frac": float(ens_perp[mask].mean()),
            "mean_s_ood": float(ens_score[mask].mean()),
            "score_vs_err_spearman": rho,
            "improved": int((d < -1e-9).sum()),
            "worsened": int((d > 1e-9).sum()),
            "max_abs_move": float(np.abs(astra_ens[mask] - orig_ens[mask]).max()),
        }
        print(
            f"  {label:30s} n={out['n']:3d} | MAE {out['orig_mae']:.3f}->{out['astra_mae']:.3f} ({out['delta_mae']:+.3f}, CI={[round(x,3) for x in out['ci95']]}) | "
            f"bias {out['orig_bias']:+.2f}->{out['astra_bias']:+.2f} | perp={out['mean_perp_frac']:.3f} | s_ood={out['mean_s_ood']:+.2f} | "
            f"rho={f'{rho:+.3f}' if rho is not None else '  n/a'} | imp/wor={out['improved']}/{out['worsened']}"
        )
        return out

    report = {
        "overall": _stats(np.ones(len(y), dtype=bool), "ALL_unseen_lit"),
        "single": _stats(cc <= 1, "ALL_unseen_lit_single"),
        "multi": _stats(cc >= 2, "ALL_unseen_lit_multi"),
        "by_batch": {},
    }
    for bname in sorted(set(batches)):
        bm = batches == bname
        report["by_batch"][bname] = {
            "all": _stats(bm, f"{bname}_all"),
            "single": _stats(bm & (cc <= 1), f"{bname}_single"),
            "multi": _stats(bm & (cc >= 2), f"{bname}_multi"),
        }

    out_path = args.out_dir / "non_zinc_literature_blind.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\nSaved:", out_path)


if __name__ == "__main__":
    main()
