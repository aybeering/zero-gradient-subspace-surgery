"""
[INPUT]: depends on outputs/bambooDeltaDelta2430V1/bundle/, outputs/bambooDeltaDelta2430V1/serverCompleted/, and outputs/bambooTrainingComparisonV2/warmStart/
[OUTPUT]: produces transfer_2430_results.json quantifying contact-count error geometry, 95% spectral complement ratios, and strict zero-leakage Astra Dual-Lock replication on both 2430-V1 and 2430-V2-warmStart ensembles
[POS]: standalone 3x-scaled 2,430-molecule null-regime validation (Stage 5, Regime D) under scripts/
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
    BambooCoordinationModel,
    CKPT_DIR,
    COHORT_2430_DIR,
    RESULTS_DIR,
    SEEDS_2430,
    bambooCore as core,
    load_model_config,
    load_pretrained_encoder,
)


def load_2430_dataset():
    """Load the frozen 2,430 dataset, split indices, and all 3 partition targets (train/val/test)."""
    cfg = load_model_config()
    official = load_pretrained_encoder()
    data = core.InputDataset(COHORT_2430_DIR / "data", cfg["group"], cfg["seeds_2430"][0])
    records = data.records
    n = len(records)

    labels = np.full(n, np.nan, dtype=np.float64)
    for part in ("train", "validation", "test"):
        trows = json.loads((COHORT_2430_DIR / f"targets/{part}.json").read_text())
        val_map = {r["entityId"]: float(r["targetKcalMol"]) for r in trows}
        for i, r in enumerate(records):
            if r["partitions"]["scaffold"] == part:
                labels[i] = val_map[r["entityId"]]
    assert np.isfinite(labels).all()

    parts = np.array([r["partitions"]["scaffold"] for r in records])
    batches = np.array([r.get("sourceBatch", r.get("batch", "unknown")) for r in records])
    cc = np.array([int(np.asarray(data.raw(i)["contactHeavy"]).sum()) for i in range(n)], dtype=np.int64)
    return cfg, official, data, records, labels, parts, batches, cc


def run_ensemble_cache(cfg, official, data, ckpt_root: Path):
    """Forward-pass a 3-seed 2,430 ensemble and cache graph_base, correction_input, correction_hidden, predictions."""
    n = len(data.records)
    models, norms = {}, {}
    graph_base, corr_input, corr_hidden_pre, corr_delta, preds = {}, {}, {}, {}, {}

    for seed in SEEDS_2430:
        norm = json.loads((ckpt_root / f"seed{seed}/normalizer.json").read_text())
        sd = torch.load(ckpt_root / f"seed{seed}/best.pt", map_location="cpu", weights_only=True)
        m = BambooCoordinationModel(cfg["model"], cfg["group"], seed, official)
        m.load_state_dict(sd)
        m.eval()
        models[seed] = m
        norms[seed] = norm

        enc = [core.encodeSample(data.raw(i), norm) for i in range(n)]
        bs, cis, chs, cds, ps = [], [], [], [], []
        cache = {}
        def _hook_c0(_m, inp, o):
            cache["ci"] = inp[0].detach().clone()
            cache["hpre"] = o.detach().clone()

        h1 = m.graph.register_forward_hook(lambda _m, _i, o: cache.__setitem__("base", o[0].detach().clone()))
        h2 = m.correction[0].register_forward_hook(_hook_c0)
        h3 = m.correction.register_forward_hook(lambda _m, _i, o: cache.__setitem__("cd", o.squeeze(-1).detach().clone()))
        with torch.no_grad():
            for i0 in range(0, n, 64):
                batch = core.batchSamples(enc[i0 : i0 + 64], device="cpu")
                cache.clear()
                pred_norm, _ = m(batch)
                bs.append(cache["base"].numpy())
                cis.append(cache["ci"].numpy())
                chs.append(cache["hpre"].numpy())
                cds.append(cache["cd"].numpy())
                ps.append(pred_norm.numpy().astype(np.float64) * norm["energyStd"] + norm["energyMean"])
        h1.remove()
        h2.remove()
        h3.remove()

        graph_base[seed] = np.concatenate(bs, axis=0)
        corr_input[seed] = np.concatenate(cis, axis=0)
        corr_hidden_pre[seed] = np.concatenate(chs, axis=0)
        corr_delta[seed] = np.concatenate(cds, axis=0)
        preds[seed] = np.concatenate(ps, axis=0)

    return {
        "models": models,
        "norms": norms,
        "graph_base": graph_base,
        "corr_input": corr_input,
        "corr_hidden_pre": corr_hidden_pre,
        "corr_delta": corr_delta,
        "preds": preds,
    }


def eval_with_delta_w(cache, delta_w_by_seed) -> np.ndarray:
    """Exact forward through correction head with custom delta_W on correction.0.weight."""
    seed_preds = []
    with torch.no_grad():
        for s in SEEDS_2430:
            m = cache["models"][s]
            ow = m.correction[0].weight.detach().clone()
            m.correction[0].weight.copy_(ow + delta_w_by_seed[s])
            ci_t = torch.from_numpy(cache["corr_input"][s]).float()
            cd = m.correction(ci_t).squeeze(-1).numpy().astype(np.float64)
            m.correction[0].weight.copy_(ow)
            p = (cache["graph_base"][s].astype(np.float64) + cd) * cache["norms"][s]["energyStd"] + cache["norms"][s]["energyMean"]
            seed_preds.append(p)
    return np.mean(seed_preds, axis=0)


def summarize_split(pred, orig, y, cc, mask) -> dict:
    p, o, t, c = pred[mask], orig[mask], y[mask], cc[mask]
    eo, ep = np.abs(o - t), np.abs(p - t)
    d = ep - eo
    rng = np.random.default_rng(20261127)
    idx = rng.integers(0, len(d), size=(5000, len(d)))
    ci_lo, ci_hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])

    def _s(sm):
        if sm.sum() == 0:
            return None
        return {
            "n": int(sm.sum()),
            "orig_mae": float(eo[sm].mean()),
            "edit_mae": float(ep[sm].mean()),
            "delta_mae": float(d[sm].mean()),
            "orig_bias": float((o[sm] - t[sm]).mean()),
            "edit_bias": float((p[sm] - t[sm]).mean()),
            "orig_rmse": float(np.sqrt(np.mean((o[sm] - t[sm]) ** 2))),
            "edit_rmse": float(np.sqrt(np.mean((p[sm] - t[sm]) ** 2))),
            "mean_move": float((p[sm] - o[sm]).mean()),
            "max_abs_move": float(np.abs(p[sm] - o[sm]).max()),
            "improved": int((d[sm] < -1e-9).sum()),
            "worsened": int((d[sm] > 1e-9).sum()),
        }

    return {
        "all": _s(np.ones(len(t), dtype=bool)),
        "single": _s(c <= 1),
        "multi": _s(c >= 2),
        "ci95_all": [float(ci_lo), float(ci_hi)],
    }


def run_astra_recipe_on_2430(model_name: str, cfg, official, data, labels, parts, batches, cc, ckpt_root: Path) -> dict:
    """Diagnose error geometry + run strict zero-leakage Astra Dual-Lock recipe (train+val only -> one-shot test)."""
    cache = run_ensemble_cache(cfg, official, data, ckpt_root)
    orig_ens = np.mean([cache["preds"][s] for s in SEEDS_2430], axis=0)
    signed_err = orig_ens - labels

    tr_m = parts == "train"
    va_m = parts == "validation"
    te_m = parts == "test"

    # 1. Baseline diagnostic by partition and contact count
    baseline = {
        pname: summarize_split(orig_ens, orig_ens, labels, cc, pm)
        for pname, pm in [("train", tr_m), ("validation", va_m), ("test", te_m)]
    }

    # Check bias by batch & contact count on validation and test
    by_batch = {}
    for pname, pm in [("validation", va_m), ("test", te_m)]:
        by_batch[pname] = {}
        for bname in sorted(set(batches[pm])):
            bm = pm & (batches == bname)
            for grp, gm in [("single", bm & (cc <= 1)), ("multi", bm & (cc >= 2))]:
                if gm.sum() == 0:
                    continue
                by_batch[pname][f"{bname}__{grp}"] = {
                    "n": int(gm.sum()),
                    "mae": float(np.abs(signed_err[gm]).mean()),
                    "bias": float(signed_err[gm].mean()),
                }

    # 2. Construct exact Astra Dual-Lock direction p (train SVD 95% -> unlabeled val multi mean complement)
    tr_multi = tr_m & (cc >= 2)
    va_multi = va_m & (cc >= 2)
    te_multi = te_m & (cc >= 2)

    # Direction of shift determined from validation multi-contact mean bias (zero test leakage!)
    va_multi_bias = float(signed_err[va_multi].mean())
    push_sign = -1.0 if va_multi_bias >= 0 else 1.0  # -1 pushes predictions downward if overestimated

    spectral = {}
    unit_dw_target = {}
    unit_dw_randoms = [{} for _ in range(5)]
    per_seed_scores = {}

    rng = np.random.default_rng(20261127)
    for s in SEEDS_2430:
        ci = cache["corr_input"][s]
        z = ci[:, 256:320] - ci[:, 320:384]  # (N, 64)
        z_tr = z[tr_multi]
        _u, sv, vt = np.linalg.svd(z_tr, full_matrices=False)
        cum = np.cumsum(sv ** 2) / np.sum(sv ** 2)
        rank95 = int(np.searchsorted(cum, 0.95) + 1)
        basis = vt[:rank95]  # (rank95, 64)

        def _perp_stats(mask):
            zm = z[mask]
            zin = (zm @ basis.T) @ basis
            zp = zm - zin
            return float(np.mean(np.sum(zp ** 2, axis=1) / (np.sum(zm ** 2, axis=1) + 1e-12)))

        # Project unlabeled validation multi-contact mean z onto orthogonal complement
        z_va_mean = z[va_multi].mean(axis=0)
        p_raw = z_va_mean - (z_va_mean @ basis.T) @ basis
        p_vec = p_raw / (np.linalg.norm(p_raw) + 1e-12)
        scores = z @ p_vec
        per_seed_scores[s] = scores

        # Select 4 positive-readout + 4 negative-readout hidden units by Astra's exact rule:
        # |ln_gamma * w_out| * positive_activation_rate_in_train
        m = cache["models"][s]
        ln_w = m.correction[2].weight.detach().numpy()  # (64,)
        out_w = m.correction[3].weight.detach().numpy().squeeze(0)  # (64,)
        eff_readout = ln_w * out_w
        pos_rate = (cache["corr_hidden_pre"][s][tr_m] > 0).mean(axis=0)
        importance = np.abs(eff_readout) * pos_rate
        pos_idx = np.argsort(np.where(eff_readout > 0, importance, -1.0))[::-1][:4]
        neg_idx = np.argsort(np.where(eff_readout < 0, importance, -1.0))[::-1][:4]
        chosen = np.concatenate([pos_idx, neg_idx])

        q_vec = np.zeros(64, dtype=np.float64)
        for idx in chosen:
            # To shift predicted energy in direction push_sign when score > 0:
            # delta_h[idx] * eff_readout[idx] should have sign = push_sign
            q_vec[idx] = push_sign * np.sign(eff_readout[idx])
        q_vec = q_vec / (np.linalg.norm(q_vec) + 1e-12)

        # Unit dose calibrated exactly like Astra: ||W_diff @ z_va_mean|| / median(score_va_multi)
        ow = m.correction[0].weight.detach().numpy()
        w_diff = ow[:, 256:320] - ow[:, 320:384]
        native_norm = float(np.linalg.norm(w_diff @ z_va_mean))
        med_score = float(np.median(np.abs(scores[va_multi]))) + 1e-12
        unit_dose = native_norm / med_score

        def _build_dw(dir_vec):
            dw = np.zeros_like(ow, dtype=np.float32)
            upd = (unit_dose * np.outer(q_vec, dir_vec)).astype(np.float32)
            dw[:, 256:320] = upd
            dw[:, 320:384] = -upd
            return torch.from_numpy(dw)

        unit_dw_target[s] = _build_dw(p_vec)
        for ri in range(5):
            r = rng.standard_normal(64)
            r = r - (r @ basis.T) @ basis
            r = r / (np.linalg.norm(r) + 1e-12)
            unit_dw_randoms[ri][s] = _build_dw(r)

        spectral[str(s)] = {
            "train_multi_n": int(tr_multi.sum()),
            "rank95": rank95,
            "perp_frac_train": _perp_stats(tr_multi),
            "perp_frac_val": _perp_stats(va_multi),
            "perp_frac_test": _perp_stats(te_multi),
            "val_score_vs_err_spearman": float(stats.spearmanr(scores[va_multi], signed_err[va_multi])[0]),
            "test_score_vs_err_spearman": float(stats.spearmanr(scores[te_multi], signed_err[te_multi])[0]),
            "unit_dose": unit_dose,
        }

    ens_score = np.mean([per_seed_scores[s] for s in SEEDS_2430], axis=0)
    val_rho, val_p = stats.spearmanr(ens_score[va_multi], signed_err[va_multi])
    test_rho, test_p = stats.spearmanr(ens_score[te_multi], signed_err[te_multi])

    # 3. Fixed dose grid on validation ONLY (Astra's exact protocol: -1, 0.5, 1, 2, 4)
    doses = [-1.0, 0.5, 1.0, 2.0, 4.0]
    dose_rows = []
    for d in doses:
        pred = eval_with_delta_w(cache, {s: d * unit_dw_target[s] for s in SEEDS_2430})
        vs = summarize_split(pred, orig_ens, labels, cc, va_m)
        dose_rows.append({
            "dose": d,
            "val_all_delta_mae": vs["all"]["delta_mae"],
            "val_multi_delta_mae": vs["multi"]["delta_mae"],
            "val_multi_median_move": float(np.median(pred[va_multi] - orig_ens[va_multi])),
            "val_single_max_move": vs["single"]["max_abs_move"],
            "val_rmse": vs["all"]["edit_rmse"],
        })

    # Nominate positive dose closest to -0.5 * va_multi_bias (label-magnitude half-bias rule)
    target_shift = -0.5 * va_multi_bias
    pos_rows = [r for r in dose_rows if r["dose"] > 0]
    nom_row = min(pos_rows, key=lambda r: abs(r["val_multi_median_move"] - target_shift))
    nom_dose = nom_row["dose"]

    # Controls at nominated dose on validation
    rev_pred = eval_with_delta_w(cache, {s: -nom_dose * unit_dw_target[s] for s in SEEDS_2430})
    rand_deltas = []
    for ri in range(5):
        rp = eval_with_delta_w(cache, {s: nom_dose * unit_dw_randoms[ri][s] for s in SEEDS_2430})
        rand_deltas.append(summarize_split(rp, orig_ens, labels, cc, va_m)["all"]["delta_mae"])

    # One-shot evaluation of nominated dose on train, validation, AND untouched test (243)!
    nom_pred = eval_with_delta_w(cache, {s: nom_dose * unit_dw_target[s] for s in SEEDS_2430})
    eval_nom = {
        pname: summarize_split(nom_pred, orig_ens, labels, cc, pm)
        for pname, pm in [("train", tr_m), ("validation", va_m), ("test", te_m)]
    }

    return {
        "model_name": model_name,
        "val_multi_orig_bias": va_multi_bias,
        "push_sign": push_sign,
        "baseline": baseline,
        "by_batch": by_batch,
        "spectral": spectral,
        "ens_score_vs_err": {
            "val_multi_spearman": float(val_rho),
            "val_multi_p": float(val_p),
            "test_multi_spearman": float(test_rho),
            "test_multi_p": float(test_p),
        },
        "dose_response_val": dose_rows,
        "nominated_dose": nom_dose,
        "val_reverse_delta_mae": summarize_split(rev_pred, orig_ens, labels, cc, va_m)["all"]["delta_mae"],
        "val_random5_delta_mae": rand_deltas,
        "nominated_eval": eval_nom,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate 3x-scaled 2,430-molecule null regimes (Regime D).")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print("Loading 2,430 frozen dataset and targets...")
    cfg, official, data, records, labels, parts, batches, cc = load_2430_dataset()

    results = {}
    for mname, ckpt_root in [
        ("bamboo2430_V1_fresh", CKPT_DIR / "model_2430_v1_fresh"),
        ("bamboo2430_V2_warmStart", CKPT_DIR / "model_2430_v2_warmstart"),
    ]:
        print(f"\nRunning zero-leakage diagnostic & Dual-Lock transfer test on {mname}...")
        res = run_astra_recipe_on_2430(mname, cfg, official, data, labels, parts, batches, cc, ckpt_root)
        results[mname] = res

        print(f"  --- {mname} Baseline ---")
        for p in ("train", "validation", "test"):
            b = res["baseline"][p]
            print(
                f"    {p:10s}: all MAE={b['all']['orig_mae']:.3f} (bias={b['all']['orig_bias']:+.2f}) | "
                f"single(n={b['single']['n']}) MAE={b['single']['orig_mae']:.3f} (bias={b['single']['orig_bias']:+.2f}) | "
                f"multi(n={b['multi']['n']}) MAE={b['multi']['orig_mae']:.3f} (bias={b['multi']['orig_bias']:+.2f})"
            )
        r95 = [res["spectral"][str(s)]["rank95"] for s in SEEDS_2430]
        pf_tr = np.mean([res["spectral"][str(s)]["perp_frac_train"] for s in SEEDS_2430])
        pf_va = np.mean([res["spectral"][str(s)]["perp_frac_val"] for s in SEEDS_2430])
        pf_te = np.mean([res["spectral"][str(s)]["perp_frac_test"] for s in SEEDS_2430])
        print(f"    Spectral 95% train rank={r95} | perp_frac: train={pf_tr:.4f}, val={pf_va:.4f}, test={pf_te:.4f}")
        print(f"    Unlabeled s_OOD vs signed_err Spearman: val={res['ens_score_vs_err']['val_multi_spearman']:+.3f} (p={res['ens_score_vs_err']['val_multi_p']:.2e}), test={res['ens_score_vs_err']['test_multi_spearman']:+.3f} (p={res['ens_score_vs_err']['test_multi_p']:.2e})")
        print(f"    Nominated dose={res['nominated_dose']} | val rev={res['val_reverse_delta_mae']:+.3f} | rand5 mean={np.mean(res['val_random5_delta_mae']):+.4f}")
        for p in ("train", "validation", "test"):
            en = res["nominated_eval"][p]
            print(
                f"    After Edit [{p:10s}]: all {en['all']['orig_mae']:.3f}->{en['all']['edit_mae']:.3f} ({en['all']['delta_mae']:+.3f}, CI95={[round(x,3) for x in en['ci95_all']]}) | "
                f"single dMAE={en['single']['delta_mae']:+.4f} | multi {en['multi']['orig_mae']:.3f}->{en['multi']['edit_mae']:.3f} ({en['multi']['delta_mae']:+.3f})"
            )

    out_path = args.out_dir / "transfer_2430_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\nSaved:", out_path)


if __name__ == "__main__":
    main()
