"""
[INPUT]: depends on frozen 807 checkpoints, 2,430 bundle (523 unseen non-807, non-ZINC real electrolyte literature molecules), and Astra edit_directions.npz
[OUTPUT]: produces lit_native_duallock.json evaluating strict scaffold-isolated 50/50 replication of the mechanical Dual-Lock recipe on real electrolyte literature molecules + cosine angle between p_ZINC and p_lit
[POS]: standalone heterogeneous-literature Dual-Lock replication test (Stage 4, Regime C) under scripts/
[PROTOCOL]: Update this header on change, then check GEMINI.md
"""

from __future__ import annotations

import hashlib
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
    WSP_DATA_DIR,
    bambooCore as core2430,
    load_807_model,
    load_model_config,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Test literature-native Dual-Lock calibration (Regime C).")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_model_config()
    data = core2430.InputDataset(COHORT_2430_DIR / "data", cfg["group"], cfg["seeds_2430"][0])
    records = data.records
    labels = {}
    for part in ("train", "validation", "test"):
        for r in json.loads((COHORT_2430_DIR / f"targets/{part}.json").read_text()):
            labels[r["entityId"]] = float(r["targetKcalMol"])

    # 523 strictly unseen non-807, non-ZINC real electrolyte literature molecules
    sel_idx = [
        i for i, r in enumerate(records)
        if not str(r.get("historicalExposure", "")).startswith("old807:")
        and "ZINC" not in str(r.get("batch", ""))
        and "ZINC" not in str(r.get("historicalExposure", ""))
    ]

    # Deterministic scaffold-isolated 50/50 split (salted SHA-256 of scaffoldKey -> zero scaffold overlap!)
    is_disc = []
    for i in sel_idx:
        sk = str(records[i]["scaffoldKey"])
        h = int(hashlib.sha256(f"lit_duallock_v1:{sk}".encode()).hexdigest()[:8], 16)
        is_disc.append((h % 2) == 0)
    is_disc = np.array(is_disc, dtype=bool)
    is_blind = ~is_disc
    disc_scaff = {records[sel_idx[j]]["scaffoldKey"] for j in np.where(is_disc)[0]}
    blind_scaff = {records[sel_idx[j]]["scaffoldKey"] for j in np.where(is_blind)[0]}
    assert not (disc_scaff & blind_scaff), "Scaffold overlap!"

    y_lit = np.array([labels[records[i]["entityId"]] for i in sel_idx], dtype=np.float64)
    raw_lit = [data.raw(i) for i in sel_idx]
    cc_lit = np.array([int(np.asarray(s["contactHeavy"]).sum()) for s in raw_lit], dtype=np.int64)

    # Also load 807 train (644) and test_old (82) to verify guard preservation
    prac_meta = [json.loads(l) for l in (WSP_DATA_DIR / "practice_index.jsonl").read_text().splitlines() if l.strip()]
    prac_samples = torch.load(WSP_DATA_DIR / "practice_tensors.pt", map_location="cpu", weights_only=False)
    blind_807 = torch.load(WSP_DATA_DIR / "local_blind_holdout.pt", map_location="cpu", weights_only=False)
    tr_meta = [r for r in prac_meta if r["partition"] == "train"]
    te82_meta = [r for r in blind_807["meta"] if r["partition"] == "test_old"]
    y_tr = np.array([r["target_kcal_mol"] for r in tr_meta], dtype=np.float64)
    y_te82 = np.array([r["target_kcal_mol"] for r in te82_meta], dtype=np.float64)
    cc_tr = np.array([r["contactCount"] for r in tr_meta], dtype=np.int64)
    cc_te82 = np.array([r["contactCount"] for r in te82_meta], dtype=np.int64)

    torch.set_num_threads(4)
    core807 = core2430
    ed_npz = np.load(CKPT_DIR / "model_807_duallock_astra/edit_directions.npz")

    models, norms = {}, {}
    lit_base, lit_ci, lit_orig = {}, {}, {}
    tr_base, tr_ci, tr_hpre, tr_orig = {}, {}, {}, {}
    te82_base, te82_ci, te82_orig = {}, {}, {}

    for s in SEEDS:
        m, norm = load_807_model(s)
        m.eval()
        models[s], norms[s] = m, norm

        def _extract(sample_list):
            enc = [core807.encodeSample(rs, norm) for rs in sample_list]
            bs, cis, hps, ps = [], [], [], []
            cache = {}

            def _hc0(_m, inp, o):
                cache["ci"] = inp[0].detach().clone()
                cache["hp"] = o.detach().clone()

            h1 = m.graph.register_forward_hook(lambda _m, _i, o: cache.__setitem__("b", o[0].detach().clone()))
            h2 = m.correction[0].register_forward_hook(_hc0)
            with torch.no_grad():
                for i0 in range(0, len(enc), 64):
                    batch = core807.batchSamples(enc[i0 : i0 + 64], device="cpu")
                    cache.clear()
                    po, _ = m(batch)
                    bs.append(cache["b"].numpy())
                    cis.append(cache["ci"].numpy())
                    hps.append(cache["hp"].numpy())
                    ps.append(po.numpy().astype(np.float64) * norm["energyStd"] + norm["energyMean"])
            h1.remove()
            h2.remove()
            return np.concatenate(bs), np.concatenate(cis), np.concatenate(hps), np.concatenate(ps)

        lit_base[s], lit_ci[s], _, lit_orig[s] = _extract(raw_lit)
        tr_base[s], tr_ci[s], tr_hpre[s], tr_orig[s] = _extract([prac_samples[r["id"]] for r in tr_meta])
        te82_base[s], te82_ci[s], _, te82_orig[s] = _extract([blind_807["samples"][r["id"]] for r in te82_meta])

    orig_lit_ens = np.mean([lit_orig[s] for s in SEEDS], axis=0)
    orig_tr_ens = np.mean([tr_orig[s] for s in SEEDS], axis=0)
    orig_te82_ens = np.mean([te82_orig[s] for s in SEEDS], axis=0)

    disc_multi = is_disc & (cc_lit >= 2)
    blind_multi = is_blind & (cc_lit >= 2)
    disc_bias = float((orig_lit_ens[disc_multi] - y_lit[disc_multi]).mean())

    # Build domain-native Dual-Lock direction p_lit using ONLY train 95% basis + unlabeled lit_disc multi mean
    unit_dw = {}
    unit_rands = [{} for _ in range(5)]
    angles = {}
    lit_scores = {}
    rng = np.random.default_rng(20261127)

    for s in SEEDS:
        basis = ed_npz[f"{s}_basis"]
        p_zinc = ed_npz[f"{s}_p"]
        p_zinc = p_zinc / np.linalg.norm(p_zinc)

        z_lit = lit_ci[s][:, 256:320] - lit_ci[s][:, 320:384]
        z_dm = z_lit[disc_multi].mean(axis=0)
        p_raw = z_dm - (z_dm @ basis.T) @ basis
        p_lit = p_raw / (np.linalg.norm(p_raw) + 1e-12)
        lit_scores[s] = z_lit @ p_lit
        cos_zp = float(np.dot(p_zinc, p_lit))
        angles[str(s)] = {"cos_p_zinc_vs_p_lit": cos_zp, "angle_deg": float(np.degrees(np.arccos(np.clip(abs(cos_zp), 0, 1))))}

        # Exact Astra 8-unit readout selection (using train activations only)
        m = models[s]
        eff_r = m.correction[2].weight.detach().numpy() * m.correction[3].weight.detach().numpy().squeeze(0)
        pos_rate = (tr_hpre[s] > 0).mean(axis=0)
        imp = np.abs(eff_r) * pos_rate
        pos_idx = np.argsort(np.where(eff_r > 0, imp, -1.0))[::-1][:4]
        neg_idx = np.argsort(np.where(eff_r < 0, imp, -1.0))[::-1][:4]
        q = np.zeros(64, dtype=np.float64)
        for idx in np.concatenate([pos_idx, neg_idx]):
            q[idx] = -np.sign(eff_r[idx])  # push downward since disc_bias > 0
        q /= np.linalg.norm(q)

        ow = m.correction[0].weight.detach().numpy()
        w_diff = ow[:, 256:320] - ow[:, 320:384]
        unit_dose = float(np.linalg.norm(w_diff @ z_dm) / (np.median(np.abs(lit_scores[s][disc_multi])) + 1e-12))

        def _mk(vec):
            dw = np.zeros_like(ow, dtype=np.float32)
            u = (unit_dose * np.outer(q, vec)).astype(np.float32)
            dw[:, 256:320] = u
            dw[:, 320:384] = -u
            return torch.from_numpy(dw)

        unit_dw[s] = _mk(p_lit)
        for ri in range(5):
            rv = rng.standard_normal(64)
            rv -= (rv @ basis.T) @ basis
            rv /= np.linalg.norm(rv)
            unit_rands[ri][s] = _mk(rv)

    def _eval(base_d, ci_d, dw_d):
        ps = []
        with torch.no_grad():
            for s in SEEDS:
                m = models[s]
                ow = m.correction[0].weight.detach().clone()
                m.correction[0].weight.copy_(ow + dw_d[s])
                cd = m.correction(torch.from_numpy(ci_d[s]).float()).squeeze(-1).numpy().astype(np.float64)
                m.correction[0].weight.copy_(ow)
                ps.append((base_d[s].astype(np.float64) + cd) * norms[s]["energyStd"] + norms[s]["energyMean"])
        return np.mean(ps, axis=0)

    ens_sc = np.mean([lit_scores[s] for s in SEEDS], axis=0)
    disc_rho, disc_p = stats.spearmanr(ens_sc[disc_multi], orig_lit_ens[disc_multi] - y_lit[disc_multi])
    blind_rho, blind_p = stats.spearmanr(ens_sc[blind_multi], orig_lit_ens[blind_multi] - y_lit[blind_multi])

    # Dose sweep on lit_disc ONLY
    doses = [-1.0, 0.5, 1.0, 2.0, 4.0]
    dose_rows = []
    for d in doses:
        pr = _eval(lit_base, lit_ci, {s: d * unit_dw[s] for s in SEEDS})
        eo = np.abs(orig_lit_ens[is_disc] - y_lit[is_disc])
        ep = np.abs(pr[is_disc] - y_lit[is_disc])
        eom = np.abs(orig_lit_ens[disc_multi] - y_lit[disc_multi])
        epm = np.abs(pr[disc_multi] - y_lit[disc_multi])
        dose_rows.append({
            "dose": d,
            "disc_all_dmae": float((ep - eo).mean()),
            "disc_multi_dmae": float((epm - eom).mean()),
            "disc_multi_med_move": float(np.median(pr[disc_multi] - orig_lit_ens[disc_multi])),
        })

    # Pre-registered half-bias nomination rule on discovery ONLY
    nom_row = min([r for r in dose_rows if r["dose"] > 0], key=lambda r: abs(r["disc_multi_med_move"] - (-0.5 * disc_bias)))
    nom_dose = nom_row["dose"]

    # Controls on lit_disc
    rev_pr = _eval(lit_base, lit_ci, {s: -nom_dose * unit_dw[s] for s in SEEDS})
    rev_dmae = float((np.abs(rev_pr[is_disc] - y_lit[is_disc]) - np.abs(orig_lit_ens[is_disc] - y_lit[is_disc])).mean())
    rand_dmaes = []
    for ri in range(5):
        rp = _eval(lit_base, lit_ci, {s: nom_dose * unit_rands[ri][s] for s in SEEDS})
        rand_dmaes.append(float((np.abs(rp[is_disc] - y_lit[is_disc]) - np.abs(orig_lit_ens[is_disc] - y_lit[is_disc])).mean()))

    # One-shot evaluation on locked dose across lit_disc, lit_blind, train, test_old
    pr_lit = _eval(lit_base, lit_ci, {s: nom_dose * unit_dw[s] for s in SEEDS})
    pr_tr = _eval(tr_base, tr_ci, {s: nom_dose * unit_dw[s] for s in SEEDS})
    pr_te82 = _eval(te82_base, te82_ci, {s: nom_dose * unit_dw[s] for s in SEEDS})

    def _pack(pr, orig, y, cc, m):
        eo, ep = np.abs(orig[m] - y[m]), np.abs(pr[m] - y[m])
        d = ep - eo
        rng_b = np.random.default_rng(20261127)
        idx = rng_b.integers(0, len(d), size=(5000, len(d)))
        lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
        ms, mm = (cc[m] <= 1), (cc[m] >= 2)
        return {
            "n": int(m.sum()),
            "orig_mae": float(eo.mean()),
            "edit_mae": float(ep.mean()),
            "delta_mae": float(d.mean()),
            "rel_pct": float(d.mean() / eo.mean() * 100.0),
            "ci95": [float(lo), float(hi)],
            "orig_rmse": float(np.sqrt(np.mean((orig[m] - y[m]) ** 2))),
            "edit_rmse": float(np.sqrt(np.mean((pr[m] - y[m]) ** 2))),
            "single_n": int(ms.sum()),
            "single_dmae": float(d[ms].mean()) if ms.any() else None,
            "multi_n": int(mm.sum()),
            "multi_orig_mae": float(eo[mm].mean()) if mm.any() else None,
            "multi_edit_mae": float(ep[mm].mean()) if mm.any() else None,
            "multi_dmae": float(d[mm].mean()) if mm.any() else None,
            "multi_improved": int((d[mm] < -1e-9).sum()),
            "multi_worsened": int((d[mm] > 1e-9).sum()),
        }

    out = {
        "n_total_unseen_lit": len(sel_idx),
        "n_disc": int(is_disc.sum()),
        "n_blind": int(is_blind.sum()),
        "disc_multi_orig_bias": disc_bias,
        "angles_p_zinc_vs_p_lit": angles,
        "unlabeled_score_vs_err": {
            "disc_multi_spearman": float(disc_rho),
            "disc_multi_p": float(disc_p),
            "blind_multi_spearman": float(blind_rho),
            "blind_multi_p": float(blind_p),
        },
        "dose_response_disc": dose_rows,
        "nominated_dose": nom_dose,
        "disc_reverse_dmae": rev_dmae,
        "disc_random5_dmae": rand_dmaes,
        "eval_lit_disc": _pack(pr_lit, orig_lit_ens, y_lit, cc_lit, is_disc),
        "eval_lit_blind": _pack(pr_lit, orig_lit_ens, y_lit, cc_lit, is_blind),
        "eval_train_644": _pack(pr_tr, orig_tr_ens, y_tr, cc_tr, np.ones(len(y_tr), dtype=bool)),
        "eval_test_old_82": _pack(pr_te82, orig_te82_ens, y_te82, cc_te82, np.ones(len(y_te82), dtype=bool)),
    }

    out_path = args.out_dir / "lit_native_duallock.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
