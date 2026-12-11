"""
[INPUT]: depends on frozen 807 checkpoints, practice_tensors.pt, local_blind_holdout.pt, and 2,430 bundle (523 unseen non-ZINC literature molecules)
[OUTPUT]: produces gradient_controls_results.json comparing Zero-Gradient Astra Dual-Lock against 4 supervised gradient fine-tuning controls (Grad-1: same 1,024 params; Grad-2: full correction head; Grad-3: gated sum-mean Adam; Grad-4: train+discovery replay upper bound) across train, test_old, confirm, final_500, and 523 unseen literature
[POS]: standalone supervised gradient control benchmark (Stage 2) under scripts/
[PROTOCOL]: Update this header on change, then check GEMINI.md
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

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


def load_all_cached_tensors():
    """Extract frozen graph_base & correction_input for 807 practice + blind + 523 unseen literature."""
    # Practice + blind 807
    prac_meta = [json.loads(l) for l in (WSP_DATA_DIR / "practice_index.jsonl").read_text().splitlines() if l.strip()]
    prac_samples = torch.load(WSP_DATA_DIR / "practice_tensors.pt", map_location="cpu", weights_only=False)
    blind_807 = torch.load(WSP_DATA_DIR / "local_blind_holdout.pt", map_location="cpu", weights_only=False)
    splits = json.loads((WSP_DATA_DIR / "astra_explore_splits.json").read_text(encoding="utf-8"))
    disc_ids = set(splits["discovery_ids"])
    repl_ids = set(splits["replication_ids"])

    meta = []
    samples_list = []
    for r in prac_meta:
        sp = "explore_discovery" if r["id"] in disc_ids else ("explore_replication" if r["id"] in repl_ids else r["partition"])
        meta.append({"id": r["id"], "part": sp, "y": float(r["target_kcal_mol"]), "cc": int(r["contactCount"])})
        samples_list.append(prac_samples[r["id"]])
    for r in blind_807["meta"]:
        meta.append({"id": r["id"], "part": r["partition"], "y": float(r["target_kcal_mol"]), "cc": int(r["contactCount"])})
        samples_list.append(blind_807["samples"][r["id"]])

    # 523 unseen non-807, non-ZINC literature
    cfg = load_model_config()
    data2430 = core2430.InputDataset(COHORT_2430_DIR / "data", cfg["group"], cfg["seeds_2430"][0])
    labels2430 = {}
    for part in ("train", "validation", "test"):
        for r in json.loads((COHORT_2430_DIR / f"targets/{part}.json").read_text()):
            labels2430[r["entityId"]] = float(r["targetKcalMol"])
    for i, r in enumerate(data2430.records):
        if str(r.get("historicalExposure", "")).startswith("old807:") or "ZINC" in str(r.get("batch", "")) or "ZINC" in str(r.get("historicalExposure", "")):
            continue
        rs = data2430.raw(i)
        meta.append({"id": f"lit:{r['entityId'][:16]}", "part": "unseen_lit_523", "y": labels2430[r["entityId"]], "cc": int(np.asarray(rs["contactHeavy"]).sum())})
        samples_list.append(rs)

    torch.set_num_threads(4)
    core807 = core2430
    orig_models, astra_models, norms = {}, {}, {}
    gbase, cinput, orig_preds, astra_preds = {}, {}, {}, {}

    for s in SEEDS:
        om, norm = load_807_model(s)
        om.eval()
        am, _ = load_807_model(s, weights_path=CKPT_DIR / f"model_807_duallock_astra/seed{s}.pt")
        am.eval()
        orig_models[s], astra_models[s], norms[s] = om, am, norm

        enc = [core807.encodeSample(rs, norm) for rs in samples_list]
        bs, cis, op, ap = [], [], [], []
        cache = {}
        h1 = om.graph.register_forward_hook(lambda _m, _i, o: cache.__setitem__("b", o[0].detach().clone()))
        h2 = om.correction[0].register_forward_hook(lambda _m, inp, _o: cache.__setitem__("ci", inp[0].detach().clone()))
        with torch.no_grad():
            for i0 in range(0, len(enc), 64):
                batch = core807.batchSamples(enc[i0 : i0 + 64], device="cpu")
                cache.clear()
                po, _ = om(batch)
                pa, _ = am(batch)
                bs.append(cache["b"].numpy())
                cis.append(cache["ci"].numpy())
                op.append(po.numpy().astype(np.float64) * norm["energyStd"] + norm["energyMean"])
                ap.append(pa.numpy().astype(np.float64) * norm["energyStd"] + norm["energyMean"])
        h1.remove()
        h2.remove()
        gbase[s] = np.concatenate(bs)
        cinput[s] = np.concatenate(cis)
        orig_preds[s] = np.concatenate(op)
        astra_preds[s] = np.concatenate(ap)

    return meta, orig_models, astra_models, norms, gbase, cinput, orig_preds, astra_preds


def train_head_control(
    mode: str,
    orig_models: dict,
    astra_models: dict,
    norms: dict,
    gbase: dict,
    cinput: dict,
    y: np.ndarray,
    parts: np.ndarray,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    max_epochs: int = 300,
) -> tuple[np.ndarray, dict]:
    """Train a supervised gradient fine-tuning baseline on cached correction inputs, early-stopped on explore_replication."""
    disc_m = parts == "explore_discovery"
    repl_m = parts == "explore_replication"
    tr_m = parts == "train"

    seed_preds = []
    meta_info = {}
    for s in SEEDS:
        torch.manual_seed(s)
        head = copy.deepcopy(orig_models[s].correction)
        head.train()
        std = float(norms[s]["energyStd"])
        mean = float(norms[s]["energyMean"])

        X_all = torch.from_numpy(cinput[s]).float()
        b_all = torch.from_numpy(gbase[s]).float()
        y_norm_all = torch.from_numpy((y - mean) / std).float()

        # Identify exact 8 Astra rows for masked 1,024-param modes
        ow = orig_models[s].correction[0].weight.detach()
        aw = astra_models[s].correction[0].weight.detach()
        nz_rows = torch.where((aw - ow).abs().sum(dim=1) > 0)[0]

        mask_1024 = torch.zeros_like(ow)
        mask_1024[nz_rows, 256:384] = 1.0

        if mode in ("grad1_same1024_adam", "grad3_gated_same1024_adam"):
            for n, p in head.named_parameters():
                p.requires_grad_(n == "0.weight")
            params = [head[0].weight]
        elif mode in ("grad2_full_head_adam", "grad4_replay_full_head_adam"):
            for p in head.parameters():
                p.requires_grad_(True)
            params = list(head.parameters())
        else:
            raise ValueError(mode)

        opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
        loss_fn = nn.L1Loss()

        if mode == "grad4_replay_full_head_adam":
            fit_idx = np.where(disc_m | tr_m)[0]
            # Balance weights: 50% discovery, 50% train via sample weights
            w_vec = np.where(disc_m[fit_idx], 1.0 / disc_m.sum(), 1.0 / tr_m.sum())
            w_vec = torch.from_numpy(w_vec / w_vec.mean()).float()
        else:
            fit_idx = np.where(disc_m)[0]
            w_vec = None

        val_idx = np.where(repl_m)[0]
        best_val = float("inf")
        best_sd = copy.deepcopy(head.state_dict())
        best_ep = 0
        w0 = ow.clone()

        for ep in range(1, max_epochs + 1):
            head.train()
            opt.zero_grad()
            pred_n = b_all[fit_idx] + head(X_all[fit_idx]).squeeze(-1)
            if w_vec is not None:
                loss = (torch.abs(pred_n - y_norm_all[fit_idx]) * w_vec).mean()
            else:
                loss = loss_fn(pred_n, y_norm_all[fit_idx])
            loss.backward()
            if mode == "grad1_same1024_adam":
                head[0].weight.grad.mul_(mask_1024)
            elif mode == "grad3_gated_same1024_adam":
                # Project gradient onto exact antisymmetric sum-mean subspace on Astra's 8 rows!
                g = head[0].weight.grad
                g_sum = g[nz_rows, 256:320]
                g_mean = g[nz_rows, 320:384]
                g_anti = 0.5 * (g_sum - g_mean)
                g.zero_()
                g[nz_rows, 256:320] = g_anti
                g[nz_rows, 320:384] = -g_anti
            opt.step()

            # Enforce exact constraints post-step (including neutralizing weight decay outside mask)
            with torch.no_grad():
                if mode == "grad1_same1024_adam":
                    head[0].weight.copy_(w0 + (head[0].weight - w0) * mask_1024)
                elif mode == "grad3_gated_same1024_adam":
                    dw = head[0].weight - w0
                    dw_anti = 0.5 * (dw[nz_rows, 256:320] - dw[nz_rows, 320:384])
                    new_w = w0.clone()
                    new_w[nz_rows, 256:320] += dw_anti
                    new_w[nz_rows, 320:384] -= dw_anti
                    head[0].weight.copy_(new_w)

            head.eval()
            with torch.no_grad():
                vpred = b_all[val_idx] + head(X_all[val_idx]).squeeze(-1)
                vmae = float(torch.abs(vpred - y_norm_all[val_idx]).mean().item() * std)
            if vmae < best_val:
                best_val = vmae
                best_sd = copy.deepcopy(head.state_dict())
                best_ep = ep

        head.load_state_dict(best_sd)
        head.eval()
        with torch.no_grad():
            all_pred = (b_all + head(X_all).squeeze(-1)).numpy().astype(np.float64) * std + mean
        seed_preds.append(all_pred)
        meta_info[str(s)] = {"best_epoch": best_ep, "best_repl_mae": best_val}

    return np.mean(seed_preds, axis=0), meta_info


def summarize(pred, orig, y, cc, mask):
    p, o, t, c = pred[mask], orig[mask], y[mask], cc[mask]
    eo, ep = np.abs(o - t), np.abs(p - t)
    d = ep - eo
    rng = np.random.default_rng(20261127)
    idx = rng.integers(0, len(d), size=(5000, len(d)))
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    ms, mm, mw = (c <= 1), (c >= 2), (eo <= 1.0)
    return {
        "n": int(len(t)),
        "orig_mae": float(eo.mean()),
        "edit_mae": float(ep.mean()),
        "delta_mae": float(d.mean()),
        "ci95": [float(lo), float(hi)],
        "edit_rmse": float(np.sqrt(np.mean((p - t) ** 2))),
        "single_mae": float(ep[ms].mean()) if ms.any() else None,
        "single_dmae": float(d[ms].mean()) if ms.any() else None,
        "multi_mae": float(ep[mm].mean()) if mm.any() else None,
        "multi_dmae": float(d[mm].mean()) if mm.any() else None,
        "well_dmae": float(d[mw].mean()) if mw.any() else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark supervised AdamW controls vs Dual-Lock.")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta, orig_models, astra_models, norms, gbase, cinput, orig_preds, astra_preds = load_all_cached_tensors()
    y = np.array([m["y"] for m in meta], dtype=np.float64)
    cc = np.array([m["cc"] for m in meta], dtype=np.int64)
    parts = np.array([m["part"] for m in meta])

    orig_ens = np.mean([orig_preds[s] for s in SEEDS], axis=0)
    astra_ens = np.mean([astra_preds[s] for s in SEEDS], axis=0)

    methods = {"original": (orig_ens, {}), "astra_dual_lock_0grad": (astra_ens, {})}
    for mode, lr in [
        ("grad1_same1024_adam", 2e-3),
        ("grad2_full_head_adam", 1e-3),
        ("grad3_gated_same1024_adam", 2e-3),
        ("grad4_replay_full_head_adam", 1e-3),
    ]:
        print(f"Training {mode}...")
        pred, minfo = train_head_control(mode, orig_models, astra_models, norms, gbase, cinput, y, parts, lr=lr)
        methods[mode] = (pred, minfo)

    eval_parts = ["train", "test_old", "confirm", "final_500", "unseen_lit_523"]
    report = {}
    hdr = f"{'Method':28s} | {'Train':>6s} {'Tr-M':>6s} | {'Test82':>6s} {'W30':>6s} | {'F500':>6s} {'F-S':>6s} {'F-M':>6s} | {'Lit523':>6s} {'Lit-M':>6s} {'LitCI':>15s}"
    print("\n" + hdr)
    print("-" * len(hdr))
    for mname, (pred, minfo) in methods.items():
        report[mname] = {"meta": minfo, "partitions": {}}
        for pn in eval_parts:
            report[mname]["partitions"][pn] = summarize(pred, orig_ens, y, cc, parts == pn)
        tr = report[mname]["partitions"]["train"]
        te = report[mname]["partitions"]["test_old"]
        f5 = report[mname]["partitions"]["final_500"]
        li = report[mname]["partitions"]["unseen_lit_523"]
        ci_s = f"[{li['ci95'][0]:+.2f},{li['ci95'][1]:+.2f}]"
        print(
            f"{mname:28s} | {tr['edit_mae']:6.3f} {tr['multi_mae']:6.3f} | "
            f"{te['edit_mae']:6.3f} {te['well_dmae']:+6.3f} | "
            f"{f5['edit_mae']:6.3f} {f5['single_mae']:6.3f} {f5['multi_mae']:6.3f} | "
            f"{li['edit_mae']:6.3f} {li['multi_mae']:6.3f} {ci_s:>15s}"
        )

    out_path = args.out_dir / "gradient_controls_results.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\nSaved:", out_path)


if __name__ == "__main__":
    main()
