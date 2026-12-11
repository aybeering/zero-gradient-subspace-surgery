"""
[INPUT]: depends on frozen 807 BAMBOO checkpoints, V2/V3/V4/Astra checkpoints, practice_tensors.pt, local_blind_holdout.pt, and V3/V4 probe npz files
[OUTPUT]: produces dissection_results.json and per_molecule_dissection.csv with 2x2+naive ablations, spectral complement anatomy, within-k=2 error correlations, classical chemistry/3D geometry decoding, subspace angles vs V3/V4, and failure-case breakdown
[POS]: standalone mechanistic dissection script (Stage 1) under scripts/
[PROTOCOL]: Update this header on change, then check GEMINI.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Crippen, Descriptors, rdFingerprintGenerator, rdMolDescriptors
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

import argparse

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.paths import (  # noqa: E402
    CKPT_DIR,
    RESULTS_DIR,
    SEEDS_807 as SEEDS,
    WSP_DATA_DIR,
    bambooCore as core,
    load_807_model,
)
PAULING_EN = {1: 2.20, 6: 2.55, 7: 3.04, 8: 3.44, 9: 3.98, 14: 1.90, 15: 2.19, 16: 2.58, 17: 3.16}
Z_TO_SYM = {1: "H", 3: "Li", 6: "C", 7: "N", 8: "O", 9: "F", 14: "Si", 15: "P", 16: "S", 17: "Cl"}

SMARTS_PATTERNS = {
    "non_amide_amine": Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(n)]"),
    "amide": Chem.MolFromSmarts("[NX3][CX3](=[OX1])"),
    "ether": Chem.MolFromSmarts("[OD2]([#6])[#6]"),
    "carbonyl": Chem.MolFromSmarts("[CX3]=[OX1]"),
    "hydroxyl": Chem.MolFromSmarts("[OX2H]"),
    "sulfone_sulfoxide": Chem.MolFromSmarts("[#16X4,#16X3]=[OX1]"),
    "nitrile": Chem.MolFromSmarts("[CX2]#[NX1]"),
    "aromatic_N": Chem.MolFromSmarts("[n]"),
}


# ==============================================================================
# 1. Geometry & Chemistry Descriptor Extraction
# ==============================================================================

def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    """Aligned heavy-atom RMSD (Angstrom) between complex and neutral geometries."""
    if len(P) < 2:
        return 0.0
    Pc = P - P.mean(axis=0, keepdims=True)
    Qc = Q - Q.mean(axis=0, keepdims=True)
    H = Pc.T @ Qc
    U, _S, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, np.sign(d) if d != 0 else 1.0])
    R = Vt.T @ D @ U.T
    diff = Pc @ R.T - Qc
    return float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1))))


MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)


def extract_chem_geom_features(
    mol_id: str,
    smiles: str,
    sample: dict,
    train_fps: list,
) -> dict:
    """Compute classical chemistry, 3D coordination geometry, and novelty features."""
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, f"Invalid SMILES: {smiles}"
    fp = MORGAN_GEN.GetFingerprint(mol)
    sims = DataStructs.BulkTanimotoSimilarity(fp, train_fps)
    max_tan = float(max(sims)) if sims else 0.0

    # Gasteiger partial charges
    AllChem.ComputeGasteigerCharges(mol)
    g_charges = []
    for atom in mol.GetAtoms():
        val = float(atom.GetProp("_GasteigerCharge")) if atom.HasProp("_GasteigerCharge") else 0.0
        g_charges.append(0.0 if (np.isnan(val) or np.isinf(val)) else val)

    # 3D coordinates from stored xTB complex + neutral tensors
    full_z = np.asarray(sample["fullZ"], dtype=np.int64)
    full_xyz = np.asarray(sample["fullXyz"], dtype=np.float64)
    neutral_xyz = np.asarray(sample["neutralXyz"], dtype=np.float64)
    g2f = np.asarray(sample["graphToFull"], dtype=np.int64)
    h2n = np.asarray(sample["heavyToNeutral"], dtype=np.int64)
    contact_heavy = np.asarray(sample["contactHeavy"], dtype=bool)

    li_full_idx = int(g2f[-1])
    assert int(full_z[li_full_idx]) == 3, f"Expected Li at graphToFull[-1], got Z={full_z[li_full_idx]}"
    heavy_full_idx = g2f[:-1]

    li_xyz = full_xyz[li_full_idx]
    complex_heavy_xyz = full_xyz[heavy_full_idx]
    neutral_heavy_xyz = neutral_xyz[h2n]
    deform_rmsd = kabsch_rmsd(complex_heavy_xyz, neutral_heavy_xyz)

    contact_idx = np.where(contact_heavy)[0]
    contact_count = int(len(contact_idx))
    contact_xyz = complex_heavy_xyz[contact_idx]
    contact_z = full_z[heavy_full_idx[contact_idx]]

    if contact_count > 0:
        vecs = contact_xyz - li_xyz[None, :]
        dists = np.linalg.norm(vecs, axis=1)
        min_li_d = float(dists.min())
        mean_li_d = float(dists.mean())
        max_li_d = float(dists.max())
        mean_contact_en = float(np.mean([PAULING_EN.get(int(z), 2.5) for z in contact_z]))
        c_syms = sorted(Z_TO_SYM.get(int(z), str(int(z))) for z in contact_z)
        contact_motif = "-".join(c_syms)
        contact_has_N = int(7 in contact_z)
        contact_has_O = int(8 in contact_z)
        contact_has_S = int(16 in contact_z)
        contact_has_F = int(9 in contact_z)
        contact_n_count = int(np.sum(contact_z == 7))
        contact_o_count = int(np.sum(contact_z == 8))
        # Align contact heavy indices to RDKit heavy atoms when lengths match
        if len(g_charges) == len(heavy_full_idx):
            c_qs = [g_charges[int(i)] for i in contact_idx]
            mean_contact_q = float(np.mean(c_qs))
            min_contact_q = float(np.min(c_qs))
        else:
            mean_contact_q = float(np.mean(g_charges)) if g_charges else 0.0
            min_contact_q = float(np.min(g_charges)) if g_charges else 0.0
    else:
        min_li_d = mean_li_d = max_li_d = np.nan
        mean_contact_en = mean_contact_q = min_contact_q = np.nan
        contact_motif = "none"
        contact_has_N = contact_has_O = contact_has_S = contact_has_F = 0
        contact_n_count = contact_o_count = 0

    if contact_count >= 2:
        angles, dd_dists = [], []
        for i in range(contact_count):
            for j in range(i + 1, contact_count):
                vi = contact_xyz[i] - li_xyz
                vj = contact_xyz[j] - li_xyz
                cos_t = np.clip(np.dot(vi, vj) / (np.linalg.norm(vi) * np.linalg.norm(vj) + 1e-12), -1.0, 1.0)
                angles.append(float(np.degrees(np.arccos(cos_t))))
                dd_dists.append(float(np.linalg.norm(contact_xyz[i] - contact_xyz[j])))
        mean_bite_angle = float(np.mean(angles))
        min_bite_angle = float(np.min(angles))
        mean_donor_dist = float(np.mean(dd_dists))
    else:
        mean_bite_angle = min_bite_angle = mean_donor_dist = np.nan

    atom_zs = [a.GetAtomicNum() for a in mol.GetAtoms()]
    feats = {
        "id": mol_id,
        "smiles": smiles,
        "contact_count": contact_count,
        "heavy_atoms": int(mol.GetNumHeavyAtoms()),
        "mol_wt": float(Descriptors.MolWt(mol)),
        "fsp3": float(rdMolDescriptors.CalcFractionCSP3(mol)),
        "tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
        "logp": float(Crippen.MolLogP(mol)),
        "ring_count": int(rdMolDescriptors.CalcNumRings(mol)),
        "arom_ring_count": int(rdMolDescriptors.CalcNumAromaticRings(mol)),
        "rot_bonds": int(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        "hbd": int(rdMolDescriptors.CalcNumHBD(mol)),
        "hba": int(rdMolDescriptors.CalcNumHBA(mol)),
        "num_N": int(sum(z == 7 for z in atom_zs)),
        "num_O": int(sum(z == 8 for z in atom_zs)),
        "num_F": int(sum(z == 9 for z in atom_zs)),
        "num_S": int(sum(z == 16 for z in atom_zs)),
        "num_P": int(sum(z == 15 for z in atom_zs)),
        "max_train_tanimoto": max_tan,
        "min_gasteiger_q": float(min(g_charges)) if g_charges else 0.0,
        "max_gasteiger_q": float(max(g_charges)) if g_charges else 0.0,
        "deform_rmsd": deform_rmsd,
        "min_li_dist": min_li_d,
        "mean_li_dist": mean_li_d,
        "max_li_dist": max_li_d,
        "mean_bite_angle": mean_bite_angle,
        "min_bite_angle": min_bite_angle,
        "mean_donor_dist": mean_donor_dist,
        "mean_contact_en": mean_contact_en,
        "mean_contact_q": mean_contact_q,
        "min_contact_q": min_contact_q,
        "contact_motif": contact_motif,
        "contact_has_N": contact_has_N,
        "contact_has_O": contact_has_O,
        "contact_has_S": contact_has_S,
        "contact_has_F": contact_has_F,
        "contact_n_count": contact_n_count,
        "contact_o_count": contact_o_count,
    }
    for pname, pat in SMARTS_PATTERNS.items():
        feats[f"has_{pname}"] = int(mol.HasSubstructMatch(pat))
    return feats


# ==============================================================================
# 2. Model Evaluation & Cached Forward Engine
# ==============================================================================

def load_all_partitions() -> tuple[list[dict], dict[str, dict]]:
    """Load all practice + sealed blind partitions with Astra's exact discovery/replication split."""
    prac_meta = [
        json.loads(line)
        for line in (WSP_DATA_DIR / "practice_index.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    prac_samples = torch.load(WSP_DATA_DIR / "practice_tensors.pt", map_location="cpu", weights_only=False)
    blind = torch.load(WSP_DATA_DIR / "local_blind_holdout.pt", map_location="cpu", weights_only=False)

    splits = json.loads((WSP_DATA_DIR / "astra_explore_splits.json").read_text(encoding="utf-8"))
    disc_ids = set(splits["discovery_ids"])
    repl_ids = set(splits["replication_ids"])

    meta = []
    for r in prac_meta:
        r2 = dict(r)
        if r2["partition"] == "explore":
            if r2["id"] in disc_ids:
                r2["subpartition"] = "explore_discovery"
            elif r2["id"] in repl_ids:
                r2["subpartition"] = "explore_replication"
            else:
                r2["subpartition"] = "explore_other"
        else:
            r2["subpartition"] = r2["partition"]
        meta.append(r2)
    for r in blind["meta"]:
        r2 = dict(r)
        r2["subpartition"] = r2["partition"]
        meta.append(r2)

    samples = dict(prac_samples)
    samples.update(blind["samples"])
    return meta, samples


def eval_models_and_cache(meta: list[dict], samples: dict) -> dict:
    """Run read-only forward passes for Original, V2, V3, V4, and Astra; cache correction inputs."""
    torch.set_num_threads(4)
    ckpt_dirs = {
        "v2_r84": CKPT_DIR / "model_807_prior_edits/v2_r84",
        "v3_c01": CKPT_DIR / "model_807_prior_edits/v3_c01",
        "v4_r41": CKPT_DIR / "model_807_prior_edits/v4_r41",
        "astra": CKPT_DIR / "model_807_duallock_astra",
    }

    n = len(meta)
    out = {
        "orig_seed_preds": {},
        "variant_seed_preds": {k: {} for k in ckpt_dirs},
        "graph_base": {},
        "corr_input": {},
        "corr_delta_orig": {},
        "corr_delta_astra": {},
        "orig_models": {},
        "norms": {},
    }

    for seed in SEEDS:
        orig_m, norm = load_807_model(seed)
        orig_m.eval()
        out["orig_models"][seed] = orig_m
        out["norms"][seed] = norm

        enc = [core.encodeSample(samples[r["id"]], norm) for r in meta]

        # Extract base, correction_input, correction_delta for original
        bases, cis, cdeltas, opreds = [], [], [], []
        cache = {}
        h1 = orig_m.graph.register_forward_hook(lambda _m, _i, o: cache.__setitem__("base", o[0].detach().clone()))
        h2 = orig_m.correction[0].register_forward_hook(lambda _m, inp, _o: cache.__setitem__("ci", inp[0].detach().clone()))
        h3 = orig_m.correction.register_forward_hook(lambda _m, _i, o: cache.__setitem__("cd", o.squeeze(-1).detach().clone()))
        with torch.no_grad():
            for i0 in range(0, n, 64):
                batch = core.batchSamples(enc[i0 : i0 + 64], device="cpu")
                cache.clear()
                pred_norm, _ = orig_m(batch)
                bases.append(cache["base"].numpy())
                cis.append(cache["ci"].numpy())
                cdeltas.append(cache["cd"].numpy())
                opreds.append(pred_norm.numpy().astype(np.float64) * norm["energyStd"] + norm["energyMean"])
        h1.remove()
        h2.remove()
        h3.remove()

        out["graph_base"][seed] = np.concatenate(bases, axis=0)
        out["corr_input"][seed] = np.concatenate(cis, axis=0)
        out["corr_delta_orig"][seed] = np.concatenate(cdeltas, axis=0)
        out["orig_seed_preds"][seed] = np.concatenate(opreds, axis=0)

        # Evaluate frozen historical variants + Astra
        for vname, cdir in ckpt_dirs.items():
            m, _ = load_807_model(seed, weights_path=cdir / f"seed{seed}.pt")
            m.eval()
            vpreds, acds = [], []
            if vname == "astra":
                ha = m.correction.register_forward_hook(lambda _m, _i, o: cache.__setitem__("acd", o.squeeze(-1).detach().clone()))
            with torch.no_grad():
                for i0 in range(0, n, 64):
                    batch = core.batchSamples(enc[i0 : i0 + 64], device="cpu")
                    cache.clear()
                    pred_norm, _ = m(batch)
                    vpreds.append(pred_norm.numpy().astype(np.float64) * norm["energyStd"] + norm["energyMean"])
                    if vname == "astra":
                        acds.append(cache["acd"].numpy())
            if vname == "astra":
                ha.remove()
                out["corr_delta_astra"][seed] = np.concatenate(acds, axis=0)
            out["variant_seed_preds"][vname][seed] = np.concatenate(vpreds, axis=0)

    return out


def summarize_metrics(pred: np.ndarray, orig: np.ndarray, y: np.ndarray, cc: np.ndarray, mask: np.ndarray) -> dict:
    """Compute paired MAE, RMSE, bias, single/multi breakdown, well-predicted collateral, and bootstrap CI."""
    p, o, t, c = pred[mask], orig[mask], y[mask], cc[mask]
    eo, ep = np.abs(o - t), np.abs(p - t)
    d = ep - eo
    rng = np.random.default_rng(20261127)
    idx = rng.integers(0, len(d), size=(5000, len(d)))
    ci_lo, ci_hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])

    def _sub(sm):
        if sm.sum() == 0:
            return None
        return {
            "n": int(sm.sum()),
            "orig_mae": float(eo[sm].mean()),
            "edit_mae": float(ep[sm].mean()),
            "delta_mae": float(d[sm].mean()),
            "orig_bias": float((o[sm] - t[sm]).mean()),
            "edit_bias": float((p[sm] - t[sm]).mean()),
            "mean_move": float((p[sm] - o[sm]).mean()),
            "max_abs_move": float(np.abs(p[sm] - o[sm]).max()),
            "improved": int((d[sm] < -1e-9).sum()),
            "worsened": int((d[sm] > 1e-9).sum()),
        }

    return {
        "n": int(len(t)),
        "orig_mae": float(eo.mean()),
        "edit_mae": float(ep.mean()),
        "delta_mae": float(d.mean()),
        "rel_mae_pct": float(d.mean() / eo.mean() * 100.0),
        "ci95": [float(ci_lo), float(ci_hi)],
        "orig_rmse": float(np.sqrt(np.mean((o - t) ** 2))),
        "edit_rmse": float(np.sqrt(np.mean((p - t) ** 2))),
        "single": _sub(c <= 1),
        "multi": _sub(c >= 2),
        "well_le1": _sub(eo <= 1.0),
    }


# ==============================================================================
# 3. 2x2 Factorial + Naive Scalar Ablation (Matched on Discovery Median Shift)
# ==============================================================================

def predict_with_custom_delta_w(
    orig_models: dict,
    norms: dict,
    graph_base: dict,
    corr_input: dict,
    delta_w_by_seed: dict[int, torch.Tensor],
) -> np.ndarray:
    """Fast exact forward through correction head with custom delta_W on correction.0.weight."""
    seed_preds = []
    with torch.no_grad():
        for s in SEEDS:
            m = orig_models[s]
            ow = m.correction[0].weight.detach().clone()
            m.correction[0].weight.copy_(ow + delta_w_by_seed[s])
            ci_t = torch.from_numpy(corr_input[s]).float()
            cd = m.correction(ci_t).squeeze(-1).numpy().astype(np.float64)
            m.correction[0].weight.copy_(ow)
            pred = (graph_base[s].astype(np.float64) + cd) * norms[s]["energyStd"] + norms[s]["energyMean"]
            seed_preds.append(pred)
    return np.mean(seed_preds, axis=0)


def calibrate_scale_to_target_median(
    orig_models, norms, graph_base, corr_input, unit_dw, orig_ens, disc_multi_mask, target_med_shift
) -> float:
    """Binary search positive scale so discovery multi-contact median shift matches Astra exactly."""
    lo, hi = 0.0, 20.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        scaled = {s: mid * unit_dw[s] for s in SEEDS}
        pred = predict_with_custom_delta_w(orig_models, norms, graph_base, corr_input, scaled)
        med = float(np.median(pred[disc_multi_mask] - orig_ens[disc_multi_mask]))
        if med > target_med_shift:  # target is negative; need larger scale
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def run_ablations(meta: list[dict], cache: dict, ed_npz: np.lib.npyio.NpzFile) -> dict:
    """Build 5-way mechanistic ablation matched on discovery multi-contact median shift."""
    y = np.array([r["target_kcal_mol"] for r in meta], dtype=np.float64)
    cc = np.array([r["contactCount"] for r in meta], dtype=np.int64)
    subparts = np.array([r["subpartition"] for r in meta])

    orig_ens = np.mean([cache["orig_seed_preds"][s] for s in SEEDS], axis=0)
    astra_ens = np.mean([cache["variant_seed_preds"]["astra"][s] for s in SEEDS], axis=0)

    disc_multi = (subparts == "explore_discovery") & (cc >= 2)
    target_med_shift = float(np.median(astra_ens[disc_multi] - orig_ens[disc_multi]))

    # Extract Astra's exact rank-1 left vector q_eff (norm-preserving) and right vector p per seed
    delta_astra = {}
    q_vec = {}
    p_vec = {}
    for s in SEEDS:
        ow = cache["orig_models"][s].correction[0].weight.detach().clone()
        asd = torch.load(CKPT_DIR / f"model_807_duallock_astra/seed{s}.pt", map_location="cpu", weights_only=True)
        dw = asd["correction.0.weight"] - ow
        delta_astra[s] = dw
        p = torch.from_numpy(ed_npz[f"{s}_p"]).float()
        p = p / p.norm()
        p_vec[s] = p
        # d_sum = q_eff @ p^T => q_eff = d_sum @ p
        q_vec[s] = dw[:, 256:320] @ p

    # Ablation A: Naive constant shift for k >= 2 (matched to discovery median shift)
    pred_naive_const = orig_ens + np.where(cc >= 2, target_med_shift, 0.0)

    # Ablation B: Naive linear (k-1) shift (matched to discovery median shift)
    med_km1 = float(np.median(cc[disc_multi] - 1))
    pred_naive_km1 = orig_ens + np.maximum(cc - 1, 0) * (target_med_shift / med_km1)

    # Ablation C: Gate ONLY (No SVD training-subspace projection -> raw discovery mean z)
    unit_gate_nosvd = {}
    for s in SEEDS:
        ci = cache["corr_input"][s]
        z_disc = ci[disc_multi, 256:320] - ci[disc_multi, 320:384]
        u_raw = z_disc.mean(axis=0)
        u_raw = torch.from_numpy(u_raw / (np.linalg.norm(u_raw) + 1e-12)).float()
        # Ensure sign aligns with positive inner product on discovery mean (same sign convention as p)
        dw = torch.zeros_like(delta_astra[s])
        dw[:, 256:320] = torch.outer(q_vec[s], u_raw)
        dw[:, 320:384] = -torch.outer(q_vec[s], u_raw)
        unit_gate_nosvd[s] = dw
    scale_nosvd = calibrate_scale_to_target_median(
        cache["orig_models"], cache["norms"], cache["graph_base"], cache["corr_input"],
        unit_gate_nosvd, orig_ens, disc_multi, target_med_shift,
    )
    pred_gate_nosvd = predict_with_custom_delta_w(
        cache["orig_models"], cache["norms"], cache["graph_base"], cache["corr_input"],
        {s: scale_nosvd * unit_gate_nosvd[s] for s in SEEDS},
    )

    # Ablation D: SVD ONLY (No sum-mean antisymmetric gate -> same sign on sum and mean)
    unit_svd_nogate = {}
    for s in SEEDS:
        dw = torch.zeros_like(delta_astra[s])
        dw[:, 256:320] = torch.outer(q_vec[s], p_vec[s])
        dw[:, 320:384] = torch.outer(q_vec[s], p_vec[s])
        unit_svd_nogate[s] = dw
    scale_nogate = calibrate_scale_to_target_median(
        cache["orig_models"], cache["norms"], cache["graph_base"], cache["corr_input"],
        unit_svd_nogate, orig_ens, disc_multi, target_med_shift,
    )
    pred_svd_nogate = predict_with_custom_delta_w(
        cache["orig_models"], cache["norms"], cache["graph_base"], cache["corr_input"],
        {s: scale_nogate * unit_svd_nogate[s] for s in SEEDS},
    )

    # Historical frozen variants
    variants = {
        "original": orig_ens,
        "v2_r84_coarse": np.mean([cache["variant_seed_preds"]["v2_r84"][s] for s in SEEDS], axis=0),
        "v3_c01_spectator": np.mean([cache["variant_seed_preds"]["v3_c01"][s] for s in SEEDS], axis=0),
        "v4_r41_mech_dev": np.mean([cache["variant_seed_preds"]["v4_r41"][s] for s in SEEDS], axis=0),
        "ablation_naive_const_kge2": pred_naive_const,
        "ablation_naive_linear_km1": pred_naive_km1,
        "ablation_gate_only_no_svd": pred_gate_nosvd,
        "ablation_svd_only_no_gate": pred_svd_nogate,
        "astra_dual_lock": astra_ens,
    }

    part_masks = {
        "train": subparts == "train",
        "val_old": subparts == "val_old",
        "test_old": subparts == "test_old",
        "explore_discovery": subparts == "explore_discovery",
        "explore_replication": subparts == "explore_replication",
        "confirm": subparts == "confirm",
        "final_500": subparts == "final_500",
    }

    summary = {"discovery_target_median_shift": target_med_shift, "scale_gate_nosvd": scale_nosvd, "scale_svd_nogate": scale_nogate, "variants": {}}
    for vname, pred in variants.items():
        summary["variants"][vname] = {
            pname: summarize_metrics(pred, orig_ens, y, cc, pm)
            for pname, pm in part_masks.items()
        }
    return summary


# ==============================================================================
# 4. Spectral Anatomy, Within-k=2 Proof, V3/V4 Subspace Angles & Chem Decoding
# ==============================================================================

def spectral_and_subspace_analysis(meta: list[dict], cache: dict, ed_npz: np.lib.npyio.NpzFile) -> dict:
    """Quantify complement energy ratio across splits, cross-seed alignment, within-k=2 error correlation, and V3/V4 angles."""
    y = np.array([r["target_kcal_mol"] for r in meta], dtype=np.float64)
    cc = np.array([r["contactCount"] for r in meta], dtype=np.int64)
    subparts = np.array([r["subpartition"] for r in meta])
    orig_ens = np.mean([cache["orig_seed_preds"][s] for s in SEEDS], axis=0)
    signed_err = orig_ens - y

    part_names = ["train", "val_old", "test_old", "explore_discovery", "explore_replication", "confirm", "final_500"]
    complement_ratios = {p: {} for p in part_names}
    per_seed_scores = {}
    per_seed_unit_scores = {}
    weight_spectrum = {}
    angles_vs_v3_v4 = {}

    for s in SEEDS:
        ci = cache["corr_input"][s]
        z = ci[:, 256:320] - ci[:, 320:384]  # (N, 64) = (k-1)*mean_d
        d_mean = ci[:, 320:384]
        basis = ed_npz[f"{s}_basis"]  # (r, 64), orthonormal rows
        p = ed_npz[f"{s}_p"]
        p = p / np.linalg.norm(p)

        # Projection onto complement
        z_in = (z @ basis.T) @ basis
        z_perp = z - z_in
        norm2 = np.sum(z ** 2, axis=1) + 1e-12
        perp_frac = np.sum(z_perp ** 2, axis=1) / norm2
        score = z @ p  # exact scalar driving Astra's rank-1 gate
        unit_score = d_mean @ p  # strictly independent of (k-1)!
        per_seed_scores[s] = score
        per_seed_unit_scores[s] = unit_score

        for pname in part_names:
            m = (subparts == pname) & (cc >= 2)
            complement_ratios[pname][str(s)] = {
                "n_multi": int(m.sum()),
                "mean_perp_energy_frac": float(perp_frac[m].mean()),
                "median_perp_energy_frac": float(np.median(perp_frac[m])),
                "mean_score": float(score[m].mean()),
                "median_score": float(np.median(score[m])),
                "mean_abs_score": float(np.abs(score[m]).mean()),
            }

        # Pre-edit weight projection onto train subspace vs complement
        ow = cache["orig_models"][s].correction[0].weight.detach().numpy()
        w_diff = ow[:, 256:320] - ow[:, 320:384]  # (64, 64) antisymmetric component of original weight
        w_in = (w_diff @ basis.T) @ basis
        w_perp = w_diff - w_in
        r_dim = basis.shape[0]
        weight_spectrum[str(s)] = {
            "train_subspace_rank": int(r_dim),
            "complement_dim": int(64 - r_dim),
            "orig_wdiff_in_energy_per_dim": float(np.sum(w_in ** 2) / r_dim),
            "orig_wdiff_perp_energy_per_dim": float(np.sum(w_perp ** 2) / (64 - r_dim)),
            "orig_wdiff_p_norm": float(np.linalg.norm(w_diff @ p)),
        }

        # Cosine angles between Astra's p and V3 spectator / V4 third-state directions
        v3d = np.load(CKPT_DIR / f"model_807_prior_edits/v3_mechanism/directions{s}.npz")
        v3_full = v3d["correctionInputDirection"]  # (451,)
        v3_z = v3_full[256:320] - v3_full[320:384]
        v3_z_norm = float(np.linalg.norm(v3_z))
        v3_cos_z = float(np.dot(p, v3_z) / (v3_z_norm + 1e-12)) if v3_z_norm > 1e-12 else 0.0
        # Also V3 contact sum & mean separately
        v3_csum_cos = float(np.dot(p, v3_full[256:320]) / (np.linalg.norm(v3_full[256:320]) + 1e-12))

        v4p = np.load(CKPT_DIR / f"model_807_prior_edits/v4_probe/seed{s}.npz")
        # slots [128, 384] => local [128:192] is contact_sum, [192:256] is contact_mean
        def _cos_v4(vec256):
            vz = vec256[128:192] - vec256[192:256]
            vsum = vec256[128:192]
            return {
                "cos_in_z_diff": float(np.dot(p, vz) / (np.linalg.norm(vz) + 1e-12)),
                "cos_in_contact_sum": float(np.dot(p, vsum) / (np.linalg.norm(vsum) + 1e-12)),
                "frac_in_train_95_subspace_z": float(np.linalg.norm(basis @ (vz / (np.linalg.norm(vz) + 1e-12))) ** 2),
            }

        deform_b = v4p["deformationBasis"]  # (4, 256)
        deform_z = np.stack([b[128:192] - b[192:256] for b in deform_b], axis=0)
        # Orthonormalize deform_z
        Q_def, _ = np.linalg.qr(deform_z.T)
        def_proj_p = float(np.linalg.norm(Q_def.T @ p))

        angles_vs_v3_v4[str(s)] = {
            "v3_spectator_cos_in_z": v3_cos_z,
            "v3_spectator_cos_in_contact_sum": v3_csum_cos,
            "v3_spectator_z_norm_share_of_451": float(v3_z_norm / (np.linalg.norm(v3_full) + 1e-12)),
            "v4_li_selective": _cos_v4(v4p["liSelectiveDirection"]),
            "v4_li_principal": _cos_v4(v4p["liPrincipalDirection"]),
            "v4_deformation_4d_projection_of_p": def_proj_p,
        }

    ens_score = np.mean([per_seed_scores[s] for s in SEEDS], axis=0)
    ens_unit_score = np.mean([per_seed_unit_scores[s] for s in SEEDS], axis=0)

    # Cross-seed alignment (basis-invariant scalar scores across 3 independent seeds!)
    cross_seed = {}
    for label, m in [
        ("final_500_multi", (subparts == "final_500") & (cc >= 2)),
        ("final_500_k_eq_2", (subparts == "final_500") & (cc == 2)),
        ("confirm_multi", (subparts == "confirm") & (cc >= 2)),
        ("discovery_multi", (subparts == "explore_discovery") & (cc >= 2)),
    ]:
        pairs = {}
        for i in range(len(SEEDS)):
            for j in range(i + 1, len(SEEDS)):
                s1, s2 = SEEDS[i], SEEDS[j]
                rho, pv = stats.spearmanr(per_seed_scores[s1][m], per_seed_scores[s2][m])
                pairs[f"{s1}_vs_{s2}"] = {"spearman_r": float(rho), "p": float(pv)}
        cross_seed[label] = {"n": int(m.sum()), "pairs": pairs}

    # Within-k=2 vs all-multi correlation with original signed error!
    within_k_corr = {}
    for label, m in [
        ("discovery_multi_all", (subparts == "explore_discovery") & (cc >= 2)),
        ("discovery_k_eq_2", (subparts == "explore_discovery") & (cc == 2)),
        ("confirm_multi_all", (subparts == "confirm") & (cc >= 2)),
        ("confirm_k_eq_2", (subparts == "confirm") & (cc == 2)),
        ("final_500_multi_all", (subparts == "final_500") & (cc >= 2)),
        ("final_500_k_eq_2", (subparts == "final_500") & (cc == 2)),
        ("final_500_k_ge_3", (subparts == "final_500") & (cc >= 3)),
    ]:
        if m.sum() < 5:
            continue
        rho_s, p_s = stats.spearmanr(ens_score[m], signed_err[m])
        r_s, pr_s = stats.pearsonr(ens_score[m], signed_err[m])
        rho_u, p_u = stats.spearmanr(ens_unit_score[m], signed_err[m])
        within_k_corr[label] = {
            "n": int(m.sum()),
            "score_vs_signed_err_spearman": float(rho_s),
            "score_vs_signed_err_spearman_p": float(p_s),
            "score_vs_signed_err_pearson": float(r_s),
            "score_vs_signed_err_pearson_p": float(pr_s),
            "unit_score_vs_signed_err_spearman": float(rho_u),
            "unit_score_vs_signed_err_spearman_p": float(p_u),
            "per_seed_spearman": {
                str(s): float(stats.spearmanr(per_seed_scores[s][m], signed_err[m])[0]) for s in SEEDS
            },
        }

    return {
        "complement_ratios": complement_ratios,
        "weight_spectrum": weight_spectrum,
        "angles_vs_v3_v4": angles_vs_v3_v4,
        "cross_seed_score_alignment": cross_seed,
        "within_k_error_correlations": within_k_corr,
        "ens_score": ens_score,
        "ens_unit_score": ens_unit_score,
        "per_seed_scores": per_seed_scores,
    }


def decode_chemistry_and_failures(
    meta: list[dict],
    samples: dict,
    cache: dict,
    spec: dict,
) -> tuple[dict, pd.DataFrame]:
    """Reverse-decode algebraic score s_OOD into classical chemical & 3D geometry descriptors and dissect failures."""
    # Build training Morgan fingerprints for novelty computation
    train_fps = []
    for r in meta:
        if r["subpartition"] == "train":
            m = Chem.MolFromSmiles(r["smiles"])
            train_fps.append(MORGAN_GEN.GetFingerprint(m))

    y = np.array([r["target_kcal_mol"] for r in meta], dtype=np.float64)
    orig_ens = np.mean([cache["orig_seed_preds"][s] for s in SEEDS], axis=0)
    astra_ens = np.mean([cache["variant_seed_preds"]["astra"][s] for s in SEEDS], axis=0)
    gb_ens = np.mean(
        [cache["graph_base"][s] * cache["norms"][s]["energyStd"] + cache["norms"][s]["energyMean"] for s in SEEDS],
        axis=0,
    )
    cd_orig_ens = np.mean([cache["corr_delta_orig"][s] * cache["norms"][s]["energyStd"] for s in SEEDS], axis=0)
    seed_std_orig = np.std([cache["orig_seed_preds"][s] for s in SEEDS], axis=0)

    rows = []
    for i, r in enumerate(meta):
        feat = extract_chem_geom_features(r["id"], r["smiles"], samples[r["id"]], train_fps)
        feat["partition"] = r["partition"]
        feat["subpartition"] = r["subpartition"]
        feat["target"] = float(y[i])
        feat["orig_pred"] = float(orig_ens[i])
        feat["astra_pred"] = float(astra_ens[i])
        feat["orig_signed_err"] = float(orig_ens[i] - y[i])
        feat["astra_signed_err"] = float(astra_ens[i] - y[i])
        feat["orig_abs_err"] = float(abs(orig_ens[i] - y[i]))
        feat["astra_abs_err"] = float(abs(astra_ens[i] - y[i]))
        feat["delta_abs_err"] = float(abs(astra_ens[i] - y[i]) - abs(orig_ens[i] - y[i]))
        feat["pred_move"] = float(astra_ens[i] - orig_ens[i])
        feat["s_ood_score"] = float(spec["ens_score"][i])
        feat["s_ood_unit_score"] = float(spec["ens_unit_score"][i])
        feat["graph_base_kcal"] = float(gb_ens[i])
        feat["corr_delta_orig_kcal"] = float(cd_orig_ens[i])
        feat["seed_std_orig"] = float(seed_std_orig[i])
        rows.append(feat)

    df = pd.DataFrame(rows)

    chem_cols = [
        "heavy_atoms", "mol_wt", "fsp3", "tpsa", "logp", "ring_count", "arom_ring_count",
        "rot_bonds", "hbd", "hba", "num_N", "num_O", "num_F", "num_S", "num_P",
        "min_gasteiger_q", "max_gasteiger_q", "mean_contact_en", "mean_contact_q", "min_contact_q",
        "contact_has_N", "contact_has_O", "contact_has_S", "contact_has_F",
        "contact_n_count", "contact_o_count",
        "has_non_amide_amine", "has_amide", "has_ether", "has_carbonyl",
        "has_hydroxyl", "has_sulfone_sulfoxide", "has_nitrile", "has_aromatic_N",
    ]
    geom_cols = [
        "contact_count", "deform_rmsd", "min_li_dist", "mean_li_dist", "max_li_dist",
        "mean_bite_angle", "min_bite_angle", "mean_donor_dist",
    ]
    novelty_cols = ["max_train_tanimoto"]
    all_desc = chem_cols + geom_cols + novelty_cols

    decoding = {}
    for subset_name, sub_df in [
        ("final_500_multi", df[(df["subpartition"] == "final_500") & (df["contact_count"] >= 2)].copy()),
        ("final_500_k_eq_2", df[(df["subpartition"] == "final_500") & (df["contact_count"] == 2)].copy()),
        ("all_ood_multi", df[df["subpartition"].isin(["explore_discovery", "explore_replication", "confirm", "final_500"]) & (df["contact_count"] >= 2)].copy()),
    ]:
        # Univariate Spearman vs s_ood_score and vs orig_signed_err
        uni = []
        for col in all_desc:
            vals = sub_df[col].values.astype(np.float64)
            ok = np.isfinite(vals)
            if ok.sum() < 10 or np.std(vals[ok]) < 1e-12:
                continue
            r_score, p_score = stats.spearmanr(vals[ok], sub_df["s_ood_score"].values[ok])
            r_err, p_err = stats.spearmanr(vals[ok], sub_df["orig_signed_err"].values[ok])
            uni.append({
                "descriptor": col,
                "spearman_with_s_ood": float(r_score),
                "p_s_ood": float(p_score),
                "spearman_with_orig_err": float(r_err),
                "p_orig_err": float(p_err),
            })
        uni.sort(key=lambda x: abs(x["spearman_with_s_ood"]), reverse=True)

        # Multivariate predictability (5-fold CV R2) of s_ood_score from classical descriptors
        def _cv_r2(cols, target_col):
            X = sub_df[cols].copy().fillna(sub_df[cols].median())
            # drop zero-variance
            keep = [c for c in cols if X[c].std() > 1e-12]
            Xv = StandardScaler().fit_transform(X[keep].values)
            yv = sub_df[target_col].values
            kf = KFold(n_splits=5, shuffle=True, random_state=20261127)
            ridge_pred = cross_val_predict(RidgeCV(alphas=np.logspace(-2, 4, 25)), Xv, yv, cv=kf)
            rf_pred = cross_val_predict(RandomForestRegressor(n_estimators=200, max_depth=6, random_state=20261127), Xv, yv, cv=kf)
            r2_ridge = float(1.0 - np.sum((yv - ridge_pred) ** 2) / np.sum((yv - yv.mean()) ** 2))
            r2_rf = float(1.0 - np.sum((yv - rf_pred) ** 2) / np.sum((yv - yv.mean()) ** 2))
            return {"ridge_cv_r2": r2_ridge, "rf_cv_r2": r2_rf, "ridge_pred": ridge_pred}

        r2_chem = _cv_r2(chem_cols, "s_ood_score")
        r2_geom = _cv_r2(geom_cols, "s_ood_score")
        r2_all = _cv_r2(all_desc, "s_ood_score")
        r2_err_from_all = _cv_r2(all_desc, "orig_signed_err")

        # Partial correlation of s_ood_score with orig_signed_err controlling for ALL classical descriptors (via CV residuals!)
        s_resid = sub_df["s_ood_score"].values - r2_all["ridge_pred"]
        e_resid = sub_df["orig_signed_err"].values - r2_err_from_all["ridge_pred"]
        part_rho, part_p = stats.spearmanr(s_resid, e_resid)
        part_r, part_pr = stats.pearsonr(s_resid, e_resid)

        # Contact motif breakdown
        motif_stats = []
        for motif, grp in sub_df.groupby("contact_motif"):
            if len(grp) < 3:
                continue
            motif_stats.append({
                "contact_motif": str(motif),
                "n": int(len(grp)),
                "mean_s_ood": float(grp["s_ood_score"].mean()),
                "orig_mae": float(grp["orig_abs_err"].mean()),
                "astra_mae": float(grp["astra_abs_err"].mean()),
                "delta_mae": float(grp["delta_abs_err"].mean()),
                "orig_bias": float(grp["orig_signed_err"].mean()),
                "improved": int((grp["delta_abs_err"] < -1e-9).sum()),
                "worsened": int((grp["delta_abs_err"] > 1e-9).sum()),
            })
        motif_stats.sort(key=lambda x: x["n"], reverse=True)

        decoding[subset_name] = {
            "n": int(len(sub_df)),
            "top_univariate_descriptors": uni[:15],
            "explain_s_ood_from_chem_only": {k: v for k, v in r2_chem.items() if k != "ridge_pred"},
            "explain_s_ood_from_geom_only": {k: v for k, v in r2_geom.items() if k != "ridge_pred"},
            "explain_s_ood_from_all_classical": {k: v for k, v in r2_all.items() if k != "ridge_pred"},
            "explain_orig_err_from_all_classical": {k: v for k, v in r2_err_from_all.items() if k != "ridge_pred"},
            "partial_corr_s_ood_vs_err_after_all_classical": {
                "spearman_r": float(part_rho),
                "spearman_p": float(part_p),
                "pearson_r": float(part_r),
                "pearson_p": float(part_pr),
            },
            "by_contact_motif": motif_stats,
        }

    # Failure-case anatomy on final_500 multi-contact (116 improved vs 29 worsened)
    f500_m = df[(df["subpartition"] == "final_500") & (df["contact_count"] >= 2)].copy()
    worsened = f500_m[f500_m["delta_abs_err"] > 1e-9].copy()
    improved = f500_m[f500_m["delta_abs_err"] < -1e-9].copy()
    # Classify worsened into wrong_direction vs overshoot
    # wrong_direction: orig_signed_err and pred_move have SAME sign (moving further away from target)
    wrong_dir = worsened[(worsened["orig_signed_err"] * worsened["pred_move"]) > 0]
    overshoot = worsened[(worsened["orig_signed_err"] * worsened["pred_move"]) <= 0]

    failure_anatomy = {
        "final_500_multi_n": int(len(f500_m)),
        "improved_n": int(len(improved)),
        "worsened_n": int(len(worsened)),
        "worsened_wrong_direction_n": int(len(wrong_dir)),
        "worsened_overshoot_n": int(len(overshoot)),
        "improved_orig_bias_mean": float(improved["orig_signed_err"].mean()),
        "worsened_orig_bias_mean": float(worsened["orig_signed_err"].mean()),
        "worsened_orig_neg_err_count": int((worsened["orig_signed_err"] < 0).sum()),
        "worsened_s_ood_mean": float(worsened["s_ood_score"].mean()),
        "improved_s_ood_mean": float(improved["s_ood_score"].mean()),
        "worsened_by_motif": worsened["contact_motif"].value_counts().to_dict(),
        "worsened_has_sulfur_n": int(worsened["contact_has_S"].sum()),
        "worsened_has_non_amide_amine_n": int(worsened["has_non_amide_amine"].sum()),
        "improved_has_non_amide_amine_n": int(improved["has_non_amide_amine"].sum()),
        "top_5_improved": improved.sort_values("delta_abs_err").head(5)[
            ["id", "smiles", "contact_motif", "deform_rmsd", "s_ood_score", "orig_signed_err", "astra_signed_err", "delta_abs_err"]
        ].to_dict(orient="records"),
        "top_5_worsened": worsened.sort_values("delta_abs_err", ascending=False).head(5)[
            ["id", "smiles", "contact_motif", "deform_rmsd", "s_ood_score", "orig_signed_err", "astra_signed_err", "delta_abs_err"]
        ].to_dict(orient="records"),
    }

    return {"chemistry_decoding": decoding, "failure_anatomy": failure_anatomy}, df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full WSP mechanistic dissection.")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print("Loading partitions and frozen checkpoints...")
    meta, samples = load_all_partitions()
    cache = eval_models_and_cache(meta, samples)
    ed_npz = np.load(CKPT_DIR / "model_807_duallock_astra/edit_directions.npz")

    print("Running 2x2 + naive scalar ablations...")
    ablations = run_ablations(meta, cache, ed_npz)

    print("Running spectral complement & V3/V4 subspace angle analysis...")
    spec = spectral_and_subspace_analysis(meta, cache, ed_npz)

    print("Reverse-decoding algebraic vector p into chemistry & 3D geometry...")
    chem_fail, df = decode_chemistry_and_failures(meta, samples, cache, spec)

    result = {
        "ablations": ablations,
        "spectral_and_subspace": {
            k: v for k, v in spec.items() if k not in ("ens_score", "ens_unit_score", "per_seed_scores")
        },
        "chemistry_decoding": chem_fail["chemistry_decoding"],
        "failure_anatomy": chem_fail["failure_anatomy"],
    }

    out_json = args.out_dir / "dissection_results.json"
    out_csv = args.out_dir / "per_molecule_dissection.csv"
    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    df.to_csv(out_csv, index=False)

    # Print crisp executive summary table to stdout
    print("\n=== 1. HEAD-TO-HEAD & 2x2 ABLATION TABLE (MAE in kcal/mol) ===")
    hdr = f"{'Variant':28s} | {'Train':>7s} {'Tr-M':>7s} | {'Test82':>7s} {'Well30':>7s} | {'Conf':>7s} | {'F500':>7s} {'F500-S':>7s} {'F500-M':>7s} {'RMSE':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for vname, vp in ablations["variants"].items():
        tr = vp["train"]
        te = vp["test_old"]
        co = vp["confirm"]
        f5 = vp["final_500"]
        print(
            f"{vname:28s} | {tr['edit_mae']:7.3f} {tr['multi']['edit_mae']:7.3f} | "
            f"{te['edit_mae']:7.3f} {te['well_le1']['delta_mae']:+7.3f} | "
            f"{co['edit_mae']:7.3f} | {f5['edit_mae']:7.3f} {f5['single']['edit_mae']:7.3f} "
            f"{f5['multi']['edit_mae']:7.3f} {f5['edit_rmse']:7.3f}"
        )

    print("\n=== 2. WITHIN-k=2 & CROSS-SEED INTRINSIC GEOMETRY ===")
    for k, v in spec["within_k_error_correlations"].items():
        print(f"  {k:22s} (n={v['n']:3d}): score Spearman={v['score_vs_signed_err_spearman']:+.3f} (p={v['score_vs_signed_err_spearman_p']:.2e}) | unit_score Spearman={v['unit_score_vs_signed_err_spearman']:+.3f}")
    print("  Cross-seed alignment (final_500 k=2):", spec["cross_seed_score_alignment"]["final_500_k_eq_2"])

    print("\n=== 3. SPECTRAL COMPLEMENT ENERGY RATIO (mean across 3 seeds) ===")
    for p, sd in spec["complement_ratios"].items():
        mean_f = np.mean([sd[str(s)]["mean_perp_energy_frac"] for s in SEEDS])
        mean_sc = np.mean([sd[str(s)]["mean_score"] for s in SEEDS])
        print(f"  {p:22s}: perp_energy_frac={mean_f:.4f} | mean_s_ood={mean_sc:+.4f}")

    print("\n=== 4. CHEMISTRY DECODING (final_500 multi & k=2) ===")
    for sname in ("final_500_multi", "final_500_k_eq_2"):
        cd = chem_fail["chemistry_decoding"][sname]
        print(f"  [{sname}, n={cd['n']}]")
        print("    CV R2 predicting s_ood from chem_only:", cd["explain_s_ood_from_chem_only"])
        print("    CV R2 predicting s_ood from geom_only:", cd["explain_s_ood_from_geom_only"])
        print("    CV R2 predicting s_ood from ALL classical:", cd["explain_s_ood_from_all_classical"])
        print("    Partial corr (s_ood vs orig_err | ALL classical):", cd["partial_corr_s_ood_vs_err_after_all_classical"])
        print("    Top 6 descriptors correlated with s_ood:")
        for drow in cd["top_univariate_descriptors"][:6]:
            print(f"      {drow['descriptor']:24s}: r(s_ood)={drow['spearman_with_s_ood']:+.3f} (p={drow['p_s_ood']:.1e}) | r(err)={drow['spearman_with_orig_err']:+.3f}")

    print("\n=== 5. ANGLES VS V3 SPECTATOR & V4 THIRD-STATE PROBES ===")
    print(json.dumps(spec["angles_vs_v3_v4"], indent=2))

    print("\n=== 6. FAILURE ANATOMY (final_500 multi) ===")
    fa = chem_fail["failure_anatomy"]
    print(f"  Improved={fa['improved_n']}, Worsened={fa['worsened_n']} (wrong_dir={fa['worsened_wrong_direction_n']}, overshoot={fa['worsened_overshoot_n']})")
    print(f"  Orig bias: improved={fa['improved_orig_bias_mean']:+.2f}, worsened={fa['worsened_orig_bias_mean']:+.2f} (orig_err<0 count in worsened: {fa['worsened_orig_neg_err_count']})")
    print("  Saved:", out_json, out_csv)


if __name__ == "__main__":
    main()
