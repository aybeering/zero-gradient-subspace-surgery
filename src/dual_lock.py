"""
[INPUT]: depends on numpy and torch tensors extracted from the dual-state fusion layer input
[OUTPUT]: exports label-free SVD complement builder, antisymmetric Dual-Lock rank-1 weight surgery constructor, and spectral phase diagnostics
[POS]: clean standalone mathematical implementation of the paper's Dual-Lock Subspace Surgery operator
[PROTOCOL]: Update this header on change, then check GEMINI.md
"""

from __future__ import annotations

import numpy as np
import torch

CONTACT_SUM_SLICE = slice(256, 320)
CONTACT_MEAN_SLICE = slice(320, 384)


def extract_gated_difference(correction_input: np.ndarray) -> np.ndarray:
    """Compute the antisymmetric architectural kernel feature z = sum - mean = (k - 1) * mean_d.

    For every single-contact (k = 1) or zero-contact (k = 0) molecule, z is identically zero.
    """
    return correction_input[:, CONTACT_SUM_SLICE] - correction_input[:, CONTACT_MEAN_SLICE]


def fit_training_manifold_basis(z_train_multi: np.ndarray, energy_threshold: float = 0.95) -> np.ndarray:
    """Compute orthonormal basis U_train spanning `energy_threshold` of training Frobenius norm.

    Uses zero-label SVD on multi-contact training representations z = (k - 1) * mean_d.
    Returns an array of shape (r, D) with orthonormal rows.
    """
    _, singular_values, vt = np.linalg.svd(z_train_multi, full_matrices=False)
    cum_energy = np.cumsum(singular_values ** 2) / (np.sum(singular_values ** 2) + 1e-12)
    rank = int(np.searchsorted(cum_energy, energy_threshold)) + 1
    return vt[:rank].copy()


def project_onto_complement(z: np.ndarray, basis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project z onto the orthogonal complement of `basis` and return (z_perp, rho_perp)."""
    z_in = (z @ basis.T) @ basis
    z_perp = z - z_in
    rho_perp = np.sum(z_perp ** 2, axis=1) / (np.sum(z ** 2, axis=1) + 1e-12)
    return z_perp, rho_perp


def build_complement_direction(z_ood_multi: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Construct the unit-norm label-free OOD complement direction p in V_train_95^perp."""
    z_perp, _ = project_onto_complement(z_ood_multi, basis)
    p = z_perp.mean(axis=0)
    p = p - basis.T @ (basis @ p)  # re-orthogonalize for numerical precision
    norm = float(np.linalg.norm(p))
    if norm < 1e-12:
        raise ValueError("Vanishing complement projection; OOD cohort lies inside training manifold.")
    return p / norm


def construct_dual_lock_delta_w(
    weight_shape: tuple[int, int],
    q: torch.Tensor,
    p: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    """Construct the rank-1 antisymmetric Dual-Lock weight update Delta W.

    Delta W[:, 256:320] = +alpha * outer(q, p)
    Delta W[:, 320:384] = -alpha * outer(q, p)
    All other entries are strictly zero (1,024 / 211,395 parameters when q has 8 active rows).
    """
    p_unit = p.float() / (p.float().norm() + 1e-12)
    block = float(alpha) * torch.outer(q.float(), p_unit)
    dw = torch.zeros(weight_shape, dtype=torch.float32)
    dw[:, CONTACT_SUM_SLICE] = block
    dw[:, CONTACT_MEAN_SLICE] = -block
    return dw


def verify_dual_lock_invariants(
    orig_weight: torch.Tensor,
    edited_weight: torch.Tensor,
    basis: np.ndarray,
    p: np.ndarray,
    tol: float = 1e-5,
) -> dict[str, float | int | bool]:
    """Audit exact parameter sparsity, antisymmetry, rank-1 structure, and complement orthogonality."""
    dw = (edited_weight - orig_weight).detach().cpu()
    dw_sum = dw[:, CONTACT_SUM_SLICE]
    dw_mean = dw[:, CONTACT_MEAN_SLICE]

    mask_outside = torch.ones_like(dw, dtype=torch.bool)
    mask_outside[:, CONTACT_SUM_SLICE] = False
    mask_outside[:, CONTACT_MEAN_SLICE] = False

    max_outside = float(dw[mask_outside].abs().max().item())
    max_antisym_err = float((dw_sum + dw_mean).abs().max().item())
    sv = torch.linalg.svdvals(dw_sum)
    rank1_energy_frac = float((sv[0] ** 2 / (sv.pow(2).sum() + 1e-12)).item())
    active_rows = int((dw_sum.abs().max(dim=1).values > 1e-12).sum().item())
    nonzero_params = int((dw.abs() > 1e-12).sum().item())
    p_unit = p / (np.linalg.norm(p) + 1e-12)
    orth_leakage = float(np.linalg.norm(basis @ p_unit))

    return {
        "active_rows": active_rows,
        "nonzero_params": nonzero_params,
        "max_outside_blocks": max_outside,
        "max_antisymmetry_error": max_antisym_err,
        "rank1_energy_frac": rank1_energy_frac,
        "basis_orthogonality_error": orth_leakage,
        "passed": (
            max_outside <= tol
            and max_antisym_err <= tol
            and rank1_energy_frac >= 1.0 - 1e-6
            and orth_leakage <= tol
        ),
    }
