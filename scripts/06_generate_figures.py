"""
[INPUT]: depends on verified JSON/CSV results under results/ and precomputed landscape/sweep artifacts under data/wsp_807_zinc/
[OUTPUT]: generates 4 publication-grade vector PDF figures (plus optional 300-dpi PNG previews) under figures/
[POS]: standalone deterministic figure generator (Stage 6) under scripts/
[PROTOCOL]: Update this header on change, then check GEMINI.md
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

import argparse
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.paths import FIGURES_DIR as FIG_DIR, RESULTS_DIR as DISSECT_DIR, WSP_DATA_DIR  # noqa: E402

REPORT_DIR = WSP_DATA_DIR
WSP_WORK = WSP_DATA_DIR
SAVE_PNG = False

# Colorblind-conscious academic palette (Okabe-Ito + refined Morandi neutral inks)
C = {
    "ink": "#1B2430",
    "sub": "#475569",
    "muted": "#94A3B8",
    "grid": "#E8ECF1",
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "teal": "#009E73",
    "orange": "#D55E00",
    "amber": "#E69F00",
    "purple": "#7A5195",
    "crimson": "#B83A4B",
    "slate": "#5B7083",
    "sage": "#2E7D5B",
    "sage_light": "#CBE5D8",
    "terra_light": "#F2D5C2",
}

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
        "font.size": 7.6,
        "axes.titlesize": 8.0,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.2,
        "axes.linewidth": 0.72,
        "axes.edgecolor": "#64748B",
        "xtick.major.width": 0.68,
        "ytick.major.width": 0.68,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_DIR / f"{stem}.pdf"
    fig.savefig(pdf_path, facecolor="white")
    if SAVE_PNG:
        png_path = FIG_DIR / f"{stem}.png"
        fig.savefig(png_path, dpi=300, facecolor="white")
        print(f"Saved {pdf_path.name} + {png_path.name}")
    else:
        print(f"Saved {pdf_path.name}")
    plt.close(fig)


def add_panel_label(fig: plt.Figure, ax: plt.Axes, label: str, dx: float = -0.045, dy: float = 0.025) -> None:
    """Place panel letter cleanly in figure coordinates above the top-left of ax."""
    pos = ax.get_position()
    fig.text(
        pos.x0 + dx, pos.y1 + dy, label,
        fontsize=9.5, fontweight="bold", color=C["ink"],
        va="bottom", ha="left",
    )


# ==============================================================================
# Figure 1: Exact Loss Landscapes + Orthogonality to Physical-Chemistry Probes
# ==============================================================================

def make_fig1(dissect: dict) -> None:
    ls = np.load(REPORT_DIR / "real_loss_landscape_61x61.npz")
    betas, alphas = ls["betas"], ls["alphas"]
    L_s, L_m = ls["L_single"], ls["L_multi"]
    B, A = np.meshgrid(betas, alphas)
    ib0, ia0 = int(np.argmin(np.abs(betas))), int(np.argmin(np.abs(alphas)))
    ib1, ia1 = int(np.argmin(np.abs(betas - 1.0))), int(np.argmin(np.abs(alphas - 1.0)))

    cmap_s = LinearSegmentedColormap.from_list("s_map", ["#EEF4F8", "#D4E3EE", "#B1C9DC", "#D7ACA5", "#C46974"])
    cmap_m = LinearSegmentedColormap.from_list("m_map", ["#D5E8DC", "#ECF2E7", "#F6EFE2", "#E6C5AA", "#C8845E"])

    fig = plt.figure(figsize=(6.5, 2.55), dpi=300)
    ax1 = fig.add_axes([0.075, 0.19, 0.225, 0.67])
    ax2 = fig.add_axes([0.365, 0.19, 0.225, 0.67])
    ax3 = fig.add_axes([0.725, 0.19, 0.260, 0.67])

    lv1 = np.linspace(5.2, 7.6, 13)
    ax1.contourf(B, A, L_s, levels=lv1, cmap=cmap_s, extend="both", zorder=1)
    ax1.contour(B, A, L_s, levels=[5.4, 5.8, 6.2, 6.6, 7.0], colors="#5B7083", linewidths=0.55, alpha=0.65, zorder=2)

    lv2 = np.linspace(7.8, 13.4, 15)
    ax2.contourf(B, A, L_m, levels=lv2, cmap=cmap_m, extend="both", zorder=1)
    ax2.contour(B, A, L_m, levels=[8.0, 9.0, 10.0, 11.0, 12.0, 13.0], colors="#7B624E", linewidths=0.55, alpha=0.65, zorder=2)

    for ax, lab, title, vo, va, vu, note, note_col in [
        (ax1, "a", "Single-contact loss (n=355)", L_s[ia0, ib0], L_s[ia1, ib0], L_s[ia0, ib1], "Flat kernel\n$\\Delta = 0.00$", C["blue"]),
        (ax2, "b", "Multi-contact loss (n=145)", L_m[ia0, ib0], L_m[ia1, ib0], L_m[ia0, ib1], "Steep descent\n$-2.49$ kcal/mol", C["sage"]),
    ]:
        ax.axvline(0, color="#64748B", lw=0.6, ls=":", zorder=3)
        ax.axhline(0, color="#64748B", lw=0.6, ls=":", zorder=3)
        ax.annotate("", xy=(1.0, 0.0), xytext=(0.0, 0.0), arrowprops=dict(arrowstyle="-|>", color=C["crimson"], lw=1.6, ls="--", mutation_scale=9.5), zorder=6)
        ax.annotate("", xy=(0.0, 1.0), xytext=(0.0, 0.0), arrowprops=dict(arrowstyle="-|>", color=C["sage"], lw=1.9, mutation_scale=10.5), zorder=7)
        ax.scatter([0.0], [0.0], s=26, facecolor="white", edgecolor=C["ink"], lw=1.2, zorder=9)
        ax.scatter([0.0], [1.0], s=34, facecolor=C["sage"], edgecolor="white", lw=0.8, zorder=10)
        ax.scatter([1.0], [0.0], s=28, facecolor=C["crimson"], edgecolor="white", lw=0.8, zorder=9)

        ax.text(0.06, -0.16, f"Orig {vo:.2f}", fontsize=6.2, fontweight="bold", color=C["ink"], ha="left", va="center", zorder=11)
        ax.text(0.08, 1.04, f"Dual-Lock {va:.2f}", fontsize=6.2, fontweight="bold", color=C["sage"], ha="left", va="center", zorder=11)
        ax.text(
            0.96, 0.14, f"{vu:.2f}", fontsize=6.2, fontweight="bold", color=C["crimson"],
            ha="center", va="bottom", bbox=dict(boxstyle="round,pad=0.12", facecolor="white", alpha=0.86, edgecolor="none"), zorder=11
        )
        ax.text(0.62, 0.62, note, fontsize=6.3, fontweight="bold", color=note_col, ha="center", va="center", zorder=11)
        ax.set_title(title, fontsize=7.6, fontweight="bold", color=C["ink"], pad=5)
        ax.set_xlim(-0.22, 1.24)
        ax.set_ylim(-0.26, 1.24)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xlabel(r"Ungated axis $\beta$", fontsize=7.1, color=C["crimson"], fontweight="bold", labelpad=2)
        add_panel_label(fig, ax, lab, dx=-0.042, dy=0.025)

    ax1.set_ylabel(r"Dual-Lock axis $\alpha$", fontsize=7.1, color=C["sage"], fontweight="bold", labelpad=2)

    # Panel (c) Orthogonality of physics probes vs Dual-Lock p
    ang = dissect["spectral_and_subspace"]["angles_vs_v3_v4"]
    seeds = ["20260906", "20260907", "20260908"]
    probes = [
        ("V3 spectator\n(physics)", [abs(ang[s]["v3_spectator_cos_in_z"]) for s in seeds], [np.nan] * 3),
        ("V4 Li-princ.\n(3rd-state)", [abs(ang[s]["v4_li_principal"]["cos_in_z_diff"]) for s in seeds], [ang[s]["v4_li_principal"]["frac_in_train_95_subspace_z"] for s in seeds]),
        ("V4 Li-select.\n(3rd-state)", [abs(ang[s]["v4_li_selective"]["cos_in_z_diff"]) for s in seeds], [ang[s]["v4_li_selective"]["frac_in_train_95_subspace_z"] for s in seeds]),
        ("V4 deform.\n(4D basis)", [ang[s]["v4_deformation_4d_projection_of_p"] for s in seeds], [np.nan] * 3),
        ("Dual-Lock p\n(OOD SVD)", [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]),
    ]
    y_pos = np.arange(len(probes))
    h = 0.34
    align_means = [float(np.mean(p[1])) for p in probes]
    in_tr_means = [float(np.nanmean(p[2])) if not np.all(np.isnan(p[2])) else np.nan for p in probes]

    ax3.barh(y_pos - h / 2, align_means, height=h, color=C["sage"], alpha=0.88, label=r"$|\mathrm{Proj.\ on\ } p|$", zorder=3)
    for i, m in enumerate(in_tr_means):
        if np.isfinite(m):
            ax3.barh(y_pos[i] + h / 2, m, height=h, color=C["orange"], alpha=0.82, label=r"Energy in $V_{\mathrm{train},95\%}$" if i == 1 else None, zorder=3)

    for i, p in enumerate(probes):
        ax3.scatter(p[1], [y_pos[i] - h / 2] * 3, color=C["ink"], s=8, zorder=5)
        if not np.all(np.isnan(p[2])):
            ax3.scatter(p[2], [y_pos[i] + h / 2] * 3, color="#7C2D12", s=8, zorder=5)

    for i in range(4):
        xmax = max(probes[i][1])
        ax3.text(xmax + 0.035, y_pos[i] - h / 2, f"{align_means[i]:.2f}", va="center", ha="left", fontsize=6.1, fontweight="bold", color=C["sage"])
    for i in (1, 2):
        xmax = max(probes[i][2])
        ax3.text(xmax + 0.03, y_pos[i] + h / 2, f"{in_tr_means[i]*100:.0f}%", va="center", ha="left", fontsize=6.0, color=C["orange"], fontweight="bold")
    ax3.text(0.035, y_pos[4] + h / 2, r"0% (strict $\perp$)", va="center", ha="left", fontsize=6.0, color=C["orange"], fontweight="bold")

    ax3.set_yticks(y_pos)
    ax3.set_yticklabels([p[0] for p in probes], fontsize=6.2, color=C["ink"])
    ax3.invert_yaxis()
    ax3.set_xlim(0, 1.20)
    ax3.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax3.set_xlabel("Subspace alignment / energy", fontsize=7.1, color=C["ink"], labelpad=2)
    ax3.set_title("Physics probes vs. Dual-Lock $p$", fontsize=7.6, fontweight="bold", color=C["ink"], pad=5)
    ax3.grid(axis="x", color=C["grid"], lw=0.65, zorder=0)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor=C["grid"], loc="lower right", fontsize=5.6, bbox_to_anchor=(1.0, 0.22), borderpad=0.25)
    add_panel_label(fig, ax3, "c", dx=-0.095, dy=0.025)

    save_fig(fig, "fig1_mechanism_landscape")


# ==============================================================================
# Figure 2: Causal Controls + Full Pareto Frontier + Blind KDE
# ==============================================================================

def make_fig2(dissect: dict, grad_res: dict) -> None:
    dose_df = pd.read_csv(WSP_WORK / "dose_response.csv")
    ctrl_df = pd.read_csv(WSP_WORK / "direction_controls.csv")
    f500_npz = np.load(REPORT_DIR / "final500_predictions.npz")

    fig = plt.figure(figsize=(6.5, 2.85), dpi=300)
    ax1 = fig.add_axes([0.075, 0.18, 0.240, 0.68])
    ax2 = fig.add_axes([0.395, 0.18, 0.345, 0.68])
    ax3 = fig.add_axes([0.785, 0.18, 0.200, 0.68])

    # Panel (a) Dose-response + controls
    doses = dose_df["dose"].values
    ens_d = dose_df["ensemble_delta"].values
    ens_se = dose_df["ensemble_se"].values
    multi_d = dose_df["multi_delta"].values

    ax1.axhline(0, color=C["muted"], lw=0.75, ls="--", zorder=1)
    ax1.plot(doses, multi_d, color=C["sage"], lw=1.6, marker="o", ms=3.8, label="Multi-contact", zorder=4)
    ax1.errorbar(doses, ens_d, yerr=ens_se, color=C["blue"], lw=1.4, marker="s", ms=3.5, capsize=2.2, label=r"All ($\pm$SE)", zorder=5)
    ax1.scatter([4.0], [multi_d[-1]], s=60, facecolors="none", edgecolors=C["crimson"], lw=1.2, zorder=6)

    rand_vals = ctrl_df[ctrl_df["direction"].str.startswith("random")]["delta"].values
    rev_val = float(ctrl_df[ctrl_df["direction"] == "reverse"]["delta"].iloc[0])
    ax1.scatter(np.full_like(rand_vals, 4.0) + np.linspace(-0.24, 0.24, 5), rand_vals, color=C["slate"], marker="x", s=18, lw=0.95, label="5 random (same norm)", zorder=6)
    ax1.scatter([4.0], [rev_val], color=C["crimson"], marker="^", s=28, label=r"Reverse ($-p$)", zorder=6)
    ax1.annotate(f"Rev {rev_val:+.2f}", xy=(3.88, rev_val), xytext=(1.55, 1.02), fontsize=6.0, fontweight="bold", color=C["crimson"],
                 arrowprops=dict(arrowstyle="-|>", color=C["crimson"], lw=0.75))
    ax1.annotate("Dose 4\n(-2.89)", xy=(3.85, multi_d[-1] + 0.05), xytext=(2.55, -1.70), fontsize=6.0, fontweight="bold", color=C["sage"],
                 ha="center", arrowprops=dict(arrowstyle="-|>", color=C["sage"], lw=0.75))

    ax1.set_title("Discovery controls (n=208)", fontsize=7.6, fontweight="bold", color=C["ink"], pad=5)
    ax1.set_xlabel("Physical dose (label-free)", fontsize=7.1, color=C["ink"])
    ax1.set_ylabel(r"$\Delta$MAE (kcal/mol)", fontsize=7.1, color=C["ink"])
    ax1.set_xticks([-1, 0, 1, 2, 4])
    ax1.set_ylim(-3.35, 1.48)
    ax1.grid(axis="y", color=C["grid"], lw=0.65, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, loc="lower left", fontsize=5.5, handlelength=1.2, labelspacing=0.20)
    add_panel_label(fig, ax1, "a", dx=-0.050, dy=0.025)

    # Panel (b) Pareto Frontier with zero-overlap annotated placements
    v = dissect["ablations"]["variants"]
    g = grad_res

    pts = [
        ("Orig", 0.0, v["original"]["final_500"]["edit_mae"], "orig", (0.06, 6.84), "left"),
        ("V3 (spect.)", v["v3_c01_spectator"]["test_old"]["well_le1"]["delta_mae"], v["v3_c01_spectator"]["final_500"]["edit_mae"], "hist", (0.14, 7.36), "left"),
        ("V2 (34%)", v["v2_r84_coarse"]["test_old"]["well_le1"]["delta_mae"], v["v2_r84_coarse"]["final_500"]["edit_mae"], "hist", (0.49, 8.63), "right"),
        ("V4 (r41)", v["v4_r41_mech_dev"]["test_old"]["well_le1"]["delta_mae"], v["v4_r41_mech_dev"]["final_500"]["edit_mae"], "hist", (1.09, 5.73), "center"),
        ("Const k>=2", v["ablation_naive_const_kge2"]["test_old"]["well_le1"]["delta_mae"], v["ablation_naive_const_kge2"]["final_500"]["edit_mae"], "ablat", (0.76, 6.66), "left"),
        ("Linear k-1", v["ablation_naive_linear_km1"]["test_old"]["well_le1"]["delta_mae"], v["ablation_naive_linear_km1"]["final_500"]["edit_mae"], "ablat", (0.76, 6.32), "left"),
        ("Gate only", v["ablation_gate_only_no_svd"]["test_old"]["well_le1"]["delta_mae"], v["ablation_gate_only_no_svd"]["final_500"]["edit_mae"], "ablat", (0.17, 6.62), "left"),
        ("SVD only", v["ablation_svd_only_no_gate"]["test_old"]["well_le1"]["delta_mae"], v["ablation_svd_only_no_gate"]["final_500"]["edit_mae"], "ablat", (0.50, 6.89), "center"),
        ("Dual-Lock\n(0-grad)", v["astra_dual_lock"]["test_old"]["well_le1"]["delta_mae"], v["astra_dual_lock"]["final_500"]["edit_mae"], "astra", (-0.04, 5.88), "left"),
        ("Grad-1", g["grad1_same1024_adam"]["partitions"]["test_old"]["well_dmae"], g["grad1_same1024_adam"]["partitions"]["final_500"]["edit_mae"], "grad", (1.38, 6.26), "right"),
        ("Grad-2", g["grad2_full_head_adam"]["partitions"]["test_old"]["well_dmae"], g["grad2_full_head_adam"]["partitions"]["final_500"]["edit_mae"], "grad", (1.46, 5.60), "right"),
        ("Grad-3 (gated)", g["grad3_gated_same1024_adam"]["partitions"]["test_old"]["well_dmae"], g["grad3_gated_same1024_adam"]["partitions"]["final_500"]["edit_mae"], "grad", (0.43, 6.08), "left"),
        ("Grad-4 (replay)", g["grad4_replay_full_head_adam"]["partitions"]["test_old"]["well_dmae"], g["grad4_replay_full_head_adam"]["partitions"]["final_500"]["edit_mae"], "grad_oracle", (0.44, 5.66), "left"),
    ]

    ax2.axhline(v["original"]["final_500"]["edit_mae"], color=C["muted"], lw=0.7, ls="--", zorder=1)
    ax2.axvline(0.0, color=C["muted"], lw=0.7, ls="--", zorder=1)
    ax2.axvspan(-0.08, 0.14, ymin=0.0, ymax=0.52, color=C["sage_light"], alpha=0.28, zorder=0)

    style_map = {
        "orig": dict(marker="s", s=30, color=C["ink"], edgecolor="white", lw=0.5, label="Original"),
        "hist": dict(marker="X", s=32, color=C["crimson"], edgecolor="white", lw=0.45, label="Prior edits (V2–V4)"),
        "ablat": dict(marker="^", s=32, color=C["amber"], edgecolor=C["ink"], lw=0.45, label="Single-lock / scalar"),
        "grad": dict(marker="D", s=26, color=C["purple"], edgecolor="white", lw=0.45, label="Supervised Adam"),
        "grad_oracle": dict(marker="D", s=28, facecolors="white", edgecolors=C["purple"], lw=1.1, label="Replay Adam (oracle)"),
        "astra": dict(marker="*", s=105, color=C["sage"], edgecolor=C["ink"], lw=0.55, label="Dual-Lock (0-grad)"),
    }
    seen = set()
    for lbl, x, y, grp, (tx, ty), ha in pts:
        kw = dict(style_map[grp])
        if grp in seen:
            kw.pop("label", None)
        seen.add(grp)
        ax2.scatter([x], [y], zorder=8 if grp == "astra" else 6, **kw)
        fcol = C["sage"] if grp == "astra" else (C["purple"] if grp.startswith("grad") else (C["crimson"] if grp == "hist" else C["ink"]))
        fw = "bold" if grp in ("astra", "grad_oracle") else "normal"
        # Draw subtle connector line if label moved away from marker
        dist = np.hypot((tx - x) / 1.8, (ty - y) / 3.5)
        ap = dict(arrowstyle="-", color=C["muted"], lw=0.55) if dist > 0.045 else None
        ax2.annotate(lbl, xy=(x, y), xytext=(tx, ty), fontsize=5.5, color=fcol, fontweight=fw, ha=ha, va="center", arrowprops=ap, zorder=9)

    ax2.set_xlim(-0.09, 1.72)
    ax2.set_ylim(5.45, 8.95)
    ax2.set_xlabel(r"ID collateral: Well30 $\Delta$MAE (kcal/mol)", fontsize=7.0, color=C["ink"])
    ax2.set_ylabel("Blind final_500 MAE (kcal/mol)", fontsize=7.1, color=C["ink"])
    ax2.set_title("Blind gain vs. ID forgetting Pareto", fontsize=7.6, fontweight="bold", color=C["ink"], pad=5)
    ax2.grid(color=C["grid"], lw=0.6, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor=C["grid"], loc="upper right", fontsize=5.2, handletextpad=0.25, borderpad=0.28, labelspacing=0.18)
    add_panel_label(fig, ax2, "b", dx=-0.055, dy=0.025)

    # Panel (c) Blind final_500 multi-contact KDE
    y = f500_npz["target"]
    o = f500_npz["orig_pred"]
    e = f500_npz["edit_pred"]
    multi = f500_npz["contact_count"] >= 2
    err_o = o[multi] - y[multi]
    err_e = e[multi] - y[multi]
    grid = np.linspace(-15, 32, 350)
    kde_o = gaussian_kde(err_o)(grid)
    kde_e = gaussian_kde(err_e)(grid)

    ax3.axvline(0, color=C["muted"], lw=0.75, ls=":", zorder=1)
    ax3.plot(grid, kde_o, color=C["orange"], lw=1.5, label=f"Orig ({np.median(err_o):+.1f})", zorder=4)
    ax3.fill_between(grid, 0, kde_o, color=C["terra_light"], alpha=0.48, zorder=2)
    ax3.plot(grid, kde_e, color=C["sage"], lw=1.6, label=f"Dual-Lock ({np.median(err_e):+.1f})", zorder=5)
    ax3.fill_between(grid, 0, kde_e, color=C["sage_light"], alpha=0.52, zorder=3)
    ax3.annotate("", xy=(np.median(err_e), kde_e.max() * 1.05), xytext=(np.median(err_o), kde_e.max() * 1.05),
                 arrowprops=dict(arrowstyle="-|>", color=C["crimson"], lw=1.2))
    ax3.text(0.98, 0.72, "116 / 145\n(80% win)\nSingle $\\Delta$=0", transform=ax3.transAxes,
             fontsize=5.8, fontweight="bold", color=C["sage"], ha="right", va="top",
             bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.80, edgecolor="none"))

    ax3.set_title("Multi shift (n=145)", fontsize=7.6, fontweight="bold", color=C["ink"], pad=5)
    ax3.set_xlabel(r"Signed error $\hat{y} - y$", fontsize=7.1, color=C["ink"])
    ax3.set_yticks([])
    ax3.set_xlim(-14, 30)
    ax3.set_ylim(0, max(kde_o.max(), kde_e.max()) * 1.32)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.spines["left"].set_visible(False)
    ax3.legend(frameon=False, loc="upper right", fontsize=5.5, handlelength=1.1, labelspacing=0.18)
    add_panel_label(fig, ax3, "c", dx=-0.034, dy=0.025)

    save_fig(fig, "fig2_blind_pareto")


# ==============================================================================
# Figure 3: Reverse-Decoding Algebraic Vector p into Chemistry & Failure Motifs
# ==============================================================================

def make_fig3(dissect: dict, mol_df: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(6.5, 2.85), dpi=300)
    ax1 = fig.add_axes([0.075, 0.18, 0.230, 0.68])
    ax2 = fig.add_axes([0.445, 0.18, 0.255, 0.68])
    ax3 = fig.add_axes([0.795, 0.18, 0.190, 0.68])

    # Panel (a) Constant k = 2 scatter
    k2 = mol_df[(mol_df["subpartition"] == "final_500") & (mol_df["contact_count"] == 2)].copy()
    imp = k2["delta_abs_err"] < -1e-9
    wor = k2["delta_abs_err"] > 1e-9

    ax1.axhline(0, color=C["muted"], lw=0.65, ls="--", zorder=1)
    ax1.axvline(0, color=C["muted"], lw=0.65, ls="--", zorder=1)
    ax1.scatter(k2.loc[imp, "s_ood_score"], k2.loc[imp, "orig_signed_err"], s=14, color=C["sage"], alpha=0.82, edgecolors="white", lw=0.25, label=f"Imp ({imp.sum()})", zorder=4)
    ax1.scatter(k2.loc[wor, "s_ood_score"], k2.loc[wor, "orig_signed_err"], s=16, color=C["crimson"], marker="^", alpha=0.85, edgecolors="white", lw=0.25, label=f"Wor ({wor.sum()})", zorder=5)

    slope, intercept = np.polyfit(k2["s_ood_score"], k2["orig_signed_err"], 1)
    xs = np.linspace(k2["s_ood_score"].min(), k2["s_ood_score"].max(), 50)
    ax1.plot(xs, slope * xs + intercept, color=C["ink"], lw=1.1, zorder=6)

    ax1.text(
        0.04, 0.96, "k = 2 only (n=107)\n$\\rho = +0.384$ (p=4.5e-5)\n3-seed $\\rho = 0.70$–0.73",
        transform=ax1.transAxes, fontsize=5.6, fontweight="bold", color=C["ink"],
        va="top", ha="left", bbox=dict(boxstyle="round,pad=0.20", facecolor="#F8FAFC", edgecolor=C["grid"], lw=0.55),
    )
    ax1.set_title("Constant k = 2 (blind)", fontsize=7.6, fontweight="bold", color=C["ink"], pad=5)
    ax1.set_xlabel(r"Algebraic score $\langle p, \bar{d}\rangle$", fontsize=7.0, color=C["ink"])
    ax1.set_ylabel(r"Orig. signed error $\hat{y}_0 - y$", fontsize=7.0, color=C["ink"])
    ax1.grid(color=C["grid"], lw=0.6, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", loc="lower right", fontsize=5.4, handletextpad=0.15, borderpad=0.15)
    add_panel_label(fig, ax1, "a", dx=-0.052, dy=0.025)

    # Panel (b) Classical descriptors vs s_OOD
    cd = dissect["chemistry_decoding"]["final_500_multi"]
    uni_map = {d["descriptor"]: d for d in cd["top_univariate_descriptors"]}
    items = [
        ("Contact N", abs(uni_map["contact_n_count"]["spearman_with_s_ood"]), abs(uni_map["contact_n_count"]["spearman_with_orig_err"])),
        ("Non-amide N", abs(uni_map["has_non_amide_amine"]["spearman_with_s_ood"]), abs(uni_map["has_non_amide_amine"]["spearman_with_orig_err"])),
        (r"sp$^3$ (fsp3)", abs(uni_map["fsp3"]["spearman_with_s_ood"]), abs(uni_map["fsp3"]["spearman_with_orig_err"])),
        ("Contact q", abs(uni_map["mean_contact_q"]["spearman_with_s_ood"]), abs(uni_map["mean_contact_q"]["spearman_with_orig_err"])),
        ("Deform. RMSD", abs(uni_map["deform_rmsd"]["spearman_with_s_ood"]), abs(uni_map["deform_rmsd"]["spearman_with_orig_err"])),
        ("Tanimoto", abs(uni_map["max_train_tanimoto"]["spearman_with_s_ood"]), abs(uni_map["max_train_tanimoto"]["spearman_with_orig_err"])),
        ("Contacts k", abs(uni_map["contact_count"]["spearman_with_s_ood"]), abs(uni_map["contact_count"]["spearman_with_orig_err"])),
        (r"$s_{\mathrm{OOD}}$ (alg.)", np.nan, dissect["spectral_and_subspace"]["within_k_error_correlations"]["final_500_multi_all"]["score_vs_signed_err_spearman"]),
        (r"$s_{\mathrm{OOD}}$ resid.", np.nan, cd["partial_corr_s_ood_vs_err_after_all_classical"]["spearman_r"]),
    ]
    yp = np.arange(len(items))
    h = 0.36
    for i, (lbl, rs, re) in enumerate(items):
        if np.isfinite(rs):
            ax2.barh(yp[i] - h / 2, rs, height=h, color=C["sky"], alpha=0.90, label=r"$|\rho|$ vs $s_{\mathrm{OOD}}$" if i == 0 else None, zorder=3)
            ax2.barh(yp[i] + h / 2, re, height=h, color=C["orange"], alpha=0.85, label=r"$|\rho|$ vs DFT err" if i == 0 else None, zorder=3)
        else:
            col = C["sage"] if i == 7 else C["blue"]
            ax2.barh(yp[i], re, height=0.58, color=col, alpha=0.92, zorder=4)
            tag = f"+{re:.3f}\n(p=1.9e-8)" if i == 7 else f"+{re:.3f}\n(p=0.001)"
            ax2.text(re + 0.02, yp[i], tag, va="center", ha="left", fontsize=5.2, fontweight="bold", color=col, linespacing=1.05)

    ax2.axhline(6.5, color=C["muted"], lw=0.7, ls=":")
    ax2.set_yticks(yp)
    ax2.set_yticklabels([x[0] for x in items], fontsize=6.1, color=C["ink"])
    ax2.invert_yaxis()
    ax2.set_xlim(0, 0.78)
    ax2.set_xlabel(r"$|\mathrm{Spearman\ }\rho|$ (n=145 multi)", fontsize=7.0, color=C["ink"])
    ax2.set_title(r"Classical descriptors vs. $s_{\mathrm{OOD}}$", fontsize=7.6, fontweight="bold", color=C["ink"], pad=5)
    ax2.grid(axis="x", color=C["grid"], lw=0.6, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor=C["grid"], loc="center right", bbox_to_anchor=(1.0, 0.44), fontsize=5.4, borderpad=0.22)
    add_panel_label(fig, ax2, "b", dx=-0.105, dy=0.025)

    # Panel (c) Chelation motif breakdown
    motifs = sorted(cd["by_contact_motif"], key=lambda m: m["delta_mae"])
    my = np.arange(len(motifs))
    dvals = [m["delta_mae"] for m in motifs]
    cols = [C["sage"] if d < 0 else C["crimson"] for d in dvals]
    ax3.axvline(0, color=C["ink"], lw=0.75, zorder=2)
    ax3.barh(my, dvals, height=0.62, color=cols, alpha=0.88, zorder=3)

    for i, m in enumerate(motifs):
        dv = m["delta_mae"]
        ratio = f"{m['improved']}/{m['n']}"
        if dv < 0:
            ax3.text(dv - 0.22, my[i], ratio, va="center", ha="right", fontsize=5.4, color=C["ink"])
        else:
            ax3.text(dv + 0.22, my[i], ratio, va="center", ha="left", fontsize=5.4, color=C["crimson"])

    ax3.set_yticks(my)
    ax3.set_yticklabels([f"{m['contact_motif']} ({m['n']})" for m in motifs], fontsize=5.9, color=C["ink"])
    ax3.invert_yaxis()
    ax3.set_xlim(-10.0, 3.3)
    ax3.set_xlabel(r"$\Delta$MAE (kcal/mol)", fontsize=7.0, color=C["ink"])
    ax3.set_title("By donor motif (win/n)", fontsize=7.6, fontweight="bold", color=C["ink"], pad=5)
    ax3.grid(axis="x", color=C["grid"], lw=0.6, zorder=0)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    add_panel_label(fig, ax3, "c", dx=-0.075, dy=0.025)

    save_fig(fig, "fig3_chemistry_decoding")


# ==============================================================================
# Figure 4: Four-Regime Spectral Phase-Boundary Law
# ==============================================================================

def make_fig4(dissect: dict, tr2430: dict, lit_zs: dict, lit_nat: dict) -> None:
    fig = plt.figure(figsize=(6.5, 2.75), dpi=300)
    ax1 = fig.add_axes([0.072, 0.20, 0.245, 0.66])
    ax2 = fig.add_axes([0.452, 0.20, 0.218, 0.66])
    ax3 = fig.add_axes([0.755, 0.20, 0.232, 0.66])

    # Panel (a) Complement energy leakage across 807 vs 2430
    cr = dissect["spectral_and_subspace"]["complement_ratios"]
    s807 = ["20260906", "20260907", "20260908"]
    s2430 = ["20261105", "20261106", "20261107"]

    bars_a = [
        ("807\nTr", np.mean([cr["train"][s]["mean_perp_energy_frac"] for s in s807]) * 100, C["slate"]),
        ("807\nT82", np.mean([cr["test_old"][s]["mean_perp_energy_frac"] for s in s807]) * 100, C["slate"]),
        ("807\nZINC", np.mean([cr["final_500"][s]["mean_perp_energy_frac"] for s in s807]) * 100, C["sage"]),
        ("807\nLit", lit_zs["multi"]["mean_perp_frac"] * 100, C["teal"]),
        ("2430\nTr", np.mean([tr2430["bamboo2430_V1_fresh"]["spectral"][s]["perp_frac_train"] for s in s2430]) * 100, C["amber"]),
        ("2430\nT243", np.mean([tr2430["bamboo2430_V1_fresh"]["spectral"][s]["perp_frac_test"] for s in s2430]) * 100, C["orange"]),
    ]
    x = np.arange(len(bars_a))
    ax1.bar(x, [b[1] for b in bars_a], width=0.64, color=[b[2] for b in bars_a], alpha=0.90, zorder=3)
    for xi, (_, val, col) in enumerate(bars_a):
        ax1.text(xi, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=col)
    ax1.axvline(3.5, color=C["muted"], lw=0.75, ls="--")
    ax1.text(1.5, 42.5, "807\nrank95=17–19", ha="center", va="top", fontsize=5.4, fontweight="bold", color=C["ink"])
    ax1.text(4.55, 42.5, "2430\nrank=34–36", ha="center", va="top", fontsize=5.4, fontweight="bold", color=C["orange"])

    ax1.set_xticks(x)
    ax1.set_xticklabels([b[0] for b in bars_a], fontsize=5.7)
    ax1.set_ylim(0, 45)
    ax1.set_ylabel(r"Complement energy $\rho_\perp$ (%)", fontsize=7.0, color=C["ink"])
    ax1.set_title("Spectral protrusion vs. scaling", fontsize=7.5, fontweight="bold", color=C["ink"], pad=5)
    ax1.grid(axis="y", color=C["grid"], lw=0.6, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    add_panel_label(fig, ax1, "a", dx=-0.050, dy=0.025)

    # Panel (b) Forest plot across cohorts
    f500_a = dissect["ablations"]["variants"]["astra_dual_lock"]["final_500"]
    rows_b = [
        ("ZINC F500 (500)", f500_a["delta_mae"], f500_a["ci95"][0], f500_a["ci95"][1], C["sage"]),
        ("Lit523 all (0-shot)", lit_zs["overall"]["delta_mae"], lit_zs["overall"]["ci95"][0], lit_zs["overall"]["ci95"][1], C["teal"]),
        ("Lit523 multi (347)", lit_zs["multi"]["delta_mae"], lit_zs["multi"]["ci95"][0], lit_zs["multi"]["ci95"][1], C["teal"]),
        ("Lit523 single (176)", lit_zs["single"]["delta_mae"], lit_zs["single"]["ci95"][0], lit_zs["single"]["ci95"][1], C["blue"]),
        (r"HetLit $p_{\mathrm{lit}}$ (246)", lit_nat["eval_lit_blind"]["delta_mae"], lit_nat["eval_lit_blind"]["ci95"][0], lit_nat["eval_lit_blind"]["ci95"][1], C["slate"]),
        ("2430-V1 (243)", tr2430["bamboo2430_V1_fresh"]["nominated_eval"]["test"]["all"]["delta_mae"],
         tr2430["bamboo2430_V1_fresh"]["nominated_eval"]["test"]["ci95_all"][0],
         tr2430["bamboo2430_V1_fresh"]["nominated_eval"]["test"]["ci95_all"][1], C["orange"]),
        ("2430-V2 (243)", tr2430["bamboo2430_V2_warmStart"]["nominated_eval"]["test"]["all"]["delta_mae"],
         tr2430["bamboo2430_V2_warmStart"]["nominated_eval"]["test"]["ci95_all"][0],
         tr2430["bamboo2430_V2_warmStart"]["nominated_eval"]["test"]["ci95_all"][1], C["orange"]),
    ]
    yb = np.arange(len(rows_b))
    ax2.axvline(0.0, color=C["ink"], lw=0.75, ls="--", zorder=2)
    for i, (lbl, dm, lo, hi, col) in enumerate(rows_b):
        ax2.plot([lo, hi], [yb[i], yb[i]], color=col, lw=1.7, zorder=3)
        ax2.scatter([dm], [yb[i]], color=col, s=22, edgecolor="white", lw=0.45, zorder=4)
        txt = f"{dm:+.2f}" if abs(dm) > 1e-4 else "0.00"
        ax2.text(
            hi + 0.04, yb[i], txt, va="center", ha="left", fontsize=5.6, fontweight="bold", color=col,
            bbox=dict(boxstyle="round,pad=0.05", facecolor="white", alpha=0.82, edgecolor="none"), zorder=5,
        )

    ax2.set_yticks(yb)
    ax2.set_yticklabels([r[0] for r in rows_b], fontsize=5.9, color=C["ink"])
    ax2.invert_yaxis()
    ax2.set_xlim(-1.02, 0.48)
    ax2.set_xticks([-1.0, -0.5, 0.0, 0.4])
    ax2.set_xlabel(r"Blind $\Delta$MAE, 95% CI", fontsize=7.0, color=C["ink"])
    ax2.set_title("Cross-domain & scaling test", fontsize=7.5, fontweight="bold", color=C["ink"], pad=5)
    ax2.grid(axis="x", color=C["grid"], lw=0.6, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    add_panel_label(fig, ax2, "b", dx=-0.105, dy=0.025)

    # Panel (c) Four-regime diagnostic phase map
    p_tr_807 = float(np.mean([cr["train"][s]["mean_perp_energy_frac"] for s in s807]))
    p_z_807 = float(np.mean([cr["final_500"][s]["mean_perp_energy_frac"] for s in s807]))
    p_tr_2430 = float(np.mean([tr2430["bamboo2430_V1_fresh"]["spectral"][s]["perp_frac_train"] for s in s2430]))
    p_te_2430 = float(np.mean([tr2430["bamboo2430_V1_fresh"]["spectral"][s]["perp_frac_test"] for s in s2430]))
    p_tr_v2 = float(np.mean([tr2430["bamboo2430_V2_warmStart"]["spectral"][s]["perp_frac_train"] for s in s2430]))
    p_te_v2 = float(np.mean([tr2430["bamboo2430_V2_warmStart"]["spectral"][s]["perp_frac_test"] for s in s2430]))

    regimes = [
        (r"A: 807$\to$ZINC" + "\n(-10.3%)", p_z_807 / p_tr_807, 0.569, C["sage"], 85, (2.75, 0.47), "right"),
        (r"B: 807$\to$Lit523" + "\n(0-shot, -3.4%)", lit_zs["multi"]["mean_perp_frac"] / p_tr_807, lit_zs["multi"]["score_vs_err_spearman"], C["teal"], 54, (3.45, 0.31), "right"),
        (r"C: 807$\to$HetLit" + "\n(null)", lit_zs["multi"]["mean_perp_frac"] / p_tr_807, abs(lit_nat["unlabeled_score_vs_err"]["disc_multi_spearman"]), C["slate"], 38, (3.30, 0.04), "right"),
        ("D1: 2430-V1\n(null)", p_te_2430 / p_tr_2430, abs(tr2430["bamboo2430_V1_fresh"]["ens_score_vs_err"]["val_multi_spearman"]), C["orange"], 38, (0.85, 0.25), "left"),
        ("D2: 2430-V2\n(null)", p_te_v2 / p_tr_v2, abs(tr2430["bamboo2430_V2_warmStart"]["ens_score_vs_err"]["val_multi_spearman"]), C["amber"], 38, (1.30, 0.01), "left"),
    ]
    ax3.axvspan(2.0, 4.2, ymin=0.22, ymax=1.0, color=C["sage_light"], alpha=0.30, zorder=0)
    ax3.axvline(2.0, color=C["muted"], lw=0.7, ls="--", zorder=1)
    ax3.axhline(0.12, color=C["muted"], lw=0.7, ls="--", zorder=1)
    ax3.text(4.02, 0.65, "Editable\nphase", ha="right", va="top", fontsize=6.1, fontweight="bold", color=C["sage"])

    for lbl, rx, ry, col, sz, (tx, ty), ha in regimes:
        mk = "*" if lbl.startswith("A:") else ("o" if lbl.startswith("B:") else "X")
        ax3.scatter([rx], [ry], s=sz, color=col, marker=mk, edgecolor=C["ink"], lw=0.45, zorder=5)
        ax3.annotate(
            lbl, xy=(rx, ry), xytext=(tx, ty),
            fontsize=5.4, fontweight="bold" if lbl[:2] in ("A:", "B:") else "normal",
            color=col, ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color=C["muted"], lw=0.5), zorder=6,
        )

    ax3.set_xlim(0.7, 4.15)
    ax3.set_ylim(-0.04, 0.68)
    ax3.set_xlabel(r"Protrusion $\rho_\perp(\mathrm{OOD})/\rho_\perp(\mathrm{train})$", fontsize=6.8, color=C["ink"])
    ax3.set_ylabel(r"$|\mathrm{Spearman\ }\rho(s_{\mathrm{OOD}}, \mathrm{err})|$", fontsize=6.9, color=C["ink"])
    ax3.set_title("Empirical phase boundary", fontsize=7.5, fontweight="bold", color=C["ink"], pad=5)
    ax3.grid(color=C["grid"], lw=0.6, zorder=0)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    add_panel_label(fig, ax3, "c", dx=-0.055, dy=0.025)

    save_fig(fig, "fig4_four_regime_phase")


def main() -> None:
    global DISSECT_DIR, FIG_DIR, SAVE_PNG
    parser = argparse.ArgumentParser(description="Generate all 4 vector PDF figures for the paper.")
    parser.add_argument("--results-dir", type=Path, default=DISSECT_DIR)
    parser.add_argument("--figures-dir", type=Path, default=FIG_DIR)
    parser.add_argument("--png", action="store_true", help="Also emit 300-dpi PNG previews.")
    args = parser.parse_args()
    DISSECT_DIR = args.results_dir
    FIG_DIR = args.figures_dir
    SAVE_PNG = args.png

    dissect = json.loads((DISSECT_DIR / "dissection_results.json").read_text())
    grad_res = json.loads((DISSECT_DIR / "gradient_controls_results.json").read_text())
    tr2430 = json.loads((DISSECT_DIR / "transfer_2430_results.json").read_text())
    lit_zs = json.loads((DISSECT_DIR / "non_zinc_literature_blind.json").read_text())
    lit_nat = json.loads((DISSECT_DIR / "lit_native_duallock.json").read_text())
    mol_df = pd.read_csv(DISSECT_DIR / "per_molecule_dissection.csv")

    make_fig1(dissect)
    make_fig2(dissect, grad_res)
    make_fig3(dissect, mol_df)
    make_fig4(dissect, tr2430, lit_zs, lit_nat)
    print("All 4 arXiv publication figures regenerated cleanly in", FIG_DIR)


if __name__ == "__main__":
    main()
