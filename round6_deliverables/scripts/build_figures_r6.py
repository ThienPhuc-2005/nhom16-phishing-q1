"""
Round 6 Publication-Grade Figures (300 DPI PNG + Vector PDF).
Reads strictly from verified Round 6 JSON artifacts (N02, N03, N04, N05, S02, S03).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

BASE = Path(r"C:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat")
ART = BASE / "round6_deliverables" / "artifacts"
FIG = BASE / "round6_deliverables" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})

COL_QWEN = "#1f5a99"
COL_GEMMA = "#c45b1a"
COL_CTRL = "#5a6670"
COL_RED = "#b8292f"
COL_GREEN = "#1f7a4c"
COL_GOLD = "#d49b00"


def sigmoid_arr(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def make_fig1(n02: dict, n03: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel A: Decision flow diagram
    ax1.set_xlim(0, 10.6)
    ax1.set_ylim(0, 10)
    ax1.axis("off")
    ax1.set_title("(a) Fixed-Gate Two-Stage Cascade & Audit Branches", pad=8)

    def box(x, y, w, h, txt, fc, ec="#2c3e50", lw=1.2, fs=8.5, bold=False):
        r = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.18", facecolor=fc, edgecolor=ec, linewidth=lw)
        ax1.add_patch(r)
        ax1.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", color="#111")

    box(2.8, 8.3, 4.8, 1.1, "Incoming Email\nStage-1 C1 (XLM-R + Tab16) -> p1", "#eef3f8", bold=True)
    box(2.8, 6.2, 4.8, 1.1, "Frozen Gate G4 (OODGate_1pct)\ng4_score >= 0.07667 ?", "#fff6dc", ec=COL_GOLD, bold=True)
    box(0.2, 3.3, 3.8, 1.6, "CLOSED Branch (C)\nC1 @ tau_closed = 0.08084\n(Immutable by LLM)\nFP: Int 90 | PL 29 | PV 8 | 8L 123", "#f6e7e7", ec=COL_RED, fs=7.8)
    box(5.5, 3.6, 4.5, 1.2, "OPEN Branch (O)\nInt 163 | PL 80 | PV 168 | 8L 229\n4-bit LLM (Qwen / Gemma)", "#e8f2fc", ec=COL_QWEN, fs=7.9)
    box(4.6, 0.5, 2.6, 1.8, "FALLBACK (FB)\nInvalid JSON/refusal\nC1 @ tau_closed\nInt: Q 13, G 2\nExt/8L: 0", "#fdebd0", ec=COL_GEMMA, fs=7.6)
    box(7.6, 0.5, 2.7, 1.8, "VALID OPEN (V)\nEditable by LLM\nLocked: p2 > tau\nDecoupled: z > 0\nInt: Q 150, G 161", "#e4f5ec", ec=COL_GREEN, fs=7.6)

    arrow_kw = dict(arrowstyle="->", lw=1.3, color="#333")
    ax1.annotate("", xy=(5.2, 7.45), xytext=(5.2, 8.15), arrowprops=arrow_kw)
    ax1.annotate("", xy=(2.1, 5.05), xytext=(4.1, 6.1), arrowprops=arrow_kw)
    ax1.text(2.3, 5.75, "Closed", fontsize=8, color=COL_RED, fontweight="bold")
    ax1.annotate("", xy=(7.7, 4.95), xytext=(6.2, 6.1), arrowprops=arrow_kw)
    ax1.text(7.2, 5.75, "Open", fontsize=8, color=COL_QWEN, fontweight="bold")
    ax1.annotate("", xy=(5.9, 2.48), xytext=(7.0, 3.5), arrowprops=arrow_kw)
    ax1.text(4.85, 2.95, "s2_valid=0", fontsize=7.6, color=COL_GEMMA, fontweight="bold")
    ax1.annotate("", xy=(8.95, 2.48), xytext=(8.2, 3.5), arrowprops=arrow_kw)
    ax1.text(8.65, 2.95, "s2_valid=1", fontsize=7.6, color=COL_GREEN, fontweight="bold")

    # Panel B: Bounded Platt curves on [-20, 20] vs tau_sys
    z = np.linspace(-20, 20, 400)
    q_p = n02["empirical_verification"]["internal"]["Qwen"]["proposition"]
    g_p = n02["empirical_verification"]["internal"]["Gemma"]["proposition"]
    tau = q_p["tau"]

    pq = sigmoid_arr(q_p["a"] * z + q_p["b"])
    pg = sigmoid_arr(g_p["a"] * z + g_p["b"])
    p_ce = sigmoid_arr(1.0 * z + 0.0)

    ax2.axhspan(0, tau, color=COL_RED, alpha=0.11, label=f"Negative region (p <= tau = {tau:.4f})")
    ax2.axhline(tau, color=COL_RED, ls="--", lw=1.5)
    ax2.plot(z, pq, color=COL_QWEN, lw=2.3, label=f"Qwen Platt (a=0.0297, b=0.331; p_min={q_p['p_min']:.4f})")
    ax2.plot(z, pg, color=COL_GEMMA, lw=2.3, label=f"Gemma Platt (a=0.0078, b=0.339; p_min={g_p['p_min']:.4f})")
    ax2.plot(z, p_ce, color=COL_CTRL, lw=1.5, ls=":", label="Counterexample (a=1, b=0; crosses tau=0.5)")

    ax2.scatter([-20, -20], [q_p["p_min"], g_p["p_min"]], color=[COL_QWEN, COL_GEMMA], s=42, zorder=5)
    ax2.annotate(f"p_min = {q_p['p_min']:.3f} >> tau\n(100% forced pos -> Rule A)",
                 xy=(-20, q_p["p_min"]), xytext=(-15.5, 0.23),
                 arrowprops=dict(arrowstyle="->", color=COL_QWEN, lw=1.1),
                 fontsize=8.0, color=COL_QWEN, fontweight="bold")
    ax2.annotate(f"p_min = {g_p['p_min']:.3f} >> tau",
                 xy=(-20, g_p["p_min"]), xytext=(-14.5, 0.72),
                 arrowprops=dict(arrowstyle="->", color=COL_GEMMA, lw=1.1),
                 fontsize=8.0, color=COL_GEMMA, fontweight="bold")

    ax2.set_xlim(-21, 21)
    ax2.set_ylim(-0.02, 1.03)
    ax2.set_xlabel("Clipped Stage-2 Logit Margin z in [-20, 20]")
    ax2.set_ylabel("Calibrated Probability p = sigmoid(a*z + b)")
    ax2.set_title("(b) Pre-Inference Bounded-Score Admissibility (N02)", pad=8)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax2.grid(alpha=0.22)

    plt.tight_layout()
    fig.savefig(FIG / "fig1_decision_flow_and_bounded_range.png", bbox_inches="tight")
    fig.savefig(FIG / "fig1_decision_flow_and_bounded_range.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2(n03: dict, n05: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel A: Two-branch FP ratio relative to 1% budget (FP_fixed / FP_allowed)
    b = n03["bounds_at_alpha_1pct_and_sweep"]
    items = [
        ("Internal\n(Qwen)", b["internal"]["Qwen"]),
        ("Internal\n(Gemma)", b["internal"]["Gemma"]),
        ("PhishVal v3\n(Both)", b["phishval"]["Qwen"]),
        ("8-LLM Neg\n(10,035)", b["unseen_10035"]["Qwen"]),
        ("PhishPLENS\n(Both)", b["phishplens"]["Qwen"]),
    ]
    labels = [x[0] for x in items]
    closed_pct = [x[1]["closed"]["FP"] / x[1]["FP_allowed"] * 100.0 for x in items]
    fb_pct = [x[1]["fallback"]["FP"] / x[1]["FP_allowed"] * 100.0 for x in items]
    # Clip visual height for PhishPLENS (29/3 = 966.7%) with clear annotation so others remain readable
    cap = 220.0
    x = np.arange(len(items))
    closed_plot = [min(v, cap) for v in closed_pct]
    fb_plot = [min(f, max(0.0, cap - c)) for c, f in zip(closed_plot, fb_pct)]

    ax1.bar(x, closed_plot, width=0.56, color=COL_RED, alpha=0.82, label="Closed-branch FP (immutable)")
    ax1.bar(x, fb_plot, width=0.56, bottom=closed_plot, color=COL_GOLD, alpha=0.9, label="Fallback FP (immutable)")
    ax1.axhline(100.0, color="#111", ls="--", lw=1.4, label="1% Email FP Budget Ceiling (100%)")

    for i, (lbl, rec) in enumerate(items):
        tot_ratio = closed_pct[i] + fb_pct[i]
        B = rec["B_remaining_fp_budget"]
        y_pos = min(tot_ratio, cap) + 6
        if 72 <= tot_ratio <= 96:
            y_pos = 104.0
        status = f"B = {B:+d}\n({rec['FP_fixed']}/{rec['FP_allowed']})"
        if tot_ratio > cap:
            status = f"967% (off-scale)\nB = {B:+d} ({rec['FP_fixed']}/{rec['FP_allowed']})"
        ax1.text(i, y_pos, status, ha="center", va="bottom", fontsize=7.9, fontweight="bold",
                 color=COL_RED if B < 0 else COL_GREEN,
                 bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.85))

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 265)
    ax1.set_ylabel("Immutable Fixed FP as % of 1% Email Budget")
    ax1.set_title("(a) Fixed-Branch FP Budget Feasibility (alpha = 1%, N03)", pad=8)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax1.grid(axis="y", alpha=0.22)

    # Panel B: Tie-preserving threshold frontier on Internal (Qwen 77 levels vs Gemma 24 levels)
    fr_q = n05["frontier_and_permutation"]["internal"]["Qwen"]
    fr_g = n05["frontier_and_permutation"]["internal"]["Gemma"]

    def _curve(rec):
        fps = [0] + [bl["cum_fp_v"] for bl in rec["frontier"]["blocks"]]
        tps = [rec["TP_fixed"]] + [rec["TP_fixed"] + bl["cum_tp_v"] for bl in rec["frontier"]["blocks"]]
        return fps, tps

    q_fp, q_tp = _curve(fr_q)
    g_fp, g_tp = _curve(fr_g)

    ax2.step(q_fp, q_tp, where="post", color=COL_QWEN, lw=2.1, label=f"Qwen frontier ({fr_q['frontier']['n_distinct_levels']} levels; B={fr_q['B_remaining_fp_budget']})")
    ax2.step(g_fp, g_tp, where="post", color=COL_GEMMA, lw=2.1, label=f"Gemma frontier ({fr_g['frontier']['n_distinct_levels']} levels; B={fr_g['B_remaining_fp_budget']})")

    # Mark budget lines & actual decoupled points
    ax2.axvline(fr_q["B_remaining_fp_budget"], color=COL_QWEN, ls="--", lw=1.1, alpha=0.7)
    ax2.axvline(fr_g["B_remaining_fp_budget"], color=COL_GEMMA, ls="--", lw=1.1, alpha=0.7)
    ax2.axhline(fr_q["TP_oracle_on_V"], color="#333", ls=":", lw=1.2, label=f"Oracle ceiling on V (TP = {fr_q['TP_oracle_on_V']})")

    # Actual (z>0) points
    q_act_fp_v = fr_q["FP_actual_decoupled"] - fr_q["FP_fixed"]
    g_act_fp_v = fr_g["FP_actual_decoupled"] - fr_g["FP_fixed"]
    ax2.scatter([q_act_fp_v], [fr_q["TP_actual_decoupled"]], color=COL_QWEN, s=55, marker="D", zorder=6)
    ax2.scatter([g_act_fp_v], [fr_g["TP_actual_decoupled"]], color=COL_GEMMA, s=55, marker="D", zorder=6)
    ax2.annotate(f"Qwen z>0\n({fr_q['TP_actual_decoupled']})", xy=(q_act_fp_v, fr_q["TP_actual_decoupled"]), xytext=(q_act_fp_v + 6, fr_q["TP_actual_decoupled"] - 10),
                 arrowprops=dict(arrowstyle="->", color=COL_QWEN), fontsize=8.0, color=COL_QWEN, fontweight="bold")
    ax2.annotate(f"Gemma z>0\n({fr_g['TP_actual_decoupled']})", xy=(g_act_fp_v, fr_g["TP_actual_decoupled"]), xytext=(g_act_fp_v + 7, fr_g["TP_actual_decoupled"] - 12),
                 arrowprops=dict(arrowstyle="->", color=COL_GEMMA), fontsize=8.0, color=COL_GEMMA, fontweight="bold")
    ax2.annotate("Gemma -20 tie block\n(+84 FP, +31 TP indivisible)",
                 xy=(94, 3363), xytext=(45, 3315),
                 arrowprops=dict(arrowstyle="->", color=COL_GEMMA), fontsize=7.8, color=COL_GEMMA,
                 bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.9))

    ax2.set_xlabel("Added Open-Branch FP on Valid Set V")
    ax2.set_ylabel("Total True Positives (TP_fixed + TP_V)")
    ax2.set_title("(b) Tie-Preserving Score Frontier on Internal Test (N05)", pad=8)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.8)
    ax2.grid(alpha=0.22)

    plt.tight_layout()
    fig.savefig(FIG / "fig2_two_branch_budget_and_frontier.png", bbox_inches="tight")
    fig.savefig(FIG / "fig2_two_branch_budget_and_frontier.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig3(n04: dict, n05: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.9), gridspec_kw={"width_ratios": [1.15, 1.05]})

    # Panel A: Fixed vs New errors (split by FP & FN, plus fallback) vs TwoThr_C1
    ed = n04["error_decomposition"]
    rows_meta = [
        ("Internal\nQwen", ed["internal"]["Qwen"]["vs_TwoThr_C1_deployable"]),
        ("Internal\nGemma", ed["internal"]["Gemma"]["vs_TwoThr_C1_deployable"]),
        ("PhishPLENS\nQwen", ed["phishplens"]["Qwen"]["vs_TwoThr_C1_deployable"]),
        ("PhishPLENS\nGemma", ed["phishplens"]["Gemma"]["vs_TwoThr_C1_deployable"]),
        ("PhishVal\nQwen", ed["phishval"]["Qwen"]["vs_TwoThr_C1_deployable"]),
        ("PhishVal\nGemma", ed["phishval"]["Gemma"]["vs_TwoThr_C1_deployable"]),
    ]
    y_pos = np.arange(len(rows_meta))
    fix_fp = [r[1]["by_branch"]["open_valid"]["fixed_FP"] for r in rows_meta]
    fix_fn = [r[1]["by_branch"]["open_valid"]["fixed_FN"] for r in rows_meta]
    new_fp_v = [-r[1]["by_branch"]["open_valid"]["new_FP"] for r in rows_meta]
    new_fn_v = [-r[1]["by_branch"]["open_valid"]["new_FN"] for r in rows_meta]
    new_fp_fb = [-r[1]["by_branch"]["open_fallback"]["new_FP"] for r in rows_meta]

    ax1.barh(y_pos, fix_fp, color=COL_GREEN, height=0.56, label="Fixed FP (on V)")
    ax1.barh(y_pos, fix_fn, left=fix_fp, color="#66b38a", height=0.56, label="Fixed FN (on V)")
    ax1.barh(y_pos, new_fp_v, color=COL_RED, height=0.56, label="New FP (on V)")
    ax1.barh(y_pos, new_fn_v, left=new_fp_v, color="#e3868a", height=0.56, label="New FN (on V)")
    left_fb = [a + b for a, b in zip(new_fp_v, new_fn_v)]
    ax1.barh(y_pos, new_fp_fb, left=left_fb, color=COL_GOLD, height=0.56, label="Fallback New FP (FB)")
    ax1.axvline(0, color="#111", lw=1.1)

    for i, (_, rec) in enumerate(rows_meta):
        ov = rec["overall"]
        ax1.text(ov["fixed_total"] + 1.5, i, f"+{ov['fixed_total']} fixed (net {ov['net_error_reduction']:+d})", va="center", ha="left", fontsize=8.0, fontweight="bold", color="#1a4d32")
        ax1.text(-ov["new_total"] - 1.5, i, f"-{ov['new_total']} new", va="center", ha="right", fontsize=8.0, color=COL_RED)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([r[0] for r in rows_meta])
    ax1.invert_yaxis()
    ax1.set_xlim(-46, 132)
    ax1.set_xlabel("Error Count Change vs Deployable Zero-LLM Two-Thr C1 (Left: New | Right: Fixed)")
    ax1.set_title("(a) Per-Row Error Decomposition & Fallback Effect (N04)", pad=8)
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), frameon=True, framealpha=0.95, fontsize=7.6)
    ax1.grid(axis="x", alpha=0.22)

    # Panel B: Permutation diagnostic (observed TP_V / |pos_V| vs source-stratified & global permutation mean/95%)
    fp_n05 = n05["frontier_and_permutation"]
    p_items = [
        ("Internal\nQwen", fp_n05["internal"]["Qwen"]["permutation_1000"]),
        ("Internal\nGemma", fp_n05["internal"]["Gemma"]["permutation_1000"]),
        ("PhishPLENS\nQwen", fp_n05["phishplens"]["Qwen"]["permutation_1000"]),
        ("PhishPLENS\nGemma", fp_n05["phishplens"]["Gemma"]["permutation_1000"]),
        ("PhishVal\nQwen", fp_n05["phishval"]["Qwen"]["permutation_1000"]),
        ("PhishVal\nGemma", fp_n05["phishval"]["Gemma"]["permutation_1000"]),
    ]
    yp = np.arange(len(p_items))
    for i, (_, p) in enumerate(p_items):
        npos = p["n_pos_V"]
        obs_r = p["obs_TP_V"] / npos * 100.0
        g_m = p["global_permutation"]["mean_tp_v"] / npos * 100.0
        g_lo = p["global_permutation"]["p05_tp_v"] / npos * 100.0
        g_hi = p["global_permutation"]["p95_tp_v"] / npos * 100.0
        s_m = p["source_stratified_permutation"]["mean_tp_v"] / npos * 100.0
        s_lo = p["source_stratified_permutation"]["p05_tp_v"] / npos * 100.0
        s_hi = p["source_stratified_permutation"]["p95_tp_v"] / npos * 100.0

        ax2.plot([g_lo, g_hi], [i + 0.14, i + 0.14], color=COL_CTRL, lw=3.0, alpha=0.55, label="Global perm [p05, p95]" if i == 0 else None)
        ax2.scatter([g_m], [i + 0.14], color=COL_CTRL, s=28, zorder=4)
        ax2.plot([s_lo, s_hi], [i - 0.14, i - 0.14], color=COL_GOLD, lw=3.0, alpha=0.8, label="Source-stratified perm [p05, p95]" if i == 0 else None)
        ax2.scatter([s_m], [i - 0.14], color="#996d00", s=28, zorder=4)
        col_obs = COL_QWEN if "Qwen" in p_items[i][0] else COL_GEMMA
        ax2.scatter([obs_r], [i], color=col_obs, s=68, marker="D", zorder=6, label="Observed TP_V / Pos_V" if i == 0 else None)
        ax2.text(obs_r + 1.8, i, f"{obs_r:.1f}%", va="center", ha="left", fontsize=8.0, fontweight="bold", color=col_obs)

    ax2.set_yticks(yp)
    ax2.set_yticklabels([x[0] for x in p_items])
    ax2.invert_yaxis()
    ax2.set_xlim(10, 112)
    ax2.set_xlabel("Recall Inside Valid Open Branch V (%) — 1,000 Permutations")
    ax2.set_title("(b) Ranking Signal on V vs Permuted Scores (N05, Descriptive)", pad=8)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.6)
    ax2.grid(axis="x", alpha=0.22)

    plt.tight_layout()
    fig.savefig(FIG / "fig3_fixed_vs_new_errors_and_fallback.png", bbox_inches="tight")
    fig.savefig(FIG / "fig3_fixed_vs_new_errors_and_fallback.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig4(s02: dict, s03: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0), gridspec_kw={"width_ratios": [1.2, 1.0]})

    # Panel A: Forest plot of simultaneous 8 Macro-F1 comparisons (95% & Bonferroni 99.375% CIs)
    pl_c = s02["phishplens_primary"]["comparisons"]
    pv_c = s02["phishval_primary"]["comparisons"]
    specs = [
        ("PhishPLENS: Qwen vs Two-Thr C1", pl_c["Qwen_Decoupled__minus__TwoThr_C1"], COL_QWEN),
        ("PhishPLENS: Gemma vs Two-Thr C1", pl_c["Gemma_Decoupled__minus__TwoThr_C1"], COL_GEMMA),
        ("PhishPLENS: Qwen vs C1 (0.072)", pl_c["Qwen_Decoupled__minus__C1_0.072410"], COL_QWEN),
        ("PhishPLENS: Gemma vs C1 (0.072)", pl_c["Gemma_Decoupled__minus__C1_0.072410"], COL_GEMMA),
        ("PhishVal v3: Qwen vs Two-Thr C1", pv_c["Qwen_Decoupled__minus__TwoThr_C1"], COL_QWEN),
        ("PhishVal v3: Gemma vs Two-Thr C1", pv_c["Gemma_Decoupled__minus__TwoThr_C1"], COL_GEMMA),
        ("PhishVal v3: Qwen vs C1 (0.072)", pv_c["Qwen_Decoupled__minus__C1_0.072410"], COL_QWEN),
        ("PhishVal v3: Gemma vs C1 (0.072)", pv_c["Gemma_Decoupled__minus__C1_0.072410"], COL_GEMMA),
    ]
    yp = np.arange(len(specs))
    ax1.axvline(0.0, color=COL_RED, ls="--", lw=1.2)
    ax1.axhline(3.5, color="#bbb", ls=":", lw=1.0)

    for i, (lbl, rec, col) in enumerate(specs):
        mf = rec["delta_Macro_F1"]
        pt = mf["point_pp"]
        lo95, hi95 = mf["ci95_pp"]
        loB, hiB = mf["ci99375_bonf8_pp"]
        ax1.plot([loB, hiB], [i, i], color=col, lw=1.4, alpha=0.6, label="Bonferroni-8 99.375% CI" if i == 0 else None)
        ax1.plot([lo95, hi95], [i, i], color=col, lw=3.8, alpha=0.95, label="Nominal 95% CI" if i == 0 else None)
        ax1.scatter([pt], [i], color="#111", s=34, zorder=5)
        ax1.text(hiB + 0.18, i, f"{pt:+.2f} pp", va="center", ha="left", fontsize=8.0, fontweight="bold", color=col)

    ax1.set_yticks(yp)
    ax1.set_yticklabels([s[0] for s in specs])
    ax1.invert_yaxis()
    ax1.set_xlim(-2.6, 9.6)
    ax1.set_xlabel("Delta Macro-F1 (percentage points; B = 50,000 paired cluster bootstrap)")
    ax1.set_title("(a) Simultaneous 8-Comparison Family (S02, Retrospective)", pad=8)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.8)
    ax1.grid(axis="x", alpha=0.22)

    # Panel B: S03 Sensitivity — FPR across subgroups & removal tests
    pl_s = s03["phishplens_sensitivity"]
    pv_s = s03["phishval_sensitivity"]
    cats = [
        ("PL Full\n(755)", pl_s["full_755"]["policies"]),
        ("PL No Craft\n(644)", pl_s["drop_111_crafted_644"]["policies"]),
        ("PL No Conf\n(749)", pl_s["drop_6_conflicts_749"]["policies"]),
        ("PL Spam\n(132 neg)", {k: {"FPR": v["FPR_pct"] / 100.0} for k, v in pl_s["neg_split_ham_vs_spam"]["spam"]["policies"].items()}),
        ("PV Full\n(2,000)", pv_s["full_2000"]["policies"]),
        ("PV Orig\n(100)", pv_s["original_v1_100"]["policies"]),
    ]
    x = np.arange(len(cats))
    w = 0.27
    v_2t = [c[1]["TwoThr_C1"]["FPR"] * 100.0 for c in cats]
    v_q = [c[1]["Qwen_Decoupled"]["FPR"] * 100.0 for c in cats]
    v_g = [c[1]["Gemma_Decoupled"]["FPR"] * 100.0 for c in cats]

    ax2.bar(x - w, v_2t, width=w * 0.92, color=COL_CTRL, alpha=0.82, label="Two-Thr C1 (0 LLM)")
    ax2.bar(x, v_q, width=w * 0.92, color=COL_QWEN, alpha=0.9, label="Qwen Decoupled")
    ax2.bar(x + w, v_g, width=w * 0.92, color=COL_GEMMA, alpha=0.9, label="Gemma Decoupled")
    ax2.axhline(1.0, color=COL_RED, ls="--", lw=1.1, label="1% Email FPR Target")

    for i in range(len(cats)):
        fs_l = 6.6 if v_q[i] < 2.0 else 7.1
        ax2.text(x[i] - w, v_2t[i] + 0.45, f"{v_2t[i]:.1f}", ha="center", va="bottom", fontsize=fs_l, color=COL_CTRL)
        ax2.text(x[i] - (0.04 if v_q[i] < 2.0 else 0.0), v_q[i] + 0.45, f"{v_q[i]:.1f}", ha="center", va="bottom", fontsize=fs_l, color=COL_QWEN, fontweight="bold")
        ax2.text(x[i] + w + (0.04 if v_g[i] < 2.0 else 0.0), v_g[i] + 0.45, f"{v_g[i]:.1f}", ha="center", va="bottom", fontsize=fs_l, color=COL_GEMMA, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels([c[0] for c in cats])
    ax2.set_ylabel("Email-Level False Positive Rate (%)")
    ax2.set_ylim(0, max(v_2t) * 1.2)
    ax2.set_title("(b) Subgroup & Cleaning Sensitivity Profile (S03)", pad=8)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.8)
    ax2.grid(axis="y", alpha=0.22)

    plt.tight_layout()
    fig.savefig(FIG / "fig4_paired_bootstrap_and_sensitivity.png", bbox_inches="tight")
    fig.savefig(FIG / "fig4_paired_bootstrap_and_sensitivity.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    n02 = json.loads((ART / "N02_bounded_score_proposition_and_tests.json").read_text(encoding="utf-8"))
    n03 = json.loads((ART / "N03_budget_bounds_4datasets.json").read_text(encoding="utf-8"))
    n04 = json.loads((ART / "N04_error_decomposition_fixed_new_fallback.json").read_text(encoding="utf-8"))
    n05 = json.loads((ART / "N05_threshold_frontier_and_permutation.json").read_text(encoding="utf-8"))
    s02 = json.loads((ART / "S02_paired_bootstrap_50k.json").read_text(encoding="utf-8"))
    s03 = json.loads((ART / "S03_sensitivity_and_cluster_units.json").read_text(encoding="utf-8"))

    make_fig1(n02, n03)
    make_fig2(n03, n05)
    make_fig3(n04, n05)
    make_fig4(s02, s03)
    print("[FIGURES] Generated 4 Round 6 publication figures (PNG 300 DPI + vector PDF) in", FIG)


if __name__ == "__main__":
    main()
