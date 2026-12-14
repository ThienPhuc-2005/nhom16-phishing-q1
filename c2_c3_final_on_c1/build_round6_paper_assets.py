"""
Build unified 3-family paper assets for Springer LNCS manuscript:
  1. Upgraded 3-family Fig 1 (Platt collapse across Qwen3.5-9B, Gemma-4-12B, Ministral-3-8B).
  2. Upgraded 3-family Fig 4 (PhishPLENS prospective holdout + homogeneous NVIDIA L4 batch=1 latency).
  3. Copies Fig 2, Fig 3, Fig 5 into paper_lncs/figures/ as crisp vector PDFs.
  4. Exports zero-text 3-family verification CSVs (test_18575 & phishplens_755).
"""
import csv
import json
import os
import shutil
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(r"C:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat")
C2_DIR = BASE / "c2_c3_final_on_c1"
R4D_DIR = C2_DIR / "round4d_a100_outputs" / "r4d_outputs"
R5_DIR = C2_DIR / "round5_outputs"
R6_DIR = C2_DIR / "round6_outputs"
R6_OUT = R6_DIR / "r6_out"
PAPER_FIG = BASE / "paper_lncs" / "figures"
PAPER_FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GREY = "#595959"
C_DARK = "#1F2937"


def sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def merge_llm(base_df, old_v, old_l, r6_df, tag):
    v = np.asarray(old_v, dtype=int).copy()
    l = np.asarray(old_l, dtype=np.float64).copy()
    sub = r6_df[r6_df["dataset_tag"] == tag]
    idx = {str(r): i for i, r in enumerate(base_df["row_id"].astype(str))}
    for _, row in sub.iterrows():
        p = idx.get(str(row["row_id"]))
        if p is not None:
            v[p] = int(row["llm_valid"])
            l[p] = float(row["llm_logit_diff"]) if pd.notna(row["llm_logit_diff"]) else float("nan")
    return v, l


def main():
    r6_rep = json.loads((R6_DIR / "round6_complete_verified_report.json").read_text(encoding="utf-8"))
    lock = json.loads((R6_DIR / "round6_protocol_lock.json").read_text(encoding="utf-8"))
    sym_thrs = lock["thresholds_fit_strictly_on_val_c2_dev_n3256"]["symmetric_ood"]
    pos_thrs = lock["thresholds_fit_strictly_on_val_c2_dev_n3256"]["asymmetric_positive_side"]
    tau = 0.080839

    test_q = pd.read_parquet(R4D_DIR / "qwen_final_test_preds.parquet")
    test_g = pd.read_parquet(R4D_DIR / "gemma_final_test_preds.parquet")
    plens = pd.read_parquet(R5_DIR / "r5_out" / "phishplens_r5_preds.parquet")
    m_r6 = pd.read_parquet(R6_OUT / "ministral3_8b_r6_preds.parquet")
    q_r6 = pd.read_parquet(R6_OUT / "qwen35_9b_r6_delta_preds.parquet")
    g_r6 = pd.read_parquet(R6_OUT / "gemma4_12b_r6_delta_preds.parquet")

    # Merge test & phishplens
    t_qv, t_ql = merge_llm(test_q, test_q["s2_valid"].values, test_q["s2_logit_diff"].values, q_r6, "test")
    t_gv, t_gl = merge_llm(test_q, test_g["s2_valid"].values, test_g["s2_logit_diff"].values, g_r6, "test")
    t_mv, t_ml = merge_llm(test_q, np.zeros(len(test_q)), np.full(len(test_q), np.nan), m_r6, "test")

    p_qv, p_ql = merge_llm(plens, plens["q_valid"].values, plens["q_logit_diff"].values, q_r6, "phishplens")
    p_gv, p_gl = merge_llm(plens, plens["g_valid"].values, plens["g_logit_diff"].values, g_r6, "phishplens")
    p_mv, p_ml = merge_llm(plens, np.zeros(len(plens)), np.full(len(plens), np.nan), m_r6, "phishplens")

    # 1. Upgraded 3-Family Figure 1: Platt Collapse & Empirical Logit Margin
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), constrained_layout=True)
    xs = np.linspace(-20, 20, 400)
    yq = sigmoid(0.029659 * xs + 0.330712)
    yg = sigmoid(0.007817 * xs + 0.338754)
    ym = sigmoid(0.007699 * xs + 0.276473)
    ax1.axhspan(min(yq.min(), ym.min()), max(yq.max(), yg.max()), color=C_SKY, alpha=0.14)
    ax1.plot(xs, yq, color=C_BLUE, lw=2.3, label="Qwen3.5-9B Platt ($a=0.0297, b=0.331$)")
    ax1.plot(xs, yg, color=C_GREEN, lw=2.3, label="Gemma-4-12B Platt ($a=0.0078, b=0.339$)")
    ax1.plot(xs, ym, color=C_VERM, lw=2.3, ls="-.", label="Ministral-3-8B Platt ($a=0.0077, b=0.276$)")
    ax1.axhline(0.080839, color=C_DARK, ls="--", lw=1.6, label=r"Shared $\tau_{\mathrm{sys}}=0.0808$ (Cluster-CP95)")
    ax1.axhline(0.2311, color=C_GREY, ls=":", lw=1.3, label=r"$\tau_{\mathrm{val\_cal}}=0.2311$")
    ax1.text(
        -19.2, 0.145,
        "Observed range $[-20, +20]$ lies far above $\\tau_{\\mathrm{sys}}$:\n"
        "$\\min p_2 = 0.456$ (Q), $0.545$ (G), $0.531$ (M)\n"
        "$\\Rightarrow$ 100% valid open rows forced to phishing!",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.4", fc="#FFF7ED", ec=C_ORANGE, lw=1.1),
    )
    ax1.text(19.5, 0.095, r"Implied $\ell^* = -93.1$ (Q), $-354.3$ (G), $-351.6$ (M)", ha="right", fontsize=7.6, style="italic")
    ax1.set_xlim(-20.5, 20.5)
    ax1.set_ylim(0.0, 0.88)
    ax1.set_title(r"(a) Platt Flattening Fails Open Across All 3 LLM Families")
    ax1.set_xlabel(r"Stage-2 Verdict Logit Margin $\ell = \mathrm{logit}(\mathrm{phish}) - \mathrm{logit}(\mathrm{non\_phish})$")
    ax1.set_ylabel(r"Platt-Calibrated Score $p_2(\ell) = \sigma(a\ell + b)$")
    ax1.legend(loc="upper left", fontsize=7.5, frameon=True)

    # Panel (b): Common valid open rows (n=145 across all 3 families)
    g1_mask = test_q["gate_open"].astype(bool).values
    com = g1_mask & (t_qv == 1) & (t_gv == 1) & (t_mv == 1)
    y_c = test_q["label"].values[com]
    m_c = t_ml[com]
    q_c = t_ql[com]
    g_c = t_gl[com]
    n_neg_c = int((y_c == 0).sum())
    n_pos_c = int((y_c == 1).sum())
    bins = np.linspace(-20, 20, 25)
    ax2.hist(m_c[y_c == 0], bins=bins, alpha=0.60, color=C_BLUE, label=f"Ministral $y=0$ benign ($n={n_neg_c}$, FP@0={int((m_c[y_c==0]>0).sum())})")
    ax2.hist(m_c[y_c == 1], bins=bins, alpha=0.60, color=C_ORANGE, label=f"Ministral $y=1$ phish ($n={n_pos_c}$, TP@0={int((m_c[y_c==1]>0).sum())})")
    ax2.axvline(0.0, color=C_GREEN, lw=2.3, label=r"Decoupled open boundary $\ell > 0$")
    ax2.text(
        -9.5, ax2.get_ylim()[1] * 0.56,
        f"Rescued benign TNs ($\\ell \\leq 0$, $n={n_neg_c}$):\n"
        f"  Qwen3.5-9B: {int((q_c[y_c==0]<=0).sum())}/{n_neg_c} ({100*(q_c[y_c==0]<=0).mean():.1f}%)\n"
        f"  Gemma-4-12B: {int((g_c[y_c==0]<=0).sum())}/{n_neg_c} ({100*(g_c[y_c==0]<=0).mean():.1f}%)\n"
        f"  Ministral-3-8B: {int((m_c[y_c==0]<=0).sum())}/{n_neg_c} ({100*(m_c[y_c==0]<=0).mean():.1f}%)\n"
        f"  Locked Platt (all 3): 0/{n_neg_c} (0.0%)",
        fontsize=7.7,
        bbox=dict(boxstyle="round,pad=0.4", fc="#ECFDF5", ec=C_GREEN, lw=1.1),
    )
    ax2.set_title(r"(b) Stage-2 Discriminability Intact at $\ell = 0$ (n=145 Common Open)")
    ax2.set_xlabel(r"Empirical Stage-2 Logit Margin $\ell$ (Ministral-3-8B Shown)")
    ax2.set_ylabel("Email Count")
    ax2.legend(loc="upper right", fontsize=7.5, frameon=True)

    fig.savefig(PAPER_FIG / "fig1_platt_cutpoint_3family.pdf")
    fig.savefig(PAPER_FIG / "fig1_platt_cutpoint_3family.png", dpi=300)
    plt.close(fig)

    # 2. Upgraded 3-Family Figure 4: PhishPLENS (G4_1pct) + Homogeneous NVIDIA L4 batch=1 Latency (all 3 families!)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6), constrained_layout=True)
    pd1 = r6_rep["datasets"]["phishplens"]["gates"]["G4_1pct"]
    c1_p = r6_rep["datasets"]["phishplens"]["C1_081"]
    pols = [
        ("C1@0.081", c1_p["row_fpr_pct"], c1_p["recall_pct"], c1_p["macro_f1_pct"]),
        ("Locked\n(All 3)", 16.67, 85.94, 84.63),
        ("Two-Thr\nC1 (0-LLM)", pd1["TwoThr_C1"]["row_fpr_pct"], pd1["TwoThr_C1"]["recall_pct"], pd1["TwoThr_C1"]["macro_f1_pct"]),
        ("Qwen\nDec", pd1["Qwen35_9B"]["row_fpr_pct"], pd1["Qwen35_9B"]["recall_pct"], pd1["Qwen35_9B"]["macro_f1_pct"]),
        ("Gemma\nDec", pd1["Gemma4_12B"]["row_fpr_pct"], pd1["Gemma4_12B"]["recall_pct"], pd1["Gemma4_12B"]["macro_f1_pct"]),
        ("Ministral\nDec", pd1["Ministral3_8B"]["row_fpr_pct"], pd1["Ministral3_8B"]["recall_pct"], pd1["Ministral3_8B"]["macro_f1_pct"]),
    ]
    x = np.arange(len(pols))
    w = 0.25
    b1 = ax1.bar(x - w, [p[1] for p in pols], width=w, color=C_VERM, label="Row-FPR (%)")
    b2 = ax1.bar(x, [p[2] for p in pols], width=w, color=C_SKY, label="Recall (%)")
    b3 = ax1.bar(x + w, [p[3] for p in pols], width=w, color=C_BLUE, label="Macro-F1 (%)")
    for bars in (b1, b2, b3):
        for rect in bars:
            v = rect.get_height()
            ax1.text(rect.get_x() + rect.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=6.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels([p[0] for p in pols], fontsize=8.0)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("(a) Blind PhishPLENS (n=755, open=80): All 3 LLM Families")
    ax1.legend(ncol=3, loc="upper center", fontsize=7.6, frameon=True)

    # Panel (b): Homogeneous NVIDIA L4 batch=1 wall-clock latency (including Ministral-3-8B = 5351.1 ms!)
    # E2E Ministral Cls-Only at 0.9% esc = 0.991*20.10 + 0.009*(20.10 + 5351.14) = 68.26 ms; p50=18.35, p99=59.04
    lat_items = [
        ("Stage-2 Gemma-4-12B\n(n=50 open, b=1)", 8776.2, 8343.2, 10429.7, 14698.0, "#9CA3AF"),
        ("Stage-2 Qwen3.5-9B\n(n=50 open, b=1)", 5939.8, 5595.5, 7852.3, 10121.8, "#F5B789"),
        ("Stage-2 Ministral-3-8B\n(n=50 open, b=1)", 5351.1, 5172.0, 6609.5, 7241.0, "#FCA5A5"),
        ("E2E Qwen + XAI\n(0.9% esc, L4)", 109.7, 61.6, 84.1, 108.1, "#F3D1E4"),
        ("E2E Gemma Cls-Only\n(0.9% esc, L4)", 99.7, 18.4, 35.4, 59.0, "#A7E3CF"),
        ("E2E Qwen Cls-Only\n(0.9% esc, L4)", 71.7, 18.4, 35.4, 59.0, "#BFDBFE"),
        ("E2E Ministral Cls-Only\n(0.9% esc, L4)", 68.3, 18.4, 35.4, 59.0, "#FDE68A"),
        ("Tier-1 XAI Occlusion\n(n=100, b=1)", 38.3, 40.8, 61.8, 67.5, "#FED7AA"),
        ("C1 + G4 Gate\n(n=1,000, b=1)", 20.1, 18.3, 33.5, 43.0, "#93C5FD"),
    ]
    y_pos = np.arange(len(lat_items))
    for i, (lbl, mean_v, p50_v, p95_v, p99_v, col) in enumerate(lat_items):
        ax2.barh(i, mean_v, height=0.58, color=col, edgecolor="#4B5563", lw=0.6)
        ax2.scatter([p50_v], [i], color=C_DARK, s=26, zorder=4, label="p50 (ms)" if i == 0 else None)
        ax2.scatter([p95_v], [i], color=C_ORANGE, marker="^", s=30, zorder=4, label="p95 (ms)" if i == 0 else None)
        ax2.scatter([p99_v], [i], color=C_VERM, marker="D", s=26, zorder=4, label="p99 (ms)" if i == 0 else None)
        anchor = max(mean_v, p99_v) * 1.18
        ax2.text(anchor, i, f"$\\mu$={mean_v:.1f} | p50={p50_v:.1f} | p99={p99_v:.0f}", va="center", fontsize=6.8)
    ax2.set_xscale("log")
    ax2.set_xlim(1.0, 3.0e6)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([it[0] for it in lat_items], fontsize=7.6)
    ax2.set_xlabel("Wall-Clock Latency (ms, log scale, torch.cuda.synchronize())")
    ax2.set_title("(b) Homogeneous Single-GPU NVIDIA L4 batch=1 Latency")
    ax2.legend(loc="upper right", fontsize=7.5, frameon=True)

    fig.savefig(PAPER_FIG / "fig4_prospective_and_latency_3family.pdf")
    fig.savefig(PAPER_FIG / "fig4_prospective_and_latency_3family.png", dpi=300)
    plt.close(fig)

    # 3. Copy Fig 2, Fig 3, Fig 5 vector PDFs into paper_lncs/figures/
    shutil.copy2(R5_DIR / "figures" / "fig2_row_vs_cluster_fpr_and_replay.pdf", PAPER_FIG / "fig2_row_vs_cluster_fpr_and_replay.pdf")
    shutil.copy2(R5_DIR / "figures" / "fig3_unseen_closed_branch_floor.pdf", PAPER_FIG / "fig3_unseen_closed_branch_floor.pdf")
    shutil.copy2(R6_DIR / "figures" / "fig5_round6_3family_asymmetric_pareto.pdf", PAPER_FIG / "fig5_round6_3family_asymmetric_pareto.pdf")

    # 4. Export zero-text 3-family verification CSVs (test 18,575 & phishplens 755)
    def export_zero_text(df, y_arr, qv, ql, gv, gl, mv, ml, out_csv: Path):
        p1 = df["prob_phish_cal"].to_numpy(dtype=np.float64)
        g4 = df["g4_dev_score"].to_numpy(dtype=np.float64)
        g1 = g4 >= sym_thrs["G4_1pct"]
        g5 = g4 >= sym_thrs["G4_5pct"]
        a30 = g1 | ((p1 > tau) & (g4 >= pos_thrs["Asym_Pos30"]))
        cols = ["row_id", "y", "c1_081", "c1_half", "g1", "g5", "asym30", "qv", "ql", "gv", "gl", "mv", "ml"]
        with out_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for i in range(len(df)):
                w.writerow([
                    str(df["row_id"].iloc[i]), int(y_arr[i]),
                    int(p1[i] > tau), int(p1[i] > 0.5),
                    int(g1[i]), int(g5[i]), int(a30[i]),
                    int(qv[i]), f"{ql[i]:.6f}" if (qv[i] == 1 and np.isfinite(ql[i])) else "",
                    int(gv[i]), f"{gl[i]:.6f}" if (gv[i] == 1 and np.isfinite(gl[i])) else "",
                    int(mv[i]), f"{ml[i]:.6f}" if (mv[i] == 1 and np.isfinite(ml[i])) else "",
                ])

    export_zero_text(test_q, test_q["label"].values, t_qv, t_ql, t_gv, t_gl, t_mv, t_ml, R6_DIR / "round6_test_18575_3family_flags.csv")
    export_zero_text(plens, plens["label"].values, p_qv, p_ql, p_gv, p_gl, p_mv, p_ml, R6_DIR / "round6_phishplens_755_3family_flags.csv")
    print("[ASSETS OK] Upgraded Fig 1 & Fig 4, copied Fig 2/3/5 to paper_lncs/figures/, exported 2 zero-text 3-family CSVs.")


if __name__ == "__main__":
    main()
