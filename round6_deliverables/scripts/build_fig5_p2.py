"""
Generates Figure 5 (fig5_p2_x01_x02_x04_extensions.png / .pdf):
  (a) X01 Calibration collapse rate vs sample size & method (Arm A same-gate vs Arm B wider dev).
  (b) X02 True direct single-GPU E2E wall-clock latency (NVIDIA L4, batch=1, co-resident C1+LLM,
      0 XAI resampling): Internal 0.9% escalation vs OOD E-PhishLLM 15.5% escalation (log scale).
  (c) X04 DigiCert TSA-timestamped confirmatory holdout on E-PhishLLM (2,000 rows / 1,999 clusters):
      Macro-F1 vs FPR showing Locked fail-open collapse, closed-branch 3.01% floor, and decoupled LLM gains.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(r"C:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat")
ART = BASE / "round6_deliverables" / "artifacts"
FIG = BASE / "round6_deliverables" / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.6,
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


def main():
    x01 = json.loads((ART / "X01_calibration_ablation.json").read_text(encoding="utf-8"))
    x02 = json.loads((ART / "X02_direct_e2e_latency.json").read_text(encoding="utf-8"))
    x04 = json.loads((ART / "X04_confirmatory_ephishllm_report.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 4.7), gridspec_kw={"width_ratios": [1.05, 1.05, 1.15]})

    # Panel A: X01 collapse rates at tau_sys=0.08084
    a_ns = [10, 16, 22, 26]
    b_ns = [16, 33, 60, 100, 150, 180]
    a_platt = [x01["arm_a_same_gate_n_le_33"][str(n)]["methods"]["Platt_C1_default"]["theory_collapse_rate_tau_sys"] * 100 for n in a_ns]
    a_iso = [x01["arm_a_same_gate_n_le_33"][str(n)]["methods"]["Isotonic"]["theory_collapse_rate_tau_sys"] * 100 for n in a_ns]
    b_platt = [x01["arm_b_wider_dev_n_up_to_180"][str(n)]["methods"]["Platt_C1_default"]["theory_collapse_rate_tau_sys"] * 100 for n in b_ns]
    b_temp = [x01["arm_b_wider_dev_n_up_to_180"][str(n)]["methods"]["TempScale_1param_b0"]["theory_collapse_rate_tau_sys"] * 100 for n in b_ns]
    b_iso = [x01["arm_b_wider_dev_n_up_to_180"][str(n)]["methods"]["Isotonic"]["theory_collapse_rate_tau_sys"] * 100 for n in b_ns]

    ax1.plot(a_ns, a_platt, "o-", color=COL_RED, lw=2.2, label="Arm A (OOD1%): Platt")
    ax1.plot(a_ns, a_iso, "o--", color=COL_GOLD, lw=1.7, label="Arm A (OOD1%): Isotonic")
    ax1.plot(b_ns, b_platt, "s-", color=COL_QWEN, lw=2.1, label="Arm B (Wider dev): Platt")
    ax1.plot(b_ns, b_temp, "^:", color=COL_GEMMA, lw=1.7, label="Arm B (Wider dev): TempScale")
    ax1.plot(b_ns, b_iso, "d--", color=COL_GREEN, lw=1.7, label="Arm B (Wider dev): Isotonic")
    ax1.axvline(33, color="#666", ls=":", lw=1.0)
    ax1.text(36, 86, "n = 33:\nArm A 100% vs\nArm B 23.5%", fontsize=7.6, color="#222",
             bbox=dict(facecolor="white", edgecolor="#ccc", pad=2.0, alpha=0.92))
    ax1.set_xlabel("Dev Calibration Sample Size (n)")
    ax1.set_ylabel("Collapse Rate at tau_sys = 0.0808 (%)")
    ax1.set_ylim(-4, 108)
    ax1.set_title("(a) Calibration Ablation on val_c2_dev (X01)", pad=8)
    ax1.legend(loc="center right", frameon=True, framealpha=0.92)
    ax1.grid(alpha=0.22)

    # Panel B: X02 Direct E2E latency (log scale)
    qi = x02["qwen_internal_1000_direct_e2e"]
    gi = x02["gemma_internal_1000_direct_e2e"]
    qo = x02["qwen_ephishllm_200_direct_e2e"]
    cats = ["Int Qwen\nCls (0.9%)", "Int Qwen\n+XAI (0.9%)", "Int Gemma\nCls (0.9%)", "Int Gemma\n+XAI (0.9%)", "E-PhishLLM\nQwen (15.5%)"]
    means = [
        qi["all_e2e_classify_only"]["mean_ms"],
        qi["all_e2e_with_xai"]["mean_ms"],
        gi["all_e2e_classify_only"]["mean_ms"],
        gi["all_e2e_with_xai"]["mean_ms"],
        qo["all_e2e_classify_only"]["mean_ms"],
    ]
    p50s = [
        qi["all_e2e_classify_only"]["p50_ms"],
        qi["all_e2e_with_xai"]["p50_ms"],
        gi["all_e2e_classify_only"]["p50_ms"],
        gi["all_e2e_with_xai"]["p50_ms"],
        qo["all_e2e_classify_only"]["p50_ms"],
    ]
    p99s = [
        qi["all_e2e_classify_only"]["p99_ms"],
        qi["all_e2e_with_xai"]["p99_ms"],
        gi["all_e2e_classify_only"]["p99_ms"],
        gi["all_e2e_with_xai"]["p99_ms"],
        qo["all_e2e_classify_only"]["p99_ms"],
    ]
    x = np.arange(len(cats))
    w = 0.26
    ax2.bar(x - w, p50s, width=w, color="#9ab5d1", label="p50 (median)")
    ax2.bar(x, means, width=w, color=COL_QWEN, label="Mean (direct E2E)")
    ax2.bar(x + w, p99s, width=w, color=COL_RED, label="p99 (tail)")
    ax2.set_yscale("log")
    ax2.set_ylim(8, 18000)
    for i in range(len(cats)):
        ax2.text(x[i], means[i] * 1.15, f"{means[i]:.0f}", ha="center", va="bottom", fontsize=7.0, color=COL_QWEN, fontweight="bold")
        ax2.text(x[i] + w, p99s[i] * 1.15, f"{p99s[i]:.0f}", ha="center", va="bottom", fontsize=7.0, color=COL_RED, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=7.6)
    ax2.set_ylabel("Direct E2E Latency per Email (ms, log scale)")
    ax2.set_title("(b) Direct Single-GPU L4 E2E Latency (X02)", pad=8)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax2.grid(axis="y", alpha=0.22)

    # Panel C: X04 Confirmatory E-PhishLLM (FPR vs Macro-F1 Pareto scatter)
    pols = x04["policies"]
    pts = [
        ("Rule A / Locked\n(0/2000 diff)", pols["Rule_A"], COL_RED, "X", (-6.2, -0.7)),
        ("C1 @ 0.072", pols["C1_0.072410"], COL_CTRL, "o", (-3.8, -0.95)),
        ("C1 @ 0.231", pols["C1_0.231081"], COL_CTRL, "^", (0.7, -0.45)),
        ("Two-Thr C1\n(0 LLM)", pols["TwoThr_C1"], "#222", "s", (0.8, 0.15)),
        ("Qwen Decoupled\n(H1: +3.29 pp)", pols["Qwen_Decoupled"], COL_QWEN, "D", (1.0, -0.55)),
        ("Gemma Decoupled\n(+3.80 pp)", pols["Gemma_Decoupled"], COL_GEMMA, "P", (1.0, 0.25)),
    ]
    ax3.axvline(1.0, color=COL_GREEN, ls="--", lw=1.2, label="1% Email FPR Target")
    ax3.axvline(3.013, color=COL_RED, ls=":", lw=1.4, label="Closed-branch floor (3.01%, B=-21)")
    ax3.axvspan(0, 3.013, color=COL_RED, alpha=0.07)
    for lbl, r, col, mk, (dx, dy) in pts:
        fx = r["FPR"] * 100.0
        fy = r["Macro_F1"] * 100.0
        ax3.scatter([fx], [fy], color=col, marker=mk, s=70, zorder=5)
        ax3.text(fx + dx, fy + dy, lbl, fontsize=7.6, color=col, fontweight="bold" if col in (COL_QWEN, COL_GEMMA, COL_RED) else "normal")
    ax3.set_xlim(0, 24.5)
    ax3.set_ylim(79.5, 88.5)
    ax3.set_xlabel("Email-Level False Positive Rate (%)")
    ax3.set_ylabel("Macro-F1 (%)")
    ax3.set_title("(c) TSA-Locked Confirmatory E-PhishLLM (X04)", pad=8)
    ax3.legend(loc="lower left", frameon=True, framealpha=0.92)
    ax3.grid(alpha=0.22)

    plt.tight_layout()
    fig.savefig(FIG / "fig5_p2_x01_x02_x04_extensions.png", bbox_inches="tight")
    fig.savefig(FIG / "fig5_p2_x01_x02_x04_extensions.pdf", bbox_inches="tight")
    plt.close(fig)
    print("[FIG5] Generated fig5_p2_x01_x02_x04_extensions.png/.pdf")


if __name__ == "__main__":
    main()
