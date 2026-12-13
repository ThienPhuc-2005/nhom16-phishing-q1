"""
Round 5 Stage 3 — Local CPU-Only Final Statistical Audit, Zero-Text Verification CSV,
and 4 Publication-Grade Q1 Figures (300 DPI PNG + Vector PDF).
- Strictly ZERO local GPU usage (CUDA_VISIBLE_DEVICES="").
- Consumes frozen Round 4D / Phase 2C artifacts + Round 5 Colab outputs (r5_out/).
- NEVER modifies any frozen Round 4D or Phase 2C file.
- Produces:
  1. round5_outputs/round5_complete_verified_report.json
  2. round5_outputs/phishplens_verification_flags.csv (11-col zero-text schema)
  3. round5_outputs/figures/fig1_platt_cutpoint_and_logit_dist.{png,pdf}
  4. round5_outputs/figures/fig2_row_vs_cluster_fpr_and_replay.{png,pdf}
  5. round5_outputs/figures/fig3_unseen_closed_branch_floor.{png,pdf}
  6. round5_outputs/figures/fig4_prospective_holdout_and_latency.{png,pdf}
"""
import csv
import hashlib
import json
import math
import os
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

T0 = time.time()
BASE = Path(r"C:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat")
C2_DIR = BASE / "c2_c3_final_on_c1"
R4D_DIR = C2_DIR / "round4d_a100_outputs" / "r4d_outputs"
P2_DIR = C2_DIR / "round4d_phase2_final"
R5_DIR = C2_DIR / "round5_outputs"
R5_COLAB = R5_DIR / "r5_out"
FIG_DIR = R5_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = (42, 123, 2026)
B_BOOT = 5000

# Publication-grade matplotlib defaults (clean Q1 styling, Okabe-Ito palette)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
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
    return np.where(
        x >= 0,
        1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0))),
        np.exp(np.clip(x, -60.0, 60.0)) / (1.0 + np.exp(np.clip(x, -60.0, 60.0))),
    )


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def macro_f1_from_cm(tp: int, fp: int, tn: int, fn: int) -> float:
    f1_p = (2.0 * tp) / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    f1_n = (2.0 * tn) / (2.0 * tn + fp + fn) if (2 * tn + fp + fn) > 0 else 0.0
    return 0.5 * (f1_p + f1_n)


def eval_binary_metrics(y: np.ndarray, pred: np.ndarray, cids: np.ndarray, gopen: np.ndarray, valid_mask: np.ndarray, url_less: np.ndarray | None = None) -> dict:
    y = np.asarray(y, dtype=int)
    p = np.asarray(pred, dtype=int)
    g = np.asarray(gopen, dtype=bool)
    v = np.asarray(valid_mask, dtype=bool)

    tp = int(((y == 1) & (p == 1)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    tn = int(((y == 0) & (p == 0)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    n_pos = tp + fn
    n_neg = fp + tn

    # Cluster-level FPR (pure negative clusters & any-neg clusters)
    cl_df = pd.DataFrame({"cid": cids, "y": y, "pred": p})
    cl_stats = cl_df.groupby("cid").agg(y_max=("y", "max"), pred_max=("pred", "max"))
    neg_rows = cl_df[cl_df["y"] == 0]
    neg_cl_pred = neg_rows.groupby("cid")["pred"].max() if len(neg_rows) > 0 else pd.Series(dtype=int)
    pure_neg_cids = cl_stats.index[cl_stats["y_max"] == 0]
    fp_pure_cl = int((cl_stats.loc[pure_neg_cids, "pred_max"] == 1).sum()) if len(pure_neg_cids) > 0 else 0
    fp_any_cl = int((neg_cl_pred == 1).sum()) if len(neg_cl_pred) > 0 else 0

    route = np.where(~g, "closed", np.where(v, "open_valid", "open_fallback"))
    branches = {}
    for rt in ("closed", "open_valid", "open_fallback"):
        m = route == rt
        ry, rp = y[m], p[m]
        branches[rt] = {
            "n": int(m.sum()),
            "TP": int(((ry == 1) & (rp == 1)).sum()),
            "FP": int(((ry == 0) & (rp == 1)).sum()),
            "TN": int(((ry == 0) & (rp == 0)).sum()),
            "FN": int(((ry == 1) & (rp == 0)).sum()),
        }

    out = {
        "row_level": {
            "n": int(len(y)),
            "n_pos": n_pos,
            "n_neg": n_neg,
            "TP": tp,
            "FP": fp,
            "TN": tn,
            "FN": fn,
            "total_errors": fp + fn,
            "fpr": round(fp / n_neg, 6) if n_neg > 0 else None,
            "recall": round(tp / n_pos, 6) if n_pos > 0 else None,
            "precision": round(tp / (tp + fp), 6) if (tp + fp) > 0 else None,
            "macro_f1": round(macro_f1_from_cm(tp, fp, tn, fn), 6) if (n_pos > 0 and n_neg > 0) else None,
        },
        "cluster_level": {
            "n_total_clusters": int(len(cl_stats)),
            "n_pure_neg_clusters": int(len(pure_neg_cids)),
            "fp_pure_neg_clusters": fp_pure_cl,
            "cluster_fpr_pure_neg": round(fp_pure_cl / len(pure_neg_cids), 6) if len(pure_neg_cids) > 0 else None,
            "n_any_neg_clusters": int(len(neg_cl_pred)),
            "fp_any_neg_clusters": fp_any_cl,
            "cluster_fpr_any_neg": round(fp_any_cl / len(neg_cl_pred), 6) if len(neg_cl_pred) > 0 else None,
        },
        "branch_decomposition": branches,
    }
    if url_less is not None:
        u = np.asarray(url_less, dtype=bool)
        um = (y == 1) & u
        un = int(um.sum())
        utp = int((p[um] == 1).sum()) if un > 0 else 0
        out["row_level"]["urlless_tp"] = utp
        out["row_level"]["urlless_n"] = un
        out["row_level"]["urlless_rec"] = round(utp / un, 6) if un > 0 else None
    return out


def stratified_cluster_bootstrap_diff(
    y: np.ndarray,
    cids: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    B: int = B_BOOT,
    seeds: tuple[int, ...] = SEEDS,
) -> dict:
    """Stratified paired cluster bootstrap matching Phase 2C exact definition."""
    df_c = pd.DataFrame({
        "cid": cids,
        "y": y.astype(int),
        "tp_a": ((y == 1) & (pred_a == 1)).astype(int),
        "fp_a": ((y == 0) & (pred_a == 1)).astype(int),
        "tn_a": ((y == 0) & (pred_a == 0)).astype(int),
        "fn_a": ((y == 1) & (pred_a == 0)).astype(int),
        "tp_b": ((y == 1) & (pred_b == 1)).astype(int),
        "fp_b": ((y == 0) & (pred_b == 1)).astype(int),
        "tn_b": ((y == 0) & (pred_b == 0)).astype(int),
        "fn_b": ((y == 1) & (pred_b == 0)).astype(int),
    })
    agg = df_c.groupby("cid").agg(
        y_max=("y", "max"),
        tp_a=("tp_a", "sum"), fp_a=("fp_a", "sum"), tn_a=("tn_a", "sum"), fn_a=("fn_a", "sum"),
        tp_b=("tp_b", "sum"), fp_b=("fp_b", "sum"), tn_b=("tn_b", "sum"), fn_b=("fn_b", "sum"),
    )
    agg["cfp_a"] = ((agg["y_max"] == 0) & (agg["fp_a"] > 0)).astype(int)
    agg["cfp_b"] = ((agg["y_max"] == 0) & (agg["fp_b"] > 0)).astype(int)

    cols = ["tp_a", "fp_a", "tn_a", "fn_a", "tp_b", "fp_b", "tn_b", "fn_b", "cfp_a", "cfp_b"]
    pos_m = agg["y_max"] == 1
    neg_m = agg["y_max"] == 0
    M_pos = agg.loc[pos_m, cols].to_numpy(dtype=np.float64)
    M_neg = agg.loc[neg_m, cols].to_numpy(dtype=np.float64)
    n_pos_cl, n_neg_cl = len(M_pos), len(M_neg)
    if n_pos_cl < 2 or n_neg_cl < 2:
        return {"skipped": True, "n_pos_clusters": n_pos_cl, "n_neg_only_clusters": n_neg_cl}

    def _calc(sums):
        tp_a, fp_a, tn_a, fn_a, tp_b, fp_b, tn_b, fn_b, cfp_a, cfp_b = [sums[..., i] for i in range(10)]
        rec_a = tp_a / np.maximum(tp_a + fn_a, 1e-12)
        rec_b = tp_b / np.maximum(tp_b + fn_b, 1e-12)
        fpr_a = fp_a / np.maximum(fp_a + tn_a, 1e-12)
        fpr_b = fp_b / np.maximum(fp_b + tn_b, 1e-12)
        mf1_a = 0.5 * ((2 * tp_a) / np.maximum(2 * tp_a + fp_a + fn_a, 1e-12) + (2 * tn_a) / np.maximum(2 * tn_a + fp_a + fn_a, 1e-12))
        mf1_b = 0.5 * ((2 * tp_b) / np.maximum(2 * tp_b + fp_b + fn_b, 1e-12) + (2 * tn_b) / np.maximum(2 * tn_b + fp_b + fn_b, 1e-12))
        cfpr_a = cfp_a / float(n_neg_cl)
        cfpr_b = cfp_b / float(n_neg_cl)
        return rec_b - rec_a, fpr_b - fpr_a, mf1_b - mf1_a, cfpr_b - cfpr_a

    obs_vals = _calc(M_pos.sum(axis=0) + M_neg.sum(axis=0))
    metric_names = ("delta_recall", "delta_fpr", "delta_macro_f1", "delta_cluster_fpr_pure_neg")
    by_seed = {}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        tot = np.zeros((B, 10), dtype=np.float64)
        for b in range(B):
            wp = np.bincount(rng.integers(0, n_pos_cl, size=n_pos_cl), minlength=n_pos_cl).astype(np.float64)
            wn = np.bincount(rng.integers(0, n_neg_cl, size=n_neg_cl), minlength=n_neg_cl).astype(np.float64)
            tot[b] = wp @ M_pos + wn @ M_neg
        diffs = _calc(tot)
        s_res = {}
        for j, mname in enumerate(metric_names):
            arr = diffs[j]
            obs_v = float(obs_vals[j])
            centered = arr - arr.mean()
            pval = float((np.sum(np.abs(centered) >= abs(obs_v)) + 1) / (B + 1))
            s_res[mname] = {
                "obs_diff": round(obs_v, 6),
                "ci95": [round(float(np.percentile(arr, 2.5)), 6), round(float(np.percentile(arr, 97.5)), 6)],
                "two_sided_centered_boot_p": round(pval, 5),
            }
        by_seed[f"seed_{seed}"] = s_res
    return {"n_pos_clusters": n_pos_cl, "n_neg_only_clusters": n_neg_cl, "n_boot": B, "by_seed": by_seed}


def build_12_prereg_preds(df: pd.DataFrame, fp_cfg: dict) -> dict[str, tuple[np.ndarray, np.ndarray, str]]:
    """Compute exact 12 pre-registered policies from round5_prospective_protocol_lock.json (+ 3 diagnostic 0.5-closed rows)."""
    tau_c1 = float(fp_cfg["tau_c1_cluster_cp95"])
    tau_sys = float(fp_cfg["tau_sys_cluster_cp95"])
    tau_vc = float(fp_cfg["tau_c1_val_cal_c1_emp1pct"])

    p1 = df["prob_phish_cal"].to_numpy(dtype=np.float64)
    gopen = df["gate_open"].to_numpy(dtype=int) == 1
    qv = df["q_valid"].to_numpy(dtype=int) == 1
    gv = df["g_valid"].to_numpy(dtype=int) == 1
    ql = df["q_logit_diff"].to_numpy(dtype=np.float64)
    gl = df["g_logit_diff"].to_numpy(dtype=np.float64)
    qf_lock = df["q_final_locked"].to_numpy(dtype=np.float64)
    gf_lock = df["g_final_locked"].to_numpy(dtype=np.float64)

    c1_072 = (p1 > tau_c1).astype(int)
    c1_081 = (p1 > tau_sys).astype(int)
    c1_231 = (p1 > tau_vc).astype(int)
    c1_050 = (p1 > 0.5).astype(int)

    return {
        # 12 Pre-Registered Policies (exact names from round5_prospective_protocol_lock.json)
        "C1_at_0.072410": (c1_072, qv, "prereg_stage1_control"),
        "C1_at_0.080839": (c1_081, qv, "prereg_stage1_control"),
        "C1_at_0.231081": (c1_231, qv, "prereg_stage1_control"),
        "Rule_A_open_to_1_closed081": (np.where(gopen, 1, c1_081), qv, "prereg_zero_llm_control"),
        "Qwen_Locked_Platt33_shared081": ((qf_lock > tau_sys).astype(int), qv, "prereg_locked_platt"),
        "Gemma_Locked_Platt33_shared081": ((gf_lock > tau_sys).astype(int), gv, "prereg_locked_platt"),
        "TwoThr_C1_closed081_open05": (np.where(gopen, c1_050, c1_081), qv, "prereg_zero_llm_decoupled_control"),
        "Decoupled_Qwen_closed081_logit0": (np.where(gopen & qv, (ql > 0.0).astype(int), c1_081), qv, "prereg_decoupled_llm"),
        "Decoupled_Gemma_closed081_logit0": (np.where(gopen & gv, (gl > 0.0).astype(int), c1_081), gv, "prereg_decoupled_llm"),
        "TwoThr_C1_closed231_open05": (np.where(gopen, c1_050, c1_231), qv, "prereg_zero_llm_decoupled_control"),
        "Decoupled_Qwen_closed231_logit0": (np.where(gopen & qv, (ql > 0.0).astype(int), c1_231), qv, "prereg_decoupled_llm"),
        "Decoupled_Gemma_closed231_logit0": (np.where(gopen & gv, (gl > 0.0).astype(int), c1_231), gv, "prereg_decoupled_llm"),
        # Secondary Diagnostics (clearly tagged; not in the 12 pre-registered set)
        "Diag_C1_at_0.5": (c1_050, qv, "secondary_diagnostic"),
        "Diag_Decoupled_Qwen_closed05_logit0": (np.where(gopen & qv, (ql > 0.0).astype(int), c1_050), qv, "secondary_diagnostic"),
        "Diag_Decoupled_Gemma_closed05_logit0": (np.where(gopen & gv, (gl > 0.0).astype(int), c1_050), gv, "secondary_diagnostic"),
    }


def evaluate_holdout_suite(df: pd.DataFrame, name: str, fp_cfg: dict, subgroups: dict[str, np.ndarray], run_boot: bool = True) -> dict:
    tau_sys = float(fp_cfg["tau_sys_cluster_cp95"])
    y = df["label"].to_numpy(dtype=int)
    cids = df["cluster_group_id"].astype(str).to_numpy()
    gopen = df["gate_open"].to_numpy(dtype=int) == 1
    qv = df["q_valid"].to_numpy(dtype=int) == 1
    gv = df["g_valid"].to_numpy(dtype=int) == 1
    url_less = df["is_truly_url_less"].to_numpy(dtype=bool) if "is_truly_url_less" in df.columns else None

    preds = build_12_prereg_preds(df, fp_cfg)
    policy_results = {}
    for pname, (parr, vmask, ptag) in preds.items():
        m = eval_binary_metrics(y, parr, cids, gopen, vmask, url_less=url_less)
        m["protocol_tag"] = ptag
        policy_results[pname] = m

    # Verify Rule A / Rule B parity prospectively
    c1_081 = preds["C1_at_0.080839"][0]
    rule_a = preds["Rule_A_open_to_1_closed081"][0]
    rule_b_q = np.where(gopen & qv, 1, c1_081)
    rule_b_g = np.where(gopen & gv, 1, c1_081)
    q_lock = preds["Qwen_Locked_Platt33_shared081"][0]
    g_lock = preds["Gemma_Locked_Platt33_shared081"][0]

    # Common open valid rows analysis
    both_open = gopen & qv & gv
    open_summary = {
        "n_open": int(gopen.sum()),
        "open_rate": round(float(gopen.mean()), 6),
        "n_open_pos": int((gopen & (y == 1)).sum()),
        "n_open_neg": int((gopen & (y == 0)).sum()),
        "qwen_valid": int((gopen & qv).sum()),
        "qwen_fallback": int((gopen & ~qv).sum()),
        "gemma_valid": int((gopen & gv).sum()),
        "gemma_fallback": int((gopen & ~gv).sum()),
        "n_common_both_valid": int(both_open.sum()),
        "rule_a_disagree_qwen_locked": int((q_lock != rule_a).sum()),
        "rule_a_disagree_gemma_locked": int((g_lock != rule_a).sum()),
        "rule_b_disagree_qwen_locked": int((q_lock != rule_b_q).sum()),
        "rule_b_disagree_gemma_locked": int((g_lock != rule_b_g).sum()),
        "qwen_valid_min_p2_platt": round(float(df.loc[gopen & qv, "q_p2_platt"].min()), 6) if (gopen & qv).any() else None,
        "gemma_valid_min_p2_platt": round(float(df.loc[gopen & gv, "g_p2_platt"].min()), 6) if (gopen & gv).any() else None,
        "n_open_valid_p2_below_tau_sys_qwen": int(((df.loc[gopen & qv, "q_p2_platt"] <= tau_sys)).sum()) if (gopen & qv).any() else 0,
        "n_open_valid_p2_below_tau_sys_gemma": int(((df.loc[gopen & gv, "g_p2_platt"] <= tau_sys)).sum()) if (gopen & gv).any() else 0,
    }
    if int(both_open.sum()) >= 2:
        yb = y[both_open]
        p1b = df.loc[both_open, "prob_phish_cal"].to_numpy(dtype=np.float64)
        qlb = df.loc[both_open, "q_logit_diff"].to_numpy(dtype=np.float64)
        glb = df.loc[both_open, "g_logit_diff"].to_numpy(dtype=np.float64)
        open_summary["common_open_counts"] = {
            "n": int(len(yb)),
            "n_pos": int((yb == 1).sum()),
            "n_neg": int((yb == 0).sum()),
            "c1_05_cm": [int(((yb == 1) & (p1b > 0.5)).sum()), int(((yb == 0) & (p1b > 0.5)).sum()), int(((yb == 0) & (p1b <= 0.5)).sum()), int(((yb == 1) & (p1b <= 0.5)).sum())],
            "qwen_logit0_cm": [int(((yb == 1) & (qlb > 0)).sum()), int(((yb == 0) & (qlb > 0)).sum()), int(((yb == 0) & (qlb <= 0)).sum()), int(((yb == 1) & (qlb <= 0)).sum())],
            "gemma_logit0_cm": [int(((yb == 1) & (glb > 0)).sum()), int(((yb == 0) & (glb > 0)).sum()), int(((yb == 0) & (glb <= 0)).sum()), int(((yb == 1) & (glb <= 0)).sum())],
        }
        if len(np.unique(yb)) == 2:
            open_summary["common_open_roc_auc"] = {
                "c1_prob": round(float(roc_auc_score(yb, p1b)), 6),
                "qwen_logit": round(float(roc_auc_score(yb, qlb)), 6),
                "gemma_logit": round(float(roc_auc_score(yb, glb)), 6),
            }

    # Subgroups across key policies
    key_pols = [
        "C1_at_0.080839",
        "C1_at_0.231081",
        "Qwen_Locked_Platt33_shared081",
        "Gemma_Locked_Platt33_shared081",
        "TwoThr_C1_closed081_open05",
        "Decoupled_Qwen_closed081_logit0",
        "Decoupled_Gemma_closed081_logit0",
        "TwoThr_C1_closed231_open05",
        "Decoupled_Qwen_closed231_logit0",
        "Decoupled_Gemma_closed231_logit0",
        "Diag_C1_at_0.5",
        "Diag_Decoupled_Qwen_closed05_logit0",
        "Diag_Decoupled_Gemma_closed05_logit0",
    ]
    sub_res = {}
    for sname, smask in subgroups.items():
        smask = np.asarray(smask, dtype=bool)
        if not smask.any():
            continue
        sub_d = {
            "n_rows": int(smask.sum()),
            "n_pos": int((y[smask] == 1).sum()),
            "n_neg": int((y[smask] == 0).sum()),
            "n_open": int(gopen[smask].sum()),
            "policies": {},
        }
        for kp in key_pols:
            parr, vmask, _ = preds[kp]
            sub_d["policies"][kp] = eval_binary_metrics(
                y[smask], parr[smask], cids[smask], gopen[smask], vmask[smask],
                url_less=url_less[smask] if url_less is not None else None,
            )["row_level"]
        sub_res[sname] = sub_d

    # Stratified Cluster Bootstrap (B=5,000 x 3 seeds)
    boot_res = {}
    if run_boot:
        pairs = [
            ("Qwen_Locked_minus_C1_081", "C1_at_0.080839", "Qwen_Locked_Platt33_shared081"),
            ("Gemma_Locked_minus_C1_081", "C1_at_0.080839", "Gemma_Locked_Platt33_shared081"),
            ("Qwen_Dec081_minus_Qwen_Locked", "Qwen_Locked_Platt33_shared081", "Decoupled_Qwen_closed081_logit0"),
            ("Gemma_Dec081_minus_Gemma_Locked", "Gemma_Locked_Platt33_shared081", "Decoupled_Gemma_closed081_logit0"),
            ("Qwen_Dec081_minus_TwoThr081", "TwoThr_C1_closed081_open05", "Decoupled_Qwen_closed081_logit0"),
            ("Gemma_Dec081_minus_TwoThr081", "TwoThr_C1_closed081_open05", "Decoupled_Gemma_closed081_logit0"),
            ("Gemma_Dec081_minus_Qwen_Dec081", "Decoupled_Qwen_closed081_logit0", "Decoupled_Gemma_closed081_logit0"),
            ("Qwen_Dec231_minus_TwoThr231", "TwoThr_C1_closed231_open05", "Decoupled_Qwen_closed231_logit0"),
            ("Gemma_Dec231_minus_TwoThr231", "TwoThr_C1_closed231_open05", "Decoupled_Gemma_closed231_logit0"),
        ]
        for label_p, pa, pb in pairs:
            boot_res[label_p] = stratified_cluster_bootstrap_diff(y, cids, preds[pa][0], preds[pb][0])

    # C1 overall ROC-AUC and URL-drop diagnostic if available
    c1_diag = {"c1_roc_auc": round(float(roc_auc_score(y, df["prob_phish_cal"].to_numpy(dtype=np.float64))), 6)}
    if "prob_url_dropped" in df.columns:
        c1_diag["c1_url_dropped_roc_auc"] = round(float(roc_auc_score(y, df["prob_url_dropped"].to_numpy(dtype=np.float64))), 6)
        c1_diag["c1_url_dropped_mean_abs_delta_p"] = round(float(np.abs(df["prob_phish_cal"] - df["prob_url_dropped"]).mean()), 6)
        c1_diag["c1_url_dropped_flip_rate_at_05"] = round(float(((df["prob_phish_cal"] > 0.5) != (df["prob_url_dropped"] > 0.5)).mean()), 6)

    return {
        "name": name,
        "n_rows": int(len(df)),
        "n_clusters": int(pd.Series(cids).nunique()),
        "c1_diagnostics": c1_diag,
        "open_branch_audit": open_summary,
        "policies": policy_results,
        "subgroups": sub_res,
        "bootstrap_B5000_3seeds": boot_res,
    }


def export_phishplens_verification_csv(df_pl: pd.DataFrame, tau_sys: float, out_csv: Path) -> str:
    """Export zero-text 11-column verification CSV identical in schema to test_18575_verification_flags.csv."""
    cols = ["row_id", "y", "gate_open", "c1_sys", "c1_half", "q_valid", "q_locked", "g_valid", "g_locked", "q_logit", "g_logit"]
    df_s = df_pl.sort_values("row_id").reset_index(drop=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in df_s.itertuples(index=False):
            g = int(r.gate_open)
            qv = int(r.q_valid)
            gv = int(r.g_valid)
            ql_s = f"{float(r.q_logit_diff):.6f}" if (g == 1 and qv == 1 and math.isfinite(float(r.q_logit_diff))) else ""
            gl_s = f"{float(r.g_logit_diff):.6f}" if (g == 1 and gv == 1 and math.isfinite(float(r.g_logit_diff))) else ""
            w.writerow([
                int(r.row_id),
                int(r.label),
                g,
                int(float(r.prob_phish_cal) > tau_sys),
                int(float(r.prob_phish_cal) > 0.5),
                qv,
                int(float(r.q_final_locked) > tau_sys),
                gv,
                int(float(r.g_final_locked) > tau_sys),
                ql_s,
                gl_s,
            ])
    # Self-verify CSV immediately
    with out_csv.open("r", encoding="utf-8", newline="") as f:
        rdr = list(csv.DictReader(f))
    assert len(rdr) == len(df_pl) == 755
    assert list(rdr[0].keys()) == cols
    return sha256_file(out_csv)


def run_5role_unseen_floor_audit(tau_sys: float, tau_c1: float) -> dict:
    """Complete 5-role closed-branch floor audit on unseen_8llm_ham (11,202)."""
    qu = pd.read_parquet(R4D_DIR / "qwen_final_unseen_preds.parquet").sort_values("row_id").reset_index(drop=True)
    gu = pd.read_parquet(R4D_DIR / "gemma_final_unseen_preds.parquet").sort_values("row_id").reset_index(drop=True)
    mk = pd.read_parquet(R5_COLAB / "unseen_5role_disjoint_mask.parquet").sort_values("row_id").reset_index(drop=True)
    assert len(qu) == len(gu) == len(mk) == 11202
    assert (qu["row_id"].values == gu["row_id"].values).all()
    assert (qu["row_id"].values == mk["row_id"].values).all()

    p1 = qu["prob_phish_cal"].to_numpy(dtype=np.float64)
    gopen = qu["gate_open"].to_numpy(dtype=int) == 1
    qv = qu["s2_valid"].to_numpy(dtype=int) == 1
    gv = gu["s2_valid"].to_numpy(dtype=int) == 1
    ql = qu["s2_logit_diff"].to_numpy(dtype=np.float64)
    gl = gu["s2_logit_diff"].to_numpy(dtype=np.float64)
    cids = qu["cluster_group_id"].astype(str).to_numpy()

    c1_081 = (p1 > tau_sys).astype(int)
    c1_072 = (p1 > tau_c1).astype(int)
    c1_050 = (p1 > 0.5).astype(int)
    p_lock_q = (qu["final_score_qwen"].to_numpy(dtype=np.float64) > tau_sys).astype(int)
    p_lock_g = (gu["final_score_gemma"].to_numpy(dtype=np.float64) > tau_sys).astype(int)
    p_twothr = np.where(gopen, c1_050, c1_081)
    p_q_dec = np.where(gopen & qv, (ql > 0.0).astype(int), c1_081)
    p_g_dec = np.where(gopen & gv, (gl > 0.0).astype(int), c1_081)

    slices = {
        "all_11202": np.ones(len(qu), dtype=bool),
        "disjoint_val_c2_tune": mk["in_val_c2_tune"].to_numpy(dtype=int) == 0,
        "disjoint_val_and_test": mk["disjoint_val_and_test"].to_numpy(dtype=int) == 1,
        "disjoint_all_5_roles": mk["disjoint_all_5_roles"].to_numpy(dtype=int) == 1,
    }

    def _row_cl_fp(mask_arr, pred_arr):
        m = mask_arr
        n_r = int(m.sum())
        c_sub = cids[m]
        p_sub = pred_arr[m]
        n_cl = int(pd.Series(c_sub).nunique())
        fp_r = int(p_sub.sum())
        fp_cl = int(pd.DataFrame({"c": c_sub, "p": p_sub}).groupby("c")["p"].max().sum())
        return {
            "fp_rows": fp_r,
            "row_fpr": round(fp_r / n_r, 6) if n_r else 0.0,
            "fp_clusters": fp_cl,
            "cluster_fpr": round(fp_cl / n_cl, 6) if n_cl else 0.0,
        }

    out = {}
    for sname, m in slices.items():
        n_r = int(m.sum())
        n_cl = int(pd.Series(cids[m]).nunique())
        g_sub = gopen[m]
        closed_fp_arr = np.where(~gopen, c1_081, 0)
        out[sname] = {
            "n_rows": n_r,
            "n_clusters": n_cl,
            "n_open": int(g_sub.sum()),
            "open_rate": round(float(g_sub.mean()), 6) if n_r else 0.0,
            "closed_branch_floor_08084": _row_cl_fp(m, closed_fp_arr),
            "open_fp_counts": {
                "locked_qwen": int((p_lock_q[m & gopen]).sum()),
                "locked_gemma": int((p_lock_g[m & gopen]).sum()),
                "c1_05": int((c1_050[m & gopen]).sum()),
                "qwen_logit0": int((p_q_dec[m & gopen]).sum()),
                "gemma_logit0": int((p_g_dec[m & gopen]).sum()),
            },
            "total_policies": {
                "C1_0.072410": _row_cl_fp(m, c1_072),
                "C1_0.080839": _row_cl_fp(m, c1_081),
                "Qwen_Locked": _row_cl_fp(m, p_lock_q),
                "Gemma_Locked": _row_cl_fp(m, p_lock_g),
                "TwoThr_C1_open05": _row_cl_fp(m, p_twothr),
                "Qwen_Decoupled_logit0": _row_cl_fp(m, p_q_dec),
                "Gemma_Decoupled_logit0": _row_cl_fp(m, p_g_dec),
            },
        }
    return out


def save_fig(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG] Saved {stem}.png and {stem}.pdf", flush=True)


def make_figure_1(p2c: dict):
    """Fig 1: Platt Scaling Cutpoint Collapse & Empirical Stage-2 Logit Distribution on Open Test Rows."""
    qf = pd.read_parquet(R4D_DIR / "qwen_final_test_preds.parquet").sort_values("row_id").reset_index(drop=True)
    gf = pd.read_parquet(R4D_DIR / "gemma_final_test_preds.parquet").sort_values("row_id").reset_index(drop=True)
    tau_sys = float(p2c["thresholds"]["tau_sys"])
    pl = p2c["platt_cutpoint_proof"]
    qa, qb = pl["qwen"]["platt_a"], pl["qwen"]["platt_b"]
    ga, gb = pl["gemma4"]["platt_a"], pl["gemma4"]["platt_b"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.5), gridspec_kw={"width_ratios": [1.05, 1.0]})

    # Panel (a): Platt curves over realistic logit range [-20, 20]
    xs = np.linspace(-20.0, 20.0, 400)
    yq = sigmoid(qa * xs + qb)
    yg = sigmoid(ga * xs + gb)
    ax1.plot(xs, yq, color=C_BLUE, lw=2.3, label=f"Qwen3.5-9B Platt ($a={qa:.4f}, b={qb:.3f}$)")
    ax1.plot(xs, yg, color=C_VERM, lw=2.3, label=f"Gemma-4-12B Platt ($a={ga:.4f}, b={gb:.3f}$)")
    ax1.axhline(tau_sys, color=C_DARK, ls="--", lw=1.6, label=rf"Shared $\tau_{{\mathrm{{sys}}}} = {tau_sys:.4f}$ (Cluster-CP95)")
    ax1.axhline(0.231081, color=C_GREY, ls=":", lw=1.4, label=r"$\tau_{\mathrm{val\_cal}} = 0.2311$")
    ax1.axhspan(0.45, 0.72, color=C_SKY, alpha=0.14)
    ax1.annotate(
        f"Entire observed range [-20, +20]\nsits far above $\\tau_{{\\mathrm{{sys}}}}$:\nmin $p_2$ = {pl['qwen']['test_open_valid_min_p2']:.3f} (Qwen),\n{pl['gemma4']['test_open_valid_min_p2']:.3f} (Gemma)\n$\\Rightarrow$ 100% valid open rows\nclassified as phishing!",
        xy=(-14, 0.48), xytext=(-19.2, 0.13),
        fontsize=8.0, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.35", fc="#FFF7ED", ec=C_ORANGE, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.2),
    )
    ax1.text(19.5, tau_sys + 0.025, r"Implied $\ell^* = -93.1$ (Qwen), $-354.3$ (Gemma)", ha="right", fontsize=7.9, color=C_DARK, style="italic")
    ax1.set_xlim(-20.5, 20.5)
    ax1.set_ylim(0.0, 0.88)
    ax1.set_xlabel(r"Stage-2 Verdict Logit Margin $\ell = \mathrm{logit}(\mathrm{phish}) - \mathrm{logit}(\mathrm{non\_phish})$")
    ax1.set_ylabel(r"Platt-Calibrated Score $p_2(\ell) = \sigma(a\ell + b)$")
    ax1.set_title("(a) Platt Flattening Fails Open Under Shared $\\tau_{\\mathrm{sys}}$", pad=10)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94)

    # Panel (b): Empirical test open logit distributions (n=149 common valid open rows)
    m_both = (qf["gate_open"] == 1) & (qf["s2_valid"] == 1) & (gf["s2_valid"] == 1)
    yb = qf.loc[m_both, "label"].to_numpy(dtype=int)
    ql = qf.loc[m_both, "s2_logit_diff"].to_numpy(dtype=np.float64)

    bins = np.linspace(-20, 20, 21)
    ax2.hist(ql[yb == 0], bins=bins, alpha=0.55, color=C_BLUE, edgecolor="white", label=f"Qwen $y=0$ benign ($n={(yb==0).sum()}$, FP@0={int((ql[yb==0]>0).sum())})")
    ax2.hist(ql[yb == 1], bins=bins, alpha=0.55, color=C_ORANGE, edgecolor="white", label=f"Qwen $y=1$ phish ($n={(yb==1).sum()}$, TP@0={int((ql[yb==1]>0).sum())})")
    ax2.axvline(0.0, color=C_GREEN, lw=2.2, ls="-", label=r"Decoupled open boundary $\ell > 0$")
    ax2.annotate(
        "Rescued benign TNs ($\\ell \\leq 0$):\nQwen: 68/82 (82.9%)\nGemma: 78/82 (95.1%)\nLocked Platt: 0/82 (0%)",
        xy=(-10.0, 12), xytext=(-19.8, 22.5),
        fontsize=8.0, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.35", fc="#ECFDF5", ec=C_GREEN, lw=1.0),
    )
    ax2.set_xlim(-21, 21)
    ax2.set_ylim(0, 42)
    ax2.set_xlabel(r"Empirical Stage-2 Logit Margin $\ell$ (149 Common Valid Open Rows)")
    ax2.set_ylabel("Email Count")
    ax2.set_title("(b) Stage-2 Discriminability Intact at $\\ell=0$ (AUC 0.785 / 0.808)", pad=10)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94)

    fig.tight_layout(w_pad=3.2)
    save_fig(fig, "fig1_platt_cutpoint_and_logit_dist")


def make_figure_2(p2c: dict):
    """Fig 2: Row-FPR vs Cluster-FPR Reconciliation & Macro-F1 vs Row-FPR Pareto Frontier (Track A Test 18,575)."""
    pol = p2c["test_policies_18575"]
    items = [
        ("C1@0.072\n(Locked)", "C1_at_0.072410", C_GREY),
        ("C1@0.081\n(Locked)", "C1_at_0.080839", C_SKY),
        ("Qwen\nLocked", "Qwen_Locked", C_VERM),
        ("Gemma\nLocked", "Gemma_Locked", C_PURPLE),
        ("Two-Thr C1\n(0 LLM)", "TwoThr_C1_closed081_open05", C_ORANGE),
        ("Qwen Dec.\n(ℓ > 0)", "Qwen_open_logit_gt_0", C_BLUE),
        ("Gemma Dec.\n(ℓ > 0)", "Gemma_open_logit_gt_0", C_GREEN),
    ]
    labels = [x[0] for x in items]
    row_fpr = [pol[x[1]]["row_level"]["fpr"] * 100.0 for x in items]
    cl_fpr = [pol[x[1]]["cluster_level"]["cluster_fpr_pure_neg"] * 100.0 for x in items]
    mf1 = [pol[x[1]]["row_level"]["macro_f1"] * 100.0 for x in items]
    colors = [x[2] for x in items]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7), gridspec_kw={"width_ratios": [1.12, 1.0]})

    # Panel (a): Grouped bar chart Row-FPR vs Cluster-FPR
    x = np.arange(len(items))
    w = 0.36
    b1 = ax1.bar(x - w / 2, row_fpr, width=w, color=C_VERM, alpha=0.85, label="Row-level FPR (15,163 neg rows)")
    b2 = ax1.bar(x + w / 2, cl_fpr, width=w, color=C_BLUE, alpha=0.88, label="Cluster-level FPR (11,431 pure-neg clusters)")
    ax1.axhline(1.0, color=C_DARK, ls="--", lw=1.6, label="1.00% FPR Budget Target")
    for rect in b1:
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + 0.025, f"{h:.2f}", ha="center", va="bottom", fontsize=7.3, color=C_VERM, fontweight="bold")
    for rect in b2:
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + 0.025, f"{h:.2f}", ha="center", va="bottom", fontsize=7.3, color=C_BLUE)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.9)
    ax1.set_ylim(0, 1.68)
    ax1.set_ylabel("False Positive Rate (%)")
    ax1.set_title("(a) Cluster-CP95 Holds on Clusters (≤0.86%); Multiplicity Breaks Row-FPR", pad=10)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95)

    # Panel (b): Pareto Frontier (Row-FPR vs Macro-F1) with non-overlapping leader arrows
    ax2.axvspan(0.52, 1.0, color=C_GREEN, alpha=0.07, label="Compliant Region (Row-FPR ≤ 1.0%)")
    ax2.axvline(1.0, color=C_DARK, ls="--", lw=1.5)
    # Absolute (xytext) coordinates carefully placed in open white space
    ann_specs = [
        ("C1@0.072 (1.11%, 98.02%)", (1.03, 97.90), "right"),
        ("C1@0.081 (1.09%, 98.03%)", (1.16, 98.17), "center"),
        ("Qwen Locked (1.21%, 97.94%)", (1.20, 97.83), "center"),
        ("Gemma Locked (1.22%, 97.93%)", (1.26, 98.07), "center"),
        ("Two-Thr C1 [0 LLM]\n(0.94%, 98.09%)", (0.64, 98.06), "left"),
        ("Qwen Dec. (ℓ>0)\n(0.76%, 98.31%)", (0.81, 98.38), "left"),
        ("Gemma Dec. (ℓ>0)\n(0.63%, 98.37%)", (0.60, 98.44), "left"),
    ]
    for idx, (rf, f1v, col, (txt, xytext, ha)) in enumerate(zip(row_fpr, mf1, colors, ann_specs)):
        mk = "s" if idx < 4 else ("D" if idx == 4 else "o")
        sz = 95 if idx >= 4 else 72
        ax2.scatter([rf], [f1v], color=col, marker=mk, s=sz, edgecolor="black", linewidth=0.75, zorder=5)
        ax2.annotate(
            txt, xy=(rf, f1v), xytext=xytext,
            fontsize=7.5, ha=ha, va="center", color=C_DARK,
            fontweight="bold" if idx >= 4 else "normal",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.85, shrinkA=2, shrinkB=5),
        )
    ax2.annotate("", xy=(row_fpr[5], mf1[5]), xytext=(row_fpr[2], mf1[2]),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.45, ls="--", shrinkA=7, shrinkB=7))
    ax2.annotate("", xy=(row_fpr[6], mf1[6]), xytext=(row_fpr[3], mf1[3]),
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.45, ls="--", shrinkA=7, shrinkB=7))
    ax2.set_xlim(0.55, 1.38)
    ax2.set_ylim(97.76, 98.53)
    ax2.set_xlabel("Track A Test Row-Level FPR (%) [n = 15,163 negatives]")
    ax2.set_ylabel("Macro-F1 (%) [n = 18,575]")
    ax2.set_title("(b) Decoupling Moves Both LLMs Past Two-Thr C1 Into ≤1% Budget", pad=10)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.95)

    fig.tight_layout(w_pad=3.2)
    save_fig(fig, "fig2_row_vs_cluster_fpr_and_replay")


def make_figure_3(unseen_5role: dict, err_tax: dict):
    """Fig 3: Unseen 8-LLM Closed-Branch FP Floor (All 3 Provenance Tiers) & private_manual Error Taxonomy."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6), gridspec_kw={"width_ratios": [1.1, 1.0]})

    # Panel (a): Stacked bar of Closed FP floor + Open FP across 3 tiers
    tiers = [
        ("All Unseen\n(n=11,202)", "all_11202"),
        ("Disjoint Val+Test\n(n=10,035)", "disjoint_val_and_test"),
        (f"Disjoint All-5 Roles\n(n={unseen_5role['disjoint_all_5_roles']['n_rows']:,})", "disjoint_all_5_roles"),
    ]
    pol_labels = ["Locked", "Two-Thr C1", "Qwen Dec.", "Gemma Dec."]
    pol_keys = ["Qwen_Locked", "TwoThr_C1_open05", "Qwen_Decoupled_logit0", "Gemma_Decoupled_logit0"]
    pol_colors = [C_VERM, C_ORANGE, C_BLUE, C_GREEN]

    x_base = np.arange(len(tiers))
    w = 0.19
    for j, (plbl, pkey, pcol) in enumerate(zip(pol_labels, pol_keys, pol_colors)):
        closed_vals = []
        open_vals = []
        for _, tkey in tiers:
            td = unseen_5role[tkey]
            cf = td["closed_branch_floor_08084"]["row_fpr"] * 100.0
            tf = td["total_policies"][pkey]["row_fpr"] * 100.0
            closed_vals.append(cf)
            open_vals.append(max(0.0, tf - cf))
        xpos = x_base + (j - 1.5) * w
        ax1.bar(xpos, closed_vals, width=w * 0.92, color="#CBD5E1", edgecolor=C_DARK, linewidth=0.5,
                label="Closed-branch FP floor (Stage-2 unreachable)" if j == 0 else None)
        ax1.bar(xpos, open_vals, width=w * 0.92, bottom=closed_vals, color=pcol, alpha=0.88, label=f"{plbl} (open FP)")
        for xi, cv, ov in zip(xpos, closed_vals, open_vals):
            ax1.text(xi, cv + ov + 0.06, f"{cv+ov:.2f}%", ha="center", va="bottom", fontsize=6.9, color=C_DARK)

    ax1.axhline(1.0, color=C_DARK, ls="--", lw=1.5, label="1.00% FPR Budget")
    ax1.set_xticks(x_base)
    ax1.set_xticklabels([t[0] for t in tiers], fontsize=8.3)
    ax1.set_ylim(0, 5.05)
    ax1.set_ylabel("Unseen 8-LLM Ham Row-FPR (%)")
    ax1.set_title("(a) Closed-Branch Floor Exceeds 1% Across All 5-Role Tiers", pad=10)
    ax1.legend(loc="upper center", ncol=2, fontsize=7.4, frameon=True, framealpha=0.95)

    # Panel (b): private_manual (29/182 FP) Error Taxonomy + Branch Attribution
    pm = err_tax["private_manual"]
    cat_map = [
        ("Security / Account\nNotification", "security_account_notification"),
        ("HR / Corporate\nInternal Ops", "hr_corporate_internal_ops"),
        ("Other General\nBenign", "other_general_benign"),
        ("Billing / Invoice\nPayment", "billing_invoice_payment"),
        ("Commercial /\nNewsletter", "commercial_newsletter_promo"),
    ]
    c_labels = [c[0] for c in cat_map]
    fp_cnts = [pm["fp_category_counts"].get(c[1], 0) for c in cat_map]
    tn_cnts = [pm["tn_category_counts"].get(c[1], 0) for c in cat_map]
    fp_rates = [100.0 * fp / max(fp + tn, 1) for fp, tn in zip(fp_cnts, tn_cnts)]

    y_pos = np.arange(len(cat_map))
    bars = ax2.barh(y_pos, fp_cnts, color=C_VERM, alpha=0.85, height=0.58)
    for bar, fpc, tnc, fpr_c in zip(bars, fp_cnts, tn_cnts, fp_rates):
        ax2.text(fpc + 0.35, bar.get_y() + bar.get_height() / 2,
                 f"{fpc}/{fpc+tnc} ({fpr_c:.1f}%)", va="center", ha="left", fontsize=8.0, color=C_DARK)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(c_labels, fontsize=8.2)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 22.0)
    ax2.set_xlabel("False Positive Count in private_manual (29/182 = 15.93%, 10/25 clusters)")
    ax2.set_title("(b) private_manual FP Taxonomy: 22/29 Closed; LLM Rescues 6–7/7", pad=10)
    ax2.text(
        10.0, 3.65,
        "Branch split (29 FPs):\n"
        "• Closed branch: 22/29 (75.9%)\n"
        "• Open branch: 7/29 (24.1%)\n"
        "  - Qwen Dec. rescues 6/7 (85.7%)\n"
        "  - Gemma Dec. rescues 7/7 (100%)\n"
        "Top tab16 shift: CTA credential (+1.09)",
        fontsize=7.8, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.4", fc="#F8FAFC", ec=C_BLUE, lw=1.0),
    )

    fig.tight_layout(w_pad=3.2)
    save_fig(fig, "fig3_unseen_closed_branch_floor")


def make_figure_4(plens_res: dict, lat_rep: dict):
    """Fig 4: Prospective Blind Holdout (PhishPLENS 755 Real .eml) & Homogeneous Single-GPU batch=1 Latency."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.6), gridspec_kw={"width_ratios": [1.0, 1.12]})

    # Panel (a): PhishPLENS pre-registered policies (Row-FPR, Recall, Macro-F1)
    pol = plens_res["policies"]
    p_items = [
        ("C1@0.081", "C1_at_0.080839"),
        ("Qwen\nLocked", "Qwen_Locked_Platt33_shared081"),
        ("Gemma\nLocked", "Gemma_Locked_Platt33_shared081"),
        ("Two-Thr\nC1 (081)", "TwoThr_C1_closed081_open05"),
        ("Qwen\nDec (081)", "Decoupled_Qwen_closed081_logit0"),
        ("Gemma\nDec (081)", "Decoupled_Gemma_closed081_logit0"),
    ]
    x = np.arange(len(p_items))
    fprs = [pol[k]["row_level"]["fpr"] * 100.0 for _, k in p_items]
    recs = [pol[k]["row_level"]["recall"] * 100.0 for _, k in p_items]
    mf1s = [pol[k]["row_level"]["macro_f1"] * 100.0 for _, k in p_items]

    w = 0.27
    b1 = ax1.bar(x - w, fprs, width=w, color=C_VERM, alpha=0.86, label="Row-FPR (%)")
    b2 = ax1.bar(x, recs, width=w, color=C_SKY, alpha=0.88, label="Recall (%)")
    b3 = ax1.bar(x + w, mf1s, width=w, color=C_BLUE, alpha=0.88, label="Macro-F1 (%)")
    for bars_g in (b1, b2, b3):
        for r in bars_g:
            h = r.get_height()
            ax1.text(r.get_x() + r.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=6.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([t[0] for t in p_items], fontsize=7.9)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Percentage (%)")
    n_op = plens_res["open_branch_audit"]["n_open"]
    ax1.set_title(f"(a) Prospective Blind Holdout: PhishPLENS (n=755, open={n_op})", pad=10)
    ax1.legend(loc="upper right", ncol=3, fontsize=7.6, frameon=True, framealpha=0.95)

    # Panel (b): Homogeneous single-GPU batch=1 latency (log scale horizontal bars with p50/p95/p99 markers)
    gpu_short = lat_rep["gpu_name"].replace("NVIDIA ", "")
    comp = lat_rep["components_measured_b1"]
    e2e = lat_rep["e2e_1000_stratified_b1_esc_0p9pct"]
    lat_items = [
        ("C1 + G4 Gate\n(n=1,000, b=1)", comp["c1_plus_g4_gate_1000"], C_BLUE),
        ("E2E Qwen Cls-Only\n(n=1,000, 0.9% esc)", e2e["qwen_classify_only"], C_SKY),
        ("E2E Gemma Cls-Only\n(n=1,000, 0.9% esc)", e2e["gemma_classify_only"], C_GREEN),
        ("Tier-1 XAI Occlusion\n(n=100, b=1)", comp["tier1_span_occlusion_xai_100"], C_ORANGE),
        ("E2E Qwen + XAI\n(n=1,000, 0.9% esc)", e2e["qwen_with_xai"], C_PURPLE),
        ("Stage-2 Qwen3.5-9B\n(n=50 open, b=1)", comp["stage2_qwen35_9b_open_50"], C_VERM),
        ("Stage-2 Gemma-4-12B\n(n=50 open, b=1)", comp["stage2_gemma4_12b_open_50"], C_DARK),
    ]
    y_pos = np.arange(len(lat_items))
    means = [it[1]["mean_ms"] for it in lat_items]
    p50s = [it[1]["p50_ms"] for it in lat_items]
    p95s = [it[1]["p95_ms"] for it in lat_items]
    p99s = [it[1]["p99_ms"] for it in lat_items]
    cols = [it[2] for it in lat_items]

    ax2.barh(y_pos, means, color=cols, alpha=0.35, height=0.55, edgecolor=cols, linewidth=1.1, label="Mean (ms)")
    ax2.scatter(p50s, y_pos, color=C_DARK, marker="o", s=38, zorder=5, label="p50 (ms)")
    ax2.scatter(p95s, y_pos, color=C_ORANGE, marker="^", s=46, zorder=6, label="p95 (ms)")
    ax2.scatter(p99s, y_pos, color=C_VERM, marker="D", s=40, zorder=6, label="p99 (ms)")
    for yi, m_v, p50_v, p99_v in zip(y_pos, means, p50s, p99s):
        txt_x = max(m_v, p99_v) * 1.28
        ax2.text(txt_x, yi, f"μ={m_v:.1f} | p50={p50_v:.1f} | p99={p99_v:.0f}", va="center", ha="left", fontsize=7.2, color=C_DARK)
    ax2.set_xscale("log")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([it[0] for it in lat_items], fontsize=7.8)
    ax2.invert_yaxis()
    ax2.set_xlim(1.0, 2.2e6)
    ax2.set_xlabel("Wall-Clock Latency (ms, log scale, torch.cuda.synchronize())")
    ax2.set_title(f"(b) Homogeneous Single-GPU batch=1 Latency ({gpu_short})", pad=10)
    ax2.legend(loc="upper right", ncol=2, fontsize=7.5, frameon=True, framealpha=0.95)

    fig.tight_layout(w_pad=3.2)
    save_fig(fig, "fig4_prospective_holdout_and_latency")


def main():
    print("=== [ROUND 5 STAGE 3] Local CPU-Only Final Statistical Audit & 4 Q1 Figures ===", flush=True)
    lock = json.loads((R5_DIR / "round5_prospective_protocol_lock.json").read_text(encoding="utf-8"))
    p2c = json.loads((P2_DIR / "phase2c_paper1_master_verified.json").read_text(encoding="utf-8"))
    err_tax = json.loads((R5_DIR / "phase0_private_manual_error_taxonomy.json").read_text(encoding="utf-8"))
    prov_5role = json.loads((R5_COLAB / "round5_5role_provenance_audit.json").read_text(encoding="utf-8"))
    lat_rep = json.loads((R5_COLAB / "round5_latency_homogeneous_a100_b1.json").read_text(encoding="utf-8"))
    colab_sum = json.loads((R5_COLAB / "round5_colab_summary.json").read_text(encoding="utf-8"))

    fp_cfg = lock["frozen_parameters"]
    tau_sys = float(fp_cfg["tau_sys_cluster_cp95"])
    tau_c1 = float(fp_cfg["tau_c1_cluster_cp95"])

    # 1. Verify Colab parity & coverage assertions
    assert colab_sum["parity_check_64"]["max_p_diff"] < 5e-3
    assert colab_sum["parity_check_64"]["gate_match"] >= 63

    # 2. Complete 5-role unseen_8llm_ham closed-branch floor audit
    unseen_5role = run_5role_unseen_floor_audit(tau_sys, tau_c1)
    print("[5-ROLE UNSEEN FLOOR]", json.dumps(unseen_5role["disjoint_all_5_roles"], indent=2), flush=True)

    # 3. Prospective Blind External Holdouts: PhishPLENS (755) & PhishVal v3 (2,000)
    df_pl = pd.read_parquet(R5_COLAB / "phishplens_r5_preds.parquet")
    df_pv = pd.read_parquet(R5_COLAB / "phishval_v3_r5_preds.parquet")
    assert len(df_pl) == 755 and len(df_pv) == 2000

    pl_subgroups = {
        "lang_EN_274": (df_pl["lang_bucket"] == "en").to_numpy(),
        "lang_PL_461": (df_pl["lang_bucket"] == "pl").to_numpy(),
        "lang_other_20": (df_pl["lang_bucket"] == "other").to_numpy(),
        "subset_university_495": (df_pl["source_subset"] == "university").to_numpy(),
        "subset_private_149": (df_pl["source_subset"] == "private").to_numpy(),
        "subset_crafted_111": (df_pl["source_subset"] == "crafted").to_numpy(),
        "neg_ham_only_246": (df_pl["orig_class_3way"] == "ham").to_numpy(),
        "neg_spam_only_132": (df_pl["orig_class_3way"] == "spam").to_numpy(),
        "pos_urlless_132": ((df_pl["label"] == 1) & (df_pl["is_truly_url_less"])).to_numpy(),
    }
    plens_res = evaluate_holdout_suite(df_pl, "PhishPLENS_755_RealEML", fp_cfg, pl_subgroups, run_boot=True)

    pv_subgroups = {
        "original_v1_real_100": (df_pv["source_category"] == "original_v1").to_numpy(),
        "generated_v3_1900": (df_pv["source_category"] == "generated_v3").to_numpy(),
    }
    pv3_res = evaluate_holdout_suite(df_pv, "PhishVal_v3_2000_EN", fp_cfg, pv_subgroups, run_boot=True)

    # 4. Export zero-text PhishPLENS verification CSV (11-column schema)
    pl_csv_path = R5_DIR / "phishplens_verification_flags.csv"
    pl_csv_sha = export_phishplens_verification_csv(df_pl, tau_sys, pl_csv_path)
    print(f"[CSV] Exported {pl_csv_path} | sha256={pl_csv_sha[:16]}...", flush=True)

    # 5. Generate all 4 Q1 Figures (300 DPI PNG + Vector PDF)
    make_figure_1(p2c)
    make_figure_2(p2c)
    make_figure_3(unseen_5role, err_tax)
    make_figure_4(plens_res, lat_rep)

    # 6. Write master verified Round 5 JSON report
    fig_files = {}
    for stem in (
        "fig1_platt_cutpoint_and_logit_dist",
        "fig2_row_vs_cluster_fpr_and_replay",
        "fig3_unseen_closed_branch_floor",
        "fig4_prospective_holdout_and_latency",
    ):
        png_p = FIG_DIR / f"{stem}.png"
        pdf_p = FIG_DIR / f"{stem}.pdf"
        assert png_p.exists() and pdf_p.exists()
        fig_files[stem] = {
            "png_bytes": png_p.stat().st_size,
            "pdf_bytes": pdf_p.stat().st_size,
            "png_sha256": sha256_file(png_p),
        }

    master_r5 = {
        "schema_version": "round5_complete_verified_report_v1",
        "gpu_used_local": False,
        "runtime_sec": round(time.time() - T0, 2),
        "protocol_lock_sha256": lock["lock_content_sha256"],
        "colab_run_summary": colab_sum,
        "weakness_3_5role_provenance": {
            "provenance_audit_raw": prov_5role,
            "unseen_8llm_ham_4tier_floor": unseen_5role,
        },
        "weakness_4_error_taxonomy": err_tax,
        "weakness_1_prospective_external_holdout": {
            "primary_PhishPLENS_755": plens_res,
            "secondary_PhishVal_v3_2000": pv3_res,
            "phishplens_verification_csv": str(pl_csv_path),
            "phishplens_verification_csv_sha256": pl_csv_sha,
        },
        "weakness_2_homogeneous_single_gpu_latency": {
            k: v for k, v in lat_rep.items() if k != "raw_samples_ms"
        },
        "weakness_7_q1_figures": fig_files,
    }
    out_json = R5_DIR / "round5_complete_verified_report.json"
    out_json.write_text(json.dumps(master_r5, indent=2), encoding="utf-8")
    print(f"\n=== [ROUND 5 STAGE 3 COMPLETE] {out_json} ({out_json.stat().st_size:,} bytes) in {master_r5['runtime_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
