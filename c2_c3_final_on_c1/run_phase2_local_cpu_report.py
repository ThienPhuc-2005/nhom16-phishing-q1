"""
Phase 2 — Local CPU-Only Final Aggregation, Paired Stratified Cluster Bootstrap (B=1,000),
5-Way Negative Strata, 3-Slice Unseen Lineage Audit, Latency p50/p95/p99 (With/Without XAI),
Raw Logit Diagnostic (Qwen3.5-9B vs Gemma-4-12B-it), Post-Hoc Full-Dev Platt Diagnostic, and A3 Appendix.

Strictly ZERO local GPU usage (CUDA_VISIBLE_DEVICES="", does not import torch).
"""
import json
import math
import os
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from scipy.stats import binom, kendalltau, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, recall_score, roc_auc_score

SEED = 42
BASE = Path(r"C:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat")
P0_DIR = BASE / "c2_c3_final_on_c1" / "round4d_phase0_audit"
P1_DIR = BASE / "c2_c3_final_on_c1" / "round4d_a100_outputs" / "r4d_outputs"
OUT_DIR = BASE / "c2_c3_final_on_c1" / "round4d_phase2_final"
OUT_DIR.mkdir(parents=True, exist_ok=True)

STAGE1_MS_AVG = 3.04
TIER1_XAI_MS_AVG = 67.70
NEG_STRATA_SUB = ["human_mixed", "spam_mixed", "public_seeded", "private_manual", "modern_bec_2llm"]


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def exact_cp95_thr(scores: np.ndarray, y: np.ndarray, clusters: np.ndarray | None = None, alpha_fpr: float = 0.01, delta: float = 0.05) -> dict:
    neg_m = y == 0
    if clusters is not None:
        arr = pd.DataFrame({"c": clusters[neg_m], "s": scores[neg_m]}).groupby("c")["s"].max().to_numpy(dtype=np.float64)
    else:
        arr = np.asarray(scores[neg_m], dtype=np.float64)
    arr = np.sort(arr)
    n = len(arr)
    best_k = -1
    for k in range(0, n + 1):
        if float(binom.cdf(k, n, alpha_fpr)) <= delta:
            best_k = k
        else:
            break
    thr = float(arr[-1]) if best_k <= 0 else float(arr[n - best_k - 1])
    return {"n": int(n), "k": int(best_k), "thr": thr, "n_ties_on_cal": int((scores == thr).sum())}


def full_cm_and_strata(df: pd.DataFrame, scores: np.ndarray, thr: float, gate_open: np.ndarray | None = None, s2_valid: np.ndarray | None = None) -> dict:
    y = df["label"].to_numpy()
    pred = (scores > thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    assert tp + fn == 3412 and fp + tn == 15163
    urlless_m = (y == 1) & (df["is_truly_url_less"].to_numpy() == 1)
    strata = {}
    for sn in NEG_STRATA_SUB:
        sm = (y == 0) & (df["sub_corpus"].to_numpy() == sn)
        sfp = int(((pred == 1) & sm).sum())
        strata[sn] = {"fp": sfp, "n": int(sm.sum()), "fpr": round(sfp / max(int(sm.sum()), 1), 5)}
    out = {
        "thr": round(float(thr), 6),
        "n_ties_on_test": int((scores == thr).sum()),
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "total_errors": fp + fn,
        "strict_fp_le_151": bool(fp <= 151),
        "fpr": round(fp / 15163.0, 5),
        "recall": round(tp / 3412.0, 5),
        "urlless_tp": int(((pred == 1) & urlless_m).sum()),
        "urlless_n": int(urlless_m.sum()),
        "urlless_rec": round(int(((pred == 1) & urlless_m).sum()) / 651.0, 5),
        "macro_f1": round(float(f1_score(y, pred, average="macro")), 5),
        "roc_auc": round(float(roc_auc_score(y, scores)), 5),
        "pr_auc": round(float(average_precision_score(y, scores)), 5),
        "five_way_neg_strata": strata,
    }
    if gate_open is not None and s2_valid is not None:
        g = gate_open.astype(bool)
        v = s2_valid.astype(bool)
        out["n_gate_open"] = int(g.sum())
        out["esc_rate"] = round(float(g.mean()), 5)
        out["n_fallback"] = int((g & (~v)).sum())
    return out


def paired_cluster_bootstrap_diff(y: np.ndarray, clusters: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, n_boot: int = 1000) -> dict:
    _, inv = np.unique(clusters, return_inverse=True)
    n_c = int(inv.max()) + 1
    y1 = (y == 1).astype(np.int64)
    y0 = 1 - y1
    pa1, pb1 = (pred_a == 1).astype(np.int64), (pred_b == 1).astype(np.int64)
    cols = [y1, y0, y1 * pa1, y0 * pa1, y0 * (1 - pa1), y1 * (1 - pa1), y1 * pb1, y0 * pb1, y0 * (1 - pb1), y1 * (1 - pb1)]
    C = np.column_stack([np.bincount(inv, weights=col, minlength=n_c) for col in cols])

    rng = np.random.default_rng(SEED)
    d_rec, d_fpr, d_f1 = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n_c, size=n_c), minlength=n_c).astype(np.float64)
        pos, neg, tpa, fpa, tna, fna, tpb, fpb, tnb, fnb = w @ C
        d_rec[b] = (tpa - tpb) / max(pos, 1.0)
        d_fpr[b] = (fpa - fpb) / max(neg, 1.0)
        f1a = 0.5 * ((2 * tpa / max(2 * tpa + fpa + fna, 1.0)) + (2 * tna / max(2 * tna + fna + fpa, 1.0)))
        f1b = 0.5 * ((2 * tpb / max(2 * tpb + fpb + fnb, 1.0)) + (2 * tnb / max(2 * tnb + fnb + fpb, 1.0)))
        d_f1[b] = f1a - f1b

    def _stats(arr):
        obs_mean = float(np.mean(arr))
        lo, hi = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
        # Centered two-sided bootstrap p-value with (b+1)/(B+1) floor (never literally 0.0!)
        centered = arr - obs_mean
        b_ext = int(np.sum(np.abs(centered) >= abs(obs_mean)))
        p_two = float((b_ext + 1) / (n_boot + 1))
        return {
            "mean_diff": round(obs_mean, 5),
            "ci95": [round(lo, 5), round(hi, 5)],
            "two_sided_centered_boot_p": round(p_two, 4),
            "n_boot": n_boot,
        }

    return {"delta_recall": _stats(d_rec), "delta_fpr": _stats(d_fpr), "delta_macro_f1": _stats(d_f1)}


def unseen_3slice_fpr(df_un: pd.DataFrame, scores: np.ndarray, thr: float, dev_clu: set, thr_clu: set, test_clu: set) -> dict:
    pred = (scores > thr).astype(int)
    clu = df_un["cluster_group_id"]
    m_all = np.ones(len(df_un), dtype=bool)
    m_val_dis = (~clu.isin(dev_clu | thr_clu)).to_numpy()
    m_vt_dis = (~clu.isin(dev_clu | thr_clu | test_clu)).to_numpy()
    out = {}
    for name, m in [("all_11202", m_all), ("strict_val_disjoint_10918", m_val_dis), ("strict_val_and_test_disjoint_10035", m_vt_dis)]:
        fp = int(pred[m].sum())
        n = int(m.sum())
        out[name] = {"fp": fp, "n": n, "fpr": round(fp / max(n, 1), 5)}
    return out


def latency_profile(gate_open: np.ndarray, s2_ms_arr: np.ndarray) -> dict:
    g = gate_open.astype(bool)
    ms_s2 = np.where(g & np.isfinite(s2_ms_arr) & (s2_ms_arr > 0), s2_ms_arr, 0.0)
    # Classify-only total per email: Stage1 (3.04ms) + Stage2 if escalated
    cls_ms = STAGE1_MS_AVG + ms_s2
    # With XAI (Tier-1 XAI 67.7ms on closed emails, Stage-2 JSON spans already emitted on open emails)
    xai_ms = np.where(g, STAGE1_MS_AVG + ms_s2, STAGE1_MS_AVG + TIER1_XAI_MS_AVG)
    open_ms = ms_s2[g & (ms_s2 > 0)]

    def _q(a):
        return {
            "mean_ms": round(float(np.mean(a)), 2),
            "p50_ms": round(float(np.percentile(a, 50)), 2),
            "p95_ms": round(float(np.percentile(a, 95)), 2),
            "p99_ms": round(float(np.percentile(a, 99)), 2),
            "max_ms": round(float(np.max(a)), 2),
        }

    return {
        "note": "Stage-1 baseline mean=3.04ms (L4); Tier-1 XLM-R XAI mean=67.70ms; Stage-2 measured per-batch ms on A100-40GB.",
        "classify_only_all_emails": _q(cls_ms),
        "with_xai_all_emails": _q(xai_ms),
        "stage2_open_route_only": _q(open_ms) if len(open_ms) > 0 else {},
    }


def main():
    t0 = time.time()
    manifest = json.loads((P0_DIR / "val_c2_split_manifest.json").read_text(encoding="utf-8"))
    locked_cfg = json.loads((P1_DIR / "locked_system_config.json").read_text(encoding="utf-8"))
    thr_man = json.loads((P1_DIR / "locked_threshold_manifest.json").read_text(encoding="utf-8"))
    p1_sum = json.loads((P1_DIR / "phase1_summary.json").read_text(encoding="utf-8"))

    df_q_te = pd.read_parquet(P1_DIR / "qwen_final_test_preds.parquet")
    df_q_un = pd.read_parquet(P1_DIR / "qwen_final_unseen_preds.parquet")
    df_g_te = pd.read_parquet(P1_DIR / "gemma_final_test_preds.parquet")
    df_g_un = pd.read_parquet(P1_DIR / "gemma_final_unseen_preds.parquet")
    df_c5 = pd.read_parquet(P1_DIR / "c5_round4d_e2e_900_obs.parquet")
    df_cf_g = pd.read_parquet(P1_DIR / "gemma_c3_counterfactual_pairs.parquet")

    dev_clu = set(manifest["dev_cluster_ids"])
    thr_clu = set(manifest["thr_cluster_ids"])
    test_clu = set(df_q_te["cluster_group_id"])

    TAU_QWEN_CLU = float(thr_man["qwen_cascade_cluster_cp95"]["thr"])
    TAU_C1_CLU = float(thr_man["stage1_c1_only_cluster_cp95"]["thr"])
    TAU_C1_ROW = float(thr_man["stage1_c1_only_row_cp95"]["thr"])
    TAU_GEMMA_CLU = float(p1_sum["step_1e_b2_gemma4"]["thr_cluster_cp95"]["thr"])

    # 1. Pre-Committed Round 4D Locked System Exact Tables (Qwen, Gemma-4-12B-it, Stage1_Only_C1)
    y_t = df_q_te["label"].to_numpy()
    clu_t = df_q_te["cluster_group_id"].to_numpy()
    p1_t = df_q_te["prob_phish_cal"].to_numpy(dtype=np.float64)
    q_sc = df_q_te["final_score_qwen"].to_numpy(dtype=np.float64)
    g_sc = df_g_te["final_score_gemma"].to_numpy(dtype=np.float64)

    locked_tables = {
        "Stage1_Only_C1_ClusterCP95": full_cm_and_strata(df_q_te, p1_t, TAU_C1_CLU),
        "Stage1_Only_C1_RowCP95": full_cm_and_strata(df_q_te, p1_t, TAU_C1_ROW),
        "Qwen35_9B_Locked_ClusterCP95": full_cm_and_strata(
            df_q_te, q_sc, TAU_QWEN_CLU, df_q_te["gate_open"].to_numpy(), df_q_te["s2_valid"].to_numpy()
        ),
        "Gemma4_12B_Locked_ClusterCP95": full_cm_and_strata(
            df_g_te, g_sc, TAU_GEMMA_CLU, df_g_te["gate_open"].to_numpy(), df_g_te["s2_valid"].to_numpy()
        ),
        "Gemma4_12B_FixedQwenThr": full_cm_and_strata(
            df_g_te, g_sc, TAU_QWEN_CLU, df_g_te["gate_open"].to_numpy(), df_g_te["s2_valid"].to_numpy()
        ),
    }

    locked_boot = {
        "Qwen_Locked_vs_C1_Locked_ClusterCP95": paired_cluster_bootstrap_diff(
            y_t, clu_t, (q_sc > TAU_QWEN_CLU).astype(int), (p1_t > TAU_C1_CLU).astype(int)
        ),
        "Gemma4_Locked_vs_C1_Locked_ClusterCP95": paired_cluster_bootstrap_diff(
            y_t, clu_t, (g_sc > TAU_GEMMA_CLU).astype(int), (p1_t > TAU_C1_CLU).astype(int)
        ),
        "Gemma4_Locked_vs_Qwen_Locked_ClusterCP95": paired_cluster_bootstrap_diff(
            y_t, clu_t, (g_sc > TAU_GEMMA_CLU).astype(int), (q_sc > TAU_QWEN_CLU).astype(int)
        ),
    }

    unseen_tables = {
        "Stage1_Only_C1_ClusterCP95": unseen_3slice_fpr(df_q_un, df_q_un["prob_phish_cal"].to_numpy(), TAU_C1_CLU, dev_clu, thr_clu, test_clu),
        "Qwen35_9B_Locked_ClusterCP95": unseen_3slice_fpr(df_q_un, df_q_un["final_score_qwen"].to_numpy(), TAU_QWEN_CLU, dev_clu, thr_clu, test_clu),
        "Gemma4_12B_Locked_ClusterCP95": unseen_3slice_fpr(df_g_un, df_g_un["final_score_gemma"].to_numpy(), TAU_GEMMA_CLU, dev_clu, thr_clu, test_clu),
    }

    # 2. Raw Stage-2 Discriminative Comparison (Invariant to Small-Sample n=33 Platt Compression!)
    m_both_valid = (df_q_te["gate_open"].to_numpy() == 1) & (df_q_te["s2_valid"].to_numpy() == 1) & (df_g_te["s2_valid"].to_numpy() == 1)
    y_open = y_t[m_both_valid]
    c1_open_p = p1_t[m_both_valid]
    q_open_raw = df_q_te["s2_logit_diff"].to_numpy(dtype=np.float64)[m_both_valid]
    g_open_raw = df_g_te["s2_logit_diff"].to_numpy(dtype=np.float64)[m_both_valid]

    # Unseen raw Stage-2 false positive rate at raw logit > 0 (intrinsic verdict == phishing)
    m_un_both = (df_q_un["gate_open"].to_numpy() == 1) & (df_q_un["s2_valid"].to_numpy() == 1) & (df_g_un["s2_valid"].to_numpy() == 1)
    q_un_raw_fp = int((df_q_un.loc[m_un_both, "s2_logit_diff"].to_numpy() > 0.0).sum())
    g_un_raw_fp = int((df_g_un.loc[m_un_both, "s2_logit_diff"].to_numpy() > 0.0).sum())
    c1_un_open_fp05 = int((df_q_un.loc[m_un_both, "prob_phish_cal"].to_numpy() > 0.5).sum())

    # Gemma raw logit counterfactual deletion shift (invert Platt sigmoid back to raw logit!)
    a_g = float(p1_sum["step_1e_b2_gemma4"]["platt_a"])
    b_g = float(p1_sum["step_1e_b2_gemma4"]["platt_b"])
    def _inv_platt(p_arr):
        pc = np.clip(p_arr, 1e-6, 1.0 - 1e-6)
        return (np.log(pc / (1.0 - pc)) - b_g) / max(a_g, 1e-8)

    cf_raw_orig = _inv_platt(df_cf_g["p_orig"].to_numpy())
    cf_raw_cit = _inv_platt(df_cf_g["p_cited_del"].to_numpy())
    cf_raw_rnd = _inv_platt(df_cf_g["p_rand_del"].to_numpy())
    dl_cit = np.abs(cf_raw_orig - cf_raw_cit)
    dl_rnd = np.abs(cf_raw_orig - cf_raw_rnd)
    fl_raw_cit = ((cf_raw_orig > 0.0) != (cf_raw_cit > 0.0)).astype(int)
    fl_raw_rnd = ((cf_raw_orig > 0.0) != (cf_raw_rnd > 0.0)).astype(int)

    # Cluster bootstrap on Gemma CF raw logit gain (dl_cit - dl_rnd)
    _, cf_inv = np.unique(df_cf_g["cluster_group_id"].to_numpy(), return_inverse=True)
    n_cf_c = int(cf_inv.max()) + 1
    diff_cf = dl_cit - dl_rnd
    rng_cf = np.random.default_rng(SEED)
    cf_boot = np.empty(1000)
    for b in range(1000):
        w = np.bincount(rng_cf.integers(0, n_cf_c, size=n_cf_c), minlength=n_cf_c)
        row_w = w[cf_inv]
        cf_boot[b] = float(np.sum(row_w * diff_cf) / max(np.sum(row_w), 1))
    cf_obs = float(np.mean(diff_cf))
    cf_p2 = float((int(np.sum(np.abs(cf_boot - cf_obs) >= abs(cf_obs))) + 1) / 1001.0)

    raw_s2_comparison = {
        "n_common_valid_open_test_rows": int(m_both_valid.sum()),
        "n_pos_in_open_test": int(y_open.sum()),
        "n_neg_in_open_test": int((y_open == 0).sum()),
        "c1_only_roc_auc_on_open_test": round(float(roc_auc_score(y_open, c1_open_p)), 5),
        "qwen35_9b_raw_logit_roc_auc_on_open_test": round(float(roc_auc_score(y_open, q_open_raw)), 5),
        "gemma4_12b_raw_logit_roc_auc_on_open_test": round(float(roc_auc_score(y_open, g_open_raw)), 5),
        "qwen35_9b_raw_logit_gt0_macro_f1": round(float(f1_score(y_open, (q_open_raw > 0).astype(int), average="macro")), 5),
        "gemma4_12b_raw_logit_gt0_macro_f1": round(float(f1_score(y_open, (g_open_raw > 0).astype(int), average="macro")), 5),
        "c1_prob_gt05_macro_f1_on_open_test": round(float(f1_score(y_open, (c1_open_p > 0.5).astype(int), average="macro")), 5),
        "unseen_open_raw_fp_comparison": {
            "n_common_valid_open_unseen": int(m_un_both.sum()),
            "c1_prob_gt05_fp": c1_un_open_fp05,
            "qwen35_9b_raw_logit_gt0_fp": q_un_raw_fp,
            "gemma4_12b_raw_logit_gt0_fp": g_un_raw_fp,
        },
        "gemma4_c3_raw_logit_counterfactual": {
            "n_pairs": len(df_cf_g),
            "n_unique_clusters": n_cf_c,
            "mean_abs_dlogit_cited": round(float(np.mean(dl_cit)), 4),
            "mean_abs_dlogit_rand": round(float(np.mean(dl_rnd)), 4),
            "ratio_cited_over_rand": round(float(np.mean(dl_cit) / max(np.mean(dl_rnd), 1e-8)), 3),
            "raw_verdict_flip_cited": round(float(np.mean(fl_raw_cit)), 4),
            "raw_verdict_flip_rand": round(float(np.mean(fl_raw_rnd)), 4),
            "cluster_boot_gain_mean": round(cf_obs, 4),
            "cluster_boot_gain_ci95": [round(float(np.percentile(cf_boot, 2.5)), 4), round(float(np.percentile(cf_boot, 97.5)), 4)],
            "two_sided_centered_boot_p": round(cf_p2, 4),
        },
    }

    # 3. POST-HOC DIAGNOSTIC (explicitly labeled post-hoc, 0 test peeking!):
    #    Diagnoses small-sample Platt collapse (n=33 OOD1% dev rows -> a=0.0297, b=+0.3307)
    #    vs fitting Platt on ALL S2-valid rows in val_c2_dev (~200 rows already in qwen_full_val_s2_cache.parquet!)
    df_val_all = pd.read_parquet(BASE / "c1_outputs" / "c1_track_a_val_c2_tune_preds_for_c2.parquet")
    df_val = df_val_all[~df_val_all["cluster_group_id"].isin({"grp_39125", "grp_14252", "grp_3289", "grp_6590", "grp_56067", "grp_56805"})].reset_index(drop=True)
    s2_val_full = pd.read_parquet(P1_DIR / "qwen_full_val_s2_cache.parquet")
    dev_m_v = df_val["cluster_group_id"].isin(dev_clu).to_numpy()
    thr_m_v = df_val["cluster_group_id"].isin(thr_clu).to_numpy()
    fit_all_dev = dev_m_v & (s2_val_full["s2_valid"].to_numpy() == 1)

    x_pl = s2_val_full.loc[fit_all_dev, "llm_logit_diff"].to_numpy(dtype=np.float64).reshape(-1, 1)
    y_pl = df_val.loc[fit_all_dev, "label"].to_numpy(dtype=np.int32)
    clf_pl = LogisticRegression(C=10.0, max_iter=1000).fit(x_pl, y_pl)
    a_full_dev, b_full_dev = float(clf_pl.coef_[0, 0]), float(clf_pl.intercept_[0])

    # Evaluate post-hoc Platt on val_c2_thr -> lock threshold -> check test & unseen
    df_thr_p = pd.read_parquet(P1_DIR / "qwen_final_val_thr_preds.parquet")
    s2_thr_full = s2_val_full.loc[thr_m_v].reset_index(drop=True)
    thr_act = (df_thr_p["gate_open"].to_numpy() == 1) & (s2_thr_full["s2_valid"].to_numpy() == 1)
    thr_sc_ph = np.where(
        thr_act,
        sigmoid(a_full_dev * s2_thr_full["llm_logit_diff"].fillna(0.0).to_numpy() + b_full_dev),
        df_thr_p["prob_phish_cal"].to_numpy(),
    )
    thr_ph_clu = exact_cp95_thr(thr_sc_ph, df_thr_p["label"].to_numpy(), clusters=df_thr_p["cluster_group_id"].to_numpy())
    thr_ph_row = exact_cp95_thr(thr_sc_ph, df_thr_p["label"].to_numpy(), clusters=None)

    te_act = (df_q_te["gate_open"].to_numpy() == 1) & (df_q_te["s2_valid"].to_numpy() == 1)
    te_sc_ph = np.where(te_act, sigmoid(a_full_dev * df_q_te["s2_logit_diff"].fillna(0.0).to_numpy() + b_full_dev), p1_t)
    un_act = (df_q_un["gate_open"].to_numpy() == 1) & (df_q_un["s2_valid"].to_numpy() == 1)
    un_sc_ph = np.where(un_act, sigmoid(a_full_dev * df_q_un["s2_logit_diff"].fillna(0.0).to_numpy() + b_full_dev), df_q_un["prob_phish_cal"].to_numpy())

    posthoc_platt_diag = {
        "label": "POST-HOC DIAGNOSTIC ONLY (diagnoses n=33 Platt slope collapse vs n=all valid S2 rows in val_c2_dev)",
        "n_dev_valid_rows_used": int(fit_all_dev.sum()),
        "n_dev_pos": int(y_pl.sum()),
        "n_dev_neg": int((y_pl == 0).sum()),
        "platt_a_full_dev": round(a_full_dev, 5),
        "platt_b_full_dev": round(b_full_dev, 5),
        "min_possible_p2_at_logit_m20": round(float(sigmoid(a_full_dev * (-20.0) + b_full_dev)), 5),
        "locked_n33_min_possible_p2_at_logit_m20": round(
            float(sigmoid(locked_cfg["qwen_stage2"]["platt_a"] * (-20.0) + locked_cfg["qwen_stage2"]["platt_b"])), 5
        ),
        "val_c2_thr_cluster_cp95": thr_ph_clu,
        "val_c2_thr_row_cp95": thr_ph_row,
        "test_at_cluster_cp95": full_cm_and_strata(df_q_te, te_sc_ph, thr_ph_clu["thr"], df_q_te["gate_open"].to_numpy(), df_q_te["s2_valid"].to_numpy()),
        "test_at_row_cp95": full_cm_and_strata(df_q_te, te_sc_ph, thr_ph_row["thr"], df_q_te["gate_open"].to_numpy(), df_q_te["s2_valid"].to_numpy()),
        "unseen_at_cluster_cp95": unseen_3slice_fpr(df_q_un, un_sc_ph, thr_ph_clu["thr"], dev_clu, thr_clu, test_clu),
        "paired_boot_vs_c1_cluster_cp95": paired_cluster_bootstrap_diff(
            y_t, clu_t, (te_sc_ph > thr_ph_clu["thr"]).astype(int), (p1_t > TAU_C1_CLU).astype(int)
        ),
    }

    # 4. C5 Stratified Paired Cluster Bootstrap across 3 conditions (B=1,000, resampling SAME cluster IDs simultaneously!)
    conds = ["atk1_entropy", "atk2_ood", "atk3_dual_robust"]
    sub_c = {c: df_c5[df_c5["condition"] == c].sort_values("cluster_group_id").reset_index(drop=True) for c in conds}
    for c in conds[1:]:
        assert (sub_c[c]["cluster_group_id"].to_numpy() == sub_c[conds[0]]["cluster_group_id"].to_numpy()).all()

    strata_arr = sub_c[conds[0]]["sub_corpus"].to_numpy()
    strata_indices = [np.where(strata_arr == s)[0] for s in sorted(np.unique(strata_arr))]

    # Also compute C5 E2E under raw_logit > 0 (diagnostic separating raw LLM judgment from n=33 Platt floor!)
    c5_raw_diag = {}
    for c in conds:
        sc_df = sub_c[c]
        g = sc_df["adv_gate_open"].to_numpy() == 1
        d1 = sc_df["adv_d1_at_tau_sys"].to_numpy()
        v = sc_df["adv_s2_valid"].to_numpy() == 1
        raw_l = sc_df["adv_s2_logit"].to_numpy(dtype=np.float64)
        d_raw = np.where(g & v, (raw_l > 0.0).astype(int), d1)
        c5_raw_diag[c] = {
            "n_open_valid": int((g & v).sum()),
            "raw_verdict_phish_among_fn_open": int(((d1 == 0) & g & v & (raw_l > 0.0)).sum()),
            "raw_fn_open_valid_total": int(((d1 == 0) & g & v).sum()),
            "raw_verdict_benign_flip_among_tp_open": int(((d1 == 1) & g & v & (raw_l <= 0.0)).sum()),
            "raw_tp_open_valid_total": int(((d1 == 1) & g & v).sum()),
            "cascade_recall_using_raw_verdict_gt0": round(float(d_raw.mean()), 5),
        }

    rng_c5 = np.random.default_rng(SEED)
    c5_boot_pairs = {}
    for ca, cb in [("atk2_ood", "atk1_entropy"), ("atk3_dual_robust", "atk1_entropy"), ("atk3_dual_robust", "atk2_ood")]:
        ra = sub_c[ca]["adv_dC_at_tau_sys"].to_numpy(dtype=np.float64)
        rb = sub_c[cb]["adv_dC_at_tau_sys"].to_numpy(dtype=np.float64)
        diffs = np.empty(1000)
        for b in range(1000):
            idx = np.concatenate([rng_c5.choice(si, size=len(si), replace=True) for si in strata_indices])
            diffs[b] = float(ra[idx].mean() - rb[idx].mean())
        obs = float(ra.mean() - rb.mean())
        p2 = float((int(np.sum(np.abs(diffs - obs) >= abs(obs))) + 1) / 1001.0)
        c5_boot_pairs[f"{ca}_minus_{cb}"] = {
            "obs_recall_diff": round(obs, 5),
            "ci95": [round(float(np.percentile(diffs, 2.5)), 5), round(float(np.percentile(diffs, 97.5)), 5)],
            "two_sided_centered_boot_p": round(p2, 4),
            "note": "Stratified paired cluster bootstrap (B=1,000) resampling identical cluster IDs across conditions.",
        }

    # 5. Latency Profiles (Separated: Classify-Only vs With-XAI + p50/p95/p99)
    lat_profiles = {
        "Qwen35_9B_OOD1pct": latency_profile(df_q_te["gate_open"].to_numpy(), df_q_te["s2_ms"].to_numpy()),
        "Gemma4_12B_OOD1pct": latency_profile(df_g_te["gate_open"].to_numpy(), df_g_te["s2_ms"].to_numpy()),
    }

    # 6. A3 Multi-Metric Ranking Robustness Appendix (Strict >= 10 common valid configs rule!)
    # Collect ONLY configurations with complete identical metrics across all 5 axes:
    # (macro_f1, roc_auc, recall, urlless_rec, 1 - unseen_fpr) on the exact same test (18,575) & unseen (11,202)
    s1_s1 = json.loads((BASE / "c1_outputs" / "c1_2_results_session_1_strict_m2b_m3.json").read_text(encoding="utf-8"))
    s1_s2 = json.loads((BASE / "c1_outputs" / "c1_2_results_session_2_ablations_weak.json").read_text(encoding="utf-8"))

    a3_rows = []
    # Add C1 StrictPhish models (exclude WithWeak8LLM because it saw 8-LLM!)
    for src_d, key, label in [
        (s1_s2, "M1_TextOnly_CE", "C1_M1_TextOnly"),
        (s1_s2, "M2_TextTab_SingleView_CE", "C1_M2_TextTab"),
        (s1_s1, "M2b_DualView_AugOnly", "C1_M2b_DualViewAug"),
        (s1_s1, "M3_Full_C1_Invariant", "C1_M3_Full_LockedCal"),
    ]:
        if key in src_d:
            r = src_d[key]
            # Extract cleanly from canonical_val_fpr1pct & unseen_8llm_ham
            can = r.get("test_full_canonical", {})
            ul = r.get("naturally_urlless_all", {})
            un = r.get("unseen_8llm_ham_fpr", {})
            if can and ul and un:
                a3_rows.append(
                    {
                        "config": label,
                        "macro_f1": float(can.get("macro_f1", np.nan)),
                        "roc_auc": float(can.get("roc_auc", np.nan)),
                        "recall": float(can.get("recall_at_val_fpr1pct", np.nan)),
                        "urlless_rec": float(ul.get("recall_at_val_fpr1pct", np.nan)),
                        "one_minus_unseen_fpr": 1.0 - float(un.get("fpr_at_val_fpr1pct", np.nan)),
                    }
                )
    # Add Round 4D locked C1 & Cascade configs (all strictly 0-missing, 0-seen 8-LLM!)
    for cname, t_rec, u_rec in [
        ("R4D_C1_Only_ClusterCP95", locked_tables["Stage1_Only_C1_ClusterCP95"], unseen_tables["Stage1_Only_C1_ClusterCP95"]),
        ("R4D_Qwen35_Locked_ClusterCP95", locked_tables["Qwen35_9B_Locked_ClusterCP95"], unseen_tables["Qwen35_9B_Locked_ClusterCP95"]),
        ("R4D_Gemma4_Locked_ClusterCP95", locked_tables["Gemma4_12B_Locked_ClusterCP95"], unseen_tables["Gemma4_12B_Locked_ClusterCP95"]),
        ("R4D_Qwen35_PostHocFullDevPlatt", posthoc_platt_diag["test_at_cluster_cp95"], posthoc_platt_diag["unseen_at_cluster_cp95"]),
    ]:
        a3_rows.append(
            {
                "config": cname,
                "macro_f1": t_rec["macro_f1"],
                "roc_auc": t_rec["roc_auc"],
                "recall": t_rec["recall"],
                "urlless_rec": t_rec["urlless_rec"],
                "one_minus_unseen_fpr": 1.0 - u_rec["all_11202"]["fpr"],
            }
        )

    df_a3 = pd.DataFrame(a3_rows).dropna()
    a3_report = {
        "n_valid_common_configs": int(len(df_a3)),
        "min_required_for_rank_corr": 10,
        "configs_table": df_a3.to_dict(orient="records"),
    }
    if len(df_a3) >= 10:
        metrics = ["macro_f1", "roc_auc", "recall", "urlless_rec", "one_minus_unseen_fpr"]
        tau_mat, rho_mat = {}, {}
        for m1 in metrics:
            tau_mat[m1], rho_mat[m1] = {}, {}
            for m2 in metrics:
                t_val, _ = kendalltau(df_a3[m1], df_a3[m2], variant="b")
                r_val, _ = spearmanr(df_a3[m1], df_a3[m2])
                tau_mat[m1][m2] = round(float(t_val), 4)
                rho_mat[m1][m2] = round(float(r_val), 4)
        a3_report["rank_correlation_computed"] = True
        a3_report["kendall_tau_b"] = tau_mat
        a3_report["spearman_rho"] = rho_mat
    else:
        a3_report["rank_correlation_computed"] = False
        a3_report["reason"] = (
            f"Only {len(df_a3)} strictly comparable valid configurations (< 10 pre-committed threshold); "
            "per Round 4D rule, rank-correlation coefficients are omitted and only the raw table is reported."
        )

    final_report = {
        "schema_version": "round4d_phase2_final_report_v1",
        "runtime_sec": round(time.time() - t0, 2),
        "gpu_used_local": False,
        "post_hoc_disclosure": (
            "All Round 4D split re-definitions and calibration audits were executed after prior Round 3 test exposure "
            "and are reported transparently as a locked-protocol post-hoc audit."
        ),
        "locked_primary_system": {
            "winning_gate": locked_cfg["winning_gate"],
            "winning_fusion": locked_cfg["winning_fusion"],
            "qwen_platt": {"a": locked_cfg["qwen_stage2"]["platt_a"], "b": locked_cfg["qwen_stage2"]["platt_b"], "n_fit": locked_cfg["qwen_stage2"]["n_dev_valid_fit_rows"]},
            "gemma_platt": {"a": a_g, "b": b_g, "n_fit": 33},
        },
        "locked_test_exact_tables": locked_tables,
        "locked_paired_cluster_bootstrap_B1000": locked_boot,
        "locked_unseen_3slice_fpr": unseen_tables,
        "raw_s2_discriminative_comparison_qwen_vs_gemma4": raw_s2_comparison,
        "post_hoc_full_dev_platt_diagnostic": posthoc_platt_diag,
        "c5_e2e_summary_from_phase1": p1_sum["step_1d_c5_e2e"],
        "c5_raw_verdict_diagnostic": c5_raw_diag,
        "c5_stratified_paired_cluster_bootstrap_B1000": c5_boot_pairs,
        "latency_profiles": lat_profiles,
        "a3_ranking_robustness_appendix": a3_report,
    }
    out_p = OUT_DIR / "phase2_final_verified_report.json"
    out_p.write_text(json.dumps(final_report, indent=2), encoding="utf-8")
    print(f"[PHASE-2 DONE] Saved {out_p} in {final_report['runtime_sec']}s", flush=True)
    print("\n=== LOCKED TEST SUMMARY ===")
    for k, v in locked_tables.items():
        print(f"  {k:34s} | thr={v['thr']:.4f} | FP={v['FP']:3d} (<=151:{str(v['strict_fp_le_151']):5s}) | FN={v['FN']:2d} | URL={v['urlless_tp']}/651 | F1={v['macro_f1']:.5f} | AUC={v['roc_auc']:.5f}")
    print("\n=== POST-HOC FULL-DEV PLATT DIAGNOSTIC ===")
    ph = posthoc_platt_diag
    print(f"  n_dev_valid={ph['n_dev_valid_rows_used']} ({ph['n_dev_pos']}+/{ph['n_dev_neg']}-) | a={ph['platt_a_full_dev']} b={ph['platt_b_full_dev']} | min_p2(-20)={ph['min_possible_p2_at_logit_m20']} (vs n=33: {ph['locked_n33_min_possible_p2_at_logit_m20']})")
    for tag in ("test_at_cluster_cp95", "test_at_row_cp95"):
        v = ph[tag]
        print(f"  {tag:24s} | thr={v['thr']:.4f} | FP={v['FP']:3d} (<=151:{str(v['strict_fp_le_151']):5s}) | FN={v['FN']:2d} | URL={v['urlless_tp']}/651 | F1={v['macro_f1']:.5f}")
    print("\n=== RAW S2 COMPARISON (QWEN3.5-9B vs GEMMA-4-12B-IT) ===")
    print(json.dumps(raw_s2_comparison, indent=2))
    print("\n=== C5 RAW VERDICT DIAGNOSTIC ===")
    print(json.dumps(c5_raw_diag, indent=2))
    print("\n=== A3 APPENDIX ===")
    print("n_valid_common_configs =", a3_report["n_valid_common_configs"], "| computed =", a3_report["rank_correlation_computed"])


if __name__ == "__main__":
    main()
