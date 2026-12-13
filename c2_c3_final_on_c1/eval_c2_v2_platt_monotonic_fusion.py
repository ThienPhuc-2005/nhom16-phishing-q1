"""
Leakage-Free C2 V2 Calibration & Monotonic Meta-Fusion Evaluator (Pure CPU).

Fixes Root Causes 2 & 3 from RESEARCH_HANDOFF_STATUS.md:
  - Replaces 1-param fit_temp(T) with 2-param Platt Scaling sigma(a*z + b) (fixes Stage-2 positive prior bias).
  - Replaces unconstrained LogitStack (which learned negative w2=-0.078) with Non-Negative Monotonic Meta-Fusion:
      (a) Constrained Monotonic Logit Fusion: sigma(w1*z1 + w2*z2 + b) with w1 >= 0, w2 >= 0 (L-BFGS-B NLL + L2 reg)
      (b) Feature-Conditioned OOD-Weighted Monotonic Fusion: sigma(w1*z1 + (w2_0 + w2_ood * g_ood_norm)*z2 + b)
          with w1 >= 0, w2_0 >= 0, w2_ood >= 0 (trusts Stage-2 MORE on genuine OOD emails, LESS on in-domain legacy!)
  - Compares Old Entropy Gate vs New OOD-Aware Gate (G_best) vs Subset-Pruned Entropy Gate across {1%, 2%, 3%} budgets.
  - ALL calibration, fusion weights, and Val-FPR<=1% thresholds are fit STRICTLY on val_c2_tune (6,818 rows).
  - Final evaluation on FULL 18,575 test + 11,202 unseen_8llm_ham with Paired Cluster Bootstrap (B=1,000).
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, f1_score, recall_score, roc_auc_score

SEED = 42
STAGE1_MS = 3.04
STAGE2_MS = 1438.42

BASE = Path(r"C:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat")
VAL_PQ = BASE / "c1_outputs" / "c1_track_a_val_c2_tune_preds_for_c2.parquet"
TEST_PQ = BASE / "c1_outputs" / "c1_track_a_test_preds_for_c2.parquet"
UNSEEN_PQ = BASE / "c2_c3_final_on_c1" / "c1_unseen_8llm_ham_preds.parquet"
QWEN_TEST_OLD_PQ = BASE / "c2_c3_final_on_c1" / "qwen3_5_9b" / "c2_stage2_test_preds_qwen3_5_9b.parquet"

V2_DIR = BASE / "c2_c3_final_on_c1" / "c2_v2_ood_fusion"
VAL_S2_PQ = V2_DIR / "c2_stage2_val_preds_qwen3_5_9b.parquet"
TEST_S2_DELTA_PQ = V2_DIR / "c2_stage2_test_ood_delta_qwen3_5_9b.parquet"
UNSEEN_S2_PQ = V2_DIR / "c2_stage2_unseen_preds_qwen3_5_9b.parquet"
GATE_SCORES_NPZ = V2_DIR / "c2_ood_gate_scores.npz"
PLAN_JSON = V2_DIR / "c2_ood_gate_oof_and_plan.json"

FEW_SHOT_CLUSTER_IDS = {"grp_39125", "grp_14252", "grp_3289", "grp_6590", "grp_56067", "grp_56805"}


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


def prob_to_logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def bce_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def fit_platt_2param(z: np.ndarray, y: np.ndarray, l2: float = 1e-3) -> tuple[float, float, float]:
    """Fits sigma(a * z + b) with a >= 0 strictly on validation data."""
    z = np.asarray(z, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    def obj(params):
        a, b = params
        p = sigmoid(a * z + b)
        return bce_loss(y, p) + l2 * (a * a + 0.1 * b * b)

    res = minimize(obj, x0=[0.1, -0.5], bounds=[(0.0, 5.0), (-5.0, 5.0)], method="L-BFGS-B")
    a, b = float(res.x[0]), float(res.x[1])
    return a, b, bce_loss(y, sigmoid(a * z + b))


def fit_monotonic_fusion(z1: np.ndarray, z2: np.ndarray, y: np.ndarray, l2: float = 1e-2) -> tuple[float, float, float]:
    """Fits sigma(w1*z1 + w2*z2 + b) with w1 >= 0, w2 >= 0 strictly on val gray-zone."""
    z1 = np.asarray(z1, dtype=np.float64)
    z2 = np.asarray(z2, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    def obj(params):
        w1, w2, b = params
        p = sigmoid(w1 * z1 + w2 * z2 + b)
        return bce_loss(y, p) + l2 * (w1 * w1 + w2 * w2)

    res = minimize(obj, x0=[0.6, 0.4, 0.0], bounds=[(0.0, 5.0), (0.0, 5.0), (-5.0, 5.0)], method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1]), float(res.x[2])


def fit_convex_logit_fusion(z1: np.ndarray, z2: np.ndarray, y: np.ndarray) -> float:
    """Fits sigma(alpha*z1 + (1-alpha)*z2) with alpha in [0,1], zero extra bias (avoids double-bias!)."""
    z1 = np.asarray(z1, dtype=np.float64)
    z2 = np.asarray(z2, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    def obj(params):
        a = float(params[0])
        return bce_loss(y, sigmoid(a * z1 + (1.0 - a) * z2))

    res = minimize(obj, x0=[0.5], bounds=[(0.0, 1.0)], method="L-BFGS-B")
    return float(res.x[0])


def fit_ood_gated_monotonic_fusion(
    z1: np.ndarray, z2: np.ndarray, ood_u: np.ndarray, y: np.ndarray, l2: float = 2e-2
) -> tuple[float, float, float, float]:
    """Fits sigma(w1*z1 + (w2_0 + w2_ood*ood_u)*z2 + b) with w1>=0, w2_0>=0, w2_ood>=0, ood_u in [0,1]."""
    z1 = np.asarray(z1, dtype=np.float64)
    z2 = np.asarray(z2, dtype=np.float64)
    ood_u = np.clip(np.asarray(ood_u, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(y, dtype=np.float64)

    def obj(params):
        w1, w2_0, w2_ood, b = params
        p = sigmoid(w1 * z1 + (w2_0 + w2_ood * ood_u) * z2 + b)
        return bce_loss(y, p) + l2 * (w1 * w1 + w2_0 * w2_0 + w2_ood * w2_ood)

    res = minimize(
        obj,
        x0=[0.6, 0.2, 0.4, 0.0],
        bounds=[(0.0, 5.0), (0.0, 5.0), (0.0, 5.0), (-5.0, 5.0)],
        method="L-BFGS-B",
    )
    return float(res.x[0]), float(res.x[1]), float(res.x[2]), float(res.x[3])


def fit_exact_fpr_thr(scores: np.ndarray, y: np.ndarray, max_fpr: float = 0.01) -> float:
    neg = np.sort(scores[y == 0])
    n_neg = len(neg)
    max_fp = int(math.floor(max_fpr * n_neg))
    if max_fp <= 0:
        return float(neg[-1])
    if max_fp >= n_neg:
        return float(neg[0] - 1e-6)
    return float(neg[n_neg - max_fp - 1])


def paired_cluster_bootstrap(
    y: np.ndarray,
    clusters: np.ndarray,
    priv_mask: np.ndarray,
    p_a: np.ndarray,
    thr_a: float,
    p_b: np.ndarray,
    thr_b: float,
    n_boot: int = 1000,
) -> dict:
    # Fast O(N) grouping instead of O(C*N) np.where scans
    order = np.argsort(clusters, kind="mergesort")
    sorted_c = clusters[order]
    uniq_c, split_idx = np.unique(sorted_c, return_index=True)
    groups = np.split(order, split_idx[1:])
    n_c = len(uniq_c)
    rng = np.random.default_rng(SEED)
    d_f1, d_rec, d_priv = [], [], []
    pa05 = (p_a >= 0.5).astype(int)
    pb05 = (p_b >= 0.5).astype(int)
    pat = (p_a > thr_a).astype(int)
    pbt = (p_b > thr_b).astype(int)
    for _ in range(n_boot):
        sc = rng.integers(0, n_c, size=n_c)
        idx = np.concatenate([groups[k] for k in sc])
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        d_f1.append(
            f1_score(yb, pa05[idx], average="macro", zero_division=0)
            - f1_score(yb, pb05[idx], average="macro", zero_division=0)
        )
        d_rec.append(
            recall_score(yb, pat[idx], zero_division=0)
            - recall_score(yb, pbt[idx], zero_division=0)
        )
        pm = priv_mask[idx]
        if pm.any() and len(np.unique(yb[pm])) == 2:
            d_priv.append(
                f1_score(yb[pm], pa05[idx][pm], average="macro", zero_division=0)
                - f1_score(yb[pm], pb05[idx][pm], average="macro", zero_division=0)
            )
    return {
        "delta_macro_f1_mean": round(float(np.mean(d_f1)), 4),
        "delta_macro_f1_ci95": [round(float(np.percentile(d_f1, 2.5)), 4), round(float(np.percentile(d_f1, 97.5)), 4)],
        "p_macro_f1_le_zero": round(float(np.mean(np.array(d_f1) <= 0.0)), 4),
        "delta_rec_at_fpr1_mean": round(float(np.mean(d_rec)), 4),
        "delta_rec_at_fpr1_ci95": [round(float(np.percentile(d_rec, 2.5)), 4), round(float(np.percentile(d_rec, 97.5)), 4)],
        "p_rec_fpr1_le_zero": round(float(np.mean(np.array(d_rec) <= 0.0)), 4),
        "delta_private_manual_f1_mean": round(float(np.mean(d_priv)), 4) if d_priv else None,
        "delta_private_manual_f1_ci95": [round(float(np.percentile(d_priv, 2.5)), 4), round(float(np.percentile(d_priv, 97.5)), 4)] if d_priv else None,
        "p_private_manual_f1_le_zero": round(float(np.mean(np.array(d_priv) <= 0.0)), 4) if d_priv else None,
    }


def main():
    df_val = pd.read_parquet(VAL_S2_PQ).reset_index(drop=True)
    df_test_base = pd.read_parquet(TEST_PQ).reset_index(drop=True)
    df_test_old = pd.read_parquet(QWEN_TEST_OLD_PQ).reset_index(drop=True)
    df_test_delta = pd.read_parquet(TEST_S2_DELTA_PQ).reset_index(drop=True)
    df_unseen = pd.read_parquet(UNSEEN_S2_PQ).reset_index(drop=True)

    gz = np.load(GATE_SCORES_NPZ)
    plan = json.loads(PLAN_JSON.read_text(encoding="utf-8"))

    assert (df_val["row_id"].to_numpy() == gz["val_row_ids"]).all(), "Val row_id mismatch!"
    assert (df_test_base["row_id"].to_numpy() == gz["test_row_ids"]).all(), "Test row_id mismatch!"
    assert (df_test_old["row_id"].to_numpy() == df_test_base["row_id"].to_numpy()).all(), "Old Qwen test row_id mismatch!"
    assert (df_unseen["row_id"].to_numpy() == gz["unseen_row_ids"]).all(), "Unseen row_id mismatch!"
    assert not (set(df_val["cluster_group_id"]) & set(df_test_base["cluster_group_id"])), "CRITICAL: Val-Test leak!"

    # Merge old Qwen3.5-9B test predictions + new OOD delta predictions cleanly
    df_test = df_test_old.copy()
    df_test["is_truly_url_less"] = df_test_base["is_truly_url_less"].to_numpy()
    if len(df_test_delta) > 0:
        for _, row in df_test_delta.iterrows():
            pos = int(row["test_pos"])
            assert int(df_test.loc[pos, "row_id"]) == int(row["row_id"])
            assert int(df_test.loc[pos, "llm_ran"]) == 0, f"Unexpected overwrite at pos {pos}"
            df_test.loc[pos, "llm_ran"] = 1
            df_test.loc[pos, "llm_logit_diff"] = float(row["llm_logit_diff"])
            df_test.loc[pos, "llm_prob_verb_raw"] = float(row["llm_prob_verb_raw"])
            df_test.loc[pos, "llm_verdict"] = str(row["llm_verdict"])
            df_test.loc[pos, "llm_analysis"] = str(row["llm_analysis"])
            df_test.loc[pos, "llm_json_ok"] = int(row["llm_json_ok"])
            df_test.loc[pos, "llm_ms"] = float(row["llm_ms"])

    print(
        f"[MERGED] val_ran={int(df_val['llm_ran'].sum())}/{len(df_val)} | "
        f"test_ran={int(df_test['llm_ran'].sum())}/{len(df_test)} | "
        f"unseen_ran={int(df_unseen['llm_ran'].sum())}/{len(df_unseen)}",
        flush=True,
    )

    # Extract gate scores & thresholds (strictly fit on val_c2_tune)
    ent_v = df_val["entropy"].to_numpy(dtype=np.float64)
    ent_t = df_test["entropy"].to_numpy(dtype=np.float64)
    ent_u = df_unseen["entropy"].to_numpy(dtype=np.float64)

    ood_v = gz["val_gate_oof"].astype(np.float64)
    ood_t = gz["test_gate_score"].astype(np.float64)
    ood_u = gz["unseen_gate_score"].astype(np.float64)

    ent_thrs = {pct: float(np.percentile(ent_v, 100.0 - pct)) for pct in [1, 2, 3]}
    ood_thrs = {pct: float(np.percentile(ood_v, 100.0 - pct)) for pct in [1, 2, 3]}
    ent_thr_15 = float(np.percentile(ent_v, 98.5))
    ood_thr_20 = float(np.percentile(ood_v, 98.0))

    # Normalize OOD score to [0,1] using val percentiles for feature-conditioned monotonic weight
    ood_p50, ood_p99 = float(np.percentile(ood_v, 50)), float(np.percentile(ood_v, 99.5))
    def norm_ood(s):
        return np.clip((s - ood_p50) / max(ood_p99 - ood_p50, 1e-6), 0.0, 1.0)

    ood_v_norm = norm_ood(ood_v)
    ood_t_norm = norm_ood(ood_t)
    ood_u_norm = norm_ood(ood_u)

    # Step 1: Fit 2-param Platt scaling sigma(a*z + b) STRICTLY on val_c2_tune scored rows!
    val_ran_m = df_val["llm_ran"].to_numpy() == 1
    y_v = df_val["label"].to_numpy()
    p1_v = df_val["prob_phish_cal"].to_numpy(dtype=np.float64)
    z1_v = prob_to_logit(p1_v)

    ld_v = df_val["llm_logit_diff"].fillna(0.0).to_numpy(dtype=np.float64)
    a_platt, b_platt, nll_platt = fit_platt_2param(ld_v[val_ran_m], y_v[val_ran_m])
    p2_v_platt = np.where(val_ran_m, sigmoid(a_platt * ld_v + b_platt), p1_v)
    z2_v_platt = prob_to_logit(p2_v_platt)

    # Apply frozen Platt params to test and unseen
    y_t = df_test["label"].to_numpy()
    p1_t = df_test["prob_phish_cal"].to_numpy(dtype=np.float64)
    z1_t = prob_to_logit(p1_t)
    t_ran_m = df_test["llm_ran"].to_numpy() == 1
    ld_t = df_test["llm_logit_diff"].fillna(0.0).to_numpy(dtype=np.float64)
    p2_t_platt = np.where(t_ran_m, sigmoid(a_platt * ld_t + b_platt), p1_t)
    z2_t_platt = prob_to_logit(p2_t_platt)

    p1_u = df_unseen["prob_phish_cal"].to_numpy(dtype=np.float64)
    z1_u = prob_to_logit(p1_u)
    u_ran_m = df_unseen["llm_ran"].to_numpy() == 1
    ld_u = df_unseen["llm_logit_diff"].fillna(0.0).to_numpy(dtype=np.float64)
    p2_u_platt = np.where(u_ran_m, sigmoid(a_platt * ld_u + b_platt), p1_u)
    z2_u_platt = prob_to_logit(p2_u_platt)

    print(f"[PLATT VAL] a={a_platt:.4f}, b={b_platt:.4f}, val_NLL={nll_platt:.4f} (vs old T-only NLL=0.5631)", flush=True)

    # Fit Non-Negative Monotonic Fusion parameters STRICTLY on val_c2_tune gray-zone per gate family!
    val_ent3_m = ent_v >= ent_thrs[3]
    val_ood3_m = ood_v >= ood_thrs[3]
    assert (val_ent3_m <= val_ran_m).all(), "Missing Stage-2 val preds for Ent3!"
    assert (val_ood3_m <= val_ran_m).all(), "Missing Stage-2 val preds for OOD3!"

    w1_e, w2_e, bf_e = fit_monotonic_fusion(z1_v[val_ent3_m], z2_v_platt[val_ent3_m], y_v[val_ent3_m])
    w1_o, w2_o, bf_o = fit_monotonic_fusion(z1_v[val_ood3_m], z2_v_platt[val_ood3_m], y_v[val_ood3_m])
    val_dual_m = (ent_v >= ent_thr_15) | (ood_v >= ood_thr_20)
    assert (val_dual_m <= val_ran_m).all(), "Missing Stage-2 val preds for DualRobustGate!"
    w1_d, w2_d, bf_d = fit_monotonic_fusion(z1_v[val_dual_m], z2_v_platt[val_dual_m], y_v[val_dual_m])
    a_conv_o = fit_convex_logit_fusion(z1_v[val_ood3_m], z2_v_platt[val_ood3_m], y_v[val_ood3_m])
    a_conv_d = fit_convex_logit_fusion(z1_v[val_dual_m], z2_v_platt[val_dual_m], y_v[val_dual_m])
    g_w1, g_w2_0, g_w2_ood, g_b = fit_ood_gated_monotonic_fusion(
        z1_v[val_ood3_m], z2_v_platt[val_ood3_m], ood_v_norm[val_ood3_m], y_v[val_ood3_m]
    )
    print(f"[MONO-FUSION ENT3] w1={w1_e:.4f}, w2={w2_e:.4f}, b={bf_e:.4f}", flush=True)
    print(f"[MONO-FUSION OOD3] w1={w1_o:.4f}, w2={w2_o:.4f}, b={bf_o:.4f} | Convex alpha={a_conv_o:.4f}", flush=True)
    print(f"[MONO-FUSION DUAL] w1={w1_d:.4f}, w2={w2_d:.4f}, b={bf_d:.4f} | Convex alpha={a_conv_d:.4f}", flush=True)
    print(f"[OOD-GATED MONO]   w1={g_w1:.4f}, w2_0={g_w2_0:.4f}, w2_ood={g_w2_ood:.4f}, b={g_b:.4f}", flush=True)

    # Test masks
    urlless_m = (y_t == 1) & (df_test["is_truly_url_less"].to_numpy() == 1)
    bec_m = (df_test["sub_corpus"] == "modern_bec_2llm").to_numpy()
    priv_m = (df_test["sub_corpus"] == "private_manual").to_numpy()
    pure_m = (df_test["sub_corpus"] == "pure_phishing").to_numpy()
    pf_neg_m = (df_test["dataset"] == "phishfuzzer").to_numpy() & (y_t == 0)
    ham_non_pf_m = (y_t == 0) & (~pf_neg_m)
    non_qwen_m = (~df_test["source"].str.contains("qwen", case=False, na=False)).to_numpy()
    clusters_t = df_test["cluster_group_id"].to_numpy()

    def eval_policy(name: str, gate_family: str, fusion_mode: str, p_v_pol: np.ndarray, p_t_pol: np.ndarray, p_u_pol: np.ndarray, esc_t_m: np.ndarray) -> dict:
        thr_pol = fit_exact_fpr_thr(p_v_pol, y_v, max_fpr=0.01)
        pred05 = (p_t_pol >= 0.5).astype(int)
        pred_t = (p_t_pol > thr_pol).astype(int)
        lat_vec = STAGE1_MS + np.where(esc_t_m, STAGE2_MS, 0.0)
        legacy_share = float(np.isin(df_test.loc[esc_t_m, "sub_corpus"].to_numpy(), ["human_mixed", "spam_mixed"]).mean()) if esc_t_m.any() else 0.0
        return {
            "policy": name,
            "gate_family": gate_family,
            "fusion_mode": fusion_mode,
            "escalated_n": int(esc_t_m.sum()),
            "escalated_pct": round(100.0 * float(esc_t_m.mean()), 2),
            "legacy_enron_spam_share_in_esc": round(legacy_share, 4),
            "avg_latency_ms": round(float(lat_vec.mean()), 2),
            "speedup_vs_s2_only": round(float(STAGE2_MS / max(float(lat_vec.mean()), 1e-6)), 2),
            "thr_val_fpr1": round(thr_pol, 4),
            "macro_f1": round(float(f1_score(y_t, pred05, average="macro", zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_t, p_t_pol)), 4),
            "pr_auc": round(float(average_precision_score(y_t, p_t_pol)), 4),
            "errors_total_05": int((pred05 != y_t).sum()),
            "rec_overall_05": round(float(recall_score(y_t, pred05, zero_division=0)), 4),
            "rec_overall_at_fpr1": round(float(recall_score(y_t, pred_t, zero_division=0)), 4),
            "fpr_overall_at_val_fpr1": round(float(pred_t[y_t == 0].mean()), 4),
            "rec_urlless_05": round(float(pred05[urlless_m].mean()), 4),
            "rec_urlless_at_fpr1": round(float(pred_t[urlless_m].mean()), 4),
            "bec_macro_f1": round(float(f1_score(y_t[bec_m], pred05[bec_m], average="macro", zero_division=0)), 4),
            "private_manual_macro_f1": round(float(f1_score(y_t[priv_m], pred05[priv_m], average="macro", zero_division=0)), 4),
            "private_manual_fpr_05": round(float(pred05[priv_m & (y_t == 0)].mean()), 4),
            "private_manual_rec_05": round(float(pred05[priv_m & (y_t == 1)].mean()), 4),
            "pure_phishing_rec_05": round(float(pred05[pure_m].mean()), 4),
            "non_qwen_macro_f1": round(float(f1_score(y_t[non_qwen_m], pred05[non_qwen_m], average="macro", zero_division=0)), 4),
            "ham_fpr_05": round(float(pred05[ham_non_pf_m].mean()), 4),
            "phishfuzzer_neg_fpr_05": round(float(pred05[pf_neg_m].mean()), 4),
            "unseen_8llm_ham_fp_05": int((p_u_pol >= 0.5).sum()),
            "unseen_8llm_ham_fpr_05": round(float((p_u_pol >= 0.5).mean()), 4),
        }

    policies = []
    pol_arrays = {}

    s1_row = eval_policy("Stage1_Only_C1 (0%)", "none", "stage1_only", p1_v, p1_t, p1_u, np.zeros(len(df_test), dtype=bool))
    policies.append(s1_row)
    pol_arrays["Stage1_Only_C1 (0%)"] = (p1_v, p1_t, s1_row["thr_val_fpr1"])

    # Evaluate Entropy Gate + Platt & Monotonic Fusion vs OOD-Aware Gate + Platt & Monotonic Fusion across {1%, 2%, 3%}
    for pct in [1, 2, 3]:
        # 1) Old Entropy Gate + New Platt Monotonic Fusion
        mv_e = ent_v >= ent_thrs[pct]
        mt_e = ent_t >= ent_thrs[pct]
        mu_e = (ent_u >= ent_thrs[pct]) & u_ran_m
        assert (mt_e <= t_ran_m).all(), f"Missing test Stage-2 for Ent {pct}%"

        pv_em = np.where(mv_e, sigmoid(w1_e * z1_v + w2_e * z2_v_platt + bf_e), p1_v)
        pt_em = np.where(mt_e, sigmoid(w1_e * z1_t + w2_e * z2_t_platt + bf_e), p1_t)
        pu_em = np.where(mu_e, sigmoid(w1_e * z1_u + w2_e * z2_u_platt + bf_e), p1_u)
        nm = f"EntGate_{pct}pct + PlattMonoFusion"
        r = eval_policy(nm, f"entropy_{pct}pct", "platt_monotonic_fusion", pv_em, pt_em, pu_em, mt_e)
        policies.append(r)
        pol_arrays[nm] = (pv_em, pt_em, r["thr_val_fpr1"])

        # 2) New OOD-Aware Gate + Platt ReplaceOnly
        mv_o = ood_v >= ood_thrs[pct]
        mt_o = ood_t >= ood_thrs[pct]
        mu_o = (ood_u >= ood_thrs[pct]) & u_ran_m
        assert (mt_o <= t_ran_m).all(), f"Missing test Stage-2 for OOD {pct}%: missing={(mt_o & (~t_ran_m)).sum()}"

        pv_or = np.where(mv_o, p2_v_platt, p1_v)
        pt_or = np.where(mt_o, p2_t_platt, p1_t)
        pu_or = np.where(mu_o, p2_u_platt, p1_u)
        nm_or = f"OODGate_{pct}pct + PlattReplace"
        r_or = eval_policy(nm_or, f"ood_{pct}pct", "platt_replace", pv_or, pt_or, pu_or, mt_o)
        policies.append(r_or)
        pol_arrays[nm_or] = (pv_or, pt_or, r_or["thr_val_fpr1"])

        # 3) New OOD-Aware Gate + Platt Monotonic Fusion
        pv_om = np.where(mv_o, sigmoid(w1_o * z1_v + w2_o * z2_v_platt + bf_o), p1_v)
        pt_om = np.where(mt_o, sigmoid(w1_o * z1_t + w2_o * z2_t_platt + bf_o), p1_t)
        pu_om = np.where(mu_o, sigmoid(w1_o * z1_u + w2_o * z2_u_platt + bf_o), p1_u)
        nm_om = f"OODGate_{pct}pct + PlattMonoFusion"
        r_om = eval_policy(nm_om, f"ood_{pct}pct", "platt_monotonic_fusion", pv_om, pt_om, pu_om, mt_o)
        policies.append(r_om)
        pol_arrays[nm_om] = (pv_om, pt_om, r_om["thr_val_fpr1"])

        # 3b) New OOD-Aware Gate + Zero-Bias Convex Logit Fusion (sigma(a*z1 + (1-a)*z2_platt))
        pv_oc = np.where(mv_o, sigmoid(a_conv_o * z1_v + (1.0 - a_conv_o) * z2_v_platt), p1_v)
        pt_oc = np.where(mt_o, sigmoid(a_conv_o * z1_t + (1.0 - a_conv_o) * z2_t_platt), p1_t)
        pu_oc = np.where(mu_o, sigmoid(a_conv_o * z1_u + (1.0 - a_conv_o) * z2_u_platt), p1_u)
        nm_oc = f"OODGate_{pct}pct + PlattConvexFusion"
        r_oc = eval_policy(nm_oc, f"ood_{pct}pct", "platt_convex_fusion", pv_oc, pt_oc, pu_oc, mt_o)
        policies.append(r_oc)
        pol_arrays[nm_oc] = (pv_oc, pt_oc, r_oc["thr_val_fpr1"])

        # 4) New OOD-Aware Gate + Feature-Conditioned OOD-Weighted Monotonic Fusion
        pv_og = np.where(mv_o, sigmoid(g_w1 * z1_v + (g_w2_0 + g_w2_ood * ood_v_norm) * z2_v_platt + g_b), p1_v)
        pt_og = np.where(mt_o, sigmoid(g_w1 * z1_t + (g_w2_0 + g_w2_ood * ood_t_norm) * z2_t_platt + g_b), p1_t)
        pu_og = np.where(mu_o, sigmoid(g_w1 * z1_u + (g_w2_0 + g_w2_ood * ood_u_norm) * z2_u_platt + g_b), p1_u)
        nm_og = f"OODGate_{pct}pct + OODWeightedMonoFusion"
        r_og = eval_policy(nm_og, f"ood_{pct}pct", "ood_weighted_monotonic_fusion", pv_og, pt_og, pu_og, mt_o)
        policies.append(r_og)
        pol_arrays[nm_og] = (pv_og, pt_og, r_og["thr_val_fpr1"])

    # 5) Dual-Signal Robust Gate: (Ent >= Top-1.5%) U (OOD >= Top-2.0%) -> <= 2.7% budget, resists Enron mimicry!
    mt_d = (ent_t >= ent_thr_15) | (ood_t >= ood_thr_20)
    mu_d = ((ent_u >= ent_thr_15) | (ood_u >= ood_thr_20)) & u_ran_m
    assert (mt_d <= t_ran_m).all(), f"Missing test Stage-2 for DualRobustGate: {(mt_d & (~t_ran_m)).sum()}"
    pv_dm = np.where(val_dual_m, sigmoid(w1_d * z1_v + w2_d * z2_v_platt + bf_d), p1_v)
    pt_dm = np.where(mt_d, sigmoid(w1_d * z1_t + w2_d * z2_t_platt + bf_d), p1_t)
    pu_dm = np.where(mu_d, sigmoid(w1_d * z1_u + w2_d * z2_u_platt + bf_d), p1_u)
    nm_dm = "DualRobustGate (Ent1.5 U OOD2.0) + PlattMonoFusion"
    r_dm = eval_policy(nm_dm, "dual_robust", "platt_monotonic_fusion", pv_dm, pt_dm, pu_dm, mt_d)
    policies.append(r_dm)
    pol_arrays[nm_dm] = (pv_dm, pt_dm, r_dm["thr_val_fpr1"])

    pv_dc = np.where(val_dual_m, sigmoid(a_conv_d * z1_v + (1.0 - a_conv_d) * z2_v_platt), p1_v)
    pt_dc = np.where(mt_d, sigmoid(a_conv_d * z1_t + (1.0 - a_conv_d) * z2_t_platt), p1_t)
    pu_dc = np.where(mu_d, sigmoid(a_conv_d * z1_u + (1.0 - a_conv_d) * z2_u_platt), p1_u)
    nm_dc = "DualRobustGate (Ent1.5 U OOD2.0) + PlattConvexFusion"
    r_dc = eval_policy(nm_dc, "dual_robust", "platt_convex_fusion", pv_dc, pt_dc, pu_dc, mt_d)
    policies.append(r_dc)
    pol_arrays[nm_dc] = (pv_dc, pt_dc, r_dc["thr_val_fpr1"])

    pv_dr = np.where(val_dual_m, p2_v_platt, p1_v)
    pt_dr = np.where(mt_d, p2_t_platt, p1_t)
    pu_dr = np.where(mu_d, p2_u_platt, p1_u)
    nm_dr = "DualRobustGate (Ent1.5 U OOD2.0) + PlattReplace"
    r_dr = eval_policy(nm_dr, "dual_robust", "platt_replace", pv_dr, pt_dr, pu_dr, mt_d)
    policies.append(r_dr)
    pol_arrays[nm_dr] = (pv_dr, pt_dr, r_dr["thr_val_fpr1"])

    # Gray-zone AUC diagnostic on OOD-3% vs Ent-3% vs DualRobust
    mt_e3 = ent_t >= ent_thrs[3]
    mt_o3 = ood_t >= ood_thrs[3]
    gray_diag = {}
    for label_g, m_g, p_mono_g in [
        ("ent_3pct", mt_e3, pol_arrays["EntGate_3pct + PlattMonoFusion"][1]),
        ("ood_3pct", mt_o3, pol_arrays["OODGate_3pct + PlattMonoFusion"][1]),
        ("dual_robust", mt_d, pol_arrays[nm_dm][1]),
    ]:
        gray_diag[label_g] = {
            "n": int(m_g.sum()),
            "c1_errors_caught": int((df_test.loc[m_g, "pred"].to_numpy() != y_t[m_g]).sum()),
            "legacy_enron_spam_share": round(float(np.isin(df_test.loc[m_g, "sub_corpus"].to_numpy(), ["human_mixed", "spam_mixed"]).mean()), 4),
            "s1_auc": round(float(roc_auc_score(y_t[m_g], p1_t[m_g])), 4),
            "s2_platt_auc": round(float(roc_auc_score(y_t[m_g], p2_t_platt[m_g])), 4),
            "mono_fusion_auc": round(float(roc_auc_score(y_t[m_g], p_mono_g[m_g])), 4),
            "s1_f1": round(float(f1_score(y_t[m_g], (p1_t[m_g] >= 0.5).astype(int), average="macro")), 4),
            "mono_fusion_f1": round(float(f1_score(y_t[m_g], (p_mono_g[m_g] >= 0.5).astype(int), average="macro")), 4),
        }

    # Paired Cluster Bootstrap (B=1,000) vs Stage1_Only_C1 for key V2 policies
    boot_checks = {}
    s1_pt, s1_thr = pol_arrays["Stage1_Only_C1 (0%)"][1], pol_arrays["Stage1_Only_C1 (0%)"][2]
    for pname in [
        "EntGate_3pct + PlattMonoFusion",
        "OODGate_1pct + PlattReplace",
        "OODGate_1pct + PlattConvexFusion",
        "OODGate_2pct + PlattReplace",
        "OODGate_2pct + PlattConvexFusion",
        "OODGate_3pct + PlattMonoFusion",
        "OODGate_3pct + PlattConvexFusion",
        "DualRobustGate (Ent1.5 U OOD2.0) + PlattReplace",
        "DualRobustGate (Ent1.5 U OOD2.0) + PlattConvexFusion",
        "DualRobustGate (Ent1.5 U OOD2.0) + PlattMonoFusion",
    ]:
        pt_p, thr_p = pol_arrays[pname][1], pol_arrays[pname][2]
        boot_checks[f"{pname}_vs_Stage1"] = paired_cluster_bootstrap(
            y_t, clusters_t, priv_m, pt_p, thr_p, s1_pt, s1_thr, n_boot=1000
        )

    # Print clean summary table
    df_pol = pd.DataFrame(policies)
    cols_show = [
        "policy", "escalated_pct", "legacy_enron_spam_share_in_esc", "avg_latency_ms",
        "macro_f1", "errors_total_05", "rec_overall_at_fpr1", "private_manual_macro_f1",
        "private_manual_rec_05", "unseen_8llm_ham_fp_05",
    ]
    print("\n=== [C2 V2 PARETO TABLE — FULL 18,575 TEST + 11,202 UNSEEN 8-LLM HAM] ===")
    print(df_pol[cols_show].to_string(index=False))
    print("\n=== [GRAY-ZONE DIAGNOSTIC] ===")
    print(json.dumps(gray_diag, indent=2))
    print("\n=== [PAIRED CLUSTER BOOTSTRAP B=1000 vs STAGE-1] ===")
    print(json.dumps(boot_checks, indent=2))

    # Plot Pareto comparison (Macro-F1 & Private-Manual F1 vs Latency)
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    ax1, ax2 = axes
    for prefix, suffix, label_l, marker in [
        ("EntGate_", "+ PlattMonoFusion", "Entropy Gate + PlattMonoFusion", "o--"),
        ("OODGate_", "+ PlattConvexFusion", "OOD-Aware Gate + PlattConvexFusion", "s-"),
        ("OODGate_", "+ PlattReplace", "OOD-Aware Gate + PlattReplace", "^-"),
    ]:
        sub_p = df_pol[df_pol["policy"].str.startswith(prefix) & df_pol["policy"].str.endswith(suffix)]
        lats = [s1_row["avg_latency_ms"]] + sub_p["avg_latency_ms"].tolist()
        f1s = [s1_row["macro_f1"]] + sub_p["macro_f1"].tolist()
        pf1s = [s1_row["private_manual_macro_f1"]] + sub_p["private_manual_macro_f1"].tolist()
        ax1.plot(lats, f1s, marker, linewidth=2, markersize=7, label=label_l)
        ax2.plot(lats, pf1s, marker, linewidth=2, markersize=7, label=label_l)
    # Mark DualRobustGate points
    for nm_d, mk_d, lbl_d in [
        ("DualRobustGate (Ent1.5 U OOD2.0) + PlattConvexFusion", "D", "DualRobust + PlattConvex"),
        ("DualRobustGate (Ent1.5 U OOD2.0) + PlattReplace", "*", "DualRobust + PlattReplace"),
    ]:
        row_d = df_pol[df_pol["policy"] == nm_d].iloc[0]
        ax1.scatter([row_d["avg_latency_ms"]], [row_d["macro_f1"]], marker=mk_d, s=110, zorder=5, label=lbl_d)
        ax2.scatter([row_d["avg_latency_ms"]], [row_d["private_manual_macro_f1"]], marker=mk_d, s=110, zorder=5, label=lbl_d)
    ax1.set_title("Overall Test Macro-F1 vs Avg Latency (18,575 emails)")
    ax1.set_xlabel("Avg Latency (ms/email)")
    ax1.set_ylabel("Test Macro-F1")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)
    ax2.set_title("Hard OOD (private_manual) Macro-F1 vs Avg Latency")
    ax2.set_xlabel("Avg Latency (ms/email)")
    ax2.set_ylabel("private_manual Macro-F1")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(V2_DIR / "c2_v2_ood_pareto_qwen3_5_9b.png", dpi=160)
    plt.close(fig)

    summary = {
        "best_gate_name": plan["best_gate_name"],
        "platt_calibration_val": {"a": round(a_platt, 5), "b": round(b_platt, 5), "val_nll": round(nll_platt, 5)},
        "monotonic_fusion_params_val": {
            "ent3": {"w1": round(w1_e, 5), "w2": round(w2_e, 5), "b": round(bf_e, 5)},
            "ood3": {"w1": round(w1_o, 5), "w2": round(w2_o, 5), "b": round(bf_o, 5), "convex_alpha": round(a_conv_o, 5)},
            "dual_robust": {"w1": round(w1_d, 5), "w2": round(w2_d, 5), "b": round(bf_d, 5), "convex_alpha": round(a_conv_d, 5)},
            "ood_weighted": {"w1": round(g_w1, 5), "w2_0": round(g_w2_0, 5), "w2_ood": round(g_w2_ood, 5), "b": round(g_b, 5)},
        },
        "gray_zone_diagnostics": gray_diag,
        "pareto_policies": policies,
        "paired_cluster_bootstrap_B1000": boot_checks,
    }
    (V2_DIR / "c2_v2_ood_fusion_results_qwen3_5_9b.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {V2_DIR / 'c2_v2_ood_fusion_results_qwen3_5_9b.json'}", flush=True)


if __name__ == "__main__":
    main()
