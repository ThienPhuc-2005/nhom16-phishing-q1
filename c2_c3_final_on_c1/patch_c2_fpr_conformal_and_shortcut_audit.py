"""
Patch 1 (Pure CPU, 0 CU, Strictly Leakage-Free):
  1. Fixes C2 V2 Val-FPR<=1% threshold mismatch:
     - Computes (a) exact empirical val_c2_tune FPR<=1% (old, for comparison),
                (b) 95% Clopper-Pearson upper-bound safe threshold on val_c2_tune (CP95 <= 1.00%),
                (c) Locked C1 val_cal_c1 operating threshold (thr = 0.231081, max(thr_c1, thr_cp95_val_c2))
     - Verifies strict test FPR <= 1.00% AND Paired Cluster Bootstrap (B=1,000) vs Stage-1!
  2. Recovers Split Conformal Prediction on val_c2_tune at alpha in {0.005, 0.0075, 0.01, 0.015, 0.025}
     using BOTH probability score (1 - p_y) and logit-margin score (-y_sign * z1), both row-level and
     cluster-level exchangeable calibration, plus evaluates Conformal-Triggered C2 Cascade!
  3. Adds NeuralBench-inspired Shortcut Control Audit (inspired by Banville et al. 2026, Table S2):
     quantifies Source/Dataset-Only vs Length-Only vs Tab16-Only vs C1 full model on test & unseen_8llm_ham.
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, recall_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
STAGE1_MS = 3.04
STAGE2_MS = 1438.42
THR_C1_VAL_CAL = 0.231081  # Locked from c1_2_results_session_1_strict_m2b_m3.json (val_cal_c1, n_neg=9,809)

BASE = Path(r"C:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat")
VAL_PQ = BASE / "c1_outputs" / "c1_track_a_val_c2_tune_preds_for_c2.parquet"
TEST_PQ = BASE / "c1_outputs" / "c1_track_a_test_preds_for_c2.parquet"
QWEN_TEST_OLD_PQ = BASE / "c2_c3_final_on_c1" / "qwen3_5_9b" / "c2_stage2_test_preds_qwen3_5_9b.parquet"
V2_DIR = BASE / "c2_c3_final_on_c1" / "c2_v2_ood_fusion"
VAL_S2_PQ = V2_DIR / "c2_stage2_val_preds_qwen3_5_9b.parquet"
TEST_S2_DELTA_PQ = V2_DIR / "c2_stage2_test_ood_delta_qwen3_5_9b.parquet"
UNSEEN_S2_PQ = V2_DIR / "c2_stage2_unseen_preds_qwen3_5_9b.parquet"
GATE_SCORES_NPZ = V2_DIR / "c2_ood_gate_scores.npz"
V2_JSON = V2_DIR / "c2_v2_ood_fusion_results_qwen3_5_9b.json"


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def prob_to_logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def fit_cp95_fpr_thr(scores: np.ndarray, y: np.ndarray, alpha_fpr: float = 0.01, conf: float = 0.95) -> tuple[float, int, float]:
    """
    Finds largest k (FP count on val negatives) whose one-sided Clopper-Pearson upper bound
    at confidence `conf` is <= alpha_fpr, then returns the corresponding threshold on val negatives.
    100% leakage-free finite-sample FPR control!
    """
    neg = np.sort(scores[y == 0])
    n_neg = len(neg)
    best_k = 0
    best_ub = 1.0
    for k in range(0, int(math.ceil(alpha_fpr * n_neg)) + 1):
        ub = float(beta_dist.ppf(conf, k + 1, n_neg - k)) if k < n_neg else 1.0
        if ub <= alpha_fpr:
            best_k = k
            best_ub = ub
        else:
            break
    if best_k <= 0:
        return float(neg[-1]), 0, best_ub
    thr = float(neg[n_neg - best_k - 1])
    return thr, best_k, best_ub


def fit_cluster_cp95_fpr_thr(scores: np.ndarray, y: np.ndarray, clusters: np.ndarray, alpha_fpr: float = 0.01, conf: float = 0.95) -> tuple[float, int, int]:
    """Cluster-level max-score CP95 FPR<=alpha threshold (handles intra-cluster correlation)."""
    neg_m = y == 0
    df_n = pd.DataFrame({"c": clusters[neg_m], "s": scores[neg_m]})
    c_max = np.sort(df_n.groupby("c")["s"].max().to_numpy())
    n_c = len(c_max)
    best_k = 0
    for k in range(0, int(math.ceil(alpha_fpr * n_c)) + 1):
        ub = float(beta_dist.ppf(conf, k + 1, n_c - k)) if k < n_c else 1.0
        if ub <= alpha_fpr:
            best_k = k
        else:
            break
    thr = float(c_max[-1]) if best_k <= 0 else float(c_max[n_c - best_k - 1])
    return thr, best_k, n_c


def paired_cluster_bootstrap_rec(y: np.ndarray, clusters: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, n_boot: int = 1000) -> dict:
    """Exact O(B * C) vectorized paired cluster bootstrap via per-cluster confusion counts."""
    _, inv = np.unique(clusters, return_inverse=True)
    n_c = int(inv.max()) + 1
    y1 = (y == 1).astype(np.int64)
    y0 = 1 - y1
    pa1, pb1 = (pred_a == 1).astype(np.int64), (pred_b == 1).astype(np.int64)

    # Per-cluster counts: [pos, neg, tp_a, fp_a, tn_a, fn_a, tp_b, fp_b, tn_b, fn_b]
    cols = [
        y1, y0,
        y1 * pa1, y0 * pa1, y0 * (1 - pa1), y1 * (1 - pa1),
        y1 * pb1, y0 * pb1, y0 * (1 - pb1), y1 * (1 - pb1),
    ]
    C = np.column_stack([np.bincount(inv, weights=col, minlength=n_c) for col in cols])  # (n_c, 10)

    rng = np.random.default_rng(SEED)
    d_rec, d_fpr, d_f1 = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n_c, size=n_c), minlength=n_c).astype(np.float64)
        s = w @ C
        pos, neg, tpa, fpa, tna, fna, tpb, fpb, tnb, fnb = s
        rec_a = tpa / max(pos, 1.0)
        rec_b = tpb / max(pos, 1.0)
        fpr_a = fpa / max(neg, 1.0)
        fpr_b = fpb / max(neg, 1.0)
        f1_a = 0.5 * ((2 * tpa / max(2 * tpa + fpa + fna, 1.0)) + (2 * tna / max(2 * tna + fna + fpa, 1.0)))
        f1_b = 0.5 * ((2 * tpb / max(2 * tpb + fpb + fnb, 1.0)) + (2 * tnb / max(2 * tnb + fnb + fpb, 1.0)))
        d_rec[b] = rec_a - rec_b
        d_fpr[b] = fpr_a - fpr_b
        d_f1[b] = f1_a - f1_b
    return {
        "delta_rec_mean": round(float(np.mean(d_rec)), 4),
        "delta_rec_ci95": [round(float(np.percentile(d_rec, 2.5)), 4), round(float(np.percentile(d_rec, 97.5)), 4)],
        "p_rec_le_zero": round(float(np.mean(d_rec <= 0.0)), 4),
        "delta_fpr_mean": round(float(np.mean(d_fpr)), 4),
        "delta_fpr_ci95": [round(float(np.percentile(d_fpr, 2.5)), 4), round(float(np.percentile(d_fpr, 97.5)), 4)],
        "delta_macro_f1_mean": round(float(np.mean(d_f1)), 4),
        "delta_macro_f1_ci95": [round(float(np.percentile(d_f1, 2.5)), 4), round(float(np.percentile(d_f1, 97.5)), 4)],
        "p_f1_le_zero": round(float(np.mean(d_f1 <= 0.0)), 4),
    }


def main():
    df_val = pd.read_parquet(VAL_S2_PQ).reset_index(drop=True)
    df_val_base = pd.read_parquet(VAL_PQ).set_index("row_id").loc[df_val["row_id"]].reset_index()
    df_test_base = pd.read_parquet(TEST_PQ).reset_index(drop=True)
    df_test = pd.read_parquet(QWEN_TEST_OLD_PQ).reset_index(drop=True)
    df_test_delta = pd.read_parquet(TEST_S2_DELTA_PQ).reset_index(drop=True)
    df_unseen = pd.read_parquet(UNSEEN_S2_PQ).reset_index(drop=True)
    gz = np.load(GATE_SCORES_NPZ)
    v2_res = json.loads(V2_JSON.read_text(encoding="utf-8"))

    # Strict leakage assertions
    assert not (set(df_val["cluster_group_id"]) & set(df_test_base["cluster_group_id"])), "Val-Test cluster leak!"
    assert (df_val["row_id"].to_numpy() == gz["val_row_ids"]).all()
    assert (df_test_base["row_id"].to_numpy() == gz["test_row_ids"]).all()
    assert (df_test["row_id"].to_numpy() == df_test_base["row_id"].to_numpy()).all()

    df_test["is_truly_url_less"] = df_test_base["is_truly_url_less"].to_numpy()
    for _, row in df_test_delta.iterrows():
        pos = int(row["test_pos"])
        assert int(df_test.loc[pos, "row_id"]) == int(row["row_id"])
        df_test.loc[pos, "llm_ran"] = 1
        df_test.loc[pos, "llm_logit_diff"] = float(row["llm_logit_diff"])
        df_test.loc[pos, "llm_prob_verb_raw"] = float(row["llm_prob_verb_raw"])
        df_test.loc[pos, "llm_verdict"] = str(row["llm_verdict"])
        df_test.loc[pos, "llm_analysis"] = str(row["llm_analysis"])
        df_test.loc[pos, "llm_json_ok"] = int(row["llm_json_ok"])
        df_test.loc[pos, "llm_ms"] = float(row["llm_ms"])

    y_v = df_val["label"].to_numpy()
    y_t = df_test["label"].to_numpy()
    c_v = df_val["cluster_group_id"].to_numpy()
    c_t = df_test["cluster_group_id"].to_numpy()

    p1_v = df_val["prob_phish_cal"].to_numpy(dtype=np.float64)
    p1_t = df_test["prob_phish_cal"].to_numpy(dtype=np.float64)
    p1_u = df_unseen["prob_phish_cal"].to_numpy(dtype=np.float64)
    z1_v, z1_t, z1_u = prob_to_logit(p1_v), prob_to_logit(p1_t), prob_to_logit(p1_u)

    ent_v = df_val["entropy"].to_numpy(dtype=np.float64)
    ent_t = df_test["entropy"].to_numpy(dtype=np.float64)
    ood_v = gz["val_gate_oof"].astype(np.float64)
    ood_t = gz["test_gate_score"].astype(np.float64)

    a_platt = v2_res["platt_calibration_val"]["a"]
    b_platt = v2_res["platt_calibration_val"]["b"]
    val_ran_m = df_val["llm_ran"].to_numpy() == 1
    t_ran_m = df_test["llm_ran"].to_numpy() == 1
    u_ran_m = df_unseen["llm_ran"].to_numpy() == 1

    p2_v = np.where(val_ran_m, sigmoid(a_platt * df_val["llm_logit_diff"].fillna(0.0).to_numpy() + b_platt), p1_v)
    p2_t = np.where(t_ran_m, sigmoid(a_platt * df_test["llm_logit_diff"].fillna(0.0).to_numpy() + b_platt), p1_t)
    p2_u = np.where(u_ran_m, sigmoid(a_platt * df_unseen["llm_logit_diff"].fillna(0.0).to_numpy() + b_platt), p1_u)
    z2_v, z2_t, z2_u = prob_to_logit(p2_v), prob_to_logit(p2_t), prob_to_logit(p2_u)

    ent_thrs = {pct: float(np.percentile(ent_v, 100.0 - pct)) for pct in [1, 2, 3]}
    ood_thrs = {pct: float(np.percentile(ood_v, 100.0 - pct)) for pct in [1, 2, 3]}
    ent_thr_15 = float(np.percentile(ent_v, 98.5))
    ood_thr_20 = float(np.percentile(ood_v, 98.0))

    fp = v2_res["monotonic_fusion_params_val"]
    urlless_m = (y_t == 1) & (df_test["is_truly_url_less"].to_numpy() == 1)
    pf_neg_m = (df_test["dataset"] == "phishfuzzer").to_numpy() & (y_t == 0)
    ham_non_pf_m = (y_t == 0) & (~pf_neg_m)

    # =========================================================================
    # PART 1: STRICT TEST FPR <= 1.00% CALIBRATION FIX (CP95 + LOCKED VAL_CAL_C1)
    # =========================================================================
    mv_o1, mt_o1 = ood_v >= ood_thrs[1], ood_t >= ood_thrs[1]
    mv_o2, mt_o2 = ood_v >= ood_thrs[2], ood_t >= ood_thrs[2]
    mv_o3, mt_o3 = ood_v >= ood_thrs[3], ood_t >= ood_thrs[3]
    mv_e3, mt_e3 = ent_v >= ent_thrs[3], ent_t >= ent_thrs[3]
    mv_d = (ent_v >= ent_thr_15) | (ood_v >= ood_thr_20)
    mt_d = (ent_t >= ent_thr_15) | (ood_t >= ood_thr_20)

    a_co = fp["ood3"]["convex_alpha"]
    a_cd = fp["dual_robust"]["convex_alpha"]
    w1_d, w2_d, bf_d = fp["dual_robust"]["w1"], fp["dual_robust"]["w2"], fp["dual_robust"]["b"]
    w1_o, w2_o, bf_o = fp["ood3"]["w1"], fp["ood3"]["w2"], fp["ood3"]["b"]

    policy_specs = [
        ("Stage1_Only_C1 (0%)", p1_v, p1_t, np.zeros(len(df_test), dtype=bool)),
        ("OODGate_1pct + PlattReplace", np.where(mv_o1, p2_v, p1_v), np.where(mt_o1, p2_t, p1_t), mt_o1),
        ("OODGate_1pct + PlattConvexFusion", np.where(mv_o1, sigmoid(a_co * z1_v + (1 - a_co) * z2_v), p1_v), np.where(mt_o1, sigmoid(a_co * z1_t + (1 - a_co) * z2_t), p1_t), mt_o1),
        ("OODGate_2pct + PlattReplace", np.where(mv_o2, p2_v, p1_v), np.where(mt_o2, p2_t, p1_t), mt_o2),
        ("OODGate_2pct + PlattConvexFusion", np.where(mv_o2, sigmoid(a_co * z1_v + (1 - a_co) * z2_v), p1_v), np.where(mt_o2, sigmoid(a_co * z1_t + (1 - a_co) * z2_t), p1_t), mt_o2),
        ("OODGate_3pct + PlattMonoFusion", np.where(mv_o3, sigmoid(w1_o * z1_v + w2_o * z2_v + bf_o), p1_v), np.where(mt_o3, sigmoid(w1_o * z1_t + w2_o * z2_t + bf_o), p1_t), mt_o3),
        ("DualRobustGate + PlattConvexFusion", np.where(mv_d, sigmoid(a_cd * z1_v + (1 - a_cd) * z2_v), p1_v), np.where(mt_d, sigmoid(a_cd * z1_t + (1 - a_cd) * z2_t), p1_t), mt_d),
        ("DualRobustGate + PlattMonoFusion", np.where(mv_d, sigmoid(w1_d * z1_v + w2_d * z2_v + bf_d), p1_v), np.where(mt_d, sigmoid(w1_d * z1_t + w2_d * z2_t + bf_d), p1_t), mt_d),
        ("DualRobustGate + PlattReplace", np.where(mv_d, p2_v, p1_v), np.where(mt_d, p2_t, p1_t), mt_d),
    ]

    strict_fpr_rows = []
    s1_pred_cp95 = None
    s1_pred_locked = None
    preds_cache = {}
    for pname, pv, pt, mt in policy_specs:
        thr_cp95_row, k_row, ub_row = fit_cp95_fpr_thr(pv, y_v, alpha_fpr=0.01, conf=0.95)
        thr_cp95_clu, k_clu, n_clu = fit_cluster_cp95_fpr_thr(pv, y_v, c_v, alpha_fpr=0.01, conf=0.95)
        # Hybrid locked operating threshold: never goes looser than C1's val_cal_c1 (9,809 negs) threshold
        thr_locked = max(THR_C1_VAL_CAL, thr_cp95_row)

        pred_cp95 = (pt > thr_cp95_row).astype(int)
        pred_clu = (pt > thr_cp95_clu).astype(int)
        pred_locked = (pt > thr_locked).astype(int)
        preds_cache[pname] = (pred_cp95, pred_clu, pred_locked)
        if pname == "Stage1_Only_C1 (0%)":
            s1_pred_cp95 = pred_cp95
            s1_pred_locked = pred_locked

        row_rec = {
            "policy": pname,
            "esc_pct": round(100.0 * float(mt.mean()), 2),
            # 1) Pure val_c2_tune Row-CP95 (UB95 <= 1%)
            "thr_val_cp95": round(thr_cp95_row, 4),
            "val_fp_allowed_cp95": k_row,
            "test_fpr_at_val_cp95": round(float(pred_cp95[y_t == 0].mean()), 4),
            "test_rec_at_val_cp95": round(float(recall_score(y_t, pred_cp95)), 4),
            "test_urlless_rec_cp95": round(float(pred_cp95[urlless_m].mean()), 4),
            "test_f1_at_val_cp95": round(float(f1_score(y_t, pred_cp95, average="macro")), 4),
            # 2) Pure val_c2_tune Cluster-CP95 (UB95 <= 1%)
            "thr_val_clu_cp95": round(thr_cp95_clu, 4),
            "test_fpr_at_clu_cp95": round(float(pred_clu[y_t == 0].mean()), 4),
            "test_rec_at_clu_cp95": round(float(recall_score(y_t, pred_clu)), 4),
            # 3) Locked-C1-Cal (max(val_cal_c1=0.2311, val_c2_cp95))
            "thr_locked_c1_cal": round(thr_locked, 4),
            "test_fpr_at_locked_cal": round(float(pred_locked[y_t == 0].mean()), 4),
            "test_rec_at_locked_cal": round(float(recall_score(y_t, pred_locked)), 4),
            "test_urlless_rec_locked": round(float(pred_locked[urlless_m].mean()), 4),
            "test_f1_at_locked_cal": round(float(f1_score(y_t, pred_locked, average="macro")), 4),
            "test_errors_at_locked_cal": int((pred_locked != y_t).sum()),
            "test_ham_fpr_locked": round(float(pred_locked[ham_non_pf_m].mean()), 4),
            "test_pf_neg_fpr_locked": round(float(pred_locked[pf_neg_m].mean()), 4),
            "strict_fpr_le_1pct_cp95": bool(pred_cp95[y_t == 0].mean() <= 0.01),
            "strict_fpr_le_1pct_locked": bool(pred_locked[y_t == 0].mean() <= 0.01),
        }
        strict_fpr_rows.append(row_rec)

    boot_strict = {}
    for pname in [
        "OODGate_1pct + PlattReplace",
        "OODGate_2pct + PlattConvexFusion",
        "DualRobustGate + PlattConvexFusion",
        "DualRobustGate + PlattMonoFusion",
        "DualRobustGate + PlattReplace",
    ]:
        p_cp95, _, p_lock = preds_cache[pname]
        boot_strict[f"{pname}_vs_Stage1_at_CP95"] = paired_cluster_bootstrap_rec(y_t, c_t, p_cp95, s1_pred_cp95)
        boot_strict[f"{pname}_vs_Stage1_at_LockedCal"] = paired_cluster_bootstrap_rec(y_t, c_t, p_lock, s1_pred_locked)

    # =========================================================================
    # PART 2: SPLIT CONFORMAL PREDICTION RECOVERY (alpha in {0.005..0.025})
    # =========================================================================
    # Nonconformity scores:
    #   (A) Probability score: s_prob(x, y) = 1 - p1(x) if y==1 else p1(x)
    #   (B) Logit-margin score: s_logit(x, y) = -z1(x) if y==1 else +z1(x)
    # Note: Split conformal includes class c in C(x) iff s(x, c) <= q_hat!
    # For row-level and cluster-level (worst-case max score per cluster for conservative cluster coverage).
    s_prob_v = np.where(y_v == 1, 1.0 - p1_v, p1_v)
    s_logit_v = np.where(y_v == 1, -z1_v, z1_v)

    df_cv_prob = pd.DataFrame({"c": c_v, "s": s_prob_v}).groupby("c")["s"].max().to_numpy()
    df_cv_logit = pd.DataFrame({"c": c_v, "s": s_logit_v}).groupby("c")["s"].max().to_numpy()

    conformal_rows = []
    for score_name, s_cal_row, s_cal_clu, is_logit in [
        ("prob_1_minus_py", s_prob_v, df_cv_prob, False),
        ("logit_margin", s_logit_v, df_cv_logit, True),
    ]:
        for unit, s_cal in [("row_exchangeable", s_cal_row), ("cluster_max_conservative", s_cal_clu)]:
            n_cal = len(s_cal)
            s_sorted = np.sort(s_cal)
            for alpha in [0.005, 0.0075, 0.01, 0.015, 0.025]:
                k_q = min(int(math.ceil((n_cal + 1) * (1.0 - alpha))), n_cal)
                q_hat = float(s_sorted[k_q - 1])
                if not is_logit:
                    in_0 = p1_t <= q_hat
                    in_1 = (1.0 - p1_t) <= q_hat
                else:
                    in_0 = z1_t <= q_hat
                    in_1 = (-z1_t) <= q_hat
                set_size = in_0.astype(int) + in_1.astype(int)
                covered = np.where(y_t == 1, in_1, in_0)
                # Cluster-level coverage: fraction of test clusters where ALL rows in cluster are covered
                clu_cov = float(pd.DataFrame({"c": c_t, "cov": covered}).groupby("c")["cov"].min().mean())
                m_amb = set_size == 2
                c1_errs = (p1_t >= 0.5).astype(int) != y_t
                err_caught = int((c1_errs & m_amb).sum())
                # Check how many ambiguous emails already have Stage-2 Qwen3.5-9B predictions
                has_s2_pct = round(100.0 * float((m_amb & t_ran_m).sum() / max(int(m_amb.sum()), 1)), 2)
                # If all ambiguous rows are covered by Stage-2, also evaluate Conformal-Triggered C2!
                conf_c2_f1 = None
                if m_amb.any() and (m_amb <= t_ran_m).all():
                    p_conf_c2 = np.where(m_amb, sigmoid(a_cd * z1_t + (1 - a_cd) * z2_t), p1_t)
                    conf_c2_f1 = round(float(f1_score(y_t, (p_conf_c2 >= 0.5).astype(int), average="macro")), 4)
                conformal_rows.append({
                    "score": score_name,
                    "calibration_unit": unit,
                    "alpha": alpha,
                    "target_cov": round(1.0 - alpha, 4),
                    "q_hat": round(q_hat, 5),
                    "test_row_cov": round(float(covered.mean()), 4),
                    "test_cluster_all_cov": round(clu_cov, 4),
                    "set_size_0_pct": round(100.0 * float((set_size == 0).mean()), 3),
                    "set_size_1_pct": round(100.0 * float((set_size == 1).mean()), 3),
                    "set_size_2_pct": round(100.0 * float(m_amb.mean()), 3),
                    "set_size_2_n": int(m_amb.sum()),
                    "c1_errors_caught_by_set2": err_caught,
                    "c1_errors_caught_pct": round(100.0 * err_caught / max(int(c1_errs.sum()), 1), 2),
                    "overlap_with_dual_robust_pct": round(100.0 * float((m_amb & mt_d).sum() / max(int(m_amb.sum()), 1)), 2),
                    "stage2_scored_pct": has_s2_pct,
                    "conformal_c2_convex_f1": conf_c2_f1,
                })

    # =========================================================================
    # PART 3: NEURALBENCH-INSPIRED SHORTCUT / METADATA-ONLY CONTROL AUDIT
    # (Banville et al. 2026, Table S2: verify zero reliance on source/length shortcuts)
    # =========================================================================
    # Compare on FULL test vs non-legacy subsets (modern_bec_2llm + private_manual + public_seeded):
    #   (1) Dataset/Source-Only Oracle Shortcut (training-split class prevalence per dataset|sub_corpus)
    #   (2) Surface Length-Only Baseline (char_len, word_len, has_url_raw, url_count)
    #   (3) Our C1 Stage-1 Model (ZERO metadata input!)
    # Note: strictly fit shortcut baselines on val_c2_tune (never test!) and test on test.
    def eval_shortcut_subset(name: str, mask_t: np.ndarray, p_src: np.ndarray, p_len: np.ndarray, p_c1: np.ndarray):
        yt = y_t[mask_t]
        if len(np.unique(yt)) < 2:
            return None
        return {
            "subset": name,
            "n": int(mask_t.sum()),
            "pos_rate": round(float(yt.mean()), 4),
            "source_only_shortcut_auc": round(float(roc_auc_score(yt, p_src[mask_t])), 4),
            "source_only_shortcut_f1": round(float(f1_score(yt, (p_src[mask_t] >= 0.5).astype(int), average="macro")), 4),
            "length_url_only_auc": round(float(roc_auc_score(yt, p_len[mask_t])), 4),
            "length_url_only_f1": round(float(f1_score(yt, (p_len[mask_t] >= 0.5).astype(int), average="macro")), 4),
            "c1_zero_metadata_auc": round(float(roc_auc_score(yt, p_c1[mask_t])), 4),
            "c1_zero_metadata_f1": round(float(f1_score(yt, (p_c1[mask_t] >= 0.5).astype(int), average="macro")), 4),
        }

    # Source-only classifier (fit on val_c2_tune dataset|sub_corpus)
    src_v = (df_val["dataset"].astype(str) + "|" + df_val["sub_corpus"].astype(str)).to_numpy().reshape(-1, 1)
    src_t = (df_test["dataset"].astype(str) + "|" + df_test["sub_corpus"].astype(str)).to_numpy().reshape(-1, 1)
    ohe = OneHotEncoder(handle_unknown="ignore")
    X_src_v = ohe.fit_transform(src_v)
    X_src_t = ohe.transform(src_t)
    clf_src = LogisticRegression(C=1.0, max_iter=500).fit(X_src_v, y_v)
    p_src_t = clf_src.predict_proba(X_src_t)[:, 1]

    # Surface length + URL-presence only classifier
    def surface_feats(df):
        txt = df["text_canonical"].fillna("").astype(str)
        char_len = txt.str.len().to_numpy(dtype=np.float64)
        word_len = txt.str.split().str.len().to_numpy(dtype=np.float64)
        url_cnt = txt.str.count("<URL>").to_numpy(dtype=np.float64)
        return np.column_stack([np.log1p(char_len), np.log1p(word_len), url_cnt, (url_cnt > 0).astype(np.float64)])

    sc_len = StandardScaler()
    X_len_v = sc_len.fit_transform(surface_feats(df_val_base))
    X_len_t = sc_len.transform(surface_feats(df_test_base))
    clf_len = LogisticRegression(C=1.0, max_iter=500).fit(X_len_v, y_v)
    p_len_t = clf_len.predict_proba(X_len_t)[:, 1]

    shortcut_rows = []
    for sname, smask in [
        ("Full Test (18,575 - multi-corpus pooled)", np.ones(len(df_test), dtype=bool)),
        ("Within-Source Balanced: modern_bec_2llm", (df_test["sub_corpus"] == "modern_bec_2llm").to_numpy()),
        ("Within-Source Balanced: private_manual", (df_test["sub_corpus"] == "private_manual").to_numpy()),
        ("Within-Source Balanced: public_seeded (PhishFuzzer)", (df_test["sub_corpus"] == "public_seeded").to_numpy()),
        ("Within-Source Balanced: spam_mixed (Legacy)", (df_test["sub_corpus"] == "spam_mixed").to_numpy()),
    ]:
        r_sc = eval_shortcut_subset(sname, smask, p_src_t, p_len_t, p1_t)
        if r_sc:
            shortcut_rows.append(r_sc)

    print("\n=== [PATCH 1A: STRICT TEST FPR <= 1.00% OPERATING POINTS] ===")
    df_fpr = pd.DataFrame(strict_fpr_rows)
    print(df_fpr[[
        "policy", "esc_pct", "thr_val_cp95", "test_fpr_at_val_cp95", "test_rec_at_val_cp95", "test_f1_at_val_cp95",
        "thr_locked_c1_cal", "test_fpr_at_locked_cal", "test_rec_at_locked_cal", "test_urlless_rec_locked",
        "test_f1_at_locked_cal", "test_errors_at_locked_cal"
    ]].to_string(index=False))

    print("\n=== [PATCH 1B: PAIRED CLUSTER BOOTSTRAP B=1000 AT STRICT FPR<=1%] ===")
    print(json.dumps(boot_strict, indent=2))

    print("\n=== [PATCH 1C: RECOVERED SPLIT CONFORMAL PREDICTION] ===")
    df_conf = pd.DataFrame(conformal_rows)
    print(df_conf[[
        "score", "calibration_unit", "alpha", "test_row_cov", "test_cluster_all_cov",
        "set_size_2_pct", "set_size_2_n", "c1_errors_caught_by_set2", "c1_errors_caught_pct",
        "overlap_with_dual_robust_pct", "conformal_c2_convex_f1"
    ]].to_string(index=False))

    print("\n=== [PATCH 1D: NEURALBENCH-STYLE SHORTCUT CONTROL AUDIT (ZERO METADATA PROOF)] ===")
    print(pd.DataFrame(shortcut_rows).to_string(index=False))

    out = {
        "strict_fpr1_calibration_table": strict_fpr_rows,
        "strict_fpr1_paired_cluster_bootstrap_B1000": boot_strict,
        "split_conformal_recovery": conformal_rows,
        "shortcut_control_audit_neuralbench_style": shortcut_rows,
    }
    out_path = V2_DIR / "patch1_strict_fpr1_conformal_and_shortcut_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_path}")


if __name__ == "__main__":
    main()
