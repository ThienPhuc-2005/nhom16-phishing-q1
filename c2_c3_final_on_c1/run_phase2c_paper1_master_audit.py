"""
Phase 2C — Local CPU-Only (0 CU, CUDA_VISIBLE_DEVICES="") Paper 1 Q1 Master Audit.
Computes all exact row/cluster counts, 4-layer + post-hoc Two-Thr / raw-logit replay metrics,
Platt cutpoint math, B=5,000 x 3-seed stratified paired cluster bootstrap sensitivity,
unseen_8llm_ham 3-slice closed-branch floor audit, Stage-1 & Track B & dataset reconciliations,
5 concrete negative case studies, val_c2_thr decoupled feasibility summary,
and exports the 18,575-row verification CSV (zero email text).
"""
import json
import math
import os
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

T0 = time.time()
BASE = Path(r"C:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat")
C2_DIR = BASE / "c2_c3_final_on_c1"
P0_DIR = C2_DIR / "round4d_phase0_audit"
R4D_DIR = C2_DIR / "round4d_a100_outputs" / "r4d_outputs"
P2_DIR = C2_DIR / "round4d_phase2_final"
C1_DIR = BASE / "c1_outputs"
AUD_DIR = BASE / "kaggle_out_v2_5" / "processed_q1"
P2_DIR.mkdir(parents=True, exist_ok=True)

OUT_JSON = P2_DIR / "phase2c_paper1_master_verified.json"
OUT_CSV = P2_DIR / "test_18575_verification_flags.csv"
SEEDS = [42, 123, 2026]
B_BOOT = 5000


def sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    return np.where(
        x >= 0,
        1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0))),
        np.exp(np.clip(x, -60.0, 60.0)) / (1.0 + np.exp(np.clip(x, -60.0, 60.0))),
    )


def logit_scalar(p: float) -> float:
    p = min(max(float(p), 1e-12), 1.0 - 1e-12)
    return math.log(p / (1.0 - p))


def compute_policy_metrics(df_test: pd.DataFrame, pred: np.ndarray, valid_mask: np.ndarray, protocol_tag: str) -> dict:
    y = df_test["label"].values.astype(int)
    p = np.asarray(pred, dtype=int)
    g = df_test["gate_open"].values.astype(int) == 1
    v = np.asarray(valid_mask, dtype=bool)
    u = df_test["is_truly_url_less"].values.astype(bool)
    cids = df_test["cluster_group_id"].values
    strata = df_test["sub_corpus"].values

    tp = int(((y == 1) & (p == 1)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    tn = int(((y == 0) & (p == 0)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    n_pos = tp + fn
    n_neg = fp + tn

    u_mask = (y == 1) & u
    u_tp = int((p[u_mask] == 1).sum())
    u_n = int(u_mask.sum())

    # Cluster-level FPR: pure negative clusters (all rows y==0) and any-neg clusters (>=1 row y==0)
    cl_df = pd.DataFrame({"cid": cids, "y": y, "pred": p})
    cl_stats = cl_df.groupby("cid").agg(y_max=("y", "max"), y_min=("y", "min"), pred_max_all=("pred", "max"))
    neg_rows_df = cl_df[cl_df["y"] == 0]
    neg_cl_pred = neg_rows_df.groupby("cid")["pred"].max()

    pure_neg_cids = cl_stats.index[cl_stats["y_max"] == 0]
    any_neg_cids = neg_cl_pred.index
    fp_pure_cl = int((cl_stats.loc[pure_neg_cids, "pred_max_all"] == 1).sum())
    fp_any_cl = int((neg_cl_pred == 1).sum())

    # Mean rows per FP cluster vs mean rows per negative cluster
    neg_row_counts_per_cl = neg_rows_df.groupby("cid").size()
    fp_cids = neg_cl_pred.index[neg_cl_pred == 1]
    fp_neg_row_counts = neg_rows_df[neg_rows_df["cid"].isin(fp_cids)].groupby("cid").size()

    # Branch decomposition
    route = np.where(~g, "closed", np.where(v, "open_valid", "open_fallback"))
    branches = {}
    for rt in ("closed", "open_valid", "open_fallback"):
        m = route == rt
        ry = y[m]
        rp = p[m]
        branches[rt] = {
            "n": int(m.sum()),
            "TP": int(((ry == 1) & (rp == 1)).sum()),
            "FP": int(((ry == 0) & (rp == 1)).sum()),
            "TN": int(((ry == 0) & (rp == 0)).sum()),
            "FN": int(((ry == 1) & (rp == 0)).sum()),
        }

    # 5-way negative strata
    neg_strata = {}
    for sc in ("human_mixed", "spam_mixed", "public_seeded", "private_manual", "modern_bec_2llm"):
        m = (y == 0) & (strata == sc)
        n_sc = int(m.sum())
        fp_sc = int((p[m] == 1).sum())
        neg_strata[sc] = {
            "n_neg": n_sc,
            "FP": fp_sc,
            "fpr": round(fp_sc / n_sc, 6) if n_sc else 0.0,
        }

    return {
        "protocol_tag": protocol_tag,
        "row_level": {
            "n": int(len(y)),
            "TP": tp,
            "FP": fp,
            "TN": tn,
            "FN": fn,
            "total_errors": fp + fn,
            "strict_fp_le_151": bool(fp <= 151),
            "fpr": round(fp / n_neg, 6),
            "recall": round(tp / n_pos, 6),
            "macro_f1": round(float(f1_score(y, p, average="macro")), 6),
            "urlless_tp": u_tp,
            "urlless_n": u_n,
            "urlless_rec": round(u_tp / u_n, 6),
        },
        "cluster_level": {
            "n_total_clusters": int(len(cl_stats)),
            "n_pure_neg_clusters": int(len(pure_neg_cids)),
            "fp_pure_neg_clusters": fp_pure_cl,
            "cluster_fpr_pure_neg": round(fp_pure_cl / len(pure_neg_cids), 6),
            "n_any_neg_clusters": int(len(any_neg_cids)),
            "fp_any_neg_clusters": fp_any_cl,
            "cluster_fpr_any_neg": round(fp_any_cl / len(any_neg_cids), 6),
            "mean_neg_rows_per_neg_cluster": round(float(neg_row_counts_per_cl.mean()), 4),
            "mean_neg_rows_per_fp_cluster": round(float(fp_neg_row_counts.mean()), 4) if len(fp_neg_row_counts) else 0.0,
            "mean_fp_rows_per_fp_cluster": round(fp / fp_any_cl, 4) if fp_any_cl else 0.0,
        },
        "branch_decomposition": branches,
        "negative_strata_5way": neg_strata,
    }


def fast_stratified_cluster_bootstrap_pair(
    y: np.ndarray,
    cids: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    B: int = 5000,
    seeds=(42, 123, 2026),
) -> dict:
    """
    Exact vectorized stratified cluster bootstrap over pos-bearing vs neg-only clusters.
    Matches row-concatenation bit-for-bit via cluster count aggregation.
    """
    df = pd.DataFrame({"c": cids, "y": y, "pa": pred_a, "pb": pred_b})
    df["tp_a"] = ((df["y"] == 1) & (df["pa"] == 1)).astype(np.int64)
    df["fp_a"] = ((df["y"] == 0) & (df["pa"] == 1)).astype(np.int64)
    df["tn_a"] = ((df["y"] == 0) & (df["pa"] == 0)).astype(np.int64)
    df["fn_a"] = ((df["y"] == 1) & (df["pa"] == 0)).astype(np.int64)
    df["tp_b"] = ((df["y"] == 1) & (df["pb"] == 1)).astype(np.int64)
    df["fp_b"] = ((df["y"] == 0) & (df["pb"] == 1)).astype(np.int64)
    df["tn_b"] = ((df["y"] == 0) & (df["pb"] == 0)).astype(np.int64)
    df["fn_b"] = ((df["y"] == 1) & (df["pb"] == 0)).astype(np.int64)

    cl_agg = df.groupby("c").agg(
        y_max=("y", "max"),
        tp_a=("tp_a", "sum"),
        fp_a=("fp_a", "sum"),
        tn_a=("tn_a", "sum"),
        fn_a=("fn_a", "sum"),
        tp_b=("tp_b", "sum"),
        fp_b=("fp_b", "sum"),
        tn_b=("tn_b", "sum"),
        fn_b=("fn_b", "sum"),
    )
    cl_agg["pure_neg_fp_a"] = ((cl_agg["y_max"] == 0) & (cl_agg["fp_a"] > 0)).astype(np.int64)
    cl_agg["pure_neg_fp_b"] = ((cl_agg["y_max"] == 0) & (cl_agg["fp_b"] > 0)).astype(np.int64)

    pos_mask = (cl_agg["y_max"] == 1).values
    neg_mask = (cl_agg["y_max"] == 0).values
    cols = ["tp_a", "fp_a", "tn_a", "fn_a", "tp_b", "fp_b", "tn_b", "fn_b", "pure_neg_fp_a", "pure_neg_fp_b"]
    M_pos = cl_agg.loc[pos_mask, cols].values.astype(np.float64)
    M_neg = cl_agg.loc[neg_mask, cols].values.astype(np.float64)
    n_pos_cl = M_pos.shape[0]
    n_neg_cl = M_neg.shape[0]

    def _calc_from_sums(sums: np.ndarray):
        # sums shape: (..., 10)
        tp_a, fp_a, tn_a, fn_a, tp_b, fp_b, tn_b, fn_b, cfp_a, cfp_b = [sums[..., i] for i in range(10)]
        rec_a = tp_a / (tp_a + fn_a)
        rec_b = tp_b / (tp_b + fn_b)
        fpr_a = fp_a / (fp_a + tn_a)
        fpr_b = fp_b / (fp_b + tn_b)
        f1_pos_a = (2.0 * tp_a) / (2.0 * tp_a + fp_a + fn_a)
        f1_neg_a = (2.0 * tn_a) / (2.0 * tn_a + fp_a + fn_a)
        mf1_a = 0.5 * (f1_pos_a + f1_neg_a)
        f1_pos_b = (2.0 * tp_b) / (2.0 * tp_b + fp_b + fn_b)
        f1_neg_b = (2.0 * tn_b) / (2.0 * tn_b + fp_b + fn_b)
        mf1_b = 0.5 * (f1_pos_b + f1_neg_b)
        cfpr_a = cfp_a / float(n_neg_cl)
        cfpr_b = cfp_b / float(n_neg_cl)
        return rec_b - rec_a, fpr_b - fpr_a, mf1_b - mf1_a, cfpr_b - cfpr_a

    obs_sums = M_pos.sum(axis=0) + M_neg.sum(axis=0)
    obs_vals = _calc_from_sums(obs_sums)
    metric_names = ("delta_recall", "delta_fpr", "delta_macro_f1", "delta_cluster_fpr_pure_neg")

    by_seed = {}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        tot_sums = np.zeros((B, 10), dtype=np.float64)
        # Chunked bincount to keep memory small and match rng.choice ordering
        for b in range(B):
            ip = rng.integers(0, n_pos_cl, size=n_pos_cl)
            ineg = rng.integers(0, n_neg_cl, size=n_neg_cl)
            wp = np.bincount(ip, minlength=n_pos_cl).astype(np.float64)
            wn = np.bincount(ineg, minlength=n_neg_cl).astype(np.float64)
            tot_sums[b] = wp @ M_pos + wn @ M_neg
        diffs = _calc_from_sums(tot_sums)
        seed_res = {}
        for j, mname in enumerate(metric_names):
            arr = diffs[j]
            obs_v = float(obs_vals[j])
            centered = arr - arr.mean()
            p_val = float((np.sum(np.abs(centered) >= abs(obs_v)) + 1) / (B + 1))
            seed_res[mname] = {
                "obs_diff": round(obs_v, 6),
                "boot_mean_diff": round(float(arr.mean()), 6),
                "ci95": [round(float(np.percentile(arr, 2.5)), 6), round(float(np.percentile(arr, 97.5)), 6)],
                "two_sided_centered_boot_p": round(p_val, 5),
                "n_boot": B,
            }
        by_seed[f"seed_{seed}"] = seed_res

    return {
        "n_pos_clusters": n_pos_cl,
        "n_neg_only_clusters": n_neg_cl,
        "n_boot": B,
        "by_seed": by_seed,
    }


def cluster_bootstrap_auc_149(y: np.ndarray, cids: np.ndarray, s_a: np.ndarray, s_b: np.ndarray, B=5000, seeds=(42, 123, 2026)) -> dict:
    obs = float(roc_auc_score(y, s_b) - roc_auc_score(y, s_a))
    df_c = pd.DataFrame({"c": cids, "y": y, "idx": np.arange(len(y))})
    cl_has_pos = df_c.groupby("c")["y"].max()
    pos_cl = cl_has_pos[cl_has_pos == 1].index.to_numpy()
    neg_cl = cl_has_pos[cl_has_pos == 0].index.to_numpy()
    cl_to_idx = df_c.groupby("c")["idx"].apply(np.asarray).to_dict()

    by_seed = {}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        diffs = []
        for _ in range(B):
            sp = rng.choice(pos_cl, size=len(pos_cl), replace=True)
            sn = rng.choice(neg_cl, size=len(neg_cl), replace=True)
            idx_b = np.concatenate([cl_to_idx[c] for c in np.concatenate([sp, sn])])
            yb = y[idx_b]
            if len(np.unique(yb)) < 2:
                continue
            diffs.append(float(roc_auc_score(yb, s_b[idx_b]) - roc_auc_score(yb, s_a[idx_b])))
        arr = np.asarray(diffs, dtype=np.float64)
        centered = arr - arr.mean()
        p_val = float((np.sum(np.abs(centered) >= abs(obs)) + 1) / (len(arr) + 1))
        by_seed[f"seed_{seed}"] = {
            "obs_diff": round(obs, 6),
            "boot_mean_diff": round(float(arr.mean()), 6),
            "ci95": [round(float(np.percentile(arr, 2.5)), 6), round(float(np.percentile(arr, 97.5)), 6)],
            "two_sided_centered_boot_p": round(p_val, 5),
            "n_boot_valid": int(len(arr)),
        }
    return {"n_rows": int(len(y)), "n_clusters": int(len(cl_has_pos)), "by_seed": by_seed}


def main():
    # 1. Load frozen manifests & configs
    with open(R4D_DIR / "locked_threshold_manifest.json", encoding="utf-8") as f:
        thr_m = json.load(f)
    with open(R4D_DIR / "locked_system_config.json", encoding="utf-8") as f:
        sys_cfg = json.load(f)
    with open(R4D_DIR / "phase1_summary.json", encoding="utf-8") as f:
        p1_sum = json.load(f)
    with open(P0_DIR / "val_c2_split_manifest.json", encoding="utf-8") as f:
        val_man = json.load(f)

    tau_sys = float(thr_m["qwen_cascade_cluster_cp95"]["thr"])
    tau_c1 = float(thr_m["stage1_c1_only_cluster_cp95"]["thr"])

    q_platt_a = float(sys_cfg["qwen_stage2"]["platt_a"])
    q_platt_b = float(sys_cfg["qwen_stage2"]["platt_b"])
    g_platt_a = float(p1_sum["step_1e_b2_gemma4"]["platt_a"])
    g_platt_b = float(p1_sum["step_1e_b2_gemma4"]["platt_b"])

    # 2. Load test parquets & assert exact alignment
    qf = pd.read_parquet(R4D_DIR / "qwen_final_test_preds.parquet").sort_values("row_id").reset_index(drop=True)
    gf = pd.read_parquet(R4D_DIR / "gemma_final_test_preds.parquet").sort_values("row_id").reset_index(drop=True)
    assert len(qf) == 18575 and len(gf) == 18575
    assert (qf["row_id"].values == gf["row_id"].values).all()
    assert (qf["label"].values == gf["label"].values).all()
    assert (qf["gate_open"].values == gf["gate_open"].values).all()
    assert (qf["cluster_group_id"].values == gf["cluster_group_id"].values).all()

    y = qf["label"].values.astype(int)
    p1 = qf["prob_phish_cal"].values.astype(np.float64)
    gopen = qf["gate_open"].values.astype(int) == 1
    qv = qf["s2_valid"].values.astype(int) == 1
    gv = gf["s2_valid"].values.astype(int) == 1
    ql = qf["s2_logit_diff"].values.astype(np.float64)
    gl = gf["s2_logit_diff"].values.astype(np.float64)
    cids = qf["cluster_group_id"].values

    assert int(gopen.sum()) == 163
    assert int((gopen & qv).sum()) == 150
    assert int((gopen & gv).sum()) == 161
    assert int((gopen & qv & gv).sum()) == 149

    # Predictions
    pred_c1_072 = (p1 > tau_c1).astype(int)
    pred_c1_081 = (p1 > tau_sys).astype(int)
    pred_rule_a = np.where(gopen, 1, pred_c1_081)
    pred_rule_b_q = np.where(gopen & qv, 1, pred_c1_081)
    pred_rule_b_g = np.where(gopen & gv, 1, pred_c1_081)
    pred_q_locked = (qf["final_score_qwen"].values.astype(np.float64) > tau_sys).astype(int)
    pred_g_locked = (gf["final_score_gemma"].values.astype(np.float64) > tau_sys).astype(int)

    # Post-hoc diagnostic replay policies
    pred_two_thr_c1_081 = np.where(gopen, (p1 > 0.5).astype(int), pred_c1_081)
    pred_two_thr_c1_072 = np.where(gopen, (p1 > 0.5).astype(int), pred_c1_072)
    pred_q_logit0 = np.where(gopen & qv, (ql > 0.0).astype(int), pred_c1_081)
    pred_g_logit0 = np.where(gopen & gv, (gl > 0.0).astype(int), pred_c1_081)

    assert int((pred_q_locked != pred_rule_b_q).sum()) == 0
    assert int((pred_g_locked != pred_rule_b_g).sum()) == 0
    assert int((pred_q_locked != pred_rule_a).sum()) == 1
    assert int((pred_g_locked != pred_rule_a).sum()) == 0

    policies = {
        "C1_at_0.072410": compute_policy_metrics(qf, pred_c1_072, qv, "locked_control"),
        "C1_at_0.080839": compute_policy_metrics(qf, pred_c1_081, qv, "locked_control"),
        "Rule_A_open_to_1": compute_policy_metrics(qf, pred_rule_a, qv, "locked_control_zero_llm"),
        "Rule_B_qwen_mask": compute_policy_metrics(qf, pred_rule_b_q, qv, "analytic_control_qwen_mask"),
        "Rule_B_gemma_mask": compute_policy_metrics(qf, pred_rule_b_g, gv, "analytic_control_gemma_mask"),
        "Qwen_Locked": compute_policy_metrics(qf, pred_q_locked, qv, "locked_primary"),
        "Gemma_Locked": compute_policy_metrics(qf, pred_g_locked, gv, "locked_cross_family"),
        "TwoThr_C1_closed081_open05": compute_policy_metrics(qf, pred_two_thr_c1_081, qv, "post_hoc_diagnostic_replay_zero_llm"),
        "TwoThr_C1_closed072_open05": compute_policy_metrics(qf, pred_two_thr_c1_072, qv, "post_hoc_diagnostic_replay_zero_llm"),
        "Qwen_open_logit_gt_0": compute_policy_metrics(qf, pred_q_logit0, qv, "post_hoc_diagnostic_replay"),
        "Gemma_open_logit_gt_0": compute_policy_metrics(qf, pred_g_logit0, gv, "post_hoc_diagnostic_replay"),
    }

    # Verify exact replay targets
    assert policies["TwoThr_C1_closed081_open05"]["row_level"]["FP"] == 142
    assert policies["TwoThr_C1_closed081_open05"]["row_level"]["FN"] == 72
    assert policies["Qwen_open_logit_gt_0"]["row_level"]["FP"] == 115
    assert policies["Qwen_open_logit_gt_0"]["row_level"]["FN"] == 74
    assert policies["Gemma_open_logit_gt_0"]["row_level"]["FP"] == 95
    assert policies["Gemma_open_logit_gt_0"]["row_level"]["FN"] == 87

    # 3. Load unseen parquets & run 3-slice floor audit
    qu = pd.read_parquet(R4D_DIR / "qwen_final_unseen_preds.parquet").sort_values("row_id").reset_index(drop=True)
    gu = pd.read_parquet(R4D_DIR / "gemma_final_unseen_preds.parquet").sort_values("row_id").reset_index(drop=True)
    assert len(qu) == 11202 and len(gu) == 11202
    assert (qu["row_id"].values == gu["row_id"].values).all()

    val_cids = set(val_man["dev_cluster_ids"]) | set(val_man["thr_cluster_ids"]) | set(val_man.get("excluded_few_shot_clusters", []))
    test_cids = set(qf["cluster_group_id"].unique())
    m_all = np.ones(len(qu), dtype=bool)
    m_val_disj = (~qu["cluster_group_id"].isin(val_cids)).values
    m_vt_disj = (~qu["cluster_group_id"].isin(val_cids | test_cids)).values
    assert int(m_all.sum()) == 11202
    assert int(m_val_disj.sum()) == 10918
    assert int(m_vt_disj.sum()) == 10035

    unseen_audit = {}
    for sname, mask in [
        ("all_11202", m_all),
        ("strict_val_disjoint_10918", m_val_disj),
        ("strict_val_and_test_disjoint_10035", m_vt_disj),
    ]:
        sq = qu[mask]
        sg = gu[mask]
        n_rows = int(len(sq))
        n_cl = int(sq["cluster_group_id"].nunique())
        go = sq["gate_open"].values.astype(int) == 1
        p1u = sq["prob_phish_cal"].values.astype(np.float64)
        cids_u = sq["cluster_group_id"].values

        closed_fp_081 = int((p1u[~go] > tau_sys).sum())
        closed_fp_072 = int((p1u[~go] > tau_c1).sum())
        open_n = int(go.sum())
        open_c1_05 = int((p1u[go] > 0.5).sum())
        open_q0 = int((sq.loc[go, "s2_logit_diff"].values.astype(np.float64) > 0.0).sum())
        open_g0 = int((sg.loc[go, "s2_logit_diff"].values.astype(np.float64) > 0.0).sum())

        # Cluster FPR on unseen (100% ham)
        def _cl_fpr(pred_vec):
            s = pd.Series(pred_vec).groupby(cids_u).max()
            return int((s == 1).sum()), round(float((s == 1).sum()) / n_cl, 6)

        closed_only_pred = np.where(~go & (p1u > tau_sys), 1, 0)
        locked_pred_u = np.where(go, 1, closed_only_pred)
        twothr_pred_u = np.where(go, (p1u > 0.5).astype(int), closed_only_pred)
        q_open0_pred_u = np.where(go, (sq["s2_logit_diff"].values.astype(np.float64) > 0.0).astype(int), closed_only_pred)
        g_open0_pred_u = np.where(go, (sg["s2_logit_diff"].values.astype(np.float64) > 0.0).astype(int), closed_only_pred)

        cl_floor_cnt, cl_floor_fpr = _cl_fpr(closed_only_pred)
        cl_lock_cnt, cl_lock_fpr = _cl_fpr(locked_pred_u)
        cl_tt_cnt, cl_tt_fpr = _cl_fpr(twothr_pred_u)
        cl_q_cnt, cl_q_fpr = _cl_fpr(q_open0_pred_u)
        cl_g_cnt, cl_g_fpr = _cl_fpr(g_open0_pred_u)

        unseen_audit[sname] = {
            "n_rows": n_rows,
            "n_clusters": n_cl,
            "n_open": open_n,
            "open_rate": round(open_n / n_rows, 6),
            "closed_fp_08084": closed_fp_081,
            "closed_fpr_floor_row": round(closed_fp_081 / n_rows, 6),
            "closed_fp_clusters_08084": cl_floor_cnt,
            "closed_fpr_floor_cluster": cl_floor_fpr,
            "closed_fp_07241": closed_fp_072,
            "c1_at_07241_total_fp": int((p1u > tau_c1).sum()),
            "c1_at_07241_total_fpr": round(float((p1u > tau_c1).sum()) / n_rows, 6),
            "c1_at_08084_total_fp": int((p1u > tau_sys).sum()),
            "c1_at_08084_total_fpr": round(float((p1u > tau_sys).sum()) / n_rows, 6),
            "open_fp_counts": {
                "locked_rule_a": open_n,
                "c1_at_0.5": open_c1_05,
                "qwen_logit_gt_0": open_q0,
                "gemma_logit_gt_0": open_g0,
            },
            "total_fp_with_closed_08084": {
                "locked_rule_a": {"fp": closed_fp_081 + open_n, "row_fpr": round((closed_fp_081 + open_n) / n_rows, 6), "fp_clusters": cl_lock_cnt, "cluster_fpr": cl_lock_fpr},
                "two_thr_c1_open05": {"fp": closed_fp_081 + open_c1_05, "row_fpr": round((closed_fp_081 + open_c1_05) / n_rows, 6), "fp_clusters": cl_tt_cnt, "cluster_fpr": cl_tt_fpr},
                "qwen_open_logit0": {"fp": closed_fp_081 + open_q0, "row_fpr": round((closed_fp_081 + open_q0) / n_rows, 6), "fp_clusters": cl_q_cnt, "cluster_fpr": cl_q_fpr},
                "gemma_open_logit0": {"fp": closed_fp_081 + open_g0, "row_fpr": round((closed_fp_081 + open_g0) / n_rows, 6), "fp_clusters": cl_g_cnt, "cluster_fpr": cl_g_fpr},
            },
        }

    # 4. Platt mathematical cutpoint proof
    logit_tau_sys = logit_scalar(tau_sys)
    z_cut_q = (logit_tau_sys - q_platt_b) / q_platt_a
    z_cut_g = (logit_tau_sys - g_platt_b) / g_platt_a
    platt_proof = {
        "tau_sys": tau_sys,
        "logit_tau_sys": round(logit_tau_sys, 6),
        "qwen": {
            "platt_a": q_platt_a,
            "platt_b": q_platt_b,
            "z_cut_for_tau_sys": round(z_cut_q, 4),
            "test_open_valid_min_logit": float(ql[gopen & qv].min()),
            "test_open_valid_max_logit": float(ql[gopen & qv].max()),
            "test_open_valid_min_p2": round(float(sigmoid(q_platt_a * ql[gopen & qv] + q_platt_b).min()), 6),
            "unseen_open_valid_min_logit": float(qu.loc[qu["gate_open"] == 1, "s2_logit_diff"].min()),
            "unseen_open_valid_min_p2": round(float(sigmoid(q_platt_a * qu.loc[qu["gate_open"] == 1, "s2_logit_diff"].values + q_platt_b).min()), 6),
            "n_below_tau_sys_test_and_unseen": int((sigmoid(q_platt_a * ql[gopen & qv] + q_platt_b) <= tau_sys).sum() + (sigmoid(q_platt_a * qu.loc[qu["gate_open"] == 1, "s2_logit_diff"].values + q_platt_b) <= tau_sys).sum()),
        },
        "gemma4": {
            "platt_a": g_platt_a,
            "platt_b": g_platt_b,
            "z_cut_for_tau_sys": round(z_cut_g, 4),
            "test_open_valid_min_logit": float(gl[gopen & gv].min()),
            "test_open_valid_max_logit": float(gl[gopen & gv].max()),
            "test_open_valid_min_p2": round(float(sigmoid(g_platt_a * gl[gopen & gv] + g_platt_b).min()), 6),
            "unseen_open_valid_min_logit": float(gu.loc[gu["gate_open"] == 1, "s2_logit_diff"].min()),
            "unseen_open_valid_min_p2": round(float(sigmoid(g_platt_a * gu.loc[gu["gate_open"] == 1, "s2_logit_diff"].values + g_platt_b).min()), 6),
            "n_below_tau_sys_test_and_unseen": int((sigmoid(g_platt_a * gl[gopen & gv] + g_platt_b) <= tau_sys).sum() + (sigmoid(g_platt_a * gu.loc[gu["gate_open"] == 1, "s2_logit_diff"].values + g_platt_b) <= tau_sys).sum()),
        },
    }

    # 5. B=5,000 x 3-seed Stratified Paired Cluster Bootstrap Sensitivity
    boot_pairs = {
        "locked_Qwen_vs_C1_0.07241": fast_stratified_cluster_bootstrap_pair(y, cids, pred_c1_072, pred_q_locked, B_BOOT, SEEDS),
        "locked_Gemma_vs_C1_0.07241": fast_stratified_cluster_bootstrap_pair(y, cids, pred_c1_072, pred_g_locked, B_BOOT, SEEDS),
        "locked_Qwen_vs_C1_0.08084": fast_stratified_cluster_bootstrap_pair(y, cids, pred_c1_081, pred_q_locked, B_BOOT, SEEDS),
        "locked_Gemma_vs_C1_0.08084": fast_stratified_cluster_bootstrap_pair(y, cids, pred_c1_081, pred_g_locked, B_BOOT, SEEDS),
        "diag_TwoThr_C1_vs_C1_0.08084": fast_stratified_cluster_bootstrap_pair(y, cids, pred_c1_081, pred_two_thr_c1_081, B_BOOT, SEEDS),
        "diag_Qwen_logit0_vs_TwoThr_C1": fast_stratified_cluster_bootstrap_pair(y, cids, pred_two_thr_c1_081, pred_q_logit0, B_BOOT, SEEDS),
        "diag_Gemma_logit0_vs_TwoThr_C1": fast_stratified_cluster_bootstrap_pair(y, cids, pred_two_thr_c1_081, pred_g_logit0, B_BOOT, SEEDS),
        "diag_Qwen_logit0_vs_Gemma_logit0": fast_stratified_cluster_bootstrap_pair(y, cids, pred_g_logit0, pred_q_logit0, B_BOOT, SEEDS),
        "diag_Qwen_logit0_vs_Qwen_Locked": fast_stratified_cluster_bootstrap_pair(y, cids, pred_q_locked, pred_q_logit0, B_BOOT, SEEDS),
    }

    m_both = gopen & qv & gv
    y_149 = y[m_both]
    cids_149 = cids[m_both]
    p1_149 = p1[m_both]
    ql_149 = ql[m_both]
    gl_149 = gl[m_both]
    common_149 = {
        "n_rows": int(m_both.sum()),
        "n_clusters": int(len(np.unique(cids_149))),
        "n_pos": int((y_149 == 1).sum()),
        "n_neg": int((y_149 == 0).sum()),
        "metrics": {
            "C1_at_0.5": {
                "TP": int(((p1_149 > 0.5) & (y_149 == 1)).sum()),
                "FP": int(((p1_149 > 0.5) & (y_149 == 0)).sum()),
                "TN": int(((p1_149 <= 0.5) & (y_149 == 0)).sum()),
                "FN": int(((p1_149 <= 0.5) & (y_149 == 1)).sum()),
                "macro_f1": round(float(f1_score(y_149, (p1_149 > 0.5).astype(int), average="macro")), 6),
                "roc_auc": round(float(roc_auc_score(y_149, p1_149)), 6),
            },
            "Qwen_logit_gt_0": {
                "TP": int(((ql_149 > 0.0) & (y_149 == 1)).sum()),
                "FP": int(((ql_149 > 0.0) & (y_149 == 0)).sum()),
                "TN": int(((ql_149 <= 0.0) & (y_149 == 0)).sum()),
                "FN": int(((ql_149 <= 0.0) & (y_149 == 1)).sum()),
                "macro_f1": round(float(f1_score(y_149, (ql_149 > 0.0).astype(int), average="macro")), 6),
                "roc_auc": round(float(roc_auc_score(y_149, ql_149)), 6),
            },
            "Gemma_logit_gt_0": {
                "TP": int(((gl_149 > 0.0) & (y_149 == 1)).sum()),
                "FP": int(((gl_149 > 0.0) & (y_149 == 0)).sum()),
                "TN": int(((gl_149 <= 0.0) & (y_149 == 0)).sum()),
                "FN": int(((gl_149 <= 0.0) & (y_149 == 1)).sum()),
                "macro_f1": round(float(f1_score(y_149, (gl_149 > 0.0).astype(int), average="macro")), 6),
                "roc_auc": round(float(roc_auc_score(y_149, gl_149)), 6),
            },
        },
        "auc_bootstrap_B5000_3seeds": {
            "Qwen_minus_C1": cluster_bootstrap_auc_149(y_149, cids_149, p1_149, ql_149, B_BOOT, SEEDS),
            "Gemma_minus_C1": cluster_bootstrap_auc_149(y_149, cids_149, p1_149, gl_149, B_BOOT, SEEDS),
            "Qwen_minus_Gemma": cluster_bootstrap_auc_149(y_149, cids_149, gl_149, ql_149, B_BOOT, SEEDS),
        },
    }

    # 6. Auxiliary Disk Reconciliations
    with open(C1_DIR / "c1_2_results_session_1_strict_m2b_m3.json", encoding="utf-8") as f:
        s1 = json.load(f)
    with open(C1_DIR / "c1_2_results_session_2_ablations_weak.json", encoding="utf-8") as f:
        s2 = json.load(f)
    with open(C1_DIR / "c1_2_results_session_3_track_b_lolo_drift.json", encoding="utf-8") as f:
        s3 = json.load(f)
    with open(C2_DIR / "c3_tier1_xlmr_xai_results.json", encoding="utf-8") as f:
        t1_xai = json.load(f)
    with open(AUD_DIR / "audit_report_v2_5.json", encoding="utf-8") as f:
        aud = json.load(f)

    def _s1_row(d):
        tf = d["test_full_canonical"]
        mk = d.get("masked_8llm_zeroshot", {})
        uh = d.get("unseen_8llm_ham_fpr", {})
        nu = d.get("primary_naturally_urlless_phish", {})
        va = d.get("val_cal_c1_audit", {})
        return {
            "val_cal_thr_prob_empirical": va.get("threshold_info", {}).get("thr_prob_empirical"),
            "test_at_0.5": {
                "macro_f1": tf.get("macro_f1"),
                "tp_p": tf.get("tp_p"),
                "fp_n": tf.get("fp_n"),
                "fpr": tf.get("fpr_at_05"),
                "rec": tf.get("phish_rec"),
                "roc_auc": tf.get("roc_auc"),
                "pr_auc": tf.get("pr_auc"),
            },
            "test_at_val_fpr1": {
                "macro_f1": tf.get("macro_f1_at_val_fpr1"),
                "tp_p": tf.get("tp_p_at_val_fpr1"),
                "fp_n": tf.get("fp_n_at_val_fpr1"),
                "fpr": tf.get("fpr_at_val_fpr1"),
                "rec": tf.get("rec_at_val_fpr1"),
            },
            "naturally_urlless_651_at_val_fpr1": nu,
            "unseen_8llm_ham_11202": uh,
            "masked_8llm_zeroshot_25252": {
                "roc_auc": mk.get("roc_auc"),
                "pr_auc": mk.get("pr_auc"),
                "oracle_rec_at_1pct": mk.get("oracle_recall_at_fpr1pct"),
                "at_val_fpr1_rec": mk.get("rec_at_val_fpr1"),
                "at_val_fpr1_fpr": mk.get("fpr_at_val_fpr1"),
                "at_val_fpr1_macro_f1": mk.get("macro_f1_at_val_fpr1"),
                "tp_p_at_val_fpr1": mk.get("tp_p_at_val_fpr1"),
                "fp_n_at_val_fpr1": mk.get("fp_n_at_val_fpr1"),
            },
        }

    stage1_reconciled = {
        "M1_TextOnly_CE": _s1_row(s2["M1_TextOnly_CE"]),
        "M2_TextTab_SingleView_CE": _s1_row(s2["M2_TextTab_SingleView_CE"]),
        "M2b_DualView_AugOnly_CE": _s1_row(s1["M2b_DualView_AugOnly_CE"]),
        "M3_Full_C1_Invariant": _s1_row(s1["M3_Full_C1_Invariant"]),
        "M3_TrackA_WithWeak8LLM": _s1_row(s2["M3_TrackA_WithWeak8LLM"]),
        "M3_vs_M2b_bootstrap": s1["M3_vs_M2b_Paired_Cluster_Bootstrap"],
    }

    aux_reconciled = {
        "anti_pluto_llm_refusals": aud["dropped_breakdown"]["anti_pluto_llm"],
        "track_b_row_accounting": {
            "raw_loaded": aud["raw_loaded_breakdown"]["phishfuzzer"],
            "dropped": aud["dropped_breakdown"]["phishfuzzer"],
            "post_dedup_exact": aud["exact_overlap_post_v2_5"]["phishfuzzer"]["phishfuzzer"],
            "test_role_breakdown": aud["track_b_role_breakdown"]["test"],
            "seed_only_n": s3["TrackB_3Class_Standard"]["seed_only"]["n"],
            "rephrased_only_n": s3["TrackB_3Class_Standard"]["rephrased_only"]["n"],
            "intact_templates": s3["TrackB_3Class_Standard"]["template_reliability"]["n_templates"],
            "explanation": "471 intact 7-row templates (3297 rows) + 8 templates whose seed was deduped leaving 6 rephrased variants each (48 rows) = 3345 rows across 380 clusters.",
        },
        "temporal_shift_4021": {
            "composition": "modern_bec_2llm + phishfuzzer_private_manual (0% public seeds, compound domain+generator+temporal shift)",
            "canonical": s3["Legacy_to_StrictZeroLegacy_Shift"]["canonical"],
            "url_dropped": s3["Legacy_to_StrictZeroLegacy_Shift"]["url_dropped"],
        },
        "tier1_xai_hardware": {
            "gpu": t1_xai["gpu"],
            "avg_xai_ms_per_email": t1_xai["all_evaluated"]["avg_xai_ms_per_email"],
            "p95_xai_ms_per_email": t1_xai["all_evaluated"]["p95_xai_ms_per_email"],
            "comp_top_raw": t1_xai["all_evaluated"]["comprehensiveness_top"],
            "comp_rand_raw": t1_xai["all_evaluated"]["comprehensiveness_rand"],
            "comp_ratio_vs_rand": t1_xai["all_evaluated"]["comp_ratio_vs_rand"],
            "causal_gain_comp": t1_xai["all_evaluated"]["causal_gain_comp"],
            "ci95": t1_xai["all_evaluated"]["causal_gain_ci95_cluster_boot"],
        },
    }

    # 7. 5 Concrete Negative Case Studies (no email text)
    # Must include 132838 (q_only) + top 4 both-valid y==0 where p1 > 0.5, q_logit <= -12, g_logit <= -18
    case_ids = [132838]
    m_cand = gopen & qv & gv & (y == 0) & (p1 > 0.5) & (ql <= -12.0) & (gl <= -18.0)
    cand_df = qf[m_cand].sort_values("prob_phish_cal", ascending=False)
    for rid in cand_df["row_id"].tolist():
        if rid not in case_ids:
            case_ids.append(int(rid))
        if len(case_ids) == 5:
            break
    case_studies = []
    for rid in case_ids:
        rq = qf[qf["row_id"] == rid].iloc[0]
        rg = gf[gf["row_id"] == rid].iloc[0]
        ql_v = float(rq["s2_logit_diff"]) if int(rq["s2_valid"]) == 1 else None
        gl_v = float(rg["s2_logit_diff"]) if int(rg["s2_valid"]) == 1 else None
        case_studies.append({
            "row_id": int(rid),
            "cluster_group_id": str(rq["cluster_group_id"]),
            "dataset": str(rq["dataset"]),
            "source": str(rq["source"]),
            "sub_corpus": str(rq["sub_corpus"]),
            "y": int(rq["label"]),
            "p1_cal": round(float(rq["prob_phish_cal"]), 6),
            "q_valid": int(rq["s2_valid"]),
            "q_logit_diff": ql_v,
            "q_p2_platt": round(float(sigmoid(q_platt_a * ql_v + q_platt_b)), 6) if ql_v is not None else None,
            "q_locked_pred": int(float(rq["final_score_qwen"]) > tau_sys),
            "g_valid": int(rg["s2_valid"]),
            "g_logit_diff": gl_v,
            "g_p2_platt": round(float(sigmoid(g_platt_a * gl_v + g_platt_b)), 6) if gl_v is not None else None,
            "g_locked_pred": int(float(rg["final_score_gemma"]) > tau_sys),
            "decoupled_logit0_pred": 0,
        })

    # 8. Val-side decoupled feasibility note (val_c2_thr)
    vt = pd.read_parquet(R4D_DIR / "qwen_final_val_thr_preds.parquet")
    vc = pd.read_parquet(R4D_DIR / "qwen_full_val_s2_cache.parquet")
    vo = vt[vt["gate_open"] == 1].merge(vc[["row_id", "llm_logit_diff"]], on="row_id", how="left")
    vo_val = vo[vo["s2_valid"] == 1]
    vo_neg = vo_val[vo_val["label"] == 0]
    vo_pos = vo_val[vo_val["label"] == 1]
    val_thr_feasibility = {
        "n_total_val_thr": int(len(vt)),
        "n_open": int(len(vo)),
        "n_open_valid": int(len(vo_val)),
        "n_open_fallback": int((vo["s2_valid"] == 0).sum()),
        "open_valid_y1_rows": int(len(vo_pos)),
        "open_valid_y1_clusters": int(vo_pos["cluster_group_id"].nunique()),
        "open_valid_y0_rows": int(len(vo_neg)),
        "open_valid_y0_clusters": int(vo_neg["cluster_group_id"].nunique()),
        "open_valid_y0_with_logit_gt_0": int((vo_neg["llm_logit_diff"] > 0).sum()),
        "open_valid_y0_with_logit_le_0": int((vo_neg["llm_logit_diff"] <= 0).sum()),
        "open_valid_y0_logit_le_0_clusters": int(vo_neg.loc[vo_neg["llm_logit_diff"] <= 0, "cluster_group_id"].nunique()),
        "note": "With only 16 valid open rows (5 pos, 11 neg across 7 neg clusters; all 6 logit<=0 neg rows fall into just 2 clusters), val_c2_thr lacks statistical resolution to independently tune tau_open via Cluster-CP95 without collapsing.",
    }

    # 9. Export Reviewer-Exact 11-column Verification CSV (zero email text)
    csv_df = pd.DataFrame({
        "row_id": qf["row_id"].astype(int),
        "y": y,
        "gate_open": qf["gate_open"].astype(int),
        "c1_sys": pred_c1_081,
        "c1_half": (p1 > 0.5).astype(int),
        "q_valid": qf["s2_valid"].astype(int),
        "q_locked": pred_q_locked,
        "g_valid": gf["s2_valid"].astype(int),
        "g_locked": pred_g_locked,
        "q_logit": np.where(qv & gopen, np.round(ql, 6).astype(str), ""),
        "g_logit": np.where(gv & gopen, np.round(gl, 6).astype(str), ""),
    })
    csv_df.to_csv(OUT_CSV, index=False)

    out = {
        "schema_version": "phase2c_paper1_master_verified_v1",
        "gpu_used_local": False,
        "runtime_sec": round(time.time() - T0, 3),
        "thresholds": {"tau_sys": tau_sys, "tau_c1": tau_c1},
        "test_policies_18575": policies,
        "platt_cutpoint_proof": platt_proof,
        "common_open_149": common_149,
        "bootstrap_B5000_3seeds": boot_pairs,
        "unseen_3slice_floor_audit": unseen_audit,
        "stage1_reconciled": stage1_reconciled,
        "auxiliary_reconciled": aux_reconciled,
        "case_studies_5_negative": case_studies,
        "val_c2_thr_decoupled_feasibility": val_thr_feasibility,
        "verification_csv_path": str(OUT_CSV),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"[PHASE 2C OK] runtime={out['runtime_sec']}s | csv_rows={len(csv_df)} | out={OUT_JSON}")


if __name__ == "__main__":
    main()
