"""
Phase 2B — Local CPU-Only (0 CU, CUDA_VISIBLE_DEVICES="") Reviewer #2 Diagnostic Suite.
Computes EVERY control decomposition, exact row-ID disagreement table, empirical min/max logit & p2 bound,
149-row open test exact CM + paired cluster bootstrap CI on ROC-AUC, fallback failure breakdown,
C5 clean-vs-adv S2 audit & unique FN_open clusters, C3 signed directional counterfactual shift,
tab16 exact max_abs_diff audit, and historical 135 vs 140 FP reconciliation directly from saved disk artifacts.
"""
import json
import math
import os
import re
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

T0 = time.time()
SEED = 42
BASE = Path(r"C:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat")
C2_DIR = BASE / "c2_c3_final_on_c1"
P0_DIR = C2_DIR / "round4d_phase0_audit"
R4D_DIR = C2_DIR / "round4d_a100_outputs" / "r4d_outputs"
P2_DIR = C2_DIR / "round4d_phase2_final"
P2_DIR.mkdir(parents=True, exist_ok=True)

OUT_JSON = P2_DIR / "phase2b_reviewer_diagnostics_verified.json"


def sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60))), np.exp(np.clip(x, -60, 60)) / (1.0 + np.exp(np.clip(x, -60, 60))))


def logit_fn(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    return np.log(p / (1.0 - p))


def cm_metrics(y_true, pred, urlless_mask=None):
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(pred, dtype=int)
    tp = int(((y == 1) & (p == 1)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    tn = int(((y == 0) & (p == 0)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    n_pos = tp + fn
    n_neg = fp + tn
    out = {
        "n": int(len(y)),
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "total_errors": fp + fn,
        "fpr": round(fp / n_neg, 6) if n_neg else None,
        "recall": round(tp / n_pos, 6) if n_pos else None,
        "macro_f1": round(float(f1_score(y, p, average="macro", zero_division=0)), 6) if (n_pos and n_neg) else None,
    }
    if urlless_mask is not None:
        m = (y == 1) & np.asarray(urlless_mask, dtype=bool)
        u_tp = int((p[m] == 1).sum())
        u_n = int(m.sum())
        out["urlless_tp"] = u_tp
        out["urlless_n"] = u_n
        out["urlless_rec"] = round(u_tp / u_n, 6) if u_n else None
    return out


def disagree_audit(row_ids, y_true, gate_open, s2_valid, pred_a, pred_b):
    """Exact row-ID disagreement breakdown between pred_a (reference) and pred_b (candidate)."""
    pa = np.asarray(pred_a, dtype=int)
    pb = np.asarray(pred_b, dtype=int)
    y = np.asarray(y_true, dtype=int)
    g = np.asarray(gate_open, dtype=bool)
    v = np.asarray(s2_valid, dtype=bool)
    diff = pa != pb
    route = np.where(~g, "closed", np.where(v, "open_valid", "open_fallback"))
    by_route_label = {}
    for rt in ("closed", "open_valid", "open_fallback"):
        for lbl in (0, 1):
            m = diff & (route == rt) & (y == lbl)
            if m.any():
                a0_b1 = int((m & (pa == 0) & (pb == 1)).sum())
                a1_b0 = int((m & (pa == 1) & (pb == 0)).sum())
                by_route_label[f"{rt}_y{lbl}"] = {
                    "n_diff": int(m.sum()),
                    "a0_to_b1": a0_b1,
                    "a1_to_b0": a1_b0,
                }
    # Beneficial vs harmful for b relative to a
    beneficial = int((diff & (pb == y)).sum())
    harmful = int((diff & (pb != y)).sum())
    return {
        "n_total": int(len(pa)),
        "n_disagree_ids": int(diff.sum()),
        "disagree_rate": round(float(diff.mean()), 6),
        "b_beneficial_vs_a": beneficial,
        "b_harmful_vs_a": harmful,
        "net_error_delta_b_minus_a": harmful - beneficial,
        "by_route_and_label": by_route_label,
        "sample_disagree_row_ids": [int(x) for x in np.asarray(row_ids)[diff][:20]],
    }


def paired_cluster_bootstrap_metrics(y, clusters, pred_a, pred_b, B=1000, seed=42):
    """Returns exact obs_diff + bootstrap mean_diff, 95% CI, and centered two-sided p."""
    y = np.asarray(y, dtype=int)
    pa = np.asarray(pred_a, dtype=int)
    pb = np.asarray(pred_b, dtype=int)
    cl = np.asarray(clusters)

    def _stats(yi, pai, pbi):
        pos = yi == 1
        neg = yi == 0
        rec_a, rec_b = pai[pos].mean(), pbi[pos].mean()
        fpr_a, fpr_b = pai[neg].mean(), pbi[neg].mean()
        f1_a = f1_score(yi, pai, average="macro", zero_division=0)
        f1_b = f1_score(yi, pbi, average="macro", zero_division=0)
        return rec_b - rec_a, fpr_b - fpr_a, f1_b - f1_a

    obs = _stats(y, pa, pb)
    # Stratified cluster resampling (pos-bearing vs neg-only clusters)
    df_c = pd.DataFrame({"c": cl, "y": y, "idx": np.arange(len(y))})
    cl_has_pos = df_c.groupby("c")["y"].max()
    pos_cl = cl_has_pos[cl_has_pos == 1].index.to_numpy()
    neg_cl = cl_has_pos[cl_has_pos == 0].index.to_numpy()
    cl_to_idx = df_c.groupby("c")["idx"].apply(np.asarray).to_dict()

    rng = np.random.default_rng(seed)
    diffs = np.zeros((B, 3), dtype=np.float64)
    for b in range(B):
        s_pos = rng.choice(pos_cl, size=len(pos_cl), replace=True)
        s_neg = rng.choice(neg_cl, size=len(neg_cl), replace=True)
        idx_b = np.concatenate([cl_to_idx[c] for c in np.concatenate([s_pos, s_neg])])
        diffs[b] = _stats(y[idx_b], pa[idx_b], pb[idx_b])

    out = {}
    for j, name in enumerate(("delta_recall", "delta_fpr", "delta_macro_f1")):
        d = diffs[:, j]
        obs_v = float(obs[j])
        centered = d - d.mean()
        p_val = float((np.sum(np.abs(centered) >= abs(obs_v)) + 1) / (B + 1))
        out[name] = {
            "obs_diff": round(obs_v, 6),
            "boot_mean_diff": round(float(d.mean()), 6),
            "ci95": [round(float(np.percentile(d, 2.5)), 6), round(float(np.percentile(d, 97.5)), 6)],
            "two_sided_centered_boot_p": round(p_val, 5),
            "n_boot": B,
        }
    return out


def paired_cluster_bootstrap_auc(y, clusters, s_a, s_b, B=1000, seed=42):
    y = np.asarray(y, dtype=int)
    sa = np.asarray(s_a, dtype=np.float64)
    sb = np.asarray(s_b, dtype=np.float64)
    cl = np.asarray(clusters)
    obs = float(roc_auc_score(y, sb) - roc_auc_score(y, sa))
    df_c = pd.DataFrame({"c": cl, "y": y, "idx": np.arange(len(y))})
    cl_has_pos = df_c.groupby("c")["y"].max()
    pos_cl = cl_has_pos[cl_has_pos == 1].index.to_numpy()
    neg_cl = cl_has_pos[cl_has_pos == 0].index.to_numpy()
    cl_to_idx = df_c.groupby("c")["idx"].apply(np.asarray).to_dict()
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(B):
        s_pos = rng.choice(pos_cl, size=len(pos_cl), replace=True)
        s_neg = rng.choice(neg_cl, size=len(neg_cl), replace=True)
        idx_b = np.concatenate([cl_to_idx[c] for c in np.concatenate([s_pos, s_neg])])
        yb = y[idx_b]
        if yb.min() == yb.max():
            continue
        diffs.append(float(roc_auc_score(yb, sb[idx_b]) - roc_auc_score(yb, sa[idx_b])))
    d = np.asarray(diffs, dtype=np.float64)
    centered = d - d.mean()
    p_val = float((np.sum(np.abs(centered) >= abs(obs)) + 1) / (len(d) + 1))
    return {
        "auc_a": round(float(roc_auc_score(y, sa)), 5),
        "auc_b": round(float(roc_auc_score(y, sb)), 5),
        "obs_diff_b_minus_a": round(obs, 5),
        "boot_mean_diff": round(float(d.mean()), 5),
        "ci95": [round(float(np.percentile(d, 2.5)), 5), round(float(np.percentile(d, 97.5)), 5)],
        "two_sided_centered_boot_p": round(p_val, 5),
        "n_valid_boot": int(len(d)),
        "n_unique_clusters": int(len(cl_to_idx)),
    }


def main():
    cfg = json.loads((R4D_DIR / "locked_system_config.json").read_text(encoding="utf-8"))
    thr_m = json.loads((R4D_DIR / "locked_threshold_manifest.json").read_text(encoding="utf-8"))
    p1_sum = json.loads((R4D_DIR / "phase1_summary.json").read_text(encoding="utf-8"))
    split_m = json.loads((P0_DIR / "val_c2_split_manifest.json").read_text(encoding="utf-8"))

    tau_c1 = float(thr_m["stage1_c1_only_cluster_cp95"]["thr"])
    tau_sys = float(thr_m["qwen_cascade_cluster_cp95"]["thr"])
    a_q, b_q = float(cfg["qwen_stage2"]["platt_a"]), float(cfg["qwen_stage2"]["platt_b"])
    a_g, b_g = float(p1_sum["step_1e_b2_gemma4"]["platt_a"]), float(p1_sum["step_1e_b2_gemma4"]["platt_b"])

    q_te = pd.read_parquet(R4D_DIR / "qwen_final_test_preds.parquet")
    g_te = pd.read_parquet(R4D_DIR / "gemma_final_test_preds.parquet")
    q_un = pd.read_parquet(R4D_DIR / "qwen_final_unseen_preds.parquet")
    g_un = pd.read_parquet(R4D_DIR / "gemma_final_unseen_preds.parquet")
    q_vt = pd.read_parquet(R4D_DIR / "qwen_final_val_thr_preds.parquet")
    q_vc = pd.read_parquet(R4D_DIR / "qwen_full_val_s2_cache.parquet")
    c5 = pd.read_parquet(R4D_DIR / "c5_round4d_e2e_900_obs.parquet")
    cf = pd.read_parquet(R4D_DIR / "gemma_c3_counterfactual_pairs.parquet")

    assert np.array_equal(q_te["row_id"].to_numpy(), g_te["row_id"].to_numpy())
    assert np.array_equal(q_un["row_id"].to_numpy(), g_un["row_id"].to_numpy())

    report = {
        "schema_version": "round4d_phase2b_reviewer_diagnostics_v1",
        "gpu_used_local": False,
        "thresholds": {"tau_c1_cluster_cp95": tau_c1, "tau_sys_cluster_cp95": tau_sys},
        "platt_params": {"qwen": {"a": a_q, "b": b_q}, "gemma4": {"a": a_g, "b": b_g}},
    }

    # =========================================================================
    # 1. FOUR-WAY CONTROL DECOMPOSITION & EXACT ROW-ID DISAGREEMENTS
    # =========================================================================
    def _analyze_split(name, df_q, df_g, score_col_q, score_col_g, urlless_col=None):
        y = df_q["label"].to_numpy(dtype=int)
        rids = df_q["row_id"].to_numpy()
        p1 = df_q["prob_phish_cal"].to_numpy(dtype=np.float64)
        g_open = df_q["gate_open"].to_numpy(dtype=int) == 1
        vq = df_q["s2_valid"].to_numpy(dtype=int) == 1
        ul = (df_q[urlless_col].to_numpy(dtype=int) == 1) if urlless_col else None

        p_c1_072 = (p1 > tau_c1).astype(int)
        p_c1_081 = (p1 > tau_sys).astype(int)
        p_rule_a = np.where(g_open, 1, p_c1_081)
        p_rule_b_q = np.where(g_open & vq, 1, p_c1_081)
        p_qwen = (df_q[score_col_q].to_numpy(dtype=np.float64) > tau_sys).astype(int)

        res = {
            "n_rows": int(len(y)),
            "n_gate_open": int(g_open.sum()),
            "esc_rate": round(float(g_open.mean()), 6),
            "metrics": {
                "C1_at_0.072410": cm_metrics(y, p_c1_072, ul),
                "C1_at_0.080839": cm_metrics(y, p_c1_081, ul),
                "RuleA_AlwaysPhishWhenOpen_at_0.080839": cm_metrics(y, p_rule_a, ul),
                "RuleB_AlwaysPhishWhenOpenValid_QwenMask": cm_metrics(y, p_rule_b_q, ul),
                "Qwen_Locked_at_0.080839": cm_metrics(y, p_qwen, ul),
            },
            "disagreements": {
                "C1_0.080839_vs_C1_0.072410_threshold_shift_only": disagree_audit(rids, y, g_open, vq, p_c1_072, p_c1_081),
                "Qwen_Locked_vs_C1_0.080839": disagree_audit(rids, y, g_open, vq, p_c1_081, p_qwen),
                "Qwen_Locked_vs_C1_0.072410": disagree_audit(rids, y, g_open, vq, p_c1_072, p_qwen),
                "Qwen_Locked_vs_RuleA_AlwaysPhishWhenOpen": disagree_audit(rids, y, g_open, vq, p_rule_a, p_qwen),
                "Qwen_Locked_vs_RuleB_AlwaysPhishWhenOpenValid": disagree_audit(rids, y, g_open, vq, p_rule_b_q, p_qwen),
            },
        }
        # Empirical min/max logit & p2 on valid open rows
        m_ov_q = g_open & vq
        if "s2_logit_diff" in df_q.columns and m_ov_q.any():
            lq = df_q.loc[m_ov_q, "s2_logit_diff"].to_numpy(dtype=np.float64)
            p2q = df_q.loc[m_ov_q, score_col_q].to_numpy(dtype=np.float64)
            res["qwen_open_valid_empirical_bounds"] = {
                "n_open_valid": int(m_ov_q.sum()),
                "n_open_fallback": int((g_open & ~vq).sum()),
                "min_logit_diff": round(float(np.min(lq)), 5),
                "max_logit_diff": round(float(np.max(lq)), 5),
                "min_p2": round(float(np.min(p2q)), 6),
                "max_p2": round(float(np.max(p2q)), 6),
                "n_p2_le_tau_sys": int((p2q <= tau_sys).sum()),
            }
        elif m_ov_q.any():
            p2q = df_q.loc[m_ov_q, score_col_q].to_numpy(dtype=np.float64)
            res["qwen_open_valid_empirical_bounds"] = {
                "n_open_valid": int(m_ov_q.sum()),
                "n_open_fallback": int((g_open & ~vq).sum()),
                "min_p2": round(float(np.min(p2q)), 6),
                "max_p2": round(float(np.max(p2q)), 6),
                "n_p2_le_tau_sys": int((p2q <= tau_sys).sum()),
            }

        if df_g is not None:
            vg = df_g["s2_valid"].to_numpy(dtype=int) == 1
            p_rule_b_g = np.where(g_open & vg, 1, p_c1_081)
            p_gem = (df_g[score_col_g].to_numpy(dtype=np.float64) > tau_sys).astype(int)
            res["metrics"]["RuleB_AlwaysPhishWhenOpenValid_GemmaMask"] = cm_metrics(y, p_rule_b_g, ul)
            res["metrics"]["Gemma4_Locked_at_0.080839"] = cm_metrics(y, p_gem, ul)
            res["disagreements"]["Gemma4_Locked_vs_C1_0.080839"] = disagree_audit(rids, y, g_open, vg, p_c1_081, p_gem)
            res["disagreements"]["Gemma4_Locked_vs_RuleA_AlwaysPhishWhenOpen"] = disagree_audit(rids, y, g_open, vg, p_rule_a, p_gem)
            res["disagreements"]["Gemma4_Locked_vs_RuleB_AlwaysPhishWhenOpenValid"] = disagree_audit(rids, y, g_open, vg, p_rule_b_g, p_gem)
            res["disagreements"]["Gemma4_Locked_vs_Qwen_Locked"] = disagree_audit(rids, y, g_open, vg, p_qwen, p_gem)
            m_ov_g = g_open & vg
            lg = df_g.loc[m_ov_g, "s2_logit_diff"].to_numpy(dtype=np.float64)
            p2g = df_g.loc[m_ov_g, score_col_g].to_numpy(dtype=np.float64)
            res["gemma4_open_valid_empirical_bounds"] = {
                "n_open_valid": int(m_ov_g.sum()),
                "n_open_fallback": int((g_open & ~vg).sum()),
                "min_logit_diff": round(float(np.min(lg)), 5),
                "max_logit_diff": round(float(np.max(lg)), 5),
                "min_p2": round(float(np.min(p2g)), 6),
                "max_p2": round(float(np.max(p2g)), 6),
                "n_p2_le_tau_sys": int((p2g <= tau_sys).sum()),
            }
        return res

    # Also compute val_c2_dev empirical bounds from q_vc
    dev_cl = set(split_m["dev_cluster_ids"])
    val_df = pd.read_parquet(BASE / "c1_outputs" / "c1_track_a_val_c2_tune_preds_for_c2.parquet")
    p0_scores = np.load(P0_DIR / "phase0_dev_gate_scores.npz")
    val_g4_dev = p0_scores["val_g4_full"] if "val_g4_full" in p0_scores.files else None
    print("[NPZ keys]", p0_scores.files)

    report["four_way_decomposition"] = {
        "val_c2_thr": _analyze_split("val_c2_thr", q_vt, None, "final_score_qwen", None),
        "test": _analyze_split("test", q_te, g_te, "final_score_qwen", "final_score_gemma", urlless_col="is_truly_url_less"),
        "unseen_8llm_ham": _analyze_split("unseen_8llm_ham", q_un, g_un, "final_score_qwen", "final_score_gemma"),
    }

    # Exact val_c2_thr logit bounds by joining q_vt with q_vc
    m_vt = q_vt.merge(q_vc[["row_id", "llm_logit_diff"]], on="row_id", how="left")
    m_vt_ov = (m_vt["gate_open"] == 1) & (m_vt["s2_valid"] == 1)
    report["four_way_decomposition"]["val_c2_thr"]["qwen_open_valid_empirical_bounds"]["min_logit_diff"] = round(float(m_vt.loc[m_vt_ov, "llm_logit_diff"].min()), 5)
    report["four_way_decomposition"]["val_c2_thr"]["qwen_open_valid_empirical_bounds"]["max_logit_diff"] = round(float(m_vt.loc[m_vt_ov, "llm_logit_diff"].max()), 5)

    # =========================================================================
    # 2. EXACT POINT-ESTIMATE vs BOOTSTRAP DIFFS ON TEST (18,575)
    # =========================================================================
    y_t = q_te["label"].to_numpy(dtype=int)
    cl_t = q_te["cluster_group_id"].to_numpy()
    p1_t = q_te["prob_phish_cal"].to_numpy(dtype=np.float64)
    p_c1_072 = (p1_t > tau_c1).astype(int)
    p_c1_081 = (p1_t > tau_sys).astype(int)
    p_qwen_t = (q_te["final_score_qwen"].to_numpy(dtype=np.float64) > tau_sys).astype(int)
    p_gem_t = (g_te["final_score_gemma"].to_numpy(dtype=np.float64) > tau_sys).astype(int)
    p_rule_a_t = np.where(q_te["gate_open"].to_numpy() == 1, 1, p_c1_081)

    report["test_obs_vs_bootstrap_diffs_B1000"] = {
        "Qwen_Locked_minus_C1_at_0.072410": paired_cluster_bootstrap_metrics(y_t, cl_t, p_c1_072, p_qwen_t, B=1000, seed=SEED),
        "Gemma4_Locked_minus_C1_at_0.072410": paired_cluster_bootstrap_metrics(y_t, cl_t, p_c1_072, p_gem_t, B=1000, seed=SEED),
        "Qwen_Locked_minus_C1_at_0.080839_same_thr": paired_cluster_bootstrap_metrics(y_t, cl_t, p_c1_081, p_qwen_t, B=1000, seed=SEED),
        "RuleA_AlwaysPhishWhenOpen_minus_C1_at_0.080839": paired_cluster_bootstrap_metrics(y_t, cl_t, p_c1_081, p_rule_a_t, B=1000, seed=SEED),
        "Gemma4_Locked_minus_Qwen_Locked": paired_cluster_bootstrap_metrics(y_t, cl_t, p_qwen_t, p_gem_t, B=1000, seed=SEED),
    }

    # =========================================================================
    # 3. 149 COMMON VALID OPEN TEST ROWS: EXACT CM + PAIRED CLUSTER BOOTSTRAP AUC + FALLBACK CAUSES
    # =========================================================================
    m_149 = (q_te["gate_open"] == 1) & (q_te["s2_valid"] == 1) & (g_te["s2_valid"] == 1)
    y_149 = q_te.loc[m_149, "label"].to_numpy(dtype=int)
    cl_149 = q_te.loc[m_149, "cluster_group_id"].to_numpy()
    s_c1_149 = q_te.loc[m_149, "prob_phish_cal"].to_numpy(dtype=np.float64)
    s_q_149 = q_te.loc[m_149, "s2_logit_diff"].to_numpy(dtype=np.float64)
    s_g_149 = g_te.loc[m_149, "s2_logit_diff"].to_numpy(dtype=np.float64)

    # Fallback failure reasons on 13 Qwen open test rows from raw stage2 caches
    s2_te_old = pd.read_parquet(C2_DIR / "qwen3_5_9b" / "c2_stage2_test_preds_qwen3_5_9b.parquet")
    s2_te_del = pd.read_parquet(C2_DIR / "c2_v2_ood_fusion" / "c2_stage2_test_ood_delta_qwen3_5_9b.parquet")
    s2_te_new = pd.read_parquet(R4D_DIR / "qwen_backfill_test_new.parquet")
    s2_all_te = pd.concat([s2_te_old, s2_te_del, s2_te_new], ignore_index=True).drop_duplicates(subset=["row_id"], keep="last")
    fb_q_ids = q_te.loc[(q_te["gate_open"] == 1) & (q_te["s2_valid"] == 0), "row_id"].to_numpy()
    fb_q_rows = s2_all_te[s2_all_te["row_id"].isin(fb_q_ids)]
    q_fb_reasons = []
    for _, r in fb_q_rows.iterrows():
        q_fb_reasons.append(
            {
                "row_id": int(r["row_id"]),
                "llm_ran": int(r["llm_ran"]) if pd.notna(r.get("llm_ran")) else None,
                "llm_json_ok": int(r["llm_json_ok"]) if pd.notna(r.get("llm_json_ok")) else None,
                "llm_logit_hit": int(r["llm_logit_hit"]) if pd.notna(r.get("llm_logit_hit")) else None,
                "llm_refusal": int(r["llm_refusal"]) if pd.notna(r.get("llm_refusal")) else None,
                "llm_logit_isfinite": bool(np.isfinite(r["llm_logit_diff"])) if pd.notna(r.get("llm_logit_diff")) else False,
                "llm_status": str(r.get("llm_status", "")),
            }
        )
    fb_g_ids = g_te.loc[(g_te["gate_open"] == 1) & (g_te["s2_valid"] == 0), "row_id"].to_numpy()
    fb_g_info = g_te[g_te["row_id"].isin(fb_g_ids)][["row_id", "label", "prob_phish_cal", "s2_ran", "s2_valid", "s2_logit_diff", "s2_spans_json"]].to_dict(orient="records")

    report["open_149_and_fallback_audit"] = {
        "n_common_valid": int(m_149.sum()),
        "n_unique_clusters_in_149": int(pd.Series(cl_149).nunique()),
        "n_pos": int((y_149 == 1).sum()),
        "n_neg": int((y_149 == 0).sum()),
        "exact_cm_raw": {
            "C1_prob_gt_0.5": cm_metrics(y_149, (s_c1_149 > 0.5).astype(int)),
            "Qwen_raw_logit_gt_0": cm_metrics(y_149, (s_q_149 > 0.0).astype(int)),
            "Gemma4_raw_logit_gt_0": cm_metrics(y_149, (s_g_149 > 0.0).astype(int)),
        },
        "paired_cluster_bootstrap_roc_auc_B1000": {
            "Qwen_minus_C1": paired_cluster_bootstrap_auc(y_149, cl_149, s_c1_149, s_q_149, B=1000, seed=SEED),
            "Gemma4_minus_C1": paired_cluster_bootstrap_auc(y_149, cl_149, s_c1_149, s_g_149, B=1000, seed=SEED),
            "Qwen_minus_Gemma4": paired_cluster_bootstrap_auc(y_149, cl_149, s_g_149, s_q_149, B=1000, seed=SEED),
        },
        "qwen_13_fallback_breakdown": {
            "n_fallback": int(len(fb_q_ids)),
            "n_found_in_s2_logs": int(len(fb_q_rows)),
            "counts_by_flags": {
                "json_fail": int((fb_q_rows["llm_json_ok"] == 0).sum()) if "llm_json_ok" in fb_q_rows.columns else None,
                "logit_miss": int((fb_q_rows["llm_logit_hit"] == 0).sum()) if "llm_logit_hit" in fb_q_rows.columns else None,
                "refusal": int((fb_q_rows["llm_refusal"] == 1).sum()) if "llm_refusal" in fb_q_rows.columns else None,
                "logit_nonfinite": int((~np.isfinite(fb_q_rows["llm_logit_diff"].fillna(np.nan))).sum()),
            },
            "rows": q_fb_reasons,
        },
        "gemma4_2_fallback_breakdown": {
            "n_fallback": int(len(fb_g_ids)),
            "rows": fb_g_info,
        },
    }

    # =========================================================================
    # 4. C5 900-OBS EXACT CONTROL AUDIT & 28/45 CLEAN-VS-ADV DISAGREEMENT CHECK
    # =========================================================================
    c5_y = np.ones(len(c5), dtype=int)
    c5_p_c1_072 = c5["adv_c1_only_at_tau_c1"].to_numpy(dtype=int)
    c5_p_c1_081 = c5["adv_d1_at_tau_sys"].to_numpy(dtype=int)
    c5_g_open = c5["adv_gate_open"].to_numpy(dtype=int) == 1
    c5_v = c5["adv_s2_valid"].to_numpy(dtype=int) == 1
    c5_p_locked = c5["adv_dC_at_tau_sys"].to_numpy(dtype=int)
    c5_p_rule_a = np.where(c5_g_open, 1, c5_p_c1_081)

    c5_audit = {
        "n_obs": int(len(c5)),
        "n_unique_clusters": int(c5["cluster_group_id"].nunique()),
        "locked_vs_RuleA_all_900_disagree_ids": int((c5_p_locked != c5_p_rule_a).sum()),
        "open_rows_empirical_bounds": {
            "n_open_total": int(c5_g_open.sum()),
            "min_adv_s2_logit": round(float(c5.loc[c5_g_open, "adv_s2_logit"].min()), 5),
            "max_adv_s2_logit": round(float(c5.loc[c5_g_open, "adv_s2_logit"].max()), 5),
            "min_adv_casc_score_on_open": round(float(c5.loc[c5_g_open, "adv_casc_score"].min()), 6),
            "n_open_score_le_tau_sys": int((c5.loc[c5_g_open, "adv_casc_score"] <= tau_sys).sum()),
        },
        "fn_open_unique_clusters_across_all_3_attacks": {
            "n_fn_open_obs": int(((c5["adv_gate_open"] == 1) & (c5["adv_d1_at_tau_sys"] == 0)).sum()),
            "n_unique_clusters": int(c5.loc[(c5["adv_gate_open"] == 1) & (c5["adv_d1_at_tau_sys"] == 0), "cluster_group_id"].nunique()),
            "cluster_ids_by_cond": {
                cond: c5.loc[(c5["condition"] == cond) & (c5["adv_gate_open"] == 1) & (c5["adv_d1_at_tau_sys"] == 0), "cluster_group_id"].tolist()
                for cond in ("atk1_entropy", "atk2_ood", "atk3_dual_robust")
            },
        },
        "atk1_tp_open_45_clean_s2_audit": {},
        "per_condition_controls": {},
    }

    atk1_tp_open = c5[(c5["condition"] == "atk1_entropy") & (c5["adv_gate_open"] == 1) & (c5["adv_d1_at_tau_sys"] == 1)]
    atk1_28 = atk1_tp_open[atk1_tp_open["adv_s2_logit"] <= 0.0]
    c5_audit["atk1_tp_open_45_clean_s2_audit"] = {
        "n_tp_open": int(len(atk1_tp_open)),
        "n_raw_qwen_benign_le_0": int(len(atk1_28)),
        "among_45_n_with_clean_gate_open": int((atk1_tp_open["clean_gate_open"] == 1).sum()),
        "among_45_n_with_clean_s2_valid": int((atk1_tp_open["clean_s2_valid"] == 1).sum()),
        "among_28_n_with_clean_s2_valid": int((atk1_28["clean_s2_valid"] == 1).sum()),
        "among_28_n_with_clean_s2_logit_gt_0": int(((atk1_28["clean_s2_valid"] == 1) & (atk1_28["clean_s2_logit"] > 0)).sum()),
        "among_28_n_with_clean_s2_logit_le_0": int(((atk1_28["clean_s2_valid"] == 1) & (atk1_28["clean_s2_logit"] <= 0)).sum()),
        "adv_s2_logit_quantiles_on_28": {
            "min": round(float(atk1_28["adv_s2_logit"].min()), 4),
            "median": round(float(atk1_28["adv_s2_logit"].median()), 4),
            "max": round(float(atk1_28["adv_s2_logit"].max()), 4),
        },
    }
    for cond, g in c5.groupby("condition"):
        pc1_72 = g["adv_c1_only_at_tau_c1"].to_numpy(dtype=int)
        pc1_81 = g["adv_d1_at_tau_sys"].to_numpy(dtype=int)
        go = g["adv_gate_open"].to_numpy(dtype=int) == 1
        pl = g["adv_dC_at_tau_sys"].to_numpy(dtype=int)
        pra = np.where(go, 1, pc1_81)
        c5_audit["per_condition_controls"][cond] = {
            "n_clusters": int(len(g)),
            "n_open": int(go.sum()),
            "TP_C1_0.072410": int(pc1_72.sum()),
            "TP_C1_0.080839": int(pc1_81.sum()),
            "TP_RuleA_AlwaysPhishWhenOpen": int(pra.sum()),
            "TP_Locked_Cascade": int(pl.sum()),
            "disagree_Locked_vs_RuleA": int((pl != pra).sum()),
        }
    report["c5_deep_audit"] = c5_audit

    # =========================================================================
    # 5. C3 COUNTERFACTUAL SIGNED DIRECTIONAL SHIFT & PAIR COMPOSITION
    # =========================================================================
    cf_m = cf.merge(g_te[["row_id", "label", "sub_corpus", "s2_logit_diff"]], on="row_id", how="left")
    l_orig_inv = (logit_fn(cf_m["p_orig"]) - b_g) / a_g
    l_cit_inv = (logit_fn(cf_m["p_cited_del"]) - b_g) / a_g
    l_rnd_inv = (logit_fn(cf_m["p_rand_del"]) - b_g) / a_g
    inv_err = float(np.max(np.abs(l_orig_inv - cf_m["s2_logit_diff"].to_numpy(dtype=np.float64))))
    # Directional expected shift: if orig > 0 (phish), deletion should REDUCE logit -> expected_drop = l_orig - l_del > 0;
    # if orig <= 0 (benign), deletion of cited evidence should INCREASE logit -> expected_drop = l_del - l_orig > 0 (move toward 0/opposite)
    sign_orig = np.where(l_orig_inv > 0, 1.0, -1.0)
    dir_cit = sign_orig * (l_orig_inv - l_cit_inv)  # positive = moved AWAY from original prediction
    dir_rnd = sign_orig * (l_orig_inv - l_rnd_inv)
    signed_d_cit = l_cit_inv - l_orig_inv
    signed_d_rnd = l_rnd_inv - l_orig_inv

    # Cluster bootstrap on directional move-away-from-verdict (dir_cit - dir_rnd)
    rng_cf = np.random.default_rng(SEED)
    cl_cf = cf_m["cluster_group_id"].to_numpy()
    uniq_cl_cf = np.unique(cl_cf)
    cl_cf_map = {c: np.where(cl_cf == c)[0] for c in uniq_cl_cf}
    obs_dir_gain = float(np.mean(dir_cit - dir_rnd))
    b_dir = []
    for _ in range(1000):
        sc = rng_cf.choice(uniq_cl_cf, size=len(uniq_cl_cf), replace=True)
        ii = np.concatenate([cl_cf_map[c] for c in sc])
        b_dir.append(float(np.mean(dir_cit[ii] - dir_rnd[ii])))
    b_dir = np.asarray(b_dir)
    p_dir = float((np.sum(np.abs(b_dir - b_dir.mean()) >= abs(obs_dir_gain)) + 1) / 1001)

    m_orig_pos = l_orig_inv > 0
    m_orig_neg = ~m_orig_pos
    report["c3_counterfactual_directional_audit"] = {
        "n_pairs": int(len(cf_m)),
        "n_unique_clusters": int(len(uniq_cl_cf)),
        "selection_rule": "First 100 valid Gemma open test rows in test-index order with tot_spans>0, 100% exact substring match, total_del_len>=6, len(txt)>total_del_len+10.",
        "control_matching_actual_code": "Matched total character length (total_del_len) with uniform random start offset r_start in [0, len(txt)-total_del_len-1]; NOT position- or token-type-matched.",
        "logit_inversion_max_abs_err": round(inv_err, 6),
        "pair_label_counts": {str(k): int(v) for k, v in cf_m["label"].value_counts().to_dict().items()},
        "orig_raw_pred_counts": {"pred_phish_gt0": int(m_orig_pos.sum()), "pred_benign_le0": int(m_orig_neg.sum())},
        "signed_delta_logit_when_orig_pred_phish": {
            "n": int(m_orig_pos.sum()),
            "mean_cited_minus_orig": round(float(signed_d_cit[m_orig_pos].mean()), 4),
            "mean_rand_minus_orig": round(float(signed_d_rnd[m_orig_pos].mean()), 4),
            "frac_moved_toward_benign_cited": round(float((signed_d_cit[m_orig_pos] < 0).mean()), 4),
            "frac_moved_toward_benign_rand": round(float((signed_d_rnd[m_orig_pos] < 0).mean()), 4),
        },
        "signed_delta_logit_when_orig_pred_benign": {
            "n": int(m_orig_neg.sum()),
            "mean_cited_minus_orig": round(float(signed_d_cit[m_orig_neg].mean()), 4),
            "mean_rand_minus_orig": round(float(signed_d_rnd[m_orig_neg].mean()), 4),
            "frac_moved_toward_phish_cited": round(float((signed_d_cit[m_orig_neg] > 0).mean()), 4),
            "frac_moved_toward_phish_rand": round(float((signed_d_rnd[m_orig_neg] > 0).mean()), 4),
        },
        "directional_move_away_from_orig_verdict": {
            "mean_cited": round(float(dir_cit.mean()), 4),
            "mean_rand": round(float(dir_rnd.mean()), 4),
            "obs_gain_cited_minus_rand": round(obs_dir_gain, 4),
            "boot_mean_gain": round(float(b_dir.mean()), 4),
            "ci95": [round(float(np.percentile(b_dir, 2.5)), 4), round(float(np.percentile(b_dir, 97.5)), 4)],
            "two_sided_centered_boot_p": round(p_dir, 5),
        },
    }

    # =========================================================================
    # 6. UNSEEN EXACT DELTAS + 1,167 EXCLUDED ROWS AUDIT
    # =========================================================================
    val_cl_all = set(val_df["cluster_group_id"])
    test_cl_all = set(q_te["cluster_group_id"])
    un_cl = q_un["cluster_group_id"]
    m_in_vt = un_cl.isin(val_cl_all | test_cl_all).to_numpy()
    m_disj_vt = ~m_in_vt
    p_c1_un = (q_un["prob_phish_cal"].to_numpy(dtype=np.float64) > tau_c1).astype(int)
    p_q_un = (q_un["final_score_qwen"].to_numpy(dtype=np.float64) > tau_sys).astype(int)
    report["unseen_exact_delta_audit"] = {
        "n_all": int(len(q_un)),
        "n_excluded_val_or_test_cluster_overlap": int(m_in_vt.sum()),
        "n_strict_disjoint": int(m_disj_vt.sum()),
        "C1_all_fpr": round(float(p_c1_un.mean()), 6),
        "C1_strict_disjoint_fpr": round(float(p_c1_un[m_disj_vt].mean()), 6),
        "C1_delta_pp": round(float((p_c1_un[m_disj_vt].mean() - p_c1_un.mean()) * 100.0), 5),
        "C1_excluded_1167_fp": int(p_c1_un[m_in_vt].sum()),
        "C1_excluded_1167_fpr": round(float(p_c1_un[m_in_vt].mean()), 6),
        "Qwen_all_fpr": round(float(p_q_un.mean()), 6),
        "Qwen_strict_disjoint_fpr": round(float(p_q_un[m_disj_vt].mean()), 6),
        "Qwen_delta_pp": round(float((p_q_un[m_disj_vt].mean() - p_q_un.mean()) * 100.0), 5),
        "Qwen_excluded_1167_fp": int(p_q_un[m_in_vt].sum()),
        "Qwen_excluded_1167_fpr": round(float(p_q_un[m_in_vt].mean()), 6),
    }

    # =========================================================================
    # 7. HISTORICAL 135 vs 140 FP RECONCILIATION AT 0.1123
    # =========================================================================
    old_g_scores = np.load(C2_DIR / "c2_v2_ood_fusion" / "c2_ood_gate_scores.npz")
    old_plan = json.loads((C2_DIR / "c2_v2_ood_fusion" / "c2_ood_gate_oof_and_plan.json").read_text(encoding="utf-8"))
    old_res = json.loads((C2_DIR / "c2_v2_ood_fusion" / "c2_v2_ood_fusion_results_qwen3_5_9b.json").read_text(encoding="utf-8"))
    print("[OLD NPZ keys]", old_g_scores.files)
    if "test_gate_score" in old_g_scores.files:
        old_te_sc = old_g_scores["test_gate_score"]
        old_val_sc = old_g_scores["val_gate_oof"]
    else:
        old_te_sc = None
        old_val_sc = None
    hist_reconcile = {"old_npz_keys": old_g_scores.files}
    if old_te_sc is not None:
        tau_old_ood1 = float(old_plan["thresholds"]["ood_1pct"]) if "thresholds" in old_plan else float(np.quantile(old_val_sc, 0.99))
        a_old = float(old_res["platt_calibration_val"]["a"])
        b_old = float(old_res["platt_calibration_val"]["b"])
        g_old_m = old_te_sc >= tau_old_ood1
        te_base = pd.read_parquet(BASE / "c1_outputs" / "c1_track_a_test_preds_for_c2.parquet")
        s2_old_comb = pd.concat([s2_te_old, s2_te_del], ignore_index=True).drop_duplicates(subset=["row_id"], keep="last")
        llm_cols = [c for c in s2_old_comb.columns if c == "row_id" or c.startswith("llm_")]
        te_m = te_base[["row_id", "label", "prob_phish_cal"]].merge(s2_old_comb[llm_cols], on="row_id", how="left")
        p1_o = te_m["prob_phish_cal"].to_numpy(dtype=np.float64)
        y_o = te_m["label"].to_numpy(dtype=int)
        # Strict fallback: json_ok==1 & logit_hit==1 & isfinite & ~refusal
        ran_o = te_m["llm_ran"].fillna(0).to_numpy() == 1
        jok_o = te_m["llm_json_ok"].fillna(0).to_numpy() == 1
        lhit_o = (te_m["llm_logit_hit"].fillna(1).to_numpy() == 1) if "llm_logit_hit" in te_m.columns else np.ones(len(te_m), dtype=bool)
        ldiff_o = te_m["llm_logit_diff"].to_numpy(dtype=np.float64)
        ref_o = (te_m["llm_refusal"].fillna(0).to_numpy() == 1) if "llm_refusal" in te_m.columns else np.zeros(len(te_m), dtype=bool)
        strict_valid = ran_o & jok_o & lhit_o & np.isfinite(ldiff_o) & (~ref_o)
        loose_valid = ran_o & np.isfinite(ldiff_o)
        p2_o = sigmoid(a_old * np.where(np.isfinite(ldiff_o), ldiff_o, 0.0) + b_old)
        sc_strict = np.where(g_old_m & strict_valid, p2_o, p1_o)
        sc_loose = np.where(g_old_m & loose_valid, p2_o, p1_o)
        pred_strict = (sc_strict > 0.1123).astype(int)
        pred_loose = (sc_loose > 0.1123).astype(int)
        diff_mask = pred_strict != pred_loose
        diff_rows = []
        for idx in np.where(diff_mask)[0]:
            diff_rows.append(
                {
                    "row_id": int(te_m.loc[idx, "row_id"]),
                    "label": int(y_o[idx]),
                    "p1": round(float(p1_o[idx]), 5),
                    "llm_json_ok": int(jok_o[idx]),
                    "llm_logit_diff": round(float(ldiff_o[idx]), 4) if np.isfinite(ldiff_o[idx]) else None,
                    "p2_old": round(float(p2_o[idx]), 5),
                    "pred_strict_fb": int(pred_strict[idx]),
                    "pred_loose_patch1": int(pred_loose[idx]),
                }
            )
        hist_reconcile.update(
            {
                "n_gate_open_old": int(g_old_m.sum()),
                "strict_fb_FP_at_0.1123": int(((y_o == 0) & (pred_strict == 1)).sum()),
                "loose_patch1_FP_at_0.1123": int(((y_o == 0) & (pred_loose == 1)).sum()),
                "strict_fb_FN_at_0.1123": int(((y_o == 1) & (pred_strict == 0)).sum()),
                "loose_patch1_FN_at_0.1123": int(((y_o == 1) & (pred_loose == 0)).sum()),
                "n_diff_rows": int(diff_mask.sum()),
                "diff_rows": diff_rows,
            }
        )
    report["historical_135_vs_140_reconciliation"] = hist_reconcile

    # =========================================================================
    # 8. TAB16 EXACT MAX_ABS_DIFF & NAN CHECK (NOT JUST CORRELATION!)
    # =========================================================================
    emb_npz = np.load(C2_DIR / "c2_v2_ood_fusion" / "c1_embeddings_cache.npz")
    print("[EMB NPZ keys]", emb_npz.files)
    # Import exact extract_16_features_vec from run_phase0_local_cpu_audit
    import importlib.util
    spec_p0 = importlib.util.spec_from_file_location("p0mod", C2_DIR / "run_phase0_local_cpu_audit.py")
    p0mod = importlib.util.module_from_spec(spec_p0)
    spec_p0.loader.exec_module(p0mod)
    tab_val_cached = emb_npz["val_x16"] if "val_x16" in emb_npz.files else None
    tab_te_cached = emb_npz["test_x16"] if "test_x16" in emb_npz.files else None
    tab_audit = {
        "emb_npz_keys": emb_npz.files,
        "cached_parity_max_diff": float(emb_npz["parity_max_diff"]) if "parity_max_diff" in emb_npz.files else None,
    }
    if tab_val_cached is not None:
        val_clean_df = val_df[~val_df["cluster_group_id"].isin(split_m["excluded_few_shot_clusters"])].reset_index(drop=True)
        assert len(val_clean_df) == len(tab_val_cached), f"{len(val_clean_df)} vs {len(tab_val_cached)}"
        val_re = np.vstack([p0mod.extract_16_features_vec(t) for t in val_clean_df["text_canonical"].fillna("")])
        te_base_df = pd.read_parquet(BASE / "c1_outputs" / "c1_track_a_test_preds_for_c2.parquet")
        te_re = np.vstack([p0mod.extract_16_features_vec(t) for t in te_base_df["text_canonical"].fillna("")])
        # Check raw vs standardized (C1 scaler is saved in c1_track_a_best.pt; compare raw and z-scored!)
        import torch
        ckpt = torch.load(BASE / "c1_outputs" / "c1_track_a_best.pt", map_location="cpu", weights_only=False)
        sc_mean = np.asarray(ckpt["scaler_mean"], dtype=np.float64)
        sc_scale = np.asarray(ckpt["scaler_scale"], dtype=np.float64)
        val_re_z = (val_re - sc_mean) / sc_scale
        te_re_z = (te_re - sc_mean) / sc_scale
        val_diff_raw = np.abs(val_re - tab_val_cached)
        val_diff_z = np.abs(val_re_z - tab_val_cached)
        te_diff_z = np.abs(te_re_z - tab_te_cached)
        tab_audit.update(
            {
                "scaler_source": "c1_track_a_best.pt (fit strictly on track_a_strict_phish/train_balanced.parquet)",
                "val_n_nan_cached": int(np.isnan(tab_val_cached).sum()),
                "val_n_nan_recomp": int(np.isnan(val_re).sum()),
                "val_max_abs_diff_raw": round(float(np.max(val_diff_raw)), 6),
                "val_max_abs_diff_scaled_z": float(np.max(val_diff_z)),
                "val_per_col_max_abs_diff_scaled_z": [round(float(x), 8) for x in val_diff_z.max(axis=0)],
                "test_n_nan_cached": int(np.isnan(tab_te_cached).sum()),
                "test_n_nan_recomp": int(np.isnan(te_re).sum()),
                "test_max_abs_diff_scaled_z": float(np.max(te_diff_z)),
                "test_per_col_max_abs_diff_scaled_z": [round(float(x), 8) for x in te_diff_z.max(axis=0)],
            }
        )
    report["tab16_exact_diff_audit"] = tab_audit
    report["runtime_sec"] = round(time.time() - T0, 2)

    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {OUT_JSON} in {report['runtime_sec']}s")

    # Compact console printout of the headline answers
    print("\n=== HEADLINE REVIEWER #2 DIAGNOSTICS ===")
    for sp in ("val_c2_thr", "test", "unseen_8llm_ham"):
        d = report["four_way_decomposition"][sp]
        print(f"\n[{sp}] n={d['n_rows']}, open={d['n_gate_open']} ({d['esc_rate']*100:.3f}%)")
        for k, v in d["metrics"].items():
            print(f"  {k:44s}: TP={v['TP']:4d} FP={v['FP']:4d} FN={v['FN']:3d} Err={v['total_errors']:4d} F1={v['macro_f1']}")
        for k, v in d["disagreements"].items():
            print(f"  DISAGREE {k:46s}: n_diff={v['n_disagree_ids']} (ben={v['b_beneficial_vs_a']}, harm={v['b_harmful_vs_a']}) {v['by_route_and_label']}")
        print("  Qwen bounds :", d.get("qwen_open_valid_empirical_bounds"))
        if "gemma4_open_valid_empirical_bounds" in d:
            print("  Gemma bounds:", d.get("gemma4_open_valid_empirical_bounds"))

    print("\n[149 OPEN TEST EXACT CM]", json.dumps(report["open_149_and_fallback_audit"]["exact_cm_raw"]))
    print("[149 OPEN TEST BOOT AUC]", json.dumps(report["open_149_and_fallback_audit"]["paired_cluster_bootstrap_roc_auc_B1000"]))
    print("[QWEN 13 FB FLAGS]", report["open_149_and_fallback_audit"]["qwen_13_fallback_breakdown"]["counts_by_flags"])
    print("[C5 DEEP AUDIT]", json.dumps(report["c5_deep_audit"], indent=2))
    print("[C3 DIRECTIONAL]", json.dumps(report["c3_counterfactual_directional_audit"], indent=2))
    print("[HIST 135 vs 140]", json.dumps(report["historical_135_vs_140_reconciliation"], indent=2))
    print("[TAB16 EXACT DIFF]", json.dumps(report["tab16_exact_diff_audit"]))


if __name__ == "__main__":
    main()
