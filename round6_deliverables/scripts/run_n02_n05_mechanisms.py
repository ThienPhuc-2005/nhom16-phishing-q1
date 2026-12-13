"""
Round 6 P1 Mechanisms Script: N02, N03, N04, N05 + Exhaustive Edge-Case Unit Tests.
100% deterministic CPU execution from frozen Round 4D / Round 5 per-row predictions.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(r"C:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat")
OUT_DIR = BASE / "round6_deliverables" / "artifacts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Frozen constants from round5_prospective_protocol_lock.json
TAU_GATE = 0.07666882867847398
TAU_C1_CP95 = 0.07240966707468033
TAU_SYS = 0.08083929121494293
TAU_C1_VAL1 = 0.231081
CLIP_L, CLIP_U = -20.0, 20.0

PLATT_PARAMS = {
    "Qwen": {"a": 0.029659044077258574, "b": 0.3307117780943081},
    "Gemma": {"a": 0.007816792384993708, "b": 0.33875400257087923},
}


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def logit(p: float) -> float:
    return math.log(p / (1.0 - p))


# ==============================================================================
# N02: Bounded-Score Admissibility Proposition + Edge-Case Unit Tests
# ==============================================================================
def bounded_platt_admissibility(a: float, b: float, tau: float, L: float = CLIP_L, U: float = CLIP_U) -> dict:
    assert L <= U, f"Invalid clip bounds: L={L} > U={U}"
    assert 0.0 < tau < 1.0, f"Threshold tau must be in (0, 1), got {tau}"
    pL = sigmoid(a * L + b)
    pU = sigmoid(a * U + b)
    p_min = min(pL, pU)
    p_max = max(pL, pU)
    if p_min > tau:
        regime = "FORCED_ALL_POSITIVE"
        admits_both = False
    elif p_max <= tau:
        regime = "FORCED_ALL_NEGATIVE"
        admits_both = False
    else:
        regime = "ADMITS_BOTH_LABELS"
        admits_both = True
    z_cut = None if a == 0.0 else (logit(tau) - b) / a
    return {
        "a": a,
        "b": b,
        "tau": tau,
        "L": L,
        "U": U,
        "p_at_L": pL,
        "p_at_U": pU,
        "p_min": p_min,
        "p_max": p_max,
        "z_cut_unclipped": z_cut,
        "regime": regime,
        "admits_both_labels": admits_both,
    }


def run_n02_unit_tests() -> list[dict]:
    tests = []

    def check(name: str, a: float, b: float, tau: float, L: float, U: float, expected_regime: str, sample_zs: list[float]):
        res = bounded_platt_admissibility(a, b, tau, L, U)
        assert res["regime"] == expected_regime, f"{name}: expected {expected_regime}, got {res['regime']}"
        preds = [int(sigmoid(a * max(L, min(U, z)) + b) > tau) for z in sample_zs]
        if expected_regime == "FORCED_ALL_POSITIVE":
            assert all(p == 1 for p in preds), f"{name}: expected all 1s, got {preds}"
        elif expected_regime == "FORCED_ALL_NEGATIVE":
            assert all(p == 0 for p in preds), f"{name}: expected all 0s, got {preds}"
        tests.append({"test_name": name, "passed": True, "regime": res["regime"], "p_min": res["p_min"], "p_max": res["p_max"], "sample_preds": preds})

    zs = [-20.0, -10.0, 0.0, 10.0, 20.0]
    # 1. Locked Qwen & Gemma (a > 0, forced positive)
    check("qwen_locked_positive_slope", PLATT_PARAMS["Qwen"]["a"], PLATT_PARAMS["Qwen"]["b"], TAU_SYS, -20, 20, "FORCED_ALL_POSITIVE", zs)
    check("gemma_locked_positive_slope", PLATT_PARAMS["Gemma"]["a"], PLATT_PARAMS["Gemma"]["b"], TAU_SYS, -20, 20, "FORCED_ALL_POSITIVE", zs)
    # 2. a = 0 above, equal, below tau
    check("zero_slope_above_tau", 0.0, 0.0, 0.4, -20, 20, "FORCED_ALL_POSITIVE", zs)
    check("zero_slope_equal_tau_strict_gt", 0.0, 0.0, 0.5, -20, 20, "FORCED_ALL_NEGATIVE", zs)
    check("zero_slope_below_tau", 0.0, -1.0, 0.5, -20, 20, "FORCED_ALL_NEGATIVE", zs)
    # 3. a < 0 (reversed slope)
    check("negative_slope_forced_positive", -0.02, 0.5, 0.1, -20, 20, "FORCED_ALL_POSITIVE", zs)
    check("negative_slope_forced_negative", -0.05, -2.0, 0.5, -20, 20, "FORCED_ALL_NEGATIVE", zs)
    check("negative_slope_admits_both", -0.2, 0.0, 0.5, -20, 20, "ADMITS_BOTH_LABELS", zs)
    # 4. Exact boundary ties (p_min == tau admits 0 at endpoint and 1 above; p_max == tau forces all 0 due to strict >)
    p_lo = sigmoid(0.1 * (-20.0) + 0.0)
    p_hi = sigmoid(0.1 * (20.0) + 0.0)
    check("exact_tie_tau_equals_p_min", 0.1, 0.0, p_lo, -20, 20, "ADMITS_BOTH_LABELS", [-20.0, 20.0])
    check("exact_tie_tau_equals_p_max", 0.1, 0.0, p_hi, -20, 20, "FORCED_ALL_NEGATIVE", [-20.0, 0.0, 20.0])
    # 5. Counterexample a=1, b=0, tau=0.5 (admits both; z>0 <=> p>0.5)
    check("counterexample_a1_b0_tau05", 1.0, 0.0, 0.5, -20, 20, "ADMITS_BOTH_LABELS", [-20.0, -0.001, 0.0, 0.001, 20.0])
    # Verify exact flip at z=0 in counterexample
    assert int(sigmoid(0.0) > 0.5) == 0 and int(sigmoid(1e-6) > 0.5) == 1
    # 6. All-fallback case (V empty): full output equals fallback policy (C1@tau_closed)
    fb_c1_probs = np.array([0.02, 0.08083929121494293, 0.09, 0.7])
    fb_preds = (fb_c1_probs > TAU_SYS).astype(int)
    assert fb_preds.tolist() == [0, 0, 1, 1], "Fallback strict > check failed"
    tests.append({"test_name": "all_fallback_empty_V_strict_gt", "passed": True, "regime": "EMPTY_V_FALLBACK_ONLY", "sample_preds": fb_preds.tolist()})
    return tests


# ==============================================================================
# N03 & N05 Core Functions + Edge-Case Unit Tests
# ==============================================================================
def compute_two_branch_bounds(
    y: np.ndarray,
    c1_prob: np.ndarray,
    gate_open: np.ndarray,
    s2_valid: np.ndarray,
    tau_closed: float,
    alpha: float,
) -> dict:
    n_total = int(len(y))
    n1 = int((y == 1).sum())
    n0 = int((y == 0).sum())

    m_closed = gate_open == 0
    m_fb = (gate_open == 1) & (s2_valid == 0)
    m_valid = (gate_open == 1) & (s2_valid == 1)
    assert int(m_closed.sum() + m_fb.sum() + m_valid.sum()) == n_total

    pred_c1_closed = (c1_prob > tau_closed).astype(int)

    def _cm(mask):
        yt = y[mask]
        yp = pred_c1_closed[mask]
        return {
            "n": int(mask.sum()),
            "pos": int((yt == 1).sum()),
            "neg": int((yt == 0).sum()),
            "TP": int(((yt == 1) & (yp == 1)).sum()),
            "FP": int(((yt == 0) & (yp == 1)).sum()),
            "TN": int(((yt == 0) & (yp == 0)).sum()),
            "FN": int(((yt == 1) & (yp == 0)).sum()),
        }

    cm_c = _cm(m_closed)
    cm_fb = _cm(m_fb)
    tp_fixed = cm_c["TP"] + cm_fb["TP"]
    fp_fixed = cm_c["FP"] + cm_fb["FP"]
    tn_fixed = cm_c["TN"] + cm_fb["TN"]
    fn_fixed = cm_c["FN"] + cm_fb["FN"]

    fp_allowed = int(math.floor(alpha * n0))
    B = fp_allowed - fp_fixed
    feasible = B >= 0

    fpr_min_oracle = (fp_fixed / n0) if n0 > 0 else None
    v_pos = int(((y == 1) & m_valid).sum())
    v_neg = int(((y == 0) & m_valid).sum())
    tp_oracle_unconstrained = tp_fixed + v_pos
    rec_max_oracle = (1.0 - fn_fixed / n1) if n1 > 0 else None

    return {
        "alpha": alpha,
        "n_total": n_total,
        "n_pos": n1,
        "n_neg": n0,
        "closed": cm_c,
        "fallback": cm_fb,
        "valid_open": {"n": int(m_valid.sum()), "pos": v_pos, "neg": v_neg},
        "TP_fixed": tp_fixed,
        "FP_fixed": fp_fixed,
        "TN_fixed": tn_fixed,
        "FN_fixed": fn_fixed,
        "FP_allowed": fp_allowed,
        "B_remaining_fp_budget": B,
        "feasible_under_alpha": feasible,
        "FPR_min_oracle": fpr_min_oracle,
        "TP_oracle_on_V": tp_oracle_unconstrained,
        "Recall_max_oracle": rec_max_oracle,
    }


def tie_preserving_threshold_frontier(
    y_v: np.ndarray,
    z_v: np.ndarray,
    tp_fixed: int,
    fp_fixed: int,
    B: int,
) -> dict:
    """
    Groups valid-open rows by exact z score descending (preserving ties strictly).
    Finds max TP achievable by any single threshold z > t with added FP <= B.
    Cross-verifies against brute-force evaluation of every threshold cutpoint.
    """
    if len(y_v) == 0:
        return {
            "n_valid": 0,
            "n_distinct_levels": 0,
            "max_tie_block_size": 0,
            "n_at_clip_pos20": 0,
            "n_at_clip_neg20": 0,
            "TP_max_score": tp_fixed if B >= 0 else None,
            "FP_at_TP_max_score": fp_fixed if B >= 0 else None,
            "best_threshold_prefix_blocks": 0 if B >= 0 else None,
            "best_min_included_z": None,
            "brute_force_verified": True,
            "blocks": [],
        }

    # Exact score grouping descending
    df_tmp = pd.DataFrame({"z": z_v, "y": y_v})
    grp = (
        df_tmp.groupby("z", sort=True)["y"]
        .agg(n_total="count", n_pos="sum")
        .reset_index()
        .sort_values("z", ascending=False)
        .reset_index(drop=True)
    )
    grp["n_neg"] = grp["n_total"] - grp["n_pos"]
    grp["cum_fp_v"] = grp["n_neg"].cumsum()
    grp["cum_tp_v"] = grp["n_pos"].cumsum()

    # Prefix-sum optimal (always include empty prefix = 0 blocks!)
    if B < 0:
        tp_max_prefix = None
        fp_at_best = None
        best_k = None
        best_z = None
    else:
        best_k = 0
        best_tp_v = 0
        best_fp_v = 0
        best_z = None
        for idx, row in grp.iterrows():
            if int(row["cum_fp_v"]) <= B:
                best_k = int(idx) + 1
                best_tp_v = int(row["cum_tp_v"])
                best_fp_v = int(row["cum_fp_v"])
                best_z = float(row["z"])
            else:
                break
        tp_max_prefix = tp_fixed + best_tp_v
        fp_at_best = fp_fixed + best_fp_v

    # Independent brute-force cross-check over all thresholds t in {+inf, z_k, midpoints, -inf}
    uniq_z = sorted(df_tmp["z"].unique().tolist(), reverse=True)
    cand_ts = [float("inf"), float("-inf")] + uniq_z
    for i in range(len(uniq_z) - 1):
        cand_ts.append(0.5 * (uniq_z[i] + uniq_z[i + 1]))

    if B < 0:
        tp_max_bf = None
    else:
        tp_max_bf = -1
        for t in cand_ts:
            pred = z_v > t
            fp_v = int(((y_v == 0) & pred).sum())
            tp_v = int(((y_v == 1) & pred).sum())
            if fp_v <= B and (tp_fixed + tp_v) > tp_max_bf:
                tp_max_bf = tp_fixed + tp_v
    assert tp_max_prefix == tp_max_bf, f"Prefix ({tp_max_prefix}) != BruteForce ({tp_max_bf})"

    blocks = [
        {
            "z": float(r["z"]),
            "n_neg": int(r["n_neg"]),
            "n_pos": int(r["n_pos"]),
            "cum_fp_v": int(r["cum_fp_v"]),
            "cum_tp_v": int(r["cum_tp_v"]),
        }
        for _, r in grp.iterrows()
    ]
    return {
        "n_valid": int(len(y_v)),
        "n_distinct_levels": int(len(grp)),
        "max_tie_block_size": int(grp["n_total"].max()),
        "n_at_clip_pos20": int((z_v == 20.0).sum()),
        "n_at_clip_neg20": int((z_v == -20.0).sum()),
        "TP_max_score": tp_max_prefix,
        "FP_at_TP_max_score": fp_at_best,
        "best_threshold_prefix_blocks": best_k,
        "best_min_included_z": best_z,
        "brute_force_verified": True,
        "blocks": blocks,
    }


def run_n03_n05_unit_tests() -> list[dict]:
    tests = []
    # 1. Infeasible budget (B < 0)
    b_inf = compute_two_branch_bounds(
        y=np.array([0, 0, 0, 1, 1]),
        c1_prob=np.array([0.9, 0.9, 0.01, 0.9, 0.5]),
        gate_open=np.array([0, 0, 1, 0, 1]),
        s2_valid=np.array([0, 0, 1, 0, 1]),
        tau_closed=0.5,
        alpha=0.1,  # floor(0.1*3)=0, fp_fixed=2 -> B=-2
    )
    assert b_inf["B_remaining_fp_budget"] == -2 and not b_inf["feasible_under_alpha"]
    fr_inf = tie_preserving_threshold_frontier(np.array([0, 1]), np.array([1.0, 2.0]), b_inf["TP_fixed"], b_inf["FP_fixed"], b_inf["B_remaining_fp_budget"])
    assert fr_inf["TP_max_score"] is None
    tests.append({"test_name": "infeasible_budget_B_negative", "passed": True})

    # 2. Pure-negative dataset (N1 == 0)
    b_neg = compute_two_branch_bounds(
        y=np.array([0, 0, 0, 0]),
        c1_prob=np.array([0.9, 0.01, 0.9, 0.1]),
        gate_open=np.array([0, 0, 1, 1]),
        s2_valid=np.array([0, 0, 0, 1]),  # 1 fallback FP!
        tau_closed=0.5,
        alpha=0.25,  # allowed=1, fp_fixed = 1 (closed) + 1 (fallback) = 2 -> B=-1
    )
    assert b_neg["Recall_max_oracle"] is None and b_neg["closed"]["FP"] == 1 and b_neg["fallback"]["FP"] == 1 and b_neg["B_remaining_fp_budget"] == -1
    tests.append({"test_name": "pure_negative_N1_zero_with_fallback_FP", "passed": True})

    # 3. Tie block exceeds budget B=1 -> must NOT split tie block!
    # Two rows tied at z=5.0: (y=0, y=0) and one row at z=5.0 (y=1) => tie block has 2 neg, 1 pos.
    # Budget B=1 -> cannot take z=5.0 block; must take empty prefix (TP_v=0)!
    fr_tie = tie_preserving_threshold_frontier(
        y_v=np.array([0, 0, 1, 1]),
        z_v=np.array([5.0, 5.0, 5.0, 10.0]),
        tp_fixed=10,
        fp_fixed=2,
        B=1,
    )
    # Block z=10.0 has (0 neg, 1 pos) -> allowed; next block z=5.0 has (2 neg, 1 pos) -> cum_fp=2 > 1 -> stop!
    assert fr_tie["TP_max_score"] == 11 and fr_tie["brute_force_verified"]
    tests.append({"test_name": "tie_block_not_split_when_exceeding_B", "passed": True})

    # 4. B == 0 with top block having 1 neg -> must choose empty prefix!
    fr_b0 = tie_preserving_threshold_frontier(
        y_v=np.array([0, 1, 1]),
        z_v=np.array([10.0, 10.0, 5.0]),
        tp_fixed=7,
        fp_fixed=3,
        B=0,
    )
    assert fr_b0["TP_max_score"] == 7 and fr_b0["best_threshold_prefix_blocks"] == 0
    tests.append({"test_name": "B_zero_selects_empty_prefix_when_top_block_has_neg", "passed": True})

    return tests


# ==============================================================================
# N04: Per-Row Fixed vs New Errors + Fallback Decomposition
# ==============================================================================
def decompose_errors_vs_control(
    y: np.ndarray,
    pred_llm: np.ndarray,
    pred_ctrl: np.ndarray,
    gate_open: np.ndarray,
    s2_valid: np.ndarray,
    control_name: str,
) -> dict:
    assert len(y) == len(pred_llm) == len(pred_ctrl)
    branches = {
        "closed": gate_open == 0,
        "open_valid": (gate_open == 1) & (s2_valid == 1),
        "open_fallback": (gate_open == 1) & (s2_valid == 0),
    }
    assert sum(int(m.sum()) for m in branches.values()) == len(y)

    def _stats(mask):
        yt, pl, pc = y[mask], pred_llm[mask], pred_ctrl[mask]
        err_c = pc != yt
        err_l = pl != yt
        fixed = err_c & (~err_l)
        new_err = (~err_c) & err_l
        fixed_fp = (yt == 0) & (pc == 1) & (pl == 0)
        new_fp = (yt == 0) & (pc == 0) & (pl == 1)
        fixed_fn = (yt == 1) & (pc == 0) & (pl == 1)
        new_fn = (yt == 1) & (pc == 1) & (pl == 0)
        assert int(fixed.sum()) == int(fixed_fp.sum() + fixed_fn.sum())
        assert int(new_err.sum()) == int(new_fp.sum() + new_fn.sum())
        return {
            "n_rows": int(mask.sum()),
            "fixed_total": int(fixed.sum()),
            "new_total": int(new_err.sum()),
            "net_error_reduction": int(fixed.sum() - new_err.sum()),
            "fixed_FP": int(fixed_fp.sum()),
            "new_FP": int(new_fp.sum()),
            "delta_FP": int(new_fp.sum() - fixed_fp.sum()),
            "fixed_FN": int(fixed_fn.sum()),
            "new_FN": int(new_fn.sum()),
            "delta_FN": int(new_fn.sum() - fixed_fn.sum()),
        }

    overall = _stats(np.ones(len(y), dtype=bool))
    by_branch = {k: _stats(m) for k, m in branches.items()}

    # Hard reconciliation assertions against confusion matrices
    fp_llm = int(((y == 0) & (pred_llm == 1)).sum())
    fp_ctrl = int(((y == 0) & (pred_ctrl == 1)).sum())
    fn_llm = int(((y == 1) & (pred_llm == 0)).sum())
    fn_ctrl = int(((y == 1) & (pred_ctrl == 0)).sum())
    assert overall["delta_FP"] == fp_llm - fp_ctrl
    assert overall["delta_FN"] == fn_llm - fn_ctrl
    assert sum(b["fixed_total"] for b in by_branch.values()) == overall["fixed_total"]
    assert sum(b["new_total"] for b in by_branch.values()) == overall["new_total"]
    assert sum(b["delta_FP"] for b in by_branch.values()) == overall["delta_FP"]
    assert sum(b["delta_FN"] for b in by_branch.values()) == overall["delta_FN"]

    return {
        "control_name": control_name,
        "overall": overall,
        "by_branch": by_branch,
        "reconciled_with_confusion_matrices": True,
    }


# ==============================================================================
# N05: Permutation Audit on Valid Open Set V (Global & Source-Stratified)
# ==============================================================================
def run_permutation_audit(
    y_v: np.ndarray,
    z_v: np.ndarray,
    src_v: np.ndarray,
    n_perm: int = 1000,
    seed: int = 20261213,
) -> dict:
    rng = np.random.default_rng(seed)
    obs_pred = z_v > 0.0
    n_alerts = int(obs_pred.sum())
    obs_tp = int(((y_v == 1) & obs_pred).sum())
    obs_fp = int(((y_v == 0) & obs_pred).sum())

    # 1. Global permutation across all V
    tp_glob = np.empty(n_perm, dtype=np.int32)
    for i in range(n_perm):
        p_z = rng.permutation(z_v)
        tp_glob[i] = int(((y_v == 1) & (p_z > 0.0)).sum())

    # 2. Source-stratified permutation within each source group in V
    rng_s = np.random.default_rng(seed + 1)
    groups = {}
    for idx, s in enumerate(src_v):
        groups.setdefault(str(s), []).append(idx)
    group_idx = {k: np.array(v, dtype=np.int64) for k, v in groups.items()}

    tp_strat = np.empty(n_perm, dtype=np.int32)
    z_buf = np.empty_like(z_v)
    for i in range(n_perm):
        for idxs in group_idx.values():
            if len(idxs) > 1:
                z_buf[idxs] = rng_s.permutation(z_v[idxs])
            else:
                z_buf[idxs] = z_v[idxs]
        tp_strat[i] = int(((y_v == 1) & (z_buf > 0.0)).sum())

    def _summarize(arr: np.ndarray) -> dict:
        return {
            "mean_tp_v": float(arr.mean()),
            "std_tp_v": float(arr.std(ddof=1)),
            "p05_tp_v": float(np.percentile(arr, 5)),
            "median_tp_v": float(np.median(arr)),
            "p95_tp_v": float(np.percentile(arr, 95)),
            "max_tp_v": int(arr.max()),
            "obs_minus_perm_mean": float(obs_tp - arr.mean()),
            "tail_ge_obs_fraction": float((arr >= obs_tp).mean()),
            "tail_ge_obs_count": int((arr >= obs_tp).sum()),
        }

    return {
        "n_valid_V": int(len(y_v)),
        "n_pos_V": int((y_v == 1).sum()),
        "n_neg_V": int((y_v == 0).sum()),
        "n_alerts_at_z_gt_0": n_alerts,
        "obs_TP_V": obs_tp,
        "obs_FP_V": obs_fp,
        "n_permutations": n_perm,
        "seed": seed,
        "n_source_strata_in_V": len(group_idx),
        "source_strata_counts": {k: int(len(v)) for k, v in sorted(group_idx.items())},
        "global_permutation": _summarize(tp_glob),
        "source_stratified_permutation": _summarize(tp_strat),
        "caveat": "Hoán vị từng dòng phá cấu trúc cụm; chỉ dùng làm đối chứng mô tả phân hạng trên V, không dùng làm p-value suy luận theo cụm.",
    }


def load_all_datasets() -> dict:
    # 1. Internal Track A Test (18,575)
    dq = pd.read_parquet(BASE / "c2_c3_final_on_c1" / "round4d_a100_outputs" / "r4d_outputs" / "qwen_final_test_preds.parquet")
    dg = pd.read_parquet(BASE / "c2_c3_final_on_c1" / "round4d_a100_outputs" / "r4d_outputs" / "gemma_final_test_preds.parquet")
    dq = dq.sort_values("row_id").reset_index(drop=True)
    dg = dg.sort_values("row_id").reset_index(drop=True)
    assert (dq["row_id"].values == dg["row_id"].values).all()
    assert (dq["gate_open"].values == dg["gate_open"].values).all()
    internal = {
        "name": "Nội bộ",
        "n": len(dq),
        "y": dq["label"].astype(int).values,
        "c1_prob": dq["prob_phish_cal"].astype(float).values,
        "gate_open": dq["gate_open"].astype(int).values,
        "source": (dq["dataset"].astype(str) + "::" + dq["source"].astype(str)).values,
        "models": {
            "Qwen": {
                "s2_valid": dq["s2_valid"].astype(int).values,
                "s2_logit_diff": dq["s2_logit_diff"].fillna(0.0).astype(float).values,
                "locked_score": dq["final_score_qwen"].astype(float).values if "final_score_qwen" in dq.columns else None,
            },
            "Gemma": {
                "s2_valid": dg["s2_valid"].astype(int).values,
                "s2_logit_diff": dg["s2_logit_diff"].fillna(0.0).astype(float).values,
                "locked_score": dg["final_score_gemma"].astype(float).values if "final_score_gemma" in dg.columns else None,
            },
        },
    }

    # 2. PhishPLENS (755)
    pl = pd.read_parquet(BASE / "c2_c3_final_on_c1" / "round5_outputs" / "r5_out" / "phishplens_r5_preds.parquet").sort_values("row_id").reset_index(drop=True)
    phishplens = {
        "name": "PhishPLENS",
        "n": len(pl),
        "y": pl["label"].astype(int).values,
        "c1_prob": pl["prob_phish_cal"].astype(float).values,
        "gate_open": pl["gate_open"].astype(int).values,
        "source": pl["source_subset"].astype(str).values,
        "models": {
            "Qwen": {
                "s2_valid": pl["q_valid"].astype(int).values,
                "s2_logit_diff": pl["q_logit_diff"].fillna(0.0).astype(float).values,
                "locked_score": pl["q_final_locked"].astype(float).values,
            },
            "Gemma": {
                "s2_valid": pl["g_valid"].astype(int).values,
                "s2_logit_diff": pl["g_logit_diff"].fillna(0.0).astype(float).values,
                "locked_score": pl["g_final_locked"].astype(float).values,
            },
        },
    }

    # 3. PhishVal v3 (2,000)
    pv = pd.read_parquet(BASE / "c2_c3_final_on_c1" / "round5_outputs" / "r5_out" / "phishval_v3_r5_preds.parquet").sort_values("row_id").reset_index(drop=True)
    phishval = {
        "name": "PhishVal v3",
        "n": len(pv),
        "y": pv["label"].astype(int).values,
        "c1_prob": pv["prob_phish_cal"].astype(float).values,
        "gate_open": pv["gate_open"].astype(int).values,
        "source": pv["source_category"].astype(str).values,
        "models": {
            "Qwen": {
                "s2_valid": pv["q_valid"].astype(int).values,
                "s2_logit_diff": pv["q_logit_diff"].fillna(0.0).astype(float).values,
                "locked_score": pv["q_final_locked"].astype(float).values,
            },
            "Gemma": {
                "s2_valid": pv["g_valid"].astype(int).values,
                "s2_logit_diff": pv["g_logit_diff"].fillna(0.0).astype(float).values,
                "locked_score": pv["g_final_locked"].astype(float).values,
            },
        },
    }

    # 4. 8-LLM Unseen Strictly 5-Role Disjoint (10,035)
    uq = pd.read_parquet(BASE / "c2_c3_final_on_c1" / "round4d_a100_outputs" / "r4d_outputs" / "qwen_final_unseen_preds.parquet")
    ug = pd.read_parquet(BASE / "c2_c3_final_on_c1" / "round4d_a100_outputs" / "r4d_outputs" / "gemma_final_unseen_preds.parquet")
    um = pd.read_parquet(BASE / "c2_c3_final_on_c1" / "round5_outputs" / "r5_out" / "unseen_5role_disjoint_mask.parquet")
    uq = uq.merge(um[["row_id", "disjoint_all_5_roles"]], on="row_id", how="inner")
    ug = ug.merge(um[["row_id", "disjoint_all_5_roles"]], on="row_id", how="inner")
    uq = uq[uq["disjoint_all_5_roles"] == 1].sort_values("row_id").reset_index(drop=True)
    ug = ug[ug["disjoint_all_5_roles"] == 1].sort_values("row_id").reset_index(drop=True)
    assert len(uq) == 10035 and (uq["row_id"].values == ug["row_id"].values).all()
    unseen_10035 = {
        "name": "8-LLM âm (10.035)",
        "n": len(uq),
        "y": uq["label"].astype(int).values,
        "c1_prob": uq["prob_phish_cal"].astype(float).values,
        "gate_open": uq["gate_open"].astype(int).values,
        "source": uq["source"].astype(str).values,
        "models": {
            "Qwen": {
                "s2_valid": uq["s2_valid"].astype(int).values,
                "s2_logit_diff": uq["s2_logit_diff"].fillna(0.0).astype(float).values,
                "locked_score": uq["final_score_qwen"].astype(float).values,
            },
            "Gemma": {
                "s2_valid": ug["s2_valid"].astype(int).values,
                "s2_logit_diff": ug["s2_logit_diff"].fillna(0.0).astype(float).values,
                "locked_score": ug["final_score_gemma"].astype(float).values,
            },
        },
    }

    return {"internal": internal, "phishplens": phishplens, "phishval": phishval, "unseen_10035": unseen_10035}


def main():
    datasets = load_all_datasets()
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # ---------------- N02 ----------------
    n02_tests = run_n02_unit_tests()
    n02_empirical = {}
    for dkey, d in datasets.items():
        n02_empirical[dkey] = {}
        for mname, m in d["models"].items():
            a, b = PLATT_PARAMS[mname]["a"], PLATT_PARAMS[mname]["b"]
            prop = bounded_platt_admissibility(a, b, TAU_SYS, CLIP_L, CLIP_U)
            g = d["gate_open"]
            v = m["s2_valid"]
            z = np.clip(m["s2_logit_diff"], CLIP_L, CLIP_U)
            p2 = np.array([sigmoid(a * zi + b) for zi in z])
            # Locked policy prediction
            pred_locked = np.where(g == 0, (d["c1_prob"] > TAU_SYS).astype(int), np.where(v == 1, (p2 > TAU_SYS).astype(int), (d["c1_prob"] > TAU_SYS).astype(int)))
            pred_rule_a = np.where(g == 1, 1, (d["c1_prob"] > TAU_SYS).astype(int))
            m_valid = (g == 1) & (v == 1)
            m_fb = (g == 1) & (v == 0)
            diff_on_V = int((pred_locked[m_valid] != pred_rule_a[m_valid]).sum())
            diff_on_FB = int((pred_locked[m_fb] != pred_rule_a[m_fb]).sum())
            diff_total = int((pred_locked != pred_rule_a).sum())
            assert diff_on_V == 0, f"N02 violation on {dkey}/{mname}!"
            assert diff_total == diff_on_FB
            n02_empirical[dkey][mname] = {
                "proposition": prop,
                "n_open": int((g == 1).sum()),
                "n_valid_V": int(m_valid.sum()),
                "n_fallback_FB": int(m_fb.sum()),
                "min_observed_z_on_V": float(z[m_valid].min()),
                "max_observed_z_on_V": float(z[m_valid].max()),
                "min_observed_p2_on_V": float(p2[m_valid].min()),
                "max_observed_p2_on_V": float(p2[m_valid].max()),
                "disagreements_with_RuleA_on_V": diff_on_V,
                "disagreements_with_RuleA_on_FB": diff_on_FB,
                "disagreements_with_RuleA_total": diff_total,
            }

    n02_out = {
        "task_id": "N02",
        "generated_utc": now_utc,
        "all_unit_tests_passed": all(t["passed"] for t in n02_tests),
        "n_unit_tests": len(n02_tests),
        "unit_tests": n02_tests,
        "empirical_verification": n02_empirical,
    }
    (OUT_DIR / "N02_bounded_score_proposition_and_tests.json").write_text(json.dumps(n02_out, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---------------- N03 ----------------
    n03_tests = run_n03_n05_unit_tests()
    n03_results = {}
    alphas = [0.005, 0.01, 0.02, 0.05, 0.10]
    for dkey, d in datasets.items():
        n03_results[dkey] = {}
        for mname, m in d["models"].items():
            b1 = compute_two_branch_bounds(d["y"], d["c1_prob"], d["gate_open"], m["s2_valid"], TAU_SYS, 0.01)
            sweep = {}
            for al in alphas:
                ba = compute_two_branch_bounds(d["y"], d["c1_prob"], d["gate_open"], m["s2_valid"], TAU_SYS, al)
                sweep[f"{al:.3f}"] = {
                    "FP_allowed": ba["FP_allowed"],
                    "B": ba["B_remaining_fp_budget"],
                    "feasible": ba["feasible_under_alpha"],
                }
            b1["alpha_sweep"] = sweep
            n03_results[dkey][mname] = b1

    # Hard verify against Excel Giới hạn numbers (alpha=0.01)
    assert n03_results["internal"]["Qwen"]["closed"]["FP"] == 90 and n03_results["internal"]["Qwen"]["fallback"]["FP"] == 11 and n03_results["internal"]["Qwen"]["B_remaining_fp_budget"] == 50
    assert n03_results["internal"]["Gemma"]["closed"]["FP"] == 90 and n03_results["internal"]["Gemma"]["fallback"]["FP"] == 1 and n03_results["internal"]["Gemma"]["B_remaining_fp_budget"] == 60
    assert n03_results["phishplens"]["Qwen"]["FP_fixed"] == 29 and n03_results["phishplens"]["Qwen"]["B_remaining_fp_budget"] == -26
    assert n03_results["phishval"]["Qwen"]["FP_fixed"] == 8 and n03_results["phishval"]["Qwen"]["B_remaining_fp_budget"] == 2
    assert n03_results["unseen_10035"]["Qwen"]["FP_fixed"] == 123 and n03_results["unseen_10035"]["Qwen"]["B_remaining_fp_budget"] == -23

    n03_out = {
        "task_id": "N03",
        "generated_utc": now_utc,
        "all_unit_tests_passed": all(t["passed"] for t in n03_tests),
        "unit_tests": n03_tests,
        "bounds_at_alpha_1pct_and_sweep": n03_results,
    }
    (OUT_DIR / "N03_budget_bounds_4datasets.json").write_text(json.dumps(n03_out, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---------------- N04 ----------------
    n04_results = {}
    for dkey, d in datasets.items():
        n04_results[dkey] = {}
        g = d["gate_open"]
        p1 = d["c1_prob"]
        y = d["y"]
        pred_twothr = np.where(g == 0, (p1 > TAU_SYS).astype(int), (p1 > 0.5).astype(int))
        pred_c1_072 = (p1 > TAU_C1_CP95).astype(int)
        pred_c1_081 = (p1 > TAU_SYS).astype(int)
        for mname, m in d["models"].items():
            v = m["s2_valid"]
            z = m["s2_logit_diff"]
            pred_dec = np.where(g == 0, (p1 > TAU_SYS).astype(int), np.where(v == 1, (z > 0.0).astype(int), (p1 > TAU_SYS).astype(int)))
            # Diagnostic mask-matched control (NOT zero-cost deployable!)
            pred_diag_masked = np.where(g == 0, (p1 > TAU_SYS).astype(int), np.where(v == 1, (p1 > 0.5).astype(int), (p1 > TAU_SYS).astype(int)))
            n04_results[dkey][mname] = {
                "vs_TwoThr_C1_deployable": decompose_errors_vs_control(y, pred_dec, pred_twothr, g, v, "TwoThr_C1 (0.080839/0.5, deployable zero-LLM)"),
                "vs_Diagnostic_MaskMatched_C1": decompose_errors_vs_control(y, pred_dec, pred_diag_masked, g, v, "Diagnostic_MaskMatched_C1 (uses LLM validity mask — NOT deployable zero-cost)"),
                "vs_C1_single_0.072410": decompose_errors_vs_control(y, pred_dec, pred_c1_072, g, v, "C1_single @ 0.072410"),
                "vs_C1_single_0.080839": decompose_errors_vs_control(y, pred_dec, pred_c1_081, g, v, "C1_single @ 0.080839"),
            }

    # Verify against Excel sheet Giới hạn (fixed / new / net vs TwoThr_C1)
    assert (n04_results["internal"]["Qwen"]["vs_TwoThr_C1_deployable"]["overall"]["fixed_total"],
            n04_results["internal"]["Qwen"]["vs_TwoThr_C1_deployable"]["overall"]["new_total"]) == (50, 25)
    assert (n04_results["internal"]["Gemma"]["vs_TwoThr_C1_deployable"]["overall"]["fixed_total"],
            n04_results["internal"]["Gemma"]["vs_TwoThr_C1_deployable"]["overall"]["new_total"]) == (59, 27)
    assert (n04_results["phishplens"]["Qwen"]["vs_TwoThr_C1_deployable"]["overall"]["fixed_total"],
            n04_results["phishplens"]["Qwen"]["vs_TwoThr_C1_deployable"]["overall"]["new_total"]) == (23, 6)
    assert (n04_results["phishplens"]["Gemma"]["vs_TwoThr_C1_deployable"]["overall"]["fixed_total"],
            n04_results["phishplens"]["Gemma"]["vs_TwoThr_C1_deployable"]["overall"]["new_total"]) == (31, 13)
    assert (n04_results["phishval"]["Qwen"]["vs_TwoThr_C1_deployable"]["overall"]["fixed_total"],
            n04_results["phishval"]["Qwen"]["vs_TwoThr_C1_deployable"]["overall"]["new_total"]) == (84, 2)
    assert (n04_results["phishval"]["Gemma"]["vs_TwoThr_C1_deployable"]["overall"]["fixed_total"],
            n04_results["phishval"]["Gemma"]["vs_TwoThr_C1_deployable"]["overall"]["new_total"]) == (76, 3)

    n04_out = {"task_id": "N04", "generated_utc": now_utc, "error_decomposition": n04_results}
    (OUT_DIR / "N04_error_decomposition_fixed_new_fallback.json").write_text(json.dumps(n04_out, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---------------- N05 ----------------
    n05_results = {}
    for dkey in ("internal", "phishplens", "phishval"):
        d = datasets[dkey]
        n05_results[dkey] = {}
        for mname, m in d["models"].items():
            b1 = n03_results[dkey][mname]
            m_valid = (d["gate_open"] == 1) & (m["s2_valid"] == 1)
            y_v = d["y"][m_valid]
            z_v = m["s2_logit_diff"][m_valid]
            src_v = d["source"][m_valid]

            fr = tie_preserving_threshold_frontier(y_v, z_v, b1["TP_fixed"], b1["FP_fixed"], b1["B_remaining_fp_budget"])
            tp_actual = b1["TP_fixed"] + int(((y_v == 1) & (z_v > 0.0)).sum())
            fp_actual = b1["FP_fixed"] + int(((y_v == 0) & (z_v > 0.0)).sum())

            perm = run_permutation_audit(y_v, z_v, src_v, n_perm=1000, seed=20261213)
            n05_results[dkey][mname] = {
                "TP_fixed": b1["TP_fixed"],
                "FP_fixed": b1["FP_fixed"],
                "B_remaining_fp_budget": b1["B_remaining_fp_budget"],
                "TP_actual_decoupled": tp_actual,
                "FP_actual_decoupled": fp_actual,
                "TP_oracle_on_V": b1["TP_oracle_on_V"],
                "frontier": fr,
                "gap_oracle_minus_score_max": (b1["TP_oracle_on_V"] - fr["TP_max_score"]) if fr["TP_max_score"] is not None else None,
                "gap_score_max_minus_actual": (fr["TP_max_score"] - tp_actual) if fr["TP_max_score"] is not None else None,
                "permutation_1000": perm,
            }

    # Verify against Excel sheet Giới hạn (TP_max_score & distinct levels)
    assert n05_results["internal"]["Qwen"]["frontier"]["n_distinct_levels"] == 77 and n05_results["internal"]["Qwen"]["frontier"]["TP_max_score"] == 3361
    assert n05_results["internal"]["Gemma"]["frontier"]["n_distinct_levels"] == 24 and n05_results["internal"]["Gemma"]["frontier"]["TP_max_score"] == 3332
    assert n05_results["phishplens"]["Qwen"]["frontier"]["n_distinct_levels"] == 56 and n05_results["phishplens"]["Qwen"]["frontier"]["TP_max_score"] is None
    assert n05_results["phishplens"]["Gemma"]["frontier"]["n_distinct_levels"] == 23 and n05_results["phishplens"]["Gemma"]["frontier"]["TP_max_score"] is None
    assert n05_results["phishval"]["Qwen"]["frontier"]["n_distinct_levels"] == 62 and n05_results["phishval"]["Qwen"]["frontier"]["TP_max_score"] == 553
    assert n05_results["phishval"]["Gemma"]["frontier"]["n_distinct_levels"] == 43 and n05_results["phishval"]["Gemma"]["frontier"]["TP_max_score"] == 556

    n05_out = {"task_id": "N05", "generated_utc": now_utc, "frontier_and_permutation": n05_results}
    (OUT_DIR / "N05_threshold_frontier_and_permutation.json").write_text(json.dumps(n05_out, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---------------- Write Markdown summaries for N02, N03, N04, N05 ----------------
    # N02 MD
    md2 = [
        "# N02 — Mệnh đề về miền điểm bị chặn và bộ kiểm thử biên",
        "",
        "## Mệnh đề (Kiểm tra khả năng sinh đủ hai nhãn trước suy luận)",
        "Xét bộ hiệu chuẩn Platt $p(z) = \\sigma(az + b)$ với $z \\in [L, U]$ ($L \\le U$) và quy tắc quyết định nhị phân $\\hat{y}(z) = \\mathbb{I}[p(z) > \\tau]$ với $\\tau \\in (0, 1)$. Đặt:",
        "$$p_{\\min} = \\min\\bigl(\\sigma(aL+b),\\, \\sigma(aU+b)\\bigr), \\qquad p_{\\max} = \\max\\bigl(\\sigma(aL+b),\\, \\sigma(aU+b)\\bigr).$$",
        "Vì $\\sigma(\\cdot)$ đồng biến nghiêm ngặt và $z \\mapsto az + b$ đơn điệu trên $[L, U]$:",
        "1. Nếu $p_{\\min} > \\tau$ thì mọi ca hợp lệ $i \\in V$ đều cho $\\hat{y}_i = 1$ (tương đương tất định 100% với `Luật A` trên $V$; mọi sai khác toàn tập nếu có chỉ phát sinh từ nhánh dự phòng $O \\setminus V$).",
        "2. Nếu $p_{\\max} \\le \\tau$ thì mọi ca hợp lệ $i \\in V$ đều cho $\\hat{y}_i = 0$ (kể cả dấu bằng $p_{\\max} = \\tau$ do quy tắc bất đẳng thức nghiêm ngặt `>`).",
        "3. Khi $p_{\\min} \\le \\tau < p_{\\max}$, miền điểm cắt cho phép cả hai nhãn về mặt lý thuyết (dù một mẫu hữu hạn vẫn có thể rơi về một phía).",
        "",
        f"- **Kiểm thử biên tự động:** `{len(n02_tests)}/{len(n02_tests)}` PASS (gồm $a>0$, $a=0$, $a<0$, $\\tau = p_{{\\min}}$, $\\tau = p_{{\\max}}$, toàn bộ dự phòng $V=\\emptyset$, phản ví dụ $a=1, b=0, \\tau=0{{,}}5$).",
        "- **Lưu ý phương pháp:** Chỉ lập luận trên miền điểm bị cắt `[-20, 20]` trong mã, không khôi phục điểm trước cắt từ giá trị bão hòa; không quy nguyên nhân nhân quả duy nhất cho $n=33$ khi chưa chạy đối chứng cỡ mẫu (`X01`).",
        "",
        "## Xác minh thực nghiệm trên 4 tập dữ liệu",
        "| Tập | LLM | $p_{\\min}$ lý thuyết | $p_{\\min}$ quan sát trên $V$ | $\\tau_{\\text{sys}}$ | $V$ / $FB$ | Sai khác `Luật A` trên $V$ | Sai khác `Luật A` toàn tập |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for dk, dname in [("internal", "Nội bộ"), ("phishplens", "PhishPLENS"), ("phishval", "PhishVal v3"), ("unseen_10035", "8-LLM âm (10.035)")]:
        for mn in ("Qwen", "Gemma"):
            e = n02_empirical[dk][mn]
            md2.append(
                f"| {dname} | {mn} | `{e['proposition']['p_min']:.6f}` | `{e['min_observed_p2_on_V']:.6f}` | `{TAU_SYS:.6f}` | "
                f"{e['n_valid_V']} / {e['n_fallback_FB']} | **{e['disagreements_with_RuleA_on_V']}** | {e['disagreements_with_RuleA_total']} |"
            )
    (OUT_DIR / "N02_bounded_score_proposition_and_tests.md").write_text("\n".join(md2) + "\n", encoding="utf-8")

    # N03 MD
    md3 = [
        "# N03 — Giới hạn sai số hai nhánh với cổng và quy tắc dự phòng cố định",
        "",
        f"- **Kiểm thử biên tự động:** `{len(n03_tests)}/{len(n03_tests)}` PASS (gồm $B < 0$, $B = 0$, tập thuần âm $N_1 = 0$ có dự phòng, không tách khối đồng điểm, đối chiếu vét cạn).",
        "",
        "## Bảng giới hạn tại ngân sách $\\alpha = 1\\%$ theo email",
        "| Tập | LLM | $N_0$ / $N_1$ | FP đóng + dự phòng | FN đóng + dự phòng | FP cho phép | Ngân sách còn $B$ | $\\text{FPR}_{\\min}$ lý tưởng | $\\text{Recall}_{\\max}$ lý tưởng | Khả thi FP 1% |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for dk, dname in [("internal", "Nội bộ"), ("phishplens", "PhishPLENS"), ("phishval", "PhishVal v3"), ("unseen_10035", "8-LLM âm (10.035)")]:
        for mn in ("Qwen", "Gemma"):
            r = n03_results[dk][mn]
            rec_s = f"{r['Recall_max_oracle']*100:.2f}%" if r["Recall_max_oracle"] is not None else "n.a."
            feas_s = "Còn khả năng" if r["feasible_under_alpha"] else "**Bất khả thi**"
            md3.append(
                f"| {dname} | {mn} | {r['n_neg']:,} / {r['n_pos']:,} | {r['closed']['FP']} + {r['fallback']['FP']} | "
                f"{r['closed']['FN']} + {r['fallback']['FN']} | {r['FP_allowed']} | **{r['B_remaining_fp_budget']}** | "
                f"{r['FPR_min_oracle']*100:.3f}% | {rec_s} | {feas_s} |"
            )
    (OUT_DIR / "N03_budget_bounds_4datasets.md").write_text("\n".join(md3) + "\n", encoding="utf-8")

    # N04 MD
    md4 = [
        "# N04 — Phân rã lỗi sửa được, lỗi gây mới và phần do dự phòng",
        "",
        "Đối chứng triển khai không LLM là `C1 hai ngưỡng` (nhánh đóng `0,080839`, nhánh mở `0,5`). Đối chứng chẩn đoán dùng cùng mặt nạ hợp lệ của LLM được tách riêng và **không** được gọi là hệ thống miễn chi phí.",
        "",
        "## Bảng phân rã theo nhánh và theo nhãn (so với `C1 hai ngưỡng`)",
        "| Tập | LLM | Nhánh $V$: Sửa FP / Mới FP / Sửa FN / Mới FN | Nhánh dự phòng $FB$: $\\Delta$FP / $\\Delta$FN | Tổng sửa / Tổng mới (Giảm ròng) | Khớp ma trận |",
        "|---|---|---|---:|---:|:---:|",
    ]
    for dk, dname in [("internal", "Nội bộ"), ("phishplens", "PhishPLENS"), ("phishval", "PhishVal v3"), ("unseen_10035", "8-LLM âm (10.035)")]:
        for mn in ("Qwen", "Gemma"):
            d4 = n04_results[dk][mn]["vs_TwoThr_C1_deployable"]
            ov = d4["overall"]
            bv = d4["by_branch"]["open_valid"]
            bf = d4["by_branch"]["open_fallback"]
            md4.append(
                f"| {dname} | {mn} | `-{bv['fixed_FP']} / +{bv['new_FP']}` FP ; `-{bv['fixed_FN']} / +{bv['new_FN']}` FN | "
                f"`{bf['delta_FP']:+d}` / `{bf['delta_FN']:+d}` | **{ov['fixed_total']} / {ov['new_total']}** (`{ov['net_error_reduction']:+d}`) | OK |"
            )
    (OUT_DIR / "N04_error_decomposition_fixed_new_fallback.md").write_text("\n".join(md4) + "\n", encoding="utf-8")

    # N05 MD
    md5 = [
        "# N05 — Đường biên ngưỡng đồng điểm và đối chứng xáo điểm (1.000 hoán vị)",
        "",
        "## 1. Đường biên ngưỡng bảo toàn khối đồng điểm (đối chiếu vét cạn 100% khớp)",
        "| Tập | LLM | Mức điểm (đỉnh khối đồng điểm; bão hòa ±20) | $B$ (1%) | TP cố định | TP thực tế ($z>0$) | TP tối đa theo điểm | TP lý tưởng $V$ | Khoảng cách thứ tự điểm | Khoảng cách chọn ngưỡng |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dk, dname in [("internal", "Nội bộ"), ("phishplens", "PhishPLENS"), ("phishval", "PhishVal v3")]:
        for mn in ("Qwen", "Gemma"):
            r = n05_results[dk][mn]
            fr = r["frontier"]
            tp_m = str(fr["TP_max_score"]) if fr["TP_max_score"] is not None else "bất khả thi"
            g_ord = str(r["gap_oracle_minus_score_max"]) if r["gap_oracle_minus_score_max"] is not None else "n.a."
            g_thr = str(r["gap_score_max_minus_actual"]) if r["gap_score_max_minus_actual"] is not None else "n.a."
            md5.append(
                f"| {dname} | {mn} | {fr['n_distinct_levels']} (max {fr['max_tie_block_size']}; +20:{fr['n_at_clip_pos20']}, -20:{fr['n_at_clip_neg20']}) | "
                f"{r['B_remaining_fp_budget']} | {r['TP_fixed']} | {r['TP_actual_decoupled']} | {tp_m} | {r['TP_oracle_on_V']} | {g_ord} | {g_thr} |"
            )

    md5 += [
        "",
        "## 2. Đối chứng xáo điểm trên $V$ (`1.000` hoán vị, seed `20261213`, giữ nguyên lượng cảnh báo tại $z>0$)",
        "> **Lưu ý:** Hoán vị từng dòng phá cấu trúc cụm; cột tỷ lệ đuôi chỉ dùng mô tả khả năng phân hạng của điểm số trên $V$, không làm kiểm định ý nghĩa theo cụm.",
        "",
        "| Tập | LLM | $|V|$ (dương / âm) | Cảnh báo $z>0$ | $\\text{TP}_V$ quan sát | Xáo toàn $V$: TB ± SD (đuôi ≥ quan sát) | Xáo theo nguồn con: TB ± SD (đuôi ≥ quan sát) |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for dk, dname in [("internal", "Nội bộ"), ("phishplens", "PhishPLENS"), ("phishval", "PhishVal v3")]:
        for mn in ("Qwen", "Gemma"):
            p = n05_results[dk][mn]["permutation_1000"]
            g0 = p["global_permutation"]
            gs = p["source_stratified_permutation"]
            md5.append(
                f"| {dname} | {mn} | {p['n_valid_V']} ({p['n_pos_V']} / {p['n_neg_V']}) | {p['n_alerts_at_z_gt_0']} | **{p['obs_TP_V']}** | "
                f"{g0['mean_tp_v']:.2f} ± {g0['std_tp_v']:.2f} (`{g0['tail_ge_obs_fraction']:.4f}`) | "
                f"{gs['mean_tp_v']:.2f} ± {gs['std_tp_v']:.2f} (`{gs['tail_ge_obs_fraction']:.4f}`) |"
            )
    (OUT_DIR / "N05_threshold_frontier_and_permutation.md").write_text("\n".join(md5) + "\n", encoding="utf-8")

    print("[N02] PASS:", len(n02_tests), "unit tests; 0 disagreements on V across all 4 datasets x 2 models.")
    print("[N03] PASS:", len(n03_tests), "unit tests; exact match with Excel Giới hạn across all 4 datasets.")
    print("[N04] PASS: exact fixed/new/fallback reconciliation across all 4 datasets x 2 models.")
    print("[N05] PASS: brute-force frontier verified 100%; 1,000 global + source-stratified permutations complete.")
    for dk in ("internal", "phishplens", "phishval"):
        for mn in ("Qwen", "Gemma"):
            p = n05_results[dk][mn]["permutation_1000"]
            print(f"  [N05-PERM] {dk:10s} {mn:5s}: obs_TP_V={p['obs_TP_V']}/{p['n_pos_V']} | glob_mean={p['global_permutation']['mean_tp_v']:.2f} (tail={p['global_permutation']['tail_ge_obs_fraction']:.4f}) | strat_mean={p['source_stratified_permutation']['mean_tp_v']:.2f} (tail={p['source_stratified_permutation']['tail_ge_obs_fraction']:.4f})")


if __name__ == "__main__":
    main()
