"""
Round 6 P1 Statistical Analysis: S02 (50,000 paired 2-stratum cluster bootstrap + Bonferroni 99.375% + 3-seed stability)
and S03 (Sensitivity by source, crafted/conflicts removal, ham vs spam, leave-one-FP-cluster-out, pure-neg vs mixed clusters).
Reads directly from R01 minimal CSVs so every S02/S03 result is reproducible from the zero-text bundle.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(r"C:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat")
BUNDLE_DIR = BASE / "round6_deliverables" / "round6_repro_bundle"
DATA_DIR = BUNDLE_DIR / "data"
OUT_DIR = BASE / "round6_deliverables" / "artifacts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PARAMS = json.loads((BUNDLE_DIR / "frozen_params.json").read_text(encoding="utf-8"))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def compute_policy_preds(df: pd.DataFrame) -> dict[str, np.ndarray]:
    p1 = df["c1_prob"].values.astype(float)
    g = df["gate_open"].values.astype(int)
    qv = df["q_valid"].values.astype(int)
    qz = np.clip(df["q_logit_diff"].values.astype(float), PARAMS["clip_bounds"][0], PARAMS["clip_bounds"][1])
    gv = df["g_valid"].values.astype(int)
    gz = np.clip(df["g_logit_diff"].values.astype(float), PARAMS["clip_bounds"][0], PARAMS["clip_bounds"][1])

    t072 = PARAMS["tau_c1_cp95"]
    t081 = PARAMS["tau_sys_closed"]
    t231 = PARAMS["tau_c1_val1"]
    t050 = PARAMS["tau_open_c1_twothr"]
    qp2 = sigmoid(PARAMS["platt"]["Qwen"]["a"] * qz + PARAMS["platt"]["Qwen"]["b"])
    gp2 = sigmoid(PARAMS["platt"]["Gemma"]["a"] * gz + PARAMS["platt"]["Gemma"]["b"])

    return {
        "C1_0.072410": (p1 > t072).astype(np.int8),
        "C1_0.080839": (p1 > t081).astype(np.int8),
        "C1_0.231081": (p1 > t231).astype(np.int8),
        "Rule_A": np.where(g == 1, 1, (p1 > t081)).astype(np.int8),
        "Qwen_Locked": np.where(g == 0, p1 > t081, np.where(qv == 1, qp2 > t081, p1 > t081)).astype(np.int8),
        "Gemma_Locked": np.where(g == 0, p1 > t081, np.where(gv == 1, gp2 > t081, p1 > t081)).astype(np.int8),
        "TwoThr_C1": np.where(g == 0, p1 > t081, p1 > t050).astype(np.int8),
        "Qwen_Decoupled": np.where(g == 0, p1 > t081, np.where(qv == 1, qz > 0.0, p1 > t081)).astype(np.int8),
        "Gemma_Decoupled": np.where(g == 0, p1 > t081, np.where(gv == 1, gz > 0.0, p1 > t081)).astype(np.int8),
    }


def metrics_from_cm_arrays(tp: np.ndarray, fp: np.ndarray, tn: np.ndarray, fn: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Macro-F1 = TP/(2TP+FP+FN) + TN/(2TN+FP+FN) (exact formula in protocol section 3)
    d1 = 2.0 * tp + fp + fn
    d0 = 2.0 * tn + fp + fn
    f1_pos = np.where(d1 > 0, (2.0 * tp) / d1, 0.0)
    f1_neg = np.where(d0 > 0, (2.0 * tn) / d0, 0.0)
    mf1 = 0.5 * (f1_pos + f1_neg)
    fpr = np.where((fp + tn) > 0, fp / (fp + tn), np.nan)
    rec = np.where((tp + fn) > 0, tp / (tp + fn), np.nan)
    return mf1, fpr, rec


def point_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    mf1, fpr, rec = metrics_from_cm_arrays(np.array([tp], float), np.array([fp], float), np.array([tn], float), np.array([fn], float))
    return {
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "FPR": None if np.isnan(fpr[0]) else float(fpr[0]),
        "Recall": None if np.isnan(rec[0]) else float(rec[0]),
        "Macro_F1": float(mf1[0]),
    }


def paired_cluster_bootstrap(
    df: pd.DataFrame,
    preds: dict[str, np.ndarray],
    comparisons: list[tuple[str, str]],
    single_policies_for_fpr: list[str],
    n_boot: int,
    seed: int,
    chunk_size: int = 2000,
) -> dict:
    """
    Exact 2-stratum paired cluster bootstrap:
      Stratum 1 = clusters with >= 1 positive row
      Stratum 0 = pure-negative clusters (0 positive rows)
    Draws M1 clusters w/ replacement from Stratum 1 and M0 from Stratum 0 (shared across all policies).
    """
    y = df["label"].values.astype(np.int8)
    cids, inv = np.unique(df["cluster_anon"].values.astype(str), return_inverse=True)
    n_cl = len(cids)
    cl_pos = np.bincount(inv, weights=y, minlength=n_cl)
    idx_s1 = np.where(cl_pos > 0)[0]
    idx_s0 = np.where(cl_pos == 0)[0]
    m1, m0 = len(idx_s1), len(idx_s0)

    needed_pols = sorted({p for pair in comparisons for p in pair} | set(single_policies_for_fpr))
    # Pre-aggregate per-cluster (TP, FP, TN, FN) for each policy split by stratum
    s1_cm = {}
    s0_cm = {}
    cl_preds_full = {}
    for pol in needed_pols:
        pr = preds[pol]
        tp_c = np.bincount(inv, weights=((y == 1) & (pr == 1)).astype(np.int32), minlength=n_cl).astype(np.float64)
        fp_c = np.bincount(inv, weights=((y == 0) & (pr == 1)).astype(np.int32), minlength=n_cl).astype(np.float64)
        tn_c = np.bincount(inv, weights=((y == 0) & (pr == 0)).astype(np.int32), minlength=n_cl).astype(np.float64)
        fn_c = np.bincount(inv, weights=((y == 1) & (pr == 0)).astype(np.int32), minlength=n_cl).astype(np.float64)
        mat = np.column_stack([tp_c, fp_c, tn_c, fn_c])
        cl_preds_full[pol] = mat
        s1_cm[pol] = mat[idx_s1]  # (m1, 4)
        s0_cm[pol] = mat[idx_s0]  # (m0, 4)

    # Discordant clusters count per comparison
    discordant_counts = {}
    for pa, pb in comparisons:
        diff_mask = np.any(cl_preds_full[pa] != cl_preds_full[pb], axis=1)
        discordant_counts[(pa, pb)] = int(diff_mask.sum())

    # Allocate output arrays
    out_dmf1 = {pair: np.empty(n_boot, dtype=np.float64) for pair in comparisons}
    out_dfpr = {pair: np.empty(n_boot, dtype=np.float64) for pair in comparisons}
    out_drec = {pair: np.empty(n_boot, dtype=np.float64) for pair in comparisons}
    out_single_fpr = {pol: np.empty(n_boot, dtype=np.float64) for pol in single_policies_for_fpr}

    rng = np.random.default_rng(seed)
    p1_vec = np.full(m1, 1.0 / m1, dtype=np.float64) if m1 > 0 else None
    p0_vec = np.full(m0, 1.0 / m0, dtype=np.float64) if m0 > 0 else None

    # Adjust chunk size for memory if n_cl is large (e.g., 12,614)
    eff_chunk = min(chunk_size, 500) if n_cl > 2000 else chunk_size

    pos = 0
    while pos < n_boot:
        c = min(eff_chunk, n_boot - pos)
        w1 = rng.multinomial(m1, p1_vec, size=c).astype(np.float64) if m1 > 0 else None
        w0 = rng.multinomial(m0, p0_vec, size=c).astype(np.float64) if m0 > 0 else None

        pol_metrics = {}
        for pol in needed_pols:
            tot = np.zeros((c, 4), dtype=np.float64)
            if m1 > 0:
                tot += w1 @ s1_cm[pol]
            if m0 > 0:
                tot += w0 @ s0_cm[pol]
            pol_metrics[pol] = metrics_from_cm_arrays(tot[:, 0], tot[:, 1], tot[:, 2], tot[:, 3])

        for pair in comparisons:
            pa, pb = pair
            ma, fpra, reca = pol_metrics[pa]
            mb, fprb, recb = pol_metrics[pb]
            out_dmf1[pair][pos : pos + c] = (ma - mb) * 100.0
            out_dfpr[pair][pos : pos + c] = (fpra - fprb) * 100.0
            out_drec[pair][pos : pos + c] = (reca - recb) * 100.0

        for pol in single_policies_for_fpr:
            out_single_fpr[pol][pos : pos + c] = pol_metrics[pol][1] * 100.0

        pos += c

    def _ci_dict(arr: np.ndarray, point_val: float) -> dict:
        q95 = np.percentile(arr, [2.5, 97.5])
        qbonf = np.percentile(arr, [0.3125, 99.6875])  # 99.375% two-sided for 8 comparisons
        return {
            "point_pp": float(point_val),
            "ci95_pp": [float(q95[0]), float(q95[1])],
            "ci99375_bonf8_pp": [float(qbonf[0]), float(qbonf[1])],
            "boot_mean_pp": float(arr.mean()),
            "boot_sd_pp": float(arr.std(ddof=1)),
            "ci95_excludes_zero": bool((q95[0] > 0.0) or (q95[1] < 0.0)),
            "ci99375_excludes_zero": bool((qbonf[0] > 0.0) or (qbonf[1] < 0.0)),
        }

    comp_res = {}
    for pa, pb in comparisons:
        pma = point_metrics(y, preds[pa])
        pmb = point_metrics(y, preds[pb])
        key = f"{pa}__minus__{pb}"
        comp_res[key] = {
            "policy_a": pa,
            "policy_b": pb,
            "n_clusters_total": n_cl,
            "n_clusters_stratum_pos": m1,
            "n_clusters_stratum_pure_neg": m0,
            "n_discordant_clusters": discordant_counts[(pa, pb)],
            "delta_FP": pma["FP"] - pmb["FP"],
            "delta_FN": pma["FN"] - pmb["FN"],
            "delta_Macro_F1": _ci_dict(out_dmf1[(pa, pb)], (pma["Macro_F1"] - pmb["Macro_F1"]) * 100.0),
            "delta_FPR": _ci_dict(out_dfpr[(pa, pb)], (pma["FPR"] - pmb["FPR"]) * 100.0),
            "delta_Recall": _ci_dict(out_drec[(pa, pb)], (pma["Recall"] - pmb["Recall"]) * 100.0),
        }

    single_res = {}
    for pol in single_policies_for_fpr:
        pm = point_metrics(y, preds[pol])
        single_res[pol] = _ci_dict(out_single_fpr[pol], pm["FPR"] * 100.0)

    return {"n_boot": n_boot, "seed": seed, "comparisons": comp_res, "single_policy_fpr": single_res}


def cluster_unit_breakdown(df: pd.DataFrame, preds: dict[str, np.ndarray], policies: list[str]) -> dict:
    """
    Separates:
      - Email-level FPR = FP / N0
      - Pure-negative cluster FPR = (pure-neg clusters with >=1 FP) / (total pure-neg clusters)
      - Mixed clusters table = separate count of mixed clusters, rows, neg rows, pos rows, and FP/FN inside mixed clusters!
    """
    y = df["label"].values.astype(int)
    cids = df["cluster_anon"].values.astype(str)
    g = pd.DataFrame({"c": cids, "y": y}).groupby("c")["y"].agg(["count", "sum"])
    pure_neg_set = set(g[g["sum"] == 0].index)
    pure_pos_set = set(g[g["sum"] == g["count"]].index)
    mixed_set = set(g[(g["sum"] > 0) & (g["sum"] < g["count"])].index)

    is_pure_neg = df["cluster_anon"].isin(pure_neg_set).values
    is_mixed = df["cluster_anon"].isin(mixed_set).values

    out = {
        "n_rows": int(len(df)),
        "n_pos": int((y == 1).sum()),
        "n_neg": int((y == 0).sum()),
        "n_clusters_total": int(len(g)),
        "n_pure_neg_clusters": int(len(pure_neg_set)),
        "n_pure_pos_clusters": int(len(pure_pos_set)),
        "n_mixed_clusters": int(len(mixed_set)),
        "mixed_rows_total": int(is_mixed.sum()),
        "mixed_neg_rows": int(((y == 0) & is_mixed).sum()),
        "mixed_pos_rows": int(((y == 1) & is_mixed).sum()),
        "by_policy": {},
    }
    for pol in policies:
        pr = preds[pol]
        fp_all = int(((y == 0) & (pr == 1)).sum())
        n0 = int((y == 0).sum())
        # Pure-neg clusters with >=1 FP
        pn_fp_clusters = int(len(set(cids[is_pure_neg & (pr == 1)])))
        # Mixed clusters with >=1 FP on negative rows inside mixed clusters
        mx_fp_rows = int(((y == 0) & is_mixed & (pr == 1)).sum())
        mx_fn_rows = int(((y == 1) & is_mixed & (pr == 0)).sum())
        mx_fp_clusters = int(len(set(cids[is_mixed & (y == 0) & (pr == 1)])))
        out["by_policy"][pol] = {
            "row_FP": fp_all,
            "row_FPR_pct": float(fp_all / n0 * 100.0) if n0 > 0 else None,
            "pure_neg_FP_clusters": pn_fp_clusters,
            "pure_neg_cluster_FPR_pct": float(pn_fp_clusters / len(pure_neg_set) * 100.0) if len(pure_neg_set) > 0 else None,
            "mixed_FP_rows": mx_fp_rows,
            "mixed_FN_rows": mx_fn_rows,
            "mixed_FP_clusters": mx_fp_clusters,
        }
    return out


def main():
    t0 = time.time()
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    df_int = pd.read_csv(DATA_DIR / "internal_18575_minimal.csv")
    df_pl = pd.read_csv(DATA_DIR / "phishplens_755_minimal.csv")
    df_pv = pd.read_csv(DATA_DIR / "phishval_2000_minimal.csv")
    df_un = pd.read_csv(DATA_DIR / "unseen_8llm_10035_minimal.csv")

    preds_int = compute_policy_preds(df_int)
    preds_pl = compute_policy_preds(df_pl)
    preds_pv = compute_policy_preds(df_pv)
    preds_un = compute_policy_preds(df_un)

    # ---------------- S02: Primary 8-comparison table (B=50,000, seed 20261213 + 3-seed stability) ----------------
    ext_comps = [
        ("Qwen_Decoupled", "TwoThr_C1"),
        ("Gemma_Decoupled", "TwoThr_C1"),
        ("Qwen_Decoupled", "C1_0.072410"),
        ("Gemma_Decoupled", "C1_0.072410"),
        # Secondary single-C1 & fail-open comparisons
        ("Qwen_Decoupled", "C1_0.080839"),
        ("Gemma_Decoupled", "C1_0.080839"),
        ("Qwen_Decoupled", "C1_0.231081"),
        ("Gemma_Decoupled", "C1_0.231081"),
        ("Qwen_Locked", "C1_0.080839"),
    ]
    single_fpr_pols = ["C1_0.072410", "C1_0.080839", "TwoThr_C1", "Qwen_Decoupled", "Gemma_Decoupled", "Qwen_Locked"]

    print("[S02] Running B=50,000 paired cluster bootstrap on PhishPLENS & PhishVal (3 seeds for stability)...")
    pl_seeds = {}
    pv_seeds = {}
    for sd in (20261213, 20261214, 20261215):
        pl_seeds[sd] = paired_cluster_bootstrap(df_pl, preds_pl, ext_comps, single_fpr_pols, n_boot=50000, seed=sd)
        pv_seeds[sd] = paired_cluster_bootstrap(df_pv, preds_pv, ext_comps, single_fpr_pols, n_boot=50000, seed=sd)

    # Compute 3-seed stability max drift on primary 8 comparisons (Bonferroni 99.375% endpoints)
    primary_8_keys = [
        ("phishplens", "Qwen_Decoupled__minus__TwoThr_C1"),
        ("phishplens", "Gemma_Decoupled__minus__TwoThr_C1"),
        ("phishplens", "Qwen_Decoupled__minus__C1_0.072410"),
        ("phishplens", "Gemma_Decoupled__minus__C1_0.072410"),
        ("phishval", "Qwen_Decoupled__minus__TwoThr_C1"),
        ("phishval", "Gemma_Decoupled__minus__TwoThr_C1"),
        ("phishval", "Qwen_Decoupled__minus__C1_0.072410"),
        ("phishval", "Gemma_Decoupled__minus__C1_0.072410"),
    ]
    stability_summary = {}
    for dk, ckey in primary_8_keys:
        src_map = pl_seeds if dk == "phishplens" else pv_seeds
        lows95 = [src_map[s]["comparisons"][ckey]["delta_Macro_F1"]["ci95_pp"][0] for s in (20261213, 20261214, 20261215)]
        highs95 = [src_map[s]["comparisons"][ckey]["delta_Macro_F1"]["ci95_pp"][1] for s in (20261213, 20261214, 20261215)]
        lowsB = [src_map[s]["comparisons"][ckey]["delta_Macro_F1"]["ci99375_bonf8_pp"][0] for s in (20261213, 20261214, 20261215)]
        highsB = [src_map[s]["comparisons"][ckey]["delta_Macro_F1"]["ci99375_bonf8_pp"][1] for s in (20261213, 20261214, 20261215)]
        stability_summary[f"{dk}::{ckey}"] = {
            "max_drift_ci95_pp": float(max(max(lows95) - min(lows95), max(highs95) - min(highs95))),
            "max_drift_ci99375_pp": float(max(max(lowsB) - min(lowsB), max(highsB) - min(highsB))),
            "ci99375_by_seed": {str(s): src_map[s]["comparisons"][ckey]["delta_Macro_F1"]["ci99375_bonf8_pp"] for s in (20261213, 20261214, 20261215)},
        }

    print(f"[S02] Running B=50,000 paired cluster bootstrap on Internal (18,575 / 12,614 clusters, seed 20261213)...")
    int_comps = [
        ("Qwen_Decoupled", "TwoThr_C1"),
        ("Gemma_Decoupled", "TwoThr_C1"),
        ("Qwen_Decoupled", "C1_0.072410"),
        ("Gemma_Decoupled", "C1_0.072410"),
        ("Qwen_Decoupled", "C1_0.080839"),
        ("Gemma_Decoupled", "C1_0.080839"),
        ("Qwen_Decoupled", "C1_0.231081"),
        ("Gemma_Decoupled", "C1_0.231081"),
    ]
    int_boot = paired_cluster_bootstrap(df_int, preds_int, int_comps, single_fpr_pols, n_boot=50000, seed=20261213, chunk_size=500)

    s02_out = {
        "task_id": "S02",
        "generated_utc": now_utc,
        "protocol_tag": "RETROSPECTIVE_FIXED_CHECKPOINT_CLUSTER_BOOTSTRAP",
        "n_boot": 50000,
        "primary_seed": 20261213,
        "stability_seeds": [20261213, 20261214, 20261215],
        "phishplens_primary": pl_seeds[20261213],
        "phishval_primary": pv_seeds[20261213],
        "internal_retrospective": int_boot,
        "three_seed_stability_primary_8": stability_summary,
    }
    (OUT_DIR / "S02_paired_bootstrap_50k.json").write_text(json.dumps(s02_out, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---------------- S03: Sensitivity Suite ----------------
    print("[S03] Computing sensitivity breakdowns (crafted/conflicts removal, ham/spam, PhishVal split, LOO-FP-cluster, pure-neg vs mixed clusters)...")
    core_pols = ["C1_0.072410", "C1_0.080839", "Rule_A", "TwoThr_C1", "Qwen_Decoupled", "Gemma_Decoupled"]

    def eval_subset(df_sub: pd.DataFrame, pols: list[str]) -> dict:
        pr = compute_policy_preds(df_sub)
        y = df_sub["label"].values.astype(int)
        res = {
            "n_rows": int(len(df_sub)),
            "n_pos": int((y == 1).sum()),
            "n_neg": int((y == 0).sum()),
            "n_clusters": int(df_sub["cluster_anon"].nunique()),
            "policies": {p: point_metrics(y, pr[p]) for p in pols},
        }
        return res

    # PhishPLENS subsets
    pl_sens = {
        "full_755": eval_subset(df_pl, core_pols),
        "drop_111_crafted_644": eval_subset(df_pl[df_pl["source_stratum"] != "crafted"].reset_index(drop=True), core_pols),
        "drop_6_conflicts_749": eval_subset(df_pl[df_pl["is_conflict_text_pair"] == 0].reset_index(drop=True), core_pols),
        "drop_crafted_and_conflicts_638": eval_subset(df_pl[(df_pl["source_stratum"] != "crafted") & (df_pl["is_conflict_text_pair"] == 0)].reset_index(drop=True), core_pols),
        "by_source_subset": {
            s: eval_subset(df_pl[df_pl["source_stratum"] == s].reset_index(drop=True), core_pols)
            for s in ["university", "private", "crafted"]
        },
        "by_lang_bucket": {
            lb: eval_subset(df_pl[df_pl["lang_bucket"] == lb].reset_index(drop=True), core_pols)
            for lb in ["pl", "en", "other"]
        },
        "neg_split_ham_vs_spam": {},
    }
    for cls_name in ["ham", "spam"]:
        sub = df_pl[df_pl["orig_class_3way"] == cls_name].reset_index(drop=True)
        pr = compute_policy_preds(sub)
        pl_sens["neg_split_ham_vs_spam"][cls_name] = {
            "n_neg": int(len(sub)),
            "n_clusters": int(sub["cluster_anon"].nunique()),
            "policies": {p: {"FP": int((pr[p] == 1).sum()), "FPR_pct": float((pr[p] == 1).mean() * 100.0)} for p in core_pols},
        }

    # Verify exact crafted-removed FPR counts from plan (52/267 TwoThr, 42/267 Qwen, 29/267 Gemma)
    assert pl_sens["drop_111_crafted_644"]["policies"]["TwoThr_C1"]["FP"] == 52
    assert pl_sens["drop_111_crafted_644"]["policies"]["Qwen_Decoupled"]["FP"] == 42
    assert pl_sens["drop_111_crafted_644"]["policies"]["Gemma_Decoupled"]["FP"] == 29

    # PhishVal v3 subsets
    pv_sens = {
        "full_2000": eval_subset(df_pv, core_pols),
        "original_v1_100": eval_subset(df_pv[df_pv["source_stratum"] == "original_v1"].reset_index(drop=True), core_pols),
        "generated_v3_1900": eval_subset(df_pv[df_pv["source_stratum"] == "generated_v3"].reset_index(drop=True), core_pols),
    }

    # Leave-one-FP-cluster-out on PhishVal v3 (for decoupled Qwen/Gemma FP clusters) & PhishPLENS (top FP clusters under Qwen_Decoupled)
    def leave_one_fp_cluster_out(df: pd.DataFrame, target_pol: str, max_clusters: int = 10) -> list[dict]:
        pr_full = compute_policy_preds(df)
        y_full = df["label"].values.astype(int)
        fp_mask = (y_full == 0) & (pr_full[target_pol] == 1)
        fp_cl_counts = df.loc[fp_mask, "cluster_anon"].value_counts()
        rows = []
        for cl_id, fp_cnt in fp_cl_counts.head(max_clusters).items():
            sub = df[df["cluster_anon"] != cl_id].reset_index(drop=True)
            pr_sub = compute_policy_preds(sub)
            y_sub = sub["label"].values.astype(int)
            pm_q = point_metrics(y_sub, pr_sub["Qwen_Decoupled"])
            pm_g = point_metrics(y_sub, pr_sub["Gemma_Decoupled"])
            pm_2t = point_metrics(y_sub, pr_sub["TwoThr_C1"])
            pm_c1 = point_metrics(y_sub, pr_sub["C1_0.072410"])
            cl_rows = df[df["cluster_anon"] == cl_id]
            rows.append({
                "dropped_cluster": str(cl_id),
                "cluster_source_stratum": str(cl_rows["source_stratum"].iloc[0]),
                "cluster_total_rows": int(len(cl_rows)),
                "cluster_neg_rows": int((cl_rows["label"] == 0).sum()),
                "cluster_FP_under_target": int(fp_cnt),
                "remaining_n_neg": int((y_sub == 0).sum()),
                "Qwen_FPR_pct": pm_q["FPR"] * 100.0,
                "Gemma_FPR_pct": pm_g["FPR"] * 100.0,
                "Qwen_minus_TwoThr_MF1_pp": (pm_q["Macro_F1"] - pm_2t["Macro_F1"]) * 100.0,
                "Gemma_minus_TwoThr_MF1_pp": (pm_g["Macro_F1"] - pm_2t["Macro_F1"]) * 100.0,
                "Qwen_minus_C1_072_MF1_pp": (pm_q["Macro_F1"] - pm_c1["Macro_F1"]) * 100.0,
            })
        return rows

    loo_pv = leave_one_fp_cluster_out(df_pv, "Qwen_Decoupled", max_clusters=10)
    loo_pl = leave_one_fp_cluster_out(df_pl, "Qwen_Decoupled", max_clusters=10)

    # Row vs pure-negative cluster vs mixed cluster across ALL 4 datasets
    unit_tables = {
        "internal": cluster_unit_breakdown(df_int, preds_int, core_pols),
        "phishplens": cluster_unit_breakdown(df_pl, preds_pl, core_pols),
        "phishval": cluster_unit_breakdown(df_pv, preds_pv, core_pols),
        "unseen_10035": cluster_unit_breakdown(df_un, preds_un, core_pols),
    }

    s03_out = {
        "task_id": "S03",
        "generated_utc": now_utc,
        "phishplens_sensitivity": pl_sens,
        "phishval_sensitivity": pv_sens,
        "leave_one_fp_cluster_out": {"phishval_all_fp_clusters": loo_pv, "phishplens_top10_fp_clusters": loo_pl},
        "row_vs_pure_neg_cluster_vs_mixed": unit_tables,
    }
    (OUT_DIR / "S03_sensitivity_and_cluster_units.json").write_text(json.dumps(s03_out, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---------------- Write S02 Markdown ----------------
    md2 = [
        "# S02 — So sánh ghép cặp theo cụm (`B = 50.000`, hai tầng) với `C1 hai ngưỡng` và `C1 đơn`",
        "",
        "- **Đơn vị lấy mẫu lại:** cụm (`cluster_anon`), chia 2 tầng (cụm có ≥1 dương; cụm thuần âm), rút ghép cặp dùng chung lượt rút cho mọi cấu hình (`seed = 20261213`, kiểm ổn định với `20261214` và `20261215`).",
        "- **Bản chất suy luận:** Phân tích **hồi cứu** có điều kiện trên 1 checkpoint cố định (không đại diện cho biến thiên huấn luyện lại; hiệu chỉnh Bonferroni không xóa tính hồi cứu).",
        "",
        "## 1. Bảng đồng thời 8 hiệu số chính trên hai tập ngoài (không gộp miền)",
        "| Tập | So sánh (`LLM − đối chứng`) | Cụm bất đồng / tổng | $\\Delta$FP / $\\Delta$FN | $\\Delta$Macro-F1 (điểm %) | KTC 95% | KTC Bonferroni 99,375% | Sai lệch 3 seed (99,375%) | $\\Delta$FPR (KTC 95%) | $\\Delta$Recall (KTC 95%) |",
        "|---|---|---:|---:|---:|---|---|---:|---|---|",
    ]
    for dk, dname in [("phishplens", "PhishPLENS"), ("phishval", "PhishVal v3")]:
        src = pl_seeds[20261213]["comparisons"] if dk == "phishplens" else pv_seeds[20261213]["comparisons"]
        for ckey, label in [
            ("Qwen_Decoupled__minus__TwoThr_C1", "Qwen tách − C1 hai ngưỡng"),
            ("Gemma_Decoupled__minus__TwoThr_C1", "Gemma tách − C1 hai ngưỡng"),
            ("Qwen_Decoupled__minus__C1_0.072410", "Qwen tách − C1 đơn 0,072410"),
            ("Gemma_Decoupled__minus__C1_0.072410", "Gemma tách − C1 đơn 0,072410"),
        ]:
            c = src[ckey]
            mf = c["delta_Macro_F1"]
            fp = c["delta_FPR"]
            rc = c["delta_Recall"]
            drift = stability_summary[f"{dk}::{ckey}"]["max_drift_ci99375_pp"]
            md2.append(
                f"| {dname} | {label} | {c['n_discordant_clusters']} / {c['n_clusters_total']} | "
                f"`{c['delta_FP']:+d}` / `{c['delta_FN']:+d}` | **`{mf['point_pp']:+.2f}`** | "
                f"`[{mf['ci95_pp'][0]:+.2f}, {mf['ci95_pp'][1]:+.2f}]` | "
                f"`[{mf['ci99375_bonf8_pp'][0]:+.2f}, {mf['ci99375_bonf8_pp'][1]:+.2f}]` | "
                f"`{drift:.3f}` pp | "
                f"`{fp['point_pp']:+.2f}` `[{fp['ci95_pp'][0]:+.2f}, {fp['ci95_pp'][1]:+.2f}]` | "
                f"`{rc['point_pp']:+.2f}` `[{rc['ci95_pp'][0]:+.2f}, {rc['ci95_pp'][1]:+.2f}]` |"
            )

    md2 += [
        "",
        "## 2. Đối chứng phụ (`C1 đơn 0,080839` và `0,231081`) và tập nội bộ (hồi cứu)",
        "| Tập | So sánh | Cụm bất đồng / tổng | $\\Delta$FP / $\\Delta$FN | $\\Delta$Macro-F1 (KTC 95%) | $\\Delta$FPR (KTC 95%) | $\\Delta$Recall (KTC 95%) |",
        "|---|---|---:|---:|---|---|---|",
    ]
    for dk, dname, src in [
        ("phishplens", "PhishPLENS", pl_seeds[20261213]["comparisons"]),
        ("phishval", "PhishVal v3", pv_seeds[20261213]["comparisons"]),
        ("internal", "Nội bộ (hồi cứu)", int_boot["comparisons"]),
    ]:
        for ckey, c in src.items():
            if dk != "internal" and ckey in {
                "Qwen_Decoupled__minus__TwoThr_C1", "Gemma_Decoupled__minus__TwoThr_C1",
                "Qwen_Decoupled__minus__C1_0.072410", "Gemma_Decoupled__minus__C1_0.072410",
            }:
                continue
            mf, fp, rc = c["delta_Macro_F1"], c["delta_FPR"], c["delta_Recall"]
            md2.append(
                f"| {dname} | `{c['policy_a']} − {c['policy_b']}` | {c['n_discordant_clusters']} / {c['n_clusters_total']} | "
                f"`{c['delta_FP']:+d}` / `{c['delta_FN']:+d}` | "
                f"`{mf['point_pp']:+.2f}` `[{mf['ci95_pp'][0]:+.2f}, {mf['ci95_pp'][1]:+.2f}]` | "
                f"`{fp['point_pp']:+.2f}` `[{fp['ci95_pp'][0]:+.2f}, {fp['ci95_pp'][1]:+.2f}]` | "
                f"`{rc['point_pp']:+.2f}` `[{rc['ci95_pp'][0]:+.2f}, {rc['ci95_pp'][1]:+.2f}]` |"
            )

    md2 += [
        "",
        "## 3. Khoảng bất định FPR đơn lẻ của các cấu hình tách ngưỡng trên hai tập ngoài (`B = 50.000`)",
        f"- **PhishVal v3 (`0,80%`, `8/1.000` FP nằm trong đúng `3/36` cụm thuần âm):** Qwen tách `KTC 95% = [{pv_seeds[20261213]['single_policy_fpr']['Qwen_Decoupled']['ci95_pp'][0]:.2f}%, {pv_seeds[20261213]['single_policy_fpr']['Qwen_Decoupled']['ci95_pp'][1]:.2f}%]`; Gemma tách `KTC 95% = [{pv_seeds[20261213]['single_policy_fpr']['Gemma_Decoupled']['ci95_pp'][0]:.2f}%, {pv_seeds[20261213]['single_policy_fpr']['Gemma_Decoupled']['ci95_pp'][1]:.2f}%]`. Đầu trên vượt xa 1% nên **không** đủ chứng nhận trần rủi ro 1% ngoài mẫu.",
        f"- **PhishPLENS:** Qwen tách `11,38%` (`KTC 95% = [{pl_seeds[20261213]['single_policy_fpr']['Qwen_Decoupled']['ci95_pp'][0]:.2f}%, {pl_seeds[20261213]['single_policy_fpr']['Qwen_Decoupled']['ci95_pp'][1]:.2f}%]`); Gemma tách `7,94%` (`KTC 95% = [{pl_seeds[20261213]['single_policy_fpr']['Gemma_Decoupled']['ci95_pp'][0]:.2f}%, {pl_seeds[20261213]['single_policy_fpr']['Gemma_Decoupled']['ci95_pp'][1]:.2f}%]`).",
    ]
    (OUT_DIR / "S02_paired_bootstrap_50k.md").write_text("\n".join(md2) + "\n", encoding="utf-8")

    # ---------------- Write S03 Markdown ----------------
    md3 = [
        "# S03 — Phân tích độ nhạy theo nguồn, xung đột nhãn, bỏ từng cụm FP và đơn vị cụm",
        "",
        "## 1. Độ nhạy trên PhishPLENS (giữ nguyên gốc vs bỏ 111 thư soạn vs bỏ 6 dòng xung đột)",
        "| Phiên bản tập | $N$ ($N_1 / N_0$) | `C1 0,072` FP / FPR / MF1 | `C1 hai ngưỡng` FP / FPR / MF1 | `Qwen tách` FP / FPR / MF1 | `Gemma tách` FP / FPR / MF1 |",
        "|---|---:|---|---|---|---|",
    ]
    for k, lbl in [
        ("full_755", "Gốc đầy đủ (`755`)"),
        ("drop_111_crafted_644", "Bỏ 111 thư `crafted` (`644`)"),
        ("drop_6_conflicts_749", "Bỏ 6 dòng xung đột (`749`)"),
        ("drop_crafted_and_conflicts_638", "Bỏ cả `crafted` + xung đột (`638`)"),
    ]:
        s = pl_sens[k]
        def _fmt(pol):
            p = s["policies"][pol]
            return f"{p['FP']} / {p['FPR']*100:.2f}% / {p['Macro_F1']*100:.2f}%"
        md3.append(f"| {lbl} | {s['n_rows']} ({s['n_pos']}/{s['n_neg']}) | {_fmt('C1_0.072410')} | {_fmt('TwoThr_C1')} | {_fmt('Qwen_Decoupled')} | {_fmt('Gemma_Decoupled')} |")

    md3 += [
        "",
        "### Tách riêng `ham` (`246`) và `spam` (`132`) trong lớp âm PhishPLENS",
        "| Lớp âm | $N_0$ | `C1 0,081` FP (FPR) | `Luật A / Locked` FP (FPR) | `C1 hai ngưỡng` FP (FPR) | `Qwen tách` FP (FPR) | `Gemma tách` FP (FPR) |",
        "|---|---:|---|---|---|---|---|",
    ]
    for cls_name in ["ham", "spam"]:
        h = pl_sens["neg_split_ham_vs_spam"][cls_name]
        def _fp(pol):
            d = h["policies"][pol]
            return f"{d['FP']} ({d['FPR_pct']:.2f}%)"
        md3.append(f"| `{cls_name}` | {h['n_neg']} | {_fp('C1_0.080839')} | {_fp('Rule_A')} | {_fp('TwoThr_C1')} | {_fp('Qwen_Decoupled')} | {_fp('Gemma_Decoupled')} |")

    md3 += [
        "",
        "## 2. Tách hai nhóm nguồn trên PhishVal v3 (`original_v1` 100 email/SMS vs `generated_v3` 1.900 mẫu khuôn)",
        "| Nhóm nguồn | $N$ ($N_1 / N_0$, cụm) | `C1 0,072` FP / Rec / MF1 | `C1 hai ngưỡng` FP / Rec / MF1 | `Qwen tách` FP / Rec / MF1 | `Gemma tách` FP / Rec / MF1 |",
        "|---|---:|---|---|---|---|",
    ]
    for k, lbl in [("full_2000", "Toàn tập (`2.000`)"), ("original_v1_100", "Gốc email/SMS (`100`)"), ("generated_v3_1900", "Sinh từ 52 khuôn (`1.900`)")]:
        s = pv_sens[k]
        def _f(pol):
            p = s["policies"][pol]
            return f"{p['FP']} ({p['FPR']*100:.2f}%) / {p['Recall']*100:.1f}% / {p['Macro_F1']*100:.2f}%"
        md3.append(f"| {lbl} | {s['n_rows']} ({s['n_pos']}/{s['n_neg']}, {s['n_clusters']} cl) | {_f('C1_0.072410')} | {_f('TwoThr_C1')} | {_f('Qwen_Decoupled')} | {_f('Gemma_Decoupled')} |")

    md3 += [
        "",
        "## 3. Kiểm tra bỏ từng cụm có FP trên PhishVal v3 (`3` cụm chứa toàn bộ `8` FP của Qwen & Gemma tách ngưỡng)",
        "| Cụm bị bỏ | Nhóm nguồn | Tổng dòng (âm) | Số FP trong cụm | FPR Qwen còn lại | $\\Delta$MF1 Qwen vs C1 hai ngưỡng | $\\Delta$MF1 Qwen vs C1 0,072 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in loo_pv:
        md3.append(
            f"| `{r['dropped_cluster']}` | `{r['cluster_source_stratum']}` | {r['cluster_total_rows']} ({r['cluster_neg_rows']}) | "
            f"{r['cluster_FP_under_target']} | {r['Qwen_FPR_pct']:.3f}% | `{r['Qwen_minus_TwoThr_MF1_pp']:+.2f}` pp | `{r['Qwen_minus_C1_072_MF1_pp']:+.2f}` pp |"
        )

    md3 += [
        "",
        "## 4. Tách đơn vị đo: FPR theo email vs FPR cụm thuần âm vs bảng cụm hỗn hợp",
        "| Tập | Cụm thuần âm / hỗn hợp (dòng âm trong hỗn hợp) | Cấu hình | FP theo thư (FPR%) | Cụm thuần âm bị FP (FPR cụm%) | Cụm hỗn hợp: FP / FN (số cụm có FP) |",
        "|---|---|---|---:|---:|---|",
    ]
    for dk, dname in [("internal", "Nội bộ"), ("phishplens", "PhishPLENS"), ("phishval", "PhishVal v3"), ("unseen_10035", "8-LLM âm (10.035)")]:
        u = unit_tables[dk]
        for pol in ["C1_0.072410", "TwoThr_C1", "Qwen_Decoupled", "Gemma_Decoupled"]:
            bp = u["by_policy"][pol]
            md3.append(
                f"| {dname} | {u['n_pure_neg_clusters']:,} / {u['n_mixed_clusters']:,} ({u['mixed_neg_rows']:,}) | `{pol}` | "
                f"{bp['row_FP']} ({bp['row_FPR_pct']:.2f}%) | {bp['pure_neg_FP_clusters']} ({bp['pure_neg_cluster_FPR_pct']:.2f}%) | "
                f"{bp['mixed_FP_rows']} / {bp['mixed_FN_rows']} ({bp['mixed_FP_clusters']} cụm) |"
            )

    (OUT_DIR / "S03_sensitivity_and_cluster_units.md").write_text("\n".join(md3) + "\n", encoding="utf-8")
    print(f"[S02+S03] DONE in {time.time() - t0:.1f}s.")
    print("  Primary 8 Macro-F1 (point | 95% CI | Bonf 99.375% CI | 3-seed drift):")
    for dk, ckey in primary_8_keys:
        c = (pl_seeds if dk == "phishplens" else pv_seeds)[20261213]["comparisons"][ckey]
        mf = c["delta_Macro_F1"]
        dr = stability_summary[f"{dk}::{ckey}"]["max_drift_ci99375_pp"]
        print(f"    {dk:10s} {ckey:36s}: {mf['point_pp']:+6.2f} | 95% [{mf['ci95_pp'][0]:+6.2f}, {mf['ci95_pp'][1]:+6.2f}] | 99.375% [{mf['ci99375_bonf8_pp'][0]:+6.2f}, {mf['ci99375_bonf8_pp'][1]:+6.2f}] | drift={dr:.3f} | disc_cl={c['n_discordant_clusters']}")


if __name__ == "__main__":
    main()
