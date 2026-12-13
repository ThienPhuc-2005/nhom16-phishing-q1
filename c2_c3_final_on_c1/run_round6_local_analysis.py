"""
Round 6 Local CPU Final Statistical Audit & Q1 Figure Generator:
  - Merges Round 4D/5 Qwen3.5-9B & Gemma-4-12B-it caches with Round 6 delta outputs
    and full 3rd-family `mistralai/Ministral-3-8B-Instruct-2512-BF16` outputs.
  - Verifies 3rd-family Platt cutpoint collapse on val_c2_dev G4_1pct (n=33).
  - Evaluates ALL 3 independent LLM families + 0-LLM controls across ALL pre-registered
    Symmetric (1%/2%/3%/5%) and Asymmetric Positive-Side (Pos10/Pos20/Pos30/Pos50) gates
    on all 4 evaluation corpora (test 18,575 | unseen 10,035 5-role disjoint | PhishPLENS 755 | PhishVal v3 2,000)
    plus the hard `private_manual` (182 neg) subgroup.
  - Runs Stratified Cluster Bootstrap (B=5,000 x 3 seeds {42, 123, 2026}) for paired significance.
  - Generates 300 DPI PNG + Vector PDF `fig5_round6_3family_asymmetric_pareto.{png,pdf}`.
"""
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

T0 = time.time()
BASE = Path(r"C:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat")
C1_DIR = BASE / "c1_outputs"
C2_DIR = BASE / "c2_c3_final_on_c1"
R4D_DIR = C2_DIR / "round4d_a100_outputs" / "r4d_outputs"
R5_DIR = C2_DIR / "round5_outputs" / "r5_out"
R6_DIR = C2_DIR / "round6_outputs"
R6_OUT = R6_DIR / "r6_out"
FIG_DIR = R6_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = (42, 123, 2026)
B_BOOT = 5000
TAU_CLOSED = 0.080839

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
C_GREY = "#595959"


def sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def macro_f1(tp: int, fp: int, tn: int, fn: int) -> float:
    f1_p = (2.0 * tp) / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    f1_n = (2.0 * tn) / (2.0 * tn + fp + fn) if (2 * tn + fp + fn) > 0 else 0.0
    return 0.5 * (f1_p + f1_n)


def eval_policy(y: np.ndarray, pred: np.ndarray, cids: np.ndarray, gopen: np.ndarray) -> dict:
    y = np.asarray(y, dtype=int)
    p = np.asarray(pred, dtype=int)
    g = np.asarray(gopen, dtype=bool)
    tp = int(((y == 1) & (p == 1)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    tn = int(((y == 0) & (p == 0)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    n_pos = tp + fn
    n_neg = fp + tn
    fp_cl = int(((y == 0) & (p == 1) & (~g)).sum())
    fp_op = int(((y == 0) & (p == 1) & g).sum())

    cl_df = pd.DataFrame({"cid": cids, "y": y, "pred": p})
    cl_stats = cl_df.groupby("cid").agg(y_max=("y", "max"), pred_max=("pred", "max"))
    pure_neg = cl_stats[cl_stats["y_max"] == 0]
    cl_fp = int((pure_neg["pred_max"] == 1).sum())
    cl_neg_n = int(len(pure_neg))

    return {
        "open_n": int(g.sum()),
        "open_pct": round(100.0 * float(g.mean()), 3),
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "closed_FP": fp_cl,
        "open_FP": fp_op,
        "row_fpr_pct": round(100.0 * fp / max(n_neg, 1), 3),
        "cluster_fpr_pct": round(100.0 * cl_fp / max(cl_neg_n, 1), 3),
        "recall_pct": round(100.0 * tp / max(n_pos, 1), 3) if n_pos > 0 else None,
        "macro_f1_pct": round(100.0 * macro_f1(tp, fp, tn, fn), 3) if n_pos > 0 else None,
    }


def paired_cluster_bootstrap(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, cids: np.ndarray, neg_only: bool = False) -> dict:
    """Stratified Cluster Bootstrap (B=5,000 x 3 seeds) for delta (A - B)."""
    df = pd.DataFrame({"cid": cids, "y": y.astype(int), "a": pred_a.astype(int), "b": pred_b.astype(int)})
    df["tp_a"] = ((df["y"] == 1) & (df["a"] == 1)).astype(int)
    df["fp_a"] = ((df["y"] == 0) & (df["a"] == 1)).astype(int)
    df["tn_a"] = ((df["y"] == 0) & (df["a"] == 0)).astype(int)
    df["fn_a"] = ((df["y"] == 1) & (df["a"] == 0)).astype(int)
    df["tp_b"] = ((df["y"] == 1) & (df["b"] == 1)).astype(int)
    df["fp_b"] = ((df["y"] == 0) & (df["b"] == 1)).astype(int)
    df["tn_b"] = ((df["y"] == 0) & (df["b"] == 0)).astype(int)
    df["fn_b"] = ((df["y"] == 1) & (df["b"] == 0)).astype(int)
    agg = df.groupby("cid", sort=True)[["y", "tp_a", "fp_a", "tn_a", "fn_a", "tp_b", "fp_b", "tn_b", "fn_b"]].sum()
    pos_mask = (agg["y"] > 0).to_numpy()
    pos_idx = np.where(pos_mask)[0]
    neg_idx = np.where(~pos_mask)[0]
    arr = agg[["tp_a", "fp_a", "tn_a", "fn_a", "tp_b", "fp_b", "tn_b", "fn_b"]].to_numpy(dtype=np.float64)

    def _metrics(mat):
        tpa, fpa, tna, fna, tpb, fpb, tnb, fnb = [mat[:, i] for i in range(8)]
        fpra = fpa / np.maximum(fpa + tna, 1.0)
        fprb = fpb / np.maximum(fpb + tnb, 1.0)
        d_fpr = 100.0 * (fpra - fprb)
        if neg_only:
            return d_fpr, None, None
        reca = tpa / np.maximum(tpa + fna, 1.0)
        recb = tpb / np.maximum(tpb + fnb, 1.0)
        f1a = 0.5 * ((2 * tpa) / np.maximum(2 * tpa + fpa + fna, 1.0) + (2 * tna) / np.maximum(2 * tna + fpa + fna, 1.0))
        f1b = 0.5 * ((2 * tpb) / np.maximum(2 * tpb + fpb + fnb, 1.0) + (2 * tnb) / np.maximum(2 * tnb + fpb + fnb, 1.0))
        return d_fpr, 100.0 * (reca - recb), 100.0 * (f1a - f1b)

    obs = _metrics(arr.sum(axis=0, keepdims=True))
    p_fprs, p_recs, p_f1s = [], [], []
    ci_fpr, ci_f1 = None, None

    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        sums = np.zeros((B_BOOT, 8), dtype=np.float64)
        for grp in (pos_idx, neg_idx):
            if len(grp) == 0:
                continue
            sub = arr[grp]
            n_g = len(grp)
            # Chunked multinomial sampling for low memory & speed
            for b0 in range(0, B_BOOT, 500):
                b1 = min(b0 + 500, B_BOOT)
                w = rng.multinomial(n_g, np.full(n_g, 1.0 / n_g), size=(b1 - b0))
                sums[b0:b1] += w @ sub
        d_fpr, d_rec, d_f1 = _metrics(sums)
        p_fprs.append(round(float((2.0 * min((d_fpr <= 0).mean(), (d_fpr >= 0).mean()) * B_BOOT + 1.0) / (B_BOOT + 1.0)), 4))
        if ci_fpr is None:
            ci_fpr = [round(float(np.percentile(d_fpr, 2.5)), 3), round(float(np.percentile(d_fpr, 97.5)), 3)]
        if not neg_only:
            p_recs.append(round(float((2.0 * min((d_rec <= 0).mean(), (d_rec >= 0).mean()) * B_BOOT + 1.0) / (B_BOOT + 1.0)), 4))
            p_f1s.append(round(float((2.0 * min((d_f1 <= 0).mean(), (d_f1 >= 0).mean()) * B_BOOT + 1.0) / (B_BOOT + 1.0)), 4))
            if ci_f1 is None:
                ci_f1 = [round(float(np.percentile(d_f1, 2.5)), 3), round(float(np.percentile(d_f1, 97.5)), 3)]

    out = {
        "delta_fpr_pp": round(float(obs[0][0]), 3),
        "ci95_fpr_pp": ci_fpr,
        "p_fpr_3seeds": p_fprs,
    }
    if not neg_only:
        out["delta_rec_pp"] = round(float(obs[1][0]), 3)
        out["p_rec_3seeds"] = p_recs
        out["delta_mf1_pp"] = round(float(obs[2][0]), 3)
        out["ci95_mf1_pp"] = ci_f1
        out["p_mf1_3seeds"] = p_f1s
    return out


def merge_llm_column(base_df: pd.DataFrame, old_valid: np.ndarray, old_logit: np.ndarray, r6_df: pd.DataFrame, ds_tag: str):
    valid = old_valid.astype(int).copy()
    logit = old_logit.astype(np.float64).copy()
    sub = r6_df[r6_df["dataset_tag"] == ds_tag].copy()
    if len(sub) > 0:
        idx_map = {str(rid): i for i, rid in enumerate(base_df["row_id"].astype(str))}
        for _, r in sub.iterrows():
            pos = idx_map.get(str(r["row_id"]))
            if pos is not None:
                valid[pos] = int(r["llm_valid"])
                logit[pos] = float(r["llm_logit_diff"]) if pd.notna(r["llm_logit_diff"]) else float("nan")
    return valid, logit


def predict_decoupled(p1: np.ndarray, gopen: np.ndarray, valid: np.ndarray, logit: np.ndarray) -> np.ndarray:
    c1_pred = (p1 > TAU_CLOSED).astype(int)
    llm_pred = (logit > 0.0).astype(int)
    use_llm = gopen & (valid == 1) & np.isfinite(logit)
    return np.where(use_llm, llm_pred, c1_pred).astype(int)


def main():
    lock = json.loads((R6_DIR / "round6_protocol_lock.json").read_text(encoding="utf-8"))
    sym_thrs = lock["thresholds_fit_strictly_on_val_c2_dev_n3256"]["symmetric_ood"]
    pos_thrs = lock["thresholds_fit_strictly_on_val_c2_dev_n3256"]["asymmetric_positive_side"]

    m_r6 = pd.read_parquet(R6_OUT / "ministral3_8b_r6_preds.parquet")
    q_r6 = pd.read_parquet(R6_OUT / "qwen35_9b_r6_delta_preds.parquet")
    g_r6 = pd.read_parquet(R6_OUT / "gemma4_12b_r6_delta_preds.parquet")

    # 1. Verify Platt cutpoint collapse on 3rd family (Ministral-3-8B) using val_c2_dev G4_1pct (n=33)
    npz = np.load(C2_DIR / "round4d_phase0_audit" / "phase0_dev_gate_scores.npz")
    val_all = pd.read_parquet(C1_DIR / "c1_track_a_val_c2_tune_preds_for_c2.parquet")
    val_dev = val_all.set_index("row_id").loc[npz["dev_row_ids"]].reset_index()
    m_val = m_r6[m_r6["dataset_tag"] == "val_dev_g1"].copy()
    m_val["row_id_str"] = m_val["row_id"].astype(str)
    val_dev["row_id_str"] = val_dev["row_id"].astype(str)
    m_val_j = m_val.merge(val_dev[["row_id_str", "label"]], on="row_id_str", how="left")
    mv_ok = m_val_j[m_val_j["llm_valid"] == 1]
    platt_ministral = {}
    if len(mv_ok) >= 4 and mv_ok["label"].nunique() == 2:
        clf = LogisticRegression(C=10.0, max_iter=1000, solver="lbfgs").fit(
            mv_ok["llm_logit_diff"].to_numpy(dtype=np.float64).reshape(-1, 1),
            mv_ok["label"].to_numpy(dtype=int),
        )
        a = float(clf.coef_[0, 0])
        b = float(clf.intercept_[0])
        a_eff = a if a > 1e-4 else 0.05
        z_cut = (math.log(TAU_CLOSED / (1.0 - TAU_CLOSED)) - b) / a_eff
        platt_ministral = {
            "n_valid_dev": int(len(mv_ok)),
            "a_raw": round(a, 6),
            "b": round(b, 6),
            "z_cut_at_tau_sys": round(z_cut, 3),
            "min_p2_at_neg20": round(float(sigmoid(a_eff * (-20.0) + b)), 6),
            "collapses_to_rule_a": bool(sigmoid(a_eff * (-20.0) + b) > TAU_CLOSED),
        }
    print("[PLATT-MINISTRAL-3-8B]", platt_ministral)

    # 2. Load 4 evaluation corpora + merge all 3 models
    test_q = pd.read_parquet(R4D_DIR / "qwen_final_test_preds.parquet")
    test_g = pd.read_parquet(R4D_DIR / "gemma_final_test_preds.parquet")
    uns_q = pd.read_parquet(R4D_DIR / "qwen_final_unseen_preds.parquet")
    uns_g = pd.read_parquet(R4D_DIR / "gemma_final_unseen_preds.parquet")
    uns_mask = pd.read_parquet(R5_DIR / "unseen_5role_disjoint_mask.parquet")
    plens = pd.read_parquet(R5_DIR / "phishplens_r5_preds.parquet")
    pval = pd.read_parquet(R5_DIR / "phishval_v3_r5_preds.parquet")

    # Prepare unified dataset dicts
    ds_bundle = {}

    # test (18,575)
    qv, ql = merge_llm_column(test_q, test_q["s2_valid"].values, test_q["s2_logit_diff"].values, q_r6, "test")
    gv, gl = merge_llm_column(test_q, test_g["s2_valid"].values, test_g["s2_logit_diff"].values, g_r6, "test")
    mv, ml = merge_llm_column(test_q, np.zeros(len(test_q)), np.full(len(test_q), np.nan), m_r6, "test")
    ds_bundle["test"] = {
        "df": test_q, "y": test_q["label"].to_numpy(dtype=int), "cids": test_q["cluster_group_id"].astype(str).to_numpy(),
        "p1": test_q["prob_phish_cal"].to_numpy(dtype=np.float64), "g4": test_q["g4_dev_score"].to_numpy(dtype=np.float64),
        "Q": (qv, ql), "G": (gv, gl), "M": (mv, ml), "include_pos50": False, "neg_only": False,
    }

    # unseen_disjoint_5role (10,035)
    uqv, uql = merge_llm_column(uns_q, uns_q["s2_valid"].values, uns_q["s2_logit_diff"].values, q_r6, "unseen")
    ugv, ugl = merge_llm_column(uns_q, uns_g["s2_valid"].values, uns_g["s2_logit_diff"].values, g_r6, "unseen")
    umv, uml = merge_llm_column(uns_q, np.zeros(len(uns_q)), np.full(len(uns_q), np.nan), m_r6, "unseen")
    disj_col = [c for c in uns_mask.columns if "disjoint" in c.lower()][0]
    m_disj = uns_mask[disj_col].astype(bool).to_numpy()
    ds_bundle["unseen_5role"] = {
        "df": uns_q.loc[m_disj].reset_index(drop=True),
        "y": np.zeros(int(m_disj.sum()), dtype=int),
        "cids": uns_q.loc[m_disj, "cluster_group_id"].astype(str).to_numpy(),
        "p1": uns_q.loc[m_disj, "prob_phish_cal"].to_numpy(dtype=np.float64),
        "g4": uns_q.loc[m_disj, "g4_dev_score"].to_numpy(dtype=np.float64),
        "Q": (uqv[m_disj], uql[m_disj]), "G": (ugv[m_disj], ugl[m_disj]), "M": (umv[m_disj], uml[m_disj]),
        "include_pos50": True, "neg_only": True,
    }

    # PhishPLENS (755)
    pqv, pql = merge_llm_column(plens, plens["q_valid"].values, plens["q_logit_diff"].values, q_r6, "phishplens")
    pgv, pgl = merge_llm_column(plens, plens["g_valid"].values, plens["g_logit_diff"].values, g_r6, "phishplens")
    pmv, pml = merge_llm_column(plens, np.zeros(len(plens)), np.full(len(plens), np.nan), m_r6, "phishplens")
    ds_bundle["phishplens"] = {
        "df": plens, "y": plens["label"].to_numpy(dtype=int), "cids": plens["cluster_group_id"].astype(str).to_numpy(),
        "p1": plens["prob_phish_cal"].to_numpy(dtype=np.float64), "g4": plens["g4_dev_score"].to_numpy(dtype=np.float64),
        "Q": (pqv, pql), "G": (pgv, pgl), "M": (pmv, pml), "include_pos50": True, "neg_only": False,
    }

    # PhishVal v3 (2,000)
    vqv, vql = merge_llm_column(pval, pval["q_valid"].values, pval["q_logit_diff"].values, q_r6, "phishval")
    vgv, vgl = merge_llm_column(pval, pval["g_valid"].values, pval["g_logit_diff"].values, g_r6, "phishval")
    vmv, vml = merge_llm_column(pval, np.zeros(len(pval)), np.full(len(pval), np.nan), m_r6, "phishval")
    ds_bundle["phishval"] = {
        "df": pval, "y": pval["label"].to_numpy(dtype=int), "cids": pval["cluster_group_id"].astype(str).to_numpy(),
        "p1": pval["prob_phish_cal"].to_numpy(dtype=np.float64), "g4": pval["g4_dev_score"].to_numpy(dtype=np.float64),
        "Q": (vqv, vql), "G": (vgv, vgl), "M": (vmv, vml), "include_pos50": True, "neg_only": False,
    }

    # 3. Evaluate all gates x all models
    report = {
        "schema_version": "round6_complete_verified_report_v1",
        "protocol_lock_sha256": lock["lock_content_sha256"],
        "platt_collapse_ministral3_8b": platt_ministral,
        "ministral_latency_b1": json.loads((R6_OUT / "round6_ministral_latency_b1.json").read_text(encoding="utf-8"))
        if (R6_OUT / "round6_ministral_latency_b1.json").exists() else None,
        "datasets": {},
        "private_manual_subgroup": {},
        "bootstrap_tests": {},
    }

    for ds_name, b in ds_bundle.items():
        g4, p1, y, cids = b["g4"], b["p1"], b["y"], b["cids"]
        g1 = g4 >= sym_thrs["G4_1pct"]
        gates = {
            "G4_1pct": g1,
            "G4_2pct": g4 >= sym_thrs["G4_2pct"],
            "G4_3pct": g4 >= sym_thrs["G4_3pct"],
            "G4_5pct": g4 >= sym_thrs["G4_5pct"],
            "Asym_Pos10": g1 | ((p1 > TAU_CLOSED) & (g4 >= pos_thrs["Asym_Pos10"])),
            "Asym_Pos20": g1 | ((p1 > TAU_CLOSED) & (g4 >= pos_thrs["Asym_Pos20"])),
            "Asym_Pos30": g1 | ((p1 > TAU_CLOSED) & (g4 >= pos_thrs["Asym_Pos30"])),
        }
        if b["include_pos50"]:
            gates["Asym_Pos50"] = g1 | ((p1 > TAU_CLOSED) & (g4 >= pos_thrs["Asym_Pos50"]))

        ds_res = {"C1_081": eval_policy(y, (p1 > TAU_CLOSED).astype(int), cids, np.zeros(len(y), dtype=bool)), "gates": {}}
        preds_cache = {}
        print(f"\n================ {ds_name.upper()} (n={len(y)}) ================")
        for gname, gmask in gates.items():
            # Two-Thr C1 (0-LLM): closed -> p1>0.081, open -> p1>0.5
            p_two = np.where(gmask, (p1 > 0.5).astype(int), (p1 > TAU_CLOSED).astype(int))
            p_q = predict_decoupled(p1, gmask, *b["Q"])
            p_g = predict_decoupled(p1, gmask, *b["G"])
            p_m = predict_decoupled(p1, gmask, *b["M"])
            preds_cache[gname] = {"TwoThr": p_two, "Qwen": p_q, "Gemma": p_g, "Ministral": p_m}

            # Open-subset raw ROC-AUC (if both classes present)
            open_aucs = {}
            if not b["neg_only"]:
                om = gmask & (b["Q"][0] == 1) & (b["G"][0] == 1) & (b["M"][0] == 1)
                if om.sum() >= 5 and len(np.unique(y[om])) == 2:
                    open_aucs = {
                        "n_common_valid": int(om.sum()),
                        "C1": round(float(roc_auc_score(y[om], p1[om])), 4),
                        "Qwen": round(float(roc_auc_score(y[om], b["Q"][1][om])), 4),
                        "Gemma": round(float(roc_auc_score(y[om], b["G"][1][om])), 4),
                        "Ministral": round(float(roc_auc_score(y[om], b["M"][1][om])), 4),
                    }

            g_entry = {
                "open_aucs": open_aucs,
                "TwoThr_C1": eval_policy(y, p_two, cids, gmask),
                "Qwen35_9B": eval_policy(y, p_q, cids, gmask),
                "Gemma4_12B": eval_policy(y, p_g, cids, gmask),
                "Ministral3_8B": eval_policy(y, p_m, cids, gmask),
            }
            ds_res["gates"][gname] = g_entry
            print(
                f"  {gname:11s} ({g_entry['Qwen35_9B']['open_pct']:5.2f}% open) | "
                f"2Thr FPR={g_entry['TwoThr_C1']['row_fpr_pct']:5.2f}% MF1={g_entry['TwoThr_C1']['macro_f1_pct']} | "
                f"Q FPR={g_entry['Qwen35_9B']['row_fpr_pct']:5.2f}% MF1={g_entry['Qwen35_9B']['macro_f1_pct']} | "
                f"G FPR={g_entry['Gemma4_12B']['row_fpr_pct']:5.2f}% MF1={g_entry['Gemma4_12B']['macro_f1_pct']} | "
                f"M FPR={g_entry['Ministral3_8B']['row_fpr_pct']:5.2f}% MF1={g_entry['Ministral3_8B']['macro_f1_pct']}"
            )
            if gname == "G4_1pct" and open_aucs:
                print(f"    -> G4_1pct Common Open AUC (n={open_aucs['n_common_valid']}): C1={open_aucs['C1']} | Q={open_aucs['Qwen']} | G={open_aucs['Gemma']} | M={open_aucs['Ministral']}")

        report["datasets"][ds_name] = ds_res

        # Key paired cluster bootstraps (B=5,000 x 3 seeds)
        bt = {}
        for mdl in ("Qwen", "Gemma", "Ministral"):
            bt[f"{mdl}_G4_1pct_vs_TwoThr"] = paired_cluster_bootstrap(y, preds_cache["G4_1pct"][mdl], preds_cache["G4_1pct"]["TwoThr"], cids, neg_only=b["neg_only"])
            bt[f"{mdl}_Asym30_vs_G4_1pct"] = paired_cluster_bootstrap(y, preds_cache["Asym_Pos30"][mdl], preds_cache["G4_1pct"][mdl], cids, neg_only=b["neg_only"])
            bt[f"{mdl}_Asym30_vs_Sym5pct"] = paired_cluster_bootstrap(y, preds_cache["Asym_Pos30"][mdl], preds_cache["G4_5pct"][mdl], cids, neg_only=b["neg_only"])
            bt[f"{mdl}_Asym30_vs_TwoThr"] = paired_cluster_bootstrap(y, preds_cache["Asym_Pos30"][mdl], preds_cache["Asym_Pos30"]["TwoThr"], cids, neg_only=b["neg_only"])
            if b["include_pos50"]:
                bt[f"{mdl}_Asym50_vs_G4_1pct"] = paired_cluster_bootstrap(y, preds_cache["Asym_Pos50"][mdl], preds_cache["G4_1pct"][mdl], cids, neg_only=b["neg_only"])
        report["bootstrap_tests"][ds_name] = bt

    # 4. Private_manual subgroup (182 neg rows in test)
    pm_mask = (test_q["sub_corpus"] == "private_manual").to_numpy() & (test_q["label"] == 0).to_numpy()
    pm_p1 = ds_bundle["test"]["p1"][pm_mask]
    pm_g4 = ds_bundle["test"]["g4"][pm_mask]
    pm_g1 = pm_g4 >= sym_thrs["G4_1pct"]
    for gname, gmask in [
        ("G4_1pct", pm_g1),
        ("G4_5pct", pm_g4 >= sym_thrs["G4_5pct"]),
        ("Asym_Pos20", pm_g1 | ((pm_p1 > TAU_CLOSED) & (pm_g4 >= pos_thrs["Asym_Pos20"]))),
        ("Asym_Pos30", pm_g1 | ((pm_p1 > TAU_CLOSED) & (pm_g4 >= pos_thrs["Asym_Pos30"]))),
    ]:
        row_out = {"open_n": int(gmask.sum()), "C1_081_FP": int((pm_p1 > TAU_CLOSED).sum())}
        for mkey, label in [("Q", "Qwen"), ("G", "Gemma"), ("M", "Ministral")]:
            vv, ll = ds_bundle["test"][mkey]
            pr = predict_decoupled(pm_p1, gmask, vv[pm_mask], ll[pm_mask])
            row_out[f"{label}_FP"] = int(pr.sum())
            row_out[f"{label}_FPR_pct"] = round(100.0 * float(pr.mean()), 2)
        report["private_manual_subgroup"][gname] = row_out
    print("\n[PRIVATE_MANUAL 182 neg]", report["private_manual_subgroup"])

    # 5. Generate Camera-Ready Figure 5 (2x2 Pareto & 3-Family Comparison)
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6), constrained_layout=True)

    # Panel (a): Internal test (18,575) — Symmetric vs Asymmetric Pareto (Row-FPR vs Escalation %)
    ax = axes[0, 0]
    sym_keys = ["G4_1pct", "G4_2pct", "G4_3pct", "G4_5pct"]
    asym_keys = ["G4_1pct", "Asym_Pos10", "Asym_Pos20", "Asym_Pos30"]
    td = report["datasets"]["test"]["gates"]
    for mdl, col, mk in [("Qwen35_9B", C_BLUE, "o"), ("Gemma4_12B", C_GREEN, "s"), ("Ministral3_8B", C_VERM, "^")]:
        xs_s = [td[k][mdl]["open_pct"] for k in sym_keys]
        ys_s = [td[k][mdl]["row_fpr_pct"] for k in sym_keys]
        xs_a = [td[k][mdl]["open_pct"] for k in asym_keys]
        ys_a = [td[k][mdl]["row_fpr_pct"] for k in asym_keys]
        ax.plot(xs_s, ys_s, "--", color=col, alpha=0.55, marker=mk, markersize=4.5, label=f"{mdl.split('_')[0]} Sym (1-5%)")
        ax.plot(xs_a, ys_a, "-", color=col, linewidth=2.0, marker=mk, markersize=6.0, label=f"{mdl.split('_')[0]} Asym (Pos10-30)")
    ax.axhline(1.0, color=C_GREY, linestyle=":", linewidth=1.2, label="1.0% FP Budget")
    ax.set_title("(a) Track A Test (18,575): Sym vs Asymmetric Gate")
    ax.set_xlabel("Escalation Rate (% of Emails Sent to LLM)")
    ax.set_ylabel("Row-Level FPR (%)")
    ax.legend(ncol=2, fontsize=7.2, frameon=True)

    # Panel (b): unseen_8llm_ham (10,035 5-role disjoint) — Shattering the 1% Closed-Branch Floor!
    ax = axes[0, 1]
    ud = report["datasets"]["unseen_5role"]["gates"]
    asym_u = ["G4_1pct", "Asym_Pos10", "Asym_Pos20", "Asym_Pos30", "Asym_Pos50"]
    for mdl, col, mk in [("Qwen35_9B", C_BLUE, "o"), ("Gemma4_12B", C_GREEN, "s"), ("Ministral3_8B", C_VERM, "^")]:
        xs_s = [ud[k][mdl]["open_pct"] for k in sym_keys]
        ys_s = [ud[k][mdl]["row_fpr_pct"] for k in sym_keys]
        xs_a = [ud[k][mdl]["open_pct"] for k in asym_u]
        ys_a = [ud[k][mdl]["row_fpr_pct"] for k in asym_u]
        ax.plot(xs_s, ys_s, "--", color=col, alpha=0.5, marker=mk, markersize=4.5)
        ax.plot(xs_a, ys_a, "-", color=col, linewidth=2.0, marker=mk, markersize=6.0, label=f"{mdl.split('_')[0]} Asym")
    ax.axhline(1.0, color=C_VERM, linestyle=":", linewidth=1.4, label="1.0% Target Budget")
    ax.axhline(1.226, color=C_GREY, linestyle="-.", linewidth=1.1, label="Old G4_1pct Closed Floor (1.23%)")
    ax.set_title("(b) Unseen 8-LLM Ham (10,035): Breaking the 1% Floor")
    ax.set_xlabel("Escalation Rate (%)")
    ax.set_ylabel("Row-Level FPR (%)")
    ax.legend(fontsize=7.6, frameon=True)

    # Panel (c): PhishPLENS (755 real multilingual .eml) — 3 Families across G4_1pct / Asym_Pos30 / Asym_Pos50
    ax = axes[1, 0]
    pd_res = report["datasets"]["phishplens"]["gates"]
    groups = ["G4_1pct", "G4_5pct", "Asym_Pos30", "Asym_Pos50"]
    x = np.arange(len(groups))
    w = 0.2
    for idx, (mdl, lbl, col) in enumerate([
        ("TwoThr_C1", "Two-Thr C1 (0-LLM)", C_GREY),
        ("Qwen35_9B", "Qwen3.5-9B", C_BLUE),
        ("Gemma4_12B", "Gemma-4-12B", C_GREEN),
        ("Ministral3_8B", "Ministral-3-8B", C_VERM),
    ]):
        vals = [pd_res[g][mdl]["macro_f1_pct"] for g in groups]
        bars = ax.bar(x + (idx - 1.5) * w, vals, width=w, color=col, label=lbl, alpha=0.92)
        for b_rect, v in zip(bars, vals):
            ax.text(b_rect.get_x() + b_rect.get_width() / 2, v + 0.25, f"{v:.1f}", ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{g}\n({pd_res[g]['Qwen35_9B']['open_pct']:.1f}%)" for g in groups])
    ax.set_ylim(80, 95)
    ax.set_title("(c) Blind PhishPLENS (755 .eml): 3 LLM Families Macro-F1")
    ax.set_ylabel("Macro-F1 (%)")
    ax.legend(ncol=2, fontsize=7.5, frameon=True)

    # Panel (d): PhishPLENS Row-FPR drop across 3 LLM Families
    ax = axes[1, 1]
    for idx, (mdl, lbl, col) in enumerate([
        ("TwoThr_C1", "Two-Thr C1 (0-LLM)", C_GREY),
        ("Qwen35_9B", "Qwen3.5-9B", C_BLUE),
        ("Gemma4_12B", "Gemma-4-12B", C_GREEN),
        ("Ministral3_8B", "Ministral-3-8B", C_VERM),
    ]):
        vals = [pd_res[g][mdl]["row_fpr_pct"] for g in groups]
        bars = ax.bar(x + (idx - 1.5) * w, vals, width=w, color=col, label=lbl, alpha=0.92)
        for b_rect, v in zip(bars, vals):
            ax.text(b_rect.get_x() + b_rect.get_width() / 2, v + 0.3, f"{v:.1f}", ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{g}\n({pd_res[g]['Qwen35_9B']['open_pct']:.1f}%)" for g in groups])
    ax.set_ylim(0, max(18, max(pd_res[g]["TwoThr_C1"]["row_fpr_pct"] for g in groups) + 3))
    ax.set_title("(d) Blind PhishPLENS (755 .eml): Row-FPR Reduction")
    ax.set_ylabel("Row-Level FPR (%) — Lower is Better")
    ax.legend(ncol=2, fontsize=7.5, frameon=True)

    fig_png = FIG_DIR / "fig5_round6_3family_asymmetric_pareto.png"
    fig_pdf = FIG_DIR / "fig5_round6_3family_asymmetric_pareto.pdf"
    fig.savefig(fig_png, dpi=300)
    fig.savefig(fig_pdf)
    plt.close(fig)

    out_json = R6_DIR / "round6_complete_verified_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out_json} and {fig_png} in {time.time()-T0:.1f}s")


if __name__ == "__main__":
    main()
