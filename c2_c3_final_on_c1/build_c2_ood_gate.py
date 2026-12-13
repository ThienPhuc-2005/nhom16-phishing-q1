"""
Leakage-Free C2 OOD-Aware / Learning-to-Defer Gate Builder & Embedding Extractor (v2).

Hard Q1 Constraints Enforced:
  1. Zero Data Leakage: All prototypes, PCA/Mahalanobis stats, ECDF calibrators, L2D routers,
     and gate thresholds are fit STRICTLY on val_c2_tune (6,818 rows after removing 6 few-shot
     clusters) via 5-fold cluster-disjoint CV (StratifiedGroupKFold on cluster_group_id).
     Test labels are NEVER accessed during model selection or fitting.
  2. Zero Metadata/Schema Leakage: Gate features use ONLY inference-time observables
     derived from text_canonical + frozen C1 (XLM-RoBERTa-base + 16 text features).
     Columns `dataset`, `source`, `sub_corpus` are NEVER used as features — only for
     post-hoc diagnostic auditing on OOF validation predictions.
"""
import gc
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from transformers import AutoConfig, AutoModel, AutoTokenizer

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE = Path(r"C:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat")
CKPT_PATH = BASE / "c1_outputs" / "c1_track_a_best.pt"
VAL_PQ = BASE / "c1_outputs" / "c1_track_a_val_c2_tune_preds_for_c2.parquet"
TEST_PQ = BASE / "c1_outputs" / "c1_track_a_test_preds_for_c2.parquet"
UNSEEN_PQ = BASE / "c2_c3_final_on_c1" / "c1_unseen_8llm_ham_preds.parquet"
QWEN_TEST_PQ = BASE / "c2_c3_final_on_c1" / "qwen3_5_9b" / "c2_stage2_test_preds_qwen3_5_9b.parquet"
OUT_DIR = BASE / "c2_c3_final_on_c1" / "c2_v2_ood_fusion"
OUT_DIR.mkdir(parents=True, exist_ok=True)
EMB_CACHE = OUT_DIR / "c1_embeddings_cache.npz"

FEW_SHOT_CLUSTER_IDS = {
    "grp_39125",
    "grp_14252",
    "grp_3289",
    "grp_6590",
    "grp_56067",
    "grp_56805",
}


def compute_scalar_c1_features(df: pd.DataFrame, temp: float) -> np.ndarray:
    l0 = df["logit_0"].to_numpy(dtype=np.float64)
    l1 = df["logit_1"].to_numpy(dtype=np.float64)
    p = np.clip(df["prob_phish_cal"].to_numpy(dtype=np.float64), 1e-7, 1.0 - 1e-7)
    ent = df["entropy"].to_numpy(dtype=np.float64)
    margin = (l1 - l0) / temp
    abs_margin = np.abs(margin)
    m = np.maximum(l0 / temp, l1 / temp)
    lse = m + np.log(np.exp(l0 / temp - m) + np.exp(l1 / temp - m))
    energy = -temp * lse
    max_logit = np.maximum(l0, l1)
    min_logit = np.minimum(l0, l1)
    texts = df["text_canonical"].fillna("").astype(str).tolist()
    n_url_tok = np.array([math.log1p(t.count("<URL>")) for t in texts], dtype=np.float64)
    n_ent_tok = np.array([math.log1p(t.count("<ENT>")) for t in texts], dtype=np.float64)
    has_url_tok = (n_url_tok > 0).astype(np.float64)
    return np.column_stack(
        [
            ent,
            np.log(np.clip(ent, 1e-6, 1.0)),
            p,
            margin,
            abs_margin,
            energy,
            max_logit,
            min_logit,
            n_url_tok,
            n_ent_tok,
            has_url_tok,
        ]
    ).astype(np.float32)


def ecdf_rank(ref_sorted: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.searchsorted(ref_sorted, x, side="right").astype(np.float64) / max(len(ref_sorted), 1)


class OODFeatureTransformer:
    """Fits embedding density / kNN / Mahalanobis reference STRICTLY on fold-train."""

    def __init__(self, pca_dim: int = 32, k_nn: int = 15):
        self.pca_dim = pca_dim
        self.k_nn = k_nn

    def fit(self, h_ref: np.ndarray, p1_ref: np.ndarray, y_pred_ref: np.ndarray):
        ham_m = p1_ref < 0.05
        phish_m = p1_ref > 0.95
        self.h_ref_all = h_ref.astype(np.float32)
        self.pred_ref_all = y_pred_ref.astype(np.int32)
        self.h_ham = h_ref[ham_m].astype(np.float32)
        self.h_phish = h_ref[phish_m].astype(np.float32)

        self.pca = PCA(n_components=self.pca_dim, random_state=SEED).fit(self.h_ref_all)
        z_ham = self.pca.transform(self.h_ham)
        z_phish = self.pca.transform(self.h_phish)
        self.mu_ham = z_ham.mean(axis=0)
        self.mu_phish = z_phish.mean(axis=0)
        centered = np.vstack([z_ham - self.mu_ham, z_phish - self.mu_phish])
        lw = LedoitWolf().fit(centered)
        self.prec = lw.precision_.astype(np.float64)
        return self

    def _topk_cos_mean(self, h_q: np.ndarray, h_bank: np.ndarray, k: int, exclude_self: bool = False) -> np.ndarray:
        n = h_q.shape[0]
        out = np.zeros(n, dtype=np.float32)
        chunk = 1024
        k_eff = k + (1 if exclude_self else 0)
        for i in range(0, n, chunk):
            sim = h_q[i : i + chunk] @ h_bank.T
            part = np.partition(sim, -k_eff, axis=1)[:, -k_eff:]
            if exclude_self:
                part.sort(axis=1)
                part = part[:, :-1]
            out[i : i + chunk] = part.mean(axis=1)
        return out

    def _knn_disagree(self, h_q: np.ndarray, pred_q: np.ndarray, k: int = 25, exclude_self: bool = False) -> tuple[np.ndarray, np.ndarray]:
        n = h_q.shape[0]
        disagree = np.zeros(n, dtype=np.float32)
        mean_sim = np.zeros(n, dtype=np.float32)
        chunk = 512
        k_eff = k + (1 if exclude_self else 0)
        for i in range(0, n, chunk):
            sim = h_q[i : i + chunk] @ self.h_ref_all.T
            idx = np.argpartition(sim, -k_eff, axis=1)[:, -k_eff:]
            rows = np.arange(len(idx))[:, None]
            vals = sim[rows, idx]
            ord_k = np.argsort(-vals, axis=1)
            idx = idx[rows, ord_k]
            vals = vals[rows, ord_k]
            if exclude_self:
                idx = idx[:, 1:]
                vals = vals[:, 1:]
            nbr_preds = self.pred_ref_all[idx]
            disagree[i : i + chunk] = (nbr_preds != pred_q[i : i + chunk, None]).mean(axis=1)
            mean_sim[i : i + chunk] = vals.mean(axis=1)
        return disagree, mean_sim

    def transform(self, h_q: np.ndarray, pred_q: np.ndarray, exclude_self: bool = False) -> tuple[np.ndarray, np.ndarray]:
        z = self.pca.transform(h_q).astype(np.float64)
        dh = z - self.mu_ham
        dp = z - self.mu_phish
        maha_h = np.sqrt(np.maximum(np.sum((dh @ self.prec) * dh, axis=1), 0.0))
        maha_p = np.sqrt(np.maximum(np.sum((dp @ self.prec) * dp, axis=1), 0.0))
        maha_min = np.minimum(maha_h, maha_p)
        maha_ratio = np.minimum(maha_h, maha_p) / np.maximum(np.maximum(maha_h, maha_p), 1e-6)

        cos_ham = self._topk_cos_mean(h_q, self.h_ham, self.k_nn, exclude_self=exclude_self)
        cos_phish = self._topk_cos_mean(h_q, self.h_phish, self.k_nn, exclude_self=exclude_self)
        cos_max = np.maximum(cos_ham, cos_phish)
        cos_gap = np.abs(cos_ham - cos_phish)
        knn_dis, knn_sim = self._knn_disagree(h_q, pred_q, k=25, exclude_self=exclude_self)

        ood_feats = np.column_stack(
            [
                maha_h,        # 0
                maha_p,        # 1
                maha_min,      # 2
                maha_ratio,    # 3
                1.0 - cos_ham, # 4
                1.0 - cos_phish, # 5
                1.0 - cos_max, # 6
                cos_gap,       # 7
                knn_dis,       # 8
                1.0 - knn_sim, # 9
            ]
        ).astype(np.float32)
        return ood_feats, z.astype(np.float32)


def eval_gate_oof(name: str, scores: np.ndarray, df_val: pd.DataFrame) -> dict:
    y_err = (df_val["pred"].to_numpy() != df_val["label"].to_numpy()).astype(int)
    sub = df_val["sub_corpus"].to_numpy()
    auc = float(roc_auc_score(y_err, scores))
    ap = float(average_precision_score(y_err, scores))
    out = {"gate": name, "err_roc_auc": round(auc, 4), "err_pr_auc": round(ap, 4), "budgets": {}}
    for pct in [1, 2, 3]:
        thr = float(np.percentile(scores, 100.0 - pct))
        m = scores >= thr
        n_esc = int(m.sum())
        err_caught = int(y_err[m].sum())
        err_rec = float(err_caught / max(int(y_err.sum()), 1))
        err_prec = float(err_caught / max(n_esc, 1))
        legacy_waste = float(np.isin(sub[m], ["human_mixed", "spam_mixed"]).mean())
        priv_n = int((sub[m] == "private_manual").sum())
        priv_err = int(y_err[m & (sub == "private_manual")].sum())
        pure_n = int((sub[m] == "pure_phishing").sum())
        pure_err = int(y_err[m & (sub == "pure_phishing")].sum())
        bec_n = int((sub[m] == "modern_bec_2llm").sum())
        pub_err = int(y_err[m & (sub == "public_seeded")].sum())
        out["budgets"][f"{pct}pct"] = {
            "thr": round(thr, 6),
            "n_esc": n_esc,
            "err_caught": err_caught,
            "err_total": int(y_err.sum()),
            "err_recall": round(err_rec, 4),
            "err_precision": round(err_prec, 4),
            "legacy_enron_spam_share": round(legacy_waste, 4),
            "priv_esc_n": priv_n,
            "priv_err_caught": priv_err,
            "pure_phish_esc_n": pure_n,
            "pure_phish_err_caught": pure_err,
            "bec_esc_n": bec_n,
            "pub_err_caught": pub_err,
        }
    return out


class GateModel:
    """Self-contained fit/predict wrapper so OOF CV and final fit use 100% identical logic."""

    def __init__(self, spec: str):
        self.spec = spec

    def _feat_view(self, c1, ood, x16, z):
        if self.spec == "G2_L2D_Compact8_Unw":
            # 8 interpretable features: ent, log_ent, abs_margin, energy, maha_min, 1-cos_max, knn_dis, has_url
            return np.column_stack([c1[:, 0], c1[:, 1], c1[:, 4], c1[:, 5], ood[:, 2], ood[:, 6], ood[:, 8], c1[:, 10]])
        if self.spec in ("G3_L2D_Uncert_OOD_Tab16_Unw_C01", "G4_L2D_Uncert_OOD_Tab16_Unw_C003", "G6_Blend_Ent_L2D_Tab16_Unw"):
            return np.hstack([c1, ood, x16])
        if self.spec in ("G5_L2D_Full_PCA16_Unw_C005", "G7_Blend_Ent_L2D_Full_Unw"):
            return np.hstack([c1, ood, x16, z[:, :16]])
        return None

    def fit(self, c1, ood, x16, z, ent, y_err):
        self.ent_ref = np.sort(ent.astype(np.float64))
        self.maha_ref = np.sort(ood[:, 2].astype(np.float64))
        if self.spec in ("G0_Entropy_Baseline", "G1_Unsup_Ent07_Maha03", "G1b_Unsup_Ent08_Maha02"):
            return self
        X = self._feat_view(c1, ood, x16, z)
        self.sc = StandardScaler().fit(X)
        C_map = {
            "G2_L2D_Compact8_Unw": 0.2,
            "G3_L2D_Uncert_OOD_Tab16_Unw_C01": 0.1,
            "G4_L2D_Uncert_OOD_Tab16_Unw_C003": 0.03,
            "G5_L2D_Full_PCA16_Unw_C005": 0.05,
            "G6_Blend_Ent_L2D_Tab16_Unw": 0.05,
            "G7_Blend_Ent_L2D_Full_Unw": 0.03,
        }
        self.clf = LogisticRegression(C=C_map[self.spec], max_iter=1000, class_weight=None, random_state=SEED)
        self.clf.fit(self.sc.transform(X), y_err)
        self.l2d_ref = np.sort(self.clf.predict_proba(self.sc.transform(X))[:, 1])
        return self

    def predict(self, c1, ood, x16, z, ent) -> np.ndarray:
        if self.spec == "G0_Entropy_Baseline":
            return ent.astype(np.float64)
        if self.spec == "G1_Unsup_Ent07_Maha03":
            return 0.70 * ecdf_rank(self.ent_ref, ent) + 0.30 * ecdf_rank(self.maha_ref, ood[:, 2])
        if self.spec == "G1b_Unsup_Ent08_Maha02":
            return 0.80 * ecdf_rank(self.ent_ref, ent) + 0.20 * ecdf_rank(self.maha_ref, ood[:, 2])
        X = self._feat_view(c1, ood, x16, z)
        p_l2d = self.clf.predict_proba(self.sc.transform(X))[:, 1]
        if self.spec in ("G6_Blend_Ent_L2D_Tab16_Unw", "G7_Blend_Ent_L2D_Full_Unw"):
            # Smooth geometric blend in probability/rank space preserving both sharp top-tail & low Enron waste
            return 0.50 * ecdf_rank(self.ent_ref, ent) + 0.50 * ecdf_rank(self.l2d_ref, p_l2d)
        return p_l2d


def main():
    assert EMB_CACHE.exists(), f"Missing {EMB_CACHE}"
    z_cache = np.load(EMB_CACHE)
    val_h = z_cache["val_h"].astype(np.float32)
    test_h = z_cache["test_h"].astype(np.float32)
    unseen_h = z_cache["unseen_h"].astype(np.float32)
    val_x16 = z_cache["val_x16"].astype(np.float32)
    test_x16 = z_cache["test_x16"].astype(np.float32)
    unseen_x16 = z_cache["unseen_x16"].astype(np.float32)
    temp = float(z_cache["temp"])
    parity_diff = float(z_cache["parity_max_diff"])

    df_val_raw = pd.read_parquet(VAL_PQ)
    df_val = df_val_raw[~df_val_raw["cluster_group_id"].isin(FEW_SHOT_CLUSTER_IDS)].copy().reset_index(drop=True)
    df_test = pd.read_parquet(TEST_PQ).copy().reset_index(drop=True)
    df_unseen = pd.read_parquet(UNSEEN_PQ).copy().reset_index(drop=True)

    assert len(df_val) == len(val_h) and len(df_test) == len(test_h) and len(df_unseen) == len(unseen_h)
    assert not (set(df_val["cluster_group_id"]) & set(df_test["cluster_group_id"]))

    val_c1 = compute_scalar_c1_features(df_val, temp)
    test_c1 = compute_scalar_c1_features(df_test, temp)
    unseen_c1 = compute_scalar_c1_features(df_unseen, temp)

    y_val = df_val["label"].to_numpy()
    p1_val = df_val["prob_phish_cal"].to_numpy()
    pred_val = df_val["pred"].to_numpy()
    ent_val = df_val["entropy"].to_numpy()
    y_err_val = (pred_val != y_val).astype(int)
    groups_val = df_val["cluster_group_id"].to_numpy()

    specs = [
        "G0_Entropy_Baseline",
        "G1_Unsup_Ent07_Maha03",
        "G1b_Unsup_Ent08_Maha02",
        "G2_L2D_Compact8_Unw",
        "G3_L2D_Uncert_OOD_Tab16_Unw_C01",
        "G4_L2D_Uncert_OOD_Tab16_Unw_C003",
        "G5_L2D_Full_PCA16_Unw_C005",
        "G6_Blend_Ent_L2D_Tab16_Unw",
        "G7_Blend_Ent_L2D_Full_Unw",
    ]
    oof_scores = {sp: np.zeros(len(df_val), dtype=np.float64) for sp in specs}

    sgkf = StratifiedGroupKFold(n_splits=5)
    for fold, (tr_i, va_i) in enumerate(sgkf.split(val_c1, y_err_val, groups_val)):
        assert not (set(groups_val[tr_i]) & set(groups_val[va_i]))
        ood_tf = OODFeatureTransformer(pca_dim=32, k_nn=15).fit(val_h[tr_i], p1_val[tr_i], pred_val[tr_i])
        ood_tr, z_tr = ood_tf.transform(val_h[tr_i], pred_val[tr_i], exclude_self=True)
        ood_va, z_va = ood_tf.transform(val_h[va_i], pred_val[va_i], exclude_self=False)
        for sp in specs:
            gm = GateModel(sp).fit(val_c1[tr_i], ood_tr, val_x16[tr_i], z_tr, ent_val[tr_i], y_err_val[tr_i])
            oof_scores[sp][va_i] = gm.predict(val_c1[va_i], ood_va, val_x16[va_i], z_va, ent_val[va_i])

    print(f"=== [5-FOLD CLUSTER-DISJOINT OOF CV on val_c2_tune (n={len(df_val)}, err={y_err_val.sum()})] ===")
    reports = []
    for sp in specs:
        r = eval_gate_oof(sp, oof_scores[sp], df_val)
        reports.append(r)
        b1, b2, b3 = r["budgets"]["1pct"], r["budgets"]["2pct"], r["budgets"]["3pct"]
        print(
            f"  {sp:34s} | AUC={r['err_roc_auc']:.4f} PR={r['err_pr_auc']:.4f} | "
            f"@1%: {b1['err_caught']:2d}/65 (leg={100*b1['legacy_enron_spam_share']:4.1f}%) | "
            f"@2%: {b2['err_caught']:2d}/65 (leg={100*b2['legacy_enron_spam_share']:4.1f}%) | "
            f"@3%: {b3['err_caught']:2d}/65 (leg={100*b3['legacy_enron_spam_share']:4.1f}%, priv={b3['priv_esc_n']}, pure={b3['pure_phish_esc_n']})"
        )

    # Select winning gate strictly by OOF composite: mean error recall @ {1,2,3}% + 0.2*PR-AUC
    cands = [r for r in reports if r["gate"] != "G0_Entropy_Baseline"]
    best_r = max(
        cands,
        key=lambda r: (
            (r["budgets"]["1pct"]["err_recall"] + r["budgets"]["2pct"]["err_recall"] + r["budgets"]["3pct"]["err_recall"]) / 3.0
            + 0.25 * r["err_pr_auc"]
        ),
    )
    BEST_GATE_NAME = best_r["gate"]
    print(f"\n[WINNER ON OOF VAL_C2_TUNE] {BEST_GATE_NAME} | AUC={best_r['err_roc_auc']:.4f} | PR-AUC={best_r['err_pr_auc']:.4f}")

    # Fit FINAL frozen gate on full val_c2_tune (NEVER touching test!)
    ood_final = OODFeatureTransformer(pca_dim=32, k_nn=15).fit(val_h, p1_val, pred_val)
    ood_val_f, z_val_f = ood_final.transform(val_h, pred_val, exclude_self=True)
    ood_test_f, z_test_f = ood_final.transform(test_h, df_test["pred"].to_numpy(), exclude_self=False)
    ood_unseen_f, z_unseen_f = ood_final.transform(unseen_h, df_unseen["pred"].to_numpy(), exclude_self=False)

    gm_final = GateModel(BEST_GATE_NAME).fit(val_c1, ood_val_f, val_x16, z_val_f, ent_val, y_err_val)
    val_gate_oof = oof_scores[BEST_GATE_NAME]
    test_gate_score = gm_final.predict(test_c1, ood_test_f, test_x16, z_test_f, df_test["entropy"].to_numpy())
    unseen_gate_score = gm_final.predict(unseen_c1, ood_unseen_f, unseen_x16, z_unseen_f, df_unseen["entropy"].to_numpy())

    # Use OOF val scores to set exact unbiased thresholds
    ood_thrs = {pct: float(np.percentile(val_gate_oof, 100.0 - pct)) for pct in [1, 2, 3]}
    ent_thrs = {pct: float(np.percentile(ent_val, 100.0 - pct)) for pct in [1, 2, 3]}

    df_qwen_te = pd.read_parquet(QWEN_TEST_PQ)
    already_scored_test = df_qwen_te["llm_ran"].to_numpy() == 1

    val_union_mask = (ent_val >= ent_thrs[3]) | (val_gate_oof >= ood_thrs[3])
    rng_v = np.random.default_rng(SEED)
    val_conf_pool = np.where(~val_union_mask)[0]
    val_conf_pick = rng_v.choice(val_conf_pool, size=min(80, len(val_conf_pool)), replace=False)
    val_to_score = sorted(set(np.where(val_union_mask)[0].tolist()) | set(val_conf_pick.tolist()))

    test_ood_top3 = test_gate_score >= ood_thrs[3]
    test_delta_to_score = sorted(np.where(test_ood_top3 & (~already_scored_test))[0].tolist())

    unseen_ood_top3_idx = np.where(unseen_gate_score >= ood_thrs[3])[0]
    unseen_ent_top3_idx = np.where(df_unseen["entropy"].to_numpy() >= ent_thrs[3])[0]
    if len(unseen_ood_top3_idx) > 350:
        unseen_ood_top3_idx = unseen_ood_top3_idx[np.argsort(-unseen_gate_score[unseen_ood_top3_idx])[:350]]
    if len(unseen_ent_top3_idx) > 350:
        unseen_ent_top3_idx = unseen_ent_top3_idx[np.argsort(-df_unseen["entropy"].to_numpy()[unseen_ent_top3_idx])[:350]]
    unseen_to_score = sorted(set(unseen_ood_top3_idx.tolist()) | set(unseen_ent_top3_idx.tolist()))

    total_s2 = len(val_to_score) + len(test_delta_to_score) + len(unseen_to_score)
    print("\n=== [FINAL STAGE-2 DELTA PLAN FOR COLAB L4] ===")
    print(f"  val_c2_tune union (Ent3% U OOD3% + 80 conf): {len(val_to_score)} emails")
    print(
        f"  test OOD Top-3%: {int(test_ood_top3.sum())} ({100*test_ood_top3.mean():.2f}%) | "
        f"already scored: {int((test_ood_top3 & already_scored_test).sum())} | NEW delta: {len(test_delta_to_score)}"
    )
    print(f"  unseen_8llm_ham union (cap 350/gate): {len(unseen_to_score)} emails")
    print(f"  TOTAL Qwen3.5-9B emails (Part A): {total_s2} (~{total_s2 * 1.35 / 60.0:.1f} min)")

    np.savez_compressed(
        OUT_DIR / "c2_ood_gate_scores.npz",
        val_row_ids=df_val["row_id"].to_numpy(),
        test_row_ids=df_test["row_id"].to_numpy(),
        unseen_row_ids=df_unseen["row_id"].to_numpy(),
        val_gate_oof=val_gate_oof.astype(np.float32),
        test_gate_score=test_gate_score.astype(np.float32),
        unseen_gate_score=unseen_gate_score.astype(np.float32),
        val_maha_min=ood_val_f[:, 2].astype(np.float32),
        test_maha_min=ood_test_f[:, 2].astype(np.float32),
        unseen_maha_min=ood_unseen_f[:, 2].astype(np.float32),
        val_knn_dis=ood_val_f[:, 8].astype(np.float32),
        test_knn_dis=ood_test_f[:, 8].astype(np.float32),
        unseen_knn_dis=ood_unseen_f[:, 8].astype(np.float32),
        val_ood_feats=ood_val_f.astype(np.float32),
        test_ood_feats=ood_test_f.astype(np.float32),
        unseen_ood_feats=ood_unseen_f.astype(np.float32),
    )

    plan = {
        "best_gate_name": BEST_GATE_NAME,
        "parity_max_diff": round(parity_diff, 6),
        "ent_thrs_val": {str(k): round(v, 6) for k, v in ent_thrs.items()},
        "ood_thrs_val_oof": {str(k): round(v, 6) for k, v in ood_thrs.items()},
        "oof_cv_reports": reports,
        "val_to_score_idx": val_to_score,
        "test_delta_to_score_idx": test_delta_to_score,
        "unseen_to_score_idx": unseen_to_score,
        "counts": {
            "val_to_score": len(val_to_score),
            "test_ood_top3_total": int(test_ood_top3.sum()),
            "test_already_scored_overlap": int((test_ood_top3 & already_scored_test).sum()),
            "test_delta_to_score": len(test_delta_to_score),
            "unseen_to_score": len(unseen_to_score),
            "total_stage2_emails": total_s2,
        },
    }
    (OUT_DIR / "c2_ood_gate_oof_and_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(f"[SAVED] {OUT_DIR / 'c2_ood_gate_oof_and_plan.json'}")


if __name__ == "__main__":
    main()
