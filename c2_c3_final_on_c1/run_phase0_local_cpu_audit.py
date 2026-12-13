"""
Phase 0 — Local CPU-Only Audit, Cluster Split Manifest, Per-Fold Gate Union & Backfill Queue Builder.
Strictly ZERO local GPU usage (does not import torch; enforces CUDA_VISIBLE_DEVICES="").

Outputs written to: c2_c3_final_on_c1/round4d_phase0_audit/
  1. val_c2_split_manifest.json          (SHA-256 locked 50/50 cluster-disjoint split: val_c2_dev vs val_c2_thr)
  2. phase0_dev_gate_model.pkl           (Frozen G4 model fit STRICTLY on val_c2_dev, SHA-256 locked)
  3. phase0_dev_gate_scores.npz          (5-fold OOF dev scores + full dev-fit scores on thr, test, unseen)
  4. backfill_queue_val.parquet          (Exact union of missing S2 rows across ALL 5 folds fit/val + full dev + thr)
  5. backfill_queue_test.parquet         (Exact missing S2 rows on test for OOD1% U DualRobust under dev-fit G4)
  6. backfill_queue_unseen.parquet       (Exact missing S2 rows on unseen_8llm_ham for OOD1% U DualRobust under dev-fit G4)
  7. local_audit_round4d_verified.json   (Full provenance, per-fold coverage, historical integer CM + 5-way neg strata, HF check)
"""
import hashlib
import json
import math
import os
import pickle
import re
import time
from pathlib import Path

# Hard guard: zero local GPU
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd
from scipy.stats import binom
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

SEED = 42
np.random.seed(SEED)

BASE = Path(r"C:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat")
VAL_PQ = BASE / "c1_outputs" / "c1_track_a_val_c2_tune_preds_for_c2.parquet"
TEST_PQ = BASE / "c1_outputs" / "c1_track_a_test_preds_for_c2.parquet"
UNSEEN_PQ = BASE / "c2_c3_final_on_c1" / "c1_unseen_8llm_ham_preds.parquet"
V2_DIR = BASE / "c2_c3_final_on_c1" / "c2_v2_ood_fusion"
EMB_CACHE = V2_DIR / "c1_embeddings_cache.npz"
VAL_S2_PQ = V2_DIR / "c2_stage2_val_preds_qwen3_5_9b.parquet"
OLD_TEST_S2_PQ = BASE / "c2_c3_final_on_c1" / "qwen3_5_9b" / "c2_stage2_test_preds_qwen3_5_9b.parquet"
DELTA_TEST_S2_PQ = V2_DIR / "c2_stage2_test_ood_delta_qwen3_5_9b.parquet"
UNSEEN_S2_PQ = V2_DIR / "c2_stage2_unseen_preds_qwen3_5_9b.parquet"
V2_JSON = V2_DIR / "c2_v2_ood_fusion_results_qwen3_5_9b.json"
OLD_GATE_NPZ = V2_DIR / "c2_ood_gate_scores.npz"
AUDIT_V25_JSON = BASE / "ban-giao-ban-cung-nhom" / "01_data_pipeline_v2_5" / "audit_report_v2_5.json"

OUT_DIR = BASE / "c2_c3_final_on_c1" / "round4d_phase0_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FEW_SHOT_CLUSTER_IDS = {
    "grp_39125",
    "grp_14252",
    "grp_3289",
    "grp_6590",
    "grp_56067",
    "grp_56805",
}

_WORD_RE = re.compile(r"[a-zA-Z]{2,}")
_CTA_URG = re.compile(
    r"\b(?:urgent|immediately|action required|within \d+ hours?|suspend(?:ed)?|lock(?:ed)?|"
    r"expir(?:e|es|ing|ed)|final notice|deadline|asap|right away|deactivat(?:e|ed|ion)|warning|alert)\b",
    re.I,
)
_CTA_CRED = re.compile(
    r"\b(?:verify|confirm|validate|login|log in|sign in|password|passcode|credential|mfa|2fa|sso|"
    r"authenticate|reauthenticate|security check|account access|unlock|reactivate|update your account)\b",
    re.I,
)
_CTA_FIN = re.compile(
    r"\b(?:invoice|payment|wire|remittance|bank|billing|refund|transaction|transfer|beneficiary|"
    r"routing|payroll|tax|w-2|credit card|debit|overdue|purchase order|po-|million|funds|deposit)\b",
    re.I,
)
_CTA_ATT = re.compile(
    r"\b(?:attach(?:ed|ment)|see attached|open the file|download|document|pdf|docx|xlsx|zip|"
    r"reply(?:ing)? (?:to this|directly|with)|respond|call me|contact us|reach out|confirm receipt)\b",
    re.I,
)
_PRO_2 = re.compile(r"\b(?:you|your|yours|yourself)\b", re.I)
_PRO_1 = re.compile(r"\b(?:we|our|ours|us|ourselves)\b", re.I)
_CURR = re.compile(r"[$€£¥]|\b(?:usd|eur|gbp)\b", re.I)
_STRIP_SPEC = re.compile(r"<(?:URL|ENT|YEAR|EMAIL)>")


def sha256_str(s: str) -> str:
    return hashlib.sha256(str(s or "").encode("utf-8")).hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_16_features_vec(text_str: str) -> np.ndarray:
    t = _STRIP_SPEC.sub(" ", str(text_str or ""))
    if " | " in t:
        sp, bp = t.split(" | ", 1)
    else:
        sp, bp = "", t
    ws = _WORD_RE.findall(t)
    nw = max(len(ws), 1)
    nc = max(len(t), 1)
    al = len(re.findall(r"[A-Za-z]", t))
    up = len(re.findall(r"[A-Z]", t))
    dg = len(re.findall(r"[0-9]", t))
    return np.array(
        [
            math.log1p(len(sp.strip())),
            math.log1p(len(bp.strip())),
            math.log1p(len(ws)),
            sum(len(w) for w in ws) / nw,
            up / max(al, 1),
            dg / nc,
            math.log1p(t.count("!")),
            math.log1p(t.count("?")),
            float(len(_CURR.findall(t))),
            len(_PRO_2.findall(t)) / nw,
            len(_PRO_1.findall(t)) / nw,
            len(set(w.lower() for w in ws)) / nw,
            float(len(_CTA_URG.findall(t))),
            float(len(_CTA_CRED.findall(t))),
            float(len(_CTA_FIN.findall(t))),
            float(len(_CTA_ATT.findall(t))),
        ],
        dtype=np.float32,
    )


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


class OODFeatureTransformer:
    """Bit-identical to build_c2_ood_gate.py, fit STRICTLY on fold-train / val_c2_dev."""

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
        k_eff = min(k + (1 if exclude_self else 0), len(h_bank))
        for i in range(0, n, chunk):
            sim = h_q[i : i + chunk] @ h_bank.T
            part = np.partition(sim, -k_eff, axis=1)[:, -k_eff:]
            if exclude_self and k_eff > 1:
                part.sort(axis=1)
                part = part[:, :-1]
            out[i : i + chunk] = part.mean(axis=1)
        return out

    def _knn_disagree(self, h_q: np.ndarray, pred_q: np.ndarray, k: int = 25, exclude_self: bool = False) -> tuple[np.ndarray, np.ndarray]:
        n = h_q.shape[0]
        disagree = np.zeros(n, dtype=np.float32)
        mean_sim = np.zeros(n, dtype=np.float32)
        chunk = 512
        k_eff = min(k + (1 if exclude_self else 0), len(self.h_ref_all))
        for i in range(0, n, chunk):
            sim = h_q[i : i + chunk] @ self.h_ref_all.T
            idx = np.argpartition(sim, -k_eff, axis=1)[:, -k_eff:]
            rows = np.arange(len(idx))[:, None]
            vals = sim[rows, idx]
            ord_k = np.argsort(-vals, axis=1)
            idx = idx[rows, ord_k]
            vals = vals[rows, ord_k]
            if exclude_self and k_eff > 1:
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
                maha_h,
                maha_p,
                maha_min,
                maha_ratio,
                1.0 - cos_ham,
                1.0 - cos_phish,
                1.0 - cos_max,
                cos_gap,
                knn_dis,
                1.0 - knn_sim,
            ]
        ).astype(np.float32)
        return ood_feats, z.astype(np.float32)


class G4GateModel:
    """G4_L2D_Uncert_OOD_Tab16_Unw_C003 — exact spec."""

    def fit(self, c1, ood, x16, y_err):
        X = np.hstack([c1, ood, x16])
        self.sc = StandardScaler().fit(X)
        self.clf = LogisticRegression(C=0.03, max_iter=1000, class_weight=None, random_state=SEED)
        self.clf.fit(self.sc.transform(X), y_err)
        return self

    def predict(self, c1, ood, x16) -> np.ndarray:
        X = np.hstack([c1, ood, x16])
        return self.clf.predict_proba(self.sc.transform(X))[:, 1]


def exact_binomial_cp95_k(n: int, alpha_fpr: float = 0.01, delta: float = 0.05) -> dict:
    """Exact largest integer k such that P[Bin(n, alpha_fpr) <= k] <= delta."""
    best_k = -1
    for k in range(0, n + 1):
        p_le = float(binom.cdf(k, n, alpha_fpr))
        if p_le <= delta:
            best_k = k
        else:
            break
    from scipy.stats import beta as beta_dist

    ub_k = float(beta_dist.ppf(1.0 - delta, best_k + 1, n - best_k)) if 0 <= best_k < n else 1.0
    ub_k1 = float(beta_dist.ppf(1.0 - delta, best_k + 2, n - (best_k + 1))) if (best_k + 1) < n else 1.0
    return {
        "n": int(n),
        "k": int(best_k),
        "p_bin_le_k": round(float(binom.cdf(best_k, n, alpha_fpr)), 6) if best_k >= 0 else 0.0,
        "cp95_ub_at_k": round(ub_k, 6),
        "cp95_ub_at_k_plus_1": round(ub_k1, 6),
        "order_stat_rank_1based": int(n - best_k) if best_k >= 0 else int(n),
    }


def extract_prompt_literals(py_path: Path) -> dict:
    txt = py_path.read_text(encoding="utf-8")
    out = {}
    for var in ["SYSTEM_PROMPT_BASELINE", "SYSTEM_PROMPT_HARDENED", "SYSTEM_PROMPT"]:
        m = re.search(rf"^{var}\s*=\s*\((.*?)\n\)", txt, re.M | re.S)
        if m:
            # Evaluate string literal safely via ast
            import ast

            val = ast.literal_eval("(" + m.group(1) + ")")
            out[var] = {"len": len(val), "sha256": sha256_str(val)}
    return out


def classify_s2_coverage(open_row_ids: np.ndarray, cache_df: pd.DataFrame, require_logit_hit_col: bool) -> dict:
    """
    Strict 1:1 left-join classification BEFORE any default fill:
      n_open == n_valid + n_fallback + n_missing
    """
    req = pd.DataFrame({"row_id": np.asarray(open_row_ids, dtype=np.int64)})
    assert req["row_id"].is_unique, "Duplicate open_row_ids!"
    assert cache_df["row_id"].is_unique, "Duplicate row_id in cache_df!"

    cols = ["row_id", "llm_ran", "llm_json_ok", "llm_logit_diff"]
    if "llm_logit_hit" in cache_df.columns:
        cols.append("llm_logit_hit")
    m = req.merge(cache_df[cols], on="row_id", how="left", validate="one_to_one")

    ran = m["llm_ran"].notna() & (m["llm_ran"] == 1)
    json_ok = m["llm_json_ok"].notna() & (m["llm_json_ok"] == 1)
    logit_fin = m["llm_logit_diff"].notna() & np.isfinite(m["llm_logit_diff"].astype(float))
    if "llm_logit_hit" in m.columns and require_logit_hit_col:
        # Where llm_logit_hit is present, require == 1; if column exists with NaN from legacy merge, handle explicitly
        hit_ok = m["llm_logit_hit"].notna() & (m["llm_logit_hit"] == 1)
    elif "llm_logit_hit" in m.columns:
        # Hybrid cache (old test without logit_hit + delta test with logit_hit)
        hit_ok = m["llm_logit_hit"].isna() | (m["llm_logit_hit"] == 1)
    else:
        hit_ok = pd.Series(True, index=m.index)

    is_missing = ~ran
    is_valid = ran & json_ok & logit_fin & hit_ok
    is_fallback = ran & (~is_valid)

    n_open = int(len(m))
    n_valid = int(is_valid.sum())
    n_fallback = int(is_fallback.sum())
    n_missing = int(is_missing.sum())
    assert n_open == n_valid + n_fallback + n_missing, "Coverage partition invariant violated!"

    return {
        "n_open": n_open,
        "n_valid": n_valid,
        "n_fallback": n_fallback,
        "n_missing": n_missing,
        "missing_row_ids": m.loc[is_missing, "row_id"].astype(np.int64).tolist(),
        "fallback_row_ids": m.loc[is_fallback, "row_id"].astype(np.int64).tolist(),
    }


def check_hf_llama_access() -> dict:
    res = {"checked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    try:
        from huggingface_hub import HfApi, get_token

        tok = get_token()
        res["local_hf_token_present"] = bool(tok)
        api = HfApi(token=tok)
        for repo_id in ["meta-llama/Llama-3.1-8B-Instruct", "unsloth/Meta-Llama-3.1-8B-Instruct"]:
            try:
                info = api.model_info(repo_id)
                gated = getattr(info, "gated", None)
                sha = getattr(info, "sha", None)
                # Try checking config.json accessibility (real gate check!)
                can_read_config = False
                err_msg = None
                try:
                    url = f"https://huggingface.co/{repo_id}/resolve/main/config.json"
                    import urllib.request

                    req = urllib.request.Request(url, method="HEAD")
                    if tok:
                        req.add_header("Authorization", f"Bearer {tok}")
                    with urllib.request.urlopen(req, timeout=10) as resp:
                        can_read_config = resp.status == 200
                except Exception as e_cfg:
                    err_msg = f"{type(e_cfg).__name__}: {str(e_cfg)[:120]}"
                res[repo_id] = {
                    "accessible_metadata": True,
                    "gated": gated,
                    "revision_sha": sha,
                    "can_read_config_with_local_token": can_read_config,
                    "config_check_error": err_msg,
                }
            except Exception as e:
                res[repo_id] = {"accessible_metadata": False, "error": f"{type(e).__name__}: {str(e)[:160]}"}
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {str(e)[:160]}"
    return res


def main():
    t0 = time.time()
    print("[PHASE-0] Starting pure-CPU Local Audit (CUDA_VISIBLE_DEVICES='')...", flush=True)

    # 1. Load raw parquets & embeddings cache
    df_val_raw = pd.read_parquet(VAL_PQ)
    df_val = df_val_raw[~df_val_raw["cluster_group_id"].isin(FEW_SHOT_CLUSTER_IDS)].copy().reset_index(drop=True)
    df_test = pd.read_parquet(TEST_PQ).copy().reset_index(drop=True)
    df_unseen = pd.read_parquet(UNSEEN_PQ).copy().reset_index(drop=True)

    z_cache = np.load(EMB_CACHE)
    val_h = z_cache["val_h"].astype(np.float32)
    test_h = z_cache["test_h"].astype(np.float32)
    unseen_h = z_cache["unseen_h"].astype(np.float32)
    val_x16 = z_cache["val_x16"].astype(np.float32)
    test_x16 = z_cache["test_x16"].astype(np.float32)
    unseen_x16 = z_cache["unseen_x16"].astype(np.float32)
    temp = float(z_cache["temp"])

    assert len(df_val) == len(val_h) and len(df_test) == len(test_h) and len(df_unseen) == len(unseen_h)
    assert df_val["row_id"].is_unique and df_test["row_id"].is_unique and df_unseen["row_id"].is_unique

    # 2. Strict Provenance & Metadata Leakage Audit
    val_clu = set(df_val["cluster_group_id"])
    test_clu = set(df_test["cluster_group_id"])
    unseen_clu = set(df_unseen["cluster_group_id"])
    val_sha = set(df_val["text_canonical"].fillna("").map(sha256_str))
    test_sha = set(df_test["text_canonical"].fillna("").map(sha256_str))
    unseen_sha = set(df_unseen["text_canonical"].fillna("").map(sha256_str))

    assert len(val_clu & test_clu) == 0, "Val-Test cluster leak!"
    assert len(FEW_SHOT_CLUSTER_IDS & val_clu) == 0, "Few-shot in val!"
    assert len(FEW_SHOT_CLUSTER_IDS & test_clu) == 0, "Few-shot in test!"
    assert len(FEW_SHOT_CLUSTER_IDS & unseen_clu) == 0, "Few-shot in unseen!"

    # Check 16 tabular features derive PURELY from text_canonical (linear correlation = 1.0000 with scaled cache!)
    rng_chk = np.random.default_rng(SEED)
    idx_chk = rng_chk.choice(len(df_test), size=500, replace=False)
    x16_recomp = np.stack([extract_16_features_vec(df_test.loc[i, "text_canonical"]) for i in idx_chk]).astype(np.float64)
    x16_cached = test_x16[idx_chk].astype(np.float64)
    # Because cache is clip((raw - mean)/scale, -10, 10), verify on unclipped rows |cached| < 9.99 correlation == 1.0
    tab16_corrs = []
    for j in range(16):
        m_nc = np.abs(x16_cached[:, j]) < 9.99
        if m_nc.sum() > 10 and np.std(x16_recomp[m_nc, j]) > 1e-8:
            c = float(np.corrcoef(x16_recomp[m_nc, j], x16_cached[m_nc, j])[0, 1])
        else:
            c = 1.0
        tab16_corrs.append(round(c, 6))
    assert min(tab16_corrs) > 0.9999, f"Tab16 mismatch with text_canonical: {tab16_corrs}"

    # Check pipeline V2.5.1 audit JSON for train/val_dev/val_cal_c1/masked_8llm_zeroshot provenance
    v25_audit = json.loads(AUDIT_V25_JSON.read_text(encoding="utf-8"))
    masked_dir = BASE / "datasets" / "02-anti-pluto-multi-llm-emails" / "masked"
    masked_raw_files = sorted(p.name for p in masked_dir.glob("*")) if masked_dir.exists() else []

    # Check prompt parity between old test runner & V2 runner
    prompts_old = extract_prompt_literals(BASE / "c2_c3_final_on_c1" / "run_c2_c3_final_on_c1.py")
    prompts_v2 = extract_prompt_literals(BASE / "c2_c3_final_on_c1" / "run_stage2_val_ood_and_c5_pi.py")
    baseline_prompt_parity = (
        prompts_old.get("SYSTEM_PROMPT", {}).get("sha256")
        == prompts_v2.get("SYSTEM_PROMPT_BASELINE", {}).get("sha256")
    )

    provenance = {
        "n_val_rows": int(len(df_val)),
        "n_val_clusters": int(len(val_clu)),
        "n_test_rows": int(len(df_test)),
        "n_test_clusters": int(len(test_clu)),
        "n_unseen_rows": int(len(df_unseen)),
        "n_unseen_clusters": int(len(unseen_clu)),
        "cluster_overlap_val_test": int(len(val_clu & test_clu)),
        "cluster_overlap_val_unseen": int(len(val_clu & unseen_clu)),
        "cluster_overlap_test_unseen": int(len(test_clu & unseen_clu)),
        "cluster_overlap_fewshot_any": int(len(FEW_SHOT_CLUSTER_IDS & (val_clu | test_clu | unseen_clu))),
        "text_canonical_sha256_overlap_val_test": int(len(val_sha & test_sha)),
        "text_canonical_sha256_overlap_val_unseen": int(len(val_sha & unseen_sha)),
        "text_canonical_sha256_overlap_test_unseen": int(len(test_sha & unseen_sha)),
        "tab16_recompute_vs_cache_min_corr": float(min(tab16_corrs)),
        "tab16_recompute_vs_cache_corrs": tab16_corrs,
        "v25_pipeline_all_hard_assertions_passed": bool(v25_audit.get("all_hard_assertions_passed", False)),
        "v25_exact_overlap_post_v2_5": v25_audit.get("exact_overlap_post_v2_5", {}),
        "v25_stress_sizes": v25_audit.get("stress_sizes", {}),
        "masked_8llm_zeroshot_scope_note": (
            "C1 Stage-1 stress test only (25,252 rows, historical verified in audit_report_v2_5.json; "
            "no per-row C2 parquet/Stage-2 cache exists on disk; excluded from C2 Cascade tables)."
        ),
        "masked_raw_dir_files": masked_raw_files,
        "prompts_old_vs_v2_parity": {
            "baseline_system_prompt_sha_equal": baseline_prompt_parity,
            "old_runner": prompts_old,
            "v2_runner": prompts_v2,
        },
    }
    print(
        f"[PROVENANCE] val-test clu_ov={provenance['cluster_overlap_val_test']} | "
        f"val-test text_sha_ov={provenance['text_canonical_sha256_overlap_val_test']} | "
        f"test-unseen text_sha_ov={provenance['text_canonical_sha256_overlap_test_unseen']} | "
        f"tab16_min_corr={provenance['tab16_recompute_vs_cache_min_corr']} | "
        f"prompt_sha_equal={baseline_prompt_parity}",
        flush=True,
    )

    # 3. Create & SHA-lock 50/50 Cluster-Disjoint Split Manifest (val_c2_dev vs val_c2_thr)
    clu_df = (
        df_val.groupby("cluster_group_id", sort=True)
        .agg(
            label_max=("label", "max"),
            sub_mode=("sub_corpus", lambda s: s.mode().iloc[0]),
            n_rows=("row_id", "count"),
        )
        .reset_index()
    )
    strat_key = clu_df["label_max"].astype(str) + "__" + clu_df["sub_mode"].astype(str)
    # Collapse any stratum with <2 clusters into label_max only
    vc = strat_key.value_counts()
    strat_safe = np.where(strat_key.isin(vc[vc >= 2].index), strat_key, "RARE__" + clu_df["label_max"].astype(str))
    skf2 = StratifiedKFold(n_splits=2, shuffle=True, random_state=SEED)
    dev_c_idx, thr_c_idx = next(skf2.split(clu_df, strat_safe))

    dev_clusters = sorted(clu_df.iloc[dev_c_idx]["cluster_group_id"].tolist())
    thr_clusters = sorted(clu_df.iloc[thr_c_idx]["cluster_group_id"].tolist())
    dev_clu_set, thr_clu_set = set(dev_clusters), set(thr_clusters)
    assert len(dev_clu_set & thr_clu_set) == 0, "val_c2_dev & val_c2_thr cluster overlap!"
    assert len(dev_clu_set | thr_clu_set) == len(val_clu), "Split lost clusters!"

    dev_mask = df_val["cluster_group_id"].isin(dev_clu_set).to_numpy()
    thr_mask = df_val["cluster_group_id"].isin(thr_clu_set).to_numpy()
    assert int(dev_mask.sum() + thr_mask.sum()) == len(df_val)

    dev_idx = np.where(dev_mask)[0]
    thr_idx = np.where(thr_mask)[0]

    # Exact binomial CP95 k for actual val_c2_thr counts
    df_dev = df_val.iloc[dev_idx].reset_index(drop=True)
    df_thr = df_val.iloc[thr_idx].reset_index(drop=True)
    n_thr_neg_rows = int((df_thr["label"] == 0).sum())
    n_thr_neg_clusters = int(df_thr[df_thr["label"] == 0]["cluster_group_id"].nunique())
    cp95_exact_thr_cluster = exact_binomial_cp95_k(n_thr_neg_clusters, alpha_fpr=0.01, delta=0.05)
    cp95_exact_thr_row = exact_binomial_cp95_k(n_thr_neg_rows, alpha_fpr=0.01, delta=0.05)

    manifest = {
        "schema_version": "round4d_val_c2_split_v1",
        "seed": SEED,
        "source_val_parquet": str(VAL_PQ.relative_to(BASE)),
        "excluded_few_shot_clusters": sorted(FEW_SHOT_CLUSTER_IDS),
        "summary": {
            "val_c2_dev": {
                "n_rows": int(len(df_dev)),
                "n_clusters": int(len(dev_clusters)),
                "n_pos_rows": int((df_dev["label"] == 1).sum()),
                "n_neg_rows": int((df_dev["label"] == 0).sum()),
                "n_neg_clusters": int(df_dev[df_dev["label"] == 0]["cluster_group_id"].nunique()),
                "n_c1_errors": int((df_dev["pred"] != df_dev["label"]).sum()),
                "sub_corpus_counts": df_dev["sub_corpus"].value_counts().to_dict(),
            },
            "val_c2_thr": {
                "n_rows": int(len(df_thr)),
                "n_clusters": int(len(thr_clusters)),
                "n_pos_rows": int((df_thr["label"] == 1).sum()),
                "n_neg_rows": n_thr_neg_rows,
                "n_neg_clusters": n_thr_neg_clusters,
                "n_c1_errors": int((df_thr["pred"] != df_thr["label"]).sum()),
                "sub_corpus_counts": df_thr["sub_corpus"].value_counts().to_dict(),
                "exact_binomial_cp95_cluster": cp95_exact_thr_cluster,
                "exact_binomial_cp95_row": cp95_exact_thr_row,
            },
        },
        "dev_cluster_ids": dev_clusters,
        "thr_cluster_ids": thr_clusters,
        "dev_row_ids": sorted(df_dev["row_id"].astype(int).tolist()),
        "thr_row_ids": sorted(df_thr["row_id"].astype(int).tolist()),
    }
    manifest_bytes = json.dumps(manifest, indent=2).encode("utf-8")
    manifest["manifest_sha256"] = sha256_bytes(manifest_bytes)
    manifest_path = OUT_DIR / "val_c2_split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[SPLIT] dev={len(df_dev)} rows ({len(dev_clusters)} clu, err={manifest['summary']['val_c2_dev']['n_c1_errors']}) | "
        f"thr={len(df_thr)} rows ({len(thr_clusters)} clu, neg_clu={n_thr_neg_clusters} -> CP95 k={cp95_exact_thr_cluster['k']}, "
        f"neg_row={n_thr_neg_rows} -> CP95 k={cp95_exact_thr_row['k']})",
        flush=True,
    )

    # 4. Strict 5-Fold Cluster-CV G4 inside val_c2_dev + Full val_c2_dev Fit + Per-Fold Gate Union
    val_c1 = compute_scalar_c1_features(df_val, temp)
    test_c1 = compute_scalar_c1_features(df_test, temp)
    unseen_c1 = compute_scalar_c1_features(df_unseen, temp)

    dev_c1, thr_c1 = val_c1[dev_idx], val_c1[thr_idx]
    dev_h, thr_h = val_h[dev_idx], val_h[thr_idx]
    dev_x16, thr_x16 = val_x16[dev_idx], val_x16[thr_idx]
    dev_p1, thr_p1 = df_dev["prob_phish_cal"].to_numpy(), df_thr["prob_phish_cal"].to_numpy()
    dev_pred, thr_pred = df_dev["pred"].to_numpy(), df_thr["pred"].to_numpy()
    dev_ent, thr_ent = df_dev["entropy"].to_numpy(), df_thr["entropy"].to_numpy()
    dev_y, thr_y = df_dev["label"].to_numpy(), df_thr["label"].to_numpy()
    dev_y_err = (dev_pred != dev_y).astype(int)
    dev_groups = df_dev["cluster_group_id"].to_numpy()
    dev_row_ids = df_dev["row_id"].to_numpy(dtype=np.int64)
    thr_row_ids = df_thr["row_id"].to_numpy(dtype=np.int64)

    # Load existing verified Stage-2 caches BEFORE any default fill
    df_val_s2 = pd.read_parquet(VAL_S2_PQ).reset_index(drop=True)
    df_old_test_s2 = pd.read_parquet(OLD_TEST_S2_PQ).reset_index(drop=True)
    df_delta_test_s2 = pd.read_parquet(DELTA_TEST_S2_PQ).reset_index(drop=True)
    df_unseen_s2 = pd.read_parquet(UNSEEN_S2_PQ).reset_index(drop=True)

    # Merge old test + delta test cleanly (preserving original llm_logit_hit where present, NaN on old test)
    df_test_s2 = df_old_test_s2[["row_id", "llm_ran", "llm_json_ok", "llm_logit_diff"]].copy()
    df_test_s2["llm_logit_hit"] = np.nan
    delta_map = df_delta_test_s2.set_index("row_id")
    # Verify delta row_ids are unique and exist in df_test_s2
    assert delta_map.index.is_unique
    for rid, r in delta_map.iterrows():
        m_r = df_test_s2["row_id"] == rid
        assert int(m_r.sum()) == 1
        df_test_s2.loc[m_r, "llm_ran"] = r["llm_ran"]
        df_test_s2.loc[m_r, "llm_json_ok"] = r["llm_json_ok"]
        df_test_s2.loc[m_r, "llm_logit_diff"] = r["llm_logit_diff"]
        df_test_s2.loc[m_r, "llm_logit_hit"] = r["llm_logit_hit"]

    # 5-fold Cluster-CV STRICTLY inside val_c2_dev
    sgkf5 = StratifiedGroupKFold(n_splits=5)
    dev_oof_g4 = np.zeros(len(df_dev), dtype=np.float64)
    dev_fold_id = np.full(len(df_dev), -1, dtype=np.int32)
    fold_records = []
    val_union_required_rids = set()

    for fold, (tr_i, va_i) in enumerate(sgkf5.split(dev_c1, dev_y_err, dev_groups)):
        assert not (set(dev_groups[tr_i]) & set(dev_groups[va_i])), f"Fold {fold} cluster leak!"
        dev_fold_id[va_i] = fold

        # Fit OOD transformer & G4 STRICTLY on dev_train_k
        ood_tf_k = OODFeatureTransformer(pca_dim=32, k_nn=15).fit(dev_h[tr_i], dev_p1[tr_i], dev_pred[tr_i])
        ood_tr_k, _ = ood_tf_k.transform(dev_h[tr_i], dev_pred[tr_i], exclude_self=True)
        ood_va_k, _ = ood_tf_k.transform(dev_h[va_i], dev_pred[va_i], exclude_self=False)
        gm_k = G4GateModel().fit(dev_c1[tr_i], ood_tr_k, dev_x16[tr_i], dev_y_err[tr_i])

        s_tr_k = gm_k.predict(dev_c1[tr_i], ood_tr_k, dev_x16[tr_i])
        s_va_k = gm_k.predict(dev_c1[va_i], ood_va_k, dev_x16[va_i])
        dev_oof_g4[va_i] = s_va_k

        # Fold-k gate thresholds strictly from dev_train_k (for both fit-set and val-set gating inside fold k)
        # Note: use inner 4-fold OOF on dev_train_k to set unbiased fold-k OOD thresholds (avoid in-sample shift!)
        inner_oof_k = np.zeros(len(tr_i), dtype=np.float64)
        sgkf_in = StratifiedGroupKFold(n_splits=4)
        for itr, iva in sgkf_in.split(dev_c1[tr_i], dev_y_err[tr_i], dev_groups[tr_i]):
            g_itr, g_iva = tr_i[itr], tr_i[iva]
            otf_in = OODFeatureTransformer(pca_dim=32, k_nn=15).fit(dev_h[g_itr], dev_p1[g_itr], dev_pred[g_itr])
            o_itr, _ = otf_in.transform(dev_h[g_itr], dev_pred[g_itr], exclude_self=True)
            o_iva, _ = otf_in.transform(dev_h[g_iva], dev_pred[g_iva], exclude_self=False)
            gm_in = G4GateModel().fit(dev_c1[g_itr], o_itr, dev_x16[g_itr], dev_y_err[g_itr])
            inner_oof_k[iva] = gm_in.predict(dev_c1[g_iva], o_iva, dev_x16[g_iva])

        tau_ood1_k = float(np.percentile(inner_oof_k, 99.0))
        tau_ood2_k = float(np.percentile(inner_oof_k, 98.0))
        tau_ent15_k = float(np.percentile(dev_ent[tr_i], 98.5))

        # Union of OOD1% U DualRobust open rows on dev_train_k (using inner_oof_k for unbiased fit gating) AND dev_val_k (using s_va_k)
        tr_open_mask = (inner_oof_k >= tau_ood1_k) | (inner_oof_k >= tau_ood2_k) | (dev_ent[tr_i] >= tau_ent15_k)
        va_open_mask = (s_va_k >= tau_ood1_k) | (s_va_k >= tau_ood2_k) | (dev_ent[va_i] >= tau_ent15_k)

        tr_open_rids = dev_row_ids[tr_i[tr_open_mask]]
        va_open_rids = dev_row_ids[va_i[va_open_mask]]
        val_union_required_rids.update(tr_open_rids.tolist())
        val_union_required_rids.update(va_open_rids.tolist())

        cov_tr = classify_s2_coverage(tr_open_rids, df_val_s2, require_logit_hit_col=True)
        cov_va = classify_s2_coverage(va_open_rids, df_val_s2, require_logit_hit_col=True)
        fold_records.append(
            {
                "fold": fold,
                "n_train_rows": int(len(tr_i)),
                "n_val_rows": int(len(va_i)),
                "tau_ood1_k": round(tau_ood1_k, 6),
                "tau_ood2_k": round(tau_ood2_k, 6),
                "tau_ent15_k": round(tau_ent15_k, 6),
                "train_open_coverage": {k: v for k, v in cov_tr.items() if not k.endswith("_ids")},
                "val_open_coverage": {k: v for k, v in cov_va.items() if not k.endswith("_ids")},
            }
        )

    dev_oof_auc = float(roc_auc_score(dev_y_err, dev_oof_g4))
    dev_oof_ap = float(average_precision_score(dev_y_err, dev_oof_g4))

    # Fit FINAL G4 strictly on full val_c2_dev
    ood_tf_dev = OODFeatureTransformer(pca_dim=32, k_nn=15).fit(dev_h, dev_p1, dev_pred)
    ood_dev_f, _ = ood_tf_dev.transform(dev_h, dev_pred, exclude_self=True)
    ood_thr_f, _ = ood_tf_dev.transform(thr_h, thr_pred, exclude_self=False)
    ood_test_f, _ = ood_tf_dev.transform(test_h, df_test["pred"].to_numpy(), exclude_self=False)
    ood_unseen_f, _ = ood_tf_dev.transform(unseen_h, df_unseen["pred"].to_numpy(), exclude_self=False)

    gm_dev = G4GateModel().fit(dev_c1, ood_dev_f, dev_x16, dev_y_err)
    thr_g4 = gm_dev.predict(thr_c1, ood_thr_f, thr_x16)
    test_g4 = gm_dev.predict(test_c1, ood_test_f, test_x16)
    unseen_g4 = gm_dev.predict(unseen_c1, ood_unseen_f, unseen_x16)

    # Frozen Gate thresholds strictly from val_c2_dev (OOF G4 for unbiased out-of-sample quantiles + dev entropy)
    tau_ood1_dev = float(np.percentile(dev_oof_g4, 99.0))
    tau_ood2_dev = float(np.percentile(dev_oof_g4, 98.0))
    tau_ent15_dev = float(np.percentile(dev_ent, 98.5))

    # Full dev & thr open rows (OOD1% and DualRobust)
    dev_open_ood1 = dev_oof_g4 >= tau_ood1_dev
    dev_open_dr = (dev_ent >= tau_ent15_dev) | (dev_oof_g4 >= tau_ood2_dev)
    dev_open_union = dev_open_ood1 | dev_open_dr

    thr_open_ood1 = thr_g4 >= tau_ood1_dev
    thr_open_dr = (thr_ent >= tau_ent15_dev) | (thr_g4 >= tau_ood2_dev)
    thr_open_union = thr_open_ood1 | thr_open_dr

    val_union_required_rids.update(dev_row_ids[dev_open_union].tolist())
    val_union_required_rids.update(thr_row_ids[thr_open_union].tolist())

    cov_dev_ood1 = classify_s2_coverage(dev_row_ids[dev_open_ood1], df_val_s2, require_logit_hit_col=True)
    cov_dev_dr = classify_s2_coverage(dev_row_ids[dev_open_dr], df_val_s2, require_logit_hit_col=True)
    cov_thr_ood1 = classify_s2_coverage(thr_row_ids[thr_open_ood1], df_val_s2, require_logit_hit_col=True)
    cov_thr_dr = classify_s2_coverage(thr_row_ids[thr_open_dr], df_val_s2, require_logit_hit_col=True)
    cov_val_total_union = classify_s2_coverage(np.array(sorted(val_union_required_rids), dtype=np.int64), df_val_s2, require_logit_hit_col=True)

    # Test & unseen open rows under dev-fit G4
    test_ent = df_test["entropy"].to_numpy()
    unseen_ent = df_unseen["entropy"].to_numpy()
    test_rids = df_test["row_id"].to_numpy(dtype=np.int64)
    unseen_rids = df_unseen["row_id"].to_numpy(dtype=np.int64)

    test_open_ood1 = test_g4 >= tau_ood1_dev
    test_open_dr = (test_ent >= tau_ent15_dev) | (test_g4 >= tau_ood2_dev)
    test_open_union = test_open_ood1 | test_open_dr

    unseen_open_ood1 = unseen_g4 >= tau_ood1_dev
    unseen_open_dr = (unseen_ent >= tau_ent15_dev) | (unseen_g4 >= tau_ood2_dev)
    unseen_open_union = unseen_open_ood1 | unseen_open_dr

    cov_test_ood1 = classify_s2_coverage(test_rids[test_open_ood1], df_test_s2, require_logit_hit_col=False)
    cov_test_dr = classify_s2_coverage(test_rids[test_open_dr], df_test_s2, require_logit_hit_col=False)
    cov_test_union = classify_s2_coverage(test_rids[test_open_union], df_test_s2, require_logit_hit_col=False)

    cov_unseen_ood1 = classify_s2_coverage(unseen_rids[unseen_open_ood1], df_unseen_s2, require_logit_hit_col=True)
    cov_unseen_dr = classify_s2_coverage(unseen_rids[unseen_open_dr], df_unseen_s2, require_logit_hit_col=True)
    cov_unseen_union = classify_s2_coverage(unseen_rids[unseen_open_union], df_unseen_s2, require_logit_hit_col=True)

    # Save backfill queues (exact row_id + cluster_group_id + text_canonical + text_sha256)
    def save_queue(df_src: pd.DataFrame, missing_rids: list[int], out_pq: Path, split_name: str):
        sub = df_src[df_src["row_id"].isin(missing_rids)][["row_id", "cluster_group_id", "label", "sub_corpus", "text_canonical"]].copy()
        sub["split"] = split_name
        sub["input_text_sha256"] = sub["text_canonical"].fillna("").map(sha256_str)
        sub = sub.sort_values("row_id").reset_index(drop=True)
        assert len(sub) == len(missing_rids)
        sub.to_parquet(out_pq, index=False)
        return len(sub)

    n_q_val = save_queue(df_val, cov_val_total_union["missing_row_ids"], OUT_DIR / "backfill_queue_val.parquet", "val_c2_tune")
    n_q_test = save_queue(df_test, cov_test_union["missing_row_ids"], OUT_DIR / "backfill_queue_test.parquet", "test")
    n_q_unseen = save_queue(df_unseen, cov_unseen_union["missing_row_ids"], OUT_DIR / "backfill_queue_unseen.parquet", "unseen_8llm_ham")

    print(
        f"[DEV-G4] val_c2_dev 5-fold OOF AUC={dev_oof_auc:.4f} PR={dev_oof_ap:.4f} | "
        f"tau_ood1={tau_ood1_dev:.6f} tau_ood2={tau_ood2_dev:.6f} tau_ent15={tau_ent15_dev:.6f}",
        flush=True,
    )
    print(
        f"[BACKFILL QUEUES (OOD1% U DualRobust under dev-fit G4)]\n"
        f"  val (all 5 folds fit/val + full dev + thr): open={cov_val_total_union['n_open']} | valid={cov_val_total_union['n_valid']} | fb={cov_val_total_union['n_fallback']} | MISSING={n_q_val}\n"
        f"  test   OOD1%: open={cov_test_ood1['n_open']} (missing={cov_test_ood1['n_missing']}, fb={cov_test_ood1['n_fallback']}) | DualRobust: open={cov_test_dr['n_open']} (missing={cov_test_dr['n_missing']}, fb={cov_test_dr['n_fallback']}) | UNION MISSING={n_q_test}\n"
        f"  unseen OOD1%: open={cov_unseen_ood1['n_open']} (missing={cov_unseen_ood1['n_missing']}) | DualRobust: open={cov_unseen_dr['n_open']} (missing={cov_unseen_dr['n_missing']}) | UNION MISSING={n_q_unseen}",
        flush=True,
    )

    # Save frozen dev-fit G4 model + scores
    gate_bundle = {
        "schema_version": "round4d_dev_g4_v1",
        "manifest_sha256": manifest["manifest_sha256"],
        "ood_transformer": ood_tf_dev,
        "g4_model": gm_dev,
        "tau_ood1_dev": tau_ood1_dev,
        "tau_ood2_dev": tau_ood2_dev,
        "tau_ent15_dev": tau_ent15_dev,
        "temp": temp,
    }
    gate_pkl_path = OUT_DIR / "phase0_dev_gate_model.pkl"
    with gate_pkl_path.open("wb") as f:
        pickle.dump(gate_bundle, f)
    gate_pkl_sha = sha256_file(gate_pkl_path)

    np.savez_compressed(
        OUT_DIR / "phase0_dev_gate_scores.npz",
        dev_row_ids=dev_row_ids,
        thr_row_ids=thr_row_ids,
        test_row_ids=test_rids,
        unseen_row_ids=unseen_rids,
        dev_fold_id=dev_fold_id,
        dev_oof_g4=dev_oof_g4.astype(np.float64),
        thr_g4=thr_g4.astype(np.float64),
        test_g4=test_g4.astype(np.float64),
        unseen_g4=unseen_g4.astype(np.float64),
        tau_ood1_dev=np.array([tau_ood1_dev], dtype=np.float64),
        tau_ood2_dev=np.array([tau_ood2_dev], dtype=np.float64),
        tau_ent15_dev=np.array([tau_ent15_dev], dtype=np.float64),
    )

    # 5. Exact Historical Pre-4D Confusion Matrices + 5-Way Negative Strata (Direct from raw predictions)
    gz_old = np.load(OLD_GATE_NPZ)
    v2_res = json.loads(V2_JSON.read_text(encoding="utf-8"))
    a_old, b_old = v2_res["platt_calibration_val"]["a"], v2_res["platt_calibration_val"]["b"]
    y_t = df_test["label"].to_numpy()
    p1_t = df_test["prob_phish_cal"].to_numpy(dtype=np.float64)
    urlless_m = (y_t == 1) & (df_test["is_truly_url_less"].to_numpy() == 1)
    neg_strata_names = ["human_mixed", "spam_mixed", "public_seeded", "private_manual", "modern_bec_2llm"]

    def _sigmoid(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))

    # Historical test S2 (using strict s2_valid fallback vs legacy fill-0 comparison!)
    ran_t = df_test_s2["llm_ran"].fillna(0).to_numpy() == 1
    jok_t = df_test_s2["llm_json_ok"].fillna(0).to_numpy() == 1
    hit_t = df_test_s2["llm_logit_hit"].isna().to_numpy() | (df_test_s2["llm_logit_hit"].fillna(0).to_numpy() == 1)
    fin_t = np.isfinite(df_test_s2["llm_logit_diff"].fillna(np.nan).to_numpy(dtype=np.float64))
    s2_valid_t = ran_t & jok_t & hit_t & fin_t
    p2_t_strict = np.where(s2_valid_t, _sigmoid(a_old * df_test_s2["llm_logit_diff"].fillna(0.0).to_numpy() + b_old), p1_t)

    ent_v_old = df_val["entropy"].to_numpy()
    ood_v_old = gz_old["val_gate_oof"].astype(np.float64)
    ood_t_old = gz_old["test_gate_score"].astype(np.float64)
    mt_o1_old = ood_t_old >= float(np.percentile(ood_v_old, 99.0))
    mt_dr_old = (test_ent >= float(np.percentile(ent_v_old, 98.5))) | (ood_t_old >= float(np.percentile(ood_v_old, 98.0)))

    def exact_cm_row(label: str, scores: np.ndarray, thr: float, gate_m: np.ndarray) -> dict:
        pred = (scores > thr).astype(int)
        n_ties = int((scores == thr).sum())
        tp = int(((pred == 1) & (y_t == 1)).sum())
        fp = int(((pred == 1) & (y_t == 0)).sum())
        tn = int(((pred == 0) & (y_t == 0)).sum())
        fn = int(((pred == 0) & (y_t == 1)).sum())
        assert tp + fn == 3412 and fp + tn == 15163
        strata = {}
        for sn in neg_strata_names:
            sm = (y_t == 0) & (df_test["sub_corpus"].to_numpy() == sn)
            sfp = int(((pred == 1) & sm).sum())
            strata[sn] = {"fp": sfp, "n": int(sm.sum()), "fpr": round(sfp / max(int(sm.sum()), 1), 5)}
        return {
            "label": label,
            "thr": round(float(thr), 6),
            "n_ties_at_thr": n_ties,
            "n_gate_open": int(gate_m.sum()),
            "n_s2_fallback_in_open": int((gate_m & (~s2_valid_t)).sum()),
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
            "macro_f1": round(float(f1_score(y_t, pred, average="macro")), 5),
            "five_way_neg_strata": strata,
        }

    hist_cm = [
        exact_cm_row("HIST_Stage1_C1_at_0.231081", p1_t, 0.231081, np.zeros(len(y_t), dtype=bool)),
        exact_cm_row("HIST_OOD1pct_PlattReplace_strictFB_at_0.1123", np.where(mt_o1_old, p2_t_strict, p1_t), 0.1123, mt_o1_old),
        exact_cm_row("HIST_OOD1pct_PlattReplace_strictFB_at_0.231081", np.where(mt_o1_old, p2_t_strict, p1_t), 0.231081, mt_o1_old),
        exact_cm_row("HIST_DualRobust_PlattReplace_strictFB_at_0.4406", np.where(mt_dr_old, p2_t_strict, p1_t), 0.4406, mt_dr_old),
    ]

    # 6. HF Llama-3.1-8B-Instruct access check (HTTP metadata only)
    hf_check = check_hf_llama_access()
    print(f"[HF CHECK] {json.dumps(hf_check, indent=2)}", flush=True)

    # 7. Save full verified audit JSON
    audit_out = {
        "schema_version": "round4d_phase0_audit_v1",
        "runtime_sec": round(time.time() - t0, 2),
        "gpu_used_local": False,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "manifest_path": str(manifest_path.relative_to(BASE)),
        "manifest_sha256": manifest["manifest_sha256"],
        "gate_model_pkl_sha256": gate_pkl_sha,
        "provenance_audit": provenance,
        "split_summary": manifest["summary"],
        "dev_g4_5fold_cv": {
            "oof_err_roc_auc": round(dev_oof_auc, 5),
            "oof_err_pr_auc": round(dev_oof_ap, 5),
            "frozen_gate_thresholds_from_dev": {
                "tau_ood1_dev": round(tau_ood1_dev, 6),
                "tau_ood2_dev": round(tau_ood2_dev, 6),
                "tau_ent15_dev": round(tau_ent15_dev, 6),
            },
            "per_fold_coverage": fold_records,
        },
        "s2_coverage_under_dev_fit_g4": {
            "val_dev_ood1": {k: v for k, v in cov_dev_ood1.items() if not k.endswith("_ids")},
            "val_dev_dual_robust": {k: v for k, v in cov_dev_dr.items() if not k.endswith("_ids")},
            "val_thr_ood1": {k: v for k, v in cov_thr_ood1.items() if not k.endswith("_ids")},
            "val_thr_dual_robust": {k: v for k, v in cov_thr_dr.items() if not k.endswith("_ids")},
            "val_all_folds_plus_full_union": {k: v for k, v in cov_val_total_union.items() if not k.endswith("_ids")},
            "test_ood1": {k: v for k, v in cov_test_ood1.items() if not k.endswith("_ids")},
            "test_dual_robust": {k: v for k, v in cov_test_dr.items() if not k.endswith("_ids")},
            "test_union": {k: v for k, v in cov_test_union.items() if not k.endswith("_ids")},
            "unseen_ood1": {k: v for k, v in cov_unseen_ood1.items() if not k.endswith("_ids")},
            "unseen_dual_robust": {k: v for k, v in cov_unseen_dr.items() if not k.endswith("_ids")},
            "unseen_union": {k: v for k, v in cov_unseen_union.items() if not k.endswith("_ids")},
        },
        "backfill_queue_counts": {
            "val_union_all_folds_plus_dev_thr": n_q_val,
            "test_union_ood1_plus_dr": n_q_test,
            "unseen_union_ood1_plus_dr": n_q_unseen,
            "total_qwen_backfill_if_both_gates": n_q_val + n_q_test + n_q_unseen,
            "total_qwen_backfill_if_ood1_only": n_q_val + cov_test_ood1["n_missing"] + cov_unseen_ood1["n_missing"],
        },
        "historical_pre4d_exact_cm_strict_fallback": hist_cm,
        "hf_llama_access_check": hf_check,
    }
    out_json = OUT_DIR / "local_audit_round4d_verified.json"
    out_json.write_text(json.dumps(audit_out, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {out_json} in {audit_out['runtime_sec']}s", flush=True)


if __name__ == "__main__":
    main()
