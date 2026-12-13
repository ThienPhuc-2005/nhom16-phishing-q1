import gc
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

T0 = time.time()
SEED = 42
rng = np.random.default_rng(SEED)

V2_DIR = Path(r"C:\Users\atlan\.gemini\antigravity\brain\50ebb2dc-99ae-4f7e-975c-a3dae14fc062\scratch\kaggle_out_v2")
OUT_DIR = Path(r"c:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat\colab_c2_c3_demo")
OUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_COLS = [
    "f_subj_len_log", "f_body_len_log", "f_word_cnt_log", "f_avg_word_len",
    "f_upper_ratio", "f_digit_ratio", "f_excl_log", "f_quest_log",
    "f_currency_cnt", "f_pronoun_2nd_ratio", "f_pronoun_1st_pl_ratio", "f_ttr",
    "f_cta_urgency", "f_cta_credential", "f_cta_financial", "f_cta_attach_reply",
]


def load_strict_phish_splits():
    tr_f = pd.read_parquet(V2_DIR / "track_a_binary/train_full.parquet")
    va_f = pd.read_parquet(V2_DIR / "track_a_binary/val.parquet")
    te_f = pd.read_parquet(V2_DIR / "track_a_binary/test.parquet")
    spam_all = pd.read_parquet(V2_DIR / "stress_tests/phishfuzzer_spam_fpr_test.parquet")
    spam_all = spam_all.copy()
    spam_all["label"] = 0
    spam_all["sub_corpus"] = "phishfuzzer_commercial_spam"

    # Split PhishFuzzer Spam strictly by cluster_group_id into 70% train / 15% val / 15% test
    sp_grps = spam_all["cluster_group_id"].unique()
    rng_sp = np.random.default_rng(SEED)
    rng_sp.shuffle(sp_grps)
    n1 = int(0.70 * len(sp_grps))
    n2 = int(0.85 * len(sp_grps))
    sp_tr = spam_all[spam_all["cluster_group_id"].isin(set(sp_grps[:n1]))]
    sp_va = spam_all[spam_all["cluster_group_id"].isin(set(sp_grps[n1:n2]))]
    sp_te = spam_all[spam_all["cluster_group_id"].isin(set(sp_grps[n2:]))]

    def _keep_strict_train(df: pd.DataFrame) -> pd.DataFrame:
        # Clean StrictPhish:
        # 1) PhishFuzzer (Valid=0, Phishing=1)
        # 2) modern_bec_2llm (50/50 benign & phish)
        # 3) Legacy & Anti-PLUTO Human: Pure Phishing (Nazario+Nigerian=1) vs Benign Ham (=0)
        # EXCLUDE BOTH classes of legacy_seeded_8llm from train (zero 8-LLM benign shortcut!)
        # EXCLUDE spam_mixed/human_mixed label=1 (zero Spam=1 vs Spam=0 contradiction!)
        m_fuz = df["dataset"] == "phishfuzzer"
        m_bec = (df["dataset"] == "anti_pluto_llm") & (df["sub_corpus"] == "modern_bec_2llm")
        m_pure_p = df["dataset"].isin(["legacy", "anti_pluto_human"]) & (df["sub_corpus"] == "pure_phishing") & (df["label"] == 1)
        m_ham = df["dataset"].isin(["legacy", "anti_pluto_human"]) & (df["label"] == 0)
        return df[m_fuz | m_bec | m_pure_p | m_ham]

    tr_clean = pd.concat([_keep_strict_train(tr_f), sp_tr], ignore_index=True)
    va_clean = pd.concat([_keep_strict_train(va_f), sp_va], ignore_index=True)
    te_clean = pd.concat([_keep_strict_train(te_f), sp_te], ignore_index=True)

    # Also keep held-out Unseen 8-LLM Benign (zero-shot OOD LLM-Ham FPR audit!)
    te_8llm_ham = te_f[(te_f["dataset"] == "anti_pluto_llm") & (te_f["sub_corpus"] == "legacy_seeded_8llm") & (te_f["label"] == 0)].copy()
    te_8llm_ham["sub_corpus"] = "unseen_8llm_ham_ood"

    # Split va_clean strictly by cluster_group_id into val_cal_c1 (50%) and val_c2_tune (50%)!
    va_grps = va_clean["cluster_group_id"].unique()
    rng_va = np.random.default_rng(SEED + 7)
    rng_va.shuffle(va_grps)
    mid = len(va_grps) // 2
    va_cal_c1 = va_clean[va_clean["cluster_group_id"].isin(set(va_grps[:mid]))].reset_index(drop=True)
    va_c2_tune = va_clean[va_clean["cluster_group_id"].isin(set(va_grps[mid:]))].reset_index(drop=True)

    # Hard cluster assertions
    assert not (set(tr_clean["cluster_group_id"]) & set(va_cal_c1["cluster_group_id"]))
    assert not (set(tr_clean["cluster_group_id"]) & set(va_c2_tune["cluster_group_id"]))
    assert not (set(va_cal_c1["cluster_group_id"]) & set(va_c2_tune["cluster_group_id"]))
    assert not (set(tr_clean["cluster_group_id"]) & set(te_clean["cluster_group_id"]))
    assert not (set(va_c2_tune["cluster_group_id"]) & set(te_clean["cluster_group_id"]))

    # Balance training set reasonably across sources so Legacy Ham doesn't drown PhishFuzzer/BEC
    parts = []
    for (ds, sc, lbl), g in tr_clean.groupby(["dataset", "sub_corpus", "label"]):
        cap = 4500 if (ds in ("legacy", "anti_pluto_human") and lbl == 0) else len(g)
        parts.append(g.sample(n=min(len(g), cap), random_state=SEED))
    tr_bal = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    return tr_bal, va_cal_c1, va_c2_tune, te_clean.reset_index(drop=True), te_8llm_ham.reset_index(drop=True)


def add_url_status_4way(df: pd.DataFrame) -> pd.Series:
    def _fn(r):
        if int(r.get("is_truly_url_less", 0)) == 1:
            return "naturally_urlless"
        if int(r.get("raw_link_slot_cnt", 0)) > 0 and int(r.get("raw_http_cnt", 0)) == 0:
            return "placeholder_present"
        if int(r.get("raw_http_cnt", 0)) > 0 or int(r.get("raw_bare_dom_cnt", 0)) > 0:
            return "has_url_raw"
        return "unknown"
    return df.apply(_fn, axis=1)


def fit_temperature_1d(logits: np.ndarray, y: np.ndarray) -> float:
    z = logits.astype(np.float64)
    y_i = y.astype(np.int64)

    def nll(t: float) -> float:
        zt = z / t
        zt -= zt.max(axis=1, keepdims=True)
        ez = np.exp(zt)
        p = ez / ez.sum(axis=1, keepdims=True)
        return float(-np.log(np.clip(p[np.arange(len(y_i)), y_i], 1e-12, 1.0)).mean())

    res = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
    return float(np.clip(res.x, 0.1, 10.0))


def softmax_np(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = logits.astype(np.float64) / float(temp)
    z -= z.max(axis=1, keepdims=True)
    ez = np.exp(z)
    return (ez / ez.sum(axis=1, keepdims=True)).astype(np.float32)


def binary_entropy(p1: np.ndarray) -> np.ndarray:
    p = np.clip(p1.astype(np.float64), 1e-7, 1.0 - 1e-7)
    return (-(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))).astype(np.float32)


def compute_ece(p1: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    conf = np.maximum(p1, 1.0 - p1)
    pred = (p1 >= 0.5).astype(int)
    acc = (pred == y).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (conf > b0) & (conf <= b1)
        if m.any():
            ece += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(ece)


def fit_fpr_threshold(p1: np.ndarray, y: np.ndarray, max_fpr: float = 0.01) -> float:
    fpr, _, thrs = roc_curve(y, p1)
    valid = np.where(fpr <= max_fpr)[0]
    if len(valid) == 0:
        return 0.95
    return float(np.clip(thrs[valid[-1]], 0.05, 0.999))


def build_handoff_df(df: pd.DataFrame, logits: np.ndarray, temp: float, thr_fpr1: float) -> pd.DataFrame:
    probs = softmax_np(logits, temp)
    p1 = probs[:, 1]
    ent = binary_entropy(p1)
    return pd.DataFrame({
        "row_id": np.arange(len(df), dtype=np.int64),
        "cluster_group_id": df["cluster_group_id"].astype(str).to_numpy(),
        "dataset": df["dataset"].astype(str).to_numpy(),
        "source": df["source"].astype(str).to_numpy(),
        "sub_corpus": df["sub_corpus"].astype(str).to_numpy(),
        "label": df["label"].astype(np.int64).to_numpy(),
        "url_status_4way": add_url_status_4way(df).to_numpy(),
        "is_truly_url_less": df["is_truly_url_less"].astype(np.int64).to_numpy(),
        "text_canonical": df["text_canonical"].fillna("").astype(str).to_numpy(),
        "text_url_dropped": df["text_url_dropped"].fillna("").astype(str).to_numpy(),
        "logit_0": logits[:, 0].astype(np.float32),
        "logit_1": logits[:, 1].astype(np.float32),
        "prob_phish_cal": p1.astype(np.float32),
        "entropy": ent.astype(np.float32),
        "pred": (p1 >= 0.5).astype(np.int64),
        "pred_val_fpr1pct": (p1 >= thr_fpr1).astype(np.int64),
        "thr_val_fpr1pct": np.full(len(df), thr_fpr1, dtype=np.float32),
    })


def eval_metrics(df_h: pd.DataFrame) -> dict:
    y = df_h["label"].to_numpy()
    p1 = df_h["prob_phish_cal"].to_numpy()
    pred = df_h["pred"].to_numpy()
    p_thr = df_h["pred_val_fpr1pct"].to_numpy()
    res = {
        "n": int(len(df_h)),
        "n_clusters": int(df_h["cluster_group_id"].nunique()),
        "n_pos": int((y == 1).sum()),
        "n_neg": int((y == 0).sum()),
        "macro_f1": round(float(f1_score(y, pred, average="macro", zero_division=0)), 4),
        "ece": round(compute_ece(p1, y), 4),
        "brier": round(float(np.mean((p1 - y) ** 2)), 4),
    }
    if len(np.unique(y)) == 2:
        res["roc_auc"] = round(float(roc_auc_score(y, p1)), 4)
        res["pr_auc"] = round(float(average_precision_score(y, p1)), 4)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        res["recall_05"] = round(float(tp / max(tp + fn, 1)), 4)
        res["fpr_05"] = round(float(fp / max(fp + tn, 1)), 4)
        tn2, fp2, fn2, tp2 = confusion_matrix(y, p_thr, labels=[0, 1]).ravel()
        res["recall_at_val_fpr1"] = round(float(tp2 / max(tp2 + fn2, 1)), 4)
        res["fpr_at_val_fpr1"] = round(float(fp2 / max(fp2 + tn2, 1)), 4)
        res["macro_f1_at_val_fpr1"] = round(float(f1_score(y, p_thr, average="macro", zero_division=0)), 4)
    elif y[0] == 0:
        res["fpr_05"] = round(float((pred == 1).mean()), 4)
        res["fpr_at_val_fpr1"] = round(float((p_thr == 1).mean()), 4)
    else:
        res["recall_05"] = round(float((pred == 1).mean()), 4)
        res["recall_at_val_fpr1"] = round(float((p_thr == 1).mean()), 4)
    return res


print("[1/4] Loading clean Track A-StrictPhish splits from V2.4 parquets...")
tr_bal, va_cal_c1, va_c2_tune, te_clean, te_8llm_ham = load_strict_phish_splits()
print(f"  train_strict={len(tr_bal):,} | val_cal_c1={len(va_cal_c1):,} | val_c2_tune={len(va_c2_tune):,} | test_strict={len(te_clean):,} | unseen_8llm_ham={len(te_8llm_ham):,}")

print("[2/4] Fitting Stage-1 M0 (TF-IDF Word(1,2) + 16 Tabular Features + Calibrated LogisticRegression)...")
vec = TfidfVectorizer(max_features=45000, ngram_range=(1, 2), min_df=3, sublinear_tf=True, dtype=np.float32)
scaler = StandardScaler()

def featurize(df: pd.DataFrame, fit: bool = False):
    txt = df["text_canonical"].fillna("").astype(str)
    X_txt = vec.fit_transform(txt) if fit else vec.transform(txt)
    X_tab_raw = df[FEATURE_COLS].fillna(0.0).to_numpy(dtype=np.float32)
    X_tab = scaler.fit_transform(X_tab_raw) if fit else scaler.transform(X_tab_raw)
    X_tab = np.clip(X_tab, -10.0, 10.0).astype(np.float32)
    return hstack([X_txt, csr_matrix(X_tab)], format="csr")

X_tr = featurize(tr_bal, fit=True)
clf = LogisticRegression(max_iter=600, C=2.0, class_weight="balanced")
clf.fit(X_tr, tr_bal["label"].to_numpy())

def raw_logits(df: pd.DataFrame):
    t_s = time.time()
    X = featurize(df, fit=False)
    # Binary decision_function -> 2-class symmetric logits [-d/2, +d/2]
    d = clf.decision_function(X).astype(np.float64)
    logits = np.stack([-0.5 * d, 0.5 * d], axis=1)
    ms = 1000.0 * (time.time() - t_s) / max(len(df), 1)
    return logits, ms

va_cal_logits, _ = raw_logits(va_cal_c1)
temp = fit_temperature_1d(va_cal_logits, va_cal_c1["label"].to_numpy())
p_cal_c1 = softmax_np(va_cal_logits, temp)[:, 1]
thr_fpr1 = fit_fpr_threshold(p_cal_c1, va_cal_c1["label"].to_numpy(), max_fpr=0.01)
ece_before = compute_ece(softmax_np(va_cal_logits, 1.0)[:, 1], va_cal_c1["label"].to_numpy())
ece_after = compute_ece(p_cal_c1, va_cal_c1["label"].to_numpy())
print(f"  Calibrated on val_cal_c1: T={temp:.4f} | ECE {ece_before:.4f} -> {ece_after:.4f} | thr@FPR<=1%={thr_fpr1:.4f}")

va_c2_logits, ms_va = raw_logits(va_c2_tune)
te_logits, ms_te = raw_logits(te_clean)
ham8_logits, _ = raw_logits(te_8llm_ham)

h_va_c2 = build_handoff_df(va_c2_tune, va_c2_logits, temp, thr_fpr1)
h_te_full = build_handoff_df(te_clean, te_logits, temp, thr_fpr1)
h_ham8 = build_handoff_df(te_8llm_ham, ham8_logits, temp, thr_fpr1)

# Build fast-demo stratified subsets for Colab Pro Qwen3.5-4B (so 100% real, fits inside 10 min before 9:30!)
# val_c2_tune_400: 200 highest-entropy + 200 random stratified from val_c2_tune (for C2 gate + fusion tuning!)
h_va_c2_save = h_va_c2.copy()
h_va_c2_save.to_parquet(OUT_DIR / "stage1_m0_val_c2_tune_full.parquet", index=False)

# Stratified 600-row real test set for Colab Pro C2/C3 rapid evaluation (preserving real mix + all BEC + urlless + spam!)
te_bec = h_te_full[h_te_full["sub_corpus"] == "modern_bec_2llm"]  # ~296 rows
te_priv = h_te_full[h_te_full["sub_corpus"] == "private_manual"]  # ~161 rows
te_spam = h_te_full[h_te_full["sub_corpus"] == "phishfuzzer_commercial_spam"].sample(n=min(150, (h_te_full["sub_corpus"] == "phishfuzzer_commercial_spam").sum()), random_state=SEED)
te_urlless = h_te_full[(h_te_full["label"] == 1) & (h_te_full["is_truly_url_less"] == 1)]
te_urlless = te_urlless[~te_urlless["row_id"].isin(set(te_bec["row_id"]) | set(te_priv["row_id"]))]
te_urlless = te_urlless.sample(n=min(100, len(te_urlless)), random_state=SEED)
te_ham = h_te_full[(h_te_full["label"] == 0) & (~h_te_full["sub_corpus"].isin(["modern_bec_2llm", "private_manual", "phishfuzzer_commercial_spam"]))].sample(n=200, random_state=SEED)
te_8ham_s = h_ham8.sample(n=min(100, len(h_ham8)), random_state=SEED)

h_te_demo = pd.concat([te_bec, te_priv, te_spam, te_urlless, te_ham, te_8ham_s], ignore_index=True)
h_te_demo["row_id"] = np.arange(len(h_te_demo), dtype=np.int64)
h_te_demo.to_parquet(OUT_DIR / "stage1_m0_test_pilot_1000.parquet", index=False)
h_te_full.to_parquet(OUT_DIR / "stage1_m0_test_full.parquet", index=False)

# Save smaller 300-row val_c2_tune sample (stratified across entropy quantiles so Stage-2 runs fast on Colab)
q_bins = pd.qcut(h_va_c2["entropy"], q=5, labels=False, duplicates="drop")
va_pilot = pd.concat([g.sample(n=min(60, len(g)), random_state=SEED) for _, g in h_va_c2.groupby(q_bins)], ignore_index=True)
va_pilot["row_id"] = np.arange(len(va_pilot), dtype=np.int64)
va_pilot.to_parquet(OUT_DIR / "stage1_m0_val_c2_pilot_300.parquet", index=False)

print("[3/4] Running Real Tier-1 XAI (Extractive Top-k Evidence Spans + Comprehensiveness & Sufficiency vs Random Control)...")
# For linear Stage-1 M0, exact token/n-gram attribution = w_i * tfidf_i (sub-millisecond!), verified by real occlusion!
vocab = vec.get_feature_names_out()
n_txt_feats = len(vocab)
coef_txt = clf.coef_[0][:n_txt_feats]

# Select 300 real test emails (150 predicted phish + 150 predicted benign, including BEC & URL-less)
xai_pos = h_te_demo[h_te_demo["label"] == 1].sample(n=min(150, (h_te_demo["label"] == 1).sum()), random_state=SEED)
xai_neg = h_te_demo[h_te_demo["label"] == 0].sample(n=min(150, (h_te_demo["label"] == 0).sum()), random_state=SEED)
df_xai = pd.concat([xai_pos, xai_neg], ignore_index=True)

# Map original tabular features back via simple text-only probability for strict text-faithfulness attribution
# AND full M0 (recomputing tabular features on occluded text!)
_WORD_RE = re.compile(r"[a-zA-Z]{2,}")
_CTA_URG = re.compile(r"\b(?:urgent|immediately|action required|within \d+ hours?|suspend(?:ed)?|lock(?:ed)?|expir(?:e|es|ing|ed)|final notice|deadline|asap|right away|deactivat(?:e|ed|ion)|warning|alert)\b", re.I)
_CTA_CRED = re.compile(r"\b(?:verify|confirm|validate|login|log in|sign in|password|passcode|credential|mfa|2fa|sso|authenticate|reauthenticate|security check|account access|unlock|reactivate|update your account)\b", re.I)
_CTA_FIN = re.compile(r"\b(?:invoice|payment|wire|remittance|bank|billing|refund|transaction|transfer|beneficiary|routing|payroll|tax|w-2|credit card|debit|overdue|purchase order|po-|million|funds|deposit)\b", re.I)
_CTA_ATT = re.compile(r"\b(?:attach(?:ed|ment)|see attached|open the file|download|document|pdf|docx|xlsx|zip|reply(?:ing)? (?:to this|directly|with)|respond|call me|contact us|reach out|confirm receipt)\b", re.I)
_PRO_2 = re.compile(r"\b(?:you|your|yours|yourself)\b", re.I)
_PRO_1 = re.compile(r"\b(?:we|our|ours|us|ourselves)\b", re.I)
_CURR = re.compile(r"[$€£¥]|\b(?:usd|eur|gbp)\b", re.I)
_STRIP_SPEC = re.compile(r"<(?:URL|ENT|YEAR)>")

def extract_16_vec(text_str: str) -> np.ndarray:
    t = _STRIP_SPEC.sub(" ", str(text_str or ""))
    sp, bp = t.split(" | ", 1) if " | " in t else ("", t)
    ws = _WORD_RE.findall(t)
    nw, nc = max(len(ws), 1), max(len(t), 1)
    al = len(re.findall(r"[A-Za-z]", t))
    up = len(re.findall(r"[A-Z]", t))
    dg = len(re.findall(r"[0-9]", t))
    return np.array([
        math.log1p(len(sp.strip())), math.log1p(len(bp.strip())), math.log1p(len(ws)),
        sum(len(w) for w in ws) / nw, up / max(al, 1), dg / nc,
        math.log1p(t.count("!")), math.log1p(t.count("?")), float(len(_CURR.findall(t))),
        len(_PRO_2.findall(t)) / nw, len(_PRO_1.findall(t)) / nw, len(set(w.lower() for w in ws)) / nw,
        float(len(_CTA_URG.findall(t))), float(len(_CTA_CRED.findall(t))),
        float(len(_CTA_FIN.findall(t))), float(len(_CTA_ATT.findall(t))),
    ], dtype=np.float32)

def score_texts_full_m0(texts: list[str]) -> np.ndarray:
    Xt = vec.transform(texts)
    Xtab = np.clip(scaler.transform(np.stack([extract_16_vec(t) for t in texts])), -10.0, 10.0).astype(np.float32)
    X = hstack([Xt, csr_matrix(Xtab)], format="csr")
    d = clf.decision_function(X).astype(np.float64)
    logits = np.stack([-0.5 * d, 0.5 * d], axis=1)
    return softmax_np(logits, temp)[:, 1]

t_xai = time.time()
X_xai_txt = vec.transform(df_xai["text_canonical"].tolist())
orig_texts = df_xai["text_canonical"].tolist()
p_orig = score_texts_full_m0(orig_texts)
pred_cls = (p_orig >= 0.5).astype(int)

removed_topk_texts = []
kept_topk_texts = []
removed_rand_texts = []
case_studies = []

for i in range(len(df_xai)):
    row_csr = X_xai_txt.getrow(i)
    idxs = row_csr.indices
    vals = row_csr.data
    # Attribution in direction of predicted class (+1 for phish, -1 for benign)
    sign = 1.0 if pred_cls[i] == 1 else -1.0
    contrib = sign * vals * coef_txt[idxs]
    order = np.argsort(contrib)[::-1]
    top_terms = [vocab[idxs[j]] for j in order if contrib[j] > 0][:5]
    txt = orig_texts[i]
    # Remove top-5 attributed phrases (case-insensitive word boundary)
    txt_rm = txt
    for term in top_terms:
        txt_rm = re.sub(r"\b" + re.escape(term) + r"\b", " ", txt_rm, flags=re.I)
    removed_topk_texts.append(txt_rm)
    kept_topk_texts.append(" ".join(top_terms) if top_terms else "")

    # Random control: delete same number of unique tokens randomly
    toks = txt.split()
    n_del = min(max(len(top_terms) * 2, 1), max(len(toks) - 1, 1))
    del_pos = set(rng.choice(len(toks), size=n_del, replace=False).tolist()) if len(toks) > 1 else set()
    removed_rand_texts.append(" ".join(w for k, w in enumerate(toks) if k not in del_pos))

    if i < 8 or (df_xai.at[i, "is_truly_url_less"] == 1 and df_xai.at[i, "label"] == 1 and len(case_studies) < 12):
        case_studies.append({
            "row_id": int(df_xai.at[i, "row_id"]),
            "source": str(df_xai.at[i, "source"]),
            "sub_corpus": str(df_xai.at[i, "sub_corpus"]),
            "label": int(df_xai.at[i, "label"]),
            "is_truly_url_less": int(df_xai.at[i, "is_truly_url_less"]),
            "prob_orig": round(float(p_orig[i]), 4),
            "top5_spans": top_terms,
            "text_preview": txt[:260],
        })

p_rm_topk = score_texts_full_m0(removed_topk_texts)
p_kept_topk = score_texts_full_m0(kept_topk_texts)
p_rm_rand = score_texts_full_m0(removed_rand_texts)
xai_ms = 1000.0 * (time.time() - t_xai) / len(df_xai)

# Compute Comprehensiveness & Sufficiency w.r.t. predicted class probability p_pred
p_pred_orig = np.where(pred_cls == 1, p_orig, 1.0 - p_orig)
p_pred_rm_topk = np.where(pred_cls == 1, p_rm_topk, 1.0 - p_rm_topk)
p_pred_kept_topk = np.where(pred_cls == 1, p_kept_topk, 1.0 - p_kept_topk)
p_pred_rm_rand = np.where(pred_cls == 1, p_rm_rand, 1.0 - p_rm_rand)

comp_topk = float(np.mean(p_pred_orig - p_pred_rm_topk))
comp_rand = float(np.mean(p_pred_orig - p_pred_rm_rand))
suff_topk = float(np.mean(p_pred_orig - p_pred_kept_topk))
flip_topk = float(np.mean((p_rm_topk >= 0.5) != (p_orig >= 0.5)))
flip_rand = float(np.mean((p_rm_rand >= 0.5) != (p_orig >= 0.5)))

# Also fill case study deltas
for cs in case_studies:
    match_idx = df_xai.index[df_xai["row_id"] == cs["row_id"]].tolist()
    if match_idx:
        k = match_idx[0]
        cs["prob_after_rm_top5"] = round(float(p_rm_topk[k]), 4)
        cs["prob_after_rm_rand"] = round(float(p_rm_rand[k]), 4)
        cs["delta_comp"] = round(float(p_pred_orig[k] - p_pred_rm_topk[k]), 4)

print("[4/4] Computing full stratified Stage-1 M0 summary & saving JSON...")
strata = {
    "test_strict_full": eval_metrics(h_te_full),
    "test_pilot_1000": eval_metrics(h_te_demo),
    "naturally_urlless_phish_test": eval_metrics(h_te_full[(h_te_full["label"] == 1) & (h_te_full["is_truly_url_less"] == 1)]),
    "modern_bec_2llm_test": eval_metrics(h_te_full[h_te_full["sub_corpus"] == "modern_bec_2llm"]),
    "phishfuzzer_private_manual_test": eval_metrics(h_te_full[h_te_full["sub_corpus"] == "private_manual"]),
    "fpr_non_enron_ham": eval_metrics(h_te_full[(h_te_full["label"] == 0) & (h_te_full["dataset"].isin(["legacy", "anti_pluto_human"])) & (h_te_full["source"] != "enron")]),
    "fpr_enron_ham": eval_metrics(h_te_full[(h_te_full["label"] == 0) & (h_te_full["source"] == "enron")]),
    "fpr_modern_bec_ham": eval_metrics(h_te_full[(h_te_full["label"] == 0) & (h_te_full["sub_corpus"] == "modern_bec_2llm")]),
    "fpr_phishfuzzer_valid": eval_metrics(h_te_full[(h_te_full["label"] == 0) & (h_te_full["dataset"] == "phishfuzzer") & (h_te_full["sub_corpus"] != "phishfuzzer_commercial_spam")]),
    "fpr_commercial_spam": eval_metrics(h_te_full[h_te_full["sub_corpus"] == "phishfuzzer_commercial_spam"]),
    "fpr_unseen_8llm_ham_ood": eval_metrics(h_ham8),
}

# Gate escalation profile on test_pilot_1000 & test_strict_full
gate_profile = {}
for pct in (5, 10, 15, 20):
    tau = float(np.quantile(h_va_c2["entropy"], 1.0 - pct / 100.0))
    esc_mask = h_te_full["entropy"] >= tau
    gate_profile[f"target_{pct}pct"] = {
        "entropy_tau_from_val_c2": round(tau, 4),
        "actual_escalated_pct_test": round(float(100.0 * esc_mask.mean()), 2),
        "stage1_err_rate_confident_pct": round(float(100.0 * (h_te_full.loc[~esc_mask, "pred"] != h_te_full.loc[~esc_mask, "label"]).mean()), 2),
        "stage1_err_rate_escalated_pct": round(float(100.0 * (h_te_full.loc[esc_mask, "pred"] != h_te_full.loc[esc_mask, "label"]).mean()), 2),
        "escalated_count_in_pilot_1000": int((h_te_demo["entropy"] >= tau).sum()),
    }

summary = {
    "stage1_model": "M0_StrictPhish_TFIDF_Plus_16Tab_Calibrated",
    "runtime_sec": round(time.time() - T0, 1),
    "calibration": {
        "temperature": round(temp, 4),
        "ece_before": round(ece_before, 4),
        "ece_after": round(ece_after, 4),
        "thr_val_cal_c1_fpr1pct": round(thr_fpr1, 4),
        "stage1_ms_per_email_cpu": round(ms_te, 3),
    },
    "strata_metrics": strata,
    "uncertainty_gate_profile": gate_profile,
    "tier1_xai_faithfulness": {
        "n_evaluated": int(len(df_xai)),
        "xai_ms_per_email_cpu": round(xai_ms, 2),
        "comprehensiveness_top5": round(comp_topk, 4),
        "comprehensiveness_random_control": round(comp_rand, 4),
        "comprehensiveness_gain_over_random": round(comp_topk - comp_rand, 4),
        "sufficiency_top5": round(suff_topk, 4),
        "decision_flip_rate_top5": round(flip_topk, 4),
        "decision_flip_rate_random_control": round(flip_rand, 4),
    },
    "tier1_case_studies": case_studies[:6],
}

(OUT_DIR / "stage1_m0_and_tier1_xai_results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\nDONE in {time.time() - T0:.1f}s! Summary saved to {OUT_DIR / 'stage1_m0_and_tier1_xai_results.json'}")
print(json.dumps({k: summary[k] for k in ("calibration", "uncertainty_gate_profile", "tier1_xai_faithfulness")}, indent=2))
print("\nKey Strata:", json.dumps({k: v for k, v in strata.items() if k in ("test_strict_full", "naturally_urlless_phish_test", "modern_bec_2llm_test", "fpr_commercial_spam", "fpr_unseen_8llm_ham_ood")}, indent=2))
