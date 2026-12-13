"""
Round 5 Phase 0 — Local CPU-Only (0 CU, CUDA_VISIBLE_DEVICES="").
1. Parses PhishPLENS (755 real-world university .eml files, Oct 2026) and
   Phishing Validation Emails v3 (2,000 English emails, Nov 2026) through the EXACT
   V2.5.1 Sanitizer (round5_v25_sanitizer.clean_email_v2_5).
2. Builds leakage-safe clusters (exact SHA-256 + TF-IDF cosine >= 0.68 Union-Find for
   real emails; template_id grouping for Phishing Validation v3 generated rows) and
   checks zero overlap against local val/test/unseen SHA-256 hashes.
3. Locks the prospective evaluation protocol (round5_prospective_protocol_lock.json,
   SHA-256 sealed) strictly BEFORE any GPU inference on the external holdouts.
4. Runs full Error Taxonomy on private_manual (29/182 FPs) and modern_bec_2llm (8/155 FPs)
   directly from saved disk parquets (closes Weakness #4, 0 CU).
"""
import email
from email import policy
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

BASE = Path(r"C:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat")
C2_DIR = BASE / "c2_c3_final_on_c1"
sys.path.insert(0, str(C2_DIR))
import round5_v25_sanitizer as san  # noqa: E402

HOLDOUT_RAW = BASE / "datasets" / "04-external-prospective-holdout"
OUT_DIR = C2_DIR / "round5_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
R4D_DIR = C2_DIR / "round4d_a100_outputs" / "r4d_outputs"
P0_DIR = C2_DIR / "round4d_phase0_audit"
C1_DIR = BASE / "c1_outputs"


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", errors="ignore")).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def parse_eml_subject_and_body(eml_path: Path) -> tuple[str, str]:
    raw_bytes = eml_path.read_bytes()
    msg = email.message_from_bytes(raw_bytes, policy=policy.default)
    try:
        subj = str(msg.get("Subject", "") or "")
    except Exception:
        subj = ""

    plain_parts = []
    html_parts = []
    if msg.is_multipart():
        for part in msg.walk():
            ctype = (part.get_content_type() or "").lower()
            disp = str(part.get("Content-Disposition") or "").lower()
            if "attachment" in disp:
                continue
            if ctype == "text/plain":
                try:
                    plain_parts.append(part.get_content())
                except Exception:
                    payload = part.get_payload(decode=True)
                    if payload:
                        plain_parts.append(payload.decode("utf-8", errors="replace"))
            elif ctype == "text/html":
                try:
                    html_parts.append(part.get_content())
                except Exception:
                    payload = part.get_payload(decode=True)
                    if payload:
                        html_parts.append(payload.decode("utf-8", errors="replace"))
    else:
        ctype = (msg.get_content_type() or "").lower()
        try:
            content = msg.get_content()
        except Exception:
            payload = msg.get_payload(decode=True)
            content = payload.decode("utf-8", errors="replace") if payload else ""
        if ctype == "text/html":
            html_parts.append(str(content or ""))
        else:
            plain_parts.append(str(content or ""))

    plain_text = "\n".join(str(x) for x in plain_parts if x).strip()
    html_text = "\n".join(str(x) for x in html_parts if x).strip()
    body = plain_text if len(plain_text) >= 20 else (html_text or plain_text)
    return subj, body


def cluster_texts_cosine(texts: list[str], prefix: str, cos_thr: float = 0.68) -> list[str]:
    n = len(texts)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Exact SHA-256 dedup union
    seen = {}
    for i, t in enumerate(texts):
        h = sha256_str(t)
        if h in seen:
            union(seen[h], i)
        else:
            seen[h] = i

    if n > 1:
        vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        X = vec.fit_transform(texts)
        sim = linear_kernel(X, X)
        rows, cols = np.where(np.triu(sim, k=1) >= cos_thr)
        for r, c in zip(rows, cols):
            union(int(r), int(c))

    root_to_cid = {}
    out = []
    for i in range(n):
        r = find(i)
        if r not in root_to_cid:
            root_to_cid[r] = f"{prefix}_{len(root_to_cid):05d}"
        out.append(root_to_cid[r])
    return out


def build_phishplens(local_shas: set[str]) -> tuple[pd.DataFrame, dict]:
    root = HOLDOUT_RAW / "PhishPLENS"
    records = []
    missing_files = 0
    for sub in ("crafted", "private", "university"):
        csv_p = root / sub / f"labels_{sub}.csv"
        df_lbl = pd.read_csv(csv_p)
        # Map filename -> actual path inside sub
        eml_map = {p.name: p for p in (root / sub).rglob("*.eml")}
        for _, row in df_lbl.iterrows():
            fname = str(row["file"]).strip()
            eml_p = eml_map.get(fname)
            if eml_p is None:
                missing_files += 1
                continue
            lang_dir = eml_p.parent.name
            subj, body = parse_eml_subject_and_body(eml_p)
            cleaned = san.clean_email_v2_5(subj, body, is_detok_source=False, compute_features=True)
            url_st = san.derive_url_status_4way(
                cleaned["raw_has_http_or_href"],
                cleaned["raw_has_spaced_url"],
                cleaned["raw_has_bare_domain"],
                cleaned["raw_has_placeholder"],
                -1,
                "raw_unmodified",
                "",
            )
            t_can = cleaned["text_canonical"]
            t_drop = cleaned["text_url_dropped"]
            cls = str(row["classification"]).strip().lower()
            assert cls in ("phishing", "spam", "ham"), f"Unexpected class: {cls}"
            y_bin = 1 if cls == "phishing" else 0
            lang = str(row["language"]).strip().lower()
            lang_bucket = "en" if lang == "en" else ("pl" if lang == "pl" else "other")
            t_sha = sha256_str(t_can)
            records.append({
                "row_id": len(records),
                "source_subset": sub,
                "orig_file": f"{sub}/{lang_dir}/{fname}",
                "orig_class_3way": cls,
                "label": y_bin,
                "language": lang,
                "lang_bucket": lang_bucket,
                "style": str(row.get("style", "")),
                "text_canonical": t_can,
                "text_url_dropped": t_drop,
                "text_sha256": t_sha,
                "body_sha256": sha256_str(cleaned["body_clean"]),
                "is_truly_url_less": int(url_st == "naturally_urlless"),
                "url_status_4way": url_st,
                "char_len": len(t_can),
            })

    df = pd.DataFrame(records)
    assert missing_files == 0, f"Missing {missing_files} .eml files in PhishPLENS"
    df["cluster_group_id"] = cluster_texts_cosine(df["text_canonical"].tolist(), prefix="plens", cos_thr=0.68)
    overlap_local = int(df["text_sha256"].isin(local_shas).sum())
    assert overlap_local == 0, f"Unexpected local SHA overlap in PhishPLENS: {overlap_local}"

    out_pq = OUT_DIR / "phishplens_holdout_canonical.parquet"
    df.to_parquet(out_pq, index=False)
    stats = {
        "n_rows": int(len(df)),
        "n_clusters": int(df["cluster_group_id"].nunique()),
        "n_pos": int((df["label"] == 1).sum()),
        "n_neg": int((df["label"] == 0).sum()),
        "orig_class_3way": df["orig_class_3way"].value_counts().to_dict(),
        "lang_bucket": df["lang_bucket"].value_counts().to_dict(),
        "source_subset": df["source_subset"].value_counts().to_dict(),
        "n_naturally_urlless_pos": int(((df["label"] == 1) & (df["is_truly_url_less"] == 1)).sum()),
        "local_sha256_overlap_val_test_unseen": overlap_local,
        "parquet_sha256": sha256_file(out_pq),
    }
    return df, stats


def build_phishval_v3(local_shas: set[str]) -> tuple[pd.DataFrame, dict]:
    dfv = pd.read_csv(HOLDOUT_RAW / "Phishing_validation_emails_v3.csv")
    dfm = pd.read_csv(HOLDOUT_RAW / "phishing_v3_metadata.csv")
    assert len(dfv) == 2000 and len(dfm) == 2000
    assert (dfv["Email Type"].values == dfm["email_type"].values).all()

    records = []
    for i in range(len(dfv)):
        raw_txt = str(dfv.iloc[i]["Email Text"] or "")
        cleaned = san.clean_email_v2_5("", raw_txt, is_detok_source=False, compute_features=True)
        url_st = san.derive_url_status_4way(
            cleaned["raw_has_http_or_href"],
            cleaned["raw_has_spaced_url"],
            cleaned["raw_has_bare_domain"],
            cleaned["raw_has_placeholder"],
            -1,
            "raw_unmodified",
            "",
        )
        t_can = cleaned["text_canonical"]
        y_bin = 1 if str(dfv.iloc[i]["Email Type"]).strip() == "Phishing Email" else 0
        src_cat = str(dfm.iloc[i]["source_category"]).strip()
        tid = str(dfm.iloc[i]["template_id"]).strip() if pd.notna(dfm.iloc[i]["template_id"]) else ""
        records.append({
            "row_id": int(dfm.iloc[i]["record_id"]),
            "source_category": src_cat,
            "template_id": tid,
            "label": y_bin,
            "orig_has_url_meta": str(dfm.iloc[i]["has_url"]).strip(),
            "text_canonical": t_can,
            "text_url_dropped": cleaned["text_url_dropped"],
            "text_sha256": sha256_str(t_can),
            "body_sha256": sha256_str(cleaned["body_clean"]),
            "is_truly_url_less": int(url_st == "naturally_urlless"),
            "url_status_4way": url_st,
            "char_len": len(t_can),
        })

    df = pd.DataFrame(records)
    # Group generated_v3 by template_id; cluster original_v1 by cosine >= 0.68
    orig_mask = df["source_category"] == "original_v1"
    orig_cids = cluster_texts_cosine(df.loc[orig_mask, "text_canonical"].tolist(), prefix="pv3_orig", cos_thr=0.68)
    cids = []
    orig_iter = iter(orig_cids)
    for is_o, tid in zip(orig_mask.tolist(), df["template_id"].tolist()):
        if is_o:
            cids.append(next(orig_iter))
        else:
            cids.append(f"pv3_tpl_{tid}")
    df["cluster_group_id"] = cids

    overlap_local = int(df["text_sha256"].isin(local_shas).sum())
    assert overlap_local == 0, f"Unexpected local SHA overlap in PhishVal v3: {overlap_local}"

    out_pq = OUT_DIR / "phishval_v3_holdout_canonical.parquet"
    df.to_parquet(out_pq, index=False)
    stats = {
        "n_rows": int(len(df)),
        "n_clusters": int(df["cluster_group_id"].nunique()),
        "n_pos": int((df["label"] == 1).sum()),
        "n_neg": int((df["label"] == 0).sum()),
        "source_category": df["source_category"].value_counts().to_dict(),
        "original_v1_pos": int(((df["source_category"] == "original_v1") & (df["label"] == 1)).sum()),
        "original_v1_neg": int(((df["source_category"] == "original_v1") & (df["label"] == 0)).sum()),
        "original_v1_clusters": int(df.loc[orig_mask, "cluster_group_id"].nunique()),
        "generated_v3_templates": int(df.loc[~orig_mask, "cluster_group_id"].nunique()),
        "local_sha256_overlap_val_test_unseen": overlap_local,
        "parquet_sha256": sha256_file(out_pq),
    }
    return df, stats


def run_private_manual_and_bec_error_taxonomy() -> dict:
    """Closes Weakness #4 (0 CU, Local CPU): deterministic taxonomy of private_manual & modern_bec FPs."""
    df_txt = pd.read_parquet(C1_DIR / "c1_track_a_test_preds_for_c2.parquet")[["row_id", "text_canonical"]]
    qf = pd.read_parquet(R4D_DIR / "qwen_final_test_preds.parquet").sort_values("row_id").reset_index(drop=True)
    gf = pd.read_parquet(R4D_DIR / "gemma_final_test_preds.parquet").sort_values("row_id").reset_index(drop=True)
    df = qf.merge(df_txt, on="row_id", how="left").merge(
        gf[["row_id", "s2_valid", "s2_logit_diff", "final_score_gemma"]],
        on="row_id",
        how="left",
        suffixes=("_q", "_g"),
    )
    assert df["text_canonical"].notna().all()

    with open(R4D_DIR / "locked_threshold_manifest.json", encoding="utf-8") as f:
        thr_m = json.load(f)
    tau_sys = float(thr_m["qwen_cascade_cluster_cp95"]["thr"])

    # Deterministic taxonomy patterns (no LLM calls, 100% reproducible)
    CAT_RULES = [
        ("security_account_notification", re.compile(r"\b(password|verify|verification|security|login|sign[- ]?in|account|suspicious|alert|confirm your|2fa|two-factor|suspended|locked|access)\b", re.I)),
        ("billing_invoice_payment", re.compile(r"\b(invoice|payment|billing|receipt|subscription|refund|order|transaction|charged|bank|payroll|wire|transfer|tax)\b", re.I)),
        ("commercial_newsletter_promo", re.compile(r"\b(unsubscribe|newsletter|webinar|offer|discount|promo|exclusive|register now|join us|event|update|digest|subscribe|sale|deal|release|launch)\b", re.I)),
        ("hr_corporate_internal_ops", re.compile(r"\b(meeting|schedule|agenda|policy|employee|hr|team|quarterly|report|document|attached|review|deadline|compliance|onboarding|benefit)\b", re.I)),
    ]

    def classify_text(txt: str) -> str:
        scores = {name: len(pat.findall(txt)) for name, pat in CAT_RULES}
        best_cat, best_cnt = max(scores.items(), key=lambda kv: kv[1])
        return best_cat if best_cnt > 0 else "other_general_benign"

    FEATURE_NAMES_16 = [
        "char_len_log", "word_cnt_log", "subj_len_log", "body_len_log",
        "upper_ratio", "digit_ratio", "punct_ratio", "exclam_cnt_log",
        "url_tok_cnt", "ent_tok_cnt", "cta_urgency", "cta_credential",
        "cta_financial", "cta_attach_reply", "pronoun_2nd_ratio", "lexical_diversity",
    ]

    def analyze_stratum(sub_corpus_name: str) -> dict:
        sub = df[(df["label"] == 0) & (df["sub_corpus"] == sub_corpus_name)].copy()
        p_locked = (sub["final_score_qwen"].values > tau_sys).astype(int)
        p_c1_081 = (sub["prob_phish_cal"].values > tau_sys).astype(int)
        gopen = sub["gate_open"].values == 1
        qv = sub["s2_valid_q"].values == 1
        gv = sub["s2_valid_g"].values == 1
        ql = sub["s2_logit_diff_q"].values
        gl = sub["s2_logit_diff_g"].values

        p_q_dec = np.where(gopen & qv, (ql > 0.0).astype(int), p_c1_081)
        p_g_dec = np.where(gopen & gv, (gl > 0.0).astype(int), p_c1_081)

        sub["pred_locked"] = p_locked
        sub["pred_q_dec"] = p_q_dec
        sub["pred_g_dec"] = p_g_dec
        sub["category"] = [classify_text(t) for t in sub["text_canonical"].tolist()]
        sub["n_urls"] = [t.count("<URL>") for t in sub["text_canonical"].tolist()]
        sub["n_ents"] = [t.count("<ENT>") for t in sub["text_canonical"].tolist()]
        sub["word_count"] = [len(t.split()) for t in sub["text_canonical"].tolist()]

        fps = sub[sub["pred_locked"] == 1]
        tns = sub[sub["pred_locked"] == 0]

        # Compute tab16 features via exact sanitizer
        X_fp = np.vstack([list(san.extract_16_features(t).values()) for t in fps["text_canonical"].tolist()]) if len(fps) else np.zeros((0, 16))
        X_tn = np.vstack([list(san.extract_16_features(t).values()) for t in tns["text_canonical"].tolist()]) if len(tns) else np.zeros((0, 16))
        feat_keys = list(san.extract_16_features(sub["text_canonical"].iloc[0]).keys())
        tab16_shift = {}
        for j, fk in enumerate(feat_keys):
            m_fp = float(X_fp[:, j].mean()) if len(fps) else 0.0
            m_tn = float(X_tn[:, j].mean()) if len(tns) else 0.0
            tab16_shift[fk] = {"fp_mean": round(m_fp, 4), "tn_mean": round(m_tn, 4), "delta_fp_minus_tn": round(m_fp - m_tn, 4)}

        # Top shifted features sorted by abs delta
        top_shifts = sorted(tab16_shift.items(), key=lambda kv: abs(kv[1]["delta_fp_minus_tn"]), reverse=True)[:8]

        # Breakdown of FP by branch (closed vs open) and decoupled rescue
        fp_closed = int(((sub["pred_locked"] == 1) & (~gopen)).sum())
        fp_open = int(((sub["pred_locked"] == 1) & gopen).sum())
        fp_q_rescued = int(((sub["pred_locked"] == 1) & (sub["pred_q_dec"] == 0)).sum())
        fp_g_rescued = int(((sub["pred_locked"] == 1) & (sub["pred_g_dec"] == 0)).sum())

        # Cluster concentration
        cl_fp_counts = fps.groupby("cluster_group_id").size().sort_values(ascending=False)
        return {
            "sub_corpus": sub_corpus_name,
            "n_neg_rows": int(len(sub)),
            "n_neg_clusters": int(sub["cluster_group_id"].nunique()),
            "locked_fp_rows": int(len(fps)),
            "locked_fp_row_rate": round(len(fps) / len(sub), 6),
            "locked_fp_clusters": int(fps["cluster_group_id"].nunique()),
            "locked_fp_cluster_rate": round(fps["cluster_group_id"].nunique() / sub["cluster_group_id"].nunique(), 6),
            "mean_fp_rows_per_fp_cluster": round(len(fps) / max(1, fps["cluster_group_id"].nunique()), 4),
            "top_fp_clusters": {str(k): int(v) for k, v in cl_fp_counts.head(10).items()},
            "fp_branch_split": {"closed_fp": fp_closed, "open_fp": fp_open},
            "decoupled_rescue": {
                "qwen_logit0_remaining_fp": int((sub["pred_q_dec"] == 1).sum()),
                "qwen_logit0_rescued_fp": fp_q_rescued,
                "gemma_logit0_remaining_fp": int((sub["pred_g_dec"] == 1).sum()),
                "gemma_logit0_rescued_fp": fp_g_rescued,
                "closed_fp_cannot_be_fixed_by_s2": fp_closed,
            },
            "fp_category_counts": dict(Counter(fps["category"].tolist())),
            "tn_category_counts": dict(Counter(tns["category"].tolist())),
            "fp_vs_tn_surface_stats": {
                "fp_mean_words": round(float(fps["word_count"].mean()), 2) if len(fps) else 0.0,
                "tn_mean_words": round(float(tns["word_count"].mean()), 2) if len(tns) else 0.0,
                "fp_mean_urls": round(float(fps["n_urls"].mean()), 2) if len(fps) else 0.0,
                "tn_mean_urls": round(float(tns["n_urls"].mean()), 2) if len(tns) else 0.0,
                "fp_mean_ents": round(float(fps["n_ents"].mean()), 2) if len(fps) else 0.0,
                "tn_mean_ents": round(float(tns["n_ents"].mean()), 2) if len(tns) else 0.0,
            },
            "top_tab16_shifts_fp_minus_tn": [{k: v} for k, v in top_shifts],
            "fp_by_source_dataset": fps.groupby(["dataset", "source"]).size().to_dict(),
        }

    # Fix tuple keys for JSON serialization
    res_pm = analyze_stratum("private_manual")
    res_pm["fp_by_source_dataset"] = {f"{k[0]}::{k[1]}": int(v) for k, v in res_pm["fp_by_source_dataset"].items()}
    res_bec = analyze_stratum("modern_bec_2llm")
    res_bec["fp_by_source_dataset"] = {f"{k[0]}::{k[1]}": int(v) for k, v in res_bec["fp_by_source_dataset"].items()}

    out = {
        "schema_version": "round5_phase0_error_taxonomy_v1",
        "gpu_used_local": False,
        "tau_sys": tau_sys,
        "private_manual": res_pm,
        "modern_bec_2llm": res_bec,
    }
    out_p = OUT_DIR / "phase0_private_manual_error_taxonomy.json"
    with out_p.open("w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    return out


def write_prospective_lock(plens_stats: dict, pv3_stats: dict) -> dict:
    with open(R4D_DIR / "locked_threshold_manifest.json", encoding="utf-8") as f:
        thr_m = json.load(f)
    with open(R4D_DIR / "locked_system_config.json", encoding="utf-8") as f:
        sys_cfg = json.load(f)
    with open(R4D_DIR / "phase1_summary.json", encoding="utf-8") as f:
        p1_sum = json.load(f)

    lock = {
        "schema_version": "round5_prospective_protocol_lock_v1",
        "locked_before_any_holdout_inference": True,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "frozen_artifacts": {
            "c1_track_a_best_pt_sha256": sys_cfg["artifact_hashes"]["c1_track_a_best_pt_sha256"],
            "phase0_dev_gate_model_pkl_sha256": sys_cfg["artifact_hashes"]["phase0_dev_gate_model_pkl_sha256"],
            "prompt_sha256": sys_cfg["qwen_stage2"]["prompt_sha256"],
            "sanitizer_module_sha256": sha256_file(C2_DIR / "round5_v25_sanitizer.py"),
        },
        "frozen_parameters": {
            "gate_name": "OODGate_1pct",
            "tau_ood1_dev": float(sys_cfg["gate_thresholds_from_dev"]["tau_ood1_dev"]),
            "gate_tie_rule": "score >= tau",
            "tau_c1_cluster_cp95": float(thr_m["stage1_c1_only_cluster_cp95"]["thr"]),
            "tau_sys_cluster_cp95": float(thr_m["qwen_cascade_cluster_cp95"]["thr"]),
            "tau_c1_val_cal_c1_emp1pct": 0.231081,
            "qwen_model_id": "Qwen/Qwen3.5-9B",
            "qwen_precision": "nf4_4bit",
            "qwen_platt_a": float(sys_cfg["qwen_stage2"]["platt_a"]),
            "qwen_platt_b": float(sys_cfg["qwen_stage2"]["platt_b"]),
            "gemma_model_id": "google/gemma-4-12B-it",
            "gemma_precision": "nf4_4bit",
            "gemma_platt_a": float(p1_sum["step_1e_b2_gemma4"]["platt_a"]),
            "gemma_platt_b": float(p1_sum["step_1e_b2_gemma4"]["platt_b"]),
            "fallback_rule": sys_cfg["fallback_rule"],
        },
        "pre_registered_policies": [
            "C1_at_0.072410",
            "C1_at_0.080839",
            "C1_at_0.231081",
            "Rule_A_open_to_1_closed081",
            "Qwen_Locked_Platt33_shared081",
            "Gemma_Locked_Platt33_shared081",
            "TwoThr_C1_closed081_open05",
            "Decoupled_Qwen_closed081_logit0",
            "Decoupled_Gemma_closed081_logit0",
            "TwoThr_C1_closed231_open05",
            "Decoupled_Qwen_closed231_logit0",
            "Decoupled_Gemma_closed231_logit0",
        ],
        "holdouts_locked": {
            "primary_real_world_PhishPLENS": plens_stats,
            "secondary_structured_PhishVal_v3": pv3_stats,
        },
    }
    raw_bytes = json.dumps(lock, indent=2, ensure_ascii=False).encode("utf-8")
    lock["lock_content_sha256"] = hashlib.sha256(raw_bytes).hexdigest()
    out_p = OUT_DIR / "round5_prospective_protocol_lock.json"
    out_p.write_text(json.dumps(lock, indent=2, ensure_ascii=False), encoding="utf-8")
    return lock


def main():
    t0 = time.time()
    # Collect local SHA-256 hashes from val, test, unseen
    local_shas = set()
    for p in (
        C1_DIR / "c1_track_a_val_c2_tune_preds_for_c2.parquet",
        C1_DIR / "c1_track_a_test_preds_for_c2.parquet",
        C2_DIR / "c1_unseen_8llm_ham_preds.parquet",
    ):
        df_s = pd.read_parquet(p, columns=["text_canonical"])
        local_shas.update(sha256_str(t) for t in df_s["text_canonical"].astype(str).tolist())
    print(f"[SHAS] Indexed {len(local_shas)} local val/test/unseen canonical SHA-256 hashes", flush=True)

    _, plens_stats = build_phishplens(local_shas)
    print("[PHISHPLENS]", json.dumps(plens_stats, indent=2), flush=True)

    _, pv3_stats = build_phishval_v3(local_shas)
    print("[PHISHVAL_V3]", json.dumps(pv3_stats, indent=2), flush=True)

    lock = write_prospective_lock(plens_stats, pv3_stats)
    print(f"[PROTOCOL LOCK] sha256={lock['lock_content_sha256']}", flush=True)

    tax = run_private_manual_and_bec_error_taxonomy()
    pm = tax["private_manual"]
    bec = tax["modern_bec_2llm"]
    print(
        f"[ERROR TAXONOMY] private_manual: {pm['locked_fp_rows']}/{pm['n_neg_rows']} rows ({pm['locked_fp_row_rate']*100:.2f}%) "
        f"| {pm['locked_fp_clusters']}/{pm['n_neg_clusters']} clusters ({pm['locked_fp_cluster_rate']*100:.2f}%) "
        f"| closed_fp={pm['fp_branch_split']['closed_fp']} open_fp={pm['fp_branch_split']['open_fp']} "
        f"| qwen_rescued={pm['decoupled_rescue']['qwen_logit0_rescued_fp']} gemma_rescued={pm['decoupled_rescue']['gemma_logit0_rescued_fp']} "
        f"| cats={pm['fp_category_counts']}",
        flush=True,
    )
    print(
        f"[ERROR TAXONOMY] modern_bec_2llm: {bec['locked_fp_rows']}/{bec['n_neg_rows']} rows "
        f"| {bec['locked_fp_clusters']}/{bec['n_neg_clusters']} clusters "
        f"| closed_fp={bec['fp_branch_split']['closed_fp']} open_fp={bec['fp_branch_split']['open_fp']} "
        f"| cats={bec['fp_category_counts']}",
        flush=True,
    )
    print(f"[ROUND 5 PHASE 0 DONE] elapsed={time.time()-t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
