"""
Round 6 P2 Task X04 — Step 2 (STRICTLY AFTER RFC 3161 TSA TIMESTAMP):
  1. Cryptographically verify X04_confirmatory_protocol_lock.tsr against DigiCert/system CA.
  2. Download ephishLLM.json from https://raw.githubusercontent.com/pajola/e-phishGen/main/ephishLLM.json.
  3. Apply exact locked inclusion/exclusion, frozen round5_v25_sanitizer.py, exact overlap check
     against all local reference texts (test, val_c2_tune, unseen_11202, PhishPLENS, PhishVal),
     deterministic TF-IDF cosine >= 0.85 clustering, and deterministic hash-ordered whole-cluster
     selection (N >= 2,000) BEFORE any model inference or label inspection.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

BASE = Path(r"C:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat")
X04_DIR = BASE / "round6_deliverables" / "x04_confirmatory"
EXT_DIR = BASE / "datasets" / "05-x04-confirmatory-ephishllm"
EXT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(BASE / "c2_c3_final_on_c1"))
from round5_v25_sanitizer import clean_email_v2_5, derive_url_status_4way, sha256_norm  # noqa: E402


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def verify_digicert_tsr():
    lock_file = X04_DIR / "X04_confirmatory_protocol_lock.json"
    tsr = X04_DIR / "X04_confirmatory_protocol_lock.tsr"
    assert lock_file.exists() and tsr.exists()

    def to_wsl(p: Path) -> str:
        s = str(p.resolve())
        return f"/mnt/{s[0].lower()}{s[2:].replace(chr(92), '/')}"

    cmd = f"openssl ts -verify -data {to_wsl(lock_file)} -in {to_wsl(tsr)} -CAfile /etc/ssl/certs/ca-certificates.crt"
    cp = subprocess.run(["wsl", "-e", "bash", "-lc", cmd], capture_output=True, text=True, timeout=30)
    out = (cp.stdout + "\n" + cp.stderr).strip()
    ok = (cp.returncode == 0 and "Verification: OK" in out)
    rec_p = X04_DIR / "X04_rfc3161_timestamp_receipt.json"
    rec = json.loads(rec_p.read_text(encoding="utf-8"))
    rec["openssl_crypto_verify_ok"] = ok
    rec["openssl_verify_output"] = out
    rec["verified_against_ca_bundle"] = "/etc/ssl/certs/ca-certificates.crt"
    rec_p.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[TSA-VERIFY] ok={ok} | {out}")
    assert ok, f"RFC 3161 verification failed: {out}"


def extract_body_from_canonical(s: str) -> str:
    s = "" if s is None else str(s)
    return s.split(" | ", 1)[1].strip() if " | " in s else s.strip()


def main():
    verify_digicert_tsr()

    lock = json.loads((X04_DIR / "X04_confirmatory_protocol_lock.json").read_text(encoding="utf-8"))
    url = lock["target_unseen_source"]["raw_url"]
    raw_json = EXT_DIR / "ephishLLM.json"
    if not raw_json.exists():
        print(f"[X04-DL] Downloading {url} (POST-TSA)...")
        req = urllib.request.Request(url, headers={"User-Agent": "nhom16-x04-confirmatory"})
        with urllib.request.urlopen(req, timeout=60) as r, raw_json.open("wb") as f:
            f.write(r.read())
    dl_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    raw_sha = sha256_file(raw_json)
    raw_md5 = hashlib.md5(raw_json.read_bytes()).hexdigest()
    print(f"[X04-DL] Saved {raw_json.name} ({raw_json.stat().st_size:,} B, md5={raw_md5}, sha256={raw_sha[:16]}...)")

    records = json.loads(raw_json.read_text(encoding="utf-8"))
    print(f"[X04-INGEST] Raw JSON entries: {len(records):,}")

    # Build local reference hash sets (test, val_c2_tune, unseen_11202, PhishPLENS, PhishVal)
    ref_t, ref_b = set(), set()
    for rel in [
        r"c1_outputs\c1_track_a_test_preds_for_c2.parquet",
        r"c1_outputs\c1_track_a_val_c2_tune_preds_for_c2.parquet",
        r"c2_c3_final_on_c1\c1_unseen_8llm_ham_preds.parquet",
        r"c2_c3_final_on_c1\round5_outputs\r5_out\phishplens_r5_preds.parquet",
        r"c2_c3_final_on_c1\round5_outputs\r5_out\phishval_v3_r5_preds.parquet",
    ]:
        rdf = pd.read_parquet(BASE / rel, columns=["text_canonical"])
        for t in rdf["text_canonical"].fillna("").astype(str):
            ref_t.add(sha256_norm(t))
            ref_b.add(sha256_norm(extract_body_from_canonical(t)))
    ref_t.discard("")
    ref_b.discard("")

    rows = []
    dropped_invalid_label = 0
    dropped_short_empty = 0
    dropped_ref_overlap = 0

    for idx, rec in enumerate(records):
        lbl = rec.get("type", None)
        if lbl not in (0, 1, "0", "1"):
            dropped_invalid_label += 1
            continue
        lbl = int(lbl)
        subj = "" if rec.get("Subject") is None else str(rec.get("Subject"))
        body = "" if rec.get("Body") is None else str(rec.get("Body"))
        lang = str(rec.get("Language", "unk")).strip().lower()
        cleaned = clean_email_v2_5(subj, body)
        tc = cleaned["text_canonical"]
        bc = cleaned["body_clean"]
        if len(tc.strip()) < 5:
            dropped_short_empty += 1
            continue
        t_sha = sha256_norm(tc)
        b_sha = sha256_norm(bc)
        if t_sha in ref_t or b_sha in ref_b:
            dropped_ref_overlap += 1
            continue
        url_st = derive_url_status_4way(
            int(cleaned["raw_has_http_or_href"]),
            int(cleaned["raw_has_spaced_url"]),
            int(cleaned["raw_has_bare_domain"]),
            int(cleaned["raw_has_placeholder"]),
            -1,
            "raw_unmodified",
        )
        rows.append({
            "orig_idx": idx,
            "label": lbl,
            "language": lang,
            "text_canonical": tc,
            "text_url_dropped": cleaned["text_url_dropped"],
            "text_sha256": t_sha,
            "body_sha256": b_sha,
            "is_truly_url_less": int(url_st == "naturally_urlless"),
            "url_status_4way": url_st,
            "char_len": int(len(tc)),
        })

    df = pd.DataFrame(rows)
    print(f"[X04-CLEAN] Eligible={len(df):,} | dropped(label={dropped_invalid_label}, short={dropped_short_empty}, ref_overlap={dropped_ref_overlap})")

    # Deterministic clustering: exact text_sha256 + TF-IDF cosine >= 0.85 connected components
    # First group exact text_sha256 to reduce matrix size for fast exact cosine graph
    uniq_df = df.drop_duplicates("text_sha256").reset_index(drop=True)
    n_u = len(uniq_df)
    print(f"[X04-CLUSTER] Computing TF-IDF (word 1-2gram, max_features=25000) cosine>=0.85 on {n_u:,} unique texts...")
    vec = TfidfVectorizer(max_features=25000, ngram_range=(1, 2), sublinear_tf=True, min_df=2, dtype=np.float32)
    X = vec.fit_transform(uniq_df["text_canonical"].tolist())

    from scipy.sparse import lil_matrix
    adj = lil_matrix((n_u, n_u), dtype=np.int8)
    bs = 1000
    for i0 in range(0, n_u, bs):
        i1 = min(n_u, i0 + bs)
        sim = linear_kernel(X[i0:i1], X)
        rs, cs = np.where(sim >= 0.85)
        for r_loc, c_glob in zip(rs, cs):
            r_glob = i0 + int(r_loc)
            if r_glob != int(c_glob):
                adj[r_glob, int(c_glob)] = 1
    n_comp, comp_labels = connected_components(adj.tocsr(), directed=False)
    sha_to_comp = {s: f"EPL_{int(c):05d}" for s, c in zip(uniq_df["text_sha256"], comp_labels)}
    df["cluster_group_id"] = df["text_sha256"].map(sha_to_comp)

    # Deterministic hash-ordered whole-cluster selection (target >= 2,000 rows, ZERO label peeking!)
    cl_sizes = df.groupby("cluster_group_id").size().to_dict()
    sorted_cids = sorted(cl_sizes.keys(), key=lambda c: sha256_str(f"X04_20261213::{c}"))
    selected_cids = []
    cum_rows = 0
    for cid in sorted_cids:
        selected_cids.append(cid)
        cum_rows += cl_sizes[cid]
        if cum_rows >= 2000:
            break
    sel_set = set(selected_cids)
    df_sel = df[df["cluster_group_id"].isin(sel_set)].reset_index(drop=True)
    df_sel.insert(0, "row_id", np.arange(len(df_sel), dtype=int))

    out_pq = X04_DIR / "x04_ephishllm_locked_sample.parquet"
    df_sel.to_parquet(out_pq, index=False)

    # Log corpus composition metadata (blind — no model run yet!)
    g_cl = df_sel.groupby("cluster_group_id")["label"].agg(["count", "sum"])
    prep_meta = {
        "schema_version": "x04_ephishllm_prep_v1",
        "downloaded_utc_post_tsa": dl_utc,
        "raw_json_bytes": int(raw_json.stat().st_size),
        "raw_json_md5": raw_md5,
        "raw_json_sha256": raw_sha,
        "raw_entries_total": len(records),
        "dropped_invalid_label": dropped_invalid_label,
        "dropped_short_empty": dropped_short_empty,
        "dropped_local_ref_overlap": dropped_ref_overlap,
        "eligible_rows": int(len(df)),
        "eligible_clusters": int(n_comp),
        "selected_rows": int(len(df_sel)),
        "selected_clusters": int(df_sel["cluster_group_id"].nunique()),
        "selected_pure_neg_clusters": int((g_cl["sum"] == 0).sum()),
        "selected_pure_pos_clusters": int((g_cl["sum"] == g_cl["count"]).sum()),
        "selected_mixed_clusters": int(((g_cl["sum"] > 0) & (g_cl["sum"] < g_cl["count"])).sum()),
        "selected_label_counts": df_sel["label"].value_counts().to_dict(),
        "selected_language_counts": df_sel["language"].value_counts().to_dict(),
        "parquet_sha256": sha256_file(out_pq),
    }
    (X04_DIR / "x04_ephishllm_prep_manifest.json").write_text(json.dumps(prep_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[X04-PREP-DONE]", json.dumps(prep_meta, indent=2))


if __name__ == "__main__":
    main()
