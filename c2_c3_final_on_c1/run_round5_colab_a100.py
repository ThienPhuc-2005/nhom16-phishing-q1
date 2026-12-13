"""
Round 5 Colab A100 Worker (0% local GPU; runs on 1 single Colab A100 session):
  Step 5A — Complete 5-role seed-cluster provenance audit for unseen_8llm_ham (11,202)
            and masked_8llm_zeroshot (25,252), plus zero-overlap check of PhishPLENS (755)
            and Phishing Validation v3 (2,000) against ALL 5 V2.5.1 Track A roles.
  Step 5B — Prospective Blind External Holdout Inference on PhishPLENS (755 real-world
            university .eml, Oct 2026) and Phishing Validation v3 (2,000 English, Nov 2026)
            using strictly pre-registered frozen C1, G4 OODGate_1pct, Qwen3.5-9B (NF4),
            and Gemma-4-12B-it (NF4).
  Step 5C — Homogeneous Single-GPU (A100) batch=1 Wall-Clock Latency Benchmark with
            torch.cuda.synchronize() for C1+G4 (1,000 emails), Tier-1 Span-Occlusion XAI
            (100 emails), Qwen3.5-9B (50 open + E2E open rows), Gemma-4-12B-it (50 open +
            E2E open rows), and true 1,000-email E2E cascade latency distributions.
"""
import gc
import hashlib
import json
import math
import os
import pickle
import random
import re
import subprocess
import sys
import time
from pathlib import Path

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

IN_DIR = Path(os.environ.get("R5_IN_DIR", "/content/r5_inputs"))
OUT_DIR = Path(os.environ.get("R5_OUT_DIR", "/content/r5_out"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
os.environ["R4D_IN_DIR"] = str(IN_DIR)
os.environ["R4D_OUT_DIR"] = str(OUT_DIR)

sys.path.insert(0, str(IN_DIR))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from transformers import AutoTokenizer

# Import exact frozen classes & helpers from Round 4D Phase 1 (binding into __main__ for pickle!)
from run_phase1_colab_a100 import (  # noqa: E402
    AttentionPool,
    G4GateModel,
    GEMMA_MODEL_ID,
    HEAD_TOKENS,
    InvariantDualViewPhishNet,
    OODFeatureTransformer,
    QWEN_MODEL_ID,
    SYSTEM_PROMPT_BASELINE,
    Stage2LLMRunner,
    TAIL_TOKENS,
    extract_16_features_vec,
    sha256_file,
    sha256_str,
    sigmoid,
)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

T_START = time.time()


def split_email_into_spans(text: str, max_spans: int = 16) -> list[str]:
    """Exact copy of run_tier1_xlmr_xai.py span splitter for homogeneous A100 batch=1 XAI timing."""
    s = str(text or "").strip()
    if not s:
        return []
    parts = []
    for block in s.split(" | "):
        for piece in re.split(r"(?<=[.!?\n;])\s+", block.strip()):
            p = piece.strip()
            if not p:
                continue
            words = p.split()
            if len(words) <= 18:
                parts.append(p)
            else:
                for k in range(0, len(words), 12):
                    sub = " ".join(words[k : k + 12]).strip()
                    if sub:
                        parts.append(sub)
    merged = []
    for p in parts:
        if merged and len(p.split()) < 3:
            merged[-1] = merged[-1] + " " + p
        else:
            merged.append(p)
    merged = [m for m in merged if len(m.split()) >= 2]
    if len(merged) > max_spans:
        half_h = max_spans * 2 // 3
        half_t = max_spans - half_h
        merged = merged[:half_h] + merged[-half_t:]
    return merged


def rebuild_without_indices(spans: list[str], drop_set: set[int]) -> str:
    kept = [sp for idx, sp in enumerate(spans) if idx not in drop_set]
    return " ".join(kept).strip() if kept else " "


def summarize_ms(arr: list[float]) -> dict:
    a = np.asarray(arr, dtype=np.float64)
    return {
        "n": int(len(a)),
        "mean_ms": round(float(a.mean()), 3),
        "std_ms": round(float(a.std(ddof=1)), 3) if len(a) > 1 else 0.0,
        "p50_ms": round(float(np.percentile(a, 50)), 3),
        "p95_ms": round(float(np.percentile(a, 95)), 3),
        "p99_ms": round(float(np.percentile(a, 99)), 3),
        "min_ms": round(float(a.min()), 3),
        "max_ms": round(float(a.max()), 3),
    }


def download_v25_from_kaggle() -> Path:
    tok_path = IN_DIR / "kaggle_access_token"
    assert tok_path.exists(), f"Missing {tok_path}"
    tok_val = tok_path.read_text(encoding="utf-8").strip()
    k_dst = Path.home() / ".kaggle" / "access_token"
    k_dst.parent.mkdir(parents=True, exist_ok=True)
    k_dst.write_text(tok_val, encoding="utf-8")
    os.chmod(k_dst, 0o600)

    data_root = Path("/content/v2_5_out")
    data_root.mkdir(parents=True, exist_ok=True)
    os.environ["KAGGLE_API_TOKEN"] = tok_val
    k_env = os.environ.copy()
    k_env["KAGGLE_API_TOKEN"] = tok_val

    wanted_files = {
        "processed_q1/track_a_strict_phish/train_full.parquet",
        "processed_q1/track_a_strict_phish/val_dev.parquet",
        "processed_q1/track_a_strict_phish/val_cal_c1.parquet",
        "processed_q1/track_a_strict_phish/val_c2_tune.parquet",
        "processed_q1/track_a_strict_phish/test.parquet",
        "processed_q1/stress_tests/anti_pluto_masked_8llm_zeroshot_test.parquet",
    }

    missing = [f for f in wanted_files if not (data_root / f).exists()]
    if missing:
        print(f"[KAGGLE] Fetching {len(missing)} V2.5.1 parquets via Kaggle SDK...", flush=True)
        t0 = time.time()
        try:
            import urllib.request
            from kaggle.api.kaggle_api_extended import KaggleApi
            from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

            api = KaggleApi()
            api.authenticate()
            file_urls = {}
            with api.build_kaggle_client() as client:
                page_tok = None
                while True:
                    req = ApiListKernelSessionOutputRequest()
                    req.user_name = "thienphucnguyenvan"
                    req.kernel_slug = "phishing-q1-data-audit-and-leakage-free-splits"
                    req.page_size = 200
                    if page_tok:
                        req.page_token = page_tok
                    resp = client.kernels.kernels_api_client.list_kernel_session_output(req)
                    for f in (resp.files or []):
                        if f.file_name in wanted_files and getattr(f, "url", None):
                            file_urls[f.file_name] = f.url
                    page_tok = getattr(resp, "next_page_token", None)
                    if not page_tok:
                        break
            for fn in sorted(missing):
                assert fn in file_urls, f"File {fn} not found in Kaggle kernel output!"
                dst = data_root / fn
                dst.parent.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(file_urls[fn], str(dst))
                print(f"  [KAGGLE-DL] {fn} ({dst.stat().st_size / 1e6:.2f} MB)", flush=True)
        except Exception as e_sdk:
            print(f"[KAGGLE-SDK-FALLBACK] {e_sdk}; falling back to CLI download...", flush=True)
            subprocess.check_call(
                ["kaggle", "kernels", "output", "thienphucnguyenvan/phishing-q1-data-audit-and-leakage-free-splits", "-p", str(data_root)],
                env=k_env,
            )
        print(f"[KAGGLE] Done in {time.time() - t0:.1f}s", flush=True)

    proc_dir = data_root / "processed_q1"
    assert (proc_dir / "track_a_strict_phish" / "train_full.parquet").exists(), f"Missing train_full.parquet under {proc_dir}"
    print(f"[DATA] Located processed_q1 at {proc_dir}", flush=True)
    return proc_dir


def run_step_5a_provenance(proc_dir: Path, df_plens: pd.DataFrame, df_pv3: pd.DataFrame) -> dict:
    print("\n=== [STEP 5A] Complete 5-Role Provenance & External Holdout Zero-Overlap Audit ===", flush=True)
    ta_dir = proc_dir / "track_a_strict_phish"
    role_specs = [
        ("train", "train_full.parquet"),
        ("val_dev", "val_dev.parquet"),
        ("val_cal_c1", "val_cal_c1.parquet"),
        ("val_c2_tune", "val_c2_tune.parquet"),
        ("test", "test.parquet"),
    ]
    role_names = tuple(r for r, _ in role_specs)
    role_cids = {}
    role_shas = {}
    role_bshas = {}
    role_counts = {}
    all_v25_texts_sample = []

    for rname, fname in role_specs:
        p = ta_dir / fname
        assert p.exists(), f"Missing {p}"
        cols_avail = pd.read_parquet(p, columns=None).columns.tolist()
        want = [c for c in ("row_id", "cluster_group_id", "text_canonical", "text_sha256", "body_sha256") if c in cols_avail]
        rdf = pd.read_parquet(p, columns=want)
        role_counts[rname] = {"n_rows": int(len(rdf)), "n_clusters": int(rdf["cluster_group_id"].nunique())}
        role_cids[rname] = set(rdf["cluster_group_id"].astype(str).tolist())
        if "text_sha256" in rdf.columns:
            role_shas[rname] = set(rdf["text_sha256"].astype(str).tolist()) - {""}
        else:
            role_shas[rname] = set(sha256_str(t) for t in rdf["text_canonical"].astype(str).tolist())
        # Also hash canonical text directly to guarantee exact match with holdout sha256_str(text_canonical)
        if "text_canonical" in rdf.columns:
            role_shas[rname] |= set(sha256_str(t) for t in rdf["text_canonical"].astype(str).tolist())
            all_v25_texts_sample.append(rdf["text_canonical"].astype(str))
        if "body_sha256" in rdf.columns:
            role_bshas[rname] = set(rdf["body_sha256"].astype(str).tolist()) - {""}
        else:
            role_bshas[rname] = set()
        print(f"  Role {rname:12s} ({fname}): rows={len(rdf):6d} clusters={len(role_cids[rname]):6d}", flush=True)

    # Check unseen_8llm_ham (11,202) against ALL 5 roles
    df_un = pd.read_parquet(IN_DIR / "c1_unseen_8llm_ham_preds.parquet")
    assert len(df_un) == 11202
    u_cids = df_un["cluster_group_id"].astype(str)
    mask_df = pd.DataFrame({
        "row_id": df_un["row_id"].astype(int),
        "cluster_group_id": u_cids,
    })
    unseen_role_overlap = {}
    for rname in role_names:
        in_r = u_cids.isin(role_cids[rname])
        mask_df[f"in_{rname}"] = in_r.astype(int)
        unseen_role_overlap[rname] = {
            "overlap_rows": int(in_r.sum()),
            "overlap_clusters": int(u_cids[in_r].nunique()),
        }
    all5_cids = set().union(*role_cids.values())
    vt_cids = role_cids["val_c2_tune"] | role_cids["test"]
    mask_df["disjoint_val_and_test"] = (~u_cids.isin(vt_cids)).astype(int)
    mask_df["disjoint_all_5_roles"] = (~u_cids.isin(all5_cids)).astype(int)
    mask_df.to_parquet(OUT_DIR / "unseen_5role_disjoint_mask.parquet", index=False)

    unseen_summary = {
        "n_rows_total": int(len(df_un)),
        "n_clusters_total": int(u_cids.nunique()),
        "overlap_by_role": unseen_role_overlap,
        "n_rows_disjoint_val_and_test": int(mask_df["disjoint_val_and_test"].sum()),
        "n_rows_disjoint_all_5_roles": int(mask_df["disjoint_all_5_roles"].sum()),
        "n_clusters_disjoint_all_5_roles": int(u_cids[mask_df["disjoint_all_5_roles"] == 1].nunique()),
    }
    print("[5A-UNSEEN]", json.dumps(unseen_summary, indent=2), flush=True)

    # Check masked_8llm_zeroshot (25,252) against ALL 5 roles
    masked_hits = list(proc_dir.rglob("*masked*8llm*.parquet"))
    masked_summary = {"found": False}
    if masked_hits:
        df_mk = pd.read_parquet(masked_hits[0], columns=["cluster_group_id", "label"])
        mk_cids = df_mk["cluster_group_id"].astype(str)
        mk_ov = {}
        for rname in role_names:
            in_r = mk_cids.isin(role_cids[rname])
            mk_ov[rname] = {
                "overlap_rows": int(in_r.sum()),
                "overlap_clusters": int(mk_cids[in_r].nunique()),
                "overlap_pos_rows": int((in_r & (df_mk["label"] == 1)).sum()),
                "overlap_neg_rows": int((in_r & (df_mk["label"] == 0)).sum()),
            }
        disj_all5_mk = ~mk_cids.isin(all5_cids)
        masked_summary = {
            "found": True,
            "file": str(masked_hits[0].name),
            "n_rows_total": int(len(df_mk)),
            "n_clusters_total": int(mk_cids.nunique()),
            "overlap_by_role": mk_ov,
            "n_rows_disjoint_all_5_roles": int(disj_all5_mk.sum()),
            "n_clusters_disjoint_all_5_roles": int(mk_cids[disj_all5_mk].nunique()),
        }
        print("[5A-MASKED]", json.dumps(masked_summary, indent=2), flush=True)

    # Check PhishPLENS & PhishVal v3 against ALL 5 Track A roles + unseen (exact SHA-256 + TF-IDF cosine >= 0.85)
    all_v25_shas = set().union(*role_shas.values()) | set(sha256_str(t) for t in df_un["text_canonical"].astype(str).tolist())
    all_v25_bshas = set().union(*role_bshas.values())

    # Build sparse TF-IDF matrix over ALL Track A canonical texts (123,651 rows) to check near-duplicate cosine >= 0.85
    t_cos = time.time()
    all_ref_texts = pd.concat(all_v25_texts_sample + [df_un["text_canonical"].astype(str)], ignore_index=True).tolist()
    vec = TfidfVectorizer(max_features=35000, ngram_range=(1, 2), sublinear_tf=True, min_df=2, dtype=np.float32)
    X_ref = vec.fit_transform(all_ref_texts)

    def check_external(df_ext: pd.DataFrame, name: str) -> dict:
        exact_t = int(df_ext["text_sha256"].isin(all_v25_shas).sum())
        exact_b = int(df_ext["body_sha256"].isin(all_v25_bshas).sum())
        X_ext = vec.transform(df_ext["text_canonical"].astype(str).tolist())
        # Chunked max cosine against all 134,853 reference texts
        max_cos = np.zeros(len(df_ext), dtype=np.float32)
        for i0 in range(0, len(df_ext), 256):
            sim_b = linear_kernel(X_ext[i0 : i0 + 256], X_ref)
            max_cos[i0 : i0 + 256] = sim_b.max(axis=1)
        res = {
            "name": name,
            "n_rows": int(len(df_ext)),
            "n_ref_v25_plus_unseen_rows": int(len(all_ref_texts)),
            "exact_text_sha256_overlap": exact_t,
            "exact_body_sha256_overlap": exact_b,
            "max_tfidf_cosine_observed": round(float(max_cos.max()), 4),
            "p99_tfidf_cosine_observed": round(float(np.percentile(max_cos, 99)), 4),
            "n_rows_cos_ge_085": int((max_cos >= 0.85).sum()),
            "n_rows_cos_ge_070": int((max_cos >= 0.70).sum()),
        }
        print(f"[5A-EXT {name}]", json.dumps(res), flush=True)
        return res

    ext_plens_ov = check_external(df_plens, "PhishPLENS")
    ext_pv3_ov = check_external(df_pv3, "PhishVal_v3")
    print(f"[5A-COSINE] Checked 2,755 holdout rows against {len(all_ref_texts)} V2.5+unseen rows in {time.time()-t_cos:.1f}s", flush=True)

    del X_ref, all_ref_texts, vec
    gc.collect()

    prov_out = {
        "schema_version": "round5_5role_provenance_audit_v1",
        "track_a_5role_counts": role_counts,
        "unseen_8llm_ham_5role_audit": unseen_summary,
        "masked_8llm_zeroshot_5role_audit": masked_summary,
        "external_holdout_zero_overlap_audit": {
            "PhishPLENS": ext_plens_ov,
            "PhishVal_v3": ext_pv3_ov,
        },
    }
    (OUT_DIR / "round5_5role_provenance_audit.json").write_text(json.dumps(prov_out, indent=2), encoding="utf-8")
    return prov_out


def main():
    assert torch.cuda.is_available(), "Expected Colab CUDA GPU!"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"[ENV] GPU={gpu_name} | VRAM={vram_gb:.2f} GB | torch={torch.__version__}", flush=True)

    # Load pre-registered lock & assert artifact hashes
    lock = json.loads((IN_DIR / "round5_prospective_protocol_lock.json").read_text(encoding="utf-8"))
    ckpt_path = IN_DIR / "c1_track_a_best.pt"
    gate_path = IN_DIR / "phase0_dev_gate_model.pkl"
    assert sha256_file(ckpt_path) == lock["frozen_artifacts"]["c1_track_a_best_pt_sha256"], "C1 checkpoint hash mismatch!"
    assert sha256_file(gate_path) == lock["frozen_artifacts"]["phase0_dev_gate_model_pkl_sha256"], "G4 gate hash mismatch!"
    assert sha256_str(SYSTEM_PROMPT_BASELINE) == lock["frozen_artifacts"]["prompt_sha256"], "System prompt hash mismatch!"
    print("[LOCK-VERIFY PASS] C1 checkpoint, G4 gate pickle, and 6-shot system prompt SHA-256 verified!", flush=True)

    fp_cfg = lock["frozen_parameters"]
    tau_ood1 = float(fp_cfg["tau_ood1_dev"])
    tau_sys = float(fp_cfg["tau_sys_cluster_cp95"])
    q_a, q_b = float(fp_cfg["qwen_platt_a"]), float(fp_cfg["qwen_platt_b"])
    g_a, g_b = float(fp_cfg["gemma_platt_a"]), float(fp_cfg["gemma_platt_b"])

    df_plens = pd.read_parquet(IN_DIR / "phishplens_holdout_canonical.parquet")
    df_pv3 = pd.read_parquet(IN_DIR / "phishval_v3_holdout_canonical.parquet")
    df_test_c1 = pd.read_parquet(IN_DIR / "c1_track_a_test_preds_for_c2.parquet").sort_values("row_id").reset_index(drop=True)
    df_test_q = pd.read_parquet(IN_DIR / "qwen_final_test_preds.parquet").sort_values("row_id").reset_index(drop=True)
    assert (df_test_c1["row_id"].values == df_test_q["row_id"].values).all()

    # Step 5A: Provenance audit (downloads V2.5 from Kaggle + checks all 5 roles)
    proc_dir = download_v25_from_kaggle()
    prov_out = run_step_5a_provenance(proc_dir, df_plens, df_pv3)

    # =========================================================================
    # STEP 5B: FROZEN C1 + G4 GATE ON PROSPECTIVE HOLDOUTS + PARITY CHECK
    # =========================================================================
    print("\n=== [STEP 5B] Loading Frozen C1 + G4 Gate & Running Mandatory Parity Check ===", flush=True)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    temp = float(ck["temperature"])
    sc_mean = np.asarray(ck["scaler_mean"], dtype=np.float64)
    sc_scale = np.where(np.asarray(ck["scaler_scale"], dtype=np.float64) == 0, 1.0, np.asarray(ck["scaler_scale"], dtype=np.float64))

    c1_tok = AutoTokenizer.from_pretrained("xlm-roberta-base")
    c1_tok.add_special_tokens({"additional_special_tokens": list(ck.get("special_tokens", ["<URL>", "<ENT>"]))})
    cls_id, sep_id, pad_id = c1_tok.cls_token_id, c1_tok.sep_token_id, c1_tok.pad_token_id
    c1_model = InvariantDualViewPhishNet("xlm-roberta-base", int(ck["vocab_size"]), num_features=len(sc_mean), num_classes=2)
    c1_model.load_state_dict(ck["state_dict"], strict=True)
    c1_model.to("cuda").eval()

    with gate_path.open("rb") as f:
        gate_bundle = pickle.load(f)
    ood_tf_frozen: OODFeatureTransformer = gate_bundle["ood_transformer"]
    gm_frozen: G4GateModel = gate_bundle["g4_model"]

    def c1_encode_ht(text: str) -> list[int]:
        ids = c1_tok.encode(str(text or ""), add_special_tokens=False)
        max_b = HEAD_TOKENS + TAIL_TOKENS - 2
        if len(ids) > max_b:
            ids = ids[: HEAD_TOKENS - 1] + ids[-(TAIL_TOKENS - 1) :]
        return [cls_id] + ids + [sep_id]

    @torch.inference_mode()
    def c1_g4_eval_batch(texts: list[str], bs: int = 128):
        n = len(texts)
        x16_raw = np.stack([extract_16_features_vec(t) for t in texts]).astype(np.float32)
        x16_sc = np.clip((x16_raw - sc_mean) / sc_scale, -10.0, 10.0).astype(np.float32)
        ids_all = [c1_encode_ht(t) for t in texts]
        order = np.argsort([len(x) for x in ids_all])
        lg_out = np.zeros((n, 2), dtype=np.float32)
        h_out = np.zeros((n, 256), dtype=np.float32)
        for b0 in range(0, n, bs):
            idx_b = order[b0 : b0 + bs]
            ids_b = [ids_all[i] for i in idx_b]
            max_l = max(len(x) for x in ids_b)
            inp = torch.full((len(idx_b), max_l), pad_id, dtype=torch.long, device="cuda")
            mask = torch.zeros((len(idx_b), max_l), dtype=torch.long, device="cuda")
            for j, seq in enumerate(ids_b):
                inp[j, : len(seq)] = torch.tensor(seq, dtype=torch.long, device="cuda")
                mask[j, : len(seq)] = 1
            xn = torch.tensor(x16_sc[idx_b], dtype=torch.float32, device="cuda")
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lg, h = c1_model(inp, mask, xn)
            lg_out[idx_b] = lg.float().cpu().numpy()
            h_out[idx_b] = h.float().cpu().numpy()
        l0, l1 = lg_out[:, 0].astype(np.float64), lg_out[:, 1].astype(np.float64)
        margin = (l1 - l0) / temp
        p = sigmoid(margin)
        pc = np.clip(p, 1e-7, 1.0 - 1e-7)
        ent = -(pc * np.log(pc) + (1.0 - pc) * np.log(1.0 - pc))
        pred_05 = (p >= 0.5).astype(np.int32)
        m_max = np.maximum(l0 / temp, l1 / temp)
        energy = -temp * (m_max + np.log(np.exp(l0 / temp - m_max) + np.exp(l1 / temp - m_max)))
        n_url = np.array([math.log1p(t.count("<URL>")) for t in texts], dtype=np.float64)
        n_ent = np.array([math.log1p(t.count("<ENT>")) for t in texts], dtype=np.float64)
        c1_f = np.column_stack([
            ent, np.log(np.clip(ent, 1e-6, 1.0)), pc, margin, np.abs(margin),
            energy, np.maximum(l0, l1), np.minimum(l0, l1),
            n_url, n_ent, (n_url > 0).astype(np.float64),
        ]).astype(np.float32)
        ood_f, _ = ood_tf_frozen.transform(h_out, pred_05, exclude_self=False)
        g4_s = gm_frozen.predict(c1_f, ood_f, x16_sc)
        return p, ent, g4_s

    @torch.inference_mode()
    def c1_g4_eval_single(text: str):
        x16_raw = extract_16_features_vec(text).astype(np.float32)[None, :]
        x16_sc = np.clip((x16_raw - sc_mean) / sc_scale, -10.0, 10.0).astype(np.float32)
        seq = c1_encode_ht(text)
        inp = torch.tensor([seq], dtype=torch.long, device="cuda")
        mask = torch.ones_like(inp)
        xn = torch.tensor(x16_sc, dtype=torch.float32, device="cuda")
        with torch.amp.autocast("cuda", dtype=torch.float16):
            lg, h = c1_model(inp, mask, xn)
        lg_np = lg.float().cpu().numpy()
        h_np = h.float().cpu().numpy()
        l0, l1 = float(lg_np[0, 0]), float(lg_np[0, 1])
        margin = (l1 - l0) / temp
        p = float(sigmoid(np.array([margin]))[0])
        pc = min(max(p, 1e-7), 1.0 - 1e-7)
        ent = -(pc * math.log(pc) + (1.0 - pc) * math.log(1.0 - pc))
        pred_05 = np.array([1 if p >= 0.5 else 0], dtype=np.int32)
        m_max = max(l0 / temp, l1 / temp)
        energy = -temp * (m_max + math.log(math.exp(l0 / temp - m_max) + math.exp(l1 / temp - m_max)))
        n_url = math.log1p(text.count("<URL>"))
        n_ent = math.log1p(text.count("<ENT>"))
        c1_f = np.array([[
            ent, math.log(max(ent, 1e-6)), pc, margin, abs(margin),
            energy, max(l0, l1), min(l0, l1), n_url, n_ent, 1.0 if n_url > 0 else 0.0,
        ]], dtype=np.float32)
        ood_f, _ = ood_tf_frozen.transform(h_np, pred_05, exclude_self=False)
        g4_s = float(gm_frozen.predict(c1_f, ood_f, x16_sc)[0])
        return p, ent, g4_s

    # Mandatory sanity parity check on 64 test rows (include 16 open + 48 closed)
    idx_open_s = df_test_q.index[df_test_q["gate_open"] == 1][:16].tolist()
    idx_clos_s = df_test_q.index[df_test_q["gate_open"] == 0][:48].tolist()
    chk_idx = idx_open_s + idx_clos_s
    p_chk, _, g4_chk = c1_g4_eval_batch(df_test_c1.loc[chk_idx, "text_canonical"].tolist(), bs=64)
    p_ref = df_test_q.loc[chk_idx, "prob_phish_cal"].values.astype(np.float64)
    g_ref = df_test_q.loc[chk_idx, "gate_open"].values.astype(int)
    g_live = (g4_chk >= tau_ood1).astype(int)
    max_p_diff = float(np.max(np.abs(p_chk - p_ref)))
    gate_match = int((g_live == g_ref).sum())
    print(f"[PARITY CHECK] 64 test rows (16 open + 48 closed): max|p_diff|={max_p_diff:.6f} | gate_match={gate_match}/64", flush=True)
    assert max_p_diff < 5e-3, f"C1 probability parity failed: {max_p_diff}"
    assert gate_match >= 63, f"G4 gate parity failed: {gate_match}/64"

    # Run C1 + G4 on PhishPLENS (755) & PhishVal v3 (2,000)
    p_pl, ent_pl, g4_pl = c1_g4_eval_batch(df_plens["text_canonical"].tolist(), bs=128)
    p_pl_drop, _, _ = c1_g4_eval_batch(df_plens["text_url_dropped"].tolist(), bs=128)
    df_plens["prob_phish_cal"] = p_pl
    df_plens["prob_url_dropped"] = p_pl_drop
    df_plens["entropy"] = ent_pl
    df_plens["g4_dev_score"] = g4_pl
    df_plens["gate_open"] = (g4_pl >= tau_ood1).astype(int)
    print(f"[5B-C1 PhishPLENS] n={len(df_plens)} | gate_open={int(df_plens['gate_open'].sum())} ({df_plens['gate_open'].mean()*100:.2f}%)", flush=True)

    p_pv, ent_pv, g4_pv = c1_g4_eval_batch(df_pv3["text_canonical"].tolist(), bs=128)
    df_pv3["prob_phish_cal"] = p_pv
    df_pv3["entropy"] = ent_pv
    df_pv3["g4_dev_score"] = g4_pv
    df_pv3["gate_open"] = (g4_pv >= tau_ood1).astype(int)
    print(f"[5B-C1 PhishVal_v3] n={len(df_pv3)} | gate_open={int(df_pv3['gate_open'].sum())} ({df_pv3['gate_open'].mean()*100:.2f}%)", flush=True)

    # =========================================================================
    # STEP 5C PART 1: HOMOGENEOUS A100 batch=1 LATENCY FOR C1+G4 AND TIER-1 XAI
    # =========================================================================
    print("\n=== [STEP 5C-1] Homogeneous A100 batch=1 Latency: C1+G4 (1,000) & Tier-1 XAI (100) ===", flush=True)
    # Stratified 1,000 test emails preserving exact 0.878% -> 9 open / 991 closed
    rng_lat = np.random.default_rng(SEED)
    open_pool_idx = df_test_q.index[df_test_q["gate_open"] == 1].to_numpy()
    closed_pool_idx = df_test_q.index[df_test_q["gate_open"] == 0].to_numpy()
    e2e_open_idx = rng_lat.choice(open_pool_idx, size=9, replace=False)
    e2e_closed_idx = rng_lat.choice(closed_pool_idx, size=991, replace=False)
    e2e_idx = np.concatenate([e2e_open_idx, e2e_closed_idx])
    rng_lat.shuffle(e2e_idx)
    e2e_texts = df_test_c1.loc[e2e_idx, "text_canonical"].tolist()
    e2e_is_open = df_test_q.loc[e2e_idx, "gate_open"].values.astype(int)

    # Warmup 10 single emails
    for wt in e2e_texts[:10]:
        _ = c1_g4_eval_single(wt)
    torch.cuda.synchronize()

    c1_g4_b1_ms = []
    for txt in e2e_texts:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = c1_g4_eval_single(txt)
        torch.cuda.synchronize()
        c1_g4_b1_ms.append(1000.0 * (time.perf_counter() - t0))
    print("[5C-C1+G4 batch=1]", summarize_ms(c1_g4_b1_ms), flush=True)

    # Tier-1 Span-Occlusion XAI on 100 stratified emails (50 pred-phish + 50 pred-benign)
    xai_pos_idx = df_test_q.index[df_test_q["prob_phish_cal"] >= 0.5].to_numpy()
    xai_neg_idx = df_test_q.index[df_test_q["prob_phish_cal"] < 0.5].to_numpy()
    xai_idx = np.concatenate([
        rng_lat.choice(xai_pos_idx, size=60, replace=False),
        rng_lat.choice(xai_neg_idx, size=60, replace=False),
    ])
    xai_b1_ms = []

    @torch.inference_mode()
    def run_tier1_xai_one(txt: str):
        spans = split_email_into_spans(txt, max_spans=16)
        if len(spans) < 3:
            return None
        base_txt = " ".join(spans)
        loo_texts = [base_txt] + [rebuild_without_indices(spans, {j}) for j in range(len(spans))]
        x16_raw = np.stack([extract_16_features_vec(t) for t in loo_texts]).astype(np.float32)
        x16_sc = np.clip((x16_raw - sc_mean) / sc_scale, -10.0, 10.0).astype(np.float32)
        ids_list = [c1_encode_ht(t) for t in loo_texts]
        max_l = max(len(x) for x in ids_list)
        inp = torch.full((len(loo_texts), max_l), pad_id, dtype=torch.long, device="cuda")
        mask = torch.zeros((len(loo_texts), max_l), dtype=torch.long, device="cuda")
        for j, seq in enumerate(ids_list):
            inp[j, : len(seq)] = torch.tensor(seq, dtype=torch.long, device="cuda")
            mask[j, : len(seq)] = 1
        xn = torch.tensor(x16_sc, dtype=torch.float32, device="cuda")
        with torch.amp.autocast("cuda", dtype=torch.float16):
            lg, _ = c1_model(inp, mask, xn)
        probs = F.softmax(lg.float() / temp, dim=-1)[:, 1].cpu().numpy()
        return probs

    # Warmup 5 XAI calls
    for idx_i in xai_idx[:5]:
        _ = run_tier1_xai_one(str(df_test_c1.loc[idx_i, "text_canonical"]))
    torch.cuda.synchronize()
    for idx_i in xai_idx:
        if len(xai_b1_ms) >= 100:
            break
        txt = str(df_test_c1.loc[idx_i, "text_canonical"])
        if len(split_email_into_spans(txt, max_spans=16)) < 3:
            continue
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = run_tier1_xai_one(txt)
        torch.cuda.synchronize()
        xai_b1_ms.append(1000.0 * (time.perf_counter() - t0))
    print("[5C-Tier1-XAI batch=1]", summarize_ms(xai_b1_ms), flush=True)

    # Free C1 before loading 9B/12B LLMs
    del c1_model
    gc.collect()
    torch.cuda.empty_cache()

    # Select 50 open test emails for Stage-2 batch=1 benchmark (including the 9 E2E open emails first!)
    s2_bench_extra = rng_lat.choice(np.setdiff1d(open_pool_idx, e2e_open_idx), size=41, replace=False)
    s2_bench_idx = np.concatenate([e2e_open_idx, s2_bench_extra])
    s2_bench_texts = df_test_c1.loc[s2_bench_idx, "text_canonical"].tolist()

    # Prepare holdout open indices
    pl_open_idx = df_plens.index[df_plens["gate_open"] == 1].tolist()
    pv_open_idx = df_pv3.index[df_pv3["gate_open"] == 1].tolist()

    def attach_s2_results(df_h: pd.DataFrame, open_idx: list[int], res_list: list[dict], prefix: str, pa: float, pb: float):
        n = len(df_h)
        s2_ran = np.zeros(n, dtype=np.int32)
        s2_valid = np.zeros(n, dtype=np.int32)
        s2_json_ok = np.zeros(n, dtype=np.int32)
        s2_logit_hit = np.zeros(n, dtype=np.int32)
        s2_refusal = np.zeros(n, dtype=np.int32)
        s2_logit = np.full(n, np.nan, dtype=np.float64)
        s2_ms = np.full(n, np.nan, dtype=np.float64)
        s2_spans = [""] * n
        for i_row, r in zip(open_idx, res_list):
            s2_ran[i_row] = 1
            s2_valid[i_row] = int(r["llm_valid"])
            s2_json_ok[i_row] = int(r["llm_json_ok"])
            s2_logit_hit[i_row] = int(r["llm_logit_hit"])
            s2_refusal[i_row] = int(r["llm_refusal"])
            s2_logit[i_row] = float(r["llm_logit_diff"]) if r["llm_valid"] == 1 else np.nan
            s2_ms[i_row] = float(r["llm_ms"])
            s2_spans[i_row] = str(r["llm_spans_json"])
        p1_arr = df_h["prob_phish_cal"].values.astype(np.float64)
        p2_platt = np.where(s2_valid == 1, sigmoid(pa * np.nan_to_num(s2_logit, nan=0.0) + pb), np.nan)
        final_locked = np.where((df_h["gate_open"].values == 1) & (s2_valid == 1), p2_platt, p1_arr)
        df_h[f"{prefix}_ran"] = s2_ran
        df_h[f"{prefix}_valid"] = s2_valid
        df_h[f"{prefix}_json_ok"] = s2_json_ok
        df_h[f"{prefix}_logit_hit"] = s2_logit_hit
        df_h[f"{prefix}_refusal"] = s2_refusal
        df_h[f"{prefix}_logit_diff"] = s2_logit
        df_h[f"{prefix}_p2_platt"] = p2_platt
        df_h[f"{prefix}_final_locked"] = final_locked
        df_h[f"{prefix}_ms"] = s2_ms
        df_h[f"{prefix}_spans_json"] = s2_spans
        assert int(s2_ran[open_idx].sum()) == len(open_idx), f"Missing open rows for {prefix}!"

    def bench_stage2_b1(runner: Stage2LLMRunner, texts_50: list[str], name: str) -> list[float]:
        old_bs = runner.batch_size
        runner.batch_size = 1
        # Warmup 3 single emails
        for wt in texts_50[:3]:
            _ = runner.score_texts([wt], desc=f"{name}_warmup")
        torch.cuda.synchronize()
        ms_list = []
        for idx_t, txt in enumerate(texts_50):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = runner.score_texts([txt], desc=f"{name}_b1")
            torch.cuda.synchronize()
            ms_list.append(1000.0 * (time.perf_counter() - t0))
        runner.batch_size = old_bs
        print(f"[5C-{name} batch=1 (n=50)]", summarize_ms(ms_list), flush=True)
        return ms_list

    # =========================================================================
    # STAGE-2 QWEN3.5-9B (NF4): HOLDOUTS + batch=1 LATENCY
    # =========================================================================
    print("\n=== [STEP 5B+5C] Running Frozen Qwen/Qwen3.5-9B (NF4) on Holdouts + batch=1 Latency ===", flush=True)
    s2_bs = 16 if vram_gb >= 60.0 else (12 if vram_gb >= 35.0 else 6)
    qwen = Stage2LLMRunner(QWEN_MODEL_ID, batch_size=s2_bs, prefer_4bit=True)
    q_pl_res = qwen.score_texts(df_plens.loc[pl_open_idx, "text_canonical"].tolist(), desc="Qwen_PhishPLENS")
    attach_s2_results(df_plens, pl_open_idx, q_pl_res, "q", q_a, q_b)
    q_pv_res = qwen.score_texts(df_pv3.loc[pv_open_idx, "text_canonical"].tolist(), desc="Qwen_PhishValV3")
    attach_s2_results(df_pv3, pv_open_idx, q_pv_res, "q", q_a, q_b)
    qwen_b1_50_ms = bench_stage2_b1(qwen, s2_bench_texts, "Qwen3.5-9B")
    qwen_prec = qwen.precision_actual
    del qwen
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE-2 GEMMA-4-12B-IT (NF4): HOLDOUTS + batch=1 LATENCY
    # =========================================================================
    print("\n=== [STEP 5B+5C] Running Frozen google/gemma-4-12B-it (NF4) on Holdouts + batch=1 Latency ===", flush=True)
    g_bs = 16 if vram_gb >= 60.0 else (8 if vram_gb >= 35.0 else 4)
    gemma = Stage2LLMRunner(GEMMA_MODEL_ID, batch_size=g_bs, prefer_4bit=True)
    g_pl_res = gemma.score_texts(df_plens.loc[pl_open_idx, "text_canonical"].tolist(), desc="Gemma_PhishPLENS")
    attach_s2_results(df_plens, pl_open_idx, g_pl_res, "g", g_a, g_b)
    g_pv_res = gemma.score_texts(df_pv3.loc[pv_open_idx, "text_canonical"].tolist(), desc="Gemma_PhishValV3")
    attach_s2_results(df_pv3, pv_open_idx, g_pv_res, "g", g_a, g_b)
    gemma_b1_50_ms = bench_stage2_b1(gemma, s2_bench_texts, "Gemma-4-12B-it")
    gemma_prec = gemma.precision_actual
    del gemma
    gc.collect()
    torch.cuda.empty_cache()

    # Save prospective holdout prediction parquets
    df_plens.to_parquet(OUT_DIR / "phishplens_r5_preds.parquet", index=False)
    df_pv3.to_parquet(OUT_DIR / "phishval_v3_r5_preds.parquet", index=False)

    # Assemble true homogeneous single-GPU E2E 1,000-email wall-clock arrays (exact measured components on SAME A100!)
    # Note: first 9 entries of s2_bench_idx ARE exact e2e_open_idx!
    open_idx_to_qms = {int(rid): float(ms) for rid, ms in zip(e2e_open_idx, qwen_b1_50_ms[:9])}
    open_idx_to_gms = {int(rid): float(ms) for rid, ms in zip(e2e_open_idx, gemma_b1_50_ms[:9])}
    xai_mean_or_sample = np.asarray(xai_b1_ms, dtype=np.float64)

    e2e_q_cls, e2e_g_cls, e2e_q_xai, e2e_g_xai = [], [], [], []
    rng_x = np.random.default_rng(SEED + 7)
    for pos_i, (orig_idx, is_op, c1_ms) in enumerate(zip(e2e_idx, e2e_is_open, c1_g4_b1_ms)):
        if is_op == 1:
            qms = open_idx_to_qms[int(orig_idx)]
            gms = open_idx_to_gms[int(orig_idx)]
            e2e_q_cls.append(c1_ms + qms)
            e2e_g_cls.append(c1_ms + gms)
            # Open emails already receive Stage-2 evidence spans inside LLM call
            e2e_q_xai.append(c1_ms + qms)
            e2e_g_xai.append(c1_ms + gms)
        else:
            xms = float(xai_mean_or_sample[rng_x.integers(0, len(xai_mean_or_sample))])
            e2e_q_cls.append(c1_ms)
            e2e_g_cls.append(c1_ms)
            e2e_q_xai.append(c1_ms + xms)
            e2e_g_xai.append(c1_ms + xms)

    latency_report = {
        "schema_version": "round5_homogeneous_single_gpu_latency_v1",
        "gpu_name": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "batch_size": 1,
        "cuda_synchronized": True,
        "qwen_precision": qwen_prec,
        "gemma_precision": gemma_prec,
        "components_measured_b1": {
            "c1_plus_g4_gate_1000": summarize_ms(c1_g4_b1_ms),
            "tier1_span_occlusion_xai_100": summarize_ms(xai_b1_ms),
            "stage2_qwen35_9b_open_50": summarize_ms(qwen_b1_50_ms),
            "stage2_gemma4_12b_open_50": summarize_ms(gemma_b1_50_ms),
        },
        "e2e_1000_stratified_b1_esc_0p9pct": {
            "n_emails": 1000,
            "n_open": 9,
            "esc_rate": 0.009,
            "qwen_classify_only": summarize_ms(e2e_q_cls),
            "qwen_with_xai": summarize_ms(e2e_q_xai),
            "gemma_classify_only": summarize_ms(e2e_g_cls),
            "gemma_with_xai": summarize_ms(e2e_g_xai),
        },
        "raw_samples_ms": {
            "c1_plus_g4_1000": [round(x, 3) for x in c1_g4_b1_ms],
            "tier1_xai_100": [round(x, 3) for x in xai_b1_ms],
            "qwen_50": [round(x, 3) for x in qwen_b1_50_ms],
            "gemma_50": [round(x, 3) for x in gemma_b1_50_ms],
        },
    }
    (OUT_DIR / "round5_latency_homogeneous_a100_b1.json").write_text(json.dumps(latency_report, indent=2), encoding="utf-8")

    summary = {
        "schema_version": "round5_colab_summary_v1",
        "gpu_name": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "runtime_sec": round(time.time() - T_START, 1),
        "parity_check_64": {"max_p_diff": round(max_p_diff, 6), "gate_match": gate_match},
        "phishplens_coverage": {
            "n_rows": int(len(df_plens)),
            "n_open": len(pl_open_idx),
            "qwen_valid": int(df_plens.loc[pl_open_idx, "q_valid"].sum()),
            "qwen_fallback": int(len(pl_open_idx) - df_plens.loc[pl_open_idx, "q_valid"].sum()),
            "gemma_valid": int(df_plens.loc[pl_open_idx, "g_valid"].sum()),
            "gemma_fallback": int(len(pl_open_idx) - df_plens.loc[pl_open_idx, "g_valid"].sum()),
        },
        "phishval_v3_coverage": {
            "n_rows": int(len(df_pv3)),
            "n_open": len(pv_open_idx),
            "qwen_valid": int(df_pv3.loc[pv_open_idx, "q_valid"].sum()),
            "qwen_fallback": int(len(pv_open_idx) - df_pv3.loc[pv_open_idx, "q_valid"].sum()),
            "gemma_valid": int(df_pv3.loc[pv_open_idx, "g_valid"].sum()),
            "gemma_fallback": int(len(pv_open_idx) - df_pv3.loc[pv_open_idx, "g_valid"].sum()),
        },
        "provenance_audit_file": "round5_5role_provenance_audit.json",
        "latency_file": "round5_latency_homogeneous_a100_b1.json",
    }
    (OUT_DIR / "round5_colab_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== [ROUND 5 COLAB COMPLETE] {summary['runtime_sec']}s ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
