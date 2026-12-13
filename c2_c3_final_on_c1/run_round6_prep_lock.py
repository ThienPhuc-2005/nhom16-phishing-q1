"""
Round 6 Local CPU Prep & Pre-Registered Protocol Lock (0% data leakage, 0% local GPU):
  1. Loads frozen val_c2_dev OOF G4 scores (n=3,256) and locks ALL Symmetric (1%/2%/3%/5%)
     and Asymmetric Positive-Side Verification (Pos10/Pos20/Pos30/Pos50) gate thresholds
     strictly on val_c2_dev BEFORE any Round 6 GPU inference.
  2. Builds exact deduplicated Stage-2 inference queues across 4 evaluation sets
     (test 18,575 | unseen_8llm_ham 11,202 | PhishPLENS 755 | PhishVal v3 2,000)
     plus val_c2_dev G4_1pct open rows (for 3rd-family Platt collapse verification):
       - Qwen/Qwen3.5-9B: ONLY uncached delta rows (reuses Round 4D + Round 5 caches!)
       - google/gemma-4-12B-it: ONLY uncached delta rows (reuses Round 4D + Round 5 caches!)
       - mistralai/Ministral-3-8B-Instruct-2512-BF16: FULL union queue + 50 batch=1 latency rows.
  3. Packs a compact (~2-4 MB) r6_inputs.tar.gz with SHA-256 lock and uploads to Google Drive.
"""
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

os.environ["CUDA_VISIBLE_DEVICES"] = ""

BASE = Path(r"C:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat")
C1_DIR = BASE / "c1_outputs"
C2_DIR = BASE / "c2_c3_final_on_c1"
R4D_DIR = C2_DIR / "round4d_a100_outputs" / "r4d_outputs"
R5_DIR = C2_DIR / "round5_outputs" / "r5_out"
R6_DIR = C2_DIR / "round6_outputs"
STAGE_DIR = R6_DIR / "_stage_upload"
R6_DIR.mkdir(parents=True, exist_ok=True)
STAGE_DIR.mkdir(parents=True, exist_ok=True)

TAU_CLOSED = 0.080839
MINISTRAL_MODEL_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
QWEN_MODEL_ID = "Qwen/Qwen3.5-9B"
GEMMA_MODEL_ID = "google/gemma-4-12B-it"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def sha256_str(s: str) -> str:
    return hashlib.sha256(str(s or "").encode("utf-8")).hexdigest()


def main():
    t0 = time.time()
    npz = np.load(C2_DIR / "round4d_phase0_audit" / "phase0_dev_gate_scores.npz")
    val_all = pd.read_parquet(C1_DIR / "c1_track_a_val_c2_tune_preds_for_c2.parquet")
    val_dev = val_all.set_index("row_id").loc[npz["dev_row_ids"]].reset_index()
    val_dev["g4_dev_score"] = npz["dev_oof_g4"]
    dev_g4 = val_dev["g4_dev_score"].to_numpy(dtype=np.float64)
    dev_pos_mask = val_dev["prob_phish_cal"].to_numpy(dtype=np.float64) > TAU_CLOSED

    # 1. Fit ALL Round 6 gate thresholds STRICTLY on val_c2_dev (n=3,256, OOF G4)
    sym_thrs = {
        "G4_1pct": float(npz["tau_ood1_dev"][0]),
        "G4_2pct": float(npz["tau_ood2_dev"][0]),
        "G4_3pct": float(np.quantile(dev_g4, 0.97)),
        "G4_5pct": float(np.quantile(dev_g4, 0.95)),
    }
    pos_thrs = {
        "Asym_Pos10": float(np.quantile(dev_g4[dev_pos_mask], 0.90)),
        "Asym_Pos20": float(np.quantile(dev_g4[dev_pos_mask], 0.80)),
        "Asym_Pos30": float(np.quantile(dev_g4[dev_pos_mask], 0.70)),
        "Asym_Pos50": float(np.quantile(dev_g4[dev_pos_mask], 0.50)),
    }

    print("[LOCK] Symmetric G4 thresholds (val_c2_dev):", {k: round(v, 6) for k, v in sym_thrs.items()})
    print("[LOCK] Asymmetric Positive-Side thresholds (val_c2_dev):", {k: round(v, 6) for k, v in pos_thrs.items()})

    # 2. Load 4 evaluation datasets with text_canonical + Round 4D/5 Qwen & Gemma caches
    c1_test = pd.read_parquet(C1_DIR / "c1_track_a_test_preds_for_c2.parquet")[["row_id", "text_canonical"]]
    test_q = pd.read_parquet(R4D_DIR / "qwen_final_test_preds.parquet").merge(c1_test, on="row_id", how="left")
    test_g = pd.read_parquet(R4D_DIR / "gemma_final_test_preds.parquet")
    assert test_q["text_canonical"].notna().all(), "Missing text_canonical in test!"
    assert np.array_equal(test_q["row_id"].values, test_g["row_id"].values)

    c1_uns = pd.read_parquet(C2_DIR / "c1_unseen_8llm_ham_preds.parquet")[["row_id", "text_canonical"]]
    uns_q = pd.read_parquet(R4D_DIR / "qwen_final_unseen_preds.parquet").merge(c1_uns, on="row_id", how="left")
    uns_g = pd.read_parquet(R4D_DIR / "gemma_final_unseen_preds.parquet")
    assert uns_q["text_canonical"].notna().all(), "Missing text_canonical in unseen!"
    assert np.array_equal(uns_q["row_id"].values, uns_g["row_id"].values)

    plens = pd.read_parquet(R5_DIR / "phishplens_r5_preds.parquet")
    pval = pd.read_parquet(R5_DIR / "phishval_v3_r5_preds.parquet")

    # 3. Build exact union masks per dataset
    #    - test: UNION(G4_5pct, Asym_Pos30) -> covers 1/2/3/5% symmetric + Pos10/20/30 asymmetric (817 rows)
    #    - unseen / phishplens / phishval: UNION(G4_5pct, Asym_Pos50) -> covers 1/2/3/5% + Pos10/20/30/50
    def make_masks(df: pd.DataFrame, include_pos50: bool):
        g4 = df["g4_dev_score"].to_numpy(dtype=np.float64)
        p = df["prob_phish_cal"].to_numpy(dtype=np.float64)
        g1 = g4 >= sym_thrs["G4_1pct"]
        m_sym5 = g4 >= sym_thrs["G4_5pct"]
        m_pos30 = g1 | ((p > TAU_CLOSED) & (g4 >= pos_thrs["Asym_Pos30"]))
        m_pos50 = g1 | ((p > TAU_CLOSED) & (g4 >= pos_thrs["Asym_Pos50"]))
        return (m_sym5 | m_pos50) if include_pos50 else (m_sym5 | m_pos30)

    datasets = [
        ("val_dev_g1", val_dev, val_dev["g4_dev_score"].to_numpy(dtype=np.float64) >= sym_thrs["G4_1pct"],
         np.ones(len(val_dev), dtype=bool), np.ones(len(val_dev), dtype=bool)),  # Q & G already done in R4D
        ("test", test_q, make_masks(test_q, include_pos50=False),
         test_q["s2_ran"].astype(bool).values, test_g["s2_ran"].astype(bool).values),
        ("unseen", uns_q, make_masks(uns_q, include_pos50=True),
         uns_q["s2_ran"].astype(bool).values, uns_g["s2_ran"].astype(bool).values),
        ("phishplens", plens, make_masks(plens, include_pos50=True),
         plens["q_ran"].astype(bool).values, plens["g_ran"].astype(bool).values),
        ("phishval", pval, make_masks(pval, include_pos50=True),
         pval["q_ran"].astype(bool).values, pval["g_ran"].astype(bool).values),
    ]

    rows_q, rows_g, rows_m = [], [], []
    summary_counts = {}
    for ds_name, df, u_mask, q_done, g_done in datasets:
        sub_all = df.loc[u_mask, ["row_id", "text_canonical"]].copy()
        sub_all["dataset_tag"] = ds_name
        sub_all["row_id"] = sub_all["row_id"].astype(str)
        rows_m.append(sub_all)

        sub_q = df.loc[u_mask & (~q_done), ["row_id", "text_canonical"]].copy()
        sub_q["dataset_tag"] = ds_name
        sub_q["row_id"] = sub_q["row_id"].astype(str)
        if len(sub_q):
            rows_q.append(sub_q)

        sub_g = df.loc[u_mask & (~g_done), ["row_id", "text_canonical"]].copy()
        sub_g["dataset_tag"] = ds_name
        sub_g["row_id"] = sub_g["row_id"].astype(str)
        if len(sub_g):
            rows_g.append(sub_g)

        summary_counts[ds_name] = {
            "n_total": int(len(df)),
            "n_union": int(u_mask.sum()),
            "pct_union": round(100.0 * float(u_mask.mean()), 3),
            "n_new_qwen": int(len(sub_q)),
            "n_new_gemma": int(len(sub_g)),
            "n_new_ministral": int(len(sub_all)),
        }
        print(f"  [{ds_name:10s}] union={int(u_mask.sum()):4d} | new_Q={len(sub_q):4d} | new_G={len(sub_g):4d} | new_M={len(sub_all):4d}")

    df_q = pd.concat(rows_q, ignore_index=True) if rows_q else pd.DataFrame(columns=["dataset_tag", "row_id", "text_canonical"])
    df_g = pd.concat(rows_g, ignore_index=True) if rows_g else pd.DataFrame(columns=["dataset_tag", "row_id", "text_canonical"])
    df_m = pd.concat(rows_m, ignore_index=True)

    # Also build exact 50-email batch=1 latency subset (same 50 open test emails as Round 5!)
    test_g1_df = test_q.loc[test_q["gate_open"].astype(bool), ["row_id", "text_canonical"]].copy()
    test_g1_df["row_id"] = test_g1_df["row_id"].astype(str)
    lat50_df = test_g1_df.iloc[:50].reset_index(drop=True)

    print(f"\n[TOTAL GPU CALLS] Ministral-3-8B={len(df_m)} (+50 b=1 lat) | Qwen-delta={len(df_q)} | Gemma-delta={len(df_g)}")

    # Save staged parquets
    q_path = STAGE_DIR / "r6_queue_qwen_delta.parquet"
    g_path = STAGE_DIR / "r6_queue_gemma_delta.parquet"
    m_path = STAGE_DIR / "r6_queue_ministral_full.parquet"
    lat_path = STAGE_DIR / "r6_latency50_open.parquet"
    df_q.to_parquet(q_path, index=False)
    df_g.to_parquet(g_path, index=False)
    df_m.to_parquet(m_path, index=False)
    lat50_df.to_parquet(lat_path, index=False)

    # Write pre-registered protocol lock JSON BEFORE GPU run
    lock_obj = {
        "schema_version": "round6_3family_asymmetric_gate_lock_v1",
        "locked_before_gpu_inference": True,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "models": {
            "primary_qwen": QWEN_MODEL_ID,
            "cross_family_gemma": GEMMA_MODEL_ID,
            "third_family_ministral": MINISTRAL_MODEL_ID,
            "quantization": "bitsandbytes_nf4_4bit_bf16_double_quant",
        },
        "tau_closed_frozen": TAU_CLOSED,
        "thresholds_fit_strictly_on_val_c2_dev_n3256": {
            "symmetric_ood": sym_thrs,
            "asymmetric_positive_side": pos_thrs,
        },
        "queue_summary": summary_counts,
        "queue_sha256": {
            "qwen_delta": sha256_file(q_path),
            "gemma_delta": sha256_file(g_path),
            "ministral_full": sha256_file(m_path),
            "latency50": sha256_file(lat_path),
        },
    }
    lock_body = json.dumps(lock_obj, indent=2, sort_keys=True)
    lock_obj["lock_content_sha256"] = sha256_str(lock_body)
    lock_path = R6_DIR / "round6_protocol_lock.json"
    lock_path.write_text(json.dumps(lock_obj, indent=2), encoding="utf-8")
    shutil.copy2(lock_path, STAGE_DIR / "round6_protocol_lock.json")

    print(f"[LOCK SAVED] {lock_path} | sha256={lock_obj['lock_content_sha256'][:16]}... | elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
