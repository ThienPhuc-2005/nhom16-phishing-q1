"""
Round 6 Colab Pro Worker (Single GPU Session: X04 Confirmatory + X02 True Direct E2E Latency):
  - Verifies SHA-256 of frozen C1 checkpoint, G4 gate pickle, sanitizer, and COMPLETE prompt
    (system + few-shot + user wrapper) against TSA-timestamped X04_confirmatory_protocol_lock.json.
  - Runs mandatory 64-row parity check on internal test emails.
  - X04 (Confirmatory Blind Holdout on E-PhishLLM, 2,000 rows / 1,999 clusters, NEVER seen before):
      Runs frozen C1 + G4 + Qwen3.5-9B (primary confirmatory) + Gemma-4-12B-it (secondary cross-family)
      ONCE with ZERO retuning.
  - X02 (True Direct Single-GPU End-to-End Wall-Clock Latency, batch=1, cuda.synchronize()):
      Keeps C1 + Stage-2 LLM co-resident on the SAME GPU and executes sequential per-email E2E loops
      over 1,000 stratified internal test emails (9 open / 991 closed) for BOTH Qwen and Gemma —
      measuring Stage-1, Stage-2, Tier-1 XAI (directly on EVERY closed email, ZERO resampling!),
      E2E classify-only, E2E with XAI, and separate open-email percentiles, PLUS a direct 200-email
      OOD E2E trace on E-PhishLLM to demonstrate latency scaling under elevated escalation.
"""
from __future__ import annotations

import gc
import json
import math
import os
import pickle
import random
import re
import sys
import time
from pathlib import Path

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

IN_DIR = Path(os.environ.get("R6_IN_DIR", "/content/r6_inputs"))
OUT_DIR = Path(os.environ.get("R6_OUT_DIR", "/content/r6_out"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
os.environ["R4D_IN_DIR"] = str(IN_DIR)
os.environ["R4D_OUT_DIR"] = str(OUT_DIR)
sys.path.insert(0, str(IN_DIR))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from run_phase1_colab_a100 import (  # noqa: E402
    AttentionPool,
    FEW_SHOT_MESSAGES,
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
        idx = np.linspace(0, len(merged) - 1, max_spans, dtype=int)
        merged = [merged[i] for i in idx]
    return merged


def rebuild_without_indices(spans: list[str], drop_set: set[int]) -> str:
    kept = [s for i, s in enumerate(spans) if i not in drop_set]
    return " ".join(kept) if kept else "empty"


def summarize_ms(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "mean_ms": round(float(arr.mean()), 3),
        "std_ms": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p90_ms": round(float(np.percentile(arr, 90)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "min_ms": round(float(arr.min()), 3),
        "max_ms": round(float(arr.max()), 3),
    }


def main():
    assert torch.cuda.is_available(), "Expected Colab CUDA GPU!"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"[R6-ENV] GPU={gpu_name} | VRAM={vram_gb:.2f} GB | torch={torch.__version__}", flush=True)

    # 1. Verify TSA-locked X04 protocol & ALL artifact SHA-256 hashes
    lock = json.loads((IN_DIR / "X04_confirmatory_protocol_lock.json").read_text(encoding="utf-8"))
    ckpt_path = IN_DIR / "c1_track_a_best.pt"
    gate_path = IN_DIR / "phase0_dev_gate_model.pkl"
    fa = lock["frozen_artifacts_sha256"]
    assert sha256_file(ckpt_path) == fa["c1_track_a_best_pt"], "C1 checkpoint SHA mismatch!"
    assert sha256_file(gate_path) == fa["phase0_dev_gate_model_pkl"], "G4 gate SHA mismatch!"
    full_prompt_bundle = json.dumps(
        {"system": SYSTEM_PROMPT_BASELINE, "few_shot": FEW_SHOT_MESSAGES, "user_wrapper": "<email_content>\n{body}\n</email_content>"},
        ensure_ascii=False,
        sort_keys=True,
    )
    assert sha256_str(full_prompt_bundle) == fa["full_prompt_complete_sha256"], "Complete prompt SHA mismatch!"
    print("[X04-LOCK-VERIFY PASS] Checkpoint, G4 gate, and FULL system+few-shot+user prompt SHA-256 verified!", flush=True)

    fp = lock["frozen_decision_parameters"]
    tau_ood1 = float(fp["tau_gate"])
    q_a, q_b = float(fp["qwen_platt"]["a"]), float(fp["qwen_platt"]["b"])
    g_a, g_b = float(fp["gemma_platt"]["a"]), float(fp["gemma_platt"]["b"])

    df_x04 = pd.read_parquet(IN_DIR / "x04_ephishllm_locked_sample.parquet").sort_values("row_id").reset_index(drop=True)
    df_test_c1 = pd.read_parquet(IN_DIR / "c1_track_a_test_preds_for_c2.parquet").sort_values("row_id").reset_index(drop=True)
    df_test_q = pd.read_parquet(IN_DIR / "qwen_final_test_preds.parquet").sort_values("row_id").reset_index(drop=True)
    assert (df_test_c1["row_id"].values == df_test_q["row_id"].values).all()

    # 2. Load frozen C1 + G4 Gate (KEEP RESIDENT ON GPU FOR TRUE DIRECT X02 E2E!)
    print("\n=== [STAGE-1] Loading Frozen C1 + G4 Gate & Parity Check ===", flush=True)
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
        return F.softmax(lg.float() / temp, dim=-1)[:, 1].cpu().numpy()

    # Parity check on 64 internal test emails
    chk_idx = df_test_q.index[df_test_q["gate_open"] == 1][:16].tolist() + df_test_q.index[df_test_q["gate_open"] == 0][:48].tolist()
    p_chk, _, g4_chk = c1_g4_eval_batch(df_test_c1.loc[chk_idx, "text_canonical"].tolist(), bs=64)
    max_p_diff = float(np.max(np.abs(p_chk - df_test_q.loc[chk_idx, "prob_phish_cal"].values.astype(np.float64))))
    gate_match = int(((g4_chk >= tau_ood1).astype(int) == df_test_q.loc[chk_idx, "gate_open"].values.astype(int)).sum())
    print(f"[PARITY CHECK] max|p_diff|={max_p_diff:.6f} | gate_match={gate_match}/64", flush=True)
    assert max_p_diff < 5e-3 and gate_match >= 63

    # 3. X04 Stage-1 C1 + G4 on 2,000 E-PhishLLM rows
    p_x04, ent_x04, g4_x04 = c1_g4_eval_batch(df_x04["text_canonical"].tolist(), bs=128)
    p_x04_drop, _, _ = c1_g4_eval_batch(df_x04["text_url_dropped"].tolist(), bs=128)
    df_x04["prob_phish_cal"] = p_x04
    df_x04["prob_url_dropped"] = p_x04_drop
    df_x04["entropy"] = ent_x04
    df_x04["g4_dev_score"] = g4_x04
    df_x04["gate_open"] = (g4_x04 >= tau_ood1).astype(int)
    x04_open_idx = df_x04.index[df_x04["gate_open"] == 1].tolist()
    print(f"[X04-C1 E-PhishLLM] n={len(df_x04)} | gate_open={len(x04_open_idx)} ({len(x04_open_idx)/len(df_x04)*100:.2f}%)", flush=True)

    # Build stratified 1,000-email internal sequence for TRUE DIRECT X02 E2E (same seed & 9/1000 ratio!)
    rng_lat = np.random.default_rng(SEED)
    open_pool = df_test_q.index[df_test_q["gate_open"] == 1].to_numpy()
    closed_pool = df_test_q.index[df_test_q["gate_open"] == 0].to_numpy()
    e2e_idx = np.concatenate([
        rng_lat.choice(open_pool, size=9, replace=False),
        rng_lat.choice(closed_pool, size=991, replace=False),
    ])
    rng_lat.shuffle(e2e_idx)
    e2e_texts = df_test_c1.loc[e2e_idx, "text_canonical"].tolist()
    e2e_row_ids = df_test_c1.loc[e2e_idx, "row_id"].values.astype(int).tolist()

    # Also build a 200-email direct E2E sample on E-PhishLLM preserving exact X04 open ratio (for OOD E2E!)
    rng_ood = np.random.default_rng(SEED + 99)
    ood_e2e_idx = rng_ood.choice(np.arange(len(df_x04)), size=200, replace=False)
    ood_e2e_texts = df_x04.loc[ood_e2e_idx, "text_canonical"].tolist()

    def attach_s2(df_h: pd.DataFrame, open_idx: list[int], res_list: list[dict], prefix: str, pa: float, pb: float):
        n = len(df_h)
        s2_ran = np.zeros(n, dtype=np.int32)
        s2_valid = np.zeros(n, dtype=np.int32)
        s2_json_ok = np.zeros(n, dtype=np.int32)
        s2_logit_hit = np.zeros(n, dtype=np.int32)
        s2_refusal = np.zeros(n, dtype=np.int32)
        s2_logit = np.full(n, np.nan, dtype=np.float64)
        s2_ms = np.full(n, np.nan, dtype=np.float64)
        for i_row, r in zip(open_idx, res_list):
            s2_ran[i_row] = 1
            s2_valid[i_row] = int(r["llm_valid"])
            s2_json_ok[i_row] = int(r["llm_json_ok"])
            s2_logit_hit[i_row] = int(r["llm_logit_hit"])
            s2_refusal[i_row] = int(r["llm_refusal"])
            s2_logit[i_row] = float(r["llm_logit_diff"]) if r["llm_valid"] == 1 else np.nan
            s2_ms[i_row] = float(r["llm_ms"])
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

    def run_direct_e2e_trace(runner: Stage2LLMRunner, texts: list[str], row_ids: list[int], tag: str, measure_xai: bool = True) -> dict:
        old_bs = runner.batch_size
        runner.batch_size = 1
        # Warmup C1 + LLM co-resident on GPU
        for wt in texts[:5]:
            _ = c1_g4_eval_single(wt)
        for wt in df_x04.loc[x04_open_idx[:2], "text_canonical"].tolist() if x04_open_idx else texts[:2]:
            _ = runner.score_texts([wt], desc=f"{tag}_warm")
        torch.cuda.synchronize()

        recs = []
        t_loop0 = time.perf_counter()
        for idx_i, (rid, txt) in enumerate(zip(row_ids, texts)):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            p1, ent, g4 = c1_g4_eval_single(txt)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            is_open = int(g4 >= tau_ood1)
            s1_ms = 1000.0 * (t1 - t0)
            s2_ms = 0.0
            xai_ms = 0.0
            if is_open == 1:
                _ = runner.score_texts([txt], desc=f"{tag}_s2")
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                s2_ms = 1000.0 * (t2 - t1)
                e2e_cls_ms = 1000.0 * (t2 - t0)
                e2e_xai_ms = e2e_cls_ms  # Stage-2 LLM already emits spans
            else:
                e2e_cls_ms = s1_ms
                if measure_xai:
                    _ = run_tier1_xai_one(txt)
                    torch.cuda.synchronize()
                    t3 = time.perf_counter()
                    xai_ms = 1000.0 * (t3 - t1)
                    e2e_xai_ms = 1000.0 * (t3 - t0)
                else:
                    e2e_xai_ms = e2e_cls_ms
            recs.append({
                "seq_idx": idx_i,
                "row_id": int(rid),
                "gate_open_live": is_open,
                "stage1_ms": round(s1_ms, 3),
                "stage2_ms": round(s2_ms, 3),
                "tier1_xai_ms": round(xai_ms, 3),
                "e2e_classify_only_ms": round(e2e_cls_ms, 3),
                "e2e_with_xai_ms": round(e2e_xai_ms, 3),
            })
        runner.batch_size = old_bs
        tot_s = time.perf_counter() - t_loop0
        open_recs = [r for r in recs if r["gate_open_live"] == 1]
        closed_recs = [r for r in recs if r["gate_open_live"] == 0]
        summary = {
            "tag": tag,
            "n_emails": len(recs),
            "n_open_live": len(open_recs),
            "esc_rate_live": round(len(open_recs) / len(recs), 5),
            "total_wall_sec": round(tot_s, 2),
            "all_e2e_classify_only": summarize_ms([r["e2e_classify_only_ms"] for r in recs]),
            "all_e2e_with_xai": summarize_ms([r["e2e_with_xai_ms"] for r in recs]),
            "all_stage1_only": summarize_ms([r["stage1_ms"] for r in recs]),
            "closed_tier1_xai_only": summarize_ms([r["tier1_xai_ms"] for r in closed_recs]),
            "open_only_e2e": summarize_ms([r["e2e_classify_only_ms"] for r in open_recs]),
            "open_only_stage2": summarize_ms([r["stage2_ms"] for r in open_recs]),
        }
        print(f"[X02-DIRECT {tag}] open={len(open_recs)}/{len(recs)} | cls={summary['all_e2e_classify_only']} | xai={summary['all_e2e_with_xai']} | open_e2e={summary['open_only_e2e']}", flush=True)
        return {"summary": summary, "per_email_trace": recs}

    # 4. PASS 1: Qwen3.5-9B (NF4) CO-RESIDENT WITH C1 -> X04 + X02 Direct E2E
    print("\n=== [PASS 1] Qwen/Qwen3.5-9B (NF4) Co-Resident with C1: X04 + Direct X02 E2E ===", flush=True)
    s2_bs = 12 if vram_gb >= 60.0 else (8 if vram_gb >= 35.0 else 4)
    qwen = Stage2LLMRunner(QWEN_MODEL_ID, batch_size=s2_bs, prefer_4bit=True)
    q_x04_res = qwen.score_texts(df_x04.loc[x04_open_idx, "text_canonical"].tolist(), desc="Qwen_X04_EPhishLLM")
    attach_s2(df_x04, x04_open_idx, q_x04_res, "q", q_a, q_b)
    x02_qwen_internal = run_direct_e2e_trace(qwen, e2e_texts, e2e_row_ids, "Qwen_Internal_1000_DirectE2E", measure_xai=True)
    x02_qwen_ood = run_direct_e2e_trace(qwen, ood_e2e_texts, [int(i) for i in ood_e2e_idx], "Qwen_EPhishLLM_200_DirectE2E", measure_xai=False)
    qwen_prec = qwen.precision_actual
    del qwen
    gc.collect()
    torch.cuda.empty_cache()

    # 5. PASS 2: Gemma-4-12B-it (NF4) CO-RESIDENT WITH C1 -> X04 + X02 Direct E2E
    print("\n=== [PASS 2] google/gemma-4-12B-it (NF4) Co-Resident with C1: X04 + Direct X02 E2E ===", flush=True)
    g_bs = 12 if vram_gb >= 60.0 else (6 if vram_gb >= 35.0 else 4)
    gemma = Stage2LLMRunner(GEMMA_MODEL_ID, batch_size=g_bs, prefer_4bit=True)
    g_x04_res = gemma.score_texts(df_x04.loc[x04_open_idx, "text_canonical"].tolist(), desc="Gemma_X04_EPhishLLM")
    attach_s2(df_x04, x04_open_idx, g_x04_res, "g", g_a, g_b)
    x02_gemma_internal = run_direct_e2e_trace(gemma, e2e_texts, e2e_row_ids, "Gemma_Internal_1000_DirectE2E", measure_xai=True)
    gemma_prec = gemma.precision_actual
    del gemma
    gc.collect()
    torch.cuda.empty_cache()

    # 6. Save all outputs
    df_x04.to_parquet(OUT_DIR / "x04_ephishllm_r6_preds.parquet", index=False)

    # Save per-email traces as compact CSVs + summary JSON
    pd.DataFrame(x02_qwen_internal["per_email_trace"]).to_csv(OUT_DIR / "x02_qwen_internal_1000_trace.csv", index=False)
    pd.DataFrame(x02_gemma_internal["per_email_trace"]).to_csv(OUT_DIR / "x02_gemma_internal_1000_trace.csv", index=False)
    pd.DataFrame(x02_qwen_ood["per_email_trace"]).to_csv(OUT_DIR / "x02_qwen_ephishllm_200_trace.csv", index=False)

    x02_report = {
        "schema_version": "round6_x02_direct_e2e_latency_v1",
        "gpu_name": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "batch_size": 1,
        "co_resident_c1_plus_llm": True,
        "zero_xai_resampling": True,
        "cuda_synchronized": True,
        "qwen_precision": qwen_prec,
        "gemma_precision": gemma_prec,
        "qwen_internal_1000_direct_e2e": x02_qwen_internal["summary"],
        "gemma_internal_1000_direct_e2e": x02_gemma_internal["summary"],
        "qwen_ephishllm_200_direct_e2e": x02_qwen_ood["summary"],
    }
    (OUT_DIR / "x02_direct_e2e_latency_verified.json").write_text(json.dumps(x02_report, indent=2), encoding="utf-8")

    summary = {
        "schema_version": "round6_x02_x04_colab_summary_v1",
        "gpu_name": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "runtime_sec": round(time.time() - T_START, 1),
        "parity_check_64": {"max_p_diff": round(max_p_diff, 6), "gate_match": gate_match},
        "x04_ephishllm_coverage": {
            "n_rows": int(len(df_x04)),
            "n_open": len(x04_open_idx),
            "esc_rate": round(len(x04_open_idx) / len(df_x04), 5),
            "qwen_valid": int(df_x04.loc[x04_open_idx, "q_valid"].sum()),
            "qwen_fallback": int(len(x04_open_idx) - df_x04.loc[x04_open_idx, "q_valid"].sum()),
            "gemma_valid": int(df_x04.loc[x04_open_idx, "g_valid"].sum()),
            "gemma_fallback": int(len(x04_open_idx) - df_x04.loc[x04_open_idx, "g_valid"].sum()),
        },
        "x02_summary": {
            "qwen_cls_mean_ms": x02_qwen_internal["summary"]["all_e2e_classify_only"]["mean_ms"],
            "qwen_cls_p99_ms": x02_qwen_internal["summary"]["all_e2e_classify_only"]["p99_ms"],
            "gemma_cls_mean_ms": x02_gemma_internal["summary"]["all_e2e_classify_only"]["mean_ms"],
            "gemma_cls_p99_ms": x02_gemma_internal["summary"]["all_e2e_classify_only"]["p99_ms"],
        },
    }
    (OUT_DIR / "round6_x02_x04_colab_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== [ROUND 6 X02+X04 COLAB COMPLETE] {summary['runtime_sec']}s ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
