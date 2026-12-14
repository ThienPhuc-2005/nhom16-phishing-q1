"""
Round 6 Colab GPU Worker (1 single Colab A100/L4 session):
  1. Third independent 2025/2026 LLM family: `mistralai/Ministral-3-8B-Instruct-2512-BF16` (NF4 4-bit)
     - Runs full union queue across val_dev_g1 (33), test (817), unseen_8llm_ham (507),
       PhishPLENS (247), and PhishVal v3 (341) using the EXACT frozen Round 4D/5 6-shot prompt
       (`PROMPT_BASELINE_SHA = 8425bd2c...`) and exact first-token verdict logit extraction.
     - Runs 50-email `batch=1` `torch.cuda.synchronize()` wall-clock latency benchmark.
  2. Delta inference for `Qwen/Qwen3.5-9B` (NF4 4-bit) on ONLY the uncached union rows
     needed to evaluate Symmetric (1%/2%/3%/5%) + Asymmetric Positive-Side (Pos10/20/30/50) gates.
  3. Delta inference for `google/gemma-4-12B-it` (NF4 4-bit) on ONLY the uncached union rows.
Saves each model's parquet immediately upon completion so zero work is ever lost.
"""
import gc
import json
import math
import os
import random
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
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    AutoTokenizer,
    BitsAndBytesConfig,
)

try:
    from transformers import AutoModelForImageTextToText
except ImportError:
    AutoModelForImageTextToText = None
try:
    from transformers import AutoModelForMultimodalLM
except ImportError:
    AutoModelForMultimodalLM = None

from run_phase1_colab_a100 import (  # noqa: E402
    FEW_SHOT_MESSAGES,
    GEMMA_MODEL_ID,
    MAX_EMAIL_CHARS,
    MAX_NEW_TOKENS,
    MAX_PROMPT_TOKENS,
    PROMPT_BASELINE_SHA,
    QWEN_MODEL_ID,
    SYSTEM_PROMPT_BASELINE,
    VERDICT_KEY_RE,
    cap_email_for_llm,
    parse_llm_json,
    sha256_str,
)

MINISTRAL_MODEL_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

T_START = time.time()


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


class UnifiedStage2RunnerR6:
    """Unified 4-bit NF4 Stage-2 runner for Qwen3.5-9B, Gemma-4-12B-it, and Ministral-3-8B-Instruct-2512."""

    def __init__(self, model_id: str, batch_size: int = 12, prefer_4bit: bool = True):
        self.model_id = model_id
        self.batch_size = batch_size
        low = model_id.lower()
        self.is_gemma4 = "gemma-4" in low
        self.is_ministral3 = "ministral-3" in low
        self.is_multimodal = self.is_gemma4 or self.is_ministral3
        t0 = time.time()

        if self.is_multimodal:
            self.processor = AutoProcessor.from_pretrained(model_id)
            self.tokenizer = getattr(self.processor, "tokenizer", None) or AutoTokenizer.from_pretrained(model_id)
        else:
            self.processor = None
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

        self.precision_actual = "nf4_4bit" if prefer_4bit else "bfloat16"
        self.model = self._load_model(model_id, bnb_cfg if prefer_4bit else None)
        self.model.eval()
        for attr in ("temperature", "top_p", "top_k"):
            if hasattr(self.model.generation_config, attr):
                setattr(self.model.generation_config, attr, None)

        # Compute exact diverging token IDs for '"verdict":"phishing"' vs '"verdict":"non_phishing"'
        ids_vp = self.tokenizer.encode('"verdict":"phishing"', add_special_tokens=False)
        ids_vn = self.tokenizer.encode('"verdict":"non_phishing"', add_special_tokens=False)
        div_v = next((k for k in range(min(len(ids_vp), len(ids_vn))) if ids_vp[k] != ids_vn[k]), None)
        self.id_phish = int(ids_vp[div_v]) if div_v is not None else int(self.tokenizer.encode("phishing", add_special_tokens=False)[0])
        self.id_non = int(ids_vn[div_v]) if div_v is not None else int(self.tokenizer.encode("non_phishing", add_special_tokens=False)[0])
        self.id_q_phish = int(self.tokenizer.encode('"phishing', add_special_tokens=False)[0])
        self.id_q_non = int(self.tokenizer.encode('"non_phishing', add_special_tokens=False)[0])
        assert self.id_phish != self.id_non, f"Verdict token collision on {model_id}!"
        self.load_sec = round(time.time() - t0, 1)
        print(
            f"[S2-LOAD] {model_id} | prec={self.precision_actual} | bs={self.batch_size} | "
            f"load={self.load_sec}s | VRAM={torch.cuda.max_memory_allocated()/1e9:.2f}GB | "
            f"ids=({self.id_phish}:{self.tokenizer.decode([self.id_phish])!r}, "
            f"{self.id_non}:{self.tokenizer.decode([self.id_non])!r})",
            flush=True,
        )

    def _load_model(self, model_id: str, bnb_cfg):
        if self.is_gemma4:
            loaders = [c for c in (AutoModelForMultimodalLM, AutoModelForImageTextToText, AutoModelForCausalLM) if c is not None]
        elif self.is_ministral3:
            loaders = [c for c in (AutoModelForImageTextToText, AutoModelForMultimodalLM, AutoModelForCausalLM) if c is not None]
        else:
            loaders = [c for c in (AutoModelForCausalLM, AutoModelForImageTextToText) if c is not None]

        if bnb_cfg is not None:
            for loader in loaders:
                for extra in ({"attn_implementation": "sdpa"}, {}):
                    try:
                        return loader.from_pretrained(
                            model_id,
                            device_map="auto",
                            trust_remote_code=not self.is_multimodal,
                            quantization_config=bnb_cfg,
                            **extra,
                        )
                    except Exception as e:
                        print(f"[S2-LOAD-TRY-NF4] {loader.__name__} {extra}: {type(e).__name__}: {str(e)[:160]}", flush=True)
            print(f"[S2-LOAD-FALLBACK] NF4 failed on {model_id}; falling back to bfloat16!", flush=True)
            self.precision_actual = "bfloat16_fallback"

        last_err = None
        for loader in loaders:
            for extra in ({"attn_implementation": "sdpa"}, {}):
                try:
                    return loader.from_pretrained(
                        model_id,
                        device_map="auto",
                        torch_dtype=torch.bfloat16,
                        trust_remote_code=not self.is_multimodal,
                        **extra,
                    )
                except Exception as e:
                    last_err = e
                    print(f"[S2-LOAD-TRY-BF16] {loader.__name__} {extra}: {type(e).__name__}: {str(e)[:160]}", flush=True)
        raise last_err

    def build_prompt(self, email_text: str) -> str:
        body = cap_email_for_llm(email_text, max_chars=MAX_EMAIL_CHARS)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT_BASELINE},
            *FEW_SHOT_MESSAGES,
            {"role": "user", "content": f"<email_content>\n{body}\n</email_content>"},
        ]
        # Prefer tokenizer for Ministral-3 (clean text string), processor for Gemma-4
        holders = [self.processor, self.tokenizer] if self.is_gemma4 else [self.tokenizer, self.processor]
        holders = [h for h in holders if h is not None and hasattr(h, "apply_chat_template")]
        for holder in holders:
            for msg_variant in (
                messages,
                [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in messages],
            ):
                for extra in ({"enable_thinking": False, "preserve_thinking": False}, {"enable_thinking": False}, {}):
                    try:
                        out = holder.apply_chat_template(
                            msg_variant, tokenize=False, add_generation_prompt=True, **extra
                        )
                        if isinstance(out, str) and len(out) > 20:
                            return out
                    except Exception:
                        continue
        raise RuntimeError(f"apply_chat_template failed for {self.model_id}")

    def _extract_verdict_logit(self, gen_ids_row, scores_tuple, batch_pos: int) -> tuple[float, int]:
        pieces = [self.tokenizer.decode([int(tid)], skip_special_tokens=False) for tid in gen_ids_row]
        full_s = "".join(pieces)
        m = VERDICT_KEY_RE.search(full_s)
        if m is not None:
            target_char = m.end()
            cur = 0
            for step_idx, piece in enumerate(pieces):
                nxt = cur + len(piece)
                if step_idx < len(scores_tuple) and cur <= target_char < nxt:
                    sc = scores_tuple[step_idx][batch_pos].float()
                    if piece.startswith('"') and self.id_q_phish != self.id_q_non:
                        diff = float(sc[self.id_q_phish] - sc[self.id_q_non])
                    else:
                        diff = float(sc[self.id_phish] - sc[self.id_non])
                    if math.isfinite(diff):
                        return float(np.clip(diff, -20.0, 20.0)), 1
                cur = nxt
        return float("nan"), 0

    @torch.inference_mode()
    def score_texts(self, texts: list[str], desc: str = "S2", batch_override: int | None = None) -> tuple[list[dict], list[float]]:
        n = len(texts)
        if n == 0:
            return [], []
        bs = int(batch_override or self.batch_size)
        prompts = [self.build_prompt(t) for t in texts]
        order = list(range(n)) if bs == 1 else sorted(range(n), key=lambda i: len(prompts[i]))
        out_list = [None] * n
        per_call_ms: list[float] = []
        t_all = time.time()
        n_valid, n_fb = 0, 0

        bos = self.tokenizer.bos_token or ""
        add_spec = not (self.is_multimodal or (bos and prompts[0].startswith(bos)))

        for b0 in range(0, n, bs):
            b_idx = order[b0 : b0 + bs]
            b_prompts = [prompts[i] for i in b_idx]
            torch.cuda.synchronize()
            t_b = time.perf_counter()
            try:
                enc = self.tokenizer(
                    b_prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=MAX_PROMPT_TOKENS,
                    add_special_tokens=add_spec,
                ).to(self.model.device)
                # Drop token_type_ids if present and unsupported by Mistral3/Qwen
                if "token_type_ids" in enc and not self.is_gemma4:
                    enc.pop("token_type_ids", None)
                gen = self.model.generate(
                    **enc,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    use_cache=True,
                    return_dict_in_generate=True,
                    output_scores=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
                torch.cuda.synchronize()
                elapsed_ms = 1000.0 * (time.perf_counter() - t_b)
                b_ms = elapsed_ms / len(b_idx)
                per_call_ms.append(elapsed_ms)

                in_len = enc["input_ids"].shape[1]
                for j, orig_i in enumerate(b_idx):
                    gen_ids = gen.sequences[j, in_len:]
                    gen_txt = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
                    r = parse_llm_json(gen_txt)
                    ldiff, hit = self._extract_verdict_logit(gen_ids, gen.scores, j)
                    is_refusal = int(
                        any(
                            k in gen_txt.lower()
                            for k in ("i cannot assist", "i can't assist", "as an ai, i cannot", "i'm sorry, i cannot")
                        )
                    )
                    valid = (r["json_ok"] == 1) and (hit == 1) and math.isfinite(ldiff) and (is_refusal == 0)
                    reason = "ok" if valid else ("refusal" if is_refusal else ("json_error" if r["json_ok"] == 0 else "logit_miss"))
                    if valid:
                        n_valid += 1
                    else:
                        n_fb += 1
                    out_list[orig_i] = {
                        "llm_ran": 1,
                        "llm_json_ok": int(r["json_ok"]),
                        "llm_logit_hit": int(hit),
                        "llm_logit_diff": float(ldiff) if math.isfinite(ldiff) else float("nan"),
                        "llm_prob_verb_raw": float(r["prob_verb"]),
                        "llm_verdict": r["verdict"],
                        "llm_spans_json": json.dumps(r["evidence_spans"], ensure_ascii=False),
                        "llm_refusal": is_refusal,
                        "llm_valid": int(valid),
                        "llm_status": reason,
                        "llm_ms": round(b_ms, 2),
                        "model_id": self.model_id,
                        "precision": self.precision_actual,
                        "prompt_sha256": PROMPT_BASELINE_SHA,
                        "input_text_sha256": sha256_str(texts[orig_i]),
                    }
            except Exception as e:
                err_s = f"{type(e).__name__}: {str(e)[:140]}"
                print(f"[{desc}-BATCH-ERR] {err_s}", flush=True)
                for orig_i in b_idx:
                    n_fb += 1
                    out_list[orig_i] = {
                        "llm_ran": 1,
                        "llm_json_ok": 0,
                        "llm_logit_hit": 0,
                        "llm_logit_diff": float("nan"),
                        "llm_prob_verb_raw": float("nan"),
                        "llm_verdict": "error",
                        "llm_spans_json": "[]",
                        "llm_refusal": 0,
                        "llm_valid": 0,
                        "llm_status": "runtime_error",
                        "llm_ms": 0.0,
                        "model_id": self.model_id,
                        "precision": self.precision_actual,
                        "prompt_sha256": PROMPT_BASELINE_SHA,
                        "input_text_sha256": sha256_str(texts[orig_i]),
                    }
            if ((b0 // bs) + 1) % 8 == 0 or (b0 + bs >= n):
                el = time.time() - t_all
                print(
                    f"  [{desc}] {min(b0 + bs, n)}/{n} | valid={n_valid} fb={n_fb} | "
                    f"{el:.1f}s ({el/max(min(b0+bs, n), 1):.2f}s/email)",
                    flush=True,
                )
        return out_list, per_call_ms


def run_queue(model_id: str, queue_df: pd.DataFrame, out_parquet: Path, bs: int, desc: str, lat50_df: pd.DataFrame | None = None):
    print(f"\n================ [{desc}] {model_id} (n={len(queue_df)}, bs={bs}) ================", flush=True)
    runner = UnifiedStage2RunnerR6(model_id, batch_size=bs, prefer_4bit=True)

    # 2-email smoke test first!
    smoke_texts = queue_df["text_canonical"].astype(str).iloc[:2].tolist()
    smoke_res, _ = runner.score_texts(smoke_texts, desc=f"{desc}_SMOKE", batch_override=2)
    print(f"[SMOKE-RESULT {desc}] {[(r['llm_valid'], r['llm_status'], r['llm_verdict'], round(r['llm_logit_diff'], 3) if math.isfinite(r['llm_logit_diff']) else None) for r in smoke_res]}", flush=True)

    res_list, _ = runner.score_texts(queue_df["text_canonical"].astype(str).tolist(), desc=desc)
    res_df = pd.DataFrame(res_list)
    merged = pd.concat([queue_df[["dataset_tag", "row_id"]].reset_index(drop=True), res_df], axis=1)
    merged.to_parquet(out_parquet, index=False)
    n_ok = int(merged["llm_valid"].sum())
    print(f"[SAVED] {out_parquet.name} | rows={len(merged)} | valid={n_ok}/{len(merged)} ({100*n_ok/max(len(merged),1):.2f}%)", flush=True)

    lat_summary = None
    if lat50_df is not None and len(lat50_df) > 0:
        print(f"[{desc}] Running 50-email batch=1 cuda.synchronize() latency benchmark...", flush=True)
        # 2 warmup calls
        _, _ = runner.score_texts(lat50_df["text_canonical"].astype(str).iloc[:2].tolist(), desc=f"{desc}_WARMUP", batch_override=1)
        _, ms_list = runner.score_texts(lat50_df["text_canonical"].astype(str).tolist(), desc=f"{desc}_LAT50_B1", batch_override=1)
        lat_summary = {
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "model_id": model_id,
            "precision": runner.precision_actual,
            "batch_size": 1,
            "latency": summarize_ms(ms_list),
            "raw_ms": [round(float(x), 3) for x in ms_list],
        }
        (OUT_DIR / "round6_ministral_latency_b1.json").write_text(json.dumps(lat_summary, indent=2), encoding="utf-8")
        print(f"[LAT50 {desc}] {lat_summary['latency']}", flush=True)

    del runner
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "model_id": model_id,
        "rows": int(len(merged)),
        "valid": n_ok,
        "valid_rate": round(100.0 * n_ok / max(len(merged), 1), 3),
        "out_file": out_parquet.name,
        "latency_b1": lat_summary["latency"] if lat_summary else None,
    }


def main():
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0.0
    print(f"[R6-WORKER] GPU={gpu_name} ({vram_gb:.1f} GB) | prompt_sha={PROMPT_BASELINE_SHA[:16]}...", flush=True)

    is_a100 = "a100" in gpu_name.lower() or vram_gb >= 35.0
    bs_m = 16 if is_a100 else 10
    bs_q = 16 if is_a100 else 10
    bs_g = 12 if is_a100 else 8

    df_m = pd.read_parquet(IN_DIR / "r6_queue_ministral_full.parquet")
    df_q = pd.read_parquet(IN_DIR / "r6_queue_qwen_delta.parquet")
    df_g = pd.read_parquet(IN_DIR / "r6_queue_gemma_delta.parquet")
    lat50 = pd.read_parquet(IN_DIR / "r6_latency50_open.parquet")

    summary = {
        "schema_version": "round6_colab_summary_v1",
        "gpu_name": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "prompt_sha256": PROMPT_BASELINE_SHA,
        "models": {},
    }

    skip = {s.strip().lower() for s in os.environ.get("R6_SKIP_MODELS", "").split(",") if s.strip()}
    print(f"[R6-WORKER] skip_models={sorted(skip)}", flush=True)

    if "ministral" not in skip:
        summary["models"]["ministral3_8b"] = run_queue(
            MINISTRAL_MODEL_ID, df_m, OUT_DIR / "ministral3_8b_r6_preds.parquet", bs=bs_m, desc="MINISTRAL3_8B", lat50_df=lat50
        )
    if "qwen" not in skip:
        summary["models"]["qwen35_9b_delta"] = run_queue(
            QWEN_MODEL_ID, df_q, OUT_DIR / "qwen35_9b_r6_delta_preds.parquet", bs=bs_q, desc="QWEN35_9B_DELTA"
        )
    if "gemma" not in skip:
        summary["models"]["gemma4_12b_delta"] = run_queue(
            GEMMA_MODEL_ID, df_g, OUT_DIR / "gemma4_12b_r6_delta_preds.parquet", bs=bs_g, desc="GEMMA4_12B_DELTA"
        )

    summary["elapsed_sec"] = round(time.time() - T_START, 1)
    (OUT_DIR / "round6_colab_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== [R6-WORKER DONE] elapsed={summary['elapsed_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
