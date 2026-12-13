import gc
import json
import math
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

BACKBONE = "xlm-roberta-base"
HEAD_TOKENS = 256
TAIL_TOKENS = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_FP16 = DEVICE.type == "cuda"

CKPT_PATH = Path(os.environ.get("C1_CKPT_PATH", "/content/c1_track_a_best.pt"))
TEST_PQ = Path(os.environ.get("C1_TEST_PQ", "/content/c1_track_a_test_preds_for_c2.parquet"))
UNSEEN_PQ = Path(os.environ.get("C1_UNSEEN_PQ", "/content/v2_5_out/processed_q1/stress_tests/unseen_8llm_ham_fpr_audit.parquet"))
OUT_DIR = Path(os.environ.get("C2C3_OUT_DIR", "/content/c2_c3_final_outputs"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

_WORD_RE = re.compile(r"[a-zA-Z]{2,}")
_CTA_URG = re.compile(r"\b(?:urgent|immediately|action required|within \d+ hours?|suspend(?:ed)?|lock(?:ed)?|expir(?:e|es|ing|ed)|final notice|deadline|asap|right away|deactivat(?:e|ed|ion)|warning|alert)\b", re.I)
_CTA_CRED = re.compile(r"\b(?:verify|confirm|validate|login|log in|sign in|password|passcode|credential|mfa|2fa|sso|authenticate|reauthenticate|security check|account access|unlock|reactivate|update your account)\b", re.I)
_CTA_FIN = re.compile(r"\b(?:invoice|payment|wire|remittance|bank|billing|refund|transaction|transfer|beneficiary|routing|payroll|tax|w-2|credit card|debit|overdue|purchase order|po-|million|funds|deposit)\b", re.I)
_CTA_ATT = re.compile(r"\b(?:attach(?:ed|ment)|see attached|open the file|download|document|pdf|docx|xlsx|zip|reply(?:ing)? (?:to this|directly|with)|respond|call me|contact us|reach out|confirm receipt)\b", re.I)
_PRO_2 = re.compile(r"\b(?:you|your|yours|yourself)\b", re.I)
_PRO_1 = re.compile(r"\b(?:we|our|ours|us|ourselves)\b", re.I)
_CURR = re.compile(r"[$€£¥]|\b(?:usd|eur|gbp)\b", re.I)
_STRIP_SPEC = re.compile(r"<(?:URL|ENT|YEAR|EMAIL)>")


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
    return np.array([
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
    ], dtype=np.float32)


class AttentionPool(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_size, max(hidden_size // 2, 16)),
            nn.Tanh(),
            nn.Linear(max(hidden_size // 2, 16), 1),
        )

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        scores = self.attn(hidden_states).squeeze(-1)
        scores = scores.masked_fill(attention_mask == 0, -1e4)
        weights = torch.softmax(scores.float(), dim=-1).to(hidden_states.dtype)
        return torch.sum(hidden_states * weights.unsqueeze(-1), dim=1)


class InvariantDualViewPhishNet(nn.Module):
    def __init__(self, backbone_name: str, vocab_size: int, num_features: int = 16, num_classes: int = 2, dropout: float = 0.2):
        super().__init__()
        self.use_tabular = True
        self.num_classes = num_classes
        self.config = AutoConfig.from_pretrained(backbone_name)
        self.encoder = AutoModel.from_config(self.config)
        self.encoder.resize_token_embeddings(vocab_size)
        h_dim = self.config.hidden_size
        self.pool = AttentionPool(h_dim)
        self.tab_net = nn.Sequential(
            nn.Linear(num_features, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(64, 64), nn.LayerNorm(64), nn.GELU(),
        )
        self.gate = nn.Linear(h_dim + 64, 64)
        fused_dim = h_dim + 64
        self.proj = nn.Sequential(nn.Linear(fused_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout))
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, x_num: torch.Tensor):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        h_txt = self.pool(out.last_hidden_state, attention_mask)
        h_tab = self.tab_net(x_num)
        g = torch.sigmoid(self.gate(torch.cat([h_txt, h_tab], dim=-1)))
        h_fused = torch.cat([h_txt, g * h_tab], dim=-1)
        h_proj = self.proj(h_fused)
        return self.classifier(h_proj), F.normalize(h_proj.float(), dim=-1)


print(f"[TIER1-XAI] Loading C1 checkpoint {CKPT_PATH} on {DEVICE}...", flush=True)
ck = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
TEMP = float(ck["temperature"])
THR_INFO = ck["threshold_info"]
THR_MARGIN = float(THR_INFO["thr_margin_empirical"])
THR_PROB = float(THR_INFO["thr_prob_empirical"])
SCALER_MEAN = np.asarray(ck["scaler_mean"], dtype=np.float64)
SCALER_SCALE = np.where(np.asarray(ck["scaler_scale"], dtype=np.float64) == 0, 1.0, np.asarray(ck["scaler_scale"], dtype=np.float64))

tokenizer = AutoTokenizer.from_pretrained(BACKBONE)
extra_toks = list(ck.get("special_tokens", ["<URL>", "<ENT>"]))
tokenizer.add_special_tokens({"additional_special_tokens": extra_toks})
assert len(tokenizer) == int(ck["vocab_size"]), f"Vocab mismatch: {len(tokenizer)} vs {ck['vocab_size']}"
CLS_ID, SEP_ID, PAD_ID = tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id

model = InvariantDualViewPhishNet(BACKBONE, int(ck["vocab_size"]), num_features=len(SCALER_MEAN), num_classes=2)
model.load_state_dict(ck["state_dict"], strict=True)
model.to(DEVICE).eval()
print(f"[TIER1-XAI] Loaded strict=True | T={TEMP:.4f} | thr_prob={THR_PROB:.4f} | VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)


def encode_head_tail(text: str) -> list[int]:
    ids = tokenizer.encode(str(text or ""), add_special_tokens=False)
    max_body = HEAD_TOKENS + TAIL_TOKENS - 2
    if len(ids) > max_body:
        ids = ids[:HEAD_TOKENS - 1] + ids[-(TAIL_TOKENS - 1):]
    return [CLS_ID] + ids + [SEP_ID]


@torch.no_grad()
def predict_texts_c1(texts: list[str], batch_size: int = 64) -> tuple[np.ndarray, np.ndarray]:
    n = len(texts)
    logits_all = np.zeros((n, 2), dtype=np.float32)
    for i in range(0, n, batch_size):
        chunk = texts[i:i + batch_size]
        ids_list = [encode_head_tail(t) for t in chunk]
        max_l = max(len(x) for x in ids_list)
        inp = torch.full((len(chunk), max_l), PAD_ID, dtype=torch.long)
        mask = torch.zeros((len(chunk), max_l), dtype=torch.long)
        for j, x in enumerate(ids_list):
            inp[j, :len(x)] = torch.tensor(x, dtype=torch.long)
            mask[j, :len(x)] = 1
        raw_f = np.stack([extract_16_features_vec(t) for t in chunk], axis=0)
        x_num = np.clip((raw_f.astype(np.float64) - SCALER_MEAN) / SCALER_SCALE, -10.0, 10.0).astype(np.float32)
        with torch.amp.autocast("cuda", enabled=USE_FP16):
            z, _ = model(inp.to(DEVICE), mask.to(DEVICE), torch.tensor(x_num, device=DEVICE))
        logits_all[i:i + len(chunk)] = z.float().cpu().numpy()
    probs = F.softmax(torch.tensor(logits_all, dtype=torch.float64) / TEMP, dim=-1).numpy()[:, 1].astype(np.float32)
    return logits_all, probs


# 1. Parity verification against saved C1 test parquet
df_te = pd.read_parquet(TEST_PQ)
_, p_chk = predict_texts_c1(df_te["text_canonical"].head(64).tolist(), batch_size=64)
max_parity_diff = float(np.max(np.abs(p_chk - df_te["prob_phish_cal"].head(64).to_numpy())))
print(f"[PARITY CHECK] max |p_live - p_parquet| on 64 test rows = {max_parity_diff:.6f}", flush=True)
assert max_parity_diff < 5e-3, f"Parity mismatch too large: {max_parity_diff}"


# 2. Task 1A — Real Tier-1 XLM-RoBERTa Extractive Span-Occlusion XAI (n=400 test emails)
def split_email_into_spans(text: str, max_spans: int = 16) -> list[str]:
    s = str(text or "").strip()
    if not s:
        return []
    # Keep Subject | Body structure intact while splitting clauses cleanly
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
                    sub = " ".join(words[k:k + 12]).strip()
                    if sub:
                        parts.append(sub)
    # Merge tiny 1-word fragments with neighbors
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


rng = np.random.default_rng(SEED)
# Stratified 400 test emails: 200 predicted phishing (incl. 60 naturally_urlless) + 200 predicted benign
ph_ul = df_te[(df_te["pred"] == 1) & (df_te["url_status_4way"] == "naturally_urlless")]
ph_other = df_te[(df_te["pred"] == 1) & (df_te["url_status_4way"] != "naturally_urlless")]
ben_pool = df_te[df_te["pred"] == 0]

s_ph_ul = ph_ul.sample(n=min(60, len(ph_ul)), random_state=SEED)
s_ph_oth = ph_other.sample(n=min(200 - len(s_ph_ul), len(ph_other)), random_state=SEED)
s_ben = ben_pool.sample(n=min(200, len(ben_pool)), random_state=SEED)
df_xai = pd.concat([s_ph_ul, s_ph_oth, s_ben], ignore_index=True)

print(f"\n=== [TASK 1A] Running Real Tier-1 XLM-R Span-Occlusion XAI on n={len(df_xai)} test emails ===", flush=True)
t0_xai = time.time()
records = []
py_rng = random.Random(SEED)

for idx_r, row in df_xai.iterrows():
    txt = str(row["text_canonical"])
    spans = split_email_into_spans(txt, max_spans=16)
    if len(spans) < 3:
        continue
    t_one = time.time()
    # Batch: [full_rejoined] + [without span_i for i in spans]
    base_txt = " ".join(spans)
    loo_texts = [base_txt] + [rebuild_without_indices(spans, {j}) for j in range(len(spans))]
    _, probs_loo = predict_texts_c1(loo_texts, batch_size=32)

    p_orig_phish = float(probs_loo[0])
    y_hat = 1 if p_orig_phish >= 0.5 else 0
    p_yhat_orig = p_orig_phish if y_hat == 1 else (1.0 - p_orig_phish)
    p_yhat_loo = probs_loo[1:] if y_hat == 1 else (1.0 - probs_loo[1:])

    # Importance = drop in predicted-class probability when removing span j
    drops = p_yhat_orig - p_yhat_loo
    k_top = min(3, max(1, len(spans) // 3))
    top_idx = [int(x) for x in np.argsort(-drops)[:k_top]]
    top_set = set(top_idx)

    # Random control: sample k_top random spans NOT identical to top_set (matched count)
    other_indices = [j for j in range(len(spans)) if j not in top_set]
    if len(other_indices) >= k_top:
        rand_set = set(py_rng.sample(other_indices, k_top))
    else:
        rand_set = set(py_rng.sample(range(len(spans)), k_top))

    txt_wo_top = rebuild_without_indices(spans, top_set)
    txt_wo_rand = rebuild_without_indices(spans, rand_set)
    txt_only_top = " ".join(spans[j] for j in sorted(top_idx))

    _, probs_cf = predict_texts_c1([txt_wo_top, txt_wo_rand, txt_only_top], batch_size=8)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    one_ms = 1000.0 * (time.time() - t_one)

    p_wo_top = float(probs_cf[0]) if y_hat == 1 else (1.0 - float(probs_cf[0]))
    p_wo_rand = float(probs_cf[1]) if y_hat == 1 else (1.0 - float(probs_cf[1]))
    p_only_top = float(probs_cf[2]) if y_hat == 1 else (1.0 - float(probs_cf[2]))

    records.append({
        "row_id": int(row["row_id"]),
        "cluster_group_id": str(row["cluster_group_id"]),
        "label": int(row["label"]),
        "y_hat": int(y_hat),
        "is_truly_url_less": int(row["is_truly_url_less"]),
        "sub_corpus": str(row["sub_corpus"]),
        "n_spans": len(spans),
        "k_top": k_top,
        "p_yhat_orig": p_yhat_orig,
        "comp_top": p_yhat_orig - p_wo_top,
        "comp_rand": p_yhat_orig - p_wo_rand,
        "suff_top": p_yhat_orig - p_only_top,
        "flip_top": int(p_wo_top < 0.5),
        "flip_rand": int(p_wo_rand < 0.5),
        "xai_ms": one_ms,
        "top_spans": [spans[j] for j in top_idx],
    })
    if len(records) % 80 == 0:
        print(f"  [TIER1-XAI] {len(records)}/{len(df_xai)} | avg={np.mean([r['xai_ms'] for r in records]):.1f} ms/email", flush=True)

df_rec = pd.DataFrame(records)


def summarize_xai_slice(sub: pd.DataFrame) -> dict:
    diff = (sub["comp_top"] - sub["comp_rand"]).to_numpy()
    cl = sub["cluster_group_id"].to_numpy()
    uniq = np.unique(cl)
    cmap = {c: np.where(cl == c)[0] for c in uniq}
    rb = np.random.default_rng(SEED)
    boot = [float(np.mean(diff[np.concatenate([cmap[c] for c in rb.choice(uniq, size=len(uniq), replace=True)])])) for _ in range(1000)]
    return {
        "n_emails": int(len(sub)),
        "n_clusters": int(len(uniq)),
        "comprehensiveness_top": round(float(sub["comp_top"].mean()), 4),
        "comprehensiveness_rand": round(float(sub["comp_rand"].mean()), 4),
        "causal_gain_comp": round(float(diff.mean()), 4),
        "causal_gain_ci95_cluster_boot": [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)],
        "comp_ratio_vs_rand": round(float(sub["comp_top"].mean() / max(sub["comp_rand"].mean(), 1e-6)), 2),
        "sufficiency_top": round(float(sub["suff_top"].mean()), 4),
        "flip_rate_top": round(float(sub["flip_top"].mean()), 4),
        "flip_rate_rand": round(float(sub["flip_rand"].mean()), 4),
        "avg_xai_ms_per_email": round(float(sub["xai_ms"].mean()), 2),
        "p95_xai_ms_per_email": round(float(np.percentile(sub["xai_ms"], 95)), 2),
    }


tier1_out = {
    "stage1_model": "C1.2.1 M3_Full_C1_Invariant (XLM-RoBERTa-base + 16-tab)",
    "method": "Batched Span-Occlusion Extractive Top-k (k<=3) with exact 16-feature recomputation",
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    "parity_max_abs_diff": round(max_parity_diff, 6),
    "all_evaluated": summarize_xai_slice(df_rec),
    "predicted_phishing_only": summarize_xai_slice(df_rec[df_rec["y_hat"] == 1]),
    "predicted_benign_only": summarize_xai_slice(df_rec[df_rec["y_hat"] == 0]),
    "urlless_phishing_only": summarize_xai_slice(df_rec[(df_rec["y_hat"] == 1) & (df_rec["is_truly_url_less"] == 1)]),
    "sample_explanations": df_rec[df_rec["y_hat"] == 1].sort_values("comp_top", ascending=False).head(5)[
        ["row_id", "sub_corpus", "is_truly_url_less", "p_yhat_orig", "comp_top", "comp_rand", "suff_top", "flip_top", "top_spans"]
    ].to_dict(orient="records"),
    "elapsed_sec": round(time.time() - t0_xai, 1),
}
(OUT_DIR / "c3_tier1_xlmr_xai_results.json").write_text(json.dumps(tier1_out, indent=2, ensure_ascii=False), encoding="utf-8")
print("[TASK 1A DONE]", json.dumps({k: tier1_out[k] for k in ["all_evaluated", "predicted_phishing_only", "urlless_phishing_only"]}, indent=2), flush=True)


# 3. Task 1B — Score ALL 11,202 unseen_8llm_ham_fpr.parquet with real C1 checkpoint for C2 rescue audit!
if UNSEEN_PQ.exists():
    print(f"\n=== [TASK 1B] Scoring {UNSEEN_PQ} with real C1 checkpoint ===", flush=True)
    t_u = time.time()
    df_u = pd.read_parquet(UNSEEN_PQ)
    z_u, p_u = predict_texts_c1(df_u["text_canonical"].fillna("").tolist(), batch_size=64)
    p_clip = np.clip(p_u.astype(np.float64), 1e-7, 1.0 - 1e-7)
    ent_u = (-(p_clip * np.log(p_clip) + (1.0 - p_clip) * np.log(1.0 - p_clip))).astype(np.float32)
    margin_u = ((z_u[:, 1].astype(np.float64) - z_u[:, 0].astype(np.float64)) / TEMP)
    out_u = pd.DataFrame({
        "row_id": df_u["row_id"].astype(np.int64),
        "cluster_group_id": df_u["cluster_group_id"].astype(str),
        "dataset": df_u["dataset"].astype(str),
        "source": df_u["source"].astype(str),
        "sub_corpus": "unseen_8llm_ham_ood",
        "label": df_u["label"].astype(np.int64),
        "url_status_4way": df_u["url_status_4way"].astype(str),
        "is_truly_url_less": (df_u["url_status_4way"] == "naturally_urlless").astype(np.int64),
        "text_canonical": df_u["text_canonical"].astype(str),
        "text_url_dropped": df_u["text_url_dropped"].astype(str),
        "logit_0": z_u[:, 0].astype(np.float32),
        "logit_1": z_u[:, 1].astype(np.float32),
        "prob_phish_cal": p_u.astype(np.float32),
        "entropy": ent_u,
        "pred": (p_u >= 0.5).astype(np.int64),
        "pred_val_fpr1pct": (margin_u > THR_MARGIN).astype(np.int64),
        "thr_val_fpr1pct": np.full(len(df_u), THR_PROB, dtype=np.float32),
    })
    out_u.to_parquet("/content/c1_unseen_8llm_ham_preds.parquet", index=False)
    print(
        f"[TASK 1B DONE] n={len(out_u):,} in {time.time()-t_u:.1f}s | "
        f"C1 fpr@05={100*out_u['pred'].mean():.2f}% ({out_u['pred'].sum()}) | "
        f"C1 fpr@val_fpr1={100*out_u['pred_val_fpr1pct'].mean():.2f}% ({out_u['pred_val_fpr1pct'].sum()})",
        flush=True,
    )

del model
if torch.cuda.is_available():
    torch.cuda.empty_cache()
gc.collect()
print("=== TIER1_XAI_AND_UNSEEN_SCORING_COMPLETE ===", flush=True)
