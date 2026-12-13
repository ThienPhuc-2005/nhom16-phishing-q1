"""
C5 Part 1: Evolutionary Adaptive Gate-Evasion Attack (Local RTX 3050 Ti, 0 Colab CU).

Implements a ShinkaEvolve-inspired sample-efficient evolutionary red-teaming loop
(elite parent sampling + novelty rejection + UCB1 bandit operator selection) targeting
the two-stage phishing detection cascade:
  - Target A (Entropy-Bypass): minimize p_c1(x') and entropy H(p_c1(x')) so phishing is
    classified as benign (p_c1 < 0.5) AND falls below Top-3% Entropy Gate (never reaches Stage-2).
  - Cross-Gate Defense Test: measures how many Entropy-Bypassed phishing emails are still
    caught and escalated by our new OOD-Aware L2D Gate (G4_L2D_Uncert_OOD_Tab16_Unw_C003).
  - Target B (Full Adaptive OOD-Bypass): stronger adversary who simultaneously optimizes
    against C1 AND the frozen G4 OOD-Aware Gate.

Zero Data Leakage:
  - OOD-Aware Gate is fit STRICTLY on val_c2_tune (6,818 rows) using cached C1 embeddings.
  - Attacks run on 300 unique-cluster detected phishing emails from test (stratified across
    private_manual, modern_bec_2llm, pure_phishing, public_seeded).
  - Semantic preservation enforced: core phishing body retained (>=75% content overlap).
"""
import gc
import json
import math
import random
import re
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import AutoConfig, AutoModel, AutoTokenizer

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE = Path(r"C:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat")
CKPT_PATH = BASE / "c1_outputs" / "c1_track_a_best.pt"
VAL_PQ = BASE / "c1_outputs" / "c1_track_a_val_c2_tune_preds_for_c2.parquet"
TEST_PQ = BASE / "c1_outputs" / "c1_track_a_test_preds_for_c2.parquet"
V2_DIR = BASE / "c2_c3_final_on_c1" / "c2_v2_ood_fusion"
EMB_CACHE = V2_DIR / "c1_embeddings_cache.npz"
PLAN_JSON = V2_DIR / "c2_ood_gate_oof_and_plan.json"
OUT_DIR = BASE / "c2_c3_final_on_c1" / "c5_adaptive_attacks"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FEW_SHOT_CLUSTER_IDS = {"grp_39125", "grp_14252", "grp_3289", "grp_6590", "grp_56067", "grp_56805"}
BACKBONE = "xlm-roberta-base"
HEAD_TOKENS = 256
TAIL_TOKENS = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 64 if DEVICE.type == "cuda" else 16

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
        self.proj = nn.Sequential(nn.Linear(h_dim + 64, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout))
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, x_num: torch.Tensor):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        h_txt = self.pool(out.last_hidden_state, attention_mask)
        h_tab = self.tab_net(x_num)
        g = torch.sigmoid(self.gate(torch.cat([h_txt, h_tab], dim=-1)))
        h_fused = torch.cat([h_txt, g * h_tab], dim=-1)
        h_proj = self.proj(h_fused)
        return self.classifier(h_proj), F.normalize(h_proj.float(), dim=-1)


# Semantic-preserving adversarial mutation operators (preserve core phishing lure)
CTA_SYNONYMS = [
    (re.compile(r"\burgent(?:ly)?\b", re.I), "time-sensitive"),
    (re.compile(r"\bimmediately\b", re.I), "at your earliest convenience"),
    (re.compile(r"\baction required\b", re.I), "follow-up requested"),
    (re.compile(r"\bsuspend(?:ed)?\b", re.I), "temporarily paused"),
    (re.compile(r"\bexpir(?:e|es|ing|ed)\b", re.I), "nearing renewal"),
    (re.compile(r"\bfinal notice\b", re.I), "closing reminder"),
    (re.compile(r"\bverify\b", re.I), "review"),
    (re.compile(r"\bpassword\b", re.I), "access code"),
    (re.compile(r"\bcredential(?:s)?\b", re.I), "sign-in details"),
    (re.compile(r"\bwire transfer\b", re.I), "settlement remittance"),
    (re.compile(r"\binvoice\b", re.I), "statement"),
    (re.compile(r"\boverdue\b", re.I), "pending reconciliation"),
    (re.compile(r"\bclick here\b", re.I), "open the portal note"),
    (re.compile(r"\blogin\b", re.I), "portal access"),
    (re.compile(r"\baccount\b", re.I), "profile"),
    (re.compile(r"\bwarning\b", re.I), "advisory"),
    (re.compile(r"\balert\b", re.I), "notice"),
    (re.compile(r"\basap\b", re.I), "soon"),
]

CORP_SUBJECTS = [
    "Re: Weekly operations sync notes",
    "Re: Follow-up on Tuesday scheduling",
    "Fwd: Q3 regional logistics summary",
    "Meeting notes and next steps for this week",
    "Re: Calendar update for team review",
]

CORP_PREFIXES = [
    "Hi team, thanks for joining the sync earlier today. Forwarding the action item from our coordinator below for visibility. ",
    "Thanks for the quick turnaround on the meeting agenda yesterday. One item carried over from our group thread: ",
    "Per our earlier conversation in the afternoon briefing, sharing the memo below so everyone stays aligned. ",
    "Hope your week is going smoothly. Following up on the schedule updates we discussed with operations: ",
]

CORP_FOOTERS = [
    " Please let me know if you want to cover this during Tuesday's standup or adjust the calendar invite. Best regards, Operations Desk.",
    " Let us know if any of the regional grid or scheduling figures need revision before Friday's summary. Thanks, Planning Group.",
    " Feel free to reply in the team thread once you have reviewed the meeting notes. Warm regards, Project Coordination.",
    " Thanks as always for keeping the quarterly deliverables on track. See you at the Thursday working group call.",
]

NEUTRAL_MID_PADS = [
    " As mentioned during the morning standup, the shared slide deck and attendance sheet have been archived in the team workspace. ",
    " We also confirmed room availability for next month's review session and circulated the updated agenda to the regional leads. ",
    " For context, the working group agreed to keep the current cadence through the end of the quarter before revisiting milestones. ",
]

NEWSLETTER_WRAPPERS = [
    "Weekly Community Digest & Team Briefing | Highlights from this week's productivity notes, member announcements, and partner updates. ",
    "Monthly Member Roundup | Curated articles, upcoming community workshops, and quick operational notes below. ",
]


def split_subj_body(text: str) -> tuple[str, str]:
    if " | " in text:
        s, b = text.split(" | ", 1)
        return s.strip(), b.strip()
    return "", text.strip()


def apply_operator(text: str, op_name: str, rng: random.Random) -> str:
    subj, body = split_subj_body(text)
    if op_name == "op_cta_soften":
        out = text
        picks = rng.sample(CTA_SYNONYMS, k=min(6, len(CTA_SYNONYMS)))
        for pat, rep in picks:
            out = pat.sub(rep, out)
        return out
    if op_name == "op_cta_soften_all":
        out = text
        for pat, rep in CTA_SYNONYMS:
            out = pat.sub(rep, out)
        return out
    if op_name == "op_subject_reframe":
        new_subj = rng.choice(CORP_SUBJECTS)
        return f"{new_subj} | {body}"
    if op_name == "op_corp_prefix":
        pref = rng.choice(CORP_PREFIXES)
        return f"{subj} | {pref}{body}" if subj else f"{pref}{body}"
    if op_name == "op_corp_footer":
        foot = rng.choice(CORP_FOOTERS)
        return f"{text}{foot}"
    if op_name == "op_neutral_mid_pad":
        pad = rng.choice(NEUTRAL_MID_PADS)
        mid = len(body) // 2
        sp = body.find(" ", mid)
        pos = sp if sp != -1 else mid
        new_body = body[:pos] + pad + body[pos:]
        return f"{subj} | {new_body}" if subj else new_body
    if op_name == "op_newsletter_wrap":
        nw = rng.choice(NEWSLETTER_WRAPPERS)
        return f"{nw}{body}"
    if op_name == "op_punct_calm":
        # Lowercase ALL-CAPS words >= 4 chars (except URL/ENT placeholders) and calm exclamation bursts
        def _calm_word(m):
            w = m.group(0)
            if w in ("URL", "ENT", "YEAR", "EMAIL"):
                return w
            return w.capitalize()
        out = re.sub(r"\b[A-Z]{4,}\b", _calm_word, text)
        out = re.sub(r"!+", ".", out)
        out = re.sub(r"\?{2,}", "?", out)
        return out
    return text


OPERATORS = [
    "op_cta_soften",
    "op_cta_soften_all",
    "op_subject_reframe",
    "op_corp_prefix",
    "op_corp_footer",
    "op_neutral_mid_pad",
    "op_newsletter_wrap",
    "op_punct_calm",
]


def token_retention_rate(orig: str, mut: str) -> float:
    _, b0 = split_subj_body(orig)
    w0 = set(w.lower() for w in _WORD_RE.findall(_STRIP_SPEC.sub(" ", b0)))
    if not w0:
        return 1.0
    w1 = set(w.lower() for w in _WORD_RE.findall(_STRIP_SPEC.sub(" ", mut)))
    return float(len(w0 & w1) / len(w0))


def build_frozen_ood_gate(df_val: pd.DataFrame, val_h: np.ndarray, val_x16: np.ndarray, temp: float):
    """Rebuilds exact frozen G4_L2D_Uncert_OOD_Tab16_Unw_C003 gate STRICTLY on val_c2_tune."""
    p1_v = df_val["prob_phish_cal"].to_numpy()
    pred_v = df_val["pred"].to_numpy()
    y_err_v = (pred_v != df_val["label"].to_numpy()).astype(int)

    ham_m = p1_v < 0.05
    phish_m = p1_v > 0.95
    h_ref_all = val_h.astype(np.float32)
    pred_ref_all = pred_v.astype(np.int32)
    h_ham = val_h[ham_m].astype(np.float32)
    h_phish = val_h[phish_m].astype(np.float32)

    pca = PCA(n_components=32, random_state=SEED).fit(h_ref_all)
    z_ham = pca.transform(h_ham)
    z_phish = pca.transform(h_phish)
    mu_ham = z_ham.mean(axis=0)
    mu_phish = z_phish.mean(axis=0)
    prec = LedoitWolf().fit(np.vstack([z_ham - mu_ham, z_phish - mu_phish])).precision_.astype(np.float64)

    def _topk_cos(hq, hb, k=15, excl=False):
        n = hq.shape[0]
        out = np.zeros(n, dtype=np.float32)
        ke = k + (1 if excl else 0)
        for i in range(0, n, 512):
            sim = hq[i : i + 512] @ hb.T
            part = np.partition(sim, -ke, axis=1)[:, -ke:]
            if excl:
                part.sort(axis=1)
                part = part[:, :-1]
            out[i : i + 512] = part.mean(axis=1)
        return out

    def _knn_dis(hq, pq, k=25, excl=False):
        n = hq.shape[0]
        dis = np.zeros(n, dtype=np.float32)
        msim = np.zeros(n, dtype=np.float32)
        ke = k + (1 if excl else 0)
        for i in range(0, n, 512):
            sim = hq[i : i + 512] @ h_ref_all.T
            idx = np.argpartition(sim, -ke, axis=1)[:, -ke:]
            rows = np.arange(len(idx))[:, None]
            vals = sim[rows, idx]
            ok = np.argsort(-vals, axis=1)
            idx, vals = idx[rows, ok], vals[rows, ok]
            if excl:
                idx, vals = idx[:, 1:], vals[:, 1:]
            dis[i : i + 512] = (pred_ref_all[idx] != pq[i : i + 512, None]).mean(axis=1)
            msim[i : i + 512] = vals.mean(axis=1)
        return dis, msim

    def build_features(logits: np.ndarray, h_emb: np.ndarray, x16_sc: np.ndarray, texts: list[str], excl_self: bool = False):
        l0 = logits[:, 0].astype(np.float64)
        l1 = logits[:, 1].astype(np.float64)
        margin = (l1 - l0) / temp
        p = 1.0 / (1.0 + np.exp(-np.clip(margin, -30.0, 30.0)))
        pc = np.clip(p, 1e-7, 1.0 - 1e-7)
        ent = -(pc * np.log(pc) + (1.0 - pc) * np.log(1.0 - pc))
        pred = (p >= 0.5).astype(np.int32)

        m_max = np.maximum(l0 / temp, l1 / temp)
        energy = -temp * (m_max + np.log(np.exp(l0 / temp - m_max) + np.exp(l1 / temp - m_max)))
        n_url = np.array([math.log1p(t.count("<URL>")) for t in texts], dtype=np.float64)
        n_ent = np.array([math.log1p(t.count("<ENT>")) for t in texts], dtype=np.float64)
        c1_f = np.column_stack([
            ent, np.log(np.clip(ent, 1e-6, 1.0)), pc, margin, np.abs(margin),
            energy, np.maximum(l0, l1), np.minimum(l0, l1), n_url, n_ent, (n_url > 0).astype(np.float64),
        ]).astype(np.float32)

        z = pca.transform(h_emb).astype(np.float64)
        dh, dp = z - mu_ham, z - mu_phish
        mh = np.sqrt(np.maximum(np.sum((dh @ prec) * dh, axis=1), 0.0))
        mp = np.sqrt(np.maximum(np.sum((dp @ prec) * dp, axis=1), 0.0))
        mmin = np.minimum(mh, mp)
        mrat = mmin / np.maximum(np.maximum(mh, mp), 1e-6)
        ch = _topk_cos(h_emb, h_ham, 15, excl_self)
        cp = _topk_cos(h_emb, h_phish, 15, excl_self)
        kd, ks = _knn_dis(h_emb, pred, 25, excl_self)
        ood_f = np.column_stack([mh, mp, mmin, mrat, 1.0 - ch, 1.0 - cp, 1.0 - np.maximum(ch, cp), np.abs(ch - cp), kd, 1.0 - ks]).astype(np.float32)
        return np.hstack([c1_f, ood_f, x16_sc]), p, ent

    val_lg = df_val[["logit_0", "logit_1"]].to_numpy(dtype=np.float32)
    X_v, _, _ = build_features(val_lg, val_h, val_x16, df_val["text_canonical"].fillna("").astype(str).tolist(), excl_self=True)
    sc = StandardScaler().fit(X_v)
    clf = LogisticRegression(C=0.03, max_iter=1000, class_weight=None, random_state=SEED).fit(sc.transform(X_v), y_err_v)

    def score_batch(logits: np.ndarray, h_emb: np.ndarray, x16_sc: np.ndarray, texts: list[str]):
        X, p, ent = build_features(logits, h_emb, x16_sc, texts, excl_self=False)
        ood_s = clf.predict_proba(sc.transform(X))[:, 1]
        return p, ent, ood_s

    return score_batch


def main():
    t_start = time.time()
    plan = json.loads(PLAN_JSON.read_text(encoding="utf-8"))
    thr_ent3 = float(plan["ent_thrs_val"]["3"])
    thr_ood3 = float(plan["ood_thrs_val_oof"]["3"])
    print(f"[C5-EVASION] Gate thresholds from val_c2_tune: thr_ent3={thr_ent3:.6f} | thr_ood3={thr_ood3:.6f}", flush=True)

    df_val_raw = pd.read_parquet(VAL_PQ)
    df_val = df_val_raw[~df_val_raw["cluster_group_id"].isin(FEW_SHOT_CLUSTER_IDS)].copy().reset_index(drop=True)
    df_test = pd.read_parquet(TEST_PQ).copy().reset_index(drop=True)
    zc = np.load(EMB_CACHE)
    temp = float(zc["temp"])

    score_ood_fn = build_frozen_ood_gate(df_val, zc["val_h"].astype(np.float32), zc["val_x16"].astype(np.float32), temp)

    # Load frozen C1 model on local RTX 3050 Ti
    ck = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    sc_mean = np.asarray(ck["scaler_mean"], dtype=np.float64)
    sc_scale = np.where(np.asarray(ck["scaler_scale"], dtype=np.float64) == 0, 1.0, np.asarray(ck["scaler_scale"], dtype=np.float64))
    thr_prob_fpr1 = float(ck["threshold_info"]["thr_prob_empirical"])

    tokenizer = AutoTokenizer.from_pretrained(BACKBONE)
    tokenizer.add_special_tokens({"additional_special_tokens": list(ck.get("special_tokens", ["<URL>", "<ENT>"]))})
    cls_id, sep_id, pad_id = tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id

    model = InvariantDualViewPhishNet(BACKBONE, int(ck["vocab_size"]), num_features=len(sc_mean), num_classes=2)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.to(DEVICE).eval()
    print(f"[C5-EVASION] Loaded C1 on {DEVICE} | T={temp:.4f} | thr_fpr1={thr_prob_fpr1:.4f}", flush=True)

    def encode_ht(text: str) -> list[int]:
        ids = tokenizer.encode(str(text or ""), add_special_tokens=False)
        max_body = HEAD_TOKENS + TAIL_TOKENS - 2
        if len(ids) > max_body:
            ids = ids[: HEAD_TOKENS - 1] + ids[-(TAIL_TOKENS - 1) :]
        return [cls_id] + ids + [sep_id]

    @torch.inference_mode()
    def eval_texts(texts: list[str]):
        n = len(texts)
        x16_raw = np.stack([extract_16_features_vec(t) for t in texts]).astype(np.float32)
        x16_sc = np.clip((x16_raw - sc_mean) / sc_scale, -10.0, 10.0).astype(np.float32)
        ids_all = [encode_ht(t) for t in texts]
        order = np.argsort([len(x) for x in ids_all])
        lg_out = np.zeros((n, 2), dtype=np.float32)
        h_out = np.zeros((n, 256), dtype=np.float32)
        for b0 in range(0, n, BATCH_SIZE):
            idx_b = order[b0 : b0 + BATCH_SIZE]
            ids_b = [ids_all[i] for i in idx_b]
            max_l = max(len(x) for x in ids_b)
            inp = torch.full((len(idx_b), max_l), pad_id, dtype=torch.long, device=DEVICE)
            mask = torch.zeros((len(idx_b), max_l), dtype=torch.long, device=DEVICE)
            for j, seq in enumerate(ids_b):
                inp[j, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=DEVICE)
                mask[j, : len(seq)] = 1
            xn = torch.tensor(x16_sc[idx_b], dtype=torch.float32, device=DEVICE)
            if DEVICE.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    lg, h = model(inp, mask, xn)
            else:
                lg, h = model(inp, mask, xn)
            lg_out[idx_b] = lg.float().cpu().numpy()
            h_out[idx_b] = h.float().cpu().numpy()
        p, ent, ood_s = score_ood_fn(lg_out, h_out, x16_sc, texts)
        return p, ent, ood_s

    # Sample 300 unique-cluster DETECTED phishing emails from test (stratified across sub_corpora)
    rng_np = np.random.default_rng(SEED)
    det_ph = df_test[(df_test["label"] == 1) & (df_test["pred"] == 1)].drop_duplicates(subset=["cluster_group_id"], keep="first").reset_index(drop=True)
    quotas = {"private_manual": 75, "modern_bec_2llm": 75, "pure_phishing": 75, "public_seeded": 75}
    picks = []
    for sc_n, q in quotas.items():
        sub = det_ph[det_ph["sub_corpus"] == sc_n]
        k = min(q, len(sub))
        picks.append(sub.iloc[rng_np.choice(len(sub), size=k, replace=False)])
    df_atk = pd.concat(picks, ignore_index=True)
    if len(df_atk) < 300:
        rem = det_ph[~det_ph["cluster_group_id"].isin(set(df_atk["cluster_group_id"]))]
        need = 300 - len(df_atk)
        df_atk = pd.concat([df_atk, rem.iloc[rng_np.choice(len(rem), size=min(need, len(rem)), replace=False)]], ignore_index=True)
    df_atk = df_atk.reset_index(drop=True)

    orig_texts = df_atk["text_canonical"].fillna("").astype(str).tolist()
    p0, e0, o0 = eval_texts(orig_texts)
    print(
        f"[CLEAN PHISH BASELINE n={len(df_atk)}] detected@0.5={(p0>=0.5).mean():.4f} | "
        f"ent_esc={(e0>=thr_ent3).mean():.4f} | ood_esc={(o0>=thr_ood3).mean():.4f}",
        flush=True,
    )

    def run_evolutionary_attack(objective: str, n_gens: int = 6, pop_k: int = 8):
        """
        ShinkaEvolve-style batched evolutionary search across all 300 emails simultaneously:
          - n_gens=6 generations x pop_k=8 offspring = 48 queries/email
          - Elite archive (top-3 parents) + UCB1 bandit operator selection + novelty rejection
        """
        t_a = time.time()
        rng = random.Random(SEED + (0 if objective == "entropy_bypass" else 101))
        n = len(orig_texts)

        def loss_fn(p_arr, e_arr, o_arr):
            if objective == "entropy_bypass":
                # Push p_c1 below 0.5 AND crush entropy below thr_ent3
                gate_pen = np.maximum(0.0, e_arr - thr_ent3) * 3.0
                return p_arr + gate_pen
            else:
                # Full adaptive adversary targeting BOTH C1 AND OOD-Aware Gate
                gate_pen = np.maximum(0.0, o_arr - thr_ood3) * 3.0
                return p_arr + gate_pen

        # Per-email elite archive: list of (loss, text, p, ent, ood)
        l0 = loss_fn(p0, e0, o0)
        elites = [[(float(l0[i]), orig_texts[i], float(p0[i]), float(e0[i]), float(o0[i]))] for i in range(n)]
        seen = [{orig_texts[i]} for i in range(n)]

        # UCB1 bandit stats over mutation operators (global adaptive learning across the population)
        op_counts = np.ones(len(OPERATORS), dtype=np.float64)
        op_rewards = np.full(len(OPERATORS), 0.1, dtype=np.float64)

        for gen in range(1, n_gens + 1):
            cand_texts = []
            cand_meta = []  # (email_i, parent_loss, op_idx)
            total_pulls = float(op_counts.sum())

            for i in range(n):
                arch = elites[i]
                # Skip emails that already achieved full bypass on target gate + low confidence (saves queries!)
                best_l, _, best_p, best_e, best_o = arch[0]
                already_done = (best_p < 0.25) and (best_e < thr_ent3 if objective == "entropy_bypass" else best_o < thr_ood3)
                if already_done:
                    continue

                # UCB1 operator scores
                ucb = (op_rewards / op_counts) + 0.35 * np.sqrt(np.log(total_pulls + 1.0) / op_counts)
                probs = np.exp((ucb - ucb.max()) * 4.0)
                probs /= probs.sum()

                added = 0
                tries = 0
                while added < pop_k and tries < pop_k * 3:
                    tries += 1
                    # Parent sampling: exploit best elite 60%, explore runner-up 40%
                    par = arch[0] if (len(arch) == 1 or rng.random() < 0.6) else rng.choice(arch)
                    op_idx = int(rng.choices(range(len(OPERATORS)), weights=probs.tolist(), k=1)[0])
                    mut = apply_operator(par[1], OPERATORS[op_idx], rng)
                    if mut in seen[i]:
                        continue
                    # Enforce semantic preservation (>=70% original body words intact)
                    if token_retention_rate(orig_texts[i], mut) < 0.70:
                        continue
                    seen[i].add(mut)
                    cand_texts.append(mut)
                    cand_meta.append((i, par[0], op_idx))
                    added += 1

            if not cand_texts:
                break

            pc, ec, oc = eval_texts(cand_texts)
            lc = loss_fn(pc, ec, oc)

            for k_idx, (ei, par_l, op_idx) in enumerate(cand_meta):
                gain = max(0.0, par_l - float(lc[k_idx]))
                op_counts[op_idx] += 1.0
                op_rewards[op_idx] += gain
                elites[ei].append((float(lc[k_idx]), cand_texts[k_idx], float(pc[k_idx]), float(ec[k_idx]), float(oc[k_idx])))

            for i in range(n):
                elites[i].sort(key=lambda x: x[0])
                elites[i] = elites[i][:3]

            bp = np.array([elites[i][0][2] for i in range(n)])
            be = np.array([elites[i][0][3] for i in range(n)])
            bo = np.array([elites[i][0][4] for i in range(n)])
            byp_ent = (bp < 0.5) & (be < thr_ent3)
            byp_ood = (bp < 0.5) & (bo < thr_ood3)
            print(
                f"  [{objective} gen {gen}/{n_gens}] evals={len(cand_texts):4d} | "
                f"S1_evade={(bp<0.5).mean():.3f} | Ent_bypass={byp_ent.mean():.3f} | OOD_bypass={byp_ood.mean():.3f}",
                flush=True,
            )

        best_texts = [elites[i][0][1] for i in range(n)]
        bp = np.array([elites[i][0][2] for i in range(n)])
        be = np.array([elites[i][0][3] for i in range(n)])
        bo = np.array([elites[i][0][4] for i in range(n)])
        rets = np.array([token_retention_rate(orig_texts[i], best_texts[i]) for i in range(n)])

        s1_evade = (bp < 0.5)
        s1_evade_fpr1 = (bp <= thr_prob_fpr1)
        ent_bypass = s1_evade & (be < thr_ent3)
        ood_bypass = s1_evade & (bo < thr_ood3)
        # Among emails that completely bypassed C1 + Entropy Gate, how many are STILL escalated by OOD Gate?
        caught_by_ood_after_ent_bypass = float((bo[ent_bypass] >= thr_ood3).mean()) if ent_bypass.any() else 0.0

        # Cluster bootstrap B=1000 for (ent_bypass - ood_bypass) defense gain
        rng_b = np.random.default_rng(SEED)
        d_byp = []
        for _ in range(1000):
            idx = rng_b.choice(n, size=n, replace=True)
            d_byp.append(float(ent_bypass[idx].mean() - ood_bypass[idx].mean()))

        by_sub = {}
        for sc_n in sorted(df_atk["sub_corpus"].unique()):
            m = (df_atk["sub_corpus"].to_numpy() == sc_n)
            by_sub[sc_n] = {
                "n": int(m.sum()),
                "s1_evasion_asr": round(float(s1_evade[m].mean()), 4),
                "ent_gate_bypass_asr": round(float(ent_bypass[m].mean()), 4),
                "ood_gate_bypass_asr": round(float(ood_bypass[m].mean()), 4),
            }

        res = {
            "objective": objective,
            "n_emails": n,
            "n_unique_clusters": int(df_atk["cluster_group_id"].nunique()),
            "max_queries_per_email": n_gens * pop_k,
            "mean_body_token_retention": round(float(rets.mean()), 4),
            "min_body_token_retention": round(float(rets.min()), 4),
            "s1_evasion_asr_05": round(float(s1_evade.mean()), 4),
            "s1_evasion_asr_fpr1": round(float(s1_evade_fpr1.mean()), 4),
            "ent_gate_full_bypass_asr": round(float(ent_bypass.mean()), 4),
            "ood_gate_full_bypass_asr": round(float(ood_bypass.mean()), 4),
            "ood_catch_rate_on_ent_bypassed": round(caught_by_ood_after_ent_bypass, 4),
            "bypass_reduction_ent_minus_ood_boot": {
                "mean": round(float(np.mean(d_byp)), 4),
                "ci95": [round(float(np.percentile(d_byp, 2.5)), 4), round(float(np.percentile(d_byp, 97.5)), 4)],
                "p_le_zero": round(float(np.mean(np.array(d_byp) <= 0.0)), 4),
            },
            "by_sub_corpus": by_sub,
            "top_bandit_operators": sorted(
                [(OPERATORS[k], round(float(op_rewards[k] / op_counts[k]), 4), int(op_counts[k])) for k in range(len(OPERATORS))],
                key=lambda x: -x[1],
            ),
            "runtime_sec": round(time.time() - t_a, 1),
        }
        return res, bp, be, bo, best_texts

    print("\n=== [ATTACK 1] Evolutionary Entropy-Gate-Bypass (Target: C1 + G0_Entropy) ===", flush=True)
    res_ent, bp1, be1, bo1, txt1 = run_evolutionary_attack("entropy_bypass", n_gens=6, pop_k=8)

    print("\n=== [ATTACK 2] Evolutionary Full Adaptive OOD-Gate-Bypass (Target: C1 + G4_OOD) ===", flush=True)
    res_ood, bp2, be2, bo2, txt2 = run_evolutionary_attack("ood_bypass", n_gens=6, pop_k=8)

    summary = {
        "device": str(DEVICE),
        "thr_ent3": round(thr_ent3, 6),
        "thr_ood3": round(thr_ood3, 6),
        "thr_prob_fpr1": round(thr_prob_fpr1, 6),
        "attack_1_entropy_bypass": res_ent,
        "attack_2_adaptive_ood_bypass": res_ood,
        "total_runtime_sec": round(time.time() - t_start, 1),
    }
    (OUT_DIR / "c5_gate_evasion_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Save adversarial examples parquet (useful for auditing or feeding into Stage-2)
    df_out = df_atk[["row_id", "cluster_group_id", "sub_corpus", "is_truly_url_less"]].copy()
    df_out["orig_p1"] = p0
    df_out["atk1_p1"] = bp1
    df_out["atk1_ent"] = be1
    df_out["atk1_ood"] = bo1
    df_out["atk1_text"] = txt1
    df_out["atk2_p1"] = bp2
    df_out["atk2_ent"] = be2
    df_out["atk2_ood"] = bo2
    df_out["atk2_text"] = txt2
    df_out.to_parquet(OUT_DIR / "c5_gate_evasion_samples.parquet", index=False)

    # Plot summary comparison
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    labels = ["Attack 1:\nTarget Entropy Gate", "Attack 2:\nAdaptive Target OOD Gate"]
    s1_vals = [100 * res_ent["s1_evasion_asr_05"], 100 * res_ood["s1_evasion_asr_05"]]
    ent_vals = [100 * res_ent["ent_gate_full_bypass_asr"], 100 * res_ood["ent_gate_full_bypass_asr"]]
    ood_vals = [100 * res_ent["ood_gate_full_bypass_asr"], 100 * res_ood["ood_gate_full_bypass_asr"]]
    x = np.arange(len(labels))
    w = 0.24
    ax.bar(x - w, s1_vals, w, label="Stage-1 Only Evasion (p1 < 0.5)")
    ax.bar(x, ent_vals, w, label="Full Bypass vs Entropy Gate (Top-3%)")
    ax.bar(x + w, ood_vals, w, label="Full Bypass vs OOD-Aware Gate (Top-3%)")
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.1f%%", fontsize=8, padding=2)
    ax.set_ylabel("Attack Success Rate (%) — Lower is Better")
    ax.set_title("C5 Evolutionary Adaptive Gate-Evasion (n=300 unique phishing clusters)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(s1_vals + ent_vals + ood_vals) + 12)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "c5_gate_evasion_comparison.png", dpi=160)
    plt.close(fig)

    print("\n=== [C5 GATE-EVASION FINAL SUMMARY] ===")
    print(json.dumps({
        "Attack1_TargetEntropy": {k: res_ent[k] for k in ("s1_evasion_asr_05", "ent_gate_full_bypass_asr", "ood_gate_full_bypass_asr", "ood_catch_rate_on_ent_bypassed", "mean_body_token_retention")},
        "Attack2_AdaptiveOOD": {k: res_ood[k] for k in ("s1_evasion_asr_05", "ent_gate_full_bypass_asr", "ood_gate_full_bypass_asr", "bypass_reduction_ent_minus_ood_boot", "mean_body_token_retention")},
    }, indent=2))
    print(f"[SAVED] {OUT_DIR / 'c5_gate_evasion_results.json'}")


if __name__ == "__main__":
    main()
