# ==================== CELL 1 (c12-setup) ====================
# 1. Environment, Reproducibility, Session Config & Auto-Locate V2.5.1 Parquet Splits
import gc
import hashlib
import json
import math
import os
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from scipy.sparse import hstack
from scipy.stats import beta as beta_dist
from scipy.stats import binom as binom_dist
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer, XLMRobertaConfig, XLMRobertaModel, get_cosine_schedule_with_warmup

os.environ['TOKENIZERS_PARALLELISM'] = 'false'

# ===================== CONFIG BLOCK =====================
SEED = 42
BACKBONE = 'xlm-roberta-base'
HEAD_TOKENS = 256
TAIL_TOKENS = 128
MAX_LEN = HEAD_TOKENS + TAIL_TOKENS  # 384 (Head-256 + Tail-128)

EPOCHS_TRACK_A = 3
EPOCHS_TRACK_B = 3
EPOCHS_LOLO = 2
EPOCHS_SHIFT = 2

PER_GPU_BATCH = 8                 # Microbatch per GPU (does NOT include GRAD_ACCUM!)
GRAD_ACCUM = 4                    # Optimizer update batch = PER_GPU_BATCH * max(N_GPUS, 1) * GRAD_ACCUM
LR_BACKBONE = 2e-5
LR_HEAD = 2e-4
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10
LABEL_SMOOTHING = 0.05
LAMBDA_KL = 0.50
LAMBDA_COS = 0.20
BOOTSTRAP_B = 1000
BENCH_WARMUP_STEPS = 10
BENCH_MEASURE_STEPS = 200

# Safe Kaggle Session Splitter:
# - 'SESSION_0A_CPU_ONLY_OFFLINE' : M0a..M0d CPU diagnostics + offline unit tests (ZERO HF download, Internet=OFF safe!)
# - 'SESSION_0_CPU_AND_T4_BENCH'  : M0a..M0d + all 8 unit tests + 200-step T4 benchmark (RUN FIRST ON T4!)
# - 'SESSION_1_STRICT_M2B_M3'     : Paired M2b vs M3 on StrictPhish + Bootstrap + 17-col C2 exports (saves both M2b & M3 preds)
# - 'SESSION_2_ABLATIONS_WEAK'    : M1 + M2_TextTab_SingleView + WithWeak8LLM (exact matched optimizer steps)
# - 'SESSION_3_TRACK_B_LOLO_DRIFT': Track B (Std + Pub->Priv, Seed vs Rephrased) + Leak-Free LOLO + BEC Shift + Legacy Shift
# - 'SESSION_3B_TRACK_B_PRE_ENT_ONLY': Standalone B3 PreEnt (<YEAR>/<EMAIL> vs <ENT>) Track B ablation with View-2 fix & tokenized pre-train check
SESSION_MODE = os.environ.get('C12_SESSION_MODE', 'SESSION_0_CPU_AND_T4_BENCH')
RUN_TRACK_B_PRE_ENT_ABLATION = (os.environ.get('C12_RUN_PRE_ENT_ABL', '0') == '1') or (SESSION_MODE == 'SESSION_3B_TRACK_B_PRE_ENT_ONLY')

SMOKE_TEST_MODE = os.environ.get('C12_SMOKE_TEST', '0') == '1'
if SMOKE_TEST_MODE:
    BOOTSTRAP_B = 40
    BENCH_WARMUP_STEPS = 2
    BENCH_MEASURE_STEPS = 6
# ========================================================

FEATURE_COLS = [
    'f_subj_len_log', 'f_body_len_log', 'f_word_cnt_log', 'f_avg_word_len',
    'f_upper_ratio', 'f_digit_ratio', 'f_excl_log', 'f_quest_log',
    'f_currency_cnt', 'f_pronoun_2nd_ratio', 'f_pronoun_1st_pl_ratio', 'f_ttr',
    'f_cta_urgency', 'f_cta_credential', 'f_cta_financial', 'f_cta_attach_reply',
]

C2_CONTRACT_COLS_17 = [
    'row_id', 'cluster_group_id', 'dataset', 'source', 'sub_corpus', 'label',
    'url_status_4way', 'is_truly_url_less', 'text_canonical', 'text_url_dropped',
    'logit_0', 'logit_1', 'prob_phish_cal', 'entropy', 'pred',
    'pred_val_fpr1pct', 'thr_val_fpr1pct',
]

NEG_STRATA_5 = [
    'enron_ham',
    'non_enron_legacy_human_ham',
    'modern_bec_ham',
    'phishfuzzer_valid',
    'phishfuzzer_commercial_spam',
]


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


seed_everything(SEED)
OFFLINE_CPU_MODE = (SESSION_MODE == 'SESSION_0A_CPU_ONLY_OFFLINE')
DEVICE = torch.device('cuda' if (torch.cuda.is_available() and not SMOKE_TEST_MODE and not OFFLINE_CPU_MODE) else 'cpu')
N_GPUS = torch.cuda.device_count() if DEVICE.type == 'cuda' else 0
USE_FP16 = DEVICE.type == 'cuda'
MICRO_BS = (PER_GPU_BATCH * max(N_GPUS, 1)) if not SMOKE_TEST_MODE else 4
NUM_WORKERS = 2 if (os.name != 'nt' and not SMOKE_TEST_MODE) else 0


def amp_autocast():
    if not USE_FP16:
        return torch.amp.autocast('cpu', enabled=False) if hasattr(torch, 'amp') else torch.cuda.amp.autocast(enabled=False)
    try:
        return torch.amp.autocast('cuda', enabled=True)
    except Exception:
        return torch.cuda.amp.autocast(enabled=True)


def make_grad_scaler():
    try:
        return torch.amp.GradScaler('cuda', enabled=USE_FP16)
    except TypeError:
        return torch.cuda.amp.GradScaler(enabled=USE_FP16)


IS_KAGGLE = Path('/kaggle/input').exists()
if os.environ.get('C12_OUT_DIR'):
    OUT_DIR = Path(os.environ['C12_OUT_DIR'])
else:
    OUT_DIR = Path('/kaggle/working/c1_2_outputs') if IS_KAGGLE else Path('./c1_2_outputs_local')
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_JSON_PATH = OUT_DIR / f'c1_2_results_{SESSION_MODE.lower()}.json'


def save_results_incremental(summary: dict):
    SUMMARY_JSON_PATH.write_text(json.dumps(summary, indent=2), encoding='utf-8')


def split_row_ids_sha256(df: pd.DataFrame) -> str:
    arr = np.sort(df['row_id'].to_numpy(dtype=np.int64))
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def locate_processed_v2_5() -> Path:
    if os.environ.get('C12_DATA_DIR'):
        p = Path(os.environ['C12_DATA_DIR'])
        if (p / 'track_a_strict_phish/train_balanced.parquet').exists():
            return p
    candidates = [
        Path('/kaggle/input/phishing-q1-data-audit-and-leakage-free-splits/processed_q1'),
        Path('/kaggle/working/processed_q1'),
        Path('./kaggle_out_v2_5'),
    ]
    for c in candidates:
        if c.exists() and (c / 'track_a_strict_phish/train_balanced.parquet').exists():
            return c
    if IS_KAGGLE:
        for hit in Path('/kaggle/input').rglob('val_cal_c1.parquet'):
            return hit.parent.parent
    raise FileNotFoundError('Could not locate V2.5 processed_q1 outputs (run Data Pipeline V2.5.1 first!).')


DATA_DIR = locate_processed_v2_5()
print(f'SESSION_MODE={SESSION_MODE} | OFFLINE_CPU={OFFLINE_CPU_MODE} | SMOKE={SMOKE_TEST_MODE} | DEVICE={DEVICE} | MICRO_BS={MICRO_BS} (accum={GRAD_ACCUM})')
print(f'DATA_DIR={DATA_DIR} | OUT_DIR={OUT_DIR}')
if DEVICE.type == 'cuda':
    for i in range(N_GPUS):
        props = torch.cuda.get_device_properties(i)
        print(f'  GPU {i}: {props.name} ({props.total_memory / 1e9:.1f} GB VRAM)')

# ==================== CELL 2 (c12-model) ====================
# 2. Tokenizer (Offline-Safe for CPU Mode), Exact 16-Feature Extractor, Uniform Synchronized DualViewEmailDataset & Model
class _SmokeTinyTokenizer:
    # Offline lightweight whitespace tokenizer used ONLY when SMOKE_TEST_MODE=True or OFFLINE_CPU_MODE=True
    def __init__(self):
        self.cls_token_id = 0
        self.pad_token_id = 1
        self.sep_token_id = 2
        self.vocab = {'<s>': 0, '<pad>': 1, '</s>': 2, '<unk>': 3, '<URL>': 4, '<ENT>': 5, '<YEAR>': 6, '<EMAIL>': 7}
        self._max_vocab = 2048

    def __len__(self):
        return self._max_vocab

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        toks = str(text or '').split()
        ids = [self.vocab[t] if t in self.vocab else (8 + (abs(hash(t)) % (self._max_vocab - 8))) for t in toks]
        return ([self.cls_token_id] + ids + [self.sep_token_id]) if add_special_tokens else ids


if SMOKE_TEST_MODE or OFFLINE_CPU_MODE:
    tokenizer = _SmokeTinyTokenizer()
    SPECIAL_TOKENS_ADDED = 0
    VOCAB_SIZE = len(tokenizer)
else:
    tokenizer = AutoTokenizer.from_pretrained(BACKBONE)
    extra_toks = ['<URL>', '<ENT>'] + (['<YEAR>', '<EMAIL>'] if RUN_TRACK_B_PRE_ENT_ABLATION else [])
    SPECIAL_TOKENS_ADDED = tokenizer.add_special_tokens({'additional_special_tokens': extra_toks})
    VOCAB_SIZE = len(tokenizer)

CLS_ID = tokenizer.cls_token_id
SEP_ID = tokenizer.sep_token_id
PAD_ID = tokenizer.pad_token_id

# Mirror EXACT V2.5.1 16-feature extractor & lightweight serving sanitizer parity helper
_WORD_RE = re.compile(r'[a-zA-Z]{2,}')
_CTA_URG = re.compile(r'\b(?:urgent|immediately|action required|within \d+ hours?|suspend(?:ed)?|lock(?:ed)?|expir(?:e|es|ing|ed)|final notice|deadline|asap|right away|deactivat(?:e|ed|ion)|warning|alert)\b', re.I)
_CTA_CRED = re.compile(r'\b(?:verify|confirm|validate|login|log in|sign in|password|passcode|credential|mfa|2fa|sso|authenticate|reauthenticate|security check|account access|unlock|reactivate|update your account)\b', re.I)
_CTA_FIN = re.compile(r'\b(?:invoice|payment|wire|remittance|bank|billing|refund|transaction|transfer|beneficiary|routing|payroll|tax|w-2|credit card|debit|overdue|purchase order|po-|million|funds|deposit)\b', re.I)
_CTA_ATT = re.compile(r'\b(?:attach(?:ed|ment)|see attached|open the file|download|document|pdf|docx|xlsx|zip|reply(?:ing)? (?:to this|directly|with)|respond|call me|contact us|reach out|confirm receipt)\b', re.I)
_PRO_2 = re.compile(r'\b(?:you|your|yours|yourself)\b', re.I)
_PRO_1 = re.compile(r'\b(?:we|our|ours|us|ourselves)\b', re.I)
_CURR = re.compile(r'[$€£¥]|\b(?:usd|eur|gbp)\b', re.I)
_STRIP_SPEC = re.compile(r'<(?:URL|ENT|YEAR|EMAIL)>')
_URL_SERVE_RE = re.compile(r'https?://[^\s<>"\'\)\]]+|www\.[^\s<>"\'\)\]]+', re.I)
_EMAIL_SERVE_RE = re.compile(r'[a-z0-9._%+-]+\s*@\s*[a-z0-9.-]+\.[a-z]{2,}', re.I)
_YEAR_SERVE_RE = re.compile(r'\b(?:199[89]|20[012][0-9])\b')
_WS_SERVE_RE = re.compile(r'\s+')


def extract_16_features_vec(text_str: str) -> np.ndarray:
    t = _STRIP_SPEC.sub(' ', str(text_str or ''))
    if ' | ' in t:
        sp, bp = t.split(' | ', 1)
    else:
        sp, bp = '', t
    ws = _WORD_RE.findall(t)
    nw = max(len(ws), 1)
    nc = max(len(t), 1)
    al = len(re.findall(r'[A-Za-z]', t))
    up = len(re.findall(r'[A-Z]', t))
    dg = len(re.findall(r'[0-9]', t))
    return np.array([
        math.log1p(len(sp.strip())),
        math.log1p(len(bp.strip())),
        math.log1p(len(ws)),
        sum(len(w) for w in ws) / nw,
        up / max(al, 1),
        dg / nc,
        math.log1p(t.count('!')),
        math.log1p(t.count('?')),
        float(len(_CURR.findall(t))),
        len(_PRO_2.findall(t)) / nw,
        len(_PRO_1.findall(t)) / nw,
        len(set(w.lower() for w in ws)) / nw,
        float(len(_CTA_URG.findall(t))),
        float(len(_CTA_CRED.findall(t))),
        float(len(_CTA_FIN.findall(t))),
        float(len(_CTA_ATT.findall(t))),
    ], dtype=np.float32)


def scale_16_vec(vec: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    sc = np.where(scaler.scale_ == 0, 1.0, scaler.scale_)
    return np.clip((vec.astype(np.float64) - scaler.mean_) / sc, -10.0, 10.0).astype(np.float32)


def encode_head_tail(text: str, head_n: int = HEAD_TOKENS, tail_n: int = TAIL_TOKENS) -> list[int]:
    ids = tokenizer.encode(str(text or ''), add_special_tokens=False)
    max_body = head_n + tail_n - 2
    if len(ids) > max_body:
        ids = ids[:head_n - 1] + ids[-(tail_n - 1):]
    return [CLS_ID] + ids + [SEP_ID]


def stochastic_span_mask(text: str, mask_prob: float = 0.15, rng_local=None) -> str:
    words = str(text or '').split()
    if len(words) < 8:
        return text
    r = rng_local if rng_local is not None else random
    out, i = [], 0
    while i < len(words):
        if r.random() < mask_prob and words[i] not in ('|', '<ENT>', '<URL>', '<YEAR>', '<EMAIL>'):
            out.append('<ENT>')
            i += r.randint(1, 2)
        else:
            out.append(words[i])
            i += 1
    return ' '.join(out)


def derive_url_dropped_text(text: str) -> str:
    """Strips only <URL> placeholders while preserving <YEAR>/<EMAIL>/<ENT> intact."""
    return re.sub(r'\s+', ' ', str(text or '').replace('<URL>', ' ')).strip()


def ensure_url_dropped_col(df: pd.DataFrame, text_col: str) -> tuple[pd.DataFrame, str]:
    """Returns (df_with_col, url_drop_col) matched to text_col so non-canonical ablations never leak <ENT> from text_url_dropped."""
    if text_col == 'text_canonical':
        return df, 'text_url_dropped'
    ucol = f'{text_col}_url_dropped'
    if ucol in df.columns:
        return df, ucol
    out = df.copy()
    out[ucol] = out[text_col].fillna('').astype(str).map(derive_url_dropped_text)
    return out, ucol


class DualViewEmailDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        scaler: StandardScaler,
        label_col: str = 'label',
        is_train: bool = True,
        text_col_eval: str = 'text_canonical',
        dual_view: bool = True,
        feat_prefix: str = 'f_',
        pair_seed: int = SEED,
    ):
        self.row_ids = df['row_id'].astype(np.int64).to_numpy() if 'row_id' in df.columns else np.arange(len(df), dtype=np.int64)
        self.text_v1 = df[text_col_eval].fillna('').astype(str).tolist()
        if text_col_eval == 'text_canonical':
            self.text_url_dropped = df['text_url_dropped'].fillna('').astype(str).tolist() if 'text_url_dropped' in df.columns else self.text_v1
            self.text_masked = df['text_masked_view'].fillna('').astype(str).tolist() if 'text_masked_view' in df.columns else [''] * len(df)
        else:
            ucol = f'{text_col_eval}_url_dropped'
            if ucol in df.columns:
                self.text_url_dropped = df[ucol].fillna('').astype(str).tolist()
            else:
                self.text_url_dropped = [derive_url_dropped_text(t) for t in self.text_v1]
            # Never reuse <ENT>-collapsed text_masked_view when training on text_pre_ent
            self.text_masked = [''] * len(df)
        self.orig_ids = df['orig_id'].tolist() if 'orig_id' in df.columns else [None] * len(df)
        self.datasets = df['dataset'].astype(str).tolist() if 'dataset' in df.columns else ['unknown'] * len(df)
        self.sub_corpora = df['sub_corpus'].astype(str).tolist() if 'sub_corpus' in df.columns else ['unknown'] * len(df)
        self.labels = df[label_col].astype(int).to_numpy()
        self.is_train = is_train
        self.dual_view = dual_view and is_train
        self.scaler = scaler
        self.pair_seed = int(pair_seed)
        self.epoch = 0

        if feat_prefix == 'recompute':
            X_raw = np.stack([extract_16_features_vec(t) for t in self.text_v1])
        else:
            cols = [c.replace('f_', feat_prefix, 1) for c in FEATURE_COLS]
            if all(c in df.columns for c in cols):
                X_raw = df[cols].fillna(0.0).to_numpy(dtype=np.float32)
            else:
                X_raw = np.stack([extract_16_features_vec(t) for t in self.text_v1])
        self.X_num = np.clip(scaler.transform(X_raw), -10.0, 10.0).astype(np.float32)

        self.X_num_masked = {}
        self.X_num_url_dropped = {}
        self.orig_id_pool = defaultdict(list)
        if self.dual_view:
            m_idxs = [i for i, mv in enumerate(self.text_masked) if mv and len(mv) >= 15]
            if m_idxs:
                Xm_raw = np.stack([extract_16_features_vec(self.text_masked[i]) for i in m_idxs])
                Xm_sc = np.clip(scaler.transform(Xm_raw), -10.0, 10.0).astype(np.float32)
                for pos, orig_i in enumerate(m_idxs):
                    self.X_num_masked[orig_i] = Xm_sc[pos]
            for idx, oid in enumerate(self.orig_ids):
                if oid is not None and not (isinstance(oid, float) and math.isnan(oid)):
                    self.orig_id_pool[int(oid)].append(idx)
            fuz_peer_idxs = [i for peers in self.orig_id_pool.values() if len(peers) > 1 for i in peers]
            if fuz_peer_idxs:
                Xf_raw = np.stack([extract_16_features_vec(self.text_url_dropped[i]) for i in fuz_peer_idxs])
                Xf_sc = np.clip(scaler.transform(Xf_raw), -10.0, 10.0).astype(np.float32)
                for pos, orig_i in enumerate(fuz_peer_idxs):
                    self.X_num_url_dropped[orig_i] = Xf_sc[pos]

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.labels)

    def _get_view2(self, idx: int) -> tuple[str, np.ndarray, str, int]:
        # ROUND-3 FIX: Lazy cache lookup (zero wasted regex calls) + strictly UNIFORM peer selection excluding self!
        local_rng = random.Random(self.pair_seed * 9973 + self.epoch * 1_000_003 + idx)
        # Branch 1: Anti-PLUTO real masked/ pair
        mv = self.text_masked[idx]
        if mv and len(mv) >= 15 and idx in self.X_num_masked:
            return mv, self.X_num_masked[idx], 'real_masked_pair', int(self.row_ids[idx])
        # Branch 2: PhishFuzzer paired variant with SAME Original_ID (strictly uniform over peers != idx)
        oid = self.orig_ids[idx]
        if oid is not None and not (isinstance(oid, float) and math.isnan(oid)):
            peers = self.orig_id_pool.get(int(oid), [])
            if len(peers) > 1:
                other_peers = [p for p in peers if p != idx]
                cand = local_rng.choice(other_peers)
                v2_txt = self.text_url_dropped[cand]
                if cand in self.X_num_url_dropped:
                    x2 = self.X_num_url_dropped[cand]
                else:
                    x2 = scale_16_vec(extract_16_features_vec(v2_txt), self.scaler)
                return v2_txt, x2, 'phishfuzzer_orig_id_peer', int(self.row_ids[cand])
        # Branch 3: Legacy / modern_bec_2llm -> recompute 16 features LIVE after stochastic_span_mask
        v2_txt = stochastic_span_mask(self.text_url_dropped[idx], mask_prob=0.15, rng_local=local_rng)
        x2 = scale_16_vec(extract_16_features_vec(v2_txt), self.scaler)
        return v2_txt, x2, 'synthetic_urldrop_span_mask', int(self.row_ids[idx])

    def summarize_pairing_stats(self) -> dict:
        if not self.dual_view:
            return {'dual_view': False, 'n_rows': len(self)}
        branch_cnt = Counter()
        by_ds = defaultdict(Counter)
        eq_cnt = 0
        for i in range(len(self)):
            v2_txt, _, br, _ = self._get_view2(i)
            branch_cnt[br] += 1
            by_ds[f'{self.datasets[i]}|{self.sub_corpora[i]}'][br] += 1
            if v2_txt == self.text_v1[i]:
                eq_cnt += 1
        return {
            'dual_view': True, 'n_rows': len(self),
            'branch_counts': dict(branch_cnt),
            'branch_pct': {k: round(100.0 * v / max(len(self), 1), 2) for k, v in branch_cnt.items()},
            'v1_eq_v2_count': eq_cnt, 'v1_eq_v2_pct': round(100.0 * eq_cnt / max(len(self), 1), 2),
            'by_dataset_subcorpus': {k: dict(v) for k, v in by_ds.items()},
        }

    def __getitem__(self, idx: int):
        ids1 = encode_head_tail(self.text_v1[idx])
        item = {'row_id': int(self.row_ids[idx]), 'ids1': ids1, 'x_num_1': self.X_num[idx], 'label': int(self.labels[idx])}
        if self.dual_view:
            v2_txt, x_num_2, _, peer_rid = self._get_view2(idx)
            item['ids2'] = encode_head_tail(v2_txt)
            item['x_num_2'] = x_num_2
            item['peer_row_id'] = peer_rid
        return item


def collate_dual_view(batch):
    def _pad(seq_list):
        ml = max(len(s) for s in seq_list)
        ids = torch.full((len(seq_list), ml), PAD_ID, dtype=torch.long)
        mask = torch.zeros((len(seq_list), ml), dtype=torch.long)
        for i, s in enumerate(seq_list):
            ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
            mask[i, :len(s)] = 1
        return ids, mask

    ids1, mask1 = _pad([b['ids1'] for b in batch])
    out = {
        'row_ids': [b['row_id'] for b in batch],
        'input_ids_1': ids1, 'attention_mask_1': mask1,
        'x_num_1': torch.tensor(np.stack([b['x_num_1'] for b in batch]), dtype=torch.float32),
        'labels': torch.tensor([b['label'] for b in batch], dtype=torch.long),
    }
    if 'ids2' in batch[0]:
        ids2, mask2 = _pad([b['ids2'] for b in batch])
        out['input_ids_2'] = ids2
        out['attention_mask_2'] = mask2
        out['x_num_2'] = torch.tensor(np.stack([b['x_num_2'] for b in batch]), dtype=torch.float32)
        out['peer_row_ids'] = [b['peer_row_id'] for b in batch]
    return out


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
    def __init__(self, backbone_name: str = BACKBONE, num_features: int = len(FEATURE_COLS), num_classes: int = 2, use_tabular: bool = True, dropout: float = 0.2):
        super().__init__()
        self.use_tabular = use_tabular
        self.num_classes = num_classes
        if SMOKE_TEST_MODE or OFFLINE_CPU_MODE:
            self.config = XLMRobertaConfig(
                vocab_size=VOCAB_SIZE, hidden_size=32, num_hidden_layers=1,
                num_attention_heads=2, intermediate_size=64, max_position_embeddings=514,
            )
            self.encoder = XLMRobertaModel(self.config)
        else:
            self.config = AutoConfig.from_pretrained(backbone_name)
            self.encoder = AutoModel.from_pretrained(backbone_name, config=self.config)
            if SPECIAL_TOKENS_ADDED > 0 and hasattr(self.encoder, 'resize_token_embeddings'):
                self.encoder.resize_token_embeddings(VOCAB_SIZE)
            if N_GPUS <= 1:
                try:
                    self.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
                except TypeError:
                    self.encoder.gradient_checkpointing_enable()
        h_dim = self.config.hidden_size
        self.pool = AttentionPool(h_dim)
        if use_tabular:
            self.tab_net = nn.Sequential(
                nn.Linear(num_features, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(64, 64), nn.LayerNorm(64), nn.GELU(),
            )
            self.gate = nn.Linear(h_dim + 64, 64)
            fused_dim = h_dim + 64
        else:
            fused_dim = h_dim
        p_dim = 256 if not (SMOKE_TEST_MODE or OFFLINE_CPU_MODE) else 32
        self.proj = nn.Sequential(nn.Linear(fused_dim, p_dim), nn.LayerNorm(p_dim), nn.GELU(), nn.Dropout(dropout))
        self.classifier = nn.Linear(p_dim, num_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, x_num: torch.Tensor):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        h_txt = self.pool(out.last_hidden_state, attention_mask)
        if self.use_tabular:
            h_tab = self.tab_net(x_num)
            g = torch.sigmoid(self.gate(torch.cat([h_txt, h_tab], dim=-1)))
            h_fused = torch.cat([h_txt, g * h_tab], dim=-1)
        else:
            h_fused = h_txt
        h_proj = self.proj(h_fused)
        return self.classifier(h_proj), F.normalize(h_proj.float(), dim=-1)


def compute_c1_loss(logits1, h1, labels, class_weights=None, logits2=None, h2=None, lambda_kl=LAMBDA_KL, lambda_cos=LAMBDA_COS):
    z1 = logits1.float()
    loss_ce1 = F.cross_entropy(z1, labels, weight=class_weights, label_smoothing=LABEL_SMOOTHING)
    if logits2 is None:
        return loss_ce1
    z2 = logits2.float()
    loss_ce2 = F.cross_entropy(z2, labels, weight=class_weights, label_smoothing=LABEL_SMOOTHING)
    total = 0.5 * (loss_ce1 + loss_ce2)
    if lambda_kl > 0.0:
        p1, p2 = F.softmax(z1, dim=-1), F.softmax(z2, dim=-1)
        sym_kl = 0.5 * (
            F.kl_div(F.log_softmax(z1, dim=-1), p2.detach(), reduction='batchmean') +
            F.kl_div(F.log_softmax(z2, dim=-1), p1.detach(), reduction='batchmean')
        )
        total = total + lambda_kl * sym_kl
    if lambda_cos > 0.0:
        total = total + lambda_cos * (1.0 - (h1.float() * h2.float()).sum(dim=-1)).mean()
    return total


def canonicalize_raw_serving(raw_subject: str, raw_body: str) -> str:
    # Minimal serving canonicalizer matching offline sanitizer on clean raw strings (for full raw parity, invoke V2.5.1 clean_email_v2_5)
    def _norm(s: str) -> str:
        s = _EMAIL_SERVE_RE.sub(' <ENT> ', str(s or ''))
        s = _URL_SERVE_RE.sub(' <URL> ', s)
        s = _YEAR_SERVE_RE.sub(' <ENT> ', s)
        return _WS_SERVE_RE.sub(' ', s).strip()
    sc, bc = _norm(raw_subject), _norm(raw_body)
    return f'{sc} | {bc}'.strip() if sc else bc


@torch.no_grad()
def infer_single_email(model, scaler: StandardScaler, temperature: float, raw_subject: str, raw_body: str, already_canonical: bool = False) -> dict:
    model.eval()
    text_can = (f'{raw_subject} | {raw_body}'.strip() if raw_subject else str(raw_body or '')) if already_canonical else canonicalize_raw_serving(raw_subject, raw_body)
    tok_ids = encode_head_tail(text_can)
    x_vec = scale_16_vec(extract_16_features_vec(text_can), scaler)
    ids = torch.tensor([tok_ids], dtype=torch.long, device=DEVICE)
    mask = torch.ones_like(ids, dtype=torch.long, device=DEVICE)
    x_num = torch.from_numpy(x_vec).unsqueeze(0).to(DEVICE)
    logits, _ = model(ids, mask, x_num)
    z = logits.float().cpu().numpy()[0]
    p = F.softmax(torch.tensor(z, dtype=torch.float64) / float(temperature), dim=-1).numpy()
    margin = float((z[1] - z[0]) / float(temperature)) if len(z) == 2 else float('nan')
    ent = float(-(p * np.log(np.clip(p, 1e-8, 1.0))).sum())
    return {'token_ids': tok_ids, 'x_num': x_vec, 'logits': z.tolist(), 'margin': margin, 'probs_cal': p.tolist(), 'entropy': ent, 'pred': int(p.argmax())}


print(f'C1.2.1 Model & Uniform Synchronized DualViewEmailDataset ready | vocab={VOCAB_SIZE}')

# ==================== CELL 3 (c12-utils) ====================
# 3. Float64 Logit-Margin Calibration, Exact Tong et al. 95% Order-Statistic Rule, Effective Flip Rate, Paired Bootstrap & 8 Unit Tests
def calibrated_margin(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    return (z[:, 1] - z[:, 0]) / float(temperature)


def sigmoid_scalar(x: float) -> float:
    return float(1.0 / (1.0 + math.exp(-float(np.clip(x, -50.0, 50.0)))))


def fit_temperature(val_cal_logits: np.ndarray, val_cal_labels: np.ndarray) -> float:
    if len(np.unique(val_cal_labels)) < 2:
        return 1.0
    logits_t = torch.tensor(val_cal_logits, dtype=torch.float64)
    labels_t = torch.tensor(val_cal_labels, dtype=torch.long)

    def nll(t: float) -> float:
        return float(F.cross_entropy(logits_t / float(t), labels_t).item())

    res = minimize_scalar(nll, bounds=(0.05, 10.0), method='bounded')
    return float(np.clip(res.x, 0.05, 10.0))


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    conf, preds = probs.max(axis=1), probs.argmax(axis=1)
    acc = (preds == labels).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (conf > b0) & (conf <= b1)
        if m.any():
            ece += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(ece)


def compute_brier(probs: np.ndarray, labels: np.ndarray, num_classes: int = 2) -> float:
    if num_classes == 2:
        return float(brier_score_loss(labels, probs[:, 1]))
    oh = np.eye(num_classes, dtype=np.float64)[labels]
    return float(np.mean(np.sum((probs - oh) ** 2, axis=1)))


def compute_nll(probs: np.ndarray, labels: np.ndarray, num_classes: int = 2) -> float:
    p_clip = np.clip(probs, 1e-7, 1.0)
    p_clip = p_clip / p_clip.sum(axis=1, keepdims=True)
    return float(log_loss(labels, p_clip, labels=list(range(num_classes))))


def clopper_pearson_upper_95(k: int, n: int) -> float:
    if n <= 0:
        return float('nan')
    return 1.0 if k >= n else float(beta_dist.ppf(0.95, k + 1, n - k))


def tong_order_stat_max_fp(n_indep: int, alpha_fpr: float = 0.01, delta_conf: float = 0.05) -> int | None:
    # Tong et al. (PMC5804623): largest j >= 0 with BinomCDF(j, n_indep, alpha_fpr) <= delta_conf!
    # Returns None if n_indep is too small to guarantee P(FPR > alpha_fpr) <= delta_conf even at j=0 (e.g. n < 299 for alpha=0.01, delta=0.05).
    if n_indep <= 0 or float(binom_dist.cdf(0, n_indep, alpha_fpr)) > delta_conf:
        return None
    best_j = 0
    for j in range(1, n_indep + 1):
        if float(binom_dist.cdf(j, n_indep, alpha_fpr)) <= delta_conf:
            best_j = j
        else:
            break
    return best_j


def prevalence_adjusted_precision(tpr: float, fpr: float, pi: float) -> float:
    denom = pi * tpr + (1.0 - pi) * fpr
    return 0.0 if denom <= 0.0 else float((pi * tpr) / denom)


def recall_at_fpr(y_true: np.ndarray, y_score: np.ndarray, max_fpr: float = 0.01) -> float:
    if len(np.unique(y_true)) < 2:
        return float('nan')
    fpr, tpr, _ = roc_curve(y_true, y_score)
    valid = np.where(fpr <= max_fpr)[0]
    return float(tpr[valid[-1]]) if len(valid) > 0 else 0.0


def fit_val_cal_fpr_threshold(
    val_cal_logits: np.ndarray,
    val_cal_labels: np.ndarray,
    val_cal_clusters: np.ndarray | None = None,
    temperature: float = 1.0,
    max_fpr: float = 0.01,
    delta_conf: float = 0.05,
    assume_row_independence: bool = False,
) -> dict:
    # ROUND-3B FIX:
    # 1) Validates positive temperature & finite margins; allows negative-only calibration sets.
    # 2) NEVER certifies cluster-level Tong95 when val_cal_clusters is None or contains NaN/null!
    # 3) Computes exact min_n_required = ceil(log(delta_conf)/log1p(-max_fpr)) and returns thr_margin_tong95=None when insufficient!
    if not (math.isfinite(float(temperature)) and float(temperature) > 0.0):
        return {'status': 'invalid_temperature', 'thr_margin_empirical': None, 'thr_prob_empirical': None, 'tong95_status': 'invalid_temperature', 'thr_margin_tong95': None}

    neg_mask = (np.asarray(val_cal_labels) == 0)
    n_neg_rows = int(neg_mask.sum())
    if n_neg_rows == 0:
        return {
            'status': 'unestimable_no_negatives', 'n_neg_rows': 0, 'n_neg_clusters': 0,
            'thr_margin_empirical': None, 'thr_prob_empirical': None,
            'tong95_status': 'unestimable_no_negatives', 'tong95_j_max_fp': None, 'thr_margin_tong95': None,
        }

    neg_margins_raw = calibrated_margin(val_cal_logits[neg_mask], temperature)
    if not np.all(np.isfinite(neg_margins_raw)):
        return {'status': 'non_finite_margins', 'thr_margin_empirical': None, 'thr_prob_empirical': None, 'tong95_status': 'non_finite_margins', 'thr_margin_tong95': None}

    margins_neg = np.sort(neg_margins_raw)
    max_fp_emp = int(math.floor(max_fpr * n_neg_rows))
    idx_emp = max(0, min(n_neg_rows - 1, n_neg_rows - max_fp_emp - 1))
    thr_margin_emp = float(margins_neg[idx_emp])
    emp_fp_achieved = int((margins_neg > thr_margin_emp).sum())
    min_n_req = int(math.ceil(math.log(delta_conf) / math.log1p(-max_fpr)))
    conf_pct = round(100.0 * (1.0 - delta_conf), 2)

    # Cluster-level Tong et al. guarantee: STRICT non-null finite cluster IDs required (NEVER silently treat None/NaN as independent!)
    if val_cal_clusters is None:
        if assume_row_independence:
            cl_margins_sorted = margins_neg
            n_neg_cl = len(cl_margins_sorted)
            unit_mode = 'row_independence_explicitly_assumed'
        else:
            return {
                'status': 'ok', 'rule': 'strict_gt_float64_logit_margin (margin > thr_margin)',
                'alpha_fpr': max_fpr, 'delta_conf': delta_conf, 'confidence_pct': conf_pct,
                'n_neg_rows': n_neg_rows, 'n_neg_clusters': None,
                'emp_max_fp_allowed': max_fp_emp, 'emp_fp_achieved_on_val_cal': emp_fp_achieved,
                'thr_margin_empirical': round(thr_margin_emp, 6), 'thr_prob_empirical': round(sigmoid_scalar(thr_margin_emp), 6),
                'thr_margin_max_neg_fallback': round(float(margins_neg[-1]), 6),
                'tong95_status': 'unestimable_missing_cluster_ids', 'tong95_min_clusters_required': min_n_req,
                'tong95_j_max_fp': None, 'thr_margin_tong95': None, 'thr_prob_tong95': None,
            }
    else:
        cl_neg_raw = np.asarray(val_cal_clusters)[neg_mask]
        if pd.isna(cl_neg_raw).any():
            return {
                'status': 'ok', 'rule': 'strict_gt_float64_logit_margin (margin > thr_margin)',
                'alpha_fpr': max_fpr, 'delta_conf': delta_conf, 'confidence_pct': conf_pct,
                'n_neg_rows': n_neg_rows, 'n_neg_clusters': None,
                'emp_max_fp_allowed': max_fp_emp, 'emp_fp_achieved_on_val_cal': emp_fp_achieved,
                'thr_margin_empirical': round(thr_margin_emp, 6), 'thr_prob_empirical': round(sigmoid_scalar(thr_margin_emp), 6),
                'thr_margin_max_neg_fallback': round(float(margins_neg[-1]), 6),
                'tong95_status': 'unestimable_null_or_nan_cluster_ids', 'tong95_min_clusters_required': min_n_req,
                'tong95_j_max_fp': None, 'thr_margin_tong95': None, 'thr_prob_tong95': None,
            }
        cl_max = defaultdict(lambda: -float('inf'))
        for cid, m_val in zip(cl_neg_raw, neg_margins_raw):
            if m_val > cl_max[cid]:
                cl_max[cid] = float(m_val)
        cl_margins_sorted = np.sort(np.array(list(cl_max.values()), dtype=np.float64))
        n_neg_cl = len(cl_margins_sorted)
        unit_mode = 'cluster_any_fp_max_margin'

    j_tong = tong_order_stat_max_fp(n_neg_cl, alpha_fpr=max_fpr, delta_conf=delta_conf)
    if j_tong is not None:
        idx_t = max(0, min(n_neg_cl - 1, n_neg_cl - j_tong - 1))
        thr_margin_t95 = round(float(cl_margins_sorted[idx_t]), 6)
        thr_prob_t95 = round(sigmoid_scalar(thr_margin_t95), 6)
        tong_status = f'ok_{conf_pct}pct_{unit_mode}_guaranteed'
    else:
        thr_margin_t95 = None
        thr_prob_t95 = None
        tong_status = f'insufficient_neg_clusters_for_{conf_pct}pct_guarantee (n={n_neg_cl}<{min_n_req})'

    return {
        'status': 'ok',
        'rule': 'strict_gt_float64_logit_margin (margin > thr_margin)',
        'alpha_fpr': max_fpr, 'delta_conf': delta_conf, 'confidence_pct': conf_pct,
        'threshold_unit_tong': unit_mode,
        'n_neg_rows': n_neg_rows,
        'n_neg_clusters': n_neg_cl,
        'emp_max_fp_allowed': max_fp_emp,
        'emp_fp_achieved_on_val_cal': emp_fp_achieved,
        'thr_margin_empirical': round(thr_margin_emp, 6),
        'thr_prob_empirical': round(sigmoid_scalar(thr_margin_emp), 6),
        'thr_margin_max_neg_fallback': round(float(cl_margins_sorted[-1]), 6),
        'tong95_status': tong_status,
        'tong95_min_clusters_required': min_n_req,
        'tong95_j_max_fp': j_tong,
        'thr_margin_tong95': thr_margin_t95,
        'thr_prob_tong95': thr_prob_t95,
    }


def evaluate_predictions(
    logits: np.ndarray,
    y_true: np.ndarray,
    temperature: float = 1.0,
    num_classes: int = 2,
    thr_info: dict | None = None,
) -> dict:
    if len(y_true) == 0:
        return {'n': 0}
    logits_t = torch.tensor(logits, dtype=torch.float64)
    probs_raw = F.softmax(logits_t, dim=-1).numpy()
    probs_cal = F.softmax(logits_t / float(temperature), dim=-1).numpy()
    preds = probs_cal.argmax(axis=1)

    res = {
        'n': int(len(y_true)),
        'macro_f1': round(float(f1_score(y_true, preds, average='macro', zero_division=0)), 4),
        'acc': round(float((preds == y_true).mean()), 4),
        'nll_raw': round(compute_nll(probs_raw, y_true, num_classes), 4),
        'nll_cal': round(compute_nll(probs_cal, y_true, num_classes), 4),
        'brier_raw': round(compute_brier(probs_raw, y_true, num_classes), 4),
        'brier_cal': round(compute_brier(probs_cal, y_true, num_classes), 4),
        'ece_raw': round(compute_ece(probs_raw, y_true), 4),
        'ece_cal': round(compute_ece(probs_cal, y_true), 4),
    }
    if num_classes == 2:
        margins = calibrated_margin(logits, temperature)
        p1 = probs_cal[:, 1]
        res['phish_f1'] = round(float(f1_score(y_true, preds, pos_label=1, zero_division=0)), 4)
        res['phish_prec'] = round(float(precision_score(y_true, preds, pos_label=1, zero_division=0)), 4)
        res['phish_rec'] = round(float(recall_score(y_true, preds, pos_label=1, zero_division=0)), 4)
        has_thr = (thr_info is not None and thr_info.get('status') == 'ok' and thr_info.get('thr_margin_empirical') is not None)
        thr_m = float(thr_info['thr_margin_empirical']) if has_thr else None
        thr_t95 = float(thr_info['thr_margin_tong95']) if (has_thr and thr_info.get('thr_margin_tong95') is not None) else None

        if len(np.unique(y_true)) == 2:
            res['pr_auc'] = round(float(average_precision_score(y_true, margins)), 4)
            res['roc_auc'] = round(float(roc_auc_score(y_true, margins)), 4)
            res['oracle_recall_at_fpr1pct'] = round(recall_at_fpr(y_true, margins, 0.01), 4)
            tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
            res['tp_p'] = f'{int(tp)}/{int(tp + fn)}'
            res['fp_n'] = f'{int(fp)}/{int(fp + tn)}'
            res['fpr_at_05'] = round(float(fp / max(fp + tn, 1)), 4)
            if thr_m is not None:
                p_thr = (margins > thr_m).astype(int)
                tn2, fp2, fn2, tp2 = confusion_matrix(y_true, p_thr, labels=[0, 1]).ravel()
                res['macro_f1_at_val_fpr1'] = round(float(f1_score(y_true, p_thr, average='macro', zero_division=0)), 4)
                res['rec_at_val_fpr1'] = round(float(tp2 / max(tp2 + fn2, 1)), 4)
                res['fpr_at_val_fpr1'] = round(float(fp2 / max(fp2 + tn2, 1)), 4)
                res['tp_p_at_val_fpr1'] = f'{int(tp2)}/{int(tp2 + fn2)}'
                res['fp_n_at_val_fpr1'] = f'{int(fp2)}/{int(fp2 + tn2)}'
                res['cp95_fpr_upper_rows'] = round(clopper_pearson_upper_95(int(fp2), int(fp2 + tn2)), 4)
            if thr_t95 is not None:
                p_t95 = (margins > thr_t95).astype(int)
                tn3, fp3, fn3, tp3 = confusion_matrix(y_true, p_t95, labels=[0, 1]).ravel()
                res['rec_at_tong95_fpr1'] = round(float(tp3 / max(tp3 + fn3, 1)), 4)
                res['fpr_at_tong95_fpr1'] = round(float(fp3 / max(fp3 + tn3, 1)), 4)
        else:
            if y_true[0] == 0:
                fp0 = int((preds == 1).sum())
                res['fpr_at_05'] = round(float(fp0 / len(y_true)), 4)
                if thr_m is not None:
                    fp1 = int((margins > thr_m).sum())
                    res['fpr_at_val_fpr1'] = round(float(fp1 / len(y_true)), 4)
                    res['fp_n_at_val_fpr1'] = f'{fp1}/{len(y_true)}'
                    res['cp95_fpr_upper_rows'] = round(clopper_pearson_upper_95(fp1, len(y_true)), 4)
            else:
                tp0 = int((preds == 1).sum())
                res['rec_at_05'] = round(float(tp0 / len(y_true)), 4)
                if thr_m is not None:
                    tp1 = int((margins > thr_m).sum())
                    res['rec_at_val_fpr1'] = round(float(tp1 / len(y_true)), 4)
                    res['tp_p_at_val_fpr1'] = f'{tp1}/{len(y_true)}'
                if thr_t95 is not None:
                    tp3 = int((margins > thr_t95).sum())
                    res['rec_at_tong95_fpr1'] = round(float(tp3 / len(y_true)), 4)
    else:
        f1s = f1_score(y_true, preds, labels=[0, 1, 2], average=None, zero_division=0)
        res['f1_valid'], res['f1_phishing'], res['f1_spam'] = round(float(f1s[0]), 4), round(float(f1s[1]), 4), round(float(f1s[2]), 4)
        res['confusion_3x3'] = confusion_matrix(y_true, preds, labels=[0, 1, 2]).tolist()
    return res


def evaluate_5_negative_strata(df_eval: pd.DataFrame, margins: np.ndarray, thr_margin: float, overall_tpr: float, urlless_tpr: float) -> dict:
    # Reports BOTH row-level FPR AND explicit cluster-any-FP rate (P(at least 1 FP in cluster)) + Clopper-Pearson 95% upper bounds!
    out = {}
    neg_df = df_eval.copy()
    neg_df['_fp'] = (margins > thr_margin).astype(int)

    strata_defs = [(st, neg_df[neg_df['neg_stratum'] == st]) for st in NEG_STRATA_5]
    pf_val = neg_df[neg_df['neg_stratum'] == 'phishfuzzer_valid']
    if len(pf_val) > 0:
        strata_defs.extend([
            ('phishfuzzer_valid__public', pf_val[pf_val['is_private_manual'] == 0]),
            ('phishfuzzer_valid__private_manual', pf_val[pf_val['is_private_manual'] == 1]),
            ('phishfuzzer_valid__seed', pf_val[pf_val['is_rephrased'] == 0]),
            ('phishfuzzer_valid__rephrased', pf_val[pf_val['is_rephrased'] == 1]),
        ])
    for name, g in strata_defs:
        n_rows = len(g)
        if n_rows == 0:
            out[name] = {'n_rows': 0, 'n_clusters': 0}
            continue
        fp_rows = int(g['_fp'].sum())
        fpr_rows = fp_rows / n_rows
        cl_any_fp = g.groupby('cluster_group_id')['_fp'].max()
        n_cl = len(cl_any_fp)
        fp_cl = int(cl_any_fp.sum())
        fpr_cl_any = fp_cl / max(n_cl, 1)
        out[name] = {
            'n_rows': n_rows, 'fp_rows': fp_rows, 'fpr_rows': round(fpr_rows, 5),
            'cp95_upper_rows': round(clopper_pearson_upper_95(fp_rows, n_rows), 5),
            'n_clusters': n_cl, 'fp_clusters_any': fp_cl, 'cluster_any_fp_rate': round(fpr_cl_any, 5),
            'cp95_upper_cluster_any_fp': round(clopper_pearson_upper_95(fp_cl, n_cl), 5),
            'prec_pi_1_10_overall_tpr': round(prevalence_adjusted_precision(overall_tpr, fpr_rows, 1.0 / 11.0), 4),
            'prec_pi_1_20_overall_tpr': round(prevalence_adjusted_precision(overall_tpr, fpr_rows, 1.0 / 21.0), 4),
            'prec_pi_1_10_urlless_tpr': round(prevalence_adjusted_precision(urlless_tpr, fpr_rows, 1.0 / 11.0), 4),
            'prec_pi_1_20_urlless_tpr': round(prevalence_adjusted_precision(urlless_tpr, fpr_rows, 1.0 / 21.0), 4),
        }
    return out


def compute_url_invariance_paired(
    df_eval: pd.DataFrame,
    m_can: np.ndarray,
    m_drop: np.ndarray,
    p_can: np.ndarray,
    p_drop: np.ndarray,
    thr_margin: float,
    external_input_diff_mask: np.ndarray | None = None,
    diff_scope_label: str = 'c1_384tok_and_tab16',
) -> dict:
    # ROUND-3B FIX: Reports token_changed, tabular_changed, and any_input_changed separately (and accepts TF-IDF diff mask for M0c!)
    m_url = (df_eval['url_status_4way'] == 'has_url_raw').to_numpy()
    if m_url.sum() == 0:
        return {'n_has_url_raw': 0, 'n_effective_input_diff': 0}

    can_list = df_eval['text_canonical'].tolist()
    drp_list = df_eval['text_url_dropped'].tolist()
    if external_input_diff_mask is not None:
        tok_changed = np.asarray(external_input_diff_mask, dtype=bool)
        tab_changed = np.zeros(len(df_eval), dtype=bool)
    else:
        tok_changed = np.array([encode_head_tail(tc) != encode_head_tail(td) for tc, td in zip(can_list, drp_list)], dtype=bool)
        tab_changed = np.array([
            float(np.max(np.abs(extract_16_features_vec(tc) - extract_16_features_vec(td)))) > 1e-6
            for tc, td in zip(can_list, drp_list)
        ], dtype=bool)
    any_changed = tok_changed | tab_changed
    m_eff = m_url & any_changed

    def _slice_stats(mask: np.ndarray) -> dict:
        if not mask.any():
            return {'n': 0}
        y = df_eval['label'].to_numpy()[mask]
        mc, md = m_can[mask], m_drop[mask]
        pc, pd_ = p_can[mask], p_drop[mask]
        diff = np.abs(pc - pd_)
        p05_c, p05_d = (mc > 0.0).astype(int), (md > 0.0).astype(int)
        pt_c, pt_d = (mc > thr_margin).astype(int), (md > thr_margin).astype(int)
        pos_m, neg_m = (y == 1), (y == 0)
        return {
            'n': int(mask.sum()),
            'n_clusters': int(df_eval.loc[mask, 'cluster_group_id'].nunique()),
            'paired_flip_rate_at_05': round(float((p05_c != p05_d).mean()), 4),
            'paired_flip_rate_at_val_fpr1': round(float((pt_c != pt_d).mean()), 4),
            'mean_abs_prob_diff': round(float(diff.mean()), 4),
            'p95_abs_prob_diff': round(float(np.percentile(diff, 95)), 4),
            'recall_can_at_val_fpr1': round(float(pt_c[pos_m].mean()), 4) if pos_m.any() else float('nan'),
            'recall_drop_at_val_fpr1': round(float(pt_d[pos_m].mean()), 4) if pos_m.any() else float('nan'),
            'fpr_can_at_val_fpr1': round(float(pt_c[neg_m].mean()), 4) if neg_m.any() else float('nan'),
            'fpr_drop_at_val_fpr1': round(float(pt_d[neg_m].mean()), 4) if neg_m.any() else float('nan'),
        }

    return {
        'diff_scope': diff_scope_label,
        'n_has_url_raw': int(m_url.sum()),
        'n_token_changed': int((m_url & tok_changed).sum()),
        'n_tabular_changed': int((m_url & tab_changed).sum()),
        'n_effective_input_diff': int(m_eff.sum()),
        'pct_has_url_raw_with_effective_diff': round(100.0 * float(m_eff.sum()) / max(int(m_url.sum()), 1), 2),
        'all_has_url_raw': _slice_stats(m_url),
        'effective_input_diff_only': _slice_stats(m_eff),
    }


def paired_cluster_bootstrap_m3_vs_m2b(
    df_test: pd.DataFrame,
    m_m2b_can: np.ndarray,
    m_m2b_drop: np.ndarray,
    p_m2b_can: np.ndarray,
    p_m2b_drop: np.ndarray,
    thr_m2b_margin: float,
    m_m3_can: np.ndarray,
    m_m3_drop: np.ndarray,
    p_m3_can: np.ndarray,
    p_m3_drop: np.ndarray,
    thr_m3_margin: float,
    B: int = BOOTSTRAP_B,
    seed: int = SEED,
) -> dict:
    # Pre-Registered Paired Cluster Bootstrap (B=1000 by cluster_group_id) on SOURCE-LABELED StrictPhish test
    rng_b = np.random.default_rng(seed)
    y = df_test['label'].to_numpy()
    u4 = df_test['url_status_4way'].to_numpy()
    cl_ids = df_test['cluster_group_id'].to_numpy()
    eff_diff = np.array([
        encode_head_tail(tc) != encode_head_tail(td)
        for tc, td in zip(df_test['text_canonical'].tolist(), df_test['text_url_dropped'].tolist())
    ], dtype=bool)

    cl_to_rows = defaultdict(list)
    for idx, cid in enumerate(cl_ids):
        cl_to_rows[cid].append(idx)
    cl_arrays = [np.array(cl_to_rows[c], dtype=np.int64) for c in sorted(cl_to_rows.keys())]
    n_cl = len(cl_arrays)

    def _compute_metrics(sel_idx: np.ndarray):
        ys, us, ed = y[sel_idx], u4[sel_idx], eff_diff[sel_idx]
        m2c, m2d = m_m2b_can[sel_idx], m_m2b_drop[sel_idx]
        m3c, m3d = m_m3_can[sel_idx], m_m3_drop[sel_idx]
        p2c, p2d = p_m2b_can[sel_idx], p_m2b_drop[sel_idx]
        p3c, p3d = p_m3_can[sel_idx], p_m3_drop[sel_idx]

        m_ul = (ys == 1) & (us == 'naturally_urlless')
        rec_ul_2 = float((m2c[m_ul] > thr_m2b_margin).mean()) if m_ul.any() else float('nan')
        rec_ul_3 = float((m3c[m_ul] > thr_m3_margin).mean()) if m_ul.any() else float('nan')

        m_pos = (ys == 1)
        rec_all_2 = float((m2c[m_pos] > thr_m2b_margin).mean()) if m_pos.any() else float('nan')
        rec_all_3 = float((m3c[m_pos] > thr_m3_margin).mean()) if m_pos.any() else float('nan')
        f1_2 = float(f1_score(ys, (m2c > 0.0).astype(int), average='macro', zero_division=0))
        f1_3 = float(f1_score(ys, (m3c > 0.0).astype(int), average='macro', zero_division=0))

        m_hu_eff = (us == 'has_url_raw') & ed
        flip_2 = float(((m2c[m_hu_eff] > thr_m2b_margin) != (m2d[m_hu_eff] > thr_m2b_margin)).mean()) if m_hu_eff.any() else float('nan')
        flip_3 = float(((m3c[m_hu_eff] > thr_m3_margin) != (m3d[m_hu_eff] > thr_m3_margin)).mean()) if m_hu_eff.any() else float('nan')
        mdiff_2 = float(np.abs(p2c[m_hu_eff] - p2d[m_hu_eff]).mean()) if m_hu_eff.any() else float('nan')
        mdiff_3 = float(np.abs(p3c[m_hu_eff] - p3d[m_hu_eff]).mean()) if m_hu_eff.any() else float('nan')

        return {
            'primary_delta_recall_naturally_urlless': rec_ul_3 - rec_ul_2,
            'delta_recall_overall_at_val_fpr1': rec_all_3 - rec_all_2,
            'delta_macro_f1': f1_3 - f1_2,
            'delta_flip_rate_effective_diff_at_val_fpr1': flip_3 - flip_2,
            'delta_mean_abs_prob_diff_effective': mdiff_3 - mdiff_2,
        }

    point = _compute_metrics(np.arange(len(df_test), dtype=np.int64))
    boot_vals = defaultdict(list)
    for _ in range(B):
        draw = rng_b.integers(0, n_cl, size=n_cl)
        sel = np.concatenate([cl_arrays[d] for d in draw])
        for k, v in _compute_metrics(sel).items():
            if not math.isnan(v):
                boot_vals[k].append(v)

    summary = {'label_source': 'source_labeled_test', 'B': B, 'n_test_clusters': n_cl, 'endpoints': {}}
    for k, pt in point.items():
        arr = np.array(boot_vals[k], dtype=np.float64)
        lo, hi = (float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))) if len(arr) else (float('nan'), float('nan'))
        p_le0 = float((arr <= 0.0).mean()) if len(arr) else float('nan')
        summary['endpoints'][k] = {
            'point_estimate': round(pt, 4) if not math.isnan(pt) else None,
            'ci95_low': round(lo, 4) if not math.isnan(lo) else None,
            'ci95_high': round(hi, 4) if not math.isnan(hi) else None,
            'p_boot_le_zero': round(p_le0, 4) if not math.isnan(p_le0) else None,
        }
    p_ep = summary['endpoints']['primary_delta_recall_naturally_urlless']
    f_ep = summary['endpoints']['delta_flip_rate_effective_diff_at_val_fpr1']
    summary['pre_registered_primary_pass'] = bool(p_ep['ci95_low'] is not None and p_ep['ci95_low'] > 0.0)
    summary['pre_registered_secondary_invariance_pass'] = bool(
        f_ep['ci95_high'] is not None and f_ep['ci95_high'] < 0.0 and
        p_ep['ci95_low'] is not None and p_ep['ci95_low'] > -0.005
    )
    return summary


def evaluate_verified_gold_paired_hook(
    preds_m2b_df: pd.DataFrame,
    preds_m3_df: pd.DataFrame,
    gold_csv_path: Path,
    private_key_path: Path,
    B: int = 1000,
    label_source_tag: str = 'verified_human_gold_strict_test',
    require_complete_match: bool = True,
) -> dict:
    # ROUND-3B FIX:
    # 1) Validates non-null unique keys on gold, key, M2b, M3 (REJECTS duplicate IDs that caused +1.00 reversal!).
    # 2) Projects predictions onto valid labeled gold IDs, LEFT-merges with validate='one_to_one', checks missing IDs per stratum!
    # 3) Counts clusters via nunique(), checks finite positive ht_weight & {0,1} decisions, labels superpopulation target!
    gold = pd.read_csv(gold_csv_path)
    key = pd.read_parquet(private_key_path)

    for tbl_name, tbl, kcol in [('gold', gold, 'row_id'), ('key', key, 'row_id'), ('preds_m2b', preds_m2b_df, 'row_id'), ('preds_m3', preds_m3_df, 'row_id')]:
        if tbl[kcol].isna().any():
            raise ValueError(f'{tbl_name} contains null {kcol}!')
        if not tbl[kcol].is_unique:
            raise ValueError(f'{tbl_name} contains duplicate {kcol} (n={len(tbl)}, nunique={tbl[kcol].nunique()})!')
    if not key['cluster_group_id'].is_unique:
        raise ValueError('Private gold key contains duplicate cluster_group_id!')

    n_selected = int(key['row_id'].nunique())
    merged = key.merge(gold[['audit_id', 'row_id', 'cluster_group_id', 'rater_label_4class']], on=['audit_id', 'row_id', 'cluster_group_id'], how='left', validate='one_to_one')
    if 'split_track_a_strict' in merged.columns:
        merged = merged[merged['split_track_a_strict'] == 'test'].copy()

    valid = merged[merged['rater_label_4class'].isin(['phishing', 'commercial_spam', 'legitimate'])].copy().reset_index(drop=True)
    n_labeled = int(valid['row_id'].nunique())
    if n_labeled == 0:
        return {'label_source': label_source_tag, 'n_selected': n_selected, 'n_labeled': 0, 'n_matched_both_models': 0}

    valid_ids = set(valid['row_id'].tolist())
    m2_sub = preds_m2b_df[preds_m2b_df['row_id'].isin(valid_ids)][['row_id', 'pred_val_fpr1pct']].rename(columns={'pred_val_fpr1pct': 'd2'})
    m3_sub = preds_m3_df[preds_m3_df['row_id'].isin(valid_ids)][['row_id', 'pred_val_fpr1pct']].rename(columns={'pred_val_fpr1pct': 'd3'})

    joined = valid.merge(m2_sub, on='row_id', how='left', validate='one_to_one').merge(m3_sub, on='row_id', how='left', validate='one_to_one')
    miss_m2 = int(joined['d2'].isna().sum())
    miss_m3 = int(joined['d3'].isna().sum())
    if require_complete_match and (miss_m2 > 0 or miss_m3 > 0):
        raise ValueError(f'Missing predictions for labeled gold rows: miss_m2b={miss_m2}, miss_m3={miss_m3}!')

    missing_by_stratum = {}
    if miss_m2 > 0 or miss_m3 > 0:
        m_any = joined['d2'].isna() | joined['d3'].isna()
        missing_by_stratum = joined.loc[m_any, 'audit_stratum_merged'].value_counts().to_dict()
        joined = joined[~m_any].reset_index(drop=True)

    w = joined['ht_weight'].to_numpy(dtype=np.float64)
    if not (np.all(np.isfinite(w)) and np.all(w > 0.0)):
        raise ValueError('ht_weight must be strictly finite and positive!')
    d2 = joined['d2'].to_numpy(dtype=np.float64)
    d3 = joined['d3'].to_numpy(dtype=np.float64)
    if not (set(np.unique(d2)).issubset({0.0, 1.0}) and set(np.unique(d3)).issubset({0.0, 1.0})):
        raise ValueError('Decisions d2/d3 must be strictly in {0, 1}!')

    joined['y_gold'] = (joined['rater_label_4class'] == 'phishing').astype(int)
    yg = joined['y_gold'].to_numpy()
    u4 = joined['url_status_4way'].to_numpy()
    n_matched_rows = int(joined['row_id'].nunique())
    n_matched_clusters = int(joined['cluster_group_id'].nunique())
    n_ver_ul_pos_cl = int(joined.loc[(yg == 1) & (u4 == 'naturally_urlless'), 'cluster_group_id'].nunique())
    all_clusters_sampled = bool('p_cluster' in joined.columns and np.allclose(joined['p_cluster'].to_numpy(), 1.0))

    def _ht_paired(idx_arr: np.ndarray):
        wi, ygi, u4i, d2i, d3i = w[idx_arr], yg[idx_arr], u4[idx_arr], d2[idx_arr], d3[idx_arr]
        m_ul, m_pos, m_neg = (ygi == 1) & (u4i == 'naturally_urlless'), (ygi == 1), (ygi == 0)
        d_ul = float(np.sum(wi[m_ul] * (d3i[m_ul] - d2i[m_ul])) / np.sum(wi[m_ul])) if m_ul.any() else float('nan')
        rec3_ul = float(np.sum(wi[m_ul] * d3i[m_ul]) / np.sum(wi[m_ul])) if m_ul.any() else float('nan')
        rec2_ul = float(np.sum(wi[m_ul] * d2i[m_ul]) / np.sum(wi[m_ul])) if m_ul.any() else float('nan')
        d_all = float(np.sum(wi[m_pos] * (d3i[m_pos] - d2i[m_pos])) / np.sum(wi[m_pos])) if m_pos.any() else float('nan')
        fpr3 = float(np.sum(wi[m_neg] * d3i[m_neg]) / np.sum(wi[m_neg])) if m_neg.any() else float('nan')
        fpr2 = float(np.sum(wi[m_neg] * d2i[m_neg]) / np.sum(wi[m_neg])) if m_neg.any() else float('nan')
        return d_ul, rec3_ul, rec2_ul, d_all, fpr3, fpr2

    pt = _ht_paired(np.arange(len(joined)))
    rng_g = np.random.default_rng(SEED)
    strata_idxs = [g.index.to_numpy() for _, g in joined.groupby('audit_stratum_merged')]
    b_dul, b_dall, b_fpr3 = [], [], []
    for _ in range(B):
        sel = np.concatenate([rng_g.choice(si, size=len(si), replace=True) for si in strata_idxs])
        du, _, _, da, f3, _ = _ht_paired(sel)
        if not math.isnan(du):
            b_dul.append(du)
        if not math.isnan(da):
            b_dall.append(da)
        if not math.isnan(f3):
            b_fpr3.append(f3)

    def _ci(vals):
        return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)] if vals else [None, None]

    return {
        'label_source': label_source_tag,
        'ci_target': 'superpopulation_future_clusters_stratified_with_replacement',
        'all_test_clusters_sampled_p_cluster_eq_1': all_clusters_sampled,
        'fpr_unit': 'email_level_ht_weighted_via_single_rep_per_cluster (distinct from cluster_any_fp_rate)',
        'n_selected_clusters': n_selected,
        'n_labeled_clusters': n_labeled,
        'n_matched_rows_both_models': n_matched_rows,
        'n_matched_clusters_both_models': n_matched_clusters,
        'missing_m2b': miss_m2, 'missing_m3': miss_m3, 'missing_by_stratum': missing_by_stratum,
        'n_verified_naturally_urlless_phish_clusters': n_ver_ul_pos_cl,
        'ht_paired_delta_recall_naturally_urlless': {'point': round(pt[0], 4) if not math.isnan(pt[0]) else None, 'ci95': _ci(b_dul)},
        'ht_m3_recall_naturally_urlless': round(pt[1], 4) if not math.isnan(pt[1]) else None,
        'ht_m2b_recall_naturally_urlless': round(pt[2], 4) if not math.isnan(pt[2]) else None,
        'ht_paired_delta_recall_all_pos': {'point': round(pt[3], 4) if not math.isnan(pt[3]) else None, 'ci95': _ci(b_dall)},
        'ht_m3_email_ht_fpr': {'point': round(pt[4], 4) if not math.isnan(pt[4]) else None, 'ci95': _ci(b_fpr3)},
        'ht_m2b_email_ht_fpr': round(pt[5], 4) if not math.isnan(pt[5]) else None,
    }


def split_pool_3role_disjoint(df_pool: pd.DataFrame, target_groups: set) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int, str]:
    # ROUND-3B FIX: Checks per-class cluster support BEFORE calling StratifiedGroupKFold (prevents ValueError on [0,0,1] / [0,0,1,1]!)
    n_before = len(df_pool)
    clean_pool = df_pool[~df_pool['cluster_group_id'].isin(target_groups)].reset_index(drop=True)
    n_removed = n_before - len(clean_pool)
    empty = clean_pool.iloc[:0].copy()

    n_cl = int(clean_pool['cluster_group_id'].nunique())
    if n_cl < 3 or clean_pool['label'].nunique() < 2:
        return clean_pool, empty, empty, n_removed, 'unestimable_insufficient_clusters_or_classes'

    # Check per-class distinct cluster support BEFORE StratifiedGroupKFold
    cls_cl_counts = clean_pool.groupby('label')['cluster_group_id'].nunique()
    min_cls_cl = int(cls_cl_counts.min())
    cls_row_counts = clean_pool['label'].value_counts()
    min_cls_rows = int(cls_row_counts.min())
    if min_cls_cl < 3 or min_cls_rows < 3:
        return clean_pool, empty, empty, n_removed, f'unestimable_low_minority_class_support (min_cls_clusters={min_cls_cl}, min_cls_rows={min_cls_rows})'

    n_sp = 8 if (not SMOKE_TEST_MODE and min_cls_cl >= 8 and n_cl >= 24) else min(min_cls_cl, min_cls_rows, 8)
    n_sp = max(3, n_sp)
    sgkf = StratifiedGroupKFold(n_splits=n_sp, shuffle=True, random_state=SEED)
    fids = np.zeros(len(clean_pool), dtype=int)
    for fi, (_, vi) in enumerate(sgkf.split(clean_pool, clean_pool['label'], groups=clean_pool['cluster_group_id'])):
        fids[vi] = fi
    d_tr = clean_pool[fids < n_sp - 2].reset_index(drop=True)
    d_vd = clean_pool[fids == n_sp - 2].reset_index(drop=True)
    d_vc = clean_pool[fids == n_sp - 1].reset_index(drop=True)

    for r_nm, d_r in [('train', d_tr), ('val_dev', d_vd), ('val_cal_c1', d_vc)]:
        assert not (set(d_r['cluster_group_id']) & target_groups), f'LOLO leak between target and {r_nm}!'
    assert not (set(d_tr['cluster_group_id']) & set(d_vd['cluster_group_id']))
    assert not (set(d_tr['cluster_group_id']) & set(d_vc['cluster_group_id']))
    assert not (set(d_vd['cluster_group_id']) & set(d_vc['cluster_group_id']))

    if len(d_tr) == 0 or len(d_vd) == 0 or len(d_vc) == 0:
        return d_tr, d_vd, d_vc, n_removed, 'unestimable_empty_role'
    if d_tr['label'].nunique() < 2 or d_vd['label'].nunique() < 2:
        return d_tr, d_vd, d_vc, n_removed, 'unestimable_single_class_train_or_dev'
    if int((d_vc['label'] == 0).sum()) == 0:
        return d_tr, d_vd, d_vc, n_removed, 'unestimable_no_negatives_in_val_cal'
    return d_tr, d_vd, d_vc, n_removed, 'ok'


def mean_domain_macro_f1(logits: np.ndarray, df_eval: pd.DataFrame, label_col: str, num_classes: int) -> float:
    preds = logits.argmax(axis=1)
    y = df_eval[label_col].to_numpy()
    if 'dataset' in df_eval.columns and df_eval['dataset'].nunique() > 1:
        return float(np.mean([f1_score(y[np.asarray(idx)], preds[np.asarray(idx)], average='macro', zero_division=0) for _, idx in df_eval.groupby('dataset').groups.items()]))
    return float(f1_score(y, preds, average='macro', zero_division=0))


def compute_template_reliability(df_test: pd.DataFrame, preds: np.ndarray, label_col: str = 'label_3class') -> dict:
    tmp = pd.DataFrame({'orig_id': df_test['orig_id'], 'ok': (preds == df_test[label_col].to_numpy()).astype(int)})
    g = tmp.groupby('orig_id')['ok'].agg(['sum', 'count'])
    g7 = g[g['count'] == 7]
    if len(g7) == 0:
        g7 = g
    return {
        'n_templates': int(len(g7)),
        'tsr_mean': round(float((g7['sum'] / g7['count']).mean()), 4),
        'conf_at_7_pct': round(float(100.0 * (g7['sum'] == g7['count']).mean()), 2),
        'tfs_at_7_pct': round(float(100.0 * (g7['sum'] == 0).mean()), 2),
    }


@torch.no_grad()
def predict_logits(model, df_eval: pd.DataFrame, scaler: StandardScaler, label_col: str = 'label', text_col: str = 'text_canonical', feat_prefix: str = 'f_', batch_size: int = 64):
    ds = DualViewEmailDataset(df_eval, scaler, label_col=label_col, is_train=False, text_col_eval=text_col, dual_view=False, feat_prefix=feat_prefix)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == 'cuda'), collate_fn=collate_dual_view)
    model.eval()
    all_logits = []
    t0 = time.time()
    for batch in dl:
        with amp_autocast():
            logits, _ = model(batch['input_ids_1'].to(DEVICE), batch['attention_mask_1'].to(DEVICE), batch['x_num_1'].to(DEVICE))
        if DEVICE.type == 'cuda':
            torch.cuda.synchronize()
        all_logits.append(logits.float().cpu().numpy())
    return np.concatenate(all_logits, axis=0), round(1000.0 * (time.time() - t0) / max(len(df_eval), 1), 2)


# === BUILT-IN 8-TEST SUITE (Covers EVERY Reviewer #2 Reproducer BEFORE Training!) ===
def run_c12_unit_tests(df_full_train: pd.DataFrame, run_neural_tests: bool = True):
    # Test 1: Explicit known feature drop after masking
    v_orig = extract_16_features_vec('URGENT! | Verify your password for $500 invoice immediately!')
    v_mask = extract_16_features_vec('<ENT> | Verify your <ENT> for <ENT> invoice <ENT>')
    for col_nm in ('f_excl_log', 'f_currency_cnt', 'f_cta_urgency', 'f_cta_credential'):
        idx_c = FEATURE_COLS.index(col_nm)
        assert v_mask[idx_c] < v_orig[idx_c], f'UnitTest1 FAIL: {col_nm} did not drop!'

    # Test 2: Explicitly select rows covering ALL 3 View-2 branches + verify x_num_2 max_abs_diff < 1e-5!
    parts = []
    m_mask = df_full_train['text_masked_view'].fillna('').str.len() >= 15
    if m_mask.any():
        parts.append(df_full_train[m_mask].iloc[:10])
    m_fuz = df_full_train['orig_id'].notna()
    if m_fuz.any():
        oid_vc = df_full_train.loc[m_fuz, 'orig_id'].value_counts()
        multi_oids = oid_vc[oid_vc > 1].index[:5]
        parts.append(df_full_train[df_full_train['orig_id'].isin(multi_oids)].iloc[:16])
    m_syn = (~m_mask) & (~m_fuz)
    if m_syn.any():
        parts.append(df_full_train[m_syn].iloc[:10])
    df_ut = pd.concat(parts, ignore_index=True).drop_duplicates(subset=['row_id']).reset_index(drop=True)
    sc = StandardScaler().fit(df_ut[FEATURE_COLS].fillna(0.0).to_numpy(dtype=np.float32))
    ds1 = DualViewEmailDataset(df_ut, sc, label_col='label', is_train=True, dual_view=True, pair_seed=SEED)
    ds2 = DualViewEmailDataset(df_ut, sc, label_col='label', is_train=True, dual_view=True, pair_seed=SEED)
    ds1.set_epoch(1); ds2.set_epoch(1)
    branches_seen, max_diff = set(), 0.0
    for i in range(len(df_ut)):
        v2a, x2a, bra, pa = ds1._get_view2(i)
        v2b, x2b, brb, pb = ds2._get_view2(i)
        assert v2a == v2b and pa == pb and np.array_equal(x2a, x2b), 'UnitTest2 FAIL: View-2 non-deterministic!'
        max_diff = max(max_diff, float(np.max(np.abs(x2a - scale_16_vec(extract_16_features_vec(v2a), sc)))))
        branches_seen.add(bra)
    assert max_diff < 1e-5, f'UnitTest2 FAIL: x_num_2 desync={max_diff}'
    if m_mask.any() and m_fuz.any() and m_syn.any():
        assert branches_seen == {'real_masked_pair', 'phishfuzzer_orig_id_peer', 'synthetic_urldrop_span_mask'}, f'UnitTest2 FAIL: missed branch {branches_seen}'

    # Test 3: Two real DataLoaders bit-identical batch & peer trace (M2b vs M3 guarantee!)
    g1, g2 = torch.Generator().manual_seed(SEED + 101), torch.Generator().manual_seed(SEED + 101)
    dl1 = DataLoader(ds1, batch_size=4, shuffle=True, generator=g1, drop_last=True, collate_fn=collate_dual_view)
    dl2 = DataLoader(ds2, batch_size=4, shuffle=True, generator=g2, drop_last=True, collate_fn=collate_dual_view)
    for b1, b2 in zip(dl1, dl2):
        assert b1['row_ids'] == b2['row_ids'] and b1['peer_row_ids'] == b2['peer_row_ids']
        assert torch.equal(b1['input_ids_2'], b2['input_ids_2']) and torch.equal(b1['x_num_2'], b2['x_num_2'])

    # Test 4: Reviewer #2 Reproducers — 299 saturated negs, 1-cluster, None clusters, NaN clusters, alpha=0.001 min_n=2995!
    sat_logits = np.tile(np.array([[0.0, 20.0]], dtype=np.float32), (299, 1))
    sat_labels = np.zeros(299, dtype=np.int64)
    sat_cl = np.array([f'c_{i}' for i in range(299)])
    ti = fit_val_cal_fpr_threshold(sat_logits, sat_labels, sat_cl, temperature=1.0, max_fpr=0.01)
    assert ti['status'] == 'ok' and ti['tong95_j_max_fp'] == 0 and ti['thr_margin_tong95'] is not None
    assert int((calibrated_margin(sat_logits, 1.0) > ti['thr_margin_empirical']).sum()) == 0
    # Same 299 rows, 1 cluster -> insufficient + thr_margin_tong95 is None!
    ti_1cl = fit_val_cal_fpr_threshold(sat_logits, sat_labels, np.array(['same'] * 299), temperature=1.0, max_fpr=0.01)
    assert ti_1cl['n_neg_clusters'] == 1 and ti_1cl['thr_margin_tong95'] is None
    # None or NaN cluster IDs -> MUST NOT certify!
    ti_none = fit_val_cal_fpr_threshold(sat_logits, sat_labels, None, temperature=1.0, max_fpr=0.01)
    assert ti_none['tong95_status'] == 'unestimable_missing_cluster_ids' and ti_none['thr_margin_tong95'] is None
    ti_nan = fit_val_cal_fpr_threshold(sat_logits, sat_labels, np.full(299, np.nan), temperature=1.0, max_fpr=0.01)
    assert ti_nan['tong95_status'] == 'unestimable_null_or_nan_cluster_ids' and ti_nan['thr_margin_tong95'] is None
    # Dynamic min_n_required for alpha=0.001, delta=0.05 -> 2995!
    ti_001 = fit_val_cal_fpr_threshold(np.zeros((500, 2)), np.zeros(500), np.array([f'c_{i}' for i in range(500)]), 1.0, max_fpr=0.001, delta_conf=0.05)
    assert ti_001['tong95_min_clusters_required'] == 2995 and ti_001['thr_margin_tong95'] is None
    assert tong_order_stat_max_fp(298, 0.01, 0.05) is None and tong_order_stat_max_fp(299, 0.01, 0.05) == 0 and tong_order_stat_max_fp(473, 0.01, 0.05) == 1
    assert clopper_pearson_upper_95(0, 299) <= 0.01 and clopper_pearson_upper_95(1, 473) <= 0.01

    # Test 5: Prevalence-adjusted Precision arithmetic
    assert abs(prevalence_adjusted_precision(0.90, 0.01, 1.0 / 11.0) - (0.90 / 1.00)) < 1e-9

    # Test 6: Reviewer #2 Reproducers — 2-cluster, [0,0,1], and [0,0,1,1] LOLO pools MUST return unestimable (zero ValueError!)
    for df_path in [
        pd.DataFrame({'cluster_group_id': ['A'] * 6 + ['B'] * 6, 'label': [0, 1] * 6}),
        pd.DataFrame({'cluster_group_id': ['A', 'B', 'C'], 'label': [0, 0, 1]}),
        pd.DataFrame({'cluster_group_id': ['A', 'B', 'C', 'D'], 'label': [0, 0, 1, 1]}),
    ]:
        _, _, _, _, st_path = split_pool_3role_disjoint(df_path, set())
        assert st_path != 'ok', f'UnitTest6 FAIL: pathological LOLO pool returned {st_path}!'

    # Test 7: Reviewer #2 Reproducers — Gold hook (valid Δ=0.0 + duplicate-ID/missing-ID REJECTED!)
    tmp_dir = OUT_DIR / '_ut_gold'
    tmp_dir.mkdir(exist_ok=True)
    pd.DataFrame([
        {'audit_id': 'G1', 'row_id': 10, 'cluster_group_id': 'c1', 'rater_label_4class': 'phishing'},
        {'audit_id': 'G2', 'row_id': 20, 'cluster_group_id': 'c2', 'rater_label_4class': 'phishing'},
    ]).to_csv(tmp_dir / 'g.csv', index=False)
    pd.DataFrame([
        {'audit_id': 'G1', 'row_id': 10, 'cluster_group_id': 'c1', 'split_track_a_strict': 'test', 'audit_stratum_merged': 's1', 'url_status_4way': 'naturally_urlless', 'ht_weight': 1.0},
        {'audit_id': 'G2', 'row_id': 20, 'cluster_group_id': 'c2', 'split_track_a_strict': 'test', 'audit_stratum_merged': 's1', 'url_status_4way': 'naturally_urlless', 'ht_weight': 1.0},
    ]).to_parquet(tmp_dir / 'k.parquet', index=False)
    p2_ok = pd.DataFrame([{'row_id': 10, 'pred_val_fpr1pct': 0}, {'row_id': 20, 'pred_val_fpr1pct': 1}])
    p3_ok = pd.DataFrame([{'row_id': 10, 'pred_val_fpr1pct': 1}, {'row_id': 20, 'pred_val_fpr1pct': 0}])
    gh = evaluate_verified_gold_paired_hook(p2_ok, p3_ok, tmp_dir / 'g.csv', tmp_dir / 'k.parquet', B=20, label_source_tag='unit_test')
    assert gh['ht_paired_delta_recall_naturally_urlless']['point'] == 0.0 and gh['n_verified_naturally_urlless_phish_clusters'] == 2
    # Duplicate ID 10 + missing ID 20 MUST raise ValueError!
    p3_dup = pd.DataFrame([{'row_id': 10, 'pred_val_fpr1pct': 1}, {'row_id': 10, 'pred_val_fpr1pct': 1}])
    try:
        evaluate_verified_gold_paired_hook(p2_ok, p3_dup, tmp_dir / 'g.csv', tmp_dir / 'k.parquet', B=10)
        raise AssertionError('UnitTest7 FAIL: duplicate row_id was NOT rejected!')
    except ValueError:
        pass

    # Test 8: Inference metadata invariance + offline-vs-serving raw email token & feature parity
    if run_neural_tests:
        seed_everything(SEED)
        m_tmp = InvariantDualViewPhishNet(BACKBONE, len(FEATURE_COLS), 2, use_tabular=True).to(DEVICE)
        sub = df_ut.iloc[:8].copy().reset_index(drop=True)
        sub_scr = sub.copy()
        sub_scr['dataset'], sub_scr['source'], sub_scr['sub_corpus'], sub_scr['orig_id'], sub_scr['label'] = 'x', 'y', 'z', 999999, 1 - sub_scr['label']
        l1, _ = predict_logits(m_tmp, sub, sc, 'label', 'text_canonical', 'recompute', batch_size=4)
        l2, _ = predict_logits(m_tmp, sub_scr, sc, 'label', 'text_canonical', 'recompute', batch_size=4)
        assert float(np.max(np.abs(l1 - l2))) == 0.0, 'UnitTest8 FAIL: metadata invariance violated!'
        # Offline vs serving parity on raw email
        raw_s, raw_b = 'Urgent Invoice 2025', 'Send payment to alice@example.com or visit https://evil.test/pay immediately!'
        can_off = canonicalize_raw_serving(raw_s, raw_b)
        res_srv = infer_single_email(m_tmp, sc, 1.0, raw_s, raw_b, already_canonical=False)
        res_off = infer_single_email(m_tmp, sc, 1.0, '', can_off, already_canonical=True)
        assert res_srv['token_ids'] == res_off['token_ids']
        assert float(np.max(np.abs(res_srv['x_num'] - res_off['x_num']))) == 0.0
        del m_tmp
        if DEVICE.type == 'cuda':
            torch.cuda.empty_cache()

    print(f'[ALL 8 C1.2.1 UNIT TESTS PASS] x_num_2_diff={max_diff:.2e} | branches={sorted(branches_seen)} | sat299_fp=0 | tong95_299=0 | gold_delta=0.0 | neural={run_neural_tests}')


def compute_exact_planned_steps(n_rows: int, micro_bs: int, grad_accum: int, epochs: int) -> int:
    # Exact match to DataLoader(drop_last=True) + flush-at-epoch-end policy!
    n_micro = n_rows // max(micro_bs, 1)
    steps_per_ep = max(math.ceil(n_micro / grad_accum), 1)
    return steps_per_ep * epochs


def train_c1_model(
    df_train: pd.DataFrame,
    df_val_dev: pd.DataFrame,
    df_val_cal: pd.DataFrame,
    num_classes: int = 2,
    label_col: str = 'label',
    text_col_train: str = 'text_canonical',
    use_tabular: bool = True,
    use_dual_view: bool = True,
    lambda_kl: float = LAMBDA_KL,
    lambda_cos: float = LAMBDA_COS,
    epochs: int = 3,
    max_optimizer_steps: int | None = None,
    run_name: str = 'run',
    save_ckpt_path: Path | None = None,
):
    seed_everything(SEED)
    if SMOKE_TEST_MODE:
        df_train = df_train.sample(n=min(48, len(df_train)), random_state=SEED).reset_index(drop=True)
        df_val_dev = df_val_dev.sample(n=min(24, len(df_val_dev)), random_state=SEED).reset_index(drop=True)
        df_val_cal = df_val_cal.sample(n=min(24, len(df_val_cal)), random_state=SEED).reset_index(drop=True)
        epochs = 1

    scaler = StandardScaler().fit(df_train[FEATURE_COLS].fillna(0.0).to_numpy(dtype=np.float32))
    feat_pref_eval = 'f_' if text_col_train == 'text_canonical' else 'recompute'
    df_val_dev_eval, val_dev_ucol = ensure_url_dropped_col(df_val_dev, text_col_train)
    ds_tr = DualViewEmailDataset(df_train, scaler, label_col=label_col, is_train=True, text_col_eval=text_col_train, dual_view=use_dual_view, feat_prefix=feat_pref_eval, pair_seed=SEED)
    pairing_stats = ds_tr.summarize_pairing_stats()

    counts = np.bincount(df_train[label_col].astype(int).to_numpy(), minlength=num_classes).astype(np.float32)
    cw_tensor = torch.tensor(np.clip(counts.sum() / (num_classes * np.maximum(counts, 1.0)), 0.5, 3.0), dtype=torch.float32, device=DEVICE)

    base_model = InvariantDualViewPhishNet(BACKBONE, len(FEATURE_COLS), num_classes, use_tabular=use_tabular).to(DEVICE)
    model = nn.DataParallel(base_model) if N_GPUS > 1 else base_model

    backbone_params, head_params = [], []
    for n, p in base_model.named_parameters():
        if p.requires_grad:
            (backbone_params if n.startswith('encoder.') else head_params).append(p)
    optimizer = torch.optim.AdamW([
        {'params': backbone_params, 'lr': LR_BACKBONE, 'weight_decay': WEIGHT_DECAY},
        {'params': head_params, 'lr': LR_HEAD, 'weight_decay': WEIGHT_DECAY},
    ])

    steps_per_ep = max(math.ceil((len(df_train) // max(MICRO_BS, 1)) / GRAD_ACCUM), 1)
    planned_steps = max_optimizer_steps if max_optimizer_steps is not None else compute_exact_planned_steps(len(df_train), MICRO_BS, GRAD_ACCUM, epochs)
    max_epochs = epochs if max_optimizer_steps is None else max(epochs, math.ceil(max_optimizer_steps / steps_per_ep) + 1)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(planned_steps * WARMUP_RATIO), max(planned_steps, 1))
    grad_scaler = make_grad_scaler()

    best_score, best_state, opt_steps_done, last_len_dl = -1.0, None, 0, 0
    print(f'\n=== Training [{run_name}] | train={len(df_train):,} | val_dev={len(df_val_dev):,} | val_cal={len(df_val_cal):,} | tab={use_tabular} | dual={use_dual_view} | target_steps={planned_steps} ===')
    for ep in range(1, max_epochs + 1):
        t_ep = time.time()
        ds_tr.set_epoch(ep)
        g_dl = torch.Generator().manual_seed(SEED + ep * 101)
        dl_tr = DataLoader(ds_tr, batch_size=MICRO_BS, shuffle=True, generator=g_dl, num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == 'cuda'), drop_last=True, collate_fn=collate_dual_view)
        last_len_dl = len(dl_tr)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        run_loss, n_micro = 0.0, 0
        for step, batch in enumerate(dl_tr, 1):
            y = batch['labels'].to(DEVICE, non_blocking=True)
            with amp_autocast():
                z1, h1 = model(batch['input_ids_1'].to(DEVICE), batch['attention_mask_1'].to(DEVICE), batch['x_num_1'].to(DEVICE))
                if use_dual_view:
                    z2, h2 = model(batch['input_ids_2'].to(DEVICE), batch['attention_mask_2'].to(DEVICE), batch['x_num_2'].to(DEVICE))
                    loss = compute_c1_loss(z1, h1, y, cw_tensor, z2, h2, lambda_kl=lambda_kl, lambda_cos=lambda_cos)
                else:
                    loss = compute_c1_loss(z1, h1, y, cw_tensor)
                loss = loss / GRAD_ACCUM
            grad_scaler.scale(loss).backward()
            run_loss += float(loss.item()) * GRAD_ACCUM
            n_micro += 1
            if step % GRAD_ACCUM == 0 or step == len(dl_tr):
                grad_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
                grad_scaler.step(optimizer)
                grad_scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                opt_steps_done += 1
                if max_optimizer_steps is not None and opt_steps_done >= max_optimizer_steps:
                    break

        vd_can, vd_ms = predict_logits(model, df_val_dev_eval, scaler, label_col=label_col, text_col=text_col_train, feat_prefix=feat_pref_eval)
        vd_nod, _ = predict_logits(model, df_val_dev_eval, scaler, label_col=label_col, text_col=val_dev_ucol, feat_prefix='recompute')
        sel_score = 0.5 * (mean_domain_macro_f1(vd_can, df_val_dev_eval, label_col, num_classes) + mean_domain_macro_f1(vd_nod, df_val_dev_eval, label_col, num_classes))
        print(f'  Epoch {ep} ({time.time()-t_ep:.1f}s) | opt_steps={opt_steps_done} | loss={run_loss/max(n_micro,1):.4f} | sel={sel_score:.4f} | {vd_ms}ms')
        if sel_score > best_score:
            best_score = sel_score
            best_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
        if max_optimizer_steps is not None and opt_steps_done >= max_optimizer_steps:
            break

    base_model.load_state_dict(best_state)
    vc_logits, _ = predict_logits(model, df_val_cal, scaler, label_col=label_col, text_col=text_col_train, feat_prefix=feat_pref_eval)
    vc_y = df_val_cal[label_col].to_numpy()
    temp = fit_temperature(vc_logits, vc_y)
    thr_info = fit_val_cal_fpr_threshold(vc_logits, vc_y, df_val_cal['cluster_group_id'].to_numpy(), temp, 0.01) if num_classes == 2 else {'status': 'multiclass'}
    vc_cal_audit = evaluate_predictions(vc_logits, vc_y, temp, num_classes, thr_info=thr_info if num_classes == 2 else None)
    vc_cal_audit.update({
        'val_cal_pos_rate': round(float((vc_y == 1).mean()), 4) if num_classes == 2 else None,
        'temperature': round(temp, 4),
        'threshold_info': thr_info,
        'optimizer_steps_executed': opt_steps_done,
        'len_train_loader': last_len_dl,
        'forward_passes_per_step': 2 if use_dual_view else 1,
    })

    if save_ckpt_path is not None:
        torch.save({
            'state_dict': best_state, 'vocab_size': VOCAB_SIZE, 'special_tokens': ['<URL>', '<ENT>'],
            'temperature': temp, 'threshold_info': thr_info,
            'scaler_mean': scaler.mean_.tolist(), 'scaler_scale': scaler.scale_.tolist(),
            'feature_cols': FEATURE_COLS, 'optimizer_steps_executed': opt_steps_done,
            'session_mode': SESSION_MODE, 'run_name': run_name,
            'train_split_sha256': split_row_ids_sha256(df_train),
            'len_train_loader': last_len_dl, 'grad_accum': GRAD_ACCUM, 'drop_last': True,
        }, save_ckpt_path)
    return model, scaler, temp, thr_info, vc_cal_audit, pairing_stats


print('C1.2.1 Calibration, Tong95, Effective Flip, Paired Gold HT & Training Loop ready.')

# ==================== CELL 4 (c12-eval-helpers) ====================
# 4. Load StrictPhish Splits & Run Mandatory 8-Test Suite
results_summary = {'session_mode': SESSION_MODE, 'smoke_test_mode': SMOKE_TEST_MODE, 'offline_cpu_mode': OFFLINE_CPU_MODE}

tr_strict = pd.read_parquet(DATA_DIR / 'track_a_strict_phish/train_balanced.parquet')
vd_strict = pd.read_parquet(DATA_DIR / 'track_a_strict_phish/val_dev_balanced.parquet')
vc_strict = pd.read_parquet(DATA_DIR / 'track_a_strict_phish/val_cal_c1.parquet')
vc2_strict = pd.read_parquet(DATA_DIR / 'track_a_strict_phish/val_c2_tune.parquet')
te_strict = pd.read_parquet(DATA_DIR / 'track_a_strict_phish/test.parquet')

_r5 = {'tr': tr_strict, 'vd': vd_strict, 'vc': vc_strict, 'vc2': vc2_strict, 'te': te_strict}
_rn = list(_r5.keys())
for _i in range(len(_rn)):
    for _j in range(_i + 1, len(_rn)):
        assert not (set(_r5[_rn[_i]]['cluster_group_id']) & set(_r5[_rn[_j]]['cluster_group_id'])), f'Role leak {_rn[_i]}/{_rn[_j]}'
print(f'[5-Role Disjoint Verified] tr={len(tr_strict):,} | vd={len(vd_strict):,} | vc={len(vc_strict):,} | vc2={len(vc2_strict):,} | te={len(te_strict):,}')

run_c12_unit_tests(tr_strict, run_neural_tests=(not OFFLINE_CPU_MODE))

STRESS_SPECS = {
    'unseen_8llm_ham_fpr': ('stress_tests/unseen_8llm_ham_fpr_audit.parquet', 'text_canonical', 'f_'),
    'naturally_urlless_modern': ('stress_tests/naturally_urlless_modern_test.parquet', 'text_url_dropped', 'recompute'),
    'naturally_urlless_all': ('stress_tests/naturally_urlless_all_test.parquet', 'text_url_dropped', 'recompute'),
    'masked_8llm_zeroshot': ('stress_tests/anti_pluto_masked_8llm_zeroshot_test.parquet', 'text_masked_view', 'recompute'),
    'unicode_obf_raw': ('stress_tests/unicode_obfuscated_500_test.parquet', 'text_obfuscated_raw', 'obf_f_'),
    'unicode_obf_resanitized': ('stress_tests/unicode_obfuscated_500_test.parquet', 'text_obfuscated_resanitized', 'resan_f_'),
    'residual_evasion_raw': ('stress_tests/residual_evasion_500_test.parquet', 'text_residual_evasion_raw', 'evas_f_'),
    'residual_evasion_resanitized': ('stress_tests/residual_evasion_500_test.parquet', 'text_residual_evasion_resanitized', 'evas_resan_f_'),
}
stress_dfs = {k: (pd.read_parquet(DATA_DIR / rel), col, fp) for k, (rel, col, fp) in STRESS_SPECS.items() if (DATA_DIR / rel).exists()}


def evaluate_full_track_a_suite(model, scaler, temp, thr_info: dict, df_te: pd.DataFrame, run_meta: dict):
    l_can, ms_can = predict_logits(model, df_te, scaler, 'label', 'text_canonical', 'f_')
    l_drop, _ = predict_logits(model, df_te, scaler, 'label', 'text_url_dropped', 'recompute')
    m_can, m_drop = calibrated_margin(l_can, temp), calibrated_margin(l_drop, temp)
    p_can = F.softmax(torch.tensor(l_can, dtype=torch.float64) / temp, dim=-1).numpy()[:, 1]
    p_drop = F.softmax(torch.tensor(l_drop, dtype=torch.float64) / temp, dim=-1).numpy()[:, 1]
    y_te = df_te['label'].to_numpy()
    thr_m = float(thr_info['thr_margin_empirical'])

    ev_can = evaluate_predictions(l_can, y_te, temp, 2, thr_info=thr_info)
    ev_drop = evaluate_predictions(l_drop, y_te, temp, 2, thr_info=thr_info)
    m_ul = (y_te == 1) & (df_te['url_status_4way'].to_numpy() == 'naturally_urlless')
    ev_ul = evaluate_predictions(l_can[m_ul], y_te[m_ul], temp, 2, thr_info=thr_info) if m_ul.any() else {'n': 0}

    res = {
        **run_meta, 'latency_ms_per_email': ms_can,
        'test_full_canonical': ev_can, 'test_full_url_dropped': ev_drop,
        'primary_naturally_urlless_phish': ev_ul,
        'url_invariance_paired': compute_url_invariance_paired(df_te, m_can, m_drop, p_can, p_drop, thr_m),
        'negative_strata_5way': evaluate_5_negative_strata(df_te, m_can, thr_m, float(ev_can.get('rec_at_val_fpr1', 0.0)), float(ev_ul.get('rec_at_val_fpr1', 0.0))),
    }
    if 'is_near_train_cos50' in df_te.columns:
        m_cl = (df_te['is_near_train_cos50'].to_numpy() == 0)
        res['test_clean_cos_lt_50'] = evaluate_predictions(l_can[m_cl], y_te[m_cl], temp, 2, thr_info=thr_info) if m_cl.any() else {'n': 0}
        res['test_near_train_diagnostic'] = evaluate_predictions(l_can[~m_cl], y_te[~m_cl], temp, 2, thr_info=thr_info) if (~m_cl).any() else {'n': 0}
    for sk, (sdf, scol, fp) in stress_dfs.items():
        if len(sdf) == 0:
            res[sk] = {'n': 0}; continue
        sl, _ = predict_logits(model, sdf, scaler, 'label', scol, feat_prefix=fp)
        res[sk] = evaluate_predictions(sl, sdf['label'].to_numpy(), temp, 2, thr_info=thr_info)
        if sk == 'unicode_obf_resanitized' and 'exact_recovery_by_c5' in sdf.columns:
            res['c5_unicode_exact_recovery_rate'] = round(float(sdf['exact_recovery_by_c5'].mean()), 4)
            mr = (sdf['exact_recovery_by_c5'].to_numpy() == 0)
            res['unicode_c5_residual_unrecovered_only'] = evaluate_predictions(sl[mr], sdf['label'].to_numpy()[mr], temp, 2, thr_info=thr_info) if mr.any() else {'n': 0}
    return res, l_can, l_drop


def export_c2_contract_17col(df_part: pd.DataFrame, raw_logits: np.ndarray, temp: float, thr_info: dict, out_path: Path):
    probs_cal = F.softmax(torch.tensor(raw_logits, dtype=torch.float64) / float(temp), dim=-1).numpy()
    margins = calibrated_margin(raw_logits, temp)
    thr_m = float(thr_info['thr_margin_empirical'])
    thr_p = float(thr_info['thr_prob_empirical'])
    ent = -(probs_cal * np.log(np.clip(probs_cal, 1e-8, 1.0))).sum(axis=1)
    out_df = pd.DataFrame({
        'row_id': df_part['row_id'].astype(np.int64).to_numpy(),
        'cluster_group_id': df_part['cluster_group_id'].astype(str).to_numpy(),
        'dataset': df_part['dataset'].astype(str).to_numpy(),
        'source': df_part['source'].astype(str).to_numpy(),
        'sub_corpus': df_part['sub_corpus'].astype(str).to_numpy(),
        'label': df_part['label'].astype(np.int64).to_numpy(),
        'url_status_4way': df_part['url_status_4way'].astype(str).to_numpy(),
        'is_truly_url_less': df_part['is_truly_url_less'].astype(np.int64).to_numpy(),
        'text_canonical': df_part['text_canonical'].astype(str).to_numpy(),
        'text_url_dropped': df_part['text_url_dropped'].astype(str).to_numpy(),
        'logit_0': raw_logits[:, 0].astype(np.float32),
        'logit_1': raw_logits[:, 1].astype(np.float32),
        'prob_phish_cal': probs_cal[:, 1].astype(np.float32),
        'entropy': ent.astype(np.float32),
        'pred': probs_cal.argmax(axis=1).astype(np.int64),
        'pred_val_fpr1pct': (margins > thr_m).astype(np.int64),  # strict '>' on float64 margin!
        'thr_val_fpr1pct': np.full(len(df_part), thr_p, dtype=np.float32),
    })
    assert list(out_df.columns) == C2_CONTRACT_COLS_17
    out_df.to_parquet(out_path, index=False)
    print(f'  Exported 17-col C2 contract parquet: {out_path.name} ({len(out_df):,} rows)')
    return out_df

# ==================== CELL 5 (c12-session0) ====================
# 5. SESSION_0A_CPU_ONLY_OFFLINE & SESSION_0_CPU_AND_T4_BENCH: M0a..M0d CPU Diagnostics + Optional 200-Step T4 Benchmark
if SESSION_MODE in ('SESSION_0A_CPU_ONLY_OFFLINE', 'SESSION_0_CPU_AND_T4_BENCH'):
    y_tr, y_vc, y_te = tr_strict['label'].to_numpy(), vc_strict['label'].to_numpy(), te_strict['label'].to_numpy()
    cl_vc = vc_strict['cluster_group_id'].to_numpy()

    def _fit_eval_cpu_lr(clf, X_tr, X_vc, X_te, name: str):
        clf.fit(X_tr, y_tr)
        vc_l = np.log(np.clip(clf.predict_proba(X_vc), 1e-7, 1.0))
        te_l = np.log(np.clip(clf.predict_proba(X_te), 1e-7, 1.0))
        temp = fit_temperature(vc_l, y_vc)
        thr_info = fit_val_cal_fpr_threshold(vc_l, y_vc, cl_vc, temp, 0.01)
        m_te = calibrated_margin(te_l, temp)
        ev = evaluate_predictions(te_l, y_te, temp, 2, thr_info=thr_info)
        m_ul = (y_te == 1) & (te_strict['url_status_4way'].to_numpy() == 'naturally_urlless')
        ev_ul = evaluate_predictions(te_l[m_ul], y_te[m_ul], temp, 2, thr_info=thr_info) if m_ul.any() else {'n': 0}
        strata = evaluate_5_negative_strata(te_strict, m_te, float(thr_info['thr_margin_empirical']), float(ev.get('rec_at_val_fpr1', 0.0)), float(ev_ul.get('rec_at_val_fpr1', 0.0)))
        res = {'temperature': round(temp, 4), 'threshold_info': thr_info, 'test_canonical': ev, 'naturally_urlless_phish': ev_ul, 'negative_strata_5way': strata}
        results_summary[name] = res
        save_results_incremental(results_summary)
        print(f'[{name}] MacroF1={ev["macro_f1"]} | Rec@FPR1%={ev.get("rec_at_val_fpr1")} | URLlessRec={ev_ul.get("rec_at_val_fpr1")} | Tong95={thr_info["tong95_status"]}')
        return res

    ohe = OneHotEncoder(handle_unknown='ignore')
    _fit_eval_cpu_lr(LogisticRegression(max_iter=400, class_weight='balanced'), ohe.fit_transform(tr_strict[['source']]), ohe.transform(vc_strict[['source']]), ohe.transform(te_strict[['source']]), 'M0a_SourceOnly_LR')

    sc_m0 = StandardScaler()
    _fit_eval_cpu_lr(LogisticRegression(max_iter=400, class_weight='balanced'), sc_m0.fit_transform(tr_strict[FEATURE_COLS].fillna(0.0).to_numpy(dtype=np.float32)), sc_m0.transform(vc_strict[FEATURE_COLS].fillna(0.0).to_numpy(dtype=np.float32)), sc_m0.transform(te_strict[FEATURE_COLS].fillna(0.0).to_numpy(dtype=np.float32)), 'M0b_Tabular16_LR')

    vec_w = TfidfVectorizer(max_features=30000, ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32)
    vec_c = TfidfVectorizer(max_features=20000, analyzer='char_wb', ngram_range=(3, 5), min_df=3, sublinear_tf=True, dtype=np.float32)
    X_tr_wc = hstack([vec_w.fit_transform(tr_strict['text_canonical'].fillna('')), vec_c.fit_transform(tr_strict['text_canonical'].fillna(''))])
    X_vc_wc = hstack([vec_w.transform(vc_strict['text_canonical'].fillna('')), vec_c.transform(vc_strict['text_canonical'].fillna(''))])
    X_te_wc = hstack([vec_w.transform(te_strict['text_canonical'].fillna('')), vec_c.transform(te_strict['text_canonical'].fillna(''))])
    clf_wc = LogisticRegression(max_iter=500, C=2.0, class_weight='balanced')
    m0c = _fit_eval_cpu_lr(clf_wc, X_tr_wc, X_vc_wc, X_te_wc, 'M0c_TFIDF_WordChar_LR')

    X_te_drop = hstack([vec_w.transform(te_strict['text_url_dropped'].fillna('')), vec_c.transform(te_strict['text_url_dropped'].fillna(''))])
    lc_wc = np.log(np.clip(clf_wc.predict_proba(X_te_wc), 1e-7, 1.0))
    ld_wc = np.log(np.clip(clf_wc.predict_proba(X_te_drop), 1e-7, 1.0))
    pc_wc = F.softmax(torch.tensor(lc_wc, dtype=torch.float64) / m0c['temperature'], dim=-1).numpy()[:, 1]
    pd_wc = F.softmax(torch.tensor(ld_wc, dtype=torch.float64) / m0c['temperature'], dim=-1).numpy()[:, 1]
    tfidf_diff = np.asarray((X_te_wc - X_te_drop).multiply(X_te_wc - X_te_drop).sum(axis=1)).ravel() > 1e-12
    results_summary['M0c_TFIDF_WordChar_LR']['url_invariance_paired'] = compute_url_invariance_paired(
        te_strict, calibrated_margin(lc_wc, m0c['temperature']), calibrated_margin(ld_wc, m0c['temperature']),
        pc_wc, pd_wc, float(m0c['threshold_info']['thr_margin_empirical']),
        external_input_diff_mask=tfidf_diff, diff_scope_label='m0c_tfidf_vector_diff',
    )

    lodo_dir, ood_dir = DATA_DIR / 'lodo_legacy_4dual', DATA_DIR / 'lodo_pure_phishing_ood'
    if lodo_dir.exists():
        dual_dfs = {p.stem: pd.read_parquet(p) for p in sorted(lodo_dir.glob('*.parquet'))}
        ood_dfs = {p.stem: pd.read_parquet(p) for p in sorted(ood_dir.glob('*.parquet'))} if ood_dir.exists() else {}
        lodo_res = {}
        for held in sorted(dual_dfs.keys()):
            df_te_l = dual_dfs[held]
            tgt_g = set(df_te_l['cluster_group_id'])
            df_tr_l = pd.concat([d for k, d in dual_dfs.items() if k != held], ignore_index=True)
            df_tr_l = df_tr_l[~df_tr_l['cluster_group_id'].isin(tgt_g)].reset_index(drop=True)
            assert not (set(df_tr_l['cluster_group_id']) & tgt_g)
            vw = TfidfVectorizer(max_features=25000, ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32)
            clf_l = LogisticRegression(max_iter=400, C=2.0, class_weight='balanced').fit(vw.fit_transform(df_tr_l['text_canonical'].fillna('')), df_tr_l['label'].to_numpy())
            lodo_res[held] = evaluate_predictions(np.log(np.clip(clf_l.predict_proba(vw.transform(df_te_l['text_canonical'].fillna(''))), 1e-7, 1.0)), df_te_l['label'].to_numpy(), 1.0, 2)
        all4 = pd.concat(list(dual_dfs.values()), ignore_index=True)
        for ood_name, df_ood in sorted(ood_dfs.items()):
            tr_cl = all4[~all4['cluster_group_id'].isin(set(df_ood['cluster_group_id']))]
            vw = TfidfVectorizer(max_features=25000, ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32)
            clf_l = LogisticRegression(max_iter=400, C=2.0, class_weight='balanced').fit(vw.fit_transform(tr_cl['text_canonical'].fillna('')), tr_cl['label'].to_numpy())
            lodo_res[f'ood_recall_{ood_name}'] = evaluate_predictions(np.log(np.clip(clf_l.predict_proba(vw.transform(df_ood['text_canonical'].fillna(''))), 1e-7, 1.0)), df_ood['label'].to_numpy(), 1.0, 2)
        results_summary['M0d_4Source_LODO_CPU'] = lodo_res
        save_results_incremental(results_summary)

    # 200-step T4 benchmark runs ONLY when NOT in OFFLINE_CPU_MODE!
    if SESSION_MODE == 'SESSION_0_CPU_AND_T4_BENCH':
        seed_everything(SEED)
        sc_b = StandardScaler().fit(tr_strict[FEATURE_COLS].fillna(0.0).to_numpy(dtype=np.float32))
        ds_b = DualViewEmailDataset(tr_strict, sc_b, label_col='label', is_train=True, dual_view=True, pair_seed=SEED)
        dl_b = DataLoader(ds_b, batch_size=MICRO_BS, shuffle=True, num_workers=NUM_WORKERS, drop_last=True, collate_fn=collate_dual_view)
        m_b = InvariantDualViewPhishNet(BACKBONE, len(FEATURE_COLS), 2, use_tabular=True).to(DEVICE)
        opt_b = torch.optim.AdamW(m_b.parameters(), lr=LR_BACKBONE)
        gs_b = make_grad_scaler()
        if DEVICE.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        m_b.train(); opt_b.zero_grad(set_to_none=True)
        step_times, opt_cnt, micro, it_b = [], 0, 0, iter(dl_b)
        t_st = time.time()
        while opt_cnt < BENCH_WARMUP_STEPS + BENCH_MEASURE_STEPS:
            try:
                batch = next(it_b)
            except StopIteration:
                it_b = iter(dl_b); batch = next(it_b)
            with amp_autocast():
                z1, h1 = m_b(batch['input_ids_1'].to(DEVICE), batch['attention_mask_1'].to(DEVICE), batch['x_num_1'].to(DEVICE))
                z2, h2 = m_b(batch['input_ids_2'].to(DEVICE), batch['attention_mask_2'].to(DEVICE), batch['x_num_2'].to(DEVICE))
                loss = compute_c1_loss(z1, h1, batch['labels'].to(DEVICE), None, z2, h2, LAMBDA_KL, LAMBDA_COS) / GRAD_ACCUM
            gs_b.scale(loss).backward()
            micro += 1
            if micro % GRAD_ACCUM == 0:
                gs_b.step(opt_b); gs_b.update(); opt_b.zero_grad(set_to_none=True)
                if DEVICE.type == 'cuda':
                    torch.cuda.synchronize()
                opt_cnt += 1
                if opt_cnt > BENCH_WARMUP_STEPS:
                    step_times.append(time.time() - t_st)
                t_st = time.time()
        m_b.eval()
        lat_ms = []
        for i in range(min(20 if SMOKE_TEST_MODE else 100, len(te_strict))):
            t0i = time.time()
            _ = infer_single_email(m_b, sc_b, 1.0, '', te_strict['text_canonical'].iloc[i], already_canonical=True)
            if DEVICE.type == 'cuda':
                torch.cuda.synchronize()
            lat_ms.append(1000.0 * (time.time() - t0i))
        sec_opt = float(np.mean(step_times))
        steps_ep = compute_exact_planned_steps(len(tr_strict), MICRO_BS, GRAD_ACCUM, 1)
        results_summary['T4_200Step_Benchmark'] = {
            'warmup_opt_steps': BENCH_WARMUP_STEPS, 'measured_opt_steps': len(step_times),
            'sec_per_opt_step_mean': round(sec_opt, 4), 'sec_per_opt_step_p95': round(float(np.percentile(step_times, 95)), 4),
            'steps_per_epoch_strict_bal': steps_ep,
            'projected_min_per_epoch_dual_view': round(sec_opt * steps_ep / 60.0, 2),
            'projected_hours_3ep_pair_m2b_m3': round(2.0 * 3.0 * sec_opt * steps_ep / 3600.0, 2),
            'peak_vram_gb': round(torch.cuda.max_memory_allocated() / 1e9, 2) if DEVICE.type == 'cuda' else 0.0,
            'single_email_latency_p50_ms': round(float(np.percentile(lat_ms, 50)), 2),
            'single_email_latency_p95_ms': round(float(np.percentile(lat_ms, 95)), 2),
            'single_email_throughput_eps': round(1000.0 / max(float(np.mean(lat_ms)), 1e-6), 1),
        }
        save_results_incremental(results_summary)
        del m_b
        if DEVICE.type == 'cuda':
            torch.cuda.empty_cache()
        gc.collect()

# ==================== CELL 6 (c12-session1) ====================
# 6. SESSION_1_STRICT_M2B_M3: Paired M2b vs M3 on StrictPhish + Paired Cluster Bootstrap + 17-Col C2 Exports (BOTH M2b & M3 for Gold Hook!)
if SESSION_MODE == 'SESSION_1_STRICT_M2B_M3':
    paired_cache = {}
    for name, l_kl, l_cos, ckpt_p in [
        ('M2b_DualView_AugOnly_CE', 0.0, 0.0, OUT_DIR / 'c1_track_a_m2b_best.pt'),
        ('M3_Full_C1_Invariant', LAMBDA_KL, LAMBDA_COS, OUT_DIR / 'c1_track_a_best.pt'),
    ]:
        model, scaler, temp, thr_info, cal_meta, pair_stats = train_c1_model(
            tr_strict, vd_strict, vc_strict, num_classes=2, label_col='label',
            use_tabular=True, use_dual_view=True, lambda_kl=l_kl, lambda_cos=l_cos,
            epochs=EPOCHS_TRACK_A, run_name=name, save_ckpt_path=ckpt_p,
        )
        res, l_can, l_drop = evaluate_full_track_a_suite(model, scaler, temp, thr_info, te_strict, {'val_cal_c1_audit': cal_meta, 'pairing_stats': pair_stats})
        results_summary[name] = res
        save_results_incremental(results_summary)
        m_can, m_drop = calibrated_margin(l_can, temp), calibrated_margin(l_drop, temp)
        p_can = F.softmax(torch.tensor(l_can, dtype=torch.float64) / temp, dim=-1).numpy()[:, 1]
        p_drop = F.softmax(torch.tensor(l_drop, dtype=torch.float64) / temp, dim=-1).numpy()[:, 1]
        paired_cache[name] = (m_can, m_drop, p_can, p_drop, float(thr_info['thr_margin_empirical']), cal_meta['optimizer_steps_executed'])

        if name == 'M2b_DualView_AugOnly_CE':
            export_c2_contract_17col(te_strict, l_can, temp, thr_info, OUT_DIR / 'c1_track_a_m2b_test_preds.parquet')
        if name == 'M3_Full_C1_Invariant':
            l_vc2, _ = predict_logits(model, vc2_strict, scaler, 'label', 'text_canonical', 'f_')
            export_c2_contract_17col(vc2_strict, l_vc2, temp, thr_info, OUT_DIR / 'c1_track_a_val_c2_tune_preds_for_c2.parquet')
            export_c2_contract_17col(te_strict, l_can, temp, thr_info, OUT_DIR / 'c1_track_a_test_preds_for_c2.parquet')

        del model
        if DEVICE.type == 'cuda':
            torch.cuda.empty_cache()
        gc.collect()

    m2c, m2d, p2c, p2d, t2m, st2 = paired_cache['M2b_DualView_AugOnly_CE']
    m3c, m3d, p3c, p3d, t3m, st3 = paired_cache['M3_Full_C1_Invariant']
    assert st2 == st3, f'Optimizer step mismatch M2b ({st2}) vs M3 ({st3})!'
    boot = paired_cluster_bootstrap_m3_vs_m2b(te_strict, m2c, m2d, p2c, p2d, t2m, m3c, m3d, p3c, p3d, t3m, B=BOOTSTRAP_B, seed=SEED)
    boot['matched_optimizer_steps'] = st3
    results_summary['M3_vs_M2b_Paired_Cluster_Bootstrap'] = boot
    (OUT_DIR / 'm2b_vs_m3_paired_bootstrap.json').write_text(json.dumps(boot, indent=2), encoding='utf-8')
    save_results_incremental(results_summary)

# ==================== CELL 7 (c12-session2) ====================
# 7. SESSION_2_ABLATIONS_WEAK: M1_TextOnly_CE, M2_TextTab_SingleView_CE & WithWeak8LLM (Exact Matched Steps!)
if SESSION_MODE == 'SESSION_2_ABLATIONS_WEAK':
    ckpt_s1 = OUT_DIR / 'c1_track_a_best.pt'
    if ckpt_s1.exists():
        ck_meta = torch.load(ckpt_s1, map_location='cpu', weights_only=False)
        matched_strict_steps = int(ck_meta['optimizer_steps_executed'])
        step_source = f'ckpt:{ckpt_s1.name} (split_sha={ck_meta.get("train_split_sha256")})'
    else:
        n_eff = min(48, len(tr_strict)) if SMOKE_TEST_MODE else len(tr_strict)
        ep_eff = 1 if SMOKE_TEST_MODE else EPOCHS_TRACK_A
        matched_strict_steps = compute_exact_planned_steps(n_eff, MICRO_BS, GRAD_ACCUM, ep_eff)
        step_source = f'exact_formula (n={n_eff}, micro_bs={MICRO_BS}, accum={GRAD_ACCUM}, drop_last=True, ep={ep_eff})'

    tr_weak = pd.read_parquet(DATA_DIR / 'track_a_with_weak_8llm/train_balanced.parquet')
    strict_eval_g = set(vd_strict['cluster_group_id']) | set(vc_strict['cluster_group_id']) | set(vc2_strict['cluster_group_id']) | set(te_strict['cluster_group_id'])
    assert not (set(tr_weak['cluster_group_id']) & strict_eval_g), 'WithWeak8LLM train overlapped StrictPhish eval/test!'

    for name, df_tr_cur, use_tab, use_dual, l_kl, l_cos in [
        ('M1_TextOnly_CE', tr_strict, False, False, 0.0, 0.0),
        ('M2_TextTab_SingleView_CE', tr_strict, True, False, 0.0, 0.0),
        ('M3_TrackA_WithWeak8LLM', tr_weak, True, True, LAMBDA_KL, LAMBDA_COS),
    ]:
        model, scaler, temp, thr_info, cal_meta, pair_stats = train_c1_model(
            df_tr_cur, vd_strict, vc_strict, num_classes=2, label_col='label',
            use_tabular=use_tab, use_dual_view=use_dual, lambda_kl=l_kl, lambda_cos=l_cos,
            epochs=EPOCHS_TRACK_A, max_optimizer_steps=matched_strict_steps, run_name=name,
        )
        run_meta = {
            'val_cal_c1_audit': cal_meta, 'pairing_stats': pair_stats,
            'train_class_ratio': {str(k): int(v) for k, v in df_tr_cur['label'].value_counts().to_dict().items()},
            'matched_target_optimizer_steps': matched_strict_steps, 'step_match_source': step_source,
        }
        res, _, _ = evaluate_full_track_a_suite(model, scaler, temp, thr_info, te_strict, run_meta)
        results_summary[name] = res
        save_results_incremental(results_summary)
        del model
        if DEVICE.type == 'cuda':
            torch.cuda.empty_cache()
        gc.collect()

# ==================== CELL 8 (c12-session3) ====================
# 8. SESSION_3_TRACK_B_LOLO_DRIFT: Track B (Seed vs Rephrased), Validated Leak-Free LOLO, BEC Shift & Legacy Shift
if SESSION_MODE in ('SESSION_3_TRACK_B_LOLO_DRIFT', 'SESSION_3B_TRACK_B_PRE_ENT_ONLY'):
    def _eval_track_b_split(model, scaler, temp, df_te: pd.DataFrame, text_col: str = 'text_canonical') -> dict:
        df_te_eval, ucol = ensure_url_dropped_col(df_te, text_col)
        l_can, ms_b = predict_logits(model, df_te_eval, scaler, 'label_3class', text_col, 'f_' if text_col == 'text_canonical' else 'recompute')
        l_nod, _ = predict_logits(model, df_te_eval, scaler, 'label_3class', ucol, 'recompute')
        y3 = df_te_eval['label_3class'].to_numpy()
        preds = (F.softmax(torch.tensor(l_can, dtype=torch.float64) / temp, dim=-1).numpy()).argmax(axis=1)
        out = {
            'temperature': round(temp, 4), 'latency_ms_per_email': ms_b,
            'all_canonical': evaluate_predictions(l_can, y3, temp, 3),
            'all_url_dropped': evaluate_predictions(l_nod, y3, temp, 3),
            'template_reliability': compute_template_reliability(df_te_eval, preds, 'label_3class'),
        }
        m_seed, m_reph = (df_te_eval['is_rephrased'].to_numpy() == 0), (df_te_eval['is_rephrased'].to_numpy() == 1)
        out['seed_only'] = evaluate_predictions(l_can[m_seed], y3[m_seed], temp, 3) if m_seed.any() else {'n': 0}
        out['rephrased_only'] = evaluate_predictions(l_can[m_reph], y3[m_reph], temp, 3) if m_reph.any() else {'n': 0}
        for sub_name, sub_mask in [
            ('fabricated_entity', df_te_eval['entity_type'].to_numpy() == 'fabricated'),
            ('well_known_entity', df_te_eval['entity_type'].to_numpy() == 'well_known'),
            ('attachment_reply_phish', (y3 == 1) & df_te_eval['motivation'].isin(['Open attachment', 'Reply']).to_numpy()),
        ]:
            if sub_mask.any():
                out[sub_name] = evaluate_predictions(l_can[sub_mask], y3[sub_mask], temp, 3)
        return out

    def _verify_pre_ent_tokenized_diff(df_sample: pd.DataFrame, max_samples: int = 10) -> dict:
        """Pre-train verification: confirms <YEAR>/<EMAIL> are dedicated tokens across View 1, View 2 & all_url_dropped and ONLY entity encoding differs vs text_canonical."""
        id_ent = tokenizer.encode('<ENT>', add_special_tokens=False)
        id_year = tokenizer.encode('<YEAR>', add_special_tokens=False)
        id_email = tokenizer.encode('<EMAIL>', add_special_tokens=False)
        id_url = tokenizer.encode('<URL>', add_special_tokens=False)
        assert len(id_year) == 1 and len(id_email) == 1 and len(id_ent) == 1 and len(id_url) == 1
        assert len({id_ent[0], id_year[0], id_email[0], id_url[0]}) == 4
        m_has = df_sample['text_pre_ent'].fillna('').str.contains(r'<YEAR>|<EMAIL>', regex=True)
        picks = df_sample[m_has].head(max_samples)
        assert len(picks) > 0, 'No rows containing <YEAR>/<EMAIL> in text_pre_ent!'
        ent_id, yr_id, em_id, url_id = id_ent[0], id_year[0], id_email[0], id_url[0]
        checked = 0
        for _, r in picks.iterrows():
            can_v1 = str(r['text_canonical'])
            pre_v1 = str(r['text_pre_ent'])
            can_v2 = str(r['text_url_dropped'])
            pre_v2 = derive_url_dropped_text(pre_v1)
            for label_view, t_can, t_pre in [('view1', can_v1, pre_v1), ('view2_url_dropped', can_v2, pre_v2)]:
                ids_can = tokenizer.encode(t_can, add_special_tokens=False)
                ids_pre = tokenizer.encode(t_pre, add_special_tokens=False)
                # Collapsing <YEAR> and <EMAIL> token IDs back to <ENT> must reproduce canonical token IDs exactly!
                ids_pre_collapsed = [ent_id if (tid == yr_id or tid == em_id) else tid for tid in ids_pre]
                assert ids_pre_collapsed == ids_can, f'Token mismatch beyond entity encoding in {label_view}!'
                if label_view == 'view2_url_dropped':
                    assert url_id not in ids_pre, 'Leaked <URL> in text_pre_ent_url_dropped!'
            checked += 1
        rep = {
            'samples_verified': checked,
            'token_ids': {'<ENT>': ent_id, '<YEAR>': yr_id, '<EMAIL>': em_id, '<URL>': url_id},
            'exact_post_collapse_parity_v1_and_v2': True,
        }
        print(f'[B3-PRETRAIN-TOKEN-CHECK PASS] {json.dumps(rep)}', flush=True)
        return rep

    tr_b = pd.read_parquet(DATA_DIR / 'track_b_3class/train.parquet')
    vd_b = pd.read_parquet(DATA_DIR / 'track_b_3class/val_dev.parquet')
    vc_b = pd.read_parquet(DATA_DIR / 'track_b_3class/val_cal_c1.parquet')
    te_b = pd.read_parquet(DATA_DIR / 'track_b_3class/test.parquet')
    if SESSION_MODE == 'SESSION_3_TRACK_B_LOLO_DRIFT':
        model_b, scaler_b, temp_b, _, cal_b, _ = train_c1_model(
            tr_b, vd_b, vc_b, num_classes=3, label_col='label_3class',
            use_tabular=True, use_dual_view=True, lambda_kl=LAMBDA_KL, lambda_cos=LAMBDA_COS,
            epochs=EPOCHS_TRACK_B, run_name='TrackB_3Class_C1', save_ckpt_path=OUT_DIR / 'c1_track_b_best.pt',
        )
        results_summary['TrackB_3Class_Standard'] = _eval_track_b_split(model_b, scaler_b, temp_b, te_b)
        results_summary['TrackB_3Class_Standard']['val_cal_audit'] = cal_b
        save_results_incremental(results_summary)
        del model_b

    if RUN_TRACK_B_PRE_ENT_ABLATION and 'text_pre_ent' in tr_b.columns:
        tok_diff_audit = _verify_pre_ent_tokenized_diff(tr_b, max_samples=10)
        m_pre, sc_pre, t_pre, _, cal_pre, _ = train_c1_model(
            tr_b, vd_b, vc_b, num_classes=3, label_col='label_3class', text_col_train='text_pre_ent',
            use_tabular=True, use_dual_view=True, lambda_kl=LAMBDA_KL, lambda_cos=LAMBDA_COS,
            epochs=EPOCHS_TRACK_B, run_name='TrackB_PreEnt_Ablation',
        )
        results_summary['TrackB_PreEnt_YearEmail_Ablation'] = _eval_track_b_split(m_pre, sc_pre, t_pre, te_b, text_col='text_pre_ent')
        results_summary['TrackB_PreEnt_YearEmail_Ablation']['val_cal_audit'] = cal_pre
        results_summary['TrackB_PreEnt_YearEmail_Ablation']['pretrain_tokenized_diff_audit'] = tok_diff_audit
        save_results_incremental(results_summary)
        del m_pre

    if SESSION_MODE == 'SESSION_3B_TRACK_B_PRE_ENT_ONLY':
        save_results_incremental(results_summary)
        print(f'\n=== C1.2.1 SESSION [{SESSION_MODE}] COMPLETE | Saved to {SUMMARY_JSON_PATH} ===')
        raise SystemExit(0)

    tr_p = pd.read_parquet(DATA_DIR / 'track_b_public_to_private/train_public.parquet')
    vd_p = pd.read_parquet(DATA_DIR / 'track_b_public_to_private/val_dev_public.parquet')
    vc_p = pd.read_parquet(DATA_DIR / 'track_b_public_to_private/val_cal_public.parquet')
    te_p = pd.read_parquet(DATA_DIR / 'track_b_public_to_private/test_private_manual.parquet')
    model_p, scaler_p, temp_p, _, cal_p, _ = train_c1_model(
        tr_p, vd_p, vc_p, num_classes=3, label_col='label_3class',
        use_tabular=True, use_dual_view=True, lambda_kl=LAMBDA_KL, lambda_cos=LAMBDA_COS,
        epochs=EPOCHS_TRACK_B, run_name='TrackB_Public_to_Private_ZeroShot',
    )
    results_summary['TrackB_Public_to_Private'] = _eval_track_b_split(model_p, scaler_p, temp_p, te_p)
    results_summary['TrackB_Public_to_Private']['val_cal_audit'] = cal_p
    save_results_incremental(results_summary)
    del model_p

    gen_files = sorted((DATA_DIR / 'lolo_by_generator').glob('*.parquet'))
    df_lolo_all = pd.concat([pd.read_parquet(p) for p in gen_files], ignore_index=True)

    # Part 1: Leak-Free Cross-Generator LOLO on legacy_seeded_8llm (with post-split status check!)
    df_8llm = df_lolo_all[df_lolo_all['sub_corpus'] == 'legacy_seeded_8llm'].reset_index(drop=True)
    fams_8 = sorted(df_8llm['llm_family'].unique())[:2] if SMOKE_TEST_MODE else sorted(df_8llm['llm_family'].unique())
    lolo_8_res = {}
    for held_fam in fams_8:
        df_tgt = df_8llm[df_8llm['llm_family'] == held_fam].reset_index(drop=True)
        df_pool = df_8llm[df_8llm['llm_family'] != held_fam].reset_index(drop=True)
        d_tr, d_vd, d_vc, n_rem, st_sp = split_pool_3role_disjoint(df_pool, set(df_tgt['cluster_group_id']))
        if st_sp != 'ok':
            lolo_8_res[held_fam] = {'split_status': st_sp, 'pool_rows_removed': n_rem}
            continue
        m_f, sc_f, t_f, thr_f, cal_f, _ = train_c1_model(
            d_tr, d_vd, d_vc, num_classes=2, label_col='label',
            use_tabular=True, use_dual_view=True, lambda_kl=LAMBDA_KL, lambda_cos=LAMBDA_COS,
            epochs=EPOCHS_LOLO, run_name=f'LOLO_8LLM_HoldOut_{held_fam}',
        )
        for gen_name, g_df in df_tgt.groupby('generator'):
            g_df = g_df.reset_index(drop=True)
            lc, _ = predict_logits(m_f, g_df, sc_f, 'label', 'text_canonical', 'f_')
            ld, _ = predict_logits(m_f, g_df, sc_f, 'label', 'text_url_dropped', 'recompute')
            ham_m = (g_df['label'].to_numpy() == 0)
            lolo_8_res[gen_name] = {
                'held_out_family': held_fam, 'split_status': st_sp,
                'n_test_rows_fixed_100pct': len(g_df), 'n_test_clusters': int(g_df['cluster_group_id'].nunique()),
                'pool_rows_removed_for_target_overlap': n_rem, 'val_cal_audit': cal_f,
                'canonical': evaluate_predictions(lc, g_df['label'].to_numpy(), t_f, 2, thr_info=thr_f),
                'url_dropped': evaluate_predictions(ld, g_df['label'].to_numpy(), t_f, 2, thr_info=thr_f),
                'llm_ham_fpr': evaluate_predictions(lc[ham_m], g_df['label'].to_numpy()[ham_m], t_f, 2, thr_info=thr_f) if ham_m.any() else {'n': 0},
            }
        results_summary['LOLO_LegacySeeded_8LLM_PerGenerator'] = lolo_8_res
        save_results_incremental(results_summary)
        del m_f

    # Part 2: Synthetic BEC Domain Shift
    df_bec = df_lolo_all[df_lolo_all['sub_corpus'] == 'modern_bec_2llm'].reset_index(drop=True)
    strict_no_bec = pd.concat([tr_strict, vd_strict, vc_strict], ignore_index=True)
    strict_no_bec = strict_no_bec[strict_no_bec['sub_corpus'] != 'modern_bec_2llm'].reset_index(drop=True)
    d_tr_b, d_vd_b, d_vc_b, n_rem_b, st_b = split_pool_3role_disjoint(strict_no_bec, set(df_bec['cluster_group_id']))
    bec_res = {'split_status': st_b}
    if st_b == 'ok':
        m_bec, sc_bec, t_bec, thr_bec, cal_bec, _ = train_c1_model(
            d_tr_b, d_vd_b, d_vc_b, num_classes=2, label_col='label',
            use_tabular=True, use_dual_view=True, lambda_kl=LAMBDA_KL, lambda_cos=LAMBDA_COS,
            epochs=EPOCHS_SHIFT, run_name='Synthetic_BEC_Domain_Shift',
        )
        for gen_name, g_df in df_bec.groupby('generator'):
            g_df = g_df.reset_index(drop=True)
            lc, _ = predict_logits(m_bec, g_df, sc_bec, 'label', 'text_canonical', 'f_')
            ld, _ = predict_logits(m_bec, g_df, sc_bec, 'label', 'text_url_dropped', 'recompute')
            ham_m = (g_df['label'].to_numpy() == 0)
            bec_res[gen_name] = {
                'n_test_rows_fixed_100pct': len(g_df), 'n_test_clusters': int(g_df['cluster_group_id'].nunique()),
                'pool_rows_removed_for_target_overlap': n_rem_b, 'val_cal_audit': cal_bec,
                'canonical': evaluate_predictions(lc, g_df['label'].to_numpy(), t_bec, 2, thr_info=thr_bec),
                'url_dropped': evaluate_predictions(ld, g_df['label'].to_numpy(), t_bec, 2, thr_info=thr_bec),
                'bec_ham_fpr': evaluate_predictions(lc[ham_m], g_df['label'].to_numpy()[ham_m], t_bec, 2, thr_info=thr_bec) if ham_m.any() else {'n': 0},
            }
        del m_bec
    results_summary['Synthetic_BEC_Domain_Shift_PerModel'] = bec_res
    save_results_incremental(results_summary)

    # Part 3: Legacy (1998-2008) -> Strict Zero-Legacy (2025-2026) Shift
    leg_p, te_zl_p = DATA_DIR / 'domain_temporal_shift/train_legacy_1998_2008.parquet', DATA_DIR / 'domain_temporal_shift/test_strict_zero_legacy_2025_2026.parquet'
    if leg_p.exists() and te_zl_p.exists():
        df_leg_s, df_zl = pd.read_parquet(leg_p), pd.read_parquet(te_zl_p)
        d_tr_l, d_vd_l, d_vc_l, n_rem_l, st_l = split_pool_3role_disjoint(df_leg_s, set(df_zl['cluster_group_id']))
        if st_l == 'ok':
            d_tr_l_cap = pd.concat([g.sample(n=min(len(g), 2500), random_state=SEED) for _, g in d_tr_l.groupby(['source', 'label'])], ignore_index=True).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
            m_lt, sc_lt, t_lt, thr_lt, cal_lt, _ = train_c1_model(
                d_tr_l_cap, d_vd_l, d_vc_l, num_classes=2, label_col='label',
                use_tabular=True, use_dual_view=True, lambda_kl=LAMBDA_KL, lambda_cos=LAMBDA_COS,
                epochs=EPOCHS_SHIFT, run_name='Legacy_1998_2008_to_StrictZeroLegacy',
            )
            lc_zl, _ = predict_logits(m_lt, df_zl, sc_lt, 'label', 'text_canonical', 'f_')
            ld_zl, _ = predict_logits(m_lt, df_zl, sc_lt, 'label', 'text_url_dropped', 'recompute')
            results_summary['Legacy_to_StrictZeroLegacy_Shift'] = {
                'split_status': st_l, 'pool_rows_removed_for_target_overlap': n_rem_l, 'val_cal_audit': cal_lt,
                'canonical': evaluate_predictions(lc_zl, df_zl['label'].to_numpy(), t_lt, 2, thr_info=thr_lt),
                'url_dropped': evaluate_predictions(ld_zl, df_zl['label'].to_numpy(), t_lt, 2, thr_info=thr_lt),
            }
            del m_lt
        else:
            results_summary['Legacy_to_StrictZeroLegacy_Shift'] = {'split_status': st_l}
        save_results_incremental(results_summary)

save_results_incremental(results_summary)
print(f'\n=== C1.2.1 SESSION [{SESSION_MODE}] COMPLETE | Saved to {SUMMARY_JSON_PATH} ===')
