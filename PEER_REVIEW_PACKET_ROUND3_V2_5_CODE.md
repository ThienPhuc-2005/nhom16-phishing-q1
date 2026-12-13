# PEER REVIEW PACKET — VÒNG 3 (PRE-KAGGLE CODE & SMOKE-TEST GATE CHO V2.5 + C1.2)

> **Hướng dẫn cho Model phản biện độc lập (Reviewer #2 — Vòng 3):**
> Toàn bộ 3 điểm FIX FIRST ở Vòng 2 (gỡ bẫy 8-LLM Benign Shortcut trong `Track A-StrictPhish`, tách 5 vai trò độc lập `train / val_dev / val_cal_c1 / val_c2_tune / test` kèm lọc `train + val_dev + val_cal` cho LOLO, khóa 1 Primary Endpoint duy nhất + sửa bug `x_num_2` & `M2` naming) **đã được hiện thực hóa thành code hoàn chỉnh** trong:
> - `kaggle_notebook/phishing-q1-data-pipeline.ipynb` (**V2.5**, 7 code cells, AST-verified)
> - `kaggle_notebook/c1_invariant_encoder/phishing-q1-c1-invariant-encoder.ipynb` (**C1.2**, 8 code cells, AST-verified)
> - **CHƯA push Kaggle CPU / T4.** Gói này chứa **trích đoạn code thật 100% nguyên văn từ 2 notebook** và **kết quả smoke test + unit test thật trên mẫu dữ liệu thực từ cả 3 dataset** để bạn soi bug, rò rỉ ẩn, hoặc sai lệch thống kê **TRƯỚC KHI** chạy full V2.5 trên Kaggle CPU (~45–60p) và C1.2 trên Kaggle T4.
>
> **Yêu cầu phản biện thẳng thắn:**
> 1. Trong các trích đoạn code thật V2.5 và C1.2 bên dưới, **còn bug logic, rò rỉ dữ liệu (`train/val/test`, LOLO, `WithWeak8LLM`), sai công thức thống kê, hoặc bẫy runtime Kaggle nào không?**
> 2. Chốt phán quyết: **GO (duyệt push V2.5 chạy full trên Kaggle CPU để xuất `audit_report_v2_5.json` thật cho Cổng phản biện số 2)** hay **FIX FIRST (chỉ rõ dòng/hàm cần sửa trước)**?

---

## 1. Bảng đối chiếu đóng toàn bộ lỗi Vòng 1 + Vòng 2 trong code V2.5 & C1.2

| # | Lỗi / Điểm mở từ Vòng 1–2 | Cách khóa bằng code thật trong V2.5 / C1.2 | Kiểm chứng tự động (`assert` / unit test) |
|---|---|---|---|
| 1 | **8-LLM Benign Shortcut & Spam contradiction trong Track A** | `Track A-StrictPhish` loại **CẢ 2 LỚP** `legacy_seeded_8llm` (chỉ giữ `PhishFuzzer Valid+Spam=0 / Phishing=1`, `modern_bec_2llm 50/50`, `Legacy/Human` `Nazario+Nigerian=1 / Ham=0`). `Track A-WithWeak8LLM` cố định = `StrictPhish` + cả 2 lớp `legacy_seeded_8llm` (đã loại cụm giao eval/test `StrictPhish`), chạy cùng `optimizer_steps_executed`. `legacy_seeded_8llm` benign xuất riêng thành `unseen_8llm_ham_fpr_audit.parquet`. | `assert not ((df_strict_pool['dataset']=='anti_pluto_llm') & (df_strict_pool['sub_corpus']=='legacy_seeded_8llm')).any()`; `assert not (set(tr_weak_bal['cluster_group_id']) & eval_holdout_strict_groups)`. |
| 2 | **Chia 5 vai trò độc lập & LOLO sót `val_cal`** | `stratified_group_5role`: `train` (60%) / `val_dev` (10%) / `val_cal_c1` (10%) / `val_c2_tune` (5%) / `test` (15%) theo `cluster_group_id`. LOLO cố định 100% tập đích và lọc `target_groups` khỏi **CẢ `train`, `val_dev`, VÀ `val_cal_c1`** (`_split_pool_3role_disjoint`), báo riêng từng generator (bỏ nhóm gộp `Mistral_Qwen_Phi_Grok`). | `assert_disjoint_roles` kiểm tra đủ **10 cặp vai trò** (cluster, `text_sha256`, `body_sha256`, `pluto_pair_key`, `orig_id`); hard `assert` 0 giao cụm giữa LOLO target và cả 3 split. |
| 3 | **Xung đột nhãn sau cả 3 tầng & Chaining cụm lớn & `PhishFuzzer↔Legacy` paraphrase** | Tách 2 chế độ: (i) Exact `text_sha256`/`body_sha256` trái nhãn → purge bắt buộc (`assert == 0`); (ii) Near-similar (`MinHash J≥0,70` hoặc label-agnostic `TF-IDF cos≥0,68`) khác nhãn → giữ chung cụm + `has_cross_label_neighbor=1` (`0` cụm cắt biên split). Thêm **Tier 3c (`PhishFuzzer↔PhishFuzzer` & `PhishFuzzer↔Human/Legacy` `cos≥0,68`)** + kiểm tra cosine với anchor cụm khi `size > 50` + audit mọi cụm `size > 100`. | `assert_exact_zero_label_conflict` cho cả `StrictPhish`, `WithWeak8LLM`, `Track B`; báo cáo `large_clusters_gt_100` & `track_a_strict_test_cosine_audit` (cả `35k train_full` và `30k train_bal`, tách `by_dataset`). |
| 4 | **6 cờ URL độc lập trước cắt 20k/HTML & `text_pre_ent`** | Tính trên `s_full + b_full` trước cắt 20k & trước strip HTML: `raw_has_http_or_href`, `raw_has_spaced_url`, `raw_has_bare_domain` (đã loại `RAW_EMAIL_RE` tránh nhận nhầm email thành bare domain!), `raw_has_placeholder`, `raw_meta_url_flag`, `raw_provenance_trust` → `url_status_4way`. Lưu `text_pre_ent` trên Track B. | Unit test: URL sau ký tự 25.000 vẫn bắt `raw_has_http_or_href==1`; email `alice@company.com` cho `raw_has_bare_domain==0`; cả URL+placeholder giữ cả 2 cờ `==1`. |
| 5 | **Bỏ `imbalance_1:10/1:20` trùng 99,98% âm & Tách C5 Recovery vs C1 Residual** | Xóa hẳn 2 file duplicate imbalance; thay bằng Precision theo `π=1/11, 1/21` cho từng quần thể trong **5 tầng âm độc lập** kèm cận trên Clopper-Pearson 95% (mức dòng & mức cụm). Xuất `exact_recovery_by_c5` trên `unicode_obfuscated_500` và thêm `residual_evasion_500` không bị NFKC khử. | `assert not imbalance_1_to_10.exists()`; `assert evas_c5_recovery_rate < 0.15` (thực tế smoke = `0.0` vs Unicode `1.0`). |
| 6 | **Manual Audit `50 dev / 250 eval` Horvitz-Thompson** | Xuất `manual_audit_dev_50.csv` (có `view2_preview` & `approx_gt_384_tokens`), `manual_audit_eval_250.csv` (mù 100%, 0 cột nhãn/nguồn), và `manual_audit_eval_250_key_PRIVATE.parquet` (đủ `p_cluster`, `p_row_given_cluster`, `ht_weight`) + hàm `evaluate_verified_gold_hook` trong C1.2. | `assert` 0 giao cụm dev/eval; `assert` 0 cột nhãn/nguồn trong CSV mù; test end-to-end `evaluate_verified_gold_hook`. |
| 7 | **Bug `x_num_2` lệch View-2 & Bug tên `M2` & 1 Primary Endpoint** | `_get_view2` dùng RNG tất định theo `(seed, epoch, idx)` để `M2b` và `M3` nhận **cặp View-2 và thứ tự batch bit-identical**, và **tính lại 16 đặc trưng ngay sau `stochastic_span_mask`**. Đổi tên `M2_TextTab_SingleView_CE`. Khóa 1 Primary Endpoint duy nhất: `ΔRecall = Recall(M3) − Recall(M2b)` trên `naturally_urlless` tại ngưỡng `val_cal_c1` (`FPR≤1%`) bằng Paired Cluster Bootstrap (`B=1.000`). | 5 built-in unit tests (`run_c12_unit_tests`): toy feature drop, `x_num_2` `max_abs_diff < 1e-5`, M2b/M3 pair determinism, Clopper-Pearson `0/299` & `1/473`, metadata invariance `0.0`. |

---

## 2. Kết quả thực tế Smoke Test + Unit Tests cục bộ (Chạy code thật của 2 notebook)

Chạy toàn bộ **V2.5** (`V25_SMOKE_TEST=1`, mẫu thật từ cả 3 dataset cục bộ) + **cả 4 phiên C1.2** (`SESSION_0`, `SESSION_1`, `SESSION_2`, `SESSION_3` gồm cả `TrackB_PreEnt_Ablation` và `Legacy→StrictZeroLegacy`) + **10 unit tests**:

- **Tổng thời gian toàn bộ pipeline V2.5 + 4 session C1.2:** **`42.37s`** (V2.5: **`12.12s`**, C1.2 4 sessions: `{'SESSION_0_CPU_AND_T4_BENCH': 12.86, 'SESSION_1_STRICT_M2B_M3': 4.41, 'SESSION_2_ABLATIONS_WEAK': 5.66, 'SESSION_3_TRACK_B_LOLO_DRIFT': 7.25}`) — **0 lỗi, 0 warning, 100% hard assertions PASS.**
- **Hợp đồng 17 cột bàn giao C2/C3 (`c1_track_a_val_c2_tune_preds_for_c2.parquet` & `test`):** `val_c2_tune` shape `[442, 17]`, `test` shape `[441, 17]`, khớp 17/17 tên cột & 0% giao `cluster_group_id`.
- **Đối chứng số bước optimizer `M2b == M3 == M1 == M2 == WithWeak8LLM`:**
  - `SESSION_1`: `M2b = 3` steps, `M3 = 3` steps (`assert st2 == st3` PASS).
  - `SESSION_2`: `M1 = 3`, `M2 = 3`, `WithWeak8LLM = 3` steps (đọc trực tiếp từ checkpoint `SESSION_1`, khớp tuyệt đối!).
- **Tách C5 Sanitizer Recovery vs Residual Evasion (smoke trên mẫu `test` thật):**
  - `unicode_c5_exact_recovery_rate = 1.0`
  - `residual_evasion_c5_exact_recovery_rate = 0.0` (xác nhận NFKC không gỡ được!)
- **Tác dụng thực tế của Tier 3c (`PhishFuzzer↔PhishFuzzer` & `PhishFuzzer↔Human/Legacy` `cos≥0,68`) trên bảng hậu kiểm cosine `test`:**
```json
{
  "train_full_35k": {
    "overall": {
      "p50": 0.2496,
      "p90": 0.4861,
      "p95": 0.5532,
      "p99": 0.8704,
      "max": 0.9241,
      "n_ge_050": 38,
      "n_ge_055": 24,
      "n_ge_060": 19,
      "n_ge_065": 16
    },
    "by_dataset": {
      "anti_pluto_human": {
        "n": 27,
        "p95": 0.4763,
        "max": 0.9241,
        "n_ge_050": 1,
        "n_ge_065": 1
      },
      "anti_pluto_llm": {
        "n": 46,
        "p95": 0.4292,
        "max": 0.472,
        "n_ge_050": 0,
        "n_ge_065": 0
      },
      "legacy": {
        "n": 74,
        "p95": 0.8649,
        "max": 0.9207,
        "n_ge_050": 17,
        "n_ge_065": 13
      },
      "phishfuzzer": {
        "n": 294,
        "p95": 0.511,
        "max": 0.6983,
        "n_ge_050": 20,
        "n_ge_065": 2
      }
    }
  },
  "train_bal_30k": {
    "overall": {
      "p50": 0.2496,
      "p90": 0.4861,
      "p95": 0.5532,
      "p99": 0.8704,
      "max": 0.9241,
      "n_ge_050": 38,
      "n_ge_055": 24,
      "n_ge_060": 19,
      "n_ge_065": 16
    },
    "by_dataset": {
      "anti_pluto_human": {
        "n": 27,
        "p95": 0.4763,
        "max": 0.9241,
        "n_ge_050": 1,
        "n_ge_065": 1
      },
      "anti_pluto_llm": {
        "n": 46,
        "p95": 0.4292,
        "max": 0.472,
        "n_ge_050": 0,
        "n_ge_065": 0
      },
      "legacy": {
        "n": 74,
        "p95": 0.8649,
        "max": 0.9207,
        "n_ge_050": 17,
        "n_ge_065": 13
      },
      "phishfuzzer": {
        "n": 294,
        "p95": 0.511,
        "max": 0.6983,
        "n_ge_050": 20,
        "n_ge_065": 2
      }
    }
  }
}
```
- **Kiểm tra PhishFuzzer `Private/Manual` Provenance (quét trên đĩa gốc 3.300 seed):**
  - File: `PhishFuzzer_emails_original_seed_v1.json` (SHA-256: `394d542e27dcef57...`)
  - Đếm thực tế: `{'Phishing': 103, 'Spam': 95, 'Valid': 102}` (xuất kèm đủ 300 `Original_ID` trong `audit_report_v2_5.json`).
- **Smoke check `evaluate_verified_gold_hook` (Horvitz-Thompson + Stratified Cluster Bootstrap):**
```json
{
  "n_matched": 48,
  "ht_recall_at_val_fpr1": {
    "point": 0.0504,
    "ci95": [
      0.0,
      0.0988
    ]
  },
  "ht_fpr_at_val_fpr1": {
    "point": 0.1608,
    "ci95": [
      0.0615,
      0.2972
    ]
  },
  "ht_accuracy": {
    "point": 0.5603,
    "ci95": [
      0.4538,
      0.6382
    ]
  }
}
```

---

## 3. Trích đoạn code thật nguyên văn từ V2.5 (`phishing-q1-data-pipeline.ipynb`)

### 3.1. 6 cờ URL độc lập tính TRƯỚC cắt 20k & TRƯỚC strip HTML (`v25-sanitizer`)
```python
def derive_url_status_4way(
    raw_has_http_or_href: int,
    raw_has_spaced_url: int,
    raw_has_bare_domain: int,
    raw_has_placeholder: int,
    raw_meta_url_flag: int,
    raw_provenance_trust: str,
    motivation: str = '',
) -> str:
    if raw_has_http_or_href or raw_has_spaced_url or raw_has_bare_domain or raw_meta_url_flag == 1:
        return 'has_url_raw'
    if raw_has_placeholder:
        return 'placeholder_present'
    if str(motivation).strip().lower() == 'follow the link':
        return 'unknown'
    if raw_provenance_trust == 'preprocessed_corpus' and raw_meta_url_flag == -1:
        return 'unknown'
    return 'naturally_urlless'



def clean_email_v2_5(
    subject_raw: str,
    body_raw: str,
    is_detok_source: bool = False,
    compute_features: bool = True,
    keep_pre_ent: bool = False,
) -> dict:
    s_full = '' if subject_raw is None else str(subject_raw)
    b_full = '' if body_raw is None else str(body_raw)

    # CRITICAL V2.5 FIX: Compute ALL raw URL flags BEFORE 20k truncation & BEFORE HTML stripping!
    if compute_features:
        comb_full = f'{s_full}\n{b_full}'
        low_full = comb_full.lower()
        raw_has_spaced_url = int(('http' in low_full or 'www' in low_full) and bool(SPACED_URL_DETECT_RE.search(comb_full)))
        raw_has_http_or_href = int(
            (('http' in low_full or 'www.' in low_full) and bool(URL_RE.search(comb_full))) or
            ('href' in low_full and bool(HREF_URL_RE.search(comb_full)))
        )
        raw_has_placeholder = int(('[' in comb_full or '<' in comb_full) and bool(LINK_SLOT_RE.search(comb_full)))
        # Exclude raw email addresses (user@domain.com) & full URLs before checking bare domain!
        if '.' in comb_full:
            comb_no_email_url = URL_RE.sub(' ', RAW_EMAIL_RE.sub(' ', comb_full))
            comb_no_email_url = REAL_HTML_RE.sub(' ', comb_no_email_url) if '<' in comb_no_email_url else comb_no_email_url
            raw_bare_dom_cnt = len(BARE_DOMAIN_RE.findall(comb_no_email_url))
        else:
            raw_bare_dom_cnt = 0
        raw_has_bare_domain = int(raw_bare_dom_cnt > 0)
        # Also keep legacy counts for diagnostics
        comb_rejoined = rejoin_spaced_urls(comb_full)
        low_rej = comb_rejoined.lower()
        raw_http_cnt = len(URL_RE.findall(comb_rejoined)) if ('http' in low_rej or 'www.' in low_rej) else 0
        raw_link_slot_cnt = len(LINK_SLOT_RE.findall(comb_full)) if raw_has_placeholder else 0
    else:
        raw_has_http_or_href = raw_has_spaced_url = raw_has_bare_domain = raw_has_placeholder = 0
        raw_http_cnt = raw_link_slot_cnt = raw_bare_dom_cnt = 0

```

### 3.2. Exact Duplicate Label Conflict Purge + Anchor Anti-Chaining + Tier 3c PhishFuzzer Linkage (`v25-dedup`)
```python
# --- Step 3.0: Exact Duplicate (text_sha256 / body_sha256) Cross-Label Conflict Purge ---
# Condition (i): exact text/body duplicate carrying conflicting labels -> MANDATORY PURGE (assert == 0)
ds_arr = df_all['dataset'].to_numpy()
src_arr = df_all['source'].to_numpy()
sub_arr = df_all['sub_corpus'].to_numpy()
lbl_arr = df_all['label'].to_numpy()
lbl3_arr = df_all['label_3class'].to_numpy()
is_fuz = (ds_arr == 'phishfuzzer')
is_fuz_spam = (lbl3_arr == 2)

# StrictPhish scope mask (excludes both classes of legacy_seeded_8llm & legacy/human spam_mixed pos)
is_strict_pool = (
    is_fuz |
    ((ds_arr == 'anti_pluto_llm') & (sub_arr == 'modern_bec_2llm')) |
    (np.isin(ds_arr, ['legacy', 'anti_pluto_human']) & ((lbl_arr == 0) | np.isin(src_arr, ['nazario', 'nigerian_fraud'])))
)
is_with_weak_pool = is_strict_pool | ((ds_arr == 'anti_pluto_llm') & (sub_arr == 'legacy_seeded_8llm'))

exact_conflict_drop = np.zeros(N, dtype=bool)
exact_conflict_groups = Counter()

for sha_col in ('text_sha256', 'body_sha256'):
    sha_to_idxs = defaultdict(list)
    for idx, h in enumerate(df_all[sha_col].tolist()):
        if h:
            sha_to_idxs[h].append(idx)
    for h, idxs in sha_to_idxs.items():
        if len(idxs) < 2:
            continue
        # Scope 1: Track B 3-class within PhishFuzzer
        fuz_idxs = [i for i in idxs if is_fuz[i]]
        if len({int(lbl3_arr[i]) for i in fuz_idxs}) > 1:
            exact_conflict_groups[f'track_b_{sha_col}'] += 1
            for i in fuz_idxs:
                exact_conflict_drop[i] = True
        # Scope 2: Track A-StrictPhish binary (PhishFuzzer Spam=0, Pure Phish=1)
        st_idxs = [i for i in idxs if is_strict_pool[i]]
        if len({int(lbl_arr[i]) for i in st_idxs}) > 1:
            exact_conflict_groups[f'track_a_strict_{sha_col}'] += 1
            for i in st_idxs:
                exact_conflict_drop[i] = True
        # Scope 3: Track A-WithWeak8LLM binary
        wk_idxs = [i for i in idxs if is_with_weak_pool[i]]
        if len({int(lbl_arr[i]) for i in wk_idxs}) > 1:
            exact_conflict_groups[f'track_a_weak8llm_{sha_col}'] += 1
            for i in wk_idxs:
                exact_conflict_drop[i] = True
        # Scope 4: General binary excluding PhishFuzzer Spam (for Legacy/LODO/Temporal)
        gen_idxs = [i for i in idxs if not is_fuz_spam[i]]
        if len({int(lbl_arr[i]) for i in gen_idxs}) > 1:
            exact_conflict_groups[f'general_binary_{sha_col}'] += 1
            for i in gen_idxs:
                exact_conflict_drop[i] = True

print(f'[Exact Conflict Purge] groups={dict(exact_conflict_groups)} | rows purged={int(exact_conflict_drop.sum()):,}')
df_clean = df_all[~exact_conflict_drop].reset_index(drop=True)
del df_all
gc.collect()

```
```python
ANCHOR_SIZE_GATE = 50
ANCHOR_COS_HIGH = 0.60
ANCHOR_COS_MED = 0.55
anchor_rejected = 0


def anchor_gated_union(g1: int, g2: int, min_anchor_cos: float) -> bool:
    global anchor_rejected
    r1, r2 = uf_find(g1), uf_find(g2)
    if r1 == r2:
        return False
    if comp_size[r1] + comp_size[r2] > ANCHOR_SIZE_GATE:
        a1 = comp_anchor[r1]
        a2 = comp_anchor[r2]
        a_cos = float((X_all_sem[a1] @ X_all_sem[a2].T).toarray()[0, 0])
        if a_cos < min_anchor_cos:
            anchor_rejected += 1
            return False
    return uf_union(g1, g2)


```
```python
# 3c. PhishFuzzer <-> PhishFuzzer (cross-Original_ID) & PhishFuzzer <-> Human/Legacy (label-agnostic cos >= 0.68, anchor-gated!)
X_fuz = X_all_sem[fuz_idxs]
fuz_unions = 0
fuz_hum_unions = 0
F_CHUNK = 1500
for s0 in range(0, len(fuz_idxs), F_CHUNK):
    s1 = min(s0 + F_CHUNK, len(fuz_idxs))
    sims_ff = (X_fuz[s0:s1] @ X_fuz.T).toarray()
    for ri in range(s1 - s0):
        fi = s0 + ri
        g1 = int(fuz_idxs[fi])
        row_s = sims_ff[ri]
        row_s[fi] = -1.0
        for ci in np.where(row_s >= 0.68)[0]:
            g2 = int(fuz_idxs[int(ci)])
            if lbl3_c[g1] != lbl3_c[g2]:
                has_cross_label_neighbor[g1] = 1
                has_cross_label_neighbor[g2] = 1
                tier3_cross_lbl_edges += 1
            if anchor_gated_union(g1, g2, ANCHOR_COS_HIGH):
                fuz_unions += 1

for h0 in range(0, len(hum_idxs), H_CHUNK):
    h1 = min(h0 + H_CHUNK, len(hum_idxs))
    X_h = X_all_sem[hum_idxs[h0:h1]]
    for f0 in range(0, len(fuz_idxs), F_CHUNK):
        f1 = min(f0 + F_CHUNK, len(fuz_idxs))
        sims_fh = (X_fuz[f0:f1] @ X_h.T).toarray()
        r_h, c_h = np.where(sims_fh >= 0.68)
        for ri, ci in zip(r_h, c_h):
            g1 = int(fuz_idxs[f0 + int(ri)])
            g2 = int(hum_idxs[h0 + int(ci)])
            if lbl_c[g1] != lbl_c[g2]:
                has_cross_label_neighbor[g1] = 1
                has_cross_label_neighbor[g2] = 1
                tier3_cross_lbl_edges += 1
            if anchor_gated_union(g1, g2, ANCHOR_COS_HIGH):
                fuz_hum_unions += 1

```

### 3.3. Dual-Branch Track A (`StrictPhish` loại cả 2 lớp 8-LLM vs `WithWeak8LLM` lọc giao cụm eval/test) (`v25-splits`)
```python
# === 4a. TRACK A-StrictPhish (Primary — ZERO legacy_seeded_8llm in EITHER class; PhishFuzzer Spam = 0) ===
strict_mask = (
    (df_clean['dataset'] == 'phishfuzzer') |
    ((df_clean['dataset'] == 'anti_pluto_llm') & (df_clean['sub_corpus'] == 'modern_bec_2llm')) |
    (df_clean['dataset'].isin(['legacy', 'anti_pluto_human']) &
     ((df_clean['label'] == 0) | df_clean['source'].isin(['nazario', 'nigerian_fraud'])))
)
df_strict_pool = df_clean[strict_mask].drop_duplicates(subset=['text_sha256'], keep='first').reset_index(drop=True)
assert_exact_zero_label_conflict(df_strict_pool, 'label', 'TrackA_StrictPhish')
assert not ((df_strict_pool['dataset'] == 'anti_pluto_llm') & (df_strict_pool['sub_corpus'] == 'legacy_seeded_8llm')).any(), '8-LLM leaked into StrictPhish!'

df_strict_pool['strat_a'] = df_strict_pool['dataset'] + '_' + df_strict_pool['neg_stratum'] + '_' + df_strict_pool['label'].astype(str)
roles_strict = stratified_group_5role(df_strict_pool, 'strat_a', 'cluster_group_id', SEED)

```
```python
# === 4b. TRACK A-WithWeak8LLM (Fixed Comparison: StrictPhish + BOTH classes of legacy_seeded_8llm, 0% overlap with Strict eval/test!) ===
eval_holdout_strict_groups = (
    set(roles_strict['val_dev']['cluster_group_id']) |
    set(roles_strict['val_cal_c1']['cluster_group_id']) |
    set(roles_strict['val_c2_tune']['cluster_group_id']) |
    set(roles_strict['test']['cluster_group_id'])
)
eval_holdout_strict_shas = (
    set(roles_strict['val_dev']['text_sha256']) |
    set(roles_strict['val_cal_c1']['text_sha256']) |
    set(roles_strict['val_c2_tune']['text_sha256']) |
    set(roles_strict['test']['text_sha256'])
)
df_8llm_all = df_clean[(df_clean['dataset'] == 'anti_pluto_llm') & (df_clean['sub_corpus'] == 'legacy_seeded_8llm')].drop_duplicates(subset=['text_sha256'], keep='first').reset_index(drop=True)
df_8llm_safe = df_8llm_all[
    (~df_8llm_all['cluster_group_id'].isin(eval_holdout_strict_groups)) &
    (~df_8llm_all['text_sha256'].isin(eval_holdout_strict_shas))
].reset_index(drop=True)
weak8llm_dropped_for_eval_overlap = len(df_8llm_all) - len(df_8llm_safe)

tr_weak_bal = pd.concat([tr_st_bal, df_8llm_safe], ignore_index=True).drop_duplicates(subset=['text_sha256'], keep='first').sample(frac=1.0, random_state=SEED).reset_index(drop=True)
assert_exact_zero_label_conflict(tr_weak_bal, 'label', 'TrackA_WithWeak8LLM_train')
assert not (set(tr_weak_bal['cluster_group_id']) & eval_holdout_strict_groups), 'WithWeak8LLM train leaked StrictPhish eval/test clusters!'
assert not (set(tr_weak_bal['text_sha256']) & eval_holdout_strict_shas), 'WithWeak8LLM train leaked StrictPhish eval/test SHA!'
save_pq(tr_weak_bal.drop(columns=['strat_a'], errors='ignore'), 'track_a_with_weak_8llm/train_balanced.parquet')

```

### 3.4. Manual Audit Horvitz-Thompson Inclusion Probabilities (`v25-stress-audit`)
```python
eval_parts = []
dev_cands = []
for st, g in strata_groups.items():
    g_shuf = g.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    n_e = alloc_eval[st]
    part_e = g_shuf.iloc[:n_e].copy()
    part_e['n_clusters_in_stratum'] = len(g)
    part_e['n_sampled_in_stratum'] = n_e
    part_e['p_cluster'] = float(n_e) / float(len(g))
    part_e['ht_weight'] = 1.0 / (part_e['p_cluster'] * part_e['p_row_given_cluster'])
    eval_parts.append(part_e)
    if len(g_shuf) > n_e:
        dev_cands.append(g_shuf.iloc[n_e:])

df_audit_eval = pd.concat(eval_parts, ignore_index=True).sample(frac=1.0, random_state=SEED + 1).reset_index(drop=True)
df_audit_eval.insert(0, 'audit_id', [f'EVAL_{i+1:03d}' for i in range(len(df_audit_eval))])

df_dev_pool = pd.concat(dev_cands, ignore_index=True) if dev_cands else df_cl_reps.iloc[:0]
df_audit_dev = df_dev_pool.sample(n=min(target_dev, len(df_dev_pool)), random_state=SEED + 2).reset_index(drop=True)
df_audit_dev.insert(0, 'audit_id', [f'DEV_{i+1:03d}' for i in range(len(df_audit_dev))])

```

---

## 4. Trích đoạn code thật nguyên văn từ C1.2 (`phishing-q1-c1-invariant-encoder.ipynb`)

### 4.1. View-2 Pairing tất định (bit-identical cho M2b vs M3) & Tính lại `x_num_2` cho mọi nhánh (`c12-model`)
```python
    def _get_view2(self, idx: int) -> tuple[str, np.ndarray, str]:
        # Per-(seed, epoch, idx) RNG guarantees M2b and M3 see BIT-IDENTICAL View-2 pairs & masks!
        local_rng = random.Random(self.pair_seed * 9973 + self.epoch * 1_000_003 + idx)
        # Branch 1: Anti-PLUTO real masked/ pair + its OWN recomputed x_num
        mv = self.text_masked[idx]
        if mv and len(mv) >= 15 and idx in self.X_num_masked:
            return mv, self.X_num_masked[idx], 'real_masked_pair'
        # Branch 2: PhishFuzzer paired same-Original_ID variant + THAT variant's OWN text_url_dropped x_num
        oid = self.orig_ids[idx]
        if oid is not None and not (isinstance(oid, float) and math.isnan(oid)):
            peers = self.orig_id_pool.get(int(oid), [])
            if len(peers) > 1:
                cand = local_rng.choice(peers)
                if cand == idx:
                    cand = peers[(peers.index(idx) + 1) % len(peers)]
                v2_txt = self.text_url_dropped[cand]
                x2 = self.X_num_url_dropped.get(cand, scale_16_vec(extract_16_features_vec(v2_txt), self.scaler))
                return v2_txt, x2, 'phishfuzzer_orig_id_peer'
        # Branch 3 (CRITICAL C1.2 FIX): Legacy / modern_bec_2llm -> recompute 16 features AFTER stochastic_span_mask!
        v2_txt = stochastic_span_mask(self.text_url_dropped[idx], mask_prob=0.15, rng_local=local_rng)
        x2 = scale_16_vec(extract_16_features_vec(v2_txt), self.scaler)
        return v2_txt, x2, 'synthetic_urldrop_span_mask'

```

### 4.2. 5 Unit Tests bắt buộc chạy trước train + Ngưỡng Order-Statistic trên `val_cal_c1` (`c12-utils`)
```python
def fit_val_cal_fpr_threshold(val_cal_logits: np.ndarray, val_cal_labels: np.ndarray, temperature: float = 1.0, max_fpr: float = 0.01) -> float:
    '''Fit operating threshold STRICTLY on val_cal_c1 negatives (NEVER val_dev, NEVER test!).'''
    if len(np.unique(val_cal_labels)) < 2:
        return 0.5
    p1 = F.softmax(torch.tensor(val_cal_logits, dtype=torch.float32) / temperature, dim=-1).numpy()[:, 1]
    neg_p = np.sort(p1[val_cal_labels == 0])
    if len(neg_p) == 0:
        return 0.95
    # Exact order-statistic rule: allow at most floor(max_fpr * n_neg) FPs on val_cal_c1
    n_neg = len(neg_p)
    max_fp = int(math.floor(max_fpr * n_neg))
    idx = max(0, min(n_neg - 1, n_neg - max_fp - 1))
    thr = float(neg_p[idx]) + 1e-6
    return float(np.clip(thr, 0.05, 1.0))


```
```python
def run_c12_unit_tests(df_sample: pd.DataFrame):
    # Test 1: Explicit known-feature-change test for x_num_2 after masking!
    txt_orig = 'URGENT! | Verify your password for $500 invoice immediately!'
    txt_mask = '<ENT> | Verify your <ENT> for <ENT> invoice <ENT>'
    v_orig = extract_16_features_vec(txt_orig)
    v_mask = extract_16_features_vec(txt_mask)
    idx_excl = FEATURE_COLS.index('f_excl_log')
    idx_curr = FEATURE_COLS.index('f_currency_cnt')
    idx_urg = FEATURE_COLS.index('f_cta_urgency')
    idx_cred = FEATURE_COLS.index('f_cta_credential')
    assert v_mask[idx_excl] < v_orig[idx_excl], 'UnitTest FAIL: f_excl_log did not drop after masking!'
    assert v_mask[idx_curr] < v_orig[idx_curr], 'UnitTest FAIL: f_currency_cnt did not drop after masking!'
    assert v_mask[idx_urg] < v_orig[idx_urg], 'UnitTest FAIL: f_cta_urgency did not drop after masking!'
    assert v_mask[idx_cred] < v_orig[idx_cred], 'UnitTest FAIL: f_cta_credential did not drop after masking!'

    # Test 2: DualViewEmailDataset x_num_2 exact synchronization across ALL 3 View-2 branches + M2b/M3 pair determinism
    sc = StandardScaler().fit(df_sample[FEATURE_COLS].fillna(0.0).to_numpy(dtype=np.float32))
    ds1 = DualViewEmailDataset(df_sample, sc, label_col='label', is_train=True, dual_view=True, pair_seed=SEED)
    ds2 = DualViewEmailDataset(df_sample, sc, label_col='label', is_train=True, dual_view=True, pair_seed=SEED)
    ds1.set_epoch(1)
    ds2.set_epoch(1)
    branches_seen = set()
    max_diff = 0.0
    for i in range(min(60, len(df_sample))):
        v2_a, x2_a, br_a = ds1._get_view2(i)
        v2_b, x2_b, br_b = ds2._get_view2(i)
        assert v2_a == v2_b and np.array_equal(x2_a, x2_b), 'UnitTest FAIL: M2b/M3 View-2 determinism violated!'
        x2_recomp = scale_16_vec(extract_16_features_vec(v2_a), sc)
        max_diff = max(max_diff, float(np.max(np.abs(x2_a - x2_recomp))))
        branches_seen.add(br_a)
    assert max_diff < 1e-5, f'UnitTest FAIL: x_num_2 desync max_abs_diff={max_diff}'

    # Test 3: Clopper-Pearson exact sample sizes (0 FP @ 299 <= 1%, 1 FP @ 473 <= 1%)
    assert clopper_pearson_upper_95(0, 299) <= 0.01, 'UnitTest FAIL: CP95(0, 299) > 0.01'
    assert clopper_pearson_upper_95(1, 473) <= 0.01, 'UnitTest FAIL: CP95(1, 473) > 0.01'

    # Test 4: Prevalence-adjusted Precision arithmetic
    p_adj = prevalence_adjusted_precision(0.90, 0.01, 1.0 / 11.0)
    assert abs(p_adj - (0.90 / (0.90 + 10.0 * 0.01))) < 1e-9, 'UnitTest FAIL: pi-precision formula!'

    # Test 5: Inference metadata invariance (scrambling dataset/source/orig_id/label gives bit-exact logits!)
    seed_everything(SEED)
    m_tmp = InvariantDualViewPhishNet(BACKBONE, len(FEATURE_COLS), 2, use_tabular=True).to(DEVICE)
    sub = df_sample.iloc[:8].copy().reset_index(drop=True)
    sub_scr = sub.copy()
    sub_scr['dataset'] = 'scrambled_ds'
    sub_scr['source'] = 'scrambled_src'
    sub_scr['sub_corpus'] = 'scrambled_sub'
    sub_scr['orig_id'] = 999999
    sub_scr['label'] = 1 - sub_scr['label']
    l1, _ = predict_logits(m_tmp, sub, sc, 'label', 'text_canonical', 'recompute', batch_size=4)
    l2, _ = predict_logits(m_tmp, sub_scr, sc, 'label', 'text_canonical', 'recompute', batch_size=4)
    assert float(np.max(np.abs(l1 - l2))) == 0.0, 'UnitTest FAIL: inference depended on metadata!'
    res_single = infer_single_email(m_tmp, sc, 1.0, 'Urgent Notice', 'Please verify your account.')
    assert len(res_single['probs_cal']) == 2 and abs(sum(res_single['probs_cal']) - 1.0) < 1e-5
    del m_tmp
    if DEVICE.type == 'cuda':
        torch.cuda.empty_cache()
    print(f'[ALL 5 C1.2 UNIT TESTS PASS] x_num_2 max_abs_diff={max_diff:.2e} | branches={sorted(branches_seen)} | meta_invariance=0.0')


```

### 4.3. Primary Endpoint Paired Cluster Bootstrap (`M3 − M2b`, `B=1000`) (`c12-utils`)
```python
def paired_cluster_bootstrap_m3_vs_m2b(
    df_test: pd.DataFrame,
    p_m2b_can: np.ndarray,
    p_m2b_drop: np.ndarray,
    thr_m2b: float,
    p_m3_can: np.ndarray,
    p_m3_drop: np.ndarray,
    thr_m3: float,
    B: int = BOOTSTRAP_B,
    seed: int = SEED,
) -> dict:
    '''Pre-Registered Paired Cluster Bootstrap (B=1000 by cluster_group_id) for Primary & Secondary Endpoints.'''
    rng_b = np.random.default_rng(seed)
    y = df_test['label'].to_numpy()
    u4 = df_test['url_status_4way'].to_numpy()
    cl_ids = df_test['cluster_group_id'].to_numpy()

    cl_to_rows = defaultdict(list)
    for idx, cid in enumerate(cl_ids):
        cl_to_rows[cid].append(idx)
    uniq_cl = list(cl_to_rows.keys())
    cl_arrays = [np.array(cl_to_rows[c], dtype=np.int64) for c in uniq_cl]
    n_cl = len(cl_arrays)

    def _compute_metrics(sel_idx: np.ndarray):
        ys = y[sel_idx]
        us = u4[sel_idx]
        p2c, p2d = p_m2b_can[sel_idx], p_m2b_drop[sel_idx]
        p3c, p3d = p_m3_can[sel_idx], p_m3_drop[sel_idx]

        # Primary: naturally_urlless phishing Recall at each model's val_cal_c1 thr@FPR<=1%
        m_ul = (ys == 1) & (us == 'naturally_urlless')
        rec_ul_2 = float((p2c[m_ul] >= thr_m2b).mean()) if m_ul.any() else float('nan')
        rec_ul_3 = float((p3c[m_ul] >= thr_m3).mean()) if m_ul.any() else float('nan')

        # Overall Recall@val_cal_FPR<=1% & Macro-F1
        m_pos = (ys == 1)
        rec_all_2 = float((p2c[m_pos] >= thr_m2b).mean()) if m_pos.any() else float('nan')
        rec_all_3 = float((p3c[m_pos] >= thr_m3).mean()) if m_pos.any() else float('nan')
        f1_2 = float(f1_score(ys, (p2c >= 0.5).astype(int), average='macro', zero_division=0))
        f1_3 = float(f1_score(ys, (p3c >= 0.5).astype(int), average='macro', zero_division=0))

        # Paired Flip Rate & mean |p_can - p_drop| on has_url_raw
        m_hu = (us == 'has_url_raw')
        flip_2 = float(((p2c[m_hu] >= thr_m2b) != (p2d[m_hu] >= thr_m2b)).mean()) if m_hu.any() else float('nan')
        flip_3 = float(((p3c[m_hu] >= thr_m3) != (p3d[m_hu] >= thr_m3)).mean()) if m_hu.any() else float('nan')
        mdiff_2 = float(np.abs(p2c[m_hu] - p2d[m_hu]).mean()) if m_hu.any() else float('nan')
        mdiff_3 = float(np.abs(p3c[m_hu] - p3d[m_hu]).mean()) if m_hu.any() else float('nan')

        return {
            'primary_delta_recall_naturally_urlless': rec_ul_3 - rec_ul_2,
            'delta_recall_overall_at_val_fpr1': rec_all_3 - rec_all_2,
            'delta_macro_f1': f1_3 - f1_2,
            'delta_flip_rate_at_val_fpr1': flip_3 - flip_2,
            'delta_mean_abs_prob_diff': mdiff_3 - mdiff_2,
```

### 4.4. Khớp chính xác số bước optimizer `WithWeak8LLM` (`c12-session2`) & LOLO lọc cả `train + val_dev + val_cal_c1` (`c12-session3`)
```python
    # Compute exact StrictPhish M3 optimizer steps (reads SESSION_1 ckpt if present, else exact formula)
    ckpt_s1 = OUT_DIR / 'c1_track_a_best.pt'
    if ckpt_s1.exists():
        matched_strict_steps = int(torch.load(ckpt_s1, map_location='cpu', weights_only=False)['optimizer_steps_executed'])
    else:
        n_tr_eff = min(48, len(tr_strict)) if SMOKE_TEST_MODE else len(tr_strict)
        ep_eff = 1 if SMOKE_TEST_MODE else EPOCHS_TRACK_A
        strict_steps_per_ep = max(math.ceil((n_tr_eff // max(EFFECTIVE_BS, 1)) / GRAD_ACCUM), 1)
        matched_strict_steps = strict_steps_per_ep * ep_eff

    tr_weak = pd.read_parquet(DATA_DIR / 'track_a_with_weak_8llm/train_balanced.parquet')
    # Hard anti-leak check vs StrictPhish eval/test
    strict_eval_g = set(vd_strict['cluster_group_id']) | set(vc_strict['cluster_group_id']) | set(vc2_strict['cluster_group_id']) | set(te_strict['cluster_group_id'])
    assert not (set(tr_weak['cluster_group_id']) & strict_eval_g), 'WithWeak8LLM train overlapped StrictPhish eval/test!'

```
```python
    def _split_pool_3role_disjoint(df_pool: pd.DataFrame, target_groups: set) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
        n_before = len(df_pool)
        clean_pool = df_pool[~df_pool['cluster_group_id'].isin(target_groups)].reset_index(drop=True)
        n_removed = n_before - len(clean_pool)
        n_sp = 8 if (not SMOKE_TEST_MODE and clean_pool['cluster_group_id'].nunique() >= 24) else 3
        sgkf = StratifiedGroupKFold(n_splits=n_sp, shuffle=True, random_state=SEED)
        fids = np.zeros(len(clean_pool), dtype=int)
        for fi, (_, vi) in enumerate(sgkf.split(clean_pool, clean_pool['label'], groups=clean_pool['cluster_group_id'])):
            fids[vi] = fi
        d_tr = clean_pool[fids < n_sp - 2].reset_index(drop=True)
        d_vd = clean_pool[fids == n_sp - 2].reset_index(drop=True)
        d_vc = clean_pool[fids == n_sp - 1].reset_index(drop=True)
        # HARD ASSERT: 0 cluster overlap between target AND all 3 of train / val_dev / val_cal_c1!
        for r_nm, d_r in [('train', d_tr), ('val_dev', d_vd), ('val_cal_c1', d_vc)]:
            assert not (set(d_r['cluster_group_id']) & target_groups), f'LOLO leak between target and {r_nm}!'
        assert not (set(d_tr['cluster_group_id']) & set(d_vd['cluster_group_id']))
        assert not (set(d_tr['cluster_group_id']) & set(d_vc['cluster_group_id']))
        assert not (set(d_vd['cluster_group_id']) & set(d_vc['cluster_group_id']))
        return d_tr, d_vd, d_vc, n_removed

```

---

## 5. Câu hỏi chốt cho Reviewer #2 (Vòng 3 — Pre-Kaggle Gate)

1. Soi kỹ các đoạn code thật ở Mục 3 & 4: còn **bug logic, rò rỉ dữ liệu ngầm, hoặc sai sót toán học** nào trong:
   - `derive_url_status_4way` / 6 cờ URL trước cắt 20k,
   - `Exact Conflict Purge` + `anchor_gated_union` + `Tier 3c PhishFuzzer`,
   - `Track A-StrictPhish` vs `Track A-WithWeak8LLM` + 5-role split,
   - `fit_val_cal_fpr_threshold` (order-statistic rule trên `val_cal_c1`), `paired_cluster_bootstrap_m3_vs_m2b`, hay `_split_pool_3role_disjoint` (LOLO)?
2. Khi chạy full V2.5 trên Kaggle CPU (`~400k` bản ghi, 0 internet), có rủi ro **OOM RAM (30 GB)** hay **timeout CPU (12h)** ở đoạn nào (vd `X_all_sem` CSR, Tier 3c `23k × 170k`, hay `compute_dual_vectorizer_cosine_audit`) cần tối ưu trước khi push không?
3. **Phán quyết Vòng 3:** **GO (push V2.5 lên Kaggle CPU để lấy `audit_report_v2_5.json` + bảng thật `lolo_generator_breakdown.csv` + `M0a..M0d` làm bằng chứng cho Cổng phản biện số 2 trước khi đốt T4)** hay **FIX FIRST (nêu chính xác điểm phải vá trong code)**?
