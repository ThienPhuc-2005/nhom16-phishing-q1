# PEER REVIEW PACKET — VÒNG 3B (XÁC MINH VÁ TOÀN BỘ 9 ĐIỂM FIX FIRST V2.5.1 + C1.2.1 TRƯỚC KAGGLE CPU)

> **Gửi Reviewer #2:** Toàn bộ **3 điểm FIX FIRST cho V2.5 CPU** + **6 điểm cho C1.2 T4** + **kiểm định HT Audit & chạy Offline CPU** mà bạn chỉ ra ở Vòng 3 đã được vá trực tiếp trong code thật (`V2.5.1` & `C1.2.1`) và chạy lại **toàn bộ ca tái hiện (reproducer tests)** của bạn.
> **Mục tiêu lượt duyệt ngắn này:** xác nhận **GO** để push `V2.5.1` chạy full trên Kaggle CPU (`~400k` dòng, `enable_internet: false`) lấy `audit_report_v2_5.json`, `lolo_generator_breakdown.csv` và `M0a..M0d` thật cho Cổng phản biện số 2.

---

## 1. Bảng xác minh vá từng điểm FIX FIRST của Reviewer #2 (kèm ca tái hiện đã PASS)

| # | Điểm Reviewer #2 bắt ở Vòng 3 | Bản vá trong V2.5.1 / C1.2.1 | Kết quả kiểm định tái hiện |
|---|---|---|---|
| **V2.5-1** | `exact_conflict_drop` chung làm nhãn Weak-8LLM có thể xóa mất dòng Strict (`S` Nazario bị xóa khi thêm `W` 8-LLM) | Bỏ hẳn xóa trên bảng chung (`df_clean` nguyên vẹn). `compute_track_exact_conflict_mask` chỉ chạy **bên trong từng track** (`StrictPhish`, `Track B`, `LOLO`, `Legacy`). Khóa xong 5 vai trò `StrictPhish` trước, rồi khi ghép `Weak8LLM` chỉ loại dòng Weak xung đột hash — **0 dòng Strict bị đụng**. `sha256_norm` trả `''` cho body `<20` ký tự tránh đụng hash rỗng/boilerplate. | Reproducer `S (Nazario=1) + P` vs `+ W (8LLM=0, same hash)`: `StrictPhish row_ids` giữ nguyên `[100, 101]` trong cả 2 lượt (**PASS**). |
| **V2.5-2** | `derive_url_status_4way` trả `naturally_urlless` khi `provenance='unknown'`, `meta=-1`; `compute_features=False` ghi `0` giống đã quét | Mặc định luôn trả **`'unknown'`**. Chỉ trả `'naturally_urlless'` khi `raw_provenance_trust in ('raw_unmodified', 'detokenized_legacy')` với mọi cờ nội dung `== 0`, HOẶC `preprocessed_corpus` kèm `raw_meta_url_flag == 0`. Khi `compute_features=False` ghi **`-1`** (chưa quét). Thêm cột `has_url_token_in_canonical`. | Reproducer truth table (`unknown/-1 -> unknown`, `unscanned -1 -> unknown`, `preprocessed/-1 -> unknown`, `preprocessed/0 -> naturally_urlless`) (**PASS**). |
| **V2.5-3** | Shadowing biến `fuz_idxs`, duyệt 2 chiều `PhishFuzzer↔PhishFuzzer`, RAM dense `1500×23.100`, thiếu thống kê cạnh bị anchor từ chối cắt biên split | Đổi tên sạch `all_fuz_idxs` (`assert` khớp tổng PhishFuzzer & thứ tự `row_id`). Chuyển **100% Tier 3a/3b/3c & cosine audit sang Sparse CSR** (`sparse_csr_block_hits` — **0 mảng dense `.toarray()`**), chỉ duyệt vô hướng `ci > fi`, xuất `candidate / accepted / anchor_rejected / anchor_rejected_cross_strict_split_count`, `nearest_train_row_id_{35k,30k}`, `actual_vocab_size`, `rss_mb`, `sec_per_block`, và `top20_high_cosine_pairs`. | Tier 3 Sparse CSR hoàn thành `0.74s` (smoke), `RSS=310.4 MB`, xuất đầy đủ telemetry + `top20_high_cosine_pairs` (**PASS**). |
| **V2.5-4** | Manual audit HT: đảm bảo 1 cụm 1 tầng, độc lập train/val/cal, RNG riêng từng tầng, giải thích `442/441` smoke | `manual_audit_eval_250` rút **100% từ `StrictPhish test`** (0% giao `train/val_dev/val_cal_c1`, oversample cụm dương `naturally_urlless` ≥40% để đủ mẫu số vàng), mỗi cụm gắn duy nhất 1 tầng, dùng `default_rng(SEED + 10_000 + st_idx)` độc lập, assert `0 < p_cluster ≤ 1` và `0 < p_row_given_cluster ≤ 1`. `dev_50` lấy riêng từ `val_c2_tune`. Ghi rõ `track_a_strict_split_scheme` (`20-fold` full vs `5-fold SMOKE fallback`). | `zero_train_val_cal_overlap_verified = True`; `n_matched_both_models = 100%` eval clusters (**PASS**). |
| **C1.2-1** | `fit_val_cal_fpr_threshold`: tập toàn âm rơi về `0.5`; `299` âm bão hòa `p=1.0` bị clip dính `299/299` FP; `floor(0.01*299)=2` có xác suất vượt 1% là `42.43%` | Chuyển sang **float64 logit margin** `(z1 - z0)/T` với phép so **nghiêm ngặt `margin > thr_margin`**; cho phép tập calibration toàn âm; trả đồng thời ngưỡng thực nghiệm (`thr_margin_empirical`) VÀ ngưỡng **Tong et al. 95% mức cụm** (`BinomCDF(j, n_neg_clusters, 0.01) ≤ 0.05`) kèm `status` tường minh (không fallback im lặng về `0.5`). | Reproducer 299 âm bão hòa `logit=[0, 20]` (`prob=1.0`): **`0/299` FP**, `tong95_j_max_fp=0`, `tong95(298)=None`, `tong95(299)=0`, `tong95(473)=1` (**PASS**). |
| **C1.2-2** | Tách flip rate hiệu dụng sau cắt 384 token (`effective_token_diff_only`) vs `all_has_url_raw` | `compute_url_invariance_paired` & `paired_cluster_bootstrap_m3_vs_m2b` tách riêng `effective_token_diff_only` (`encode_head_tail(can) != encode_head_tail(drop)`), báo `pct_has_url_raw_with_effective_encoder_diff`. | Xuất cả 2 lát cắt trong `SESSION_0` & `SESSION_1` (**PASS**). |
| **C1.2-3** | Tách `source_labeled_test` bootstrap vs **Verified-Gold Paired HT ΔRecall** (`Σ wᵢ(d₃ᵢ − d₂ᵢ) / Σ wᵢ`) + nêu rõ định nghĩa FPR | `SESSION_1` lưu cả `c1_track_a_m2b_test_preds.parquet` và `c1_track_a_test_preds_for_c2.parquet`. `evaluate_verified_gold_paired_hook` ghép 1-1 theo `row_id`, tính đúng `Σ wᵢ(d₃ᵢ − d₂ᵢ) / Σ wᵢ` + báo `n_verified_naturally_urlless_phish_clusters`, tách `rep_row_fpr` vs `cluster_any_fp_rate`. | Reproducer 2 thư (1 dương thật, 1 âm thật bị nguồn gắn dương): `ht_paired_delta_recall_naturally_urlless = 0.0` (không bị nhảy `+0.50`) (**PASS**). |
| **C1.2-4** | LOLO `split_pool_3role_disjoint` trên 12 dòng / 2 cụm trả `6/6/0` lọt assert | Kiểm tra hậu chia `len > 0`, đủ 2 lớp ở `train`/`val_dev`, `n_neg_vc ≥ 1`; nếu thiếu trả `status = 'unestimable_...'` rõ ràng. | Reproducer 12 dòng / 2 cụm A, B: trả `unestimable_insufficient_clusters` (**PASS**). |
| **C1.2-5** | `_get_view2` tính eager `dict.get`, chọn peer lệch đều, unit test chưa assert đủ 3 nhánh / DataLoader trace / offline-serving parity; công thức bước fallback; chế độ CPU offline không Internet | Fix lazy `if cand in dict`, chọn đều trên `[p for p in peers if p != idx]`, nâng cấp **8 unit tests** (ép chọn đủ 3 nhánh, so trace 2 DataLoader thật, kiểm parity token+feature offline vs serving), lưu `len_train_loader` + `train_split_sha256` trong ckpt, thêm `SESSION_0A_CPU_ONLY_OFFLINE` chạy `M0a..M0d` 0 Internet. | Toàn bộ **8 unit tests** + **cả 5 sessions** (`SESSION_0A`, `SESSION_0..3`) PASS trong `47.52s` (**0 lỗi, 0 warning**). |

---

## 2. Kết quả thực tế Smoke Test V2.5.1 + C1.2.1 (cả 5 sessions & toàn bộ reproducers)

- **Tổng thời gian:** `47.52s` (`V2.5.1`: `11.93s`; `C1.2.1` 5 sessions: `{'SESSION_0A_CPU_ONLY_OFFLINE': 11.72, 'SESSION_0_CPU_AND_T4_BENCH': 5.51, 'SESSION_1_STRICT_M2B_M3': 4.77, 'SESSION_2_ABLATIONS_WEAK': 6.19, 'SESSION_3_TRACK_B_LOLO_DRIFT': 7.28}`)
- **Chế độ chia & phân rã vai trò `StrictPhish` (giải thích minh bạch số `442/441` ở smoke):**
```json
{
  "split_scheme": "5-fold SMOKE fallback (20/20/20/20/20)",
  "exact_conflict_purged_by_track": {
    "track_a_strict_phish": {
      "conflicting_text_sha256_groups": 0,
      "conflicting_body_sha256_groups": 0,
      "rows_purged": 0
    },
    "legacy_seeded_8llm_internal": {
      "conflicting_text_sha256_groups": 0,
      "conflicting_body_sha256_groups": 0,
      "rows_purged": 0
    },
    "track_b_3class": {
      "conflicting_text_sha256_groups": 0,
      "conflicting_body_sha256_groups": 0,
      "rows_purged": 0
    },
    "lolo_anti_pluto_llm": {
      "conflicting_text_sha256_groups": 0,
      "conflicting_body_sha256_groups": 0,
      "rows_purged": 0
    },
    "legacy_lodo_temporal": {
      "conflicting_text_sha256_groups": 0,
      "conflicting_body_sha256_groups": 0,
      "rows_purged": 0
    }
  },
  "role_breakdown": {
    "train": {
      "n_rows": 441,
      "n_clusters": 172,
      "label_counts": {
        "0": 281,
        "1": 160
      }
    },
    "val_dev": {
      "n_rows": 442,
      "n_clusters": 174,
      "label_counts": {
        "0": 283,
        "1": 159
      }
    },
    "val_cal_c1": {
      "n_rows": 442,
      "n_clusters": 179,
      "label_counts": {
        "0": 283,
        "1": 159
      }
    },
    "val_c2_tune": {
      "n_rows": 441,
      "n_clusters": 179,
      "label_counts": {
        "0": 282,
        "1": 159
      }
    },
    "test": {
      "n_rows": 441,
      "n_clusters": 179,
      "label_counts": {
        "0": 283,
        "1": 158
      }
    }
  },
  "tier3_sparse_csr_telemetry": {
    "X_all_sem_shape": [
      3645,
      15886
    ],
    "X_all_sem_nnz": 288306,
    "X_all_sem_dtype": "float32",
    "rss_after_tier3_mb": 245.5,
    "tier3_total_sec": 0.74,
    "tier3a_sec_per_block_mean": 0.026,
    "tier3c_sec_per_block_mean": 0.046,
    "edge_stats": {
      "candidate_edges": 319,
      "accepted_unions": 85,
      "already_same_cluster": 234
    },
    "llm_unions": 59,
    "llm_hum_unions": 7,
    "fuz_fuz_unions_undirected": 18,
    "fuz_hum_unions": 1,
    "cross_label_edges_c68": 0,
    "anchor_rejected_cross_strict_split_count": 0,
    "anchor_rejected_cross_strict_split_sample": []
  },
  "manual_audit": {
    "dev_clusters_from_val_c2_tune": 50,
    "eval_clusters_from_strict_test": 179,
    "eval_naturally_urlless_pos_clusters": 30,
    "eval_strata_count": 13,
    "zero_train_val_cal_overlap_verified": true
  }
}
```
- **Top-5 cặp cosine cao nhất + vocab telemetry trong `track_a_strict_test_cosine_audit`:**
```json
{
  "train_full_35k_meta": {
    "n_train_rows": 441,
    "actual_vocab_size": 4249,
    "elapsed_sec": 0.09,
    "overall": {
      "p50": 0.2311,
      "p90": 0.4242,
      "p95": 0.5051,
      "p99": 0.8862,
      "max": 0.966,
      "n_ge_050": 25,
      "n_ge_055": 17,
      "n_ge_060": 14,
      "n_ge_065": 13
    }
  },
  "train_bal_30k_meta": {
    "n_train_rows": 441,
    "actual_vocab_size": 4249,
    "elapsed_sec": 0.09,
    "overall": {
      "p50": 0.2311,
      "p90": 0.4242,
      "p95": 0.5051,
      "p99": 0.8862,
      "max": 0.966,
      "n_ge_050": 25,
      "n_ge_055": 17,
      "n_ge_060": 14,
      "n_ge_065": 13
    }
  },
  "top5_high_cosine_pairs": [
    {
      "test_row_id": 2867,
      "dataset": "legacy",
      "source": "enron",
      "label": 0,
      "nearest_train_row_id_35k": 2862,
      "cos_35k": 0.966,
      "nearest_train_row_id_30k": 2862,
      "cos_30k": 0.966
    },
    {
      "test_row_id": 2857,
      "dataset": "legacy",
      "source": "enron",
      "label": 0,
      "nearest_train_row_id_35k": 2853,
      "cos_35k": 0.9462,
      "nearest_train_row_id_30k": 2853,
      "cos_30k": 0.9462
    },
    {
      "test_row_id": 2850,
      "dataset": "legacy",
      "source": "enron",
      "label": 0,
      "nearest_train_row_id_35k": 2853,
      "cos_35k": 0.9137,
      "nearest_train_row_id_30k": 2853,
      "cos_30k": 0.9137
    },
    {
      "test_row_id": 2812,
      "dataset": "legacy",
      "source": "enron",
      "label": 0,
      "nearest_train_row_id_35k": 2853,
      "cos_35k": 0.9095,
      "nearest_train_row_id_30k": 2853,
      "cos_30k": 0.9095
    },
    {
      "test_row_id": 2869,
      "dataset": "legacy",
      "source": "enron",
      "label": 0,
      "nearest_train_row_id_35k": 2856,
      "cos_35k": 0.891,
      "nearest_train_row_id_30k": 2856,
      "cos_30k": 0.891
    }
  ]
}
```
- **Offline CPU `SESSION_0A_CPU_ONLY_OFFLINE` (`M0c` effective post-384-token URL diff & Tong95 status):**
```json
{
  "M0c_threshold_info": {
    "status": "ok",
    "rule": "strict_gt_float64_logit_margin (margin > thr_margin)",
    "n_neg_rows": 283,
    "n_neg_clusters": 112,
    "emp_max_fp_allowed": 2,
    "emp_fp_achieved_on_val_cal": 2,
    "thr_margin_empirical": 1.048597,
    "thr_prob_empirical": 0.740505,
    "tong95_status": "insufficient_neg_clusters_for_95pct_guarantee (n=112<299)",
    "tong95_j_max_fp": null,
    "thr_margin_tong95": 1.999145,
    "thr_prob_tong95": 0.880707
  },
  "M0c_url_invariance_paired": {
    "n_has_url_raw": 255,
    "n_effective_token_diff": 207,
    "pct_has_url_raw_with_effective_encoder_diff": 81.18,
    "all_has_url_raw": {
      "n": 255,
      "n_clusters": 73,
      "paired_flip_rate_at_05": 0.0,
      "paired_flip_rate_at_val_fpr1": 0.0,
      "mean_abs_prob_diff": 0.0034,
      "p95_abs_prob_diff": 0.0143,
      "recall_can_at_val_fpr1": 0.8548,
      "recall_drop_at_val_fpr1": 0.8548,
      "fpr_can_at_val_fpr1": 0.0259,
      "fpr_drop_at_val_fpr1": 0.0259
    },
    "effective_token_diff_only": {
      "n": 207,
      "n_clusters": 54,
      "paired_flip_rate_at_05": 0.0,
      "paired_flip_rate_at_val_fpr1": 0.0,
      "mean_abs_prob_diff": 0.0042,
      "p95_abs_prob_diff": 0.018,
      "recall_can_at_val_fpr1": 0.8947,
      "recall_drop_at_val_fpr1": 0.8947,
      "fpr_can_at_val_fpr1": 0.0237,
      "fpr_drop_at_val_fpr1": 0.0237
    }
  }
}
```
- **End-to-End Verified-Gold Paired HT Hook trên cặp dự đoán `M2b` & `M3` thật từ `SESSION_1`:**
```json
{
  "label_source": "verified_gold_manual_audit_strict_test",
  "fpr_unit": "representative_single_row_per_cluster_ht_weighted",
  "n_selected": 179,
  "n_labeled": 179,
  "n_matched_both_models": 179,
  "n_verified_naturally_urlless_phish_clusters": 48,
  "ht_paired_delta_recall_naturally_urlless": {
    "point": 0.0,
    "ci95": [
      0.0,
      0.0
    ]
  },
  "ht_m3_recall_naturally_urlless": 0.0,
  "ht_m2b_recall_naturally_urlless": 0.0,
  "ht_paired_delta_recall_all_pos": {
    "point": 0.0,
    "ci95": [
      0.0,
      0.0
    ]
  },
  "ht_m3_rep_row_fpr": {
    "point": 0.0094,
    "ci95": [
      0.0,
      0.0233
    ]
  },
  "ht_m2b_rep_row_fpr": 0.0094
}
```

---

## 3. Trích đoạn code thật của các bản vá V2.5.1

### 3.1. Conservative `derive_url_status_4way` (default = `'unknown'`, unscanned = `-1`)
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
    # ROUND-3 FIX: Default is ALWAYS 'unknown'; ONLY return 'naturally_urlless' with positive verification of absence!
    # 1) Detected URL in text OR metadata -> 'has_url_raw'
    if raw_has_http_or_href == 1 or raw_has_spaced_url == 1 or raw_has_bare_domain == 1 or raw_meta_url_flag == 1:
        return 'has_url_raw'
    # 2) Detected placeholder -> 'placeholder_present'
    if raw_has_placeholder == 1:
        return 'placeholder_present'
    # 3) Unscanned content flags (-1) -> NEVER claim naturally_urlless!
    if min(raw_has_http_or_href, raw_has_spaced_url, raw_has_bare_domain, raw_has_placeholder) < 0:
        return 'unknown'
    # 4) Contradictory PhishFuzzer motivation ('Follow the link' yet 0 URL found) -> 'unknown'
    if str(motivation).strip().lower() == 'follow the link':
        return 'unknown'
    # 5) Verified raw or detokenized legacy text scanned pre-truncation & pre-HTML strip -> 'naturally_urlless'
    if raw_provenance_trust in ('raw_unmodified', 'detokenized_legacy'):
        return 'naturally_urlless'
    # 6) Preprocessed corpus (Anti-PLUTO): requires BOTH text scan == 0 AND explicit author metadata url_count == 0
    if raw_provenance_trust == 'preprocessed_corpus' and raw_meta_url_flag == 0:
        return 'naturally_urlless'
    # 7) Conservative default for 'unknown' provenance or missing metadata
    return 'unknown'


```

### 3.2. Per-Track `compute_track_exact_conflict_mask` + Sparse-CSR `anchor_gated_union` & `sparse_csr_block_hits`
```python
def compute_track_exact_conflict_mask(df_sub: pd.DataFrame, label_col: str) -> tuple[np.ndarray, dict]:
    # ROUND-3 FIX: Exact conflict purge scoped EXCLUSIVELY inside a single track's own eligible rows!
    drop_m = np.zeros(len(df_sub), dtype=bool)
    lbl_v = df_sub[label_col].to_numpy()
    counts = {}
    for sha_col in ('text_sha256', 'body_sha256'):
        buckets = defaultdict(list)
        for pos, h in enumerate(df_sub[sha_col].tolist()):
            if h:  # empty '' (bodies < 20 chars) skipped cleanly
                buckets[h].append(pos)
        n_conf_g = 0
        for h, pos_list in buckets.items():
            if len(pos_list) < 2:
                continue
            if len({int(lbl_v[p]) for p in pos_list}) > 1:
                n_conf_g += 1
                for p in pos_list:
                    drop_m[p] = True
        counts[f'conflicting_{sha_col}_groups'] = n_conf_g
    counts['rows_purged'] = int(drop_m.sum())
    return drop_m, counts


```
```python
def anchor_gated_union(g1: int, g2: int, edge_cos: float, min_anchor_cos: float) -> bool:
    tier3_edge_stats['candidate_edges'] += 1
    r1, r2 = uf_find(g1), uf_find(g2)
    if r1 == r2:
        tier3_edge_stats['already_same_cluster'] += 1
        return False
    if comp_size[r1] + comp_size[r2] > ANCHOR_SIZE_GATE:
        a1, a2 = comp_anchor[r1], comp_anchor[r2]
        a_cos = float(X_all_sem[a1].multiply(X_all_sem[a2]).sum())
        if a_cos < min_anchor_cos:
            tier3_edge_stats['anchor_rejected'] += 1
            anchor_rejected_pairs.append((g1, g2, round(edge_cos, 4), round(a_cos, 4)))
            return False
    tier3_edge_stats['accepted_unions'] += 1
    return uf_union(g1, g2)


def sparse_csr_block_hits(X_left, X_right, min_thr: float):
    # Memory-safe sparse CSR matmul: yields (local_row, local_col, val) strictly for val >= min_thr without dense .toarray()!
    prod = (X_left @ X_right.T).tocsr()
    indptr, indices, data = prod.indptr, prod.indices, prod.data
    n_rows = prod.shape[0]
    for r in range(n_rows):
        p0, p1 = indptr[r], indptr[r + 1]
        if p0 == p1:
            continue
        d_slice = data[p0:p1]
        hi = np.where(d_slice >= min_thr)[0]
        if len(hi) == 0:
            continue
        c_slice = indices[p0:p1][hi]
        v_slice = d_slice[hi]
        yield r, c_slice, v_slice


```

### 3.3. `Track A-WithWeak8LLM` ghép sau khi khóa Strict (không đụng dòng Strict) + Sparse Top-1 `compute_dual_vectorizer_cosine_audit`
```python
# === 4b. TRACK A-WithWeak8LLM (Added AFTER StrictPhish is locked; drops ONLY conflicting Weak rows, NEVER Strict rows!) ===
eval_holdout_strict_groups = (
    set(roles_strict['val_dev']['cluster_group_id']) |
    set(roles_strict['val_cal_c1']['cluster_group_id']) |
    set(roles_strict['val_c2_tune']['cluster_group_id']) |
    set(roles_strict['test']['cluster_group_id'])
)
eval_holdout_strict_shas = (
    (set(roles_strict['val_dev']['text_sha256']) |
     set(roles_strict['val_cal_c1']['text_sha256']) |
     set(roles_strict['val_c2_tune']['text_sha256']) |
     set(roles_strict['test']['text_sha256'])) - {''}
)
eval_holdout_strict_bshas = (
    (set(roles_strict['val_dev']['body_sha256']) |
     set(roles_strict['val_cal_c1']['body_sha256']) |
     set(roles_strict['val_c2_tune']['body_sha256']) |
     set(roles_strict['test']['body_sha256'])) - {''}
)

df_8llm_all = df_clean[(df_clean['dataset'] == 'anti_pluto_llm') & (df_clean['sub_corpus'] == 'legacy_seeded_8llm')].reset_index(drop=True)
w8_drop_m, w8_drop_stats = compute_track_exact_conflict_mask(df_8llm_all, 'label')
exact_conflict_purged_by_track['legacy_seeded_8llm_internal'] = w8_drop_stats
df_8llm_clean = df_8llm_all[~w8_drop_m].drop_duplicates(subset=['text_sha256'], keep='first').reset_index(drop=True)

# Remove any 8-LLM row whose cluster/hash overlaps StrictPhish eval/test OR has exact-SHA opposite label vs StrictPhish train!
tr_st_sha_lbl = {h: int(y) for h, y in zip(tr_st_bal['text_sha256'], tr_st_bal['label']) if h}
tr_st_bsha_lbl = {h: int(y) for h, y in zip(tr_st_bal['body_sha256'], tr_st_bal['label']) if h}
keep_8llm = []
weak_vs_strict_conflict_cnt = 0
for _, row in df_8llm_clean.iterrows():
    if row['cluster_group_id'] in eval_holdout_strict_groups:
        keep_8llm.append(False); continue
    if row['text_sha256'] in eval_holdout_strict_shas or row['body_sha256'] in eval_holdout_strict_bshas:
        keep_8llm.append(False); continue
    y_w = int(row['label'])
    if (row['text_sha256'] in tr_st_sha_lbl and tr_st_sha_lbl[row['text_sha256']] != y_w) or        (row['body_sha256'] in tr_st_bsha_lbl and tr_st_bsha_lbl[row['body_sha256']] != y_w):
        weak_vs_strict_conflict_cnt += 1
        keep_8llm.append(False); continue
    keep_8llm.append(True)

df_8llm_safe = df_8llm_clean[keep_8llm].reset_index(drop=True)
tr_weak_bal = pd.concat([tr_st_bal, df_8llm_safe], ignore_index=True).drop_duplicates(subset=['text_sha256'], keep='first').sample(frac=1.0, random_state=SEED).reset_index(drop=True)
assert_exact_zero_label_conflict(tr_weak_bal, 'label', 'TrackA_WithWeak8LLM_train')
assert not (set(tr_weak_bal['cluster_group_id']) & eval_holdout_strict_groups)
```
```python
def compute_dual_vectorizer_cosine_audit(df_eval: pd.DataFrame, df_tr_full: pd.DataFrame, df_tr_bal: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df_out = df_eval.copy()
    ev_txt = df_out['text_url_dropped'].fillna('').tolist()
    audit_stats = {}

    for tag, df_tr_ref, max_f in [
        ('train_full_35k', df_tr_full, 35000),
        ('train_bal_30k', df_tr_bal, 30000),
    ]:
        t_c = time.time()
        tr_txt = df_tr_ref['text_url_dropped'].fillna('').tolist()
        tr_rids = df_tr_ref['row_id'].to_numpy(dtype=np.int64)
        vec = TfidfVectorizer(max_features=max_f, stop_words='english', min_df=2, sublinear_tf=True, dtype=np.float32)
        X_tr = vec.fit_transform(tr_txt)
        X_ev = vec.transform(ev_txt)
        max_cos = np.zeros(len(ev_txt), dtype=np.float32)
        best_rid = np.full(len(ev_txt), -1, dtype=np.int64)
        for s0 in range(0, len(tr_txt), 8000):
            s1 = min(s0 + 8000, len(tr_txt))
            X_tr_b = X_tr[s0:s1]
            rids_b = tr_rids[s0:s1]
            for e0 in range(0, len(ev_txt), 2000):
                e1 = min(e0 + 2000, len(ev_txt))
                prod = (X_ev[e0:e1] @ X_tr_b.T).tocsr()
                indptr, indices, data = prod.indptr, prod.indices, prod.data
                for r in range(e1 - e0):
                    p0, p1 = indptr[r], indptr[r + 1]
                    if p0 == p1:
                        continue
                    d_s = data[p0:p1]
                    best_k = int(np.argmax(d_s))
                    val = float(d_s[best_k])
                    g_e = e0 + r
                    if val > max_cos[g_e]:
                        max_cos[g_e] = val
                        best_rid[g_e] = int(rids_b[int(indices[p0 + best_k])])
        df_out[f'cos_max_{tag}'] = max_cos
        df_out[f'nearest_train_row_id_{tag}'] = best_rid
        audit_stats[tag] = {
            'n_train_rows': len(tr_txt),
            'actual_vocab_size': len(vec.vocabulary_),
            'elapsed_sec': round(time.time() - t_c, 2),
            'overall': {
                'p50': round(float(np.percentile(max_cos, 50)), 4),
                'p90': round(float(np.percentile(max_cos, 90)), 4),
                'p95': round(float(np.percentile(max_cos, 95)), 4),
                'p99': round(float(np.percentile(max_cos, 99)), 4),
                'max': round(float(max_cos.max()) if len(max_cos) else 0.0, 4),
                'n_ge_050': int((max_cos >= 0.50).sum()),
                'n_ge_055': int((max_cos >= 0.55).sum()),
                'n_ge_060': int((max_cos >= 0.60).sum()),
                'n_ge_065': int((max_cos >= 0.65).sum()),
            },
            'by_dataset': {
                ds_k: {
                    'n': int((df_out['dataset'].to_numpy() == ds_k).sum()),
                    'p95': round(float(np.percentile(max_cos[df_out['dataset'].to_numpy() == ds_k], 95)), 4),
                    'max': round(float(max_cos[df_out['dataset'].to_numpy() == ds_k].max()), 4),
                    'n_ge_050': int((max_cos[df_out['dataset'].to_numpy() == ds_k] >= 0.50).sum()),
                    'n_ge_065': int((max_cos[df_out['dataset'].to_numpy() == ds_k] >= 0.65).sum()),
                }
                for ds_k in sorted(df_out['dataset'].unique())
            },
        }
    df_out['is_near_train_cos50'] = (df_out['cos_max_train_full_35k'] >= 0.50).astype(np.int64)
    # Export top-20 highest-cosine test/train pairs for transparent inspection
    top20 = df_out.nlargest(20, 'cos_max_train_full_35k')
    audit_stats['top20_high_cosine_pairs'] = [
        {
            'test_row_id': int(r['row_id']),
            'dataset': str(r['dataset']),
            'source': str(r['source']),
            'label': int(r['label']),
            'nearest_train_row_id_35k': int(r['nearest_train_row_id_train_full_35k']),
            'cos_35k': round(float(r['cos_max_train_full_35k']), 4),
            'nearest_train_row_id_30k': int(r['nearest_train_row_id_train_bal_30k']),
            'cos_30k': round(float(r['cos_max_train_bal_30k']), 4),
        }
        for _, r in top20.iterrows()
    ]
```

### 3.4. Manual Audit rút 100% từ `StrictPhish test` + RNG độc lập từng tầng (`0 < p ≤ 1`)
```python
# Eval frame = StrictPhish test ONLY (ensures 100% of eval clusters are matchable to BOTH M2b and M3 test preds with 0% train/val overlap!)
test_audit_pool = roles_strict['test'].copy()
test_audit_pool['gold_stratum'] = np.where(
    test_audit_pool['label'] == 1,
    'test_pos|' + test_audit_pool['url_status_4way'].astype(str) + '|' + test_audit_pool['dataset'].astype(str),
    'test_neg|' + test_audit_pool['neg_stratum'].astype(str),
)

# Deterministic cluster-level stratum assignment (1 unique stratum per cluster, 1 random representative row with exact p_row_given_cluster = 1/cluster_size)
cl_reps = []
for cl_idx, (cl_id, g) in enumerate(sorted(test_audit_pool.groupby('cluster_group_id'), key=lambda kv: kv[0])):
    cl_rng = np.random.default_rng(SEED + 50_000 + cl_idx)
    pick_i = int(cl_rng.integers(0, len(g)))
    row = g.iloc[pick_i].to_dict()
    row['cluster_size'] = int(len(g))
    row['p_row_given_cluster'] = 1.0 / float(len(g))
    # Majority stratum within cluster so each cluster maps uniquely to 1 stratum
    row['gold_stratum_unique'] = str(g['gold_stratum'].mode().iloc[0])
    row['split_track_a_strict'] = 'test'
    cl_reps.append(row)
df_test_cl = pd.DataFrame(cl_reps)
assert df_test_cl['cluster_group_id'].is_unique
assert not (set(df_test_cl['cluster_group_id']) & forbidden_train_cal_groups), 'Gold eval pool overlapped train/val/cal!'

# Collapse tiny strata (< 3 clusters)
st_c = df_test_cl['gold_stratum_unique'].value_counts()
df_test_cl['audit_stratum_merged'] = df_test_cl['gold_stratum_unique'].where(
    df_test_cl['gold_stratum_unique'].isin(st_c[st_c >= 3].index), 'other_small_test_strata'
)

# Target 250 eval clusters from StrictPhish test, oversampling naturally_urlless positive strata (at least 40% of budget up to available cap)
target_eval = min(250, len(df_test_cl))
strata_map = {st: g.reset_index(drop=True) for st, g in sorted(df_test_cl.groupby('audit_stratum_merged'))}
alloc_eval = {}
urlless_pos_keys = [k for k in strata_map if k.startswith('test_pos|naturally_urlless')]
other_keys = [k for k in strata_map if k not in urlless_pos_keys]

# Allocate up to 40% of eval budget to naturally_urlless positive clusters (guarantees strong verified-gold primary denominator!)
ul_budget = min(int(0.40 * target_eval), sum(len(strata_map[k]) for k in urlless_pos_keys))
ul_avail_tot = max(sum(len(strata_map[k]) for k in urlless_pos_keys), 1)
for k in urlless_pos_keys:
    alloc_eval[k] = min(len(strata_map[k]), max(1, int(round(ul_budget * len(strata_map[k]) / ul_avail_tot))))

rem_budget = max(0, target_eval - sum(alloc_eval.values()))
oth_avail_tot = max(sum(len(strata_map[k]) for k in other_keys), 1)
for k in other_keys:
    alloc_eval[k] = min(len(strata_map[k]), max(1, int(round(rem_budget * len(strata_map[k]) / oth_avail_tot))))

# Trim / top-up to exact target_eval
while sum(alloc_eval.values()) > target_eval:
    k_max = max(alloc_eval, key=lambda k: alloc_eval[k])
    if alloc_eval[k_max] > 1:
        alloc_eval[k_max] -= 1
    else:
        break
while sum(alloc_eval.values()) < target_eval:
    cands = [k for k in alloc_eval if alloc_eval[k] < len(strata_map[k])]
    if not cands:
        break
    k_best = max(cands, key=lambda k: len(strata_map[k]) - alloc_eval[k])
    alloc_eval[k_best] += 1

eval_parts = []
for st_idx, (st, g) in enumerate(strata_map.items()):
    st_rng = np.random.default_rng(SEED + 10_000 + st_idx)  # Independent RNG stream per stratum!
    n_e = alloc_eval[st]
    chosen_pos = st_rng.choice(len(g), size=n_e, replace=False)
    part_e = g.iloc[chosen_pos].copy()
    part_e['n_clusters_in_stratum'] = len(g)
    part_e['n_sampled_in_stratum'] = n_e
    part_e['p_cluster'] = float(n_e) / float(len(g))
    part_e['ht_weight'] = 1.0 / (part_e['p_cluster'] * part_e['p_row_given_cluster'])
    assert (part_e['p_cluster'] > 0).all() and (part_e['p_cluster'] <= 1.0).all()
    assert (part_e['p_row_given_cluster'] > 0).all() and (part_e['p_row_given_cluster'] <= 1.0).all()
    eval_parts.append(part_e)
```

---

## 4. Trích đoạn code thật của các bản vá C1.2.1

### 4.1. Continuous Float64 Logit-Margin `fit_val_cal_fpr_threshold` + Exact Tong et al. 95% Cluster Rule
```python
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
) -> dict:
    # ROUND-3 FIX:
    # 1) Operates on continuous float64 logit margin with STRICT inequality (margin > thr_margin) -> zero 1.0-clip FP bug!
    # 2) Allows negative-only calibration sets cleanly (model is already fixed!).
    # 3) Returns BOTH empirical order-stat threshold AND Tong et al. 95%-confidence cluster-level threshold + explicit status!
    neg_mask = (np.asarray(val_cal_labels) == 0)
    n_neg_rows = int(neg_mask.sum())
    if n_neg_rows == 0:
        return {
            'status': 'unestimable_no_negatives', 'n_neg_rows': 0, 'n_neg_clusters': 0,
            'thr_margin_empirical': float('inf'), 'thr_prob_empirical': 1.0,
            'tong95_status': 'unestimable_no_negatives', 'tong95_j_max_fp': None, 'thr_margin_tong95': float('inf'),
        }

    margins_neg = np.sort(calibrated_margin(val_cal_logits[neg_mask], temperature))
    # Empirical threshold: with strict '>', setting thr = margins_neg[n - max_fp - 1] ensures <= max_fp empirical FPs even with ties!
    max_fp_emp = int(math.floor(max_fpr * n_neg_rows))
    idx_emp = max(0, min(n_neg_rows - 1, n_neg_rows - max_fp_emp - 1))
    thr_margin_emp = float(margins_neg[idx_emp])
    emp_fp_achieved = int((margins_neg > thr_margin_emp).sum())

    # Cluster-level Tong et al. 95%-confidence rule (reduces correlated PhishFuzzer variants to 1 max-margin per cluster!)
    if val_cal_clusters is not None:
        cl_neg = np.asarray(val_cal_clusters)[neg_mask]
        cl_max = defaultdict(lambda: -float('inf'))
        for cid, m_val in zip(cl_neg, calibrated_margin(val_cal_logits[neg_mask], temperature)):
            if m_val > cl_max[cid]:
                cl_max[cid] = float(m_val)
        cl_margins_sorted = np.sort(np.array(list(cl_max.values()), dtype=np.float64))
    else:
        cl_margins_sorted = margins_neg
    n_neg_cl = len(cl_margins_sorted)
    j_tong = tong_order_stat_max_fp(n_neg_cl, alpha_fpr=max_fpr, delta_conf=delta_conf)
    if j_tong is not None:
        idx_t = max(0, min(n_neg_cl - 1, n_neg_cl - j_tong - 1))
        thr_margin_t95 = float(cl_margins_sorted[idx_t])
        tong_status = 'ok_95pct_cluster_guaranteed'
    else:
        thr_margin_t95 = float(cl_margins_sorted[-1])
        tong_status = f'insufficient_neg_clusters_for_95pct_guarantee (n={n_neg_cl}<299)'

```

### 4.2. Effective Post-384-Token `compute_url_invariance_paired` & Verified-Gold Paired HT Hook
```python
def compute_url_invariance_paired(
    df_eval: pd.DataFrame,
    m_can: np.ndarray,
    m_drop: np.ndarray,
    p_can: np.ndarray,
    p_drop: np.ndarray,
    thr_margin: float,
) -> dict:
    # ROUND-3 FIX: Separately reports all_has_url_raw vs effective_token_diff_only (pairs whose encoder input ACTUALLY differs after 384-tok Head+Tail!)
    m_url = (df_eval['url_status_4way'] == 'has_url_raw').to_numpy()
    if m_url.sum() == 0:
        return {'n_has_url_raw': 0, 'n_effective_token_diff': 0}

    eff_diff = np.array([
        encode_head_tail(tc) != encode_head_tail(td)
        for tc, td in zip(df_eval['text_canonical'].tolist(), df_eval['text_url_dropped'].tolist())
    ], dtype=bool)
    m_eff = m_url & eff_diff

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
        'n_has_url_raw': int(m_url.sum()),
        'n_effective_token_diff': int(m_eff.sum()),
        'pct_has_url_raw_with_effective_encoder_diff': round(100.0 * float(m_eff.sum()) / max(int(m_url.sum()), 1), 2),
        'all_has_url_raw': _slice_stats(m_url),
        'effective_token_diff_only': _slice_stats(m_eff),
    }


```
```python
def evaluate_verified_gold_paired_hook(
    preds_m2b_df: pd.DataFrame,
    preds_m3_df: pd.DataFrame,
    gold_csv_path: Path,
    private_key_path: Path,
    B: int = 1000,
) -> dict:
    # ROUND-3 FIX: Joins BOTH M2b & M3 1-to-1 by row_id onto manually verified gold labels (StrictPhish test ONLY!),
    # computes exact Horvitz-Thompson Paired Delta = sum w_i (d_3i - d_2i) / sum w_i on verified naturally_urlless phishing!
    gold = pd.read_csv(gold_csv_path)
    key = pd.read_parquet(private_key_path)
    n_selected = len(key)
    merged = gold.merge(key, on=['audit_id', 'row_id', 'cluster_group_id'], how='inner')
    if 'split_track_a_strict' in merged.columns:
        merged = merged[merged['split_track_a_strict'] == 'test'].copy()

    valid = merged[merged['rater_label_4class'].isin(['phishing', 'commercial_spam', 'legitimate'])].copy()
    n_labeled = len(valid)

    m2_sub = preds_m2b_df[['row_id', 'pred_val_fpr1pct']].rename(columns={'pred_val_fpr1pct': 'd2'})
    m3_sub = preds_m3_df[['row_id', 'pred_val_fpr1pct']].rename(columns={'pred_val_fpr1pct': 'd3'})
    joined = valid.merge(m2_sub, on='row_id', how='inner').merge(m3_sub, on='row_id', how='inner').reset_index(drop=True)
    n_matched = len(joined)
    if n_matched == 0:
        return {'n_selected': n_selected, 'n_labeled': n_labeled, 'n_matched_both_models': 0}

    joined['y_gold'] = (joined['rater_label_4class'] == 'phishing').astype(int)
    w = joined['ht_weight'].to_numpy(dtype=np.float64)
    yg = joined['y_gold'].to_numpy()
    u4 = joined['url_status_4way'].to_numpy()
    d2 = joined['d2'].to_numpy(dtype=np.float64)
    d3 = joined['d3'].to_numpy(dtype=np.float64)

    n_ver_ul_pos = int(((yg == 1) & (u4 == 'naturally_urlless')).sum())

    def _ht_paired(idx_arr: np.ndarray):
        wi, ygi, u4i, d2i, d3i = w[idx_arr], yg[idx_arr], u4[idx_arr], d2[idx_arr], d3[idx_arr]
        m_ul = (ygi == 1) & (u4i == 'naturally_urlless')
        m_pos = (ygi == 1)
        m_neg = (ygi == 0)
        d_ul = float(np.sum(wi[m_ul] * (d3i[m_ul] - d2i[m_ul])) / np.sum(wi[m_ul])) if m_ul.any() else float('nan')
        rec3_ul = float(np.sum(wi[m_ul] * d3i[m_ul]) / np.sum(wi[m_ul])) if m_ul.any() else float('nan')
        rec2_ul = float(np.sum(wi[m_ul] * d2i[m_ul]) / np.sum(wi[m_ul])) if m_ul.any() else float('nan')
        d_all = float(np.sum(wi[m_pos] * (d3i[m_pos] - d2i[m_pos])) / np.sum(wi[m_pos])) if m_pos.any() else float('nan')
        fpr3 = float(np.sum(wi[m_neg] * d3i[m_neg]) / np.sum(wi[m_neg])) if m_neg.any() else float('nan')
        fpr2 = float(np.sum(wi[m_neg] * d2i[m_neg]) / np.sum(wi[m_neg])) if m_neg.any() else float('nan')
        return d_ul, rec3_ul, rec2_ul, d_all, fpr3, fpr2

    pt = _ht_paired(np.arange(n_matched))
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
        'label_source': 'verified_gold_manual_audit_strict_test',
        'fpr_unit': 'representative_single_row_per_cluster_ht_weighted',
        'n_selected': n_selected, 'n_labeled': n_labeled, 'n_matched_both_models': n_matched,
        'n_verified_naturally_urlless_phish_clusters': n_ver_ul_pos,
```

### 4.3. Validated LOLO `split_pool_3role_disjoint`, Uniform Lazy `_get_view2` & 8 Built-in Unit Tests
```python
def split_pool_3role_disjoint(df_pool: pd.DataFrame, target_groups: set) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int, str]:
    # ROUND-3 FIX: Validates post-split class & cluster counts; returns explicit status instead of silent empty cal!
    n_before = len(df_pool)
    clean_pool = df_pool[~df_pool['cluster_group_id'].isin(target_groups)].reset_index(drop=True)
    n_removed = n_before - len(clean_pool)
    n_cl = int(clean_pool['cluster_group_id'].nunique())
    if n_cl < 3 or clean_pool['label'].nunique() < 2:
        empty = clean_pool.iloc[:0].copy()
        return clean_pool, empty, empty, n_removed, 'unestimable_insufficient_clusters'

    n_sp = 8 if (not SMOKE_TEST_MODE and n_cl >= 24) else min(n_cl, 3)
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

    # Post-split sufficiency check (catches pathological 2-cluster / empty-cal folds!)
    if len(d_tr) == 0 or len(d_vd) == 0 or len(d_vc) == 0:
        return d_tr, d_vd, d_vc, n_removed, 'unestimable_empty_role'
    if d_tr['label'].nunique() < 2 or d_vd['label'].nunique() < 2:
        return d_tr, d_vd, d_vc, n_removed, 'unestimable_single_class_train_or_dev'
    if int((d_vc['label'] == 0).sum()) == 0:
        return d_tr, d_vd, d_vc, n_removed, 'unestimable_no_negatives_in_val_cal'
    return d_tr, d_vd, d_vc, n_removed, 'ok'


```
```python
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

```
```python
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

    # Test 4: Reviewer #2 Reproducer — 299 all-negative float32 saturated prob==1.0 (logit=[0, 20]) -> MUST give 0/299 FP + Tong95 j=0!
    sat_logits = np.tile(np.array([[0.0, 20.0]], dtype=np.float32), (299, 1))
    sat_labels = np.zeros(299, dtype=np.int64)
    sat_cl = np.array([f'c_{i}' for i in range(299)])
    ti = fit_val_cal_fpr_threshold(sat_logits, sat_labels, sat_cl, temperature=1.0, max_fpr=0.01)
    assert ti['status'] == 'ok' and ti['tong95_j_max_fp'] == 0 and ti['tong95_status'] == 'ok_95pct_cluster_guaranteed'
    sat_margins = calibrated_margin(sat_logits, 1.0)
    assert int((sat_margins > ti['thr_margin_empirical']).sum()) == 0, 'UnitTest4 FAIL: saturated 1.0 flagged FPs!'
    assert tong_order_stat_max_fp(298, 0.01, 0.05) is None and tong_order_stat_max_fp(299, 0.01, 0.05) == 0 and tong_order_stat_max_fp(473, 0.01, 0.05) == 1
    assert clopper_pearson_upper_95(0, 299) <= 0.01 and clopper_pearson_upper_95(1, 473) <= 0.01

    # Test 5: Prevalence-adjusted Precision arithmetic
    assert abs(prevalence_adjusted_precision(0.90, 0.01, 1.0 / 11.0) - (0.90 / 1.00)) < 1e-9

    # Test 6: Reviewer #2 Reproducer — 12-row 2-cluster pathological LOLO pool MUST be flagged unestimable!
    df_path = pd.DataFrame({
        'cluster_group_id': ['A'] * 6 + ['B'] * 6,
        'label': [0, 1, 0, 1, 0, 1] * 2,
    })
    _, _, _, _, st_path = split_pool_3role_disjoint(df_path, set())
    assert st_path != 'ok', f'UnitTest6 FAIL: 2-cluster pool silently returned {st_path}!'

    # Test 7: Reviewer #2 Reproducer — Verified Gold Paired HT Hook (source-labeled Δ=+0.50 vs verified-gold Δ=0.00!)
    tmp_dir = OUT_DIR / '_ut_gold'
    tmp_dir.mkdir(exist_ok=True)
    pd.DataFrame([
        {'audit_id': 'G1', 'row_id': 10, 'cluster_group_id': 'c1', 'rater_label_4class': 'phishing'},
        {'audit_id': 'G2', 'row_id': 20, 'cluster_group_id': 'c2', 'rater_label_4class': 'legitimate'},
    ]).to_csv(tmp_dir / 'g.csv', index=False)
    pd.DataFrame([
        {'audit_id': 'G1', 'row_id': 10, 'cluster_group_id': 'c1', 'split_track_a_strict': 'test', 'audit_stratum_merged': 's1', 'url_status_4way': 'naturally_urlless', 'ht_weight': 1.0},
        {'audit_id': 'G2', 'row_id': 20, 'cluster_group_id': 'c2', 'split_track_a_strict': 'test', 'audit_stratum_merged': 's1', 'url_status_4way': 'naturally_urlless', 'ht_weight': 1.0},
    ]).to_parquet(tmp_dir / 'k.parquet', index=False)
    p2_df = pd.DataFrame([{'row_id': 10, 'pred_val_fpr1pct': 1}, {'row_id': 20, 'pred_val_fpr1pct': 0}])
    p3_df = pd.DataFrame([{'row_id': 10, 'pred_val_fpr1pct': 1}, {'row_id': 20, 'pred_val_fpr1pct': 1}])
    gh = evaluate_verified_gold_paired_hook(p2_df, p3_df, tmp_dir / 'g.csv', tmp_dir / 'k.parquet', B=20)
    assert gh['ht_paired_delta_recall_naturally_urlless']['point'] == 0.0, f'UnitTest7 FAIL: verified gold delta={gh}'
    assert gh['n_verified_naturally_urlless_phish_clusters'] == 1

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
```

---

## 5. Câu hỏi chốt (Vòng 3B — Pre-Kaggle CPU Gate)
1. Cả **3 bản vá V2.5 CPU** (per-track exact purge, conservative URL default=`unknown`/unscanned=`-1`, Sparse-CSR Tier 3 + undirected + anchor-rejected cross-split + top-1 cosine audit) và **6 bản vá C1.2** (float64 logit margin `>`, Tong95 cluster order-stat, effective 384-tok flip rate, Verified-Gold Paired HT hook, validated LOLO split, uniform lazy `_get_view2` + offline CPU mode) đã giải quyết dứt điểm toàn bộ lỗi bạn nêu ở Vòng 3 chưa?
2. **Phán quyết:** **GO** để push **V2.5.1** chạy full trên **Kaggle CPU** (`enable_internet: false`) rồi gửi về `audit_report_v2_5.json`, `lolo_generator_breakdown.csv`, và `M0a..M0d` thật cho Cổng phản biện số 2 trước khi chạy T4?
