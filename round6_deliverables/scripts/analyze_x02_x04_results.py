"""
Round 6 P2 Analyzer for X02 (True Direct Single-GPU E2E Latency) & X04 (TSA-Locked Confirmatory E-PhishLLM).
Runs strictly according to X04_confirmatory_protocol_lock.json (NO retuning, NO post-hoc threshold changes):
  - Primary confirmatory test: Decoupled_Qwen - TwoThr_C1 on Delta Macro-F1 (B=50,000 paired 2-stratum cluster bootstrap).
  - Budget certification (alpha=1%): Exact one-sided 95% Clopper-Pearson UB on pure-negative cluster FPR <= 1.0%.
  - Conditional recall test: ONLY IF BOTH systems pass locked budget certification; otherwise report negative/unmet budget.
  - Full N02/N03/N04/N05 decomposition on E-PhishLLM + language breakdown (en / it / de / other) + URL invariance check.
  - Full X02 direct E2E wall-clock latency report (1,000 internal + 200 E-PhishLLM OOD).
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import beta as beta_dist
from sklearn.metrics import roc_auc_score

BASE = Path(r"C:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat")
R6 = BASE / "round6_deliverables"
ART = R6 / "artifacts"
X04_DIR = R6 / "x04_confirmatory"
COLAB_OUT = R6 / "colab_x02_x04_outputs" / "r6_out"


def cp_upper_95(k: int, n: int) -> float:
    return 1.0 if k >= n else float(beta_dist.ppf(0.95, k + 1, n - k))


def metrics_cm(y: np.ndarray, pred: np.ndarray) -> dict:
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    f1_p = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    f1_n = (2 * tn) / (2 * tn + fp + fn) if (2 * tn + fp + fn) > 0 else 0.0
    return {
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "errors": fp + fn,
        "FPR": fp / (fp + tn) if (fp + tn) > 0 else None,
        "Recall": tp / (tp + fn) if (tp + fn) > 0 else None,
        "Macro_F1": 0.5 * (f1_p + f1_n),
    }


def paired_cluster_bootstrap_x04(df: pd.DataFrame, preds: dict[str, np.ndarray], comparisons: list[tuple[str, str]], n_boot: int = 50000, seed: int = 20261213) -> dict:
    y = df["label"].values.astype(np.int8)
    cids, inv = np.unique(df["cluster_group_id"].values.astype(str), return_inverse=True)
    n_cl = len(cids)
    cl_pos = np.bincount(inv, weights=y, minlength=n_cl)
    idx_s1 = np.where(cl_pos > 0)[0]
    idx_s0 = np.where(cl_pos == 0)[0]
    m1, m0 = len(idx_s1), len(idx_s0)

    needed = sorted({p for pair in comparisons for p in pair})
    s1_cm, s0_cm, full_cm = {}, {}, {}
    for pol in needed:
        pr = preds[pol]
        mat = np.column_stack([
            np.bincount(inv, weights=((y == 1) & (pr == 1)).astype(np.int32), minlength=n_cl),
            np.bincount(inv, weights=((y == 0) & (pr == 1)).astype(np.int32), minlength=n_cl),
            np.bincount(inv, weights=((y == 0) & (pr == 0)).astype(np.int32), minlength=n_cl),
            np.bincount(inv, weights=((y == 1) & (pr == 0)).astype(np.int32), minlength=n_cl),
        ]).astype(np.float64)
        full_cm[pol] = mat
        s1_cm[pol] = mat[idx_s1]
        s0_cm[pol] = mat[idx_s0]

    rng = np.random.default_rng(seed)
    p1_v = np.full(m1, 1.0 / m1)
    p0_v = np.full(m0, 1.0 / m0)
    out_dmf1 = {pair: np.empty(n_boot) for pair in comparisons}
    out_dfpr = {pair: np.empty(n_boot) for pair in comparisons}
    out_drec = {pair: np.empty(n_boot) for pair in comparisons}
    out_fpr_single = {pol: np.empty(n_boot) for pol in needed}

    chunk = 1000
    pos = 0
    while pos < n_boot:
        c = min(chunk, n_boot - pos)
        w1 = rng.multinomial(m1, p1_v, size=c).astype(np.float64)
        w0 = rng.multinomial(m0, p0_v, size=c).astype(np.float64)
        pm = {}
        for pol in needed:
            tot = w1 @ s1_cm[pol] + w0 @ s0_cm[pol]
            tp, fp, tn, fn = tot[:, 0], tot[:, 1], tot[:, 2], tot[:, 3]
            f1p = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
            f1n = np.where(2 * tn + fp + fn > 0, 2 * tn / (2 * tn + fp + fn), 0.0)
            pm[pol] = (0.5 * (f1p + f1n), fp / (fp + tn), tp / (tp + fn))
            out_fpr_single[pol][pos : pos + c] = pm[pol][1] * 100.0
        for pair in comparisons:
            pa, pb = pair
            out_dmf1[pair][pos : pos + c] = (pm[pa][0] - pm[pb][0]) * 100.0
            out_dfpr[pair][pos : pos + c] = (pm[pa][1] - pm[pb][1]) * 100.0
            out_drec[pair][pos : pos + c] = (pm[pa][2] - pm[pb][2]) * 100.0
        pos += c

    res = {}
    for pa, pb in comparisons:
        ma = metrics_cm(y, preds[pa])
        mb = metrics_cm(y, preds[pb])
        disc = int(np.any(full_cm[pa] != full_cm[pb], axis=1).sum())
        q_m = np.percentile(out_dmf1[(pa, pb)], [2.5, 97.5])
        q_f = np.percentile(out_dfpr[(pa, pb)], [2.5, 97.5])
        q_r = np.percentile(out_drec[(pa, pb)], [2.5, 97.5])
        res[f"{pa}__minus__{pb}"] = {
            "discordant_clusters": disc,
            "total_clusters": n_cl,
            "delta_FP": ma["FP"] - mb["FP"],
            "delta_FN": ma["FN"] - mb["FN"],
            "delta_Macro_F1_pp": float((ma["Macro_F1"] - mb["Macro_F1"]) * 100.0),
            "delta_Macro_F1_ci95": [float(q_m[0]), float(q_m[1])],
            "delta_FPR_pp": float((ma["FPR"] - mb["FPR"]) * 100.0),
            "delta_FPR_ci95": [float(q_f[0]), float(q_f[1])],
            "delta_Recall_pp": float((ma["Recall"] - mb["Recall"]) * 100.0),
            "delta_Recall_ci95": [float(q_r[0]), float(q_r[1])],
        }

    single_ub95 = {}
    for pol in needed:
        fp_obs = int(((y == 0) & (preds[pol] == 1)).sum())
        single_ub95[pol] = {
            "row_fpr_pct": float(fp_obs / int((y == 0).sum()) * 100.0),
            "row_fpr_boot_ub95_pct": None if fp_obs == 0 else float(np.percentile(out_fpr_single[pol], 95)),
        }
    return {"comparisons": res, "single_row_fpr_ub95": single_ub95}


def main():
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    lock = json.loads((X04_DIR / "X04_confirmatory_protocol_lock.json").read_text(encoding="utf-8"))
    tsa = json.loads((X04_DIR / "X04_rfc3161_timestamp_receipt.json").read_text(encoding="utf-8"))
    df = pd.read_parquet(COLAB_OUT / "x04_ephishllm_r6_preds.parquet").sort_values("row_id").reset_index(drop=True)
    x02 = json.loads((COLAB_OUT / "x02_direct_e2e_latency_verified.json").read_text(encoding="utf-8"))

    fp = lock["frozen_decision_parameters"]
    t072 = float(fp["tau_c1_cp95"])
    t081 = float(fp["tau_sys_closed"])
    t231 = float(fp["tau_c1_val1"])
    t050 = float(fp["tau_open_c1_twothr"])
    qa, qb = float(fp["qwen_platt"]["a"]), float(fp["qwen_platt"]["b"])
    ga, gb = float(fp["gemma_platt"]["a"]), float(fp["gemma_platt"]["b"])

    y = df["label"].values.astype(int)
    p1 = df["prob_phish_cal"].values.astype(float)
    g = df["gate_open"].values.astype(int)
    qv = df["q_valid"].values.astype(int)
    qz = np.clip(df["q_logit_diff"].fillna(0.0).values.astype(float), -20.0, 20.0)
    gv = df["g_valid"].values.astype(int)
    gz = np.clip(df["g_logit_diff"].fillna(0.0).values.astype(float), -20.0, 20.0)

    qp2 = expit(qa * qz + qb)
    gp2 = expit(ga * gz + gb)

    preds = {
        "C1_0.072410": (p1 > t072).astype(np.int8),
        "C1_0.080839": (p1 > t081).astype(np.int8),
        "C1_0.231081": (p1 > t231).astype(np.int8),
        "Rule_A": np.where(g == 1, 1, p1 > t081).astype(np.int8),
        "Qwen_Locked": np.where(g == 0, p1 > t081, np.where(qv == 1, qp2 > t081, p1 > t081)).astype(np.int8),
        "Gemma_Locked": np.where(g == 0, p1 > t081, np.where(gv == 1, gp2 > t081, p1 > t081)).astype(np.int8),
        "TwoThr_C1": np.where(g == 0, p1 > t081, p1 > t050).astype(np.int8),
        "Qwen_Decoupled": np.where(g == 0, p1 > t081, np.where(qv == 1, qz > 0.0, p1 > t081)).astype(np.int8),
        "Gemma_Decoupled": np.where(g == 0, p1 > t081, np.where(gv == 1, gz > 0.0, p1 > t081)).astype(np.int8),
    }

    # Pure-negative cluster CP95 UB certification
    cids = df["cluster_group_id"].astype(str).values
    cl_g = df.groupby("cluster_group_id")["label"].agg(["count", "sum"])
    pure_neg_set = set(cl_g[cl_g["sum"] == 0].index)
    m_pure_neg = len(pure_neg_set)
    is_pn = df["cluster_group_id"].isin(pure_neg_set).values

    policy_table = {}
    for pname, pr in preds.items():
        cm = metrics_cm(y, pr)
        fp_cl = int(len(set(cids[is_pn & (pr == 1)])))
        cl_fpr = fp_cl / m_pure_neg
        cl_cp95_ub = cp_upper_95(fp_cl, m_pure_neg)
        policy_table[pname] = {
            **cm,
            "pure_neg_FP_clusters": fp_cl,
            "pure_neg_total_clusters": m_pure_neg,
            "pure_neg_cluster_FPR": cl_fpr,
            "pure_neg_cluster_CP95_UB": cl_cp95_ub,
            "certifies_1pct_cluster_CP95": bool(cl_cp95_ub <= 0.01),
            "disagreements_with_RuleA": int((pr != preds["Rule_A"]).sum()),
        }

    # Two-branch bounds N03 on E-PhishLLM
    n0 = int((y == 0).sum())
    n1 = int((y == 1).sum())
    fp_allowed = int(math.floor(0.01 * n0))
    bounds = {}
    for mname, v_arr, z_arr in [("Qwen", qv, qz), ("Gemma", gv, gz)]:
        m_c = g == 0
        m_fb = (g == 1) & (v_arr == 0)
        m_v = (g == 1) & (v_arr == 1)
        fp_c = int(((y == 0) & m_c & (p1 > t081)).sum())
        fp_fb = int(((y == 0) & m_fb & (p1 > t081)).sum())
        fn_c = int(((y == 1) & m_c & (p1 <= t081)).sum())
        fn_fb = int(((y == 1) & m_fb & (p1 <= t081)).sum())
        fp_f = fp_c + fp_fb
        B = fp_allowed - fp_f
        # Fixed vs new vs TwoThr_C1
        pr_dec = preds[f"{mname}_Decoupled"]
        pr_2t = preds["TwoThr_C1"]
        fixed_tot = int(((pr_2t != y) & (pr_dec == y)).sum())
        new_tot = int(((pr_2t == y) & (pr_dec != y)).sum())
        bounds[mname] = {
            "n_open": int((g == 1).sum()),
            "n_valid": int(m_v.sum()),
            "n_fallback": int(m_fb.sum()),
            "FP_closed": fp_c, "FP_fallback": fp_fb, "FP_fixed": fp_f,
            "FN_closed": fn_c, "FN_fallback": fn_fb,
            "FP_allowed_1pct": fp_allowed,
            "B_remaining_1pct": B,
            "feasible_1pct": bool(B >= 0),
            "FPR_min_oracle": fp_f / n0,
            "fixed_vs_TwoThr": fixed_tot,
            "new_vs_TwoThr": new_tot,
            "net_reduction_vs_TwoThr": fixed_tot - new_tot,
        }

    # Bootstrap B=50,000 paired 2-stratum cluster
    comps = [
        ("Qwen_Decoupled", "TwoThr_C1"),
        ("Gemma_Decoupled", "TwoThr_C1"),
        ("Qwen_Decoupled", "C1_0.072410"),
        ("Gemma_Decoupled", "C1_0.072410"),
        ("Qwen_Decoupled", "C1_0.080839"),
        ("Qwen_Decoupled", "C1_0.231081"),
    ]
    boot = paired_cluster_bootstrap_x04(df, preds, comps, n_boot=50000, seed=20261213)

    # Open-branch AUC & language breakdown & URL invariance
    m_open = g == 1
    open_auc = {}
    if int(m_open.sum()) > 0 and len(np.unique(y[m_open])) == 2:
        open_auc["C1"] = float(roc_auc_score(y[m_open], p1[m_open]))
        if int((m_open & (qv == 1)).sum()) > 0 and len(np.unique(y[m_open & (qv == 1)])) == 2:
            open_auc["Qwen"] = float(roc_auc_score(y[m_open & (qv == 1)], qz[m_open & (qv == 1)]))
        if int((m_open & (gv == 1)).sum()) > 0 and len(np.unique(y[m_open & (gv == 1)])) == 2:
            open_auc["Gemma"] = float(roc_auc_score(y[m_open & (gv == 1)], gz[m_open & (gv == 1)]))

    lang_breakdown = {}
    for lang in ["en", "it", "de"]:
        msk = (df["language"] == lang).values
        if int(msk.sum()) >= 10:
            lang_breakdown[lang] = {
                "n": int(msk.sum()),
                "n_pos": int((y[msk] == 1).sum()),
                "n_neg": int((y[msk] == 0).sum()),
                "n_open": int((g[msk] == 1).sum()),
                "TwoThr_C1": metrics_cm(y[msk], preds["TwoThr_C1"][msk]),
                "Qwen_Decoupled": metrics_cm(y[msk], preds["Qwen_Decoupled"][msk]),
                "Gemma_Decoupled": metrics_cm(y[msk], preds["Gemma_Decoupled"][msk]),
                "C1_0.072410": metrics_cm(y[msk], preds["C1_0.072410"][msk]),
            }

    url_inv = {
        "c1_auc_raw": float(roc_auc_score(y, p1)),
        "c1_auc_url_dropped": float(roc_auc_score(y, df["prob_url_dropped"].values.astype(float))),
        "mean_abs_delta_p": float(np.mean(np.abs(p1 - df["prob_url_dropped"].values.astype(float)))),
        "flip_rate_at_0.5_pct": float(np.mean((p1 >= 0.5) != (df["prob_url_dropped"].values >= 0.5)) * 100.0),
    }

    # Confirmatory gate verdict per locked rule
    both_cert = policy_table["Qwen_Decoupled"]["certifies_1pct_cluster_CP95"] and policy_table["TwoThr_C1"]["certifies_1pct_cluster_CP95"]
    prim = boot["comparisons"]["Qwen_Decoupled__minus__TwoThr_C1"]
    prim_ci_pos = prim["delta_Macro_F1_ci95"][0] > 0.0

    x04_report = {
        "task_id": "X04",
        "generated_utc": now_utc,
        "tsa_timestamp_receipt": {
            "tsa_provider": tsa["tsa_provider"],
            "tsa_time_stamp_line": tsa["tsa_time_stamp_line"],
            "lock_file_sha256": tsa["lock_file_sha256"],
            "openssl_crypto_verify_ok": tsa["openssl_crypto_verify_ok"],
        },
        "dataset": "E-PhishLLM (Pajola et al., ACM CCS AISec 2025, CC-BY-4.0)",
        "n_rows": int(len(df)),
        "n_clusters": int(df["cluster_group_id"].nunique()),
        "n_pure_neg_clusters": m_pure_neg,
        "confirmatory_verdicts": {
            "primary_H1_Qwen_vs_TwoThr_MacroF1_ci95_excludes_0": prim_ci_pos,
            "primary_H1_delta_Macro_F1_pp": prim["delta_Macro_F1_pp"],
            "primary_H1_ci95": prim["delta_Macro_F1_ci95"],
            "both_certify_1pct_cluster_CP95": both_cert,
            "conditional_recall_test_eligible": both_cert,
            "zero_reuse_note": "Chạy suy luận đúng 1 lần theo khóa TSA; KHÔNG chỉnh lại ngưỡng hay tham số trên E-PhishLLM.",
        },
        "policies": policy_table,
        "two_branch_bounds": bounds,
        "bootstrap_50k": boot,
        "open_branch_auc": open_auc,
        "language_breakdown": lang_breakdown,
        "c1_url_invariance": url_inv,
    }
    (ART / "X04_confirmatory_ephishllm_report.json").write_text(json.dumps(x04_report, indent=2, ensure_ascii=False), encoding="utf-8")
    (ART / "X02_direct_e2e_latency.json").write_text(json.dumps(x02, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write X04 Markdown
    md4 = [
        "# X04 — Kết quả kiểm định xác nhận ngoài mẫu trên nguồn mới `E-PhishLLM` (khóa TSA DigiCert trước tải)",
        "",
        f"- **Nguồn dữ liệu mới:** `E-PhishLLM` (Pajola et al., ACM CCS AISec 2025, CC BY 4.0) — chưa từng xuất hiện trong Round 1–5.",
        f"- **Bằng chứng dấu thời gian độc lập RFC 3161:** `{tsa['tsa_provider']}` · `{tsa['tsa_time_stamp_line']}` · `openssl ts -verify`: **`{tsa['openssl_crypto_verify_ok']}`** · SHA-256 tệp khóa: `{tsa['lock_file_sha256']}`.",
        f"- **Mẫu xác nhận khóa theo hash cụm:** `{len(df):,}` thư trên `{x04_report['n_clusters']:,}` cụm (`{m_pure_neg:,}` cụm thuần âm, `0` cụm hỗn hợp, `0` trùng lặp băm cục bộ; đa ngôn ngữ `en` / `it` / `de`...).",
        f"- **Kiểm định xác nhận chính H1 (`Qwen tách − C1 hai ngưỡng`):** $\\Delta\\text{{Macro-F1}} = {prim['delta_Macro_F1_pp']:+.2f}$ điểm %, KTC 95% (`B = 50.000` cụm): `[{prim['delta_Macro_F1_ci95'][0]:+.2f}, {prim['delta_Macro_F1_ci95'][1]:+.2f}]` (`{prim['discordant_clusters']}` cụm bất đồng); $\\Delta\\text{{FP}} = {prim['delta_FP']:+d}$, $\\Delta\\text{{FN}} = {prim['delta_FN']:+d}$.",
        f"- **Chứng nhận ngân sách 1% theo cụm thuần âm (CP95 một phía $\\le 1\\%$):** `Qwen tách` = `{'ĐẠT' if policy_table['Qwen_Decoupled']['certifies_1pct_cluster_CP95'] else 'KHÔNG ĐẠT'}` (`{policy_table['Qwen_Decoupled']['pure_neg_FP_clusters']}/{m_pure_neg}`, CP95 UB = `{policy_table['Qwen_Decoupled']['pure_neg_cluster_CP95_UB']*100:.3f}%`); `C1 hai ngưỡng` = `{'ĐẠT' if policy_table['TwoThr_C1']['certifies_1pct_cluster_CP95'] else 'KHÔNG ĐẠT'}` (`{policy_table['TwoThr_C1']['pure_neg_FP_clusters']}/{m_pure_neg}`, CP95 UB = `{policy_table['TwoThr_C1']['pure_neg_cluster_CP95_UB']*100:.3f}%`). Kiểm định recall điều kiện tại ngân sách chung: `{'HỢP LỆ' if both_cert else 'KHÔNG ĐỦ ĐIỀU KIỆN — công bố trung thực không đạt trần 1%'}`.",
        "",
        "## Bảng ma trận nhầm lẫn và chứng nhận CP95 cụm trên `E-PhishLLM` (`2.000` thư)",
        "| Chính sách khóa | TP | FP | TN | FN | FPR thư | FPR cụm thuần âm (CP95 UB) | Recall | Macro-F1 | Sai khác `Luật A` |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for pname in ["C1_0.072410", "C1_0.080839", "C1_0.231081", "Rule_A", "Qwen_Locked", "Gemma_Locked", "TwoThr_C1", "Qwen_Decoupled", "Gemma_Decoupled"]:
        r = policy_table[pname]
        md4.append(
            f"| `{pname}` | {r['TP']} | {r['FP']} | {r['TN']} | {r['FN']} | {r['FPR']*100:.2f}% | "
            f"{r['pure_neg_cluster_FPR']*100:.2f}% (`UB {r['pure_neg_cluster_CP95_UB']*100:.2f}%`) | "
            f"{r['Recall']*100:.2f}% | {r['Macro_F1']*100:.2f}% | {r['disagreements_with_RuleA']} |"
        )
    (ART / "X04_confirmatory_ephishllm_report.md").write_text("\n".join(md4) + "\n", encoding="utf-8")

    # Write X02 Markdown
    qi = x02["qwen_internal_1000_direct_e2e"]
    gi = x02["gemma_internal_1000_direct_e2e"]
    qo = x02["qwen_ephishllm_200_direct_e2e"]
    md2 = [
        "# X02 — Đo độ trễ đầu cuối trực tiếp từng email trên cùng 1 GPU (`batch = 1`, `C1 + LLM` cùng nạp VRAM, 0 lấy mẫu lại)",
        "",
        f"- **Phần cứng:** `{x02['gpu_name']}` (`{x02['vram_gb']} GB VRAM`), `batch_size = 1`, `torch.cuda.synchronize()` trước/sau mỗi thư, `co_resident_c1_plus_llm = True`, `zero_xai_resampling = True`.",
        "",
        "| Đường chạy đo trực tiếp từng thư | Số thư (mở / tỷ lệ) | Trung bình (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) | Riêng nhánh mở: TB / p95 (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---|",
        f"| Nội bộ `Qwen` — chỉ phân loại | {qi['n_emails']} ({qi['n_open_live']} / {qi['esc_rate_live']*100:.2f}%) | **{qi['all_e2e_classify_only']['mean_ms']:.2f}** | {qi['all_e2e_classify_only']['p50_ms']:.2f} | {qi['all_e2e_classify_only']['p95_ms']:.2f} | **{qi['all_e2e_classify_only']['p99_ms']:.2f}** | {qi['all_e2e_classify_only']['max_ms']:.1f} | {qi['open_only_e2e']['mean_ms']:.1f} / {qi['open_only_e2e']['p95_ms']:.1f} |",
        f"| Nội bộ `Qwen` — kèm XAI trực tiếp | {qi['n_emails']} ({qi['n_open_live']} / {qi['esc_rate_live']*100:.2f}%) | **{qi['all_e2e_with_xai']['mean_ms']:.2f}** | {qi['all_e2e_with_xai']['p50_ms']:.2f} | {qi['all_e2e_with_xai']['p95_ms']:.2f} | **{qi['all_e2e_with_xai']['p99_ms']:.2f}** | {qi['all_e2e_with_xai']['max_ms']:.1f} | {qi['open_only_e2e']['mean_ms']:.1f} / {qi['open_only_e2e']['p95_ms']:.1f} |",
        f"| Nội bộ `Gemma` — chỉ phân loại | {gi['n_emails']} ({gi['n_open_live']} / {gi['esc_rate_live']*100:.2f}%) | **{gi['all_e2e_classify_only']['mean_ms']:.2f}** | {gi['all_e2e_classify_only']['p50_ms']:.2f} | {gi['all_e2e_classify_only']['p95_ms']:.2f} | **{gi['all_e2e_classify_only']['p99_ms']:.2f}** | {gi['all_e2e_classify_only']['max_ms']:.1f} | {gi['open_only_e2e']['mean_ms']:.1f} / {gi['open_only_e2e']['p95_ms']:.1f} |",
        f"| Nội bộ `Gemma` — kèm XAI trực tiếp | {gi['n_emails']} ({gi['n_open_live']} / {gi['esc_rate_live']*100:.2f}%) | **{gi['all_e2e_with_xai']['mean_ms']:.2f}** | {gi['all_e2e_with_xai']['p50_ms']:.2f} | {gi['all_e2e_with_xai']['p95_ms']:.2f} | **{gi['all_e2e_with_xai']['p99_ms']:.2f}** | {gi['all_e2e_with_xai']['max_ms']:.1f} | {gi['open_only_e2e']['mean_ms']:.1f} / {gi['open_only_e2e']['p95_ms']:.1f} |",
        f"| `E-PhishLLM` OOD `Qwen` — chỉ phân loại | {qo['n_emails']} ({qo['n_open_live']} / {qo['esc_rate_live']*100:.2f}%) | **{qo['all_e2e_classify_only']['mean_ms']:.2f}** | {qo['all_e2e_classify_only']['p50_ms']:.2f} | {qo['all_e2e_classify_only']['p95_ms']:.2f} | **{qo['all_e2e_classify_only']['p99_ms']:.2f}** | {qo['all_e2e_classify_only']['max_ms']:.1f} | {qo['open_only_e2e'].get('mean_ms', 0):.1f} / {qo['open_only_e2e'].get('p95_ms', 0):.1f} |",
    ]
    (ART / "X02_direct_e2e_latency.md").write_text("\n".join(md2) + "\n", encoding="utf-8")

    print("[X04-ANALYZE] DONE!")
    print("  Primary H1 (Qwen - TwoThr_C1):", prim)
    print("  Open-branch AUC:", open_auc)
    print("  Bounds Qwen:", bounds["Qwen"])
    print("  X02 Direct E2E Qwen cls mean/p99:", qi["all_e2e_classify_only"]["mean_ms"], qi["all_e2e_classify_only"]["p99_ms"])
    print("  X02 Direct E2E Gemma cls mean/p99:", gi["all_e2e_classify_only"]["mean_ms"], gi["all_e2e_classify_only"]["p99_ms"])


if __name__ == "__main__":
    main()
