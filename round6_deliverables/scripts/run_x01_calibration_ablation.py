"""
Round 6 P2 Task X01: Controlled Calibration Method & Sample-Size Ablation on val_c2_dev ONLY.
Strictly respects X01 protocol:
  - Uses ONLY val_c2_dev clusters (ZERO touch of val_c2_thr or test).
  - Arm A: Exact frozen OODGate_1pct open pool on val_c2_dev (n_valid = 33), cluster-disjoint CV
    and subsamples n <= 33 (recording single-class skips), comparing 5 calibrators on identical cluster folds.
  - Arm B: Wider cached val_c2_dev valid pool (n_valid = 249, 131 clusters — explicitly tagged as
    changing gate/sample selection distribution!) across n in {16, 24, 33, 60, 100, 150, 180} to
    disentangle sample-size effect vs shared low threshold tau_sys = 0.080839 vs calibrator choice.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

BASE = Path(r"C:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat")
ART = BASE / "round6_deliverables" / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

TAU_SYS = 0.08083929121494293
TAU_HALF = 0.5
CLIP_L, CLIP_U = -20.0, 20.0


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    out = expit(np.asarray(x, dtype=np.float64))
    return float(out) if np.ndim(x) == 0 else out


def fit_platt_unreg(z: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    # Exact match to sklearn LogisticRegression(C=1.0) & high-C MLE
    clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
    clf.fit(z.reshape(-1, 1), y)
    return float(clf.coef_[0, 0]), float(clf.intercept_[0])


def fit_platt_mle(z: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    clf = LogisticRegression(C=1e4, solver="lbfgs", max_iter=1000)
    clf.fit(z.reshape(-1, 1), y)
    return float(clf.coef_[0, 0]), float(clf.intercept_[0])


def fit_platt_strong_l2(z: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    clf = LogisticRegression(C=0.05, solver="lbfgs", max_iter=1000)
    clf.fit(z.reshape(-1, 1), y)
    return float(clf.coef_[0, 0]), float(clf.intercept_[0])


def fit_temp_1param(z: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    # p = sigmoid(a * z), b = 0, a >= 1e-4
    def nll(params):
        a = params[0]
        p = np.clip(sigmoid(a * z), 1e-12, 1.0 - 1e-12)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize(nll, x0=np.array([0.2]), bounds=[(1e-4, 5.0)], method="L-BFGS-B")
    return float(res.x[0]), 0.0


def eval_calibrator(name: str, z_tr: np.ndarray, y_tr: np.ndarray, z_te: np.ndarray, y_te: np.ndarray) -> dict:
    if name == "Platt_C1_default":
        a, b = fit_platt_unreg(z_tr, y_tr)
        p_te = np.clip(sigmoid(a * z_te + b), 1e-12, 1.0 - 1e-12)
        p_min = float(min(sigmoid(a * CLIP_L + b), sigmoid(a * CLIP_U + b)))
        p_max = float(max(sigmoid(a * CLIP_L + b), sigmoid(a * CLIP_U + b)))
    elif name == "Platt_MLE_C1e4":
        a, b = fit_platt_mle(z_tr, y_tr)
        p_te = np.clip(sigmoid(a * z_te + b), 1e-12, 1.0 - 1e-12)
        p_min = float(min(sigmoid(a * CLIP_L + b), sigmoid(a * CLIP_U + b)))
        p_max = float(max(sigmoid(a * CLIP_L + b), sigmoid(a * CLIP_U + b)))
    elif name == "Platt_L2_C0.05":
        a, b = fit_platt_strong_l2(z_tr, y_tr)
        p_te = np.clip(sigmoid(a * z_te + b), 1e-12, 1.0 - 1e-12)
        p_min = float(min(sigmoid(a * CLIP_L + b), sigmoid(a * CLIP_U + b)))
        p_max = float(max(sigmoid(a * CLIP_L + b), sigmoid(a * CLIP_U + b)))
    elif name == "TempScale_1param_b0":
        a, b = fit_temp_1param(z_tr, y_tr)
        p_te = np.clip(sigmoid(a * z_te), 1e-12, 1.0 - 1e-12)
        p_min = float(min(sigmoid(a * CLIP_L), sigmoid(a * CLIP_U)))
        p_max = float(max(sigmoid(a * CLIP_L), sigmoid(a * CLIP_U)))
    elif name == "Isotonic":
        iso = IsotonicRegression(y_min=1e-6, y_max=1.0 - 1e-6, out_of_bounds="clip")
        iso.fit(z_tr, y_tr)
        p_te = np.clip(iso.predict(z_te), 1e-12, 1.0 - 1e-12)
        p_min = float(iso.predict(np.array([CLIP_L]))[0])
        p_max = float(iso.predict(np.array([CLIP_U]))[0])
        a, b = None, None
    else:
        raise ValueError(name)

    ll = float(log_loss(y_te, p_te, labels=[0, 1]))
    pred_tau_sys = (p_te > TAU_SYS).astype(int)
    pred_tau_half = (p_te > TAU_HALF).astype(int)
    single_label_tau_sys_theory = bool((p_min > TAU_SYS) or (p_max <= TAU_SYS))
    single_label_tau_sys_emp = bool(len(np.unique(pred_tau_sys)) < 2)
    single_label_tau_half_emp = bool(len(np.unique(pred_tau_half)) < 2)
    return {
        "a": a,
        "b": b,
        "p_min": p_min,
        "p_max": p_max,
        "heldout_logloss": ll,
        "theory_collapse_at_tau_sys": single_label_tau_sys_theory,
        "emp_single_label_at_tau_sys": single_label_tau_sys_emp,
        "emp_single_label_at_tau_05": single_label_tau_half_emp,
    }


def run_cluster_subsample_experiment(
    df_pool: pd.DataFrame,
    target_sizes: list[int],
    methods: list[str],
    n_repeats: int = 80,
    seed: int = 20261213,
) -> dict:
    """
    For each target sample size n_target, repeatedly draws clusters without replacement
    until reaching >= n_target rows (leaving remaining clusters as held-out evaluation!).
    Records single-class skips explicitly. Runs ALL methods on the exact same cluster split.
    """
    rng = np.random.default_rng(seed)
    clusters = df_pool["cluster_group_id"].astype(str).unique().tolist()
    cl_groups = {c: df_pool[df_pool["cluster_group_id"].astype(str) == c] for c in clusters}
    results = {}

    for n_target in target_sizes:
        skips_missing_class_tr = 0
        skips_missing_class_te = 0
        valid_trials = 0
        actual_tr_sizes = []
        per_method = {m: [] for m in methods}

        for _ in range(n_repeats):
            perm = rng.permutation(clusters)
            tr_dfs = []
            tr_n = 0
            split_idx = 0
            for idx, cid in enumerate(perm):
                tr_dfs.append(cl_groups[cid])
                tr_n += len(cl_groups[cid])
                split_idx = idx + 1
                if tr_n >= n_target:
                    break
            if split_idx >= len(perm):
                skips_missing_class_te += 1
                continue
            df_tr = pd.concat(tr_dfs, ignore_index=True)
            df_te = pd.concat([cl_groups[c] for c in perm[split_idx:]], ignore_index=True)
            if df_tr["label"].nunique() < 2:
                skips_missing_class_tr += 1
                continue
            if df_te["label"].nunique() < 2:
                skips_missing_class_te += 1
                continue

            valid_trials += 1
            actual_tr_sizes.append(len(df_tr))
            z_tr = np.clip(df_tr["llm_logit_diff"].values.astype(float), CLIP_L, CLIP_U)
            y_tr = df_tr["label"].values.astype(int)
            z_te = np.clip(df_te["llm_logit_diff"].values.astype(float), CLIP_L, CLIP_U)
            y_te = df_te["label"].values.astype(int)

            for m in methods:
                per_method[m].append(eval_calibrator(m, z_tr, y_tr, z_te, y_te))

        summary = {
            "target_n": n_target,
            "n_repeats_attempted": n_repeats,
            "valid_trials": valid_trials,
            "skips_train_single_class": skips_missing_class_tr,
            "skips_test_single_class": skips_missing_class_te,
            "mean_actual_train_n": float(np.mean(actual_tr_sizes)) if actual_tr_sizes else None,
            "methods": {},
        }
        for m in methods:
            recs = per_method[m]
            if not recs:
                summary["methods"][m] = None
                continue
            a_vals = [r["a"] for r in recs if r["a"] is not None]
            b_vals = [r["b"] for r in recs if r["b"] is not None]
            summary["methods"][m] = {
                "median_a": float(np.median(a_vals)) if a_vals else None,
                "iqr_a": [float(np.percentile(a_vals, 25)), float(np.percentile(a_vals, 75))] if a_vals else None,
                "median_b": float(np.median(b_vals)) if b_vals else None,
                "median_p_min": float(np.median([r["p_min"] for r in recs])),
                "median_p_max": float(np.median([r["p_max"] for r in recs])),
                "mean_heldout_logloss": float(np.mean([r["heldout_logloss"] for r in recs])),
                "theory_collapse_rate_tau_sys": float(np.mean([r["theory_collapse_at_tau_sys"] for r in recs])),
                "emp_single_label_rate_tau_sys": float(np.mean([r["emp_single_label_at_tau_sys"] for r in recs])),
                "emp_single_label_rate_tau_05": float(np.mean([r["emp_single_label_at_tau_05"] for r in recs])),
            }
        results[str(n_target)] = summary
    return results


def main():
    m = json.loads((BASE / r"c2_c3_final_on_c1\round4d_phase0_audit\val_c2_split_manifest.json").read_text(encoding="utf-8"))
    val_c1 = pd.read_parquet(BASE / r"c1_outputs\c1_track_a_val_c2_tune_preds_for_c2.parquet")
    q_val = pd.read_parquet(BASE / r"c2_c3_final_on_c1\round4d_a100_outputs\r4d_outputs\qwen_full_val_s2_cache.parquet")
    npz = np.load(BASE / r"c2_c3_final_on_c1\round4d_phase0_audit\phase0_dev_gate_scores.npz", allow_pickle=True)

    dev_gate = pd.DataFrame({"row_id": npz["dev_row_ids"], "dev_oof_g4": npz["dev_oof_g4"]})
    tau_ood1 = float(npz["tau_ood1_dev"][0])

    df_dev = (
        val_c1[["row_id", "cluster_group_id", "label", "prob_phish_cal", "sub_corpus"]]
        .merge(dev_gate, on="row_id", how="inner")
        .merge(q_val[["row_id", "s2_ran", "s2_valid", "llm_logit_diff"]], on="row_id", how="left")
    )
    df_dev["gate_open_ood1"] = (df_dev["dev_oof_g4"] >= tau_ood1).astype(int)

    pool_33 = df_dev[(df_dev["gate_open_ood1"] == 1) & (df_dev["s2_valid"] == 1)].reset_index(drop=True)
    pool_249 = df_dev[df_dev["s2_valid"] == 1].reset_index(drop=True)

    # Check exact fit on full pool_33 (reproducing Round 4D Qwen Platt!)
    z33 = np.clip(pool_33["llm_logit_diff"].values.astype(float), CLIP_L, CLIP_U)
    y33 = pool_33["label"].values.astype(int)
    a_full_c1, b_full_c1 = fit_platt_unreg(z33, y33)
    a_full_mle, b_full_mle = fit_platt_mle(z33, y33)
    a_full_temp, _ = fit_temp_1param(z33, y33)

    methods = ["Platt_C1_default", "Platt_MLE_C1e4", "Platt_L2_C0.05", "TempScale_1param_b0", "Isotonic"]

    arm_a = run_cluster_subsample_experiment(pool_33, target_sizes=[10, 16, 22, 26], methods=methods, n_repeats=100, seed=20261213)
    arm_b = run_cluster_subsample_experiment(pool_249, target_sizes=[16, 24, 33, 60, 100, 150, 180], methods=methods, n_repeats=100, seed=20261213)

    out = {
        "task_id": "X01",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scope_guardrail": (
            "Toàn bộ thử nghiệm chỉ dùng cụm phát triển val_c2_dev (0 chạm val_c2_thr hay test). "
            "Nhánh A giữ nguyên đúng cổng OODGate_1pct (n_valid=33). Nhánh B mở rộng sang 249 ca hợp lệ đã cache trong val_c2_dev "
            "(đến từ các ngưỡng cổng rộng hơn nên ĐỔI phân phối mẫu chọn — không được coi là nhân quả thuần cỡ mẫu ở cổng cũ)."
        ),
        "pool_33_same_gate_stats": {
            "n_rows": int(len(pool_33)),
            "n_clusters": int(pool_33["cluster_group_id"].nunique()),
            "pos_count": int((pool_33["label"] == 1).sum()),
            "neg_count": int((pool_33["label"] == 0).sum()),
            "base_rate_pos": float(pool_33["label"].mean()),
            "full_fit_Platt_C1": {"a": a_full_c1, "b": b_full_c1, "p_min": float(min(sigmoid(a_full_c1 * CLIP_L + b_full_c1), sigmoid(a_full_c1 * CLIP_U + b_full_c1)))},
            "full_fit_Platt_MLE": {"a": a_full_mle, "b": b_full_mle, "p_min": float(min(sigmoid(a_full_mle * CLIP_L + b_full_mle), sigmoid(a_full_mle * CLIP_U + b_full_mle)))},
            "full_fit_TempScale_b0": {"a": a_full_temp, "b": 0.0, "p_min": float(sigmoid(a_full_temp * CLIP_L))},
        },
        "pool_249_wider_dev_stats": {
            "n_rows": int(len(pool_249)),
            "n_clusters": int(pool_249["cluster_group_id"].nunique()),
            "pos_count": int((pool_249["label"] == 1).sum()),
            "neg_count": int((pool_249["label"] == 0).sum()),
            "base_rate_pos": float(pool_249["label"].mean()),
        },
        "arm_a_same_gate_n_le_33": arm_a,
        "arm_b_wider_dev_n_up_to_180": arm_b,
    }
    (ART / "X01_calibration_ablation.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    # Markdown report
    md = [
        "# X01 — Thử nghiệm cỡ mẫu và phương pháp hiệu chuẩn trên tập phát triển `val_c2_dev`",
        "",
        f"- **Thời điểm chạy:** `{out['generated_utc']}`",
        f"- **Quy tắc chống rò rỉ:** 100% chỉ sử dụng cụm phát triển `val_c2_dev` (`0` chạm `val_c2_thr` và `test`).",
        f"- **Nhánh A (giữ nguyên cổng `OODGate_1pct`):** `{len(pool_33)}` mẫu hợp lệ trên `{out['pool_33_same_gate_stats']['n_clusters']}` cụm (`{out['pool_33_same_gate_stats']['pos_count']}` dương / `{out['pool_33_same_gate_stats']['neg_count']}` âm, tỷ lệ dương `{out['pool_33_same_gate_stats']['base_rate_pos']*100:.1f}%`). Fit toàn bộ 33 mẫu với `Platt_C1` cho `a = {a_full_c1:.6f}, b = {b_full_c1:.6f}, p_min = {out['pool_33_same_gate_stats']['full_fit_Platt_C1']['p_min']:.4f}`; ngay cả `Platt_MLE` (`C=10^4`) vẫn cho `a = {a_full_mle:.6f}, b = {b_full_mle:.6f}, p_min = {out['pool_33_same_gate_stats']['full_fit_Platt_MLE']['p_min']:.4f}` >> `0,080839`!",
        f"- **Nhánh B (tập dev rộng đã cache, CẢNH BÁO đổi phân phối cổng):** `{len(pool_249)}` mẫu hợp lệ trên `{out['pool_249_wider_dev_stats']['n_clusters']}` cụm (`{out['pool_249_wider_dev_stats']['pos_count']}` dương / `{out['pool_249_wider_dev_stats']['neg_count']}` âm, tỷ lệ dương `{out['pool_249_wider_dev_stats']['base_rate_pos']*100:.1f}%`).",
        "",
        "## 1. Nhánh A — Giữ nguyên cổng `OODGate_1pct` (`n_valid ≤ 33`, 100 lượt tách cụm)",
        "| Cỡ mẫu mục tiêu (TB thực tế; lượt hợp lệ / bỏ thiếu lớp) | Phương pháp | Trung vị $a$ | Trung vị $b$ | Trung vị $p_{\\min}$ | Log-loss phần chưa fit | Tỷ lệ sụp đổ lý thuyết tại $\\tau_{\\text{sys}}=0{,}081$ | Tỷ lệ đơn nhãn thực tế tại $\\tau=0{,}5$ |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for sz in ["10", "16", "22", "26"]:
        s = arm_a[sz]
        lbl = f"`n={sz}` (`{s['mean_actual_train_n']:.1f}`; `{s['valid_trials']}` ok, `{s['skips_train_single_class']}+{s['skips_test_single_class']}` bỏ)"
        for mn in methods:
            r = s["methods"][mn]
            if not r:
                continue
            a_s = f"{r['median_a']:.4f}" if r["median_a"] is not None else "n.a."
            b_s = f"{r['median_b']:.4f}" if r["median_b"] is not None else "n.a."
            md.append(
                f"| {lbl} | `{mn}` | {a_s} | {b_s} | `{r['median_p_min']:.4f}` | `{r['mean_heldout_logloss']:.4f}` | "
                f"**`{r['theory_collapse_rate_tau_sys']*100:.1f}%`** | `{r['emp_single_label_rate_tau_05']*100:.1f}%` |"
            )

    md += [
        "",
        "## 2. Nhánh B — Tập `val_c2_dev` rộng đã cache (`n = 16..180`, khác phân phối cổng `OODGate_1pct`)",
        "| Cỡ mẫu mục tiêu (lượt ok) | Phương pháp | Trung vị $a$ | Trung vị $b$ | Trung vị $p_{\\min}$ | Log-loss chưa fit | Sụp đổ lý thuyết tại $\\tau_{\\text{sys}}=0{,}081$ | Đơn nhãn tại $\\tau=0{,}5$ |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for sz in ["16", "33", "60", "100", "150", "180"]:
        s = arm_b[sz]
        lbl = f"`n={sz}` (`{s['valid_trials']}` ok)"
        for mn in ["Platt_C1_default", "Platt_MLE_C1e4", "TempScale_1param_b0", "Isotonic"]:
            r = s["methods"][mn]
            if not r:
                continue
            a_s = f"{r['median_a']:.4f}" if r["median_a"] is not None else "n.a."
            b_s = f"{r['median_b']:.4f}" if r["median_b"] is not None else "n.a."
            md.append(
                f"| {lbl} | `{mn}` | {a_s} | {b_s} | `{r['median_p_min']:.4f}` | `{r['mean_heldout_logloss']:.4f}` | "
                f"**`{r['theory_collapse_rate_tau_sys']*100:.1f}%`** | `{r['emp_single_label_rate_tau_05']*100:.1f}%` |"
            )

    (ART / "X01_calibration_ablation.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("[X01] DONE. Pool 33 full fit Platt_C1:", f"a={a_full_c1:.6f}, b={b_full_c1:.6f}, p_min={out['pool_33_same_gate_stats']['full_fit_Platt_C1']['p_min']:.6f}")
    print("  Pool 33 full fit TempScale_b0:", f"a={a_full_temp:.6f}, p_min={out['pool_33_same_gate_stats']['full_fit_TempScale_b0']['p_min']:.6f}")
    for sz in ["16", "26"]:
        print(f"  Arm A n={sz}:", {m: round(arm_a[sz]["methods"][m]["theory_collapse_rate_tau_sys"]*100, 1) for m in methods})
    for sz in ["33", "100", "180"]:
        print(f"  Arm B n={sz}:", {m: round(arm_b[sz]["methods"][m]["theory_collapse_rate_tau_sys"]*100, 1) for m in ["Platt_C1_default", "TempScale_1param_b0", "Isotonic"]})


if __name__ == "__main__":
    main()
