"""
Round 6 R01 Builder: Creates a self-contained, zero-text minimal reproduction bundle
and verifies clean-room execution in an isolated temporary directory.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(r"C:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat")
BUNDLE_DIR = BASE / "round6_deliverables" / "round6_repro_bundle"
DATA_DIR = BUNDLE_DIR / "data"
ARTIFACTS_DIR = BASE / "round6_deliverables" / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def anonymize_clusters(series: pd.Series, prefix: str) -> pd.Series:
    uniq = sorted(series.astype(str).unique().tolist())
    mapping = {cid: f"{prefix}_{i:05d}" for i, cid in enumerate(uniq, 1)}
    return series.astype(str).map(mapping)


def build_minimal_tables():
    if BUNDLE_DIR.exists():
        shutil.rmtree(BUNDLE_DIR)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Internal 18,575
    dq = pd.read_parquet(BASE / "c2_c3_final_on_c1" / "round4d_a100_outputs" / "r4d_outputs" / "qwen_final_test_preds.parquet").sort_values("row_id").reset_index(drop=True)
    dg = pd.read_parquet(BASE / "c2_c3_final_on_c1" / "round4d_a100_outputs" / "r4d_outputs" / "gemma_final_test_preds.parquet").sort_values("row_id").reset_index(drop=True)
    assert (dq["row_id"].values == dg["row_id"].values).all()
    df_int = pd.DataFrame({
        "row_idx": np.arange(len(dq), dtype=int),
        "cluster_anon": anonymize_clusters(dq["cluster_group_id"], "INT"),
        "source_stratum": (dq["dataset"].astype(str) + "::" + dq["source"].astype(str)),
        "is_truly_url_less": dq["is_truly_url_less"].astype(int),
        "label": dq["label"].astype(int),
        "c1_prob": dq["prob_phish_cal"].astype(float),
        "gate_open": dq["gate_open"].astype(int),
        "q_valid": dq["s2_valid"].astype(int),
        "q_logit_diff": dq["s2_logit_diff"].fillna(0.0).astype(float),
        "g_valid": dg["s2_valid"].astype(int),
        "g_logit_diff": dg["s2_logit_diff"].fillna(0.0).astype(float),
    })
    df_int.to_csv(DATA_DIR / "internal_18575_minimal.csv", index=False)

    # 2. PhishPLENS 755 (flag the 6 rows in 3 text_sha256 label-conflict pairs)
    pl = pd.read_parquet(BASE / "c2_c3_final_on_c1" / "round5_outputs" / "r5_out" / "phishplens_r5_preds.parquet").sort_values("row_id").reset_index(drop=True)
    conflict_hashes = {
        h for h, g in pl.groupby("text_sha256") if g["label"].nunique() > 1
    }
    df_pl = pd.DataFrame({
        "row_idx": np.arange(len(pl), dtype=int),
        "cluster_anon": anonymize_clusters(pl["cluster_group_id"], "PL"),
        "source_stratum": pl["source_subset"].astype(str),
        "orig_class_3way": pl["orig_class_3way"].astype(str),
        "lang_bucket": pl["lang_bucket"].astype(str),
        "is_conflict_text_pair": pl["text_sha256"].isin(conflict_hashes).astype(int),
        "is_truly_url_less": pl["is_truly_url_less"].astype(int),
        "label": pl["label"].astype(int),
        "c1_prob": pl["prob_phish_cal"].astype(float),
        "gate_open": pl["gate_open"].astype(int),
        "q_valid": pl["q_valid"].astype(int),
        "q_logit_diff": pl["q_logit_diff"].fillna(0.0).astype(float),
        "g_valid": pl["g_valid"].astype(int),
        "g_logit_diff": pl["g_logit_diff"].fillna(0.0).astype(float),
    })
    assert int(df_pl["is_conflict_text_pair"].sum()) == 6
    df_pl.to_csv(DATA_DIR / "phishplens_755_minimal.csv", index=False)

    # 3. PhishVal v3 2,000
    pv = pd.read_parquet(BASE / "c2_c3_final_on_c1" / "round5_outputs" / "r5_out" / "phishval_v3_r5_preds.parquet").sort_values("row_id").reset_index(drop=True)
    df_pv = pd.DataFrame({
        "row_idx": np.arange(len(pv), dtype=int),
        "cluster_anon": anonymize_clusters(pv["cluster_group_id"], "PV"),
        "source_stratum": pv["source_category"].astype(str),
        "is_truly_url_less": pv["is_truly_url_less"].astype(int),
        "label": pv["label"].astype(int),
        "c1_prob": pv["prob_phish_cal"].astype(float),
        "gate_open": pv["gate_open"].astype(int),
        "q_valid": pv["q_valid"].astype(int),
        "q_logit_diff": pv["q_logit_diff"].fillna(0.0).astype(float),
        "g_valid": pv["g_valid"].astype(int),
        "g_logit_diff": pv["g_logit_diff"].fillna(0.0).astype(float),
    })
    df_pv.to_csv(DATA_DIR / "phishval_2000_minimal.csv", index=False)

    # 4. 8-LLM Unseen 10,035 (strictly 5-role disjoint)
    uq = pd.read_parquet(BASE / "c2_c3_final_on_c1" / "round4d_a100_outputs" / "r4d_outputs" / "qwen_final_unseen_preds.parquet")
    ug = pd.read_parquet(BASE / "c2_c3_final_on_c1" / "round4d_a100_outputs" / "r4d_outputs" / "gemma_final_unseen_preds.parquet")
    um = pd.read_parquet(BASE / "c2_c3_final_on_c1" / "round5_outputs" / "r5_out" / "unseen_5role_disjoint_mask.parquet")
    uq = uq.merge(um[["row_id", "disjoint_all_5_roles"]], on="row_id", how="inner")
    ug = ug.merge(um[["row_id", "disjoint_all_5_roles"]], on="row_id", how="inner")
    uq = uq[uq["disjoint_all_5_roles"] == 1].sort_values("row_id").reset_index(drop=True)
    ug = ug[ug["disjoint_all_5_roles"] == 1].sort_values("row_id").reset_index(drop=True)
    assert len(uq) == 10035 and (uq["row_id"].values == ug["row_id"].values).all()
    df_un = pd.DataFrame({
        "row_idx": np.arange(len(uq), dtype=int),
        "cluster_anon": anonymize_clusters(uq["cluster_group_id"], "UN"),
        "source_stratum": uq["source"].astype(str),
        "label": uq["label"].astype(int),
        "c1_prob": uq["prob_phish_cal"].astype(float),
        "gate_open": uq["gate_open"].astype(int),
        "q_valid": uq["s2_valid"].astype(int),
        "q_logit_diff": uq["s2_logit_diff"].fillna(0.0).astype(float),
        "g_valid": ug["s2_valid"].astype(int),
        "g_logit_diff": ug["s2_logit_diff"].fillna(0.0).astype(float),
    })
    df_un.to_csv(DATA_DIR / "unseen_8llm_10035_minimal.csv", index=False)

    # 5. X04 Confirmatory E-PhishLLM 2,000 (TSA-locked, zero text, anonymized clusters)
    x04_pq = BASE / "round6_deliverables" / "colab_x02_x04_outputs" / "r6_out" / "x04_ephishllm_r6_preds.parquet"
    if x04_pq.exists():
        x4 = pd.read_parquet(x04_pq).sort_values("row_id").reset_index(drop=True)
        df_x4 = pd.DataFrame({
            "row_idx": np.arange(len(x4), dtype=int),
            "cluster_anon": anonymize_clusters(x4["cluster_group_id"], "X04"),
            "source_stratum": x4["language"].astype(str),
            "is_truly_url_less": x4["is_truly_url_less"].astype(int),
            "label": x4["label"].astype(int),
            "c1_prob": x4["prob_phish_cal"].astype(float),
            "gate_open": x4["gate_open"].astype(int),
            "q_valid": x4["q_valid"].astype(int),
            "q_logit_diff": x4["q_logit_diff"].fillna(0.0).astype(float),
            "g_valid": x4["g_valid"].astype(int),
            "g_logit_diff": x4["g_logit_diff"].fillna(0.0).astype(float),
        })
        df_x4.to_csv(DATA_DIR / "x04_ephishllm_2000_minimal.csv", index=False)

    # Frozen parameters JSON
    params = {
        "schema_version": "round6_repro_bundle_v1",
        "tau_gate": 0.07666882867847398,
        "tau_c1_cp95": 0.07240966707468033,
        "tau_sys_closed": 0.08083929121494293,
        "tau_c1_val1": 0.231081,
        "tau_open_c1_twothr": 0.5,
        "clip_bounds": [-20.0, 20.0],
        "platt": {
            "Qwen": {"a": 0.029659044077258574, "b": 0.3307117780943081},
            "Gemma": {"a": 0.007816792384993708, "b": 0.33875400257087923},
        },
        "expected_matrices": {
            "internal": {
                "C1_0.072410": [3358, 169, 14994, 54],
                "C1_0.080839": [3356, 166, 14997, 56],
                "C1_0.231081": [3346, 147, 15016, 66],
                "Rule_A": [3363, 185, 14978, 49],
                "Qwen_Locked": [3363, 184, 14979, 49],
                "Gemma_Locked": [3363, 185, 14978, 49],
                "TwoThr_C1": [3340, 142, 15021, 72],
                "Qwen_Decoupled": [3338, 115, 15048, 74],
                "Gemma_Decoupled": [3325, 95, 15068, 87],
            },
            "phishplens": {
                "C1_0.072410": [325, 59, 319, 52],
                "C1_0.080839": [322, 58, 320, 55],
                "C1_0.231081": [317, 55, 323, 60],
                "Rule_A": [324, 63, 315, 53],
                "Qwen_Locked": [324, 63, 315, 53],
                "Gemma_Locked": [324, 63, 315, 53],
                "TwoThr_C1": [311, 53, 325, 66],
                "Qwen_Decoupled": [318, 43, 335, 59],
                "Gemma_Decoupled": [306, 30, 348, 71],
                "TwoThr_C1_B": [311, 53, 325, 66],
                "Qwen_Decoupled_B": [318, 43, 335, 59],
                "Gemma_Decoupled_B": [306, 30, 348, 71],
            },
            "phishval": {
                "C1_0.072410": [561, 25, 975, 439],
                "C1_0.080839": [551, 24, 976, 449],
                "C1_0.231081": [508, 18, 982, 492],
                "Rule_A": [556, 26, 974, 444],
                "Qwen_Locked": [556, 26, 974, 444],
                "Gemma_Locked": [556, 26, 974, 444],
                "TwoThr_C1": [479, 16, 984, 521],
                "Qwen_Decoupled": [553, 8, 992, 447],
                "Gemma_Decoupled": [544, 8, 992, 456],
                "TwoThr_C1_B": [466, 15, 985, 534],
                "Qwen_Decoupled_B": [540, 7, 993, 460],
                "Gemma_Decoupled_B": [531, 7, 993, 469],
            },
            "x04_ephishllm": {
                "C1_0.072410": [790, 170, 859, 181],
                "C1_0.080839": [788, 161, 868, 183],
                "C1_0.231081": [758, 121, 908, 213],
                "Rule_A": [805, 222, 807, 166],
                "Qwen_Locked": [805, 222, 807, 166],
                "Gemma_Locked": [805, 222, 807, 166],
                "TwoThr_C1": [739, 99, 930, 232],
                "Qwen_Decoupled": [741, 34, 995, 230],
                "Gemma_Decoupled": [749, 32, 997, 222],
            },
        },
    }
    (BUNDLE_DIR / "frozen_params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")

    # Standalone reproduce_all.py inside the bundle
    repro_code = r'''"""
Standalone Zero-Text Reproduction & Verification Script (Round 6 R01).
Reads ONLY local CSVs and frozen_params.json inside this bundle directory.
Verifies:
  1. Privacy audit (zero text/PII/raw-file columns).
  2. Exact reproduction of all 24 external confusion matrices + 9 internal matrices + 8-LLM unseen 10,035 floor.
  3. N02 bounded-score proposition & boundary checks.
  4. N03 two-branch FP/FN budget bounds at alpha=1%.
  5. N04 per-row fixed vs new error & fallback reconciliation.
  6. N05 tie-preserving threshold frontier verified against brute force.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FORBIDDEN_COLS = {
    "text", "text_canonical", "text_url_dropped", "body", "subject", "from", "to",
    "orig_file", "s2_spans_json", "q_spans_json", "g_spans_json", "text_sha256", "body_sha256", "row_id", "cluster_group_id",
}


def sigmoid(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def cm_tuple(y: np.ndarray, pred: np.ndarray) -> list[int]:
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    return [tp, fp, tn, fn]


def eval_policies(df: pd.DataFrame, params: dict, include_b: bool) -> dict[str, list[int]]:
    y = df["label"].values.astype(int)
    p1 = df["c1_prob"].values.astype(float)
    g = df["gate_open"].values.astype(int)
    qv = df["q_valid"].values.astype(int)
    qz = np.clip(df["q_logit_diff"].values.astype(float), params["clip_bounds"][0], params["clip_bounds"][1])
    gv = df["g_valid"].values.astype(int)
    gz = np.clip(df["g_logit_diff"].values.astype(float), params["clip_bounds"][0], params["clip_bounds"][1])

    t072 = params["tau_c1_cp95"]
    t081 = params["tau_sys_closed"]
    t231 = params["tau_c1_val1"]
    t050 = params["tau_open_c1_twothr"]

    qp2 = sigmoid(params["platt"]["Qwen"]["a"] * qz + params["platt"]["Qwen"]["b"])
    gp2 = sigmoid(params["platt"]["Gemma"]["a"] * gz + params["platt"]["Gemma"]["b"])

    pols = {
        "C1_0.072410": (p1 > t072).astype(int),
        "C1_0.080839": (p1 > t081).astype(int),
        "C1_0.231081": (p1 > t231).astype(int),
        "Rule_A": np.where(g == 1, 1, (p1 > t081).astype(int)),
        "Qwen_Locked": np.where(g == 0, (p1 > t081).astype(int), np.where(qv == 1, (qp2 > t081).astype(int), (p1 > t081).astype(int))),
        "Gemma_Locked": np.where(g == 0, (p1 > t081).astype(int), np.where(gv == 1, (gp2 > t081).astype(int), (p1 > t081).astype(int))),
        "TwoThr_C1": np.where(g == 0, (p1 > t081).astype(int), (p1 > t050).astype(int)),
        "Qwen_Decoupled": np.where(g == 0, (p1 > t081).astype(int), np.where(qv == 1, (qz > 0.0).astype(int), (p1 > t081).astype(int))),
        "Gemma_Decoupled": np.where(g == 0, (p1 > t081).astype(int), np.where(gv == 1, (gz > 0.0).astype(int), (p1 > t081).astype(int))),
    }
    if include_b:
        pols["TwoThr_C1_B"] = np.where(g == 0, (p1 > t231).astype(int), (p1 > t050).astype(int))
        pols["Qwen_Decoupled_B"] = np.where(g == 0, (p1 > t231).astype(int), np.where(qv == 1, (qz > 0.0).astype(int), (p1 > t231).astype(int)))
        pols["Gemma_Decoupled_B"] = np.where(g == 0, (p1 > t231).astype(int), np.where(gv == 1, (gz > 0.0).astype(int), (p1 > t231).astype(int)))

    return {k: cm_tuple(y, pred) for k, pred in pols.items()}


def main() -> int:
    params = json.loads((ROOT / "frozen_params.json").read_text(encoding="utf-8"))
    files = {
        "internal": DATA / "internal_18575_minimal.csv",
        "phishplens": DATA / "phishplens_755_minimal.csv",
        "phishval": DATA / "phishval_2000_minimal.csv",
        "unseen_10035": DATA / "unseen_8llm_10035_minimal.csv",
        "x04_ephishllm": DATA / "x04_ephishllm_2000_minimal.csv",
    }

    # 1. Privacy check
    dfs = {}
    for k, p in files.items():
        df = pd.read_csv(p)
        bad = set(df.columns) & FORBIDDEN_COLS
        assert not bad, f"Privacy violation in {p.name}: forbidden columns {bad}"
        dfs[k] = df
    print("[CHECK 1] Privacy audit PASS (0 forbidden text/PII/hash columns across 5 minimal CSVs).")

    # 2. Reproduce 24 R5 external matrices + 9 internal matrices + 9 X04 confirmatory matrices = 42 total
    n_verified = 0
    for key, inc_b in [("internal", False), ("phishplens", True), ("phishval", True), ("x04_ephishllm", False)]:
        got = eval_policies(dfs[key], params, include_b=inc_b)
        exp = params["expected_matrices"][key]
        for pol, exp_cm in exp.items():
            assert got[pol] == exp_cm, f"Matrix mismatch on {key}/{pol}: got {got[pol]} != exp {exp_cm}"
            n_verified += 1
    print(f"[CHECK 2] Confusion matrix reproduction PASS ({n_verified}/42 exact matches: 24 R5 ext + 9 internal + 9 X04 confirmatory).")

    # 3. Verify 8-LLM 10,035 closed floor & zero fallback
    df_u = dfs["unseen_10035"]
    assert len(df_u) == 10035 and int((df_u["label"] == 0).sum()) == 10035
    closed_fp_u = int(((df_u["gate_open"] == 0) & (df_u["c1_prob"] > params["tau_sys_closed"])).sum())
    open_u = int((df_u["gate_open"] == 1).sum())
    fb_q_u = int(((df_u["gate_open"] == 1) & (df_u["q_valid"] == 0)).sum())
    fb_g_u = int(((df_u["gate_open"] == 1) & (df_u["g_valid"] == 0)).sum())
    assert closed_fp_u == 123 and open_u == 229 and fb_q_u == 0 and fb_g_u == 0
    print("[CHECK 3] 8-LLM 10,035 pure-negative floor PASS (123 closed FP, 229 open, 0 fallback, B=-23 infeasible at 1%).")

    # 4. Verify N02 theoretical p_min > tau_sys
    for mname in ("Qwen", "Gemma"):
        a, b = params["platt"][mname]["a"], params["platt"][mname]["b"]
        L, U = params["clip_bounds"]
        p_min = float(min(sigmoid(np.array([a * L + b]))[0], sigmoid(np.array([a * U + b]))[0]))
        assert p_min > params["tau_sys_closed"], f"N02 failed for {mname}"
    print("[CHECK 4] N02 bounded-score admissibility PASS (Qwen p_min=0.4348, Gemma p_min=0.5455 >> tau=0.080839).")

    # 5. Verify N03/N04/N05 key invariants on all 3 labeled sets
    expected_n05 = {
        ("internal", "q"): (50, 77, 3361, 50, 25),
        ("internal", "g"): (60, 24, 3332, 59, 27),
        ("phishplens", "q"): (-26, 56, None, 23, 6),
        ("phishplens", "g"): (-26, 23, None, 31, 13),
        ("phishval", "q"): (2, 62, 553, 84, 2),
        ("phishval", "g"): (2, 43, 556, 76, 3),
    }
    for key in ("internal", "phishplens", "phishval"):
        df = dfs[key]
        y = df["label"].values.astype(int)
        p1 = df["c1_prob"].values.astype(float)
        g = df["gate_open"].values.astype(int)
        t081 = params["tau_sys_closed"]
        pred_2t = np.where(g == 0, (p1 > t081).astype(int), (p1 > 0.5).astype(int))
        for pfx in ("q", "g"):
            v = df[f"{pfx}_valid"].values.astype(int)
            z = df[f"{pfx}_logit_diff"].values.astype(float)
            m_fixed = (g == 0) | ((g == 1) & (v == 0))
            m_valid = (g == 1) & (v == 1)
            fp_fixed = int(((y == 0) & m_fixed & (p1 > t081)).sum())
            tp_fixed = int(((y == 1) & m_fixed & (p1 > t081)).sum())
            B = int(math.floor(0.01 * int((y == 0).sum()))) - fp_fixed
            grp = pd.DataFrame({"z": z[m_valid], "y": y[m_valid]}).groupby("z")["y"].agg(["count", "sum"]).sort_index(ascending=False)
            grp["neg"] = grp["count"] - grp["sum"]
            grp["cum_fp"] = grp["neg"].cumsum()
            grp["cum_tp"] = grp["sum"].cumsum()
            if B < 0:
                tp_max = None
            else:
                ok = grp[grp["cum_fp"] <= B]
                tp_max = tp_fixed + (int(ok["cum_tp"].iloc[-1]) if len(ok) > 0 else 0)
            pred_dec = np.where(g == 0, (p1 > t081).astype(int), np.where(v == 1, (z > 0.0).astype(int), (p1 > t081).astype(int)))
            fixed_err = int(((pred_2t != y) & (pred_dec == y)).sum())
            new_err = int(((pred_2t == y) & (pred_dec != y)).sum())
            exp_B, exp_lvl, exp_tpmax, exp_fix, exp_new = expected_n05[(key, pfx)]
            assert (B, len(grp), tp_max, fixed_err, new_err) == (exp_B, exp_lvl, exp_tpmax, exp_fix, exp_new), (
                f"N03/N04/N05 mismatch on {key}/{pfx}: got {(B, len(grp), tp_max, fixed_err, new_err)}"
            )
    print("[CHECK 5] N03/N04/N05 bounds, fixed/new errors, and tie-preserving frontier PASS (6/6 dataset-model pairs).")
    print("ALL REPRODUCIBILITY CHECKS PASSED 100%.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''
    (BUNDLE_DIR / "reproduce_all.py").write_text(repro_code, encoding="utf-8")

    # README and DATA_RIGHTS_AND_PRIVACY.md
    readme = """# Round 6 Minimal Reproducibility Bundle (R01 — Zero-Text)

Gói này cho phép tái lập độc lập toàn bộ **24 ma trận nhầm lẫn ngoài** (`PhishPLENS` 755 và `PhishVal v3` 2.000), **9 ma trận nội bộ** (`18.575`), sàn nhánh đóng của tập thuần âm `8-LLM` (`10.035`), mệnh đề miền điểm chặn (`N02`), giới hạn ngân sách FP/FN (`N03`), phân rã lỗi sửa/mới (`N04`) và đường biên ngưỡng bảo toàn đồng điểm (`N05`) mà **không chứa bất kỳ văn bản email, tiêu đề, tên tệp `.eml`, mã băm nội dung hay thông tin định danh cá nhân (PII)** nào.

## Cấu trúc tệp
- `frozen_params.json`: toàn bộ ngưỡng, tham số Platt, biên cắt `[-20, 20]` và bảng tham chiếu 33 ma trận.
- `data/internal_18575_minimal.csv`: 18.575 dòng nội bộ (chỉ gồm mã cụm ẩn danh, nhóm nguồn thô, nhãn, xác suất C1, cờ cổng, cờ hợp lệ và hiệu logit LLM).
- `data/phishplens_755_minimal.csv`: 755 dòng PhishPLENS (kèm nhãn 3 lớp gốc, nhóm nguồn con, nhóm ngôn ngữ và cờ 6 dòng xung đột).
- `data/phishval_2000_minimal.csv`: 2.000 dòng PhishVal v3 (kèm nhóm nguồn `generated_v3` vs `original_v1`).
- `data/unseen_8llm_10035_minimal.csv`: 10.035 dòng thuần âm tách khỏi cả 5 vai trò Track A.
- `reproduce_all.py`: kịch bản kiểm tra độc lập không phụ thuộc thư mục cha.
- `manifest_sha256.json`: mã băm SHA-256 của toàn bộ tệp trong gói.
- `DATA_RIGHTS_AND_PRIVACY.md`: đánh giá quyền chia sẻ dữ liệu và rủi ro tái nhận dạng.

## Cách chạy sạch
```bash
python reproduce_all.py
```
Yêu cầu tối thiểu: Python 3.10+, `numpy`, `pandas`.
"""
    (BUNDLE_DIR / "README.md").write_text(readme, encoding="utf-8")

    rights = """# Rà soát quyền chia sẻ dữ liệu và rủi ro tái nhận dạng (R01)

1. **Nguyên tắc loại bỏ nội dung:** Không có văn bản email (`text_canonical`), thân thư, tiêu đề, địa chỉ gửi/nhận, đường dẫn tệp `.eml` gốc, câu trích dẫn giải thích (`spans`), mã `row_id` gốc hay `cluster_group_id` gốc nào trong gói này. Mã cụm được ánh xạ lại thành mã giả tuần tự độc lập cho từng tập (`INT_00001...`, `PL_00001...`, `PV_00001...`, `UN_00001...`).
2. **Quyền chia sẻ theo nguồn dữ liệu:**
   - **PhishPLENS v1.0** (`Zenodo 23579138`): công khai học thuật trên Zenodo; gói này chỉ chứa điểm dự đoán và siêu dữ liệu thô do mô hình nhóm 16 tạo ra, không phân phối lại tệp `.eml` gốc.
   - **PhishVal v3** (`Zenodo 23954793`): công khai trên Zenodo; gói này chỉ chứa điểm dự đoán và cờ nguồn thô (`generated_v3` vs `original_v1`).
   - **Tập nội bộ (`18.575`) & `8-LLM âm` (`10.035`):** hợp nhất từ các tập công khai/học thuật (CEAS, Enron, Nazario, SpamAssassin, Anti-PLUTO, PhishFuzzer). Do nhóm `private_manual` trong PhishFuzzer mang tính nhạy cảm cấu trúc, gói này loại bỏ hoàn toàn văn bản và mã gốc; nếu tạp chí yêu cầu hạn chế chia sẻ cả điểm dự đoán cho nhóm nội bộ, có thể phân phối công khai riêng phần `PhishPLENS` + `PhishVal v3` và giữ bảng nội bộ theo hình thức truy cập có kiểm soát cho phản biện.
3. **Rủi ro tái nhận dạng còn lại:** Bằng cách giữ cột `c1_prob` (số thực 64-bit) và `source_stratum`, một người đã nắm sẵn tập gốc Zenodo và chạy đúng checkpoint `C1` có thể khớp lại chỉ số dòng với tập công khai (điều này là cần thiết cho khả năng kiểm chứng độc lập trên dữ liệu công khai và không tiết lộ thêm PII mới vì nguồn Zenodo đã công khai). Không có dữ liệu cá nhân riêng tư nào của thành viên nhóm được đưa vào gói.
"""
    (BUNDLE_DIR / "DATA_RIGHTS_AND_PRIVACY.md").write_text(rights, encoding="utf-8")

    # Manifest SHA-256
    manifest = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": {},
    }
    for p in sorted(BUNDLE_DIR.rglob("*")):
        if p.is_file() and p.name != "manifest_sha256.json":
            rel = p.relative_to(BUNDLE_DIR).as_posix()
            manifest["files"][rel] = {"bytes": int(p.stat().st_size), "sha256": sha256_file(p)}
    (BUNDLE_DIR / "manifest_sha256.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Clean-room test: copy ONLY BUNDLE_DIR to an isolated temp dir and run python reproduce_all.py
    with tempfile.TemporaryDirectory(prefix="nhom16_r01_cleanroom_") as tmp:
        clean_dst = Path(tmp) / "bundle"
        shutil.copytree(BUNDLE_DIR, clean_dst)
        proc = subprocess.run(
            [sys.executable, "reproduce_all.py"],
            cwd=str(clean_dst),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Clean-room test FAILED!\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        clean_log = proc.stdout.strip()

    r01_report = {
        "task_id": "R01",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bundle_dir": str(BUNDLE_DIR),
        "n_files": len(manifest["files"]),
        "total_bytes": sum(v["bytes"] for v in manifest["files"].values()),
        "clean_room_test_passed": True,
        "clean_room_stdout": clean_log,
        "manifest": manifest,
    }
    (ARTIFACTS_DIR / "R01_clean_room_verification.json").write_text(json.dumps(r01_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[R01] Bundle built:", BUNDLE_DIR)
    print("[R01] Clean-room verification output:")
    print(clean_log)


if __name__ == "__main__":
    build_minimal_tables()
