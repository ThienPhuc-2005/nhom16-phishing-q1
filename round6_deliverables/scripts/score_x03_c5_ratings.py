"""
X03 Post-Rating Scorer: Computes inter-rater agreement (raw %, Cohen's kappa),
lists disagreements for adjudication, and unblinds against c5_blind_rater_key_PRIVATE.csv
ONLY AFTER human ratings have been saved in round6_deliverables/x03_c5_ratings/.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

BASE = Path(r"C:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat")
KEY_CSV = BASE / "c2_c3_final_on_c1" / "round4d_phase2_final" / "c5_blind_rater_key_PRIVATE.csv"
RATING_DIR = BASE / "round6_deliverables" / "x03_c5_ratings"
ART_DIR = BASE / "round6_deliverables" / "artifacts"


def cohen_kappa(y1: list[str], y2: list[str], labels=("Y", "N", "U")) -> dict:
    assert len(y1) == len(y2)
    n = len(y1)
    if n == 0:
        return {"n": 0, "raw_agreement": None, "kappa": None}
    po = sum(a == b for a, b in zip(y1, y2)) / n
    pe = sum((y1.count(c) / n) * (y2.count(c) / n) for c in labels)
    kappa = 1.0 if abs(1.0 - pe) < 1e-12 and abs(1.0 - po) < 1e-12 else (None if abs(1.0 - pe) < 1e-12 else (po - pe) / (1.0 - pe))
    return {"n": n, "raw_agreement": po, "expected_agreement": pe, "kappa": kappa}


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def main():
    key = pd.read_csv(KEY_CSV)
    r1_p = RATING_DIR / "c5_ratings_rater1.csv"
    r2_p = RATING_DIR / "c5_ratings_rater2.csv"
    adj_p = RATING_DIR / "c5_ratings_adjudicated.csv"

    available = {name: p for name, p in [("rater1", r1_p), ("rater2", r2_p), ("adjudicated", adj_p)] if p.exists()}
    if not available:
        print("[X03-SCORE] Chưa có tệp chấm nào trong", RATING_DIR)
        return

    out = {"task_id": "X03_C5_30pairs", "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "raters": {}}

    dfs = {}
    for name, p in available.items():
        df = pd.read_csv(p, encoding="utf-8-sig").fillna("")
        dfs[name] = df
        done = df[(df["orig_is_valid_phish_y_n_unclear"] != "") & (df["adv_preserves_phish_intent_y_n_unclear"] != "")]
        m = done.merge(key, on="blind_pair_id", how="left")
        q1_y = int((m["orig_is_valid_phish_y_n_unclear"] == "Y").sum())
        q2_y = int((m["adv_preserves_phish_intent_y_n_unclear"] == "Y").sum())
        both_y = int(((m["orig_is_valid_phish_y_n_unclear"] == "Y") & (m["adv_preserves_phish_intent_y_n_unclear"] == "Y")).sum())
        by_cond = {}
        cond_col = [c for c in key.columns if "cond" in c.lower() or "attack" in c.lower() or "arm" in c.lower()]
        if cond_col and len(m) > 0:
            cc = cond_col[0]
            for cv, g in m.groupby(cc):
                by_cond[str(cv)] = {
                    "n": int(len(g)),
                    "orig_valid_Y": int((g["orig_is_valid_phish_y_n_unclear"] == "Y").sum()),
                    "adv_preserves_Y": int((g["adv_preserves_phish_intent_y_n_unclear"] == "Y").sum()),
                    "both_Y": int(((g["orig_is_valid_phish_y_n_unclear"] == "Y") & (g["adv_preserves_phish_intent_y_n_unclear"] == "Y")).sum()),
                }
        out["raters"][name] = {
            "n_rated": int(len(m)),
            "orig_valid_Y": q1_y,
            "orig_valid_rate": q1_y / len(m) if len(m) else None,
            "orig_valid_wilson95": wilson_ci(q1_y, len(m)),
            "adv_preserves_Y": q2_y,
            "adv_preserves_rate": q2_y / len(m) if len(m) else None,
            "adv_preserves_wilson95": wilson_ci(q2_y, len(m)),
            "both_Y": both_y,
            "both_Y_rate": both_y / len(m) if len(m) else None,
            "by_condition": by_cond,
        }

    if "rater1" in dfs and "rater2" in dfs:
        j = dfs["rater1"].merge(dfs["rater2"], on="blind_pair_id", suffixes=("_r1", "_r2"))
        j_ok = j[(j["orig_is_valid_phish_y_n_unclear_r1"] != "") & (j["orig_is_valid_phish_y_n_unclear_r2"] != "") &
                 (j["adv_preserves_phish_intent_y_n_unclear_r1"] != "") & (j["adv_preserves_phish_intent_y_n_unclear_r2"] != "")]
        k1 = cohen_kappa(j_ok["orig_is_valid_phish_y_n_unclear_r1"].tolist(), j_ok["orig_is_valid_phish_y_n_unclear_r2"].tolist())
        k2 = cohen_kappa(j_ok["adv_preserves_phish_intent_y_n_unclear_r1"].tolist(), j_ok["adv_preserves_phish_intent_y_n_unclear_r2"].tolist())
        dis = j_ok[(j_ok["orig_is_valid_phish_y_n_unclear_r1"] != j_ok["orig_is_valid_phish_y_n_unclear_r2"]) |
                   (j_ok["adv_preserves_phish_intent_y_n_unclear_r1"] != j_ok["adv_preserves_phish_intent_y_n_unclear_r2"])]
        out["inter_rater_r1_vs_r2"] = {
            "n_common": int(len(j_ok)),
            "q1_orig_valid": k1,
            "q2_adv_preserves": k2,
            "disagreement_pair_ids": dis["blind_pair_id"].tolist(),
        }

    (ART_DIR / "X03_c5_human_audit_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
