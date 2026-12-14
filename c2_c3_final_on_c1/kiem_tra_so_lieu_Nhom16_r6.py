"""
Standalone Python 3.9+ (stdlib-only) arithmetic verification script for Round 6
(3 Independent LLM Families: Qwen3.5-9B, Gemma-4-12B-it, Ministral-3-8B-Instruct-2512;
Symmetric G4_1pct/G4_5pct vs Asymmetric Asym_Pos30; zero email text required).
"""
import csv
from pathlib import Path

R6_DIR = Path(__file__).resolve().parent / "round6_outputs"


def eval_csv(path: Path, expected_n: int):
    rows = []
    with path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "y": int(r["y"]),
                "c1_081": int(r["c1_081"]),
                "c1_half": int(r["c1_half"]),
                "g1": int(r["g1"]),
                "g5": int(r["g5"]),
                "asym30": int(r["asym30"]),
                "qv": int(r["qv"]), "ql": float(r["ql"]) if r["ql"] else None,
                "gv": int(r["gv"]), "gl": float(r["gl"]) if r["gl"] else None,
                "mv": int(r["mv"]), "ml": float(r["ml"]) if r["ml"] else None,
            })
    assert len(rows) == expected_n, f"{path.name}: got {len(rows)}, expected {expected_n}"

    def score(gate_k, model_prefix):
        tp = fp = tn = fn = 0
        for r in rows:
            if r[gate_k] == 1:
                if model_prefix == "2thr":
                    pred = r["c1_half"]
                else:
                    v = r[f"{model_prefix}v"]
                    l = r[f"{model_prefix}l"]
                    pred = int(l > 0.0) if (v == 1 and l is not None) else r["c1_081"]
            else:
                pred = r["c1_081"]
            y = r["y"]
            if y == 1 and pred == 1: tp += 1
            elif y == 0 and pred == 1: fp += 1
            elif y == 0 and pred == 0: tn += 1
            else: fn += 1
        fpr = 100.0 * fp / (fp + tn)
        f1p = 2 * tp / (2 * tp + fp + fn)
        f1n = 2 * tn / (2 * tn + fp + fn)
        mf1 = 50.0 * (f1p + f1n)
        return tp, fp, tn, fn, round(fpr, 3), round(mf1, 3)

    return score


def main():
    st = eval_csv(R6_DIR / "round6_test_18575_3family_flags.csv", 18575)
    assert st("g1", "q")[4:] == (0.758, 98.311)
    assert st("g1", "g")[4:] == (0.627, 98.368)
    assert st("g1", "m")[4:] == (0.646, 98.396)
    assert st("asym30", "q")[4:] == (0.594, 97.719)
    assert st("asym30", "g")[4:] == (0.415, 97.300)
    assert st("asym30", "m")[4:] == (0.462, 97.596)

    sp = eval_csv(R6_DIR / "round6_phishplens_755_3family_flags.csv", 755)
    assert sp("g1", "2thr")[4:] == (14.021, 84.233)
    assert sp("g1", "q")[4:] == (11.376, 86.483)
    assert sp("g1", "g")[4:] == (7.937, 86.581)
    assert sp("g1", "m")[4:] == (9.524, 86.333)
    assert sp("g5", "m")[4:] == (7.407, 87.247)
    assert sp("asym30", "g")[4:] == (4.762, 86.246)
    assert sp("asym30", "m")[4:] == (6.614, 86.694)

    print("ALL ROUND 6 ZERO-TEXT 3-FAMILY ARITHMETIC ASSERTIONS PASSED 100%!")


if __name__ == "__main__":
    main()
