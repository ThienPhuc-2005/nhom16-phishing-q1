"""
Standalone Python 3.9+ (stdlib-only) arithmetic & counterfactual verification script
for Nhom 16 Paper 1 (18,575 test rows, zero email text required).

Usage:
    python kiem_tra_so_lieu_Nhom16.py
    python kiem_tra_so_lieu_Nhom16.py path/to/test_18575_verification_flags.csv
"""
import csv
import math
import sys
from pathlib import Path

REQUIRED_COLS = [
    "row_id",
    "y",
    "gate_open",
    "c1_sys",
    "c1_half",
    "q_valid",
    "q_locked",
    "g_valid",
    "g_locked",
    "q_logit",
    "g_logit",
]


def cm_counts(rows, pred_fn):
    tp = fp = tn = fn = 0
    for r in rows:
        y = r["y"]
        p = pred_fn(r)
        if y == 1 and p == 1:
            tp += 1
        elif y == 0 and p == 1:
            fp += 1
        elif y == 0 and p == 0:
            tn += 1
        else:
            fn += 1
    return tp, fp, tn, fn


def macro_f1_from_cm(tp, fp, tn, fn):
    f1_pos = (2.0 * tp) / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    f1_neg = (2.0 * tn) / (2.0 * tn + fp + fn) if (2 * tn + fp + fn) else 0.0
    return 0.5 * (f1_pos + f1_neg)


def verify_csv(csv_path: Path):
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing CSV file: {csv_path}")

    rows = []
    seen_ids = set()
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != REQUIRED_COLS:
            raise AssertionError(f"Header mismatch: got {reader.fieldnames}, expected {REQUIRED_COLS}")
        for raw in reader:
            rid = int(raw["row_id"])
            if rid in seen_ids:
                raise AssertionError(f"Duplicate row_id: {rid}")
            seen_ids.add(rid)
            rec = {
                "row_id": rid,
                "y": int(raw["y"]),
                "gate_open": int(raw["gate_open"]),
                "c1_sys": int(raw["c1_sys"]),
                "c1_half": int(raw["c1_half"]),
                "q_valid": int(raw["q_valid"]),
                "q_locked": int(raw["q_locked"]),
                "g_valid": int(raw["g_valid"]),
                "g_locked": int(raw["g_locked"]),
                "q_logit": float(raw["q_logit"]) if raw["q_logit"] != "" else None,
                "g_logit": float(raw["g_logit"]) if raw["g_logit"] != "" else None,
            }
            for k in ("y", "gate_open", "c1_sys", "c1_half", "q_valid", "q_locked", "g_valid", "g_locked"):
                if rec[k] not in (0, 1):
                    raise AssertionError(f"Non-binary flag {k}={rec[k]} at row_id={rid}")
            if rec["gate_open"] == 1 and rec["q_valid"] == 1 and (rec["q_logit"] is None or not math.isfinite(rec["q_logit"])):
                raise AssertionError(f"Invalid q_logit when q_valid=1 at row_id={rid}")
            if rec["gate_open"] == 1 and rec["g_valid"] == 1 and (rec["g_logit"] is None or not math.isfinite(rec["g_logit"])):
                raise AssertionError(f"Invalid g_logit when g_valid=1 at row_id={rid}")
            rows.append(rec)

    assert len(rows) == 18575, f"Expected 18575 rows, got {len(rows)}"
    assert sum(r["y"] == 1 for r in rows) == 3412
    assert sum(r["y"] == 0 for r in rows) == 15163

    open_rows = [r for r in rows if r["gate_open"] == 1]
    assert len(open_rows) == 163, f"Expected 163 open rows, got {len(open_rows)}"
    assert sum(r["q_valid"] == 1 for r in open_rows) == 150
    assert sum(r["g_valid"] == 1 for r in open_rows) == 161

    both_rows = [r for r in open_rows if r["q_valid"] == 1 and r["g_valid"] == 1]
    assert len(both_rows) == 149, f"Expected 149 common valid open rows, got {len(both_rows)}"

    # Rule A and Rule B exact parity checks
    rule_a = lambda r: 1 if r["gate_open"] == 1 else r["c1_sys"]
    rule_b_q = lambda r: 1 if (r["gate_open"] == 1 and r["q_valid"] == 1) else r["c1_sys"]
    rule_b_g = lambda r: 1 if (r["gate_open"] == 1 and r["g_valid"] == 1) else r["c1_sys"]

    disagree_q_ra = sum(r["q_locked"] != rule_a(r) for r in rows)
    disagree_g_ra = sum(r["g_locked"] != rule_a(r) for r in rows)
    disagree_q_rb = sum(r["q_locked"] != rule_b_q(r) for r in rows)
    disagree_g_rb = sum(r["g_locked"] != rule_b_g(r) for r in rows)

    assert disagree_q_ra == 1, f"Expected 1 disagreement Qwen vs Rule A, got {disagree_q_ra}"
    assert disagree_g_ra == 0, f"Expected 0 disagreement Gemma vs Rule A, got {disagree_g_ra}"
    assert disagree_q_rb == 0, f"Expected 0 disagreement Qwen vs Rule B, got {disagree_q_rb}"
    assert disagree_g_rb == 0, f"Expected 0 disagreement Gemma vs Rule B, got {disagree_g_rb}"

    # 149 common valid open rows CM checks
    cm_c1_149 = cm_counts(both_rows, lambda r: r["c1_half"])
    cm_q_149 = cm_counts(both_rows, lambda r: 1 if r["q_logit"] > 0.0 else 0)
    cm_g_149 = cm_counts(both_rows, lambda r: 1 if r["g_logit"] > 0.0 else 0)
    cm_lock_149 = cm_counts(both_rows, lambda r: r["q_locked"])

    assert cm_c1_149 == (44, 44, 38, 23), f"Unexpected C1 149 CM: {cm_c1_149}"
    assert cm_q_149 == (42, 14, 68, 25), f"Unexpected Qwen 149 CM: {cm_q_149}"
    assert cm_g_149 == (29, 4, 78, 38), f"Unexpected Gemma 149 CM: {cm_g_149}"
    assert cm_lock_149 == (67, 82, 0, 0), f"Unexpected Locked 149 CM: {cm_lock_149}"

    # Full 18,575 policy checks (Locked + Post-Hoc Replay)
    cm_c1_sys = cm_counts(rows, lambda r: r["c1_sys"])
    cm_q_lock = cm_counts(rows, lambda r: r["q_locked"])
    cm_g_lock = cm_counts(rows, lambda r: r["g_locked"])
    cm_twothr = cm_counts(rows, lambda r: r["c1_half"] if r["gate_open"] == 1 else r["c1_sys"])
    cm_q_log0 = cm_counts(rows, lambda r: (1 if r["q_logit"] > 0.0 else 0) if (r["gate_open"] == 1 and r["q_valid"] == 1) else r["c1_sys"])
    cm_g_log0 = cm_counts(rows, lambda r: (1 if r["g_logit"] > 0.0 else 0) if (r["gate_open"] == 1 and r["g_valid"] == 1) else r["c1_sys"])

    assert cm_c1_sys == (3356, 166, 14997, 56), f"Unexpected C1@0.080839 CM: {cm_c1_sys}"
    assert cm_q_lock == (3363, 184, 14979, 49), f"Unexpected Qwen Locked CM: {cm_q_lock}"
    assert cm_g_lock == (3363, 185, 14978, 49), f"Unexpected Gemma Locked CM: {cm_g_lock}"
    assert cm_twothr == (3340, 142, 15021, 72), f"Unexpected TwoThr C1 CM: {cm_twothr}"
    assert cm_q_log0 == (3338, 115, 15048, 74), f"Unexpected Qwen logit>0 CM: {cm_q_log0}"
    assert cm_g_log0 == (3325, 95, 15068, 87), f"Unexpected Gemma logit>0 CM: {cm_g_log0}"

    print(f"Verified CSV: {csv_path} ({len(rows)} rows)")
    print(f"  149 common open CMs:")
    print(f"    C1@0.5       : TP={cm_c1_149[0]} FP={cm_c1_149[1]} TN={cm_c1_149[2]} FN={cm_c1_149[3]} MF1={macro_f1_from_cm(*cm_c1_149):.5f}")
    print(f"    Qwen logit>0 : TP={cm_q_149[0]} FP={cm_q_149[1]} TN={cm_q_149[2]} FN={cm_q_149[3]} MF1={macro_f1_from_cm(*cm_q_149):.5f}")
    print(f"    Gemma logit>0: TP={cm_g_149[0]} FP={cm_g_149[1]} TN={cm_g_149[2]} FN={cm_g_149[3]} MF1={macro_f1_from_cm(*cm_g_149):.5f}")
    print(f"    Locked       : TP={cm_lock_149[0]} FP={cm_lock_149[1]} TN={cm_lock_149[2]} FN={cm_lock_149[3]} MF1={macro_f1_from_cm(*cm_lock_149):.5f}")
    print(f"  18,575 full test CMs:")
    for label, cm in [
        ("C1 @ 0.080839", cm_c1_sys),
        ("Qwen Locked", cm_q_lock),
        ("Gemma Locked", cm_g_lock),
        ("Two-Thr C1 (0.081 / 0.5)", cm_twothr),
        ("Qwen open logit>0", cm_q_log0),
        ("Gemma open logit>0", cm_g_log0),
    ]:
        tp, fp, tn, fn = cm
        fpr = fp / (fp + tn)
        rec = tp / (tp + fn)
        print(f"    {label:26s}: TP={tp:4d} FP={fp:3d} TN={tn:5d} FN={fn:2d} | FPR={fpr*100:.3f}% Rec={rec*100:.3f}% MF1={macro_f1_from_cm(*cm):.5f}")
    print("[ALL VERIFICATION CHECKS PASSED]")


def main():
    if len(sys.argv) > 1:
        csv_path = Path(sys.argv[1])
    else:
        csv_path = Path(__file__).resolve().parent / "round4d_phase2_final" / "test_18575_verification_flags.csv"
    verify_csv(csv_path)


if __name__ == "__main__":
    main()
