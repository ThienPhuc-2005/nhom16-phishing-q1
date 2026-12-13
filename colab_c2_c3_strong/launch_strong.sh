#!/bin/bash
set -e
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1
D_DEMO="/mnt/c/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/colab_c2_c3_demo"
D_OUT="/mnt/c/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/colab_c2_c3_strong"
S="phish_c2c3_strong"

echo "=== [1/5] Opening Colab Pro GPU session ($S) — Priority: A100 -> L4 -> G4 -> T4 ==="
OPENED=0
for spec in "A100:--high-mem" "L4:" "T4:--high-mem" "T4:"; do
  G="${spec%%:*}"
  FLG="${spec#*:}"
  echo "Trying GPU=$G $FLG ..."
  if [ -n "$FLG" ]; then
    if colab new -s "$S" --gpu "$G" "$FLG" < /dev/null; then
      echo "SUCCESS opened $S with GPU=$G $FLG"
      OPENED=1
      break
    fi
  else
    if colab new -s "$S" --gpu "$G" < /dev/null; then
      echo "SUCCESS opened $S with GPU=$G"
      OPENED=1
      break
    fi
  fi
done
if [ "$OPENED" -eq 0 ]; then
  echo "FAILED to open any Colab GPU!"
  exit 1
fi

echo "=== [2/5] Uploading Stage-1 M0 parquets (read-only from demo) ==="
colab upload -s "$S" "$D_DEMO/stage1_m0_val_c2_pilot_300.parquet" content/stage1_m0_val_c2_pilot_300.parquet < /dev/null
colab upload -s "$S" "$D_DEMO/stage1_m0_test_pilot_1000.parquet" content/stage1_m0_test_pilot_1000.parquet < /dev/null

echo "=== [3/5] Running Strong Option-A Stage-2 (Qwen3-14B/8B + 4-Shot + CoT + Logit Prob) ==="
colab exec -s "$S" -f "$D_OUT/run_colab_strong.py" --timeout 1500 < /dev/null

echo "=== [4/5] Downloading strong C2 + C3 results & charts ==="
colab download -s "$S" content/c2_c3_strong_outputs/c2_c3_strong_results.json "$D_OUT/c2_c3_strong_results.json" < /dev/null || true
colab download -s "$S" content/c2_c3_strong_outputs/c2_strong_results.json "$D_OUT/c2_strong_results.json" < /dev/null || true
colab download -s "$S" content/c2_c3_strong_outputs/c2_pareto_strong.png "$D_OUT/c2_pareto_strong.png" < /dev/null || true
colab download -s "$S" content/c2_c3_strong_outputs/c3_faithfulness_strong.png "$D_OUT/c3_faithfulness_strong.png" < /dev/null || true

echo "=== [5/5] Stopping Colab VM cleanly ==="
colab stop -s "$S" < /dev/null || true
colab usage < /dev/null || true
echo "STRONG_COLAB_DONE $(date +%H:%M:%S)"
