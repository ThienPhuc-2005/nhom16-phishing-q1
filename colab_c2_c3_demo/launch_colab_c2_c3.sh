#!/bin/bash
set -e
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1
D="/mnt/c/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/colab_c2_c3_demo"
S="phish_c2c3"

echo "=== [1/5] Opening Colab Pro GPU session ($S) ==="
OPENED=0
for G in G4 A100 L4 H100 T4; do
  echo "Trying GPU=$G ..."
  if colab new -s "$S" --gpu "$G" < /dev/null; then
    echo "SUCCESS opened $S with GPU=$G"
    OPENED=1
    break
  fi
done
if [ "$OPENED" -eq 0 ]; then
  echo "FAILED to open any Colab GPU!"
  exit 1
fi

echo "=== [2/5] Uploading real Stage-1 M0 parquets ==="
colab upload -s "$S" "$D/stage1_m0_val_c2_pilot_300.parquet" content/stage1_m0_val_c2_pilot_300.parquet < /dev/null
colab upload -s "$S" "$D/stage1_m0_test_pilot_1000.parquet" content/stage1_m0_test_pilot_1000.parquet < /dev/null

echo "=== [3/5] Running Qwen3.5-4B C2 + C3 on Colab Pro GPU ==="
colab exec -s "$S" -f "$D/run_colab_c2_c3_qwen35.py" --timeout 1200 < /dev/null

echo "=== [4/5] Downloading results & charts ==="
colab download -s "$S" content/c2_c3_outputs/c2_c3_colab_results.json "$D/c2_c3_colab_results.json" < /dev/null || true
colab download -s "$S" content/c2_c3_outputs/c2_results.json "$D/c2_results.json" < /dev/null || true
colab download -s "$S" content/c2_c3_outputs/c2_pareto_curve.png "$D/c2_pareto_curve.png" < /dev/null || true
colab download -s "$S" content/c2_c3_outputs/c3_faithfulness_chart.png "$D/c3_faithfulness_chart.png" < /dev/null || true

echo "=== [5/5] Stopping Colab VM cleanly to save compute units ==="
colab stop -s "$S" < /dev/null || true
colab usage < /dev/null || true
echo "ALL_COLAB_DONE $(date +%H:%M:%S)"
