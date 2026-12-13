#!/bin/bash
set -e
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1
D="/mnt/c/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/colab_c2_c3_demo"
S="phish_c2c3"

echo "=== [1/4] Restarting kernel cleanly on warm session $S ==="
colab restart-kernel -s "$S" < /dev/null || true

echo "=== [2/4] Running fast batched Qwen3.5-4B C2 + C3 (BS=12) ==="
colab exec -s "$S" -f "$D/run_colab_c2_c3_fast.py" --timeout 900 < /dev/null

echo "=== [3/4] Downloading C2 + C3 JSON & PNG charts ==="
colab download -s "$S" content/c2_c3_outputs/c2_c3_colab_results.json "$D/c2_c3_colab_results.json" < /dev/null || true
colab download -s "$S" content/c2_c3_outputs/c2_results.json "$D/c2_results.json" < /dev/null || true
colab download -s "$S" content/c2_c3_outputs/c2_pareto_curve.png "$D/c2_pareto_curve.png" < /dev/null || true
colab download -s "$S" content/c2_c3_outputs/c3_faithfulness_chart.png "$D/c3_faithfulness_chart.png" < /dev/null || true

echo "=== [4/4] Stopping Colab session cleanly ==="
colab stop -s "$S" < /dev/null || true
colab usage < /dev/null || true
echo "WARM_FAST_DONE $(date +%H:%M:%S)"
