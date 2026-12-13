#!/bin/bash
set -e
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1
D_OUT="/mnt/c/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/colab_c2_c3_strong"
S="phish_c2c3_strong"

echo "=== [1/4] Restarting kernel cleanly on warm session $S (Qwen3-8B already cached!) ==="
colab restart-kernel -s "$S" < /dev/null || true

echo "=== [2/4] Running Single-Pass Strong Qwen3-8B (BS=6 + Free Logit Prob) ==="
colab exec -s "$S" -f "$D_OUT/run_colab_strong_warm.py" --timeout 1800 < /dev/null

echo "=== [3/4] Downloading Strong C2 + C3 JSON & PNG charts ==="
colab download -s "$S" content/c2_c3_strong_outputs/c2_c3_strong_results.json "$D_OUT/c2_c3_strong_results.json" < /dev/null || true
colab download -s "$S" content/c2_c3_strong_outputs/c2_strong_results.json "$D_OUT/c2_strong_results.json" < /dev/null || true
colab download -s "$S" content/c2_c3_strong_outputs/c2_pareto_strong.png "$D_OUT/c2_pareto_strong.png" < /dev/null || true
colab download -s "$S" content/c2_c3_strong_outputs/c3_faithfulness_strong.png "$D_OUT/c3_faithfulness_strong.png" < /dev/null || true

echo "=== [4/4] Stopping Colab VM cleanly ==="
colab stop -s "$S" < /dev/null || true
colab usage < /dev/null || true
echo "STRONG_WARM_DONE $(date +%H:%M:%S)"
