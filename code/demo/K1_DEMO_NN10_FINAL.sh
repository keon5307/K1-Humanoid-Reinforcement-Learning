#!/usr/bin/env bash
set -eo pipefail
cd "$HOME/projects/kw_rl_termprj_2026"
source activate.sh

export DEMO="$HOME/Downloads/k1_demo_split_dual_hurdle.py"
export OUT="$HOME/k1_experiments/DEMO-LITE-03"
export ONNX="$HOME/k1_experiments/BASELINE-POLICIES/k1_stairs.onnx"
export BASE_DRIVER="$HOME/Downloads/K1_RECOVERED_20261215_jg_1hf44/k1_experiments/k1_stairs_adaptive02.py"
export ROUGH_DRIVER="$HOME/k1_experiments/DEMO-LITE-05A/k1_demo_rough_driver.py"
export MC_ASSETS="$HOME/k1_experiments/DEMO-LITE-07"
export MC_DRIVER="$HOME/Downloads/k1_demo_mc07_driver.py"
export LOG="$HOME/k1_experiments/DEMO-LITE-07/logs"
export PYTHONPATH="$HOME/Downloads:$HOME/Downloads/K1_RECOVERED_20261215_jg_1hf44/k1_experiments:${PYTHONPATH:-}"

export K1_DEMO_MC_MODE=both
export K1_STAIRS_MODE=reference
export K1_SOCCER_OFFSET=0.06
export K1_ROUGH_SCALE=0.75

mkdir -p "$LOG"
export K1_SOCCER_TRACE="$(mktemp -d "$LOG/presentation_nn10_XXXXXX")"

if [ "${1:-}" = "record" ]; then
    export MUJOCO_GL=egl
    python -u "$DEMO" \
        --assets "$OUT" \
        --onnx "$ONNX" \
        --low-ckpt "$HOME/Downloads/K1_FINAL_NN10/best_20cm.pt" \
        --high-ckpt "$HOME/Downloads/K1_FINAL_NN10/best_35cm.pt" \
        --driver "$MC_DRIVER:make_driver" \
        --seconds 180 \
        --fps 25 \
        --stop-at-bonus-line \
        --record "$HOME/Downloads/K1_FINAL_NN10/k1_split_dual_hurdle.mp4"
else
    export MUJOCO_GL=glfw
    python -u "$DEMO" \
        --assets "$OUT" \
        --onnx "$ONNX" \
        --low-ckpt "$HOME/Downloads/K1_FINAL_NN10/best_20cm.pt" \
        --high-ckpt "$HOME/Downloads/K1_FINAL_NN10/best_35cm.pt" \
        --driver "$MC_DRIVER:make_driver" \
        --seconds 180 \
        --fps 30 \
        --stop-at-bonus-line
fi
