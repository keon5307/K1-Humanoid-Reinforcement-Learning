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
FOUND_SEED=""

echo "=== [1단계] 성공 시드(골 + 완주 + 35cm 보너스) 고속 탐색 시작 ==="
for SEED in $(seq 0 19); do
    export K1_SOCCER_TRACE="$(mktemp -d "$LOG/search_seed_${SEED}_XXXXXX")"
    SUMMARY=$(python -u "$DEMO" \
        --assets "$OUT" \
        --onnx "$ONNX" \
        --low-ckpt "$HOME/Downloads/K1_FINAL_NN10/best_20cm.pt" \
        --high-ckpt "$HOME/Downloads/K1_FINAL_NN10/best_35cm.pt" \
        --driver "$MC_DRIVER:make_driver" \
        --seconds 180 \
        --headless \
        --stop-at-bonus-line \
        --spawn-seed "$SEED" 2>&1 | grep '\[SUMMARY\]' | tail -n 1 || true)

    echo "Seed $SEED -> $SUMMARY"

    if echo "$SUMMARY" | grep -q "fall=False goal=True normal_finish=True bonus_35cm=True"; then
        FOUND_SEED="$SEED"
        echo ">>> 완벽 성공 시드 발견: SEED=$FOUND_SEED <<<"
        break
    fi
done

if [ -z "$FOUND_SEED" ]; then
    echo "[안내] 0~19 시드에서 35cm 보너스까지 전부 성공한 시드가 나오지 않았습니다. 위 [SUMMARY] 로그를 공유해 주세요."
    exit 1
fi

echo "=== [2단계] 성공 시드(SEED=$FOUND_SEED) MP4 영상 녹화 시작 ==="
export K1_SOCCER_TRACE="$(mktemp -d "$LOG/record_seed_${FOUND_SEED}_XXXXXX")"
export MUJOCO_GL="${MUJOCO_GL:-glfw}"
OUT_MP4="$HOME/Downloads/K1_FINAL_NN10/k1_split_dual_hurdle_SUCCESS_seed${FOUND_SEED}.mp4"

python -u "$DEMO" \
    --assets "$OUT" \
    --onnx "$ONNX" \
    --low-ckpt "$HOME/Downloads/K1_FINAL_NN10/best_20cm.pt" \
    --high-ckpt "$HOME/Downloads/K1_FINAL_NN10/best_35cm.pt" \
    --driver "$MC_DRIVER:make_driver" \
    --seconds 180 \
    --fps 25 \
    --stop-at-bonus-line \
    --spawn-seed "$FOUND_SEED" \
    --record "$OUT_MP4"

echo "=== 녹화 완료: $OUT_MP4 ==="
