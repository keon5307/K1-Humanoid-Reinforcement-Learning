#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${K1_PROJECT:?Set K1_PROJECT to the installed K1 project}"
: "${K1_ASSETS:?Set K1_ASSETS to the directory with course.mjb and initial_state.npz}"
: "${K1_ONNX:?Set K1_ONNX to the authorized original k1_stairs.onnx}"
PY="$K1_PROJECT/.venv/bin/python"
DEMO="$ROOT/code/demo"
for f in "$PY" "$K1_ONNX" "$K1_ASSETS/course.mjb" "$K1_ASSETS/initial_state.npz"; do
  test -f "$f" || { echo "Missing: $f" >&2; exit 1; }
done
printf '%s  %s\n' '9412f62431693cbc85a2eda47c0f77511c04a5621bc63c41b074e2abe010d90c' "$K1_ONNX" | sha256sum -c -
export ONNX="$K1_ONNX"
export BASE_DRIVER="$DEMO/k1_stairs_adaptive02.py"
export ROUGH_DRIVER="$DEMO/k1_demo_rough_driver.py"
export MC_ASSETS="$ROOT/models/mc_assets"
export K1_DEMO_MC_MODE=both K1_STAIRS_MODE=reference K1_SOCCER_OFFSET=0.06 K1_ROUGH_SCALE=0.75
export PYTHONPATH="$DEMO:$K1_PROJECT/mission/src:${PYTHONPATH:-}"
export K1_SOCCER_TRACE="$(mktemp -d)"
args=(--assets "$K1_ASSETS" --onnx "$K1_ONNX" --low-ckpt "$ROOT/models/residual_20cm.pt" --high-ckpt "$ROOT/models/residual_35cm.pt" --driver "$DEMO/k1_demo_mc07_driver.py:make_driver" --seconds 180 --fps 25 --spawn-seed 0 --stop-at-bonus-line)
case "${1:-view}" in
 record) export MUJOCO_GL="${MUJOCO_GL:-egl}"; args+=(--record "$ROOT/k1_demo_recording.mp4");;
 view) export MUJOCO_GL="${MUJOCO_GL:-glfw}";;
 *) echo 'Usage: run_native_demo.sh [view|record]' >&2; exit 2;;
esac
cd "$K1_PROJECT/mission"
exec "$PY" -u "$DEMO/k1_demo_split_dual_hurdle.py" "${args[@]}"
