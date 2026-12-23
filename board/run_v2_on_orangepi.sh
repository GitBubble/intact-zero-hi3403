#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Live OrangePi 3403 (Hi3403 / SS928) v0.2 verification & closed-loop runner:
#   1. Verifies 6/6 v0.2 Conv1x1+SingleMask(-25) OMs against PC libinstsim float32
#   2. Runs 10 live silicon closed-loop TwoRoom-v1 episodes (H5/RH5)
#   3. Runs 10 live silicon closed-loop PushT-v1 episodes (H5/RH5, real pymunk physics)
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"
chmod +x ./intact_hi3403_runner.aarch64

export LD_LIBRARY_PATH="/usr/lib/svp_npu:/root/pico_default_smoke/lib:/opt/lib/npu:/usr/lib:${LD_LIBRARY_PATH:-}"

if [[ -f /usr/lib/svp_npu/libsvp_acl.so && -z "${SVP_NO_PRELOAD:-}" ]]; then
  _preload=""
  for _lib in \
    /usr/lib/libsecurec.so \
    /usr/lib/svp_npu/libprotobuf-c.so.1 \
    /usr/lib/libot_osal.so \
    /usr/lib/libot_base.so \
    /usr/lib/libot_irq.so \
    /usr/lib/libot_sys.so \
    /usr/lib/libss_voice_engine.so \
    /usr/lib/libss_upvqe.so \
    /usr/lib/libss_dnvqe.so \
    /usr/lib/libss_mpi.so \
    /usr/lib/svp_npu/libsvp_aicpu.so; do
    if [[ -f "$_lib" ]]; then
      _preload="${_preload:+${_preload}:}${_lib}"
    fi
  done
  if [[ -n "$_preload" ]]; then
    export LD_PRELOAD="${_preload}${LD_PRELOAD:+:${LD_PRELOAD}}"
  fi
fi

mkdir -p out
LOCK_CMD=()
if command -v flock >/dev/null 2>&1 && [[ -w /root || -f /root/.bench_lock ]]; then
  LOCK_CMD=(flock /root/.bench_lock)
fi

echo "Host: $(hostname) | Kernel: $(uname -r) | Arch: $(uname -m)"
# Run serialized under /root/.bench_lock; Python runner keeps NPU OMs resident via --serve
"${LOCK_CMD[@]}" python3 ./run_live_closed_loop_on_board.py \
  --runner "$DIR/intact_hi3403_runner.aarch64" \
  --bundle-dir "$DIR" \
  --out-json "$DIR/out/live_board_v2_results.json" "$@"
