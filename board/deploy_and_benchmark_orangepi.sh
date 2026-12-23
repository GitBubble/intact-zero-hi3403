#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# One-command deployment, silicon-vs-libinstsim byte-parity verification, and
# paired latency benchmark on OrangePi 3403 (Hi3403 / SS928, PICO V101).
#
# Usage:
#   bash board/deploy_and_benchmark_orangepi.sh user@<board_ip> [mode: cm1|cm0|both]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BOARD="${1:-${BOARD_HOST:?usage: $0 user@board_ip [cm1|cm0|both]}}"
MODE_SEL="${2:-both}"
REMOTE_DIR="/tmp/intact_zero_hi3403_eval"
WARMUP="${WARMUP:-10}"
REPEAT="${REPEAT:-50}"
SSH_OPTS=(-o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10)

if [[ ! -f "$ROOT/board/intact_hi3403_runner.aarch64" ]]; then
  echo "ERROR: missing $ROOT/board/intact_hi3403_runner.aarch64" >&2
  exit 1
fi

echo "==> Checking OrangePi 3403 connectivity ($BOARD)..."
ssh "${SSH_OPTS[@]}" "$BOARD" "hostname; uname -a; ls -d /opt/lib/npu /root/pico_default_smoke/lib 2>/dev/null || true"

echo "==> Staging runner, .om models, and real input fixtures to $BOARD:$REMOTE_DIR..."
ssh "${SSH_OPTS[@]}" "$BOARD" "mkdir -p $REMOTE_DIR/om $REMOTE_DIR/fixtures $REMOTE_DIR/out"
scp "${SSH_OPTS[@]}" "$ROOT/board/intact_hi3403_runner.aarch64" "$BOARD:$REMOTE_DIR/"

MODES=()
if [[ "$MODE_SEL" == "both" ]]; then
  MODES=(cm1 cm0)
else
  MODES=("$MODE_SEL")
fi

# Copy available OMs + step0 real input fixtures generated during Track A libinstsim gate
for m in "${MODES[@]}"; do
  for stem in \
    sadl_encoder sadl_actor sadl_predictor \
    intact_jepa_encoder intact_jepa_actor intact_jepa_predictor \
    iz18m_encoder_3view iz18m_actor iz18m_predictor; do
    om="$ROOT/artifacts/om/${stem}_${m}.om"
    if [[ -f "$om" ]]; then
      scp "${SSH_OPTS[@]}" "$om" "$BOARD:$REMOTE_DIR/om/" >/dev/null
    fi
    fixdir="$ROOT/artifacts/sim_eval/${stem}_${m}"
    if [[ -d "$fixdir" ]]; then
      for f in "$fixdir"/${stem}_${m}_s0.in_*.bin; do
        [[ -f "$f" ]] && scp "${SSH_OPTS[@]}" "$f" "$BOARD:$REMOTE_DIR/fixtures/" >/dev/null
      done
    fi
  done
done

echo "==> Running persistent SVP_ACL benchmarks & fixture dumps on $BOARD (locked via /root/.bench_lock)..."
ssh "${SSH_OPTS[@]}" "$BOARD" "bash -s" <<REMOTE
set -euo pipefail
cd "$REMOTE_DIR"
chmod +x intact_hi3403_runner.aarch64
export LD_LIBRARY_PATH="/root/pico_default_smoke/lib:/opt/lib/npu:/usr/lib:\${LD_LIBRARY_PATH:-}"

run_family() {
  local fam="\$1" enc="\$2" act="\$3" pred="\$4" m="\$5"
  local enc_om="om/\${enc}_\${m}.om"
  local act_om="om/\${act}_\${m}.om"
  local pred_om="om/\${pred}_\${m}.om"
  if [[ ! -f "\$enc_om" ]]; then
    echo "SKIP \${fam}_\${m} (missing \$enc_om)"
    return 0
  fi
  local args=(--encoder-om "\$enc_om" --warmup "$WARMUP" --repeat "$REPEAT" --horizon 5
              --json-out "out/\${fam}_\${m}_bench.json")
  for f in fixtures/\${enc}_\${m}_s0.in_*.bin; do
    if [[ -f "\$f" ]]; then
      local nm="\${f##*.in_}"; nm="\${nm%.bin}"
      args+=(--enc-in "\${nm}=\$f" --enc-out "out/\${enc}_\${m}_board.out.bin")
    fi
  done
  if [[ -f "\$act_om" ]]; then
    args+=(--actor-om "\$act_om" --act-out "out/\${act}_\${m}_board.out.bin")
    for f in fixtures/\${act}_\${m}_s0.in_*.bin; do
      if [[ -f "\$f" ]]; then
        local nm="\${f##*.in_}"; nm="\${nm%.bin}"
        args+=(--act-in "\${nm}=\$f")
      fi
    done
  fi
  if [[ -f "\$pred_om" ]]; then
    args+=(--predictor-om "\$pred_om" --pred-out "out/\${pred}_\${m}_board.out.bin")
    for f in fixtures/\${pred}_\${m}_s0.in_*.bin; do
      if [[ -f "\$f" ]]; then
        local nm="\${f##*.in_}"; nm="\${nm%.bin}"
        args+=(--pred-in "\${nm}=\$f")
      fi
    done
  fi
  echo ">>> Running \${fam} (\${m}) on Hi3403 NPU..."
  flock /root/.bench_lock ./intact_hi3403_runner.aarch64 "\${args[@]}"
  cat "out/\${fam}_\${m}_bench.json"
}

for m in ${MODES[*]}; do
  run_family sadl sadl_encoder sadl_actor sadl_predictor "\$m"
  run_family intact_jepa intact_jepa_encoder intact_jepa_actor intact_jepa_predictor "\$m"
  run_family iz18m_3view iz18m_encoder_3view iz18m_actor iz18m_predictor "\$m"
done
REMOTE

mkdir -p "$ROOT/artifacts/board_results"
scp -r "${SSH_OPTS[@]}" "$BOARD:$REMOTE_DIR/out/*" "$ROOT/artifacts/board_results/"
echo "==> Verifying OrangePi 3403 silicon output vs PC libinstsim byte-parity..."
PYTHON="${PYTHON:-python3}"
"$PYTHON" "$ROOT/board/verify_board_vs_sim.py"
