#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Self-contained on-board verification & latency benchmark script.
# Run directly on OrangePi 3403 (Hi3403 / SS928) inside the extracted bundle dir:
#   bash run_on_orangepi.sh
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"
chmod +x ./intact_hi3403_runner.aarch64
export LD_LIBRARY_PATH="/usr/lib/svp_npu:/root/pico_default_smoke/lib:/opt/lib/npu:/usr/lib:${LD_LIBRARY_PATH:-}"

# On OrangePi AI Fly (6.6.86-hi3403 community ot_svp_npu driver), /usr/lib/svp_npu/libsvp_acl.so
# omits peer SVP libraries from DT_NEEDED; preload them automatically when present.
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

WARMUP="${WARMUP:-10}"
REPEAT="${REPEAT:-50}"
mkdir -p out

LOCK_CMD=()
if command -v flock >/dev/null 2>&1 && [[ -w /root || -f /root/.bench_lock ]]; then
  LOCK_CMD=(flock /root/.bench_lock)
fi

run_suite() {
  local label="$1" enc_stem="$2" enc_m="$3" act_stem="$4" act_m="$5" pred_stem="$6" pred_m="$7"
  local enc_om="om/${enc_stem}_${enc_m}.om"
  if [[ ! -f "$enc_om" ]]; then
    echo "SKIP $label (missing $enc_om)"
    return 0
  fi
  local args=(--encoder-om "$enc_om" --warmup "$WARMUP" --repeat "$REPEAT" --horizon 5
              --json-out "out/${label}_bench.json")
  for f in fixtures/${enc_stem}_${enc_m}_s0.in_*.bin; do
    if [[ -f "$f" ]]; then
      local nm="${f##*.in_}"; nm="${nm%.bin}"
      args+=(--enc-in "${nm}=${f}")
    fi
  done
  args+=(--enc-out "out/${enc_stem}_${enc_m}_board.out.bin")

  if [[ -n "$act_stem" && -f "om/${act_stem}_${act_m}.om" ]]; then
    args+=(--actor-om "om/${act_stem}_${act_m}.om" --act-out "out/${act_stem}_${act_m}_board.out.bin")
    for f in fixtures/${act_stem}_${act_m}_s0.in_*.bin; do
      if [[ -f "$f" ]]; then
        local nm="${f##*.in_}"; nm="${nm%.bin}"
        args+=(--act-in "${nm}=${f}")
      fi
    done
  fi

  if [[ -n "$pred_stem" && -f "om/${pred_stem}_${pred_m}.om" ]]; then
    args+=(--predictor-om "om/${pred_stem}_${pred_m}.om" --pred-out "out/${pred_stem}_${pred_m}_board.out.bin")
    for f in fixtures/${pred_stem}_${pred_m}_s0.in_*.bin; do
      if [[ -f "$f" ]]; then
        local nm="${f##*.in_}"; nm="${nm%.bin}"
        args+=(--pred-in "${nm}=${f}")
      fi
    done
  fi

  echo "============================================================"
  echo ">>> Hi3403 Silicon Suite: $label"
  "${LOCK_CMD[@]}" ./intact_hi3403_runner.aarch64 "${args[@]}"
  cat "out/${label}_bench.json"
}

echo "Host: $(hostname) | Kernel: $(uname -r) | Arch: $(uname -m)"

# 1. Official SADL SharedJEPA (~8.99M): recommended mixed precision (enc=A16W8, act=A8W8, pred=A16W8)
run_suite sadl_official_recommended sadl_encoder cm1 sadl_actor cm0 sadl_predictor cm1
# 2. Official SADL SharedJEPA: A8W8 speed reference
run_suite sadl_official_a8w8 sadl_encoder cm0 sadl_actor cm0 sadl_predictor cm0

# 3. Official INTACT-JEPA E1 (~20.95M): A16W8 full pipeline + ViT-only hybrid timing
run_suite intact_jepa_e1_a16w8 intact_jepa_encoder cm1 intact_jepa_actor cm1 intact_jepa_predictor cm1
run_suite intact_jepa_vit_only_a16w8 intact_jepa_vit_only cm1 "" "" "" ""

# 4. 18.49M 3-View INTACT-Zero (Recommended shared-weight 1-view x 3 + fusion + actor + predictor)
run_suite iz18m_1view_shared_a16w8 iz18m_vision_1view cm1 iz18m_actor cm1 iz18m_predictor cm1
run_suite iz18m_fusion_a8w8 iz18m_multiview_fusion cm0 "" "" "" ""
# 5. 18.49M 3-View INTACT-Zero (Monolithic 3-cam single-launch .om)
run_suite iz18m_3view_mono_a16w8 iz18m_encoder_3view cm1 iz18m_actor cm1 iz18m_predictor cm1
run_suite iz18m_3view_mono_a8w8 iz18m_encoder_3view cm0 iz18m_actor cm0 iz18m_predictor cm0

echo "============================================================"
echo "=== On-board Silicon vs PC libinstsim SHA-256 Parity Check ==="
python3 - <<'PY' 2>/dev/null || true
import hashlib, json
from pathlib import Path
ref_manifest = json.loads(Path("sim_golden_sha256.json").read_text())
exact_cnt = 0
total_cnt = 0
for tag, ref_sha in sorted(ref_manifest.items()):
    p = Path("out") / f"{tag}_board.out.bin"
    if not p.exists():
        continue
    total_cnt += 1
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    ok = (got == ref_sha)
    exact_cnt += int(ok)
    print(f"  {tag:34s} {'BYTE-EXACT' if ok else 'DIFF'}  board={got[:12]} sim={ref_sha[:12]}")
print(f"Summary: {exact_cnt}/{total_cnt} outputs byte-identical to PC libinstsim")
PY
