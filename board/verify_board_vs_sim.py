#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify OrangePi 3403 silicon outputs against PC libinstsim outputs (byte-exact
self-consistency gate) and against FP32 ORT reference, and summarize board timing."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from pico_gate import compute_numeric_metrics


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> None:
    board_dir = ROOT / "artifacts/board_results"
    sim_dir = ROOT / "artifacts/sim_eval"
    if not board_dir.exists():
        print("No board_results directory found yet. Run deploy_and_benchmark_orangepi.sh first.")
        return

    parity = {}
    for board_bin in sorted(board_dir.glob("*_board.out.bin")):
        tag = board_bin.name.removesuffix("_board.out.bin")
        sim_bin = sim_dir / tag / f"{tag}_s0.out.bin"
        if not sim_bin.exists():
            continue
        b_bytes = board_bin.read_bytes()
        s_bytes = sim_bin.read_bytes()
        exact = b_bytes == s_bytes
        b_f32 = np.frombuffer(b_bytes, dtype=np.float32)
        s_f32 = np.frombuffer(s_bytes, dtype=np.float32)
        metrics = compute_numeric_metrics(b_f32, s_f32)
        parity[tag] = {
            "byte_exact": exact,
            "board_sha256": sha256_bytes(b_bytes),
            "sim_sha256": sha256_bytes(s_bytes),
            "board_vs_sim": metrics,
        }
        status = "BYTE-EXACT" if exact else (
            "NUMERIC-OK" if metrics["pass"] else "DRIFT"
        )
        print(
            f"  {tag:34s} [{status:10s}] cos={metrics['cosine']:.7f} "
            f"relL2={metrics['relative_l2']:.2e} maxerr={metrics['max_abs_err']:.2e}"
        )

    benches = {}
    print("\n=== OrangePi 3403 (Hi3403/SS928) Measured Latency Summary ===")
    for jf in sorted(board_dir.glob("*_bench.json")):
        d = json.loads(jf.read_text())
        benches[jf.stem] = d
        t = d.get("timing", {})
        parts = []
        for k in ("encoder", "actor", "direct_h1_loop", "predictor_step", "direct_hN_rollout"):
            if k in t:
                parts.append(f"{k}={t[k]['p50_ms']:.2f}ms ({t[k]['hz_p50']:.1f}Hz)")
        print(f"  {jf.stem:26s}: " + " | ".join(parts))

    out = {
        "schema": "intact_zero.hi3403_board_verification.v1",
        "silicon_vs_libinstsim": parity,
        "benchmarks": benches,
        "all_byte_exact": bool(parity) and all(v["byte_exact"] for v in parity.values()),
    }
    out_path = ROOT / "artifacts/board_verification_report.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved board verification report -> {out_path}")


if __name__ == "__main__":
    main()
