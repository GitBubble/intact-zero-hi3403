#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Ensure every .om staged for OrangePi 3403 has name-bound s0.in_<name>.bin
fixtures and golden PC libinstsim s0.out.bin produced by intact_hi3403_runner_x86."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "board"))

from compile_hi3403 import (
    build_heldout_suites,
    ensure_hot_container,
    inspect_om_desc,
    run_om_libinstsim,
)
from package_bundle import INCLUDED_OMS


def main() -> None:
    ensure_hot_container()
    heldout = build_heldout_suites()
    onnx_manifest = json.loads((ROOT / "artifacts/onnx_export_manifest.json").read_text())

    for tag in INCLUDED_OMS:
        if tag.endswith("_prof"):
            continue
        om_path = ROOT / "artifacts/om" / f"{tag}.om"
        if not om_path.exists():
            continue
        sim_dir = ROOT / "artifacts/sim_eval" / tag
        existing_named = list(sim_dir.glob(f"{tag}_s0.in_*.bin")) if sim_dir.exists() else []
        out_bin = sim_dir / f"{tag}_s0.out.bin"
        if existing_named and out_bin.exists():
            print(f"  [OK cached] {tag} ({len(existing_named)} named inputs)")
            continue

        base = tag.rsplit("_cm", 1)[0]
        if base == "intact_jepa_vit_only":
            sample0 = heldout["intact_jepa_encoder"][0]
            out_shape = (1, 192)
        else:
            sample0 = heldout[base][0]
            out_shape = tuple(onnx_manifest[base]["output_shape"])

        desc = inspect_om_desc(f"artifacts/om/{tag}.om")
        run_om_libinstsim(
            f"artifacts/om/{tag}.om",
            sample0,
            out_shape,
            sim_dir,
            f"{tag}_s0",
            desc=desc,
        )
        # Remove legacy positional .in0/.in1 files so bundle only contains named fixtures
        for old in sim_dir.glob(f"{tag}_s0.in[0-9].bin"):
            old.unlink(missing_ok=True)
        print(f"  [GENERATED] {tag} -> {len(list(sim_dir.glob(f'{tag}_s0.in_*.bin')))} named inputs + s0.out.bin")


if __name__ == "__main__":
    main()
