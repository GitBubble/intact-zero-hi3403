#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Package a self-contained OrangePi 3403 (Hi3403 / SS928) deployment bundle
(tar.gz + unpacked staging dir) with AArch64 runner, verified .om models,
real stride-packed input fixtures, PC libinstsim golden output SHA-256 hashes,
and on-board benchmark/verification scripts."""
from __future__ import annotations

import hashlib
import json
import shutil
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INCLUDED_OMS = [
    # Official SADL SharedJEPA (~8.99M)
    "sadl_encoder_cm1",
    "sadl_encoder_cm0",
    "sadl_actor_cm0",
    "sadl_predictor_cm1",
    "sadl_predictor_cm0",
    # Official INTACT-JEPA E1 (~20.95M)
    "intact_jepa_encoder_cm1",
    "intact_jepa_vit_only_cm1",
    "intact_jepa_actor_cm1",
    "intact_jepa_predictor_cm1",
    # Reconstructed 18.49M 3-View INTACT-Zero (both split shared-weight and monolithic)
    "iz18m_vision_1view_cm1",
    "iz18m_vision_1view_cm1_prof",
    "iz18m_multiview_fusion_cm0",
    "iz18m_encoder_3view_cm1",
    "iz18m_encoder_3view_cm1_prof",
    "iz18m_encoder_3view_cm0",
    "iz18m_actor_cm1",
    "iz18m_actor_cm0",
    "iz18m_predictor_cm1",
    "iz18m_predictor_cm0",
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    stage = ROOT / "artifacts/orangepi3403_bundle"
    if stage.exists():
        shutil.rmtree(stage)
    (stage / "om").mkdir(parents=True)
    (stage / "fixtures").mkdir(parents=True)

    runner = ROOT / "board/intact_hi3403_runner.aarch64"
    assert runner.exists(), f"Missing {runner}"
    shutil.copy2(runner, stage / runner.name)
    shutil.copy2(ROOT / "board/run_on_orangepi.sh", stage / "run_on_orangepi.sh")
    (stage / "run_on_orangepi.sh").chmod(0o755)
    shutil.copy2(ROOT / "board/intact_hi3403_runner.c", stage / "intact_hi3403_runner.c")
    shutil.copy2(ROOT / "board/Makefile", stage / "Makefile")

    om_manifest = {}
    golden_sha = {}
    for tag in INCLUDED_OMS:
        om = ROOT / "artifacts/om" / f"{tag}.om"
        if not om.exists():
            continue
        shutil.copy2(om, stage / "om" / om.name)
        om_manifest[tag] = {
            "file": f"om/{om.name}",
            "bytes": om.stat().st_size,
            "sha256": sha256_file(om),
        }
        sim_dir = ROOT / "artifacts/sim_eval" / tag
        if sim_dir.exists():
            for f in sorted(sim_dir.glob(f"{tag}_s0.in_*.bin")):
                shutil.copy2(f, stage / "fixtures" / f.name)
            out_bin = sim_dir / f"{tag}_s0.out.bin"
            if out_bin.exists():
                golden_sha[tag] = sha256_file(out_bin)

    (stage / "om_manifest.json").write_text(json.dumps(om_manifest, indent=2) + "\n")
    (stage / "sim_golden_sha256.json").write_text(json.dumps(golden_sha, indent=2) + "\n")

    tar_path = ROOT / "artifacts/orangepi3403_intact_zero_bundle.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(stage, arcname="orangepi3403_intact_zero_bundle")

    print(f"Packaged {len(om_manifest)} .om models + {len(golden_sha)} golden hashes -> {tar_path} ({tar_path.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
