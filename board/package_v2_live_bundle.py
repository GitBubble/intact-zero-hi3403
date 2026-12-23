#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Package self-contained v0.2 live OrangePi 3403 closed-loop bundle:
  - 6 v0.2 Conv1x1 + Single-Mask(-25.0) Hi3403 V101 OMs (TwoRoom + PushT)
  - intact_hi3403_runner.aarch64 (with persistent --serve binary RPC)
  - Bundled Linux aarch64 cp310 pymunk + cffi + pycparser (zero pip on board)
  - Exact seed=42 episodes + action_stats + PC libinstsim float32 golden outputs
  - Verifies PureTwoRoomSim & PurePushTSim match upstream Torch/PushT renderers
  - Records exact PyTorch FP32 reference rollouts for side-by-side video rendering
"""
from __future__ import annotations

import base64
import hashlib
import json
import shutil
import sys
import tarfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "board"))

from intact_official import load_sadl_shared_jepa
from pusht_sim import PushTSim, evaluate_pusht_closed_loop
from run_live_closed_loop_on_board import PurePushTSim, PureTwoRoomSim
from tworoom_sim import TwoRoomSim, evaluate_policy_closed_loop


def main() -> None:
    gate_report = json.loads((ROOT / "artifacts/v2_pico_oms_gate_report.json").read_text())
    tags = [
        "sadl_tworoom_encoder_v2_cm1",
        "sadl_tworoom_actor_v2_cm1",
        "sadl_tworoom_predictor_v2_cm1",
        "sadl_pusht_encoder_v2_cm1",
        "sadl_pusht_actor_v2_cm1",
        "sadl_pusht_predictor_v2_cm1",
    ]

    # 1. Verify zero-PyTorch board simulators match host simulators identically!
    tr_host = TwoRoomSim()
    tr_board = PureTwoRoomSim()
    tr_eps = tr_host.generate_reachable_episodes(num_episodes=10, seed=42)
    tr_host.reset(tr_eps[0]["start_state"], tr_eps[0]["goal_state"])
    tr_board.reset(tr_eps[0]["start_state"].tolist(), tr_eps[0]["goal_state"].tolist())
    diff_tr = np.abs(tr_host.render_normalized_tensor().numpy() - tr_board.render_norm_nchw()).max()
    mean_tr = np.abs(tr_host.render_normalized_tensor().numpy() - tr_board.render_norm_nchw()).mean()
    assert diff_tr < 0.02 and mean_tr < 1e-5, f"PureTwoRoomSim render mismatch: max={diff_tr} mean={mean_tr}"

    pt_host = PushTSim()
    pt_board = PurePushTSim()
    pt_eps = pt_host.generate_reachable_episodes(num_episodes=10, seed=42)
    pt_host.reset(pt_eps[0]["start_state"], pt_eps[0]["goal_state"])
    pt_board.reset(pt_eps[0]["start_state"].tolist(), pt_eps[0]["goal_state"].tolist())
    diff_pt = np.abs(pt_host.render_normalized_tensor().numpy() - pt_board.render_norm_nchw()).max()
    assert diff_pt < 1e-5, f"PurePushTSim render mismatch: {diff_pt}"
    print(f"[Board Sim Parity] PureTwoRoomSim max_diff={diff_tr:.2e} | PurePushTSim max_diff={diff_pt:.2e}")

    # 2. Record exact PyTorch FP32 reference rollouts for both TwoRoom & PushT (seed=42)
    sadl, pusht_stats = load_sadl_shared_jepa(ROOT / "checkpoints/sadl_pusht")
    tworoom_stats = json.loads((ROOT / "checkpoints/sadl_tworoom/action_stats.json").read_text())

    # Record TwoRoom FP32 with traces
    tr_fp32_eps = []
    from tworoom_sim import normalize_action_block, unnormalize_action_block
    import torch
    tr_mean = np.asarray(tworoom_stats["mean"], dtype=np.float32)
    tr_std = np.asarray(tworoom_stats["std"], dtype=np.float32)
    for ep in tr_eps:
        tr_host.reset(ep["start_state"], ep["goal_state"])
        goal_t = tr_host.render_normalized_tensor(tr_host.target_position)
        prev_norm = normalize_action_block(ep["prev_action_raw"], tr_mean, tr_std)
        states_t = [tr_host.agent_position.numpy().tolist()]
        acts_t = []
        steps, ok = 0, False
        while steps < 50 and not ok:
            obs_t = tr_host.render_normalized_tensor(tr_host.agent_position)
            plan, _, _ = sadl.direct_plan(obs_t, goal_t, torch.from_numpy(prev_norm).view(1, 1, 10), horizon=5)
            plan_np = plan[0].numpy()
            for b_i in range(min(5, (50 - steps + 4) // 5)):
                braw = unnormalize_action_block(plan_np[b_i], tr_mean, tr_std).reshape(5, 2)
                exec_r = []
                for sub in range(5):
                    if steps >= 50:
                        break
                    a = np.clip(braw[sub], -1.0, 1.0)
                    _, done = tr_host.step(a)
                    steps += 1
                    exec_r.append(a)
                    states_t.append(tr_host.agent_position.numpy().tolist())
                    acts_t.append([round(float(a[0]), 5), round(float(a[1]), 5)])
                    if done:
                        ok = True
                        break
                if len(exec_r) == 5:
                    prev_norm = normalize_action_block(np.concatenate(exec_r, axis=0), tr_mean, tr_std)
                if ok:
                    break
        fdist = float(torch.norm(tr_host.agent_position - tr_host.target_position))
        tr_fp32_eps.append({
            "episode_id": ep["episode_id"], "cross_room": ep["cross_room"],
            "success": ok, "steps_taken": steps, "final_dist": round(fdist, 3),
            "states": [[round(v, 2) for v in s] for s in states_t], "actions": acts_t,
        })

    pt_fp32 = evaluate_pusht_closed_loop(
        pt_host, pt_eps, pusht_stats,
        lambda o, g, p, h: sadl.direct_plan(o, g, p, horizon=h)[0][0].numpy(),
        horizon=5, receding_horizon=5, record_traces=True,
    )
    print(f"[FP32 Reference] TwoRoom SR={100*sum(e['success'] for e in tr_fp32_eps)/len(tr_fp32_eps):.1f}% | "
          f"PushT SR={pt_fp32['success_rate_pct']:.1f}% ({pt_fp32['successes']}/{pt_fp32['num_episodes']})")

    fp32_ref = {
        "tworoom_episodes": [
            {
                "episode_id": e["episode_id"], "cross_room": e["cross_room"],
                "start_state": e["start_state"].tolist(), "goal_state": e["goal_state"].tolist(),
                "prev_action_raw": e["prev_action_raw"].tolist(),
            }
            for e in tr_eps
        ],
        "pusht_episodes": [
            {
                "episode_id": e["episode_id"],
                "start_state": e["start_state"].tolist(), "goal_state": e["goal_state"].tolist(),
                "prev_action_raw": e["prev_action_raw"].tolist(),
                "block_displacement_px": e["block_displacement_px"],
                "block_rotation_rad": e["block_rotation_rad"],
            }
            for e in pt_eps
        ],
        "tworoom_fp32": {"episodes": tr_fp32_eps, "successes": sum(e["success"] for e in tr_fp32_eps), "num_episodes": len(tr_fp32_eps)},
        "pusht_fp32": pt_fp32,
    }
    (ROOT / "artifacts/fp32_v2_reference_traces.json").write_text(json.dumps(fp32_ref, indent=2) + "\n")

    # 3. Assemble bundle directory
    stage = ROOT / "artifacts/orangepi3403_intact_v2_live_bundle"
    if stage.exists():
        shutil.rmtree(stage)
    (stage / "om").mkdir(parents=True)
    (stage / "fixtures").mkdir(parents=True)

    shutil.copy2(ROOT / "board/intact_hi3403_runner.aarch64", stage / "intact_hi3403_runner.aarch64")
    shutil.copy2(ROOT / "board/run_live_closed_loop_on_board.py", stage / "run_live_closed_loop_on_board.py")
    shutil.copy2(ROOT / "board/run_v2_on_orangepi.sh", stage / "run_v2_on_orangepi.sh")
    (stage / "run_v2_on_orangepi.sh").chmod(0o755)
    (stage / "intact_hi3403_runner.aarch64").chmod(0o755)

    # Copy bundled aarch64 cp310 pymunk + cffi + pycparser
    py_src = ROOT / "artifacts/board_py_deps/site_packages"
    py_dst = stage / "py_deps"
    py_dst.mkdir()
    for item in py_src.iterdir():
        if item.name.endswith(".dist-info") or item.name in (".lock", "bin"):
            continue
        dst = py_dst / item.name
        if item.is_dir():
            shutil.copytree(item, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "tests"))
        else:
            shutil.copy2(item, dst)

    # Copy exact episode definitions & action stats
    (stage / "tworoom_episodes_seed42.json").write_text(json.dumps(fp32_ref["tworoom_episodes"], indent=2) + "\n")
    (stage / "pusht_episodes_seed42.json").write_text(json.dumps(fp32_ref["pusht_episodes"], indent=2) + "\n")
    shutil.copy2(ROOT / "checkpoints/sadl_tworoom/action_stats.json", stage / "tworoom_action_stats.json")
    shutil.copy2(ROOT / "checkpoints/sadl_pusht/action_stats.json", stage / "pusht_action_stats.json")

    # Copy all 6 v0.2 OMs, stride-packed s0 fixtures, and exact libinstsim float32 golden outputs
    golden = {}
    for tag in tags:
        m = gate_report["models"][tag]
        shutil.copy2(ROOT / m["om"], stage / "om" / f"{tag}.om")
        sim_dir = ROOT / "artifacts/sim_eval" / tag
        out_bin = sim_dir / f"{tag}_s0.out.bin"
        out_bytes = out_bin.read_bytes()
        in_shapes = {}
        for inp in m["model_desc"]["inputs"][:-2]:
            nm = inp["name"]
            src_f = sim_dir / f"{tag}_s0.in_{nm}.bin"
            shutil.copy2(src_f, stage / "fixtures" / src_f.name)
            in_shapes[nm] = inp["dims"]
        golden[tag] = {
            "om_bytes": m["om_bytes"],
            "in_shapes": in_shapes,
            "out_shape": m["model_desc"]["outputs"][0]["dims"],
            "sim_sha256": hashlib.sha256(out_bytes).hexdigest(),
            "sim_out_b64": base64.b64encode(out_bytes).decode("ascii"),
        }
    (stage / "sim_golden_v2_f32.json").write_text(json.dumps(golden, indent=2) + "\n")

    tar_path = ROOT / "artifacts/orangepi3403_intact_v2_live_bundle.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(stage, arcname=stage.name)
    sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
    print(f"\nPackaged v0.2 live bundle -> {tar_path} ({tar_path.stat().st_size/1e6:.2f} MB) | sha256={sha}")


if __name__ == "__main__":
    main()
