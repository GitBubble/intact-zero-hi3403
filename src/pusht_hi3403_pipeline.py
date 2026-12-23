#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""PushT-v1 calibration, Hi3403/SS928 V101 ATC compilation, libinstsim numeric &
liveness gate, and closed-loop PushT-v1 evaluation for official zju3dv/SADL
SharedJEPA (~8.99M multi-task generalist).

Strictly enforces calibration/evaluation split:
  - ATC IFMR calibration: seed=100 real closed-loop PushT trajectories
  - Numeric gate & closed-loop evaluation: seed=42 held-out PushT episodes
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from closed_loop_eval import LibInstSimPolicy, compare_first_actions
from compile_hi3403 import (
    compile_onnx_to_om,
    ensure_hot_container,
    gate_om_on_heldout,
    inspect_om_desc,
)
from export_onnx import write_image_list
from intact_official import load_sadl_shared_jepa
from pusht_sim import (
    PushTSim,
    evaluate_pusht_closed_loop,
    normalize_action_block,
    unnormalize_action_block,
)


def collect_pusht_real_corpus(
    model: torch.nn.Module,
    action_stats: Dict,
    num_episodes: int = 12,
    seed: int = 100,
    max_samples: int = 48,
) -> Dict[str, List[np.ndarray]]:
    """Collect real in-distribution PushT calibration tensors from actual
    PyTorch closed-loop rollouts (seed=100, strictly disjoint from eval seed=42)."""
    sim = PushTSim()
    episodes = sim.generate_reachable_episodes(num_episodes=num_episodes, seed=seed)
    mean = np.asarray(action_stats["mean"], dtype=np.float32)
    std = np.asarray(action_stats["std"], dtype=np.float32)

    pixels_list: List[np.ndarray] = []
    z_cur_list: List[np.ndarray] = []
    z_goal_list: List[np.ndarray] = []
    prev_act_list: List[np.ndarray] = []
    emb_ctx_list: List[np.ndarray] = []
    act_ctx_list: List[np.ndarray] = []

    with torch.inference_mode():
        for ep in episodes:
            sim.reset(ep["start_state"], ep["goal_state"])
            goal_t = sim.render_normalized_tensor(state=ep["goal_state"])
            z_goal = model.encode_frame(goal_t)
            prev_norm = normalize_action_block(ep["prev_action_raw"], mean, std)

            # Include goal frame in encoder calibration distribution too
            if len(pixels_list) < max_samples:
                pixels_list.append(goal_t.numpy().astype(np.float32))

            steps = 0
            while steps < 40 and len(z_cur_list) < max_samples:
                obs_t = sim.render_normalized_tensor()
                z_obs = model.encode_frame(obs_t)
                if len(pixels_list) < max_samples:
                    pixels_list.append(obs_t.numpy().astype(np.float32))

                emb_hist = z_obs.unsqueeze(1)
                act_hist = torch.from_numpy(prev_norm).view(1, 1, 10)
                first_block_raw = None
                for h_i in range(5):
                    zc = emb_hist[:, -1]
                    pa = act_hist[:, -1]
                    if len(z_cur_list) < max_samples:
                        z_cur_list.append(zc.numpy().astype(np.float32))
                        z_goal_list.append(z_goal.numpy().astype(np.float32))
                        prev_act_list.append(pa.numpy().astype(np.float32))
                    pe = model.action_encoder(act_hist[:, -1:])[:, -1]
                    a = model.intent_actor.action_mean(zc, z_goal - zc, pe)
                    if h_i == 0:
                        first_block_raw = unnormalize_action_block(
                            a[0].numpy(), mean, std
                        ).reshape(5, 2)
                    sz = min(3, emb_hist.size(1))
                    ectx = emb_hist[:, -sz:]
                    actx = act_hist[:, -sz:].clone()
                    actx[:, -1] = a
                    if sz < 3:
                        ectx_p = torch.cat([ectx, ectx[:, -1:].repeat(1, 3 - sz, 1)], dim=1)
                        actx_p = torch.cat([actx, actx[:, -1:].repeat(1, 3 - sz, 1)], dim=1)
                    else:
                        ectx_p, actx_p = ectx, actx
                    if len(emb_ctx_list) < max_samples:
                        emb_ctx_list.append(ectx_p.numpy().astype(np.float32))
                        act_ctx_list.append(actx_p.numpy().astype(np.float32))
                    pred_next = model.predict(ectx, model.action_encoder(actx))[:, -1:]
                    al = act_hist.clone()
                    al[:, -1] = a
                    emb_hist = torch.cat([emb_hist, pred_next], dim=1)
                    act_hist = torch.cat([al, a.unsqueeze(1)], dim=1)

                exec_raw = []
                done_ep = False
                for sub in range(5):
                    act_sub = np.clip(first_block_raw[sub], -1.0, 1.0)
                    _, done, _, _, _ = sim.step(act_sub)
                    steps += 1
                    exec_raw.append(act_sub)
                    if done:
                        done_ep = True
                        break
                if len(exec_raw) == 5:
                    prev_norm = normalize_action_block(np.concatenate(exec_raw, axis=0), mean, std)
                if done_ep:
                    break

    return {
        "pixels": pixels_list[:max_samples],
        "z_cur": z_cur_list[:max_samples],
        "z_goal": z_goal_list[:max_samples],
        "prev_action": prev_act_list[:max_samples],
        "emb_ctx": emb_ctx_list[:max_samples],
        "act_ctx": act_ctx_list[:max_samples],
    }


def build_pusht_heldout_samples(
    model: torch.nn.Module,
    action_stats: Dict,
    num_samples: int = 4,
) -> Dict[str, List[Dict[str, np.ndarray]]]:
    sim = PushTSim()
    eps = sim.generate_reachable_episodes(num_episodes=max(6, num_samples), seed=42)
    mean = np.asarray(action_stats["mean"], dtype=np.float32)
    std = np.asarray(action_stats["std"], dtype=np.float32)
    enc_s, act_s, pred_s = [], [], []
    with torch.inference_mode():
        for ep in eps[:num_samples]:
            sim.reset(ep["start_state"], ep["goal_state"])
            obs_t = sim.render_normalized_tensor()
            goal_t = sim.render_normalized_tensor(state=ep["goal_state"])
            enc_s.append({"pixels": obs_t.numpy().astype(np.float32)})
            z_obs = model.encode_frame(obs_t)
            z_goal = model.encode_frame(goal_t)
            prev_norm = normalize_action_block(ep["prev_action_raw"], mean, std)[None, :]
            act_s.append(
                {
                    "z_cur": z_obs.numpy().astype(np.float32),
                    "z_goal": z_goal.numpy().astype(np.float32),
                    "prev_action": prev_norm,
                }
            )
            emb_hist = z_obs.unsqueeze(1)
            act_hist = torch.from_numpy(prev_norm).unsqueeze(1)
            for _ in range(3):
                zc = emb_hist[:, -1]
                pe = model.action_encoder(act_hist[:, -1:])[:, -1]
                a = model.intent_actor.action_mean(zc, z_goal - zc, pe)
                sz = min(3, emb_hist.size(1))
                ectx = emb_hist[:, -sz:]
                actx = act_hist[:, -sz:].clone()
                actx[:, -1] = a
                pnext = model.predict(ectx, model.action_encoder(actx))[:, -1:]
                al = act_hist.clone()
                al[:, -1] = a
                emb_hist = torch.cat([emb_hist, pnext], dim=1)
                act_hist = torch.cat([al, a.unsqueeze(1)], dim=1)
            pred_s.append(
                {
                    "emb_ctx": emb_hist[:, -3:].numpy().astype(np.float32),
                    "act_ctx": act_hist[:, -3:].numpy().astype(np.float32),
                }
            )
    return {
        "sadl_pusht_encoder": enc_s,
        "sadl_pusht_actor": act_s,
        "sadl_pusht_predictor": pred_s,
    }


def main() -> None:
    ensure_hot_container()
    ckpt_dir = ROOT / "checkpoints/sadl_pusht"
    sadl, action_stats = load_sadl_shared_jepa(ckpt_dir)
    onnx_manifest = json.loads((ROOT / "artifacts/onnx_export_manifest.json").read_text())

    # 1. Generate real disjoint PushT calibration corpus (seed=100)
    calib_dir = ROOT / "artifacts/calib"
    calib_dir.mkdir(parents=True, exist_ok=True)
    print("=== [1/4] Collecting real PushT calibration corpus (seed=100) ===", flush=True)
    corpus = collect_pusht_real_corpus(sadl, action_stats, num_episodes=14, seed=100, max_samples=48)
    print(
        f"  Collected pixels={len(corpus['pixels'])}, actor={len(corpus['z_cur'])}, "
        f"pred={len(corpus['emb_ctx'])}",
        flush=True,
    )
    write_image_list(calib_dir / "sadl_pusht_enc.pixels.image_list", corpus["pixels"])
    for k in ("z_cur", "z_goal", "prev_action"):
        write_image_list(calib_dir / f"sadl_pusht_actor.{k}.image_list", corpus[k])
    for k in ("emb_ctx", "act_ctx"):
        write_image_list(calib_dir / f"sadl_pusht_pred.{k}.image_list", corpus[k])

    # 2. Build held-out PushT numeric gate samples (seed=42)
    heldout = build_pusht_heldout_samples(sadl, action_stats, num_samples=4)

    # 3. Compile PushT-calibrated Hi3403 .om models + run libinstsim numeric & liveness gate
    print("\n=== [2/4] Compiling SADL PushT OMs (SS928V100 V101) + libinstsim Gate ===", flush=True)
    specs = [
        (
            "sadl_pusht_encoder",
            "sadl_encoder",
            1,
            {"pixels": "artifacts/calib/sadl_pusht_enc.pixels.image_list"},
        ),
        (
            "sadl_pusht_actor",
            "sadl_actor",
            0,
            {
                "z_cur": "artifacts/calib/sadl_pusht_actor.z_cur.image_list",
                "z_goal": "artifacts/calib/sadl_pusht_actor.z_goal.image_list",
                "prev_action": "artifacts/calib/sadl_pusht_actor.prev_action.image_list",
            },
        ),
        (
            "sadl_pusht_predictor",
            "sadl_predictor",
            1,
            {
                "emb_ctx": "artifacts/calib/sadl_pusht_pred.emb_ctx.image_list",
                "act_ctx": "artifacts/calib/sadl_pusht_pred.act_ctx.image_list",
            },
        ),
    ]

    compile_report: Dict[str, Any] = {
        "schema": "intact_zero.pusht_hi3403_v101_gate.v1",
        "soc_version": "SS928V100",
        "npu_arch": "V101",
        "calib_seed": 100,
        "eval_seed": 42,
        "models": {},
        "cross_task_zero_shot_gate": {},
    }
    sim_dir = ROOT / "artifacts/sim_eval"
    for target_name, base_onnx_key, mode, img_lists in specs:
        minfo = onnx_manifest[base_onnx_key]
        onnx_rel = str(Path(minfo["onnx"]).relative_to(ROOT))
        tag = f"{target_name}_cm{mode}"
        out_prefix = f"artifacts/om/{tag}"
        print(f"\n==> Compiling {tag} from {onnx_rel} ...", flush=True)
        cinfo = compile_onnx_to_om(
            name=target_name,
            onnx_rel=onnx_rel,
            input_shapes=minfo["inputs"],
            image_lists=img_lists,
            out_prefix_rel=out_prefix,
            compile_mode=mode,
        )
        assert cinfo["ok"], f"ATC compile failed for {tag}: {cinfo['sample_errors']}"
        gate = gate_om_on_heldout(
            om_rel=cinfo["om"],
            onnx_path=Path(minfo["onnx"]),
            heldout_samples=heldout[target_name],
            sim_work_dir=sim_dir / tag,
            tag=tag,
            desc=cinfo["model_desc"],
        )
        cinfo["libinstsim_gate"] = gate
        s = gate["summary"]
        status = "PASS" if (s["all_pass"] and s["liveness_all_pass"]) else "FAIL"
        print(
            f"    {tag:28s} [{status}] {cinfo['om_bytes']/1e6:.2f}MB | "
            f"cos_min={s['cosine_min']:.6f} lsq=[{s['lsq_gain_min']:.4f},{s['lsq_gain_max']:.4f}] "
            f"relL2_max={s['relative_l2_max']:.4f} live={s['liveness_all_pass']}",
            flush=True,
        )
        compile_report["models"][tag] = cinfo

        # Also check existing TwoRoom-calibrated OM zero-shot on PushT!
        orig_tag = f"{base_onnx_key}_cm{mode}"
        orig_om = f"artifacts/om/{orig_tag}.om"
        if (ROOT / orig_om).exists():
            orig_desc = inspect_om_desc(orig_om)
            zs_gate = gate_om_on_heldout(
                om_rel=orig_om,
                onnx_path=Path(minfo["onnx"]),
                heldout_samples=heldout[target_name],
                sim_work_dir=sim_dir / f"{orig_tag}_on_pusht",
                tag=f"{orig_tag}_on_pusht",
                desc=orig_desc,
            )
            zs = zs_gate["summary"]
            zst = "PASS" if (zs["all_pass"] and zs["liveness_all_pass"]) else "FAIL"
            print(
                f"    [Zero-shot TwoRoom OM {orig_tag} on PushT] [{zst}] "
                f"cos_min={zs['cosine_min']:.6f} lsq=[{zs['lsq_gain_min']:.4f},{zs['lsq_gain_max']:.4f}] "
                f"relL2_max={zs['relative_l2_max']:.4f}",
                flush=True,
            )
            compile_report["cross_task_zero_shot_gate"][orig_tag] = zs

    (ROOT / "artifacts/pusht_hi3403_gate_report.json").write_text(
        json.dumps(compile_report, indent=2) + "\n"
    )

    # 4. Closed-loop PushT-v1 evaluation on held-out seed=42 (10 episodes, H=5/RH=5)
    print("\n=== [3/4] Closed-Loop PushT-v1 Evaluation (10 held-out eps, seed=42, H=5/RH=5) ===", flush=True)
    sim = PushTSim()
    episodes = sim.generate_reachable_episodes(num_episodes=10, seed=42)

    t0 = time.perf_counter()
    res_fp32 = evaluate_pusht_closed_loop(
        sim,
        episodes,
        action_stats,
        lambda o, g, p, h: sadl.direct_plan(o, g, p, horizon=h)[0][0].numpy(),
        horizon=5,
        receding_horizon=5,
        record_traces=True,
    )
    print(
        f"[1. PyTorch FP32]   SR={res_fp32['success_rate_pct']:5.1f}% "
        f"({res_fp32['successes']}/{res_fp32['num_episodes']}) | "
        f"pos={res_fp32['mean_final_pos_diff']:.1f}px blk={res_fp32['mean_final_block_pos_diff']:.1f}px "
        f"ang={res_fp32['mean_final_angle_diff_deg']:.1f}deg ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )

    t0 = time.perf_counter()
    pol_full = LibInstSimPolicy(
        sadl,
        encoder_om_rel="artifacts/om/sadl_pusht_encoder_cm1.om",
        actor_om_rel="artifacts/om/sadl_pusht_actor_cm0.om",
        predictor_om_rel="artifacts/om/sadl_pusht_predictor_cm1.om",
        work_dir=ROOT / "artifacts/closed_loop_tmp/sadl_pusht_full",
    )
    res_full = evaluate_pusht_closed_loop(
        sim,
        episodes,
        action_stats,
        pol_full.plan,
        horizon=5,
        receding_horizon=5,
        record_traces=True,
    )
    act_cmp = compare_first_actions(res_fp32, res_full)
    print(
        f"[2. Full Hi3403 NPU] SR={res_full['success_rate_pct']:5.1f}% "
        f"({res_full['successes']}/{res_full['num_episodes']}) | "
        f"pos={res_full['mean_final_pos_diff']:.1f}px blk={res_full['mean_final_block_pos_diff']:.1f}px "
        f"ang={res_full['mean_final_angle_diff_deg']:.1f}deg | "
        f"step0_act cos={act_cmp['cosine']:.5f} rmse={act_cmp['rmse']:.4f} "
        f"(calls={pol_full.enc_calls}/{pol_full.act_calls}/{pol_full.pred_calls}, {time.perf_counter()-t0:.1f}s)",
        flush=True,
    )

    cl_out = {
        "schema": "intact_zero.pusht_closed_loop_hi3403_sim.v1",
        "family": "sadl_shared_jepa_4task",
        "encoder_om": "artifacts/om/sadl_pusht_encoder_cm1.om",
        "actor_om": "artifacts/om/sadl_pusht_actor_cm0.om",
        "predictor_om": "artifacts/om/sadl_pusht_predictor_cm1.om",
        "horizon": 5,
        "receding_horizon": 5,
        "episodes_seed": 42,
        "calib_seed": 100,
        "episode_meta": [
            {
                "episode_id": e["episode_id"],
                "start_state": e["start_state"].tolist(),
                "goal_state": e["goal_state"].tolist(),
                "prev_action_raw": e["prev_action_raw"].tolist(),
                "block_displacement_px": e["block_displacement_px"],
                "block_rotation_rad": e["block_rotation_rad"],
            }
            for e in episodes
        ],
        "fp32": res_fp32,
        "full_npu": {
            "eval": res_full,
            "first_action_vs_fp32": act_cmp,
            "npu_calls": {
                "encoder": pol_full.enc_calls,
                "actor": pol_full.act_calls,
                "predictor": pol_full.pred_calls,
            },
        },
    }
    (ROOT / "artifacts/closed_loop_pusht_sadl_cm1_h5.json").write_text(
        json.dumps(cl_out, indent=2) + "\n"
    )
    print("\nSaved -> artifacts/closed_loop_pusht_sadl_cm1_h5.json", flush=True)


if __name__ == "__main__":
    main()
