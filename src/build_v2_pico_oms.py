#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build & gate the v0.2 PICO-friendly Hi3403 V101 OM suite for BOTH TwoRoom-v1
and PushT-v1 (official zju3dv/SADL SharedJEPA 8.99M):
  - Encoders:  Conv2d(14x14) + CLS-only L12 + BN-fold + --matmul_per_channel_enable=1 --gelu_high_precision_mode=1
  - Actors:    Conv2d(1x1) Cube projections + single 3-token masked attention (mask=-25.0) + sliced 10-d head
  - Predictors: Conv2d(1x1) Cube projections + single 6-token block-causal attention (mask=-25.0)

Zero ProcessLayer / zero CPU fallbacks. All 6 OMs gated on disjoint seed=42
held-out inputs via PC libinstsim before board deployment.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from compile_hi3403 import (
    compile_onnx_to_om,
    ensure_hot_container,
    gate_om_on_heldout,
)
from export_onnx import export_and_verify_onnx
from intact_official import load_sadl_shared_jepa
from pusht_hi3403_pipeline import build_pusht_heldout_samples
from test_pico_sharedcore_conv import ConvSharedActorV2, ConvSharedPredictorV2
from tworoom_sim import TwoRoomSim, normalize_action_block


def patch_mask(mod: torch.nn.Module, val: float = -25.0) -> torch.nn.Module:
    for m in mod.modules():
        if hasattr(m, "attn_mask"):
            m.attn_mask.masked_fill_(m.attn_mask < -100.0, val)
    return mod


def build_tworoom_heldout(sadl: torch.nn.Module, stats: Dict, num_samples: int = 4) -> Dict:
    sim = TwoRoomSim()
    eps = sim.generate_reachable_episodes(num_episodes=max(6, num_samples), seed=42)
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)
    enc_s, act_s, pred_s = [], [], []
    with torch.inference_mode():
        for ep in eps[:num_samples]:
            sim.reset(ep["start_state"], ep["goal_state"])
            obs_t = sim.render_normalized_tensor(sim.agent_position)
            goal_t = sim.render_normalized_tensor(sim.target_position)
            enc_s.append({"pixels": obs_t.numpy().astype(np.float32)})
            z_obs = sadl.encode_frame(obs_t)
            z_goal = sadl.encode_frame(goal_t)
            pn = normalize_action_block(ep["prev_action_raw"], mean, std)[None, :]
            act_s.append({"z_cur": z_obs.numpy(), "z_goal": z_goal.numpy(), "prev_action": pn})
            eh = z_obs.unsqueeze(1)
            ah = torch.from_numpy(pn).unsqueeze(1)
            for _ in range(3):
                a = sadl.intent_actor.action_mean(
                    eh[:, -1], z_goal - eh[:, -1], sadl.action_encoder(ah[:, -1:])[:, -1]
                )
                sz = min(3, eh.size(1))
                acx = ah[:, -sz:].clone()
                acx[:, -1] = a
                pnext = sadl.predict(eh[:, -sz:], sadl.action_encoder(acx))[:, -1:]
                al = ah.clone()
                al[:, -1] = a
                eh = torch.cat([eh, pnext], dim=1)
                ah = torch.cat([al, a.unsqueeze(1)], dim=1)
            pred_s.append({"emb_ctx": eh[:, -3:].numpy(), "act_ctx": ah[:, -3:].numpy()})
    return {"encoder": enc_s, "actor": act_s, "predictor": pred_s}


def main() -> None:
    ensure_hot_container()
    sadl, pusht_stats = load_sadl_shared_jepa(ROOT / "checkpoints/sadl_pusht")
    tworoom_stats = json.loads((ROOT / "checkpoints/sadl_tworoom/action_stats.json").read_text())
    onnx_manifest = json.loads((ROOT / "artifacts/onnx_export_manifest.json").read_text())

    # 1. Export clean v2 Conv1x1 + single-mask (-25.0) Actor & Predictor ONNX (shared weights!)
    onnx_dir = ROOT / "artifacts/onnx"
    act_v2 = patch_mask(ConvSharedActorV2(sadl, conv_intent_sub=False).eval(), -25.0)
    pred_v2 = patch_mask(ConvSharedPredictorV2(sadl).eval(), -25.0)

    pusht_held = build_pusht_heldout_samples(sadl, pusht_stats, num_samples=4)
    tworoom_held = build_tworoom_heldout(sadl, tworoom_stats, num_samples=4)

    act_onnx = onnx_dir / "sadl_actor_conv_m25_v2.onnx"
    pred_onnx = onnx_dir / "sadl_predictor_conv_m25_v2.onnx"
    enc_onnx = Path(onnx_manifest["sadl_encoder"]["onnx"])

    ma = export_and_verify_onnx(
        act_v2,
        pusht_held["sadl_pusht_actor"][0],
        act_onnx,
        ref_fn=lambda d: sadl.intent_actor.action_mean(
            torch.from_numpy(d["z_cur"]),
            torch.from_numpy(d["z_goal"] - d["z_cur"]),
            sadl.action_encoder(torch.from_numpy(d["prev_action"]).unsqueeze(1))[:, -1],
        ).numpy(),
    )
    mp = export_and_verify_onnx(
        pred_v2,
        pusht_held["sadl_pusht_predictor"][0],
        pred_onnx,
        ref_fn=lambda d: sadl.predict(
            torch.from_numpy(d["emb_ctx"]),
            sadl.action_encoder(torch.from_numpy(d["act_ctx"])),
        ).numpy(),
    )
    me_inputs = onnx_manifest["sadl_encoder"]["inputs"]

    flags = "--matmul_per_channel_enable=1 --gelu_high_precision_mode=1"
    jobs = [
        # TwoRoom v2 suite
        (
            "sadl_tworoom_encoder_v2_cm1", enc_onnx, me_inputs,
            {"pixels": "artifacts/calib/sadl_enc.pixels.image_list"},
            tworoom_held["encoder"],
        ),
        (
            "sadl_tworoom_actor_v2_cm1", act_onnx, ma["inputs"],
            {
                "z_cur": "artifacts/calib/sadl_actor.z_cur.image_list",
                "z_goal": "artifacts/calib/sadl_actor.z_goal.image_list",
                "prev_action": "artifacts/calib/sadl_actor.prev_action.image_list",
            },
            tworoom_held["actor"],
        ),
        (
            "sadl_tworoom_predictor_v2_cm1", pred_onnx, mp["inputs"],
            {
                "emb_ctx": "artifacts/calib/sadl_pred.emb_ctx.image_list",
                "act_ctx": "artifacts/calib/sadl_pred.act_ctx.image_list",
            },
            tworoom_held["predictor"],
        ),
        # PushT v2 suite
        (
            "sadl_pusht_encoder_v2_cm1", enc_onnx, me_inputs,
            {"pixels": "artifacts/calib/sadl_pusht_enc.pixels.image_list"},
            pusht_held["sadl_pusht_encoder"],
        ),
        (
            "sadl_pusht_actor_v2_cm1", act_onnx, ma["inputs"],
            {
                "z_cur": "artifacts/calib/sadl_pusht_actor.z_cur.image_list",
                "z_goal": "artifacts/calib/sadl_pusht_actor.z_goal.image_list",
                "prev_action": "artifacts/calib/sadl_pusht_actor.prev_action.image_list",
            },
            pusht_held["sadl_pusht_actor"],
        ),
        (
            "sadl_pusht_predictor_v2_cm1", pred_onnx, mp["inputs"],
            {
                "emb_ctx": "artifacts/calib/sadl_pusht_pred.emb_ctx.image_list",
                "act_ctx": "artifacts/calib/sadl_pusht_pred.act_ctx.image_list",
            },
            pusht_held["sadl_pusht_predictor"],
        ),
    ]

    report: Dict[str, Any] = {
        "schema": "intact_zero.v2_pico_conv1x1_singlemask.v1",
        "atc_flags": f"--soc_version=SS928V100 --npu_arch=V101 --mode=0 --compile_mode=1 {flags}",
        "models": {},
    }
    print("=== Compiling & Gating All 6 v0.2 PICO Conv1x1 + Single-Mask (-25.0) OMs ===", flush=True)
    for tag, onnx_p, shapes, imgs, samples in jobs:
        cinfo = compile_onnx_to_om(
            name=tag,
            onnx_rel=str(onnx_p.relative_to(ROOT)),
            input_shapes=shapes,
            image_lists=imgs,
            out_prefix_rel=f"artifacts/om/{tag}",
            compile_mode=1,
            extra_flags=flags,
        )
        assert cinfo["ok"], f"ATC failed for {tag}: {cinfo['sample_errors']}"
        gate = gate_om_on_heldout(
            om_rel=cinfo["om"],
            onnx_path=onnx_p,
            heldout_samples=samples,
            sim_work_dir=ROOT / "artifacts/sim_eval" / tag,
            tag=tag,
            desc=cinfo["model_desc"],
        )
        s = gate["summary"]
        st = "PASS" if (s["all_pass"] and s["liveness_all_pass"]) else "FAIL"
        print(
            f"  {tag:32s} [{st}] {cinfo['om_bytes']/1e6:.2f}MB cpu={cinfo['cpu_mentions']} | "
            f"cos_min={s['cosine_min']:.6f} lsq=[{s['lsq_gain_min']:.4f},{s['lsq_gain_max']:.4f}] "
            f"relL2={s['relative_l2_max']:.4f} maxerr={s['max_abs_err_worst']:.4f} live={s['liveness_all_pass']}",
            flush=True,
        )
        cinfo["libinstsim_gate"] = gate
        report["models"][tag] = cinfo

    out_p = ROOT / "artifacts/v2_pico_oms_gate_report.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
