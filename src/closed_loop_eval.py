#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Real closed-loop TwoRoom-v1 control evaluation under Hi3403/SS928 V101
quantized NPU simulation (libinstsim).

Compares on identical held-out episodes (seed=42, strictly disjoint from
seed=100 ATC calibration episodes):
  1. PyTorch FP32 reference (exact upstream weights)
  2. Hybrid Hi3403 NPU (encoder.om on libinstsim + FP32 CPU actor/predictor)
  3. Full Hi3403 NPU (encoder.om + actor.om + predictor.om on libinstsim)

Reports split cross-room / same-room success rate, final distance, AND
open-loop first-action-block RMSE / cosine / lsq_gain / norm_ratio so outliers
cannot hide failures.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from compile_hi3403 import (
    ensure_hot_container,
    inspect_om_desc,
    run_om_libinstsim,
)
from export_onnx import patchify_nchw
from intact_official import load_intact_jepa_e1, load_sadl_shared_jepa
from pico_gate import compute_numeric_metrics
from tworoom_sim import TwoRoomSim, evaluate_policy_closed_loop


class LibInstSimPolicy:
    """Closed-loop Direct controller backed by compiled Hi3403 .om files on libinstsim."""

    def __init__(
        self,
        pt_model: torch.nn.Module,
        encoder_om_rel: str,
        actor_om_rel: Optional[str] = None,
        predictor_om_rel: Optional[str] = None,
        patch_input: bool = False,
        vit_only_cpu_proj: bool = False,
        work_dir: Path = ROOT / "artifacts/closed_loop_tmp",
    ):
        self.pt_model = pt_model
        self.encoder_om = encoder_om_rel
        self.actor_om = actor_om_rel
        self.predictor_om = predictor_om_rel
        self.patch_input = patch_input
        self.vit_only_cpu_proj = vit_only_cpu_proj
        self.work_dir = work_dir
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.enc_desc = inspect_om_desc(encoder_om_rel)
        self.act_desc = inspect_om_desc(actor_om_rel) if actor_om_rel else None
        self.pred_desc = inspect_om_desc(predictor_om_rel) if predictor_om_rel else None
        self._goal_cache: Dict[bytes, np.ndarray] = {}
        self._call_idx = 0
        self.enc_calls = 0
        self.act_calls = 0
        self.pred_calls = 0

    def _encode_npu(self, img_tensor: torch.Tensor) -> np.ndarray:
        arr = img_tensor.numpy().astype(np.float32)
        if self.patch_input:
            arr = patchify_nchw(arr)
        self._call_idx += 1
        self.enc_calls += 1
        in_key = "patches" if self.patch_input else "pixels"
        out = run_om_libinstsim(
            self.encoder_om,
            {in_key: arr},
            (1, 192),
            self.work_dir,
            f"enc_{self._call_idx}",
            desc=self.enc_desc,
        )
        if self.vit_only_cpu_proj:
            with torch.inference_mode():
                out = self.pt_model.projector(torch.from_numpy(out)).numpy().astype(np.float32)
        return out

    def _actor_step(
        self, z_cur: np.ndarray, z_goal: np.ndarray, prev_act: np.ndarray
    ) -> np.ndarray:
        if self.actor_om is not None:
            self._call_idx += 1
            self.act_calls += 1
            return run_om_libinstsim(
                self.actor_om,
                {"z_cur": z_cur, "z_goal": z_goal, "prev_action": prev_act},
                (1, 10),
                self.work_dir,
                f"act_{self._call_idx}",
                desc=self.act_desc,
            )
        with torch.inference_mode():
            zc = torch.from_numpy(z_cur)
            zg = torch.from_numpy(z_goal)
            pa = torch.from_numpy(prev_act).unsqueeze(1)
            pe = self.pt_model.action_encoder(pa)[:, -1]
            return self.pt_model.intent_actor.action_mean(zc, zg - zc, pe).numpy()

    def _predict_step(
        self, emb_hist: List[np.ndarray], act_hist: List[np.ndarray]
    ) -> np.ndarray:
        size = min(3, len(emb_hist), len(act_hist))
        ec = np.concatenate(emb_hist[-size:], axis=0)[None, :, :].astype(np.float32)
        ac = np.concatenate(act_hist[-size:], axis=0)[None, :, :].astype(np.float32)
        if self.predictor_om is not None:
            if size < 3:
                ec_pad = np.concatenate([ec, np.repeat(ec[:, -1:, :], 3 - size, axis=1)], axis=1)
                ac_pad = np.concatenate([ac, np.repeat(ac[:, -1:, :], 3 - size, axis=1)], axis=1)
            else:
                ec_pad, ac_pad = ec, ac
            self._call_idx += 1
            self.pred_calls += 1
            pred3 = run_om_libinstsim(
                self.predictor_om,
                {"emb_ctx": ec_pad, "act_ctx": ac_pad},
                (1, 3, 192),
                self.work_dir,
                f"pred_{self._call_idx}",
                desc=self.pred_desc,
            )
            return pred3[:, size - 1, :]
        with torch.inference_mode():
            et = torch.from_numpy(ec)
            at = torch.from_numpy(ac)
            pn = self.pt_model.predict(et, self.pt_model.action_encoder(at))[:, -1, :]
            return pn.numpy()

    def plan(
        self,
        obs_t: torch.Tensor,
        goal_t: torch.Tensor,
        prev_t: torch.Tensor,
        horizon: int,
    ) -> np.ndarray:
        # Cache goal latent across steps of the same episode (full SHA-256 of goal frame)
        gkey = hashlib.sha256(goal_t.numpy().tobytes()).digest()
        if gkey not in self._goal_cache:
            self._goal_cache[gkey] = self._encode_npu(goal_t)
        z_goal = self._goal_cache[gkey]
        z_obs = self._encode_npu(obs_t)

        emb_hist = [z_obs]  # each [1, 192]
        act_hist = [prev_t[0].numpy().astype(np.float32)]  # each [1, 10]
        plan_blocks = []
        for step in range(horizon):
            z_cur = emb_hist[-1]
            prev_a = act_hist[-1]
            act = self._actor_step(z_cur, z_goal, prev_a)  # [1, 10]
            plan_blocks.append(act[0])
            if step + 1 < horizon:
                act_ctx = list(act_hist)
                act_ctx[-1] = act
                z_next = self._predict_step(emb_hist, act_ctx)
                emb_hist.append(z_next)
                act_hist[-1] = act
                act_hist.append(act)
        return np.stack(plan_blocks, axis=0)


def compare_first_actions(ref_res: Dict, dev_res: Dict) -> Dict[str, Any]:
    ref_a = np.array([e["first_block_pred_raw"] for e in ref_res["episodes"]], dtype=np.float32)
    dev_a = np.array([e["first_block_pred_raw"] for e in dev_res["episodes"]], dtype=np.float32)
    return compute_numeric_metrics(dev_a, ref_a)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["sadl", "intact_jepa"], default="sadl")
    ap.add_argument("--mode", choices=["cm1", "cm0"], default="cm1", help="encoder mode: cm1=A16W8, cm0=A8W8")
    ap.add_argument("--actor-mode", choices=["cm1", "cm0"], default=None, help="actor mode override")
    ap.add_argument("--pred-mode", choices=["cm1", "cm0"], default=None, help="predictor mode override")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--receding-horizon", type=int, default=5)
    ap.add_argument("--patch-encoder", action="store_true")
    ap.add_argument("--vit-only", action="store_true", help="Use ViT-only NPU OM + FP32 CPU projector")
    ap.add_argument("--include-full-npu", action="store_true")
    args = ap.parse_args()

    ensure_hot_container()
    ckpt_root = ROOT / "checkpoints"
    action_stats = json.loads((ckpt_root / "sadl_tworoom/action_stats.json").read_text())
    sim = TwoRoomSim()
    episodes = sim.generate_reachable_episodes(num_episodes=args.episodes, seed=42)

    if args.family == "sadl":
        pt_model, _ = load_sadl_shared_jepa(ckpt_root / "sadl_tworoom")
        enc_name = "sadl_encoder_patch" if args.patch_encoder else "sadl_encoder"
        act_name = "sadl_actor"
        pred_name = "sadl_predictor"
    else:
        pt_model = load_intact_jepa_e1(
            ckpt_root / "intact_jepa_e1/checkpoints/intact_goal_tworoom_s3072_p77_v1/weights_epoch_1.pt",
            action_dim=10,
        )
        if args.vit_only:
            enc_name = "intact_jepa_vit_only"
        else:
            enc_name = "intact_jepa_encoder_patch" if args.patch_encoder else "intact_jepa_encoder"
        act_name = "intact_jepa_actor"
        pred_name = "intact_jepa_predictor"

    act_mode = args.actor_mode or args.mode
    pred_mode = args.pred_mode or args.mode
    enc_om = f"artifacts/om/{enc_name}_{args.mode}.om"
    act_om = f"artifacts/om/{act_name}_{act_mode}.om"
    pred_om = f"artifacts/om/{pred_name}_{pred_mode}.om"

    print(
        f"=== Closed-Loop TwoRoom-v1 Eval | family={args.family} | mode={args.mode} "
        f"| episodes={len(episodes)} (seed=42 held-out) | H={args.horizon}/RH={args.receding_horizon} ==="
    )

    # 1. PyTorch FP32 baseline
    t0 = time.perf_counter()
    res_fp32 = evaluate_policy_closed_loop(
        sim,
        episodes,
        action_stats,
        lambda o, g, p, h: pt_model.direct_plan(o, g, p, horizon=h)[0][0].numpy(),
        horizon=args.horizon,
        receding_horizon=args.receding_horizon,
    )
    print(
        f"[1. PyTorch FP32]   SR={res_fp32['success_rate_pct']:5.1f}% "
        f"({res_fp32['successes']}/{res_fp32['num_episodes']}) | "
        f"cross={res_fp32['cross_room_sr_pct']:5.1f}% same={res_fp32['same_room_sr_pct']:5.1f}% | "
        f"mean_dist={res_fp32['mean_final_dist']:.2f}px ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )

    # 2. Hybrid Hi3403 (NPU encoder.om + A55 CPU FP32 actor/predictor)
    t0 = time.perf_counter()
    pol_hyb = LibInstSimPolicy(
        pt_model,
        encoder_om_rel=enc_om,
        actor_om_rel=None,
        predictor_om_rel=None,
        patch_input=args.patch_encoder,
        vit_only_cpu_proj=args.vit_only,
        work_dir=ROOT / f"artifacts/closed_loop_tmp/{args.family}_{args.mode}_{'vitonly_' if args.vit_only else ''}hybrid",
    )
    res_hyb = evaluate_policy_closed_loop(
        sim,
        episodes,
        action_stats,
        pol_hyb.plan,
        horizon=args.horizon,
        receding_horizon=args.receding_horizon,
    )
    act_cmp_hyb = compare_first_actions(res_fp32, res_hyb)
    print(
        f"[2. Hybrid NPU+CPU] SR={res_hyb['success_rate_pct']:5.1f}% "
        f"({res_hyb['successes']}/{res_hyb['num_episodes']}) | "
        f"cross={res_hyb['cross_room_sr_pct']:5.1f}% same={res_hyb['same_room_sr_pct']:5.1f}% | "
        f"mean_dist={res_hyb['mean_final_dist']:.2f}px | "
        f"step0_act cos={act_cmp_hyb['cosine']:.5f} rmse={act_cmp_hyb['rmse']:.4f} "
        f"(enc_calls={pol_hyb.enc_calls}, {time.perf_counter()-t0:.1f}s)",
        flush=True,
    )

    out: Dict[str, Any] = {
        "schema": "intact_zero.tworoom_closed_loop_hi3403_sim.v1",
        "family": args.family,
        "compile_mode": args.mode,
        "horizon": args.horizon,
        "receding_horizon": args.receding_horizon,
        "episodes_seed": 42,
        "calib_seed": 100,
        "encoder_om": enc_om,
        "fp32": res_fp32,
        "hybrid_npu_encoder_cpu_actor": {
            "eval": res_hyb,
            "first_action_vs_fp32": act_cmp_hyb,
            "npu_enc_calls": pol_hyb.enc_calls,
        },
    }

    # 3. Full Hi3403 NPU (encoder.om + actor.om + predictor.om)
    if args.include_full_npu and (ROOT / act_om).exists() and (ROOT / pred_om).exists():
        t0 = time.perf_counter()
        pol_full = LibInstSimPolicy(
            pt_model,
            encoder_om_rel=enc_om,
            actor_om_rel=act_om,
            predictor_om_rel=pred_om if args.horizon > 1 else None,
            patch_input=args.patch_encoder,
            vit_only_cpu_proj=args.vit_only,
            work_dir=ROOT / f"artifacts/closed_loop_tmp/{args.family}_{args.mode}_{'vitonly_' if args.vit_only else ''}full",
        )
        res_full = evaluate_policy_closed_loop(
            sim,
            episodes,
            action_stats,
            pol_full.plan,
            horizon=args.horizon,
            receding_horizon=args.receding_horizon,
        )
        act_cmp_full = compare_first_actions(res_fp32, res_full)
        print(
            f"[3. Full Hi3403 NPU] SR={res_full['success_rate_pct']:5.1f}% "
            f"({res_full['successes']}/{res_full['num_episodes']}) | "
            f"cross={res_full['cross_room_sr_pct']:5.1f}% same={res_full['same_room_sr_pct']:5.1f}% | "
            f"mean_dist={res_full['mean_final_dist']:.2f}px | "
            f"step0_act cos={act_cmp_full['cosine']:.5f} rmse={act_cmp_full['rmse']:.4f} "
            f"(calls={pol_full.enc_calls}/{pol_full.act_calls}/{pol_full.pred_calls}, {time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
        out["full_npu"] = {
            "eval": res_full,
            "first_action_vs_fp32": act_cmp_full,
            "npu_calls": {
                "encoder": pol_full.enc_calls,
                "actor": pol_full.act_calls,
                "predictor": pol_full.pred_calls,
            },
        }

    suffix = "_vitonly" if args.vit_only else ""
    out_path = ROOT / f"artifacts/closed_loop_{args.family}_{args.mode}{suffix}_h{args.horizon}.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
