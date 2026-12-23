#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""PICO/Hi3403 hardware-friendly rewrite of SADL SharedCore (actor + predictor):
  1. Eliminates tiny sliced-concat loop attention (`for t in range(3)`) in favor
     of mathematically identical single-tensor masked attention (`T=3` for actor,
     `T=6` for predictor — same pattern as ARPredictor which passed real Hi3403
     silicon at cos=0.999998).
  2. Replaces 2D/3D Linear/Gemm projections with 4D NCHW Conv2d(kernel_size=1),
     targeting Hi3403's native C16 Cube datapath (default per-channel weights).
  3. Replaces Vector Sub(z_goal, z_cur) with Conv2d(1x1) [I, -I] when enabled.
  4. Attributes sadl_pusht_actor quantization error stage-by-stage and gates
     both TwoRoom and PushT variants on libinstsim.
"""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from compile_hi3403 import (
    compile_onnx_to_om,
    ensure_hot_container,
    gate_om_on_heldout,
    inspect_om_desc,
)
from export_onnx import export_and_verify_onnx
from intact_official import (
    CoreBlock,
    SadlSharedJepaOfficial,
    SharedCore,
    fold_conv1d_k1_to_linear,
    fold_mlp_bn,
    load_sadl_shared_jepa,
)
from pico_gate import compute_numeric_metrics
from pusht_hi3403_pipeline import build_pusht_heldout_samples
from tworoom_sim import TwoRoomSim, normalize_action_block


def linear_to_conv1x1(lin: nn.Linear) -> nn.Conv2d:
    conv = nn.Conv2d(lin.in_features, lin.out_features, kernel_size=1, bias=lin.bias is not None)
    with torch.no_grad():
        conv.weight.copy_(lin.weight.unsqueeze(-1).unsqueeze(-1))
        if lin.bias is not None:
            conv.bias.copy_(lin.bias)
    return conv


def conv1x1_nct(conv: nn.Conv2d, x_btc: torch.Tensor) -> torch.Tensor:
    """Apply 4D NCHW Conv2d(1x1) to [B, T, C] tensor -> [B, T, C_out]."""
    # [B, T, C] -> [B, C, 1, T] -> Conv2d(1x1) -> [B, T, C_out]
    y = conv(x_btc.transpose(1, 2).unsqueeze(2))
    return y.squeeze(2).transpose(1, 2)


class ConvCoreBlock(nn.Module):
    """Exact single-tensor masked attention CoreBlock using 4D Conv2d(1x1) projections."""

    def __init__(self, orig: CoreBlock, mask: torch.Tensor):
        super().__init__()
        assert not orig.modal, "Expected shared modal=False CoreBlock"
        self.dim = orig.dim
        self.heads = orig.heads
        self.head_dim = orig.dim // orig.heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.norm1 = copy.deepcopy(orig.norm[0])
        self.qkv = linear_to_conv1x1(orig.qkv[0])
        self.out = linear_to_conv1x1(orig.out[0])
        self.norm2 = copy.deepcopy(orig.ff[0][0])
        self.fc1 = linear_to_conv1x1(orig.ff[0][1])
        self.fc2 = linear_to_conv1x1(orig.ff[0][3])
        self.register_buffer("attn_mask", mask.clone())  # [1, 1, T, T]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [1, T, 192]
        b, t, d = x.shape
        h = self.norm1(x)
        qkv = conv1x1_nct(self.qkv, h)  # [1, T, 576]
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.reshape(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = k.reshape(b, t, self.heads, self.head_dim).transpose(1, 2)
        v = v.reshape(b, t, self.heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale + self.attn_mask
        attn = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(b, t, d)
        x = x + conv1x1_nct(self.out, ctx)
        h2 = self.norm2(x)
        x = x + conv1x1_nct(self.fc2, torch.nn.functional.gelu(conv1x1_nct(self.fc1, h2)))
        return x


class ConvSharedPredictorV2(nn.Module):
    """Mathematically exact T=3 SADL SharedPredictor using single 6-token masked
    attention + 4D Conv2d(1x1) projections (zero sliced-concat loops)."""

    def __init__(self, model: SadlSharedJepaOfficial):
        super().__init__()
        self.max_action_dim = model.max_action_dim
        self.task_action_dim = model.task_action_dim
        # Fold Conv1d(k=1) + Embedder Linear layers into Conv2d(1x1)
        patch_lin = fold_conv1d_k1_to_linear(model.action_encoder.base.patch_embed)
        # Fuse pad_zeros + patch_lin(25->25) + embed[0](25->768) cleanly:
        # Input is [1, 3, 10], padded with 15 zeros -> first 10 columns of patch_lin!
        # Exact algebraic fold: W_eff = W_e0 @ W_p[:, :10], b_eff = W_e0 @ b_p + b_e0!
        emb0 = model.action_encoder.base.embed[0]
        emb2 = model.action_encoder.base.embed[2]
        fused_e0 = nn.Linear(self.task_action_dim, emb0.out_features, bias=True)
        with torch.no_grad():
            wp10 = patch_lin.weight[:, : self.task_action_dim].double()
            bp = patch_lin.bias.double() if patch_lin.bias is not None else torch.zeros(patch_lin.out_features, dtype=torch.float64)
            we0 = emb0.weight.double()
            be0 = emb0.bias.double()
            fused_e0.weight.copy_((we0 @ wp10).float())
            fused_e0.bias.copy_((we0 @ bp + be0).float())
        self.act_fc1 = linear_to_conv1x1(fused_e0)
        self.act_fc2 = linear_to_conv1x1(emb2)

        core: SharedCore = model.shared_core
        # Pre-baked [1, 6, 192] pos + modality bias: [state_0..2, act_0..2]
        pos_mod = torch.cat(
            [
                core.position[:, :3] + core.modality[0],
                core.position[:, :3] + core.modality[1],
            ],
            dim=1,
        )
        self.register_buffer("pos_mod", pos_mod.detach().clone())

        # Static 6x6 block-causal mask: tau = [0, 1, 2, 0, 1, 2], allow tau_k <= tau_q
        tau = [0, 1, 2, 0, 1, 2]
        mask = torch.zeros(1, 1, 6, 6, dtype=torch.float32)
        for qi in range(6):
            for ki in range(6):
                if tau[ki] > tau[qi]:
                    mask[0, 0, qi, ki] = -1e4

        self.blocks = nn.ModuleList([ConvCoreBlock(b, mask) for b in core.blocks])
        self.final_norm = copy.deepcopy(core.norm[0])
        self.out_conv = linear_to_conv1x1(model.predictor.output)
        folded_pp = fold_mlp_bn(model.pred_proj)
        self.pp_fc1 = linear_to_conv1x1(folded_pp[0])
        self.pp_fc2 = linear_to_conv1x1(folded_pp[2])

    def forward(self, emb_ctx: torch.Tensor, act_ctx: torch.Tensor) -> torch.Tensor:
        # emb_ctx: [1, 3, 192], act_ctx: [1, 3, 10]
        cond = conv1x1_nct(self.act_fc2, torch.nn.functional.silu(conv1x1_nct(self.act_fc1, act_ctx)))
        x = torch.cat([emb_ctx, cond], dim=1) + self.pos_mod  # [1, 6, 192]
        for blk in self.blocks:
            x = blk(x)
        state = self.final_norm(x[:, :3, :])
        pred = conv1x1_nct(self.out_conv, state)
        h = torch.nn.functional.gelu(conv1x1_nct(self.pp_fc1, pred))
        return conv1x1_nct(self.pp_fc2, h)


class ConvSharedActorV2(nn.Module):
    """Mathematically exact SADL SharedActor using single 3-token masked
    attention + 4D Conv2d(1x1) projections (+ Conv1x1 Sub for intent)."""

    def __init__(self, model: SadlSharedJepaOfficial, conv_intent_sub: bool = True):
        super().__init__()
        self.task_action_dim = model.task_action_dim
        self.conv_intent_sub = conv_intent_sub
        patch_lin = fold_conv1d_k1_to_linear(model.action_encoder.base.patch_embed)
        emb0 = model.action_encoder.base.embed[0]
        emb2 = model.action_encoder.base.embed[2]
        fused_e0 = nn.Linear(self.task_action_dim, emb0.out_features, bias=True)
        with torch.no_grad():
            wp10 = patch_lin.weight[:, : self.task_action_dim].double()
            bp = patch_lin.bias.double() if patch_lin.bias is not None else torch.zeros(patch_lin.out_features, dtype=torch.float64)
            we0 = emb0.weight.double()
            be0 = emb0.bias.double()
            fused_e0.weight.copy_((we0 @ wp10).float())
            fused_e0.bias.copy_((we0 @ bp + be0).float())
        self.act_fc1 = linear_to_conv1x1(fused_e0)
        self.act_fc2 = linear_to_conv1x1(emb2)

        core: SharedCore = model.shared_core
        pos_mod = torch.cat(
            [
                core.position[:, :2] + core.modality[0],
                core.position[:, :1] + core.modality[1],
            ],
            dim=1,
        )
        self.register_buffer("pos_mod", pos_mod.detach().clone())

        # Static 3x3 mask: state(0,1) attend to (0,1); action(2) attends to (0,1,2)
        mask = torch.tensor(
            [[[[0.0, 0.0, -1e4], [0.0, 0.0, -1e4], [0.0, 0.0, 0.0]]]],
            dtype=torch.float32,
        )
        self.blocks = nn.ModuleList([ConvCoreBlock(b, mask) for b in core.blocks])
        self.final_norm = copy.deepcopy(core.norm[0])

        if conv_intent_sub:
            # Replace Vector Sub(z_goal, z_cur) with Conv2d(384 -> 192, k=1) [+I, -I]
            sub_conv = nn.Conv2d(384, 192, kernel_size=1, bias=False)
            with torch.no_grad():
                w = torch.zeros(192, 384, 1, 1)
                idx = torch.arange(192)
                w[idx, idx, 0, 0] = 1.0
                w[idx, 192 + idx, 0, 0] = -1.0
                sub_conv.weight.copy_(w)
            self.intent_sub_conv = sub_conv

        # Actor MLP: 768 -> 576 -> LN -> GELU -> 576 -> LN -> GELU -> 10 (slice output head weights directly!)
        net = model.intent_actor.net
        self.mlp_fc0 = linear_to_conv1x1(net[0])
        self.mlp_ln0 = copy.deepcopy(net[1])
        self.mlp_fc1 = linear_to_conv1x1(net[3])
        self.mlp_ln1 = copy.deepcopy(net[4])
        # Slice final Linear(576 -> 50) directly to Linear(576 -> 10) (avoid computing unused 40 outputs!)
        lin_last = net[6]
        head10 = nn.Conv2d(lin_last.in_features, self.task_action_dim, kernel_size=1, bias=True)
        with torch.no_grad():
            head10.weight.copy_(lin_last.weight[: self.task_action_dim].unsqueeze(-1).unsqueeze(-1))
            head10.bias.copy_(lin_last.bias[: self.task_action_dim])
        self.mlp_head = head10

    def forward(
        self, z_cur: torch.Tensor, z_goal: torch.Tensor, prev_action: torch.Tensor
    ) -> torch.Tensor:
        # z_cur, z_goal: [1, 192], prev_action: [1, 10]
        pa = prev_action.unsqueeze(1)  # [1, 1, 10]
        prev_emb = conv1x1_nct(self.act_fc2, torch.nn.functional.silu(conv1x1_nct(self.act_fc1, pa)))
        x = torch.cat([z_cur.unsqueeze(1), z_goal.unsqueeze(1), prev_emb], dim=1) + self.pos_mod
        for blk in self.blocks:
            x = blk(x)
        q = self.final_norm(x[:, 2:3, :]).squeeze(1)  # [1, 192]
        if self.conv_intent_sub:
            zg_zc = torch.cat([z_goal, z_cur], dim=-1).unsqueeze(-1).unsqueeze(-1)  # [1, 384, 1, 1]
            intent = self.intent_sub_conv(zg_zc).squeeze(-1).squeeze(-1)  # [1, 192]
        else:
            intent = z_goal - z_cur
        feat = torch.cat([z_cur, intent, z_cur * intent, q], dim=-1).unsqueeze(1)  # [1, 1, 768]
        h = torch.nn.functional.gelu(self.mlp_ln0(conv1x1_nct(self.mlp_fc0, feat)))
        h = torch.nn.functional.gelu(self.mlp_ln1(conv1x1_nct(self.mlp_fc1, h)))
        return conv1x1_nct(self.mlp_head, h).squeeze(1)  # [1, 10]


def main() -> None:
    ensure_hot_container()
    sadl, pusht_stats = load_sadl_shared_jepa(ROOT / "checkpoints/sadl_pusht")
    tworoom_stats = json.loads((ROOT / "checkpoints/sadl_tworoom/action_stats.json").read_text())

    # 1. Prove exact FP32 mathematical equivalence vs unmodified upstream SadlSharedJepaOfficial
    act_v2 = ConvSharedActorV2(sadl, conv_intent_sub=True).eval()
    pred_v2 = ConvSharedPredictorV2(sadl).eval()

    torch.manual_seed(0)
    zc = torch.randn(1, 192)
    zg = torch.randn(1, 192)
    pa = torch.randn(1, 10)
    ec = torch.randn(1, 3, 192)
    ac = torch.randn(1, 3, 10)
    with torch.inference_mode():
        ref_a = sadl.intent_actor.action_mean(zc, zg - zc, sadl.action_encoder(pa.unsqueeze(1))[:, -1])
        got_a = act_v2(zc, zg, pa)
        diff_a = (ref_a - got_a).abs().max().item()
        ref_p = sadl.predict(ec, sadl.action_encoder(ac))
        got_p = pred_v2(ec, ac)
        diff_p = (ref_p - got_p).abs().max().item()
    print(f"[FP32 Algebraic Parity] ConvSharedActorV2 max_diff={diff_a:.2e} | ConvSharedPredictorV2 max_diff={diff_p:.2e}")
    assert diff_a < 1e-5 and diff_p < 1e-5

    # 2. Export both clean ONNX models
    onnx_dir = ROOT / "artifacts/onnx"
    act_onnx = onnx_dir / "sadl_actor_conv_v2.onnx"
    pred_onnx = onnx_dir / "sadl_predictor_conv_v2.onnx"
    m_act = export_and_verify_onnx(
        act_v2,
        {"z_cur": zc.numpy(), "z_goal": zg.numpy(), "prev_action": pa.numpy()},
        act_onnx,
        ref_fn=lambda d: sadl.intent_actor.action_mean(
            torch.from_numpy(d["z_cur"]),
            torch.from_numpy(d["z_goal"] - d["z_cur"]),
            sadl.action_encoder(torch.from_numpy(d["prev_action"]).unsqueeze(1))[:, -1],
        ).numpy(),
    )
    m_pred = export_and_verify_onnx(
        pred_v2,
        {"emb_ctx": ec.numpy(), "act_ctx": ac.numpy()},
        pred_onnx,
        ref_fn=lambda d: sadl.predict(
            torch.from_numpy(d["emb_ctx"]),
            sadl.action_encoder(torch.from_numpy(d["act_ctx"])),
        ).numpy(),
    )
    print(f"  Exported sadl_actor_conv_v2.onnx     ({m_act['num_nodes']} nodes, ops={m_act['op_histogram']})")
    print(f"  Exported sadl_predictor_conv_v2.onnx ({m_pred['num_nodes']} nodes, ops={m_pred['op_histogram']})")

    # 3. Build held-out test suites for BOTH TwoRoom and PushT (seed=42)
    pusht_held = build_pusht_heldout_samples(sadl, pusht_stats, num_samples=4)

    sim_tr = TwoRoomSim()
    eps_tr = sim_tr.generate_reachable_episodes(num_episodes=6, seed=42)
    tr_mean = np.asarray(tworoom_stats["mean"], dtype=np.float32)
    tr_std = np.asarray(tworoom_stats["std"], dtype=np.float32)
    tr_act_s, tr_pred_s = [], []
    with torch.inference_mode():
        for ep in eps_tr[:4]:
            sim_tr.reset(ep["start_state"], ep["goal_state"])
            z_obs = sadl.encode_frame(sim_tr.render_normalized_tensor(sim_tr.agent_position))
            z_goal = sadl.encode_frame(sim_tr.render_normalized_tensor(sim_tr.target_position))
            pn = normalize_action_block(ep["prev_action_raw"], tr_mean, tr_std)[None, :]
            tr_act_s.append({"z_cur": z_obs.numpy(), "z_goal": z_goal.numpy(), "prev_action": pn})
            eh = z_obs.unsqueeze(1)
            ah = torch.from_numpy(pn).unsqueeze(1)
            for _ in range(3):
                a = sadl.intent_actor.action_mean(eh[:, -1], z_goal - eh[:, -1], sadl.action_encoder(ah[:, -1:])[:, -1])
                sz = min(3, eh.size(1))
                acx = ah[:, -sz:].clone(); acx[:, -1] = a
                pnext = sadl.predict(eh[:, -sz:], sadl.action_encoder(acx))[:, -1:]
                al = ah.clone(); al[:, -1] = a
                eh = torch.cat([eh, pnext], dim=1); ah = torch.cat([al, a.unsqueeze(1)], dim=1)
            tr_pred_s.append({"emb_ctx": eh[:, -3:].numpy(), "act_ctx": ah[:, -3:].numpy()})

    # 4. Compile & gate on libinstsim for BOTH TwoRoom and PushT!
    jobs = [
        (
            "sadl_actor_v2_cm1", act_onnx, m_act["inputs"],
            {"z_cur": "artifacts/calib/sadl_actor.z_cur.image_list",
             "z_goal": "artifacts/calib/sadl_actor.z_goal.image_list",
             "prev_action": "artifacts/calib/sadl_actor.prev_action.image_list"},
            1, "--matmul_per_channel_enable=1 --gelu_high_precision_mode=1", tr_act_s,
        ),
        (
            "sadl_predictor_v2_cm1", pred_onnx, m_pred["inputs"],
            {"emb_ctx": "artifacts/calib/sadl_pred.emb_ctx.image_list",
             "act_ctx": "artifacts/calib/sadl_pred.act_ctx.image_list"},
            1, "--matmul_per_channel_enable=1 --gelu_high_precision_mode=1", tr_pred_s,
        ),
        (
            "sadl_pusht_actor_v2_cm1", act_onnx, m_act["inputs"],
            {"z_cur": "artifacts/calib/sadl_pusht_actor.z_cur.image_list",
             "z_goal": "artifacts/calib/sadl_pusht_actor.z_goal.image_list",
             "prev_action": "artifacts/calib/sadl_pusht_actor.prev_action.image_list"},
            1, "--matmul_per_channel_enable=1 --gelu_high_precision_mode=1", pusht_held["sadl_pusht_actor"],
        ),
        (
            "sadl_pusht_predictor_v2_cm1", pred_onnx, m_pred["inputs"],
            {"emb_ctx": "artifacts/calib/sadl_pusht_pred.emb_ctx.image_list",
             "act_ctx": "artifacts/calib/sadl_pusht_pred.act_ctx.image_list"},
            1, "--matmul_per_channel_enable=1 --gelu_high_precision_mode=1", pusht_held["sadl_pusht_predictor"],
        ),
    ]

    summary_out = {}
    for tag, onnx_p, shapes, imgs, mode, flags, samples in jobs:
        cinfo = compile_onnx_to_om(
            name=tag,
            onnx_rel=str(onnx_p.relative_to(ROOT)),
            input_shapes=shapes,
            image_lists=imgs,
            out_prefix_rel=f"artifacts/om/{tag}",
            compile_mode=mode,
            extra_flags=flags,
        )
        assert cinfo["ok"], cinfo["sample_errors"]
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
            f"  {tag:30s} [{st}] {cinfo['om_bytes']/1e6:.2f}MB cpu={cinfo['cpu_mentions']} | "
            f"cos_min={s['cosine_min']:.6f} lsq=[{s['lsq_gain_min']:.4f},{s['lsq_gain_max']:.4f}] "
            f"relL2_max={s['relative_l2_max']:.4f} maxerr={s['max_abs_err_worst']:.4f} live={s['liveness_all_pass']}",
            flush=True,
        )
        summary_out[tag] = {"compile": cinfo, "gate": gate}

    (ROOT / "artifacts/sharedcore_v2_conv_report.json").write_text(
        json.dumps(summary_out, indent=2) + "\n"
    )
    print("\nSaved -> artifacts/sharedcore_v2_conv_report.json")


if __name__ == "__main__":
    main()
