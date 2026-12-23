#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Export clean, static-shape, BN-folded, Hi3403/SS928 ATC-friendly ONNX models
and real in-distribution ATC IFMR calibration image_lists for:
  1. Official zju3dv/INTACT-JEPA E1 TwoRoom (~20.95M real weights)
  2. Official zju3dv/SADL SharedJEPA (~8.99M real weights)
  3. Reconstructed ~18.49M 3-view INTACT-Zero (real INTACT-JEPA ViT weights +
     3-camera AgileX Piper 14-DoF x 5-step chunk)

Every exported ONNX is verified against unmodified PyTorch FP32 via ONNXRuntime
(cosine, lsq_gain, norm_ratio, relL2, max_abs_err) before writing manifest.
"""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from intact_official import (
    IntactJepaOfficial,
    SadlSharedJepaOfficial,
    fold_conv1d_k1_to_linear,
    fold_mlp_bn,
    load_intact_jepa_e1,
    load_sadl_shared_jepa,
)
from intact_zero_18m import (
    IntactZero18M,
    build_intact_zero_18m,
    load_3view_poster_tensors,
)
from pico_gate import compute_numeric_metrics
from tworoom_sim import TwoRoomSim, normalize_action_block


# ---------------------------------------------------------------------------
# ATC-friendly static ViT-Tiny/14 (exact match to HF ViTModel, zero dynamic ops)
# ---------------------------------------------------------------------------

class StaticViTBlock(nn.Module):
    def __init__(self, hf_layer: nn.Module, num_heads: int = 3, cls_only: bool = False):
        super().__init__()
        self.num_heads = num_heads
        self.cls_only = cls_only
        self.layernorm_before = copy.deepcopy(hf_layer.layernorm_before)
        self.q_proj = copy.deepcopy(hf_layer.attention.q_proj)
        self.k_proj = copy.deepcopy(hf_layer.attention.k_proj)
        self.v_proj = copy.deepcopy(hf_layer.attention.v_proj)
        self.o_proj = copy.deepcopy(hf_layer.attention.o_proj)
        self.layernorm_after = copy.deepcopy(hf_layer.layernorm_after)
        self.fc1 = copy.deepcopy(hf_layer.mlp.fc1)
        self.fc2 = copy.deepcopy(hf_layer.mlp.fc2)
        self.dim = self.q_proj.in_features
        self.head_dim = self.dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, S, D]
        b, s, d = x.shape
        h = self.layernorm_before(x)
        k = self.k_proj(h).reshape(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).reshape(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        if self.cls_only:
            # Last ViT layer: only CLS token [:, :1] is consumed by projector!
            h_q = h[:, :1, :]
            q = self.q_proj(h_q).reshape(b, 1, self.num_heads, self.head_dim).transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            attn = torch.softmax(scores, dim=-1)
            ctx = torch.matmul(attn, v).transpose(1, 2).reshape(b, 1, d)
            cls_x = x[:, :1, :] + self.o_proj(ctx)
            cls_h = self.layernorm_after(cls_x)
            cls_x = cls_x + self.fc2(torch.nn.functional.gelu(self.fc1(cls_h)))
            return cls_x
        q = self.q_proj(h).reshape(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(b, s, d)
        x = x + self.o_proj(ctx)
        h2 = self.layernorm_after(x)
        x = x + self.fc2(torch.nn.functional.gelu(self.fc1(h2)))
        return x


class StaticViTEncoder(nn.Module):
    """Static-shape ViT-Tiny/14 encoder returning CLS token [B, 192].

    patch_mode:
      - 'conv':  input pixels [B, 3, 224, 224] -> Conv2d(k=14, s=14)
      - 'gemm':  input pre-patchified patches [B, 256, 588] -> Linear(588, 192)
                 (zero-Conv2d fallback for NPU compilers with kernel_size limits)
    """

    def __init__(
        self,
        hf_vit: nn.Module,
        batch_size: int = 1,
        patch_mode: str = "conv",
        last_layer_cls_only: bool = True,
    ):
        super().__init__()
        self.batch_size = batch_size
        self.patch_mode = patch_mode
        proj = hf_vit.embeddings.patch_embeddings.projection
        if patch_mode == "conv":
            self.patch_conv = copy.deepcopy(proj)
        elif patch_mode == "gemm":
            self.patch_linear = nn.Linear(3 * 14 * 14, proj.out_channels, bias=True)
            with torch.no_grad():
                self.patch_linear.weight.copy_(proj.weight.reshape(proj.out_channels, -1))
                self.patch_linear.bias.copy_(proj.bias)
        else:
            raise ValueError(patch_mode)

        # Pre-broadcast cls_token and pos_embed to fixed batch_size so ONNX has zero Expand ops
        cls_b = hf_vit.embeddings.cls_token.detach().clone().repeat(batch_size, 1, 1)
        pos_b = hf_vit.embeddings.position_embeddings.detach().clone()
        self.register_buffer("cls_token_b", cls_b)
        self.register_buffer("pos_embed", pos_b)

        n_layers = len(hf_vit.layers)
        self.blocks = nn.ModuleList(
            [
                StaticViTBlock(
                    hf_vit.layers[i],
                    num_heads=3,
                    cls_only=(last_layer_cls_only and i == n_layers - 1),
                )
                for i in range(n_layers)
            ]
        )
        self.layernorm = copy.deepcopy(hf_vit.layernorm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.patch_mode == "conv":
            # [B, 3, 224, 224] -> [B, 192, 16, 16] -> [B, 256, 192]
            tok = self.patch_conv(x).reshape(self.batch_size, 192, 256).transpose(1, 2)
        else:
            # [B, 256, 588] -> [B, 256, 192]
            tok = self.patch_linear(x)
        seq = torch.cat([self.cls_token_b, tok], dim=1) + self.pos_embed
        for blk in self.blocks:
            seq = blk(seq)
        cls_out = self.layernorm(seq.reshape(self.batch_size, 192))
        return cls_out


def patchify_nchw(pixels: np.ndarray, patch_size: int = 14) -> np.ndarray:
    """Exact algebraic equivalent of Conv2d(k=14, s=14) patch extraction:
    [B, 3, 224, 224] -> [B, 256, 588]."""
    b, c, h, w = pixels.shape
    gh, gw = h // patch_size, w // patch_size
    x = pixels.reshape(b, c, gh, patch_size, gw, patch_size)
    x = x.transpose(0, 2, 4, 1, 3, 5)
    return np.ascontiguousarray(x.reshape(b, gh * gw, c * patch_size * patch_size), dtype=np.float32)


# ---------------------------------------------------------------------------
# Subgraph Wrappers (BN-folded, Conv1d(k=1)-folded, pure static ops)
# ---------------------------------------------------------------------------

class OfficialEncoderSubgraph(nn.Module):
    def __init__(self, hf_vit: nn.Module, projector_mlp: nn.Module, patch_mode: str = "conv"):
        super().__init__()
        self.vit = StaticViTEncoder(hf_vit, batch_size=1, patch_mode=patch_mode, last_layer_cls_only=True)
        self.proj = fold_mlp_bn(projector_mlp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.vit(x))


class IntactJepaActorSubgraph(nn.Module):
    """(z_cur [1,192], z_goal [1,192], prev_action [1,10]) -> action_mean [1,10]."""

    def __init__(self, model: IntactJepaOfficial):
        super().__init__()
        self.patch_lin = fold_conv1d_k1_to_linear(model.action_encoder.patch_embed)
        self.act_embed = copy.deepcopy(model.action_encoder.embed)
        self.actor_net = copy.deepcopy(model.intent_actor.net)
        self.action_dim = model.action_dim

    def forward(
        self, z_cur: torch.Tensor, z_goal: torch.Tensor, prev_action: torch.Tensor
    ) -> torch.Tensor:
        intent = z_goal - z_cur
        prev_emb = self.act_embed(self.patch_lin(prev_action))
        feat = torch.cat([z_cur, intent, z_cur * intent, prev_emb], dim=-1)
        params = self.actor_net(feat)
        return params[:, : self.action_dim]


class IntactJepaPredictorSubgraph(nn.Module):
    """Static T=3 causal predictor: (emb_ctx [1,3,192], act_ctx [1,3,10]) -> pred [1,3,192]."""

    def __init__(self, model: IntactJepaOfficial):
        super().__init__()
        self.patch_lin = fold_conv1d_k1_to_linear(model.action_encoder.patch_embed)
        self.act_embed = copy.deepcopy(model.action_encoder.embed)
        self.predictor = copy.deepcopy(model.predictor)
        self.pred_proj = fold_mlp_bn(model.pred_proj)

    def forward(self, emb_ctx: torch.Tensor, act_ctx: torch.Tensor) -> torch.Tensor:
        cond = self.act_embed(self.patch_lin(act_ctx))
        pred = self.predictor(emb_ctx, cond)
        return self.pred_proj(pred.reshape(3, 192)).reshape(1, 3, 192)


class SadlActorSubgraph(nn.Module):
    """(z_cur [1,192], z_goal [1,192], prev_action [1,10]) -> action_mean [1,10]."""

    def __init__(self, model: SadlSharedJepaOfficial):
        super().__init__()
        self.task_action_dim = model.task_action_dim
        self.max_action_dim = model.max_action_dim
        self.patch_lin = fold_conv1d_k1_to_linear(model.action_encoder.base.patch_embed)
        self.act_embed = copy.deepcopy(model.action_encoder.base.embed)
        self.core = copy.deepcopy(model.shared_core)
        self.actor_net = copy.deepcopy(model.intent_actor.net)
        self.register_buffer(
            "pad_zeros", torch.zeros(1, self.max_action_dim - self.task_action_dim)
        )

    def forward(
        self, z_cur: torch.Tensor, z_goal: torch.Tensor, prev_action: torch.Tensor
    ) -> torch.Tensor:
        intent = z_goal - z_cur
        padded = torch.cat([prev_action, self.pad_zeros], dim=-1)
        prev_emb = self.act_embed(self.patch_lin(padded))
        state = torch.stack([z_cur, z_goal], dim=1)  # [1, 2, 192]
        _, query = self.core(state, prev_emb.unsqueeze(1), actor=True)
        feat = torch.cat([z_cur, intent, z_cur * intent, query[:, 0, :]], dim=-1)
        params = self.actor_net(feat)
        return params[:, : self.task_action_dim]


class SadlPredictorSubgraph(nn.Module):
    """Static T=3 block-causal predictor: (emb_ctx [1,3,192], act_ctx [1,3,10]) -> pred [1,3,192]."""

    def __init__(self, model: SadlSharedJepaOfficial):
        super().__init__()
        self.task_action_dim = model.task_action_dim
        self.max_action_dim = model.max_action_dim
        self.patch_lin = fold_conv1d_k1_to_linear(model.action_encoder.base.patch_embed)
        self.act_embed = copy.deepcopy(model.action_encoder.base.embed)
        self.core = copy.deepcopy(model.shared_core)
        self.out_lin = copy.deepcopy(model.predictor.output)
        self.pred_proj = fold_mlp_bn(model.pred_proj)
        self.register_buffer(
            "pad_zeros", torch.zeros(1, 3, self.max_action_dim - self.task_action_dim)
        )

    def forward(self, emb_ctx: torch.Tensor, act_ctx: torch.Tensor) -> torch.Tensor:
        padded = torch.cat([act_ctx, self.pad_zeros], dim=-1)
        cond = self.act_embed(self.patch_lin(padded))
        state, _ = self.core(emb_ctx, cond, actor=False)
        pred = self.out_lin(state)
        return self.pred_proj(pred.reshape(3, 192)).reshape(1, 3, 192)


class IntactZero3ViewEncoderSubgraph(nn.Module):
    """3 separate N=1 camera inputs (cam_left, cam_head, cam_right: each [1,3,224,224])
    through shared ViT-Tiny/14 weights -> fused z [1, 192]. Avoids SVP_NNN ATC
    batch>1 constant-Concat limitation while matching 3 physical camera streams."""

    def __init__(self, model: IntactZero18M, patch_mode: str = "conv"):
        super().__init__()
        self.vit = StaticViTEncoder(
            model.encoder, batch_size=1, patch_mode=patch_mode, last_layer_cls_only=True
        )
        self.projector = copy.deepcopy(model.projector)

    def forward(
        self, cam_left: torch.Tensor, cam_head: torch.Tensor, cam_right: torch.Tensor
    ) -> torch.Tensor:
        c0 = self.vit(cam_left).unsqueeze(1)   # [1, 1, 192]
        c1 = self.vit(cam_head).unsqueeze(1)   # [1, 1, 192]
        c2 = self.vit(cam_right).unsqueeze(1)  # [1, 1, 192]
        cls_tokens = torch.cat([c0, c1, c2], dim=1)  # [1, 3, 192]
        return self.projector(cls_tokens)


class IntactZero1ViewVisionSubgraph(nn.Module):
    """Single-camera shared ViT-Tiny/14: cam [1,3,224,224] -> cls [1,192]."""

    def __init__(self, model: IntactZero18M):
        super().__init__()
        self.vit = StaticViTEncoder(
            model.encoder, batch_size=1, patch_mode="conv", last_layer_cls_only=True
        )

    def forward(self, cam: torch.Tensor) -> torch.Tensor:
        return self.vit(cam)


class IntactZeroMultiViewFusionSubgraph(nn.Module):
    """Fuse 3 camera CLS tokens -> scene latent [1,192]."""

    def __init__(self, model: IntactZero18M):
        super().__init__()
        self.projector = copy.deepcopy(model.projector)

    def forward(
        self, cls_left: torch.Tensor, cls_head: torch.Tensor, cls_right: torch.Tensor
    ) -> torch.Tensor:
        cls_tokens = torch.stack([cls_left, cls_head, cls_right], dim=1)
        return self.projector(cls_tokens)


class IntactZeroActorSubgraph(nn.Module):
    """(z_cur[1,192], z_goal[1,192], prev_action[1,70], proprio[1,14]) -> action[1,70]."""

    def __init__(self, model: IntactZero18M):
        super().__init__()
        self.action_encoder = copy.deepcopy(model.action_encoder)
        self.actor_net = copy.deepcopy(model.intent_actor.net)
        self.action_dim = model.action_dim

    def forward(
        self,
        z_cur: torch.Tensor,
        z_goal: torch.Tensor,
        prev_action: torch.Tensor,
        proprio: torch.Tensor,
    ) -> torch.Tensor:
        intent = z_goal - z_cur
        cond = self.action_encoder(prev_action, proprio)
        feat = torch.cat([z_cur, intent, z_cur * intent, cond], dim=-1)
        return self.actor_net(feat)[:, : self.action_dim]


class IntactZeroPredictorSubgraph(nn.Module):
    """(emb_ctx[1,3,192], act_ctx[1,3,70], proprio_ctx[1,3,14]) -> pred[1,3,192]."""

    def __init__(self, model: IntactZero18M):
        super().__init__()
        self.action_encoder = copy.deepcopy(model.action_encoder)
        self.predictor = copy.deepcopy(model.predictor)
        self.pred_proj = copy.deepcopy(model.pred_proj)

    def forward(
        self,
        emb_ctx: torch.Tensor,
        act_ctx: torch.Tensor,
        proprio_ctx: torch.Tensor,
    ) -> torch.Tensor:
        cond = self.action_encoder(act_ctx, proprio_ctx)
        pred = self.predictor(emb_ctx, cond)
        return self.pred_proj(pred.reshape(3, 192)).reshape(1, 3, 192)


# ---------------------------------------------------------------------------
# Export, Constant-Fold, Calibration Image-List Writer & ORT Gate
# ---------------------------------------------------------------------------

def write_image_list(path: Path, samples: Sequence[np.ndarray]) -> int:
    """Write ATC FP32 calibration image_list: one flat sample per line, chunked join."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii", newline="\n") as f:
        for arr in samples:
            flat = np.asarray(arr, dtype=np.float32).reshape(-1)
            for start in range(0, flat.size, 65_536):
                if start:
                    f.write(" ")
                f.write(" ".join(format(float(v), ".7g") for v in flat[start : start + 65_536]))
            f.write("\n")
    return len(samples)


def export_and_verify_onnx(
    module: nn.Module,
    sample_inputs: Dict[str, np.ndarray],
    out_onnx: Path,
    ref_fn=None,
    opset: int = 17,
) -> Dict:
    module.eval()
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    input_names = list(sample_inputs.keys())
    torch_inputs = tuple(torch.from_numpy(sample_inputs[k].astype(np.float32)) for k in input_names)

    with torch.inference_mode():
        pt_out = module(*torch_inputs).detach().cpu().numpy()
        ref_out = ref_fn(sample_inputs) if ref_fn is not None else pt_out

    raw_path = out_onnx.with_suffix(".raw.onnx")
    torch.onnx.export(
        module,
        torch_inputs if len(torch_inputs) > 1 else torch_inputs[0],
        str(raw_path),
        opset_version=opset,
        input_names=input_names,
        output_names=["output"],
        do_constant_folding=True,
        dynamo=False,
    )

    # Constant-fold with ORT BASIC (no ORT-private ops)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    so.optimized_model_filepath = str(out_onnx)
    sess = ort.InferenceSession(str(raw_path), so, providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {k: sample_inputs[k].astype(np.float32) for k in input_names})[0]
    raw_path.unlink(missing_ok=True)

    # Audit op histogram & domains
    m = onnx.load(str(out_onnx))
    op_hist: Dict[str, int] = {}
    domains = set()
    for n in m.graph.node:
        op_hist[n.op_type] = op_hist.get(n.op_type, 0) + 1
        if n.domain not in ("", "ai.onnx"):
            domains.add(n.domain)
    assert not domains, f"Non-standard domains in {out_onnx}: {domains}"

    # Verify strict numerical parity vs unmodified upstream PyTorch reference
    gate_vs_pt = compute_numeric_metrics(
        ort_out,
        ref_out,
        thresholds={
            "cosine_min": 0.999999,
            "relative_l2_max": 1e-4,
            "norm_ratio_min": 0.9999,
            "norm_ratio_max": 1.0001,
            "lsq_gain_min": 0.9999,
            "lsq_gain_max": 1.0001,
        },
    )
    assert gate_vs_pt["pass"], f"ONNX parity gate failed for {out_onnx.name}: {gate_vs_pt}"

    return {
        "onnx": str(out_onnx),
        "size_bytes": out_onnx.stat().st_size,
        "opset": opset,
        "inputs": {k: list(sample_inputs[k].shape) for k in input_names},
        "output_shape": list(ort_out.shape),
        "num_nodes": len(m.graph.node),
        "op_histogram": dict(sorted(op_hist.items())),
        "ort_vs_upstream_pt": gate_vs_pt,
    }


def collect_tworoom_real_corpus(
    model: nn.Module,
    action_stats: Dict,
    num_episodes: int = 12,
    seed: int = 100,
) -> Dict[str, List[np.ndarray]]:
    """Collect real in-distribution TwoRoom calibration tensors from actual
    PyTorch closed-loop trajectories (seed=100, disjoint from eval seed=42)."""
    sim = TwoRoomSim()
    episodes = sim.generate_reachable_episodes(num_episodes=num_episodes, seed=seed)
    mean = np.asarray(action_stats["mean"], dtype=np.float32)
    std = np.asarray(action_stats["std"], dtype=np.float32)

    pixels_list, patches_list = [], []
    z_cur_list, z_goal_list, prev_act_list = [], [], []
    emb_ctx_list, act_ctx_list = [], []

    with torch.inference_mode():
        for ep in episodes:
            sim.reset(ep["start_state"], ep["goal_state"])
            goal_t = sim.render_normalized_tensor(sim.target_position)
            z_goal = model.encode_frame(goal_t)
            prev_norm = normalize_action_block(ep["prev_action_raw"], mean, std)

            # Capture start + goal frame for encoder calibration
            obs_t = sim.render_normalized_tensor(sim.agent_position)
            for frame_t in (obs_t, goal_t):
                arr = frame_t.numpy().astype(np.float32)
                pixels_list.append(arr)
                patches_list.append(patchify_nchw(arr))

            # Run one H=5 rollout to capture real actor & T=3 predictor inputs
            z_obs = model.encode_frame(obs_t)
            emb_hist = z_obs.unsqueeze(1)
            act_hist = torch.from_numpy(prev_norm).view(1, 1, 10)
            for step in range(5):
                z_c = emb_hist[:, -1]
                p_a = act_hist[:, -1]
                z_cur_list.append(z_c.numpy().astype(np.float32))
                z_goal_list.append(z_goal.numpy().astype(np.float32))
                prev_act_list.append(p_a.numpy().astype(np.float32))

                intent = z_goal - z_c
                prev_emb = model.action_encoder(act_hist[:, -1:])[:, -1]
                act = model.intent_actor.action_mean(z_c, intent, prev_emb)

                size = min(3, emb_hist.size(1), act_hist.size(1))
                emb_ctx = emb_hist[:, -size:]
                act_ctx = act_hist[:, -size:].clone()
                act_ctx[:, -1] = act

                # Pad on the right to T=3 (static T=3 causal contract)
                if size < 3:
                    pad_e = emb_ctx[:, -1:].repeat(1, 3 - size, 1)
                    pad_a = act_ctx[:, -1:].repeat(1, 3 - size, 1)
                    emb_3 = torch.cat([emb_ctx, pad_e], dim=1)
                    act_3 = torch.cat([act_ctx, pad_a], dim=1)
                else:
                    emb_3, act_3 = emb_ctx, act_ctx

                emb_ctx_list.append(emb_3.numpy().astype(np.float32))
                act_ctx_list.append(act_3.numpy().astype(np.float32))

                pred_next = model.predict(emb_ctx, model.action_encoder(act_ctx))[:, -1:]
                aligned = act_hist.clone()
                aligned[:, -1] = act
                emb_hist = torch.cat([emb_hist, pred_next], dim=1)
                act_hist = torch.cat([aligned, act.unsqueeze(1)], dim=1)

    # Cap to clean representative calibration sets (16 encoder frames, 24 actor/predictor steps)
    return {
        "pixels": pixels_list[:16],
        "patches": patches_list[:16],
        "z_cur": z_cur_list[:24],
        "z_goal": z_goal_list[:24],
        "prev_action": prev_act_list[:24],
        "emb_ctx": emb_ctx_list[:24],
        "act_ctx": act_ctx_list[:24],
    }


def main() -> None:
    ckpt_root = ROOT / "checkpoints"
    art = ROOT / "artifacts"
    onnx_dir = art / "onnx"
    calib_dir = art / "calib"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    calib_dir.mkdir(parents=True, exist_ok=True)

    tworoom_stats = json.loads((ckpt_root / "sadl_tworoom/action_stats.json").read_text())
    manifest: Dict[str, Dict] = {}

    # ------------------------------------------------------------------
    # 1. Official INTACT-JEPA E1 TwoRoom (~20.95M real weights)
    # ------------------------------------------------------------------
    print("=== [1/3] Exporting Official INTACT-JEPA E1 TwoRoom (~20.95M) ===")
    jepa = load_intact_jepa_e1(
        ckpt_root / "intact_jepa_e1/checkpoints/intact_goal_tworoom_s3072_p77_v1/weights_epoch_1.pt",
        action_dim=10,
    )
    corpus_j = collect_tworoom_real_corpus(jepa, tworoom_stats, num_episodes=12, seed=100)
    # Save real calibration image_lists (exact row parity!)
    write_image_list(calib_dir / "intact_jepa_enc.pixels.image_list", corpus_j["pixels"])
    write_image_list(calib_dir / "intact_jepa_enc_patch.patches.image_list", corpus_j["patches"])
    for k in ("z_cur", "z_goal", "prev_action"):
        write_image_list(calib_dir / f"intact_jepa_actor.{k}.image_list", corpus_j[k])
    for k in ("emb_ctx", "act_ctx"):
        write_image_list(calib_dir / f"intact_jepa_pred.{k}.image_list", corpus_j[k])

    manifest["intact_jepa_encoder"] = export_and_verify_onnx(
        OfficialEncoderSubgraph(jepa.encoder, jepa.projector, patch_mode="conv"),
        {"pixels": corpus_j["pixels"][0]},
        onnx_dir / "intact_jepa_encoder.onnx",
        ref_fn=lambda d: jepa.encode_frame(torch.from_numpy(d["pixels"])).numpy(),
    )
    manifest["intact_jepa_encoder_patch"] = export_and_verify_onnx(
        OfficialEncoderSubgraph(jepa.encoder, jepa.projector, patch_mode="gemm"),
        {"patches": corpus_j["patches"][0]},
        onnx_dir / "intact_jepa_encoder_patch.onnx",
        ref_fn=lambda _: jepa.encode_frame(torch.from_numpy(corpus_j["pixels"][0])).numpy(),
    )
    manifest["intact_jepa_actor"] = export_and_verify_onnx(
        IntactJepaActorSubgraph(jepa),
        {
            "z_cur": corpus_j["z_cur"][0],
            "z_goal": corpus_j["z_goal"][0],
            "prev_action": corpus_j["prev_action"][0],
        },
        onnx_dir / "intact_jepa_actor.onnx",
        ref_fn=lambda d: jepa.intent_actor.action_mean(
            torch.from_numpy(d["z_cur"]),
            torch.from_numpy(d["z_goal"] - d["z_cur"]),
            jepa.action_encoder(torch.from_numpy(d["prev_action"]).unsqueeze(1))[:, -1],
        ).numpy(),
    )
    manifest["intact_jepa_predictor"] = export_and_verify_onnx(
        IntactJepaPredictorSubgraph(jepa),
        {"emb_ctx": corpus_j["emb_ctx"][2], "act_ctx": corpus_j["act_ctx"][2]},
        onnx_dir / "intact_jepa_predictor.onnx",
        ref_fn=lambda d: jepa.predict(
            torch.from_numpy(d["emb_ctx"]),
            jepa.action_encoder(torch.from_numpy(d["act_ctx"])),
        ).numpy(),
    )

    # ------------------------------------------------------------------
    # 2. Official SADL SharedJEPA (~8.99M real weights: TwoRoom if ready else PushT)
    # ------------------------------------------------------------------
    sadl_tworoom_pt = ckpt_root / "sadl_tworoom/weights_epoch_1.pt"
    use_tworoom_sadl = sadl_tworoom_pt.exists() and sadl_tworoom_pt.stat().st_size > 20_000_000
    sadl_dir = ckpt_root / ("sadl_tworoom" if use_tworoom_sadl else "sadl_pusht")
    sadl_tag = "sadl_tworoom" if use_tworoom_sadl else "sadl_pusht"
    print(f"=== [2/3] Exporting Official SADL SharedJEPA ({sadl_tag}, ~8.99M) ===")
    sadl, sadl_stats = load_sadl_shared_jepa(sadl_dir)
    corpus_s = collect_tworoom_real_corpus(sadl, sadl_stats, num_episodes=12, seed=100)
    write_image_list(calib_dir / "sadl_enc.pixels.image_list", corpus_s["pixels"])
    write_image_list(calib_dir / "sadl_enc_patch.patches.image_list", corpus_s["patches"])
    for k in ("z_cur", "z_goal", "prev_action"):
        write_image_list(calib_dir / f"sadl_actor.{k}.image_list", corpus_s[k])
    for k in ("emb_ctx", "act_ctx"):
        write_image_list(calib_dir / f"sadl_pred.{k}.image_list", corpus_s[k])

    manifest["sadl_encoder"] = export_and_verify_onnx(
        OfficialEncoderSubgraph(sadl.encoder, sadl.projector, patch_mode="conv"),
        {"pixels": corpus_s["pixels"][0]},
        onnx_dir / "sadl_encoder.onnx",
        ref_fn=lambda d: sadl.encode_frame(torch.from_numpy(d["pixels"])).numpy(),
    )
    manifest["sadl_encoder_patch"] = export_and_verify_onnx(
        OfficialEncoderSubgraph(sadl.encoder, sadl.projector, patch_mode="gemm"),
        {"patches": corpus_s["patches"][0]},
        onnx_dir / "sadl_encoder_patch.onnx",
        ref_fn=lambda _: sadl.encode_frame(torch.from_numpy(corpus_s["pixels"][0])).numpy(),
    )
    manifest["sadl_actor"] = export_and_verify_onnx(
        SadlActorSubgraph(sadl),
        {
            "z_cur": corpus_s["z_cur"][0],
            "z_goal": corpus_s["z_goal"][0],
            "prev_action": corpus_s["prev_action"][0],
        },
        onnx_dir / "sadl_actor.onnx",
        ref_fn=lambda d: sadl.intent_actor.action_mean(
            torch.from_numpy(d["z_cur"]),
            torch.from_numpy(d["z_goal"] - d["z_cur"]),
            sadl.action_encoder(torch.from_numpy(d["prev_action"]).unsqueeze(1))[:, -1],
        ).numpy(),
    )
    manifest["sadl_predictor"] = export_and_verify_onnx(
        SadlPredictorSubgraph(sadl),
        {"emb_ctx": corpus_s["emb_ctx"][2], "act_ctx": corpus_s["act_ctx"][2]},
        onnx_dir / "sadl_predictor.onnx",
        ref_fn=lambda d: sadl.predict(
            torch.from_numpy(d["emb_ctx"]),
            sadl.action_encoder(torch.from_numpy(d["act_ctx"])),
        ).numpy(),
    )

    # ------------------------------------------------------------------
    # 3. Reconstructed ~18.49M 3-View INTACT-Zero (real INTACT-JEPA ViT + 3-cam posters)
    # ------------------------------------------------------------------
    print("=== [3/3] Exporting ~18.49M 3-View INTACT-Zero (Dual-Arm Piper 14-DoF x 5) ===")
    iz = build_intact_zero_18m(
        ckpt_root / "intact_jepa_e1/checkpoints/intact_goal_pusht_s3072_p77_v1/weights_epoch_1.pt"
    )
    posters = load_3view_poster_tensors(ckpt_root / "intact_zero_posters")
    assert len(posters) >= 4, "Need 4 INTACT-Zero 3-view sim strips"
    rng = np.random.default_rng(2026)

    # Build 8 realistic 3-camera calibration samples from the 4 real sim strips
    # (4 clean + 4 mild exposure/contrast shifts reflecting sim2real lighting DR)
    views_cal, patches3_cal = [], []
    for _, arr in posters:
        views_cal.append(arr)
        patches3_cal.append(patchify_nchw(arr))
        aug = (arr * np.float32(0.92) + np.float32(0.05)).astype(np.float32)
        views_cal.append(aug)
        patches3_cal.append(patchify_nchw(aug))

    with torch.inference_mode():
        zs_cal = [iz.encode_3views(torch.from_numpy(v)).numpy().astype(np.float32) for v in views_cal]

    z_cur_iz, z_goal_iz, prev_act_iz, prop_iz = [], [], [], []
    emb3_iz, act3_iz, prop3_iz = [], [], []
    for i in range(16):
        zc = zs_cal[i % len(zs_cal)]
        zg = zs_cal[(i + 1) % len(zs_cal)]
        pa = rng.uniform(-0.8, 0.8, size=(1, 70)).astype(np.float32)
        pr = rng.uniform(-1.0, 1.0, size=(1, 14)).astype(np.float32)
        z_cur_iz.append(zc)
        z_goal_iz.append(zg)
        prev_act_iz.append(pa)
        prop_iz.append(pr)
        emb3_iz.append(
            np.concatenate([zs_cal[i % 8], zs_cal[(i + 2) % 8], zs_cal[(i + 4) % 8]], axis=0)[None, :, :]
        )
        act3_iz.append(rng.uniform(-0.8, 0.8, size=(1, 3, 70)).astype(np.float32))
        prop3_iz.append(rng.uniform(-1.0, 1.0, size=(1, 3, 14)).astype(np.float32))

    write_image_list(calib_dir / "iz18m_enc3.cam_left.image_list", [v[0:1] for v in views_cal])
    write_image_list(calib_dir / "iz18m_enc3.cam_head.image_list", [v[1:2] for v in views_cal])
    write_image_list(calib_dir / "iz18m_enc3.cam_right.image_list", [v[2:3] for v in views_cal])
    write_image_list(
        calib_dir / "iz18m_1view.cam.image_list",
        [v[i : i + 1] for v in views_cal[:4] for i in range(3)],
    )
    with torch.inference_mode():
        cls_triples = [
            iz.encoder(pixel_values=torch.from_numpy(v), interpolate_pos_encoding=False)
            .last_hidden_state[:, 0]
            .numpy()
            .astype(np.float32)
            for v in views_cal
        ]
    write_image_list(calib_dir / "iz18m_fuse.cls_left.image_list", [c[0:1] for c in cls_triples])
    write_image_list(calib_dir / "iz18m_fuse.cls_head.image_list", [c[1:2] for c in cls_triples])
    write_image_list(calib_dir / "iz18m_fuse.cls_right.image_list", [c[2:3] for c in cls_triples])

    for k, vals in (
        ("z_cur", z_cur_iz),
        ("z_goal", z_goal_iz),
        ("prev_action", prev_act_iz),
        ("proprio", prop_iz),
    ):
        write_image_list(calib_dir / f"iz18m_actor.{k}.image_list", vals)
    for k, vals in (("emb_ctx", emb3_iz), ("act_ctx", act3_iz), ("proprio_ctx", prop3_iz)):
        write_image_list(calib_dir / f"iz18m_pred.{k}.image_list", vals)

    manifest["iz18m_encoder_3view"] = export_and_verify_onnx(
        IntactZero3ViewEncoderSubgraph(iz, patch_mode="conv"),
        {
            "cam_left": views_cal[0][0:1],
            "cam_head": views_cal[0][1:2],
            "cam_right": views_cal[0][2:3],
        },
        onnx_dir / "iz18m_encoder_3view.onnx",
        ref_fn=lambda d: iz.encode_3views(
            torch.from_numpy(np.concatenate([d["cam_left"], d["cam_head"], d["cam_right"]], axis=0))
        ).numpy(),
    )
    manifest["iz18m_vision_1view"] = export_and_verify_onnx(
        IntactZero1ViewVisionSubgraph(iz),
        {"cam": views_cal[0][1:2]},
        onnx_dir / "iz18m_vision_1view.onnx",
        ref_fn=lambda d: iz.encoder(
            pixel_values=torch.from_numpy(d["cam"]), interpolate_pos_encoding=False
        )
        .last_hidden_state[:, 0]
        .numpy(),
    )
    manifest["iz18m_multiview_fusion"] = export_and_verify_onnx(
        IntactZeroMultiViewFusionSubgraph(iz),
        {
            "cls_left": cls_triples[0][0:1],
            "cls_head": cls_triples[0][1:2],
            "cls_right": cls_triples[0][2:3],
        },
        onnx_dir / "iz18m_multiview_fusion.onnx",
        ref_fn=lambda d: iz.projector(
            torch.from_numpy(
                np.stack([d["cls_left"], d["cls_head"], d["cls_right"]], axis=1)
            )
        ).numpy(),
    )
    manifest["iz18m_actor"] = export_and_verify_onnx(
        IntactZeroActorSubgraph(iz),
        {
            "z_cur": z_cur_iz[0],
            "z_goal": z_goal_iz[0],
            "prev_action": prev_act_iz[0],
            "proprio": prop_iz[0],
        },
        onnx_dir / "iz18m_actor.onnx",
        ref_fn=lambda d: iz.actor_step(
            torch.from_numpy(d["z_cur"]),
            torch.from_numpy(d["z_goal"]),
            torch.from_numpy(d["prev_action"]),
            torch.from_numpy(d["proprio"]),
        ).numpy(),
    )
    manifest["iz18m_predictor"] = export_and_verify_onnx(
        IntactZeroPredictorSubgraph(iz),
        {
            "emb_ctx": emb3_iz[0],
            "act_ctx": act3_iz[0],
            "proprio_ctx": prop3_iz[0],
        },
        onnx_dir / "iz18m_predictor.onnx",
        ref_fn=lambda d: iz.predict(
            torch.from_numpy(d["emb_ctx"]),
            torch.from_numpy(d["act_ctx"]),
            torch.from_numpy(d["proprio_ctx"]),
        ).numpy(),
    )

    out_manifest = art / "onnx_export_manifest.json"
    out_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\nALL {len(manifest)} ONNX MODELS EXPORTED AND VERIFIED -> {out_manifest}")
    for name, info in manifest.items():
        g = info["ort_vs_upstream_pt"]
        print(
            f"  {name:28s} {info['size_bytes']/1e6:6.2f} MB | nodes={info['num_nodes']:4d} | "
            f"cos={g['cosine']:.7f} relL2={g['relative_l2']:.2e} maxerr={g['max_abs_err']:.2e}"
        )


if __name__ == "__main__":
    main()
