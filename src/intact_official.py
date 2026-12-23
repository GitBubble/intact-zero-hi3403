#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone PyTorch implementation and exact weight loader for official
zju3dv/INTACT-JEPA (~20.96M) and zju3dv/SADL SharedJEPA (~9.00M) checkpoints.

Matches upstream jepa.py / module.py / shared_model.py / HF ViT-Tiny/14 with
strict=True weight loading, zero external training-framework dependencies,
and mathematically verified static-shape inference helpers for Hi3403 NPU.
"""
from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from transformers import ViTConfig, ViTModel


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale) + shift


def build_vit_tiny_14(image_size: int = 224) -> ViTModel:
    cfg = ViTConfig(
        hidden_size=192,
        num_hidden_layers=12,
        num_attention_heads=3,
        intermediate_size=768,
        hidden_act="gelu",
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        image_size=image_size,
        patch_size=14,
        num_channels=3,
        qkv_bias=True,
        layer_norm_eps=1e-12,
    )
    return ViTModel(cfg, add_pooling_layer=False, use_mask_token=False)


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Attention(nn.Module):
    def __init__(
        self, dim: int, heads: int = 8, dim_head: int = 64, dropout: float = 0.0
    ) -> None:
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.dim_head = dim_head
        self.dropout = dropout
        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
            if inner_dim != dim
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, causal: bool = True) -> torch.Tensor:
        b, t, _ = x.shape
        x = self.norm(x)
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = (
            part.reshape(b, t, self.heads, self.dim_head).transpose(1, 2)
            for part in qkv
        )
        scale = 1.0 / math.sqrt(self.dim_head)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        if causal:
            mask = torch.triu(
                torch.full((t, t), -1e4, device=x.device, dtype=scores.dtype),
                diagonal=1,
            )
            scores = scores + mask
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(b, t, self.heads * self.dim_head)
        return self.to_out(out)


class ConditionalBlock(nn.Module):
    def __init__(
        self, dim: int, heads: int, dim_head: int, mlp_dim: int, dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.attn = Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.modulation(
            condition
        ).chunk(6, dim=-1)
        x = x + gate_a * self.attn(modulate(self.norm1(x), shift_a, scale_a))
        x = x + gate_m * self.mlp(modulate(self.norm2(x), shift_m, scale_m))
        return x


class ConditionalTransformer(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        depth: int,
        heads: int,
        dim_head: int,
        mlp_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.input_proj = (
            nn.Linear(input_dim, hidden_dim) if input_dim != hidden_dim else nn.Identity()
        )
        self.condition_proj = (
            nn.Linear(input_dim, hidden_dim) if input_dim != hidden_dim else nn.Identity()
        )
        self.layers = nn.ModuleList(
            [
                ConditionalBlock(hidden_dim, heads, dim_head, mlp_dim, dropout)
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.output_proj = (
            nn.Linear(hidden_dim, output_dim)
            if hidden_dim != output_dim
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        condition = self.condition_proj(condition)
        for layer in self.layers:
            x = layer(x, condition)
        return self.output_proj(self.norm(x))


class ARPredictor(nn.Module):
    def __init__(
        self,
        *,
        num_frames: int = 3,
        depth: int = 6,
        heads: int = 16,
        mlp_dim: int = 2048,
        input_dim: int = 192,
        hidden_dim: int = 192,
        output_dim: int = 192,
        dim_head: int = 64,
        dropout: float = 0.0,
        emb_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.randn(1, num_frames, input_dim))
        self.dropout = nn.Dropout(emb_dropout)
        self.transformer = ConditionalTransformer(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            depth=depth,
            heads=heads,
            dim_head=dim_head,
            mlp_dim=mlp_dim,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        length = x.size(1)
        return self.transformer(self.dropout(x + self.pos_embedding[:, :length]), condition)


class Embedder(nn.Module):
    def __init__(
        self,
        input_dim: int = 10,
        smoothed_dim: Optional[int] = None,
        emb_dim: int = 192,
        mlp_scale: int = 4,
    ) -> None:
        super().__init__()
        smoothed_dim = smoothed_dim or input_dim
        self.patch_embed = nn.Conv1d(input_dim, smoothed_dim, kernel_size=1)
        self.embed = nn.Sequential(
            nn.Linear(smoothed_dim, mlp_scale * emb_dim),
            nn.SiLU(),
            nn.Linear(mlp_scale * emb_dim, emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x.float().permute(0, 2, 1)).permute(0, 2, 1)
        return self.embed(x)


class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: Optional[int] = None,
        use_bn: bool = True,
    ) -> None:
        super().__init__()
        norm = nn.BatchNorm1d(hidden_dim) if use_bn else nn.LayerNorm(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            norm,
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim or input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class IntentActionActor(nn.Module):
    def __init__(
        self,
        *,
        embed_dim: int = 192,
        action_emb_dim: int = 192,
        action_dim: int = 10,
        hidden_dim: int = 1024,
        depth: int = 3,
        dropout: float = 0.0,
        min_log_std: float = -5.0,
        max_log_std: float = 2.0,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.action_emb_dim = action_emb_dim
        self.action_dim = action_dim
        self.min_log_std = min_log_std
        self.max_log_std = max_log_std
        layers = [
            nn.Linear(3 * embed_dim + action_emb_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        ]
        for _ in range(depth - 1):
            layers.extend(
                [
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                ]
            )
        layers.append(nn.Linear(hidden_dim, 2 * action_dim))
        self.net = nn.Sequential(*layers)

    def forward(
        self, z: torch.Tensor, intent: torch.Tensor, prev_act_emb: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = torch.cat([z, intent, z * intent, prev_act_emb], dim=-1)
        mean, log_std = self.net(feat).chunk(2, dim=-1)
        return mean, log_std.clamp(self.min_log_std, self.max_log_std)

    def action_mean(
        self, z: torch.Tensor, intent: torch.Tensor, prev_act_emb: torch.Tensor
    ) -> torch.Tensor:
        return self(z, intent, prev_act_emb)[0]


class IntactJepaOfficial(nn.Module):
    """Exact official zju3dv/INTACT-JEPA architecture (~20.96M)."""

    def __init__(self, action_dim: int = 10, embed_dim: int = 192, history_size: int = 3):
        super().__init__()
        self.action_dim = action_dim
        self.embed_dim = embed_dim
        self.history_size = history_size
        self.encoder = build_vit_tiny_14(224)
        self.predictor = ARPredictor(
            num_frames=history_size,
            depth=6,
            heads=16,
            mlp_dim=2048,
            input_dim=embed_dim,
            hidden_dim=embed_dim,
            output_dim=embed_dim,
            dim_head=64,
        )
        self.action_encoder = Embedder(input_dim=action_dim, emb_dim=embed_dim)
        self.projector = MLP(embed_dim, 2048, embed_dim, use_bn=True)
        self.pred_proj = MLP(embed_dim, 2048, embed_dim, use_bn=True)
        self.intent_actor = IntentActionActor(
            embed_dim=embed_dim,
            action_emb_dim=embed_dim,
            action_dim=action_dim,
            hidden_dim=1024,
            depth=3,
        )

    def encode_frame(self, pixels: torch.Tensor) -> torch.Tensor:
        """pixels: [B, 3, 224, 224] -> z: [B, 192]."""
        encoded = self.encoder(pixel_values=pixels.float(), interpolate_pos_encoding=False)
        return self.projector(encoded.last_hidden_state[:, 0])

    def predict(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        b, t, d = emb.shape
        pred = self.predictor(emb, act_emb)
        pred = self.pred_proj(pred.reshape(b * t, d)).reshape(b, t, d)
        return pred

    @torch.inference_mode()
    def direct_plan(
        self,
        obs_pixels: torch.Tensor,
        goal_pixels: torch.Tensor,
        prev_action: torch.Tensor,
        horizon: int = 5,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact Direct zero-search rollout from one observed frame + goal frame.

        obs_pixels:  [B, 3, 224, 224]
        goal_pixels: [B, 3, 224, 224]
        prev_action: [B, 1, action_dim]
        Returns: (plan [B, H, action_dim], z_obs [B, 192], z_goal [B, 192])
        """
        z_obs = self.encode_frame(obs_pixels)
        z_goal = self.encode_frame(goal_pixels)
        emb_hist = z_obs.unsqueeze(1)
        act_hist = prev_action.float()
        plan = []
        for _ in range(horizon):
            z_cur = emb_hist[:, -1]
            intent = z_goal - z_cur
            prev_emb = self.action_encoder(act_hist[:, -1:])[:, -1]
            act = self.intent_actor.action_mean(z_cur, intent, prev_emb)
            plan.append(act)
            size = min(self.history_size, emb_hist.size(1), act_hist.size(1))
            emb_ctx = emb_hist[:, -size:]
            act_ctx = act_hist[:, -size:].clone()
            act_ctx[:, -1] = act
            pred_next = self.predict(emb_ctx, self.action_encoder(act_ctx))[:, -1:]
            aligned = act_hist.clone()
            aligned[:, -1] = act
            emb_hist = torch.cat([emb_hist, pred_next], dim=1)
            act_hist = torch.cat([aligned, act.unsqueeze(1)], dim=1)
        return torch.stack(plan, dim=1), z_obs, z_goal


# ---------------------------------------------------------------------------
# SADL SharedJEPA (~9.00M, four-task shared encoder + SharedCore + SharedActor)
# ---------------------------------------------------------------------------

def _explicit_attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    scale = 1.0 / math.sqrt(q.size(-1))
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    attn = torch.softmax(scores, dim=-1)
    return torch.matmul(attn, v)


class CoreBlock(nn.Module):
    def __init__(self, dim: int, heads: int, modal: bool = False):
        super().__init__()
        self.dim, self.heads, self.modal = dim, heads, modal
        count = 2 if modal else 1
        self.norm = nn.ModuleList([nn.LayerNorm(dim) for _ in range(count)])
        self.qkv = nn.ModuleList([nn.Linear(dim, 3 * dim) for _ in range(count)])
        self.out = nn.ModuleList([nn.Linear(dim, dim) for _ in range(count)])
        self.ff = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(dim),
                    nn.Linear(dim, 4 * dim),
                    nn.GELU(),
                    nn.Linear(4 * dim, dim),
                )
                for _ in range(count)
            ]
        )

    def project(self, x: torch.Tensor, branch: int):
        parts = self.qkv[branch](self.norm[branch](x)).chunk(3, -1)
        return [
            p.reshape(*p.shape[:2], self.heads, self.dim // self.heads).transpose(1, 2)
            for p in parts
        ]

    def forward(self, state: torch.Tensor, action: torch.Tensor, actor: bool = False):
        ns, na = state.shape[1], action.shape[1]
        qs, ks, vs = self.project(state, 0)
        qa, ka, va = self.project(action, int(self.modal))
        if actor:
            ys = _explicit_attend(qs, ks, vs)
            ya = _explicit_attend(qa, torch.cat((ks, ka), 2), torch.cat((vs, va), 2))
        else:
            state_vals, action_vals = [], []
            for t in range(ns):
                q = torch.cat((qs[:, :, t : t + 1], qa[:, :, t : t + 1]), 2)
                k = torch.cat((ks[:, :, : t + 1], ka[:, :, : t + 1]), 2)
                v = torch.cat((vs[:, :, : t + 1], va[:, :, : t + 1]), 2)
                val = _explicit_attend(q, k, v)
                state_vals.append(val[:, :, :1])
                action_vals.append(val[:, :, 1:])
            ys, ya = torch.cat(state_vals, 2), torch.cat(action_vals, 2)
        state = state + self.out[0](ys.transpose(1, 2).reshape_as(state))
        action = action + self.out[int(self.modal)](ya.transpose(1, 2).reshape_as(action))
        return state + self.ff[0](state), action + self.ff[int(self.modal)](action)


class SharedCore(nn.Module):
    def __init__(self, dim: int = 192, depth: int = 2, heads: int = 4, modal: bool = False):
        super().__init__()
        self.position = nn.Parameter(torch.randn(1, 8, dim) * 0.02)
        self.modality = nn.Parameter(torch.randn(2, 1, dim) * 0.02)
        self.blocks = nn.ModuleList([CoreBlock(dim, heads, modal) for _ in range(depth)])
        self.norm = nn.ModuleList([nn.LayerNorm(dim) for _ in range(2 if modal else 1)])
        self.modal = modal

    def forward(self, state: torch.Tensor, action: torch.Tensor, actor: bool = False):
        state = state + self.position[:, : state.shape[1]] + self.modality[0]
        action = action + self.position[:, : action.shape[1]] + self.modality[1]
        for block in self.blocks:
            state, action = block(state, action, actor=actor)
        return self.norm[0](state), self.norm[int(self.modal)](action)


class SharedPredictor(nn.Module):
    def __init__(self, dim: int, core: SharedCore):
        super().__init__()
        self.output = nn.Linear(dim, dim)
        object.__setattr__(self, "core", core)

    def forward(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        state, _ = self.core(z, action, actor=False)
        return self.output(state)


class SharedActor(nn.Module):
    def __init__(
        self,
        dim: int,
        action_dim: int,
        hidden: int,
        deployment_action_dim: int,
        core: SharedCore,
    ):
        super().__init__()
        self.embed_dim = dim
        self.action_dim = action_dim
        self.deployment_action_dim = deployment_action_dim
        self.min_log_std = -5.0
        self.max_log_std = 2.0
        object.__setattr__(self, "core", core)
        self.net = nn.Sequential(
            nn.Linear(4 * dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, 2 * action_dim),
        )

    def forward(
        self, z: torch.Tensor, intent: torch.Tensor, previous: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        shape = z.shape
        state = torch.stack((z, z + intent), dim=-2).reshape(-1, 2, shape[-1])
        _, query = self.core(state, previous.reshape(-1, 1, shape[-1]), actor=True)
        features = torch.cat((z, intent, z * intent, query.reshape(shape)), dim=-1)
        mean, log_std = self.net(features).chunk(2, dim=-1)
        return mean, log_std.clamp(self.min_log_std, self.max_log_std)

    def action_mean(
        self, z: torch.Tensor, intent: torch.Tensor, previous: torch.Tensor
    ) -> torch.Tensor:
        return self(z, intent, previous)[0][..., : self.deployment_action_dim]


class PaddedActionEncoder(nn.Module):
    def __init__(self, base: Embedder, action_dim: int = 25):
        super().__init__()
        self.base = base
        self.action_dim = action_dim

    def forward(self, action: torch.Tensor) -> torch.Tensor:
        if action.shape[-1] < self.action_dim:
            action = F.pad(action, (0, self.action_dim - action.shape[-1]))
        if action.ndim == 2:
            return self.base(action.unsqueeze(1))[:, 0]
        return self.base(action)


class SadlSharedJepaOfficial(nn.Module):
    """Exact official zju3dv/SADL SharedJEPA four-task architecture (~9.00M)."""

    def __init__(
        self,
        max_action_dim: int = 25,
        task_action_dim: int = 10,
        embed_dim: int = 192,
        core_depth: int = 2,
        core_heads: int = 4,
        actor_hidden: int = 576,
        history_size: int = 3,
    ):
        super().__init__()
        self.max_action_dim = max_action_dim
        self.task_action_dim = task_action_dim
        self.embed_dim = embed_dim
        self.history_size = history_size
        self.encoder = build_vit_tiny_14(224)
        self.shared_core = SharedCore(embed_dim, core_depth, core_heads, modal=False)
        self.predictor = SharedPredictor(embed_dim, self.shared_core)
        self.action_encoder = PaddedActionEncoder(
            Embedder(input_dim=max_action_dim, emb_dim=embed_dim), max_action_dim
        )
        self.projector = MLP(embed_dim, 2048, embed_dim, use_bn=True)
        self.pred_proj = MLP(embed_dim, 2048, embed_dim, use_bn=True)
        self.intent_actor = SharedActor(
            embed_dim, max_action_dim, actor_hidden, task_action_dim, self.shared_core
        )

    def encode_frame(self, pixels: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(pixel_values=pixels.float(), interpolate_pos_encoding=False)
        return self.projector(encoded.last_hidden_state[:, 0])

    def predict(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        b, t, d = emb.shape
        pred = self.predictor(emb, act_emb)
        return self.pred_proj(pred.reshape(b * t, d)).reshape(b, t, d)

    @torch.inference_mode()
    def direct_plan(
        self,
        obs_pixels: torch.Tensor,
        goal_pixels: torch.Tensor,
        prev_action: torch.Tensor,
        horizon: int = 5,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_obs = self.encode_frame(obs_pixels)
        z_goal = self.encode_frame(goal_pixels)
        emb_hist = z_obs.unsqueeze(1)
        act_hist = prev_action.float()
        plan = []
        for _ in range(horizon):
            z_cur = emb_hist[:, -1]
            intent = z_goal - z_cur
            prev_emb = self.action_encoder(act_hist[:, -1:])[:, -1]
            act = self.intent_actor.action_mean(z_cur, intent, prev_emb)
            plan.append(act)
            size = min(self.history_size, emb_hist.size(1), act_hist.size(1))
            emb_ctx = emb_hist[:, -size:]
            act_ctx = act_hist[:, -size:].clone()
            act_ctx[:, -1] = act
            pred_next = self.predict(emb_ctx, self.action_encoder(act_ctx))[:, -1:]
            aligned = act_hist.clone()
            aligned[:, -1] = act
            emb_hist = torch.cat([emb_hist, pred_next], dim=1)
            act_hist = torch.cat([aligned, act.unsqueeze(1)], dim=1)
        return torch.stack(plan, dim=1), z_obs, z_goal


# ---------------------------------------------------------------------------
# Loaders & BN Folding
# ---------------------------------------------------------------------------

def load_intact_jepa_e1(ckpt_path: Path, action_dim: int = 10) -> IntactJepaOfficial:
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    model = IntactJepaOfficial(action_dim=action_dim)
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


def load_sadl_shared_jepa(ckpt_dir: Path) -> Tuple[SadlSharedJepaOfficial, dict]:
    cfg = yaml.safe_load((ckpt_dir / "config.yaml").read_text())
    stats = json.loads((ckpt_dir / "action_stats.json").read_text())
    sd = torch.load(ckpt_dir / "weights_epoch_1.pt", map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    model = SadlSharedJepaOfficial(
        max_action_dim=int(cfg["intent_actor"]["action_dim"]),
        task_action_dim=int(cfg["task_action_dim"]),
        embed_dim=int(cfg["intent_actor"]["embed_dim"]),
        core_depth=int(cfg["core_depth"]),
        core_heads=int(cfg["core_heads"]),
        actor_hidden=int(cfg["actor_hidden"]),
        history_size=int(cfg["predictor"]["num_frames"]),
    )
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model, stats


def fold_linear_bn1d(linear: nn.Linear, bn: nn.BatchNorm1d) -> nn.Linear:
    """Exact algebraic fold of eval-mode BatchNorm1d into preceding Linear."""
    assert not bn.training, "BatchNorm1d must be in eval mode before folding"
    fused = nn.Linear(linear.in_features, linear.out_features, bias=True)
    with torch.no_grad():
        inv_std = torch.rsqrt(bn.running_var.double() + float(bn.eps))
        scale = bn.weight.double() * inv_std
        w = linear.weight.double() * scale.unsqueeze(1)
        b_lin = (
            linear.bias.double()
            if linear.bias is not None
            else torch.zeros(linear.out_features, dtype=torch.float64)
        )
        b = (b_lin - bn.running_mean.double()) * scale + bn.bias.double()
        fused.weight.copy_(w.float())
        fused.bias.copy_(b.float())
    return fused


def fold_mlp_bn(mlp: MLP) -> nn.Sequential:
    """Return Linear -> GELU -> Linear with BatchNorm1d folded."""
    lin0, bn, act, lin1 = mlp.net[0], mlp.net[1], mlp.net[2], mlp.net[3]
    assert isinstance(lin0, nn.Linear) and isinstance(bn, nn.BatchNorm1d)
    return nn.Sequential(fold_linear_bn1d(lin0, bn), copy.deepcopy(act), copy.deepcopy(lin1))


def fold_conv1d_k1_to_linear(conv: nn.Conv1d) -> nn.Linear:
    """Fold kernel_size=1 Conv1d into a plain Linear (avoids Permute+Conv1d in NPU)."""
    assert conv.kernel_size == (1,) and conv.groups == 1
    lin = nn.Linear(conv.in_channels, conv.out_channels, bias=conv.bias is not None)
    with torch.no_grad():
        lin.weight.copy_(conv.weight.squeeze(-1))
        if conv.bias is not None:
            lin.bias.copy_(conv.bias)
    return lin


# ---------------------------------------------------------------------------
# Self-test: strict=True loading, BN fold parity, static T=3 causal parity
# ---------------------------------------------------------------------------

def _self_test() -> None:
    root = Path(__file__).resolve().parent.parent / "checkpoints"
    torch.manual_seed(0)
    obs = torch.randn(1, 3, 224, 224)
    goal = torch.randn(1, 3, 224, 224)
    prev = torch.randn(1, 1, 10)

    # 1. Official INTACT-JEPA E1 (~20.96M)
    jepa_ckpt = (
        root
        / "intact_jepa_e1/checkpoints/intact_goal_pusht_s3072_p77_v1/weights_epoch_1.pt"
    )
    jepa = load_intact_jepa_e1(jepa_ckpt, action_dim=10)
    n_jepa = sum(p.numel() for p in jepa.parameters())
    plan_j, z_obs_j, z_goal_j = jepa.direct_plan(obs, goal, prev, horizon=5)
    print(f"[INTACT-JEPA E1 pusht] strict=True OK | params={n_jepa:,} ({n_jepa/1e6:.3f}M)")
    print(f"  z_obs={tuple(z_obs_j.shape)} norm={z_obs_j.norm():.4f} | plan={tuple(plan_j.shape)} range=[{plan_j.min():.4f}, {plan_j.max():.4f}]")

    # Verify BN fold parity
    folded_proj = fold_mlp_bn(jepa.projector).eval()
    h = torch.randn(4, 192)
    diff_bn = (jepa.projector(h) - folded_proj(h)).abs().max().item()
    assert diff_bn < 1e-5, f"BN fold diff too large: {diff_bn}"

    # Verify static T=3 causal predictor equivalence for T=1, 2, 3
    emb3 = torch.randn(1, 3, 192)
    act3 = torch.randn(1, 3, 10)
    with torch.inference_mode():
        pred_full = jepa.predict(emb3, jepa.action_encoder(act3))
        for t in (1, 2, 3):
            pred_t = jepa.predict(emb3[:, :t], jepa.action_encoder(act3[:, :t]))
            d = (pred_full[:, t - 1] - pred_t[:, t - 1]).abs().max().item()
            assert d < 1e-5, f"INTACT-JEPA causal T={t} diff={d}"
    print(f"  BN-fold max_abs_diff={diff_bn:.2e} | Static T=3 causal parity (T=1,2,3) PASS (<1e-5)")

    # 2. Official SADL SharedJEPA (~9.00M)
    sadl, stats = load_sadl_shared_jepa(root / "sadl_pusht")
    n_sadl = sum(p.numel() for p in sadl.parameters())
    plan_s, z_obs_s, z_goal_s = sadl.direct_plan(obs, goal, prev, horizon=5)
    print(f"[SADL SharedJEPA pusht] strict=True OK | params={n_sadl:,} ({n_sadl/1e6:.3f}M)")
    print(f"  z_obs={tuple(z_obs_s.shape)} norm={z_obs_s.norm():.4f} | plan={tuple(plan_s.shape)} range=[{plan_s.min():.4f}, {plan_s.max():.4f}]")
    print(f"  action_stats mean={stats['mean']} std={stats['std']}")

    with torch.inference_mode():
        pred_full_s = sadl.predict(emb3, sadl.action_encoder(act3))
        for t in (1, 2, 3):
            pred_t_s = sadl.predict(emb3[:, :t], sadl.action_encoder(act3[:, :t]))
            d = (pred_full_s[:, t - 1] - pred_t_s[:, t - 1]).abs().max().item()
            assert d < 1e-5, f"SADL causal T={t} diff={d}"
    print("  Static T=3 block-causal parity (T=1,2,3) PASS (<1e-5)")


if __name__ == "__main__":
    _self_test()
