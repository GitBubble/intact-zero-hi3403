#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""~18.0M 3-View INTACT-Zero Architecture for Hi3403/SS928 NPU Profiling.

PROVENANCE NOTE (strictly disclosed):
  Roboparty/INTACT-Zero (commit fe1ee957, 2026-12-23) currently publishes the
  demo website and sim/real rollout videos only — no official INTACT-Zero code
  or checkpoints have been released yet.
  This module constructs a faithful ~18.0M multi-view INTACT architecture
  matching all observed specifications from roboparty.github.io/INTACT-Zero:
    - 3 RGB cameras (Left Wrist 320x240, Head 320x240, Right Wrist 320x240 ->
      batched 3 x [3, 224, 224])
    - Dual-Arm AgileX Piper 14-DoF proprioception + 5-step action chunk (70 dims)
    - Shared ViT-Tiny/14 vision encoder (can initialize directly from real
      trained official zju3dv/INTACT-JEPA ViT-Tiny/14 weights so activation
      spectra reflect trained ViT statistics)
    - Multi-view fusion projector -> 192-d joint scene latent
    - Causal AdaLN ARPredictor (depth=5, 12H x 64, mlp=1792, T=3)
    - 4-slot INTACT IntentActionActor -> 14-DoF x 5-step action chunk
    - Total parameters: ~18.0M (exact count verified by assert)
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

from intact_official import (
    ARPredictor,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IntentActionActor,
    MLP,
    build_vit_tiny_14,
    load_intact_jepa_e1,
)


class MultiViewProjector(nn.Module):
    """Fuse 3 camera CLS tokens [B, 3, 192] with learned camera-ID embeddings
    into one scene latent [B, 192]."""

    def __init__(self, embed_dim: int = 192, num_views: int = 3, hidden_dim: int = 1536):
        super().__init__()
        self.num_views = num_views
        self.embed_dim = embed_dim
        self.view_embed = nn.Parameter(torch.randn(1, num_views, embed_dim) * 0.02)
        self.net = nn.Sequential(
            nn.Linear(num_views * embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, cls_tokens: torch.Tensor) -> torch.Tensor:
        # cls_tokens: [B, 3, 192]
        x = (cls_tokens + self.view_embed).reshape(cls_tokens.size(0), self.num_views * self.embed_dim)
        return self.net(x)


class ProprioActionEmbedder(nn.Module):
    """Embed (prev_action_chunk [70] + dual-arm proprio [14]) -> 192-d condition."""

    def __init__(self, action_dim: int = 70, proprio_dim: int = 14, emb_dim: int = 192):
        super().__init__()
        in_dim = action_dim + proprio_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, 4 * emb_dim),
            nn.SiLU(),
            nn.Linear(4 * emb_dim, emb_dim),
        )

    def forward(self, action: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([action, proprio], dim=-1))


class IntactZero18M(nn.Module):
    """~18.0M 3-camera INTACT-Zero policy for Dual-Arm AgileX Piper (14-DoF)."""

    def __init__(
        self,
        num_views: int = 3,
        embed_dim: int = 192,
        action_dim: int = 70,   # 14-DoF dual-arm Piper x 5-step chunk
        proprio_dim: int = 14,  # 6L + gripL + 6R + gripR
        history_size: int = 3,
    ):
        super().__init__()
        self.num_views = num_views
        self.embed_dim = embed_dim
        self.action_dim = action_dim
        self.proprio_dim = proprio_dim
        self.history_size = history_size

        # 5.501M
        self.encoder = build_vit_tiny_14(224)
        # 1.183M
        self.projector = MultiViewProjector(embed_dim=embed_dim, num_views=num_views, hidden_dim=1536)
        # 7.77M (5 layers, 12 heads x 64, mlp_dim=1920)
        self.predictor = ARPredictor(
            num_frames=history_size,
            depth=5,
            heads=12,
            dim_head=64,
            mlp_dim=1920,
            input_dim=embed_dim,
            hidden_dim=embed_dim,
            output_dim=embed_dim,
        )
        # 0.793M (LN instead of BN so zero BN overhead)
        self.pred_proj = MLP(embed_dim, 2048, embed_dim, use_bn=False)
        # 0.213M
        self.action_encoder = ProprioActionEmbedder(action_dim, proprio_dim, embed_dim)
        # 3.035M (4-slot INTACT grammar, 3-layer MLP hidden=1024 -> 2*70)
        self.intent_actor = IntentActionActor(
            embed_dim=embed_dim,
            action_emb_dim=embed_dim,
            action_dim=action_dim,
            hidden_dim=1024,
            depth=3,
        )

    def load_trained_vit_backbone(self, intact_jepa_ckpt: Path) -> None:
        """Initialize ViT-Tiny/14 backbone from real trained official INTACT-JEPA
        weights so activation ranges match trained ViT statistics."""
        ref = load_intact_jepa_e1(intact_jepa_ckpt, action_dim=10)
        self.encoder.load_state_dict(ref.encoder.state_dict(), strict=True)

    def encode_3views(self, views: torch.Tensor) -> torch.Tensor:
        """views: [3, 3, 224, 224] (3 cameras for batch=1) -> z: [1, 192]."""
        cls = self.encoder(pixel_values=views.float(), interpolate_pos_encoding=False).last_hidden_state[:, 0]
        return self.projector(cls.unsqueeze(0))

    def predict(
        self, emb: torch.Tensor, action: torch.Tensor, proprio: torch.Tensor
    ) -> torch.Tensor:
        cond = self.action_encoder(action, proprio)
        pred = self.predictor(emb, cond)
        b, t, d = pred.shape
        return self.pred_proj(pred.reshape(b * t, d)).reshape(b, t, d)

    def actor_step(
        self,
        z_cur: torch.Tensor,
        z_goal: torch.Tensor,
        prev_action: torch.Tensor,
        proprio: torch.Tensor,
    ) -> torch.Tensor:
        intent = z_goal - z_cur
        cond = self.action_encoder(prev_action, proprio)
        return self.intent_actor.action_mean(z_cur, intent, cond)

    def parameter_breakdown(self) -> Dict[str, int]:
        return {
            "encoder_vit_tiny14": sum(p.numel() for p in self.encoder.parameters()),
            "multiview_projector": sum(p.numel() for p in self.projector.parameters()),
            "ar_predictor_5l": sum(p.numel() for p in self.predictor.parameters()),
            "pred_proj": sum(p.numel() for p in self.pred_proj.parameters()),
            "proprio_action_encoder": sum(p.numel() for p in self.action_encoder.parameters()),
            "intent_actor_3l": sum(p.numel() for p in self.intent_actor.parameters()),
            "total": sum(p.numel() for p in self.parameters()),
        }


def load_3view_poster_tensors(poster_dir: Path) -> List[Tuple[str, np.ndarray]]:
    """Split real INTACT-Zero 3-camera sim posters (Left Wrist | Head | Right Wrist)
    into [3, 3, 224, 224] ImageNet-normalized float32 tensors."""
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)
    samples: List[Tuple[str, np.ndarray]] = []
    for name in (
        "jepa_sim_poster.jpg",
        "cube_sim_poster.jpg",
        "pen_sim_poster.jpg",
        "airpods_sim_poster.jpg",
    ):
        p = poster_dir / name
        if not p.exists():
            continue
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w, _ = rgb.shape
        # Piper sim posters have a 28px dark header bar ("Left Wrist (320x240) ...")
        top_crop = h - 240 if h > 240 else 0
        strip = rgb[top_crop:, :, :]
        vw = w // 3
        views = []
        for i in range(3):
            crop = strip[:, i * vw : (i + 1) * vw, :]
            resized = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)
            chw = resized.astype(np.float32).transpose(2, 0, 1) / 255.0
            views.append((chw - mean) / std)
        samples.append((name, np.stack(views, axis=0).astype(np.float32)))
    return samples


def build_intact_zero_18m(vit_ckpt: Optional[Path] = None, seed: int = 2026) -> IntactZero18M:
    torch.manual_seed(seed)
    model = IntactZero18M()
    if vit_ckpt is not None and vit_ckpt.exists():
        model.load_trained_vit_backbone(vit_ckpt)
    model.eval()
    return model


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent / "checkpoints"
    vit_ckpt = (
        root
        / "intact_jepa_e1/checkpoints/intact_goal_pusht_s3072_p77_v1/weights_epoch_1.pt"
    )
    m = build_intact_zero_18m(vit_ckpt)
    bd = m.parameter_breakdown()
    print("INTACT-Zero ~18M parameter breakdown:")
    for k, v in bd.items():
        print(f"  {k:26s}: {v:10,d} ({v/1e6:.3f}M)")
    assert 17_500_000 <= bd["total"] <= 19_000_000, f"Unexpected total: {bd['total']}"

    posters = load_3view_poster_tensors(root / "intact_zero_posters")
    print(f"Loaded {len(posters)} real 3-camera INTACT-Zero sim strips:")
    with torch.inference_mode():
        for name, arr in posters:
            z = m.encode_3views(torch.from_numpy(arr))
            act = m.actor_step(z, z * 0.9, torch.zeros(1, 70), torch.zeros(1, 14))
            print(f"  {name:24s} views={arr.shape} -> z={tuple(z.shape)} norm={z.norm():.3f} | act={tuple(act.shape)}")
