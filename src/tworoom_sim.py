#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone pixel-exact TwoRoom-v1 simulator (faithful port of
stable-worldmodel==0.1.0 stable_worldmodel/envs/two_room/env.py + expert_policy.py,
with zero gymnasium/swm dependency).

Used for:
  1. Verifying official INTACT-JEPA (~20.95M) and SADL SharedJEPA (~8.99M)
     real closed-loop goal-reaching success rates in PyTorch FP32.
  2. Generating real in-distribution calibration frames/latents/actions
     (strictly disjoint from held-out evaluation episodes) for Hi3403 ATC IFMR.
  3. Measuring real closed-loop control degradation (SR + terminal distance +
     stepwise action RMSE) under Hi3403 quantized NPU simulation.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from intact_official import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    load_intact_jepa_e1,
    load_sadl_shared_jepa,
)


class TwoRoomSim:
    IMG_SIZE = 224
    BORDER_SIZE = 14
    WALL_CENTER = 112
    WALL_THICKNESS = 10
    AGENT_RADIUS = 7.0
    AGENT_SPEED = 5.0
    DOOR_CENTER_Y = 49.0
    DOOR_HALF_SIZE = 14.0
    SUCCESS_DIST = 16.0

    def __init__(self) -> None:
        y = torch.arange(self.IMG_SIZE, dtype=torch.float32)
        x = torch.arange(self.IMG_SIZE, dtype=torch.float32)
        self.grid_y, self.grid_x = torch.meshgrid(y, x, indexing="ij")
        self.agent_position = torch.tensor([60.0, 112.0], dtype=torch.float32)
        self.target_position = torch.tensor([164.0, 112.0], dtype=torch.float32)
        self._wall_mask, self._door_mask = self._build_masks()

    def _build_masks(self) -> Tuple[torch.Tensor, torch.Tensor]:
        H = W = self.IMG_SIZE
        half = self.WALL_THICKNESS // 2
        wall_stripe = (self.grid_x >= (self.WALL_CENTER - half)) & (
            self.grid_x <= (self.WALL_CENTER + half)
        )
        door_span = (self.grid_y >= (self.DOOR_CENTER_Y - self.DOOR_HALF_SIZE)) & (
            self.grid_y <= (self.DOOR_CENTER_Y + self.DOOR_HALF_SIZE)
        )
        door_mask = wall_stripe & door_span
        wall_mask = wall_stripe & (~door_span)
        bs = self.BORDER_SIZE
        t = 4
        wall_mask[:, bs - t : bs] = True
        wall_mask[:, W - bs : W - bs + t] = True
        wall_mask[bs - t : bs, :] = True
        wall_mask[H - bs : H - bs + t, :] = True
        return wall_mask, door_mask

    def _in_door(self, y_val: float, margin: float = 1.75) -> bool:
        return (self.DOOR_CENTER_Y - self.DOOR_HALF_SIZE - margin) <= y_val <= (
            self.DOOR_CENTER_Y + self.DOOR_HALF_SIZE + margin
        )

    def _apply_collisions(self, pos1: torch.Tensor, pos2: torch.Tensor) -> torch.Tensor:
        bs = float(self.BORDER_SIZE)
        r = self.AGENT_RADIUS
        x2 = min(max(float(pos2[0]), bs + r), self.IMG_SIZE - bs - r)
        y2 = min(max(float(pos2[1]), bs + r), self.IMG_SIZE - bs - r)
        pos2c = torch.tensor([x2, y2], dtype=torch.float32)

        half = self.WALL_THICKNESS // 2
        c = float(self.WALL_CENTER)
        eff_left = c - half - r
        eff_right = c + half + r
        x1 = float(pos1[0])
        if x1 < c:
            if float(pos2c[0]) > eff_left and not self._in_door(float(pos2c[1])):
                pos2c[0] = eff_left - 0.5
        else:
            if float(pos2c[0]) < eff_right and not self._in_door(float(pos2c[1])):
                pos2c[0] = eff_right + 0.5
        return pos2c

    def _valid_pos(self, pos: np.ndarray) -> bool:
        half = self.WALL_THICKNESS // 2
        wmin = self.WALL_CENTER - half - self.AGENT_RADIUS
        wmax = self.WALL_CENTER + half + self.AGENT_RADIUS
        return not (wmin <= float(pos[0]) <= wmax)

    def sample_start_and_target(
        self, rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray]:
        lo = float(self.BORDER_SIZE + self.AGENT_RADIUS + 2.0)
        hi = float(self.IMG_SIZE - self.BORDER_SIZE - self.AGENT_RADIUS - 2.0)
        while True:
            start = rng.uniform(lo, hi, size=2).astype(np.float32)
            if self._valid_pos(start):
                break
        while True:
            target = rng.uniform(lo, hi, size=2).astype(np.float32)
            if self._valid_pos(target) and np.linalg.norm(target - start) > 35.0:
                break
        return start, target

    def expert_action(
        self, agent_pos: np.ndarray, goal_pos: np.ndarray
    ) -> np.ndarray:
        agent_side = float(agent_pos[0]) > self.WALL_CENTER
        target_side = float(goal_pos[0]) > self.WALL_CENTER
        if agent_side != target_side:
            door = np.array([float(self.WALL_CENTER), self.DOOR_CENTER_Y], dtype=np.float32)
            waypoint = door if np.linalg.norm(door - agent_pos) > 10.5 else goal_pos
        else:
            waypoint = goal_pos
        direction = waypoint - agent_pos
        norm = float(np.linalg.norm(direction))
        if norm > 1e-8:
            direction = direction / norm
        else:
            direction = np.zeros(2, dtype=np.float32)
        return np.clip(direction, -1.0, 1.0).astype(np.float32)

    def reset(self, state: np.ndarray, goal_state: np.ndarray) -> None:
        self.agent_position = torch.as_tensor(state, dtype=torch.float32).clone()
        self.target_position = torch.as_tensor(goal_state, dtype=torch.float32).clone()

    def step(self, action: np.ndarray) -> Tuple[float, bool]:
        a = torch.as_tensor(action, dtype=torch.float32).clamp(-1.0, 1.0)
        pos_next = self.agent_position + a * self.AGENT_SPEED
        self.agent_position = self._apply_collisions(self.agent_position, pos_next)
        dist = float(torch.norm(self.agent_position - self.target_position))
        return dist, dist < self.SUCCESS_DIST

    def render_chw_uint8(self, agent_pos: Optional[torch.Tensor] = None) -> torch.Tensor:
        if agent_pos is None:
            agent_pos = self.agent_position
        H = W = self.IMG_SIZE
        img = torch.full((3, H, W), 255, dtype=torch.uint8)
        img[:, self._wall_mask] = 0
        dx = self.grid_x - float(agent_pos[0])
        dy = self.grid_y - float(agent_pos[1])
        dot = torch.exp(-(dx * dx + dy * dy) / (2.0 * self.AGENT_RADIUS ** 2))
        dot = (dot / dot.max().clamp_min(1e-8)).clamp(0.0, 1.0)
        out = img.to(torch.float32)
        rgb = (255.0, 0.0, 0.0)
        for c in range(3):
            out[c] = out[c] * (1.0 - dot) + rgb[c] * dot
        return out.to(torch.uint8)

    def render_normalized_tensor(
        self, agent_pos: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Return [1, 3, 224, 224] float32 ImageNet-normalized tensor matching eval.py."""
        img = self.render_chw_uint8(agent_pos).float() / 255.0
        mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
        return ((img - mean) / std).unsqueeze(0)

    def generate_reachable_episodes(
        self,
        num_episodes: int,
        seed: int = 42,
        goal_offset_steps: int = 25,
        prefix_steps: int = 5,
    ) -> List[Dict]:
        """Generate official-protocol reachable episodes (expert rollout with
        causal 5-step previous action prefix and goal 25 steps ahead)."""
        rng = np.random.default_rng(seed)
        episodes = []
        attempts = 0
        while len(episodes) < num_episodes and attempts < num_episodes * 20:
            attempts += 1
            init_pos, raw_target = self.sample_start_and_target(rng)
            self.reset(init_pos, raw_target)
            states = [self.agent_position.numpy().copy()]
            actions = []
            for _ in range(prefix_steps + goal_offset_steps + 2):
                a = self.expert_action(self.agent_position.numpy(), raw_target)
                a = np.clip(a + rng.normal(0.0, 0.05, size=2).astype(np.float32), -1.0, 1.0)
                self.step(a)
                actions.append(a)
                states.append(self.agent_position.numpy().copy())
            start_idx = prefix_steps
            goal_idx = prefix_steps + goal_offset_steps
            start_state = states[start_idx]
            goal_state = states[goal_idx]
            if float(np.linalg.norm(goal_state - start_state)) < 40.0:
                continue
            prev_block = np.concatenate(actions[start_idx - 5 : start_idx], axis=0).astype(
                np.float32
            )
            episodes.append(
                {
                    "episode_id": len(episodes),
                    "start_state": start_state,
                    "goal_state": goal_state,
                    "prev_action_raw": prev_block,  # (10,) = 5 x 2D
                    "expert_future_actions_raw": np.stack(
                        actions[start_idx : start_idx + 25], axis=0
                    ),
                    "cross_room": bool(
                        (start_state[0] < self.WALL_CENTER)
                        != (goal_state[0] < self.WALL_CENTER)
                    ),
                }
            )
        return episodes


def normalize_action_block(raw_block: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """raw_block: (10,) = 5 x 2D primitive actions."""
    m = np.tile(mean, 5)
    s = np.tile(std, 5)
    return ((raw_block - m) / s).astype(np.float32)


def unnormalize_action_block(norm_block: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    m = np.tile(mean, 5)
    s = np.tile(std, 5)
    return (norm_block * s + m).astype(np.float32)


def evaluate_policy_closed_loop(
    sim: TwoRoomSim,
    episodes: List[Dict],
    action_stats: Dict,
    plan_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, int], np.ndarray],
    horizon: int = 5,
    receding_horizon: int = 5,
    eval_budget: int = 50,
) -> Dict:
    """Run closed-loop Direct control matching official eval protocol.

    plan_fn(obs_tensor [1,3,224,224], goal_tensor [1,3,224,224],
            prev_action_norm [1,1,10], horizon) -> norm_plan [H, 10]
    """
    mean = np.asarray(action_stats["mean"], dtype=np.float32)
    std = np.asarray(action_stats["std"], dtype=np.float32)
    results = []
    for ep in episodes:
        sim.reset(ep["start_state"], ep["goal_state"])
        goal_tensor = sim.render_normalized_tensor(sim.target_position)
        prev_norm = normalize_action_block(ep["prev_action_raw"], mean, std)

        success = False
        steps_taken = 0
        min_dist = float(np.linalg.norm(ep["start_state"] - ep["goal_state"]))
        first_block_pred = None

        while steps_taken < eval_budget and not success:
            obs_tensor = sim.render_normalized_tensor(sim.agent_position)
            prev_t = torch.from_numpy(prev_norm).view(1, 1, 10)
            plan_norm = plan_fn(obs_tensor, goal_tensor, prev_t, horizon)  # [H, 10]
            if first_block_pred is None:
                first_block_pred = unnormalize_action_block(plan_norm[0], mean, std)

            blocks_to_run = min(receding_horizon, (eval_budget - steps_taken + 4) // 5)
            for b_idx in range(blocks_to_run):
                block_norm = plan_norm[b_idx]
                block_raw = unnormalize_action_block(block_norm, mean, std).reshape(5, 2)
                exec_raw = []
                for sub in range(5):
                    if steps_taken >= eval_budget:
                        break
                    a = np.clip(block_raw[sub], -1.0, 1.0)
                    dist, done = sim.step(a)
                    steps_taken += 1
                    min_dist = min(min_dist, dist)
                    exec_raw.append(a)
                    if done:
                        success = True
                        break
                if len(exec_raw) == 5:
                    prev_norm = normalize_action_block(
                        np.concatenate(exec_raw, axis=0), mean, std
                    )
                if success:
                    break

        final_dist = float(torch.norm(sim.agent_position - sim.target_position))
        results.append(
            {
                "episode_id": ep["episode_id"],
                "cross_room": ep["cross_room"],
                "success": success,
                "steps_taken": steps_taken,
                "final_dist": final_dist,
                "min_dist": min_dist,
                "first_block_pred_raw": first_block_pred.tolist()
                if first_block_pred is not None
                else None,
            }
        )

    sr = 100.0 * sum(r["success"] for r in results) / max(len(results), 1)
    cross = [r for r in results if r["cross_room"]]
    same = [r for r in results if not r["cross_room"]]
    return {
        "num_episodes": len(results),
        "successes": sum(r["success"] for r in results),
        "success_rate_pct": sr,
        "cross_room_sr_pct": 100.0 * sum(r["success"] for r in cross) / max(len(cross), 1),
        "same_room_sr_pct": 100.0 * sum(r["success"] for r in same) / max(len(same), 1),
        "mean_final_dist": float(np.mean([r["final_dist"] for r in results])),
        "median_final_dist": float(np.median([r["final_dist"] for r in results])),
        "episodes": results,
    }


def _demo_reproduce() -> None:
    root = Path(__file__).resolve().parent.parent / "checkpoints"
    sim = TwoRoomSim()
    episodes = sim.generate_reachable_episodes(num_episodes=20, seed=42)
    n_cross = sum(e["cross_room"] for e in episodes)
    print(f"Generated {len(episodes)} reachable TwoRoom-v1 episodes ({n_cross} cross-room, {len(episodes)-n_cross} same-room)")

    sadl_dir = root / "sadl_tworoom"
    action_stats = json.loads((sadl_dir / "action_stats.json").read_text())
    print("TwoRoom action_stats:", action_stats)

    # 1. Official SADL SharedJEPA (~8.99M)
    sadl, _ = load_sadl_shared_jepa(sadl_dir)

    def sadl_plan(obs_t, goal_t, prev_t, h):
        plan, _, _ = sadl.direct_plan(obs_t, goal_t, prev_t, horizon=h)
        return plan[0].numpy()

    res_sadl = evaluate_policy_closed_loop(
        sim, episodes, action_stats, sadl_plan, horizon=5, receding_horizon=5
    )
    print(
        f"[SADL SharedJEPA TwoRoom FP32 H5/RH5] SR={res_sadl['success_rate_pct']:.1f}% "
        f"({res_sadl['successes']}/{res_sadl['num_episodes']}) | "
        f"cross-room={res_sadl['cross_room_sr_pct']:.1f}% same-room={res_sadl['same_room_sr_pct']:.1f}% | "
        f"mean_final_dist={res_sadl['mean_final_dist']:.2f}px"
    )

    # 2. Official INTACT-JEPA E1 (~20.95M)
    jepa = load_intact_jepa_e1(
        root
        / "intact_jepa_e1/checkpoints/intact_goal_tworoom_s3072_p77_v1/weights_epoch_1.pt",
        action_dim=10,
    )

    def jepa_plan(obs_t, goal_t, prev_t, h):
        plan, _, _ = jepa.direct_plan(obs_t, goal_t, prev_t, horizon=h)
        return plan[0].numpy()

    res_jepa = evaluate_policy_closed_loop(
        sim, episodes, action_stats, jepa_plan, horizon=5, receding_horizon=5
    )
    print(
        f"[INTACT-JEPA E1 TwoRoom FP32 H5/RH5]  SR={res_jepa['success_rate_pct']:.1f}% "
        f"({res_jepa['successes']}/{res_jepa['num_episodes']}) | "
        f"cross-room={res_jepa['cross_room_sr_pct']:.1f}% same-room={res_jepa['same_room_sr_pct']:.1f}% | "
        f"mean_final_dist={res_jepa['mean_final_dist']:.2f}px"
    )


if __name__ == "__main__":
    _demo_reproduce()
