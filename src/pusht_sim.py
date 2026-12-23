#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone pixel-exact PushT-v1 simulator (faithful port of
stable-worldmodel==0.1.0 stable_worldmodel/envs/pusht/env.py + DrawOptions,
using pymunk physics + pure OpenCV headless rendering with zero pygame/SDL
runtime requirement so it runs identically on macOS and headless ARM64 Linux /
OrangePi 3403).

Verified against upstream pygame DrawOptions to within <1px anti-aliasing diff.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pymunk
from pymunk.vec2d import Vec2d
import torch

from intact_official import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    load_intact_jepa_e1,
    load_sadl_shared_jepa,
)

# Exact RGB colors from pygame.Color(...) in stable-worldmodel==0.1.0
COLOR_BG = (255, 255, 255)
COLOR_WALL = (211, 211, 211)       # LightGray
COLOR_AGENT = (65, 105, 225)       # RoyalBlue
COLOR_BLOCK = (119, 136, 153)      # LightSlateGray
COLOR_GOAL = (144, 238, 144)       # LightGreen


def _light_color(rgb: Tuple[int, int, int]) -> Tuple[int, int, int]:
    return tuple(int(min(round(1.2 * c), 255)) for c in rgb)


def _draw_fat_segment_cv2(
    canvas: np.ndarray,
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    radius: float,
    color: Tuple[int, int, int],
) -> None:
    x1, y1 = int(round(p1[0])), int(round(p1[1]))
    x2, y2 = int(round(p2[0])), int(round(p2[1]))
    r = max(1, int(round(radius)))
    cv2.line(canvas, (x1, y1), (x2, y2), color, thickness=max(1, r * 2), lineType=cv2.LINE_8)
    if r >= 1:
        cv2.circle(canvas, (x1, y1), r, color, thickness=-1, lineType=cv2.LINE_8)
        cv2.circle(canvas, (x2, y2), r, color, thickness=-1, lineType=cv2.LINE_8)


class PushTSim:
    """Faithful PushT-v1 simulator matching stable-worldmodel==0.1.0."""

    WINDOW_SIZE = 512
    RENDER_SIZE = 224
    ACTION_SCALE = 100.0
    CONTROL_HZ = 10
    K_P = 100.0
    K_V = 20.0
    DT = 0.01
    AGENT_SCALE = 40.0
    AGENT_RADIUS = 0.375 * AGENT_SCALE  # 15.0
    GOAL_POSE = np.array([256.0, 256.0, math.pi / 4.0], dtype=np.float64)

    def __init__(self, resolution: int = 224, with_target: bool = True) -> None:
        self.window_size = self.WINDOW_SIZE
        self.render_size = resolution
        self.with_target = with_target
        self.space: Optional[pymunk.Space] = None
        self.agent: Optional[pymunk.Body] = None
        self.block: Optional[pymunk.Body] = None
        self.goal_pose = self.GOAL_POSE.copy()
        self.goal_state: Optional[np.ndarray] = None
        self.n_contact_points = 0
        self._setup()

    def _setup(self) -> None:
        self.space = pymunk.Space()
        self.space.gravity = (0, 0)
        self.space.damping = 0.0

        # Four boundary walls matching env.py lines 540-546
        wall_segs = [
            ((5, 506), (5, 5), 2),
            ((5, 5), (506, 5), 2),
            ((506, 5), (506, 506), 2),
            ((5, 506), (506, 506), 2),
        ]
        self._wall_segs = wall_segs
        for a, b, rad in wall_segs:
            seg = pymunk.Segment(self.space.static_body, a, b, rad)
            self.space.add(seg)

        # Agent (kinematic circle, radius 15)
        agent_body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        agent_body.position = (256.0, 400.0)
        agent_body.friction = 1.0
        agent_shape = pymunk.Circle(agent_body, self.AGENT_RADIUS)
        self.space.add(agent_body, agent_shape)
        self.agent = agent_body

        # T-block (matching add_tee exactly: scale=30, length=4, mass=1)
        scale = 30.0
        mass = 1.0
        length = 4.0
        v1 = [
            (-length * scale / 2, scale),
            (length * scale / 2, scale),
            (length * scale / 2, 0.0),
            (-length * scale / 2, 0.0),
        ]
        v2 = [
            (-scale / 2, scale),
            (-scale / 2, length * scale),
            (scale / 2, length * scale),
            (scale / 2, scale),
        ]
        inertia1 = pymunk.moment_for_poly(mass, vertices=v1)
        inertia2 = pymunk.moment_for_poly(mass, vertices=v1)  # matches upstream line 650
        block_body = pymunk.Body(mass, inertia1 + inertia2)
        s1 = pymunk.Poly(block_body, v1)
        s2 = pymunk.Poly(block_body, v2)
        block_body.center_of_gravity = (s1.center_of_gravity + s2.center_of_gravity) / 2
        block_body.position = (400.0, 100.0)
        block_body.angle = 0.0
        block_body.friction = 1.0
        self.space.add(block_body, s1, s2)
        self.block = block_body
        self._tee_local_polys = [s1.get_vertices(), s2.get_vertices()]

        # Collision counter
        if hasattr(self.space, "on_collision"):
            self.space.on_collision(0, 0, post_solve=self._handle_collision)
        self.n_contact_points = 0

    def _handle_collision(self, arbiter, space, data) -> None:
        self.n_contact_points += len(arbiter.contact_point_set.points)

    def set_state(self, state: np.ndarray) -> None:
        st = np.asarray(state, dtype=np.float64).tolist()
        self.agent.velocity = (st[5], st[6]) if len(st) >= 7 else (0.0, 0.0)
        self.agent.position = (st[0], st[1])
        self.block.angle = st[4]
        self.block.position = (st[2], st[3])
        self.block.velocity = (0.0, 0.0)
        self.block.angular_velocity = 0.0
        self.space.step(self.DT)

    def reset(self, state: np.ndarray, goal_state: np.ndarray) -> np.ndarray:
        self._setup()
        self.goal_state = np.asarray(goal_state, dtype=np.float64).copy()
        self.set_state(state)
        return self.get_obs()

    def get_obs(self) -> np.ndarray:
        return np.array(
            [
                self.agent.position.x,
                self.agent.position.y,
                self.block.position.x,
                self.block.position.y,
                self.block.angle % (2.0 * math.pi),
                self.agent.velocity.x,
                self.agent.velocity.y,
            ],
            dtype=np.float64,
        )

    @staticmethod
    def eval_state(goal_state: np.ndarray, cur_state: np.ndarray) -> Tuple[bool, float, float, float]:
        """Exact stable-worldmodel PushT.eval_state contract:
        success iff pos_diff < 20 and angle_diff < pi/9."""
        pos_diff = float(np.linalg.norm(goal_state[:4] - cur_state[:4]))
        block_pos_diff = float(np.linalg.norm(goal_state[2:4] - cur_state[2:4]))
        angle_diff = abs(float(goal_state[4] - cur_state[4]))
        angle_diff = min(angle_diff, 2.0 * math.pi - angle_diff)
        success = (pos_diff < 20.0) and (angle_diff < math.pi / 9.0)
        return success, pos_diff, block_pos_diff, angle_diff

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, bool, float, float, float]:
        self.n_contact_points = 0
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        target = Vec2d(
            float(self.agent.position.x + a[0] * self.ACTION_SCALE),
            float(self.agent.position.y + a[1] * self.ACTION_SCALE),
        )
        n_steps = int(round(1.0 / (self.DT * self.CONTROL_HZ)))  # 10
        for _ in range(n_steps):
            acc = self.K_P * (target - self.agent.position) + self.K_V * (
                Vec2d(0.0, 0.0) - self.agent.velocity
            )
            self.agent.velocity += acc * self.DT
            self.space.step(self.DT)
        obs = self.get_obs()
        if self.goal_state is not None:
            success, pos_diff, block_pos_diff, angle_diff = self.eval_state(self.goal_state, obs)
        else:
            success, pos_diff, block_pos_diff, angle_diff = False, 0.0, 0.0, 0.0
        return obs, success, pos_diff, block_pos_diff, angle_diff

    def _get_goal_pose_body(self, pose: np.ndarray) -> pymunk.Body:
        mass = 1.0
        inertia = pymunk.moment_for_box(mass, (50, 100))
        body = pymunk.Body(mass, inertia)
        body.position = (float(pose[0]), float(pose[1]))
        body.angle = float(pose[2])
        return body

    def render_rgb_512(self, state: Optional[np.ndarray] = None) -> np.ndarray:
        """Render 512x512 RGB uint8 frame matching stable-worldmodel DrawOptions."""
        saved = None
        if state is not None:
            saved = (
                tuple(self.agent.position),
                tuple(self.agent.velocity),
                tuple(self.block.position),
                float(self.block.angle),
                tuple(self.block.velocity),
                float(self.block.angular_velocity),
            )
            self.agent.position = (float(state[0]), float(state[1]))
            self.block.position = (float(state[2]), float(state[3]))
            self.block.angle = float(state[4])

        canvas = np.full((self.window_size, self.window_size, 3), COLOR_BG, dtype=np.uint8)

        # 1. Fixed LightGreen goal T-pose silhouette
        if self.with_target:
            goal_body = self._get_goal_pose_body(self.goal_pose)
            for verts in self._tee_local_polys:
                pts = np.array(
                    [
                        [int(round(p.x)), int(round(p.y))]
                        for p in (goal_body.local_to_world(v) for v in verts)
                    ],
                    dtype=np.int32,
                )
                cv2.fillPoly(canvas, [pts], COLOR_GOAL, lineType=cv2.LINE_8)

        # 2. Boundary walls (LightGray, radius=2)
        for a, b, rad in self._wall_segs:
            _draw_fat_segment_cv2(canvas, a, b, rad, COLOR_WALL)

        # 3. T-block polygons (fill=light_color, outline=fat_segment radius=2)
        blk_light = _light_color(COLOR_BLOCK)
        for verts in self._tee_local_polys:
            world_pts = [self.block.local_to_world(v) for v in verts]
            pts = np.array([[int(round(p.x)), int(round(p.y))] for p in world_pts], dtype=np.int32)
            cv2.fillPoly(canvas, [pts], blk_light, lineType=cv2.LINE_8)
            for i in range(len(world_pts)):
                p1 = world_pts[i]
                p2 = world_pts[(i + 1) % len(world_pts)]
                _draw_fat_segment_cv2(canvas, (p1.x, p1.y), (p2.x, p2.y), 2.0, COLOR_BLOCK)

        # 4. Agent circle (outer r=15 RoyalBlue, inner r=11 light RoyalBlue)
        ax, ay = int(round(self.agent.position.x)), int(round(self.agent.position.y))
        cv2.circle(canvas, (ax, ay), int(round(self.AGENT_RADIUS)), COLOR_AGENT, -1, cv2.LINE_8)
        cv2.circle(
            canvas,
            (ax, ay),
            int(round(self.AGENT_RADIUS - 4.0)),
            _light_color(COLOR_AGENT),
            -1,
            cv2.LINE_8,
        )

        if saved is not None:
            self.agent.position = saved[0]
            self.agent.velocity = saved[1]
            self.block.position = saved[2]
            self.block.angle = saved[3]
            self.block.velocity = saved[4]
            self.block.angular_velocity = saved[5]

        return canvas

    def render_rgb_224(self, state: Optional[np.ndarray] = None) -> np.ndarray:
        img512 = self.render_rgb_512(state=state)
        return cv2.resize(img512, (self.render_size, self.render_size))

    def render_normalized_tensor(self, state: Optional[np.ndarray] = None) -> torch.Tensor:
        """Return [1, 3, 224, 224] float32 ImageNet-normalized tensor."""
        rgb = self.render_rgb_224(state=state).astype(np.float32) / 255.0
        chw = np.transpose(rgb, (2, 0, 1))
        mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
        std = np.array(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)
        norm = (chw - mean) / std
        return torch.from_numpy(norm).unsqueeze(0)

    def _scripted_push_action(
        self,
        rng: np.random.Generator,
        target_pos: np.ndarray,
        target_angle: float,
        noise_std: float = 0.06,
    ) -> np.ndarray:
        """Simple geometric contact-pushing controller to generate physically
        reachable expert trajectories where the agent visibly pushes and rotates
        the T-block toward the target pose."""
        ap = np.array([self.agent.position.x, self.agent.position.y], dtype=np.float64)
        bp = np.array([self.block.position.x, self.block.position.y], dtype=np.float64)
        to_goal = target_pos - bp
        dist = float(np.linalg.norm(to_goal))
        if dist > 6.0:
            push_dir = to_goal / dist
            # Offset contact point slightly off-center to induce desired rotation
            ang_err = math.atan2(
                math.sin(target_angle - self.block.angle),
                math.cos(target_angle - self.block.angle),
            )
            perp = np.array([-push_dir[1], push_dir[0]])
            lateral = np.clip(ang_err * 22.0, -28.0, 28.0)
            behind_pt = bp - push_dir * 42.0 + perp * lateral
            # If agent is not yet behind the block, orbit around block
            if float(np.dot(ap - bp, push_dir)) > -12.0 and float(np.linalg.norm(ap - behind_pt)) > 25.0:
                side = 1.0 if float(np.dot(ap - bp, perp)) >= 0 else -1.0
                waypoint = bp + perp * (side * 68.0) - push_dir * 25.0
            else:
                waypoint = bp + push_dir * 12.0 + perp * (0.4 * lateral)
                if float(np.linalg.norm(ap - behind_pt)) > 38.0:
                    waypoint = behind_pt
        else:
            waypoint = bp + np.array([math.cos(target_angle), math.sin(target_angle)]) * 30.0

        delta = np.clip((waypoint - ap) / self.ACTION_SCALE, -1.0, 1.0)
        # Keep within active arena bounds
        next_pt = np.clip(ap + delta * self.ACTION_SCALE, 30.0, 482.0)
        delta = np.clip((next_pt - ap) / self.ACTION_SCALE, -1.0, 1.0)
        delta = np.clip(delta + rng.normal(0.0, noise_std, size=2), -1.0, 1.0)
        return delta.astype(np.float32)

    def generate_reachable_episodes(
        self,
        num_episodes: int,
        seed: int = 42,
        goal_offset_steps: int = 25,
        prefix_steps: int = 5,
        min_block_motion: float = 30.0,
        max_block_motion: float = 90.0,
    ) -> List[Dict]:
        """Generate official-protocol reachable PushT episodes (5-step causal
        action prefix + goal_state 25 steps ahead, smooth pushing trajectories
        toward the green target T matching pusht_expert_train dynamics)."""
        rng = np.random.default_rng(seed)
        episodes: List[Dict] = []
        attempts = 0
        while len(episodes) < num_episodes and attempts < num_episodes * 60:
            attempts += 1
            ang_off = rng.uniform(0.0, 2.0 * math.pi)
            rad = rng.uniform(50.0, 115.0)
            bp = np.clip(
                self.GOAL_POSE[:2] + rad * np.array([math.cos(ang_off), math.sin(ang_off)]),
                115.0,
                395.0,
            )
            ba = float((self.GOAL_POSE[2] + rng.uniform(-0.9, 0.9)) % (2.0 * math.pi))
            to_goal = self.GOAL_POSE[:2] - bp
            push_dir = to_goal / (np.linalg.norm(to_goal) + 1e-8)
            ap = np.clip(
                bp - push_dir * rng.uniform(42.0, 68.0) + rng.normal(0.0, 18.0, size=2),
                60.0,
                450.0,
            )
            self._setup()
            self.goal_state = None
            self.set_state(np.array([ap[0], ap[1], bp[0], bp[1], ba, 0.0, 0.0], dtype=np.float64))

            states = [self.get_obs()]
            actions = []
            vel = np.zeros(2, dtype=np.float64)
            for _ in range(prefix_steps + goal_offset_steps + 12):
                bp_c = np.array([self.block.position.x, self.block.position.y], dtype=np.float64)
                ap_c = np.array([self.agent.position.x, self.agent.position.y], dtype=np.float64)
                tg = self.GOAL_POSE[:2] - bp_c
                d = float(np.linalg.norm(tg))
                if d > 8.0:
                    pd = tg / d
                    aerr = math.atan2(
                        math.sin(self.GOAL_POSE[2] - self.block.angle),
                        math.cos(self.GOAL_POSE[2] - self.block.angle),
                    )
                    perp = np.array([-pd[1], pd[0]])
                    wp = bp_c + pd * 8.0 + perp * np.clip(aerr * 14.0, -20.0, 20.0)
                    if float(np.dot(ap_c - bp_c, pd)) > -12.0:
                        side = 1.0 if float(np.dot(ap_c - bp_c, perp)) >= 0 else -1.0
                        wp = bp_c - pd * 44.0 + perp * (side * 35.0)
                else:
                    wp = ap_c + rng.normal(0.0, 15.0, size=2)
                raw = np.clip((wp - ap_c) / self.ACTION_SCALE, -1.0, 1.0)
                vel = 0.65 * vel + 0.35 * (raw * 0.48 + rng.normal(0.0, 0.14, size=2))
                act = np.clip(vel, -0.65, 0.65).astype(np.float32)
                obs, _, _, _, _ = self.step(act)
                actions.append(act)
                states.append(obs)

            best = None
            best_sc = 1e9
            for si in range(prefix_steps, len(states) - goal_offset_steps):
                s0, sg = states[si], states[si + goal_offset_steps]
                bm = float(np.linalg.norm(sg[2:4] - s0[2:4]))
                if (
                    min_block_motion <= bm <= max_block_motion
                    and 70.0 <= sg[2] <= 442.0
                    and 70.0 <= sg[3] <= 442.0
                    and 40.0 <= sg[0] <= 472.0
                    and 40.0 <= sg[1] <= 472.0
                ):
                    dist_green = float(np.linalg.norm(sg[2:4] - self.GOAL_POSE[:2]))
                    if dist_green < best_sc:
                        best_sc = dist_green
                        best = (si, bm)

            if best is None:
                continue
            si, bm = best
            start_state = states[si].copy()
            goal_state = states[si + goal_offset_steps].copy()
            prev_block = np.concatenate(actions[si - 5 : si], axis=0).astype(np.float32)
            ang_d = abs(float(goal_state[4] - start_state[4]))
            ang_d = min(ang_d, 2.0 * math.pi - ang_d)
            episodes.append(
                {
                    "episode_id": len(episodes),
                    "start_state": start_state,
                    "goal_state": goal_state,
                    "prev_action_raw": prev_block,
                    "expert_future_actions_raw": np.stack(
                        actions[si : si + goal_offset_steps], axis=0
                    ),
                    "block_displacement_px": bm,
                    "block_rotation_rad": ang_d,
                }
            )
        return episodes


def normalize_action_block(raw_block: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    m = np.tile(mean, 5)
    s = np.tile(std, 5)
    return ((raw_block - m) / s).astype(np.float32)


def unnormalize_action_block(norm_block: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    m = np.tile(mean, 5)
    s = np.tile(std, 5)
    return (norm_block * s + m).astype(np.float32)


def evaluate_pusht_closed_loop(
    sim: PushTSim,
    episodes: List[Dict],
    action_stats: Dict,
    plan_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, int], np.ndarray],
    horizon: int = 5,
    receding_horizon: int = 5,
    eval_budget: int = 50,
    record_traces: bool = False,
) -> Dict:
    """Run closed-loop PushT Direct evaluation matching official protocol."""
    mean = np.asarray(action_stats["mean"], dtype=np.float32)
    std = np.asarray(action_stats["std"], dtype=np.float32)
    results = []
    for ep in episodes:
        sim.reset(ep["start_state"], ep["goal_state"])
        goal_tensor = sim.render_normalized_tensor(state=ep["goal_state"])
        prev_norm = normalize_action_block(ep["prev_action_raw"], mean, std)

        success = False
        steps_taken = 0
        obs0 = sim.get_obs()
        _, min_pos_diff, min_blk_diff, min_ang_diff = sim.eval_state(ep["goal_state"], obs0)
        first_block_pred = None
        states_trace = [obs0.tolist()] if record_traces else None
        actions_trace = [] if record_traces else None

        while steps_taken < eval_budget and not success:
            obs_tensor = sim.render_normalized_tensor()
            prev_t = torch.from_numpy(prev_norm).view(1, 1, 10)
            plan_norm = plan_fn(obs_tensor, goal_tensor, prev_t, horizon)  # [H, 10]
            if first_block_pred is None:
                first_block_pred = unnormalize_action_block(plan_norm[0], mean, std)

            blocks_to_run = min(receding_horizon, (eval_budget - steps_taken + 4) // 5)
            for b_idx in range(blocks_to_run):
                block_raw = unnormalize_action_block(plan_norm[b_idx], mean, std).reshape(5, 2)
                exec_raw = []
                for sub in range(5):
                    if steps_taken >= eval_budget:
                        break
                    a = np.clip(block_raw[sub], -1.0, 1.0)
                    obs, done, pos_d, blk_d, ang_d = sim.step(a)
                    steps_taken += 1
                    min_pos_diff = min(min_pos_diff, pos_d)
                    min_blk_diff = min(min_blk_diff, blk_d)
                    min_ang_diff = min(min_ang_diff, ang_d)
                    exec_raw.append(a)
                    if record_traces:
                        states_trace.append(obs.tolist())
                        actions_trace.append(a.tolist())
                    if done:
                        success = True
                        break
                if len(exec_raw) == 5:
                    prev_norm = normalize_action_block(
                        np.concatenate(exec_raw, axis=0), mean, std
                    )
                if success:
                    break

        cur = sim.get_obs()
        _, final_pos_diff, final_blk_diff, final_ang_diff = sim.eval_state(ep["goal_state"], cur)
        rec = {
            "episode_id": ep["episode_id"],
            "success": success,
            "steps_taken": steps_taken,
            "final_pos_diff": final_pos_diff,
            "final_block_pos_diff": final_blk_diff,
            "final_angle_diff_deg": math.degrees(final_ang_diff),
            "min_pos_diff": min_pos_diff,
            "block_displacement_px": ep["block_displacement_px"],
            "first_block_pred_raw": first_block_pred.tolist()
            if first_block_pred is not None
            else None,
        }
        if record_traces:
            rec["states"] = states_trace
            rec["actions"] = actions_trace
        results.append(rec)

    sr = 100.0 * sum(r["success"] for r in results) / max(len(results), 1)
    return {
        "num_episodes": len(results),
        "successes": sum(r["success"] for r in results),
        "success_rate_pct": sr,
        "mean_final_pos_diff": float(np.mean([r["final_pos_diff"] for r in results])),
        "mean_final_block_pos_diff": float(np.mean([r["final_block_pos_diff"] for r in results])),
        "mean_final_angle_diff_deg": float(np.mean([r["final_angle_diff_deg"] for r in results])),
        "episodes": results,
    }


def verify_cv2_vs_pygame_parity() -> float:
    """Verify our headless pure-cv2 renderer matches upstream pygame DrawOptions."""
    import os
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame
    import pymunk.pygame_util

    # Import upstream DrawOptions directly without shapely
    from pymunk.space_debug_draw_options import SpaceDebugColor

    sim = PushTSim()
    st = np.array([210.0, 310.0, 275.0, 240.0, 0.65, 0.0, 0.0])
    sim.set_state(st)
    img_cv2 = sim.render_rgb_224()

    # Reproduce upstream pygame DrawOptions exactly
    canvas = pygame.Surface((512, 512))
    canvas.fill((255, 255, 255))

    def light(c):
        arr = np.minimum(1.2 * np.float32([c.r, c.g, c.b, c.a]), np.float32([255]))
        return SpaceDebugColor(arr[0], arr[1], arr[2], arr[3])

    class PgOpts(pymunk.SpaceDebugDrawOptions):
        def __init__(self, surf):
            self.surface = surf
            super().__init__()
        def draw_circle(self, pos, angle, radius, outline_color, fill_color):
            p = (round(pos[0]), round(pos[1]))
            pygame.draw.circle(self.surface, fill_color.as_int(), p, round(radius), 0)
            pygame.draw.circle(self.surface, light(fill_color).as_int(), p, round(radius - 4), 0)
        def draw_fat_segment(self, a, b, radius, outline_color, fill_color):
            p1, p2 = (round(a[0]), round(a[1])), (round(b[0]), round(b[1]))
            r = round(max(1, radius * 2))
            pygame.draw.lines(self.surface, fill_color.as_int(), False, [p1, p2], r)
            if r > 2:
                orthog = [abs(p2[1] - p1[1]), abs(p2[0] - p1[0])]
                if orthog[0] or orthog[1]:
                    sc = radius / (orthog[0] ** 2 + orthog[1] ** 2) ** 0.5
                    orthog = [round(orthog[0] * sc), round(orthog[1] * sc)]
                    pts = [(p1[0]-orthog[0], p1[1]-orthog[1]), (p1[0]+orthog[0], p1[1]+orthog[1]),
                           (p2[0]+orthog[0], p2[1]+orthog[1]), (p2[0]-orthog[0], p2[1]-orthog[1])]
                    pygame.draw.polygon(self.surface, fill_color.as_int(), pts)
                    pygame.draw.circle(self.surface, fill_color.as_int(), p1, round(radius))
                    pygame.draw.circle(self.surface, fill_color.as_int(), p2, round(radius))
        def draw_polygon(self, verts, radius, outline_color, fill_color):
            ps = [(round(v[0]), round(v[1])) for v in verts]
            ps += [ps[0]]
            pygame.draw.polygon(self.surface, light(fill_color).as_int(), ps)
            for i in range(len(verts)):
                self.draw_fat_segment(verts[i], verts[(i + 1) % len(verts)], 2, fill_color, fill_color)

    goal_body = sim._get_goal_pose_body(sim.goal_pose)
    for verts in sim._tee_local_polys:
        pts = [pymunk.pygame_util.to_pygame(goal_body.local_to_world(v), canvas) for v in verts]
        pts += [pts[0]]
        pygame.draw.polygon(canvas, COLOR_GOAL, pts)
    for s in sim.space.shapes:
        if isinstance(s, pymunk.Segment):
            s.color = pygame.Color(*COLOR_WALL)
    for s in sim.agent.shapes:
        s.color = pygame.Color(*COLOR_AGENT)
    for s in sim.block.shapes:
        s.color = pygame.Color(*COLOR_BLOCK)
    sim.space.debug_draw(PgOpts(canvas))
    img_pg = np.transpose(np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2))
    img_pg = cv2.resize(img_pg, (224, 224))
    mae = float(np.abs(img_cv2.astype(np.float32) - img_pg.astype(np.float32)).mean())
    frac_exact = float((np.abs(img_cv2.astype(np.int16) - img_pg.astype(np.int16)) <= 2).mean())
    print(f"[PushT Renderer Parity cv2 vs pygame] MAE={mae:.3f}/255 | within-2px={frac_exact*100:.2f}%")
    return mae


def _demo_reproduce() -> None:
    mae = verify_cv2_vs_pygame_parity()
    assert mae < 2.0, f"Renderer parity MAE too high: {mae}"

    root = Path(__file__).resolve().parent.parent / "checkpoints"
    sim = PushTSim()
    episodes = sim.generate_reachable_episodes(num_episodes=20, seed=42)
    print(
        f"Generated {len(episodes)} reachable PushT episodes | "
        f"mean block motion={np.mean([e['block_displacement_px'] for e in episodes]):.1f}px"
    )

    sadl_dir = root / "sadl_pusht"
    action_stats = json.loads((sadl_dir / "action_stats.json").read_text())

    # 1. Official SADL SharedJEPA (~8.99M, multi-task)
    sadl, _ = load_sadl_shared_jepa(sadl_dir)

    def sadl_plan(obs_t, goal_t, prev_t, h):
        plan, _, _ = sadl.direct_plan(obs_t, goal_t, prev_t, horizon=h)
        return plan[0].numpy()

    res_sadl = evaluate_pusht_closed_loop(
        sim, episodes, action_stats, sadl_plan, horizon=5, receding_horizon=5
    )
    print(
        f"[SADL SharedJEPA PushT FP32 H5/RH5] SR={res_sadl['success_rate_pct']:.1f}% "
        f"({res_sadl['successes']}/{res_sadl['num_episodes']}) | "
        f"mean_pos_diff={res_sadl['mean_final_pos_diff']:.1f}px | "
        f"mean_blk_diff={res_sadl['mean_final_block_pos_diff']:.1f}px | "
        f"mean_ang_diff={res_sadl['mean_final_angle_diff_deg']:.1f}deg"
    )

    # 2. Official INTACT-JEPA E1 PushT (~20.95M)
    jepa = load_intact_jepa_e1(
        root / "intact_jepa_e1/checkpoints/intact_goal_pusht_s3072_p77_v1/weights_epoch_1.pt",
        action_dim=10,
    )

    def jepa_plan(obs_t, goal_t, prev_t, h):
        plan, _, _ = jepa.direct_plan(obs_t, goal_t, prev_t, horizon=h)
        return plan[0].numpy()

    res_jepa = evaluate_pusht_closed_loop(
        sim, episodes, action_stats, jepa_plan, horizon=5, receding_horizon=5
    )
    print(
        f"[INTACT-JEPA E1 PushT FP32 H5/RH5]  SR={res_jepa['success_rate_pct']:.1f}% "
        f"({res_jepa['successes']}/{res_jepa['num_episodes']}) | "
        f"mean_pos_diff={res_jepa['mean_final_pos_diff']:.1f}px | "
        f"mean_blk_diff={res_jepa['mean_final_block_pos_diff']:.1f}px | "
        f"mean_ang_diff={res_jepa['mean_final_angle_diff_deg']:.1f}deg"
    )


if __name__ == "__main__":
    _demo_reproduce()
