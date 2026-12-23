#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Self-contained LIVE OrangePi 3403 (Hi3403/SS928) silicon verification and
closed-loop TwoRoom-v1 + PushT-v1 benchmark driver.

Zero PyTorch / ONNXRuntime dependency: uses only Python stdlib + numpy + cv2 +
pymunk (bundled for aarch64 cp310 in ./py_deps) and drives resident Hi3403 .om
models through intact_hi3403_runner.aarch64 --serve.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Allow loading bundled aarch64 pymunk wheel without touching system Python
_HERE = Path(__file__).resolve().parent
if (_HERE / "py_deps").exists():
    sys.path.insert(0, str(_HERE / "py_deps"))

import pymunk
from pymunk.vec2d import Vec2d

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

COLOR_BG = (255, 255, 255)
COLOR_WALL = (211, 211, 211)
COLOR_AGENT = (65, 105, 225)
COLOR_BLOCK = (119, 136, 153)
COLOR_GOAL = (144, 238, 144)


def compute_metrics(dev: np.ndarray, ref: np.ndarray) -> Dict[str, float]:
    a = np.asarray(dev, dtype=np.float64).ravel()
    b = np.asarray(ref, dtype=np.float64).ravel()
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    dot = float(np.dot(a, b))
    cos = dot / max(na * nb, 1e-12)
    lsq = dot / max(nb * nb, 1e-12)
    diff = a - b
    rel_l2 = float(np.linalg.norm(diff)) / max(nb, 1e-12)
    max_err = float(np.max(np.abs(diff))) if diff.size else 0.0
    rmse = float(np.sqrt(np.mean(diff * diff))) if diff.size else 0.0
    return {
        "cosine": cos,
        "lsq_gain": lsq,
        "norm_ratio": na / max(nb, 1e-12),
        "relative_l2": rel_l2,
        "max_abs_err": max_err,
        "rmse": rmse,
    }


def pack_strided_f32(arr: np.ndarray, meta: Dict[str, Any]) -> bytes:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    target_bytes = int(meta["size"])
    stride = int(meta["stride"])
    if a.nbytes == target_bytes:
        return a.tobytes()
    dims = meta.get("dims") or list(a.shape)
    last_dim = int(dims[-1])
    rows = int(np.prod(dims[:-1])) if len(dims) > 1 else 1
    stride_f32 = stride // 4
    buf = np.zeros((rows, stride_f32), dtype=np.float32)
    buf[:, :last_dim] = a.reshape(rows, last_dim)
    return buf.tobytes()


def unpack_strided_f32(raw: bytes, meta: Dict[str, Any], logical_shape: Tuple[int, ...]) -> np.ndarray:
    expected = int(np.prod(logical_shape))
    arr = np.frombuffer(raw, dtype=np.float32)
    if arr.size == expected:
        return arr.reshape(logical_shape).copy()
    dims = meta.get("dims") or list(logical_shape)
    last_dim = int(dims[-1])
    rows = int(np.prod(dims[:-1])) if len(dims) > 1 else 1
    stride_f32 = int(meta["stride"]) // 4
    if arr.size >= rows * stride_f32 and stride_f32 >= last_dim:
        unpacked = arr[: rows * stride_f32].reshape(rows, stride_f32)[:, :last_dim]
        if unpacked.size == expected:
            return unpacked.reshape(logical_shape).copy()
    return arr[:expected].reshape(logical_shape).copy()


class PersistentNpuClient:
    """Drives intact_hi3403_runner --serve over stdin/stdout binary RPC."""

    def __init__(self, runner_bin: Path, enc_om: Path, act_om: Path, pred_om: Path):
        self.runner_bin = runner_bin.resolve()
        self.oms = [enc_om, act_om, pred_om]
        self.descs = [self._inspect(p) for p in self.oms]
        self.in_maps = [{inp["name"]: inp for inp in d["inputs"]} for d in self.descs]
        cmd = [
            str(runner_bin),
            "--serve",
            "--encoder-om", str(enc_om),
            "--actor-om", str(act_om),
            "--predictor-om", str(pred_om),
        ]
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0
        )

    def _inspect(self, om_path: Path) -> Dict[str, Any]:
        out = subprocess.check_output(
            [str(self.runner_bin), "--inspect", "--encoder-om", str(om_path)],
            text=True,
        )
        for line in reversed(out.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                return json.loads(line)
        raise RuntimeError(f"Failed to parse --inspect output for {om_path}")

    def call(
        self,
        slot: int,
        inputs: Dict[str, np.ndarray],
        out_shape: Tuple[int, ...],
        req_flags: int = 0,
    ) -> Tuple[np.ndarray, float, bytes]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        in_map = self.in_maps[slot]
        pkt = bytearray(struct.pack("<III", slot, req_flags, len(inputs)))
        for name, arr in inputs.items():
            nb = name.encode("utf-8")
            packed = pack_strided_f32(arr, in_map[name])
            pkt += struct.pack("<I", len(nb)) + nb + struct.pack("<I", len(packed)) + packed
        self.proc.stdin.write(pkt)
        self.proc.stdin.flush()

        hdr = self.proc.stdout.read(16)
        if len(hdr) != 16:
            raise RuntimeError(f"Short RPC header from runner ({len(hdr)} bytes)")
        status, hw_ms, out_len = struct.unpack("<IdI", hdr)
        if status != 0:
            raise RuntimeError(f"Runner RPC error status={status} on slot={slot}")
        raw = self.proc.stdout.read(out_len)
        if len(raw) != out_len:
            raise RuntimeError(f"Short RPC payload from runner ({len(raw)} vs {out_len})")
        arr_out = unpack_strided_f32(raw, self.descs[slot]["outputs"][0], out_shape)
        return arr_out, float(hw_ms), raw

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write(struct.pack("<III", 0xFFFFFFFF, 0, 0))
                self.proc.stdin.flush()
            except Exception:
                pass
            self.proc.wait(timeout=15)


# ---------------------------------------------------------------------------
# Pure-NumPy exact TwoRoom-v1 simulator (zero PyTorch)
# ---------------------------------------------------------------------------

class PureTwoRoomSim:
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
        y = np.arange(self.IMG_SIZE, dtype=np.float32)
        x = np.arange(self.IMG_SIZE, dtype=np.float32)
        self.grid_y, self.grid_x = np.meshgrid(y, x, indexing="ij")
        half = self.WALL_THICKNESS // 2
        wall_stripe = (self.grid_x >= (self.WALL_CENTER - half)) & (self.grid_x <= (self.WALL_CENTER + half))
        door_span = (self.grid_y >= (self.DOOR_CENTER_Y - self.DOOR_HALF_SIZE)) & (self.grid_y <= (self.DOOR_CENTER_Y + self.DOOR_HALF_SIZE))
        wall_mask = wall_stripe & (~door_span)
        bs, t = self.BORDER_SIZE, 4
        wall_mask[:, bs - t : bs] = True
        wall_mask[:, self.IMG_SIZE - bs : self.IMG_SIZE - bs + t] = True
        wall_mask[bs - t : bs, :] = True
        wall_mask[self.IMG_SIZE - bs : self.IMG_SIZE - bs + t, :] = True
        self._wall_mask = wall_mask
        self.agent_pos = np.array([60.0, 112.0], dtype=np.float32)
        self.target_pos = np.array([164.0, 112.0], dtype=np.float32)

    def _in_door(self, y_val: float, margin: float = 1.75) -> bool:
        return (self.DOOR_CENTER_Y - self.DOOR_HALF_SIZE - margin) <= y_val <= (self.DOOR_CENTER_Y + self.DOOR_HALF_SIZE + margin)

    def reset(self, start_state: List[float], goal_state: List[float]) -> None:
        self.agent_pos = np.asarray(start_state, dtype=np.float32).copy()
        self.target_pos = np.asarray(goal_state, dtype=np.float32).copy()

    def step(self, action: np.ndarray) -> Tuple[float, bool]:
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        p2 = self.agent_pos + a * self.AGENT_SPEED
        bs, r = float(self.BORDER_SIZE), self.AGENT_RADIUS
        x2 = float(np.clip(p2[0], bs + r, self.IMG_SIZE - bs - r))
        y2 = float(np.clip(p2[1], bs + r, self.IMG_SIZE - bs - r))
        half = self.WALL_THICKNESS // 2
        c = float(self.WALL_CENTER)
        if float(self.agent_pos[0]) < c:
            if x2 > (c - half - r) and not self._in_door(y2):
                x2 = c - half - r - 0.5
        else:
            if x2 < (c + half + r) and not self._in_door(y2):
                x2 = c + half + r + 0.5
        self.agent_pos = np.array([x2, y2], dtype=np.float32)
        dist = float(np.linalg.norm(self.agent_pos - self.target_pos))
        return dist, dist < self.SUCCESS_DIST

    def render_norm_nchw(self, pos: Optional[np.ndarray] = None) -> np.ndarray:
        if pos is None:
            pos = self.agent_pos
        img = np.full((3, self.IMG_SIZE, self.IMG_SIZE), 255, dtype=np.uint8)
        img[:, self._wall_mask] = 0
        dx = self.grid_x - np.float32(pos[0])
        dy = self.grid_y - np.float32(pos[1])
        denom = np.float32(2.0 * self.AGENT_RADIUS ** 2)
        dot = np.exp(-(dx * dx + dy * dy) / denom).astype(np.float32)
        dot = np.clip(dot / np.float32(max(float(dot.max()), 1e-8)), np.float32(0.0), np.float32(1.0))
        out = img.astype(np.float32)
        out[0] = out[0] * (np.float32(1.0) - dot) + np.float32(255.0) * dot
        out[1] = out[1] * (np.float32(1.0) - dot)
        out[2] = out[2] * (np.float32(1.0) - dot)
        u8 = out.astype(np.uint8).astype(np.float32) / np.float32(255.0)
        return ((u8 - IMAGENET_MEAN) / IMAGENET_STD)[None, :, :, :].astype(np.float32)


# ---------------------------------------------------------------------------
# Pure-pymunk + cv2 exact PushT-v1 simulator (zero PyTorch)
# ---------------------------------------------------------------------------

def _light_color(rgb: Tuple[int, int, int]) -> Tuple[int, int, int]:
    return tuple(int(min(round(1.2 * c), 255)) for c in rgb)


def _draw_fat_segment_cv2(canvas: np.ndarray, p1: Tuple[float, float], p2: Tuple[float, float], radius: float, color: Tuple[int, int, int]) -> None:
    x1, y1 = int(round(p1[0])), int(round(p1[1]))
    x2, y2 = int(round(p2[0])), int(round(p2[1]))
    r = max(1, int(round(radius)))
    cv2.line(canvas, (x1, y1), (x2, y2), color, thickness=max(1, r * 2), lineType=cv2.LINE_8)
    cv2.circle(canvas, (x1, y1), r, color, thickness=-1, lineType=cv2.LINE_8)
    cv2.circle(canvas, (x2, y2), r, color, thickness=-1, lineType=cv2.LINE_8)


class PurePushTSim:
    WINDOW_SIZE = 512
    RENDER_SIZE = 224
    ACTION_SCALE = 100.0
    CONTROL_HZ = 10
    K_P = 100.0
    K_V = 20.0
    DT = 0.01
    AGENT_RADIUS = 15.0
    GOAL_POSE = np.array([256.0, 256.0, math.pi / 4.0], dtype=np.float64)

    def __init__(self) -> None:
        self._setup()

    def _setup(self) -> None:
        self.space = pymunk.Space()
        self.space.gravity = (0, 0)
        self.space.damping = 0.0
        self._wall_segs = [
            ((5, 506), (5, 5), 2), ((5, 5), (506, 5), 2),
            ((506, 5), (506, 506), 2), ((5, 506), (506, 506), 2),
        ]
        for a, b, rad in self._wall_segs:
            self.space.add(pymunk.Segment(self.space.static_body, a, b, rad))

        self.agent = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        self.agent.position = (256.0, 400.0)
        self.agent.friction = 1.0
        self.space.add(self.agent, pymunk.Circle(self.agent, self.AGENT_RADIUS))

        scale, mass, length = 30.0, 1.0, 4.0
        v1 = [(-length * scale / 2, scale), (length * scale / 2, scale), (length * scale / 2, 0.0), (-length * scale / 2, 0.0)]
        v2 = [(-scale / 2, scale), (-scale / 2, length * scale), (scale / 2, length * scale), (scale / 2, scale)]
        in1 = pymunk.moment_for_poly(mass, vertices=v1)
        self.block = pymunk.Body(mass, in1 + in1)
        s1 = pymunk.Poly(self.block, v1)
        s2 = pymunk.Poly(self.block, v2)
        self.block.center_of_gravity = (s1.center_of_gravity + s2.center_of_gravity) / 2
        self.block.position = (400.0, 100.0)
        self.block.angle = 0.0
        self.block.friction = 1.0
        self.space.add(self.block, s1, s2)
        self._tee_local_polys = [s1.get_vertices(), s2.get_vertices()]
        self.goal_state: Optional[np.ndarray] = None

    def set_state(self, st: List[float]) -> None:
        self.agent.velocity = (st[5], st[6]) if len(st) >= 7 else (0.0, 0.0)
        self.agent.position = (st[0], st[1])
        self.block.angle = st[4]
        self.block.position = (st[2], st[3])
        self.block.velocity = (0.0, 0.0)
        self.block.angular_velocity = 0.0
        self.space.step(self.DT)

    def reset(self, start_state: List[float], goal_state: List[float]) -> np.ndarray:
        self._setup()
        self.goal_state = np.asarray(goal_state, dtype=np.float64).copy()
        self.set_state(start_state)
        return self.get_obs()

    def get_obs(self) -> np.ndarray:
        return np.array([
            self.agent.position.x, self.agent.position.y,
            self.block.position.x, self.block.position.y,
            self.block.angle % (2.0 * math.pi),
            self.agent.velocity.x, self.agent.velocity.y,
        ], dtype=np.float64)

    @staticmethod
    def eval_state(goal_state: np.ndarray, cur_state: np.ndarray) -> Tuple[bool, float, float, float]:
        pos_diff = float(np.linalg.norm(goal_state[:4] - cur_state[:4]))
        blk_diff = float(np.linalg.norm(goal_state[2:4] - cur_state[2:4]))
        ang_diff = abs(float(goal_state[4] - cur_state[4]))
        ang_diff = min(ang_diff, 2.0 * math.pi - ang_diff)
        return (pos_diff < 20.0 and ang_diff < math.pi / 9.0), pos_diff, blk_diff, ang_diff

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, bool, float, float, float]:
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        target = Vec2d(float(self.agent.position.x + a[0] * self.ACTION_SCALE), float(self.agent.position.y + a[1] * self.ACTION_SCALE))
        for _ in range(10):
            acc = self.K_P * (target - self.agent.position) + self.K_V * (Vec2d(0.0, 0.0) - self.agent.velocity)
            self.agent.velocity += acc * self.DT
            self.space.step(self.DT)
        obs = self.get_obs()
        assert self.goal_state is not None
        ok, pos_d, blk_d, ang_d = self.eval_state(self.goal_state, obs)
        return obs, ok, pos_d, blk_d, ang_d

    def render_norm_nchw(self, state: Optional[List[float]] = None) -> np.ndarray:
        saved = None
        if state is not None:
            saved = (tuple(self.agent.position), tuple(self.agent.velocity), tuple(self.block.position),
                     float(self.block.angle), tuple(self.block.velocity), float(self.block.angular_velocity))
            self.agent.position = (float(state[0]), float(state[1]))
            self.block.position = (float(state[2]), float(state[3]))
            self.block.angle = float(state[4])

        canvas = np.full((self.WINDOW_SIZE, self.WINDOW_SIZE, 3), COLOR_BG, dtype=np.uint8)
        goal_body = pymunk.Body(1.0, pymunk.moment_for_box(1.0, (50, 100)))
        goal_body.position = (float(self.GOAL_POSE[0]), float(self.GOAL_POSE[1]))
        goal_body.angle = float(self.GOAL_POSE[2])
        for verts in self._tee_local_polys:
            pts = np.array([[int(round(p.x)), int(round(p.y))] for p in (goal_body.local_to_world(v) for v in verts)], dtype=np.int32)
            cv2.fillPoly(canvas, [pts], COLOR_GOAL, lineType=cv2.LINE_8)
        for a, b, rad in self._wall_segs:
            _draw_fat_segment_cv2(canvas, a, b, rad, COLOR_WALL)
        blk_light = _light_color(COLOR_BLOCK)
        for verts in self._tee_local_polys:
            wpts = [self.block.local_to_world(v) for v in verts]
            pts = np.array([[int(round(p.x)), int(round(p.y))] for p in wpts], dtype=np.int32)
            cv2.fillPoly(canvas, [pts], blk_light, lineType=cv2.LINE_8)
            for i in range(len(wpts)):
                p1, p2 = wpts[i], wpts[(i + 1) % len(wpts)]
                _draw_fat_segment_cv2(canvas, (p1.x, p1.y), (p2.x, p2.y), 2.0, COLOR_BLOCK)
        ax, ay = int(round(self.agent.position.x)), int(round(self.agent.position.y))
        cv2.circle(canvas, (ax, ay), int(round(self.AGENT_RADIUS)), COLOR_AGENT, -1, cv2.LINE_8)
        cv2.circle(canvas, (ax, ay), int(round(self.AGENT_RADIUS - 4.0)), _light_color(COLOR_AGENT), -1, cv2.LINE_8)

        if saved is not None:
            self.agent.position, self.agent.velocity, self.block.position, self.block.angle, self.block.velocity, self.block.angular_velocity = saved

        rgb224 = cv2.resize(canvas, (self.RENDER_SIZE, self.RENDER_SIZE)).astype(np.float32) / 255.0
        chw = np.transpose(rgb224, (2, 0, 1))
        return ((chw - IMAGENET_MEAN) / IMAGENET_STD)[None, :, :, :].astype(np.float32)


def norm_block(raw10: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((raw10 - np.tile(mean, 5)) / np.tile(std, 5)).astype(np.float32)


def unnorm_block(n10: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (n10 * np.tile(std, 5) + np.tile(mean, 5)).astype(np.float32)


def plan_direct_h5(
    client: PersistentNpuClient,
    obs_nchw: np.ndarray,
    z_goal: np.ndarray,
    prev_norm10: np.ndarray,
    horizon: int = 5,
    req_flags: int = 0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    z_obs, enc_ms, _ = client.call(0, {"pixels": obs_nchw}, (1, 192), req_flags=req_flags)
    emb_hist = [z_obs]
    act_hist = [prev_norm10.reshape(1, 10).astype(np.float32)]
    plan_blocks = []
    act_ms_list, pred_ms_list = [], []
    for step in range(horizon):
        a, ams, _ = client.call(
            1,
            {"z_cur": emb_hist[-1], "z_goal": z_goal, "prev_action": act_hist[-1]},
            (1, 10),
            req_flags=req_flags,
        )
        act_ms_list.append(ams)
        plan_blocks.append(a[0])
        if step + 1 < horizon:
            sz = min(3, len(emb_hist), len(act_hist))
            ec = np.concatenate(emb_hist[-sz:], axis=0)[None, :, :].astype(np.float32)
            ac_list = list(act_hist[-sz:])
            ac_list[-1] = a
            ac = np.concatenate(ac_list, axis=0)[None, :, :].astype(np.float32)
            if sz < 3:
                ec = np.concatenate([ec, np.repeat(ec[:, -1:, :], 3 - sz, axis=1)], axis=1)
                ac = np.concatenate([ac, np.repeat(ac[:, -1:, :], 3 - sz, axis=1)], axis=1)
            pred3, pms, _ = client.call(2, {"emb_ctx": ec, "act_ctx": ac}, (1, 3, 192), req_flags=req_flags)
            pred_ms_list.append(pms)
            emb_hist.append(pred3[:, sz - 1, :])
            act_hist[-1] = a
            act_hist.append(a)
    timing = {
        "enc_ms": enc_ms,
        "act_ms": act_ms_list,
        "pred_ms": pred_ms_list,
        "total_plan_ms": enc_ms + sum(act_ms_list) + sum(pred_ms_list),
    }
    return np.stack(plan_blocks, axis=0), timing


def run_silicon_parity_audit(
    runner_bin: Path,
    bundle_dir: Path,
) -> Dict[str, Any]:
    """Compare all 6 v0.2 Conv1x1+SingleMask OMs on live silicon against PC
    libinstsim float32 golden outputs — testing BOTH raw switch (flags=0) and
    settled (flags=1) to verify zero cross-model state bleed."""
    golden = json.loads((bundle_dir / "sim_golden_v2_f32.json").read_text())
    results: Dict[str, Any] = {}

    for task in ("tworoom", "pusht"):
        enc_tag = f"sadl_{task}_encoder_v2_cm1"
        act_tag = f"sadl_{task}_actor_v2_cm1"
        pred_tag = f"sadl_{task}_predictor_v2_cm1"
        client = PersistentNpuClient(
            runner_bin,
            bundle_dir / "om" / f"{enc_tag}.om",
            bundle_dir / "om" / f"{act_tag}.om",
            bundle_dir / "om" / f"{pred_tag}.om",
        )
        try:
            # Test raw multi-OM sequence (flags=0: enc -> act -> pred) AND settled (flags=1)
            for mode_name, rflags in (("raw_switch", 0), ("settled_switch", 1)):
                for slot, tag in ((0, enc_tag), (1, act_tag), (2, pred_tag)):
                    g = golden[tag]
                    ref_f32 = np.frombuffer(base64.b64decode(g["sim_out_b64"]), dtype=np.float32)
                    out_shape = tuple(g["out_shape"])
                    inputs = {}
                    for nm, shape in g["in_shapes"].items():
                        raw_in = (bundle_dir / "fixtures" / f"{tag}_s0.in_{nm}.bin").read_bytes()
                        inputs[nm] = unpack_strided_f32(raw_in, client.in_maps[slot][nm], tuple(shape))
                    got_arr, hw_ms, raw_out = client.call(slot, inputs, out_shape, req_flags=rflags)
                    got_f32 = np.frombuffer(raw_out, dtype=np.float32)
                    met = compute_metrics(got_f32, ref_f32)
                    entry = results.setdefault(tag, {})
                    entry[mode_name] = {
                        "hw_ms": round(hw_ms, 4),
                        "byte_exact": hashlib.sha256(raw_out).hexdigest() == g["sim_sha256"],
                        "silicon_pass": bool(met["cosine"] >= 0.999 and met["relative_l2"] <= 0.05),
                        **{k: round(v, 6) for k, v in met.items()},
                    }
        finally:
            client.close()
    return results


def run_tworoom_live(
    runner_bin: Path, bundle_dir: Path, req_flags: int = 0
) -> Dict[str, Any]:
    eps = json.loads((bundle_dir / "tworoom_episodes_seed42.json").read_text())
    stats = json.loads((bundle_dir / "tworoom_action_stats.json").read_text())
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)

    client = PersistentNpuClient(
        runner_bin,
        bundle_dir / "om/sadl_tworoom_encoder_v2_cm1.om",
        bundle_dir / "om/sadl_tworoom_actor_v2_cm1.om",
        bundle_dir / "om/sadl_tworoom_predictor_v2_cm1.om",
    )
    sim = PureTwoRoomSim()
    ep_rows = []
    all_enc_ms, all_act_ms, all_pred_ms, all_plan_ms = [], [], [], []
    try:
        # Warm up all 3 OMs once before live episodes
        z_dummy = np.zeros((1, 192), dtype=np.float32)
        client.call(0, {"pixels": np.zeros((1, 3, 224, 224), dtype=np.float32)}, (1, 192))
        client.call(1, {"z_cur": z_dummy, "z_goal": z_dummy, "prev_action": np.zeros((1, 10), dtype=np.float32)}, (1, 10))
        client.call(2, {"emb_ctx": np.zeros((1, 3, 192), dtype=np.float32), "act_ctx": np.zeros((1, 3, 10), dtype=np.float32)}, (1, 3, 192))

        for ep in eps:
            sim.reset(ep["start_state"], ep["goal_state"])
            goal_nchw = sim.render_norm_nchw(sim.target_pos)
            z_goal, g_ms, _ = client.call(0, {"pixels": goal_nchw}, (1, 192), req_flags=req_flags)
            all_enc_ms.append(g_ms)
            prev_norm = norm_block(np.asarray(ep["prev_action_raw"], dtype=np.float32), mean, std)

            states_trace = [sim.agent_pos.tolist()]
            actions_trace = []
            plan_ms_trace = []
            steps = 0
            success = False
            while steps < 50 and not success:
                obs_nchw = sim.render_norm_nchw()
                plan_norm, tim = plan_direct_h5(client, obs_nchw, z_goal, prev_norm, horizon=5, req_flags=req_flags)
                all_enc_ms.append(tim["enc_ms"])
                all_act_ms.extend(tim["act_ms"])
                all_pred_ms.extend(tim["pred_ms"])
                all_plan_ms.append(tim["total_plan_ms"])
                plan_ms_trace.append(round(tim["total_plan_ms"], 3))

                blocks = min(5, (50 - steps + 4) // 5)
                for b_idx in range(blocks):
                    braw = unnorm_block(plan_norm[b_idx], mean, std).reshape(5, 2)
                    exec_raw = []
                    for sub in range(5):
                        if steps >= 50:
                            break
                        a = np.clip(braw[sub], -1.0, 1.0)
                        dist, done = sim.step(a)
                        steps += 1
                        exec_raw.append(a)
                        states_trace.append(sim.agent_pos.tolist())
                        actions_trace.append([round(float(a[0]), 5), round(float(a[1]), 5)])
                        if done:
                            success = True
                            break
                    if len(exec_raw) == 5:
                        prev_norm = norm_block(np.concatenate(exec_raw, axis=0), mean, std)
                    if success:
                        break
            fdist = float(np.linalg.norm(sim.agent_pos - sim.target_pos))
            ep_rows.append({
                "episode_id": ep["episode_id"],
                "cross_room": ep["cross_room"],
                "success": success,
                "steps_taken": steps,
                "final_dist": round(fdist, 3),
                "plan_ms": plan_ms_trace,
                "states": [[round(v, 2) for v in s] for s in states_trace],
                "actions": actions_trace,
            })
    finally:
        client.close()

    def stats_ms(xs: List[float]) -> Dict[str, float]:
        a = np.asarray(xs, dtype=np.float64)
        p50 = float(np.percentile(a, 50))
        return {"count": len(xs), "mean_ms": round(float(a.mean()), 3), "p50_ms": round(p50, 3), "p95_ms": round(float(np.percentile(a, 95)), 3), "hz_p50": round(1000.0 / max(p50, 1e-6), 2)}

    sr = 100.0 * sum(r["success"] for r in ep_rows) / max(len(ep_rows), 1)
    return {
        "task": "TwoRoom-v1",
        "num_episodes": len(ep_rows),
        "successes": sum(r["success"] for r in ep_rows),
        "success_rate_pct": round(sr, 2),
        "mean_final_dist": round(float(np.mean([r["final_dist"] for r in ep_rows])), 3),
        "hw_timing": {
            "encoder": stats_ms(all_enc_ms),
            "actor": stats_ms(all_act_ms),
            "predictor": stats_ms(all_pred_ms),
            "direct_h5_plan": stats_ms(all_plan_ms),
        },
        "episodes": ep_rows,
    }


def run_pusht_live(
    runner_bin: Path, bundle_dir: Path, req_flags: int = 0
) -> Dict[str, Any]:
    eps = json.loads((bundle_dir / "pusht_episodes_seed42.json").read_text())
    stats = json.loads((bundle_dir / "pusht_action_stats.json").read_text())
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)

    client = PersistentNpuClient(
        runner_bin,
        bundle_dir / "om/sadl_pusht_encoder_v2_cm1.om",
        bundle_dir / "om/sadl_pusht_actor_v2_cm1.om",
        bundle_dir / "om/sadl_pusht_predictor_v2_cm1.om",
    )
    sim = PurePushTSim()
    ep_rows = []
    all_enc_ms, all_act_ms, all_pred_ms, all_plan_ms = [], [], [], []
    try:
        z_dummy = np.zeros((1, 192), dtype=np.float32)
        client.call(0, {"pixels": np.zeros((1, 3, 224, 224), dtype=np.float32)}, (1, 192))
        client.call(1, {"z_cur": z_dummy, "z_goal": z_dummy, "prev_action": np.zeros((1, 10), dtype=np.float32)}, (1, 10))
        client.call(2, {"emb_ctx": np.zeros((1, 3, 192), dtype=np.float32), "act_ctx": np.zeros((1, 3, 10), dtype=np.float32)}, (1, 3, 192))

        for ep in eps:
            obs0 = sim.reset(ep["start_state"], ep["goal_state"])
            goal_nchw = sim.render_norm_nchw(ep["goal_state"])
            z_goal, g_ms, _ = client.call(0, {"pixels": goal_nchw}, (1, 192), req_flags=req_flags)
            all_enc_ms.append(g_ms)
            prev_norm = norm_block(np.asarray(ep["prev_action_raw"], dtype=np.float32), mean, std)

            states_trace = [obs0.tolist()]
            actions_trace = []
            plan_ms_trace = []
            steps = 0
            success = False
            while steps < 50 and not success:
                obs_nchw = sim.render_norm_nchw()
                plan_norm, tim = plan_direct_h5(client, obs_nchw, z_goal, prev_norm, horizon=5, req_flags=req_flags)
                all_enc_ms.append(tim["enc_ms"])
                all_act_ms.extend(tim["act_ms"])
                all_pred_ms.extend(tim["pred_ms"])
                all_plan_ms.append(tim["total_plan_ms"])
                plan_ms_trace.append(round(tim["total_plan_ms"], 3))

                blocks = min(5, (50 - steps + 4) // 5)
                for b_idx in range(blocks):
                    braw = unnorm_block(plan_norm[b_idx], mean, std).reshape(5, 2)
                    exec_raw = []
                    for sub in range(5):
                        if steps >= 50:
                            break
                        a = np.clip(braw[sub], -1.0, 1.0)
                        obs, done, pos_d, blk_d, ang_d = sim.step(a)
                        steps += 1
                        exec_raw.append(a)
                        states_trace.append(obs.tolist())
                        actions_trace.append([round(float(a[0]), 5), round(float(a[1]), 5)])
                        if done:
                            success = True
                            break
                    if len(exec_raw) == 5:
                        prev_norm = norm_block(np.concatenate(exec_raw, axis=0), mean, std)
                    if success:
                        break
            cur = sim.get_obs()
            _, fpos, fblk, fang = sim.eval_state(np.asarray(ep["goal_state"], dtype=np.float64), cur)
            ep_rows.append({
                "episode_id": ep["episode_id"],
                "success": success,
                "steps_taken": steps,
                "final_pos_diff": round(fpos, 2),
                "final_block_pos_diff": round(fblk, 2),
                "final_angle_diff_deg": round(math.degrees(fang), 2),
                "plan_ms": plan_ms_trace,
                "states": [[round(v, 2) for v in s[:5]] for s in states_trace],
                "actions": actions_trace,
            })
    finally:
        client.close()

    def stats_ms(xs: List[float]) -> Dict[str, float]:
        a = np.asarray(xs, dtype=np.float64)
        p50 = float(np.percentile(a, 50))
        return {"count": len(xs), "mean_ms": round(float(a.mean()), 3), "p50_ms": round(p50, 3), "p95_ms": round(float(np.percentile(a, 95)), 3), "hz_p50": round(1000.0 / max(p50, 1e-6), 2)}

    sr = 100.0 * sum(r["success"] for r in ep_rows) / max(len(ep_rows), 1)
    return {
        "task": "PushT-v1",
        "num_episodes": len(ep_rows),
        "successes": sum(r["success"] for r in ep_rows),
        "success_rate_pct": round(sr, 2),
        "mean_final_pos_diff": round(float(np.mean([r["final_pos_diff"] for r in ep_rows])), 2),
        "mean_final_block_pos_diff": round(float(np.mean([r["final_block_pos_diff"] for r in ep_rows])), 2),
        "mean_final_angle_diff_deg": round(float(np.mean([r["final_angle_diff_deg"] for r in ep_rows])), 2),
        "hw_timing": {
            "encoder": stats_ms(all_enc_ms),
            "actor": stats_ms(all_act_ms),
            "predictor": stats_ms(all_pred_ms),
            "direct_h5_plan": stats_ms(all_plan_ms),
        },
        "episodes": ep_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runner", type=Path, default=_HERE / "intact_hi3403_runner.aarch64")
    ap.add_argument("--bundle-dir", type=Path, default=_HERE)
    ap.add_argument("--out-json", type=Path, default=_HERE / "out/live_board_v2_results.json")
    ap.add_argument("--settle-on-switch", action="store_true")
    args = ap.parse_args()

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    print("=== [1/3] Live Silicon vs PC libinstsim Float32 Parity (All 6 v0.2 Conv1x1+SingleMask OMs) ===", flush=True)
    parity = run_silicon_parity_audit(args.runner, args.bundle_dir)
    for tag, modes in sorted(parity.items()):
        r0, r1 = modes["raw_switch"], modes["settled_switch"]
        print(
            f"  {tag:32s} | raw: cos={r0['cosine']:.6f} relL2={r0['relative_l2']:.5f} {r0['hw_ms']:6.2f}ms | "
            f"settled: cos={r1['cosine']:.6f} relL2={r1['relative_l2']:.5f} {r1['hw_ms']:6.2f}ms",
            flush=True,
        )

    # Automatically choose settle flag=0 if all raw_switch pass, else flag=1!
    raw_all_ok = all(v["raw_switch"]["silicon_pass"] for v in parity.values())
    req_flags = 1 if (args.settle_on_switch or not raw_all_ok) else 0
    print(f"\n  Selected closed-loop req_flags={req_flags} (raw_all_ok={raw_all_ok})", flush=True)

    print("\n=== [2/3] Live Hi3403 Silicon Closed-Loop TwoRoom-v1 (10 eps, seed=42, H5/RH5) ===", flush=True)
    tr_res = run_tworoom_live(args.runner, args.bundle_dir, req_flags=req_flags)
    t_tr = tr_res["hw_timing"]
    print(
        f"  [TwoRoom LIVE SILICON] SR={tr_res['success_rate_pct']:.1f}% ({tr_res['successes']}/{tr_res['num_episodes']}) "
        f"| mean_dist={tr_res['mean_final_dist']:.2f}px | Enc={t_tr['encoder']['p50_ms']}ms "
        f"Act={t_tr['actor']['p50_ms']}ms Pred={t_tr['predictor']['p50_ms']}ms "
        f"H5_plan={t_tr['direct_h5_plan']['p50_ms']}ms ({t_tr['direct_h5_plan']['hz_p50']}Hz)",
        flush=True,
    )

    print("\n=== [3/3] Live Hi3403 Silicon Closed-Loop PushT-v1 (10 eps, seed=42, H5/RH5) ===", flush=True)
    pt_res = run_pusht_live(args.runner, args.bundle_dir, req_flags=req_flags)
    t_pt = pt_res["hw_timing"]
    print(
        f"  [PushT   LIVE SILICON] SR={pt_res['success_rate_pct']:.1f}% ({pt_res['successes']}/{pt_res['num_episodes']}) "
        f"| pos={pt_res['mean_final_pos_diff']:.1f}px blk={pt_res['mean_final_block_pos_diff']:.1f}px "
        f"ang={pt_res['mean_final_angle_diff_deg']:.1f}deg | Enc={t_pt['encoder']['p50_ms']}ms "
        f"Act={t_pt['actor']['p50_ms']}ms Pred={t_pt['predictor']['p50_ms']}ms "
        f"H5_plan={t_pt['direct_h5_plan']['p50_ms']}ms ({t_pt['direct_h5_plan']['hz_p50']}Hz)",
        flush=True,
    )

    payload = {
        "schema": "intact_zero.live_orangepi3403_v2_closed_loop.v1",
        "req_flags": req_flags,
        "raw_switch_all_pass": raw_all_ok,
        "silicon_parity_v2": parity,
        "tworoom_live_silicon": tr_res,
        "pusht_live_silicon": pt_res,
    }
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved full live silicon results -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
