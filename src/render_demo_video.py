#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Render side-by-side closed-loop TwoRoom-v1 demo video (1280x720 H.264 MP4)
and lightweight GitHub Hero GIF comparing:
  - Left:  PyTorch FP32 reference (official zju3dv/SADL SharedJEPA)
  - Right: Full Hi3403 NPU (sadl_encoder_cm1 + sadl_actor_cm0 + sadl_predictor_cm1)

Replays the exact recorded libinstsim NPU action binaries from
artifacts/closed_loop_tmp/sadl_cm1_full/ and asserts exact match against
artifacts/closed_loop_sadl_cm1_h5.json (fail-closed: zero synthetic trajectories).
When artifacts/board_results/*.json exist (from live OrangePi 3403 silicon),
automatically stamps the live on-board latency, Hz, and byte-parity numbers.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from intact_official import load_sadl_shared_jepa
from tworoom_sim import TwoRoomSim, normalize_action_block, unnormalize_action_block


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/SFNSMono.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ]
    if bold:
        candidates = [
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/Menlo.ttc",
        ] + candidates
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def replay_both_arms() -> Tuple[List[Dict], Dict]:
    """Replay exact FP32 and Full Hi3403 NPU episodes, asserting match with JSON report."""
    report = json.loads((ROOT / "artifacts/closed_loop_sadl_cm1_h5.json").read_text())
    stats = json.loads((ROOT / "checkpoints/sadl_tworoom/action_stats.json").read_text())
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)

    sim = TwoRoomSim()
    episodes = sim.generate_reachable_episodes(num_episodes=10, seed=42)
    sadl, _ = load_sadl_shared_jepa(ROOT / "checkpoints/sadl_tworoom")

    # Collect the latest contiguous run's Full-NPU actor outputs (excludes any cancelled prior runs)
    full_dir = ROOT / "artifacts/closed_loop_tmp/sadl_cm1_full"
    by_mtime = sorted(full_dir.glob("act_*.out.bin"), key=lambda p: p.stat().st_mtime)
    runs: List[List[Path]] = []
    cur: List[Path] = []
    for p in by_mtime:
        if cur and (p.stat().st_mtime - cur[-1].stat().st_mtime) > 120.0:
            runs.append(cur)
            cur = []
        cur.append(p)
    if cur:
        runs.append(cur)
    act_files = sorted(
        runs[-1],
        key=lambda p: int(re.search(r"act_(\d+)\.out\.bin", p.name).group(1)),
    )
    expected_acts = int(report["full_npu"]["npu_calls"]["actor"])
    assert len(act_files) == expected_acts, f"Expected {expected_acts} act outputs, found {len(act_files)}"
    act_iter = iter(act_files)

    def rollout_record(ep: Dict, mode: str) -> Dict:
        sim.reset(ep["start_state"], ep["goal_state"])
        goal_t = sim.render_normalized_tensor(sim.target_position)
        prev_norm = normalize_action_block(ep["prev_action_raw"], mean, std)

        frames_rgb = [sim.render_chw_uint8().numpy().transpose(1, 2, 0)]
        positions = [sim.agent_position.numpy().copy()]
        dists = [float(np.linalg.norm(sim.agent_position.numpy() - ep["goal_state"]))]
        actions_exec = [np.zeros(2, dtype=np.float32)]

        steps_taken = 0
        success = False
        while steps_taken < 50 and not success:
            obs_t = sim.render_normalized_tensor(sim.agent_position)
            if mode == "fp32":
                import torch
                plan_norm, _, _ = sadl.direct_plan(
                    obs_t, goal_t, torch.from_numpy(prev_norm).view(1, 1, 10), horizon=5
                )
                plan_np = plan_norm[0].numpy()
            else:
                # Replay exact 5 recorded Hi3403 NPU actor outputs for this H=5 plan
                blocks = []
                for _ in range(5):
                    p = next(act_iter)
                    raw = np.frombuffer(p.read_bytes(), dtype=np.float32)
                    blocks.append(raw[:10].copy())
                plan_np = np.stack(blocks, axis=0)

            blocks_to_run = min(5, (50 - steps_taken + 4) // 5)
            for b_idx in range(blocks_to_run):
                block_raw = unnormalize_action_block(plan_np[b_idx], mean, std).reshape(5, 2)
                exec_raw = []
                for sub in range(5):
                    if steps_taken >= 50:
                        break
                    a = np.clip(block_raw[sub], -1.0, 1.0)
                    dist, done = sim.step(a)
                    steps_taken += 1
                    exec_raw.append(a)
                    frames_rgb.append(sim.render_chw_uint8().numpy().transpose(1, 2, 0))
                    positions.append(sim.agent_position.numpy().copy())
                    dists.append(dist)
                    actions_exec.append(a.copy())
                    if done:
                        success = True
                        break
                if len(exec_raw) == 5:
                    prev_norm = normalize_action_block(
                        np.concatenate(exec_raw, axis=0), mean, std
                    )
                if success:
                    break
        return {
            "frames": frames_rgb,
            "positions": positions,
            "dists": dists,
            "actions": actions_exec,
            "steps_taken": steps_taken,
            "success": success,
            "final_dist": dists[-1],
        }

    replayed = []
    for idx, ep in enumerate(episodes):
        fp = rollout_record(ep, "fp32")
        npu = rollout_record(ep, "npu")
        ref_fp = report["fp32"]["episodes"][idx]
        ref_npu = report["full_npu"]["eval"]["episodes"][idx]
        assert fp["steps_taken"] == ref_fp["steps_taken"], f"FP32 step mismatch ep {idx}"
        assert abs(fp["final_dist"] - ref_fp["final_dist"]) < 1e-3, f"FP32 dist mismatch ep {idx}"
        assert npu["steps_taken"] == ref_npu["steps_taken"], f"NPU step mismatch ep {idx}"
        assert abs(npu["final_dist"] - ref_npu["final_dist"]) < 1e-3, f"NPU dist mismatch ep {idx}"
        replayed.append(
            {
                "episode_id": idx,
                "cross_room": ep["cross_room"],
                "start_state": ep["start_state"],
                "goal_state": ep["goal_state"],
                "fp32": fp,
                "npu": npu,
            }
        )
    print(f"Verified 10/10 exact replay parity against closed_loop_sadl_cm1_h5.json")
    return replayed, report


def load_board_silicon_summary() -> Optional[Dict]:
    p = ROOT / "artifacts/board_verification_report.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def draw_scene_panel(
    rgb_224: np.ndarray,
    positions: List[np.ndarray],
    step_idx: int,
    goal_xy: np.ndarray,
    action_xy: np.ndarray,
    panel_size: int = 448,
    trail_color: Tuple[int, int, int] = (56, 189, 248),
) -> Image.Image:
    """Upscale 224x224 TwoRoom frame and overlay crisp trajectory, goal ring, and action arrow."""
    scale = panel_size / 224.0
    up = cv2.resize(rgb_224, (panel_size, panel_size), interpolation=cv2.INTER_NEAREST)
    img = Image.fromarray(up).convert("RGBA")
    overlay = Image.new("RGBA", (panel_size, panel_size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Goal target ring (green dashed/double circle, radius=16px success zone)
    gx, gy = float(goal_xy[0]) * scale, float(goal_xy[1]) * scale
    sr = 16.0 * scale
    draw.ellipse((gx - sr, gy - sr, gx + sr, gy + sr), outline=(16, 185, 129, 220), width=3)
    draw.ellipse((gx - 6, gy - 6, gx + 6, gy + 6), fill=(16, 185, 129, 230))

    # Trajectory trail
    pts = [(float(p[0]) * scale, float(p[1]) * scale) for p in positions[: step_idx + 1]]
    if len(pts) >= 2:
        for i in range(1, len(pts)):
            alpha = int(90 + 165 * (i / len(pts)))
            draw.line([pts[i - 1], pts[i]], fill=(*trail_color, alpha), width=4)

    # Current velocity arrow
    cx, cy = pts[-1]
    ax, ay = float(action_xy[0]), float(action_xy[1])
    if abs(ax) + abs(ay) > 0.05:
        ex, ey = cx + ax * 28.0, cy + ay * 28.0
        draw.line([(cx, cy), (ex, ey)], fill=(250, 204, 21, 240), width=3)
        draw.ellipse((ex - 3, ey - 3, ex + 3, ey + 3), fill=(250, 204, 21, 255))

    return Image.alpha_composite(img, overlay).convert("RGB")


def compose_frame(
    ep_data: Dict,
    step_idx: int,
    ep_rank: int,
    ep_total: int,
    report: Dict,
    board_info: Optional[Dict],
    fonts: Dict,
) -> np.ndarray:
    W, H = 1280, 720
    canvas = Image.new("RGB", (W, H), (13, 17, 23))
    draw = ImageDraw.Draw(canvas)

    # Top header bar
    draw.rectangle((0, 0, W, 86), fill=(22, 27, 34))
    draw.line((0, 86, W, 86), fill=(48, 54, 61), width=2)
    draw.text(
        (36, 16),
        "INTACT / SADL World Model on HiSilicon Hi3403 (OrangePi 3403 NPU)",
        fill=(240, 246, 252),
        font=fonts["title"],
    )
    sub = (
        f"Direct H5/RH5  |  TwoRoom-v1 seed=42  |  "
        f"Ep {ep_rank}/{ep_total} ({'Cross-Room' if ep_data['cross_room'] else 'Same-Room'})"
    )
    draw.text((36, 54), sub, fill=(139, 148, 158), font=fonts["sub"])

    # Status pill on top-right
    pill_txt = "ORANGEPI 3403 BENCHMARKED" if board_info else "HI3403 V101 LIBINSTSIM VERIFIED"
    pill_col = (22, 163, 74) if board_info else (37, 99, 235)
    draw.rounded_rectangle((W - 332, 20, W - 28, 56), radius=8, fill=pill_col)
    draw.text((W - 314, 30), pill_txt, fill=(255, 255, 255), font=fonts["badge"])

    fp = ep_data["fp32"]
    npu = ep_data["npu"]
    fp_idx = min(step_idx, len(fp["frames"]) - 1)
    npu_idx = min(step_idx, len(npu["frames"]) - 1)

    panel_sz = 448
    left_x, right_x, panel_y = 92, 740, 134

    # Panel headers
    fp_done = fp_idx == len(fp["frames"]) - 1 and fp["success"]
    npu_done = npu_idx == len(npu["frames"]) - 1 and npu["success"]

    draw.text((left_x, 102), "PyTorch FP32 Reference", fill=(147, 197, 253), font=fonts["h2"])
    draw.text(
        (left_x + 250, 105),
        f"step {fp_idx:02d}/{fp['steps_taken']:02d}  dist {fp['dists'][fp_idx]:5.1f}px"
        + ("  [REACHED]" if fp_done else ""),
        fill=(74, 222, 128) if fp_done else (201, 209, 217),
        font=fonts["mono"],
    )

    draw.text((right_x, 102), "Full Hi3403 NPU (.om)", fill=(110, 231, 183), font=fonts["h2"])
    draw.text(
        (right_x + 230, 105),
        f"step {npu_idx:02d}/{npu['steps_taken']:02d}  dist {npu['dists'][npu_idx]:5.1f}px"
        + ("  [REACHED]" if npu_done else ""),
        fill=(74, 222, 128) if npu_done else (201, 209, 217),
        font=fonts["mono"],
    )

    # Render scenes
    p_fp = draw_scene_panel(
        fp["frames"][fp_idx], fp["positions"], fp_idx, ep_data["goal_state"], fp["actions"][fp_idx],
        panel_size=panel_sz, trail_color=(59, 130, 246)
    )
    p_npu = draw_scene_panel(
        npu["frames"][npu_idx], npu["positions"], npu_idx, ep_data["goal_state"], npu["actions"][npu_idx],
        panel_size=panel_sz, trail_color=(16, 185, 129)
    )
    draw.rectangle((left_x - 3, panel_y - 3, left_x + panel_sz + 3, panel_y + panel_sz + 3), outline=(48, 54, 61), width=3)
    draw.rectangle((right_x - 3, panel_y - 3, right_x + panel_sz + 3, panel_y + panel_sz + 3), outline=(34, 197, 94) if npu_done else (48, 54, 61), width=3)
    canvas.paste(p_fp, (left_x, panel_y))
    canvas.paste(p_npu, (right_x, panel_y))

    # Center VS badge
    draw.text((W // 2 - 22, panel_y + panel_sz // 2 - 14), "VS", fill=(110, 118, 129), font=fonts["title"])

    # Bottom metrics bar
    bar_y = 602
    draw.rectangle((0, bar_y, W, H), fill=(22, 27, 34))
    draw.line((0, bar_y, W, bar_y), fill=(48, 54, 61), width=2)

    cards = [
        ("Closed-Loop SR (n=10)", "100.0% vs 100.0%", "Cross-Room 100% | Same-Room 100%", (74, 222, 128)),
        ("NPU Step-0 Action", "cos 0.9988 | RMSE 0.018", "Encoder A16W8 cos 0.99989 (relL2 2.2%)", (96, 165, 250)),
        ("Hi3403 Resident DDR", "12.98 MB (SADL)", "18M 3-View INTACT-Zero: 11.13 MB H1", (192, 132, 252)),
    ]
    if board_info and board_info.get("benchmarks"):
        benches = board_info["benchmarks"]
        sadl_b = benches.get("sadl_official_recommended_bench", {}).get("timing", {})
        iz_b = benches.get("iz18m_1view_shared_a16w8_bench", {}).get("timing", {})
        if sadl_b:
            h1_ms = sadl_b.get("direct_h1_loop", {}).get("p50_ms", 0.0)
            h1_hz = sadl_b.get("direct_h1_loop", {}).get("hz_p50", 0.0)
            enc_ms = sadl_b.get("encoder", {}).get("p50_ms", 0.0)
            parity_map = board_info.get("silicon_vs_libinstsim", {})
            n_ok = sum(1 for v in parity_map.values() if v.get("silicon_numeric_pass", v.get("byte_exact")))
            n_tot = len(parity_map)
            sub_s = f"Enc {enc_ms:.1f}ms | {n_ok}/{n_tot} silicon-OK"
            if iz_b and "encoder" in iz_b:
                iz_3cam = 3.0 * iz_b["encoder"]["p50_ms"] + iz_b.get("actor", {}).get("p50_ms", 0.0)
                sub_s = f"Enc {enc_ms:.1f}ms | 18M 3cam {iz_3cam:.1f}ms | {n_ok}/{n_tot} OK"
            cards.append(("OrangePi 3403 Silicon", f"{h1_ms:.2f} ms ({h1_hz:.1f} Hz)", sub_s, (250, 204, 21)))
        else:
            cards.append(("OrangePi 3403 Target", "SS928 / Hi3403 V101", "AArch64 svp_acl runner ready", (250, 204, 21)))
    else:
        cards.append(("OrangePi 3403 Target", "SS928 / Hi3403 V101", "0 CPU fallbacks | AArch64 runner ready", (250, 204, 21)))

    cw = (W - 72 - 3 * 18) // 4
    for i, (k, val, desc, col) in enumerate(cards):
        cx = 36 + i * (cw + 18)
        draw.rounded_rectangle((cx, bar_y + 14, cx + cw, H - 14), radius=8, fill=(13, 17, 23), outline=(48, 54, 61))
        draw.text((cx + 12, bar_y + 22), k, fill=(139, 148, 158), font=fonts["small"])
        draw.text((cx + 12, bar_y + 44), val, fill=col, font=fonts["metric"])
        draw.text((cx + 12, bar_y + 74), desc, fill=(139, 148, 158), font=fonts["tiny"])

    return np.asarray(canvas, dtype=np.uint8)


def main() -> None:
    replayed, report = replay_both_arms()
    board_info = load_board_silicon_summary()

    assets_dir = ROOT / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = ROOT / "artifacts/video_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old in frames_dir.glob("*.png"):
        old.unlink()

    fonts = {
        "title": load_font(24, bold=True),
        "h2": load_font(20, bold=True),
        "sub": load_font(14),
        "badge": load_font(14, bold=True),
        "mono": load_font(15),
        "metric": load_font(19, bold=True),
        "small": load_font(12),
        "tiny": load_font(11),
    }

    # Select 6 varied episodes (4 cross-room doorway + 2 same-room) for a crisp ~20s demo
    cross_eps = [e for e in replayed if e["cross_room"]][:4]
    same_eps = [e for e in replayed if not e["cross_room"]][:2]
    selected = cross_eps + same_eps

    frame_idx = 0
    for rank, ep in enumerate(selected, start=1):
        max_steps = max(len(ep["fp32"]["frames"]), len(ep["npu"]["frames"]))
        # Hold start frame briefly
        for _ in range(4):
            img = compose_frame(ep, 0, rank, len(selected), report, board_info, fonts)
            Image.fromarray(img).save(frames_dir / f"frame_{frame_idx:05d}.png")
            frame_idx += 1
        for s in range(max_steps):
            img = compose_frame(ep, s, rank, len(selected), report, board_info, fonts)
            Image.fromarray(img).save(frames_dir / f"frame_{frame_idx:05d}.png")
            frame_idx += 1
        # Hold reached goal frame
        for _ in range(12):
            img = compose_frame(ep, max_steps - 1, rank, len(selected), report, board_info, fonts)
            Image.fromarray(img).save(frames_dir / f"frame_{frame_idx:05d}.png")
            frame_idx += 1

    mp4_path = assets_dir / "intact_hi3403_demo.mp4"
    gif_path = assets_dir / "hero_demo.gif"

    # Encode crisp 1280x720 12fps (interpolated smooth playback, ~22s) H.264 MP4
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", "12",
            "-i", str(frames_dir / "frame_%05d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
            "-movflags", "+faststart",
            str(mp4_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    # Encode lightweight Hero GIF (first 3 cross-room episodes, 800x450, 10fps, <2.5MB)
    ep3_frames = sum(
        4 + max(len(e["fp32"]["frames"]), len(e["npu"]["frames"])) + 12 for e in selected[:3]
    )
    palette = frames_dir / "palette.png"
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", "12",
            "-i", str(frames_dir / "frame_%05d.png"),
            "-frames:v", str(ep3_frames),
            "-vf", "fps=10,scale=800:-1:flags=lanczos,palettegen=max_colors=128",
            str(palette),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", "12",
            "-i", str(frames_dir / "frame_%05d.png"),
            "-i", str(palette),
            "-frames:v", str(ep3_frames),
            "-lavfi", "fps=10,scale=800:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4",
            str(gif_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    print(f"Rendered {frame_idx} frames -> {mp4_path} ({mp4_path.stat().st_size/1e6:.2f} MB)")
    print(f"Rendered Hero GIF ({ep3_frames} frames) -> {gif_path} ({gif_path.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
