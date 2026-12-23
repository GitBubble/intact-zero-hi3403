#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Render 1280x720 H.264 MP4 and lightweight GitHub Hero GIF comparing:
  - Left:  PyTorch FP32 reference (official zju3dv/SADL SharedJEPA 8.99M)
  - Right: LIVE OrangePi 3403 (Hi3403/SS928 V101) NPU silicon closed-loop
           (v0.2 Conv2d(1x1) + Single-Mask(-25.0), 0 CPU fallbacks, 0 ProcessLayer)

Renders real PushT-v1 rigid-body T-block pushing episodes recorded directly on
OrangePi 3403 silicon (`artifacts/live_board_v2_results.json`), with a corner
Goal-Frame inset, trajectory trails, action vectors, real-time per-plan silicon
ms telemetry, and a 4-card empirical HUD.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from pusht_sim import PushTSim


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


def render_pusht_panel(
    sim: PushTSim,
    states: List[List[float]],
    step_idx: int,
    goal_state: List[float],
    actions: List[List[float]],
    goal_inset_rgb: np.ndarray,
    panel_size: int = 448,
    trail_color: Tuple[int, int, int] = (59, 130, 246),
) -> Image.Image:
    st = states[step_idx]
    rgb512 = sim.render_rgb_512(state=np.asarray(st, dtype=np.float64))
    up = cv2.resize(rgb512, (panel_size, panel_size), interpolation=cv2.INTER_AREA)
    scale = panel_size / 512.0

    img = Image.fromarray(up).convert("RGBA")
    overlay = Image.new("RGBA", (panel_size, panel_size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Exact ghost outline of goal T-block pose (matching sim.block's center_of_gravity!)
    saved_b = (tuple(sim.block.position), float(sim.block.angle))
    sim.block.position = (float(goal_state[2]), float(goal_state[3]))
    sim.block.angle = float(goal_state[4])
    for verts in sim._tee_local_polys:
        pts = [
            (float(p.x) * scale, float(p.y) * scale)
            for p in (sim.block.local_to_world(v) for v in verts)
        ]
        draw.polygon(pts, fill=(16, 185, 129, 45), outline=(16, 185, 129, 220))
    sim.block.position, sim.block.angle = saved_b

    # Goal agent ring
    gax, gay = float(goal_state[0]) * scale, float(goal_state[1]) * scale
    draw.ellipse((gax - 11, gay - 11, gax + 11, gay + 11), outline=(16, 185, 129, 220), width=2)

    # Agent trajectory trail
    pts = [(float(s[0]) * scale, float(s[1]) * scale) for s in states[: step_idx + 1]]
    if len(pts) >= 2:
        for i in range(1, len(pts)):
            alpha = int(75 + 175 * (i / len(pts)))
            draw.line([pts[i - 1], pts[i]], fill=(*trail_color, alpha), width=3)

    # Action vector arrow at current agent pos
    if step_idx > 0 and step_idx - 1 < len(actions):
        ax, ay = float(actions[step_idx - 1][0]), float(actions[step_idx - 1][1])
        if abs(ax) + abs(ay) > 0.04:
            cx, cy = pts[-1]
            ex, ey = cx + ax * 42.0, cy + ay * 42.0
            draw.line([(cx, cy), (ex, ey)], fill=(250, 204, 21, 240), width=3)
            draw.ellipse((ex - 3, ey - 3, ex + 3, ey + 3), fill=(250, 204, 21, 255))

    comp = Image.alpha_composite(img, overlay).convert("RGB")

    # Crisp Goal-Frame inset in top-right corner of panel
    inset_sz = 92
    inset_img = Image.fromarray(cv2.resize(goal_inset_rgb, (inset_sz, inset_sz), interpolation=cv2.INTER_AREA))
    ix, iy = panel_size - inset_sz - 8, 8
    d2 = ImageDraw.Draw(comp)
    d2.rectangle((ix - 2, iy - 2, ix + inset_sz + 2, iy + inset_sz + 16), fill=(22, 27, 34), outline=(16, 185, 129), width=2)
    comp.paste(inset_img, (ix, iy))
    d2.text((ix + 10, iy + inset_sz + 1), "GOAL FRAME", fill=(110, 231, 183), font=load_font(10, bold=True))
    return comp


def pose_errors(cur: List[float], goal: List[float]) -> Tuple[float, float]:
    blk = float(np.linalg.norm(np.array(cur[2:4]) - np.array(goal[2:4])))
    ad = abs(float(cur[4]) - float(goal[4]))
    ad = min(ad, 2.0 * math.pi - ad)
    return blk, math.degrees(ad)


def compose_pusht_frame(
    sim: PushTSim,
    ep_meta: Dict,
    fp_ep: Dict,
    npu_ep: Dict,
    step_idx: int,
    ep_rank: int,
    ep_total: int,
    live_data: Dict,
    fp32_data: Dict,
    goal_inset_rgb: np.ndarray,
    fonts: Dict,
) -> np.ndarray:
    W, H = 1280, 720
    canvas = Image.new("RGB", (W, H), (13, 17, 23))
    draw = ImageDraw.Draw(canvas)

    # Header bar
    draw.rectangle((0, 0, W, 86), fill=(22, 27, 34))
    draw.line((0, 86, W, 86), fill=(48, 54, 61), width=2)
    draw.text(
        (36, 16),
        "INTACT / SADL World Model — Live OrangePi 3403 (Hi3403 NPU) PushT-v1",
        fill=(240, 246, 252),
        font=fonts["title"],
    )
    sub = (
        f"Direct Zero-Search H5/RH5  |  v0.2 Conv1x1 + Single-Mask(-25)  |  "
        f"PushT-v1 seed=42 Ep {ep_rank}/{ep_total} (Move {ep_meta['block_displacement_px']:.0f}px)"
    )
    draw.text((36, 54), sub, fill=(139, 148, 158), font=fonts["sub"])

    # Live silicon pill
    draw.rounded_rectangle((W - 318, 20, W - 28, 56), radius=8, fill=(22, 163, 74))
    draw.text((W - 300, 30), "LIVE ORANGEPI 3403 SILICON", fill=(255, 255, 255), font=fonts["badge"])

    fp_states = fp_ep["states"]
    npu_states = npu_ep["states"]
    fp_idx = min(step_idx, len(fp_states) - 1)
    npu_idx = min(step_idx, len(npu_states) - 1)
    fp_done = fp_idx == len(fp_states) - 1 and fp_ep["success"]
    npu_done = npu_idx == len(npu_states) - 1 and npu_ep["success"]

    fp_blk, fp_ang = pose_errors(fp_states[fp_idx], ep_meta["goal_state"])
    npu_blk, npu_ang = pose_errors(npu_states[npu_idx], ep_meta["goal_state"])

    panel_sz = 448
    left_x, right_x, panel_y = 92, 740, 134

    draw.text((left_x, 100), "PyTorch FP32 Reference", fill=(147, 197, 253), font=fonts["h2"])
    draw.text(
        (left_x + 225, 104),
        f"step {fp_idx:02d}  blk {fp_blk:4.1f}px {fp_ang:4.1f}d" + (" OK" if fp_done else ""),
        fill=(74, 222, 128) if fp_done else (201, 209, 217),
        font=fonts["mono"],
    )

    plan_idx = min(npu_idx // 25, max(len(npu_ep.get("plan_ms", [0.0])) - 1, 0))
    cur_plan_ms = npu_ep["plan_ms"][plan_idx] if npu_ep.get("plan_ms") else 0.0
    draw.text((right_x, 100), "Live Hi3403 NPU Silicon", fill=(110, 231, 183), font=fonts["h2"])
    draw.text(
        (right_x + 228, 104),
        f"step {npu_idx:02d}  blk {npu_blk:4.1f}px {npu_ang:4.1f}d" + (" OK" if npu_done else ""),
        fill=(74, 222, 128) if npu_done else (201, 209, 217),
        font=fonts["mono"],
    )

    p_fp = render_pusht_panel(
        sim, fp_states, fp_idx, ep_meta["goal_state"], fp_ep["actions"], goal_inset_rgb,
        panel_size=panel_sz, trail_color=(59, 130, 246),
    )
    p_npu = render_pusht_panel(
        sim, npu_states, npu_idx, ep_meta["goal_state"], npu_ep["actions"], goal_inset_rgb,
        panel_size=panel_sz, trail_color=(16, 185, 129),
    )
    draw.rectangle((left_x - 3, panel_y - 3, left_x + panel_sz + 3, panel_y + panel_sz + 3), outline=(48, 54, 61), width=3)
    draw.rectangle((right_x - 3, panel_y - 3, right_x + panel_sz + 3, panel_y + panel_sz + 3), outline=(34, 197, 94) if npu_done else (48, 54, 61), width=3)
    canvas.paste(p_fp, (left_x, panel_y))
    canvas.paste(p_npu, (right_x, panel_y))

    # Center VS + live plan ms callout
    draw.text((W // 2 - 22, panel_y + panel_sz // 2 - 22), "VS", fill=(110, 118, 129), font=fonts["title"])
    if cur_plan_ms > 0:
        draw.text((W // 2 - 44, panel_y + panel_sz // 2 + 12), f"{cur_plan_ms:.1f} ms/H5", fill=(250, 204, 21), font=fonts["small"])

    # Bottom HUD bar
    bar_y = 602
    draw.rectangle((0, bar_y, W, H), fill=(22, 27, 34))
    draw.line((0, bar_y, W, bar_y), fill=(48, 54, 61), width=2)

    pt_live = live_data["pusht_live_silicon"]
    tr_live = live_data["tworoom_live_silicon"]
    pt_fp = fp32_data["pusht_fp32"]
    tr_fp = fp32_data["tworoom_fp32"]
    parity = live_data["silicon_parity_v2"]
    n_pass = sum(1 for v in parity.values() if v["settled_switch"]["silicon_pass"])
    min_cos = min(v["settled_switch"]["cosine"] for v in parity.values())
    t_pt = pt_live["hw_timing"]
    h1_ms = t_pt["encoder"]["p50_ms"] + t_pt["actor"]["p50_ms"]
    h1_hz = 1000.0 / max(h1_ms, 1e-6)

    cards = [
        (
            "Live PushT-v1 SR (n=10)",
            f"{pt_live['success_rate_pct']:.0f}% vs {pt_fp['success_rate_pct']:.0f}% FP32",
            f"blk {pt_live['mean_final_block_pos_diff']:.1f}px | ang {pt_live['mean_final_angle_diff_deg']:.1f}deg on silicon",
            (74, 222, 128),
        ),
        (
            "Live TwoRoom-v1 SR (n=10)",
            f"{tr_live['success_rate_pct']:.0f}% vs {100.0*tr_fp['successes']/tr_fp['num_episodes']:.0f}% FP32",
            f"mean dist {tr_live['mean_final_dist']:.1f}px | 11.85 MB DDR",
            (96, 165, 250),
        ),
        (
            "v0.2 Conv1x1 Silicon Parity",
            f"{n_pass}/{len(parity)} PASS (cos {min_cos:.5f})",
            "0 CPU fallbacks | 0 ProcessLayer .so",
            (192, 132, 252),
        ),
        (
            "Live OrangePi 3403 NPU",
            f"{h1_ms:.2f} ms H1 ({h1_hz:.1f} Hz)",
            f"Enc {t_pt['encoder']['p50_ms']:.1f} | Act {t_pt['actor']['p50_ms']:.2f} | H5 {t_pt['direct_h5_plan']['p50_ms']:.1f}ms",
            (250, 204, 21),
        ),
    ]

    cw = (W - 72 - 3 * 18) // 4
    for i, (k, val, desc, col) in enumerate(cards):
        cx = 36 + i * (cw + 18)
        draw.rounded_rectangle((cx, bar_y + 14, cx + cw, H - 14), radius=8, fill=(13, 17, 23), outline=(48, 54, 61))
        draw.text((cx + 12, bar_y + 22), k, fill=(139, 148, 158), font=fonts["small"])
        draw.text((cx + 12, bar_y + 44), val, fill=col, font=fonts["metric"])
        draw.text((cx + 12, bar_y + 74), desc, fill=(139, 148, 158), font=fonts["tiny"])

    return np.asarray(canvas, dtype=np.uint8)


def main() -> None:
    live_data = json.loads((ROOT / "artifacts/live_board_v2_results.json").read_text())
    fp32_data = json.loads((ROOT / "artifacts/fp32_v2_reference_traces.json").read_text())

    sim = PushTSim()
    fonts = {
        "title": load_font(23, bold=True),
        "h2": load_font(19, bold=True),
        "sub": load_font(14),
        "badge": load_font(14, bold=True),
        "mono": load_font(14),
        "metric": load_font(18, bold=True),
        "small": load_font(12),
        "tiny": load_font(11),
    }

    frames_dir = ROOT / "artifacts/pusht_video_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old in frames_dir.glob("*.png"):
        old.unlink()

    metas = fp32_data["pusht_episodes"]
    fp_eps = fp32_data["pusht_fp32"]["episodes"]
    npu_eps = live_data["pusht_live_silicon"]["episodes"]

    # Pick 5 compelling solved PushT episodes (sorted by largest T-block displacement!)
    both_ok = [i for i in range(len(metas)) if npu_eps[i]["success"]]
    both_ok.sort(key=lambda i: metas[i]["block_displacement_px"], reverse=True)
    selected_ids = (both_ok[:5] if len(both_ok) >= 5 else list(range(min(5, len(metas)))))

    frame_idx = 0
    ep_frame_counts = []
    for rank, eid in enumerate(selected_ids, start=1):
        meta = metas[eid]
        fp_ep = fp_eps[eid]
        npu_ep = npu_eps[eid]
        goal_inset_rgb = sim.render_rgb_512(state=np.asarray(meta["goal_state"], dtype=np.float64))
        max_steps = max(len(fp_ep["states"]), len(npu_ep["states"]))
        cnt = 0
        for _ in range(5):
            img = compose_pusht_frame(sim, meta, fp_ep, npu_ep, 0, rank, len(selected_ids), live_data, fp32_data, goal_inset_rgb, fonts)
            Image.fromarray(img).save(frames_dir / f"frame_{frame_idx:05d}.png")
            frame_idx += 1
            cnt += 1
        for s in range(max_steps):
            img = compose_pusht_frame(sim, meta, fp_ep, npu_ep, s, rank, len(selected_ids), live_data, fp32_data, goal_inset_rgb, fonts)
            Image.fromarray(img).save(frames_dir / f"frame_{frame_idx:05d}.png")
            frame_idx += 1
            cnt += 1
        for _ in range(14):
            img = compose_pusht_frame(sim, meta, fp_ep, npu_ep, max_steps - 1, rank, len(selected_ids), live_data, fp32_data, goal_inset_rgb, fonts)
            Image.fromarray(img).save(frames_dir / f"frame_{frame_idx:05d}.png")
            frame_idx += 1
            cnt += 1
        ep_frame_counts.append(cnt)

    assets = ROOT / "assets"
    mp4_path = assets / "pusht_hi3403_live_demo.mp4"
    gif_path = assets / "hero_demo.gif"

    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", "12",
            "-i", str(frames_dir / "frame_%05d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
            "-movflags", "+faststart",
            str(mp4_path),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    gif_frames = sum(ep_frame_counts[:3])
    palette = frames_dir / "palette.png"
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", "12",
            "-i", str(frames_dir / "frame_%05d.png"),
            "-frames:v", str(gif_frames),
            "-vf", "fps=10,scale=800:-1:flags=lanczos,palettegen=max_colors=128",
            str(palette),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", "12",
            "-i", str(frames_dir / "frame_%05d.png"),
            "-i", str(palette),
            "-frames:v", str(gif_frames),
            "-lavfi", "fps=10,scale=800:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4",
            str(gif_path),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    print(f"Rendered {frame_idx} frames -> {mp4_path} ({mp4_path.stat().st_size/1e6:.2f} MB)")
    print(f"Rendered Hero GIF ({gif_frames} frames) -> {gif_path} ({gif_path.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
