#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Track A Hi3403/SS928 (V101) ATC compiler + libinstsim numeric & liveness gate.

Compiles exported ONNX subgraphs inside linux/amd64 Docker (svp-pico-amd64:latest)
against unified_ddk ATC, runs real instruction-accurate simulation (libinstsim)
via svp_acl_board_probe on held-out real inputs (disjoint from calibration),
handles SVP stride alignment dynamically from model_desc, and evaluates:
  - cosine, lsq_gain, norm_ratio, relative_l2, max_abs_err, rmse
  - algebraic self-consistency checks
  - additive direction-changing liveness probes on EVERY input
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parent.parent
SDK_HOST = Path(os.environ.get("SVP_SDK_DIR", str(ROOT.parent / "svp_nnn_enablement/scratchpad/svp_sdk")))
PROBE_SRC_HOST = Path(os.environ.get("SVP_PROBE_SRC", str(ROOT / "board/intact_hi3403_runner.c")))
DOCKER_IMAGE = "svp-pico-amd64:latest"
DOCKER_PLATFORM = "linux/amd64"
HOT_CONTAINER = "intact-pico-sim-hot"

sys.path.insert(0, str(ROOT / "src"))
from export_onnx import patchify_nchw
from intact_official import load_intact_jepa_e1, load_sadl_shared_jepa
from intact_zero_18m import build_intact_zero_18m, load_3view_poster_tensors
from pico_gate import compute_numeric_metrics, evaluate_liveness_probe, summarize_batch_gates
from tworoom_sim import TwoRoomSim, normalize_action_block


def ensure_hot_container() -> None:
    """Keep a persistent x86_64 simulator container alive to eliminate per-call
    container startup overhead and build the x86 libinstsim probe once."""
    r = subprocess.run(
        ["docker", "ps", "-q", "-f", f"name=^{HOT_CONTAINER}$"],
        capture_output=True,
        text=True,
    )
    if not r.stdout.strip():
        subprocess.run(["docker", "rm", "-f", HOT_CONTAINER], capture_output=True)
        cmd = [
            "docker",
            "run",
            "-d",
            "--name",
            HOT_CONTAINER,
            "--platform",
            DOCKER_PLATFORM,
            "-v",
            f"{ROOT}:/work",
            "-v",
            f"{SDK_HOST}:/sdk:ro",
            "-v",
            f"{PROBE_SRC_HOST}:/probe/svp_acl_board_probe.c:ro",
            "-w",
            "/work",
            DOCKER_IMAGE,
            "sleep",
            "infinity",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Failed to start hot container: {res.stderr}")

    # Build cached x86 name-bound runner (same C source as OrangePi AArch64 runner)
    build_sh = r"""
set -e
RUNNER=/work/artifacts/sim_probe/intact_hi3403_runner_x86
if [ ! -x "$RUNNER" ] || [ /work/board/intact_hi3403_runner.c -nt "$RUNNER" ]; then
  mkdir -p "$(dirname "$RUNNER")"
  gcc -O2 -Wall -Wextra /work/board/intact_hi3403_runner.c \
    -I/sdk/unified_ddk/acllib/include/acl \
    -L/sdk/unified_ddk/toolkit/tools/sim/lib \
    -Wl,-rpath,/sdk/unified_ddk/toolkit/tools/sim/lib \
    -linstsim -lfuncsim -laicpu -lpthread -ldl -lm \
    -o "$RUNNER.tmp"
  mv -f "$RUNNER.tmp" "$RUNNER"
fi
echo "RUNNER_OK $RUNNER"
"""
    res = docker_exec(build_sh)
    if res.returncode != 0 or "RUNNER_OK" not in res.stdout:
        raise RuntimeError(f"Runner build failed:\n{res.stdout}\n{res.stderr}")


def docker_exec(script: str, timeout: int = 600) -> subprocess.CompletedProcess:
    env_prefix = (
        "export DDK_PATH=/sdk/unified_ddk\n"
        "export PATH=/sdk/unified_ddk/atc/bin:$PATH\n"
        "export LD_LIBRARY_PATH=/sdk/unified_ddk/toolkit/tools/sim/lib:/sdk/unified_ddk/atc/lib64:/sdk/unified_ddk/atc/third_party_lib:${LD_LIBRARY_PATH:-}\n"
    )
    return subprocess.run(
        ["docker", "exec", "-w", "/work", HOT_CONTAINER, "bash", "-lc", env_prefix + script],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def parse_model_desc(stdout: str) -> Dict[str, List[Dict[str, Any]]]:
    """Parse svp_acl_board_probe model_desc output for input/output sizes, strides, dims."""
    desc: Dict[str, List[Dict[str, Any]]] = {"inputs": [], "outputs": []}
    pat_meta = re.compile(r"^\s*(input|output)\[(\d+)\]\.size=(\d+)\s+stride=(\d+)\s+dtype=(\d+)")
    pat_dims = re.compile(r"^\s*(input|output)\[(\d+)\]\.dims=\[([^\]]*)\]")
    by_key: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for line in stdout.splitlines():
        m = pat_meta.match(line)
        if m:
            kind, idx = m.group(1), int(m.group(2))
            entry = by_key.setdefault((kind, idx), {})
            entry.update(
                size=int(m.group(3)),
                stride=int(m.group(4)),
                dtype=int(m.group(5)),
            )
            continue
        m = pat_dims.match(line)
        if m:
            kind, idx = m.group(1), int(m.group(2))
            dims = [int(x) for x in m.group(3).split(",") if x.strip()]
            entry = by_key.setdefault((kind, idx), {})
            entry["dims"] = dims
    for kind in ("input", "output"):
        idxs = sorted(i for (k, i) in by_key if k == kind)
        desc[kind + "s"] = [by_key[(kind, i)] for i in idxs]
    return desc


def pack_strided_f32(arr: np.ndarray, meta: Dict[str, Any]) -> bytes:
    """Pack float32 tensor into exact SVP stride-padded byte buffer."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    target_bytes = int(meta["size"])
    stride = int(meta["stride"])
    if a.nbytes == target_bytes:
        return a.tobytes()
    dims = meta.get("dims") or list(a.shape)
    last_dim = int(dims[-1])
    rows = int(np.prod(dims[:-1])) if len(dims) > 1 else 1
    assert a.size == rows * last_dim, f"Element mismatch: {a.shape} vs dims {dims}"
    stride_f32 = stride // 4
    assert rows * stride == target_bytes, (
        f"Unexpected stride layout: rows={rows} stride={stride} vs size={target_bytes}"
    )
    buf = np.zeros((rows, stride_f32), dtype=np.float32)
    buf[:, :last_dim] = a.reshape(rows, last_dim)
    return buf.tobytes()


def unpack_strided_f32(raw: bytes, meta: Dict[str, Any], logical_shape: Tuple[int, ...]) -> np.ndarray:
    """Unpack SVP stride-padded output byte buffer back to logical float32 shape."""
    expected_elems = int(np.prod(logical_shape))
    arr = np.frombuffer(raw, dtype=np.float32)
    if arr.size == expected_elems:
        return arr.reshape(logical_shape).copy()
    dims = meta.get("dims") or list(logical_shape)
    last_dim = int(dims[-1])
    rows = int(np.prod(dims[:-1])) if len(dims) > 1 else 1
    stride_f32 = int(meta["stride"]) // 4
    if arr.size >= rows * stride_f32 and stride_f32 >= last_dim:
        unpacked = arr[: rows * stride_f32].reshape(rows, stride_f32)[:, :last_dim]
        if unpacked.size == expected_elems:
            return unpacked.reshape(logical_shape).copy()
    # Fallback: leading contiguous elements
    return arr[:expected_elems].reshape(logical_shape).copy()


def inspect_om_desc(om_rel: str) -> Dict[str, Any]:
    res = docker_exec(
        f"/work/artifacts/sim_probe/intact_hi3403_runner_x86 --inspect --encoder-om /work/{shlex.quote(om_rel)}"
    )
    if res.returncode != 0:
        raise RuntimeError(f"runner --inspect failed on {om_rel}:\n{res.stdout}\n{res.stderr}")
    for line in reversed(res.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            return json.loads(line)
    raise RuntimeError(f"No JSON desc from runner --inspect on {om_rel}:\n{res.stdout}")


def run_om_libinstsim(
    om_rel: str,
    input_map: Dict[str, np.ndarray],
    output_shape: Tuple[int, ...],
    work_dir: Path,
    tag: str,
    desc: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Execute one OM on x86 libinstsim with exact name-resolved SVP stride packing."""
    if desc is None:
        desc = inspect_om_desc(om_rel)
    by_name = {inp["name"]: inp for inp in desc["inputs"]}
    work_dir.mkdir(parents=True, exist_ok=True)
    in_args = []
    for name, arr in input_map.items():
        if name not in by_name:
            raise KeyError(f"Input '{name}' not in OM inputs {list(by_name.keys())}")
        meta = by_name[name]
        p = work_dir / f"{tag}.in_{name}.bin"
        p.write_bytes(pack_strided_f32(arr, meta))
        in_args.append(f"--enc-in {shlex.quote(name + '=/work/' + str(p.relative_to(ROOT)))}")
    out_path = work_dir / f"{tag}.out.bin"
    out_rel = str(out_path.relative_to(ROOT))
    cmd = (
        f"/work/artifacts/sim_probe/intact_hi3403_runner_x86 --single "
        f"--encoder-om /work/{shlex.quote(om_rel)} "
        f"{' '.join(in_args)} --enc-out /work/{shlex.quote(out_rel)}"
    )
    res = docker_exec(cmd, timeout=300)
    if res.returncode != 0 or not out_path.exists():
        raise RuntimeError(f"libinstsim execute failed on {om_rel}:\n{res.stdout}\n{res.stderr}")
    return unpack_strided_f32(out_path.read_bytes(), desc["outputs"][0], output_shape)


def compile_onnx_to_om(
    name: str,
    onnx_rel: str,
    input_shapes: Dict[str, List[int]],
    image_lists: Dict[str, str],
    out_prefix_rel: str,
    compile_mode: int = 1,
    online_model_type: Optional[int] = None,
    extra_flags: str = "",
) -> Dict[str, Any]:
    """Run Hi3403/SS928 V101 ATC inside x86 Docker."""
    shape_arg = ";".join(f"{k}:{','.join(str(d) for d in v)}" for k, v in input_shapes.items())
    type_arg = ";".join(f"{k}:FP32" for k in input_shapes.keys())
    img_arg = ";".join(f"{k}:/work/{v}" for k, v in image_lists.items())
    omt_arg = f"--online_model_type={online_model_type}" if online_model_type is not None else ""

    log_path = ROOT / (out_prefix_rel + ".atc.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    om_path = ROOT / (out_prefix_rel + ".om")

    cmd = (
        f"atc --model=/work/{shlex.quote(onnx_rel)} --framework=5 "
        f"--output=/work/{shlex.quote(out_prefix_rel)} "
        f"--soc_version=SS928V100 --npu_arch=V101 --mode=0 "
        f"--compile_mode={compile_mode} "
        f"--input_shape={shlex.quote(shape_arg)} "
        f"--input_type={shlex.quote(type_arg)} "
        f"--image_list={shlex.quote(img_arg)} "
        f"{omt_arg} {extra_flags}"
    )
    t0 = time.perf_counter()
    res = docker_exec(cmd, timeout=600)
    elapsed = time.perf_counter() - t0
    full_log = res.stdout + "\n" + res.stderr
    log_path.write_text(full_log)

    ok = res.returncode == 0 and om_path.exists() and om_path.read_bytes()[:4] == b"PICO"
    warns = [ln for ln in full_log.splitlines() if "WARN" in ln or "Fp32ToFp16" in ln or "CheckLtpParamRange" in ln]
    errs = [ln for ln in full_log.splitlines() if "ERROR" in ln or "error code" in ln.lower()]
    cpu_ops = [ln for ln in full_log.splitlines() if "aicpu" in ln.lower() or "cpu" in ln.lower() and "layer" in ln.lower()]
    info = {
        "name": name,
        "onnx": onnx_rel,
        "om": out_prefix_rel + ".om",
        "compile_mode": compile_mode,
        "online_model_type": online_model_type,
        "atc_rc": res.returncode,
        "compile_sec": round(elapsed, 2),
        "ok": ok,
        "om_bytes": om_path.stat().st_size if om_path.exists() else 0,
        "warn_count": len(warns),
        "sample_warns": warns[:5],
        "sample_errors": errs[:8],
        "cpu_mentions": len(cpu_ops),
        "log": str(log_path.relative_to(ROOT)),
    }
    if ok:
        info["model_desc"] = inspect_om_desc(out_prefix_rel + ".om")
    return info


def gate_om_on_heldout(
    om_rel: str,
    onnx_path: Path,
    heldout_samples: List[Dict[str, np.ndarray]],
    sim_work_dir: Path,
    tag: str,
    desc: Dict[str, List[Dict[str, Any]]],
    thresholds: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run held-out samples through ORT FP32 reference and Hi3403 libinstsim,
    compute full pico-quant metrics + additive direction-changing liveness probes."""
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_names = [inp.name for inp in sess.get_inputs()]
    rows = []
    base_dev = None
    base_ref = None
    for idx, sample in enumerate(heldout_samples):
        ref_out = sess.run(None, {k: sample[k].astype(np.float32) for k in in_names})[0]
        dev_out = run_om_libinstsim(
            om_rel,
            {k: sample[k] for k in in_names},
            tuple(ref_out.shape),
            sim_work_dir,
            f"{tag}_s{idx}",
            desc=desc,
        )
        m = compute_numeric_metrics(dev_out, ref_out, thresholds=thresholds)
        rows.append(m)
        if idx == 0:
            base_dev = dev_out
            base_ref = ref_out

    # Liveness probes: perturb each input independently with an additive non-collinear signal
    rng = np.random.default_rng(777)
    liveness = []
    sample0 = heldout_samples[0]
    for k in in_names:
        pert = {name: arr.copy() for name, arr in sample0.items()}
        arr = pert[k]
        scale = max(0.35 * float(np.std(arr)), 0.25)
        pert[k] = (arr + rng.normal(0.0, scale, size=arr.shape).astype(np.float32)).astype(np.float32)
        pert_ref = sess.run(None, {nm: pert[nm].astype(np.float32) for nm in in_names})[0]
        pert_dev = run_om_libinstsim(
            om_rel,
            {nm: pert[nm] for nm in in_names},
            tuple(pert_ref.shape),
            sim_work_dir,
            f"{tag}_live_{k}",
            desc=desc,
        )
        liveness.append(evaluate_liveness_probe(base_dev, pert_dev, base_ref, pert_ref, k))

    summary = summarize_batch_gates(rows)
    summary["liveness_all_pass"] = all(lv["pass"] for lv in liveness)
    return {
        "summary": summary,
        "per_sample": rows,
        "liveness": liveness,
    }


def build_heldout_suites() -> Dict[str, List[Dict[str, np.ndarray]]]:
    """Held-out real evaluation inputs (strictly disjoint from seed=100 calib)."""
    ckpt_root = ROOT / "checkpoints"
    tworoom_stats = json.loads((ckpt_root / "sadl_tworoom/action_stats.json").read_text())
    mean = np.asarray(tworoom_stats["mean"], dtype=np.float32)
    std = np.asarray(tworoom_stats["std"], dtype=np.float32)
    sim = TwoRoomSim()
    eps = sim.generate_reachable_episodes(num_episodes=6, seed=42)

    jepa = load_intact_jepa_e1(
        ckpt_root / "intact_jepa_e1/checkpoints/intact_goal_tworoom_s3072_p77_v1/weights_epoch_1.pt",
        action_dim=10,
    )
    sadl, _ = load_sadl_shared_jepa(ckpt_root / "sadl_tworoom")

    def collect_for(model):
        enc_s, enc_p, act_s, pred_s = [], [], [], []
        with torch.inference_mode():
            for ep in eps[:4]:
                sim.reset(ep["start_state"], ep["goal_state"])
                obs_t = sim.render_normalized_tensor(sim.agent_position)
                goal_t = sim.render_normalized_tensor(sim.target_position)
                obs_np = obs_t.numpy().astype(np.float32)
                enc_s.append({"pixels": obs_np})
                enc_p.append({"patches": patchify_nchw(obs_np)})

                z_obs = model.encode_frame(obs_t)
                z_goal = model.encode_frame(goal_t)
                prev_norm = normalize_action_block(ep["prev_action_raw"], mean, std)[None, :]
                act_s.append(
                    {
                        "z_cur": z_obs.numpy().astype(np.float32),
                        "z_goal": z_goal.numpy().astype(np.float32),
                        "prev_action": prev_norm,
                    }
                )
                # Build real T=3 context by rolling 2 steps
                emb_hist = z_obs.unsqueeze(1)
                act_hist = torch.from_numpy(prev_norm).unsqueeze(1)
                for _ in range(3):
                    zc = emb_hist[:, -1]
                    pe = model.action_encoder(act_hist[:, -1:])[:, -1]
                    a = model.intent_actor.action_mean(zc, z_goal - zc, pe)
                    sz = min(3, emb_hist.size(1))
                    ectx = emb_hist[:, -sz:]
                    actx = act_hist[:, -sz:].clone()
                    actx[:, -1] = a
                    pnext = model.predict(ectx, model.action_encoder(actx))[:, -1:]
                    al = act_hist.clone()
                    al[:, -1] = a
                    emb_hist = torch.cat([emb_hist, pnext], dim=1)
                    act_hist = torch.cat([al, a.unsqueeze(1)], dim=1)
                pred_s.append(
                    {
                        "emb_ctx": emb_hist[:, -3:].numpy().astype(np.float32),
                        "act_ctx": act_hist[:, -3:].numpy().astype(np.float32),
                    }
                )
        return enc_s, enc_p, act_s, pred_s

    j_enc, j_encp, j_act, j_pred = collect_for(jepa)
    s_enc, s_encp, s_act, s_pred = collect_for(sadl)

    # Held-out 3-view INTACT-Zero inputs (shifted crops & unseen eval lighting on real posters)
    iz = build_intact_zero_18m(
        ckpt_root / "intact_jepa_e1/checkpoints/intact_goal_pusht_s3072_p77_v1/weights_epoch_1.pt"
    )
    posters = load_3view_poster_tensors(ckpt_root / "intact_zero_posters")
    rng = np.random.default_rng(999)
    iz_enc, iz_1v, iz_fuse, iz_act, iz_pred = [], [], [], [], []
    with torch.inference_mode():
        for i, (_, arr) in enumerate(posters[:3]):
            # Mild held-out lighting + horizontal roll shift (unseen during calib)
            v = np.roll(arr * np.float32(1.06) - np.float32(0.04), shift=3 + i, axis=-1).astype(np.float32)
            iz_enc.append({"cam_left": v[0:1], "cam_head": v[1:2], "cam_right": v[2:3]})
            iz_1v.append({"cam": v[1:2]})
            cls3 = (
                iz.encoder(pixel_values=torch.from_numpy(v), interpolate_pos_encoding=False)
                .last_hidden_state[:, 0]
                .numpy()
                .astype(np.float32)
            )
            iz_fuse.append({"cls_left": cls3[0:1], "cls_head": cls3[1:2], "cls_right": cls3[2:3]})
            z = iz.encode_3views(torch.from_numpy(v)).numpy().astype(np.float32)
            zg = iz.encode_3views(torch.from_numpy(posters[(i + 1) % len(posters)][1])).numpy().astype(np.float32)
            iz_act.append(
                {
                    "z_cur": z,
                    "z_goal": zg,
                    "prev_action": rng.uniform(-0.7, 0.7, size=(1, 70)).astype(np.float32),
                    "proprio": rng.uniform(-0.9, 0.9, size=(1, 14)).astype(np.float32),
                }
            )
            iz_pred.append(
                {
                    "emb_ctx": np.concatenate([z, zg, 0.5 * (z + zg)], axis=0)[None, :, :].astype(np.float32),
                    "act_ctx": rng.uniform(-0.7, 0.7, size=(1, 3, 70)).astype(np.float32),
                    "proprio_ctx": rng.uniform(-0.9, 0.9, size=(1, 3, 14)).astype(np.float32),
                }
            )

    return {
        "intact_jepa_encoder": j_enc,
        "intact_jepa_encoder_patch": j_encp,
        "intact_jepa_actor": j_act,
        "intact_jepa_predictor": j_pred,
        "sadl_encoder": s_enc,
        "sadl_encoder_patch": s_encp,
        "sadl_actor": s_act,
        "sadl_predictor": s_pred,
        "iz18m_encoder_3view": iz_enc,
        "iz18m_vision_1view": iz_1v,
        "iz18m_multiview_fusion": iz_fuse,
        "iz18m_actor": iz_act,
        "iz18m_predictor": iz_pred,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", type=int, nargs="+", default=[1, 0], help="ATC compile_mode list (1=A16W8, 0=A8W8)")
    ap.add_argument("--models", nargs="+", default=None, help="Subset of model names to compile")
    ap.add_argument("--profile-type2", action="store_true", help="Also emit --online_model_type=2 OMs for msprof")
    args = ap.parse_args()

    ensure_hot_container()
    onnx_manifest = json.loads((ROOT / "artifacts/onnx_export_manifest.json").read_text())
    heldout = build_heldout_suites()

    # Map model name -> calibration image_list paths (relative to ROOT)
    calib_map = {
        "intact_jepa_encoder": {"pixels": "artifacts/calib/intact_jepa_enc.pixels.image_list"},
        "intact_jepa_encoder_patch": {"patches": "artifacts/calib/intact_jepa_enc_patch.patches.image_list"},
        "intact_jepa_actor": {
            "z_cur": "artifacts/calib/intact_jepa_actor.z_cur.image_list",
            "z_goal": "artifacts/calib/intact_jepa_actor.z_goal.image_list",
            "prev_action": "artifacts/calib/intact_jepa_actor.prev_action.image_list",
        },
        "intact_jepa_predictor": {
            "emb_ctx": "artifacts/calib/intact_jepa_pred.emb_ctx.image_list",
            "act_ctx": "artifacts/calib/intact_jepa_pred.act_ctx.image_list",
        },
        "sadl_encoder": {"pixels": "artifacts/calib/sadl_enc.pixels.image_list"},
        "sadl_encoder_patch": {"patches": "artifacts/calib/sadl_enc_patch.patches.image_list"},
        "sadl_actor": {
            "z_cur": "artifacts/calib/sadl_actor.z_cur.image_list",
            "z_goal": "artifacts/calib/sadl_actor.z_goal.image_list",
            "prev_action": "artifacts/calib/sadl_actor.prev_action.image_list",
        },
        "sadl_predictor": {
            "emb_ctx": "artifacts/calib/sadl_pred.emb_ctx.image_list",
            "act_ctx": "artifacts/calib/sadl_pred.act_ctx.image_list",
        },
        "iz18m_encoder_3view": {
            "cam_left": "artifacts/calib/iz18m_enc3.cam_left.image_list",
            "cam_head": "artifacts/calib/iz18m_enc3.cam_head.image_list",
            "cam_right": "artifacts/calib/iz18m_enc3.cam_right.image_list",
        },
        "iz18m_vision_1view": {"cam": "artifacts/calib/iz18m_1view.cam.image_list"},
        "iz18m_multiview_fusion": {
            "cls_left": "artifacts/calib/iz18m_fuse.cls_left.image_list",
            "cls_head": "artifacts/calib/iz18m_fuse.cls_head.image_list",
            "cls_right": "artifacts/calib/iz18m_fuse.cls_right.image_list",
        },
        "iz18m_actor": {
            "z_cur": "artifacts/calib/iz18m_actor.z_cur.image_list",
            "z_goal": "artifacts/calib/iz18m_actor.z_goal.image_list",
            "prev_action": "artifacts/calib/iz18m_actor.prev_action.image_list",
            "proprio": "artifacts/calib/iz18m_actor.proprio.image_list",
        },
        "iz18m_predictor": {
            "emb_ctx": "artifacts/calib/iz18m_pred.emb_ctx.image_list",
            "act_ctx": "artifacts/calib/iz18m_pred.act_ctx.image_list",
            "proprio_ctx": "artifacts/calib/iz18m_pred.proprio_ctx.image_list",
        },
    }

    target_models = args.models or list(calib_map.keys())
    om_dir = ROOT / "artifacts/om"
    sim_dir = ROOT / "artifacts/sim_eval"
    om_dir.mkdir(parents=True, exist_ok=True)
    sim_dir.mkdir(parents=True, exist_ok=True)

    report_path = ROOT / "artifacts/hi3403_compile_and_gate_report.json"
    results: Dict[str, Any] = (
        json.loads(report_path.read_text()) if report_path.exists() else {"models": {}}
    )
    results["schema"] = "intact_zero.hi3403_v101_compile_and_libinstsim_gate.v1"
    results["soc_version"] = "SS928V100"
    results["npu_arch"] = "V101"
    results["production_eligible"] = False  # Requires on-board silicon byte-parity + timing gate

    for mname in target_models:
        minfo = onnx_manifest[mname]
        onnx_rel = str(Path(minfo["onnx"]).relative_to(ROOT))
        entry = results["models"].setdefault(mname, {})
        for mode in args.modes:
            mode_key = f"cm{mode}"  # cm1=A16W8, cm0=A8W8
            out_prefix = f"artifacts/om/{mname}_{mode_key}"
            print(f"\n==> Compiling {mname} (compile_mode={mode}) ...", flush=True)
            cinfo = compile_onnx_to_om(
                name=mname,
                onnx_rel=onnx_rel,
                input_shapes=minfo["inputs"],
                image_lists=calib_map[mname],
                out_prefix_rel=out_prefix,
                compile_mode=mode,
            )
            if cinfo["ok"]:
                print(
                    f"    ATC OK: {cinfo['om_bytes']/1e6:.2f} MB in {cinfo['compile_sec']}s "
                    f"(warns={cinfo['warn_count']}, cpu_mentions={cinfo['cpu_mentions']})",
                    flush=True,
                )
                gate = gate_om_on_heldout(
                    om_rel=cinfo["om"],
                    onnx_path=Path(minfo["onnx"]),
                    heldout_samples=heldout[mname],
                    sim_work_dir=sim_dir / f"{mname}_{mode_key}",
                    tag=f"{mname}_{mode_key}",
                    desc=cinfo["model_desc"],
                )
                cinfo["libinstsim_gate"] = gate
                s = gate["summary"]
                status = "PASS" if (s["all_pass"] and s["liveness_all_pass"]) else "FAIL"
                print(
                    f"    libinstsim [{status}] cos_min={s['cosine_min']:.6f} "
                    f"lsq=[{s['lsq_gain_min']:.4f},{s['lsq_gain_max']:.4f}] "
                    f"norm=[{s['norm_ratio_min']:.4f},{s['norm_ratio_max']:.4f}] "
                    f"relL2_max={s['relative_l2_max']:.4f} maxerr={s['max_abs_err_worst']:.4f} "
                    f"live={s['liveness_all_pass']}",
                    flush=True,
                )
            else:
                print(
                    f"    ATC FAILED (rc={cinfo['atc_rc']}): {cinfo['sample_errors'][:3]}",
                    flush=True,
                )
            entry[mode_key] = cinfo
            report_path.write_text(json.dumps(results, indent=2) + "\n")

            if args.profile_type2 and cinfo["ok"]:
                p_prefix = f"artifacts/om/{mname}_{mode_key}_prof"
                pinfo = compile_onnx_to_om(
                    name=f"{mname}_prof",
                    onnx_rel=onnx_rel,
                    input_shapes=minfo["inputs"],
                    image_lists=calib_map[mname],
                    out_prefix_rel=p_prefix,
                    compile_mode=mode,
                    online_model_type=2,
                )
                entry[f"{mode_key}_prof"] = pinfo
                report_path.write_text(json.dumps(results, indent=2) + "\n")

    print(f"\nReport saved -> {report_path}")


if __name__ == "__main__":
    main()
