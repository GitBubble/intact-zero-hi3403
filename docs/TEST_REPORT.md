# Detailed Hi3403 / SS928 Verification & Quantization Attribution Report

This document records the complete empirical measurements, provenance, ONNX op audits, `libinstsim` numeric + liveness gates, **v0.1 → v0.2 live OrangePi 3403 (`Hi3403 / SS928`) silicon latency & float32 parity verification**, and **live OrangePi 3403 silicon closed-loop `TwoRoom-v1` + `PushT-v1` control results** for **INTACT-Zero-Hi3403**.

## 1. Model Provenance & Checkpoints

- **Reference announcement (`2026-12-23 12:35 UTC`)**: `@DavidSunok47` (Junhan Sun) announcing [`Roboparty/INTACT-Zero`](https://github.com/Roboparty/INTACT-Zero) (commit `fe1ee957`, website/videos only at release time: ~18M policy, 3 cameras `Left Wrist / Head / Right Wrist 320x240`, Dual-Arm AgileX Piper 14-DoF, ~5 ms on RTX 5060).
- **Official open-source models converted & verified**:
  1. [`zju3dv/SADL`](https://github.com/zju3dv/SADL) (`arXiv:2611.21596`, HF `DavidSunok/SADL`): `SharedJEPA` (`8.99M` params, multi-task 4-task checkpoint `INTACT_4T_S3072` shared byte-for-byte across `tworoom`/`pusht`/`reacher`, SHA256 `f380f5493d0ec06f75c6c74f95e02c21ee93ca6d2ff2cc8df28d015ee0b3f2d8`).
  2. [`zju3dv/INTACT-JEPA`](https://github.com/zju3dv/INTACT-JEPA) (`arXiv:2607.26056`, HF `INTACT-JEPA/INTACT`, MIT): `JEPA` (`20.95M` params, `intact-goal-e1-single-seed3072.tar.gz`, SHA256 `c1aa0f5427e16b553efca69bb9483e688dca0723920f358c0e7080b9ad2fa541`, `tworoom` and `pusht` checkpoints).
  3. **Reconstructed 18.49M 3-View `INTACT-Zero` (`src/intact_zero_18m.py`)**: ViT-Tiny/14 initialized from official trained `INTACT-JEPA` weights + 3-camera `MultiViewProjector` + 5L AdaLN `ARPredictor` + 3L 14-DoF×5 `IntentActionActor`, calibrated on real 3-camera simulation strips from `Roboparty/INTACT-Zero`.

## 2. v0.2 Breakthrough: Eliminating Real-Silicon `SharedCore` Defects & PushT Quantization Loss (Zero `ProcessLayer`)

### 2.1 Root Causes Discovered in v0.1
1. **Real-silicon `SharedCore` defect masked by `libinstsim`**: In v0.1, all 13 non-`SharedCore` models passed live OrangePi 3403 silicon (`cos = 0.99929–1.00000`), while the 3 `SADL SharedCore` models (`sadl_actor_cm0`, `sadl_predictor_cm0`, `sadl_predictor_cm1`) suffered both cross-model `exec#0` state bleed (`max_abs_diff = 0.28–2.49`) and settled silicon corruption (`cos = 0.965 / -0.005 / 0.027`). Root cause: `CoreBlock`'s `for t in range(3)` tiny sliced-concat attention (`S=1/2/3/4/6`) + 2D/3D `Gemm` lowering hit a real-silicon Hi3403 tiling defect that PC `libinstsim` did not model.
2. **Causal mask `-1e4` INT16 dynamic-range explosion**: Replacing the loop with a standard `-1e4` additive causal mask initially expanded attention logits from `[-5, +5]` to `[-10000, +5]`, coarsening INT16 step size by 400× (`relL2 = 0.1115`). Changing the mask value to **`-25.0`** (`exp(-25) = 1.4e-11 == 0` in FP16/FP32) immediately collapsed quantization error **14.5×**.
3. **Default ATC per-tensor MatMul quantization**: ATC defaults to `--matmul_per_channel_enable=0` and `--gelu_high_precision_mode=0` while `Conv2d` defaults to `--weight_quant_per_channel=1`.

### 2.2 v0.2 Pure-Native Hi3403 Solution (Zero `ProcessLayer`, Zero CPU Fallbacks)
- Rewrote `SharedCore` (`src/test_pico_sharedcore_conv.py`, `src/build_v2_pico_oms.py`) into mathematically identical (`FP32 max_abs_diff <= 1.2e-6`) **single-tensor masked attention (`T=3` actor, `T=6` predictor, `mask = -25.0`)** + **4D NCHW `Conv2d(1x1)` Cube projections** + **fused action embedder + sliced 10-d output head**, compiled with `--compile_mode=1 --matmul_per_channel_enable=1 --gelu_high_precision_mode=1`.
- Result: **zero custom `.so`**, **0 CPU fallbacks**, **23–26% smaller `.om` footprint** (`12.98 → 11.85 MB` total resident DDR), **3×–15.2× lower FP32 error**, and **6/6 live OrangePi 3403 silicon PASS with ZERO `exec#0` state bleed**.

### 2.3 v0.2 Live OrangePi 3403 Silicon Parity & Latency (`orangepiaifly-8g`, `6.6.86-hi3403`)

All 6 v0.2 `.om`s were verified directly on live OrangePi 3403 silicon via persistent `--serve` RPC (`raw_switch` = immediate cross-model switch `enc -> act -> pred` with `req_flags=0`; `settled_switch` = 1× settle pass `req_flags=1`):

| v0.2 `.om` Subgraph | `.om` Size | `libinstsim` vs FP32 (`cos` / `relL2` / Live) | **Live Silicon Raw Switch vs Sim** (`cos` / `relL2`) | **Live Silicon Settled vs Sim** (`cos` / `relL2`) | **Live Silicon `p50`** |
|---|---:|---|---|---|---|
| `sadl_tworoom_encoder_v2_cm1` | 7.62 MB | `0.999979` / `0.0075` / PASS | **`0.999997` / `0.00263`** | **`0.999997` / `0.00241`** | **15.25 ms** |
| `sadl_tworoom_actor_v2_cm1` | 2.10 MB | `0.999839` / `0.0194` / PASS | **`0.999997` / `0.00253`** | **`0.999997` / `0.00253`** | **0.50 ms** |
| `sadl_tworoom_predictor_v2_cm1` | 2.13 MB | `0.999569` / `0.0296` / PASS | **`0.999999` / `0.00173`** | **`0.999999` / `0.00173`** | **0.49 ms** |
| `sadl_pusht_encoder_v2_cm1` | 7.62 MB | `0.999977` / `0.0080` / PASS | **`0.999998` / `0.00220`** | **`0.999994` / `0.00354`** | **15.25 ms** |
| `sadl_pusht_actor_v2_cm1` | 2.10 MB | `0.999917` / `0.0158` / PASS | **`1.000000` / `0.00191`** | **`1.000000` / `0.00191`** | **0.50 ms** |
| `sadl_pusht_predictor_v2_cm1` | 2.13 MB | `0.999971` / `0.0077` / PASS | **`0.999999` / `0.00164`** | **`0.999999` / `0.00164`** | **0.49 ms** |

### 2.4 Live OrangePi 3403 Silicon Closed-Loop Control (`TwoRoom-v1` & `PushT-v1`, `seed=42`, `H5/RH5`)

Both simulators ran natively on OrangePi 3403 (`Python 3.10.12`, `numpy`, `cv2`, bundled `aarch64 cp310` `pymunk==7.4.0`) driven step-by-step by live Hi3403 NPU silicon (`req_flags=0`, zero settle overhead):

| Task (`n=10`, held-out `seed=42`) | PyTorch FP32 Reference | **LIVE OrangePi 3403 Hi3403 NPU** | **Live Silicon H=1 (`p50`)** | **Live Silicon H=5 Plan (`p50`)** |
|---|---|---|---|---|
| **TwoRoom-v1** (2D doorway navigation) | **100.0% (10/10)** · `dist 14.68 px` | **100.0% (10/10)** · `dist 14.81 px` | **15.75 ms (63.5 Hz)** | **19.73 ms (50.67 Hz)** |
| **PushT-v1** (`pymunk` rigid-body T-push) | **80.0% (8/10)** · `pos 28.1 / blk 23.9 px / 14.0°` | **80.0% (8/10)** · `pos 28.1 / blk 24.8 px / 14.9°` | **15.75 ms (63.5 Hz)** | **19.74 ms (50.67 Hz)** |

Every single PushT episode (`ep0..ep9`) produced **10/10 identical pass/fail outcomes** between PyTorch FP32 and live Hi3403 silicon, with solved episodes aligning the T-block to **`0.8°–4.9°`** and **`8.8–17.2 px`**.

## 3. v0.1 Full Model Catalog: Live OrangePi 3403 Latency & Parity Baseline

- **Hardware**: Orange Pi Ai Fly eMMC (`Hi3403 / SS928`, `SVP_NNN V101`, 4× ARM Cortex-A55, 3.8 GiB RAM, Linux `6.6.86-hi3403`, community `/dev/svp_npu` `ot_svp_npu` driver).
- **Linkage fix**: Community `/usr/lib/svp_npu/libsvp_acl.so` omits peer SVP shared libraries from `DT_NEEDED`; `board/run_on_orangepi.sh` and `board/run_v2_on_orangepi.sh` detect this automatically and set `LD_PRELOAD`.

| Suite (`WARMUP=10, REPEAT=50, H=5`) | Resident DDR | Encoder `p50` | Actor `p50` | Predictor `p50` | **Direct H=1 `p50` (Hz)** | **Direct H=5 `p50` (Hz)** | Silicon Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| `sadl_v2` (TwoRoom / PushT, recommended) | **11.85 MB** | 15.25 ms | 0.50 ms | 0.49 ms | **15.75 ms (63.5 Hz)** | **19.73 ms (50.7 Hz)** | **6/6 PASS (`≥0.999997`)** |
| `sadl_official_a8w8` (v0.1 A8W8 speed ref) | 12.81 MB | 11.78 ms | 0.48 ms | 0.56 ms | **12.25 ms (81.6 Hz)** | **16.38 ms (61.0 Hz)** | Enc PASS / v0.1 Core ✗ |
| `intact_jepa_e1_a16w8` (20.95M) | 23.03 MB | 14.36 ms | 0.35 ms | 1.69 ms | **14.71 ms (68.0 Hz)** | **22.88 ms (43.7 Hz)** | **PASS (`0.99957–1.00000`)** |
| `iz18m_1view_shared_a16w8` + `fusion_a8w8` | **11.13 MB (H1)** | 3×14.30 + 0.19 ms | 0.37 ms | 1.35 ms | **43.45 ms (23.0 Hz)** | **50.35 ms (19.9 Hz)** | **PASS (`0.99999–1.00000`)** |
| `iz18m_3view_mono_a16w8` (`cm1`) | 33.65 MB | 42.87 ms | 0.37 ms | 1.33 ms | **43.24 ms (23.1 Hz)** | **50.02 ms (20.0 Hz)** | **PASS (`0.99998–1.00000`)** |
| `iz18m_3view_mono_a8w8` (`cm0`) | 33.11 MB | 35.13 ms | 0.36 ms | 1.25 ms | **35.49 ms (28.2 Hz)** | **41.96 ms (23.8 Hz)** | Act/Pred PASS, Enc `0.9985` |

## 4. Key Architectural Attribution Findings

1. **Why SADL gives a 15× quantization-robustness advantage on Hi3403**: Both `intact_jepa_vit_only` (`relL2=0.0228`) and `sadl_encoder` (`relL2=0.0224`) quantize cleanly through ViT-Tiny/14. Without SADL, `intact_jepa_encoder`'s projector `BatchNorm1d` collapses (`running_var` down to `9.16e-4`, Jacobian amplification `14.6×–30.9×`), blowing error to `33.3%` (`30.5%` unfolded). SADL raises `bn_var_min` 404× to `0.370`, yielding `relL2 = 0.0075` in v0.2 (`cos = 0.999998` on real silicon).
2. **ATC multi-input port reordering**: ATC reversed `(z_cur, z_goal, prev_action)` on `intact_jepa_actor_cm1.om`. `board/intact_hi3403_runner.c` resolves all inputs strictly via `svp_acl_mdl_get_input_index_by_name()`.
3. **Static `T=3` causal equivalence & CLS-only L12 ViT**: One static `T=3` `.om` covers `T=1/2/3` (`<1e-5`); restricting ViT layer 11 to CLS cuts ~8% FLOPs at zero error.

## 5. Machine-Readable Artifacts

- `reports/live_board_v2_results.json` (verbatim OrangePi 3403 v0.2 6/6 parity + live closed-loop TwoRoom & PushT traces & timing, SHA256 `b64dfad69197d2f57d3882e7f7a70594e6c21be463c6b1737cc09b240fe49af0`)
- `reports/v2_pico_oms_gate_report.json`
- `reports/board_verification_report.json` (v0.1 17-model baseline & `SharedCore` defect audit)
- `reports/onnx_export_manifest.json` · `reports/hi3403_compile_and_gate_report.json` · `reports/closed_loop_sadl_cm1_h5.json`
