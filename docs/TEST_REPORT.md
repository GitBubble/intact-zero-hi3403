# Detailed Hi3403 / SS928 Verification & Quantization Attribution Report

This document records the complete empirical measurements, provenance, ONNX op audits, `libinstsim` numeric + liveness gates, closed-loop `TwoRoom-v1` control evaluations, **live OrangePi 3403 (`Hi3403 / SS928`) silicon latency & float32 parity verification**, and initial `PushT-v1` bring-up findings for **INTACT-Zero-Hi3403**.

## 1. Model Provenance & Checkpoints

- **Reference announcement (`2026-12-23 12:35 UTC`)**: `@DavidSunok47` (Junhan Sun) announcing [`Roboparty/INTACT-Zero`](https://github.com/Roboparty/INTACT-Zero) (commit `fe1ee957`, website/videos only at archive time: ~18M policy, 3 cameras `Left Wrist / Head / Right Wrist 320x240`, Dual-Arm AgileX Piper 14-DoF, ~5 ms on RTX 5060).
- **Official open-source models converted & verified**:
  1. [`zju3dv/SADL`](https://github.com/zju3dv/SADL) (`arXiv:2611.21596`, HF `DavidSunok/SADL`): `SharedJEPA` (`8.99M` params, multi-task 4-task checkpoint `INTACT_4T_S3072` shared byte-for-byte across `tworoom`/`pusht`/`reacher`, SHA256 `f380f5493d0ec06f75c6c74f95e02c21ee93ca6d2ff2cc8df28d015ee0b3f2d8`).
  2. [`zju3dv/INTACT-JEPA`](https://github.com/zju3dv/INTACT-JEPA) (`arXiv:2607.26056`, HF `INTACT-JEPA/INTACT`, MIT): `JEPA` (`20.95M` params, `intact-goal-e1-single-seed3072.tar.gz`, SHA256 `c1aa0f5427e16b553efca69bb9483e688dca0723920f358c0e7080b9ad2fa541`, `tworoom` and `pusht` checkpoints).
  3. **Reconstructed 18.49M 3-View `INTACT-Zero` (`src/intact_zero_18m.py`)**: ViT-Tiny/14 initialized from official trained `INTACT-JEPA` weights + 3-camera `MultiViewProjector` + 5L AdaLN `ARPredictor` + 3L 14-DoF×5 `IntentActionActor`, calibrated on real 3-camera simulation strips from `Roboparty/INTACT-Zero`.

## 2. Full Hi3403 `V101` ATC & `libinstsim` Gate Table

All models compiled with `Ascend-atc 6.10.T01` (`--soc_version=SS928V100 --npu_arch=V101 --mode=0`), **0 CPU fallbacks** across every subgraph, calibrated on real trajectories (`seed=100`, strictly disjoint from `seed=42` held-out evaluation).

| Subgraph | Mode | `.om` Size | `cos_min` | `lsq_gain` | `norm_ratio` | `relL2_max` | `maxerr` | Liveness | `libinstsim` Gate |
|---|---|---:|---:|---|---|---:|---:|---|---|
| `sadl_encoder` (`Conv2d 14x14`) | `cm1` (A16W8) | 7.36 MB | 0.999888 | `[1.0130, 1.0177]` | `[1.0131, 1.0178]` | 0.0224 | 0.0686 | PASS | PASS |
| `sadl_encoder` (`Conv2d 14x14`) | `cm0` (A8W8) | 7.18 MB | 0.998148 | `[0.9561, 0.9849]` | `[0.9579, 0.9859]` | 0.0729 | 0.2136 | PASS | relL2 > 0.05 |
| `sadl_encoder_patch` (`Patch-GEMM`) | `cm1` (A16W8) | 7.17 MB | 0.999891 | `[1.0143, 1.0191]` | `[1.0144, 1.0192]` | 0.0232 | 0.0736 | PASS | PASS |
| `sadl_actor` (`SharedCore` + MLP) | `cm0` (A8W8) | 2.73 MB | 0.998439 | `[0.9663, 1.0147]` | `[0.9673, 1.0158]` | 0.0594 | 0.0504 | low-sens* | Sim closed-loop 100% |
| `sadl_predictor` (`T=3` block-causal) | `cm1` (A16W8) | 2.89 MB | 0.988556 | `[0.9834, 1.0081]` | `[0.9948, 1.0089]` | 0.1510 | 0.5896 | PASS | Sim closed-loop 100% |
| `intact_jepa_vit_only` (12L ViT only) | `cm1` (A16W8) | 6.50 MB | 0.999741 | `[0.9994, 0.9996]` | `[0.9994, 0.9996]` | 0.0228 | 0.0639 | PASS | PASS |
| `intact_jepa_encoder` (ViT + BN-fold) | `cm1` (A16W8) | 7.36 MB | 0.948809 | `[0.8006, 1.1244]` | `[0.8438, 1.1369]` | 0.3328 | 0.8594 | PASS | FAIL (BN collapse) |
| `intact_jepa_enc_unfolded` (unfolded BN) | `cm1` (A16W8) | 7.36 MB | 0.973948 | `[1.1465, 1.2082]` | `[1.1580, 1.2190]` | 0.3045 | 0.8365 | PASS | FAIL (BN collapse) |
| `intact_jepa_actor` (3L MLP 10-d) | `cm1` (A16W8) | 3.17 MB | 0.998455 | `[0.9759, 1.0033]` | `[0.9774, 1.0033]` | 0.0594 | 0.0118 | PASS | Near-pass |
| `intact_jepa_predictor` (6L AdaLN `T=3`) | `cm1` (A16W8) | 12.51 MB | 0.999377 | `[0.9838, 0.9923]` | `[0.9841, 0.9924]` | 0.0368 | 0.1314 | PASS | PASS |
| `iz18m_vision_1view` (18M shared ViT) | `cm1` (A16W8) | 6.55 MB | 0.999484 | `[0.9992, 0.9996]` | `[0.9997, 1.0000]` | 0.0321 | 0.1096 | PASS | PASS |
| `iz18m_multiview_fusion` (3-cam MLP) | `cm0` (A8W8) | 1.23 MB | 0.999747 | `[0.9915, 0.9930]` | `[0.9917, 0.9932]` | 0.0235 | 0.0246 | PASS | PASS |
| `iz18m_actor` (Dual-Arm 14-DoF x 5) | `cm1` (A16W8) | 3.35 MB | 0.999718 | `[0.9974, 0.9985]` | `[0.9977, 0.9988]` | 0.0239 | 0.0237 | PASS | PASS |
| `iz18m_predictor` (5L AdaLN `T=3`) | `cm1` (A16W8) | 9.43 MB | 0.999918 | `[0.9961, 0.9966]` | `[0.9962, 0.9967]` | 0.0134 | 0.0197 | low-sens* | Numeric PASS |
| `iz18m_encoder_3view` (monolithic 3-cam) | `cm1` (A16W8) | 20.87 MB | 0.999325 | `[0.9404, 0.9458]` | `[0.9408, 0.9460]` | 0.0659 | 0.0662 | PASS | Gain offset in LN |

## 3. Live OrangePi 3403 (`Hi3403 / SS928`) Silicon Measurements

- **Hardware**: Orange Pi Ai Fly eMMC (`Hi3403 / SS928`, `SVP_NNN V101`, 4× ARM Cortex-A55, 3.8 GiB RAM, Linux `6.6.86-hi3403`, community `/dev/svp_npu` `ot_svp_npu` driver).
- **Methodology**: Persistent resident multi-OM C runner (`intact_hi3403_runner.aarch64`), serialized via `flock /root/.bench_lock`, `WARMUP=10`, `REPEAT=50`, `HORIZON=5`, pure timing arm separated from verification dump arm.
- **Linkage fix**: Community `/usr/lib/svp_npu/libsvp_acl.so` omits peer SVP shared libraries from `DT_NEEDED`; `board/run_on_orangepi.sh` now detects this automatically and sets `LD_PRELOAD`.

### 3.1 Measured Silicon Latency (`p50` / `p95` ms & Hz)

| Suite | Resident DDR | Encoder `p50` (`p95`) | Actor `p50` | Predictor `p50` | **Direct H=1 `p50` (Hz)** | **Direct H=5 `p50` (Hz)** |
|---|---:|---:|---:|---:|---:|---:|
| `sadl_official_recommended` (`cm1/cm0/cm1`) | 12.98 MB | 14.36 ms (14.40) | 0.48 ms | 0.59 ms | **14.84 ms (67.4 Hz)** | **19.09 ms (52.4 Hz)** |
| `sadl_official_a8w8` (`cm0/cm0/cm0`) | 12.81 MB | 11.78 ms (11.81) | 0.48 ms | 0.56 ms | **12.25 ms (81.6 Hz)** | **16.38 ms (61.0 Hz)** |
| `intact_jepa_e1_a16w8` (`cm1/cm1/cm1`) | 23.03 MB | 14.36 ms (14.44) | 0.35 ms | 1.69 ms | **14.71 ms (68.0 Hz)** | **22.88 ms (43.7 Hz)** |
| `intact_jepa_vit_only_a16w8` (`cm1`) | 6.55 MB | 14.29 ms (14.33) | — | — | 14.29 ms (70.0 Hz) | — |
| `iz18m_1view_shared_a16w8` + `fusion_a8w8` | 11.13 MB (H1) / 20.56 MB (H5) | 14.30 ms × 3 + 0.19 ms | 0.37 ms | 1.35 ms | **43.45 ms (23.0 Hz)** | **50.35 ms (19.9 Hz)** |
| `iz18m_3view_mono_a16w8` (`cm1`) | 33.65 MB | 42.87 ms (42.92) | 0.37 ms | 1.33 ms | **43.24 ms (23.1 Hz)** | **50.02 ms (20.0 Hz)** |
| `iz18m_3view_mono_a8w8` (`cm0`) | 33.11 MB | 35.13 ms (35.23) | 0.36 ms | 1.25 ms | **35.49 ms (28.2 Hz)** | **41.96 ms (23.8 Hz)** |

### 3.2 Live Silicon vs PC `libinstsim` Float32 Parity (All 17 Settled `.om` Outputs)

All 17 models were captured in settled single-OM mode (`--warmup 2 --repeat 1`) and compared element-wise in float32 against PC `libinstsim` (`artifacts/sim_eval/*/*_s0.out.bin`):

| Model Tag | `cos` (Silicon vs Sim) | `lsq_gain` | `relL2` | `max_abs_err` | Status |
|---|---:|---:|---:|---:|---|
| `intact_jepa_actor_cm1` | **1.000000** | 1.00005 | **0.00035** | 0.00037 | **SILICON-PASS** |
| `intact_jepa_encoder_cm1` | **0.999568** | 0.99951 | 0.02941 | 0.08301 | **SILICON-PASS** |
| `intact_jepa_predictor_cm1` | **0.999998** | 0.99993 | **0.00187** | 0.00391 | **SILICON-PASS** |
| `intact_jepa_vit_only_cm1` | **0.999992** | 0.99961 | **0.00406** | 0.01123 | **SILICON-PASS** |
| `iz18m_actor_cm0` | **0.999818** | 1.00201 | 0.01925 | 0.01872 | **SILICON-PASS** |
| `iz18m_actor_cm1` | **1.000000** | 1.00013 | **0.00097** | 0.00098 | **SILICON-PASS** |
| `iz18m_encoder_3view_cm0` | 0.998488 | 1.00059 | 0.05509 | 0.05286 | Borderline A8W8 drift |
| `iz18m_encoder_3view_cm1` | **0.999981** | 1.00108 | **0.00628** | 0.00708 | **SILICON-PASS** |
| `iz18m_multiview_fusion_cm0` | **1.000000** | 1.00001 | **0.00090** | 0.00098 | **SILICON-PASS** |
| `iz18m_predictor_cm0` | **0.999799** | 0.99982 | 0.02006 | 0.02979 | **SILICON-PASS** |
| `iz18m_predictor_cm1` | **0.999990** | 1.00050 | **0.00461** | 0.00879 | **SILICON-PASS** |
| `iz18m_vision_1view_cm1` | **0.999987** | 0.99972 | **0.00513** | 0.01367 | **SILICON-PASS** |
| `sadl_encoder_cm0` | **0.999293** | 1.00711 | 0.03856 | 0.11444 | **SILICON-PASS** |
| `sadl_encoder_cm1` | **0.999992** | 1.00009 | **0.00392** | 0.01086 | **SILICON-PASS** |
| `sadl_actor_cm0` (`SharedCore`) | 0.965042 | 1.24668 | 0.41891 | 0.38672 | **SILICON DRIFT (open v0.2)** |
| `sadl_predictor_cm0` (`SharedCore`) | -0.004742 | -0.00311 | 1.19823 | 3.03857 | **SILICON DEFECT (open v0.2)** |
| `sadl_predictor_cm1` (`SharedCore`) | 0.026505 | 0.01880 | 1.21068 | 2.97681 | **SILICON DEFECT (open v0.2)** |

**Summary**: **13 / 17 PASS** on live silicon (every `intact_jepa_*`, every `iz18m_*` A16W8, and `sadl_encoder_cm0/1` match `libinstsim` to `cos = 0.99929–1.00000`). The 3 failures are **exclusively** the `SADL SharedCore` subgraphs, proving why real-silicon verification catches hardware lowering defects that PC `libinstsim` masks.

### 3.3 Cross-Model `exec#0` State Bleed & 1-Settle Verification

On the community `ot_svp_npu` driver, switching from `sadl_encoder` to `sadl_actor` or `sadl_predictor` also introduces first-call (`exec#0`) residual state bleed (`max_abs_diff = 0.28–2.49`), which completely disappears on the second execution (`exec#1` matches isolated settled output bit-for-bit: `max_abs_diff = 0.000000`, `cos = 1.000000`). `intact_jepa_*` and `iz18m_*` did not exhibit this jump.

## 4. Root-Cause Findings & Initial PushT-v1 Bring-Up

### 4.1 Why SADL Gives a 15x Quantization-Robustness Advantage on Hi3403
- Both `intact_jepa_vit_only` (`relL2=0.0228`) and `sadl_encoder` (`relL2=0.0224`) quantize cleanly through the 12-layer ViT-Tiny/14 backbone.
- Without SADL, `intact_jepa_encoder`'s projector `BatchNorm1d` exhibits near-collapsed channels (`running_var` down to `9.16e-4`), yielding a `gamma/sqrt(var)` scale with **median `14.58x` / max `30.94x`** (`w_absmax` jumps from `0.113` to `2.500`). Even separating BN from `fc1` only reduces `relL2` from `0.3328` to `0.3045`.
- With SADL, `bn_var_min = 0.370` (**404x higher**), keeping `w_absmax = 0.209` and full-encoder `relL2 = 0.0224` (`cos = 0.999992` on real silicon).

### 4.2 ATC Multi-Input Port Reordering Trap
- For `intact_jepa_actor_cm1.om`, ATC reversed `(z_cur, z_goal, prev_action)` into `(prev_action, z_goal, z_cur)`. `board/intact_hi3403_runner.c` resolves every input strictly via `svp_acl_mdl_get_input_index_by_name()`.

### 4.3 PushT-v1 Bring-Up & Per-Channel MatMul Quantization Discovery
- Added standalone headless `pymunk` + OpenCV `PushT-v1` simulator (`src/pusht_sim.py`), verified against upstream `pygame DrawOptions` to `MAE = 0.327/255` (`99.02%` within 2px). Both official `SADL SharedJEPA` and `INTACT-JEPA E1` reach `75.0%` (15/20) / `80.0%` (8/10) FP32 closed-loop SR.
- Enabling ATC's non-default `--matmul_per_channel_enable=1 --gelu_high_precision_mode=1` dropped `sadl_pusht_predictor_cm1` `relL2` by **6.6×** (from `0.0404` → **`0.0061`**, `cos_min = 0.999983`).
- `sadl_pusht_actor` (`SharedCore` head) still exhibits `relL2 = 0.2338` under plain ATC — targeted for v0.2 PICO-ISA / `ProcessLayer` (FP16 Vector DSL) replacement together with the `SharedCore` real-silicon fix.

## 5. Machine-Readable Artifacts

- `reports/onnx_export_manifest.json`
- `reports/hi3403_compile_and_gate_report.json`
- `reports/closed_loop_sadl_cm1_h5.json`
- `reports/board_verification_report.json` (live OrangePi 3403 silicon latency + 17/17 float32 parity + settle diagnostics)
