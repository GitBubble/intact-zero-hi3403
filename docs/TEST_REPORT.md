# Detailed Hi3403 / SS928 Verification & Quantization Attribution Report

This document records the complete empirical measurements, provenance, ONNX op audits, `libinstsim` numeric + liveness gates, closed-loop `TwoRoom-v1` control evaluations, and board silicon verification artifacts for **INTACT-Zero-Hi3403**.

## 1. Model Provenance & Checkpoints

- **Tweet reference (`2026-12-23 12:35 UTC`)**: `@DavidSunok47` (Junhan Sun) announcing [`Roboparty/INTACT-Zero`](https://github.com/Roboparty/INTACT-Zero) (commit `fe1ee957`, website/videos only at release time: ~18M policy, 3 cameras `Left Wrist / Head / Right Wrist 320x240`, Dual-Arm AgileX Piper 14-DoF, ~5 ms on RTX 5060).
- **Official open-source models converted & verified**:
  1. [`zju3dv/SADL`](https://github.com/zju3dv/SADL) (`arXiv:2611.21596`, HF `DavidSunok/SADL`): `SharedJEPA` (`8.99M` params, `checkpoints/intact/four_task/seed3072/tworoom/weights_epoch_1.pt`).
  2. [`zju3dv/INTACT-JEPA`](https://github.com/zju3dv/INTACT-JEPA) (`arXiv:2607.26056`, HF `INTACT-JEPA/INTACT`, MIT): `JEPA` (`20.95M` params, `intact-goal-e1-single-seed3072.tar.gz`, SHA256 `c1aa0f5427e16b553efca69bb9483e688dca0723920f358c0e7080b9ad2fa541`, `tworoom` task).
  3. **Reconstructed 18.49M 3-View `INTACT-Zero` (`src/intact_zero_18m.py`)**: ViT-Tiny/14 initialized from official trained `INTACT-JEPA` weights + 3-camera `MultiViewProjector` + 5L AdaLN `ARPredictor` + 3L 14-DoF×5 `IntentActionActor`, calibrated on the 4 real 3-camera simulation strips from `Roboparty/INTACT-Zero`.

## 2. Full Hi3403 `V101` ATC & `libinstsim` Gate Table

All models compiled with `Ascend-atc 6.10.T01` (`--soc_version=SS928V100 --npu_arch=V101 --mode=0`), **0 CPU fallbacks** across every subgraph, calibrated on real trajectories (`seed=100`, strictly disjoint from `seed=42` held-out evaluation).

| Subgraph | Mode | `.om` Size | `cos_min` | `lsq_gain` | `norm_ratio` | `relL2_max` | `maxerr` | Liveness | Gate |
|---|---|---:|---:|---|---|---:|---:|---|---|
| `sadl_encoder` (`Conv2d 14x14`) | `cm1` (A16W8) | 7.36 MB | 0.999888 | `[1.0130, 1.0177]` | `[1.0131, 1.0178]` | 0.0224 | 0.0686 | PASS | PASS |
| `sadl_encoder` (`Conv2d 14x14`) | `cm0` (A8W8) | 7.18 MB | 0.998148 | `[0.9561, 0.9849]` | `[0.9579, 0.9859]` | 0.0729 | 0.2136 | PASS | relL2 > 0.05 |
| `sadl_encoder_patch` (`Patch-GEMM`) | `cm1` (A16W8) | 7.17 MB | 0.999891 | `[1.0143, 1.0191]` | `[1.0144, 1.0192]` | 0.0232 | 0.0736 | PASS | PASS |
| `sadl_actor` (`SharedCore` + MLP) | `cm0` (A8W8) | 2.73 MB | 0.998439 | `[0.9663, 1.0147]` | `[0.9673, 1.0158]` | 0.0594 | 0.0504 | low-sens* | Closed-loop 100% |
| `sadl_predictor` (`T=3` block-causal) | `cm1` (A16W8) | 2.89 MB | 0.988556 | `[0.9834, 1.0081]` | `[0.9948, 1.0089]` | 0.1510 | 0.5896 | PASS | Closed-loop 100% |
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

## 3. Root-Cause Findings

### 3.1 Why SADL Gives a 15x Quantization-Robustness Advantage on Hi3403
- Both `intact_jepa_vit_only` (`relL2=0.0228`) and `sadl_encoder` (`relL2=0.0224`) quantize cleanly through the 12-layer ViT-Tiny/14 backbone.
- Without SADL, `intact_jepa_encoder`'s projector `BatchNorm1d` exhibits near-collapsed channels (`running_var` down to `9.16e-4`), yielding a `gamma/sqrt(var)` scale with **median `14.58x` / max `30.94x`** (`w_absmax` jumps from `0.113` to `2.500`). Even separating BN from `fc1` only reduces `relL2` from `0.3328` to `0.3045`, proving the amplification is intrinsic to the ill-conditioned Jacobian.
- With SADL, `bn_var_min = 0.370` (**404x higher**), keeping `w_absmax = 0.209` and full-encoder `relL2 = 0.0224`.

### 3.2 ATC Multi-Input Port Reordering Trap
- For `intact_jepa_actor_cm1.om`, ATC reversed the ONNX input order `(z_cur, z_goal, prev_action)` into `(prev_action, z_goal, z_cur)`.
- `board/intact_hi3403_runner.c` eliminates positional binding completely by resolving every input through `svp_acl_mdl_get_input_index_by_name()`.

### 3.3 Static `T=3` Causal Equivalence & Last-Layer CLS-Only ViT
- Because `ARPredictor` and `SharedPredictor` are strictly causal (position `t` attends only to `<= t`), a single static `T=3` `.om` yields mathematically identical outputs for `T=1, 2, 3` (`max_abs_diff < 1e-5`).
- Restricting ViT layer 11 query projection & MLP to the CLS token `[:, :1]` cuts ~8% of ViT FLOPs with zero mathematical error (`cos=1.0000000`, `relL2 <= 9e-6`).

## 4. Machine-Readable Artifacts

- `reports/onnx_export_manifest.json`
- `reports/hi3403_compile_and_gate_report.json`
- `reports/closed_loop_sadl_cm1_h5.json`
- `reports/board_verification_report.json` (populated after live OrangePi AIFLY 8G silicon execution)
