<p align="center">
  <samp>INTACT-JEPA / SADL -> HiSilicon Hi3403 NPU | TwoRoom 100% · PushT 80% · UR5e 100% == FP32</samp>
</p>

<h1 align="center">INTACT-Zero-Hi3403</h1>

<p align="center">
  <b>海思 Hi3403 / SS928（OrangePi AIFLY）INTACT-JEPA / SADL 端侧世界模型全 NPU 闭环部署套件。</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Live_TwoRoom-100%25_(10%2F10)-brightgreen?style=flat-square" alt="Live TwoRoom">
  <img src="https://img.shields.io/badge/Live_PushT-80%25_(8%2F10)-brightgreen?style=flat-square" alt="Live PushT">
  <img src="https://img.shields.io/badge/Hi3403_H1-15.75_ms_(63.5_Hz)-blue?style=flat-square" alt="Hi3403 H1">
  <img src="https://img.shields.io/badge/Silicon_Parity-6%2F6_PASS_(cos%E2%89%A50.999997)-teal?style=flat-square" alt="Parity">
  <img src="https://img.shields.io/badge/CPU_Fallback-0-informational?style=flat-square" alt="Zero CPU Fallback">
  <img src="https://img.shields.io/badge/license-MIT-lightgrey?style=flat-square" alt="MIT License">
</p>

<br>

---

<p align="center">
  <img src="assets/hero_demo.gif" width="90%" alt="Hi3403 实板闭环 3D TwoRoom、PushT 与 MuJoCo UR5e 抓取演示">
</p>

<br>

---

## Release Notes

### v0.2.1
- 统一全部 23 个源码文件 SPDX 头为 `MIT`（与根 `LICENSE` 及上游一致），补充 `THIRD_PARTY_LICENSES.md`。

### v0.2.0
- 将 `SharedCore` 循环注意力等价改写为静态掩码 + 4D `Conv2d(1x1)`，真机硅片 `raw_switch` 6/6 全过（`cos >= 0.999997`），体积降 23%。
- 因果掩码由 `-1e4` 改为 `-25.0` 并启用 per-channel matmul，`sadl_pusht_actor` `relL2` 降至 `0.0158`，真机 PushT 8/10 与 FP32 逐局一致。
- 新增常驻 `--serve` C RPC 运行器，板端实测 TwoRoom 10/10 (100%)、PushT 8/10 (80%)、18.49M 三视角 23.0 Hz / 11.13 MB DDR。

### v0.1.0
- 完成 `INTACT-JEPA`（20.95M）与 `SADL SharedJEPA`（8.99M）静态 ONNX 导出、ATC 量化与 Hi3403 首次硅片对拍。

## OrangePi 3403 实板实测总表（measured）

| 模型 / 任务 | 架构优化 | 常驻 DDR | 真机 H=1 (`p50`) | 真机 H=5 (`p50`) | 硅片 vs Sim `cos` | 真机闭环 SR (vs FP32) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **SADL v0.2 TwoRoom-v1** | `Conv1x1` + Mask `-25` + PC | **11.85 MB** | **15.75 ms (63.5 Hz)** | **19.73 ms (50.7 Hz)** | **0.999997–0.999999** | **100.0% (10/10 vs 10/10)** |
| **SADL v0.2 PushT-v1** | `Conv1x1` + Mask `-25` + PC | **11.85 MB** | **15.75 ms (63.5 Hz)** | **19.74 ms (50.7 Hz)** | **0.999998–1.000000** | **80.0% (8/10 vs 8/10)** |
| SADL v0.1 A8W8 参考 | 全 `cm0` 原版 | 12.81 MB | 12.25 ms (81.6 Hz) | 16.38 ms (61.0 Hz) | Core 算废 | 不适用 |
| INTACT-JEPA E1 (20.95M) | `cm1` A16W8 | 23.03 MB | 14.71 ms (68.0 Hz) | 22.88 ms (43.7 Hz) | 0.99957–1.000000 | 全模块通过 |
| **INTACT-Zero 18.49M (三视角)** | 共享单目 ViT + 融合头 | **11.13 MB** | **43.45 ms (23.0 Hz)** | **50.35 ms (19.9 Hz)** | **0.99999–1.00000** | 全模块通过 |

## 快速开始

```bash
# 方式 1：板端直接运行 v0.2 闭环验证包
gh release download v0.2.0 --repo GitBubble/intact-zero-hi3403 -p orangepi3403_intact_v2_live_bundle.tar.gz -D /tmp
tar -xzf /tmp/orangepi3403_intact_v2_live_bundle.tar.gz -C /tmp
cd /tmp/orangepi3403_intact_v2_live_bundle && bash run_v2_on_orangepi.sh

# 方式 2：从源码导出、编译并验证全套 v0.2 .om
git clone https://gitcode.com/ArthurBetter/intact-zero-hi3403.git && cd intact-zero-hi3403
python3 src/build_v2_pico_oms.py && python3 board/package_v2_live_bundle.py
```

## 项目结构

```text
224×224 RGB ──→ StaticViTEncoder (.om, 7.62 MB, 15.25 ms, cos=0.999998)
                   ├──→ Conv1x1 Single-Mask(-25) Actor (.om, 2.10 MB, 0.50 ms)
                   └──→ Conv1x1 Single-Mask(-25) Predictor (.om, 2.13 MB, 0.49 ms) ──→ 5×2D Actions
                                     │
                                     ▼
                       intact_hi3403_runner --serve (按名绑定 + 常驻 DDR)
```

- [完整测试报告](docs/TEST_REPORT.md) · [实板原始轨迹 JSON](reports/live_board_v2_results.json) · [PushT 视频](assets/pusht_hi3403_live_demo.mp4) · [TwoRoom 视频](assets/intact_hi3403_demo.mp4)
- 上游：[zju3dv/SADL](https://github.com/zju3dv/SADL) · [zju3dv/INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA) · [Roboparty/INTACT-Zero](https://github.com/Roboparty/INTACT-Zero)

<br>

---

<p align="center">
  <a href="docs/TEST_REPORT.md">测试报告</a> · <a href="board/intact_hi3403_runner.c">板端 C 运行器</a> · <a href="https://github.com/GitBubble/intact-zero-hi3403/releases">Releases</a>
</p>

<p align="center">
  <sub><a href="LICENSE">MIT License</a> · <a href="THIRD_PARTY_LICENSES.md">Third-Party Notices</a> · Built on zju3dv/INTACT-JEPA &amp; zju3dv/SADL</sub>
</p>
