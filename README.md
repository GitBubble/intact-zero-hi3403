<p align="center">
  <samp>INTACT / SADL World Model -> HiSilicon Hi3403 (OrangePi 3403 NPU) | Live Silicon TwoRoom 100% + PushT 80% == FP32</samp>
</p>

<h1 align="center">INTACT-Zero-Hi3403</h1>

<p align="center">
  <b>面向海思 Hi3403 / SS928（OrangePi 3403）的 INTACT / SADL JEPA 世界模型端侧 NPU 闭环部署套件。</b>
  <br>
  零搜索 Direct 控制 · 零 ProcessLayer / 零 CPU 退回 · 真机硅片 TwoRoom 100% + PushT 80% 零掉点闭环 · 11.85 MB 常驻 DDR
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Live_TwoRoom_SR-100%25_(10%2F10)-brightgreen?style=flat-square" alt="Live TwoRoom SR">
  <img src="https://img.shields.io/badge/Live_PushT_SR-80%25_==_FP32_(8%2F10)-brightgreen?style=flat-square" alt="Live PushT SR">
  <img src="https://img.shields.io/badge/OrangePi_3403-15.75_ms_H1_(63.5_Hz)-blue?style=flat-square" alt="OrangePi 3403 H1">
  <img src="https://img.shields.io/badge/v0.2_silicon_parity-6%2F6_PASS_(cos%E2%89%A50.999997)-teal?style=flat-square" alt="v0.2 Silicon Parity">
  <img src="https://img.shields.io/badge/CPU_%2F_ProcessLayer-0_%2F_0-informational?style=flat-square" alt="Zero CPU Fallbacks">
  <img src="https://img.shields.io/badge/license-MIT-lightgrey?style=flat-square" alt="MIT License">
</p>

<br>

---

<p align="center">
  <img src="assets/hero_demo.gif" width="800" alt="PyTorch FP32 vs Live OrangePi 3403 Hi3403 NPU Silicon Closed-Loop PushT-v1 Demo">
</p>

```text
# Live OrangePi AI Fly 8G (Hi3403 / SS928, Linux 6.6.86-hi3403, persistent --serve RPC, 0 CPU fallbacks)
[v0.2 Silicon Parity]  6/6 PASS (raw_all_ok=True, ZERO exec#0 state bleed): cos = 0.999997..1.000000, relL2 = 0.0016..0.0026
[TwoRoom LIVE SILICON] SR=100.0% (10/10 vs 10/10 FP32) | dist=14.81px | Enc 15.25ms | Act 0.50ms | Pred 0.49ms | H5 19.73ms (50.7 Hz)
[PushT   LIVE SILICON] SR= 80.0% ( 8/10 vs  8/10 FP32) | pos=28.1px blk=24.8px ang=14.9deg       | H1 15.75ms (63.5 Hz) | H5 19.74ms (50.7 Hz)
```

> 完整 1280×720 真机闭环视频：[PushT-v1 实机推块对比](assets/pusht_hi3403_live_demo.mp4) · [TwoRoom-v1 跨房门导航对比](assets/intact_hi3403_demo.mp4)；原始真机轨迹 JSON 见 [live_board_v2_results.json](reports/live_board_v2_results.json)。

<br>

---

## v0.2 关键突破：纯原生 `Conv2d(1x1)` + 单次掩码根治真机硅片缺陷

- ✓ **零 `ProcessLayer` 根治 `SharedCore` 真机算废（`cos 0.027 → 0.999999`）**：v0.1 直接导出 `SADL SharedCore` 的极小分片循环注意力（`for t in range(3)`）在 PC `libinstsim` 看似通过，但在真实 Hi3403 硅片上触发跨模型首帧残留与算废（`sadl_predictor` `cos=0.027`）。v0.2 将其数学等价改写为**单次静态掩码注意力（`T=3/6`）+ 4D `Conv2d(1x1)` Cube 投影**，真机硅片 `raw_switch` 直接全量 **`6/6 PASS`（`cos ≥ 0.999997`, `relL2 ≤ 0.0026`）**，跨模型首帧残留彻底清零，体积反而再降 23%（`2.73 → 2.10 MB`）。
- ✓ **修复 `-1e4` 因果掩码量化灾难，PushT 策略头误差骤降 15.2×**：将因果注意力掩码从 `-1e4` 改为 `-25.0`（`exp(-25)=1.4e-11`，把 INT16 量化动态范围收窄 400×）并开启 `--matmul_per_channel_enable=1 --gelu_high_precision_mode=1`，`sadl_pusht_actor` `relL2` 从 `0.2395` 直降至 **`0.0158`**（`cos=0.99992`），真机 PushT 10 局与 PyTorch FP32 达成 **10/10 逐局成败完全一致（80% vs 80%）**。
- ✓ **SADL 15× 量化抗性归因 + 三视角 18M 拆分**：[zju3dv/SADL](https://github.com/zju3dv/SADL) 消除 [INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA) `projector` 的 BN 塌缩（最小方差抬升 404×），使整网编码器真机达到 `cos=0.999998`；按 [Roboparty/INTACT-Zero](https://github.com/Roboparty/INTACT-Zero) 三相机规格重建的 18.49M 拆分架构在真机实测 **43.45 ms (23.0 Hz) / 11.13 MB DDR**。

## OrangePi 3403 真机硅片实测总表

全部指标均在 OrangePi AI Fly 8G（Hi3403 / SS928, `6.6.86-hi3403`, `flock` 串行, 0 CPU fallback）真实 NPU 硅片上测得：

| 模型 / 任务 | 架构优化 | 常驻 DDR | 真机 H=1 (`p50`) | 真机 H=5 (`p50`) | 硅片 vs Sim `cos` | 真机闭环 SR (vs FP32) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **SADL v0.2 TwoRoom-v1** | `Conv1x1` + Mask `-25` + PC | **11.85 MB** | **15.75 ms (63.5 Hz)** | **19.73 ms (50.7 Hz)** | **0.999997–0.999999** | **100.0% (10/10 vs 10/10)** |
| **SADL v0.2 PushT-v1** | `Conv1x1` + Mask `-25` + PC | **11.85 MB** | **15.75 ms (63.5 Hz)** | **19.74 ms (50.7 Hz)** | **0.999998–1.000000** | **80.0% (8/10 vs 8/10)** |
| SADL v0.1 A8W8 极速参考 | 全 `cm0`（`SharedCore` 原版） | 12.81 MB | **12.25 ms (81.6 Hz)** | **16.38 ms (61.0 Hz)** | Enc `0.9993` / Core ✗ | — |
| INTACT-JEPA E1 (20.95M) | `cm1` A16W8 | 23.03 MB | **14.71 ms (68.0 Hz)** | **22.88 ms (43.7 Hz)** | **0.99957–1.000000** | 全模块硅片 ✓ |
| **INTACT-Zero 18.49M (三视角)** | 共享单目 ViT + 融合头 | **11.13 MB (H1)** | **43.45 ms (23.0 Hz)** | **50.35 ms (19.9 Hz)** | **0.99999–1.00000** | 全模块硅片 ✓ |

## 核心工程特性

- **常驻二进制 RPC 运行器（`--serve`）**：[intact_hi3403_runner.c](board/intact_hi3403_runner.c) 一次加载三份 `.om` 常驻 NPU DDR，通过 `dup`/`dup2` 隔离库输出噪声、强制 `svp_acl_mdl_get_input_index_by_name()` 按名绑定张量，20 局完整实机闭环（含 `pymunk` 物理）在板端数秒跑完。
- **开箱即用板端依赖**：v0.2 Release 包（仅 20.68 MB）内置 `aarch64 cp310` `pymunk` 轮子与 `6.6.86-hi3403` `libsvp_acl.so` 自动 `LD_PRELOAD` 适配，无需在开发板装 `pip` 或 `PyTorch`。
- **静态 `T=3` 因果等价 + 末层 CLS-only ViT**：单一静态 `.om` 精确覆盖 `T=1/2/3`（`<1e-5`），第 12 层仅对 CLS 做 Q 投影与 MLP。

## 快速开始

在 OrangePi 3403（Hi3403 / SS928）上一键下载 v0.2 真机闭环包（20.68 MB），直接复现 6/6 硅片对拍 + TwoRoom & PushT 双任务真机闭环：

```bash
gh release download v0.2.0 --repo GitBubble/intact-zero-hi3403 -p orangepi3403_intact_v2_live_bundle.tar.gz -D /tmp
tar -xzf /tmp/orangepi3403_intact_v2_live_bundle.tar.gz -C /tmp
cd /tmp/orangepi3403_intact_v2_live_bundle && bash run_v2_on_orangepi.sh
```

从源码重新导出、编译与门禁验证全套 v0.2 `.om`：

```bash
git clone https://github.com/GitBubble/intact-zero-hi3403.git && cd intact-zero-hi3403
python3 src/build_v2_pico_oms.py && python3 board/package_v2_live_bundle.py
```

## 项目全景

```text
TwoRoom / PushT 224x224 RGB ──→ StaticViTEncoder (.om, 7.62 MB, 15.25 ms, cos=0.999998)
                                     │
                                     ├──→ z_obs [1,192] ──→ Conv1x1 Single-Mask(-25) Actor (.om, 2.10 MB, 0.50 ms)
                                     │         ▲                                                 │
                                     └──→ Conv1x1 Single-Mask(-25) Predictor (.om, 2.13 MB, 0.49 ms) ──→ 5x2D Actions
                                               │
                                               ▼
                     intact_hi3403_runner.aarch64 --serve (按名绑定 + 常驻 DDR + 逐帧真机计时)
```

## 文档与扩展

- [完整量化归因、v0.1→v0.2 真机硅片对拍与双任务闭环报告](docs/TEST_REPORT.md)
- [v0.2 真机闭环原始数据 (live_board_v2_results.json)](reports/live_board_v2_results.json) · [v0.1 17 模型全量真机数据](reports/board_verification_report.json)
- [PushT-v1 真机闭环视频 (MP4)](assets/pusht_hi3403_live_demo.mp4) · [TwoRoom-v1 闭环视频 (MP4)](assets/intact_hi3403_demo.mp4)
- [上游仓库 zju3dv/SADL](https://github.com/zju3dv/SADL) · [zju3dv/INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA) · [Roboparty/INTACT-Zero](https://github.com/Roboparty/INTACT-Zero)

<br>

---

<p align="center">
  <a href="docs/TEST_REPORT.md">完整测试报告</a> · <a href="board/intact_hi3403_runner.c">板端 C 运行器</a> · <a href="https://github.com/GitBubble/intact-zero-hi3403/releases">预编译 .om 发布包</a>
</p>

<p align="center">
  <sub><a href="LICENSE">MIT License</a> · <a href="THIRD_PARTY_LICENSES.md">Third-Party Notices</a> · Built on zju3dv/INTACT-JEPA &amp; zju3dv/SADL for HiSilicon Hi3403 / SS928</sub>
</p>
