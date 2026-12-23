<p align="center">
  <samp>INTACT / SADL World Model -> HiSilicon Hi3403 (OrangePi 3403 NPU) | 67.4 Hz A16W8 / 81.6 Hz A8W8 on Silicon</samp>
</p>

<h1 align="center">INTACT-Zero-Hi3403</h1>

<p align="center">
  <b>面向海思 Hi3403 / SS928（OrangePi 3403）的 INTACT / SADL JEPA 世界模型 NPU 端到端部署、实机硅片评测与硬件坑位归因套件。</b>
  <br>
  零搜索 Direct 控制 · 真机硅片 14.84 ms (67.4 Hz) · 18M 三视角 23.0 Hz / 11.13 MB DDR · 0 CPU 退回
</p>

<p align="center">
  <img src="https://img.shields.io/badge/OrangePi_3403_H1-14.84_ms_(67.4_Hz)-brightgreen?style=flat-square" alt="OrangePi 3403 H1 Latency">
  <img src="https://img.shields.io/badge/A8W8_speed-12.25_ms_(81.6_Hz)-blue?style=flat-square" alt="A8W8 Speed">
  <img src="https://img.shields.io/badge/silicon_parity-13%2F17_PASS_(cos%E2%89%A50.9993)-teal?style=flat-square" alt="Silicon Parity">
  <img src="https://img.shields.io/badge/libinstsim_SR-100%25_(10%2F10)-success?style=flat-square" alt="Closed-loop SR">
  <img src="https://img.shields.io/badge/CPU_fallbacks-0-informational?style=flat-square" alt="CPU Fallbacks">
  <img src="https://img.shields.io/badge/license-MIT-lightgrey?style=flat-square" alt="MIT License">
</p>

<br>

---

<p align="center">
  <img src="assets/hero_demo.gif" width="800" alt="PyTorch FP32 vs Full Hi3403 NPU Closed-Loop TwoRoom-v1 Demo with OrangePi 3403 Silicon Latency">
</p>

```text
# OrangePi AI Fly 8G (Hi3403 / SS928, Linux 6.6.86-hi3403, WARMUP=10 REPEAT=50, measured on silicon)
SADL SharedJEPA (8.99M, A16W8/A8W8): Enc 14.36ms | Act 0.48ms | H=1 14.84ms (67.4 Hz) | H=5 19.09ms (52.4 Hz)
SADL SharedJEPA (8.99M, A8W8 speed): Enc 11.78ms | Act 0.48ms | H=1 12.25ms (81.6 Hz) | H=5 16.38ms (61.0 Hz)
INTACT-JEPA E1  (20.95M, A16W8):     Enc 14.36ms | Act 0.35ms | H=1 14.71ms (68.0 Hz) | H=5 22.88ms (43.7 Hz)
INTACT-Zero 18M (3-View Shared ViT): 3x14.30+0.19=43.08ms     | H=1 43.45ms (23.0 Hz) | H=5 50.35ms (19.9 Hz)
```

> 完整 1280×720 对比视频见 [intact_hi3403_demo.mp4](assets/intact_hi3403_demo.mp4)；原始实机 JSON 见 [board_verification_report.json](reports/board_verification_report.json)。

<br>

---

## 实机归因：为什么只靠纯 ATC + 仿真还不够

- ✓ **SADL 正则决定 15× 量化抗性**：同为 ViT-Tiny/14，未加 SADL 的 [INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA) 在 `projector` 存在 BN 方差塌缩（`9.16e-4`，雅可比放大 `14.6×–30.9×`），把 ViT 的 `2.28%` 量化误差放大至 `33.3%`；带 SADL 的 [zju3dv/SADL](https://github.com/zju3dv/SADL) 将最小方差抬升 404× 至 `0.37`，整网编码器在**真实 Hi3403 硅片上达到 `cos=0.999992`（vs `libinstsim`）**。
- ✓ **真机硅片抓出 `SharedCore` 专属硬件缺陷（仿真完全藏住）**：全量 17 个 `.om` 真机 float32 对拍中，13/17 完美通过（`sadl_encoder_cm1`、全部 `intact_jepa_*` 与全部 `iz18m_*` A16W8 达 **`cos=0.99998–1.00000`**）；唯独 3 个含 `SharedCore` 极小分片注意力的 `.om`（`sadl_actor_cm0`、`sadl_predictor_cm0/1`）在真机上暴露**跨模型首帧状态残留 + 稳定态漂移（`cos=0.965 / -0.005 / 0.027`）**，这是后续 v0.2 引入 PICO-ISA / `ProcessLayer` 接管的首要靶点。
- ✓ **规避 ATC 端口静默重排与社区驱动依赖缺失**：[intact_hi3403_runner.c](board/intact_hi3403_runner.c) 强制按 `svp_acl_mdl_get_input_index_by_name()` 绑定多输入；[run_on_orangepi.sh](board/run_on_orangepi.sh) 自动为 `6.6.86-hi3403` 社区驱动补齐 `libsvp_acl.so` 缺失的 `DT_NEEDED` 预加载闭包。

## OrangePi 3403 真机硅片实测总表

所有耗时均为 OrangePi AI Fly 8G（Hi3403 / SS928, `6.6.86-hi3403`）实测 `p50`（`WARMUP=10, REPEAT=50`, `flock` 串行, 0 CPU fallback）：

| 模型 / 配置 | 精度 | 常驻 DDR | 真机 H=1 (`p50`) | 真机 H=5 (`p50`) | 真机硅片 vs `libinstsim` |
| --- | --- | ---: | ---: | ---: | --- |
| **SADL SharedJEPA (8.99M, 推荐)** | Enc/Pred A16W8, Act A8W8 | **12.98 MB** | **14.84 ms (67.4 Hz)** | **19.09 ms (52.4 Hz)** | Enc `0.99999` ✓ · Core 漂移 ✗* |
| **SADL SharedJEPA (8.99M, 极速)** | 全 A8W8 (`cm0`) | **12.81 MB** | **12.25 ms (81.6 Hz)** | **16.38 ms (61.0 Hz)** | Enc `0.99929` ✓ · Core 漂移 ✗* |
| **INTACT-JEPA E1 (20.95M)** | 全 A16W8 (`cm1`) | 23.03 MB | **14.71 ms (68.0 Hz)** | **22.88 ms (43.7 Hz)** | **全模块 `0.99957–1.00000` ✓** |
| **INTACT-Zero 18.49M (三视角拆分)** | 3×单目 A16W8 + 融合 A8W8 | **11.13 MB (H1)** | **43.45 ms (23.0 Hz)** | **50.35 ms (19.9 Hz)** | **全模块 `0.99999–1.00000` ✓** |
| **INTACT-Zero 18.49M (三视角单OM)** | 全 A8W8 (`cm0`) | 33.11 MB | **35.49 ms (28.2 Hz)** | **41.96 ms (23.8 Hz)** | Act/Pred `0.9998` ✓ · Enc `0.9985` |

> *说明：TwoRoom-v1 闭环 100% (10/10) 为 PC `libinstsim` 实测结果；`sadl_actor/predictor` 的真机 `SharedCore` 缺陷已完整定位并记录在 [TEST_REPORT.md](docs/TEST_REPORT.md)，将在 v0.2 用单次掩码注意力改写及 PICO-ISA / `ProcessLayer` 彻底修复。

## 已内置工程能力

- **三视角 18.49M 拆分架构**：按 [Roboparty/INTACT-Zero](https://github.com/Roboparty/INTACT-Zero) 三相机规格重建，共享单目 ViT（6.55 MB, 14.30 ms）+ 融合头（1.23 MB, 0.19 ms）+ 14-DoF×5 Actor（3.35 MB, 0.37 ms），相比单 `.om` 省 2.7× DDR 且全模块真机 `cos≥0.99999`。
- **静态 `T=3` 因果等价 + 末层 CLS-only ViT**：单一静态 `.om` 覆盖 `T=1/2/3` 历史长度（`<1e-5`）；第 12 层仅对 CLS 计算 Q 投影与 MLP，零误差省 ~8% 视觉计算。
- **独立物理仿真器**：内置与上游 `stable-worldmodel` 像素对齐的 [TwoRoom-v1](src/tworoom_sim.py)（FP32 100%）与无头 `pymunk` [PushT-v1](src/pusht_sim.py)（像素误差 `0.33/255`，官方 FP32 闭环 `75%–80%` SR；ATC 打开 `--matmul_per_channel_enable=1` 后 `sadl_pusht_predictor` `relL2` 骤降 6.6× 至 `0.0061`）。

## 快速开始

在 OrangePi 3403（Hi3403 / SS928）上直接下载 Release 离线包并运行真机硅片对拍与延迟基准：

```bash
git clone https://github.com/GitBubble/intact-zero-hi3403.git && cd intact-zero-hi3403
gh release download v0.1.0 -p orangepi3403_intact_zero_bundle.tar.gz -D /tmp
tar -xzf /tmp/orangepi3403_intact_zero_bundle.tar.gz -C /tmp && cd /tmp/orangepi3403_intact_zero_bundle
bash run_on_orangepi.sh
```

从 Mac/Linux 宿主机一键部署到开发板并拉回实机 JSON 报告：

```bash
bash board/deploy_and_benchmark_orangepi.sh root@<orangepi-ip>
```

## 项目全景

```text
TwoRoom / PushT / 3-Cam RGB ──→ StaticViTEncoder (Conv14x14 + CLS-only L12 + BN-Fold)
                                     │
                                     ├──→ z_obs [1,192] ──→ IntentActionActor (.om) ──→ action_chunk
                                     │         ▲
                                     └──→ ARPredictor / SharedCore (Static T=3 .om) ──┘
                                               │
                                               ▼
                         intact_hi3403_runner.aarch64 (svp_acl 按名绑定 + 真机硅片对拍/计时)
```

## 文档与扩展

- [详细量化归因、17 模型真机硅片对拍与延迟报告](docs/TEST_REPORT.md)
- [真机原始评测数据 (board_verification_report.json)](reports/board_verification_report.json)
- [闭环演示视频 (1280×720 H.264 MP4)](assets/intact_hi3403_demo.mp4)
- [上游仓库 zju3dv/SADL](https://github.com/zju3dv/SADL) · [zju3dv/INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA) · [Roboparty/INTACT-Zero](https://github.com/Roboparty/INTACT-Zero)

<br>

---

<p align="center">
  <a href="docs/TEST_REPORT.md">完整测试报告</a> · <a href="board/intact_hi3403_runner.c">板端 C 运行器</a> · <a href="https://github.com/GitBubble/intact-zero-hi3403/releases">预编译 .om 发布包</a>
</p>

<p align="center">
  <sub>MIT License · Built on zju3dv/INTACT-JEPA &amp; zju3dv/SADL for HiSilicon Hi3403 / SS928</sub>
</p>
