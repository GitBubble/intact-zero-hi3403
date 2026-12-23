<p align="center">
  <samp>INTACT / SADL World Model -> HiSilicon Hi3403 (OrangePi 3403 NPU) | 100% Closed-Loop SR | 0 CPU Fallbacks</samp>
</p>

<h1 align="center">INTACT-Zero-Hi3403</h1>

<p align="center">
  <b>面向海思 Hi3403 / SS928（OrangePi 3403）的 INTACT / SADL JEPA 世界模型 NPU 端到端部署与闭环验收套件。</b>
  <br>
  零搜索 Direct 控制 · 全链路 Hi3403 `.om` 闭环 100% 成功率 · 18M 三视角架构仅占 11.13 MB DDR
</p>

<p align="center">
  <img src="https://img.shields.io/badge/closed__loop__SR-100%25_(10%2F10)-brightgreen?style=flat-square" alt="Closed-loop SR">
  <img src="https://img.shields.io/badge/encoder__cos-0.99989-blue?style=flat-square" alt="Encoder Cosine">
  <img src="https://img.shields.io/badge/CPU__fallbacks-0-teal?style=flat-square" alt="CPU Fallbacks">
  <img src="https://img.shields.io/badge/target-Hi3403%2FSS928_V101-informational?style=flat-square" alt="Target SoC">
  <img src="https://img.shields.io/badge/license-MIT-lightgrey?style=flat-square" alt="MIT License">
</p>

<br>

---

<p align="center">
  <img src="assets/hero_demo.gif" width="800" alt="PyTorch FP32 vs Full Hi3403 NPU Closed-Loop TwoRoom-v1 Demo">
</p>

```text
$ python3 src/closed_loop_eval.py --family sadl --mode cm1 --actor-mode cm0 --pred-mode cm1 --episodes 10 --include-full-npu
[1. PyTorch FP32]    SR=100.0% (10/10) | cross=100.0% same=100.0% | mean_dist=14.68px
[2. Hybrid NPU+CPU]  SR=100.0% (10/10) | cross=100.0% same=100.0% | mean_dist=14.45px | act cos=0.99995 RMSE=0.0039
[3. Full Hi3403 NPU] SR=100.0% (10/10) | cross=100.0% same=100.0% | mean_dist=14.16px | act cos=0.99883 RMSE=0.0180
```

> 完整 1280×720 对比视频见 [intact_hi3403_demo.mp4](assets/intact_hi3403_demo.mp4)。

<br>

---

## 为什么直接导出 INTACT-JEPA 会在端侧 NPU 掉点

- ✓ **SADL 正则决定端侧 15× 量化抗性**：同为 ViT-Tiny/14，未加 SADL 的 [INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA) 在 `projector` 存在 BN 方差塌缩（`9.16e-4`，雅可比放大 `14.6×–30.9×`），把 ViT 仅 `2.28%` 的量化误差放大到 `33.3%`；带 SADL 的 [zju3dv/SADL](https://github.com/zju3dv/SADL) 将最小方差抬升 404× 至 `0.37`，整网 A16W8 `relL2` 压至 **`0.0224`**。
- ✓ **规避 ATC 多输入端口静默重排**：实测 ATC 会将 `intact_jepa_actor` 输入 `(z_cur, z_goal, prev_action)` 反转成 `(prev_action, z_goal, z_cur)`。[intact_hi3403_runner.c](board/intact_hi3403_runner.c) 强制通过 `svp_acl_mdl_get_input_index_by_name()` 按张量名绑定，彻底杜绝同形状张量互换。
- ✓ **三视角拆分省 2.7× DDR**：按 [Roboparty/INTACT-Zero](https://github.com/Roboparty/INTACT-Zero) 三相机（左腕/头部/右腕 `320×240`）规格重建的 18.49M 策略，用共享单目 ViT（6.55 MB）+ 融合头（1.23 MB）替代单 `.om` 权重三倍展开（20.87 MB），H=1 实时环路总常驻仅 **11.13 MB**。

## 实测数据说话

| 评测模型 / 路径（Hi3403 `V101` `libinstsim` 实测） | 精度配置 | 常驻 `.om` | 关键数值门禁 | 闭环 `TwoRoom-v1` SR |
| --- | --- | ---: | --- | ---: |
| PyTorch FP32 基线（`zju3dv/SADL` 8.99M） | FP32 | — | 参考真值 | 100.0% (10/10) |
| **SADL Hybrid Hi3403**（NPU ViT + CPU 策略头） | Enc A16W8 | 7.36 MB | `cos=0.99989`, `act RMSE=0.0039` | **100.0% (10/10)** |
| **SADL Full Hi3403 NPU**（Enc + Actor + Pred） | A16W8 / A8W8 | **12.98 MB** | `act cos=0.99883`, `RMSE=0.0180` | **100.0% (10/10)** |
| INTACT-JEPA E1 纯 ViT-Tiny/14（不含塌缩 BN 头） | A16W8 | 6.50 MB | `cos=0.99974`, `relL2=0.0228` | ✓ PASS |
| **INTACT-Zero 18.49M 三视角拆分**（共享 ViT+融合+Actor） | A16W8 / A8W8 | **11.13 MB** | 全模块 `cos≥0.99948`, `relL2≤0.032` | 架构画像 ✓ PASS |

## 看一眼就能用

- **静态 `T=3` 因果等价**：`ARPredictor` 与 `SharedCore` 严格因果，一份固定 `T=3` `.om` 原生覆盖 `T=1/2/3`（误差 `<1e-5`）。
- **末层 CLS-only ViT**：仅在第 12 层对 CLS token 做 Q 投影与 MLP，零精度损失省 ~8% 视觉计算。
- **真实轨迹互斥标定**：ATC IFMR 标定采用 `seed=100` 真实渲染帧，与 `seed=42` 留出评测集严格隔离。
- **同一套 C 执行器跑通仿真与真机**：`board/intact_hi3403_runner.c` 同时编出 x86 `libinstsim` 与 `aarch64-mix210-linux` 真机版，并逐字节校验 SHA-256。

## 快速开始

在 OrangePi 3403（Hi3403 / SS928）上直接下载 Release 离线包并一键执行硅片对拍与延迟基准：

```bash
git clone https://github.com/GitBubble/intact-zero-hi3403.git && cd intact-zero-hi3403
gh release download v0.1.0 -p orangepi3403_intact_zero_bundle.tar.gz -D /tmp
tar -xzf /tmp/orangepi3403_intact_zero_bundle.tar.gz -C /tmp && cd /tmp/orangepi3403_intact_zero_bundle
bash run_on_orangepi.sh
```

从 Mac/Linux 宿主机一键远程部署到 OrangePi 3403 并自动拉回验证报告：

```bash
bash board/deploy_and_benchmark_orangepi.sh root@<orangepi-ip>
```

## 项目全景

```text
TwoRoom/3-Cam RGB ──→ StaticViTEncoder (Conv14x14 + CLS-only L12 + BN-Fold)
                          │
                          ├──→ z_obs [1,192] ──→ IntentActionActor (.om) ──→ action_chunk
                          │         ▲
                          └──→ ARPredictor / SharedCore (Static T=3 .om) ──┘
                                    │
                                    ▼
              intact_hi3403_runner.aarch64 (svp_acl 按名绑定 + SHA-256 硅片对拍)
```

## 文档与扩展

- [详细量化归属、全模型门禁与真机测试报告](docs/TEST_REPORT.md)
- [闭环演示视频 (1280×720 H.264 MP4)](assets/intact_hi3403_demo.mp4)
- [官方上游仓库 zju3dv/SADL](https://github.com/zju3dv/SADL) · [zju3dv/INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA) · [Roboparty/INTACT-Zero](https://github.com/Roboparty/INTACT-Zero)

<br>

---

<p align="center">
  <a href="docs/TEST_REPORT.md">完整测试报告</a> · <a href="board/intact_hi3403_runner.c">板端 C 运行器</a> · <a href="https://github.com/GitBubble/intact-zero-hi3403/releases">预编译 .om 发布包</a>
</p>

<p align="center">
  <sub>MIT License · Built on zju3dv/INTACT-JEPA &amp; zju3dv/SADL for HiSilicon Hi3403 / SS928</sub>
</p>
