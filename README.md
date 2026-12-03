# InferRSI-MiniMax-H3

用 **InferRSI 组织 RTX 5070 上的 MiniMax H3 视频推理复现和优化实验**，保留配置、样片与计时边界。推理由 ComfyUI / PyTorch / CUDA 执行；InferRSI 负责实验组织和证据。这是社区实验项目，不是 H3 官方发行版，也不保证实时或原版画质。

**先看结果：** [已有样片与配置](docs/experiments/2026-11-26-rtx5070/README.md) · [12 月 2 日实跑 / 12 月 3 日 CPU 预检](docs/experiments/2026-12-03-rtx5070/README.md)

**最快上手：** [只浏览或校验样片](#只看结果无需模型) → [准备环境](#准备环境) → [真实发起推理](#真实发起推理)

[![已公开的小狗场景样片关键帧](docs/assets/showcase/2026-11-26/contact.png)](docs/experiments/2026-11-26-rtx5070/README.md)

## 在 5070 上实际做到了什么

Windows、RTX 5070 **12 GB**、32 GB RAM 上，已生成 **384×256、73 帧、24 fps、约 3.04 秒且带音频**的视频。

| 记录 | 实际结果 | 证据边界 |
| --- | --- | --- |
| 2026-12-02：全形状 mixed NVFP4 主 DiT + Turbo v4 EMA bypass，4 步 | 原生请求 **15.795 s**；含启动和校验的外层总耗时 **50.125 s** | 历史单次实跑，复用文本条件，两者均不含文本编码；不是完整新提示词延迟，也未达到实时 |
| 2026-12-03：固定 INT8 / NVFP4 A/B 准备 | CPU 预检完成，新增 GPU 运行 **0 次** | 配置对齐与启动拒绝检查，不是新跑分、显存适配或配对收益 |
| 已公开的较早 INT8 Turbo4 bypass | 原生请求 24.662 s；控制器 55.586 s | 不同日期及环境，不能与 15.795 s 相除当作配对加速 |

[近期记录、阶段耗时与机器可读摘要](docs/experiments/2026-12-03-rtx5070/README.md)。单场景/单 seed 不能证明稳定性或画质相当；运动、遮挡、裁切和音频质量尚无完整验收，结论仍为 **INCONCLUSIVE**。本次只更新文档，没有重新推理。

## 只看结果，无需模型

直接打开 [11 月 26 日样片页](docs/experiments/2026-11-26-rtx5070/README.md) 或 [更早的多场景对比](docs/SHOWCASE.md)。这些是历史生成内容；同 seed 也可能有不同构图，合成预览可能静音或循环，应按各页说明查看原片。

克隆仓库后，可用系统自带的 PowerShell 校验已有 INT8 样片（不启动服务或 GPU）：

```powershell
git clone https://github.com/congw729/InferRSI-MiniMax-H3.git
cd InferRSI-MiniMax-H3
Get-FileHash -Algorithm SHA256 docs/assets/showcase/2026-11-26/int8-bypass-4.mp4
```

预期 SHA-256：`d85427732ea9e7aeb47b6f66cbf9c06d7a3b2c174b774ef0688e19315401efb3`。哈希确认文件身份，不代表画质验收。本次没有新增公开视频；12 月 NVFP4 的文字记录不能被此 INT8 样片替代。

## 准备环境

维护中的快速入口是 **独立 ComfyUI 客户端**，不要求安装 InferRSI 或实验性 vLLM-Omni adapter。唯一随仓预设仍是 **FastH3 Trim NVFP4，8 步**；Trim 是裁剪/蒸馏变体，与上面的 Turbo4 研究配置不同。没有新增 Turbo4 一键预设。

- 目标环境：Windows、RTX 5070 12 GB / 32 GB RAM、Python 3.10+ 客户端，以及已有的 **ComfyUI v0.43.0** 原生 H3 节点。客户端会拒绝其他服务版本。
- 先按 [模型与环境说明](quickstart/MODELS.md) 准备四个固定版本文件，合计约 **28.87 GiB**，另留运行缓存和输出空间。公开仓库不提供模型权重，客户端不自动下载。模型许可与代码许可分开。
- 启动门槛为至少 6 GiB 空闲显存、12 GiB 可用 RAM、16.5 GiB Windows commit 余量；名义 12 GB 显存不等于可用显存，也不保证所有请求都能装下。

在 Windows portable ComfyUI 的外层目录启动专用空闲实例，保持终端打开：

```powershell
.\python_embeded\python.exe -s ComfyUI\main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch --disable-all-custom-nodes --disable-partner-nodes --offline --disable-assets --disable-pinned-memory --disable-smart-memory --cache-none --preview-method none --vram-headroom 1.0 --reserve-vram 3.0
```

另开终端，进入本仓库，替换路径后检查环境；此命令不提交生成任务：

```powershell
python quickstart/run_h3.py doctor --comfy-root "<path-to-ComfyUI>"
```

该路径指包含 `main.py` 的 ComfyUI 文件夹。已下载权重可追加 `--verify-weights`；外部模型目录、固定文件哈希和运行版本见 [MODELS.md](quickstart/MODELS.md)。不要与其他任务共用实例，客户端会在文本编码和生成间释放模型。

## 真实发起推理

以下命令会使用 GPU，请在环境检查通过后运行；它使用原有 Trim8 默认配置：

```powershell
python quickstart/run_h3.py generate --comfy-root "<path-to-ComfyUI>" --prompt "A red toy car rolls slowly across a wooden table. Static camera, continuous shot. Audio: quiet room ambience." --output "./outputs/demo.mp4"
```

每次使用新的输出文件名。客户端保存 MP4 及提示词、seed、配置和耗时记录；文本编码、视频阶段和客户端总时间分别报告，服务启动与此前模型下载不在客户端总时间内。首次加载/JIT 可能更慢。支持选项用 `python quickstart/run_h3.py --help` 查看。

**验证状态：** 本次仅重新执行离线单元检查、CLI 帮助、已有样片哈希/媒体检查和文档核验；没有启动 ComfyUI、运行 `doctor` 的真实环境探测或发起生成。上述启动与生成命令沿用已有快速入口；历史 [功能 smoke](quickstart/SMOKE-TEST.json) 记录过带音频的 73 帧输出，不能代替当前机器复验或质量基准。

## InferRSI 与研究代码

[InferRSI](https://github.com/InferMatrixLab/InferRSI) 在本项目中组织命令执行、source checks、指标与报告；模型、量化、LoRA 和运行配置改变来自 H3 / ComfyUI 实验，不能把耗时差归因于 InferRSI 自身加速。

早期 Trim 8/6 步及显存 headroom 对照保存在 [研究报告](experiments/comfyui/rtx5070-12gb/2026-10-31-speed-quality-search/REPORT.zh-CN.txt)；[11 月 26 日记录](docs/experiments/2026-11-26-rtx5070/README.md#where-inferrsi-was-used) 说明了更新执行器的使用边界。历史对照与本次 CPU 预检不是同一轮实验。

- `quickstart/`：维护中的 ComfyUI 预览入口。
- [近期实验](docs/experiments/2026-12-03-rtx5070/README.md) · [已有样片](docs/SHOWCASE.md) · [架构](docs/architecture.md)。
- `src/h3_omni_adapter/`：实验性 vLLM-Omni 加载/流式 adapter；快速入口不使用它，完整 serving 仍是独立研究目标。见 [adapter 研究](docs/ADAPTER-RESEARCH.md)。
- `experiments/`、`archive/`：保留的历史协议与失败记录，不是其他一键入口；[验证入口](tests/README.md)。

## 常见问题与许可

无法连接时先检查专用 ComfyUI 终端和端口；缺节点/权重时按固定版本与文件目录运行 `doctor`。内存不足应释放自己不需要的应用资源；客户端不会终止其他程序。失败或取消后保留诊断，确认旧任务停止后再提交。

代码为 [Apache-2.0](LICENSE)；依赖和模型使用各自许可，见 [来源](docs/provenance.md)、[第三方声明](THIRD_PARTY_NOTICES.md) 与 [模型条款](quickstart/MODELS.md#model-terms-and-attribution)。
