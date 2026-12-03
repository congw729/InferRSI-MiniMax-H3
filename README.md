# InferRSI-MiniMax-H3

**在 RTX 5070 12 GB 上运行 MiniMax H3，用 InferRSI 组织复现与优化实验。**

这个社区项目记录 Windows 上的 H3 视频生成：从 ComfyUI 推理、配置对照，到样片和耗时归档。目前已生成 **384×256、73 帧、24 fps、约 3.04 秒的带音频视频**，并提供连接已有 ComfyUI 的快速体验入口。

**[看样片](docs/experiments/2026-11-26-rtx5070/README.md)** · **[开始生成](#快速上手)** · [近期实验记录](docs/experiments/2026-12-03-rtx5070/README.md)

[![RTX 5070 上的小狗场景：原版 H3 与 Turbo 配置的关键帧](docs/assets/showcase/2026-11-26/contact.png)](docs/experiments/2026-11-26-rtx5070/README.md)

[播放已公开的 INT8 Turbo4 样片](https://github.com/congw729/InferRSI-MiniMax-H3/raw/refs/heads/main/docs/assets/showcase/2026-11-26/int8-bypass-4.mp4) · [查看更多场景与配置](docs/SHOWCASE.md)

## 5070 上的实测记录

| 配置与记录 | 生成请求 | 外围流程耗时 |
| --- | ---: | --- |
| 2026-12-02：全形状 mixed NVFP4 主 DiT + Turbo v4 EMA bypass，4 步 | **15.795 s** | 外层总耗时 **50.125 s** |
| 较早记录：INT8 主 DiT + Turbo v4 EMA bypass，4 步 | 24.662 s | 控制器耗时 55.586 s |

**计时口径：** 两行都是 Windows / RTX 5070 12 GB / 32 GB RAM 上的历史单次运行，复用已有文本条件。生成请求覆盖采样、音视频解码和保存；外围流程还包含校验、启动和清理，各时间区间相互包含，文本编码另计。两行来自不同日期与运行环境，适合作为各自配置的运行记录；配对收益留待同条件 A/B 实跑评估。上方可播放的是已公开的 INT8 样片，NVFP4 的配置、阶段耗时与质量观察见[近期实验页](docs/experiments/2026-12-03-rtx5070/README.md)。

**12 月 3 日进展：** 固定 INT8 / NVFP4 A/B 已完成配置对齐和 CPU 预检，该阶段 GPU 运行数为 **0**。整体质量与服务性能验收状态为 **INCONCLUSIVE**；实验页保留运动、音频、资源与复现条件的详细说明。

## 快速上手

快速入口使用 **FastH3 Trim NVFP4，8 步**，生成 384×256、73 帧、24 fps 的带音频短片。Trim 是裁剪/蒸馏变体；上表的 Turbo4 属于另一组研究配置。客户端使用 Python 标准库，通过已有 ComfyUI 执行推理。

### 1. 准备环境与模型

- **Windows、RTX 5070 12 GB、32 GB RAM**，Python 3.10+。
- 已安装 **ComfyUI v0.43.0**，具备原生 H3 节点。
- 按 [模型与环境说明](quickstart/MODELS.md) 从发布者处下载四个固定版本的权重，合计约 **28.87 GiB**，并预留缓存与输出空间。仓库提供客户端、配置和记录，权重由各模型发布者提供。
- 客户端启动检查要求至少 **6 GiB 空闲显存、12 GiB 可用 RAM、16.5 GiB Windows commit 余量**。

获取客户端，在仓库根目录执行后续客户端命令：

```powershell
git clone https://github.com/congw729/InferRSI-MiniMax-H3.git
cd InferRSI-MiniMax-H3
```

### 2. 启动 ComfyUI 并检查环境

在 Windows portable ComfyUI 的外层目录，用下面的既有启动配置打开专用实例，保持终端运行：

```powershell
.\python_embeded\python.exe -s ComfyUI\main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch --disable-all-custom-nodes --disable-partner-nodes --offline --disable-assets --disable-pinned-memory --disable-smart-memory --cache-none --preview-method none --vram-headroom 1.0 --reserve-vram 3.0
```

另开终端，进入本仓库，运行环境检查：

```powershell
python quickstart/run_h3.py doctor --comfy-root "<path-to-ComfyUI>"
```

将占位符换成包含 `main.py` 的 ComfyUI 文件夹。`doctor` 检查服务、节点、模型和可用内存；追加 `--verify-weights` 可校验权重哈希。外部模型目录与固定版本详情见 [MODELS.md](quickstart/MODELS.md)。

### 3. 生成一段视频

环境检查通过后，执行 GPU 推理：

```powershell
python quickstart/run_h3.py generate --comfy-root "<path-to-ComfyUI>" --prompt "A red toy car rolls slowly across a wooden table. Static camera, continuous shot. Audio: quiet room ambience." --output "./outputs/demo.mp4"
```

输出包括 **MP4** 和相邻的 **`.run.json` 记录**，其中保存提示词、seed、配置和耗时。每次选择新的输出文件名。客户端分别报告文本编码、视频阶段和客户端总时间；服务启动与模型下载在客户端计时之外。首次加载和 JIT 会影响等待时间。

完整选项可通过 `python quickstart/run_h3.py --help` 查看。连接问题先检查 ComfyUI 终端与端口；模型和节点问题按 `doctor` 的诊断处理。专用实例供本次生成使用，客户端在文本编码与生成之间释放模型。

## 复现与研究资料

[InferRSI](https://github.com/InferMatrixLab/InferRSI) 负责实验执行组织、源码身份检查、指标和报告；ComfyUI / PyTorch / CUDA 执行模型推理。快速体验只需上述客户端与 ComfyUI。历史实验中的模型、量化、LoRA 和运行参数对照，保存在各自实验记录中。

- [近期实验与阶段耗时](docs/experiments/2026-12-03-rtx5070/README.md) · [11 月 26 日样片和配置](docs/experiments/2026-11-26-rtx5070/README.md) · [多场景展示](docs/SHOWCASE.md)。
- [快速入口的历史功能 smoke](quickstart/SMOKE-TEST.json)：记录过 73 帧带音频输出与清理检查。本文命令沿用已发布入口，本次修订检查了链接、命令一致性与文档差异；具体运行版本和执行范围以对应记录为准。
- [架构与目录](docs/architecture.md) · [实验性 vLLM-Omni adapter](docs/ADAPTER-RESEARCH.md) · [历史研究报告](experiments/comfyui/rtx5070-12gb/2026-10-31-speed-quality-search/REPORT.zh-CN.txt) · [验证入口](tests/README.md)。

<details><summary>校验已公开的 INT8 样片</summary>

从仓库根目录运行 PowerShell：

```powershell
Get-FileHash -Algorithm SHA256 docs/assets/showcase/2026-11-26/int8-bypass-4.mp4
```

预期 SHA-256：`d85427732ea9e7aeb47b6f66cbf9c06d7a3b2c174b774ef0688e19315401efb3`。该校验用于确认已有样片文件身份。

</details>

## 许可与来源

项目代码采用 [Apache-2.0](LICENSE)。ComfyUI、其他依赖及模型权重遵循各自许可，详见[来源说明](docs/provenance.md)、[第三方声明](THIRD_PARTY_NOTICES.md)和[模型条款](quickstart/MODELS.md#model-terms-and-attribution)。
