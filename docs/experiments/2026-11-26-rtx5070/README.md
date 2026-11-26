# H3 on RTX 5070: recorded comparison, 2026-11-26

中文：同一小狗场景，原版 INT8 50 步、Turbo 4/3 步、Turbo4 原生旁路和 Trim8 均已出片。下面分别记录采样、解码、保存、启动校验和实验总耗时。Turbo4 旁路单次视频请求约 24.66 秒，但构图发生变化；尚未证明接近原版画质或稳定提速。这里只归档已有结果，没有为发布重新运行模型，快速体验仍用 Trim8。

## Watch the actual outputs

![Original50 / Turbo4 merge / Turbo4 bypass, six matching frame positions](../../assets/showcase/2026-11-26/contact.png)

[Original H3 INT8, 50 steps](https://github.com/congw729/InferRSI-MiniMax-H3/raw/refs/heads/main/docs/assets/showcase/2026-11-26/original-50.mp4) · [Turbo INT8 merge, 4 steps](https://github.com/congw729/InferRSI-MiniMax-H3/raw/refs/heads/main/docs/assets/showcase/2026-11-26/turbo-native-4.mp4) · [Turbo INT8 merge, 3 steps](https://github.com/congw729/InferRSI-MiniMax-H3/raw/refs/heads/main/docs/assets/showcase/2026-11-26/turbo-native-3.mp4) · [Turbo INT8 bypass, 4 steps](https://github.com/congw729/InferRSI-MiniMax-H3/raw/refs/heads/main/docs/assets/showcase/2026-11-26/int8-bypass-4.mp4) · [FastH3 Trim NVFP4, 8 steps](https://github.com/congw729/InferRSI-MiniMax-H3/raw/refs/heads/main/docs/assets/showcase/2026-11-26/trim-8.mp4)

Also see the [four-recipe contact sheet](../../assets/showcase/2026-11-26/all-recipes-contact.png) for Original50 / Turbo4 / Turbo3 / Trim8. After cloning, open [review.html](../../assets/showcase/2026-11-26/review.html) locally to start the three main clips together and select one audio track. GitHub's HTML source view does not run this viewer; browser playback is a viewing aid, not frame-lock validation. All five MP4s are unmodified copies of the recorded outputs, with their generated audio.

Each source has 73 frames at 24 fps (about 3.0417 seconds; the last frame starts at 3.000 s), not an exact 72-frame crop. The contact sheets sample frames 0, 14, 29, 43, 58 and 72.

## Test conditions and model boundaries

- Windows, RTX 5070 12GB, 32GB system RAM; ComfyUI v0.43.0. Inference used ComfyUI, not vLLM-Omni serving.
- Same prompt, seed `424242`, 384 × 256, 73 frames, 24 fps; native generated audio. The same real 60-token text condition was reused for all five video requests.
- Each row starts a separate service, with synchronous offload, `--disable-async-offload --disable-smart-memory --disable-pinned-memory --cache-none --vram-headroom 1.0 --reserve-vram 3.0`. These are the measured research settings, not a new quick-start preset.
- Full model SHA verification pre-reads weights. OS file cache was not flushed: fresh service does **not** mean a cold file cache.
- Original50 is the **unpruned, 50-layer H3 FL2VA INT8 ConvRot export**, not a BF16 quality ground truth. Turbo uses that same export with **v4 step600 EMA LoRA, strength 1.0**. Original/Turbo use Euler, simple scheduler, video/audio sigma shifts 12/3.
- Turbo merge applies the native weight-patching path; bypass uses `LoraLoaderBypassModelOnly`, preserving the quantized base and applying the low-rank contribution separately. The arithmetic changes, so pixel equality between these two algorithms is not a quality criterion.
- FastH3 Trim is **pruned/distilled**, using the 8-step NVFP4 checkpoint, `res_multistep`, simple scheduler, shifts 10/3. Its configured VSA `min_tokens=12288` does not prove sparse attention activated at this small geometry. Its timing difference cannot be attributed solely to step count.
- All rows use the **original 36-layer INT8 ConvRot video VAE** and FP32 audio VAE, not the compact decoder. Text encoding uses Qwen3-VL-32B NVFP4 AWQ.

Exact model filenames, revisions and full SHA256 values are in [summary.json](summary.json). [Model source attribution](../../SHOWCASE.md#model-identities) is retained; no weights are included.

**Prompt:**

> A golden retriever runs from left to right and jumps over a low fallen log in a grassy park. A thin tree trunk briefly occludes its body during the jump. Locked medium-wide side view, soft daylight, natural fur. Rustling grass and soft paw footsteps, no music or speech.

## Measured times

| Configuration | Sampler (s) | Video decode (s) | Audio decode (s) | Save (s) | Request (s) | Controller (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original H3 INT8, 50 steps | 229.273 | 1.360 | 0.516 | 0.337 | 231.921 | 263.513 |
| Turbo INT8 merge, 4 steps | 23.790 | 1.410 | 0.500 | 0.355 | 26.505 | 57.926 |
| Turbo INT8 merge, 3 steps | 18.505 | 1.349 | 0.494 | 0.351 | 21.152 | 52.540 |
| Turbo INT8 bypass, 4 steps | 21.940 | 1.405 | 0.517 | 0.349 | 24.662 | 55.586 |
| FastH3 Trim NVFP4, 8 steps | 7.172 | 1.043 | 0.400 | 0.338 | 9.516 | 27.362 |

**Request** is native ComfyUI history from execution start to success, including graph execution, loading/transfers/waits, sampling, audio/video decode and saving. **Controller** additionally includes full asset verification, service startup and cleanup. Both exclude the separately completed text encoder request. The columns overlap: **do not add them**. Node intervals are receiver-observed wall times, not CUDA-event or pure GPU compute measurements; individual nodes are not an exhaustive, additive decomposition of the request.

The shared text-encoding node took **3.5701702 s**; its separate controller took **24.5657964 s**. It ran once, so none of these five rows represents an independently measured fresh-prompt end-to-end service request.

Setup cost is recorded separately:

| Configuration | Full asset SHA checks (s) | Service spawn to ready (s) |
| --- | ---: | ---: |
| Original H3 INT8, 50 steps | 20.873 | 9.295 |
| Turbo INT8 merge, 4 steps | 21.386 | 8.220 |
| Turbo INT8 merge, 3 steps | 21.321 | 8.225 |
| Turbo INT8 bypass, 4 steps | 21.299 | 8.224 |
| FastH3 Trim NVFP4, 8 steps | 8.701 | 7.236 |

These checks account for substantial controller time. Removing checks or keeping a service warm has not been measured here. Detailed source/schema/post/cleanup and per-node intervals are preserved in the [four-recipe receipt](evidence/novel-dog-video-progress-v1.json) and [bypass receipt](evidence/int8-bypass-progress-v1.json). Null GPU-only timings remain unknown.

## Memory and lifecycle observations

| Configuration | Owned RSS sample peak (GiB) | Owned private sample peak (GiB) | Whole-board used sample peak (GiB) |
| --- | ---: | ---: | ---: |
| Original H3 INT8, 50 steps | 2.647 | 12.228 | 10.111 |
| Turbo INT8 merge, 4 steps | 2.726 | 12.374 | 10.135 |
| Turbo INT8 merge, 3 steps | 2.735 | 12.312 | 10.135 |
| Turbo INT8 bypass, 4 steps | 2.632 | 12.241 | 10.118 |
| FastH3 Trim NVFP4, 8 steps | 5.089 | 13.571 | 9.973 |

RSS and private bytes are distinct Windows process-group measures; neither should be treated as total system memory required. These are sampled peaks, not allocation peaks. The GPU column is **whole-board used memory**, includes unrelated applications and may contain repeated samples. It is not model-only CUDA allocation; Torch allocator peak was not measured. All five owned execution jobs were confirmed cleaned up in the source receipts.

The bypass route observed one POST, four model calls, 259 unique injected/forward hooks, 1,012 hook forward calls, zero regular weight-patch keys and 259 native eject calls, with no route diagnostics. Adapter payload was 779,792,384 bytes. Hook ejection alone does not prove CUDA storage was released before process shutdown. See [route evidence](evidence/int8-bypass-route-review-v1.json).

## What these results support

The main table contains **one scene, one seed and one observation per configuration**, not a repeated performance benchmark or a same-quality speedup result. Full video/audio decoding and timeline/format checks completed. Static review inspected only six frames per recipe; full-motion and audio perceptual review remains unfinished. Overall quality and service performance are **INCONCLUSIVE**.

- Turbo3 has a pale pink/white foreleg region at frame 58 that needs motion review; a still alone does not establish an anatomical failure.
- Trim changes fur appearance and jump/landing timing relative to the unpruned reference.
- Bypass retains a recognizable dog and log crossing in the sampled frames, but the composition is closer, with late head/body cropping at the frame edges. It has not been accepted as quality-equivalent to merge or Original50.

The [four-recipe static review](evidence/novel-dog-static-review-v1.json) and [bypass static review](evidence/int8-bypass-static-review-v1.json) preserve these limits. No new default is selected from this table: the public quick-start remains Trim8, while Turbo4 merge remains the research reference for subsequent unpruned candidates.

A separate ordered reserve screen observed native request times **26.368 s (3 GiB), 26.456 s (2 GiB), 26.594 s (restored 3 GiB)**. All decoded RGB/PCM/timestamps/formats and MP4 bytes matched across those three outputs. This screen showed no clear speed improvement, so reserve3 was retained. It is not a statistical equivalence result. Its controllers include an extra five-second I/O observation window, so their totals must not be directly compared with the five main rows. See [screen summary](evidence/reserve-screen-summary-v1.json) and [complete media comparison](evidence/reserve-media-exact-v1.json).

## Where InferRSI was used

The fixed [InferRSI revision 4dc3676](https://github.com/InferMatrixLab/InferRSI/commit/4dc3676ebb8ecbcd7817b23c853586cb3abdc524) supplied the actual `execute_command` execution/deadline path and owned-process cleanup, while project-specific controllers supplied configuration, resource checks and media validation. Its external-evidence API and official report generator organized the recorded results. See the [actual executor record](evidence/int8-bypass-executor-v1.json) and [external-report export check](evidence/official-reserve-bypass-export-v1.json).

Those external records explicitly retain incomplete identity, no native run ID and INCONCLUSIVE quality/performance. They are not fabricated native RunRecords or a comparison of old versus new InferRSI speed. ComfyUI/PyTorch/CUDA performed inference. This archive includes small report/export receipts, not the entire private campaign or a self-contained replay environment; the quick-start client still does not require InferRSI.

## Next candidate, not a completed result

Full-shape NVFP4 plus native LoRA bypass has only a metadata binding plan and a synthetic standard-library counter check. The [profile](evidence/nvfp4-bypass-binding-profile-v1.json) is explicitly `not_executable`, `dispatch_ready=false`; the [counter result](evidence/nvfp4-bypass-counter-cpu-v1.json) does not validate actual native/backend dispatch. There is no new NVFP4-bypass video or measured gain. The earlier NVFP4 merge observation used a different scene and is deliberately excluded from this same-case table.

Before another candidate run: bind the real backend and observer, freeze its execution identity, then perform a bounded matched run and full media/quality review. Broader same-quality and repeated-performance acceptance remains open. Generic vLLM-Omni serving integration is also unfinished.

## Archive and evidence status

[summary.json](summary.json) provides a compact derived table and exact artifact identities. [archive-manifest.json](archive-manifest.json) records every copied source/media file's bytes and SHA256. Source receipts are preserved byte-for-byte: some early progress snapshots still say media validation is pending; the later `*-media-v1.json` and static-review records provide the completed structural checks and remaining perceptual limits. A structural PASS in a historical receipt is not a quality/service-performance PASS.

Canonical notes remain in `vllm-omni-draft/src/dev_notes/h3-5070-inferrsi`; the reviewed small evidence source was recorded at [notes commit 7dcf044](https://github.com/congw729/vllm-omni-draft/tree/7dcf0446f44000b664d79165cc2b74d13ee3fda4/src/dev_notes/h3-5070-inferrsi/notes/2026-11-26-fresh-turbo-evidence). Access to that notes repository is not required to read the copied results here. The manifest describes local source bytes; Git normalization in the notes repository may give a different blob hash. Raw logs, personal paths, weights, runtime patches and the full experiment environment are not part of this publication.
