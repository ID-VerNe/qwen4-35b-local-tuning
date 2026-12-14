# Qwen4-35B-A3B 本地调优笔记（8GB 显存机器）

在 **8GB 显存** GPU + 混合架构 CPU 的笔记本/台式机上本地运行 **Qwen4-35B-A3B**（MoE）的完整调优记录：A/B 过程、根因分析、踩坑清单（含大量负面结果）。模型权重与引擎二进制**不在本仓库内**——每个权重文件的直链与生成命令见下文「权重清单与下载链接」。

> **TL;DR (English)** — Tuning notes for Qwen4-35B-A3B (MoE) on 8GB-VRAM machines. Decode went from **13.5 → 66–70 tok/s** (200K context, MTP speculation) on an 8GB RTX 4060 laptop (i9-13900H, 6P+8E hybrid CPU) through CPU-pool placement and VRAM budgeting alone. Key pitfalls: (1) on hybrid CPUs, `--pool-workers` above the P-core count spills CPU expert workers onto E-cores → 2.5× slowdown; (2) even with the "right" worker count, default affinity still parks one worker on an E-core — `--pool-affinity p-cores` fixes placement; (3) SMT is a trap: 12 workers on 6 P-cores measured **0.91 tok/s** (bandwidth contention; the engine itself warns). Optimal worker count = P-cores − 1, because the host thread also joins the drain. Docs are in Chinese; data files are language-neutral. Every weight file actually used is itemized in 「权重清单与下载链接」 with **direct download links** for the three downloadable GGUFs and the exact build commands for the five Strata-generated artifacts (trunk40, pack, expert profile, MTP runtime, draft vocab).

## 硬件

| | 旧机（台式） | 新机（笔记本） |
|---|---|---|
| CPU | i7-13700F，8P+8E / 24 线程 | i9-13900H，6P+8E / 20 线程 |
| 内存 | 128GB DDR4-3333 | 64GB DDR5-4800 |
| GPU | RTX 4060 8GB（桌面，PCIe 4.0 x8 ≈13GB/s） | RTX 4060 Laptop 8GB（不承担显示输出） |

## 结果一览（同一提示词，max_tokens=320，decode tok/s）

| 阶段 | 配置要点 | decode |
|---|---|---:|
| 初始 | reserve 384 / cache 1800 / pool-workers 10 | 13.5 |
| 12-13 | reserve 128 / cache 2800 / pool-workers 6 | 45–56（峰值 64） |
| **12-14 最终** | **+ pool-workers 5 + pool-affinity p-cores** | **60–70（峰值 70.4）** |

200K 冷读（12-13 配置）：prefill **1654 tok/s**、decode **46 tok/s**，追平旧机桌面平台（1453 / 49.8）。

## 核心踩坑（详见 docs/）

1. **混合 CPU 上的专家池落点**：`--pool-workers` 超过 P 核数时，多出的 worker 落到 E 核，每层末尾等待最慢者 → 速度腰斩（10 workers 时 5 个在 E 核，13.5 tok/s）。
2. **"正确"的 worker 数仍可能踩 E 核**：默认亲和下 w6 的实际落点是 2,4,6,8,10 + **12（E 核）**——引擎日志明说 worker 落在哪些逻辑核上，这是最可靠的验证手段；`--pool-affinity p-cores` 强制 P 核。
3. **SMT 不是加速**：6 P 核机器上 12 workers（每核 2 个）= **0.91 tok/s** 灾难。同核 worker 共享内存带宽互相拖慢，且多出的 worker 不钉核乱跑。引擎自己会警告。最优 worker 数 = **P 核数 − 1**（host 线程也参与 drain，w5 时 6 个计算线程恰好各占 1 个 P 物理核）。
4. **`--kv-resident 0` 是"KV 全放显存"**，不是字面意思的"全放内存"——命名陷阱。
5. **`--expert-cache` 是请求上限，不是实际槽位**：实际槽位由引擎按空闲显存重算；8GB 卡上加大请求值不增槽。
6. **Windows 空闲显存 <1GB 会把 GPU 内存换页到 RAM**：decode 掉到个位数。"系统口径还有 1GB"不等于引擎能用。
7. **机器状态漂移**：同一晚机器会自己变快（GPU 时钟/后台任务/热状态），顺序 A/B 的早期结论可能完全失真——必须**交替 A/B**。
8. **重启后首请求偏慢**（图捕获 + 自适应专家预热），第二请求起恢复；测速取热机值。
9. **负面结果清单**（实测无效/负优化）：`--expert-cache-per-layer`、`--spec 3/4`、`--pcie-frac 0.5`、`--lookup-max-t 5`、`--mtp-q4`、`--kv-grow`、8GB 卡上的大 spec 窗口、双并发（专家槽减半，总耗时 ×2.65）。

## 仓库结构

```
README.md                          本文件
docs/
  tuning-report-20261212.md        旧机完整报告（模型路线/显存/KV/MTP/DFlash2/长上下文/33 条踩坑）
  tuning-log-20261213.md           新机调参记录 + 12-14 增补（P 核亲和与 worker 扫描）
tools/
  bench.py                         短上下文 A/B：改配置 → 重启 → 固定基准 → 记一行结果
  longctx.py                       长上下文压测（prefill/decode 是否掉速）
  core_probe.py                    逻辑核 P/E 探针（进程亲和 + 计算循环计时）
data/
  bench_results.jsonl              全部 A/B 原始数据（75 条）
config/
  strata-qwen4.example.json        最终配置示例（路径占位符化）
```

## 复现方法

```bash
# 1. 按 config/strata-qwen4.example.json 配置引擎（替换 <STRATA_ROOT> / <MODEL_DIR>）
# 2. 启动服务后：
python tools/bench.py --label my-test            # 重启服务并跑一发基准，追加到 data/bench_results.jsonl
python tools/bench.py --label warm --no-restart  # 不重启再跑一发（热机值更有代表性）
python tools/longctx.py 300 320                  # 长上下文：300 块 filler ≈ 12 万 token
python tools/core_probe.py                       # 确认哪些逻辑核是 P 核
```

API key 通过环境变量传入：`STRATA_API_KEY`（可选 `STRATA_SERVICE` 覆盖服务地址）。

## 权重清单与下载链接

本机实际用到的不是一份权重，而是 **8 项**：3 个需要下载的大文件（合计约 38.2 GB）+ 5 个由 Strata 工具本地生成（或随引擎自带）的产物。权重不进本仓库（GitHub 100MB/文件上限 + 模型许可证），但每一项都能直接下到或一键生成：

### 需要下载的 3 个文件

| 文件 | 大小 | 用途 | 直链 |
|---|---|---|---|
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | 15,537,914,144 B（15.54 GB） | 主权重（GSQ-RCO IQ3_XXS，3.25 bpw）；本机 `trunk40-iq3xxs.gguf` 由它切出 | [下载](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf) |
| `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` | 21,760,487,616 B（21.76 GB） | PLE / n-gram 表（`--ple-gguf`）；本地副本大小与该文件完全一致 | [下载](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf) |
| `mmproj-BF16.gguf` | 902,822,144 B（0.90 GB） | 视觉塔（`--vision`）；本地副本与 unsloth 版大小完全一致（ISTA 仓库另有一份小 96 字节的版本） | [下载](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-BF16.gguf) |

> ISTA 仓库命名里的「第二 shard」其实就是 n-gram 表——它对全部量化只存一份（放在 `ngram/`），所以**没有** `-00002-of-00002` 文件要下；llama.cpp 路线按模型卡要求把它软链成第二 shard 即可。

用 hf CLI 一次拉齐：

```bash
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  --include "*IQ3_XXS*.gguf" "ngram/*Q8_0*" --local-dir .
hf download unsloth/Qwen4-35B-A3B-GGUF --include "mmproj-BF16.gguf" --local-dir .
```

### 本地生成 / 随引擎自带的 5 项（无直链，附生成命令）

| 文件 | 大小 | 怎么来的 |
|---|---|---|
| `trunk40-iq3xxs.gguf` | 15,051,128,128 B | shard 1 去掉文件内 MTP 块 `blk.40`（0.49 GB）后的 40 层 trunk 视图：`python terminal/tools/qwen4_split_gguf.py --gguf <shard1> --out trunk40-iq3xxs.gguf` |
| `qwen4-35b-a3b-gsq-rco-iq3_xxs/`（pack） | `dense.bin` 1,868,714,496 B + 索引等 | `python terminal/tools/iq_pack.py --gguf <trunk40> --out <pack> --compat-bf16` |
| `expert-profile-40x256.bin` | 81,944 B | 均匀 40×256 专家画像（`make_profile.py --no-base --n-layer 40 --n-expert 256`）。[tomas123123 仓库](https://huggingface.co/tomas123123/Qwen4-35B-A3B-abliterated-Strata-trunk40-Q8) 托管了逐字节一致的成品，可直接下：[resolve 直链](https://huggingface.co/tomas123123/Qwen4-35B-A3B-abliterated-Strata-trunk40-Q8/resolve/main/expert-profile-40x256.bin)（SHA-256 `2d2b771dcf90d3a9d56b0ebb4180717eade94adbf4392308dfe90782040a292c`，本地已比对验证） |
| `mtp-rt/` | `experts.bin` 855,638,016 B + `dense.bin` 69,106,688 B | `python terminal/tools/qwen4_mtp_rt.py --gguf <shard1> --out mtp-rt --experts native`——直接从 shard 1 文件内的 `blk.40` 打包，**无需下载 MTP 侧挂件** |
| `draft_vocab.bin` | 425,196 B | 随 Strata terminal 安装自带（`terminal/data/draft_vocab.bin`） |

**最省事的路径**：用 Strata 桌面版（Control）直接装 `GSQ-RCO-IQ3_XXS`，上面 4 个生成项（trunk40 / pack / profile / mtp-rt）会在安装时自动完成——官方文档 [docs/QWEN4_35B.md](https://github.com/Niko1221/Strata/blob/main/docs/QWEN4_35B.md) §14 有完整说明。手动路线的全部工具在 Strata 仓库 `terminal/tools/`；另有社区高速分割器 `qwen4_split_fast.py`（[docs/bench-results/2026-12-06-community-qwen4-trunk40-split-2gpu/](https://github.com/Niko1221/Strata/tree/main/docs/bench-results/2026-12-06-community-qwen4-trunk40-split-2gpu)）。

### 其他相关仓库

- 官方基座模型（对照 / 自行量化的底料）：[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- MTP 侧挂件（仅 llama.cpp 路线需要；Strata 路线从文件内 `blk.40` 提取，用不上）：[unsloth `MTP/`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/MTP) 下的 `mtp-Qwen4-35B-A3B-Q8_0.gguf`（2,006,805,984 B）等
- Strata 引擎（第三方软件，本仓库只记录调优过程与数据）：[Niko1221/Strata](https://github.com/Niko1221/Strata) —— 桌面版与 releases；q4_lite CUDA 引擎随首次启动下载，或从 releases 手动取对应版本
- 预生成转换产物参考仓（abliterated Q8 构建，含同配方复现脚本与 SHA256 清单）：[tomas123123/Qwen4-35B-A3B-abliterated-Strata-trunk40-Q8](https://huggingface.co/tomas123123/Qwen4-35B-A3B-abliterated-Strata-trunk40-Q8)

- **个人信息**：所有路径、IP、API key 已泛化为占位符（`<STRATA_ROOT>`、`<MODEL_DIR>`、`<API-KEY>`、`<LAN-IP>`、`<DATA_DIR>`）。

## 许可

笔记与代码：**MIT**（见 LICENSE）。Qwen4 模型与 Strata 引擎各自受其许可约束。