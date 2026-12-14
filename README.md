# Qwen4-35B-A3B 本地调优笔记（8GB 显存机器）

在 **8GB 显存** GPU + 混合架构 CPU 的笔记本/台式机上本地运行 **Qwen4-35B-A3B**（MoE）的完整调优记录：A/B 过程、根因分析、踩坑清单（含大量负面结果）。模型权重与引擎二进制**不在本仓库内**（见下文「未包含的内容」）。

> **TL;DR (English)** — Tuning notes for Qwen4-35B-A3B (MoE) on 8GB-VRAM machines. Decode went from **13.5 → 66–70 tok/s** (200K context, MTP speculation) on an 8GB RTX 4060 laptop (i9-13900H, 6P+8E hybrid CPU) through CPU-pool placement and VRAM budgeting alone. Key pitfalls: (1) on hybrid CPUs, `--pool-workers` above the P-core count spills CPU expert workers onto E-cores → 2.5× slowdown; (2) even with the "right" worker count, default affinity still parks one worker on an E-core — `--pool-affinity p-cores` fixes placement; (3) SMT is a trap: 12 workers on 6 P-cores measured **0.91 tok/s** (bandwidth contention; the engine itself warns). Optimal worker count = P-cores − 1, because the host thread also joins the drain. Docs are in Chinese; data files are language-neutral.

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

## 未包含的内容（及获取渠道）

- **模型权重**（GGUF / pack / PLE 表 / mmproj，合计 >25GB）：受模型许可证约束，且 GitHub 有 100MB/文件上限，本仓库不携带。获取：
  - 官方原版：[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
  - GSQ-RCO 量化（本仓库配置所用）：[ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) —— 含 IQ3_XXS 双 shard、`ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`（PLE 表）、`mmproj-Qwen4-35B-A3B-BF16.gguf`（视觉塔）、MTP patch
- **Strata 引擎**（第三方软件，本仓库只记录调优过程与数据）：[Niko1221/Strata](https://github.com/Niko1221/Strata) —— 桌面版与 releases；q4_lite CUDA 引擎随首次启动下载，或从 releases 手动取对应版本
- **个人信息**：所有路径、IP、API key 已泛化为占位符（`<STRATA_ROOT>`、`<MODEL_DIR>`、`<API-KEY>`、`<LAN-IP>`、`<DATA_DIR>`）。

## 许可

笔记与代码：**MIT**（见 LICENSE）。Qwen4 模型与 Strata 引擎各自受其许可约束。