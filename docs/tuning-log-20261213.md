# Qwen4-35B-A3B 新机（i9-13900H / 64GB DDR5-4800 / RTX 4060 Laptop 8GB）调参记录

日期：2026-12-13 21:00–22:10（12-14 整理入长期记忆）

> **12-14 增补**：最终配置已改为 `--pool-workers 5 --pool-affinity p-cores`（worker 全在 P 核、零 SMT 共享，热机 60–70 tok/s，峰值 70.4），详见文末「2026-12-14 增补」章节；下文"最终配置（pool-workers 6）"为 12-13 当时状态。
模型：`qwen4-35b-a3b-gsq-rco-iq3_xxs`（GSQ-RCO IQ3_XXS）＋ MTP，KV int8，引擎 0.1.79（cuda13）
上下文：**200,000**；面板 **8090**；服务 **58080**（原 8080 已弃用，本机开发机 8080 常占用）
API Key：`<API-KEY>`

## 一句话结论

20 tok/s 的根因不是显存也不是上下文，而是 **`--pool-workers 10` 在这颗 6P+8E 的移动 i9 上把 CPU 专家池塞进了 E 核**。
改成 6（只占 P 核）后解码翻 2.5 倍；再配合把显存预留压到 128 MiB、专家缓存上限放到 2800（实际 2500 槽，24.4%），
短对话约 **45–56 tok/s**（峰值 64），200K 冷读约 **46 tok/s**、prefill **1654 tok/s**。

## 最终配置（相对初始的改动）

| 参数 | 初始 | 现在 | 作用 |
|---|---|---|---|
| `--pool-workers` | 10 | **6** | 只占 6 个 P 核，主机线程不再被 E 核拖住 |
| `--vram-reserve-mib` | 384 | **128** | 独立显卡不做显示输出，可让引擎吃满 |
| `--expert-cache` | 1800 | **2800** | 上限放开，实际由显存决定：2059 → 2500 槽 |
| `--conversation-cache-mib` | 28000 | **8000** | 原值触发 Windows 提交限制警告（计划 29.3 GiB / 只剩 19.4 GiB），降下来且对速度无影响 |
| `--max-context` | 262144 | **200000** | 按需求 |
| `--spec` | 2 | 2 | 保持；3/4 实测更慢 |

其余保持：`--kv int8`、`--kv-resident 16384`、`--prefill 4096`、`--pool-tasks 2`、`--adapt-min-gain 1.0`、`parallel 1`、`drafting=mtp`。

## 实测（同一提示词，max_tokens=320，取 logs 的 decode tok/s）

| 配置 | 专家槽 | decode tok/s | 走 PCIe 的专家 |
|---|---:|---:|---:|
| 初始（reserve384 / cache1800 / pool10） | 2059 | 13.5 | 17.4% |
| reserve384 / cache2800 / pool10 | 2272 | 21.3 / 23.5 | 13.7% |
| reserve128 / cache2800 / pool10 | 2500 | 25.3 / 28.5 | 12.4% |
| + `--expert-cache-per-layer` | 2480 | 12.1 / 10.7 | 12.3% |
| + `--kv-grow` | 2500 | 27.4 / 25.5 | 10.8% |
| + `--spec 3` / `--spec 4` | 2500 | 18.3 / 22.2 · 17.5 / 24.4 | — |
| reserve64 | 2556 | 19.8 / 26.5（pool10 时期） | 12.6% |
| **+ `--pool-workers 6`** | 2500 | **58.4 / 64.2** | 11.4% |
| `--pool-workers 5` | 2500 | 55.8 / 61.5 | 12.1% |
| `--pool-workers 7` | 2500 | 51.4 / 59.6 | 11.4% |
| `--pool-workers 8` | 2500 | 32.7 / 36.4 | 13.5% |
| pool6 + `--pcie-frac 0.5` | 2500 | 48.4 / 39.8 | 8.4% |
| pool6 + `--lookup-max-t 5` | 2500 | 47.0 / 47.1 | — |
| pool6 + `--mtp-q4 head` | 2500 | 47.7 / 65.9（噪声） | — |

`--conversation-cache-mib` 8000 / 16000 / 28000 三档各 3 次：45–58 tok/s，**无差异**（保留 8000 只为避开提交限制）。

## 长上下文（`--kv-resident 16384` 不变）

| 场景 | prompt | prefill | decode |
|---|---:|---:|---:|
| 38K（热） | 38,055 | — | 52.8 / 55.7 |
| 89K（冷读） | 88,887 | 1633 | 41.8 |
| **200K（冷读，重启后首请求）** | **197,655** | **1654.3** | **46.1** |
| 200K 段（命中检查点，只补读 83K） | 82,967 + 复用 | 1429 | 55.1 |

对比旧机报告（i7-13700F / 128GB / 桌面 4060）：200K 时 prefill 1453 / decode 49.8。
本机现在 **prefill +14%、decode −8%**，基本追平。

## 已知现象 / 注意

1. **重启后的第一个请求偏慢**（36–45 tok/s），第二请求起回到 45–65。自适应专家层与图捕获需要一次真实请求预热。
2. 引擎会打印 `0 MiB of VRAM free … LOW` 警告。这台机独显不承担显示输出，197K 上下文连跑多次未见换页掉速，可忽略；若哪天接外接屏走独显输出，建议把 `--vram-reserve-mib` 调回 384。
3. `--expert-cache-per-layer` 在本卡上是负优化（12/10 tok/s），不要用。
4. `--kv-grow`、`--pcie-frac`、`--mtp-q4`、`--lookup-max-t 5` 都无收益。
5. 未验证：256K 与 200K 的显存占用相同（KV 靠 `--kv-resident` 放 RAM），需要时可以随时切回 256K 而不掉速。

## 启动与端口（补充，12-13 晚）

- 桌面快捷方式：`<Desktop>\小工具\Qwen4 本地模型.bat`
  - 用隐藏窗口的 `python.exe` 起 `qwen4_panel.py --auto-start`；冷启动 28–32 s 就绪；重复双击只复用已有面板。
  - **不能用 `pythonw.exe` 起面板**：它 spawn 引擎服务时子进程静默退出，面板卡在「启动失败」。
- 端口 8080 → **58080**（面板仍 8090）。已同步：`qwen4_panel.py`（`SERVER_PORT` + 14 处硬编码）、运行配置的 `port`、`bench.py`/`longctx.py` 的 SERVICE。
- 客户端填：Base `http://127.0.0.1:58080/v1`，Key `<API-KEY>`，Model `qwen4-35b-a3b-gsq-rco-iq3_xxs`。
- `/v1/models` 端点存在并返回上述 model id；`connection refused` 只表示服务没在跑。局域网访问需放行 TCP 58080。

## 相关文件

- 配置：`%LOCALAPPDATA%\Strata\install\strata-qwen4-35b-a3b-gsq-rco-iq3_xxs.json`
- 测速脚本：`tools/bench.py`（短上下文）、`tools/longctx.py`（长上下文）
- 原始数据：`data/bench_results.jsonl`；扫描脚本 `sweep1..5.sh`（本地归档，未随仓库发布）
- 个人长期笔记与当日日志（不随仓库发布）

## 2026-12-14 增补：P 核亲和与 worker 数量（pool-workers 6 → 5，新增 pool-affinity p-cores）

验证两问：① CPU 专家池 worker 是否真的全在 P 核？② 开 SMT 能否加速？

### 拓扑实测（tools/core_probe.py：计算循环绑各逻辑核，3 次中位数）

- 逻辑核 0–11 ≈ 0.21 s，12–19 ≈ 0.455 s（慢 2.15 倍）。
- 确认 **0–11 = 6 P 核（SMT 兄弟对 (0,1)(2,3)…(10,11)）；12–19 = 8 E 核**。引擎也能自识别：`hybrid CPU detected (6 P-cores / 12 threads, 8 E-cores)`。
- 旧配置（默认亲和）`--pool-workers 6` 的实际落点：host@0 + workers@2,4,6,8,10,**12** —— 第 6 个 worker 在 E 核 12 上。"全在 P 核"此前并不成立（12-13 的结论是近似正确的：w6 比 w10 好，但并非纯 P 核）。

### A/B 扫描（均加 `--pool-affinity p-cores`；r1=重启后冷发，r2=热发）

| workers | 落点（P 核内） | r1 | r2 |
|---:|---|---:|---:|
| 基线 w6 默认亲和 | 2,4,6,8,10 + **12(E)** + host@0 | 48.7 | 56.1 |
| **5** | 2,4,6,8,10 + host@0（6 线程各占一核，零共享） | 65.2 | **70.4** |
| 6 | +1（与 host 共核 0） | 61.2 | 65.8 |
| 7 | +3 | 62.1 | 65.4 |
| 8 | +5 | 48.5 | 48.4 |
| 9 | +7 | 47.3 | 49.1 |
| 10 | +9 | 51.7 | 30.3（异常值） |
| 11 | +11（6 核全共享） | 56.5 | 65.1 |
| 12 | 11 钉住 + 1 不钉 | **0.91** | — |

4 发复核：w5 均值 65.3（热机 68.1）、w6 均值 63.2（热机 65.2）、基线均值 52.4。

### 结论

1. **最终配置：`--pool-workers 5 --pool-affinity p-cores`**。热机 60–70 tok/s（峰值 70.4），对比基线 45–56（峰值 64）约 +20%。
2. host 线程也参与 drain，w5 = 6 个计算线程各占 1 个 P 物理核；w6 起新 worker 落在 host 的 SMT 兄弟核上 → 同核争抢，变慢。
3. **SMT 无加速**：6 P 核机器上 12 worker（每核 2 个）是灾难（0.91 tok/s）。引擎明确警告 "Two workers on one core share its memory bandwidth and slow each other down"，且第 12 个 worker 不钉核乱跑。
4. 13700F（8P+8E/24T，P 核 8 个）的 `--pool-workers 12 --pool-affinity p-cores` 不能照搬到本机（P 核只有 6 个）。
5. 引擎推荐的 "9 workers" 是通用建议；本机最优 = P 核数 − 1 = 5。`--pool-workers` 留空 + `--pool-affinity auto` 时引擎也会自选 5（等价），此处保留显式值便于复现。
6. 长上下文未用新配置重测（亲和性不改内存布局，预期跟随短上下文结论）。
