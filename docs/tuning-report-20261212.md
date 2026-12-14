# Qwen4-35B-A3B 本地部署完整调优报告

> **2026-12-14 注**：本报告为旧机（i7-13700F，8P+8E/24T）的历史记录，其中路径已失效。新机（i9-13900H，6P+8E/20T）的调参见 `docs/tuning-log-20261213.md`（含 12-14 增补：`--pool-workers 5 --pool-affinity p-cores`，热机 60–70 tok/s）。注意：旧机的 `--pool-workers 12 --pool-affinity p-cores` 不能照搬到新机（新机只有 6 个 P 核，12 worker 实测 0.91 tok/s）。

> 机器：i7-13700F（8P+8E / 24 线程）+ 128GB DDR4-3333 + RTX 4060 8GB（8188 MiB，约 272 GB/s，PCIe 4.0 x8 约 13 GB/s）
> 系统：Windows 11，普通用户（非管理员）
> 引擎：Strata Engine 0.1.77（CUDA 13），CLI 0.1.75.2
> 报告日期：2026-12-12
> 当前日常：Qwen4-35B-A3B GSQ-RCO IQ3_XXS，**256K 上下文**，MTP 投机采样，服务 8080，面板 8090，局域网 `<LAN-IP>:8080`

---

## 0. 一句话结论

这台 8GB 显存的机器已经把「能跑、能长上下文、能快」三件事压到边界：

- **模型路线**：官方 UD-Q4_K_XL → GSQ-RCO IQ3_XXS（体积更小、精度不降、显存余量更大）。
- **速度路线**：MTP 投机采样是唯一稳定有效的加速（+9%～18%）；DFlash2 在 4060 上只是噪声级收益，未采用。
- **上下文路线**：200K 最快、256K 甜点、320K 可用但显存紧、512K 仅实验；再往上（1M）不建议。
- **控制台**：默认档已改为 256K，切 320K/512K 会自动加 YaRN，切回 256K 及以下自动清除。

---

## 1. 硬件与软件基线

### 1.1 硬件

| 项目 | 规格 | 对推理的影响 |
|---|---|---|
| CPU | i7-13700F，8 P-core + 8 E-core，24 线程 | CPU 专家池需要留一个物理核给主循环；实际用 10 个 worker |
| 内存 | 128GB DDR4-3333 | KV、专家权重、会话快照都靠它；长上下文时是第二显存 |
| GPU | RTX 4060 8GB，8188 MiB | 模型 14GB 权重放不下，只能混合推理 |
| 显存带宽 | 约 272 GB/s | 解码速度的硬天花板 |
| 总线 | PCIe 4.0 x8，约 13 GB/s | 专家换入换出的硬天花板 |
| 功耗墙 | 115W | 长时间满载会降频，测试要注意机器状态漂移 |

### 1.2 软件

- Strata 安装根目录：`%LOCALAPPDATA%\Strata`
- 引擎：`...\components\shapes\q4_lite\engine\0.1.77-windows-x86_64-cuda-cuda13\strata.exe`
- CLI / Python：`...\terminal\0.1.75.2\`
- 模型包：`...\Strata-data\packs\qwen4-35b-a3b-gsq-rco-iq3_xxs`
- 原生权重：`...\Strata-data\downloads\gsq-rco\trunk40-iq3xxs.gguf`
- PLE 表：`...\Strata-data\downloads\gsq-rco\Qwen4-35B-A3B-ngram-Q8_0.gguf`（21.76GB）
- 专家画像：`...\Strata-data\models\qwen4-35b-a3b\expert-profile-40x256.bin`
- MTP 草稿层：`...\Strata-data\models\qwen4-35b-a3b\mtp-rt`
- 视觉塔：`...\Strata-data\downloads\gsq-rco\mmproj-BF16.gguf`（CPU 运行，12 线程）

### 1.3 日常配置（当前）

配置文件：
`%LOCALAPPDATA%\Strata\install\strata-qwen4-35b-a3b-gsq-rco-iq3_xxs.json`

关键参数：

```text
--pack                 ...\packs\qwen4-35b-a3b-gsq-rco-iq3_xxs
--native               ...\downloads\gsq-rco\trunk40-iq3xxs.gguf
--native-dense-gguf    ...\downloads\gsq-rco\trunk40-iq3xxs.gguf
--ple-gguf             ...\downloads\gsq-rco\Qwen4-35B-A3B-ngram-Q8_0.gguf
--expert-profile       ...\models\qwen4-35b-a3b\expert-profile-40x256.bin
--expert-cache         1800
--prefill              4096
--vram-reserve-mib     384
--kv                   int8
--vision
--spec                 2
--mtp                  ...\models\qwen4-35b-a3b\mtp-rt
--mtp-draft-vocab      ...\terminal\0.1.75.2\data\draft_vocab.bin
--kv-resident          16384
--conversation-cache-mib 28000
--pool-workers         10
--pool-tasks           2
--adapt-min-gain       1.0
--max-context          262144
```

其他：`parallel = 1`，不开 `--batch`，`drafting = mtp`，`port = 8080`，面板 8090。

备份：同目录 `strata-qwen4-35b-a3b-gsq-rco-iq3_xxs.json.bak-20261212`（切 MTP 前的原始版本）。

---

## 2. 模型路线：从 UD-Q4_K_XL 到 GSQ-RCO IQ3_XXS

### 2.1 为什么换

UD-Q4_K_XL 约 14.46GB，8GB 卡上常驻专家比例低，CPU/PCIe 搬运压力大；GSQ-RCO IQ3_XXS 把核心权重缩到约 14.03GB，同时用 RCO 把注意力层和输出头保留在较高精度，只压缩路由专家，目标是在同显存下塞进更多专家、减少搬运。

### 2.2 下载与打包踩坑

1. **HF 直连 curl 报 schannel 吊销检查失败**（`CRYPT_E_NO_REVOCATION_CHECK`）。
   - 解决：加 `--ssl-no-revoke`。
2. 直连速度慢且被 reset，只下到 191MB / 790MB。
   - 解决：改用 `hf-mirror.com` 断点续传，最终 790,326,352 字节完整。
3. 模型是 GGUF，但 Strata 需要自己的 pack。
   - 用 `iq_pack` 从 `trunk40-iq3xxs.gguf` 构建 `qwen4-35b-a3b-gsq-rco-iq3_xxs`。
4. 引擎必须支持 IQ3_XXS 的 CUDA kernel。
   - 0.1.77 直接加载成功；日志确认 392 个 canonical tensor 走 native，172 MiB 从 pack 读。
   - 这是当时最大的不确定项：字符串里有 `iq3` 不等于有可用内核，必须实际加载验证。

### 2.3 精度对照

用 AIME25、GPQA-Diamond、LiveCodeBench v6、Terminal-Bench 2.1、DeepSWE 1.1 五项均分：

| 版本 | 平均分 | 相对 BF16 |
|---|---:|---:|
| BF16 原版 | 75.91 | 100% |
| GSQ-RCO IQ3_XXS | 76.08 | 100.2% |

在自己的短问答/代码/工具调用抽查中也没有测出明显差异。结论：**IQ3_XXS 可当无损替代**。

### 2.4 PLE 表

- Q8_0 版 21.76GB，日常在用。
- BF16 版 40.96GB，硬盘占用大；曾在 MTP 草稿接受率偏低时怀疑过 Q8_0 表，但后来 DFlash2 实验表明瓶颈不在表，**BF16 表最终没有替换日常配置**。
- N-gram 表不占显存，按需从 SSD 读。

### 2.5 视觉

- 视觉塔用旧 UD 的 `mmproj-BF16.gguf`，与 GSQ trunk 兼容，实测能读图（桌面截图、终端报错、小字标题裁剪都试过）。
- `vision.gpu = false`，视觉塔在 CPU 上跑 12 线程，约占 467MB 内存，不占显存。
- 图片 token 会占上下文、增加 prefill；大图多图时要注意剩余上下文。

---

## 3. 显存 / KV / 专家缓存：这台机器的核心矛盾

### 3.1 三个池子

1. **模型权重**：14GB 左右，不可能全进 8GB。
2. **KV cache**：按上下文线性增长，int8 约每 100K 1GB 左右（200K 1.97GiB、256K 2.58GiB、320K 3.22GiB、512K 5.16GiB）。
3. **专家缓存**：显存里能放多少路由专家，直接决定 PCIe 搬运量。

### 3.2 `--kv-resident` 的真实含义（重要坑）

`--kv-resident 0` **不是**“KV 全放内存”，而是“KV 全放显存”。

实际用法：

- `--kv-resident 16384`：每个 QSA 层只在显存保留 16,384 个 cell，整份 K/V 放 pinned RAM，超出部分流式读回。
- 这是 8GB 卡能跑 256K/320K 的关键。
- 显存里那 16K cell 约占 0.17GiB。

### 3.3 KV 精度选择

| 格式 | 200K pinned | 特点 | 结论 |
|---|---:|---|---|
| fp16 | 约 3.9GiB | 最准、最占内存 | 不用 |
| int8 | 1.97GiB | 精度/体积均衡 | **日常用** |
| k8v4 | 1.99GiB（256K） | K 精确、V 旋转 4bit | 实测更慢，不用 |
| q4_0 | 更小 | 预填和质量更差 | 不用 |
| fp8 | 与 int8 同字节 | CUDA 已测 | 未采用 |

256K 下 k8v4 实测：prefill 1295.2、decode 48.1，对比 int8 的 1432.8 / 55.6，**省 0.59GiB 但慢 9.6% / 13.5%**，召回相同，不划算。

### 3.4 专家缓存：请求值 ≠ 实际槽位

这是最容易误解的地方：

- `--expert-cache 1800` 只是上限。
- 实际槽位由引擎按当前上下文、KV 占用、预留显存重算。
- 200K 时实际约 2059 槽（2.27GiB）；320K 时也是 2059 槽但空闲只剩约 100MiB；512K 时降到 1839 槽。
- 在 8GB 卡上把请求值从 1800 加到 2000/2400，**实际槽位不会增加**，因为瓶颈是可用显存，不是请求数。

### 3.5 `--vram-reserve-mib` 的边界

旧 UD 320K 下做过完整扫描：

| reserve | 实际槽位 | 引擎空闲 | 结果 |
|---:|---:|---:|---|
| 384（默认） | 1,404 | 92MiB | 稳定基线 |
| 256 | 1,469 | 25MiB | 多 65 槽，decode 34.9，不升 |
| 192 | 1,501 | 0MiB | 引擎报 LOW，风险高 |
| 128 | 1,533 | 0MiB | 风险更高 |
| 0 | 1,597 | 0MiB | 最激进，仍不提速 |

结论：**384 是安全底线**。多出来的 1GB 系统口径空闲不等于专家缓存能全吃，CUDA 上下文、桌面/浏览器、vision、prompt 路径都要留。

### 3.6 Windows 的“低于 1GB 空闲就搬显存”

引擎日志原话：低于 1024MiB 时 Windows 可以把 GPU 内存搬到系统 RAM，decode 会掉到每秒几个 token。

这正是之前“速度突然只剩个位数、有时 20 token/s”的直接原因：不是模型坏了，是显存太满被系统换页。后来把配置稳定在 256K/320K 的安全余量后不再出现。

---

## 4. 速度调优全过程

### 4.1 基线

UD-Q4_K_XL、200K、无明显投机采样时：

- 16K：54.7 / 57.6 tok/s
- 48K：57.1
- 100K：54.9
- 中文短对话：59.5

### 4.2 参数大扫（UD 时期）

扫过：`expert-cache auto/1600/2000/2400/2800`、`vram-reserve 384/512/640/256/192/128/0`、`prefill 2048/4096`、`kv-resident 8192/16384/32768`、`pool-workers 10/12`、`pool-tasks 2/4`、`spec 1/2/3`、并发 1/2。

有效结论只有三条：

1. **prefill 4096 比 2048 好**。
2. **并发固定 1**：双槽虽然真并行，但专家槽从 1,426 降到 744，两路总耗时反而多 2.65 倍。
3. **其他参数基本在噪声内**，或者只改变槽位数字、不改变速度。

### 4.3 并发实测

300K 配置、两路各 8K prompt、128 tokens：

| 配置 | 实际 serving | 专家槽 | 两路总耗时 | 聚合 tok/s |
|---|---:|---:|---:|---:|
| c=1 | 1 | 1,426 | 17.51s | 14.28 |
| c=2 | 2 | 744 | 46.45s | 5.51 |

结论：`parallel=1`，不加 `--batch`。

---

## 5. MTP 投机采样：唯一稳定有效的加速

### 5.1 接入

日常配置加入：

```text
--spec 2
--mtp ...\models\qwen4-35b-a3b\mtp-rt
--mtp-draft-vocab ...\terminal\0.1.75.2\data\draft_vocab.bin
```

`drafting = mtp`，`mtp = true`。

### 5.2 收益（同机同时段对照）

| 场景 | 无 MTP | 有 MTP | 提升 |
|---|---:|---:|---:|
| 16K | 54.7 / 57.6 | 64.6 / 66.0 | +13%～18% |
| 48K | 57.1 | 62.3 | +9% |
| 100K | 54.9 | 61.3 | +12% |
| 中文短对话 | 59.5 | 68.5 | +15% |

MTP 草稿层占 928MiB 显存，加载后空闲约 448MiB。

### 5.3 参数扫描（结论：现有配置就是甜点）

| 变体 | 16K 结果 | 判断 |
|---|---|---|
| spec 2（基线） | 64.6 / 66.0 | **保留** |
| spec 3 | 61.6 / 69.7 | 更差，且更吃显存 |
| spec 4 | 55.7 / 62.4 | 明显更差 |
| spec 6 | 39.4 / 43.0 | 崩 |
| `--mtp-max-t 1` | 51.9～56.0 | 等于关 MTP |
| `--mtp-q4 proj/all` | 66～74 | 不省显存，风险高，噪声 |
| `--mtp-hnorm stream` | 64.0 / 67.9 / 70.9 | 无稳定收益，多吃 240MiB |
| cache 1900 / 1950 | 61～66 | free 73 / 12MiB，无收益 |
| suffix5 | 100K 对照 66.6 / 69.6 | 噪声 |
| `--lookup-chain 2` | 100K 对照 66.0 / 70.4 | 噪声 |
| `--spec-min-p 0.6` | 100K 对照 64.1 / 71.7 | 噪声 |

关键教训：

- spec 窗口越大越吃显存，8GB 卡上 spec 2 是极限。
- `--mtp-max-t 1` 会把草稿数压到 0/0，看起来“稳定”，其实是关掉加速。
- 16K 单次数字很容易骗人，必须做 100K 对照复测。

### 5.4 空回复坑

早期出现过 `</think>` 之后紧跟代码块时正文被吞、返回空回复。原因是 reasoning 耗尽 `max_tokens`。

处理：在请求里或 `strata-<model>.json` 里设置 `reasoning_budget_tokens`，给正文留余量。

---

## 6. DFlash2：从“看着很美”到“实测持平”

### 6.1 官方门禁

`strata drafting plan --config <cfg> --mode dflash2` 返回：

> DFlash2 is for Qwen3.8-Flash-Next only

但社区有 Qwen4 的 drafter：`RadixArk/Qwen4-35B-A3B-Dflash2`（BF16，395M）。

配置里 `dflash_config.target_layer_ids = [19,23,27,31,35]`、mask_token 248077、selector_rank 256 / top_k 16、vocab 248320。

### 6.2 下载与打包

1. HF 直连同样遇到 schannel 吊销失败；加 `--ssl-no-revoke` 后仍慢且断。
2. 改用 `hf-mirror.com` 断点续传，最终 790,326,352 字节。
3. 打包：

```text
dflash2_pack.py model.safetensors config.json qwen4-dflash2-q4.pack --q4_0 --q4_0-selector
```

结果：81 tensors / 222.7MB，5 秒完成。

### 6.3 最大的坑：配置参数被 server 剥掉

第一版把 `--draft dflash2 ...` 直接写进 config 的 `args`，结果 server 的 `drafting.apply()` 会把这些参数剥掉，引擎实际只带 `--spec 6` 启动，日志只有 suffix 草稿（5/12），测出来 53～59，是**假 DFlash2**。

正确写法：

```json
{
  "drafting": "dflash2",
  "mtp": false,
  "dflash2": {
    "pack": "H:\\download\\dflash2_test\\qwen4-dflash2-q4.pack",
    "family": "qwen4",
    "tap": "block-input"
  }
}
```

由 server 自动拼：

```text
--draft dflash2 --draft-model <pack> --draft-fallback none
--mtp-draft-vocab ... --spec 6 --draft-conf <C> --draft-tap block-input
```

真正挂上的日志特征：

- `drafting: DFlash2 alone`
- `draft vocabulary: draft_vocab.bin (the default)`
- `strata dflash2: 106299-token draft head (170.3 MiB), drafter 399 MiB of VRAM (Q4_0 weights)`
- `selector codebooks: Q4_0 rows`

### 6.4 参数扫描

16K、256 token、每组重新加载：

| 配置 | decode 三次 | 备注 |
|---|---|---|
| spec 6 / conf 0.8 / cache 1800 | 64.8 / 68.5 / 69.3 | 接受率 81–88% |
| cache 2200 | 66.3 / 78.7 / 75.4 | 2515 槽 |
| cache 2300 | 67.9 / 76.9 / 77.1 | 2629 槽 |
| spec 8 / conf 0.8 | 68.6 / 73.0 / 78.0 | 更长窗口 |
| conf 0.35 / spec 6 | 71.9 / 80.1 / 83.6 | 接受 58% |
| conf 0.2 | 64.6 / 76.9 / 77.3 | 草稿过多，接受 42% |
| **conf 0.35 / spec 8 / cache 2300** | **75.9 / 81.6 / 86.2** | 当时最佳 |

当时以为大胜。长文/中文：

- 100K：66.7 / 72.4
- 中文：72.1 / 76.0

### 6.5 机器状态漂移：早期“大胜”是假的

同一晚后段重跑 MTP 对照，MTP 16K 变成 72.7 / 79.1 / 75.9，而之前是 64.6 / 66.0。说明机器在会话后段自己变快了（GPU 时钟/后台任务/热状态）。

改用**交替 A/B**（MTP → DF2 → MTP → DF2，同协议）：

| 16K | 冷启 run1 | 预热后 |
|---|---:|---:|
| MTP | 66.2 / 69.6 | 73.5 / 71.1 |
| DFlash2 best | 66.0 / 63.1 | 75.0 / 74.3 |

100K：DF2 66.7 / 72.4，MTP 65.3 / 74.8，基本打平。

结论：

- DFlash2 在 4060 上只快 2～3 tok/s，**噪声边缘**。
- 草稿接受率 54–57%，低于 MTP 的 74–80%；窗口 8 的验证成本抵消了草稿量。
- 好处只是 drafter 399MiB（MTP 928MiB），能多开专家槽，但没变成速度。
- **不切换日常，保留 MTP。**

DFlash2 资产留在 `<DATA_DIR>\dflash2_test\`，可随时复测。

---

## 7. 长上下文可行性与调参（2026-12-12 复测）

### 7.1 测试方法

- 每条 prompt 由重复 filler 记录 + 三个秘密代码词组成，代码词埋在 25% / 50% / 75% 深度。
- 结尾要求按顺序复述三个代码词，检查召回。
- 记录实际 prompt token、prefill tok/s、decode tok/s（28 token 短回答）。
- 每档单独起引擎，避免上下文缓存污染。

### 7.2 结果

| 档位 | 配置 | 实际 prompt | prefill | decode（短答） | 召回 | KV pinned | 专家槽 | 空闲显存 |
|---|---|---:|---:|---:|---|---:|---:|---:|
| 200K 对照 | int8 / 16384 / 1800 | 196,292 | 1453.7 | 49.8 | 3/3 | 1.97GiB | 2059 | 227MiB |
| 256K 基线 | 同上 | 247,801 | 1432.8 | 55.6 | 3/3 | 2.58GiB | 2059 | 214MiB |
| 256K · k8v4 | KV 换 k8v4 | 247,801 | 1295.2 | 48.1 | 3/3 | 1.99GiB | 2059 | 245MiB |
| 256K · resident 24576 | 其余同上 | 247,801 | 1418.4 | 54.9 | 3/3 | 2.58GiB | 2059 | 147MiB |
| 320K 无 rope | int8 / 16384 / 1800 | 312,192 | 1368.0 | 53.5 | 3/3 | 3.22GiB | 2059 | 98MiB |
| 320K YaRN 1.25 | 同上 | 312,192 | 1364.3 | 52.0 | 3/3 | 3.22GiB | 2059 | 107MiB |
| 512K YaRN 2.0 | 同上 | 500,406 | 见下注 | 51.1 | 3/3 | 5.16GiB | 1839 | 43MiB（请求中 0） |

512K 说明：

- 第一次冷读 500K prompt 在 401,408 token 处被客户端超时取消（日志 `cancel=True`），此时已读到约 995.4 tok/s。
- 改用 detached 进程重发，命中了 401K 的会话检查点，只补读剩余约 99K，`prefill 770.6` 是剩余段的速度，不是完整冷读速度。
- 第二次请求命中检查点，decode 59.5 tok/s（28 token），召回 3/3。

### 7.3 调参结论

1. **KV 精度保持 int8**：k8v4 省内存但更慢；q4_0 旧数据更差。
2. **`--kv-resident` 保持 16384**：加到 24576 没有解码增益，空闲显存从 214MiB 掉到 147MiB。
3. **256K 及以下不开 rope**：模型原生训练上下文就是 262,144。
4. **320K 用 YaRN 1.25，512K 用 YaRN 2.0**：速度与不开基本持平，但位置外推更稳。引擎启动日志会警告“past the model's trained context of 262144”。
5. **专家缓存 1800 / 预留 384 不动**：8GB 卡上加大请求值不加槽，降低预留只报 LOW。

### 7.4 各档判定

- **200K**：速度优先，prefill 约 1454，余量充足。
- **256K**：甜点，比 200K 多 28% 上下文，prefill 只慢 1.4%，空闲 214MiB。**当前默认**。
- **320K**：可用长文档，prefill 约 1368，但空闲只剩约 100MiB，请求期偏紧；必须配 YaRN。
- **512K**：实验边界。能跑完、召回 3/3，但启动只剩 43MiB、请求期 0MiB、专家槽 1839、冷读约 995 tok/s（读 50 万 token 要 8 分钟以上）。只适合偶尔塞超长文本。
- **1M**：旧数据 639 槽、0MiB 空闲，不建议。

### 7.5 召回率说明

合成代码词 needle 的难度偏低，3/3 只证明“能找到埋点”，不等于真实长文档的细节记忆。真实场景建议再用长文人工抽查。

---

## 8. 控制台与启动链路

### 8.1 结构

- 面板：`<DATA_DIR>\qwen4_panel.py`，监听 `127.0.0.1:8090`。
- 启动：`<DESKTOP_DIR>\start_qwen4.bat`，用 `C:\Python313\pythonw.exe` 起面板，`--auto-start` 自动拉模型。
- 服务：`127.0.0.1:8080`，局域网 `http://<LAN-IP>:8080/v1`，Key `<API-KEY>`。
- 已运行面板时，再次双击 bat 不会起第二个面板，只会确保模型运行并打开浏览器。

### 8.2 上下文档位

当前档位：

| 档位 | max-context | note |
|---|---:|---|
| 128K | 131072 | 最快，短对话 |
| 200K | 200000 | 速度优先 |
| **256K** | **262144** | **均衡，日常首选（默认）** |
| 320K | 327680 | 长文优先，需 YaRN，显存偏紧 |
| 512K | 524288 | 实验档，需 YaRN，仅临时用 |

切换逻辑：

- 只改 `--max-context`，然后重启服务；失败自动回滚旧配置。
- 成功写入 `panel_context.json`，下次启动沿用。
- 本次新增：**超过 256K 自动加 `--rope-scaling yarn --rope-scale <max_context/262144>`，切回 256K 及以下自动删除 rope 参数**。
- 已实测：切 320K 写入 `yarn / 1.25`，引擎日志确认；切回 256K 后 rope 参数清空。

### 8.3 面板默认档的坑

之前面板常量默认是 320K，但实际日常配置是 200K，出现“默认档”和运行档不一致。面板启动时会用实际 health 的 `max_context` 反写配置和记忆，避免打架。

本次已把 `CONTEXT_DEFAULT` 改为 262144，并同步记忆文件，面板与配置一致。

---

## 9. 踩坑清单（按类别）

### 9.1 模型与下载

1. HF 直连 schannel 吊销失败 → `--ssl-no-revoke`。
2. 直连慢/断 → `hf-mirror.com` 断点续传。
3. GGUF 不能直接给 Strata → 必须 `iq_pack` 构建 pack。
4. 引擎是否有低比特 CUDA kernel，必须实际加载验证，不能看字符串。
5. 视觉 mmproj 要用兼容的 trunk 版本，旧 UD 的 mmproj 可复用于 GSQ。

### 9.2 KV 与显存

6. `--kv-resident 0` 是全放显存，不是全放内存。
7. `--expert-cache` 是请求上限，不是实际槽位。
8. 系统口径“还有 1GB”不等于引擎能用 1GB。
9. `--vram-reserve-mib` 低于 384 会报 LOW，速度不升。
10. Windows 空闲显存低于 1GB 会把 GPU 内存搬回 RAM，decode 掉到个位数。
11. 上下文越长，KV pinned RAM 越大，专家槽越少；这是此消彼长。
12. conversation cache 28GB 预算：320K 每快照约 3.2GB，4 个约 12.9GB 没问题；1M 会爆预算。

### 9.3 上下文

13. 300K exact 配置下，299,979 token prompt 只剩 13 token，服务返回 400（至少留 1,024 token 回答）→ 直接选 320K。
14. 超过 262,144 必须开 YaRN，否则位置外推失稳。
15. 512K 首次测试被客户端超时取消，不是引擎崩；长请求要用 detached 进程。
16. 512K 启动空闲 43MiB、请求期 0MiB，长解码有掉速风险，不能当日常。
17. 合成 needle 召回难度低，不能代表真实长文。

### 9.4 MTP / 投机采样

18. spec 窗口不是越大越好；8GB 卡 spec 2 是甜点。
19. `--mtp-max-t 1` 等于关 MTP。
20. `--mtp-q4` 不省显存。
21. cache 1900/1950 无收益，free 低于 100MiB 风险高。
22. suffix5 / lookup-chain2 / spec-min-p 0.6 在 100K 对照里都是噪声。
23. 16K 单次数字会骗人，必须同机同时段对照。
24. reasoning 耗尽 max_tokens 会导致空回复，要设 `reasoning_budget_tokens`。

### 9.5 DFlash2

25. 官方门禁只支持 Qwen3.8-Flash-Next，Qwen4 要自定义 pack 绕过。
26. `--draft` 不能写在 config 的 `args`，会被 server 剥离；要用顶层 `drafting` + `dflash2` 对象。
27. `--draft-tap block-input` 必需（Qwen4 checkpoint 读 layer input）。
28. `--draft-fallback none` 时 DFlash2 起不来就是错误，不会自动回 MTP。
29. 机器状态漂移会让早期 A/B 结论完全失真，必须交替跑。
30. DFlash2 接受率低于 MTP，窗口 8 的验证成本抵消草稿收益。

### 9.6 控制台

31. 只改 `--max-context` 不带 rope，320K/512K 会缺 YaRN。
32. 切回 256K 必须清掉旧 rope 参数，否则会对正常位置做不必要的压缩。
33. 面板默认常量、运行配置、记忆文件三处要一致，否则会出现“显示默认 320K、实际跑 200K”。

---

## 10. 最终推荐

### 10.1 日常（当前）

```text
模型      Qwen4-35B-A3B GSQ-RCO IQ3_XXS
上下文    256K（262,144）
KV        int8，resident 16384
专家缓存  1800（实际约 2059 槽）
预留显存  384MiB
投机采样  MTP，spec 2
视觉      开（CPU 塔）
并发      1
服务      8080，面板 8090
```

### 10.2 按场景

| 场景 | 档位 | rope | 说明 |
|---|---|---|---|
| 短对话、最快 | 128K / 200K | 无 | 余量最大 |
| 日常长资料 | **256K** | 无 | 甜点 |
| 长文档 | 320K | YaRN 1.25 | 显存偏紧，注意别开大图 |
| 偶尔超长文本 | 512K | YaRN 2.0 | 实验，别挂日常 |
| 1M | 不建议 | — | 专家槽太少 |

### 10.3 关键文件

| 文件 | 用途 |
|---|---|
| `...\install\strata-qwen4-35b-a3b-gsq-rco-iq3_xxs.json` | 日常配置 |
| `...\install\strata-qwen4-35b-a3b-gsq-rco-iq3_xxs.json.bak-20261212` | 切 MTP 前备份 |
| `<DATA_DIR>\qwen4_panel.py` | 控制台 |
| `<DATA_DIR>\scoop_qwen4_official\panel_context.json` | 上次档位记忆 |
| `<DESKTOP_DIR>\start_qwen4.bat` | 一键启动 |
| `<DATA_DIR>\mtp_test\mtp_ab_20261212.md` | MTP/DFlash2 测试记录 |
| `<DATA_DIR>\mtp_test\qwen4_longctx_20261212.md` | 长上下文测试记录 |
| `<DATA_DIR>\qwen4_context_tiers.md` | 早期 UD 上下文档位记录 |
| `<DATA_DIR>\qwen4_320k_tuning.md` | 早期 UD 调优记录 |
| `<DATA_DIR>\qwen4_4060_best_config_20261210.md` | UD 时期最佳配置 |
| `<DATA_DIR>\dflash2_test\qwen4-dflash2-q4.pack` | DFlash2 Q4_0 pack |
| `<DATA_DIR>\dflash2_test\model.safetensors` | DFlash2 原始 BF16 权重 |

---

## 11. 尚未做 / 风险

1. **512K 没有做 256 token 持续解码压测**：28 token 短答看不出 0MiB 空闲下的长时间掉速。
2. **DFlash2 的 conf 0.5 / spec 6 组合未试全**：按现有数据期望值很低，未继续。
3. **BF16 PLE 表（40.96GB）未替换日常**：MTP 接受率问题最后归因于机器状态与 draft 策略，不是表；如后续想再试可单独 A/B。
4. **`--mtp-q4`、`--draft-cap`、`--draft-tap output` 未系统测**：前者不省显存，后两者与当前路线不匹配。
5. **非官方 DFlash2 pack 的长期兼容性**：升级引擎或换模型后要重新确认。
6. **合成召回测试难度偏低**：真实长文档细节记忆需要人工抽查。
7. **Windows 显存换页风险**：任何把空闲压到 0MiB 的配置都不应作为日常。
8. **机器状态漂移**：所有速度结论必须在同机同时段对照，跨时段数字不可直接比较。

---

## 12. 时间线

| 日期 | 事件 |
|---|---|
| 2026-12-07 | 开始用 Strata 部署 Qwen4-35B-A3B |
| 2026-12-08 | 完成 200K–320K 档位、KV 内存模式、并发 1 测试；默认 320K |
| 2026-12-10 | UD-Q4_K_XL 参数大扫，确定 prefill 4096、expert-cache 1600、reserve 384 |
| 2026-12-11 | 切换 GSQ-RCO IQ3_XXS；下载/打包/内核验证/精度对照；切换控制台默认模型 |
| 2026-12-12 上午 | MTP 接入与参数扫描；DFlash2 下载、打包、调参、交替 A/B |
| 2026-12-12 下午 | 长上下文 200K/256K/320K/512K 复测与调参；控制台默认改 256K、自动 YaRN |

---

## 附录 A：日常配置完整 JSON

```json
{
  "exe": "<STRATA_ROOT>\\components\\shapes\\q4_lite\\engine\\0.1.77-windows-x86_64-cuda-cuda13\\strata.exe",
  "args": [
    "--pack",
    "<STRATA_ROOT>\\Strata-data\\packs\\qwen4-35b-a3b-gsq-rco-iq3_xxs",
    "--native",
    "<STRATA_ROOT>\\Strata-data\\downloads\\gsq-rco\\trunk40-iq3xxs.gguf",
    "--native-dense-gguf",
    "<STRATA_ROOT>\\Strata-data\\downloads\\gsq-rco\\trunk40-iq3xxs.gguf",
    "--ple-gguf",
    "<STRATA_ROOT>\\Strata-data\\downloads\\gsq-rco\\Qwen4-35B-A3B-ngram-Q8_0.gguf",
    "--expert-profile",
    "<STRATA_ROOT>\\Strata-data\\models\\qwen4-35b-a3b\\expert-profile-40x256.bin",
    "--expert-cache",
    "1800",
    "--prefill",
    "4096",
    "--vram-reserve-mib",
    "384",
    "--kv",
    "int8",
    "--vision",
    "--spec",
    "2",
    "--mtp",
    "<STRATA_ROOT>\\Strata-data\\models\\qwen4-35b-a3b\\mtp-rt",
    "--mtp-draft-vocab",
    "<STRATA_ROOT>\\terminal\\0.1.75.2\\data\\draft_vocab.bin",
    "--kv-resident",
    "16384",
    "--conversation-cache-mib",
    "28000",
    "--pool-workers",
    "10",
    "--adapt-min-gain",
    "1.0",
    "--pool-tasks",
    "2",
    "--max-context",
    "262144"
  ],
  "cwd": "<STRATA_ROOT>\\terminal\\0.1.75.2",
  "tokenizer": "<STRATA_ROOT>\\Strata-data\\packs\\qwen4-35b-a3b-gsq-rco-iq3_xxs\\tokenizer",
  "model_name": "qwen4-35b-a3b-gsq-rco-iq3_xxs",
  "arch": "qwen4exp_q4_lite",
  "log": "<STRATA_ROOT>\\install\\strata-qwen4-35b-a3b-gsq-rco-iq3_xxs.log",
  "lib_dirs": [],
  "port": 8080,
  "drafting": "mtp",
  "effort": "high",
  "thinking": "on",
  "ui_thinking_written": "on",
  "gpu": 0,
  "gpus_asked": true,
  "shape_title": "Qwen Qwen4-35B-A3B (GSQ-RCO IQ3_XXS)",
  "state_epoch": 1,
  "mtp": true,
  "parallel": 1,
  "vision": {
    "exe": "<STRATA_ROOT>\\components\\shapes\\q4_lite\\engine\\0.1.77-windows-x86_64-cuda-cuda13\\strata-vision.exe",
    "mmproj": "<STRATA_ROOT>\\Strata-data\\downloads\\gsq-rco\\mmproj-BF16.gguf",
    "model": "<STRATA_ROOT>\\Strata-data\\downloads\\gsq-rco\\trunk40-iq3xxs.gguf",
    "gpu": false,
    "max_tokens": 300,
    "threads": 12
  },
  "args_written": [
    "--pack",
    "<STRATA_ROOT>\\Strata-data\\packs\\qwen4-35b-a3b-gsq-rco-iq3_xxs",
    "--native",
    "<STRATA_ROOT>\\Strata-data\\downloads\\gsq-rco\\trunk40-iq3xxs.gguf",
    "--native-dense-gguf",
    "<STRATA_ROOT>\\Strata-data\\downloads\\gsq-rco\\trunk40-iq3xxs.gguf",
    "--ple-gguf",
    "<STRATA_ROOT>\\Strata-data\\downloads\\gsq-rco\\Qwen4-35B-A3B-ngram-Q8_0.gguf",
    "--expert-profile",
    "<STRATA_ROOT>\\Strata-data\\models\\qwen4-35b-a3b\\expert-profile-40x256.bin",
    "--expert-cache",
    "1800",
    "--prefill",
    "4096",
    "--vram-reserve-mib",
    "384",
    "--kv",
    "int8",
    "--vision",
    "--spec",
    "2",
    "--mtp",
    "<STRATA_ROOT>\\Strata-data\\models\\qwen4-35b-a3b\\mtp-rt",
    "--mtp-draft-vocab",
    "<STRATA_ROOT>\\terminal\\0.1.75.2\\data\\draft_vocab.bin",
    "--kv-resident",
    "16384",
    "--conversation-cache-mib",
    "28000",
    "--pool-workers",
    "10",
    "--adapt-min-gain",
    "1.0",
    "--pool-tasks",
    "2",
    "--max-context",
    "262144"
  ]
}

```

