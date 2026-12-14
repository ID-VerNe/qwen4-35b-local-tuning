#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""长上下文压测：灌一个约 N 万 token 的文档，读一遍再生成，看 prefill / decode 是否掉速。"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request

SERVICE = os.environ.get("STRATA_SERVICE", "http://127.0.0.1:58080")
KEY = os.environ.get("STRATA_API_KEY", "")  # 本地服务的 API key
MODEL = "qwen4-35b-a3b-gsq-rco-iq3_xxs"

FILLER = (
    "第七码头区的仓储调度记录显示，第九号料仓在当季度的周转率较去年同期上升了约两成，"
    "主要原因是下游装配线把安全库存从三周压缩到十一天，导致短周期补货频次翻倍。"
    "调度员在交接班备注里提到，夜班叉车司机的换班时点与货车到达窗口错开了四十分钟，"
    "这段时间的月台占用率一度超过百分之九十五，于是临时启用了西侧备用月台。"
    "仓储管理系统在生成月度报表时会把上述调整标记为异常事件，但不会自动归因，"
    "需要计划员手工核对承运商的到货签收单与系统入库时间戳之间的差值。"
)


def build_prompt(seed: int, blocks: int) -> str:
    parts = []
    for i in range(blocks):
        v = (seed * 7919 + i * 104729) % 9973
        parts.append(f"[记录 {i:04d} · 批次 B{v:04d}]\n{FILLER}")
    parts.append("\n\n请阅读以上全部记录，总结：周转率变化的三个主要原因，以及它们分别对应哪些调度动作。"
                 "要求分点作答，每点不超过两句话。")
    return "\n".join(parts)


def run(blocks: int, max_tokens: int) -> dict:
    prompt = build_prompt(11, blocks)
    payload = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens}
    req = urllib.request.Request(f"{SERVICE}/v1/chat/completions",
                                 data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                                 headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    t0 = time.time()
    d = json.load(urllib.request.urlopen(req, timeout=1800))
    wall = time.time() - t0
    t = d.get("timings") or {}
    return {"blocks": blocks, "wall_s": round(wall, 1),
            "prompt_n": t.get("prompt_n"), "prompt_ms": t.get("prompt_ms"),
            "prefill_tps": round(t["prompt_n"] / (t["prompt_ms"] / 1000), 1) if t.get("prompt_ms") else None,
            "predicted_n": t.get("predicted_n"),
            "decode_tps": round(t["predicted_n"] / (t["predicted_ms"] / 1000), 2) if t.get("predicted_ms") else None}


if __name__ == "__main__":
    blocks = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    max_tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 320
    print(json.dumps(run(blocks, max_tokens), ensure_ascii=False))
