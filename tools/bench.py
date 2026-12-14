#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Qwen4 参数 A/B：改配置 -> 重启服务 -> 跑固定基准 -> 记一行结果。

用法：
    python bench.py --label "baseline"                     # 不改配置，只测
    python bench.py --label "cc8g" --set conversation-cache-mib=8000
    python bench.py --label "grow" --args-add "--kv-grow"
    python bench.py --label "pw6" --args-drop "--pool-workers" --args-add "--pool-workers 6"
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

LOCALAPPDATA = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
CFG = LOCALAPPDATA / "Strata" / "install" / "strata-qwen4-35b-a3b-gsq-rco-iq3_xxs.json"
LOG = LOCALAPPDATA / "Strata" / "install" / "strata-qwen4-35b-a3b-gsq-rco-iq3_xxs.log"
PANEL = "http://127.0.0.1:8090"
SERVICE = "http://127.0.0.1:58080"
KEY = os.environ.get("STRATA_API_KEY", "")  # 本地服务的 API key，或在此直接填写
RESULTS = Path(__file__).resolve().parent.parent / "data" / "bench_results.jsonl"

PROMPT = "请用大约四百字说明：为什么天空是蓝色的？解释瑞利散射、波长与散射强度的关系，并举两个日常现象。"


def http(url: str, data: dict | None = None, headers: dict | None = None, timeout: float = 30) -> dict:
    body = json.dumps(data, ensure_ascii=False).encode("utf-8") if data is not None else None
    req = urllib.request.Request(url, data=body, method="POST" if data is not None else "GET")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    if body is not None:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def set_values(pairs: list[str]) -> None:
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    for pair in pairs:
        key, _, raw = pair.partition("=")
        try:
            val = json.loads(raw)
        except json.JSONDecodeError:
            val = raw
        cfg[key] = val
        print(f"[cfg] {key} = {val!r}")
    CFG.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def drop_flags(flags: list[str]) -> None:
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    for flag in flags:
        args = [str(x) for x in cfg.get("args") or []]
        out, i = [], 0
        while i < len(args):
            if args[i] == flag:
                i += 2 if i + 1 < len(args) and not args[i + 1].startswith("--") else 1
                continue
            out.append(args[i])
            i += 1
        cfg["args"] = out
        cfg["args_written"] = list(out)
        print(f"[cfg] drop {flag} -> {len(args) - len(out)} token(s)")
    CFG.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def add_flags(specs: list[str]) -> None:
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    args = [str(x) for x in cfg.get("args") or []]
    for spec in specs:
        parts = spec.split()
        args += parts
        print(f"[cfg] add {spec}")
    cfg["args"] = args
    cfg["args_written"] = list(args)
    CFG.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def wait_ready(timeout: float = 240) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            st = http(f"{PANEL}/api/status")
        except Exception:
            time.sleep(2)
            continue
        if st.get("state") == "ready":
            return st
        if st.get("state") == "stopped" and st.get("error"):
            raise SystemExit(f"服务起不来：{st.get('error')}")
        time.sleep(3)
    raise SystemExit("等待就绪超时")


def log_tail(n: int = 400) -> str:
    try:
        return "\n".join(LOG.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
    except Exception:
        return ""


def start_from_scratch() -> None:
    try:
        http(f"{PANEL}/api/stop", {}, timeout=60)
    except Exception:
        pass
    time.sleep(2)
    http(f"{PANEL}/api/start", {}, headers={"X-Qwen4-Action": "manual"}, timeout=60)


def bench_once(max_tokens: int = 320) -> dict:
    payload = {"model": "qwen4-35b-a3b-gsq-rco-iq3_xxs",
               "messages": [{"role": "user", "content": PROMPT}],
               "max_tokens": max_tokens}
    t0 = time.time()
    d = http(f"{SERVICE}/v1/chat/completions", payload,
             headers={"Authorization": f"Bearer {KEY}"}, timeout=600)
    wall = time.time() - t0
    t = d.get("timings") or {}
    out = {
        "wall_s": round(wall, 2),
        "prompt_n": t.get("prompt_n"),
        "prompt_ms": t.get("prompt_ms"),
        "predicted_n": t.get("predicted_n"),
        "predicted_ms": t.get("predicted_ms"),
        "decode_tps": round(t["predicted_n"] / (t["predicted_ms"] / 1000), 2) if t.get("predicted_ms") else None,
        "prefill_tps": round(t["prompt_n"] / (t["prompt_ms"] / 1000), 1) if t.get("prompt_ms") else None,
    }
    return out


def facts_from_log() -> dict:
    text = log_tail()
    facts = {}
    for line in text.splitlines():
        if "mid-coverage expert cache" in line and "slots" in line:
            facts["slots_line"] = line.split("expert cache")[-1].strip()
        if "MiB of VRAM free with everything loaded" in line:
            facts["vram_free"] = line.split("strata serve: ")[-1].strip()
        if "decode expert cache hit rate" in line:
            facts["hit"] = line.split("hit rate: ")[-1].strip()
        if "MiB of the card's memory are free at the start of this request" in line:
            facts["free_at_request"] = line.split("strata serve: ")[-1].split(" MiB")[0] + " MiB"
        if "PCIe share:" in line and "pcie_frac" in line:
            facts["pcie_frac"] = line.split("-> ")[-1].split(" (was")[0].strip()
    return facts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--args-add", action="append", default=[])
    ap.add_argument("--args-drop", action="append", default=[])
    ap.add_argument("--no-restart", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=320)
    args = ap.parse_args()

    if args.set:
        set_values(args.set)
    if args.args_drop:
        drop_flags(args.args_drop)
    if args.args_add:
        add_flags(args.args_add)

    if not args.no_restart:
        start_from_scratch()
    wait_ready()

    stats = bench_once(args.max_tokens)
    facts = facts_from_log()
    row = {"label": args.label, "when": time.strftime("%H:%M:%S"), **stats, **facts}
    print(json.dumps(row, ensure_ascii=False))
    with RESULTS.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
