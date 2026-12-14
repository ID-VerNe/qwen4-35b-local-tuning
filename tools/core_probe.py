#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""逻辑核时钟探针 v3：用进程级亲和性（SetProcessAffinityMask）绑定。"""
from __future__ import annotations

import ctypes
import statistics
import time
from ctypes import wintypes

k32 = ctypes.windll.kernel32
k32.GetCurrentProcess.restype = wintypes.HANDLE
k32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_ulonglong]
k32.SetProcessAffinityMask.restype = wintypes.BOOL
k32.GetLastError.restype = wintypes.DWORD

FULL = 0xFFFFF


def pin(cpu: int | None) -> None:
    mask = FULL if cpu is None else 1 << cpu
    if not k32.SetProcessAffinityMask(k32.GetCurrentProcess(), mask):
        raise RuntimeError(f"pin {cpu} failed, lasterr={k32.GetLastError()}")


def probe(cpu: int, iters: int) -> float:
    pin(cpu)
    t0 = time.perf_counter()
    s = 0
    for i in range(iters):
        s += i * i
    dt = time.perf_counter() - t0
    return dt


def main() -> None:
    iters = 6_000_000
    rows = []
    for cpu in range(20):
        probe(cpu, iters // 4)
        ts = [probe(cpu, iters) for _ in range(3)]
        rows.append((cpu, statistics.median(ts)))
    pin(None)

    fastest = min(t for _, t in rows)
    print(f"{'cpu':>4}  {'median_s':>8}  {'rel':>5}")
    for cpu, t in rows:
        rel = fastest / t
        print(f"{cpu:>4}  {t:>8.3f}  {rel:>5.2f}")


if __name__ == "__main__":
    main()