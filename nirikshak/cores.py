"""Which CPU cores do what. Arm phones mix a few fast cores with several slow ones."""
from __future__ import annotations

import os
import re
from pathlib import Path

LITTLE_PARTS = {0xD03, 0xD04, 0xD05, 0xD46, 0xD80}   # Cortex-A53, A35, A55, A510, A520


def clusters(sys_cpu: str = "/sys/devices/system/cpu", cpuinfo: str = "/proc/cpuinfo") -> dict[str, list[int]]:
    """{"any", "big", "little"} -> core numbers. The slowest tier is "little", everything above it "big".
    On a CPU whose cores are all alike the three lists are the same."""
    speed: dict[int, int] = {}
    for f in ("cpu_capacity", "cpufreq/cpuinfo_max_freq"):
        for d in Path(sys_cpu).glob("cpu[0-9]*"):
            try:
                speed[int(d.name[3:])] = int((d / f).read_text())
            except (OSError, ValueError):
                pass
        if len(set(speed.values())) > 1:
            break
        speed = {}
    if not speed:  # Android may hide /sys: fall back to the core type
        try:
            for block in Path(cpuinfo).read_text().split("\n\n"):
                n, part = re.search(r"processor\s*:\s*(\d+)", block), re.search(r"CPU part\s*:\s*(0x[0-9a-fA-F]+)", block)
                if n and part:
                    speed[int(n[1])] = 0 if int(part[1], 16) in LITTLE_PARTS else 1
        except OSError:
            pass
    every = sorted(speed) or list(range(os.cpu_count() or 1))
    if len(set(speed.values())) < 2:
        return {"any": every, "big": every, "little": every}
    low = min(speed.values())
    return {"any": every, "big": [c for c in every if speed[c] > low], "little": [c for c in every if speed[c] == low]}


def pin(which: str, pid: int = 0) -> bool:
    """Keep a process (all its threads) or, with pid 0, the calling thread and threads it starts later on some cores."""
    if not hasattr(os, "sched_setaffinity"):
        return False
    try:
        tids = [int(t) for t in os.listdir(f"/proc/{pid}/task")] if pid else [0]
        for t in tids:
            os.sched_setaffinity(t, clusters()[which])
        return True
    except OSError:  # Android can forbid it, or a thread has just ended
        return False
