"""Telemetri host sederhana dari /proc (tanpa dependensi tambahan).
Mengembalikan None bila tidak tersedia, agar dasbor tidak pernah menampilkan angka karangan."""
import os
import time

_last_cpu = {"t": None, "busy": None, "total": None}


def _read_cpu():
    try:
        with open("/proc/stat") as f:
            parts = f.readline().split()[1:]
        vals = [int(x) for x in parts]
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
        total = sum(vals)
        return total - idle, total
    except Exception:
        return None


def snapshot():
    """{"ram_percent", "ram_gb", "ram_total_gb", "cpu_percent"}; nilai None jika tak terbaca."""
    out = {"ram_percent": None, "ram_gb": None, "ram_total_gb": None, "cpu_percent": None}
    try:
        info = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                info[k] = int(v.split()[0])  # kB
        total, avail = info["MemTotal"], info["MemAvailable"]
        used = total - avail
        out["ram_total_gb"] = round(total / 1048576, 1)
        out["ram_gb"] = round(used / 1048576, 1)
        out["ram_percent"] = round(100.0 * used / total, 1)
    except Exception:
        pass
    cur = _read_cpu()
    if cur is not None:
        busy, total = cur
        if _last_cpu["total"] is not None and total > _last_cpu["total"]:
            out["cpu_percent"] = int(round(100.0 * (busy - _last_cpu["busy"]) / (total - _last_cpu["total"])))
        _last_cpu.update(busy=busy, total=total, t=time.time())
    return out
