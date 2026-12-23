"""Lightweight nvidia-smi poller: prints utilization, memory and temperature per GPU.

    python monitoring/gpu_monitor.py --interval 2          # until Ctrl-C
    python monitoring/gpu_monitor.py --interval 1 --count 30
"""

import argparse
import shutil
import subprocess
import time

QUERY = "index,utilization.gpu,memory.used,memory.total,temperature.gpu"


def poll_once() -> list[dict]:
    """One reading per GPU; an empty list when nvidia-smi is not installed."""
    if not shutil.which("nvidia-smi"):
        return []
    out = subprocess.check_output(
        ["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"], text=True, timeout=5)
    rows = []
    for line in out.splitlines():
        index, util, mem_used, mem_total, temp = (x.strip() for x in line.split(","))
        rows.append({"index": int(index), "util_pct": float(util), "mem_used_mb": float(mem_used),
                     "mem_total_mb": float(mem_total), "temp_c": float(temp)})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--interval", type=float, default=2, help="seconds between readings")
    parser.add_argument("--count", type=int, default=0, help="number of readings (0 = until interrupted)")
    args = parser.parse_args()
    if not shutil.which("nvidia-smi"):
        raise SystemExit("nvidia-smi not found")
    n = 0
    while args.count == 0 or n < args.count:
        for r in poll_once():
            print(f"GPU{r['index']} util={r['util_pct']:.1f}% mem={r['mem_used_mb']:.0f}/{r['mem_total_mb']:.0f} MB "
                  f"temp={r['temp_c']:.0f}C")
        n += 1
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
