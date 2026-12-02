"""Raspberry Pi 5 hardware monitor: SoC temperature, throttling flags, ARM clock, CPU load and
PMIC power estimate, one CSV row per interval.  Run next to PiSentinel (separate terminal):

    python3 tools/hw_monitor.py --out hw_run.csv --interval 1

Power: the Pi 5 PMIC reports per-rail voltage and current (`vcgencmd pmic_read_adc`); the sum
of V*I over the rails is a board-level estimate that excludes USB peripherals and the servos.
If a USB-C power meter is available, note its reading as well.
"""
import argparse
import csv
import re
import subprocess
import time
from datetime import datetime


def vc(*args):
    try:
        return subprocess.run(["vcgencmd", *args], capture_output=True, text=True, timeout=2).stdout
    except Exception:
        return ""


def pmic_power_w():
    out = vc("pmic_read_adc")
    cur, volt = {}, {}
    for line in out.splitlines():
        m = re.match(r"\s*(\S+)_([AV])\s+\S+\(\d+\)=([\d.]+)([AV])", line)
        if not m:
            continue
        name, kind, val = m.group(1), m.group(2), float(m.group(3))
        (cur if kind == "A" else volt)[name] = val
    rails = set(cur) & set(volt)
    return sum(cur[r] * volt[r] for r in rails) if rails else float("nan")


def cpu_times():
    with open("/proc/stat") as f:
        v = [int(x) for x in f.readline().split()[1:]]
    idle = v[3] + v[4]
    return idle, sum(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="hw_monitor.csv")
    ap.add_argument("--interval", type=float, default=1.0)
    a = ap.parse_args()
    idle0, tot0 = cpu_times()
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "temp_c", "throttled_hex", "arm_mhz", "cpu_load_pct", "pmic_power_w"])
        print("logging to", a.out, "(Ctrl+C to stop)")
        try:
            while True:
                time.sleep(a.interval)
                temp = re.search(r"temp=([\d.]+)", vc("measure_temp"))
                thr = re.search(r"throttled=(0x[0-9a-fA-F]+)", vc("get_throttled"))
                clk = re.search(r"=(\d+)", vc("measure_clock", "arm"))
                idle1, tot1 = cpu_times()
                load = 100.0 * (1 - (idle1 - idle0) / max(1, tot1 - tot0))
                idle0, tot0 = idle1, tot1
                w.writerow([datetime.now().isoformat(timespec="seconds"),
                            temp.group(1) if temp else "", thr.group(1) if thr else "",
                            int(clk.group(1)) // 1_000_000 if clk else "", f"{load:.1f}",
                            f"{pmic_power_w():.3f}"])
                f.flush()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
