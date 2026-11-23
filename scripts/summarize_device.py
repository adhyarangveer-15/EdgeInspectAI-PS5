"""Summarize realme profiling traces, one row per provider. No camera image input."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median


def quantile(values, q):
    values = sorted(values)
    if not values:
        return None
    k = q * (len(values)-1)
    lo = math.floor(k)
    return values[lo] + (values[math.ceil(k)]-values[lo])*(k-lo)


def lines(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8-sig").splitlines() if l.strip()]


def summarize(path, power):
    events = lines(path)
    frames = [r for r in events if r["kind"] == "frame"]
    first, last = frames[0]["boot_ms"], frames[-1]["boot_ms"]
    period = (last-first)/1000
    systems = [r for r in events if r["kind"] == "system" and first <= r["boot_ms"] <= last]
    gauge = {r["boot_ms"]: r for r in power if first <= r["boot_ms"] <= last and r["engine"] == frames[0]["engine"]}
    watts = [-r["current_uA"]*r["voltage_uV"]/1e12 for r in gauge.values()]
    fps = (len(frames)-1)/period
    result = dict(engine=frames[0]["engine"], frames=len(frames), seconds=period, fps=fps)
    for key in ("detector_ms", "capture_to_commit_ms", "arrival_to_commit_ms", "capture_to_dispatch_ms", "write_ms"):
        values = [r[key] for r in events if r.get(key) is not None]
        result[key+"_n"] = len(values)
        result[key+"_p50"] = quantile(values,.5)
        result[key+"_p95"] = quantile(values,.95)
    result.update(peak_pss_mib=max(r["pss_kib"] for r in systems)/1024,
                  peak_rss_mib=max(r["peak_rss_kib"] for r in systems)/1024,
                  median_cpu_pct_one_core=median(r["process_cpu_percent_one_core"] for r in systems),
                  battery_start_pct=systems[0]["battery_percent"], battery_end_pct=systems[-1]["battery_percent"],
                  start_temp_c=systems[0]["battery_tenths_C"]/10, end_temp_c=systems[-1]["battery_tenths_C"]/10,
                  peak_temp_c=max(r["battery_tenths_C"] for r in systems)/10,
                  max_thermal_status=max(r["thermal_status"] for r in systems),
                  net_gauge_samples=len(watts), net_battery_mean_w=mean(watts) if watts else None,
                  net_battery_mj_per_frame=1000*mean(watts)/fps if watts else None)
    return result

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path)
    parser.add_argument("--power", type=Path)
    parser.add_argument("--csv", required=True, type=Path)
    args=parser.parse_args()
    gauge=lines(args.power) if args.power else []
    rows=[summarize(p,gauge) for p in args.traces]
    with args.csv.open("w", newline="", encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
