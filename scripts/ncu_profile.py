#!/usr/bin/env python3
"""Offline-friendly NCU collection and Markdown reporting; Python standard library only."""
import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import statistics
import subprocess
import sys
from collections import defaultdict
from xml.sax.saxutils import escape as xml_escape

ROOT = Path(__file__).resolve().parents[1]
TAG = "CHEDDAR_BENCH_JSON "
METRICS = {
    "耗时": ["gpu__time_duration.sum"],
    "缓存": ["l1tex__t_sector_hit_rate.pct", "lts__t_sector_hit_rate.pct",
             "l1tex__t_sectors.sum", "l1tex__t_sectors_lookup_hit.sum",
             "l1tex__t_sectors_lookup_miss.sum", "lts__t_sectors.sum",
             "lts__t_sectors_lookup_hit.sum", "lts__t_sectors_lookup_miss.sum"],
    "流量与吞吐": ["dram__bytes_read.sum", "dram__bytes_write.sum",
                  "dram__bytes_read.sum.per_second", "dram__bytes_write.sum.per_second",
                  "lts__t_bytes.sum", "lts__t_bytes.sum.per_second",
                  "l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld.ratio",
                  "l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_st.ratio",
                  "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
                  "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
                  "l1tex__throughput.avg.pct_of_peak_sustained_elapsed",
                  "lts__throughput.avg.pct_of_peak_sustained_elapsed",
                  "dram__throughput.avg.pct_of_peak_sustained_elapsed"],
    "计算与指令": ["sm__throughput.avg.pct_of_peak_sustained_elapsed",
                  "sm__inst_executed.sum", "smsp__inst_executed.sum",
                  "smsp__sass_thread_inst_executed_op_integer_pred_on.sum",
                  "smsp__issue_active.avg.pct_of_peak_sustained_active"],
    "Occupancy 与调度": ["sm__warps_active.avg.pct_of_peak_sustained_active",
                        "sm__maximum_warps_per_active_cycle_pct",
                        "smsp__warps_eligible.avg.per_cycle_active",
                        "smsp__warps_active.avg.per_cycle_active"],
    "Launch 与资源": ["launch__grid_size", "launch__block_size",
                     "launch__registers_per_thread", "launch__shared_mem_per_block",
                     "launch__shared_mem_per_block_static", "launch__shared_mem_per_block_dynamic",
                     "launch__occupancy_limit_registers", "launch__occupancy_limit_shared_mem",
                     "launch__occupancy_limit_blocks", "launch__occupancy_limit_warps"],
}
TIME = "gpu__time_duration.sum"
L1_RATE = "l1tex__t_sector_hit_rate.pct"
L2_RATE = "lts__t_sector_hit_rate.pct"
CORE = [TIME, L1_RATE, L2_RATE, "dram__bytes_read.sum", "dram__bytes_write.sum",
        "sm__throughput.avg.pct_of_peak_sustained_elapsed",
        "sm__warps_active.avg.pct_of_peak_sustained_active",
        "l1tex__throughput.avg.pct_of_peak_sustained_elapsed",
        "lts__throughput.avg.pct_of_peak_sustained_elapsed"]


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def number(value):
    try:
        result = float(value.strip().replace(",", ""))
        return result if math.isfinite(result) else None
    except ValueError:
        return None


def parse_csv(path):
    """Accept raw wide CSV (including its units row) and long metric CSV."""
    launches, header, units, layout = {}, None, {}, None
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            if not row or all(not cell.strip() for cell in row):
                continue
            if "Kernel Name" in row and "ID" in row:
                header = row
                layout = "long" if "Metric Name" in row else "wide"
                if layout == "long" and "Metric Value" not in header:
                    raise ValueError(f"{path}: missing Metric Value column")
                units = {}
                continue
            if header is None or row[0].startswith("=="):
                continue
            if len(row) != len(header):
                raise ValueError(f"{path}: CSV column count mismatch ({len(row)} != {len(header)})")
            record = dict(zip(header, row))
            if layout == "wide" and not record.get("ID", "").strip() and not record["Kernel Name"].strip():
                units = record
                continue
            if not record["Kernel Name"].strip() or not record["ID"].strip():
                raise ValueError(f"{path}: missing kernel name or launch ID")
            key = tuple(record.get(k, "") for k in ("Process ID", "ID", "Context", "Stream"))
            launch = launches.setdefault(key, {
                "id": record["ID"], "kernel": record["Kernel Name"],
                "process": record.get("Process ID", ""), "context": record.get("Context", ""),
                "stream": record.get("Stream", ""), "metrics": {},
                "launch": {k: record[k] for k in ("Grid Size", "Block Size", "Device") if k in record},
            })
            if launch["kernel"] != record["Kernel Name"]:
                raise ValueError(f"{path}: conflicting kernel identity for {key}")
            if layout == "long":
                values = [(record["Metric Name"], record.get("Metric Unit", ""), record["Metric Value"])]
            else:
                values = [(k, units.get(k, ""), v) for k, v in record.items() if "__" in k]
            for name, unit, raw in values:
                metric = {"value": number(raw), "unit": unit, "raw": raw}
                previous = launch["metrics"].get(name)
                if previous is not None and previous != metric:
                    raise ValueError(f"{path}: conflicting duplicate metric {name} for {key}")
                launch["metrics"][name] = metric
    if not launches or not any(x["metrics"] for x in launches.values()):
        raise ValueError(f"{path}: no kernel metrics found; inspect the NCU log and CSV format")
    return list(launches.values())


def value(launch, metric):
    return launch["metrics"].get(metric, {}).get("value")


def duration_us(launch):
    metric = launch["metrics"].get(TIME, {})
    v = metric.get("value")
    if v is None:
        return None
    unit = metric.get("unit", "").lower().replace("µ", "u").replace("μ", "u")
    factors = {"ns": .001, "nsecond": .001, "nseconds": .001,
               "us": 1, "usecond": 1, "useconds": 1,
               "ms": 1000, "msecond": 1000, "mseconds": 1000,
               "s": 1e6, "second": 1e6, "seconds": 1e6}
    if unit not in factors:
        raise ValueError(f"unknown duration unit {unit!r}; export with --print-units base")
    return v * factors[unit]


def total(launches, metric):
    values = [value(x, metric) for x in launches]
    if not values or any(x is None for x in values):
        return None
    # Imported CSVs may use SI-scaled units even though collect exports base.
    dimension = "byte" if "bytes" in metric else "sector"
    factors = {prefix + suffix: factor for prefix, factor in
               (("", 1), ("K", 1e3), ("M", 1e6), ("G", 1e9), ("T", 1e12))
               for suffix in (dimension, dimension + "s")}
    scaled = []
    for launch, v in zip(launches, values):
        unit = launch["metrics"][metric]["unit"]
        if unit not in factors:
            raise ValueError(f"unknown aggregation unit {unit!r} for {metric}; export with --print-units base")
        scaled.append(v * factors[unit])
    return sum(scaled)


def weighted_hit(launches, prefix):
    # Use matching lookup hit/miss populations. Never average percentages.
    hits = total(launches, prefix + "__t_sectors_lookup_hit.sum")
    misses = total(launches, prefix + "__t_sectors_lookup_miss.sum")
    if hits is None or misses is None or hits + misses == 0:
        return None
    return 100 * hits / (hits + misses)


def fmt(v):
    return "N/A" if v is None else f"{v:,.4g}"


def escape(s):
    return str(s).replace("|", "\\|").replace("\n", " ")


def table(headers, rows):
    return ["| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |"] + [
                "| " + " | ".join(escape(v) for v in row) + " |" for row in rows]


def plot_case(launches, path):
    """Small standalone SVG; each row is a launch, not an averaged hit rate."""
    width, height = 1000, 80 + 30 * len(launches)
    durations = [duration_us(x) for x in launches]
    peak = max((x for x in durations if x is not None), default=1) or 1
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="sans-serif" font-size="12" fill="#17202a">',
           '<text x="10" y="25">Launch ID</text>',
           '<text x="110" y="25">NCU kernel duration (us)</text>',
           '<text x="570" y="25">L1/TEX hit (%)</text>',
           '<text x="780" y="25">L2 hit (%)</text>']
    for i, (launch, duration) in enumerate(zip(launches, durations)):
        y = 52 + i * 30
        svg += [f'<text x="10" y="{y}">{xml_escape(launch["id"])}</text>']
        for x, v, scale, color in [(110, duration, 340 / peak, "#3973ac"),
                                    (570, value(launch, L1_RATE), 1.2, "#168b75"),
                                    (780, value(launch, L2_RATE), 1.2, "#9b59b6")]:
            if v is not None:
                bar = max(0, v * scale)
                svg += [f'<rect x="{x}" y="{y - 12}" width="{bar:.2f}" height="14" fill="{color}"/>',
                        f'<text x="{x + bar + 5:.2f}" y="{y}">{v:.3g}</text>']
            else:
                svg += [f'<text x="{x}" y="{y}">N/A</text>']
    svg += ["</g></svg>"]
    path.write_text("\n".join(svg), encoding="utf-8")


def render_report(cases, output, manifest=None):
    """Preserve every collected metric, and summarize without hiding missing data."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    lines = ["# Cheddar KeySwitch / NTT：NCU 分析", "",
             "本报告来自输入 CSV；是否为真实 GPU 测量由随附 manifest、原始报告与日志证明。", "",
             "## 实验与统计口径", "",
             "- KeySwitch：`Context::MultKey` 的完整 ModUp → 密钥乘加/修正 → 双分量 ModDown；不含后续 automorphism。",
             "- NTT/INTT：单多项式、给定 RNS 基、非原地调用，包含两个 phase；显式启用融合 Montgomery 转换。",
             "- 初始化、密钥生成、输入构造、warmup、正确性检查均在 profiler start/stop 区间外。",
             "- baseline 的 CUDA event / 同步墙钟来自无 NCU 的独立进程；NCU kernel 时间之和仅为 replay 下的 GPU 指标。",
             "- 命中率按 sector 访问统计。仅在全部 kernel 均有匹配 lookup hit/miss 计数时计算汇总；不平均百分比。",
             "- 流量是累积访问量，不能用来推断缓存容量占用或峰值显存。N/A 表示缺失、不支持或无法计算。",
             "- `% of peak` 为对应硬件单元吞吐指标；不同层级流量不相加，不能把吞吐百分比当作缓存命中率。", ""]
    if manifest:
        lines += [f"- 采集状态：`{manifest.get('status', 'unknown')}`",
                  f"- UTC 时间：`{manifest.get('created_utc', '')}`",
                  f"- 源码 commit：`{manifest.get('git_head', '').strip()}`",
                  f"- binary SHA256：`{manifest.get('binary_sha256', '')}`",
                  f"- cache-control：`{manifest.get('cache_control', '')}`；replay：`{manifest.get('replay_mode', '')}`", ""]
        lines += [f"- clock-control：`{manifest.get('clock_control', 'unknown')}`；baseline 未通过 NCU 锁频。", ""]
        if manifest.get("cache_control") == "all":
            lines += ["**当前设置会在 replay pass 前清理缓存；结果不能直接代表正常执行时跨 kernel 的热缓存复用。**", ""]
        lines += ["环境、GPU/driver、NCU 版本、构建缓存、源码和库身份、完整命令见 `manifest.json` 及同目录证据。", ""]
    else:
        lines += ["**未提供采集 manifest：无法确认 GPU、源码、测量边界、cache-control 或 replay 设置。**", ""]

    all_metrics = []
    coverage_rows = []
    for case_index, (case_name, launches, baseline) in enumerate(cases):
        lines += [f"## {escape(case_name)}", ""]
        if baseline:
            fields = ["gpu_name", "device", "compute_capability", "sm_count", "device_memory_bytes",
                      "operation", "preset", "word_bits", "degree", "level", "main", "terminal",
                      "q", "p", "input_aux", "dnum", "scale", "warmup", "correctness", "max_abs_error"]
            lines += table(["参数", "值"], [(k, baseline.get(k, "N/A")) for k in fields]) + [""]
            rows = []
            for key in ("gpu_event_us", "sync_wall_us"):
                samples = baseline.get(key, [])
                if samples:
                    rows.append([key, len(samples), fmt(statistics.mean(samples)),
                                 fmt(statistics.median(samples)), fmt(min(samples)), fmt(max(samples))])
            lines += table(["无 NCU 延迟 (µs)", "样本数", "均值", "中位数", "最小", "最大"], rows) + [""]

        durations = [duration_us(x) for x in launches]
        kernel_sum = sum(durations) if all(x is not None for x in durations) else None
        lines += [f"NCU kernel launch 数：{len(launches)}；kernel 时间之和：{fmt(kernel_sum)} µs。", ""]
        lines += table(["汇总", "值"], [
            ["L1/TEX lookup sector 加权命中率 (%)", fmt(weighted_hit(launches, "l1tex"))],
            ["L2 lookup sector 加权命中率 (%)", fmt(weighted_hit(launches, "lts"))],
            ["DRAM read (byte)", fmt(total(launches, "dram__bytes_read.sum"))],
            ["DRAM write (byte)", fmt(total(launches, "dram__bytes_write.sum"))],
        ]) + [""]
        grouped = defaultdict(list)
        for launch in launches:
            grouped[launch["kernel"]].append(launch)
        rows = []
        for kernel, group in sorted(grouped.items(),
                                    key=lambda pair: sum(duration_us(x) or 0 for x in pair[1]), reverse=True):
            ds = [duration_us(x) for x in group]
            valid = all(x is not None for x in ds)
            rows.append([kernel, len(group), fmt(sum(ds) if valid else None),
                         fmt(statistics.mean(ds) if valid else None),
                         fmt(weighted_hit(group, "l1tex")), fmt(weighted_hit(group, "lts"))])
        lines += table(["Kernel", "次数", "总耗时 µs", "均值 µs", "L1 加权 %", "L2 加权 %"], rows) + [""]
        lines += ["### 逐 launch 主要指标", ""]
        lines += table(["ID", "Kernel", "耗时 µs", "L1 hit %", "L2 hit %", "SM %peak", "Achieved occupancy %"], [
            [x["id"], x["kernel"], fmt(duration_us(x)), fmt(value(x, L1_RATE)), fmt(value(x, L2_RATE)),
             fmt(value(x, "sm__throughput.avg.pct_of_peak_sustained_elapsed")),
             fmt(value(x, "sm__warps_active.avg.pct_of_peak_sustained_active"))] for x in launches]) + [""]
        plot_name = f"case-{case_index}.svg"
        plot_case(launches, output / plot_name)
        lines += [f"![逐 launch 耗时与缓存命中率]({plot_name})", ""]
        for category, names in METRICS.items():
            lines += [f"### {category}", ""]
            rows = []
            for name in names:
                for x in launches:
                    m = x["metrics"].get(name, {})
                    rows.append([x["id"], name, fmt(m.get("value")), m.get("unit", "")])
            lines += table(["Launch ID", "Metric", "Value", "Unit"], rows) + [""]
        lines += ["### Warp stall 与共享内存", ""]
        for x in launches:
            stalls = [(k, m) for k, m in x["metrics"].items()
                      if "warp_issue_stalled_" in k and k.endswith(".pct") and m["value"] is not None]
            stalls.sort(key=lambda pair: pair[1]["value"], reverse=True)
            banks = [(k, m) for k, m in x["metrics"].items()
                     if "bank_conflict" in k or "wavefronts" in k and "shared" in k]
            lines += [f"Launch {x['id']}：{escape(x['kernel'])}", ""]
            lines += table(["Metric（stall 前 5 项；其余见全部指标）", "Value", "Unit"],
                           [(k, fmt(m["value"]), m["unit"]) for k, m in stalls[:5] + banks]) + [""]
        lines += ["### 数据覆盖与观察", ""]
        for name in CORE:
            count = sum(value(x, name) is not None for x in launches)
            coverage_rows.append([case_name, name, count, len(launches)])
            if count != len(launches):
                lines += [f"- `{name}`：仅 {count}/{len(launches)} 个 launch 有值，不能作为完整覆盖结论。"]
        if kernel_sum is not None and kernel_sum > 0:
            top = max(launches, key=duration_us)
            lines += [f"- 最耗时 launch：ID {top['id']}，占 NCU kernel 时间之和的 {100 * duration_us(top) / kernel_sum:.2f}%。"]
        lines += ["- 瓶颈判断需联合耗时、吞吐、命中率和 stall；此脚本不凭单个阈值断言优化收益。",
                  "- 额外 NCU 规则诊断见对应 case 的 `details.txt`；全部指标及单位见 `all_metrics.csv` / `analysis.json`。", ""]
        for x in launches:
            for name, m in x["metrics"].items():
                all_metrics.append([case_name, x["process"], x["context"], x["stream"],
                                    x["id"], x["kernel"], name, m["unit"], m["raw"]])
    lines += ["## 主要指标覆盖", ""]
    lines += table(["Case", "Metric", "有效 launch", "总 launch"], coverage_rows)
    lines += ["", "## 参考", "",
              "- [NCU CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/)",
              "- [NCU Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    dump(output / "analysis.json", [{"case": name, "launches": launches, "baseline": baseline}
                                     for name, launches, baseline in cases])
    with (output / "all_metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case", "process", "context", "stream", "launch_id", "kernel", "metric", "unit", "value"])
        writer.writerows(all_metrics)


def execute(command, stdout, stderr=None, check=True, cwd=None):
    print("+ " + shlex.join([str(x) for x in command]), flush=True)
    with Path(stdout).open("w", encoding="utf-8") as out:
        if stderr:
            with Path(stderr).open("w", encoding="utf-8") as err:
                result = subprocess.run(command, stdout=out, stderr=err, text=True, cwd=cwd)
        else:
            result = subprocess.run(command, stdout=out, stderr=subprocess.STDOUT, text=True, cwd=cwd)
    if check and result.returncode:
        raise RuntimeError(f"command exited {result.returncode}; see {stderr or stdout}")
    return result.returncode


def bench_result(log):
    matches = [json.loads(line.split(TAG, 1)[1]) for line in Path(log).read_text(encoding="utf-8").splitlines() if TAG in line]
    if len(matches) != 1 or matches[0].get("correctness") != "passed":
        raise RuntimeError(f"missing/failed benchmark correctness record: {log}")
    return matches[0]


def provenance(args, output, manifest):
    manifest.update({"created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                     "platform": platform.platform(), "python": sys.version,
                     "binary": str(args.binary), "binary_sha256": sha256(args.binary),
                     "cache_control": args.cache_control, "replay_mode": args.replay_mode,
                     "clock_control": args.clock_control,
                     "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
                     "device": args.device, "cases": [], "commands": []})
    probes = [("ncu-version.txt", [args.ncu, "--version"]),
              ("ncu-sections.txt", [args.ncu, "--list-sections"]),
              ("nvidia-smi.txt", ["nvidia-smi", "-q"]),
              ("ldd.txt", ["ldd", str(args.binary)]),
              ("git-head.txt", ["git", "rev-parse", "HEAD"]),
              ("git-status.txt", ["git", "status", "--porcelain"]),
              ("source.diff", ["git", "diff", "HEAD", "--"])]
    for filename, command in probes:
        try:
            rc = execute(command, output / filename, check=False, cwd=ROOT)
            manifest.setdefault("environment_probes", {})[filename] = rc
        except OSError as e:
            (output / filename).write_text(str(e), encoding="utf-8")
            manifest.setdefault("environment_probes", {})[filename] = str(e)
    manifest["git_head"] = (output / "git-head.txt").read_text(encoding="utf-8")
    hashes = {}
    for directory in ("include", "src", "tools", "scripts", "unittest"):
        for path in sorted((ROOT / directory).rglob("*")):
            if path.is_file() and path.suffix in (".h", ".hpp", ".cuh", ".cu", ".cpp", ".py", ".txt"):
                hashes[str(path.relative_to(ROOT))] = sha256(path)
    hashes["CMakeLists.txt"] = sha256(ROOT / "CMakeLists.txt")
    dump(output / "source-sha256.json", hashes)
    manifest["source_manifest_sha256"] = sha256(output / "source-sha256.json")
    ldd = (output / "ldd.txt").read_text(encoding="utf-8")
    library = re.search(r"libcheddar\.so\S*\s+=>\s+(\S+)", ldd)
    if library and Path(library[1]).is_file():
        manifest["library"] = library[1]
        manifest["library_sha256"] = sha256(library[1])
    for parent in [args.binary.parent, *list(args.binary.parents)[:2]]:
        cache = parent / "CMakeCache.txt"
        if cache.is_file():
            shutil.copyfile(cache, output / "CMakeCache.txt")
            break


def collect(args):
    args.binary = args.binary.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"status": "running"}
    try:
        provenance(args, output, manifest)
        # Section sets vary across NCU versions. Add matching hit/miss counters
        # when supported, so multi-kernel hit rates can use actual sector counts.
        query_rc = execute([args.ncu, "--query-metrics", "--query-metrics-mode", "all",
                            "--devices", str(args.device)], output / "available-metrics.txt", check=False)
        available = (output / "available-metrics.txt").read_text(encoding="utf-8")
        wanted = [prefix + "__t_sectors_lookup_" + outcome + ".sum"
                  for prefix in ("l1tex", "lts") for outcome in ("hit", "miss")]
        extra = [m for m in wanted if query_rc == 0 and
                 re.search(r"(?<![\w.])" + re.escape(m) + r"(?![\w.])", available)]
        manifest["extra_cache_counters"] = extra
        manifest["unavailable_extra_cache_counters"] = [m for m in wanted if m not in extra]
        manifest["metrics_query_exit_code"] = query_rc
        dump(output / "manifest.json", manifest)
        cases = []
        for op in args.ops:
            case_name = f"{op}-w{args.word_bits}-l{args.level}"
            case = output / case_name
            case.mkdir()
            command = [str(args.binary), "--op", op, "--word-bits", str(args.word_bits),
                       "--level", args.level, "--basis", "q" if op == "keyswitch" else args.ntt_basis,
                       "--warmup", str(args.warmup), "--iterations", str(args.iterations),
                       "--device", str(args.device)]
            if args.preset:
                command += ["--preset", args.preset]
            manifest["commands"].append(command)
            dump(output / "manifest.json", manifest)
            execute(command, case / "baseline.log")
            baseline = bench_result(case / "baseline.log")
            dump(case / "baseline.json", baseline)
            profile = [args.ncu, "--set", "full", "--profile-from-start", "off",
                       "--replay-mode", args.replay_mode, "--cache-control", args.cache_control,
                       "--clock-control", args.clock_control,
                       "--export", str(case / "profile.ncu-rep")]
            if extra:
                profile += ["--metrics", ",".join(extra)]
            profile += [*command, "--profile"]
            manifest["commands"].append(profile)
            dump(output / "manifest.json", manifest)
            execute(profile, case / "profile.log")
            profiled = bench_result(case / "profile.log")
            dump(case / "profile-bench.json", profiled)
            fields = ("operation", "preset", "word_bits", "degree", "level", "main", "terminal", "q", "p", "input_aux", "scale")
            if any(baseline[k] != profiled[k] for k in fields):
                raise RuntimeError("baseline/profile parameter mismatch")
            report = case / "profile.ncu-rep"
            export = [args.ncu, "--import", str(report), "--page", "raw", "--csv",
                      "--print-units", "base", "--print-metric-name", "name"]
            details = [args.ncu, "--import", str(report), "--page", "details", "--print-details", "all"]
            manifest["commands"] += [export, details]
            execute(export, case / "metrics.csv", case / "export.log")
            execute(details, case / "details.txt", case / "details-export.log")
            launches = parse_csv(case / "metrics.csv")
            cases.append((case_name, launches, baseline))
            manifest["cases"].append({"name": case_name, "kernel_launches": len(launches),
                                      "report_sha256": sha256(report),
                                      "csv_sha256": sha256(case / "metrics.csv"),
                                      "baseline_sha256": sha256(case / "baseline.json")})
            dump(output / "manifest.json", manifest)
        manifest["status"] = "completed"
        render_report(cases, output, manifest)
        dump(output / "manifest.json", manifest)
    except Exception as e:
        manifest.update(status="failed", error=str(e))
        dump(output / "manifest.json", manifest)
        (output / "FAILURE.md").write_text(
            f"# 采集未完成\n\n{e}\n\n请检查对应日志；失败采集不能作为性能结论。\n"
            "若出现 ERR_NVGPUCTRPERM，需要 GPU 宿主管理员开放性能计数器权限，容器内 root 不一定足够。\n",
            encoding="utf-8")
        raise
    print(f"Report: {output / 'report.md'}")


def analyze(args):
    source = args.input.resolve()
    manifest = None
    if source.is_dir():
        manifest_path = source / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("status") != "completed":
                raise ValueError("collection is not completed; inspect FAILURE.md/manifest.json")
            files = []
            for case in manifest["cases"]:
                directory = (source / case["name"]).resolve()
                if directory.parent != source:
                    raise ValueError("case path escapes the collection directory")
                for filename, key in (("metrics.csv", "csv_sha256"), ("baseline.json", "baseline_sha256")):
                    if sha256(directory / filename) != case[key]:
                        raise ValueError(f"evidence hash mismatch: {directory / filename}")
                files.append(directory / "metrics.csv")
        else:
            files = sorted(source.glob("*/metrics.csv"))
    else:
        files = [source]
    if not files:
        raise ValueError("no metrics.csv found")
    cases = []
    for path in files:
        baseline_path = path.parent / "baseline.json"
        baseline = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.is_file() else None
        cases.append((path.parent.name if source.is_dir() else path.stem, parse_csv(path), baseline))
    render_report(cases, args.output, manifest)
    print(f"Report: {args.output / 'report.md'}")


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return value


def level(text):
    if text not in ("default", "max") and not re.fullmatch(r"[0-9]+", text):
        raise argparse.ArgumentTypeError("use default, max or a non-negative integer")
    return text


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    c = commands.add_parser("collect", help="baseline + NCU full collection + report (no network)")
    c.add_argument("--binary", required=True, type=Path)
    c.add_argument("--output", required=True, type=Path, help="new directory; never overwrite a prior run")
    c.add_argument("--ncu", default="ncu")
    c.add_argument("--ops", nargs="+", choices=("keyswitch", "ntt", "intt"), default=["keyswitch", "ntt", "intt"])
    c.add_argument("--word-bits", choices=(32, 64), type=int, default=32)
    c.add_argument("--preset")
    c.add_argument("--level", type=level, default="default")
    c.add_argument("--ntt-basis", choices=("q", "qp"), default="q")
    c.add_argument("--warmup", type=positive, default=5)
    c.add_argument("--iterations", type=positive, default=30)
    c.add_argument("--device", type=int, default=0, help="CUDA logical ordinal; respects CUDA_VISIBLE_DEVICES")
    c.add_argument("--cache-control", choices=("all", "none"), default="all")
    c.add_argument("--replay-mode", choices=("kernel", "application"), default="kernel")
    c.add_argument("--clock-control", choices=("none", "base"), default="none")
    c.set_defaults(func=collect)
    a = commands.add_parser("analyze", help="generate a report from an existing collection or CSV; no GPU needed")
    a.add_argument("--input", required=True, type=Path)
    a.add_argument("--output", required=True, type=Path)
    a.set_defaults(func=analyze)
    args = p.parse_args()
    try:
        args.func(args)
    except (OSError, ValueError, RuntimeError) as e:
        print(f"ncu_profile: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
