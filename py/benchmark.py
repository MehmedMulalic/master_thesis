"""Run one benchmark configuration multiple times."""
import argparse
import json
import math
import re
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

RUNS = 5
GPU_FIELDS = {
    "Max GPU Utilization": "max_gpu_pct",
    "Avg GPU Utilization": "mean_gpu_pct",
    "Max Memory Utilization": "max_memory_util_pct",
    "Avg Memory Utilization": "mean_memory_util_pct",
    "Max Power": "max_power_w",
    "Avg Power": "mean_power_w",
}
GPU_LINE = re.compile(r"(" + "|".join(GPU_FIELDS) + r")\s*:\s*(\d+\.\d+)\s*[%W]\s*$")

def benchmark(command, directory, metadata):
    measurements = []
    for run in range(1, RUNS + 1):
        log = directory / f"run-{run}.log"
        row = dict(metadata, run=run, timestamp=datetime.now(timezone.utc).isoformat())
        print(f"Run {run}/{RUNS}   {log}", flush=True)

        try:
            with log.open("w", encoding="utf-8", buffering=1) as out:
                row.update(measure(command, out))
            row["status"] = "ok"
            measurements.append(row)
        except Exception as exc:
            row.update(status="failed", error=str(exc))
            print(f"{log}: {exc}", file=sys.stderr)
        record(directory / "runs.jsonl", row)

    if len(measurements) != RUNS:
        raise RuntimeError(f"Only {len(measurements)}/{RUNS} runs succeeded. No summary written")

    summary = summarize(measurements)
    record(directory / "summary.jsonl", dict(metadata, runs=RUNS, **summary))
    print(summary)

def measure(command, log):
    timings, results, metrics = [], [], {}
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace") as proc:
        for line in proc.stdout:
            log.write(line)
            print(line, end="", flush=True)

            if match := re.search(r"Runtime:\s+(\S+) ms\s*$", line):
                timings.append(float(match[1]))
            if match := re.search(r"Result(?: \(transmission probability\))?:\s+(\S+)\s*$", line):
                results.append(float(match[1]))
            if match := re.search(r"GPU Summary \((\d+) samples\)", line):
                metrics["samples"] = int(match[1])
            if match := GPU_LINE.search(line):
                metrics[GPU_FIELDS[match[1]]] = float(match[2])

        if proc.wait():
            raise RuntimeError(f"Solver exited with code {proc.returncode}")

    if len(timings) != 1 or len(results) != 1:
        raise ValueError("Expected exactly one runtime and one result")
    if not math.isfinite(results[0]) or not math.isfinite(timings[0]) or timings[0] <= 0:
        raise ValueError("Invalid result or runtime")
    if "samples" not in metrics:
        raise ValueError("Missing GPU sample count")
    if metrics["samples"] and not set(GPU_FIELDS.values()).issubset(metrics):
        raise ValueError("Incomplete GPU utilization or power summary")

    return dict(runtime_ms=timings[0], result=results[0], **metrics)

def record(path, data):
    with path.open("a", encoding="utf-8") as out:
        print(json.dumps(data, allow_nan=False), file=out)

def statistics_for(values):
    if not values: return None
    q1 = q3 = iqr = None
    if len(values) >= 2:
        q1, _, q3 = statistics.quantiles(values, method="inclusive")
        iqr = q3 - q1
    return dict(mean=statistics.fmean(values), min=min(values), max=max(values),
                median=statistics.median(values), q1=q1, q3=q3, iqr=iqr)

def summarize(measurements):
    runtimes = [row["runtime_ms"] for row in measurements]
    if len(runtimes) != RUNS or any(not math.isfinite(t) or t <= 0 for t in runtimes):
        raise ValueError(f"Expected {RUNS} positive finite GPU timings")

    summary = {f"{key}_ms": value for key, value in statistics_for(runtimes).items()}
    sampled = [row for row in measurements if row["samples"] > 0]
    summary["gpu_runs"] = len(sampled)

    gpu_metrics = {}
    for field in GPU_FIELDS.values():
        values = [row[field] for row in sampled]
        gpu_metrics[field] = statistics_for(values)
    summary["gpu_metrics"] = gpu_metrics

    return summary

def main(argv):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--session", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ"))
    parser.add_argument("--framework", choices=("julia",)) # Julia has no framework argument
    parser.add_argument("command", nargs=argparse.REMAINDER)

    args = parser.parse_args(argv)
    command = args.command
    if not command or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", args.session):
        parser.error("Expected a session name and solver command")

    options = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    options.add_argument("--framework", choices=("cuda", "sycl", "cupy", "numba"),
                         default=args.framework, required=args.framework is None) # Required if not Julia
    options.add_argument("--workload", choices=("mc", "dcs", "stencil", "spmv", "spectral", "cg"), required=True)
    options.add_argument("--grid-size", type=int)
    options.add_argument("--particle-count", type=int)
    options.add_argument("--N", type=int, default=100)
    config, _ = options.parse_known_args(command)
    if config.workload == "mc":
        size = str(config.particle_count if config.particle_count is not None else 2**24)
    elif config.workload == "cg":
        size = str(config.N)
    else:
        if config.grid_size is None:
            parser.error("--grid-size is required for this workload")
        size = str(config.grid_size)
        if config.workload == "dcs" and config.particle_count is not None:
            size += f"/{config.particle_count}-particles"

    directory = Path("benchmark-results") / args.session / config.framework / config.workload / size
    directory.mkdir(parents=True, exist_ok=False)
    metadata = dict(command=command, session=args.session, framework=config.framework, workload=config.workload)
    print(directory, command, flush=True)

    try:
        benchmark(command, directory, metadata)
    except Exception as exc:
        record(directory / "errors.jsonl", dict(metadata, error=str(exc)))
        sys.exit(str(exc))


if __name__ == "__main__":
    main(sys.argv[1:])
