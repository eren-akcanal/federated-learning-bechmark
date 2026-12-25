#!/usr/bin/env python3
"""Benchmark client concurrency by steady-state local-training throughput.

Each configuration is a separate run of the same federated experiment. Clients
inside a run are parallelized by experiments.py; no client is a separate job.
"""

import argparse
import csv
import re
import shlex
import statistics
import subprocess
import sys
from pathlib import Path


ROUND_RE = re.compile(
    r"Local training round (?P<round>\d+): wall (?P<seconds>[0-9.]+)s, "
    r"selected clients (?P<clients>\d+)"
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--sequential-baseline", action="store_true")
    parser.add_argument("--n-parties", type=int, default=10)
    parser.add_argument("--sample", type=float, default=1.0)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--warmup-rounds", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--partition", default="homo")
    parser.add_argument("--alg", choices=("fedmuon", "fedadamw", "fedsophia"), default="fedmuon")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--client-devices", default="auto", help='"all" uses every visible GPU')
    parser.add_argument("--datadir", default="./data/")
    parser.add_argument("--output", default="/tmp/opencode/client-benchmark")
    parser.add_argument("--extra-arg", action="append", default=[],
                        help="additional experiment argument; may be repeated")
    args = parser.parse_args()
    if min(args.concurrency) < 1:
        parser.error("--concurrency values must be at least 1")
    if args.rounds < 1 or not 0 <= args.warmup_rounds < args.rounds:
        parser.error("require --rounds >= 1 and 0 <= --warmup-rounds < --rounds")
    if not 0 < args.sample <= 1:
        parser.error("--sample must be in (0, 1]")
    if int(args.n_parties * args.sample) < 1:
        parser.error("the sampling configuration selects no clients")
    return args


def run_configuration(args, backend, concurrency):
    name = "%s-c%d" % (backend, concurrency)
    log_name = "benchmark-" + name
    command = [
        sys.executable, "experiments.py",
        "--model=simple-cnn", "--dataset=cifar10", "--alg=" + args.alg,
        "--n_parties=" + str(args.n_parties), "--sample=" + str(args.sample),
        "--partition=" + args.partition, "--comm_round=" + str(args.rounds),
        "--epochs=" + str(args.epochs), "--device=" + args.device,
        "--client-devices=" + args.client_devices, "--datadir=" + args.datadir,
        "--logdir=" + str(args.output), "--log_file_name=" + log_name,
        "--client-backend=" + backend,
        "--clients-per-gpu=" + str(concurrency),
        "--client-dataloader-workers=0",
    ]
    for extra in args.extra_arg:
        command.extend(shlex.split(extra))

    print("\n>>> %s\n%s" % (name, shlex.join(command)), flush=True)
    subprocess.run(command, cwd=Path(__file__).resolve().parent, check=True)
    log_path = (Path(args.output) / "simple-cnn" / "cifar10" /
                args.partition / (log_name + ".log"))
    text = log_path.read_text()
    matches = list(ROUND_RE.finditer(text))
    if len(matches) != args.rounds:
        raise RuntimeError("Expected %d rounds in %s, found %d" %
                           (args.rounds, log_path, len(matches)))
    rows = []
    for match in matches:
        row = match.groupdict()
        round_id, seconds, clients = int(row["round"]), float(row["seconds"]), int(row["clients"])
        rows.append({
            "backend": backend, "clients_per_gpu": concurrency,
            "round": round_id, "wall_seconds": seconds, "clients": clients,
            "clients_per_second": clients / seconds,
            "warmup": int(round_id < args.warmup_rounds),
        })
    return rows


def main():
    args = parse_args()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    args.output = output
    configurations = [("process", value) for value in args.concurrency]
    if args.sequential_baseline:
        configurations.insert(0, ("sequential", 1))

    all_rows = []
    summaries = []
    for backend, concurrency in configurations:
        rows = run_configuration(args, backend, concurrency)
        all_rows.extend(rows)
        measured = [row for row in rows if not row["warmup"]]
        wall = [row["wall_seconds"] for row in measured]
        summaries.append({
            "backend": backend, "clients_per_gpu": concurrency,
            "steady_rounds": len(measured), "clients": measured[0]["clients"],
            "median_wall_seconds": statistics.median(wall),
            "median_clients_per_second": statistics.median(
                row["clients_per_second"] for row in measured
            ),
            "mean_wall_seconds": statistics.mean(wall),
        })

    baseline = next((row for row in summaries if row["backend"] == "sequential"), summaries[0])
    baseline_time = baseline["median_wall_seconds"]
    for row in summaries:
        row["speedup_vs_" + baseline["backend"] + "-c" +
            str(baseline["clients_per_gpu"])] = baseline_time / row["median_wall_seconds"]

    with (output / "rounds.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    with (output / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)

    print("\nSteady-state local training (evaluation excluded):", flush=True)
    for row in summaries:
        speedup = next(value for key, value in row.items() if key.startswith("speedup_vs_"))
        print("%-10s clients/GPU=%d  median=%.3fs  throughput=%.2f clients/s  speedup=%.2fx" %
              (row["backend"], row["clients_per_gpu"], row["median_wall_seconds"],
               row["median_clients_per_second"], speedup), flush=True)
    print("CSV results: %s" % output, flush=True)


if __name__ == "__main__":
    main()
