#!/usr/bin/env python3
"""Aggregate final test accuracies from federated-learning log files.

Scans a log directory recursively for ``*_log-*.log`` files, pairs each with
its ``*_arguments-*.json`` companion, and groups runs whose configuration is
exactly identical except for the seed (``init_seed`` / ``seed``). For every
group it reports the mean/std/min/max of the final ``Global Model Test
accuracy`` line.

A log is ignored when:
  * its last (non-empty) line is not a ``Global Model Test accuracy`` line
    (crashed or still-running experiment), or
  * it has no readable matching ``*_arguments-*.json`` file.

Usage:
    python aggregate_logs.py                         # scan ./logs recursively
    python aggregate_logs.py logs/simple-cnn/fmnist  # scan a subdirectory
    python aggregate_logs.py --csv results.csv       # also dump per-run rows
"""

import argparse
import ast
import csv
import json
import math
import re
import sys
from pathlib import Path

# Config keys that identify a run's seed; excluded from the grouping key.
SEED_KEYS = ("seed", "init_seed")

ACC_LINE_RE = re.compile(r"Global Model Test accuracy:\s*([0-9]*\.?[0-9]+)\s*$")
TRAIN_ACC_LINE_RE = re.compile(r"Global Model Train accuracy:\s*([0-9]*\.?[0-9]+)\s*$")


def parse_namespace(text):
    """Parse a ``Namespace(k=v, ...)`` repr string into a dict (no eval)."""
    text = text.strip()
    if text.startswith("Namespace(") and text.endswith(")"):
        text = text[len("Namespace("):-1]
    call = ast.parse("dict({})".format(text), mode="eval").body
    args = {}
    for kw in call.keywords:
        try:
            args[kw.arg] = ast.literal_eval(kw.value)
        except (ValueError, SyntaxError):
            args[kw.arg] = ast.get_source_segment(text, kw.value)
    return args


def load_arguments(path):
    """Load a ``*_arguments-*.json`` file (a JSON string wrapping the repr)."""
    content = path.read_text().strip()
    if content.startswith('"'):
        content = json.loads(content)
    return parse_namespace(content)


def seed_of(args):
    for key in SEED_KEYS:
        if key in args:
            return args[key]
    return None


def config_key(args):
    """Hashable grouping key: the whole config minus the seed fields."""
    return tuple(sorted((k, repr(v)) for k, v in args.items() if k not in SEED_KEYS))


def final_accuracy(log_path):
    """Return (test_acc, train_acc) if the log finished properly, else None."""
    lines = [ln.strip() for ln in log_path.read_text(errors="replace").splitlines()
             if ln.strip()]
    if not lines:
        return None
    match = ACC_LINE_RE.search(lines[-1])
    if not match:
        return None
    test_acc = float(match.group(1))
    train_acc = None
    for line in reversed(lines[-4:-1]):
        train_match = TRAIN_ACC_LINE_RE.search(line)
        if train_match:
            train_acc = float(train_match.group(1))
            break
    return test_acc, train_acc


def mean_std(values):
    mean = sum(values) / len(values)
    if len(values) > 1:
        var = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
        std = math.sqrt(var)
    else:
        std = 0.0
    return mean, std


def collect(log_root):
    """Walk the log tree and collect (args, seed, test_acc, train_acc, path)."""
    records, skipped_incomplete, skipped_no_args = [], [], []
    for log_path in sorted(log_root.rglob("*_log-*.log")):
        stem = log_path.name[:-len(".log")]
        args_path = log_path.with_name(stem.replace("_log-", "_arguments-") + ".json")
        try:
            result = final_accuracy(log_path)
        except OSError as err:
            print("WARNING: cannot read {}: {}".format(log_path, err), file=sys.stderr)
            continue
        if result is None:
            skipped_incomplete.append(log_path)
            continue
        if not args_path.exists():
            skipped_no_args.append(log_path)
            continue
        try:
            args = load_arguments(args_path)
        except (OSError, ValueError, SyntaxError, AttributeError, TypeError) as err:
            print("WARNING: cannot parse {}: {}".format(args_path, err), file=sys.stderr)
            skipped_no_args.append(log_path)
            continue
        test_acc, train_acc = result
        records.append((args, seed_of(args), test_acc, train_acc, log_path))
    return records, skipped_incomplete, skipped_no_args


def group_records(records):
    """Group records by config (identical except seed)."""
    groups = {}
    for record in records:
        groups.setdefault(config_key(record[0]), []).append(record)
    return groups


def group_label(args):
    return "{}/{} /{}".format(args.get("dataset", "?"),
                              args.get("partition", "?"),
                              args.get("alg", "?"))


def print_report(groups):
    print("=== Aggregated final test accuracy (configs identical except seed) ===\n")
    order = sorted(groups, key=lambda key: (
        groups[key][0][0].get("dataset", ""),
        groups[key][0][0].get("partition", ""),
        groups[key][0][0].get("alg", ""),
        repr(key),
    ))
    for key in order:
        runs = groups[key]
        args = runs[0][0]
        seeds = [run[1] for run in runs]
        test_accs = [run[2] for run in runs]
        mean, std = mean_std(test_accs)
        print("[{}]".format(group_label(args)))
        print("  runs: {}   seeds: {}".format(len(runs), seeds))
        print("  test_acc : {:.4f} +/- {:.4f}   (min {:.4f}, max {:.4f})".format(
            mean, std, min(test_accs), max(test_accs)))
        train_accs = [run[3] for run in runs if run[3] is not None]
        if train_accs:
            tr_mean, tr_std = mean_std(train_accs)
            print("  train_acc: {:.4f} +/- {:.4f}".format(tr_mean, tr_std))
        config_str = ", ".join("{}={}".format(k, v) for k, v in key)
        print("  config   : {}".format(config_str))
        print()


def write_csv(groups, csv_path):
    fieldnames = ["log_file", "seed", "test_acc", "train_acc"]
    for key in groups:
        fieldnames.extend(k for k, _ in key if k not in fieldnames)
    fieldnames.sort()
    with open(csv_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for runs in groups.values():
            for args, seed, test_acc, train_acc, log_path in runs:
                row = {"log_file": str(log_path), "seed": seed,
                       "test_acc": test_acc, "train_acc": train_acc}
                row.update({k: v for k, v in args.items() if k in fieldnames})
                writer.writerow(row)
    print("Per-run results written to {}".format(csv_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("logdir", nargs="?", default="logs",
                        help="log directory to scan recursively (default: logs)")
    parser.add_argument("--csv", metavar="PATH", default=None,
                        help="also write per-run results to a CSV file")
    args = parser.parse_args()

    log_root = Path(args.logdir)
    if not log_root.is_dir():
        parser.error("log directory not found: {}".format(log_root))

    records, incomplete, no_args = collect(log_root)
    groups = group_records(records)

    print_report(groups)

    if incomplete:
        print("Ignored {} log(s) whose last line is not a final test accuracy:"
              .format(len(incomplete)))
        for path in incomplete:
            print("  {}".format(path))
    if no_args:
        print("Ignored {} log(s) without a readable arguments file:"
              .format(len(no_args)))
        for path in no_args:
            print("  {}".format(path))
    if not groups:
        print("No completed runs found under {}.".format(log_root))
        return

    n_runs = sum(len(runs) for runs in groups.values())
    print("Total: {} group(s) from {} completed run(s).".format(len(groups), n_runs))

    if args.csv:
        write_csv(groups, args.csv)


if __name__ == "__main__":
    main()
