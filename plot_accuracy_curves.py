#!/usr/bin/env python3
"""Plot per-round Global Model accuracies from federated-learning log files.

Scans a log directory recursively for ``*_log-*.log`` files, pairs each with
its ``*_arguments-*.json`` companion, and groups runs whose configuration is
exactly identical except for the seed (``init_seed`` / ``seed``). Every
occurrence of a ``>> Global Model Test accuracy:`` line is treated as the
result of one communication round, in order of appearance (1st line ->
round 1, 2nd line -> round 2, ...).

All seeds belonging to one configuration are drawn together in a single plot
(one line per seed); different configurations produce different plot files
under ``plots/<datetime>/``. Each plot is annotated with the experiment's
dataset and model name.

A log is ignored when it contains no accuracy line at all or has no readable
matching ``*_arguments-*.json`` file. Partially finished logs are kept: their
curves simply stop at the last completed round.

Usage:
    python plot_accuracy_curves.py                          # scan ./logs recursively
    python plot_accuracy_curves.py logs/simple-cnn/mnist    # one dataset folder
    python plot_accuracy_curves.py --optimizer fedmuon      # filter by optimizer
    python plot_accuracy_curves.py --csv rounds.csv         # also dump per-round rows
"""

import argparse
import ast
import csv
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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


def round_accuracies(log_path):
    """Return (test_accs, train_accs): one entry per communication round, in
    order of appearance in the log."""
    test_accs, train_accs = [], []
    for line in log_path.read_text(errors="replace").splitlines():
        line = line.strip()
        test_match = ACC_LINE_RE.search(line)
        if test_match:
            test_accs.append(float(test_match.group(1)))
            continue
        train_match = TRAIN_ACC_LINE_RE.search(line)
        if train_match:
            train_accs.append(float(train_match.group(1)))
    return test_accs, train_accs


def collect(log_root, optimizer):
    """Walk the log tree and collect (args, seed, test_accs, train_accs, path)."""
    records, skipped_empty, skipped_no_args = [], [], []
    for log_path in sorted(log_root.rglob("*_log-*.log")):
        stem = log_path.name[:-len(".log")]
        args_path = log_path.with_name(stem.replace("_log-", "_arguments-") + ".json")

        if optimizer is not None and not args_path.stem.startswith(optimizer):
            continue
        try:
            test_accs, train_accs = round_accuracies(log_path)
        except OSError as err:
            print("WARNING: cannot read {}: {}".format(log_path, err), file=sys.stderr)
            continue
        if not test_accs and not train_accs:
            skipped_empty.append(log_path)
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
        records.append((args, seed_of(args), test_accs, train_accs, log_path))
    return records, skipped_empty, skipped_no_args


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


def sort_key(groups):
    def key_order(key):
        args = groups[key][0][0]
        return (str(args.get("dataset", "")),
                str(args.get("partition", "")),
                str(args.get("alg", "")),
                repr(key))
    return key_order


def run_accs(record, metric):
    return record[2] if metric == "test" else record[3]


def metric_name(metric):
    return "Test" if metric == "test" else "Train"


def mean_std(values):
    mean = sum(values) / len(values)
    if len(values) > 1:
        var = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
        std = var ** 0.5
    else:
        std = 0.0
    return mean, std


def print_report(groups, metric):
    print("=== Per-round Global Model {} accuracy (configs identical except seed) ==="
          .format(metric_name(metric)))
    print()
    for key in sorted(groups, key=sort_key(groups)):
        runs = groups[key]
        args = runs[0][0]
        seeds = [run[1] for run in runs]
        accs_per_run = [run_accs(run, metric) for run in runs]
        lengths = sorted({len(accs) for accs in accs_per_run})
        finals = [accs[-1] for accs in accs_per_run if accs]
        mean, std = mean_std(finals)
        print("[{}]".format(group_label(args)))
        print("  runs: {}   seeds: {}".format(len(runs), seeds))
        print("  rounds: {}   final {}: {:.4f} +/- {:.4f}".format(
            "min {}, max {}".format(lengths[0], lengths[-1]) if lengths else "0",
            metric_name(metric).lower(), mean, std))
        if len(lengths) > 1:
            print("  NOTE: runs completed different numbers of rounds: {}".format(lengths))
        print("  config   : {}".format(", ".join("{}={}".format(k, v) for k, v in key)))
        print()


def sanitize(text):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("_")


def plot_path_for(runs, metric, out_dir, ext, used_names):
    """Build a unique plot file name for one config group."""
    args = runs[0][0]
    base = sanitize("{}_{}_{}_{}_{}".format(args.get("alg", "alg"),
                                            args.get("partition", "partition"),
                                            args.get("dataset", "dataset"),
                                            args.get("model", "model"),
                                            metric))
    candidate = "{}.{}".format(base, ext)
    index = 2
    while candidate in used_names:
        candidate = "{}_{}.{}".format(base, index, ext)
        index += 1
    used_names.add(candidate)
    return out_dir / candidate


def plot_group(runs, metric, out_path):
    """Plot one line per seed for a single configuration group."""
    args = runs[0][0]
    name = metric_name(metric)
    fig, ax = plt.subplots(figsize=(8, 5))
    for _, seed, test_accs, train_accs, _ in runs:
        accs = test_accs if metric == "test" else train_accs
        if not accs:
            continue
        ax.plot(range(1, len(accs) + 1), accs, linewidth=1.5,
                label="seed {}".format(seed))
    ax.set_xlabel("Communication round")
    ax.set_ylabel("Global Model {} accuracy".format(name))
    ax.set_title("Global Model {} accuracy per communication round\n"
                 "{} / {} / {} / {}".format(name,
                                            args.get("model", "?"),
                                            args.get("dataset", "?"),
                                            args.get("partition", "?"),
                                            args.get("alg", "?")))
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_csv(records, csv_path):
    fieldnames = ["log_file", "seed", "round", "test_acc", "train_acc"]
    with open(csv_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for _, seed, test_accs, train_accs, log_path in records:
            for idx in range(max(len(test_accs), len(train_accs))):
                writer.writerow({
                    "log_file": str(log_path),
                    "seed": seed,
                    "round": idx + 1,
                    "test_acc": test_accs[idx] if idx < len(test_accs) else "",
                    "train_acc": train_accs[idx] if idx < len(train_accs) else "",
                })
    print("Per-round results written to {}".format(csv_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("logdir", nargs="?", default="logs",
                        help="log directory to scan recursively (default: logs)")
    # parser.add_argument("--model", metavar="NAME", default=None,
    #                     help="filter by model name (e.g., simple-cnn)")
    parser.add_argument("--optimizer", '-opt', metavar="NAME", default=None,
                        help="filter by optimizer name (e.g., fedavg)")
    parser.add_argument("--metric", choices=("test", "train"), default="test",
                        help="which Global Model accuracy to plot (default: test)")
    parser.add_argument("--outdir", metavar="PATH", default="plots",
                        help="root directory for plots (default: plots)")
    parser.add_argument("--ext", metavar="EXT", default="png",
                        help="plot file extension (default: png)")
    parser.add_argument("--csv", metavar="PATH", default=None,
                        help="also write per-round results to a CSV file")
    args = parser.parse_args()

    log_root = Path(args.logdir)
    if not log_root.is_dir():
        parser.error("log directory not found: {}".format(log_root))

    records, empty, no_args = collect(log_root, args.optimizer)
    groups = group_records(records)

    if empty:
        print("Ignored {} log(s) without any Global Model accuracy line:"
              .format(len(empty)))
        for path in empty:
            print("  {}".format(path))
    if no_args:
        print("Ignored {} log(s) without a readable arguments file:"
              .format(len(no_args)))
        for path in no_args:
            print("  {}".format(path))
    if not groups:
        print("No runs with accuracy lines found under {}.".format(log_root))
        return

    n_runs = sum(len(runs) for runs in groups.values())
    out_dir = Path(args.outdir) / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    used_names = set()
    for key in sorted(groups, key=sort_key(groups)):
        runs = groups[key]
        out_path = plot_path_for(runs, args.metric, out_dir, args.ext, used_names)
        plot_group(runs, args.metric, out_path)
        print("Wrote {} ({} seed(s), {} run(s))".format(out_path, len(runs), len(runs)))

    print("Total: {} plot(s) from {} run(s) in {}.".format(len(groups), n_runs, out_dir))

    if args.csv:
        write_csv(records, args.csv)


if __name__ == "__main__":
    main()
