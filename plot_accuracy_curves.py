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

With ``--compare``, runs whose configuration is identical except for the
optimizer (``alg``) and the seed are pooled per experiment (same model,
dataset, partition, and experiment settings such as ``noise`` -- different
noise values are different experiments and get separate plots): all available
optimizers of one experiment are drawn into the same plot, one line per
optimizer configuration, averaged over its seeds at every round (with a +/- std
band when several seeds exist), so optimizers can be compared directly.

A log is ignored when it contains no accuracy line at all or has no readable
matching ``*_arguments-*.json`` file. Partially finished logs are kept: their
curves simply stop at the last completed round.

Usage:
    python plot_accuracy_curves.py                          # scan ./logs recursively
    python plot_accuracy_curves.py logs/simple-cnn/mnist    # one dataset folder
    python plot_accuracy_curves.py --optimizer fedmuon      # filter by optimizer
    python plot_accuracy_curves.py --compare                # one plot per dataset/partition,
                                                            # one averaged line per optimizer
    python plot_accuracy_curves.py --compare -opt fedadamw -opt fedmuon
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
# Config key holding the optimizer/algorithm name; excluded when comparing
# optimizers so that runs differing only in the optimizer share a plot.
OPTIMIZER_KEY = "alg"
# Experiment-defining config keys: runs differing in any of these are
# different experiments and never share a comparison plot.
EXPERIMENT_KEYS = ("noise",)

ACC_LINE_RE = re.compile(r"Global Model Test accuracy:\s*([0-9]*\.?[0-9]+)\s*$")
TRAIN_ACC_LINE_RE = re.compile(r"Global Model Train accuracy:\s*([0-9]*\.?[0-9]+)\s*$")
DRIFT_LINE_RE = re.compile(r"Preconditioner Drift \(Delta_D\):\s*([0-9.eE+\-]+)")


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
    """Return (test_accs, train_accs, drifts): one entry per communication
    round, in order of appearance in the log."""
    test_accs, train_accs, drifts = [], [], []
    for line in log_path.read_text(errors="replace").splitlines():
        line = line.strip()
        test_match = ACC_LINE_RE.search(line)
        if test_match:
            test_accs.append(float(test_match.group(1)))
            continue
        train_match = TRAIN_ACC_LINE_RE.search(line)
        if train_match:
            train_accs.append(float(train_match.group(1)))
            continue
        drift_match = DRIFT_LINE_RE.search(line)
        if drift_match:
            drifts.append(float(drift_match.group(1)))
    return test_accs, train_accs, drifts


def collect(log_root, optimizer):
    """Walk the log tree and collect (args, seed, test_accs, train_accs, drifts, path)."""
    records, skipped_empty, skipped_no_args = [], [], []
    for log_path in sorted(log_root.rglob("*_log-*.log")):
        stem = log_path.name[:-len(".log")]
        args_path = log_path.with_name(stem.replace("_log-", "_arguments-") + ".json")

        if optimizer and not any(args_path.stem.startswith(name) for name in optimizer):
            continue
        try:
            test_accs, train_accs, drifts = round_accuracies(log_path)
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
        records.append((args, seed_of(args), test_accs, train_accs, drifts, log_path))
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
    if metric == "test":
        return record[2]
    if metric == "drift":
        return record[4]
    return record[3]


def metric_name(metric):
    if metric == "drift":
        return "Preconditioner drift (Delta_D)"
    return "Test" if metric == "test" else "Train"


def axis_label(metric):
    if metric == "drift":
        return "Preconditioner drift (Delta_D)"
    return "Global Model {} accuracy".format(metric_name(metric))


def round_metric_title(metric):
    if metric == "drift":
        return "Preconditioner drift per communication round"
    return "Global Model {} accuracy per communication round".format(metric_name(metric))


def mean_std(values):
    mean = sum(values) / len(values)
    if len(values) > 1:
        var = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
        std = var ** 0.5
    else:
        std = 0.0
    return mean, std


def print_report(groups, metric):
    print("=== Per-round {} ===".format(round_metric_title(metric)))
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


def experiment_values(args):
    """Values of the experiment-defining keys present in a run's config."""
    return tuple((k, args[k]) for k in EXPERIMENT_KEYS if k in args)


def experiments_vary(records):
    """True when any experiment-defining key takes more than one value across
    the collected runs."""
    return any(len({repr(record[0].get(k)) for record in records}) > 1
               for k in EXPERIMENT_KEYS)


def experiment_suffix(args):
    """File-name fragment describing a run's experiment settings."""
    return "".join("_{}-{}".format(k, sanitize(v)) for k, v in experiment_values(args))


def unique_path(base, ext, out_dir, used_names):
    """Return ``out_dir/base.ext``, appending a counter when already used."""
    candidate = "{}.{}".format(base, ext)
    index = 2
    while candidate in used_names:
        candidate = "{}_{}.{}".format(base, index, ext)
        index += 1
    used_names.add(candidate)
    return out_dir / candidate


def plot_path_for(runs, metric, out_dir, ext, used_names, split=False):
    """Build a unique plot file name for one config group; ``split`` appends
    the experiment settings when they vary across the scanned runs."""
    args = runs[0][0]
    base = sanitize("{}_{}_{}_{}_{}".format(args.get("alg", "alg"),
                                            args.get("partition", "partition"),
                                            args.get("dataset", "dataset"),
                                            args.get("model", "model"),
                                            metric))
    if split:
        base += experiment_suffix(args)
    return unique_path(base, ext, out_dir, used_names)


def comparison_plot_path(args, metric, out_dir, ext, used_names):
    """Build a unique plot file name for one optimizer-comparison group."""
    base = sanitize("compare_{}_{}_{}_{}".format(args.get("dataset", "dataset"),
                                                 args.get("partition", "partition"),
                                                 args.get("model", "model"),
                                                 metric))
    base += experiment_suffix(args)
    return unique_path(base, ext, out_dir, used_names)


def plot_group(runs, metric, out_path, split=False):
    """Plot one line per seed for a single configuration group."""
    args = runs[0][0]
    fig, ax = plt.subplots(figsize=(8, 5))
    for record in runs:
        values = run_accs(record, metric)
        if not values:
            continue
        ax.plot(range(1, len(values) + 1), values, linewidth=1.5,
                label="seed {}".format(record[1]))
    if metric == "drift":
        ax.set_yscale("log")
    ax.set_xlabel("Communication round")
    ax.set_ylabel(axis_label(metric))
    scope = "{} / {} / {} / {}".format(args.get("model", "?"),
                                       args.get("dataset", "?"),
                                       args.get("partition", "?"),
                                       args.get("alg", "?"))
    if split:
        scope += " / " + " / ".join("{}={}".format(k, v)
                                    for k, v in experiment_values(args))
    ax.set_title("{}\n{}".format(round_metric_title(metric), scope))
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def comparison_buckets(records):
    """Bucket records into optimizer-comparison plots.

    Runs whose config is identical except for the seed are pooled into one
    entry (one averaged curve per optimizer configuration); entries from the
    same experiment (model, dataset, partition, and the experiment-defining
    keys such as ``noise``) share a single plot. Returns a dict mapping the
    experiment key -> [(config_key, runs), ...].
    """
    config_groups = {}
    for record in records:
        config_groups.setdefault(config_key(record[0]), []).append(record)
    buckets = {}
    for key, runs in config_groups.items():
        args = runs[0][0]
        plot_key = (str(args.get("model", "?")),
                    str(args.get("dataset", "?")),
                    str(args.get("partition", "?")))
        plot_key += tuple("{}={}".format(k, v) for k, v in experiment_values(args))
        buckets.setdefault(plot_key, []).append((key, runs))
    for entries in buckets.values():
        entries.sort(key=lambda entry: (str(entry[1][0][0].get(OPTIMIZER_KEY, "")),
                                        repr(entry[0])))
    return buckets


def comparison_labels(entries):
    """Legend label per entry: the optimizer name, plus the config values that
    distinguish entries sharing the same optimizer, plus the seed count."""
    by_alg = {}
    for _, runs in entries:
        args = runs[0][0]
        by_alg.setdefault(str(args.get(OPTIMIZER_KEY, "?")), []).append(args)
    labels = []
    for _, runs in entries:
        args = runs[0][0]
        alg = str(args.get(OPTIMIZER_KEY, "?"))
        siblings = by_alg[alg]
        parts = [alg]
        if len(siblings) > 1:
            differing = [k for k in sorted(args)
                         if k not in SEED_KEYS and k != OPTIMIZER_KEY
                         and len({repr(s.get(k)) for s in siblings}) > 1]
            if differing:
                parts.append(" ".join("{}={}".format(k, args.get(k)) for k in differing))
        n_seeds = len(runs)
        parts.append("({} seed{})".format(n_seeds, "" if n_seeds == 1 else "s"))
        labels.append(" ".join(parts))
    return labels


def mean_curve(accs_per_run):
    """Average runs point-wise; runs may have stopped at different rounds, so
    each round is averaged over the runs that completed it."""
    n_rounds = max(len(accs) for accs in accs_per_run)
    means, stds = [], []
    for idx in range(n_rounds):
        values = [accs[idx] for accs in accs_per_run if len(accs) > idx]
        mean, std = mean_std(values)
        means.append(mean)
        stds.append(std)
    return means, stds


def final_mean_accs(entry, metric):
    """Mean final accuracy across one comparison entry's runs (each run's own
    last round); -inf when the entry has no accuracies for the metric."""
    finals = [run_accs(run, metric)[-1] for run in entry[1] if run_accs(run, metric)]
    return mean_std(finals)[0] if finals else float("-inf")


def plot_comparison(entries, labels, metric, out_path, band=True):
    """One plot per (model, dataset, partition): one seed-averaged line per
    optimizer configuration, best-performing drawn last and legend sorted
    best-first."""
    args = entries[0][1][0][0]
    fig, ax = plt.subplots(figsize=(8, 5))
    # Draw worst -> best so the best curve sits on top; reverse for the legend.
    for index in sorted(range(len(entries)),
                        key=lambda i: final_mean_accs(entries[i], metric)):
        runs = entries[index][1]
        accs_per_run = [accs for accs in (run_accs(run, metric) for run in runs) if accs]
        if not accs_per_run:
            continue
        means, stds = mean_curve(accs_per_run)
        rounds = range(1, len(means) + 1)
        line, = ax.plot(rounds, means, linewidth=1.8, label=labels[index])
        if band and len(accs_per_run) > 1:
            ax.fill_between(rounds,
                            [m - s for m, s in zip(means, stds)],
                            [m + s for m, s in zip(means, stds)],
                            color=line.get_color(), alpha=0.15, linewidth=0)
    if metric == "drift":
        ax.set_yscale("log")
    ax.set_xlabel("Communication round")
    ax.set_ylabel(axis_label(metric))
    scope = "{} / {} / {}".format(args.get("model", "?"),
                                  args.get("dataset", "?"),
                                  args.get("partition", "?"))
    extras = " / ".join("{}={}".format(k, v) for k, v in experiment_values(args))
    if extras:
        scope += " / " + extras
    ax.set_title("{}\n(mean over seeds) {}".format(round_metric_title(metric), scope))
    ax.grid(True, alpha=0.3)
    handles, legend_labels = ax.get_legend_handles_labels()
    ax.legend(handles=handles[::-1], labels=legend_labels[::-1], loc="lower right")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def print_comparison_report(buckets, metric):
    print("=== Optimizer comparison: {} (seeds averaged per round) ==="
          .format(round_metric_title(metric)))
    print()
    for plot_key in sorted(buckets):
        entries = buckets[plot_key]
        labels = comparison_labels(entries)
        print("[{}]".format("/".join(plot_key)))
        ranked = sorted(range(len(entries)),
                        key=lambda i: final_mean_accs(entries[i], metric), reverse=True)
        for index in ranked:
            accs_per_run = [run_accs(run, metric) for run in entries[index][1]]
            lengths = sorted({len(accs) for accs in accs_per_run if accs})
            finals = [accs[-1] for accs in accs_per_run if accs]
            mean, std = mean_std(finals) if finals else (float("nan"), float("nan"))
            rounds_desc = (str(lengths[0]) if len(lengths) == 1
                           else "{}..{}".format(lengths[0], lengths[-1])) if lengths else "0"
            print("  {:<34} rounds: {:<8} final: {:.4f} +/- {:.4f}".format(
                labels[index], rounds_desc, mean, std))
        print()


def run_comparison(records, args, out_dir):
    """Create one optimizer-comparison plot per (model, dataset, partition)."""
    buckets = comparison_buckets(records)
    used_names = set()
    for plot_key in sorted(buckets):
        entries = buckets[plot_key]
        labels = comparison_labels(entries)
        out_path = comparison_plot_path(entries[0][1][0][0], args.metric,
                                        out_dir, args.ext, used_names)
        plot_comparison(entries, labels, args.metric, out_path, band=not args.no_band)
        n_runs = sum(len(runs) for _, runs in entries)
        print("Wrote {} ({} optimizer config(s), {} run(s))".format(
            out_path, len(entries), n_runs))
    print()
    print_comparison_report(buckets, args.metric)
    print("Total: {} comparison plot(s) from {} run(s) in {}.".format(
        len(buckets), len(records), out_dir))


def write_csv(records, csv_path):
    fieldnames = ["log_file", "seed", "round", "test_acc", "train_acc", "drift"]
    with open(csv_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for _, seed, test_accs, train_accs, drifts, log_path in records:
            for idx in range(max(len(test_accs), len(train_accs), len(drifts))):
                writer.writerow({
                    "log_file": str(log_path),
                    "seed": seed,
                    "round": idx + 1,
                    "test_acc": test_accs[idx] if idx < len(test_accs) else "",
                    "train_acc": train_accs[idx] if idx < len(train_accs) else "",
                    "drift": drifts[idx] if idx < len(drifts) else "",
                })
    print("Per-round results written to {}".format(csv_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("logdir", nargs="?", default="logs",
                        help="log directory to scan recursively (default: logs)")
    # parser.add_argument("--model", metavar="NAME", default=None,
    #                     help="filter by model name (e.g., simple-cnn)")
    parser.add_argument("--optimizer", '-opt', metavar="NAME", action="append", default=None,
                        help="filter by optimizer name; repeat to filter several "
                             "(e.g., -opt fedadamw -opt fedmuon)")
    parser.add_argument("--compare", action="store_true",
                        help="compare optimizers: for each dataset/partition draw all "
                             "available optimizers into one plot, averaging seeds "
                             "per round")
    parser.add_argument("--no-band", action="store_true",
                        help="with --compare: hide the +/- std band around the averaged curves")
    parser.add_argument("--metric", choices=("test", "train", "drift"), default="test",
                        help="which per-round metric to plot (default: test; "
                             "'drift' = preconditioner drift Delta_D, requires "
                             "--track_precond_drift runs)")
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
    if not records:
        print("No runs with accuracy lines found under {}.".format(log_root))
        return

    out_dir = Path(args.outdir) / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.compare:
        run_comparison(records, args, out_dir)
    else:
        split = experiments_vary(records)
        groups = group_records(records)
        used_names = set()
        for key in sorted(groups, key=sort_key(groups)):
            runs = groups[key]
            out_path = plot_path_for(runs, args.metric, out_dir, args.ext,
                                     used_names, split)
            plot_group(runs, args.metric, out_path, split=split)
            print("Wrote {} ({} seed(s), {} run(s))".format(out_path, len(runs), len(runs)))
        print("Total: {} plot(s) from {} run(s) in {}.".format(len(groups), len(records), out_dir))

    if args.csv:
        write_csv(records, args.csv)


if __name__ == "__main__":
    main()
