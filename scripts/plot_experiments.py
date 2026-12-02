"""Export comparison tables and epoch curves from the course experiment logs."""

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path
from statistics import mean

from run_experiments import EXPERIMENTS, GROUPS


LABELS = {
    "baseline": "TDS baseline",
    "lstm": "LSTM",
    "transformer": "Transformer",
    "conformer": "CNN–Transformer",
    "log-mel": "Log-mel",
    "linear-filterbank": "Linear filter bank",
    "gaussian-noise": "Gaussian noise",
    "speed-perturbation": "Speed perturbation",
    "tds-log-mel": "TDS + log-mel",
    "tds-linear-filterbank": "TDS + linear filter bank",
    "tds-speed-perturbation": "TDS + speed perturbation",
    "transformer-positional": "Transformer + positions",
    "conformer-positional": "CNN–Transformer + positions",
}
TAGS = {"train/CER", "train/loss", "train/loss_step", "val/loss", "val/CER"}
CURVES = {
    "sampled_train_loss": "Training CTC loss (logged batches)",
    "val_loss": "Validation CTC loss",
    "val_cer": "Validation CER (%)",
}
SUMMARY_COLUMNS = {
    "experiment": "Experiment",
    "status": "Status",
    "last_epoch": "Last epoch",
    "last_val_cer": "Last val CER (%)",
    "selected_epoch": "Selected epoch",
    "selected_val_cer": "Selected val CER (%)",
    "selected_val_loss": "Selected val CTC loss",
}


def csv_scalars(path: Path) -> Iterator[tuple[int, int, str, float]]:
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if not row.get("epoch") or not row.get("step"):
                continue
            for tag in TAGS:
                if row.get(tag):
                    yield int(float(row["epoch"])), int(row["step"]), tag, float(
                        row[tag]
                    )


def tensorboard_scalars(path: Path) -> Iterator[tuple[int, int, str, float]]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    log = EventAccumulator(str(path), size_guidance={"scalars": 0}).Reload()
    scalar_tags = set(log.Tags()["scalars"])
    if "epoch" not in scalar_tags:
        return

    epoch_events = defaultdict(list)
    for event in log.Scalars("epoch"):
        epoch_events[event.step].append(event)

    for tag in TAGS & scalar_tags:
        for event in log.Scalars(tag):
            candidates = epoch_events.get(event.step)
            if candidates:
                # Validation after fit can log a second epoch value at the same step.
                epoch = min(
                    candidates, key=lambda item: abs(item.wall_time - event.wall_time)
                )
                yield int(epoch.value), event.step, tag, event.value


def read_history(run: Path) -> list[dict]:
    history = {}
    versions = sorted(
        (run / "lightning_logs").glob("version_*"),
        key=lambda path: int(path.name.removeprefix("version_")),
    )
    for version in versions:
        csv_path = version / "metrics.csv"
        if csv_path.is_file():
            scalars = csv_scalars(csv_path)
        elif any(version.glob("events.out.tfevents.*")):
            scalars = tensorboard_scalars(version)
        else:
            continue

        completed = set()
        validation = defaultdict(dict)
        training = defaultdict(dict)
        for epoch, step, tag, value in scalars:
            if not math.isfinite(value):
                continue
            if tag == "train/CER":
                completed.add(epoch)
            elif tag in ("train/loss", "train/loss_step"):
                training[epoch][step] = value
            else:
                # Keep fit-time validation when the best checkpoint is evaluated again.
                validation[epoch].setdefault(tag, value)

        for epoch in completed:
            train_samples = training[epoch].values()
            history[epoch] = {
                "epoch": epoch + 1,
                "sampled_train_loss": mean(train_samples) if train_samples else None,
                "train_loss_samples": len(train_samples),
                "val_loss": validation[epoch].get("val/loss"),
                "val_cer": validation[epoch].get("val/CER"),
            }
    return [history[epoch] for epoch in sorted(history)]


def summarize(name: str, run: Path, history: list[dict]) -> dict:
    results_file = run / "results.json"
    selected = {}
    match = None
    if results_file.is_file():
        results = json.loads(results_file.read_text(encoding="utf-8"))
        if results.get("val_metrics"):
            selected = results["val_metrics"][0]
        match = re.match(
            r"epoch=(\d+)", Path(results.get("best_checkpoint") or "").name
        )

    last = history[-1] if history else {}
    return {
        "experiment": LABELS[name],
        "status": "Complete" if selected else "Partial" if run.is_dir() else "Pending",
        "last_epoch": last.get("epoch"),
        "last_val_cer": last.get("val_cer"),
        "selected_epoch": int(match[1]) + 1 if match else None,
        "selected_val_cer": selected.get("val/CER"),
        "selected_val_loss": selected.get("val/loss"),
    }


def write_csv(path: Path, columns: Sequence[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(rows: list[dict]) -> str:
    head = "| " + " | ".join(SUMMARY_COLUMNS.values()) + " |"
    divider = "| " + " | ".join(["---"] * len(SUMMARY_COLUMNS)) + " |"
    body = []
    for row in rows:
        values = []
        for key in SUMMARY_COLUMNS:
            value = row[key]
            values.append(
                "—"
                if value is None
                else f"{value:.2f}" if isinstance(value, float) else str(value)
            )
        body.append("| " + " | ".join(values) + " |")
    return "\n".join([head, divider, *body])


def plot_group(path: Path, title: str, runs: dict[str, list[dict]]) -> bool:
    curves = {
        key: label
        for key, label in CURVES.items()
        if any(row[key] is not None for history in runs.values() for row in history)
    }
    if not curves:
        return False

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    palette = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00")
    figure, axes = plt.subplots(
        1, len(curves), figsize=(4.3 * len(curves), 4.3), squeeze=False
    )
    legend = {}
    for axis, (metric, label) in zip(axes[0], curves.items()):
        for (name, history), color in zip(runs.items(), palette):
            points = [
                (row["epoch"], row[metric])
                for row in history
                if row[metric] is not None
            ]
            if points:
                epochs, values = zip(*points)
                (line,) = axis.plot(
                    epochs, values, color=color, marker="o", markersize=3
                )
                legend[name] = line
        axis.set(xlabel="Epoch", ylabel=label)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(axis="y", alpha=0.22)
    figure.suptitle(title, y=0.99, fontweight="semibold")
    figure.legend(
        [legend[name] for name in runs if name in legend],
        [LABELS[name] for name in runs if name in legend],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.925),
        ncol=len(legend),
        frameon=False,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.84))
    figure.savefig(path, dpi=220)
    plt.close(figure)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run_dir", type=Path, nargs="?", default=Path("logs/course_experiments")
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if not args.run_dir.is_dir():
        parser.error(f"Experiment directory missing at {args.run_dir}")
    output = args.output_dir or args.run_dir / "report"
    output.mkdir(parents=True, exist_ok=True)

    histories = {name: read_history(args.run_dir / name) for name in EXPERIMENTS}
    summaries = {
        name: summarize(name, args.run_dir / name, histories[name])
        for name in EXPERIMENTS
    }
    write_csv(
        output / "epoch_metrics.csv",
        (
            "experiment",
            "epoch",
            "sampled_train_loss",
            "train_loss_samples",
            "val_loss",
            "val_cer",
        ),
        [
            {"experiment": name, **row}
            for name, history in histories.items()
            for row in history
        ],
    )

    report = ["# EMG experiment results"]
    for group, filename, title in (
        ("architectures", "architectures", "Architecture comparison"),
        ("ablations", "data_experiments", "Preprocessing and augmentation (LSTM)"),
        (
            "tds-ablations",
            "tds_data_experiments",
            "Preprocessing and augmentation (TDS)",
        ),
        (
            "attention-positional",
            "positional_attention",
            "Positional encoding in attention models",
        ),
    ):
        names = GROUPS[group]
        rows = [summaries[name] for name in names]
        write_csv(output / f"{filename}_summary.csv", tuple(SUMMARY_COLUMNS), rows)
        report.extend([f"## {title}", markdown_table(rows)])
        plotted = plot_group(
            output / f"{filename}_curves.png",
            title,
            {name: histories[name] for name in names},
        )
        if plotted:
            report.append(f"![{title} curves]({filename}_curves.png)")
    report.append(
        "Training loss is the mean of logged batches in each completed epoch. "
        "Selected validation scores come from the saved checkpoint evaluation."
    )
    (output / "summary.md").write_text("\n\n".join(report) + "\n", encoding="utf-8")
    print(f"Reports written to {output}")


if __name__ == "__main__":
    main()
