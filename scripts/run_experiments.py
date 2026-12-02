"""Run the C147 architecture and data experiments sequentially."""

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]

EXPERIMENTS = {
    "baseline": ("model=tds_conv_ctc",),
    "lstm": ("model=lstm_ctc",),
    "transformer": ("model=transformer_ctc",),
    "conformer": ("model=conformer_ctc",),
    "log-mel": ("model=lstm_ctc", "transforms=log_mel_spectrogram"),
    "linear-filterbank": ("model=lstm_ctc", "transforms=log_linear_filterbank"),
    "gaussian-noise": ("model=lstm_ctc", "augmentation=gaussian_noise"),
    "speed-perturbation": ("model=lstm_ctc", "augmentation=speed_perturbation"),
    "tds-log-mel": ("model=tds_conv_ctc", "transforms=log_mel_spectrogram"),
    "tds-linear-filterbank": (
        "model=tds_conv_ctc",
        "transforms=log_linear_filterbank",
    ),
    "tds-speed-perturbation": ("model=tds_conv_ctc", "augmentation=speed_perturbation"),
    "transformer-positional": ("model=transformer_positional_ctc",),
    "conformer-positional": ("model=conformer_positional_ctc",),
}
GROUPS = {
    "architectures": ("baseline", "lstm", "transformer", "conformer"),
    "ablations": (
        "lstm",
        "log-mel",
        "linear-filterbank",
        "gaussian-noise",
        "speed-perturbation",
    ),
    "tds-ablations": (
        "baseline",
        "tds-log-mel",
        "tds-linear-filterbank",
        "tds-speed-perturbation",
    ),
    "attention-positional": (
        "transformer",
        "transformer-positional",
        "conformer",
        "conformer-positional",
    ),
    "all": tuple(EXPERIMENTS),
}


def path_override(key: str, path: Path) -> str:
    return f"{key}={json.dumps(str(path), ensure_ascii=False)}"


def launch(overrides: list[str], output_dir: Path, dry_run: bool) -> None:
    command = [
        sys.executable,
        "-m",
        "emg2qwerty.train",
        *overrides,
        path_override("hydra.run.dir", output_dir),
    ]
    print(shlex.join(command), flush=True)
    if not dry_run:
        subprocess.run(command, cwd=REPO_ROOT, check=True)


def run_experiment(name: str, args: argparse.Namespace) -> None:
    run_dir = args.output_dir / name
    config_file = run_dir / "experiment.json"
    results_file = run_dir / "results.json"
    overrides = [
        "user=single_user",
        f"seed={args.seed}",
        f"batch_size={args.batch_size}",
        f"num_workers={args.num_workers}",
        f"trainer.accelerator={args.accelerator}",
        f"trainer.max_epochs={args.epochs}",
        path_override("dataset.root", args.data_root),
        *EXPERIMENTS[name],
    ]
    if args.scheduler:
        overrides.append(f"lr_scheduler={args.scheduler}")

    print(f"\n{name}", flush=True)
    if not args.dry_run:
        if config_file.exists():
            saved_overrides = json.loads(config_file.read_text(encoding="utf-8"))
            if saved_overrides != overrides:
                raise ValueError(
                    f"{run_dir} uses different settings. Choose --output-dir."
                )
        else:
            run_dir.mkdir(parents=True, exist_ok=True)
            config_file.write_text(
                json.dumps(overrides, indent=2) + "\n", encoding="utf-8"
            )

        if results_file.is_file():
            results = json.loads(results_file.read_text(encoding="utf-8"))
            cer = results["val_metrics"][0]["val/CER"]
            print(
                f"Already completed. Validation CER {cer:.2f}%. {results_file}",
                flush=True,
            )
            return

    launch([*overrides, "train=true", "evaluate_test=false"], run_dir, args.dry_run)


def test_experiment(name: str, args: argparse.Namespace) -> None:
    run_dir = args.output_dir / name
    results_file = run_dir / "results.json"
    if not results_file.is_file():
        raise ValueError(
            f"Finish the validation run for {name} first. Missing {results_file}."
        )

    results = json.loads(results_file.read_text(encoding="utf-8"))
    checkpoint = Path(results["best_checkpoint"])
    if not checkpoint.is_file():
        raise ValueError(f"The best checkpoint for {name} is missing at {checkpoint}.")

    overrides = json.loads((run_dir / "experiment.json").read_text(encoding="utf-8"))
    launch(
        [
            *overrides,
            "train=false",
            "evaluate_test=true",
            path_override("checkpoint", checkpoint),
        ],
        run_dir / "test",
        args.dry_run,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", choices=(*GROUPS, *EXPERIMENTS))
    parser.add_argument(
        "--dry-run", action="store_true", help="Print commands without launching."
    )
    parser.add_argument(
        "--test", action="store_true", help="Test one completed experiment."
    )
    parser.add_argument(
        "--output-dir", type=Path, default=REPO_ROOT / "logs/course_experiments"
    )

    training = parser.add_argument_group(
        "training options (saved and reused for --test)"
    )
    training.add_argument("--data-root", type=Path, default=REPO_ROOT / "data")
    training.add_argument(
        "--accelerator", choices=("gpu", "cpu", "mps", "auto"), default="gpu"
    )
    training.add_argument("--epochs", type=int, default=40)
    training.add_argument("--batch-size", type=int, default=32)
    training.add_argument("--num-workers", type=int, default=4)
    training.add_argument("--seed", type=int, default=1501)
    training.add_argument("--scheduler", help="Use a config from config/lr_scheduler.")

    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    args.data_root = args.data_root.resolve()
    if args.test and args.selection not in EXPERIMENTS:
        parser.error("--test takes one experiment name")
    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0:
        parser.error(
            "epochs and batch size must be positive, and workers must be nonnegative"
        )
    if not args.test and not args.dry_run and not args.data_root.is_dir():
        parser.error(f"Dataset directory missing at {args.data_root}. Set --data-root.")

    try:
        if args.test:
            test_experiment(args.selection, args)
        else:
            for name in GROUPS.get(args.selection, (args.selection,)):
                run_experiment(name, args)
    except subprocess.CalledProcessError as error:
        return error.returncode
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
