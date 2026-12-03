"""Continue selected architecture runs from their last checkpoints."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

from run_experiments import REPO_ROOT, launch


DEFAULT_MODELS = ("lstm", "transformer", "conformer")
MODELS = (*DEFAULT_MODELS, "transformer-positional", "conformer-positional")
MIN_LR = 1e-6


def restart_scheduler(checkpoint: dict, epochs: int, learning_rate: float) -> None:
    optimizer_states = checkpoint["optimizer_states"]
    if len(optimizer_states) != 1 or len(checkpoint["lr_schedulers"]) != 1:
        raise ValueError("Expected one optimizer and one scheduler in the checkpoint")

    groups = optimizer_states[0]["param_groups"]
    for group in groups:
        group["lr"] = learning_rate
        group["initial_lr"] = learning_rate

    # Build only the scheduler state. The real Adam moments stay in the checkpoint.
    reference_optimizer = torch.optim.Adam(
        [{"params": [torch.zeros(())]} for _ in groups], lr=learning_rate
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        reference_optimizer, T_max=epochs, eta_min=MIN_LR
    )
    checkpoint["lr_schedulers"] = [scheduler.state_dict()]
    # Give the continuation its own best-checkpoint history and output directory.
    checkpoint["callbacks"] = {}


def continue_run(name: str, args: argparse.Namespace) -> None:
    source = args.source_dir / name
    if not (source / "results.json").is_file():
        raise ValueError(f"Finish the original {name} run before continuing it")

    original_checkpoint = source / "checkpoints" / "last.ckpt"
    checkpoint = torch.load(original_checkpoint, map_location="cpu", weights_only=True)
    completed_epochs = checkpoint["epoch"] + 1
    total_epochs = completed_epochs + args.epochs

    overrides = json.loads((source / "experiment.json").read_text(encoding="utf-8"))
    replaced = ("trainer.max_epochs=", "lr_scheduler=", "optimizer.lr=")
    overrides = [option for option in overrides if not option.startswith(replaced)]
    overrides.extend(
        [
            f"trainer.max_epochs={total_epochs}",
            "lr_scheduler=cosine_annealing",
            f"lr_scheduler.scheduler.T_max={args.epochs}",
            f"lr_scheduler.scheduler.eta_min={MIN_LR}",
            f"optimizer.lr={args.restart_lr}",
        ]
    )

    run = args.output_dir / name
    print(
        f"\n{name} | epochs {completed_epochs + 1}–{total_epochs} | {original_checkpoint}",
        flush=True,
    )
    if not args.dry_run:
        config_file = run / "experiment.json"
        if config_file.exists():
            previous = json.loads(config_file.read_text(encoding="utf-8"))
            if previous != overrides:
                raise ValueError(f"{run} uses different settings. Choose --output-dir.")

        if (run / "results.json").is_file():
            print("Continuation already complete.", flush=True)
            return

        checkpoint_dir = run / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        config_file.write_text(json.dumps(overrides, indent=2) + "\n", encoding="utf-8")
        if not any(checkpoint_dir.glob("*.ckpt")):
            restart_scheduler(checkpoint, args.epochs, args.restart_lr)
            seed = checkpoint_dir / f"starting-epoch-{completed_epochs}.ckpt"
            temporary = seed.with_suffix(".tmp")
            torch.save(checkpoint, temporary)
            temporary.replace(seed)

    del checkpoint
    launch([*overrides, "train=true", "evaluate_test=false"], run, args.dry_run)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, action="append")
    parser.add_argument("--epochs", type=int, default=40, help="Additional epochs.")
    parser.add_argument("--restart-lr", type=float, default=3e-4)
    parser.add_argument(
        "--source-dir", type=Path, default=REPO_ROOT / "logs/course_experiments"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=REPO_ROOT / "logs/course_continuations"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.source_dir = args.source_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    if args.epochs < 1 or not MIN_LR < args.restart_lr < float("inf"):
        parser.error(
            f"Use at least one additional epoch and a restart LR above {MIN_LR:g}"
        )
    if args.source_dir == args.output_dir:
        parser.error("Use a separate output directory for the continuation")

    try:
        for name in args.model or DEFAULT_MODELS:
            continue_run(name, args)
    except subprocess.CalledProcessError as error:
        return error.returncode
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
