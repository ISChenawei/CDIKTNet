"""Adapt a Stage 1 or Stage 2 checkpoint on unlabeled drone/satellite imagery."""

import argparse
import os
from pathlib import Path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("university1652", "sues200", "denseuav"), required=True)
    parser.add_argument("--data-root", type=Path, required=True, help="Root of the selected dataset")
    parser.add_argument("--train-root", type=Path, help="Prepared Stage 2 training pool containing drone/ and satellite/")
    parser.add_argument("--test-root", type=Path, help="Override the folder containing the query and gallery views")
    parser.add_argument("--altitude", type=int, choices=(150, 200, 250, 300), default=150, help="SUES-200 altitude in meters")
    parser.add_argument("--direction", choices=("drone-to-satellite", "satellite-to-drone", "d2s", "s2d"),
                        default="drone-to-satellite")
    parser.add_argument("--init-checkpoint", "--stage1-checkpoint", dest="init_checkpoint", type=Path,
                        help="Stage 1 or a previous Stage 2 checkpoint for adaptation")
    parser.add_argument("--labeled-pairs", type=Path, help="Stage 1 CSV split for an already expanded legacy training pool")
    parser.add_argument("--eval-only", "--only-test", dest="eval_only", action="store_true",
                        help="Evaluate checkpoint retrieval performance")
    parser.add_argument("--checkpoint", type=Path, help="Stage 1 or Stage 2 weights for --eval-only")
    parser.add_argument("--backbone", choices=("convnext_base", "convnext_tiny"), help="Default: infer from checkpoint")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/stage2"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size per view")
    parser.add_argument("--eval-batch-size", "--batch-size-eval", dest="eval_batch_size", type=int, default=64,
                        help="Batch size for feature extraction and retrieval")
    parser.add_argument("--image-size", "--img-size", dest="image_size", type=int, default=384)
    parser.add_argument("--workers", "--num-workers", dest="workers", type=int, default=0 if os.name == "nt" else 4)
    parser.add_argument("--device", help="Torch device, default: CUDA if available, otherwise CPU")
    parser.add_argument("--gpu-ids", type=int, nargs="+", help="Optional CUDA device IDs for data parallel training")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True,
                        help="Enable bfloat16 autocast on supported CUDA hardware")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.00025)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--step-size", type=int, default=20, help="SGD learning-rate decay interval in epochs")
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--momentum", type=float, default=0.2, help="Initial cluster memory momentum")
    parser.add_argument("--use-hard", action="store_true", help="Update prototypes with the least similar batch instance")
    parser.add_argument("--k1", type=int, default=30, help="Reranking neighborhood size")
    parser.add_argument("--k2", type=int, default=6, help="Reranking query expansion size")
    parser.add_argument("--eps-drone", type=float, default=0.40)
    parser.add_argument("--eps-satellite", type=float, default=0.30)
    parser.add_argument("--min-samples", type=int, default=4, help="DBSCAN minimum neighborhood size")
    parser.add_argument("--num-instances", type=int, default=4, help="Training instances per pseudo-identity")
    parser.add_argument("--satellite-repeats", type=int, help="Set to 1 to acknowledge satellite copies in an already expanded legacy pool")
    parser.add_argument("--iters", "--iterations-per-epoch", dest="iters", type=int, default=1,
                        help="Optimizer steps per epoch (0 uses the drone sampler length)")
    parser.add_argument("--neighbor-start", type=int, default=1, help="Zero-based epoch for within-view neighbor loss")
    parser.add_argument("--cross-view-start", type=int, default=10, help="Zero-based epoch for cross-view neighbor loss")
    parser.add_argument("--shared-memory-start", type=int, default=20, help="Zero-based epoch for a shared cluster memory")
    parser.add_argument("--eval-every", type=int, default=0, help="Evaluate after N epochs and at the end (0 disables during training)")
    config = parser.parse_args(argv)
    config.direction = {"d2s": "drone-to-satellite", "s2d": "satellite-to-drone"}.get(config.direction, config.direction)

    checkpoint = config.checkpoint if config.eval_only else config.init_checkpoint
    if checkpoint is None:
        parser.error("--eval-only requires --checkpoint" if config.eval_only else "training requires --init-checkpoint")
    if (config.checkpoint is not None) == (config.init_checkpoint is not None):
        parser.error("provide only the checkpoint option for the selected mode")
    if not checkpoint.is_file():
        parser.error(f"checkpoint is not a file: {checkpoint}")
    if config.image_size < 32:
        parser.error("--image-size must be at least 32")
    for option in ("epochs", "batch_size", "eval_batch_size", "step_size", "k1", "k2", "min_samples", "num_instances"):
        if getattr(config, option) < 1:
            parser.error(f"--{option.replace('_', '-')} must be positive")
    for option in ("workers", "iters", "neighbor_start", "cross_view_start", "shared_memory_start", "eval_every"):
        if getattr(config, option) < 0:
            parser.error(f"--{option.replace('_', '-')} must be nonnegative")
    if config.satellite_repeats is not None and config.satellite_repeats < 1:
        parser.error("--satellite-repeats must be positive")
    if config.lr <= 0 or config.temperature <= 0 or not 0 <= config.momentum < 1:
        parser.error("learning rate and temperature must be positive, and momentum must be between 0 and 1")
    if not 0 < config.eps_drone < 1 or not 0 < config.eps_satellite < 1:
        parser.error("DBSCAN eps values must be between 0 and 1")
    return config


def main(argv=None):
    config = parse_args(argv)
    from stage2.pipeline import run

    try:
        run(config)
    except (ValueError, OSError) as error:
        raise SystemExit(f"Stage 2: {error}") from error


if __name__ == "__main__":
    main()
