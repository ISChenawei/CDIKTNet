"""Train or evaluate the supervised initialization stage of CDIKTNet."""

import argparse
import math
import os
from pathlib import Path
import random
import tempfile


DIRECTIONS = {
    "d2s": "d2s",
    "s2d": "s2d",
    "drone-to-satellite": "d2s",
    "satellite-to-drone": "s2d",
}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("university1652", "sues200"), required=True)
    parser.add_argument("--data-root", type=Path, required=True, help="Root of the chosen dataset")
    parser.add_argument("--altitude", type=int, choices=(150, 200, 250, 300), default=150, help="SUES-200 altitude in metres")
    parser.add_argument("--direction", choices=DIRECTIONS, default="drone-to-satellite", help="Retrieval direction")
    parser.add_argument(
        "--eval-only", "--only-test", dest="only_test", action="store_true",
        help="Evaluate without loading any training data",
    )
    parser.add_argument("--checkpoint", type=Path, help="Stage 1 checkpoint for evaluation")
    parser.add_argument("--skip-eval", action="store_true", help="Train with only the native training folders")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/stage1"))

    parser.add_argument("--label-ratio", type=float, default=0.02, help="Fraction of native training pairs to use")
    parser.add_argument("--subset-seed", type=int, default=23, help="Seed for choosing paired image indices")
    parser.add_argument("--seed", type=int, default=1, help="Seed for model training and data augmentation")
    parser.add_argument(
        "--unique-locations",
        action="store_true",
        help="Use one pair per location per batch and skip a tail that contains only one location",
    )
    parser.add_argument("--num-workers", type=int, default=0 if os.name == "nt" else 4)
    parser.add_argument("--backbone", choices=("base", "tiny"), help="ConvNeXt variant (default: base for training, inferred for evaluation)")
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True, help="Initialize training from ImageNet weights")
    parser.add_argument("--image-size", "--img-size", dest="img_size", type=int, default=384)
    parser.add_argument("--device", default="auto", help="Device, e.g. cuda:0 or cpu (auto uses CUDA when available)")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True, help="Use mixed precision on CUDA")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", "--batch-size-eval", dest="batch_size_eval", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--warmup-fraction", type=float, default=0.1)
    parser.add_argument("--clip-grad", type=float, default=100.0)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--weight-infonce", type=float, default=1.0)
    parser.add_argument("--weight-dsa", type=float, default=0.6)
    parser.add_argument("--weight-cls", type=float, default=0.1)
    return parser


def parse_config(argv=None):
    parser = build_parser()
    config = parser.parse_args(argv)
    if config.only_test != bool(config.checkpoint):
        parser.error("--eval-only and --checkpoint must be used together.")
    if config.only_test and config.skip_eval:
        parser.error("--skip-eval applies to training only.")
    if config.checkpoint and not config.checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {config.checkpoint}")
    if not config.data_root.is_dir():
        parser.error(f"Dataset root does not exist: {config.data_root}")
    if not 0 < config.label_ratio <= 1:
        parser.error("--label-ratio must be greater than 0 and at most 1.")
    if not 0 <= config.subset_seed < 2**32 or not 0 <= config.seed < 2**32:
        parser.error("Seeds must be nonnegative integers smaller than 2**32.")
    if config.img_size < 64 or config.img_size % 32 != 0:
        parser.error("--image-size must be a multiple of 32 and at least 64.")
    if config.batch_size < 2 or config.batch_size_eval < 1 or config.epochs < 1 or config.num_workers < 0:
        parser.error("Use positive epoch and evaluation batch sizes, a training batch size of at least two and nonnegative workers.")
    if not 0 <= config.warmup_fraction < 1 or not 0 <= config.label_smoothing <= 1:
        parser.error("Use --warmup-fraction in [0, 1) and --label-smoothing in [0, 1].")
    if not math.isfinite(config.lr) or config.lr <= 0 or not math.isfinite(config.clip_grad) or config.clip_grad < 0:
        parser.error("Use a positive learning rate and a nonnegative clipping threshold.")
    weights = (config.weight_infonce, config.weight_dsa, config.weight_cls)
    if any(not math.isfinite(weight) or weight < 0 for weight in weights) or not any(weights):
        parser.error("Use nonnegative loss weights with at least one positive weight.")
    config.direction = DIRECTIONS[config.direction]
    config.data_root = config.data_root.resolve()
    return parser, config


def save_checkpoint(model, destination, torch):
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
            temporary_path = Path(temporary.name)
            torch.save(model.state_dict(), temporary)
        temporary_path.replace(destination)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def evaluate_checkpoint(config, loaders, device, use_amp, torch, model_class, evaluate):
    checkpoint = torch.load(config.checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("The checkpoint must contain a PyTorch state dict.")
    state = checkpoint.get("state_dict", checkpoint.get("model", checkpoint.get("model_state_dict", checkpoint)))
    if not isinstance(state, dict):
        raise ValueError("The checkpoint must contain a PyTorch state dict.")
    prefix = "model_1.convnext."
    normalized = {name.removeprefix("module."): tensor for name, tensor in state.items()}
    backbone_state = {name[len(prefix) :]: tensor for name, tensor in normalized.items() if name.startswith(prefix)}
    stem = backbone_state.get("downsample_layers.0.0.weight")
    if not torch.is_tensor(stem) or stem.ndim != 4 or stem.shape[0] not in (96, 128):
        raise ValueError("The checkpoint does not contain a supported CDIKTNet ConvNeXt backbone.")
    variant = {96: "tiny", 128: "base"}[stem.shape[0]]
    if config.backbone and config.backbone != variant:
        raise ValueError(f"Checkpoint backbone is {variant}, whereas --backbone is {config.backbone}.")
    model = model_class(1, config.img_size, variant, pretrained=False)
    model.model_1.convnext.load_state_dict(backbone_state)
    print(f"Loaded ConvNeXt {variant} from {config.checkpoint}")
    evaluate(model.to(device), *loaders, device, use_amp)


def run(config):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    from stage1.dataset.university import (
        DistinctLocationBatches,
        EvaluationImages,
        PairedImages,
        evaluation_transform,
        seed_train_worker,
        select_pairs,
        split_paths,
        training_transform,
        write_pair_manifest,
    )
    from stage1.evaluate.university import evaluate
    from stage1.hand_convnext.model import SupervisedModel
    from stage1.trainer import train_epoch

    device = torch.device(config.device if config.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable.")
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Stage 1 supports CPU and CUDA devices.")
    use_amp = config.amp and device.type == "cuda"
    loader_options = {"num_workers": config.num_workers, "pin_memory": device.type == "cuda"}
    train_root, test_root = split_paths(config.data_root, config.dataset, config.altitude)
    eval_loaders = None
    if not config.skip_eval:
        query_view, gallery_view = ("drone", "satellite") if config.direction == "d2s" else ("satellite", "drone")
        transform = evaluation_transform(config.img_size)
        query = EvaluationImages(test_root / f"query_{query_view}", transform)
        gallery = EvaluationImages(test_root / f"gallery_{gallery_view}", transform)
        print(f"Retrieval {config.direction}: {len(query)} queries, {len(gallery)} gallery images")
        eval_loaders = tuple(DataLoader(dataset, batch_size=config.batch_size_eval, **loader_options) for dataset in (query, gallery))

    if config.only_test:
        evaluate_checkpoint(config, eval_loaders, device, use_amp, torch, SupervisedModel, evaluate)
        return

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    pairs, total_pairs, num_classes = select_pairs(train_root, config.label_ratio, config.subset_seed)
    print(f"Selected {len(pairs)}/{total_pairs} labeled pairs across {len({pair.location for pair in pairs})} locations")
    dataset = PairedImages(pairs, training_transform(config.img_size, True), training_transform(config.img_size, False), 0.5)
    dataset.seed_augmentations(config.seed)
    loader_options.update(generator=torch.Generator().manual_seed(config.seed), worker_init_fn=seed_train_worker)
    if config.unique_locations:
        batch_sampler = DistinctLocationBatches(pairs, config.batch_size, config.seed)
        train_loader = DataLoader(dataset, batch_sampler=batch_sampler, **loader_options)
    else:
        train_loader = DataLoader(
            dataset,
            batch_size=config.batch_size,
            shuffle=True,
            drop_last=len(dataset) % config.batch_size == 1,
            **loader_options,
        )

    output = config.output_dir
    end_path = output / "weights_end.pth"
    best_path = output / "weights_best.pth"
    manifest_path = output / "labeled_pairs.csv"
    if any(path.exists() for path in (end_path, best_path, manifest_path)):
        raise ValueError(f"Existing Stage 1 outputs found. Choose a new --output-dir instead of overwriting {output}.")

    model = SupervisedModel(num_classes, config.img_size, config.backbone or "base", config.pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
    total_steps = config.epochs * len(train_loader)
    warmup_steps = int(total_steps * config.warmup_fraction)

    def learning_rate_scale(step):
        if step < warmup_steps:
            return step / warmup_steps
        phase = min(1.0, (step - warmup_steps) / (total_steps - warmup_steps))
        return 0.5 * (1 + math.cos(math.pi * phase))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_scale)
    scaler = torch.amp.GradScaler("cuda", init_scale=2.0**10, enabled=use_amp)
    output.mkdir(parents=True, exist_ok=True)
    try:
        write_pair_manifest(pairs, config.data_root, manifest_path)
    except FileExistsError as error:
        raise ValueError(f"Stage 1 output directory was claimed by another run: {output}") from error
    best_recall = -1.0
    for epoch in range(1, config.epochs + 1):
        losses = train_epoch(model, train_loader, optimizer, scheduler, scaler, device, config)
        print(f"Epoch {epoch}/{config.epochs}: " + " | ".join(f"{name} {value:.4f}" for name, value in losses.items()))
        save_checkpoint(model, end_path, torch)
        if eval_loaders is not None:
            metrics = evaluate(model, *eval_loaders, device, use_amp)
            if metrics["r1"] > best_recall:
                best_recall = metrics["r1"]
                save_checkpoint(model, best_path, torch)
    print(f"Stage 1 checkpoint: {end_path.resolve()}")
    print(f"Labeled pair manifest: {manifest_path.resolve()}")


def main(argv=None):
    parser, config = parse_config(argv)
    try:
        run(config)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
