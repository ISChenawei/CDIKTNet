"""Stage 2 data, pseudo-label refresh, training, and retrieval evaluation."""

import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import PseudoIdentitySampler, ViewImages, adaptation_images, retrieval_data, transforms
from .model import load_adaptation_model
from stage1.evaluate.university import evaluate


SATELLITE_REPEATS = {"university1652": 49, "sues200": 49, "denseuav": 2}


def resolve_device(config):
    if config.gpu_ids and len(set(config.gpu_ids)) != len(config.gpu_ids):
        raise ValueError("--gpu-ids must list distinct CUDA devices")
    default_device = f"cuda:{config.gpu_ids[0]}" if config.gpu_ids else "cuda" if torch.cuda.is_available() else "cpu"
    try:
        device = torch.device(default_device if config.device in (None, "auto") else config.device)
    except RuntimeError as error:
        raise ValueError(f"Invalid PyTorch device: {config.device}") from error
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("--device supports CPU and CUDA")
    if device.type == "cuda":
        index = device.index if device.index is not None else config.gpu_ids[0] if config.gpu_ids else 0
        ids = config.gpu_ids or [index]
        if index != ids[0] or any(not 0 <= gpu < torch.cuda.device_count() for gpu in ids):
            raise ValueError("Specify available CUDA device IDs with --device matching the first --gpu-ids entry")
        device = torch.device("cuda", index)
    elif config.gpu_ids:
        raise ValueError("--gpu-ids requires a CUDA device")
    return device


def loader(dataset, config, batch_size, *, sampler=None):
    return DataLoader(dataset, batch_size=batch_size, num_workers=config.workers,
                      sampler=sampler, pin_memory=config.device.type == "cuda")


@torch.inference_mode()
def encode_unlabeled(model, data, config):
    model.eval()
    features = []
    for images, _ in tqdm(data, desc="Extracting descriptors"):
        images = images.to(config.device, non_blocking=True)
        with torch.autocast(device_type=config.device.type, enabled=config.use_amp, dtype=torch.bfloat16):
            embedding = (model(images).float() + model(images.flip((3,))).float()) / 2
        features.append(embedding.cpu())
    return torch.cat(features)


def save_weights(model, destination):
    plain_model = model.module if isinstance(model, nn.DataParallel) else model
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=f".{destination.name}.", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(plain_model.state_dict(), temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def fit(model, images, eval_loaders, clean, augmented, config):
    import faiss

    from .clustering import centroids, cluster, shared_satellite_labels
    from .trainer import ClusterMemory, DualHorizonMemory, train_epoch

    faiss.omp_set_num_threads(torch.get_num_threads())
    repeats = {"drone": 1, "satellite": config.satellite_repeats or SATELLITE_REPEATS[config.dataset]}
    extract_loaders = {view: loader(ViewImages(paths, clean), config, config.eval_batch_size)
                       for view, paths in images.items()}
    for view, paths in images.items():
        print(f"{view}: {len(paths)} source images, {len(paths) * repeats[view]} adaptation observations")

    optimizer = torch.optim.SGD(model.parameters(), lr=config.lr, momentum=0.9, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=config.step_size, gamma=0.1)
    best_r1 = -1
    for epoch in range(config.epochs):
        features, labels, banks = {}, {}, {}
        momentum = config.momentum if epoch == 0 else 0.1
        for view, extract_loader in extract_loaders.items():
            descriptors = encode_unlabeled(model, extract_loader, config)
            features[view] = descriptors if repeats[view] == 1 else descriptors.repeat_interleave(repeats[view], dim=0)
            eps = config.eps_drone if view == "drone" else config.eps_satellite
            print(f"Refreshing {view} pseudo-labels for epoch {epoch + 1}")
            labels[view] = cluster(features[view], config.k1, config.k2, eps, config.min_samples)

        shared = epoch >= config.shared_memory_start
        if shared:
            transferred = shared_satellite_labels(features["satellite"], features["drone"], labels["drone"], config.device)
            retained = (transferred >= 0) & (labels["satellite"] >= 0)
            if retained.any():
                # Preserve the original shared-centroid membership rule; only the training sampler also checks satellite DBSCAN.
                joint_features = torch.cat((features["drone"], features["satellite"]))
                joint_labels = torch.cat((labels["drone"], transferred))
                centers = centroids(joint_features, joint_labels).to(config.device)
                shared_banks = tuple(ClusterMemory(centers, config.temperature, 0.1, config.use_hard) for _ in range(2))
                banks = {view: shared_banks for view in images}
                labels["satellite"] = transferred.masked_fill(~retained, -1)
            else:
                print("No retained cross-view matches this epoch; continuing with separate view banks")
                shared = False

        if not shared:
            for view, descriptors in features.items():
                centers = centroids(descriptors, labels[view]).to(config.device)
                banks[view] = (ClusterMemory(centers, config.temperature, momentum, config.use_hard),
                               DualHorizonMemory(centers, config.temperature, momentum, config.use_hard))
        instances = {view: F.normalize(descriptors, dim=1).to(config.device) for view, descriptors in features.items()}
        train_loaders = {}
        for view, paths in images.items():
            dataset = ViewImages(paths, augmented, labels=labels[view], repeats=repeats[view],
                                 second_crop=(view == "satellite"))
            sampler = PseudoIdentitySampler(labels[view], config.num_instances)
            train_loaders[view] = loader(dataset, config, config.batch_size, sampler=sampler)

        train_epoch(model, optimizer, train_loaders["drone"], train_loaders["satellite"], banks,
                    instances, config, epoch, shared=shared)
        if eval_loaders is not None and ((epoch + 1) % config.eval_every == 0 or epoch + 1 == config.epochs):
            r1 = evaluate(model, *eval_loaders, config.device, config.use_amp)["r1"]
            if r1 > best_r1:
                best_r1 = r1
                save_weights(model, config.output_dir / "weights_best.pth")
        scheduler.step()

    destination = config.output_dir / "weights_end.pth"
    save_weights(model, destination)
    print(f"Saved checkpoint to {destination}")


def run(config):
    config.device = resolve_device(config)
    config.use_amp = False
    if config.amp and config.device.type == "cuda" and len(config.gpu_ids or []) <= 1:
        with torch.cuda.device(config.device):
            config.use_amp = torch.cuda.is_bf16_supported(including_emulation=False)
    if not os.environ.get("OMP_NUM_THREADS"):
        torch.set_num_threads(min(torch.get_num_threads(), 8))
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    if config.dataset == "sues200":
        train_root = config.train_root or config.data_root / "Training" / str(config.altitude)
        test_root = config.test_root or config.data_root / "Testing" / str(config.altitude)
    else:
        train_root = config.train_root or config.data_root / "train"
        test_root = config.test_root or config.data_root / "test"
    clean, augmented = transforms(config.image_size)
    eval_loaders = None
    if config.eval_only or config.eval_every:
        test_data = retrieval_data(test_root, config.direction, config.image_size)
        eval_loaders = tuple(loader(view, config, config.eval_batch_size) for view in test_data)
    train_data = None if config.eval_only else adaptation_images(config.data_root, train_root, config.labeled_pairs)

    model = load_adaptation_model(config.checkpoint if config.eval_only else config.init_checkpoint, config.backbone)
    model = model.to(config.device)
    if len(config.gpu_ids or []) > 1:
        model = nn.DataParallel(model, device_ids=config.gpu_ids)
    if config.eval_only:
        evaluate(model, *eval_loaders, config.device, config.use_amp)
        return

    try:
        config.output_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise ValueError(f"Output directory already exists: {config.output_dir}. Choose a new --output-dir.") from error
    fit(model, train_data, eval_loaders, clean, augmented, config)
