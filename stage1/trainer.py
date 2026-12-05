"""Stage 1 supervised CDIS optimization."""

import torch
from torch.nn import functional as F
from tqdm import tqdm


def train_epoch(model, batches, optimizer, scheduler, scaler, device, config):
    model.train()
    totals = dict.fromkeys(("loss", "info_nce", "alignment", "classification"), 0.0)
    progress = tqdm(batches, desc="Training CDIS")
    for step, (satellite, drone, labels) in enumerate(progress, start=1):
        satellite = satellite.to(device, non_blocking=True)
        drone = drone.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, enabled=scaler.is_enabled()):
            (sat_global, sat_aligned, sat_classes), (drone_global, drone_aligned, drone_classes) = model(
                satellite, drone
            )
            scale = model.logit_scale.exp()
            logits = scale * (F.normalize(sat_global, dim=1) @ F.normalize(drone_global, dim=1).T)
            targets = torch.arange(len(labels), device=device)
            info_nce = 0.5 * (
                F.cross_entropy(logits, targets, label_smoothing=config.label_smoothing)
                + F.cross_entropy(logits.T, targets, label_smoothing=config.label_smoothing)
            )
            alignment = 1 - F.cosine_similarity(sat_aligned.flatten(1), drone_aligned.flatten(1)).mean()
            classification = sum(F.cross_entropy(output, labels) for output in sat_classes) / len(sat_classes)
            classification += sum(F.cross_entropy(output, labels) for output in drone_classes) / len(drone_classes)
            loss = (
                config.weight_infonce * info_nce + config.weight_dsa * alignment + config.weight_cls * classification
            )

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        if config.clip_grad:
            torch.nn.utils.clip_grad_value_(model.parameters(), config.clip_grad)
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= old_scale:
            scheduler.step()

        for name, value in zip(totals, (loss, info_nce, alignment, classification)):
            totals[name] += value.item()
        progress.set_postfix(loss=f"{totals['loss'] / step:.4f}")

    return {name: value / len(batches) for name, value in totals.items()}
