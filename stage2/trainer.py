"""Stage 2 memory banks and contrastive training on pseudo-labels."""

import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm


class ClusterMemory(nn.Module):
    def __init__(self, features, temperature, momentum, use_hard):
        super().__init__()
        self.register_buffer("features", features.clone())
        self.temperature = temperature
        self.momentum = momentum
        self.use_hard = use_hard

    def forward(self, features, labels):
        logits = features @ self.features.T / self.temperature
        return F.cross_entropy(logits, labels)

    @torch.no_grad()
    def update(self, features, labels):
        if self.use_hard:
            for label in labels.unique().tolist():
                selected = features[labels == label]
                farthest = (selected @ self.features[label]).argmin()
                self.features[label] = F.normalize(self.features[label].lerp(selected[farthest], 1 - self.momentum), dim=0)
            return
        update_rows(self.features, features, labels, self.momentum)


class DualHorizonMemory(ClusterMemory):
    """The secondary memory bank also scores short- and long-term prototypes."""

    def __init__(self, features, temperature, momentum, use_hard):
        super().__init__(features, temperature, momentum, use_hard)
        self.register_buffer("short_term", torch.zeros_like(features))
        self.register_buffer("long_term", torch.zeros_like(features))

    def forward(self, features, labels):
        with torch.no_grad():
            self.short_term[labels] = 0.2 * features + 0.7 * self.short_term[labels]
            alpha = (features - self.short_term[labels]).norm(dim=1).mean().sigmoid()
            self.long_term[labels] = alpha * self.short_term[labels] + (1 - alpha) * self.long_term[labels]
            combined = 0.7 * self.long_term + 0.3 * self.short_term
        loss = super().forward(features, labels)
        return loss + 0.2 * F.cross_entropy(features @ combined.T / self.temperature, labels)


def update_rows(memory, features, indexes, momentum):
    for feature, index in zip(features, indexes.tolist()):
        memory[index] = F.normalize(memory[index].lerp(feature, 1 - momentum), dim=0)


def neighbor_loss(features, teacher_features, target, temperature, *, uniform_top_k=False):
    with torch.no_grad():
        similarities = teacher_features @ target.T
        near = similarities > similarities.amax(dim=1, keepdim=True) * 0.9
    scores = features @ target.T
    log_prob = F.log_softmax(scores / temperature, dim=1).clamp_min(-18.420681)
    loss = -(log_prob * near).sum(dim=1).div(near.sum(dim=1) + 1).mean()
    if uniform_top_k:
        indices = similarities.topk(min(10, target.shape[0]), dim=1).indices
        neighbors = scores.gather(1, indices)
        uniform = torch.full_like(neighbors, 1 / neighbors.shape[1])
        loss = 0.55 * loss + 0.01 * F.kl_div(neighbors.log_softmax(dim=1), uniform, reduction="batchmean")
    else:
        loss = 0.5 * loss
    return loss


def repeat_batches(loader):
    while True:
        yield from loader


def train_epoch(model, optimizer, drone_loader, satellite_loader, banks, instances, config, epoch, *, shared):
    model.train()
    drone_batches = repeat_batches(drone_loader)
    satellite_batches = repeat_batches(satellite_loader)
    steps = config.iters or len(drone_loader)
    device = config.device

    progress = tqdm(range(steps), desc=f"Stage 2 epoch {epoch + 1}/{config.epochs}")
    for _ in progress:
        drone, drone_labels, drone_ids = next(drone_batches)
        satellite, satellite_aug, satellite_labels, satellite_ids = next(satellite_batches)
        drone = drone.to(device, non_blocking=True)
        satellite = torch.cat((satellite, satellite_aug)).to(device, non_blocking=True)
        drone_labels = drone_labels.to(device, non_blocking=True)
        satellite_labels = satellite_labels.repeat(2).to(device, non_blocking=True)
        drone_ids = drone_ids.to(device, non_blocking=True)
        satellite_ids = satellite_ids.repeat(2).to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=config.use_amp, dtype=torch.bfloat16):
            drone_features = model(drone)
            satellite_features = model(satellite)
        drone_features = F.normalize(drone_features.float(), dim=1)
        satellite_features = F.normalize(satellite_features.float(), dim=1)

        primary_drone, secondary_drone = banks["drone"]
        primary_sat, secondary_sat = banks["satellite"]
        loss = (primary_drone(drone_features, drone_labels) + secondary_drone(drone_features, drone_labels)
                + primary_sat(satellite_features, satellite_labels) + secondary_sat(satellite_features, satellite_labels))

        if epoch >= config.neighbor_start:
            drone_teacher = instances["drone"][drone_ids]
            satellite_teacher = instances["satellite"][satellite_ids]
            within = (neighbor_loss(drone_features, drone_teacher, instances["drone"], config.temperature)
                      + neighbor_loss(satellite_features, satellite_teacher, instances["satellite"], config.temperature))
            loss = loss + (0.1 if shared else 1) * within
            if epoch >= config.cross_view_start:
                if epoch % 2 == 0:
                    between = neighbor_loss(satellite_features, satellite_teacher, instances["drone"],
                                            config.temperature, uniform_top_k=True)
                else:
                    between = neighbor_loss(drone_features, drone_teacher, instances["satellite"], config.temperature)
                loss = loss + (0.1 if shared else 0.5) * between

        loss.backward()
        optimizer.step()
        with torch.no_grad():
            primary_drone.update(drone_features, drone_labels)
            secondary_drone.update(drone_features, drone_labels)
            primary_sat.update(satellite_features, satellite_labels)
            secondary_sat.update(satellite_features, satellite_labels)
            update_rows(instances["drone"], drone_features, drone_ids, 0.9)
            update_rows(instances["satellite"], satellite_features, satellite_ids, 0.9)
        progress.set_postfix(loss=f"{loss.item():.4f}")
