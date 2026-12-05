"""Cross-view retrieval metrics for query and gallery descriptors."""

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm


def retrieval_metrics(query_features, query_ids, gallery_features, gallery_ids, *, ranks=(1, 5, 10), chunk_size=256):
    """Return CMC recalls and trapezoidal mAP as fractions between zero and one."""
    if torch.is_tensor(query_ids):
        query_ids = query_ids.detach().cpu().numpy()
    if torch.is_tensor(gallery_ids):
        gallery_ids = gallery_ids.detach().cpu().numpy()

    query_ids = np.asarray(query_ids, dtype=str)
    gallery_ids = np.asarray(gallery_ids, dtype=str)
    if len(query_ids) == 0 or len(gallery_ids) == 0:
        raise ValueError("Retrieval requires at least one query image and one gallery image.")
    if len(query_ids) != len(query_features) or len(gallery_ids) != len(gallery_features):
        raise ValueError("Every retrieval descriptor must have a location ID.")

    keep = gallery_ids != "-1"
    if not keep.any():
        raise ValueError("The retrieval gallery only contains junk images.")
    gallery_features = gallery_features[torch.as_tensor(keep, device=gallery_features.device)]
    gallery_ids = gallery_ids[keep]
    if not np.isin(query_ids, gallery_ids).any():
        raise ValueError("No query location appears in the retrieval gallery.")
    ranks = {f"r{rank}": rank for rank in ranks if rank <= len(gallery_ids)}
    ranks["r_top1_percent"] = max(1, round(0.01 * len(gallery_ids)))
    metrics = dict.fromkeys(ranks, 0.0)
    metrics["map"] = 0.0

    for start in range(0, len(query_ids), chunk_size):
        scores = (query_features[start : start + chunk_size] @ gallery_features.T).detach().cpu().numpy()
        for score, location in zip(scores, query_ids[start : start + chunk_size]):
            order = np.argsort(-score, kind="stable")
            match_positions = np.flatnonzero(gallery_ids[order] == location)
            if not len(match_positions):
                continue

            for name, rank in ranks.items():
                metrics[name] += int(match_positions[0] < rank)

            matches = np.arange(len(match_positions))
            precision = (matches + 1) / (match_positions + 1)
            old_precision = np.divide(
                matches, match_positions, out=np.ones_like(precision), where=match_positions != 0
            )
            metrics["map"] += float((precision + old_precision).mean() / 2)

    return {name: count / len(query_ids) for name, count in metrics.items()}


@torch.inference_mode()
def _extract_features(model, loader, device, use_amp):
    descriptors, locations = [], []
    for images, ids in tqdm(loader, desc="Extracting descriptors"):
        with torch.autocast(device_type=device.type, enabled=use_amp):
            features = model(images.to(device, non_blocking=True))
        descriptors.append(F.normalize(features.float(), dim=-1))
        locations.extend(ids)
    return torch.cat(descriptors), locations


def evaluate(model, query_loader, gallery_loader, device, use_amp):
    model.eval()
    query_features, query_ids = _extract_features(model, query_loader, device, use_amp)
    gallery_features, gallery_ids = _extract_features(model, gallery_loader, device, use_amp)
    scores = retrieval_metrics(query_features, query_ids, gallery_features, gallery_ids)
    labels = {"r1": "R@1", "r5": "R@5", "r10": "R@10", "r_top1_percent": "R@top1%", "map": "AP"}
    print(" | ".join(f"{labels[name]} {value:.2%}" for name, value in scores.items()))
    return scores
