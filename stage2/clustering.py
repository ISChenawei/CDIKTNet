"""k-reciprocal reranking and unpaired pseudo-label generation.

Reranking follows Zhong et al., "Re-ranking Person Re-identification with
k-reciprocal Encoding" (CVPR 2017), as used in the original self-supervised pipeline.
https://github.com/zhunzhong07/person-re-ranking
"""

import faiss
import numpy as np
import torch
from scipy.sparse import csr_matrix
from sklearn.cluster import DBSCAN
from sklearn.neighbors import sort_graph_by_row_values
from torch.nn import functional as F


def reciprocal_neighbors(ranks, index, k):
    forward = ranks[index, :k + 1]
    backward = ranks[forward, :k + 1]
    return forward[np.any(backward == index, axis=1)]


def jaccard_graph(features, k1, k2, eps):
    """Store the Jaccard distances that can affect epsilon-neighborhood DBSCAN."""
    features = F.normalize(features.detach().to(device="cpu", dtype=torch.float32), dim=1).contiguous().numpy()
    count, width = features.shape
    k1 = min(k1, count)
    k2 = min(k1, k2)
    index = faiss.IndexFlatL2(width)
    index.add(features)
    _, ranks = index.search(features, k1)
    for row in np.flatnonzero(~np.any(ranks == np.arange(count)[:, None], axis=1)):
        ranks[row, -1] = row

    half_k = round(k1 / 2)
    half_neighbors = [reciprocal_neighbors(ranks, row, half_k) for row in range(count)]
    row_ends = [0]
    columns = []
    values = []
    for row in range(count):
        reciprocal = reciprocal_neighbors(ranks, row, k1)
        expanded = [reciprocal]
        for neighbor in reciprocal:
            neighborhood = half_neighbors[neighbor]
            if len(np.intersect1d(neighborhood, reciprocal)) > 2 * len(neighborhood) / 3:
                expanded.append(neighborhood)
        neighbors = np.unique(np.concatenate(expanded))
        weights = np.exp(2 * np.einsum("ij,j->i", features[neighbors], features[row]) - 2)
        columns.append(neighbors)
        values.append(weights / weights.sum())
        row_ends.append(row_ends[-1] + len(neighbors))

    affinities = csr_matrix((np.concatenate(values), np.concatenate(columns), row_ends), shape=(count, count))
    if k2 > 1:
        top_k = ranks[:, :k2].ravel()
        averaging = csr_matrix((np.full(top_k.size, 1 / k2, dtype=np.float32), top_k,
                                np.arange(0, top_k.size + 1, k2)), shape=(count, count))
        affinities = (averaging @ affinities).tocsr()

    inverted = affinities.tocsc()
    threshold = max(2 * (1 - eps) / (2 - eps) - 1e-6, 0)
    row_ends = [0]
    columns = []
    values = []
    overlap = np.empty(count, dtype=np.float32)
    for row in range(count):
        overlap.fill(0)
        start, end = affinities.indptr[row:row + 2]
        for column, affinity in zip(affinities.indices[start:end], affinities.data[start:end]):
            left, right = inverted.indptr[column:column + 2]
            overlap[inverted.indices[left:right]] += np.minimum(affinity, inverted.data[left:right])
        neighbors = np.flatnonzero(overlap >= threshold)
        distances = np.maximum(1 - overlap[neighbors] / (2 - overlap[neighbors]), 0)
        within = (distances <= eps) & (neighbors != row)
        columns.append(np.append(neighbors[within], row))
        values.append(np.append(distances[within], np.float32(0)))
        row_ends.append(row_ends[-1] + len(columns[-1]))

    graph = csr_matrix((np.concatenate(values), np.concatenate(columns), row_ends), shape=(count, count))
    return sort_graph_by_row_values(graph, copy=False, warn_when_not_sorted=False)


def cluster(features, k1, k2, eps, min_samples):
    print(f"Clustering {len(features)} embeddings (DBSCAN eps={eps:g}, min_samples={min_samples})", flush=True)
    graph = jaccard_graph(features, k1, k2, eps)
    labels = DBSCAN(eps=eps, min_samples=min_samples, metric="precomputed").fit_predict(graph)
    labels = torch.from_numpy(labels)
    cluster_count = int(labels.max()) + 1
    if cluster_count == 0:
        raise ValueError("DBSCAN formed no clusters. Check the input images or adjust --eps-drone, "
                         "--eps-satellite, --min-samples or --satellite-repeats.")
    print(f"Found {cluster_count} cluster(s) and {int((labels < 0).sum())} outlier(s)", flush=True)
    return labels


def centroids(features, labels):
    retained = labels >= 0
    labels = labels[retained].to(features.device)
    features = features[retained]
    count = int(labels.max()) + 1
    totals = features.new_zeros((count, features.shape[1]))
    totals.index_add_(0, labels, features)
    return F.normalize(totals, dim=1)


def nearest(query, gallery, k, *, second_query=None, second_gallery=None, chunk_size=256):
    rows = []
    for start in range(0, len(query), chunk_size):
        stop = start + chunk_size
        similarity = query[start:stop] @ gallery.T
        if second_query is not None:
            similarity.addmm_(second_query[start:stop], second_gallery.T)
        rows.append(similarity.topk(min(k, len(gallery)), dim=1).indices)
    return torch.cat(rows)


def shared_satellite_labels(satellite, drone, drone_labels, device):
    """Transfer drone cluster IDs to satellite images using neighbor agreement."""
    satellite = F.normalize(satellite.to(device), dim=1)
    drone = F.normalize(drone.to(device), dim=1)
    drone_labels = drone_labels.to(device)
    noisy_satellite = satellite + torch.randn_like(satellite) * 0.05
    noisy_drone = drone + torch.randn_like(drone) * 0.05
    clean_labels = drone_labels[nearest(satellite, drone, 10)]
    noisy_labels = drone_labels[nearest(noisy_satellite, noisy_drone, 10)]
    agreements = (clean_labels.unsqueeze(-1) == noisy_labels.unsqueeze(1)).sum(dim=2)
    linked = clean_labels.gather(1, agreements.argmax(dim=1, keepdim=True)).flatten()

    self_neighbors = nearest(satellite, satellite, 5, second_query=noisy_satellite, second_gallery=noisy_satellite)
    candidates = linked[self_neighbors]
    counts = (candidates.unsqueeze(-1) == candidates.unsqueeze(1)).sum(dim=2)
    winners = candidates.masked_fill(counts < counts.max(dim=1, keepdim=True).values,
                                     int(drone_labels.max()) + 1)
    return winners.min(dim=1).values.cpu()
