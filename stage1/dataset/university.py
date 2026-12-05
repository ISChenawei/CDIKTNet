"""Native location-folder layouts shared by University-1652 and SUES-200."""

from collections import defaultdict
import csv
from dataclasses import dataclass
from pathlib import Path
import random

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler, get_worker_info


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def split_paths(root, dataset, altitude):
    if dataset == "university1652":
        return root / "train", root / "test"
    return root / "Training" / str(altitude), root / "Testing" / str(altitude)


def images_by_location(root):
    if not root.is_dir():
        raise ValueError(f"Expected an image directory at {root}")
    locations = {}
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        images = sorted(path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
        if images:
            locations[folder.name] = images
    if not locations:
        raise ValueError(f"No images found in location folders under {root}")
    return locations


@dataclass(frozen=True)
class LabeledPair:
    satellite: Path
    drone: Path
    location: int


def select_pairs(train_root, ratio, seed):
    satellites = images_by_location(train_root / "satellite")
    drones = images_by_location(train_root / "drone")
    locations = sorted((satellites.keys() & drones.keys()) - {"-1"})
    pairs = [
        LabeledPair(satellites[location][0], drone, index)
        for index, location in enumerate(locations)
        for drone in drones[location]
    ]
    count = int(len(pairs) * ratio)
    if count < 2:
        raise ValueError(f"The label ratio selected {count} of {len(pairs)} pairs. Select at least two pairs.")
    indices = np.random.RandomState(seed).permutation(len(pairs))[:count]
    return [pairs[index] for index in indices], len(pairs), len(locations)


def write_pair_manifest(pairs, dataset_root, destination):
    with destination.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("satellite", "drone"))
        writer.writerows(
            (pair.satellite.relative_to(dataset_root).as_posix(), pair.drone.relative_to(dataset_root).as_posix())
            for pair in pairs
        )


def _read_image(path):
    encoded = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR) if encoded.size else None
    if image is None:
        raise ValueError(f"Image could not be decoded: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class PairedImages(Dataset):
    def __init__(self, pairs, satellite_transform, drone_transform, flip_probability):
        self.pairs = pairs
        self.satellite_transform = satellite_transform
        self.drone_transform = drone_transform
        self.flip_probability = flip_probability

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        pair = self.pairs[index]
        satellite, drone = _read_image(pair.satellite), _read_image(pair.drone)
        if random.random() < self.flip_probability:
            satellite, drone = cv2.flip(satellite, 1), cv2.flip(drone, 1)
        return (
            self.satellite_transform(image=satellite)["image"],
            self.drone_transform(image=drone)["image"],
            pair.location,
        )

    def seed_augmentations(self, seed):
        self.satellite_transform.set_random_seed(seed)
        self.drone_transform.set_random_seed(seed + 1)


def seed_train_worker(_):
    get_worker_info().dataset.seed_augmentations(torch.initial_seed())


class DistinctLocationBatches(Sampler):
    """Use distinct locations per batch, dropping any tail with only one location."""

    def __init__(self, pairs, batch_size, seed):
        self.locations = defaultdict(list)
        for index, pair in enumerate(pairs):
            self.locations[pair.location].append(index)
        self.batch_size = batch_size
        self.random = random.Random(seed)
        self.num_batches = len(self._batches(random.Random(seed)))
        if self.num_batches == 0:
            raise ValueError("Distinct-location sampling requires at least two selected locations.")

    def _batches(self, rng):
        buckets = [indices.copy() for indices in self.locations.values()]
        for bucket in buckets:
            rng.shuffle(bucket)
        batches = []
        while len(buckets) >= 2:
            rng.shuffle(buckets)
            buckets.sort(key=len, reverse=True)
            batches.append([bucket.pop() for bucket in buckets[: self.batch_size]])
            buckets = [bucket for bucket in buckets if bucket]
        return batches

    def __iter__(self):
        return iter(self._batches(self.random))

    def __len__(self):
        return self.num_batches


class EvaluationImages(Dataset):
    def __init__(self, root, transform):
        self.items = [(path, location) for location, images in images_by_location(root).items() for path in images]
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, location = self.items[index]
        return self.transform(image=_read_image(path))["image"], location


def evaluation_transform(size):
    return A.Compose([A.Resize(size, size, interpolation=cv2.INTER_LINEAR_EXACT), A.Normalize(MEAN, STD), ToTensorV2()])


def training_transform(size, satellite):
    transforms = [
        A.ImageCompression(quality_range=(90, 100), p=0.5),
        A.Resize(size, size, interpolation=cv2.INTER_LINEAR_EXACT),
        A.ColorJitter(brightness=0.15, contrast=0.3 if satellite else 0.7, saturation=0.3, hue=0.3, p=0.5),
        A.OneOf([A.AdvancedBlur(p=1.0), A.Sharpen(p=1.0)], p=0.3),
        A.OneOf(
            [
                A.GridDropout(ratio=0.4, p=1.0),
                A.CoarseDropout(
                    num_holes_range=(10, 25),
                    hole_height_range=(int(0.1 * size), int(0.2 * size)),
                    hole_width_range=(int(0.1 * size), int(0.2 * size)),
                    p=1.0,
                ),
            ],
            p=0.3,
        ),
    ]
    if satellite:
        transforms.append(A.RandomRotate90(p=1.0))
    return A.Compose(transforms + [A.Normalize(MEAN, STD), ToTensorV2()])
