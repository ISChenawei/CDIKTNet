"""Data loading for unlabeled adaptation and labeled retrieval evaluation."""

import csv
from pathlib import Path, PurePosixPath, PureWindowsPath

import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler
from torchvision import transforms as T


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)


def image_paths(folder):
    if not folder.is_dir():
        raise ValueError(f"Required image folder does not exist: {folder}")
    roots = [folder, *sorted(path for path in folder.iterdir() if path.is_dir())]
    paths = sorted(path for root in roots for path in (root.iterdir() if root == folder else root.rglob("*"))
                   if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:
        raise ValueError(f"No supported images found in {folder}")
    return paths


def read_labeled_pairs(path, data_root):
    root = data_root.resolve()
    excluded = {"satellite": set(), "drone": set()}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["satellite", "drone"]:
            raise ValueError(f"Expected satellite,drone CSV header in {path}")
        for row in reader:
            for view, recorded_paths in excluded.items():
                value = row[view]
                if not value:
                    raise ValueError(f"Expected a relative {view} path on line {reader.line_num} of {path}")
                relative = PurePosixPath(value.replace("\\", "/"))
                if relative.is_absolute() or PureWindowsPath(value).drive or ".." in relative.parts:
                    raise ValueError(f"Path on line {reader.line_num} escapes the data root: {value}")
                recorded_paths.add((root / relative).resolve())
    if not excluded["satellite"]:
        raise ValueError(f"No labeled pairs found in {path}")
    return excluded


def adaptation_images(dataset_root, train_root, labeled_pairs):
    images = {view: image_paths(train_root / view) for view in ("drone", "satellite")}
    if labeled_pairs is None:
        return images

    excluded = read_labeled_pairs(labeled_pairs, dataset_root)
    for view, paths in images.items():
        missing = excluded[view].difference(path.resolve() for path in paths)
        if missing:
            example = sorted(missing)[0]
            raise ValueError(f"{len(missing)} labeled {view} paths are absent from {train_root / view}; "
                             f"first missing path: {example}")
    drone_root = train_root / "drone"
    satellite_root = train_root / "satellite"
    images["drone"] = [path for path in images["drone"] if path.resolve() not in excluded["drone"]]
    remaining_locations = {path.relative_to(drone_root).parts[0] for path in images["drone"]}
    satellite_paths = images["satellite"]
    # A single satellite image can be the reference for many drone observations.
    images["satellite"] = [path for path in satellite_paths if path.resolve() not in excluded["satellite"]
                           or path.relative_to(satellite_root).parts[0] in remaining_locations]
    for view, paths in images.items():
        if not paths:
            raise ValueError(f"No unlabeled {view} images remain after excluding the Stage 1 pairs")
    print(f"Excluded {len(excluded['drone'])} labeled drone images and "
          f"{len(satellite_paths) - len(images['satellite'])} satellite references with no remaining drone views")
    return images


class ViewImages(Dataset):
    def __init__(self, paths, transform, *, repeats=1, labels=None, second_crop=False):
        self.paths = paths
        self.transform = transform
        self.repeats = repeats
        self.labels = labels
        self.second_crop = second_crop

    def __len__(self):
        return len(self.paths) * self.repeats

    def __getitem__(self, index):
        path = self.paths[index // self.repeats]
        with Image.open(path) as image:
            image = image.convert("RGB")
        sample = self.transform(image)
        if self.second_crop:
            return sample, self.transform(image), self.labels[index], index
        if self.labels is not None:
            return sample, self.labels[index], index
        return sample, index


class PseudoIdentitySampler(Sampler):
    """Sample a fixed number of images per eligible pseudo-identity."""

    def __init__(self, labels, instances):
        self.instances = instances
        self.groups = {}
        for index, label in enumerate(labels):
            if label >= 0:
                self.groups.setdefault(int(label), []).append(index)

    def __len__(self):
        return len(self.groups) * self.instances

    def __iter__(self):
        groups = list(self.groups.values())
        for group_index in torch.randperm(len(groups)).tolist():
            group = groups[group_index]
            if len(group) < self.instances:
                order = torch.randint(len(group), (self.instances,)).tolist()
            else:
                order = torch.randperm(len(group))[:self.instances].tolist()
            yield from (group[index] for index in order)


def transforms(image_size):
    size = (image_size, image_size)
    normalize = T.Normalize(IMAGE_MEAN, IMAGE_STD)
    clean = T.Compose([
        T.Resize(size, interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(), normalize,
    ])
    augmented = T.Compose([
        T.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.5),
        T.Resize(size), T.Pad(10), T.RandomCrop(size), T.RandomHorizontalFlip(),
        T.ToTensor(), normalize,
    ])
    return clean, augmented


def retrieval_data(root, direction, image_size):
    from stage1.dataset.university import EvaluationImages, evaluation_transform

    query_view, gallery_view = direction.split("-to-")
    transform = evaluation_transform(image_size)
    return (EvaluationImages(root / f"query_{query_view}", transform),
            EvaluationImages(root / f"gallery_{gallery_view}", transform))
