"""Data loading for unlabeled adaptation and labeled retrieval evaluation."""

import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler
from torchvision import transforms as T


IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)


class ViewImages(Dataset):
    def __init__(self, paths, transform, *, labels=None, second_crop=False):
        self.paths = paths
        self.transform = transform
        self.labels = labels
        self.second_crop = second_crop

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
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
