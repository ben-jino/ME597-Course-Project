"""PyTorch datasets, augmentation and data loaders for IP102."""
from __future__ import annotations

import math
import os
import platform
import random
import warnings
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T

from .config import Config
from .dataset_index import (BAD_FILES_LIST, SplitIndex, load_class_names,
                            load_split_index, read_exclude_list)

ImageFile.LOAD_TRUNCATED_IMAGES = True  # a few IP102 JPEGs are cut short; load what is there
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class IP102Dataset(Dataset):
    """List of (image path, label) pairs -> (tensor, label)."""

    def __init__(self, samples, transform=None):
        self.samples = list(samples)
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def load_image(self, i: int) -> Image.Image:
        path, _ = self.samples[i]
        try:
            with Image.open(path) as im:
                return im.convert("RGB")
        except Exception as e:  # unreadable file: return grey so one bad image cannot stop training
            warnings.warn(f"Could not read {path}: {e}. Run scripts/check_data.py to exclude it.")
            return Image.new("RGB", (256, 256), (128, 128, 128))

    def __getitem__(self, i):
        img = self.load_image(i)
        if self.transform is not None:
            img = self.transform(img)
        return img, self.samples[i][1]


def build_transforms(img_size: int, augment: str, train: bool,
                     mean=IMAGENET_MEAN, std=IMAGENET_STD):
    """Training transforms add random crops/flips/colour changes; eval transforms are fixed."""
    normalize = [T.ToTensor(), T.Normalize(mean, std)]
    resize_to = int(round(img_size * 256 / 224))  # 224 -> 256, the usual eval ratio
    if not train:
        return T.Compose([T.Resize(resize_to), T.CenterCrop(img_size), *normalize])
    if augment == "light":
        aug = [T.Resize(resize_to), T.RandomCrop(img_size), T.RandomHorizontalFlip()]
    elif augment == "standard":
        aug = [T.RandomResizedCrop(img_size, scale=(0.35, 1.0)), T.RandomHorizontalFlip(),
               T.ColorJitter(0.2, 0.2, 0.2)]
    elif augment == "strong":
        aug = [T.RandomResizedCrop(img_size, scale=(0.2, 1.0)), T.RandomHorizontalFlip(),
               T.RandomVerticalFlip(), T.TrivialAugmentWide()]
    else:
        raise ValueError(f"Unknown augment {augment!r}")
    return T.Compose([*aug, *normalize])


def stratified_subset(samples, fraction: float, seed: int):
    """Keep `fraction` of each class (at least 1 image per class)."""
    if fraction >= 1:
        return list(samples)
    by_class = defaultdict(list)
    for s in samples:
        by_class[s[1]].append(s)
    rng = random.Random(seed)
    out = []
    for y in sorted(by_class):
        items = by_class[y]
        rng.shuffle(items)
        out.extend(items[:max(1, math.ceil(fraction * len(items)))])
    return out


def class_weights(counts, num_classes: int = 102) -> torch.Tensor:
    """Loss weight per class, proportional to 1/sqrt(count), mean 1.

    1/sqrt is gentler than 1/count: rare classes get more attention without the
    rarest ones (71 images vs thousands) dominating the loss.
    """
    c = np.asarray(counts, dtype=np.float64)
    w = np.where(c > 0, 1.0 / np.sqrt(np.maximum(c, 1)), 0.0)
    w = w / w[c > 0].mean()
    return torch.tensor(w, dtype=torch.float32)  # float32: the Apple GPU has no float64


def default_num_workers(device_type: str) -> int:
    cpus = os.cpu_count() or 2
    if platform.system() == "Windows":
        return min(4, cpus)  # starting workers is slow on Windows; 4 is usually the sweet spot
    return min(8, max(cpus - 1, 1))


@dataclass
class DataBundle:
    index: SplitIndex
    class_names: list
    train_samples: list
    val_samples: list
    test_samples: list
    train_counts: list
    loaders: dict


def build_data(cfg: Config, device_type: str, mean=IMAGENET_MEAN, std=IMAGENET_STD,
               include_test: bool = False) -> DataBundle:
    """Read the splits and build train/val (and optionally test) loaders."""
    index = load_split_index(cfg.data_root, exclude=read_exclude_list(BAD_FILES_LIST))
    class_names = load_class_names()
    train_s = stratified_subset(index.samples["train"], cfg.subset_fraction, cfg.seed)
    val_s = stratified_subset(index.samples["val"], cfg.subset_fraction, cfg.seed)
    test_s = index.samples.get("test", [])

    counts = [0] * len(class_names)
    for _, y in train_s:
        counts[y] += 1

    workers = default_num_workers(device_type) if cfg.num_workers < 0 else cfg.num_workers
    common = dict(num_workers=workers, pin_memory=(device_type == "cuda"),
                  persistent_workers=workers > 0)

    train_ds = IP102Dataset(train_s, build_transforms(cfg.img_size, cfg.augment, True, mean, std))
    eval_tf = build_transforms(cfg.img_size, cfg.augment, False, mean, std)

    gen = torch.Generator().manual_seed(cfg.seed)
    if cfg.imbalance == "balanced_sampler":
        per_sample = [1.0 / counts[y] for _, y in train_s]
        sampler = WeightedRandomSampler(per_sample, num_samples=len(train_s),
                                        replacement=True, generator=gen)
        train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, sampler=sampler,
                                  drop_last=True, **common)
    else:
        train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                                  generator=gen, drop_last=True, **common)

    loaders = {
        "train": train_loader,
        "val": DataLoader(IP102Dataset(val_s, eval_tf), batch_size=cfg.batch_size * 2,
                          shuffle=False, **common),
    }
    if include_test and test_s:
        loaders["test"] = DataLoader(IP102Dataset(test_s, eval_tf), batch_size=cfg.batch_size * 2,
                                     shuffle=False, **common)
    return DataBundle(index, class_names, train_s, val_s, test_s, counts, loaders)


def denormalize(x: torch.Tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> np.ndarray:
    """(3,H,W) normalised tensor -> (H,W,3) array in [0,1] for plotting."""
    m = torch.tensor(mean).view(3, 1, 1)
    s = torch.tensor(std).view(3, 1, 1)
    return (x.detach().cpu() * s + m).clamp(0, 1).permute(1, 2, 0).numpy()
