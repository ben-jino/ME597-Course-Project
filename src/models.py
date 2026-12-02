"""Network setup: pretrained timm backbones plus a small CNN trained from scratch.

Every model exposes the same three methods, which Grad-CAM relies on:
  forward_features(x) -> feature map (B, C, H, W) for CNNs
  forward_head(f)     -> class scores (B, 102)
  get_classifier()    -> the final linear layer
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .config import Config

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class SmallCNN(nn.Module):
    """Four conv blocks (32-64-128-256 channels) + global average pool + linear layer.

    About 0.4 M parameters. A from-scratch lower bound, similar in spirit to the Lab 2 CNN.
    """

    def __init__(self, num_classes: int = 102, drop_rate: float = 0.2, widths=(32, 64, 128, 256)):
        super().__init__()
        layers, c_in = [], 3
        for i, c_out in enumerate(widths):
            layers += [nn.Conv2d(c_in, c_out, 3, stride=2 if i == 0 else 1, padding=1, bias=False),
                       nn.BatchNorm2d(c_out), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            c_in = c_out
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(drop_rate)
        self.fc = nn.Linear(c_in, num_classes)

    def forward_features(self, x):
        return self.features(x)

    def forward_head(self, f):
        return self.fc(self.dropout(torch.flatten(self.pool(f), 1)))

    def forward(self, x):
        return self.forward_head(self.forward_features(x))

    def get_classifier(self):
        return self.fc


def build_model(cfg: Config, num_classes: int = 102, pretrained: bool | None = None):
    """Return (model, data_config). data_config has the mean/std the backbone was trained with."""
    pretrained = cfg.pretrained if pretrained is None else pretrained
    if cfg.model == "small_cnn":
        model = SmallCNN(num_classes, cfg.drop_rate)
        return model, {"mean": IMAGENET_MEAN, "std": IMAGENET_STD}

    import timm  # imported here so the small CNN works even without timm installed
    from timm.data import resolve_data_config

    model = timm.create_model(cfg.model, pretrained=pretrained, num_classes=num_classes,
                              drop_rate=cfg.drop_rate)
    dc = resolve_data_config({}, model=model)
    return model, {"mean": tuple(dc["mean"]), "std": tuple(dc["std"])}


def count_params(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def head_parameters(model: nn.Module):
    return list(model.get_classifier().parameters())


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze or unfreeze everything except the final classifier layer."""
    head_ids = {id(p) for p in head_parameters(model)}
    for p in model.parameters():
        p.requires_grad = trainable or id(p) in head_ids


def freeze_batchnorm_stats(model: nn.Module) -> None:
    """Keep BatchNorm running statistics fixed (used while the backbone is frozen)."""
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()


def param_groups(model: nn.Module, lr: float, head_lr_mult: float, weight_decay: float):
    """AdamW groups: backbone at lr, final layer at lr * head_lr_mult.

    Biases and normalisation weights (1-D tensors) get no weight decay.
    """
    head_ids = {id(p) for p in head_parameters(model)}
    groups = {(h, d): [] for h in (False, True) for d in (False, True)}
    for p in model.parameters():
        if not p.requires_grad:
            continue
        groups[(id(p) in head_ids, p.ndim > 1)].append(p)
    out = []
    for (is_head, decay), params in groups.items():
        if params:
            out.append({"params": params, "lr": lr * (head_lr_mult if is_head else 1.0),
                        "weight_decay": weight_decay if decay else 0.0})
    return out
