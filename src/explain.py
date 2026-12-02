"""Grad-CAM: which part of the image drove the prediction.

Works for every CNN in this project (ConvNeXt, EfficientNet, ResNet, MobileNet,
the small CNN). Not for ViT, whose features are tokens rather than a 2-D map.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image


def grad_cam(model, x: torch.Tensor, class_idx: int | None = None) -> np.ndarray | None:
    """x: (1, 3, H, W) normalised image on the model's device.

    Returns an (h, w) heatmap in [0, 1] at feature-map resolution, or None if the
    model has no 2-D feature map.
    """
    model.eval()
    with torch.enable_grad():
        feats = model.forward_features(x)
        if feats.ndim != 4:
            return None
        # Detach and re-attach so this works even when the backbone is frozen.
        feats = feats.detach().float().requires_grad_(True)
        logits = model.forward_head(feats)
        if class_idx is None:
            class_idx = int(logits.argmax(1).item())
        logits[0, class_idx].backward()
        weights = feats.grad.mean(dim=(2, 3), keepdim=True)      # importance of each channel
        cam = torch.relu((weights * feats).sum(1))[0]              # (h, w)
    cam = cam.detach().cpu().numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam


def overlay(img: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Colour the heatmap and blend it over the image (both resized to the image)."""
    import matplotlib

    cmap = matplotlib.colormaps["jet"]
    heat = Image.fromarray(np.uint8(cam * 255)).resize(img.size, Image.Resampling.BILINEAR)
    heat = np.asarray(heat, dtype=np.float32) / 255.0
    colored = (cmap(heat)[..., :3] * 255).astype(np.uint8)
    return Image.blend(img.convert("RGB"), Image.fromarray(colored), alpha)
