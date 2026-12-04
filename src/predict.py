"""Load a finished run and predict on single images (used by the widget and the Gradio app)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .config import Config, PROJECT_ROOT
from .data import build_transforms
from .explain import grad_cam, overlay
from .models import build_model
from .train import get_device, load_best


@dataclass
class LoadedRun:
    model: torch.nn.Module
    cfg: Config
    class_names: list
    transform: object
    device: torch.device
    unknown_threshold: float
    run_dir: Path


def latest_run(run_root: str | Path = PROJECT_ROOT / "runs", best_by: str = "val_macro_f1") -> Path:
    """Run folder with the highest validation macro F1 in experiments.csv (or the newest)."""
    import pandas as pd
    run_root = Path(run_root)
    csv = run_root / "experiments.csv"
    if csv.exists():
        df = pd.read_csv(csv)
        for name in df.sort_values(best_by, ascending=False)["run_name"]:
            if any((run_root / name / f).exists() for f in ("best.pth", "best_fp16.pth")):
                return run_root / name
    runs = sorted(run_root.glob("*/best*.pth"), key=lambda p: p.stat().st_mtime)
    if not runs:
        raise FileNotFoundError(f"No trained runs in {run_root}. Train a model first.")
    return runs[-1].parent


def load_run(run_dir: str | Path | None = None, device: str = "auto") -> LoadedRun:
    run_dir = Path(run_dir) if run_dir else latest_run()
    cfg = Config.load(run_dir / "config.json")
    dev = get_device(device)
    model, data_config = build_model(cfg, pretrained=False)
    ckpt = load_best(run_dir, dev)  # best.pth, or the half-size best_fp16.pth
    model.load_state_dict(ckpt["model"])
    model.to(dev).eval()
    tf = build_transforms(cfg.img_size, cfg.augment, False, data_config["mean"], data_config["std"])
    thr = 0.0
    if (run_dir / "metrics.json").exists():
        thr = json.loads((run_dir / "metrics.json").read_text()).get("unknown_threshold", 0.0)
    return LoadedRun(model, cfg, ckpt["class_names"], tf, dev, thr, run_dir)


@torch.no_grad()
def predict(run: LoadedRun, img: Image.Image, topk: int = 5):
    """Returns (list of (class_index, name, probability), full probability vector)."""
    x = run.transform(img.convert("RGB")).unsqueeze(0).to(run.device)
    probs = torch.softmax(run.model(x).float(), 1)[0].cpu().numpy()
    order = np.argsort(-probs)[:topk]
    return [(int(i), run.class_names[i], float(probs[i])) for i in order], probs


def explain(run: LoadedRun, img: Image.Image, class_idx: int | None = None) -> Image.Image | None:
    """Grad-CAM overlay on the centre crop the model actually saw."""
    img = img.convert("RGB")
    x = run.transform(img).unsqueeze(0).to(run.device)
    cam = grad_cam(run.model, x, class_idx)
    if cam is None:
        return None
    from torchvision import transforms as T
    resize_to = int(round(run.cfg.img_size * 256 / 224))
    crop = T.Compose([T.Resize(resize_to), T.CenterCrop(run.cfg.img_size)])(img)
    return overlay(crop, cam)
