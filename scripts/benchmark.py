"""How fast does this machine train? Run it on each computer and compare.

    python scripts/benchmark.py                         # efficientnet_b0, random images
    python scripts/benchmark.py --model convnext_tiny
    python scripts/benchmark.py --with_data             # also time loading real IP102 images

Prints training images per second and an estimate of minutes per epoch
(45,095 training images). The GPU part uses random tensors, so it runs before
the dataset is downloaded.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src  # noqa: E402,F401  (sets the Apple GPU fallback before torch loads)
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from src.config import Config  # noqa: E402
from src.models import build_model  # noqa: E402
from src.train import _autocast, _grad_scaler, describe_device, get_device  # noqa: E402

TRAIN_IMAGES = 45_095


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="efficientnet_b0")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--with_data", action="store_true")
    args = ap.parse_args()

    device = get_device(args.device)
    use_amp = device.type == "cuda"
    cfg = Config(model=args.model, batch_size=args.batch_size, img_size=args.img_size)
    model, data_config = build_model(cfg, pretrained=False)
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = _grad_scaler(use_amp)
    crit = nn.CrossEntropyLoss()
    x = torch.randn(args.batch_size, 3, args.img_size, args.img_size, device=device)
    y = torch.randint(0, 102, (args.batch_size,), device=device)

    print(f"Device: {describe_device(device)} | model {args.model} | batch {args.batch_size} | "
          f"half precision {use_amp}")

    def step():
        opt.zero_grad(set_to_none=True)
        with _autocast(use_amp):
            loss = crit(model(x).float(), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    for _ in range(3):  # warm-up
        step()
    sync(device)
    t0 = time.perf_counter()
    for _ in range(args.steps):
        step()
    sync(device)
    ips = args.steps * args.batch_size / (time.perf_counter() - t0)
    print(f"GPU/CPU compute: {ips:,.0f} training images/s -> about {TRAIN_IMAGES / ips / 60:.1f} min "
          f"per epoch if image loading keeps up")

    if args.with_data:
        from src.data import build_data
        data = build_data(cfg, device.type, data_config["mean"], data_config["std"])
        loader = data.loaders["train"]
        it = iter(loader)
        next(it)  # start workers
        t0 = time.perf_counter()
        n = 0
        for _ in range(args.steps):
            xb, _ = next(it)
            n += len(xb)
        load_ips = n / (time.perf_counter() - t0)
        print(f"Image loading ({loader.num_workers} workers): {load_ips:,.0f} images/s -> "
              f"about {TRAIN_IMAGES / load_ips / 60:.1f} min per epoch for loading alone")
        slower = "image loading" if load_ips < ips else "the model"
        print(f"Bottleneck: {slower}. Expect about {TRAIN_IMAGES / min(ips, load_ips) / 60:.1f} min per epoch.")


if __name__ == "__main__":
    main()
