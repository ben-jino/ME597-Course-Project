"""Make a half-size copy of a run's weights, best_fp16.pth, that fits under GitHub's 100 MiB file limit.

    python scripts/shrink_weights.py runs/1203-2201_convnext_tiny_full_weighted_loss

Each weight is stored as a 16-bit number instead of a 32-bit one, so the file is about half the
size (ConvNeXt-Tiny: 106 MiB -> 53 MiB). The script then runs both versions on validation photos
and prints how often they agree. The code loads best_fp16.pth automatically when a run folder has
no best.pth, for example after a teammate clones the repo; best.pth stays git-ignored on your Mac.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src  # noqa: E402,F401  (sets the Apple GPU fallback before torch loads)


def main():
    ap = argparse.ArgumentParser(description="Half-size (float16) copy of a run's best.pth")
    ap.add_argument("run", help="run folder, e.g. runs/1203-2201_convnext_tiny_full_weighted_loss")
    ap.add_argument("--check", type=int, default=500, help="validation photos to compare (0 = skip)")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    import numpy as np
    import torch
    from PIL import Image

    from src.config import Config
    from src.models import build_model
    from src.train import get_device

    run = Path(args.run)
    full_path, half_path = run / "best.pth", run / "best_fp16.pth"
    if not full_path.exists():
        sys.exit(f"No {full_path}")
    ckpt = torch.load(full_path, map_location="cpu", weights_only=False)
    full_state = ckpt["model"]
    ckpt["model"] = {k: v.half() if v.is_floating_point() else v for k, v in full_state.items()}
    ckpt["weights_dtype"] = "float16"
    torch.save(ckpt, half_path)
    mib = lambda p: p.stat().st_size / 2**20  # noqa: E731
    print(f"Wrote {half_path}: {mib(half_path):.1f} MiB (best.pth is {mib(full_path):.1f} MiB)")
    if mib(half_path) >= 100:
        print("Still over GitHub's 100 MiB limit: share it through Drive instead.")

    if not args.check:
        return
    npz = run / "val_predictions.npz"
    if not npz.exists():
        print(f"No {npz}: skipping the check")
        return
    from src.data import build_transforms
    cfg = Config.load(run / "config.json")
    dev = get_device(args.device)
    models = []
    for state in (full_state, ckpt["model"]):
        model, data_config = build_model(cfg, pretrained=False)
        model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
        models.append(model.to(dev).eval())
    tf = build_transforms(cfg.img_size, cfg.augment, False, data_config["mean"], data_config["std"])
    d = np.load(npz)
    pick = np.random.default_rng(0).permutation(len(d["labels"]))[: args.check]
    agree = right_full = right_half = 0
    max_diff = 0.0
    with torch.no_grad():
        for i in range(0, len(pick), 32):
            idx = pick[i:i + 32]
            x = torch.stack([tf(Image.open(str(d["paths"][j])).convert("RGB")) for j in idx]).to(dev)
            pf, ph = (torch.softmax(m(x).float(), 1).cpu().numpy() for m in models)
            y = d["labels"][idx]
            agree += int((pf.argmax(1) == ph.argmax(1)).sum())
            right_full += int((pf.argmax(1) == y).sum())
            right_half += int((ph.argmax(1) == y).sum())
            max_diff = max(max_diff, float(np.abs(pf - ph).max()))
    n = len(pick)
    print(f"On {n} validation photos: same top guess {agree / n:.1%}; accuracy {right_full / n:.1%} "
          f"(best.pth) vs {right_half / n:.1%} (best_fp16.pth); largest probability change {max_diff:.4f}")


if __name__ == "__main__":
    main()
