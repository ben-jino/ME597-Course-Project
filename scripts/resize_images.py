"""Optional: make a smaller copy of IP102 with the short side resized to 256 px.

Training resizes every image to 224 px anyway, so decoding big JPEGs every epoch is
wasted work. With the copy, each epoch spends less time loading images. No PyTorch needed.

    python scripts/resize_images.py                    # writes data/ip102_256/
    python -m src.train --data_root data/ip102_256     # then train on the copy
"""
from __future__ import annotations

import argparse
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageFile  # noqa: E402

from src.config import PROJECT_ROOT, Config  # noqa: E402
from src.dataset_index import SPLITS, find_data_root, load_split_index  # noqa: E402

ImageFile.LOAD_TRUNCATED_IMAGES = True


def resize_one(job):
    src, dst, short = job
    if dst.exists():
        return None
    try:
        with Image.open(src) as im:
            im = im.convert("RGB")
            w, h = im.size
            scale = short / min(w, h)
            if scale < 1:
                im = im.resize((round(w * scale), round(h * scale)), Image.Resampling.BICUBIC)
            dst.parent.mkdir(parents=True, exist_ok=True)
            im.save(dst, "JPEG", quality=92)
        return None
    except Exception as e:  # noqa: BLE001
        return f"{src.name}: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default=Config().data_root)
    ap.add_argument("--out", default=str(PROJECT_ROOT / "data" / "ip102_256"))
    ap.add_argument("--short_side", type=int, default=256)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    root = find_data_root(args.data_root)
    idx = load_split_index(root)
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    jobs = []
    for split in SPLITS:
        if (root / f"{split}.txt").exists():
            shutil.copy(root / f"{split}.txt", out / f"{split}.txt")
        for path, _ in idx.samples.get(split, []):
            # keep the same sub-path under images/ so the copied split files still match
            if (root / "images") in path.parents:
                dst = out / "images" / path.relative_to(root / "images")
            else:
                dst = out / "images" / path.name
            jobs.append((path, dst, args.short_side))

    print(f"Resizing {len(jobs):,d} images into {out} ...")
    errors = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, err in enumerate(pool.map(resize_one, jobs, chunksize=64), 1):
            if err:
                errors.append(err)
            if i % 5000 == 0:
                print(f"  {i:,d} / {len(jobs):,d}")
    print(f"Done. {len(errors)} errors." + (f" First: {errors[0]}" if errors else ""))
    print(f"Train on it with: python -m src.train --data_root {out}")


if __name__ == "__main__":  # required on Windows and macOS for the process pool
    main()
