"""Check the extracted IP102 data before training. No PyTorch needed.

    python scripts/check_data.py            # counts, labels, missing files, opens a sample of images
    python scripts/check_data.py --full     # opens every image (a few minutes) and lists bad ones

Writes reports/class_counts.csv, reports/class_distribution.png and, if any
image cannot be opened, data/bad_files.txt (training skips those files).
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image  # noqa: E402

from src.config import PROJECT_ROOT, Config  # noqa: E402
from src.dataset_index import (BAD_FILES_LIST, CROP_NAMES, class_to_crop,  # noqa: E402
                               load_class_names, load_split_index)


def try_open(path: Path):
    try:
        with Image.open(path) as im:
            im.convert("RGB").load()
            return path, im.size, None
    except Exception as e:  # noqa: BLE001
        return path, None, str(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default=Config().data_root)
    ap.add_argument("--full", action="store_true", help="open every image, not a sample")
    ap.add_argument("--sample", type=int, default=2000)
    args = ap.parse_args()

    idx = load_split_index(args.data_root)
    names = load_class_names()
    print(f"Data folder: {idx.root}")
    print(f"Labels in split files were {'1-102 (shifted to 0-101)' if idx.label_offset else '0-101'}")

    total = 0
    for split, samples in idx.samples.items():
        labels = [y for _, y in samples]
        total += len(samples)
        print(f"{split:5s}: {len(samples):6,d} images, {len(set(labels)):3d} classes, "
              f"{len(idx.missing[split]):,d} listed but not found")
        if idx.missing[split]:
            print(f"       first missing: {idx.missing[split][:3]}")
    print(f"total: {total:,d} images (paper: 75,222; split 45,095 / 7,508 / 22,619)")

    train_counts = idx.class_counts("train")
    order = sorted(range(102), key=lambda i: train_counts[i])
    print("\nFewest training images:", ", ".join(f"{names[i]} ({train_counts[i]})" for i in order[:5]))
    print("Most training images:  ", ", ".join(f"{names[i]} ({train_counts[i]})" for i in order[-5:]))
    print(f"Imbalance ratio (largest / smallest class): {max(train_counts) / max(min(train_counts), 1):.0f}x")
    crops = class_to_crop()
    crop_totals = Counter()
    for i, c in enumerate(train_counts):
        crop_totals[CROP_NAMES[crops[i]]] += c
    print("Training images per crop:", dict(crop_totals))
    print(f"Spotted lanternfly (class 68, '{names[67]}'): {train_counts[67]} training images")

    reports = PROJECT_ROOT / "reports"
    reports.mkdir(exist_ok=True)
    with open(reports / "class_counts.csv", "w", encoding="utf-8") as f:
        f.write("class_id,name,crop,train,val,test\n")
        val_c, test_c = idx.class_counts("val"), idx.class_counts("test")
        for i in range(102):
            f.write(f'{i + 1},"{names[i]}",{CROP_NAMES[crops[i]]},{train_counts[i]},{val_c[i]},{test_c[i]}\n')
    try:
        import matplotlib
        matplotlib.use("Agg")
        from src.metrics import plot_class_distribution
        plot_class_distribution(train_counts).savefig(reports / "class_distribution.png", dpi=150)
        print(f"\nSaved {reports / 'class_counts.csv'} and class_distribution.png")
    except Exception as e:  # noqa: BLE001
        print(f"(Skipped plot: {e})")

    all_paths = [p for samples in idx.samples.values() for p, _ in samples]
    to_check = all_paths if args.full else random.Random(0).sample(all_paths, min(args.sample, len(all_paths)))
    print(f"\nOpening {len(to_check):,d} images...")
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(try_open, to_check))
    bad = [(p, err) for p, _, err in results if err]
    sizes = [s for _, s, err in results if not err]
    if sizes:
        ws = sorted(s[0] for s in sizes)
        hs = sorted(s[1] for s in sizes)
        mid = len(sizes) // 2
        print(f"Image size: median {ws[mid]} x {hs[mid]} px, smallest width {ws[0]}, largest width {ws[-1]}")
    if bad:
        print(f"{len(bad)} unreadable images, e.g. {bad[0][0].name}: {bad[0][1]}")
        existing = set()
        if BAD_FILES_LIST.exists():
            existing = set(BAD_FILES_LIST.read_text().split())
        BAD_FILES_LIST.parent.mkdir(exist_ok=True)
        BAD_FILES_LIST.write_text("\n".join(sorted(existing | {p.name for p, _ in bad})) + "\n")
        print(f"Listed them in {BAD_FILES_LIST}; training will skip them.")
    else:
        print("All checked images open fine.")


if __name__ == "__main__":
    main()
