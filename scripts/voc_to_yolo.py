"""Convert IP102's detection subset (Pascal VOC XML) to the YOLO format that Ultralytics trains on.

    python scripts/voc_to_yolo.py                  # one class, "insect" (detector for the cascade)
    python scripts/voc_to_yolo.py --classes all    # keep the pest classes (option 1: one-stage detector)

Reads   Data/Detection/VOC2007/   (extracts JPEGImages.tar and Annotations.tar first if needed)
Writes  Data/ip102_yolo/          (Data/ip102_yolo_all/ with --classes all)
          images/{train,val,test}/   the photos, as hard links: no extra disk space
          labels/{train,val,test}/   one .txt per photo, one line per box:
                                     class x_center y_center width height (fractions of the photo size)
          ip102_yolo.yaml            the dataset file the YOLO train command points to
Splits: the official test list stays the test set; trainval is split 90/10 into train and val.
Needs no PyTorch or Ultralytics.
"""
from __future__ import annotations

import argparse
import os
import random
import shutil
import sys
import tarfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import PROJECT_ROOT  # noqa: E402
from src.dataset_index import load_class_names  # noqa: E402

IMAGE_EXTS = (".jpg", ".JPG", ".jpeg", ".png")


def default_voc_dir() -> Path:
    for base in ("Data", "data"):
        p = PROJECT_ROOT / base / "Detection" / "VOC2007"
        if p.exists():
            return p
    return PROJECT_ROOT / "Data" / "Detection" / "VOC2007"


def find_dir(root: Path, name: str) -> Path | None:
    """The folder called `name` at or below root (2 levels), e.g. VOC2007/JPEGImages."""
    if (root / name).is_dir():
        return root / name
    for p in sorted(root.glob(f"*/{name}")) + sorted(root.glob(f"*/*/{name}")):
        if p.is_dir():
            return p
    return None


def ensure_extracted(voc: Path, name: str) -> Path:
    found = find_dir(voc, name)
    if found:
        return found
    tar = voc / f"{name}.tar"
    if not tar.exists():
        sys.exit(f"Neither {voc / name}/ nor {tar} exists. Download the IP102 Detection files first.")
    print(f"Extracting {tar.name} (one time only)...")
    with tarfile.open(tar) as tf:
        try:
            tf.extractall(voc, filter="data")
        except TypeError:  # Python without the extraction filter
            tf.extractall(voc)
    found = find_dir(voc, name)
    if not found:
        sys.exit(f"Extracted {tar.name} but found no {name}/ folder inside {voc}")
    return found


def read_ids(path: Path) -> list[str]:
    return [line.split()[0] for line in path.read_text().splitlines() if line.strip()]


def image_size(img_path: Path) -> tuple[int, int]:
    from PIL import Image
    with Image.open(img_path) as im:
        return im.size


def parse_xml(xml_path: Path, stats: Counter):
    """Parse one annotation file. A few IP102 files hold the same annotation written twice,
    which is invalid XML; keep the first copy."""
    try:
        return ET.parse(xml_path).getroot()
    except ET.ParseError:
        text = xml_path.read_text(encoding="utf-8", errors="replace")
        end = text.find("</annotation>")
        if end == -1:
            raise
        stats["xml_repaired"] += 1
        print(f"  repaired {xml_path.name}: kept the first <annotation> block")
        return ET.fromstring(text[: end + len("</annotation>")])


def convert_one(xml_path: Path, img_path: Path, single_class: bool, stats: Counter) -> list[str]:
    """YOLO label lines for one photo."""
    root = parse_xml(xml_path, stats)
    w = int(float(root.findtext("size/width", "0") or 0))
    h = int(float(root.findtext("size/height", "0") or 0))
    if w <= 0 or h <= 0:  # size missing in the XML: read it from the photo
        w, h = image_size(img_path)
        stats["size_from_image"] += 1
    lines = []
    for obj in root.findall("object"):
        box = obj.find("bndbox")
        if box is None:
            stats["boxes_skipped"] += 1
            continue
        x1, y1, x2, y2 = (float(box.findtext(k, "0")) for k in ("xmin", "ymin", "xmax", "ymax"))
        x1, x2 = max(0.0, min(x1, x2)), min(float(w), max(x1, x2))  # keep the box inside the photo
        y1, y2 = max(0.0, min(y1, y2)), min(float(h), max(y1, y2))
        if x2 - x1 < 1 or y2 - y1 < 1:
            stats["boxes_skipped"] += 1
            continue
        cls = 0 if single_class else int(obj.findtext("name", "-1").strip())
        if not single_class and not 0 <= cls <= 101:
            stats["boxes_skipped"] += 1
            continue
        xc, yc = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        bw, bh = (x2 - x1) / w, (y2 - y1) / h
        lines.append(f"{cls} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        stats["boxes"] += 1
    return lines


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)  # same file on disk, no extra space
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser(description="IP102 detection subset: Pascal VOC -> YOLO format")
    ap.add_argument("--voc", default=str(default_voc_dir()), help="folder with the VOC2007 files")
    ap.add_argument("--out", default=None, help="output folder (default Data/ip102_yolo)")
    ap.add_argument("--classes", default="insect", choices=["insect", "all"],
                    help="insect = every box is class 0; all = keep the pest class numbers")
    ap.add_argument("--val_fraction", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    voc = Path(args.voc).expanduser()
    single = args.classes == "insect"
    out = Path(args.out) if args.out else voc.parent.parent / ("ip102_yolo" if single else "ip102_yolo_all")
    img_dir = ensure_extracted(voc, "JPEGImages")
    ann_dir = ensure_extracted(voc, "Annotations")
    sets = find_dir(voc, "ImageSets")
    if not sets or not (sets / "Main" / "trainval.txt").exists():
        sys.exit(f"No ImageSets/Main/trainval.txt under {voc}")

    trainval = read_ids(sets / "Main" / "trainval.txt")
    test = read_ids(sets / "Main" / "test.txt")
    rng = random.Random(args.seed)
    shuffled = trainval[:]
    rng.shuffle(shuffled)
    n_val = round(len(shuffled) * args.val_fraction)
    splits = {"train": sorted(shuffled[n_val:]), "val": sorted(shuffled[:n_val]), "test": test}

    stats = Counter()
    per_split = {}
    for split, ids in splits.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        n_img = n_box = n_empty = 0
        for i, name in enumerate(ids, 1):
            xml_path = ann_dir / f"{name}.xml"
            img_path = next((img_dir / f"{name}{e}" for e in IMAGE_EXTS if (img_dir / f"{name}{e}").exists()), None)
            if img_path is None or not xml_path.exists():
                stats["missing_photo_or_xml"] += 1
                continue
            try:
                lines = convert_one(xml_path, img_path, single, stats)
            except Exception as e:  # noqa: BLE001  unreadable annotation: leave the photo out
                stats["xml_unreadable"] += 1
                print(f"  skipped {xml_path.name}: {e}")
                continue
            link_or_copy(img_path, out / "images" / split / img_path.name)
            (out / "labels" / split / f"{img_path.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            n_img += 1
            n_box += len(lines)
            n_empty += not lines
            if i % 5000 == 0:
                print(f"  {split}: {i:,} / {len(ids):,}")
        per_split[split] = (n_img, n_box, n_empty)

    if single:
        names_yaml = "  0: insect\n"
    else:
        names_yaml = "".join(f"  {i}: \"{n}\"\n" for i, n in enumerate(load_class_names()))
    yaml_path = out / "ip102_yolo.yaml"
    yaml_path.write_text(
        f"# IP102 detection subset in YOLO format, made by scripts/voc_to_yolo.py\n"
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n{names_yaml}")

    print(f"\nWrote {out}")
    for split, (n_img, n_box, n_empty) in per_split.items():
        print(f"  {split:5s}: {n_img:6,d} photos, {n_box:6,d} boxes, {n_empty} photos without a box")
    skipped = {k: v for k, v in stats.items() if k != "boxes"}
    if skipped:
        print(f"  notes: {dict(skipped)}")
    print(f"Classes: {'1 (insect)' if single else '102 pest classes'}. Dataset file: {yaml_path}")
    print("Next: pip install ultralytics, then e.g.\n"
          f"  yolo detect train data={yaml_path} model=yolo11n.pt epochs=30 imgsz=640")


if __name__ == "__main__":
    main()
