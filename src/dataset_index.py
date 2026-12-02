"""Find the IP102 files on disk and read the official splits.

Pure Python (no PyTorch), so scripts/check_data.py can run before torch is installed.
"""
from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .config import PROJECT_ROOT

SPLITS = ("train", "val", "test")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}
CLASSES_FILE = PROJECT_ROOT / "resources" / "classes.txt"

# IP102 groups its 102 classes by the crop they damage (class numbers 1-102, inclusive).
CROP_RANGES = [
    ("Rice", 1, 14), ("Corn", 15, 27), ("Wheat", 28, 36), ("Beet", 37, 44),
    ("Alfalfa", 45, 57), ("Vitis", 58, 73), ("Citrus", 74, 92), ("Mango", 93, 102),
]
CROP_NAMES = [name for name, _, _ in CROP_RANGES]


def load_class_names(path: str | Path = CLASSES_FILE) -> list[str]:
    """Return 102 class names, index 0 = class 1 in classes.txt."""
    names = {}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        number, _, name = line.partition(" ")
        names[int(number)] = " ".join(name.split())  # collapse tabs and spaces
    return [names[i] for i in sorted(names)]


def class_to_crop() -> list[int]:
    """Crop index (0-7) for each class index (0-101)."""
    out = []
    for crop_idx, (_, lo, hi) in enumerate(CROP_RANGES):
        out.extend([crop_idx] * (hi - lo + 1))
    return out


def find_data_root(data_root: str | Path) -> Path:
    """Return the folder holding train.txt. Handles a nested extraction like ip102_v1.1/ip102_v1.1/."""
    root = Path(data_root).expanduser()
    if (root / "train.txt").exists():
        return root
    # Fall back to the project's data folder (either spelling, for case-sensitive Linux disks)
    candidates = [root] if root.exists() else [PROJECT_ROOT / "data", PROJECT_ROOT / "Data"]
    for search_from in candidates:
        if not search_from.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(search_from):
            depth = len(Path(dirpath).relative_to(search_from).parts)
            if "train.txt" in filenames:
                return Path(dirpath)
            dirnames[:] = [] if depth >= 3 else [d for d in dirnames if d != "images"]
    raise FileNotFoundError(
        f"Could not find train.txt under {root}.\n"
        "Download ip102_v1.1.tar from the IP102 Google Drive (Classification folder) and extract it "
        "into the project's data/ folder, so that data/ip102_v1.1/train.txt exists.\n"
        "Mac or Windows terminal: tar -xf ip102_v1.1.tar -C data"
    )


@dataclass
class SplitIndex:
    root: Path
    samples: dict = field(default_factory=dict)       # split -> list[(Path, label)]
    label_offset: int = 0                             # subtracted from raw labels
    missing: dict = field(default_factory=dict)       # split -> list of names not found

    def labels(self, split: str) -> list[int]:
        return [y for _, y in self.samples[split]]

    def class_counts(self, split: str, num_classes: int = 102) -> list[int]:
        c = Counter(self.labels(split))
        return [c.get(i, 0) for i in range(num_classes)]


def _read_split_file(path: Path) -> list[tuple[str, int]]:
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        rows.append((" ".join(parts[:-1]), int(parts[-1])))
    return rows


def _build_name_index(root: Path) -> dict[str, Path]:
    index = {}
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            if Path(name).suffix.lower() in IMAGE_EXTS:
                index.setdefault(name, Path(dirpath) / name)
    return index


def load_split_index(data_root: str | Path, exclude: set[str] | None = None) -> SplitIndex:
    """Read train/val/test split files and resolve every image path.

    Labels are shifted to 0-101 if the files use 1-102. Images listed in
    `exclude` (file names, e.g. unreadable files found by check_data.py) are dropped.
    """
    root = find_data_root(data_root)
    exclude = exclude or set()
    raw = {s: _read_split_file(root / f"{s}.txt") for s in SPLITS if (root / f"{s}.txt").exists()}
    if "train" not in raw:
        raise FileNotFoundError(f"No train.txt in {root}")

    all_labels = [y for rows in raw.values() for _, y in rows]
    lo, hi = min(all_labels), max(all_labels)
    if lo == 0 and hi <= 101:
        offset = 0
    elif lo >= 1 and hi == 102:
        offset = 1
    else:
        raise ValueError(f"Unexpected label range {lo}..{hi}; expected 0..101 or 1..102")

    # Work out where images live: root/images/<name>, root/<name>, or anywhere below root.
    first_name = raw["train"][0][0]
    if (root / "images" / first_name).exists():
        resolve = lambda n: root / "images" / n  # noqa: E731
    elif (root / first_name).exists():
        resolve = lambda n: root / n  # noqa: E731
    else:
        name_index = _build_name_index(root)
        resolve = lambda n: name_index.get(Path(n).name, root / "images" / n)  # noqa: E731

    idx = SplitIndex(root=root, label_offset=offset)
    for split, rows in raw.items():
        kept, missing = [], []
        for name, y in rows:
            if Path(name).name in exclude:
                continue
            p = resolve(name)
            if p.exists():
                kept.append((p, y - offset))
            else:
                missing.append(name)
        idx.samples[split] = kept
        idx.missing[split] = missing
    return idx


def read_exclude_list(path: str | Path) -> set[str]:
    p = Path(path)
    if not p.exists():
        return set()
    return {line.strip() for line in p.read_text().splitlines() if line.strip()}


BAD_FILES_LIST = PROJECT_ROOT / "data" / "bad_files.txt"
