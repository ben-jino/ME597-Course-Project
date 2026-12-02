"""All training settings in one place.

Every run saves its full Config to runs/<run_name>/config.json and adds a row
to runs/experiments.csv, so results can always be traced back to settings.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_CHOICES = ["efficientnet_b0", "convnext_tiny", "resnet50", "small_cnn",
                 "mobilenetv3_large_100", "vit_small_patch16_224"]
FINETUNE_CHOICES = ["full", "head", "staged"]
AUGMENT_CHOICES = ["light", "standard", "strong"]
IMBALANCE_CHOICES = ["none", "weighted_loss", "balanced_sampler"]


@dataclass
class Config:
    # Paths
    data_root: str = str(PROJECT_ROOT / "data" / "ip102_v1.1")
    run_dir: str = str(PROJECT_ROOT / "runs")
    run_name: str = ""              # empty = automatic name with model + time

    # Model
    model: str = "efficientnet_b0"  # see MODEL_CHOICES
    pretrained: bool = True         # ImageNet weights (ignored for small_cnn)
    drop_rate: float = 0.2          # dropout before the final layer

    # Fine-tuning strategy (same idea as case study 3's freeze strategies)
    finetune: str = "full"          # full = train everything, head = backbone frozen,
                                    # staged = head only first, then everything
    head_epochs: int = 2            # staged only: epochs with the backbone frozen

    # Optimisation
    epochs: int = 15
    patience: int = 4               # early stop after this many epochs with no val macro F1 gain
    batch_size: int = 64
    lr: float = 3e-4                # backbone learning rate (AdamW)
    head_lr_mult: float = 10.0      # final layer learns this many times faster
    weight_decay: float = 0.05
    warmup_epochs: int = 1
    label_smoothing: float = 0.1

    # Data
    img_size: int = 224
    augment: str = "standard"       # see AUGMENT_CHOICES
    imbalance: str = "weighted_loss"  # see IMBALANCE_CHOICES
    subset_fraction: float = 1.0    # e.g. 0.05 for a quick smoke test
    num_workers: int = -1           # -1 = choose automatically, 0 = load in main process

    # Misc
    seed: int = 0
    device: str = "auto"            # auto, cuda, mps or cpu
    amp: bool = True                # half precision; only used on NVIDIA GPUs
    notes: str = ""                 # free text saved with the run
    resume: str = ""                # path to a stopped run folder to continue it
                                    # (its saved settings are used; other flags are ignored)

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        data = json.loads(Path(path).read_text())
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    def validate(self) -> None:
        checks = [("model", MODEL_CHOICES), ("finetune", FINETUNE_CHOICES),
                  ("augment", AUGMENT_CHOICES), ("imbalance", IMBALANCE_CHOICES)]
        for name, options in checks:
            if getattr(self, name) not in options:
                raise ValueError(f"{name}={getattr(self, name)!r} is not one of {options}")
        if not 0 < self.subset_fraction <= 1:
            raise ValueError("subset_fraction must be in (0, 1]")
        if self.finetune == "staged" and self.head_epochs >= self.epochs:
            raise ValueError("staged fine-tuning needs head_epochs < epochs")


def _str2bool(v: str) -> bool:
    return str(v).lower() in {"1", "true", "yes", "y"}


def config_from_cli(argv=None) -> Config:
    """Build a Config from command-line flags, e.g. --model convnext_tiny --epochs 20."""
    parser = argparse.ArgumentParser(description="Train an IP102 classifier")
    defaults = Config()
    for f in fields(Config):
        default = getattr(defaults, f.name)
        if isinstance(default, bool):
            parser.add_argument(f"--{f.name}", type=_str2bool, default=default)
        else:
            parser.add_argument(f"--{f.name}", type=type(default), default=default)
    args = parser.parse_args(argv)
    return Config(**vars(args))
