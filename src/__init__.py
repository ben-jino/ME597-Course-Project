"""ME 597 course project: insect pest classification on IP102.

Lets PyTorch fall back to the CPU for the few operations the Apple GPU (MPS)
does not support yet. This only takes effect if `src` is imported before torch.
"""
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
