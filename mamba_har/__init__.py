"""Mamba-1 HAR robustness research package.

The Mamba-1 implementation here is deliberately kept in the same spirit as the
original notebook in this repository (``03_depthwise_conv.ipynb``):
``SelectiveSSM``, ``MambaBlock`` and ``MambaModel`` with a Hillis-Steele
(doubling) parallel scan.  The mathematical semantics follow Gu & Dao (2023),
"Mamba: Linear-Time Sequence Modeling with Selective State Spaces".
"""

from .mamba1 import MambaBlock, MambaModel, SelectiveSSM, selective_scan_reference

__all__ = [
    "SelectiveSSM",
    "MambaBlock",
    "MambaModel",
    "selective_scan_reference",
]
