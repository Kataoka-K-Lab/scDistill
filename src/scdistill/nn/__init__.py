"""Neural network modules for scDistill.

4-Step Architecture:
- Encoder: X → Z (latent representation)
- Decoder: Z → X_corrected (batch-corrected expression via NB)

Training Steps:
- Step 1: Pre-train NB AutoEncoder
- Step 2: Apply Harmony to Z → Z*
- Step 3: Encoder Distillation (X → Z*)
- Step 4: Decoder Training from scratch (Z* → X)
"""

from .encoder import Encoder
from .decoder import Decoder
from .training import (
    get_device,
    SparseAwareDataset,
    nb_nll,
    train_step1_pretrain,
    train_step3_encoder,
    train_step4_decoder,
)

__all__ = [
    # Core modules
    "Encoder",
    "Decoder",
    # Utilities
    "get_device",
    "SparseAwareDataset",
    # Training functions
    "nb_nll",
    "train_step1_pretrain",
    "train_step3_encoder",
    "train_step4_decoder",
]
