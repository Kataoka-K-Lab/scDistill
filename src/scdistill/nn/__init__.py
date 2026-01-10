"""Neural network modules for scDistill."""

from .zinb import ZINB, zinb_nll, ZINBDecoder, nb_nll, NBDecoder
from .distillation import (
    DistillationMLP,
    train_distillation,
    pretrain_zinb_autoencoder,
    get_embedding,
    get_reconstructed_expression,
    RidgeDecoder as _LegacyRidgeDecoder,  # Backward compat alias
    # Backward compatibility
    HarmonyMLP,
    train_harmony_distillation,
)
from .decoders import (
    BaseDecoder,
    RidgeDecoder,
    MLPDecoder,
    create_decoder,
)

__all__ = [
    # Distillation MLP
    "DistillationMLP",
    "train_distillation",
    "pretrain_zinb_autoencoder",
    "get_embedding",
    "get_reconstructed_expression",
    # Decoders
    "BaseDecoder",
    "RidgeDecoder",
    "MLPDecoder",
    "create_decoder",
    # ZINB / NB
    "ZINB",
    "zinb_nll",
    "ZINBDecoder",
    "nb_nll",
    "NBDecoder",
    # Backward compatibility
    "HarmonyMLP",
    "train_harmony_distillation",
]
