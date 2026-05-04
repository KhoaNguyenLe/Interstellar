"""Model architectures and loss functions for Interstellar."""

from .models import (
    ResNet50Tracker,
    EfficientNetV2Tracker,
    ViTTracker,
    ConvNeXtTracker,
)
from .losses import (
    AngleMSELoss,
    POARegretLoss,
    ActionClassLoss,
    HorizonRegretLoss,
)

__all__ = [
    "ResNet50Tracker",
    "EfficientNetV2Tracker",
    "ViTTracker",
    "ConvNeXtTracker",
    "AngleMSELoss",
    "POARegretLoss",
    "ActionClassLoss",
    "HorizonRegretLoss",
]
