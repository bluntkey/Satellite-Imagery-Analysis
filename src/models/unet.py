import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from typing import Optional


class SatelliteUNet(nn.Module):
    """
    U-Net architecture tailored for multi-spectral satellite imagery.
    Supports arbitrary number of spectral bands (RGB, NIR, SWIR, etc.)
    and leverages ImageNet pre-trained backbones.
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 5,
        backbone: str = "resnet34",
        pretrained_weights: Optional[str] = "imagenet"
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes

        # SMP allows setting in_channels != 3 directly.
        # It expands the first conv layer and initializes extra channels by averaging pretrained weights.
        self.model = smp.Unet(
            encoder_name=backbone,
            encoder_weights=pretrained_weights,
            in_channels=in_channels,
            classes=num_classes,
            activation=None  # Output raw logits for numerical stability with Loss
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class SatelliteDeepLabV3Plus(nn.Module):
    """
    DeepLabV3+ architecture with Atrous Spatial Pyramid Pooling (ASPP)
    for multi-scale geospatial feature extraction.
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 5,
        backbone: str = "resnet34",
        pretrained_weights: Optional[str] = "imagenet"
    ):
        super().__init__()
        self.model = smp.DeepLabV3Plus(
            encoder_name=backbone,
            encoder_weights=pretrained_weights,
            in_channels=in_channels,
            classes=num_classes,
            activation=None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
