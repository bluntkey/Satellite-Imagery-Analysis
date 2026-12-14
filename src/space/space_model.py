import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from typing import Optional


class SpaceSatelliteModel(nn.Module):
    """
    Neural model specialized for Deep Space and Planetary Satellite Imagery
    (Galaxies, Nebulae, Star Clusters, Lunar/Martian Craters, Orbital Spacecraft).
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 7,
        backbone: str = "resnet34",
        pretrained_weights: Optional[str] = "imagenet"
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes

        self.model = smp.DeepLabV3Plus(
            encoder_name=backbone,
            encoder_weights=pretrained_weights,
            in_channels=in_channels,
            classes=num_classes,
            activation=None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
