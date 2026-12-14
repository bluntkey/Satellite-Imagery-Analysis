import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Multiclass Dice Loss directly optimizing the overlap between
    prediction and ground truth. Essential for class-imbalanced satellite data.
    """

    def __init__(self, smooth: float = 1e-5, ignore_index: int = -100):
        super().__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = logits.shape[1]
        probs = F.softmax(logits, dim=1)

        # One-hot encode targets
        targets_one_hot = F.one_hot(targets.clamp(min=0), num_classes=num_classes)
        targets_one_hot = targets_one_hot.permute(0, 3, 1, 2).float()

        dice_total = 0.0
        valid_classes = 0

        for c in range(num_classes):
            if c == self.ignore_index:
                continue

            p = probs[:, c, :, :]
            t = targets_one_hot[:, c, :, :]

            intersection = (p * t).sum()
            cardinality = p.sum() + t.sum()

            dice_c = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
            dice_total += (1.0 - dice_c)
            valid_classes += 1

        return dice_total / max(1, valid_classes)


class FocalLoss(nn.Module):
    """
    Focal Loss down-weights well-classified background regions and focuses
    gradients on ambiguous boundaries and rare geospatial targets (e.g., roads, ponds).
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, ignore_index: int = -100):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, targets, ignore_index=self.ignore_index, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1.0 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()


class GeospatialComboLoss(nn.Module):
    """
    Combined Focal + Dice loss.
    """

    def __init__(self, dice_weight: float = 0.5, focal_weight: float = 0.5):
        super().__init__()
        self.dice_loss = DiceLoss()
        self.focal_loss = FocalLoss()
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        d_loss = self.dice_loss(logits, targets)
        f_loss = self.focal_loss(logits, targets)
        return self.dice_weight * d_loss + self.focal_weight * f_loss
