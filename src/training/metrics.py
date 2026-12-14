import numpy as np
import torch
from typing import Dict, List


class GeospatialMetrics:
    """
    Computes confusion matrix, per-class IoU, Mean IoU (mIoU),
    Overall Accuracy (OA), and F1-Scores.
    """

    def __init__(self, num_classes: int, class_names: Dict[int, str]):
        self.num_classes = num_classes
        self.class_names = class_names
        self.reset()

    def reset(self):
        self.confusion_matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        """
        preds: (B, H, W) or (B, C, H, W) logits
        targets: (B, H, W)
        """
        if preds.dim() == 4:
            preds = torch.argmax(preds, dim=1)

        p = preds.view(-1).cpu().numpy()
        t = targets.view(-1).cpu().numpy()

        # Filter out invalid indices if any
        mask = (t >= 0) & (t < self.num_classes)
        p = p[mask]
        t = t[mask]

        # Fast 2D histogram confusion matrix update
        cm = np.bincount(
            self.num_classes * t + p,
            minlength=self.num_classes ** 2
        ).reshape(self.num_classes, self.num_classes)

        self.confusion_matrix += cm

    def compute(self) -> Dict[str, float]:
        cm = self.confusion_matrix
        total_pixels = cm.sum()

        if total_pixels == 0:
            return {"mIoU": 0.0, "Overall_Accuracy": 0.0}

        overall_acc = np.diag(cm).sum() / total_pixels

        ious = []
        f1_scores = []
        metrics = {"Overall_Accuracy": float(overall_acc)}

        for c in range(self.num_classes):
            tp = cm[c, c]
            fp = cm[:, c].sum() - tp
            fn = cm[c, :].sum() - tp

            denom_iou = tp + fp + fn
            iou = tp / denom_iou if denom_iou > 0 else 0.0
            ious.append(iou)

            denom_f1 = 2 * tp + fp + fn
            f1 = (2 * tp) / denom_f1 if denom_f1 > 0 else 0.0
            f1_scores.append(f1)

            c_name = self.class_names.get(c, f"Class_{c}")
            metrics[f"IoU_{c_name}"] = float(iou)
            metrics[f"F1_{c_name}"] = float(f1)

        metrics["mIoU"] = float(np.mean(ious))
        metrics["Mean_F1"] = float(np.mean(f1_scores))

        return metrics
