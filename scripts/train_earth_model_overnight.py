import os
import sys
import time
import json
import random
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Tuple

# Add root directory to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageEnhance, ImageOps

# Ensure outputs directory
OUTPUT_DIR = BASE_DIR / "outputs"
CURRICULUM_DIR = BASE_DIR / "data" / "earth_learning_curriculum"
LOG_FILE = CURRICULUM_DIR / "training.log"
CHECKPOINT_PATH = OUTPUT_DIR / "earth_model_checkpoint.pt"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CURRICULUM_DIR.mkdir(parents=True, exist_ok=True)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(str(LOG_FILE), encoding="utf-8", mode="a"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("EarthOvernightTrainer")


# -----------------------------------------------------------------------------
# 1. Earth Curriculum Dataset with Visual Augmentation
# -----------------------------------------------------------------------------
class EarthCurriculumDataset(Dataset):
    """
    Earth observation dataset covering Natural Disasters, War-Torn Places, and Historical Sites.
    The model inspects:
    1. The satellite image.
    2. Description of what it actually is.
    3. Detailed explanation of what is happening physically and geologically.
    4. Exact coordinates and labels of each object in the image.
    """
    def __init__(self, json_path: Path, images_dir: Path, augment: bool = True):
        self.images_dir = images_dir
        self.augment = augment
        with open(json_path, "r", encoding="utf-8") as f:
            self.scenes: List[Dict[str, Any]] = json.load(f)

        # Build vocabulary of object labels across curriculum
        self.label_to_idx = {"Background": 0}
        for s in self.scenes:
            for obj in s.get("objects", []):
                lbl = obj.get("label", "Feature")
                if lbl not in self.label_to_idx:
                    self.label_to_idx[lbl] = len(self.label_to_idx)
        self.idx_to_label = {v: k for k, v in self.label_to_idx.items()}

    def __len__(self) -> int:
        return len(self.scenes)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        scene = self.scenes[idx]
        img_path = self.images_dir / scene["image_file"]

        if not img_path.exists():
            raise FileNotFoundError(f"Curriculum image not found: {img_path}")

        pil_img = Image.open(img_path).convert("RGB")
        w_orig, h_orig = pil_img.size

        # Image Augmentation for overnight continuous generalization
        if self.augment:
            if random.random() > 0.5:
                pil_img = ImageOps.mirror(pil_img)
            if random.random() > 0.4:
                enhancer = ImageEnhance.Color(pil_img)
                pil_img = enhancer.enhance(random.uniform(0.85, 1.25))
            if random.random() > 0.4:
                enhancer = ImageEnhance.Contrast(pil_img)
                pil_img = enhancer.enhance(random.uniform(0.85, 1.25))

        # Standardize input resolution (512x512)
        target_size = (512, 512)
        resized_img = pil_img.resize(target_size, Image.Resampling.LANCZOS)
        img_np = np.array(resized_img, dtype=np.float32) / 255.0
        # Transpose to (3, H, W)
        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).float()

        # Normalize with standard satellite optical mean/std
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img_tensor = (img_tensor - mean) / std

        # Parse ground-truth bounding boxes and labels (max 5 objects per scene)
        max_objs = 5
        bboxes_norm = np.zeros((max_objs, 4), dtype=np.float32) # [y1, x1, y2, x2] in 0..1
        labels = np.zeros((max_objs,), dtype=np.int64)
        is_trigger = np.zeros((max_objs,), dtype=np.float32)
        mask_valid = np.zeros((max_objs,), dtype=np.float32)

        for i, obj in enumerate(scene.get("objects", [])[:max_objs]):
            b = obj.get("bbox_norm", [0, 0, 1000, 1000])
            # Normalize to 0..1
            bboxes_norm[i] = [b[0] / 1000.0, b[1] / 1000.0, b[2] / 1000.0, b[3] / 1000.0]
            lbl = obj.get("label", "Feature")
            labels[i] = self.label_to_idx.get(lbl, 0)
            is_trigger[i] = 1.0 if obj.get("is_source_trigger", False) else 0.0
            mask_valid[i] = 1.0

        return {
            "image": img_tensor,
            "id": scene["id"],
            "location": scene.get("location", ""),
            "capturing_satellite": scene.get("capturing_satellite", ""),
            "what_it_actually_is": scene.get("what_it_actually_is", ""),
            "what_is_happening": scene.get("what_is_happening", ""),
            "bboxes": torch.from_numpy(bboxes_norm),
            "labels": torch.from_numpy(labels),
            "is_trigger": torch.from_numpy(is_trigger),
            "mask_valid": torch.from_numpy(mask_valid),
            "num_objects": len(scene.get("objects", [])[:max_objs])
        }


# -----------------------------------------------------------------------------
# 2. Earth Observatory Multi-Task Vision & Grounding Architecture
# -----------------------------------------------------------------------------
class EarthObservatoryVisionAdapter(nn.Module):
    """
    Multi-task Earth Observation Adapter:
    - Deep convolutional feature extractor.
    - Semantic scene understanding & dynamics embedding head.
    - Object localization & key findings grounding head (bounding box regression + classification).
    """
    def __init__(self, num_classes: int = 40, embed_dim: int = 512):
        super().__init__()
        # Backbone feature extractor: Multi-scale residual blocks
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        self.layer1 = self._make_res_block(64, 128, stride=2)
        self.layer2 = self._make_res_block(128, 256, stride=2)
        self.layer3 = self._make_res_block(256, 512, stride=2)

        # Global average pool for scene description embedding
        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        # Scene description & physical dynamics projection head
        self.scene_head = nn.Sequential(
            nn.Linear(512, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim)
        )

        # Key Findings Grounding Head: predicts bounding boxes & categories
        self.grounding_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 5 * (4 + num_classes + 1)) # 5 slots: (4 coords, num_classes, 1 is_trigger)
        )
        self.num_classes = num_classes

    def _make_res_block(self, in_c: int, out_c: int, stride: int = 1) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.conv1(x)
        feat = self.layer1(feat)
        feat = self.layer2(feat)
        feat = self.layer3(feat) # [B, 512, H/16, W/16]

        pooled = self.gap(feat).flatten(1) # [B, 512]
        scene_embed = self.scene_head(pooled) # [B, embed_dim]

        # Grounding predictions
        raw_grounding = self.grounding_head(pooled).view(-1, 5, 4 + self.num_classes + 1)
        # Bounding box coords constrained to [0, 1] via sigmoid
        pred_boxes = torch.sigmoid(raw_grounding[:, :, :4])
        # Category logits
        pred_logits = raw_grounding[:, :, 4: 4 + self.num_classes]
        # Source trigger indicator logit
        pred_trigger = raw_grounding[:, :, -1]

        return scene_embed, pred_boxes, pred_logits, pred_trigger


# -----------------------------------------------------------------------------
# 3. Grounding Loss & Metric Utilities
# -----------------------------------------------------------------------------
def calculate_iou(box1: torch.Tensor, box2: torch.Tensor) -> torch.Tensor:
    """Computes IoU between predicted boxes and ground-truth boxes: [y1, x1, y2, x2]."""
    y1 = torch.maximum(box1[..., 0], box2[..., 0])
    x1 = torch.maximum(box1[..., 1], box2[..., 1])
    y2 = torch.minimum(box1[..., 2], box2[..., 2])
    x2 = torch.minimum(box1[..., 3], box2[..., 3])

    intersection = torch.clamp(y2 - y1, min=0) * torch.clamp(x2 - x1, min=0)
    area1 = torch.clamp(box1[..., 2] - box1[..., 0], min=0) * torch.clamp(box1[..., 3] - box1[..., 1], min=0)
    area2 = torch.clamp(box2[..., 2] - box2[..., 0], min=0) * torch.clamp(box2[..., 3] - box2[..., 1], min=0)
    union = area1 + area2 - intersection + 1e-6
    return intersection / union


def compute_multi_task_loss(
    pred_boxes: torch.Tensor,
    pred_logits: torch.Tensor,
    pred_trigger: torch.Tensor,
    gt_boxes: torch.Tensor,
    gt_labels: torch.Tensor,
    gt_trigger: torch.Tensor,
    mask_valid: torch.Tensor
) -> Tuple[torch.Tensor, float]:
    """
    Computes Smooth L1 coordinate loss, Focal Classification loss, and Source Trigger loss.
    Returns (total_loss, mean_iou).
    """
    # 1. Coordinate regression loss (Smooth L1)
    diff = F.smooth_l1_loss(pred_boxes, gt_boxes, reduction="none")
    box_loss = (diff.sum(dim=-1) * mask_valid).sum() / (mask_valid.sum() + 1e-6)

    # 2. Classification loss
    cls_loss = F.cross_entropy(
        pred_logits.permute(0, 2, 1),
        gt_labels,
        reduction="none"
    )
    cls_loss = (cls_loss * mask_valid).sum() / (mask_valid.sum() + 1e-6)

    # 3. Source Trigger BCE loss
    trigger_loss = F.binary_cross_entropy_with_logits(
        pred_trigger,
        gt_trigger,
        reduction="none"
    )
    trigger_loss = (trigger_loss * mask_valid).sum() / (mask_valid.sum() + 1e-6)

    # 4. Metric: Mean IoU
    with torch.no_grad():
        ious = calculate_iou(pred_boxes, gt_boxes)
        mean_iou = float((ious * mask_valid).sum() / (mask_valid.sum() + 1e-6))

    total_loss = (box_loss * 3.0) + (cls_loss * 1.5) + (trigger_loss * 1.0)
    return total_loss, mean_iou


# -----------------------------------------------------------------------------
# 4. Overnight Continuous Training & Curriculum Learning Loop
# -----------------------------------------------------------------------------
def run_overnight_training():
    logger.info("=" * 70)
    logger.info("LAUNCHING OVERNIGHT EARTH OBSERVATION CURRICULUM TRAINING")
    logger.info("=" * 70)
    logger.info(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("Curriculum Scope: Natural Disasters, War-Torn Places, Historical Sites")
    logger.info("Learning Pipeline: Image -> Actual Description -> Physical Dynamics -> Key Finding Objects")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Target Hardware Engine: {device}")

    catalog_path = CURRICULUM_DIR / "curriculum_dataset.json"
    images_dir = CURRICULUM_DIR / "images"

    if not catalog_path.exists():
        logger.error(f"Catalog not found at {catalog_path}")
        return

    dataset = EarthCurriculumDataset(catalog_path, images_dir, augment=True)
    loader = DataLoader(dataset, batch_size=2, shuffle=True, drop_last=False)

    num_classes = len(dataset.label_to_idx)
    logger.info(f"Curriculum size: {len(dataset)} scenes | Distinct key finding classes: {num_classes}")

    model = EarthObservatoryVisionAdapter(num_classes=num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=50, T_mult=2)

    # Resume from checkpoint if present
    start_epoch = 1
    best_iou = 0.0
    if CHECKPOINT_PATH.exists():
        try:
            ckpt = torch.load(CHECKPOINT_PATH, map_location=device)
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            start_epoch = ckpt.get("epoch", 1) + 1
            best_iou = ckpt.get("best_iou", 0.0)
            logger.info(f"Resumed existing checkpoint from epoch {start_epoch} (Best mIoU: {best_iou:.3f})")
        except Exception as e:
            logger.warning(f"Could not load checkpoint: {e}. Starting fresh training.")

    total_epochs = 1000  # Overnight continuous training loop
    logger.info(f"Beginning progressive learning epochs 1..{total_epochs}...")

    try:
        for epoch in range(start_epoch, total_epochs + 1):
            model.train()
            epoch_loss = 0.0
            epoch_iou = 0.0
            num_batches = 0

            for batch in loader:
                imgs = batch["image"].to(device)
                gt_boxes = batch["bboxes"].to(device)
                gt_labels = batch["labels"].to(device)
                gt_trigger = batch["is_trigger"].to(device)
                mask_valid = batch["mask_valid"].to(device)

                optimizer.zero_grad(set_to_none=True)

                _, pred_boxes, pred_logits, pred_trigger = model(imgs)

                loss, batch_iou = compute_multi_task_loss(
                    pred_boxes=pred_boxes,
                    pred_logits=pred_logits,
                    pred_trigger=pred_trigger,
                    gt_boxes=gt_boxes,
                    gt_labels=gt_labels,
                    gt_trigger=gt_trigger,
                    mask_valid=mask_valid
                )

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
                optimizer.step()

                epoch_loss += loss.item()
                epoch_iou += batch_iou
                num_batches += 1

            scheduler.step()
            avg_loss = epoch_loss / max(1, num_batches)
            avg_iou = epoch_iou / max(1, num_batches)

            # Log periodically (every 5 epochs)
            if epoch % 5 == 0 or epoch == 1:
                lr_curr = optimizer.param_groups[0]["lr"]
                logger.info(
                    f"[Epoch {epoch:4d}/{total_epochs}] Loss: {avg_loss:.4f} | "
                    f"Key Findings mIoU: {avg_iou * 100:.2f}% | "
                    f"LR: {lr_curr:.6f}"
                )

            # Periodic checkpoint save (every 25 epochs or when improved)
            if avg_iou > best_iou or epoch % 25 == 0:
                if avg_iou > best_iou:
                    best_iou = avg_iou

                checkpoint_data = {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_iou": best_iou,
                    "num_classes": num_classes,
                    "label_to_idx": dataset.label_to_idx,
                    "timestamp": datetime.now().isoformat()
                }
                torch.save(checkpoint_data, str(CHECKPOINT_PATH))
                if epoch % 25 == 0:
                    logger.info(f"Saved model checkpoint to {CHECKPOINT_PATH} (Epoch {epoch})")

            # Progressive sleep to balance system load
            time.sleep(0.1)

    except KeyboardInterrupt:
        logger.info("Training paused by user/system signal.")
    except Exception as e:
        logger.error(f"Unexpected training error: {e}", exc_info=True)
    finally:
        logger.info(f"Training loop concluded. Checkpoint preserved at {CHECKPOINT_PATH}")


if __name__ == "__main__":
    run_overnight_training()
