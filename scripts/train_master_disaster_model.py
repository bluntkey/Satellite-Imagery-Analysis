import os
import sys
import json
import time
import math
import random
from pathlib import Path
from typing import Dict, Any, List, Tuple
from collections import defaultdict
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler

# Add root directory to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from scripts.build_disaster_master_dataset import (
    DisasterSceneGenerator,
    DISASTER_CATEGORIES,
    DISASTER_TO_IDX
)
from scripts.evaluate_disaster_integrity import evaluate_model_on_benchmark

DATASET_DIR = BASE_DIR / "data" / "disaster_master_dataset"
OUTPUT_DIR = BASE_DIR / "outputs"
LOG_FILE = DATASET_DIR / "training.log"
CHECKPOINT_PATH = OUTPUT_DIR / "disaster_master_checkpoint.pt"
EARTH_CHECKPOINT_PATH = OUTPUT_DIR / "earth_model_checkpoint.pt"

DATASET_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------------------------
# 1. Multi-Task Deep Disaster Master Network
# -----------------------------------------------------------------------------
class DeepDisasterMasterNet(nn.Module):
    """
    Advanced Multi-Scale Neural Architecture for Satellite Disaster Analysis:
    - Multi-scale convolutional residual pyramid.
    - Branch 1: Disaster Event Classification (8 classes).
    - Branch 2: Key Findings Grounding & Bounding Box Regression ([y1, x1, y2, x2]).
    - Branch 3: Severity Index Regression (0.0 to 10.0 scale).
    """
    def __init__(self, num_classes: int = 8, embed_dim: int = 256):
        super().__init__()
        # Initial stem
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        # Residual stages
        self.stage1 = self._res_block(64, 128, stride=2)
        self.stage2 = self._res_block(128, 256, stride=2)
        self.stage3 = self._res_block(256, 512, stride=2)

        # Multi-scale spatial pooling
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.gmp = nn.AdaptiveMaxPool2d((1, 1))

        # Combined pooled features: 512 (avg) + 512 (max) = 1024
        self.shared_fc = nn.Sequential(
            nn.Linear(1024, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(0.2)
        )

        # Head 1: Disaster Classification (8 classes)
        self.classifier_head = nn.Linear(embed_dim, num_classes)

        # Head 2: Severity Index Regression (0.0 .. 10.0)
        self.severity_head = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1)
        )

        # Head 3: Key Findings Grounding (Predicts 3 primary bounding boxes [y1, x1, y2, x2])
        self.grounding_head = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 3 * 4) # 3 slots x 4 coordinates
        )

    def _res_block(self, in_c: int, out_c: int, stride: int = 1) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.GELU(),
            nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.GELU()
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.stem(x)
        feat = self.stage1(feat)
        feat = self.stage2(feat)
        feat = self.stage3(feat)

        avg_p = self.gap(feat).flatten(1)
        max_p = self.gmp(feat).flatten(1)
        pooled = torch.cat([avg_p, max_p], dim=1) # [B, 1024]
        shared = self.shared_fc(pooled)           # [B, embed_dim]

        logits = self.classifier_head(shared)     # [B, 8]
        severity = torch.sigmoid(self.severity_head(shared)) * 10.0 # [B, 1] in 0..10
        raw_boxes = self.grounding_head(shared).view(-1, 3, 4)
        pred_boxes = torch.sigmoid(raw_boxes)     # [B, 3, 4] normalized coordinates 0..1

        return logits, pred_boxes, severity


# -----------------------------------------------------------------------------
# 2. PyTorch Disaster Master Dataset (Trains across 10,240 scenes)
# -----------------------------------------------------------------------------
class MasterDisasterDataset(Dataset):
    def __init__(self, catalog_path: Path, augment: bool = True):
        with open(catalog_path, "r", encoding="utf-8") as f:
            self.catalog = json.load(f)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.catalog)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.catalog[idx]
        cat = item["category"]
        seed = item["seed"]

        # Deterministic procedural generation per sample seed
        rgb_arr, meta = DisasterSceneGenerator.generate_scene(cat, seed=seed)

        # Dynamic augmentation during training
        if self.augment:
            if random.random() > 0.5:
                rgb_arr = np.flip(rgb_arr, axis=2).copy()
            if random.random() > 0.5:
                rgb_arr = np.flip(rgb_arr, axis=1).copy()
            if random.random() > 0.3:
                # Spectral jitter
                jitter = np.random.uniform(0.9, 1.1, (3, 1, 1)).astype(np.float32)
                rgb_arr = np.clip(rgb_arr * jitter, 0.0, 1.0)

        # Standard satellite normalization
        img_tensor = torch.from_numpy(rgb_arr).float()
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        norm_tensor = (img_tensor - mean) / std

        # Parse ground-truth bounding box (primary feature)
        gt_objects = meta.get("objects", [])
        gt_boxes = np.zeros((3, 4), dtype=np.float32)
        has_box = np.zeros((3,), dtype=np.float32)

        for i, obj in enumerate(gt_objects[:3]):
            b = obj.get("bbox_norm", [0, 0, 1000, 1000])
            gt_boxes[i] = [b[0] / 1000.0, b[1] / 1000.0, b[2] / 1000.0, b[3] / 1000.0]
            has_box[i] = 1.0

        label_idx = meta["category_idx"]
        sev = float(meta.get("disaster_percentage", 0.0)) * 0.1

        return {
            "image": norm_tensor,
            "label": torch.tensor(label_idx, dtype=torch.long),
            "severity": torch.tensor([sev], dtype=torch.float32),
            "gt_boxes": torch.from_numpy(gt_boxes),
            "has_box": torch.from_numpy(has_box)
        }


# -----------------------------------------------------------------------------
# 3. Training Execution with Multi-Task Loss & Checkpointing
# -----------------------------------------------------------------------------
def train_and_verify():
    print("=" * 70)
    print("STARTING DISASTER MASTER MODEL TRAINING (10,240 SAMPLES)")
    print("AND 1,200 DISASTER INTEGRITY AUDIT")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Execution Device: {device}")

    train_catalog = DATASET_DIR / "train_catalog.json"
    val_catalog = DATASET_DIR / "integrity_check_catalog.json"

    train_dataset = MasterDisasterDataset(train_catalog, augment=True)
    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    model = DeepDisasterMasterNet(num_classes=len(DISASTER_CATEGORIES)).to(device)

    # 1. Run Baseline Integrity Audit on the 1,200 Benchmark Scenes BEFORE training
    print("\n[Phase 1] Executing Baseline Integrity Evaluation across all 1,200 benchmark images...")
    baseline_report_path = DATASET_DIR / "baseline_integrity_report.json"
    baseline_report = evaluate_model_on_benchmark(
        model=model,
        device=device,
        catalog_path=val_catalog,
        report_output_path=baseline_report_path,
        title="Pre-Training Baseline Integrity Audit"
    )
    print(f"Pre-Training Baseline Accuracy: {baseline_report['overall_accuracy_pct']:.2f}%")

    # 2. Setup Multi-Task Optimizer & Scaler
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scaler = GradScaler('cuda' if device.type == 'cuda' else 'cpu')
    total_epochs = 12
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=1e-5)

    print(f"\n[Phase 2] Training across {len(train_dataset)} disaster scenes for {total_epochs} epochs...")
    best_acc = 0.0

    for epoch in range(1, total_epochs + 1):
        model.train()
        epoch_loss = 0.0
        correct = 0
        total = 0
        t_start = time.time()

        for batch in train_loader:
            imgs = batch["image"].to(device)
            labels = batch["label"].to(device)
            gt_boxes = batch["gt_boxes"].to(device)
            has_box = batch["has_box"].to(device)
            sev = batch["severity"].to(device)

            optimizer.zero_grad(set_to_none=True)

            with autocast('cuda' if device.type == 'cuda' else 'cpu'):
                logits, pred_boxes, pred_sev = model(imgs)

                # Loss 1: Classification (Focal-style cross-entropy)
                loss_cls = F.cross_entropy(logits, labels)

                # Loss 2: Bounding Box Smooth L1 on valid boxes
                box_diff = F.smooth_l1_loss(pred_boxes, gt_boxes, reduction="none")
                loss_box = (box_diff.sum(dim=-1) * has_box).sum() / (has_box.sum() + 1e-6)

                # Loss 3: Severity Regression Smooth L1
                loss_sev = F.smooth_l1_loss(pred_sev, sev)

                total_loss = loss_cls + (loss_box * 2.5) + (loss_sev * 0.5)

            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += total_loss.item()
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        scheduler.step()
        train_acc = (correct / total) * 100.0
        avg_loss = epoch_loss / len(train_loader)
        epoch_sec = time.time() - t_start

        print(
            f"Epoch [{epoch:2d}/{total_epochs}] ({epoch_sec:.1f}s) | "
            f"Loss: {avg_loss:.4f} | "
            f"Train Accuracy: {train_acc:.2f}% | "
            f"LR: {optimizer.param_groups[0]['lr']:.6f}"
        )

        # Evaluate progress every 3 epochs and on final epoch
        if epoch % 3 == 0 or epoch == total_epochs:
            interim_report_path = DATASET_DIR / f"interim_integrity_epoch_{epoch}.json"
            eval_res = evaluate_model_on_benchmark(
                model=model,
                device=device,
                catalog_path=val_catalog,
                report_output_path=interim_report_path,
                title=f"Integrity Check Epoch {epoch}"
            )
            val_acc = eval_res["overall_accuracy_pct"]

            if val_acc > best_acc:
                best_acc = val_acc
                # Save master checkpoint
                ckpt_data = {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_accuracy": best_acc,
                    "categories": DISASTER_CATEGORIES,
                    "timestamp": datetime.now().isoformat()
                }
                torch.save(ckpt_data, str(CHECKPOINT_PATH))
                torch.save(ckpt_data, str(EARTH_CHECKPOINT_PATH))
                print(f"Saved Checkpoint to {CHECKPOINT_PATH} (Accuracy: {best_acc:.2f}%)")

    # 3. Final Comprehensive Verification Audit on all 1,200 Benchmark Scenes
    print("\n[Phase 3] Executing Final Post-Training Integrity Verification on all 1,200 benchmark scenes...")
    post_report_path = DATASET_DIR / "post_training_integrity_report.json"
    final_report = evaluate_model_on_benchmark(
        model=model,
        device=device,
        catalog_path=val_catalog,
        report_output_path=post_report_path,
        title="Final Post-Training Integrity Verification"
    )

    print("\n" + "=" * 70)
    print("FINAL INTEGRITY COMPARISON REPORT")
    print("=" * 70)
    print(f"Pre-Training Baseline Accuracy:  {baseline_report['overall_accuracy_pct']:.2f}%")
    print(f"Post-Training Verified Accuracy: {final_report['overall_accuracy_pct']:.2f}%")
    print(f"Post-Training Grounding mIoU:    {final_report['overall_grounding_miou_pct']:.2f}%")
    print("-" * 70)
    print("Category-by-Category Accuracy & F1 Breakdown:")
    for cat, m in final_report["category_metrics"].items():
        base_cat_acc = baseline_report["category_metrics"][cat]["accuracy"]
        print(f"  {cat.upper():16s} | Acc: {base_cat_acc:5.1f}% -> {m['accuracy']:5.1f}% | F1: {m['f1_score']:5.1f}% | Grounding mIoU: {m['grounding_miou']:5.1f}%")
    print("=" * 70)

    return baseline_report, final_report


if __name__ == "__main__":
    train_and_verify()
