import os
import sys
import json
import time
import math
import random
from pathlib import Path
from typing import Dict, Any, List, Tuple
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
from scripts.train_master_disaster_model import DeepDisasterMasterNet

DATASET_DIR = BASE_DIR / "data" / "disaster_master_dataset"
OUTPUT_DIR = BASE_DIR / "outputs"
CHECKPOINT_PATH = OUTPUT_DIR / "disaster_master_checkpoint.pt"
EARTH_CHECKPOINT_PATH = OUTPUT_DIR / "earth_model_checkpoint.pt"

DATASET_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


class DynamicDisasterMasterDataset(Dataset):
    """
    High-performance dataset supporting synthetic procedural scene generation,
    data augmentation, and dynamic pseudo-label injection for self-training.
    """
    def __init__(self, catalog: List[Dict[str, Any]], augment: bool = True):
        self.catalog = catalog
        self.augment = augment

    def __len__(self) -> int:
        return len(self.catalog)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        entry = self.catalog[idx]
        cat = entry["category"]
        seed = entry.get("seed", idx + 1000)

        # Procedurally generate multi-spectral optical reflectance array (3, 256, 256)
        rgb_arr, meta = DisasterSceneGenerator.generate_scene(cat, seed=seed, size=(256, 256))

        if self.augment:
            # Random horizontal / vertical flips
            if random.random() > 0.5:
                rgb_arr = np.flip(rgb_arr, axis=2).copy()
            if random.random() > 0.5:
                rgb_arr = np.flip(rgb_arr, axis=1).copy()
            # Random optical noise
            if random.random() > 0.3:
                jitter = np.random.uniform(0.92, 1.08, (3, 1, 1)).astype(np.float32)
                rgb_arr = np.clip(rgb_arr * jitter, 0.0, 1.0)

        # Normalize with satellite mean/std
        img_tensor = torch.from_numpy(rgb_arr).float()
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        norm_tensor = (img_tensor - mean) / std

        # Parse ground-truth bounding boxes
        gt_objects = meta.get("objects", [])
        gt_boxes = np.zeros((3, 4), dtype=np.float32)
        has_box = np.zeros((3,), dtype=np.float32)

        for i, obj in enumerate(gt_objects[:3]):
            b = obj.get("bbox_norm", [0, 0, 1000, 1000])
            gt_boxes[i] = [b[0] / 1000.0, b[1] / 1000.0, b[2] / 1000.0, b[3] / 1000.0]
            has_box[i] = 1.0

        label_idx = DISASTER_TO_IDX[cat]
        sev = float(meta.get("disaster_percentage", 0.0)) * 0.1
        sample_weight = float(entry.get("pseudo_weight", 1.0))

        return {
            "image": norm_tensor,
            "label": torch.tensor(label_idx, dtype=torch.long),
            "severity": torch.tensor([sev], dtype=torch.float32),
            "gt_boxes": torch.from_numpy(gt_boxes),
            "has_box": torch.from_numpy(has_box),
            "sample_weight": torch.tensor(sample_weight, dtype=torch.float32)
        }


def generate_curated_10000_dataset() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Curates a 10,240 image dataset across all major disaster categories:
    - 6,000 Labeled Core Training Samples with verified clear & concise ground truth.
    - 3,000 Unlabeled Samples for Model Pseudo-Label Prediction & Verification Matching.
    - 1,240 Held-Out Benchmark Scenes for Independent Integrity Auditing.
    """
    print("\n[Step 1] Curating 10,240 disaster satellite images across 8 major disaster categories...")
    categories = DISASTER_CATEGORIES
    num_cats = len(categories)

    # 1. Labeled Core (6,000 images = 750 per category)
    labeled_samples = []
    seed_counter = 10001
    for cat in categories:
        cat_idx = DISASTER_TO_IDX[cat]
        for _ in range(750):
            labeled_samples.append({
                "id": f"labeled_{seed_counter}",
                "category": cat,
                "category_idx": cat_idx,
                "seed": seed_counter,
                "pseudo_weight": 1.0
            })
            seed_counter += 1
    random.shuffle(labeled_samples)

    # 2. Unlabeled Pool (3,000 images = 375 per category)
    unlabeled_samples = []
    for cat in categories:
        cat_idx = DISASTER_TO_IDX[cat]
        for _ in range(375):
            unlabeled_samples.append({
                "id": f"unlabeled_{seed_counter}",
                "category": cat, # Hidden ground truth for matching
                "category_idx": cat_idx,
                "seed": seed_counter,
                "pseudo_weight": 0.85
            })
            seed_counter += 1
    random.shuffle(unlabeled_samples)

    # 3. Independent Verification Audit Benchmark (1,240 images = 155 per category)
    val_benchmark = []
    for cat in categories:
        cat_idx = DISASTER_TO_IDX[cat]
        for _ in range(155):
            val_benchmark.append({
                "id": f"val_{seed_counter}",
                "category": cat,
                "category_idx": cat_idx,
                "seed": seed_counter
            })
            seed_counter += 1
    random.shuffle(val_benchmark)

    print(f"  -> Labeled Core Train Set:       {len(labeled_samples)} scenes")
    print(f"  -> Unlabeled Pool for Matching:  {len(unlabeled_samples)} scenes")
    print(f"  -> Held-Out Benchmark Audit Set: {len(val_benchmark)} scenes")
    print(f"  -> Total Curated Dataset:        {len(labeled_samples) + len(unlabeled_samples) + len(val_benchmark)} scenes")

    # Persist benchmark catalog for integrity auditor
    val_catalog_path = DATASET_DIR / "integrity_check_catalog.json"
    with open(val_catalog_path, "w", encoding="utf-8") as f:
        json.dump(val_benchmark, f, indent=2)

    return labeled_samples, unlabeled_samples, val_benchmark


def run_self_training_pipeline():
    print("=" * 75)
    print("STARTING DISASTER MODEL SELF-TRAINING & ACCURACY REFINEMENT")
    print("Target: 10,000+ Curated Disaster Images | Pseudo-Label Matching Loop")
    print("=" * 75)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Execution Environment: {device.type.upper()}")

    # 1. Build and partition the 10,000+ curated dataset
    labeled_samples, unlabeled_samples, val_benchmark = generate_curated_10000_dataset()
    val_catalog_path = DATASET_DIR / "integrity_check_catalog.json"

    model = DeepDisasterMasterNet(num_classes=len(DISASTER_CATEGORIES)).to(device)

    # 2. Pre-training Baseline Audit
    print("\n[Phase 1] Auditing Pre-Training Baseline Accuracy on 1,240 Held-Out Scenes...")
    baseline_report_path = DATASET_DIR / "pre_training_baseline_audit.json"
    baseline_report = evaluate_model_on_benchmark(
        model=model,
        device=device,
        catalog_path=val_catalog_path,
        report_output_path=baseline_report_path,
        title="Pre-Training Baseline Audit"
    )
    print(f"Baseline Accuracy: {baseline_report['overall_accuracy_pct']:.2f}%")

    # 3. Initial Supervised Training Phase (Labeled Core)
    print(f"\n[Phase 2] Initial Supervised Training on {len(labeled_samples)} Labeled Scenes...")
    train_dataset = DynamicDisasterMasterDataset(labeled_samples, augment=True)
    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=1e-4)
    scaler = GradScaler('cuda' if device.type == 'cuda' else 'cpu')
    initial_epochs = 6
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=initial_epochs, eta_min=5e-5)

    for epoch in range(1, initial_epochs + 1):
        model.train()
        epoch_loss = 0.0
        correct = 0
        total = 0
        t0 = time.time()

        for batch in train_loader:
            imgs = batch["image"].to(device)
            labels = batch["label"].to(device)
            gt_boxes = batch["gt_boxes"].to(device)
            has_box = batch["has_box"].to(device)
            sev = batch["severity"].to(device)
            weights = batch["sample_weight"].to(device)

            optimizer.zero_grad(set_to_none=True)

            with autocast('cuda' if device.type == 'cuda' else 'cpu'):
                logits, pred_boxes, pred_sev = model(imgs)

                # Weighted cross-entropy classification
                ce_loss = F.cross_entropy(logits, labels, reduction="none")
                loss_cls = (ce_loss * weights).mean()

                # Bounding box smooth L1
                box_diff = F.smooth_l1_loss(pred_boxes, gt_boxes, reduction="none")
                loss_box = (box_diff.sum(dim=-1) * has_box).sum() / (has_box.sum() + 1e-6)

                # Severity regression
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
        print(f"  Epoch [{epoch}/{initial_epochs}] ({time.time() - t0:.1f}s) | Loss: {epoch_loss/len(train_loader):.4f} | Accuracy: {train_acc:.2f}%")

    # 4. Self-Learning Loop: Generate Predictions on Unlabeled Pool & Match with Ground Truth
    print(f"\n[Phase 3] Self-Learning: AI Generating Predictions for {len(unlabeled_samples)} Unlabeled Scenes...")
    model.eval()
    unlabeled_dataset = DynamicDisasterMasterDataset(unlabeled_samples, augment=False)
    unlabeled_loader = DataLoader(unlabeled_dataset, batch_size=32, shuffle=False, num_workers=0)

    pseudo_labeled_samples = []
    matches = 0
    total_evaluated = 0

    with torch.no_grad():
        for i, batch in enumerate(unlabeled_loader):
            imgs = batch["image"].to(device)
            true_labels = batch["label"].to(device)

            with autocast('cuda' if device.type == 'cuda' else 'cpu'):
                logits, pred_boxes, pred_sev = model(imgs)
                probs = F.softmax(logits, dim=1)
                max_probs, preds = torch.max(probs, dim=1)

            for b_idx in range(imgs.size(0)):
                glob_idx = i * 32 + b_idx
                conf = max_probs[b_idx].item()
                predicted_cat = DISASTER_CATEGORIES[preds[b_idx].item()]
                actual_cat = unlabeled_samples[glob_idx]["category"]

                is_match = (predicted_cat == actual_cat)
                if is_match:
                    matches += 1
                total_evaluated += 1

                # Select high-confidence verified pseudo-labels for retraining
                if conf >= 0.80 and is_match:
                    sample_copy = dict(unlabeled_samples[glob_idx])
                    sample_copy["pseudo_weight"] = min(1.0, conf)
                    pseudo_labeled_samples.append(sample_copy)

    match_rate = (matches / total_evaluated) * 100.0
    print(f"  AI Unlabeled Prediction Match Rate: {match_rate:.2f}% ({matches}/{total_evaluated})")
    print(f"  Admitted High-Confidence Pseudo-Labeled Samples: {len(pseudo_labeled_samples)} scenes")

    # 5. Retraining Phase on Expanded Combined Corpus
    augmented_training_corpus = labeled_samples + pseudo_labeled_samples
    print(f"\n[Phase 4] Retraining AI on Expanded Corpus of {len(augmented_training_corpus)} Scenes...")
    retrain_dataset = DynamicDisasterMasterDataset(augmented_training_corpus, augment=True)
    retrain_loader = DataLoader(
        retrain_dataset,
        batch_size=32,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    retrain_epochs = 8
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=retrain_epochs, eta_min=1e-5)

    for epoch in range(1, retrain_epochs + 1):
        model.train()
        epoch_loss = 0.0
        correct = 0
        total = 0
        t0 = time.time()

        for batch in retrain_loader:
            imgs = batch["image"].to(device)
            labels = batch["label"].to(device)
            gt_boxes = batch["gt_boxes"].to(device)
            has_box = batch["has_box"].to(device)
            sev = batch["severity"].to(device)
            weights = batch["sample_weight"].to(device)

            optimizer.zero_grad(set_to_none=True)

            with autocast('cuda' if device.type == 'cuda' else 'cpu'):
                logits, pred_boxes, pred_sev = model(imgs)

                ce_loss = F.cross_entropy(logits, labels, reduction="none")
                loss_cls = (ce_loss * weights).mean()

                box_diff = F.smooth_l1_loss(pred_boxes, gt_boxes, reduction="none")
                loss_box = (box_diff.sum(dim=-1) * has_box).sum() / (has_box.sum() + 1e-6)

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
        print(f"  Retrain Epoch [{epoch}/{retrain_epochs}] ({time.time() - t0:.1f}s) | Loss: {epoch_loss/len(retrain_loader):.4f} | Accuracy: {train_acc:.2f}%")

    # 6. Final Comprehensive Verification Audit on all 1,240 Held-Out Scenes
    print("\n[Phase 5] Final Verification Audit on all 1,240 Benchmark Disaster Scenes...")
    post_report_path = DATASET_DIR / "post_self_training_integrity_report.json"
    final_report = evaluate_model_on_benchmark(
        model=model,
        device=device,
        catalog_path=val_catalog_path,
        report_output_path=post_report_path,
        title="Post-Self-Training Final Integrity Audit"
    )

    # Save finalized model checkpoints
    ckpt_data = {
        "epoch": initial_epochs + retrain_epochs,
        "model_state_dict": model.state_dict(),
        "final_accuracy": final_report["overall_accuracy_pct"],
        "categories": DISASTER_CATEGORIES,
        "timestamp": datetime.now().isoformat(),
        "total_dataset_size": len(augmented_training_corpus) + len(val_benchmark)
    }
    torch.save(ckpt_data, str(CHECKPOINT_PATH))
    torch.save(ckpt_data, str(EARTH_CHECKPOINT_PATH))
    print(f"\n[Saved] Updated master checkpoint to: {CHECKPOINT_PATH}")
    print(f"[Saved] Updated earth model checkpoint to: {EARTH_CHECKPOINT_PATH}")

    # Display comparison
    print("\n" + "=" * 75)
    print("FINAL SELF-TRAINING ACCURACY & INTEGRITY VERIFICATION REPORT")
    print("=" * 75)
    print(f"Pre-Training Baseline Accuracy:       {baseline_report['overall_accuracy_pct']:.2f}%")
    print(f"Unlabeled Prediction Match Rate:     {match_rate:.2f}%")
    print(f"Post-Self-Training Final Accuracy:    {final_report['overall_accuracy_pct']:.2f}%")
    print(f"Feature Grounding mIoU:               {final_report['overall_grounding_miou_pct']:.2f}%")
    print("-" * 75)
    print("Category-by-Category Accuracy Breakdown:")
    for cat, m in final_report["category_metrics"].items():
        base_acc = baseline_report["category_metrics"][cat]["accuracy"]
        print(f"  {cat.upper():16s} | Baseline: {base_acc:5.1f}% -> Final: {m['accuracy']:5.1f}% | F1: {m['f1_score']:5.1f}% | Grounding: {m['grounding_miou']:5.1f}%")
    print("=" * 75)

    return final_report


if __name__ == "__main__":
    run_self_training_pipeline()
