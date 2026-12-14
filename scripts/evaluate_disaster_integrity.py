import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Add root directory to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from scripts.build_disaster_master_dataset import (
    DisasterSceneGenerator,
    DISASTER_CATEGORIES,
    DISASTER_TO_IDX
)

DATASET_DIR = BASE_DIR / "data" / "disaster_master_dataset"
OUTPUT_DIR = BASE_DIR / "outputs"


def calculate_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """Calculates IoU between two bounding boxes: [y1, x1, y2, x2] in 0..1000."""
    y1 = max(box1[0], box2[0])
    x1 = max(box1[1], box2[1])
    y2 = min(box1[2], box2[2])
    x2 = min(box1[3], box2[3])

    intersection = max(0, y2 - y1) * max(0, x2 - x1)
    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])
    union = area1 + area2 - intersection + 1e-6
    return float(intersection / union)


def evaluate_model_on_benchmark(
    model: nn.Module,
    device: torch.device,
    catalog_path: Path,
    report_output_path: Path,
    title: str = "Disaster Integrity Benchmark"
) -> Dict[str, Any]:
    """
    Evaluates the model across all 1,200 disaster benchmark images,
    calculating category accuracy, confusion matrix, and grounding mIoU.
    """
    with open(catalog_path, "r", encoding="utf-8") as f:
        scenes = json.load(f)

    total_scenes = len(scenes)
    print("=" * 70)
    print(f"RUNNING INTEGRITY AUDIT: {title} ({total_scenes} SAMPLES)")
    print("=" * 70)

    model.eval()

    confusion_matrix = np.zeros((len(DISASTER_CATEGORIES), len(DISASTER_CATEGORIES)), dtype=np.int32)
    category_totals = defaultdict(int)
    category_correct = defaultdict(int)
    ious = []
    category_ious = defaultdict(list)
    t0 = time.time()

    with torch.no_grad():
        for i, scene in enumerate(scenes):
            cat = scene["category"]
            true_idx = scene["category_idx"]
            seed = scene["seed"]

            # Generate exact benchmark scene
            rgb_arr, meta = DisasterSceneGenerator.generate_scene(cat, seed=seed)
            # Normalize with satellite mean/std
            img_tensor = torch.from_numpy(rgb_arr).unsqueeze(0).to(device)
            mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
            norm_tensor = (img_tensor - mean) / std

            # Forward pass
            out = model(norm_tensor)
            if isinstance(out, tuple):
                logits = out[0]
                pred_boxes = out[1] if len(out) > 1 else None
            else:
                logits = out
                pred_boxes = None

            # Classification prediction
            pred_idx = int(torch.argmax(logits, dim=1).item())
            confusion_matrix[true_idx, pred_idx] += 1
            category_totals[cat] += 1
            if pred_idx == true_idx:
                category_correct[cat] += 1

            # Grounding IoU evaluation
            gt_objects = meta.get("objects", [])
            if pred_boxes is not None and len(gt_objects) > 0:
                p_box = pred_boxes[0, 0].cpu().numpy() * 1000.0 # scale to 0..1000
                gt_box = np.array(gt_objects[0]["bbox_norm"], dtype=np.float32)
                iou = calculate_iou(p_box, gt_box)
                ious.append(iou)
                category_ious[cat].append(iou)
            elif len(gt_objects) > 0:
                ious.append(0.0)

            if (i + 1) % 200 == 0 or (i + 1) == total_scenes:
                curr_acc = np.trace(confusion_matrix) / float(i + 1) * 100.0
                curr_miou = np.mean(ious) * 100.0 if ious else 0.0
                print(f"[{i+1:4d}/{total_scenes}] Current Accuracy: {curr_acc:.2f}% | Mean Grounding IoU: {curr_miou:.2f}%")

    elapsed = time.time() - t0
    overall_accuracy = float(np.trace(confusion_matrix) / total_scenes * 100.0)
    overall_miou = float(np.mean(ious) * 100.0) if ious else 0.0

    # Per-category metrics
    category_metrics = {}
    for cat_name, cat_idx in DISASTER_TO_IDX.items():
        tp = int(confusion_matrix[cat_idx, cat_idx])
        fp = int(np.sum(confusion_matrix[:, cat_idx]) - tp)
        fn = int(np.sum(confusion_matrix[cat_idx, :]) - tp)
        total = int(category_totals[cat_name])

        precision = float(tp / (tp + fp)) * 100.0 if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) * 100.0 if (tp + fn) > 0 else 0.0
        f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        cat_iou = float(np.mean(category_ious[cat_name]) * 100.0) if category_ious[cat_name] else 0.0

        category_metrics[cat_name] = {
            "total_samples": total,
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "accuracy": round(tp / total * 100.0, 2) if total > 0 else 0.0,
            "precision": round(precision, 2),
            "recall": round(recall, 2),
            "f1_score": round(f1, 2),
            "grounding_miou": round(cat_iou, 2)
        }

    report = {
        "title": title,
        "total_benchmark_scenes": total_scenes,
        "elapsed_seconds": round(elapsed, 2),
        "overall_accuracy_pct": round(overall_accuracy, 2),
        "overall_grounding_miou_pct": round(overall_miou, 2),
        "category_metrics": category_metrics,
        "confusion_matrix": confusion_matrix.tolist(),
        "categories": DISASTER_CATEGORIES
    }

    with open(report_output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("-" * 70)
    print(f"Completed {title}: Overall Accuracy: {overall_accuracy:.2f}% | Grounding mIoU: {overall_miou:.2f}%")
    print(f"Report saved to {report_output_path}")
    print("-" * 70)
    return report


if __name__ == "__main__":
    # Test script standalone placeholder
    print("Disaster Integrity Evaluator Ready.")
