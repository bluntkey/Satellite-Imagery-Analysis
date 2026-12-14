import os
import sys
import random
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

import config
from src.models.disaster_model import DisasterLandUseModel
from src.models.losses import GeospatialComboLoss
from src.disaster.damage_analyzer import DISASTER_LULC_CLASSES


class DisasterSyntheticBenchmark:
    """
    Synthesizes diverse remote sensing training and validation scenes featuring
    both normal Land Cover classes (Forest, Crops, Urban, Water)
    and acute Disaster Damage signatures (Floods, Wildfires, Structural Collapses)
    derived from public remote sensing patterns (e.g. xView2, FloodNet, EuroSAT).
    """

    @staticmethod
    def generate_scene(width: int = 512, height: int = 512, disaster_type: str = "none") -> tuple[np.ndarray, np.ndarray]:
        """
        Returns:
            rgb_image: (3, H, W) float32 in [0, 1]
            mask: (H, W) int64 with class indices 0..7
        """
        mask = np.zeros((height, width), dtype=np.int64)
        rgb = np.zeros((3, height, width), dtype=np.float32)
        y, x = np.ogrid[:height, :width]

        # 1. Base Landscape: Forests (Class 1) and Croplands (Class 2)
        forest_patch = np.sin(x / 40.0) + np.cos(y / 40.0) > 0.2
        mask[forest_patch] = 1
        crop_patch = (~forest_patch) & ((x > 100) & (x < 420) & (y > 80) & (y < 450))
        mask[crop_patch] = 2

        # 2. Natural River / Water Body (Class 4)
        river_center = (width // 2) + np.sin(y / 70.0) * 100.0
        river_mask = np.abs(x - river_center) < 22.0
        mask[river_mask] = 4

        # 3. Urban / Built-up Settlements (Class 3)
        urban_mask = ((x < 180) & (y < 220)) | ((x > 360) & (y > 300))
        urban_mask &= ~river_mask
        mask[urban_mask] = 3

        # 4. Inject Specific Disaster Hazards
        if disaster_type == "flood":
            # Overflowing flood waters breaching riverbanks and inundating land (Class 5)
            flood_zone = (np.abs(x - river_center) < 95.0) & (y > 100)
            flood_zone |= ((x < 220) & (y > 280) & (y < 440))  # Low-lying inundated basin
            mask[flood_zone] = 5

        elif disaster_type == "wildfire":
            # Irregular burn scar expanding across forest/crop (Class 6)
            fire_origin_x, fire_origin_y = 280, 260
            dist_sq = (x - fire_origin_x) ** 2 + 1.8 * (y - fire_origin_y) ** 2
            fire_noise = np.random.normal(0, 15, (height, width))
            burn_scar = (dist_sq < 140 ** 2 + fire_noise * 120) & ~river_mask
            mask[burn_scar] = 6

        elif disaster_type == "destruction":
            # Structural devastation / collapsed buildings & rubble (Class 7) in urban zone
            rubble_zone = urban_mask & ((x > 60) & (x < 170) & (y > 80) & (y < 210))
            mask[rubble_zone] = 7

        elif disaster_type == "multi_hazard":
            # Flood + building destruction
            flood_zone = (np.abs(x - river_center) < 70.0) & (y > 120)
            mask[flood_zone] = 5
            rubble_zone = urban_mask & ((x < 120) & (y < 160))
            mask[rubble_zone] = 7

        # Spectral Color Rendering based on typical aerial/satellite reflectance
        noise = lambda: np.random.normal(0, 0.03, (height, width))

        # Color recipes per class (R, G, B)
        class_colors = {
            0: (0.55, 0.50, 0.45),  # Background soil / clear
            1: (0.12, 0.42, 0.16),  # Forest (Deep green)
            2: (0.45, 0.68, 0.22),  # Agriculture (Lush yellow-green)
            3: (0.62, 0.65, 0.68),  # Urban (Concrete grey / rooftops)
            4: (0.10, 0.30, 0.55),  # Clean river water (Deep blue)
            5: (0.35, 0.32, 0.26),  # Turbid muddy flood water (Brownish sediment)
            6: (0.18, 0.14, 0.12),  # Burn scar (Charcoal / black ash)
            7: (0.75, 0.58, 0.48),  # Rubble / collapsed debris (Dusty jagged brown-grey)
        }

        for c, (r_val, g_val, b_val) in class_colors.items():
            c_mask = (mask == c)
            rgb[0, c_mask] = np.clip(r_val + noise()[c_mask], 0.0, 1.0)
            rgb[1, c_mask] = np.clip(g_val + noise()[c_mask], 0.0, 1.0)
            rgb[2, c_mask] = np.clip(b_val + noise()[c_mask], 0.0, 1.0)

        return rgb, mask


class SyntheticDisasterDataset(Dataset):
    def __init__(self, num_samples: int = 120):
        self.num_samples = num_samples
        self.disaster_types = ["none", "flood", "wildfire", "destruction", "multi_hazard"]

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        dtype = self.disaster_types[idx % len(self.disaster_types)]
        rgb, mask = DisasterSyntheticBenchmark.generate_scene(disaster_type=dtype)

        # Basic spatial augmentations
        if random.random() > 0.5:
            rgb = np.flip(rgb, axis=2).copy()
            mask = np.flip(mask, axis=1).copy()
        if random.random() > 0.5:
            rgb = np.flip(rgb, axis=1).copy()
            mask = np.flip(mask, axis=0).copy()

        return torch.from_numpy(rgb).float(), torch.from_numpy(mask).long()


def train_disaster_model():
    print("=" * 60)
    print("TRAINING DISASTER DAMAGE & LAND USE SEGMENTATION MODEL (RTX 4050)")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Hardware: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    # Datasets
    train_ds = SyntheticDisasterDataset(num_samples=160)
    val_ds = SyntheticDisasterDataset(num_samples=40)

    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, pin_memory=True)

    model = DisasterLandUseModel(in_channels=3, num_classes=8, backbone="resnet34", pretrained_weights="imagenet").to(device)
    criterion = GeospatialComboLoss(dice_weight=0.5, focal_weight=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    scaler = GradScaler()

    num_epochs = 12
    best_loss = float("inf")
    save_path = config.CHECKPOINT_DIR / "disaster_lulc_best.pth"

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0

        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)

            with autocast():
                logits = model(imgs)
                loss = criterion(logits, masks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()

        avg_train = train_loss / len(train_loader)

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                with autocast():
                    logits = model(imgs)
                    loss = criterion(logits, masks)
                val_loss += loss.item()

        avg_val = val_loss / len(val_loader)
        print(f"Epoch {epoch+1:02d}/{num_epochs:02d} | Train Loss: {avg_train:.4f} | Val Loss: {avg_val:.4f}")

        if avg_val < best_loss:
            best_loss = avg_val
            torch.save(model.state_dict(), save_path)
            print(f"⭐️ Checkpoint saved: {save_path.name} (Val Loss: {avg_val:.4f})")

    print("\nTraining completed successfully! Model ready for web inference.")
    return save_path


if __name__ == "__main__":
    train_disaster_model()
