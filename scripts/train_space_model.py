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
from torch.amp import autocast, GradScaler

import config
from src.space.space_model import SpaceSatelliteModel
from src.models.losses import GeospatialComboLoss
from src.space.space_classes import SPACE_CLASSES


class SpaceSyntheticBenchmark:
    """
    Synthesizes diverse deep-space astronomical observations and planetary surface imagery
    (Galaxies, Nebulae, Star Clusters, Lunar/Martian Craters, Orbital Satellites).
    """

    @staticmethod
    def generate_scene(width: int = 512, height: int = 512, scene_type: str = "galaxy") -> tuple[np.ndarray, np.ndarray]:
        """
        Returns:
            rgb: (3, H, W) float32 in [0, 1]
            mask: (H, W) int64 with class indices 0..6
        """
        mask = np.zeros((height, width), dtype=np.int64)
        rgb = np.zeros((3, height, width), dtype=np.float32)
        y, x = np.ogrid[:height, :width]

        # 0. Deep Cosmic Void Background
        rgb += np.random.normal(0.015, 0.005, (3, height, width)).clip(0, 1)

        if scene_type == "galaxy":
            # Class 1: Spiral / Elliptical Galaxy
            cx, cy = width // 2, height // 2
            r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
            theta = np.arctan2(y - cy, x - cx)

            # Spiral arm equations
            arm1 = np.abs(r - 120.0 * np.exp(0.3 * (theta % np.pi))) < 35.0
            core = r < 55.0
            galaxy_mask = (arm1 | core) & (r < 220.0)
            mask[galaxy_mask] = 1

            # Galactic emission color (bluish-white arms, golden-white core)
            rgb[0, galaxy_mask] += np.clip(0.7 - r[galaxy_mask] / 350.0, 0.2, 0.95)
            rgb[1, galaxy_mask] += np.clip(0.65 - r[galaxy_mask] / 400.0, 0.2, 0.9)
            rgb[2, galaxy_mask] += np.clip(0.9 - r[galaxy_mask] / 300.0, 0.4, 1.0)

            # Class 3: Star Clusters
            stars = np.random.rand(height, width) > 0.996
            mask[stars] = 3
            rgb[:, stars] = 1.0

        elif scene_type == "nebula":
            # Class 2: Emission / Planetary Nebula
            cx, cy = width // 2 + 30, height // 2 - 20
            dist = np.sqrt((x - cx) ** 2 + 1.4 * (y - cy) ** 2)
            cloud_noise = np.sin(x / 30.0) * np.cos(y / 30.0)
            nebula_mask = (dist < 180 + cloud_noise * 40)
            mask[nebula_mask] = 2

            # Vivid magenta / cyan ionized emission gas
            rgb[0, nebula_mask] += np.clip(0.85 + cloud_noise[nebula_mask] * 0.15, 0.3, 1.0)
            rgb[1, nebula_mask] += np.clip(0.20 + cloud_noise[nebula_mask] * 0.1, 0.1, 0.6)
            rgb[2, nebula_mask] += np.clip(0.60 + cloud_noise[nebula_mask] * 0.2, 0.2, 0.9)

            # Class 3: Embedded newborn stars
            stars = (np.random.rand(height, width) > 0.993) & nebula_mask
            mask[stars] = 3
            rgb[:, stars] = 1.0

        elif scene_type == "crater":
            # Class 4: Planetary Surface / Regolith
            mask[:] = 4
            # Dusty brownish-orange Martian/Lunar tone
            rgb[0] = 0.65 + np.random.normal(0, 0.04, (height, width))
            rgb[1] = 0.45 + np.random.normal(0, 0.03, (height, width))
            rgb[2] = 0.30 + np.random.normal(0, 0.02, (height, width))

            # Class 5: Impact Craters
            for cx, cy, rad in [(220, 200, 90), (380, 360, 50), (120, 390, 40)]:
                dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
                crater_floor = dist < rad
                crater_rim = (dist >= rad - 8) & (dist <= rad + 8)
                mask[crater_floor | crater_rim] = 5

                # Shadow inside, bright rim
                rgb[:, crater_floor] *= 0.45
                rgb[:, crater_rim] = np.clip(rgb[:, crater_rim] * 1.5, 0, 1)

        elif scene_type == "satellite":
            # Class 6: Orbital Satellite / Spacecraft in Low Earth / Deep Orbit
            sat_body = (x > 210) & (x < 300) & (y > 230) & (y < 280)
            # Solar panel wings
            panel_left = (x > 80) & (x < 210) & (y > 245) & (y < 265)
            panel_right = (x > 300) & (x < 430) & (y > 245) & (y < 265)
            sat_all = sat_body | panel_left | panel_right
            mask[sat_all] = 6

            # Metallic gold body, deep reflective blue solar cells
            rgb[0, sat_body] = 0.90
            rgb[1, sat_body] = 0.75
            rgb[2, sat_body] = 0.20
            rgb[0, panel_left | panel_right] = 0.10
            rgb[1, panel_left | panel_right] = 0.25
            rgb[2, panel_left | panel_right] = 0.85

        return np.clip(rgb, 0.0, 1.0).astype(np.float32), mask


class SpaceDataset(Dataset):
    def __init__(self, num_samples: int = 150):
        self.num_samples = num_samples
        self.types = ["galaxy", "nebula", "crater", "satellite"]

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        stype = self.types[idx % len(self.types)]
        rgb, mask = SpaceSyntheticBenchmark.generate_scene(scene_type=stype)
        if random.random() > 0.5:
            rgb = np.flip(rgb, axis=2).copy()
            mask = np.flip(mask, axis=1).copy()
        return torch.from_numpy(rgb).float(), torch.from_numpy(mask).long()


def train_space_model():
    print("Training Satellite Space & Astronomical Intelligence Model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = SpaceDataset(num_samples=180)
    val_ds = SpaceDataset(num_samples=40)

    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, pin_memory=True)

    model = SpaceSatelliteModel(in_channels=3, num_classes=7, backbone="resnet34", pretrained_weights="imagenet").to(device)
    criterion = GeospatialComboLoss(dice_weight=0.5, focal_weight=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    scaler = GradScaler('cuda' if device.type == 'cuda' else 'cpu')

    num_epochs = 10
    best_loss = float("inf")
    save_path = config.CHECKPOINT_DIR / "space_model_best.pth"

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)

            with autocast(device_type="cuda" if device.type == "cuda" else "cpu"):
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
                with autocast(device_type="cuda" if device.type == "cuda" else "cpu"):
                    logits = model(imgs)
                    loss = criterion(logits, masks)
                val_loss += loss.item()

        avg_val = val_loss / len(val_loader)
        print(f"Epoch {epoch+1:02d}/{num_epochs:02d} | Train Loss: {avg_train:.4f} | Val Loss: {avg_val:.4f}")

        if avg_val < best_loss:
            best_loss = avg_val
            torch.save(model.state_dict(), save_path)
            print(f"⭐️ Space Checkpoint saved: {save_path.name}")

    print("Space model trained successfully!")
    return save_path


if __name__ == "__main__":
    train_space_model()
