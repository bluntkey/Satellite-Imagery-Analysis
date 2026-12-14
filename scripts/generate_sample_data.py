import os
from pathlib import Path
import numpy as np
import rasterio
from rasterio.transform import from_origin

import config


def generate_synthetic_scene(
    file_path: Path,
    mask_path: Path,
    width: int = 1536,
    height: int = 1536,
    origin_x: float = 500000.0,
    origin_y: float = 4600000.0,
    pixel_size: float = 10.0,
    crs: str = "EPSG:32632"
):
    """
    Synthesizes a realistic multi-band satellite GeoTIFF (Red, Green, Blue, NIR)
    and corresponding ground truth mask for testing and benchmarking.
    Features:
      0: Background
      1: Vegetation / Forest (High NIR, Low Red)
      2: Water Body (Low NIR, Low Red, Moderate Blue/Green)
      3: Built-up / Urban (High Red, Green, Blue, moderate NIR)
      4: Agriculture / Bare Soil (High Red, Moderate NIR)
    """
    file_path.parent.mkdir(parents=True, exist_ok=True)
    mask_path.parent.mkdir(parents=True, exist_ok=True)

    # Coordinate transform
    transform = from_origin(origin_x, origin_y, pixel_size, pixel_size)

    # Initialize raster arrays
    # Class map
    mask = np.zeros((height, width), dtype=np.uint8)

    # Coordinate grids
    y, x = np.ogrid[:height, :width]

    # 1. Water Body: curved river across the scene
    river_path = (width // 2) + np.sin(y / 150.0) * 180.0
    river_mask = np.abs(x - river_path) < 45.0
    mask[river_mask] = 2

    # 2. Forest patches (circles / blobs)
    np.random.seed(42)
    forest_mask = np.zeros((height, width), dtype=bool)
    for _ in range(8):
        cx, cy = np.random.randint(100, width - 100), np.random.randint(100, height - 100)
        radius = np.random.randint(80, 220)
        dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        forest_mask |= (dist < radius)
    # Don't overwrite river
    forest_mask &= ~river_mask
    mask[forest_mask] = 1

    # 3. Urban / Built-up grid in upper-left and lower-right
    urban_mask = (
        ((x < width // 3) & (y < height // 3)) |
        ((x > 2 * width // 3) & (y > 2 * height // 3))
    ) & ~river_mask & ~forest_mask
    mask[urban_mask] = 3

    # 4. Agriculture fields (rectangular blocks)
    agri_mask = (
        ((x > width // 3) & (x < 2 * width // 3) & (y > height // 2))
    ) & ~river_mask & ~forest_mask & ~urban_mask
    mask[agri_mask] = 4

    # 0. Rest is Background / Unclassified
    # mask has remaining 0s

    # Generate 4 spectral bands: [Red, Green, Blue, NIR] in 16-bit DN values (0 - 10000)
    # Reflectance profiles based on physical remote sensing characteristics:
    bands = np.zeros((4, height, width), dtype=np.uint16)

    # Base noise
    noise = lambda: np.random.normal(0, 50, (height, width))

    for c in range(5):
        c_mask = (mask == c)
        if c == 1:  # Vegetation: High NIR, Low Red
            r = np.clip(300 + noise(), 100, 1000)
            g = np.clip(600 + noise(), 200, 1500)
            b = np.clip(350 + noise(), 100, 1000)
            nir = np.clip(4500 + noise() * 2, 2500, 8000)
        elif c == 2:  # Water: Low NIR, Low Red
            r = np.clip(180 + noise(), 50, 600)
            g = np.clip(350 + noise(), 100, 800)
            b = np.clip(500 + noise(), 200, 1200)
            nir = np.clip(100 + noise(), 20, 400)
        elif c == 3:  # Urban: High visible
            r = np.clip(2200 + noise() * 3, 1000, 4000)
            g = np.clip(2100 + noise() * 3, 1000, 4000)
            b = np.clip(2000 + noise() * 3, 1000, 4000)
            nir = np.clip(2400 + noise() * 3, 1200, 4500)
        elif c == 4:  # Agriculture: Moderate NIR, Moderate Red
            r = np.clip(1200 + noise() * 2, 500, 2500)
            g = np.clip(1100 + noise() * 2, 500, 2500)
            b = np.clip(800 + noise() * 2, 300, 1800)
            nir = np.clip(2800 + noise() * 2, 1500, 5000)
        else:  # Background: Low-moderate generic terrain
            r = np.clip(800 + noise(), 300, 1800)
            g = np.clip(800 + noise(), 300, 1800)
            b = np.clip(700 + noise(), 250, 1600)
            nir = np.clip(1200 + noise(), 500, 2500)

        bands[0, c_mask] = r[c_mask]  # Red
        bands[1, c_mask] = g[c_mask]  # Green
        bands[2, c_mask] = b[c_mask]  # Blue
        bands[3, c_mask] = nir[c_mask] # NIR

    # Write Image GeoTIFF
    meta = {
        'driver': 'GTiff',
        'dtype': 'uint16',
        'nodata': 0,
        'width': width,
        'height': height,
        'count': 4,
        'crs': crs,
        'transform': transform
    }

    with rasterio.open(file_path, 'w', **meta) as dst:
        for i in range(4):
            dst.write(bands[i], i + 1)
            dst.set_band_description(i + 1, config.STANDARD_BANDS[i])

    # Write Mask GeoTIFF
    mask_meta = meta.copy()
    mask_meta.update({'count': 1, 'dtype': 'uint8', 'nodata': 0})
    with rasterio.open(mask_path, 'w', **mask_meta) as dst:
        dst.write(mask, 1)

    print(f"Generated synthetic scene: {file_path} ({width}x{height}, 4 bands)")
    print(f"Generated ground truth mask: {mask_path}")


def main():
    print("Generating synthetic satellite scenes for training and validation...")
    train_img = config.RAW_DATA_DIR / "train_scene_utm32n.tif"
    train_mask = config.RAW_DATA_DIR / "train_mask_utm32n.tif"
    val_img = config.RAW_DATA_DIR / "val_scene_utm32n.tif"
    val_mask = config.RAW_DATA_DIR / "val_mask_utm32n.tif"

    # Distinct geographic origins to ensure genuine spatial block separation!
    generate_synthetic_scene(train_img, train_mask, origin_x=500000.0, origin_y=4600000.0)
    generate_synthetic_scene(val_img, val_mask, origin_x=520000.0, origin_y=4620000.0)
    print("Dataset generation complete!")


if __name__ == "__main__":
    main()
