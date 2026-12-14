import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import rasterio
from rasterio.windows import Window

logger = logging.getLogger("GeoTiler")


class GeoTiler:
    """
    Slices large satellite scenes and corresponding mask rasters into
    fixed-size chips (tiles) for training, tracking geospatial transforms.
    """

    def __init__(
        self,
        tile_size: int = 512,
        stride: int = 384,
        min_valid_pixel_ratio: float = 0.3
    ):
        self.tile_size = tile_size
        self.stride = stride
        self.min_valid_pixel_ratio = min_valid_pixel_ratio

    def tile_scene(
        self,
        image_path: Path,
        mask_path: Optional[Path],
        output_dir: Path,
        split_name: str = "train"
    ) -> List[Dict]:
        """
        Extracts overlapping tiles from a scene and its mask.
        Stores them as .npy or GeoTIFF and outputs a metadata catalog.
        """
        image_path = Path(image_path)
        img_out_dir = output_dir / split_name / "images"
        mask_out_dir = output_dir / split_name / "masks"
        img_out_dir.mkdir(parents=True, exist_ok=True)
        if mask_path:
            mask_out_dir.mkdir(parents=True, exist_ok=True)

        tiles_catalog = []

        with rasterio.open(image_path) as src_img:
            meta = src_img.meta.copy()
            width, height = src_img.width, src_img.height
            crs = src_img.crs.to_string() if src_img.crs else "Unknown"

            src_mask = rasterio.open(mask_path) if mask_path else None

            tile_id = 0
            for y in range(0, height, self.stride):
                for x in range(0, width, self.stride):
                    # Compute window dimensions with boundary handling
                    w = min(self.tile_size, width - x)
                    h = min(self.tile_size, height - y)

                    # Skip thin border slices smaller than half tile_size
                    if w < self.tile_size // 2 or h < self.tile_size // 2:
                        continue

                    window = Window(col_off=x, row_off=y, width=w, height=h)
                    img_tile = src_img.read(window=window)

                    # Pad to exact tile_size if along image border
                    if w != self.tile_size or h != self.tile_size:
                        padded_img = np.zeros(
                            (img_tile.shape[0], self.tile_size, self.tile_size),
                            dtype=img_tile.dtype
                        )
                        padded_img[:, :h, :w] = img_tile
                        img_tile = padded_img

                    # Check for valid non-zero content
                    valid_ratio = np.count_nonzero(img_tile) / img_tile.size
                    if valid_ratio < self.min_valid_pixel_ratio:
                        continue

                    # Window transform
                    tile_transform = rasterio.windows.transform(window, src_img.transform)

                    # Save image tile
                    tile_filename = f"{image_path.stem}_tile_{tile_id:05d}.npy"
                    img_save_path = img_out_dir / tile_filename
                    np.save(img_save_path, img_tile.astype(np.float32))

                    record = {
                        "tile_id": tile_id,
                        "image_tile": str(img_save_path.relative_to(output_dir)),
                        "split": split_name,
                        "crs": crs,
                        "bounds": [
                            tile_transform.c,
                            tile_transform.f + tile_transform.e * self.tile_size,
                            tile_transform.c + tile_transform.a * self.tile_size,
                            tile_transform.f
                        ],
                        "mask_tile": None
                    }

                    if src_mask is not None:
                        mask_tile = src_mask.read(1, window=window)
                        if w != self.tile_size or h != self.tile_size:
                            padded_mask = np.zeros((self.tile_size, self.tile_size), dtype=mask_tile.dtype)
                            padded_mask[:h, :w] = mask_tile
                            mask_tile = padded_mask

                        mask_save_path = mask_out_dir / tile_filename
                        np.save(mask_save_path, mask_tile.astype(np.int64))
                        record["mask_tile"] = str(mask_save_path.relative_to(output_dir))

                    tiles_catalog.append(record)
                    tile_id += 1

            if src_mask:
                src_mask.close()

        catalog_path = output_dir / f"{split_name}_catalog.json"
        with open(catalog_path, "w") as f:
            json.dump(tiles_catalog, f, indent=2)

        logger.info(f"Tiled {image_path.name}: {len(tiles_catalog)} tiles saved in {split_name}.")
        return tiles_catalog
