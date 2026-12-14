import logging
from pathlib import Path
from typing import Optional
import numpy as np
import rasterio
from rasterio.windows import Window
import torch
import torch.nn as nn
from torch.cuda.amp import autocast
from scipy.signal.windows import hann

from src.preprocess.normalizer import SatelliteNormalizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Inference")


class GeospatialPredictor:
    """
    Sliding-window inference engine with 2D Hann window weight blending
    to produce seamless full-scene GeoTIFF classifications without tile seam artifacts.
    """

    def __init__(
        self,
        model: nn.Module,
        tile_size: int = 512,
        stride: int = 384,
        num_classes: int = 5,
        device: str = "cuda",
        use_amp: bool = True
    ):
        self.model = model.to(device)
        self.model.eval()
        self.tile_size = tile_size
        self.stride = stride
        self.num_classes = num_classes
        self.device = device
        self.use_amp = use_amp and (device == "cuda")

        # Create 2D Hann window for smooth seam blending
        h1d = hann(self.tile_size, sym=True)
        self.weight_window = np.outer(h1d, h1d).astype(np.float32)
        # Avoid zero weights at borders
        self.weight_window = np.maximum(self.weight_window, 1e-4)

    @torch.no_grad()
    def predict_scene(
        self,
        scene_path: Path,
        output_path: Path,
        batch_size: int = 4
    ) -> Path:
        """
        Runs sliding-window inference across a large satellite scene,
        merges predictions using weighted overlap accumulation, and saves as GeoTIFF.
        """
        scene_path = Path(scene_path)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info(f"Starting inference on scene: {scene_path.name}")

        with rasterio.open(scene_path) as src:
            meta = src.meta.copy()
            width, height = src.width, src.height
            channels = src.count

            # Probability accumulator (Classes, Height, Width) and Weight accumulator (Height, Width)
            prob_acc = np.zeros((self.num_classes, height, width), dtype=np.float32)
            weight_acc = np.zeros((height, width), dtype=np.float32)

            # Generate windows
            windows = []
            for y in range(0, height, self.stride):
                for x in range(0, width, self.stride):
                    # Clamp window to stay within scene dimensions
                    actual_x = min(x, max(0, width - self.tile_size))
                    actual_y = min(y, max(0, height - self.tile_size))
                    w = min(self.tile_size, width - actual_x)
                    h = min(self.tile_size, height - actual_y)
                    windows.append((actual_x, actual_y, w, h))

            # Deduplicate windows
            windows = list(set(windows))
            logger.info(f"Processing {len(windows)} sliding windows (size {self.tile_size}x{self.tile_size})...")

            # Batch inference over windows
            for i in range(0, len(windows), batch_size):
                batch_windows = windows[i:i + batch_size]
                batch_tiles = []
                batch_coords = []

                for (wx, wy, ww, wh) in batch_windows:
                    win = Window(col_off=wx, row_off=wy, width=ww, height=wh)
                    tile = src.read(window=win).astype(np.float32)

                    # Pad if needed
                    if ww != self.tile_size or wh != self.tile_size:
                        pad = np.zeros((channels, self.tile_size, self.tile_size), dtype=np.float32)
                        pad[:, :wh, :ww] = tile
                        tile = pad

                    # Normalize tile
                    tile = SatelliteNormalizer.normalize_multiband(tile)
                    batch_tiles.append(tile)
                    batch_coords.append((wx, wy, ww, wh))

                # Feed batch to GPU
                tensor_batch = torch.from_numpy(np.stack(batch_tiles)).float().to(self.device)

                with autocast(enabled=self.use_amp):
                    logits = self.model(tensor_batch)
                    probs = torch.softmax(logits, dim=1).cpu().numpy()

                for b, (wx, wy, ww, wh) in enumerate(batch_coords):
                    tile_prob = probs[b, :, :wh, :ww]
                    tile_weight = self.weight_window[:wh, :ww]

                    prob_acc[:, wy:wy+wh, wx:wx+ww] += tile_prob * tile_weight
                    weight_acc[wy:wy+wh, wx:wx+ww] += tile_weight

            # Normalize accumulated probabilities
            weight_acc = np.maximum(weight_acc, 1e-5)
            prob_acc /= weight_acc[np.newaxis, :, :]

            # Final prediction mask: Argmax over class probabilities
            final_mask = np.argmax(prob_acc, axis=0).astype(np.uint8)

            # Write output GeoTIFF with original geospatial georeference
            meta.update({
                'count': 1,
                'dtype': 'uint8',
                'nodata': 0
            })

            logger.info(f"Writing georeferenced prediction to: {output_path}")
            with rasterio.open(output_path, 'w', **meta) as dst:
                dst.write(final_mask, 1)

        logger.info(f"Inference successfully finished: {output_path}")
        return output_path
