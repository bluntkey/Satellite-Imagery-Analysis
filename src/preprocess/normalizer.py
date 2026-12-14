import numpy as np
from typing import Tuple, Optional


class SatelliteNormalizer:
    """
    Handles radiometric normalization and spectral indices calculation
    for multi-spectral satellite imagery (e.g. 12-bit/16-bit to float [0, 1]).
    """

    @staticmethod
    def percentile_normalize(band: np.ndarray, p_low: float = 2.0, p_high: float = 98.0) -> np.ndarray:
        """
        Robust percentile scaling per band.
        Removes sensor artifacts, cloud glare, and shadow saturation.
        """
        valid_mask = ~np.isnan(band) & (band > 0)
        if not np.any(valid_mask):
            return np.zeros_like(band, dtype=np.float32)

        low = np.percentile(band[valid_mask], p_low)
        high = np.percentile(band[valid_mask], p_high)

        if high <= low:
            return np.zeros_like(band, dtype=np.float32)

        norm_band = np.clip((band - low) / (high - low), 0.0, 1.0)
        return norm_band.astype(np.float32)

    @classmethod
    def normalize_multiband(cls, image_stack: np.ndarray) -> np.ndarray:
        """
        Normalizes a multi-channel raster (Channels, Height, Width).
        """
        channels, h, w = image_stack.shape
        normalized = np.zeros((channels, h, w), dtype=np.float32)

        for c in range(channels):
            normalized[c] = cls.percentile_normalize(image_stack[c])

        return normalized

    @staticmethod
    def compute_ndvi(red: np.ndarray, nir: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        """
        Normalized Difference Vegetation Index: (NIR - Red) / (NIR + Red)
        Range: [-1.0, 1.0]
        """
        ndvi = (nir - red) / (nir + red + eps)
        return np.clip(ndvi, -1.0, 1.0).astype(np.float32)

    @staticmethod
    def compute_ndwi(green: np.ndarray, nir: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        """
        Normalized Difference Water Index: (Green - NIR) / (Green + NIR)
        Range: [-1.0, 1.0]
        """
        ndwi = (green - nir) / (green + nir + eps)
        return np.clip(ndwi, -1.0, 1.0).astype(np.float32)

    @staticmethod
    def apply_cloud_mask(image_stack: np.ndarray, cloud_prob: np.ndarray, threshold: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
        """
        Masks out cloudy pixels above threshold probability.
        Returns: (masked_image, clear_sky_boolean_mask)
        """
        cloud_mask = cloud_prob > threshold
        clear_mask = ~cloud_mask

        masked_img = image_stack.copy()
        masked_img[:, cloud_mask] = 0.0
        return masked_img, clear_mask
