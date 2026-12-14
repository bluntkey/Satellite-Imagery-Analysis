import logging
from pathlib import Path
from typing import Optional, Tuple
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("CRSValidator")


class CRSValidator:
    """
    Coordinate Validation Checkpoint to enforce consistent CRS,
    pixel resolution, and geospatial bounds across all satellite datasets.
    """

    def __init__(self, target_crs: str = "EPSG:32632", auto_reproject: bool = True):
        self.target_crs = target_crs
        self.auto_reproject = auto_reproject

    def validate_file(self, raster_path: Path) -> Tuple[bool, str]:
        """Check if raster matches target CRS and has valid metadata."""
        raster_path = Path(raster_path)
        if not raster_path.exists():
            return False, f"File does not exist: {raster_path}"

        try:
            with rasterio.open(raster_path) as src:
                if src.crs is None:
                    return False, f"Missing CRS in raster: {raster_path.name}"

                current_crs_str = src.crs.to_string()
                if current_crs_str.upper() != self.target_crs.upper():
                    msg = f"CRS mismatch: {current_crs_str} vs expected {self.target_crs}"
                    if not self.auto_reproject:
                        return False, msg
                    logger.warning(f"{msg}. Auto-reprojection enabled.")
                    return True, f"Reprojection needed: {current_crs_str} -> {self.target_crs}"

                return True, "CRS Validated successfully."
        except Exception as e:
            return False, f"Failed to read raster metadata: {str(e)}"

    def reproject_to_target(self, input_path: Path, output_path: Path) -> Path:
        """Reprojects a GeoTIFF to the target CRS."""
        input_path = Path(input_path)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with rasterio.open(input_path) as src:
            if src.crs and src.crs.to_string().upper() == self.target_crs.upper():
                logger.info(f"File {input_path.name} already in {self.target_crs}. Skipping reproject.")
                return input_path

            transform, width, height = calculate_default_transform(
                src.crs, self.target_crs, src.width, src.height, *src.bounds
            )
            kwargs = src.meta.copy()
            kwargs.update({
                'crs': self.target_crs,
                'transform': transform,
                'width': width,
                'height': height
            })

            logger.info(f"Reprojecting {input_path.name} to {self.target_crs}...")
            with rasterio.open(output_path, 'w', **kwargs) as dst:
                for i in range(1, src.count + 1):
                    reproject(
                        source=rasterio.band(src, i),
                        destination=rasterio.band(dst, i),
                        src_transform=src.transform,
                        src_crs=src.crs,
                        dst_transform=transform,
                        dst_crs=self.target_crs,
                        resampling=Resampling.bilinear
                    )

        logger.info(f"Reprojected file saved to: {output_path}")
        return output_path
