import sys
import logging
from pathlib import Path
import torch
from torch.utils.data import DataLoader

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.preprocess.crs_validator import CRSValidator
from src.preprocess.tiler import GeoTiler
from src.data.dataset import SatelliteDataset
from src.data.augmentations import GeospatialAugmentations
from src.models.unet import SatelliteUNet
from src.models.losses import GeospatialComboLoss
from src.training.trainer import GeospatialTrainer
from src.inference.predictor import GeospatialPredictor
from scripts.generate_sample_data import main as generate_data

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("PipelineRunner")


def run():
    logger.info("=" * 60)
    logger.info("SATELLITE IMAGERY ANALYSIS PIPELINE (RTX 4050 6GB TUNED)")
    logger.info("=" * 60)

    # 0. Check data; generate if missing
    train_scene = config.RAW_DATA_DIR / "train_scene_utm32n.tif"
    train_mask = config.RAW_DATA_DIR / "train_mask_utm32n.tif"
    val_scene = config.RAW_DATA_DIR / "val_scene_utm32n.tif"
    val_mask = config.RAW_DATA_DIR / "val_mask_utm32n.tif"

    if not train_scene.exists():
        logger.info("No raw data found in data/raw. Generating synthetic multi-spectral scenes...")
        generate_data()

    # 1. CRS Validation Checkpoint
    logger.info("\n--- STEP 1: Coordinate Validation Checkpoint ---")
    validator = CRSValidator(target_crs=config.TARGET_CRS, auto_reproject=True)
    for p in [train_scene, val_scene]:
        valid, msg = validator.validate_file(p)
        logger.info(f"CRS Check [{p.name}]: {msg}")
        if not valid:
            logger.error(f"Validation failed for {p}: {msg}")
            sys.exit(1)

    # 2. Tiling Scenes
    logger.info("\n--- STEP 2: Large Scene Tiling ---")
    tiler = GeoTiler(tile_size=config.TILE_SIZE, stride=config.TILE_STRIDE)
    train_catalog = tiler.tile_scene(train_scene, train_mask, config.TILES_DIR, split_name="train")
    val_catalog = tiler.tile_scene(val_scene, val_mask, config.TILES_DIR, split_name="val")

    # 3. DataLoaders & Augmentation
    logger.info("\n--- STEP 3: Dataset & DataLoader Initialization ---")
    train_transforms = GeospatialAugmentations()
    train_dataset = SatelliteDataset(
        catalog_path=config.TILES_DIR / "train_catalog.json",
        tiles_base_dir=config.TILES_DIR,
        transform=train_transforms
    )
    val_dataset = SatelliteDataset(
        catalog_path=config.TILES_DIR / "val_catalog.json",
        tiles_base_dir=config.TILES_DIR,
        transform=None
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY
    )

    logger.info(f"Train tiles: {len(train_dataset)} | Val tiles: {len(val_dataset)}")

    # 4. Model Architecture & Loss
    logger.info("\n--- STEP 4: Model Architecture Setup ---")
    logger.info(f"Building U-Net ({config.BACKBONE}) with {config.NUM_CHANNELS} input channels (RGB+NIR) and {config.NUM_CLASSES} classes.")
    model = SatelliteUNet(
        in_channels=config.NUM_CHANNELS,
        num_classes=config.NUM_CLASSES,
        backbone=config.BACKBONE,
        pretrained_weights="imagenet"
    )

    criterion = GeospatialComboLoss(dice_weight=0.5, focal_weight=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.NUM_EPOCHS, eta_min=1e-6)

    # 5. Training Loop
    logger.info("\n--- STEP 5: Training (Mixed Precision + Gradient Accumulation) ---")
    trainer = GeospatialTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        class_names=config.CLASSES,
        device=config.DEVICE,
        use_amp=config.USE_AMP,
        grad_accum_steps=config.GRADIENT_ACCUMULATION_STEPS,
        checkpoint_dir=config.CHECKPOINT_DIR,
        patience=config.PATIENCE
    )

    trainer.fit(num_epochs=config.NUM_EPOCHS)

    # 6. Full Scene Sliding Window Inference
    logger.info("\n--- STEP 6: Full Scene Inference with Hann Window Blending ---")
    best_checkpoint = config.CHECKPOINT_DIR / "best_model.pth"
    if best_checkpoint.exists():
        ckpt = torch.load(best_checkpoint, map_location=config.DEVICE)
        model.load_state_dict(ckpt["model_state_dict"])
        logger.info(f"Loaded best checkpoint from epoch {ckpt['epoch']} (mIoU: {ckpt['best_miou']:.4f})")

    predictor = GeospatialPredictor(
        model=model,
        tile_size=config.TILE_SIZE,
        stride=config.TILE_STRIDE,
        num_classes=config.NUM_CLASSES,
        device=config.DEVICE,
        use_amp=config.USE_AMP
    )

    output_geotiff = config.PREDICTION_DIR / "val_scene_prediction.tif"
    predictor.predict_scene(val_scene, output_geotiff, batch_size=config.BATCH_SIZE)

    logger.info("\n" + "=" * 60)
    logger.info("PIPELINE EXECUTION COMPLETED SUCCESSFULLY!")
    logger.info(f"Georeferenced prediction written to: {output_geotiff}")
    logger.info("=" * 60)


if __name__ == "__main__":
    run()
