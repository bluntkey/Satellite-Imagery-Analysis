import os
from pathlib import Path
import torch

# Base project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
TILES_DIR = PROCESSED_DATA_DIR / "tiles"
OUTPUT_DIR = BASE_DIR / "outputs"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
PREDICTION_DIR = OUTPUT_DIR / "predictions"

# Ensure directories exist
for p in [RAW_DATA_DIR, PROCESSED_DATA_DIR, TILES_DIR, OUTPUT_DIR, CHECKPOINT_DIR, PREDICTION_DIR]:
    p.mkdir(parents=True, exist_ok=True)

# Hardware & VRAM configuration for NVIDIA RTX 4050 70W (6GB VRAM)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_AMP = True  # Automatic Mixed Precision (FP16) - Essential for 6GB VRAM
BATCH_SIZE = 4  # Safe batch size for 512x512 multi-band tiles
GRADIENT_ACCUMULATION_STEPS = 4  # Effective batch size = 4 * 4 = 16
NUM_WORKERS = 2  # Balanced for Windows DataLoader
PIN_MEMORY = True if DEVICE == "cuda" else False

# Tiling & Preprocessing
TILE_SIZE = 512  # px (height and width)
TILE_STRIDE = 384  # 128 px overlap to avoid edge boundary artifacts during inference
TARGET_CRS = "EPSG:32632"  # Example UTM projection (meters); adjust to local zone or UTM
STANDARD_BANDS = ["RED", "GREEN", "BLUE", "NIR"]  # 4-band spectral stack
NUM_CHANNELS = len(STANDARD_BANDS)

# Class definitions (e.g. Land Cover / Land Use)
CLASSES = {
    0: "Background / Unclassified",
    1: "Vegetation / Forest",
    2: "Water Body",
    3: "Built-up / Urban / Infrastructure",
    4: "Bare Soil / Agriculture"
}
NUM_CLASSES = len(CLASSES)

# Model & Training
MODEL_NAME = "unet"  # "unet" or "deeplabv3plus"
BACKBONE = "resnet34"
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
NUM_EPOCHS = 15
PATIENCE = 5  # Early stopping patience
