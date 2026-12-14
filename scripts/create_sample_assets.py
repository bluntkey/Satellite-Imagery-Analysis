import os
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image
import numpy as np
from scripts.train_disaster_model import DisasterSyntheticBenchmark
from scripts.train_space_model import SpaceSyntheticBenchmark

STATIC_SAMPLES_DIR = Path(__file__).resolve().parent.parent / "app" / "static" / "samples"
STATIC_SAMPLES_DIR.mkdir(parents=True, exist_ok=True)


def create_all_samples():
    # 1. Earth Observation Samples
    earth_samples = [
        ("flood_disaster.jpg", "flood", "Active River Breach & Flood Inundation"),
        ("wildfire_burn.jpg", "wildfire", "Wildfire Progression & Charcoal Burn Scar"),
        ("earthquake_destruction.jpg", "destruction", "Urban Structural Devastation & Debris"),
        ("healthy_landscape.jpg", "none", "Equilibrium Forest, Agriculture & Water")
    ]

    for fname, dtype, title in earth_samples:
        rgb, mask = DisasterSyntheticBenchmark.generate_scene(width=640, height=640, disaster_type=dtype)
        rgb_uint8 = (rgb.transpose(1, 2, 0) * 255.0).clip(0, 255).astype(np.uint8)
        img = Image.fromarray(rgb_uint8)
        out_path = STATIC_SAMPLES_DIR / fname
        img.save(out_path, quality=95)
        print(f"Created Earth sample: {out_path.name} ({title})")

    # 2. Space & Planetary Observation Samples
    space_samples = [
        ("galaxy_survey.jpg", "galaxy", "Spiral Galaxy with Luminous Core"),
        ("nebula_dust.jpg", "nebula", "Ionized Emission Nebula & Gas Clouds"),
        ("lunar_craters.jpg", "crater", "Planetary Regolith & Impact Craters"),
        ("satellite_orbit.jpg", "satellite", "Orbital Spacecraft & Solar Arrays")
    ]

    for fname, stype, title in space_samples:
        rgb, mask = SpaceSyntheticBenchmark.generate_scene(width=640, height=640, scene_type=stype)
        rgb_uint8 = (rgb.transpose(1, 2, 0) * 255.0).clip(0, 255).astype(np.uint8)
        img = Image.fromarray(rgb_uint8)
        out_path = STATIC_SAMPLES_DIR / fname
        img.save(out_path, quality=95)
        print(f"Created Space sample: {out_path.name} ({title})")


if __name__ == "__main__":
    create_all_samples()
