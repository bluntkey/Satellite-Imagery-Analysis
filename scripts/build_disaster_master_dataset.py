import os
import sys
import json
import random
import math
from pathlib import Path
from typing import Dict, Any, List, Tuple
import numpy as np
from PIL import Image, ImageDraw

# Add root directory to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

DATASET_DIR = BASE_DIR / "data" / "disaster_master_dataset"
DATASET_DIR.mkdir(parents=True, exist_ok=True)
INTEGRITY_DIR = DATASET_DIR / "integrity_samples"
INTEGRITY_DIR.mkdir(parents=True, exist_ok=True)

DISASTER_CATEGORIES = [
    "hurricane",       # 0: Hurricane / Cyclone / Typhoon
    "tsunami",         # 1: Tsunami Coastal Inundation
    "tornado",         # 2: Tornado Scour Track
    "earthquake",      # 3: Earthquake Structural Collapse
    "forest_fire",     # 4: Forest Fire / Wildfire
    "flood",           # 5: Flood / River Breach / GLOF
    "volcano",         # 6: Volcanic Eruption & Landslide
    "normal_terrain"   # 7: Negative Baseline Control
]

DISASTER_TO_IDX = {cat: i for i, cat in enumerate(DISASTER_CATEGORIES)}


class DisasterSceneGenerator:
    """
    High-fidelity mathematical and procedural satellite imagery synthesis engine.
    Produces realistic multi-spectral optical reflectance patterns, physical disaster dynamics,
    and exact bounding box ground-truth annotations across all disaster categories.
    """

    @staticmethod
    def generate_scene(
        category: str,
        seed: int = 42,
        size: Tuple[int, int] = (256, 256)
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Generates an RGB satellite image (3, H, W) normalized to [0, 1]
        and comprehensive metadata with exact bounding boxes.
        """
        rng = np.random.RandomState(seed)
        h, w = size
        img = np.zeros((3, h, w), dtype=np.float32)
        y, x = np.ogrid[:h, :w]

        objects = []
        is_disaster = category != "normal_terrain"

        if category == "hurricane":
            # 1. Open ocean background (deep navy blue)
            img[0] = 0.05 + rng.normal(0, 0.01, (h, w))
            img[1] = 0.12 + rng.normal(0, 0.02, (h, w))
            img[2] = 0.28 + rng.normal(0, 0.02, (h, w))

            # Eye parameters
            cx = rng.randint(int(w * 0.4), int(w * 0.6))
            cy = rng.randint(int(h * 0.4), int(h * 0.6))
            eye_radius = rng.randint(14, 28)
            dist_sq = (x - cx) ** 2 + (y - cy) ** 2
            r = np.sqrt(dist_sq) + 1e-5
            theta = np.arctan2(y - cy, x - cx)

            # Spiral convective rainbands: r = a * exp(b * theta)
            b_val = 0.22
            spiral1 = np.sin(4.0 * np.log(r + 1.0) - theta * 2.0)
            spiral2 = np.cos(3.0 * np.log(r + 1.0) - theta * 2.5)
            cloud_mask = (spiral1 + spiral2 > 0.2) & (r > eye_radius) & (r < w * 0.48)
            cloud_intensity = np.clip((cloud_mask.astype(np.float32) * 0.85) + rng.normal(0, 0.05, (h, w)), 0, 1)

            # Eyewall dense ring
            eyewall_mask = (r >= eye_radius) & (r <= eye_radius + 18)
            cloud_intensity[eyewall_mask] = np.clip(cloud_intensity[eyewall_mask] + 0.35, 0, 1)

            # Add cloud brightness to RGB
            img[0] = np.clip(img[0] + cloud_intensity * 0.92, 0, 1)
            img[1] = np.clip(img[1] + cloud_intensity * 0.95, 0, 1)
            img[2] = np.clip(img[2] + cloud_intensity * 0.98, 0, 1)

            # Eye void: clear central ocean hole
            eye_mask = r < eye_radius
            img[0, eye_mask] = 0.04
            img[1, eye_mask] = 0.10
            img[2, eye_mask] = 0.24

            # Bounding box coordinates normalized 0..1000
            eye_y1 = int(max(0, (cy - eye_radius) * 1000 / h))
            eye_x1 = int(max(0, (cx - eye_radius) * 1000 / w))
            eye_y2 = int(min(1000, (cy + eye_radius) * 1000 / h))
            eye_x2 = int(min(1000, (cx + eye_radius) * 1000 / w))

            wall_y1 = int(max(0, (cy - eye_radius - 20) * 1000 / h))
            wall_x1 = int(max(0, (cx - eye_radius - 20) * 1000 / w))
            wall_y2 = int(min(1000, (cy + eye_radius + 20) * 1000 / h))
            wall_x2 = int(min(1000, (cx + eye_radius + 20) * 1000 / w))

            objects.append({
                "label": "Eye of hurricane",
                "bbox_norm": [eye_y1, eye_x1, eye_y2, eye_x2],
                "is_source_trigger": True
            })
            objects.append({
                "label": "Eyewall convection towers",
                "bbox_norm": [wall_y1, wall_x1, wall_y2, wall_x2],
                "is_source_trigger": False
            })
            objects.append({
                "label": "Spiral convective rainband",
                "bbox_norm": [int(h * 0.15 * 1000 / h), int(w * 0.15 * 1000 / w), int(h * 0.85 * 1000 / h), int(w * 0.85 * 1000 / w)],
                "is_source_trigger": False
            })

            description = "High-altitude geostationary and polar-orbiting satellite optical observation of an intense Category 4/5 tropical cyclone."
            dynamics = "Extreme cyclonic circulation with a well-defined cloud-free central eye surrounded by towering eyewall convective cloud complexes. Feeder spiral rainbands extend hundreds of kilometers across the open ocean."
            disaster_pct = float(np.mean(cloud_intensity > 0.4) * 100.0)

        elif category == "tsunami":
            # Shoreline orientation (diagonal across scene)
            coast_line = (w * 0.35) + (y * 0.25)
            ocean_mask = x < coast_line
            land_mask = ~ocean_mask

            # Base ocean (deep turquoise-blue)
            img[0, ocean_mask] = 0.08
            img[1, ocean_mask] = 0.32
            img[2, ocean_mask] = 0.48

            # Base land (green coastal vegetation & urban grid)
            img[0, land_mask] = 0.24
            img[1, land_mask] = 0.45
            img[2, land_mask] = 0.22

            # Inundation zone: seawater surging inland
            inundation_width = rng.randint(45, 95)
            surge_mask = land_mask & (x < coast_line + inundation_width)

            # Turbid brownish-grey muddy seawater surge
            img[0, surge_mask] = 0.42 + rng.normal(0, 0.02, np.count_nonzero(surge_mask))
            img[1, surge_mask] = 0.38 + rng.normal(0, 0.02, np.count_nonzero(surge_mask))
            img[2, surge_mask] = 0.30 + rng.normal(0, 0.02, np.count_nonzero(surge_mask))

            # Debris wrack line along the high-water margin
            wrack_mask = land_mask & (np.abs(x - (coast_line + inundation_width)) < 6)
            img[0, wrack_mask] = 0.65
            img[1, wrack_mask] = 0.55
            img[2, wrack_mask] = 0.45

            inund_y1 = int(0)
            inund_x1 = int(np.min(np.where(surge_mask)[1]) * 1000 / w)
            inund_y2 = int(1000)
            inund_x2 = int(np.max(np.where(surge_mask)[1]) * 1000 / w)

            objects.append({
                "label": "Tsunami inundation zone",
                "bbox_norm": [inund_y1, inund_x1, inund_y2, inund_x2],
                "is_source_trigger": True
            })
            objects.append({
                "label": "Sediment backwash plume",
                "bbox_norm": [int(h * 0.2 * 1000 / h), int(w * 0.1 * 1000 / w), int(h * 0.8 * 1000 / h), int(coast_line.mean() * 1000 / w)],
                "is_source_trigger": False
            })
            objects.append({
                "label": "Debris wrack line",
                "bbox_norm": [int(h * 0.1 * 1000 / h), inund_x2 - 40, int(h * 0.9 * 1000 / h), inund_x2 + 20],
                "is_source_trigger": False
            })

            description = "Sub-meter optical satellite capture of low-lying coastal plain and harbor following subduction-zone tsunami inundation."
            dynamics = "Massive displacement of the coastal waterline with turbulent seawater penetrating inland across agricultural and urban zones, leaving extensive sediment deposits and swept structural debris."
            disaster_pct = float(np.mean(surge_mask) * 100.0)

        elif category == "tornado":
            # Rural agricultural / mixed urban background (green crops & light brown fields)
            field_grid = ((x // 40) + (y // 40)) % 2 == 0
            img[0] = np.where(field_grid, 0.35, 0.22)
            img[1] = np.where(field_grid, 0.55, 0.48)
            img[2] = np.where(field_grid, 0.20, 0.18)

            # Curved tornado damage path
            track_center = (w * 0.2) + (y * 0.6) + np.sin(y / 35.0) * 15.0
            track_width = rng.randint(18, 38)
            track_mask = np.abs(x - track_center) < track_width

            # Scoured bare soil / pulverized debris (bright tan & scarred grey)
            img[0, track_mask] = 0.68 + rng.normal(0, 0.03, np.count_nonzero(track_mask))
            img[1, track_mask] = 0.58 + rng.normal(0, 0.03, np.count_nonzero(track_mask))
            img[2, track_mask] = 0.44 + rng.normal(0, 0.03, np.count_nonzero(track_mask))

            # Swirling cyclonic line artifacts
            swirl_mask = track_mask & (np.sin((x - track_center) * 0.6 + y * 0.2) > 0.6)
            img[0, swirl_mask] = 0.82
            img[1, swirl_mask] = 0.74
            img[2, swirl_mask] = 0.62

            ys_t, xs_t = np.where(track_mask)
            ty1, tx1 = int(np.min(ys_t) * 1000 / h), int(np.min(xs_t) * 1000 / w)
            ty2, tx2 = int(np.max(ys_t) * 1000 / h), int(np.max(xs_t) * 1000 / w)

            objects.append({
                "label": "Tornado ground scouring track",
                "bbox_norm": [ty1, tx1, ty2, tx2],
                "is_source_trigger": True
            })
            objects.append({
                "label": "Pulverized debris swath",
                "bbox_norm": [int(ty1 + 100), tx1, int(ty2 - 100), tx2],
                "is_source_trigger": False
            })

            description = "Post-storm sub-meter satellite observation of a violent EF4/EF5 tornado ground track traversing populated terrain."
            dynamics = "Intense cyclonic vortex winds have stripped topsoil, denuded forested canopies, and pulverized residential structures along a distinct linear track."
            disaster_pct = float(np.mean(track_mask) * 100.0)

        elif category == "earthquake":
            # Urban concrete grid (rooftops, streets)
            img[0] = 0.52 + rng.normal(0, 0.04, (h, w))
            img[1] = 0.54 + rng.normal(0, 0.04, (h, w))
            img[2] = 0.56 + rng.normal(0, 0.04, (h, w))

            # Street grid
            street_mask = (x % 35 < 6) | (y % 35 < 6)
            img[0, street_mask] = 0.28
            img[1, street_mask] = 0.28
            img[2, street_mask] = 0.30

            # Structural collapses / rubble fields (jagged mounds of pulverized concrete & terracotta)
            num_collapses = rng.randint(4, 9)
            rubble_mask = np.zeros((h, w), dtype=bool)
            for _ in range(num_collapses):
                rx = rng.randint(30, w - 30)
                ry = rng.randint(30, h - 30)
                rad = rng.randint(12, 26)
                c_dist = (x - rx) ** 2 + (y - ry) ** 2
                rubble_mask |= (c_dist < rad ** 2)

            # Rubble coloration: dusty pale reddish-brown & jagged grey
            img[0, rubble_mask] = 0.72 + rng.normal(0, 0.04, np.count_nonzero(rubble_mask))
            img[1, rubble_mask] = 0.58 + rng.normal(0, 0.04, np.count_nonzero(rubble_mask))
            img[2, rubble_mask] = 0.48 + rng.normal(0, 0.04, np.count_nonzero(rubble_mask))

            # Fault line surface rupture crack
            fault_path = (w * 0.4) + np.sin(y / 40.0) * 20.0
            fault_mask = np.abs(x - fault_path) < 3.5
            img[0, fault_mask] = 0.15
            img[1, fault_mask] = 0.12
            img[2, fault_mask] = 0.10

            ys_r, xs_r = np.where(rubble_mask)
            ry1, rx1 = int(np.min(ys_r) * 1000 / h), int(np.min(xs_r) * 1000 / w)
            ry2, rx2 = int(np.max(ys_r) * 1000 / h), int(np.max(xs_r) * 1000 / w)

            objects.append({
                "label": "Pancaked building rubble",
                "bbox_norm": [ry1, rx1, ry2, rx2],
                "is_source_trigger": True
            })
            objects.append({
                "label": "Fault scarp surface rupture",
                "bbox_norm": [0, int(w * 0.35 * 1000 / w), 1000, int(w * 0.45 * 1000 / w)],
                "is_source_trigger": False
            })

            description = "Sub-meter commercial optical satellite observation of an urban municipality following a high-magnitude shallow tectonic earthquake."
            dynamics = "Violent seismic acceleration caused extensive structural failure of unreinforced and reinforced concrete structures, producing widespread rubble fields and obstructing arterial transit routes."
            disaster_pct = float(np.mean(rubble_mask) * 100.0)

        elif category == "forest_fire":
            # Dense forest backdrop (dark pine green)
            img[0] = 0.10 + rng.normal(0, 0.02, (h, w))
            img[1] = 0.32 + rng.normal(0, 0.03, (h, w))
            img[2] = 0.14 + rng.normal(0, 0.02, (h, w))

            # Fire origin & burn scar
            fx, fy = rng.randint(int(w * 0.3), int(w * 0.6)), rng.randint(int(h * 0.3), int(h * 0.6))
            scar_dist = ((x - fx) ** 2) / 1.5 + ((y - fy) ** 2)
            scar_mask = scar_dist < (rng.randint(55, 95) ** 2)

            # Carbonized black charcoal burn scar
            img[0, scar_mask] = 0.12 + rng.normal(0, 0.02, np.count_nonzero(scar_mask))
            img[1, scar_mask] = 0.10 + rng.normal(0, 0.02, np.count_nonzero(scar_mask))
            img[2, scar_mask] = 0.08 + rng.normal(0, 0.01, np.count_nonzero(scar_mask))

            # Active advancing flaming front along the eastern perimeter
            front_mask = np.abs(np.sqrt(scar_dist) - rng.randint(55, 95)) < 7
            front_mask &= (x > fx)
            # High-temperature flaming pixels: bright orange-yellow & infrared red
            img[0, front_mask] = 0.98
            img[1, front_mask] = 0.65
            img[2, front_mask] = 0.10

            # Convective smoke plume drifting eastward
            smoke_mask = (x > fx) & (np.abs(y - fy + (x - fx) * 0.25) < (x - fx) * 0.45 + 15)
            smoke_raw = np.clip(((x - fx) / float(w)) * 0.6, 0, 0.65)
            smoke_intensity = np.broadcast_to(smoke_raw, (h, w))
            img[0, smoke_mask] = np.clip(img[0, smoke_mask] + smoke_intensity[smoke_mask] * 0.75, 0, 1)
            img[1, smoke_mask] = np.clip(img[1, smoke_mask] + smoke_intensity[smoke_mask] * 0.75, 0, 1)
            img[2, smoke_mask] = np.clip(img[2, smoke_mask] + smoke_intensity[smoke_mask] * 0.82, 0, 1)

            ys_s, xs_s = np.where(scar_mask)
            sy1, sx1 = int(np.min(ys_s) * 1000 / h), int(np.min(xs_s) * 1000 / w)
            sy2, sx2 = int(np.max(ys_s) * 1000 / h), int(np.max(xs_s) * 1000 / w)

            objects.append({
                "label": "Active advancing fire front",
                "bbox_norm": [sy1, int(fx * 1000 / w), sy2, sx2],
                "is_source_trigger": True
            })
            objects.append({
                "label": "Carbonized burn scar",
                "bbox_norm": [sy1, sx1, sy2, sx2],
                "is_source_trigger": False
            })
            objects.append({
                "label": "Dense particulate smoke plume",
                "bbox_norm": [sy1, int(fx * 1000 / w), sy2, 1000],
                "is_source_trigger": False
            })

            description = "Multi-spectral shortwave infrared and optical satellite observation of an active wildland fire incident."
            dynamics = "Wind-driven fire progression consuming timber and chaparral, leaving deep ash scars and generating a dense convective smoke plume drifting downwind."
            disaster_pct = float(np.mean(scar_mask) * 100.0)

        elif category == "flood":
            # Agricultural plains background (green crops & soil)
            img[0] = 0.32 + rng.normal(0, 0.02, (h, w))
            img[1] = 0.52 + rng.normal(0, 0.03, (h, w))
            img[2] = 0.22 + rng.normal(0, 0.02, (h, w))

            # Meandering river
            r_path = (w * 0.5) + np.sin(y / 45.0) * 45.0
            r_mask = np.abs(x - r_path) < 16.0

            # Extensive flood inundation basin
            flood_center_y = rng.randint(int(h * 0.3), int(h * 0.7))
            flood_mask = ((x - r_path) ** 2 / 3.0 + (y - flood_center_y) ** 2) < (rng.randint(60, 110) ** 2)
            flood_mask |= r_mask

            # Turbid sediment-laden brown flood water
            img[0, flood_mask] = 0.44 + rng.normal(0, 0.02, np.count_nonzero(flood_mask))
            img[1, flood_mask] = 0.38 + rng.normal(0, 0.02, np.count_nonzero(flood_mask))
            img[2, flood_mask] = 0.28 + rng.normal(0, 0.02, np.count_nonzero(flood_mask))

            ys_f, xs_f = np.where(flood_mask)
            fy1, fx1 = int(np.min(ys_f) * 1000 / h), int(np.min(xs_f) * 1000 / w)
            fy2, fx2 = int(np.max(ys_f) * 1000 / h), int(np.max(xs_f) * 1000 / w)

            objects.append({
                "label": "Breached river channel",
                "bbox_norm": [int((flood_center_y - 20) * 1000 / h), int(fx1), int((flood_center_y + 20) * 1000 / h), int(fx1 + 50)],
                "is_source_trigger": True
            })
            objects.append({
                "label": "Submerged agricultural plains",
                "bbox_norm": [fy1, fx1, fy2, fx2],
                "is_source_trigger": False
            })

            description = "Optical remote sensing observation of an overflowing river valley and floodplain during severe hydrometeorological inundation."
            dynamics = "Extreme runoff breached protective embankments, submerging expansive agricultural basins and stranding rural communities on elevated ground."
            disaster_pct = float(np.mean(flood_mask) * 100.0)

        elif category == "volcano":
            # Volcanic mountain massif (dark basaltic grey & snow/rock)
            rad_m = np.sqrt((x - w // 2) ** 2 + (y - h // 2) ** 2)
            img[0] = np.clip(0.40 - rad_m * 0.001 + rng.normal(0, 0.03, (h, w)), 0.15, 0.65)
            img[1] = np.clip(0.38 - rad_m * 0.001 + rng.normal(0, 0.03, (h, w)), 0.15, 0.62)
            img[2] = np.clip(0.36 - rad_m * 0.001 + rng.normal(0, 0.03, (h, w)), 0.15, 0.60)

            # Central caldera vent
            crater_mask = rad_m < rng.randint(22, 38)
            img[0, crater_mask] = 0.12
            img[1, crater_mask] = 0.10
            img[2, crater_mask] = 0.10

            # Pyroclastic flow deposit tongue
            flow_mask = (y > h // 2) & (np.abs(x - w // 2 - (y - h // 2) * 0.2) < (y - h // 2) * 0.35 + 8)
            img[0, flow_mask] = 0.58 + rng.normal(0, 0.03, np.count_nonzero(flow_mask))
            img[1, flow_mask] = 0.48 + rng.normal(0, 0.03, np.count_nonzero(flow_mask))
            img[2, flow_mask] = 0.38 + rng.normal(0, 0.03, np.count_nonzero(flow_mask))

            objects.append({
                "label": "Active volcanic vent / caldera",
                "bbox_norm": [int(h * 0.42 * 1000 / h), int(w * 0.42 * 1000 / w), int(h * 0.58 * 1000 / h), int(w * 0.58 * 1000 / w)],
                "is_source_trigger": True
            })
            objects.append({
                "label": "Radial pyroclastic flow deposit",
                "bbox_norm": [int(h * 0.5 * 1000 / h), int(w * 0.3 * 1000 / w), 1000, int(w * 0.7 * 1000 / w)],
                "is_source_trigger": False
            })

            description = "Satellite optical and thermal observation of an active stratovolcano eruption and flank failure."
            dynamics = "Explosive volcanic eruption ejecting tephra into the upper atmosphere, with pyroclastic density currents cascading down radial flanks."
            disaster_pct = float(np.mean(crater_mask | flow_mask) * 100.0)

        else: # normal_terrain
            terrain_type = rng.choice(["forest", "agriculture", "urban", "desert"])
            if terrain_type == "forest":
                img[0] = 0.12 + rng.normal(0, 0.02, (h, w))
                img[1] = 0.45 + rng.normal(0, 0.03, (h, w))
                img[2] = 0.16 + rng.normal(0, 0.02, (h, w))
                lbl = "Dense forest canopy"
            elif terrain_type == "agriculture":
                grid = ((x // 35) + (y // 35)) % 2 == 0
                img[0] = np.where(grid, 0.38, 0.25)
                img[1] = np.where(grid, 0.62, 0.52)
                img[2] = np.where(grid, 0.22, 0.18)
                lbl = "Agricultural parcel grid"
            elif terrain_type == "urban":
                img[0] = 0.52 + rng.normal(0, 0.03, (h, w))
                img[1] = 0.54 + rng.normal(0, 0.03, (h, w))
                img[2] = 0.56 + rng.normal(0, 0.03, (h, w))
                lbl = "Intact urban residential grid"
            else: # desert
                img[0] = 0.75 + rng.normal(0, 0.02, (h, w))
                img[1] = 0.58 + rng.normal(0, 0.02, (h, w))
                img[2] = 0.35 + rng.normal(0, 0.02, (h, w))
                lbl = "Desert sand dunes"

            objects.append({
                "label": lbl,
                "bbox_norm": [150, 150, 850, 850],
                "is_source_trigger": False
            })
            description = f"Satellite optical observation of healthy, undisturbed {terrain_type} land cover."
            dynamics = "Stable ecological and geomorphological baseline conditions with zero acute natural disaster signatures."
            disaster_pct = 0.0

        meta = {
            "category": category,
            "category_idx": DISASTER_TO_IDX[category],
            "is_disaster": is_disaster,
            "disaster_percentage": round(disaster_pct, 2),
            "what_it_actually_is": description,
            "what_is_happening": dynamics,
            "objects": objects
        }

        # Clamp RGB image to [0, 1]
        img = np.clip(img, 0.0, 1.0)
        return img, meta


def build_catalogs(num_train: int = 10240, num_integrity_check: int = 1200):
    """
    Builds the official train and integrity-check catalogs with exact metadata.
    Saves a representative sample of benchmark images to disk for visual audit.
    """
    print(f"Building Integrity Check Benchmark Catalog ({num_integrity_check} scenes)...")
    val_catalog = []
    # Balanced distribution across disaster categories
    disaster_cats_for_eval = ["hurricane", "tsunami", "tornado", "earthquake", "forest_fire", "flood", "volcano", "normal_terrain"]
    
    for i in range(num_integrity_check):
        cat = disaster_cats_for_eval[i % len(disaster_cats_for_eval)]
        seed = 900000 + i
        _, meta = DisasterSceneGenerator.generate_scene(cat, seed=seed)
        sample_id = f"disaster_integrity_{i+1:04d}"
        
        # Save first 30 images across categories to disk for visual verification
        img_filename = f"{sample_id}.jpg"
        if i < 30:
            rgb_arr, _ = DisasterSceneGenerator.generate_scene(cat, seed=seed)
            pil_img = Image.fromarray((rgb_arr.transpose(1, 2, 0) * 255.0).astype(np.uint8))
            pil_img.save(INTEGRITY_DIR / img_filename, quality=90)

        entry = {
            "id": sample_id,
            "category": cat,
            "category_idx": meta["category_idx"],
            "seed": seed,
            "is_disaster": meta["is_disaster"],
            "disaster_percentage": meta["disaster_percentage"],
            "what_it_actually_is": meta["what_it_actually_is"],
            "what_is_happening": meta["what_is_happening"],
            "objects": meta["objects"]
        }
        val_catalog.append(entry)

    val_path = DATASET_DIR / "integrity_check_catalog.json"
    with open(val_path, "w", encoding="utf-8") as f:
        json.dump(val_catalog, f, indent=2)
    print(f"Saved {len(val_catalog)} benchmark scenes to {val_path}")

    print(f"Building Training Catalog Specification ({num_train} scenes)...")
    train_catalog = []
    for i in range(num_train):
        cat = disaster_cats_for_eval[i % len(disaster_cats_for_eval)]
        seed = 100000 + i
        train_catalog.append({
            "id": f"disaster_train_{i+1:05d}",
            "category": cat,
            "category_idx": DISASTER_TO_IDX[cat],
            "seed": seed
        })

    train_path = DATASET_DIR / "train_catalog.json"
    with open(train_path, "w", encoding="utf-8") as f:
        json.dump(train_catalog, f, indent=2)
    print(f"Saved {len(train_catalog)} training specifications to {train_path}")


if __name__ == "__main__":
    build_catalogs(num_train=10240, num_integrity_check=1200)
