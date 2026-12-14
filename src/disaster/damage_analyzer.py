from typing import Dict, Any, List
import numpy as np


DISASTER_LULC_CLASSES = {
    0: {"name": "Background / Open Ground", "color": "#9E9E9E", "is_disaster": False},
    1: {"name": "Forest & Dense Vegetation", "color": "#2E7D32", "is_disaster": False},
    2: {"name": "Agricultural Land & Crops", "color": "#8BC34A", "is_disaster": False},
    3: {"name": "Intact Urban / Built-up", "color": "#1976D2", "is_disaster": False},
    4: {"name": "Natural Water Body", "color": "#0288D1", "is_disaster": False},
    5: {"name": "Disaster: Flood / Water Inundation", "color": "#D32F2F", "is_disaster": True},
    6: {"name": "Disaster: Wildfire Burn Scar", "color": "#E65100", "is_disaster": True},
    7: {"name": "Disaster: Destroyed / Collapsed Structure", "color": "#FF1744", "is_disaster": True}
}


class DisasterDamageAnalyzer:
    """
    Translates pixel-level model predictions into quantitative metrics,
    severity scores, and contextual natural language descriptions.
    """

    def __init__(self, pixel_resolution_m: float = 10.0):
        # Default GSD 10m/pixel (Sentinel-2 standard), 1 pixel = 100 sq meters
        self.pixel_resolution_m = pixel_resolution_m
        self.pixel_area_m2 = pixel_resolution_m * pixel_resolution_m

    def analyze(self, pred_mask: np.ndarray, meta: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Analyzes the predicted segmentation mask.
        pred_mask: 2D array of class integers (0 to 7).
        """
        total_pixels = pred_mask.size
        unique, counts = np.unique(pred_mask, return_counts=True)
        counts_dict = dict(zip(unique.tolist(), counts.tolist()))

        class_breakdown = []
        total_disaster_pixels = 0
        disaster_types_detected = []

        for class_id, info in DISASTER_LULC_CLASSES.items():
            count = counts_dict.get(class_id, 0)
            percentage = (count / total_pixels) * 100.0
            area_hectares = (count * self.pixel_area_m2) / 10000.0  # 1 ha = 10,000 m2

            if info["is_disaster"] and count > 0:
                total_disaster_pixels += count
                disaster_types_detected.append({
                    "name": info["name"],
                    "percentage": round(percentage, 2),
                    "area_hectares": round(area_hectares, 2)
                })

            class_breakdown.append({
                "class_id": class_id,
                "name": info["name"],
                "color": info["color"],
                "is_disaster": info["is_disaster"],
                "pixel_count": int(count),
                "percentage": round(percentage, 2),
                "area_hectares": round(area_hectares, 2)
            })

        # Calculate Overall Disaster Severity Index (0.0 to 10.0)
        disaster_percentage = (total_disaster_pixels / total_pixels) * 100.0
        severity_score = min(10.0, disaster_percentage * 0.25)
        
        if disaster_percentage == 0:
            severity_level = "Normal / No Disaster Detected"
            severity_color = "#4CAF50"
        elif disaster_percentage < 5.0:
            severity_level = "Low Impact / Localized Damage"
            severity_color = "#FFC107"
        elif disaster_percentage < 15.0:
            severity_level = "Moderate Impact / Elevated Alert"
            severity_color = "#FF9800"
        elif disaster_percentage < 30.0:
            severity_level = "Severe Disaster Damage"
            severity_color = "#F44336"
        else:
            severity_level = "Catastrophic Disaster Emergency"
            severity_color = "#B71C1C"

        # Generate Descriptive Narrative
        narrative = self._generate_narrative(class_breakdown, disaster_percentage, severity_level, disaster_types_detected)

        return {
            "summary": {
                "total_pixels": int(total_pixels),
                "total_area_hectares": round((total_pixels * self.pixel_area_m2) / 10000.0, 2),
                "disaster_percentage": round(disaster_percentage, 2),
                "severity_score": round(severity_score, 1),
                "severity_level": severity_level,
                "severity_color": severity_color
            },
            "class_breakdown": class_breakdown,
            "disasters_detected": disaster_types_detected,
            "narrative": narrative
        }

    def _generate_narrative(
        self,
        breakdown: List[Dict],
        disaster_pct: float,
        severity_level: str,
        disasters: List[Dict]
    ) -> Dict[str, str]:
        """
        Produces natural language explanations answering:
        1. What is present in the image?
        2. What is happening in the scene?
        3. Recommended response actions.
        """
        # Find dominant land cover (non-disaster)
        non_disaster_classes = sorted(
            [c for c in breakdown if not c["is_disaster"] and c["percentage"] > 1.0],
            key=lambda x: x["percentage"],
            reverse=True
        )

        elements_str = ", ".join([f"{c['name']} ({c['percentage']}%)" for c in non_disaster_classes[:3]])
        if not elements_str:
            elements_str = "open terrain and bare surfaces"

        what_is_present = (
            f"The analyzed satellite imagery primarily captures a landscape comprised of {elements_str}. "
            f"Total surveyed geographic footprint corresponds to approximately "
            f"{sum(c['area_hectares'] for c in breakdown):,.1f} hectares."
        )

        if disaster_pct < 0.5:
            what_is_happening = (
                "The scene displays baseline environmental equilibrium with no significant acute disaster indicators. "
                "Vegetation vitality, surface water levels, and built-up structures show nominal patterns consistent with regular seasonal behavior."
            )
            recommendations = "Routine environmental monitoring; no emergency intervention required."
        else:
            disaster_details = "; ".join([f"{d['name']} affecting {d['area_hectares']} ha ({d['percentage']}%)" for d in disasters])
            what_is_happening = (
                f"🚨 **Disaster Event Detected ({severity_level}):** "
                f"Severe environmental disruption has impacted approximately {disaster_pct:.1f}% of the surveyed zone. "
                f"Primary hazards identified: {disaster_details}. "
            )

            # Specific disaster hazard analysis
            has_flood = any("Flood" in d["name"] for d in disasters)
            has_fire = any("Wildfire" in d["name"] for d in disasters)
            has_destroyed = any("Destroyed" in d["name"] for d in disasters)

            recommendations_list = []
            if has_flood:
                what_is_happening += "Flood waters have breached containment lines, submerging adjacent lowlands and threatening access routes. "
                recommendations_list.append("Deploy hydrological drainage assets and dispatch rapid rescue boats to low-lying sectors.")
            if has_fire:
                what_is_happening += "High-temperature burn scars indicate recent severe wildfire progression, stripping protective ground cover. "
                recommendations_list.append("Monitor for post-fire slope destabilization and deploy aerial containment to active fire perimeters.")
            if has_destroyed:
                what_is_happening += "Structural collapse and extensive debris fields indicate catastrophic impact on human-built infrastructure. "
                recommendations_list.append("Prioritize urban search-and-rescue (SAR) corridors and secure severed utility lines.")

            recommendations = " ".join(recommendations_list)

        return {
            "what_is_present": what_is_present,
            "what_is_happening": what_is_happening,
            "emergency_recommendations": recommendations
        }
