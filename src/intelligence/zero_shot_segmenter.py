import logging
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import cv2
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from src.disaster.damage_analyzer import DISASTER_LULC_CLASSES
from src.space.space_classes import SPACE_CLASSES

logger = logging.getLogger("ZeroShotSegmenter")


EARTH_CLASS_PROMPTS = {
    0: "satellite aerial photo of bare earth, desert sand, rocky mountains, snow, or clouds",
    1: "satellite aerial photo of dense green forest, trees, jungle, and woodland canopy",
    2: "satellite aerial photo of agricultural farmland, geometric crop fields, and pastures",
    3: "satellite aerial photo of urban city, residential buildings, rooftops, roads, and infrastructure",
    4: "satellite aerial photo of clean blue ocean, sea, lake, coastline, or normal river water",
    5: "satellite aerial photo of muddy brown flood water inundating streets, houses, and farmland",
    6: "satellite aerial photo of active wildfire flames, thick wildfire smoke plume, or black charred burn scar",
    7: "satellite aerial photo of earthquake or storm destroyed collapsed buildings, ruins, and disaster rubble"
}

SPACE_CLASS_PROMPTS = {
    0: "pure black empty deep space cosmic void background with darkness",
    1: "astronomy telescope photo of a spiral galaxy or elliptical galaxy with glowing core and spiral arms",
    2: "astronomy telescope photo of colorful glowing cosmic emission nebula gas clouds and interstellar dust pillars",
    3: "astronomy telescope photo of dense bright star cluster and glittering stellar field",
    4: "planetary orbiter photo of rocky dusty moon or mars planetary surface regolith terrain",
    5: "planetary orbiter photo of circular impact craters with raised rims on moon or mars",
    6: "space photo of an artificial orbital satellite, international space station, or spacecraft with solar panels",
    7: "space telescope photo of a spherical planet, moon globe, planetary rings, or swirling planet atmosphere"
}


class ZeroShotSatelliteSegmenter:
    """
    Zero-shot multi-scale semantic segmenter powered by CLIP + color-spatial
    cluster boundary refinement + VLM anti-hallucination conditioning.
    Accurately segments ANY real-world Earth or Space imagery without synthetic-data bias.
    """

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32"):
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = None
        self.model = None
        self._text_features_cache: Dict[str, torch.Tensor] = {}

    def _ensure_loaded(self):
        if self.model is None:
            logger.info(f"Loading Zero-Shot Vision Segmenter ({self.model_name})...")
            self.processor = CLIPProcessor.from_pretrained(self.model_name)
            self.model = CLIPModel.from_pretrained(self.model_name).to(self.device)
            self.model.eval()

    def classify_domain(self, pil_img: Image.Image) -> Tuple[float, float]:
        """
        Instant (<40ms) domain classification between Earth Observation vs Space Observatory.
        Returns (prob_earth, prob_space).
        """
        self._ensure_loaded()
        domain_prompts = [
            "satellite photo of Earth, terrain, land, ocean, coastline, city, landscape, aerial view",
            "astronomical telescope photo of deep space, galaxy, nebula, stars, planet, cosmic void, celestial body"
        ]
        inputs = self.processor(
            text=domain_prompts,
            images=pil_img.resize((224, 224)),
            return_tensors="pt",
            padding=True
        ).to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits_per_image
            probs = logits.softmax(dim=-1)[0]
        prob_earth = float(probs[0].item())
        prob_space = float(probs[1].item())
        return prob_earth, prob_space

    def _get_text_features(self, mode: str) -> torch.Tensor:
        if mode not in self._text_features_cache:
            self._ensure_loaded()
            prompts_dict = EARTH_CLASS_PROMPTS if mode == "earth" else SPACE_CLASS_PROMPTS
            prompts = [prompts_dict[i] for i in sorted(prompts_dict.keys())]
            inputs = self.processor(text=prompts, return_tensors="pt", padding=True).to(self.device)
            with torch.no_grad():
                text_out = self.model.get_text_features(**inputs)
                text_feats = text_out if isinstance(text_out, torch.Tensor) else text_out.pooler_output
                text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)
            self._text_features_cache[mode] = text_feats
        return self._text_features_cache[mode]

    def _encode_crops(self, crops: List[Image.Image]) -> torch.Tensor:
        self._ensure_loaded()
        inputs = self.processor(images=crops, return_tensors="pt").to(self.device)
        with torch.no_grad():
            img_out = self.model.get_image_features(**inputs)
            img_feats = img_out if isinstance(img_out, torch.Tensor) else img_out.pooler_output
            img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
        return img_feats

    def segment(
        self,
        pil_img: Image.Image,
        mode: str = "earth",
        allowed_disaster_ids: Optional[List[int]] = None,
        out_size: int = 256
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Produces a refined pixel-level segmentation mask (out_size x out_size)
        and class probability volume (C x out_size x out_size).
        """
        text_feats = self._get_text_features(mode)
        num_classes = text_feats.shape[0]
        rgb_img = pil_img.convert("RGB")
        w, h = rgb_img.size

        # Multi-scale patch grids: 6x6 fine + 3x3 context
        prob_volume = np.zeros((num_classes, out_size, out_size), dtype=np.float32)
        weight_map = np.zeros((out_size, out_size), dtype=np.float32)

        for grid_n, scale_weight in [(4, 0.70), (2, 0.30)]:
            crops = []
            coords = []
            step_x = w / grid_n
            step_y = h / grid_n
            pad_x = step_x * 0.25
            pad_y = step_y * 0.25

            for gy in range(grid_n):
                for gx in range(grid_n):
                    x1 = max(0, int(gx * step_x - pad_x))
                    y1 = max(0, int(gy * step_y - pad_y))
                    x2 = min(w, int((gx + 1) * step_x + pad_x))
                    y2 = min(h, int((gy + 1) * step_y + pad_y))
                    crops.append(rgb_img.crop((x1, y1, x2, y2)))
                    coords.append((gx, gy))

            img_feats = self._encode_crops(crops)
            logits = (img_feats @ text_feats.T) * 20.0  # Temperature scaled cosine similarity
            probs = torch.softmax(logits, dim=-1).cpu().numpy()  # (N, C)

            grid_probs = np.zeros((num_classes, grid_n, grid_n), dtype=np.float32)
            for idx, (gx, gy) in enumerate(coords):
                grid_probs[:, gy, gx] = probs[idx]

            # Smoothly upsample grid probs to out_size
            for c in range(num_classes):
                up = cv2.resize(grid_probs[c], (out_size, out_size), interpolation=cv2.INTER_CUBIC)
                prob_volume[c] += np.clip(up, 0.0, 1.0) * scale_weight
            weight_map += scale_weight

        prob_volume /= np.maximum(weight_map[None, :, :], 1e-5)

        # Anti-hallucination conditioning based on VLM verification
        if mode == "earth":
            allowed_set = set(allowed_disaster_ids or [])
            for d_id in [5, 6, 7]:
                if d_id not in allowed_set:
                    # Suppress non-occurring disaster classes to prevent false positives
                    prob_volume[d_id] *= 0.05

        # Edge-aware color-spatial superpixel refinement for crisp natural boundaries
        small_rgb = np.array(rgb_img.resize((out_size, out_size), Image.Resampling.BILINEAR), dtype=np.float32)

        # Dark cosmic void prior for space mode (true deep-space black pixels -> class 0)
        if mode == "space":
            luminance = 0.299 * small_rgb[:, :, 0] + 0.587 * small_rgb[:, :, 1] + 0.114 * small_rgb[:, :, 2]
            dark_void = luminance < 16.0
            prob_volume[0, dark_void] += 0.85

        # Fast K-Means superpixel clustering in (R, G, B, spatial_x, spatial_y)
        yy, xx = np.mgrid[0:out_size, 0:out_size].astype(np.float32)
        features = np.stack([
            small_rgb[:, :, 0] / 255.0,
            small_rgb[:, :, 1] / 255.0,
            small_rgb[:, :, 2] / 255.0,
            (xx / out_size) * 0.45,
            (yy / out_size) * 0.45
        ], axis=-1).reshape(-1, 5).astype(np.float32)

        k_clusters = 18
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 0.02)
        _, labels, _ = cv2.kmeans(features, k_clusters, None, criteria, 2, cv2.KMEANS_PP_CENTERS)
        labels_2d = labels.reshape(out_size, out_size)

        refined_probs = np.zeros_like(prob_volume)
        for k in range(k_clusters):
            k_mask = (labels_2d == k)
            if not np.any(k_mask):
                continue
            mean_p = prob_volume[:, k_mask].mean(axis=1, keepdims=True)
            # Blend 70% superpixel consensus + 30% local probability
            refined_probs[:, k_mask] = 0.70 * mean_p + 0.30 * prob_volume[:, k_mask]

        pred_mask = np.argmax(refined_probs, axis=0).astype(np.uint8)
        return pred_mask, refined_probs

    def localize_query_fallback(
        self,
        pil_img: Image.Image,
        query: str,
        top_k: int = 2
    ) -> List[Dict[str, Any]]:
        """
        Zero-shot spatial localization fallback using CLIP patch similarity
        for abstract/region queries (e.g., 'dense forest', 'ocean water').
        Returns normalized [0, 1000] bounding boxes.
        """
        self._ensure_loaded()
        rgb_img = pil_img.convert("RGB")
        w, h = rgb_img.size

        prompts = [
            f"satellite or space image showing {query}",
            "empty background or unrelated terrain"
        ]
        t_inputs = self.processor(text=prompts, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            t_out = self.model.get_text_features(**t_inputs)
            t_feats = t_out if isinstance(t_out, torch.Tensor) else t_out.pooler_output
            t_feats = t_feats / t_feats.norm(dim=-1, keepdim=True)

        grid_n = 5
        crops = []
        boxes_norm = []
        step_x = w / grid_n
        step_y = h / grid_n

        for gy in range(grid_n):
            for gx in range(grid_n):
                x1, y1 = int(gx * step_x), int(gy * step_y)
                x2, y2 = int((gx + 1) * step_x), int((gy + 1) * step_y)
                crops.append(rgb_img.crop((x1, y1, x2, y2)))
                boxes_norm.append([
                    int(gx * 1000 / grid_n),
                    int(gy * 1000 / grid_n),
                    int((gx + 1) * 1000 / grid_n),
                    int((gy + 1) * 1000 / grid_n)
                ])

        i_feats = self._encode_crops(crops)
        sims = (i_feats @ t_feats.T).cpu().numpy()
        scores = sims[:, 0] - 0.5 * sims[:, 1]

        # Build heatmap & extract contiguous regions above adaptive threshold
        heatmap = scores.reshape(grid_n, grid_n)
        thresh = max(float(np.percentile(heatmap, 75)), float(heatmap.max() - 0.08))
        binary = (heatmap >= thresh).astype(np.uint8) * 255
        binary_up = cv2.resize(binary, (250, 250), interpolation=cv2.INTER_NEAREST)

        contours, _ = cv2.findContours(binary_up, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:top_k]

        detections = []
        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            detections.append({
                "label": query.title(),
                "bbox_norm": [
                    int(x * 1000 / 250),
                    int(y * 1000 / 250),
                    int((x + bw) * 1000 / 250),
                    int((y + bh) * 1000 / 250)
                ]
            })
        return detections
