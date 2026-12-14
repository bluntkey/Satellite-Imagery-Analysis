import io
import sys
import os
import re
import json
import uuid
import time
import base64
import hashlib
import logging
import asyncio
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional, Dict, Any, List

# Ensure project root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from dotenv import load_dotenv
load_dotenv(BASE_DIR / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = (os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"

from fastapi import FastAPI, File, UploadFile, Form, Request, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
from PIL import Image

from src.space.space_objects_engine import SpaceObjectEngine
from src.data.format_converter import ImageFormatConverter
from src.intelligence.vlm_engine import MultimodalVLMEngine
from src.intelligence.zero_shot_segmenter import ZeroShotSatelliteSegmenter
from src.intelligence.obb_renderer import render_oriented_bounding_boxes
from src.intelligence.heatmap_engine import SurfaceCoverageHeatmapEngine
from src.intelligence.web_enrichment import InternetKnowledgeEnricher

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("AeroCosmosApp")

# Suppress verbose HTTP network probing logs from Hugging Face & HTTPX
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)
logging.getLogger("transformers").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)

app = FastAPI(title="AeroCosmos - Satellite Vision Intelligence", version="4.5.0")

# Enable full CORS support
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static and templates
STATIC_DIR = BASE_DIR / "app" / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
TEMPLATES_DIR = BASE_DIR / "app" / "templates"
TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

# Core Intelligence Engines (100% Local On-Device)
converter = ImageFormatConverter(target_size=(512, 512))
vlm_engine = MultimodalVLMEngine(model_id="Qwen/Qwen2-VL-2B-Instruct")
segmenter = ZeroShotSatelliteSegmenter(model_name="openai/clip-vit-base-patch32")
enricher = InternetKnowledgeEnricher()

# Session cache (for Grounding, Heatmap toggles, VQA) & SHA-256 response LRU cache
MAX_CACHE_ENTRIES = 30
SESSION_CACHE: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
RESPONSE_CACHE: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()

GENERIC_LOCATION_TOKENS = (
    "pending", "unknown", "earth observation", "geospatial",
    "scene", "none", "n/a", "unidentified", "undefined",
    "not embedded", "geographic coordinates", "unverified"
)


def _is_generic_location(val: Optional[str]) -> bool:
    txt = str(val or "").strip().lower()
    if not txt:
        return True
    return any(tok in txt for tok in GENERIC_LOCATION_TOKENS)


def _downscale_for_work(pil_img: Image.Image, max_side: int = 768) -> Image.Image:
    """Returns an aspect-preserving working copy resized to at most max_side pixels."""
    w, h = pil_img.size
    if max(w, h) <= max_side:
        return pil_img
    scale = max_side / float(max(w, h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)


def _extract_grounding_targets(report: Dict[str, Any]) -> List[str]:
    """Safely extracts deduplicated grounding targets from list, dict, or string VLM outputs."""
    clean_targets: List[str] = []

    def _add_target(item: Any) -> None:
        if isinstance(item, str):
            val = item.strip()
            if len(val) > 2 and val not in clean_targets:
                clean_targets.append(val)
        elif isinstance(item, dict):
            nested = item.get("targets") or item.get("features") or item.get("items") or item.get("labels")
            if isinstance(nested, (list, dict)):
                _walk(nested)
                return
            for key_cand in ("label", "name", "feature", "target", "title"):
                v = item.get(key_cand)
                if isinstance(v, str) and len(v.strip()) > 2:
                    _add_target(v)
                    return
            for k, v in item.items():
                if isinstance(k, str) and k.lower() not in {"bbox", "bbox_norm", "bbox_2d", "box", "confidence", "score"} and len(k.strip()) > 2:
                    _add_target(k)
                if isinstance(v, (str, list, dict)):
                    _walk(v)

    def _walk(obj: Any) -> None:
        if isinstance(obj, list):
            for el in obj:
                _add_target(el)
        elif isinstance(obj, dict):
            _add_target(obj)
        elif isinstance(obj, str):
            for part in re.split(r"[;\n,]+", obj):
                _add_target(part)

    raw_targets = report.get("default_grounding_targets")
    if raw_targets is not None:
        _walk(raw_targets)

    raw_findings = report.get("key_findings")
    if raw_findings is not None:
        _walk(raw_findings)

    return clean_targets


def _derive_allowed_disaster_ids(report: Dict[str, Any], dis_pred: Optional[Dict[str, Any]] = None) -> List[int]:
    """Maps VLM disaster detection to CLIP disaster class IDs [5=Flood, 6=Fire, 7=Damage/Collapse]."""
    dtype = str(report.get("disaster_type") or "").lower()
    headline = str(report.get("headline") or "").lower()
    is_dis = bool(report.get("is_disaster", False)) or (
        bool(dtype) and dtype not in {"none", "n/a", "null", "false", "normal", "normal terrain"}
    )
    if not is_dis and dis_pred and dis_pred.get("is_disaster") and float(dis_pred.get("confidence", 0.0)) >= 0.75:
        is_dis = True
        if not dtype:
            dtype = str(dis_pred.get("category") or "").lower()

    if not is_dis:
        return []

    combined = f"{dtype} {headline}"
    ids: List[int] = []
    if any(k in combined for k in ["fire", "wildfire", "burn", "smoke", "volcan", "lava"]):
        ids.append(6)
    if any(k in combined for k in ["flood", "tsunami", "inundat", "hurricane", "cyclone", "typhoon", "storm", "glacier", "lake"]):
        ids.append(5)
    if any(k in combined for k in ["earthquake", "seismic", "tornado", "collapse", "rubble", "destruct", "devastat", "landslide", "hurricane", "cyclone", "storm"]):
        ids.append(7)
    return ids if ids else [5, 6, 7]


def _compute_disaster_percentage(mode: str, report: Dict[str, Any], heatmap_stats: Dict[str, Any]) -> float:
    """Returns coverage percentage matching the detected Earth disaster category."""
    if mode != "earth":
        return 0.0
    cov = heatmap_stats.get("coverages", {})
    dtype = str(report.get("disaster_type") or "").lower()
    is_dis = bool(report.get("is_disaster", False))
    if not is_dis and float(cov.get("fire", 0.0)) <= 0.0:
        return 0.0

    if any(k in dtype for k in ["fire", "wildfire", "burn", "volcan"]):
        return float(cov.get("fire", 0.0))
    if any(k in dtype for k in ["flood", "tsunami", "glacier", "lake", "inundat"]):
        return float(cov.get("water", 0.0))
    if any(k in dtype for k in ["earthquake", "tornado", "collapse", "structur", "urban", "rubble"]):
        return float(cov.get("buildings", 0.0) or cov.get("rock", 0.0))
    if any(k in dtype for k in ["landslide", "debris", "avalanche"]):
        return float(cov.get("rock", 0.0))
    if any(k in dtype for k in ["hurricane", "cyclone", "typhoon", "storm"]):
        return round(float(max(cov.get("water", 0.0), cov.get("buildings", 0.0))), 1)
    return float(cov.get("fire", 0.0) or max(cov.get("water", 0.0), cov.get("buildings", 0.0), 0.0))


def _cache_get_response(cache_key: str) -> Optional[Dict[str, Any]]:
    cached = RESPONSE_CACHE.get(cache_key)
    if cached is not None:
        RESPONSE_CACHE.move_to_end(cache_key)
        img_id = cached.get("image_id")
        if img_id and img_id in SESSION_CACHE:
            SESSION_CACHE.move_to_end(img_id)
    return cached


def _cache_set_response(cache_key: str, result: Dict[str, Any]) -> None:
    RESPONSE_CACHE[cache_key] = result
    RESPONSE_CACHE.move_to_end(cache_key)
    while len(RESPONSE_CACHE) > MAX_CACHE_ENTRIES:
        RESPONSE_CACHE.popitem(last=False)


def _resolve_vlm_routing(
    engine_provider: Optional[str] = None,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None
) -> tuple[str, Optional[str], str]:
    provider = str(engine_provider or "").strip().lower()
    key = str(api_key or os.getenv("GEMINI_API_KEY") or GEMINI_API_KEY or "").strip() or None
    if key and provider not in {"local", "local-qwen", "qwen"}:
        eff_model = str(model_name or os.getenv("GEMINI_MODEL") or GEMINI_MODEL or "gemini-3.5-flash-lite").strip()
        return "gemini", key, eff_model
    return "local", None, str(model_name or "Qwen2-VL-2B-Instruct").strip()


def pil_to_base64(img: Image.Image, fmt: str = "JPEG") -> str:
    buffered = io.BytesIO()
    if fmt.upper() == "JPEG":
        img.convert("RGB").save(buffered, format="JPEG", quality=92)
    else:
        img.save(buffered, format=fmt)
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


def run_pipeline(
    norm_array: np.ndarray,
    metadata: Dict[str, Any],
    display_pil: Image.Image,
    mode: str = "earth",
    force_mode: bool = False,
    engine_provider: Optional[str] = None,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    image_id = str(uuid.uuid4())
    url_hints = metadata.get("url_hints")
    work_pil = _downscale_for_work(display_pil, max_side=768)

    # -------------------------------------------------------------------------
    # STEP 0: INSTANT CROSS-DOMAIN VALIDATION (<40ms)
    # Ensures Earth and Space are strictly separated and do not collide
    # -------------------------------------------------------------------------
    prob_earth, prob_space = segmenter.classify_domain(work_pil)
    logger.info(f"Domain Check: prob_earth={prob_earth:.3f}, prob_space={prob_space:.3f}")

    if not force_mode:
        if mode == "earth" and prob_space > 0.82:
            return {
                "domain_mismatch": True,
                "detected_mode": "space",
                "current_mode": "earth",
                "title": "Space Observation Image Detected",
                "message": "This image features a deep space astronomical scene (stars, galaxy, nebula, or celestial body) and belongs under Space Observatory."
            }
        elif mode == "space" and prob_earth > 0.82:
            return {
                "domain_mismatch": True,
                "detected_mode": "earth",
                "current_mode": "space",
                "title": "Earth Observation Satellite Image Detected",
                "message": "This image features an Earth observation satellite scene (land, coast, water, or city) and belongs under Earth Observation."
            }

    eff_provider, _, eff_model = _resolve_vlm_routing(engine_provider, api_key, model_name)
    dis_pred = None

    # -------------------------------------------------------------------------
    # STEP 1: GATHER VERIFIED LIVE INTERNET & MISSION KNOWLEDGE
    # When Gemini is active, skip the separate prescan VLM call and do 1 unified VLM pass.
    # -------------------------------------------------------------------------
    logger.info(f"[{mode.upper()}] Step 1: Gathering verified live intelligence & records...")
    web_res = {"sources": [], "compiled_context": ""}
    try:
        if mode == "earth":
            raw_loc = str(metadata.get("location_name") or "").strip()
            is_generic = _is_generic_location(raw_loc)
            loc_q = "" if is_generic else raw_loc
            ev_q = ""
            prescan: Dict[str, Any] = {}

            if eff_provider != "gemini" and (not loc_q or is_generic):
                prescan = vlm_engine.prescan_scene(
                    work_pil, mode="earth", metadata=metadata, url_hints=url_hints, dis_pred=None,
                    api_key=api_key, model_name=model_name, engine_provider=engine_provider
                )
                loc_q = str(prescan.get("location") or "").strip()
                ev_q = str(prescan.get("event") or "").strip()

            loc_is_generic = _is_generic_location(loc_q)
            if loc_q and not loc_is_generic:
                metadata["location_name"] = loc_q
                metadata["has_location"] = True
            if ev_q and not _is_generic_location(ev_q):
                metadata["prescan_event"] = ev_q
            prescan_sat = str(prescan.get("satellite") or "").strip()
            if prescan_sat and not _is_generic_location(prescan_sat):
                if not metadata.get("sensor_platform") or "pending" in str(metadata.get("sensor_platform", "")).lower():
                    metadata["sensor_platform"] = prescan_sat

            if eff_provider != "gemini":
                if loc_q and not loc_is_generic:
                    sq = prescan.get("search_query") or f"{loc_q} {ev_q} disaster satellite".strip()
                    web_res = enricher.enrich_earth_observation(loc_q, ev_q, sq, url_hints=url_hints, total_timeout=2.5)
                elif url_hints and (url_hints.get("official_title") or url_hints.get("url_keywords")):
                    hint_q = str(url_hints.get("official_title") or url_hints.get("url_keywords") or "").strip()
                    sq = f"{hint_q} satellite".strip()
                    web_res = enricher.enrich_earth_observation(hint_q, ev_q, sq, url_hints=url_hints, total_timeout=2.5)
                else:
                    web_res = {"sources": [], "compiled_context": ""}
        else:
            obj_q = str(metadata.get("location_name") or "").strip()
            if eff_provider != "gemini" and (not obj_q or _is_generic_location(obj_q)):
                prescan = vlm_engine.prescan_scene(
                    work_pil, mode="space", metadata=metadata, url_hints=url_hints, dis_pred=None,
                    api_key=api_key, model_name=model_name, engine_provider=engine_provider
                )
                obj_q = str(prescan.get("location") or prescan.get("object_name") or "").strip()
                if obj_q and not _is_generic_location(obj_q):
                    metadata["location_name"] = obj_q
                    metadata["has_location"] = True
                if prescan.get("telescope") and not _is_generic_location(str(prescan.get("telescope"))):
                    if not metadata.get("sensor_platform") or "pending" in str(metadata.get("sensor_platform", "")).lower():
                        metadata["sensor_platform"] = str(prescan["telescope"]).strip()
            elif not obj_q or _is_generic_location(obj_q):
                obj_q = str((url_hints or {}).get("official_title") or (url_hints or {}).get("url_keywords") or "").strip()
            if eff_provider != "gemini":
                sq = obj_q
                web_res = enricher.enrich_space_observation(obj_q, sq, url_hints=url_hints)
            else:
                web_res = {"sources": [], "compiled_context": ""}
    except Exception as e:
        logger.warning(f"Internet enrichment error: {e}")

    # -------------------------------------------------------------------------
    # STEP 2 & STEP 3: MULTIMODAL PERCEPTION + DOMAIN SEGMENTATION (CONCURRENT)
    # -------------------------------------------------------------------------
    clip_probs = None
    heatmap_pil = None
    heatmap_stats: Dict[str, Any] = {}
    space_detections: List[Dict[str, Any]] = []
    detections: List[Dict[str, Any]] = []
    vlm_elapsed = 0.0
    clip_elapsed = 0.0
    web_elapsed = 0.0

    def _run_unified_vlm() -> Dict[str, Any]:
        nonlocal vlm_elapsed
        t_v = time.perf_counter()
        res = vlm_engine.analyze_unified(
            pil_img=work_pil,
            mode=mode,
            metadata=metadata,
            url_hints=url_hints,
            web_context=web_res.get("compiled_context", ""),
            news_items=web_res.get("news_items", []),
            damage_items=web_res.get("damage_items", []),
            resolution_items=web_res.get("resolution_items", []),
            dis_pred=None,
            api_key=api_key,
            model_name=model_name,
            engine_provider=engine_provider
        )
        vlm_elapsed = round(time.perf_counter() - t_v, 3)
        return res

    if mode == "earth":
        logger.info(
            f"[{mode.upper()}] Step 2 & 3a: Running Vision Engine (provider={eff_provider}, model={eff_model}) + CLIP concurrently..."
        )

        def _run_clip_seg() -> np.ndarray:
            nonlocal clip_elapsed
            t_c = time.perf_counter()
            _, probs = segmenter.segment(
                work_pil,
                mode=mode,
                allowed_disaster_ids=[5, 6, 7],
                out_size=128
            )
            clip_elapsed = round(time.perf_counter() - t_c, 3)
            return probs

        with ThreadPoolExecutor(max_workers=2) as parallel_pool:
            vlm_future = parallel_pool.submit(_run_unified_vlm)
            clip_future = parallel_pool.submit(_run_clip_seg)
            report = vlm_future.result()
            clip_probs = clip_future.result()

        # Apply exact disaster class suppression using the VLM's verified disaster type
        allowed_disaster_ids = _derive_allowed_disaster_ids(report, dis_pred=None)
        allowed_set = set(allowed_disaster_ids)
        for d_id in (5, 6, 7):
            if d_id not in allowed_set:
                clip_probs[d_id] *= 0.05
    else:
        logger.info(
            f"[{mode.upper()}] Step 2 & 3a: Running Vision Engine (provider={eff_provider}, model={eff_model}) + SpaceObjectEngine concurrently..."
        )

        def _run_space_objects():
            nonlocal clip_elapsed
            t_s = time.perf_counter()
            res = SpaceObjectEngine.analyze_space_image(
                work_pil, scene_info=metadata, layer="all", alpha=0.55
            )
            clip_elapsed = round(time.perf_counter() - t_s, 3)
            return res

        with ThreadPoolExecutor(max_workers=2) as parallel_pool:
            vlm_future = parallel_pool.submit(_run_unified_vlm)
            space_future = parallel_pool.submit(_run_space_objects)
            report = vlm_future.result()
            heatmap_pil, heatmap_stats, space_detections = space_future.result()

    # Skip external RSS/Wikipedia enrichment when Gemini is active (single-call VLM handles all sections directly)
    try:
        if not web_res.get("sources") and eff_provider != "gemini":
            t_w = time.perf_counter()
            if mode == "earth":
                rep_loc = str(report.get("location") or "").strip()
                if rep_loc and not _is_generic_location(rep_loc):
                    rep_evt = str(report.get("disaster_type") or "").strip()
                    if rep_evt.lower() in {"none", "n/a", "null", "false"}:
                        rep_evt = ""
                    sq = f"{rep_loc} {rep_evt} satellite".strip()
                    web_res = enricher.enrich_earth_observation(
                        rep_loc, rep_evt, sq, url_hints=url_hints, total_timeout=2.5
                    )
                    if web_res.get("sources"):
                        vlm_engine.refresh_report_sections(
                            report,
                            news_items=web_res.get("news_items", []),
                            damage_items=web_res.get("damage_items", []),
                            resolution_items=web_res.get("resolution_items", [])
                        )
            else:
                rep_obj = str(report.get("object_name") or "").strip()
                if rep_obj and not _is_generic_location(rep_obj) and "deep space celestial object" not in rep_obj.lower():
                    web_res = enricher.enrich_space_observation(rep_obj, rep_obj, url_hints=url_hints)
            web_elapsed = round(time.perf_counter() - t_w, 3)
    except Exception as e:
        logger.warning(f"Post-analysis web enrichment error: {e}")

    # -------------------------------------------------------------------------
    # STEP 3b: DEDICATED DOMAIN COVERAGE & DENSITY HEATMAP
    # -------------------------------------------------------------------------
    if mode != "space":
        heatmap_pil, heatmap_stats = SurfaceCoverageHeatmapEngine.generate_heatmap(
            work_pil, layer="all", alpha=0.55, clip_probs=clip_probs
        )
        space_detections = []

    # -------------------------------------------------------------------------
    # STEP 4: PRECISE VISUAL GROUNDING (GEMINI BOXES FIRST, CLIP/CV FALLBACK ONLY IF NONE)
    # -------------------------------------------------------------------------
    clean_targets = _extract_grounding_targets(report)

    if mode == "space":
        # Render ONLY Gemini's returned boxes alongside SpaceObjectEngine detections (no CLIP/CV box fallback)
        vlm_boxes = report.get("grounding_boxes") or []
        detections = []
        if isinstance(vlm_boxes, list) and vlm_boxes:
            detections.extend(vlm_boxes[:3])
        detections.extend(space_detections)
    else:
        # Earth Observation: Render ONLY Gemini's returned boxes (zero OpenCV/CLIP/synthetic fallback)
        def _append_unique_detection(det_list: List[Dict[str, Any]], cand: Dict[str, Any]) -> None:
            cand_label = str(cand.get("label") or "").strip().lower()
            cb = cand.get("bbox_norm")
            if not cb or len(cb) != 4:
                return
            for ex in det_list:
                ex_label = str(ex.get("label") or "").strip().lower()
                if cand_label and ex_label and cand_label == ex_label:
                    return
                eb = ex.get("bbox_norm")
                if eb and len(eb) == 4:
                    ix1 = max(cb[0], eb[0])
                    iy1 = max(cb[1], eb[1])
                    ix2 = min(cb[2], eb[2])
                    iy2 = min(cb[3], eb[3])
                    if ix1 < ix2 and iy1 < iy2:
                        inter = float((ix2 - ix1) * (iy2 - iy1))
                        area_c = float(max(1, (cb[2] - cb[0]) * (cb[3] - cb[1])))
                        area_e = float(max(1, (eb[2] - eb[0]) * (eb[3] - eb[1])))
                        union = area_c + area_e - inter
                        if (inter / max(1.0, union)) > 0.45 or (inter / min(area_c, area_e)) > 0.70:
                            return
            det_list.append(cand)

        vlm_boxes = report.get("grounding_boxes") or []
        if isinstance(vlm_boxes, list) and vlm_boxes:
            for vb in vlm_boxes[:3]:
                _append_unique_detection(detections, vb)

    default_query = ", ".join(clean_targets[:3]) if clean_targets else ("celestial structures" if mode == "space" else "landforms and features")

    source_attr = (
        f"{report.get('capturing_satellite') or metadata.get('sensor_platform') or 'Planet Labs, PBC / Earth Observation'}"
        if mode == "earth" else "Deep Space Observatory"
    )
    grounded_pil, obb_boxes = render_oriented_bounding_boxes(
        work_pil,
        detections,
        outline_color=(255, 45, 45),
        mode=mode,
        source_attribution=source_attr
    )

    # Enrich metadata display fields
    enriched_meta = {k: v for k, v in metadata.items() if k not in ("url_hints", "prescan_event")}
    if mode == "earth":
        raw_meta_loc = metadata.get("location_name")
        fallback_loc = raw_meta_loc if not _is_generic_location(raw_meta_loc) else "Location Unverified (No GPS/Metadata)"
        enriched_meta["location_name"] = report.get("location") or fallback_loc
        enriched_meta["sensor_platform"] = report.get("capturing_satellite") or metadata.get("sensor_platform") or "Earth Observation Satellite"
    else:
        enriched_meta["location_name"] = report.get("object_name") or "Deep Space Region"
        enriched_meta["sensor_platform"] = report.get("capturing_device") or "Space Telescope / Observatory"
        enriched_meta["distance_from_earth"] = report.get("distance_from_earth") or "Astronomical Distance"

    engine_label = getattr(vlm_engine, "_last_engine_used", None) or "AeroCosmos Local Vision Engine"

    # Cache session (stores 768px work_pil aligned with clip_probs for fast heatmap/grounding)
    SESSION_CACHE[image_id] = {
        "mode": mode,
        "display_pil": work_pil,
        "metadata": enriched_meta,
        "report": report,
        "clip_probs": clip_probs,
        "heatmap_stats": heatmap_stats,
        "engine_provider": engine_provider,
        "model_name": model_name,
        "chat_history": []
    }
    SESSION_CACHE.move_to_end(image_id)
    while len(SESSION_CACHE) > MAX_CACHE_ENTRIES:
        SESSION_CACHE.popitem(last=False)

    elapsed = round(time.perf_counter() - t0, 2)
    logger.info(
        f"[{mode.upper()}] Pipeline completed in {elapsed}s "
        f"(vlm={vlm_elapsed:.2f}s, clip={clip_elapsed:.2f}s, web={web_elapsed:.2f}s) ({engine_label})"
    )

    disaster_pct = _compute_disaster_percentage(mode, report, heatmap_stats)

    return {
        "image_id": image_id,
        "mode": mode,
        "domain_mismatch": False,
        "engine_used": engine_label,
        "metadata": enriched_meta,
        "headline": report.get("headline", ""),
        "caption": report.get("editorial_story", ""),
        "editorial_story": report.get("editorial_story", ""),
        "real_world_context": report.get("real_world_context") or report.get("discovery_history", ""),
        "news_findings": report.get("news_findings") if mode == "earth" else None,
        "damage_impact": report.get("damage_impact") if mode == "earth" else None,
        "remediation_resolution": report.get("remediation_resolution") if mode == "earth" else None,
        "report": report,
        "web_sources": web_res.get("sources", []),
        "summary": {
            "disaster_percentage": disaster_pct,
            "is_disaster": bool(report.get("is_disaster", False)),
            "event_title": report.get("location") if mode == "earth" else report.get("object_name", "")
        },
        "heatmap": heatmap_stats,
        "rock_geology": heatmap_stats.get("rock_geology", {}),
        "coverages": heatmap_stats.get("coverages", {}),
        "default_grounding": {
            "query": default_query,
            "boxes_count": len(obb_boxes),
            "boxes": obb_boxes
        },
        "images": {
            "original_base64": f"data:image/jpeg;base64,{pil_to_base64(display_pil, 'JPEG')}",
            "heatmap_base64": f"data:image/jpeg;base64,{pil_to_base64(heatmap_pil, 'JPEG')}",
            "grounded_base64": f"data:image/jpeg;base64,{pil_to_base64(grounded_pil, 'JPEG')}"
        }
    }


@app.on_event("startup")
async def startup_event():
    RESPONSE_CACHE.clear()
    SESSION_CACHE.clear()
    logger.info("Initializing Multimodal Vision and Knowledge Engines (caches cleared)...")
    gemini_key = (os.getenv("GEMINI_API_KEY") or GEMINI_API_KEY).strip()
    if gemini_key:
        active_gemini_model = (os.getenv("GEMINI_MODEL") or GEMINI_MODEL or "gemini-3.5-flash-lite").strip()
        vlm_engine.ensure_gemini_client(gemini_key)
        logger.info(f"GEMINI_API_KEY configured (model={active_gemini_model}); Gemini client pre-warmed, local Qwen2-VL-2B skipped.")
    else:
        vlm_engine.ensure_loaded()
    segmenter._ensure_loaded()
    logger.info("AeroCosmos intelligence services ready.")


@app.get("/", response_class=HTMLResponse)
async def serve_index(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.get("/api/ping")
async def ping():
    return {"status": "ok", "service": "AeroCosmos Vision Intelligence"}


@app.get("/api/engine-config")
async def get_engine_config():
    eff_provider, _, eff_model = _resolve_vlm_routing()
    if eff_provider == "gemini":
        return JSONResponse(content={
            "status": "success",
            "engine_name": "Google Gemini Vision Engine",
            "model": eff_model,
            "is_local": False
        })
    return JSONResponse(content={
        "status": "success",
        "engine_name": "AeroCosmos Local Vision Engine",
        "model": "Qwen2-VL-2B-Instruct",
        "is_local": True
    })


@app.post("/api/analyze-file")
async def analyze_file(
    file: UploadFile = File(...),
    mode: str = Form("earth"),
    force_mode: bool = Form(False),
    engine_provider: Optional[str] = Form(None),
    api_key: Optional[str] = Form(None),
    model_name: Optional[str] = Form(None)
):
    try:
        contents = await file.read()
        img_hash = hashlib.sha256(contents).hexdigest()
        eff_provider, _, eff_model = _resolve_vlm_routing(engine_provider, api_key, model_name)
        cache_key = f"{img_hash}:{mode}:{int(bool(force_mode))}:{eff_provider}:{eff_model}"
        cached = _cache_get_response(cache_key)
        if cached is not None:
            logger.info(f"[CACHE HIT] Returning cached analysis for {cache_key[:16]}...")
            return JSONResponse(content={"status": "success", "data": cached})

        norm_array, metadata, display_pil = await asyncio.to_thread(
            converter.load_from_bytes, contents, file.filename or "upload.jpg"
        )
        results = await asyncio.to_thread(
            run_pipeline,
            norm_array, metadata, display_pil,
            mode=mode, force_mode=force_mode,
            engine_provider=engine_provider, api_key=api_key, model_name=model_name
        )
        _cache_set_response(cache_key, results)
        return JSONResponse(content={"status": "success", "data": results})
    except RuntimeError as e:
        logger.error(f"File analysis Gemini/vision error: {e}")
        raise HTTPException(status_code=502, detail=str(e))
    except Exception as e:
        logger.exception("File analysis error")
        raise HTTPException(status_code=400, detail=f"Failed to process image: {str(e)}")


class URLRequest(BaseModel):
    url: str
    mode: str = "earth"
    force_mode: bool = False
    engine_provider: Optional[str] = None
    api_key: Optional[str] = None
    model_name: Optional[str] = None


@app.post("/api/analyze-url")
async def analyze_url(req: URLRequest):
    try:
        url_hash = hashlib.sha256(req.url.encode("utf-8")).hexdigest()
        eff_provider, _, eff_model = _resolve_vlm_routing(req.engine_provider, req.api_key, req.model_name)
        cache_key = f"url:{url_hash}:{req.mode}:{int(bool(req.force_mode))}:{eff_provider}:{eff_model}"
        cached = _cache_get_response(cache_key)
        if cached is not None:
            logger.info(f"[CACHE HIT] Returning cached URL analysis for {cache_key[:20]}...")
            return JSONResponse(content={"status": "success", "data": cached})

        norm_array, metadata, display_pil = await asyncio.to_thread(converter.load_from_url, req.url)
        results = await asyncio.to_thread(
            run_pipeline,
            norm_array, metadata, display_pil,
            mode=req.mode, force_mode=req.force_mode,
            engine_provider=req.engine_provider, api_key=req.api_key, model_name=req.model_name
        )
        _cache_set_response(cache_key, results)
        return JSONResponse(content={"status": "success", "data": results})
    except RuntimeError as e:
        logger.error(f"URL analysis Gemini/vision error: {e}")
        raise HTTPException(status_code=502, detail=str(e))
    except Exception as e:
        logger.exception("URL analysis error")
        raise HTTPException(status_code=400, detail=f"Failed to fetch or process URL: {str(e)}")


class SampleRequest(BaseModel):
    sample_id: str
    mode: str = "earth"
    force_mode: bool = False
    engine_provider: Optional[str] = None
    api_key: Optional[str] = None
    model_name: Optional[str] = None


@app.post("/api/analyze-sample")
async def analyze_sample(req: SampleRequest):
    sample_map = {
        "doha": ("doha_pearl.jpg", "Superview Neo-1 0.3m satellite view of The Pearl-Qatar in Doha City"),
        "namib": ("namib_kuiseb.jpg", "Landsat 8 observation of Where the Dunes End, Namib Sand Sea and Kuiseb River Namibia"),
        "flood": ("real_earth_flood.jpg", "NASA Earth Observatory satellite image of Flooding Along Parana River"),
        "wildfire": ("real_earth_wildfire.jpg", "NASA satellite view of California Rim Fire wildfire August 2013"),
        "hurricane": ("real_earth_hurricane.jpg", "NASA STS-65 Earth observation of Hurricane Emilia in Eastern Pacific"),
        "city": ("real_earth_city.jpg", "NASA satellite view of Nile River Delta and Cairo City Lights"),
        "nebula": ("real_space_pillars.jpg", "NASA WISE space telescope observation of the Eagle Nebula M16"),
        "galaxy": ("real_space_andromeda.jpg", "Hubble Space Telescope panoramic view of the Andromeda Galaxy M31"),
        "jupiter": ("real_space_jupiter.jpg", "Hubble Space Telescope view of Jupiter and Vivid Auroras"),
        "moon": ("real_space_crater.jpg", "NASA spacecraft view of Earth's Moon surface and impact craters")
    }
    entry = sample_map.get(req.sample_id)
    if not entry:
        raise HTTPException(status_code=404, detail="Sample ID not found")

    filename, hint_title = entry
    sample_path = STATIC_DIR / "samples" / filename
    if not sample_path.exists():
        raise HTTPException(status_code=404, detail=f"Sample file {filename} missing on disk")

    with open(sample_path, "rb") as f:
        bytes_data = f.read()

    img_hash = hashlib.sha256(bytes_data).hexdigest()
    eff_provider, _, eff_model = _resolve_vlm_routing(req.engine_provider, req.api_key, req.model_name)
    cache_key = f"{img_hash}:{req.mode}:{int(bool(req.force_mode))}:{req.sample_id}:{eff_provider}:{eff_model}"
    cached = _cache_get_response(cache_key)
    if cached is not None:
        logger.info(f"[CACHE HIT] Returning cached sample '{req.sample_id}' analysis...")
        return JSONResponse(content={"status": "success", "data": cached})

    url_hints = {"official_title": hint_title, "filename_hint": hint_title}
    try:
        norm_array, metadata, display_pil = await asyncio.to_thread(
            converter.load_from_bytes, bytes_data, filename, url_hints=url_hints
        )
        results = await asyncio.to_thread(
            run_pipeline,
            norm_array, metadata, display_pil,
            mode=req.mode, force_mode=req.force_mode,
            engine_provider=req.engine_provider, api_key=req.api_key, model_name=req.model_name
        )
        _cache_set_response(cache_key, results)
        return JSONResponse(content={"status": "success", "data": results})
    except RuntimeError as e:
        logger.error(f"Sample analysis Gemini/vision error: {e}")
        raise HTTPException(status_code=502, detail=str(e))


class HeatmapRequest(BaseModel):
    image_id: str
    layer: str = "all"
    alpha: float = 0.55


@app.post("/api/heatmap")
async def heatmap_api(req: HeatmapRequest):
    cached = SESSION_CACHE.get(req.image_id)
    if not cached:
        raise HTTPException(status_code=404, detail="Image session expired. Please re-analyze the image.")

    mode = cached.get("mode", "earth")
    if mode == "space":
        heat_pil, stats, _ = SpaceObjectEngine.analyze_space_image(
            cached["display_pil"],
            scene_info=cached.get("report", {}),
            layer=req.layer,
            alpha=req.alpha
        )
    else:
        clip_probs = cached.get("clip_probs")
        heat_pil, stats = SurfaceCoverageHeatmapEngine.generate_heatmap(
            cached["display_pil"],
            layer=req.layer,
            alpha=req.alpha,
            clip_probs=clip_probs
        )

    return JSONResponse(content={
        "status": "success",
        "layer": req.layer,
        "alpha": req.alpha,
        "stats": stats,
        "image_base64": f"data:image/jpeg;base64,{pil_to_base64(heat_pil, 'JPEG')}"
    })


class VQARequest(BaseModel):
    image_id: str
    question: str
    api_key: Optional[str] = None
    engine_provider: Optional[str] = None
    model_name: Optional[str] = None


@app.post("/api/vqa")
async def vqa_api(req: VQARequest):
    cached = SESSION_CACHE.get(req.image_id)
    if not cached:
        raise HTTPException(status_code=404, detail="Image session expired. Please re-analyze the image.")

    question = str(req.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    cached_mode = cached.get("mode", "earth")
    domain_text = "satellite Earth observation" if cached_mode == "earth" else "astronomical space observatory"
    rep = cached.get("report") or {}
    heat_cov = (cached.get("heatmap_stats") or {}).get("coverages") or {}
    cov_summary = ", ".join(f"{k}: {v}%" for k, v in list(heat_cov.items())[:8]) or "N/A"

    if cached_mode == "space":
        report_context = {
            "object_name": rep.get("object_name"),
            "object_type": rep.get("object_type"),
            "capturing_device": rep.get("capturing_device"),
            "distance_from_earth": rep.get("distance_from_earth"),
            "headline": rep.get("headline"),
            "key_findings": (rep.get("key_findings") or [])[:4],
            "discovery_history": rep.get("discovery_history"),
            "editorial_story": rep.get("editorial_story"),
            "spectral_and_object_coverage": cov_summary,
        }
    else:
        report_context = {
            "location": rep.get("location"),
            "capturing_satellite": rep.get("capturing_satellite"),
            "headline": rep.get("headline"),
            "is_disaster": rep.get("is_disaster"),
            "disaster_type": rep.get("disaster_type"),
            "key_findings": (rep.get("key_findings") or [])[:4],
            "real_world_context": rep.get("real_world_context"),
            "news_summary": rep.get("news_summary"),
            "damage_summary": rep.get("damage_summary"),
            "actions_taken": rep.get("actions_taken"),
            "actions_needed": rep.get("actions_needed"),
            "editorial_story": rep.get("editorial_story"),
            "surface_coverage": cov_summary,
        }

    # Drop null/empty keys so the prompt stays crisp and focused
    clean_context = {k: v for k, v in report_context.items() if v not in (None, "", [])}
    prompt = (
        f"You are a knowledgeable, conversational scientific analyst helping a user understand this {domain_text} image.\n"
        f"Identified Scene & Event Context:\n{json.dumps(clean_context, ensure_ascii=False)}\n\n"
        f"User Question: {question}\n\n"
        "Instructions:\n"
        "- Directly and specifically answer the user's exact question in a natural conversational tone.\n"
        "- Use BOTH what is visible in the image AND your real-world geographic, historical, disaster, or astronomical knowledge about the identified event, location, or celestial object.\n"
        "- NEVER just repeat or paraphrase the generic visual terrain/landscape description unless the user explicitly asks to describe what the terrain looks like.\n"
        "- If the user asks what actually happened, focus directly on the event itself, what caused it, the timeline/scale/impact, and the real-world emergency response."
    )
    try:
        answer = await asyncio.to_thread(
            vlm_engine._generate,
            cached["display_pil"],
            prompt,
            max_new_tokens=350,
            api_key=req.api_key or os.getenv("GEMINI_API_KEY"),
            model_name=req.model_name or cached.get("model_name") or os.getenv("GEMINI_MODEL"),
            engine_provider=req.engine_provider or cached.get("engine_provider"),
            response_mime_type=None,
        )
    except RuntimeError as e:
        logger.error(f"VQA Gemini/vision error: {e}")
        raise HTTPException(status_code=502, detail=str(e))
    cached["chat_history"].append({"q": question, "a": answer})

    return JSONResponse(content={
        "status": "success",
        "question": question,
        "answer": answer
    })


if __name__ == "__main__":
    import uvicorn
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    uvicorn.run("app.main:app", host="0.0.0.0", port=port, reload=False)
