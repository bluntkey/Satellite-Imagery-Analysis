import os
import re
import json
import time
import logging
from typing import Dict, Any, List, Optional
import torch
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

logger = logging.getLogger("VLMEngine")
_UNSET = object()


class MultimodalVLMEngine:
    """
    Multimodal Vision-Language Engine powered by Qwen2-VL-2B-Instruct.
    Provides accurate visual understanding, NASA Earth Observatory-style editorial reporting,
    precise open-vocabulary grounding (OBB), and unconstrained VQA.
    """

    def __init__(self, model_id: str = "Qwen/Qwen2-VL-2B-Instruct"):
        self.model_id = model_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = None
        self.model = None
        self._last_vlm_latency: float = 0.0
        self._gemini_clients: Dict[str, Any] = {}
        self._last_engine_used: str = "AeroCosmos Local Vision Engine"

    @staticmethod
    def _is_generic_location(loc: Optional[str]) -> bool:
        """Returns True if location string is empty or a generic/placeholder value."""
        val = str(loc or "").strip().lower()
        if not val:
            return True
        generic_tokens = [
            "pending", "unknown", "earth observation", "geospatial",
            "scene", "none", "n/a", "unidentified", "undefined",
            "not embedded", "geographic coordinates", "unverified"
        ]
        return any(tok in val for tok in generic_tokens)

    def ensure_loaded(self):
        if self.model is None:
            logger.info(f"Loading Multimodal Vision-Language Model ({self.model_id})...")
            self.processor = AutoProcessor.from_pretrained(
                self.model_id,
                min_pixels=128 * 28 * 28,
                max_pixels=256 * 28 * 28
            )
            dtype = torch.float16 if self.device == "cuda" else torch.float32
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_id,
                torch_dtype=dtype,
                device_map=self.device
            )
            self.model.eval()
            logger.info("Multimodal Vision-Language Model ready.")

    @staticmethod
    def _prepare_image(pil_img: Image.Image, max_side: int = 512) -> Image.Image:
        img = pil_img.convert("RGB")
        w, h = img.size
        if max(w, h) > max_side:
            scale = max_side / float(max(w, h))
            img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
        return img

    def ensure_gemini_client(self, api_key: str):
        """Imports google-genai SDK and caches a reusable client for the API key."""
        from google import genai
        client = self._gemini_clients.get(api_key)
        if client is None:
            client = genai.Client(api_key=api_key)
            self._gemini_clients[api_key] = client
        return client

    @staticmethod
    def _is_transient_gemini_error(exc: Exception) -> bool:
        """Returns True only for transient 503/429/UNAVAILABLE/RESOURCE_EXHAUSTED errors."""
        code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        if code in {400, 401, 403}:
            return False
        msg = str(exc).upper()
        if re.search(r"\b(400|401|403)\b", msg) or any(
            tok in msg for tok in ("INVALID_ARGUMENT", "PERMISSION_DENIED", "UNAUTHENTICATED", "API_KEY_INVALID")
        ):
            return False
        if code in {429, 503}:
            return True
        return bool(re.search(r"\b(429|503)\b", msg)) or ("UNAVAILABLE" in msg) or ("RESOURCE_EXHAUSTED" in msg)

    def _generate_gemini(
        self,
        pil_img: Image.Image,
        prompt: str,
        api_key: str,
        model_name: Optional[str] = None,
        max_new_tokens: int = 380,
        response_mime_type: Optional[str] = None
    ) -> str:
        """Executes multimodal inference via google-genai with 1.0s transient retry and Gemini model fallback."""
        from google.genai import types

        t0 = time.perf_counter()
        primary_model = (model_name or os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
        fallback_model = "gemini-3.5-flash-lite" if primary_model == "gemini-3.5-flash" else "gemini-3.5-flash"
        img = self._prepare_image(pil_img, max_side=640)

        client = self.ensure_gemini_client(api_key)

        cfg_kwargs: Dict[str, Any] = {
            "max_output_tokens": max(int(max_new_tokens), 2048),
            "temperature": 0.1
        }
        if response_mime_type:
            cfg_kwargs["response_mime_type"] = response_mime_type
        gen_cfg = types.GenerateContentConfig(**cfg_kwargs)

        def _invoke(target_model: str) -> str:
            response = client.models.generate_content(
                model=target_model,
                contents=[img, prompt],
                config=gen_cfg
            )
            text = (getattr(response, "text", None) or "").strip()
            if not text:
                raise RuntimeError("Empty response returned by Gemini API")
            return text

        attempts = [
            (primary_model, 1.0),    # First try: retry primary after 1.0s on 503/429
            (primary_model, 0.0),    # Second try: fall back to secondary Gemini model on 503/429
            (fallback_model, None),  # Third try: fallback model (no further fallback)
        ]

        text = ""
        used_model = primary_model
        for model_cand, retry_delay in attempts:
            try:
                text = _invoke(model_cand)
                used_model = model_cand
                break
            except Exception as exc:
                if retry_delay is None or not self._is_transient_gemini_error(exc):
                    raise
                logger.warning(f"Transient Gemini error on {model_cand}: {exc}. Retrying/falling back...")
                if retry_delay > 0.0:
                    time.sleep(retry_delay)

        self._last_vlm_latency = time.perf_counter() - t0
        self._last_engine_used = f"Google Gemini Vision Engine ({used_model})"
        return text

    def _generate(
        self,
        pil_img: Image.Image,
        prompt: str,
        max_new_tokens: int = 220,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        engine_provider: Optional[str] = None,
        response_mime_type: Optional[str] = None
    ) -> str:
        resolved_provider = str(engine_provider or "").strip().lower()
        resolved_key = str(api_key or os.getenv("GEMINI_API_KEY") or "").strip()
        allow_local_fallback = os.getenv("ALLOW_LOCAL_FALLBACK", "false").strip().lower() in {"1", "true", "yes", "on"}

        # Route to Gemini API when a key is available and local mode wasn't explicitly forced
        if resolved_key and resolved_provider not in {"local", "local-qwen", "qwen"}:
            target_model = (model_name or os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
            try:
                return self._generate_gemini(
                    pil_img=pil_img,
                    prompt=prompt,
                    api_key=resolved_key,
                    model_name=target_model,
                    max_new_tokens=max_new_tokens,
                    response_mime_type=response_mime_type
                )
            except Exception as exc:
                logger.error(
                    f"Gemini API inference failed (model={target_model}): {type(exc).__name__}: {exc}",
                    exc_info=True
                )
                if not allow_local_fallback:
                    raise RuntimeError(f"Gemini API call failed ({target_model}): {exc}") from exc
                logger.warning("ALLOW_LOCAL_FALLBACK=true; falling back to local Qwen2-VL-2B model.")

        t0 = time.perf_counter()
        self.ensure_loaded()
        img = self._prepare_image(pil_img)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": prompt}
                ]
            }
        ]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(
            text=[text],
            images=[img],
            padding=True,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                repetition_penalty=1.12
            )

        trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
        output_text = self.processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        self._last_vlm_latency = time.perf_counter() - t0
        self._last_engine_used = "AeroCosmos Local Vision Engine"
        return output_text.strip()

    @staticmethod
    def _clean_findings(findings: Any) -> List[str]:
        """Deduplicates and filters key_findings so repetitive or generic lines never appear."""
        if not isinstance(findings, list):
            return []
        cleaned = []
        seen_norm = set()
        seen_prefixes = set()
        for item in findings:
            txt = str(item).strip()
            if len(txt) < 10:
                continue
            norm = re.sub(r"[^a-z0-9 ]", "", txt.lower()).strip()
            prefix = " ".join(norm.split()[:6])
            if norm in seen_norm or prefix in seen_prefixes:
                continue
            if "tectonic plates" in norm or "polar deserts retaining more water" in norm:
                continue
            seen_norm.add(norm)
            seen_prefixes.add(prefix)
            cleaned.append(txt)
            if len(cleaned) >= 4:
                break
        return cleaned

    @staticmethod
    def _extract_json(text: str) -> Dict[str, Any]:
        """Robustly parses JSON object from model output, salvaging fields if needed."""
        cleaned = re.sub(r"```(?:json)?", "", text).replace("```", "").strip()
        try:
            loaded = json.loads(cleaned)
            if isinstance(loaded, list) and loaded and isinstance(loaded[0], dict):
                return loaded[0]
            if isinstance(loaded, dict):
                return loaded
        except Exception:
            match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
            if match:
                try:
                    loaded = json.loads(match.group(0))
                    if isinstance(loaded, dict):
                        return loaded
                except Exception:
                    pass

        salvaged: Dict[str, Any] = {}
        for m in re.finditer(r'"([a-zA-Z0-9_]+)"\s*:\s*"((?:[^"\\]|\\.)*)"', cleaned):
            key, val = m.group(1), m.group(2)
            salvaged[key] = val.replace('\\"', '"').replace("\\n", " ").strip()

        arr_match = re.search(r'"key_findings"\s*:\s*\[([^\]]*)', cleaned, flags=re.DOTALL)
        if arr_match:
            items = re.findall(r'"((?:[^"\\]|\\.)*)"', arr_match.group(1))
            if items:
                salvaged["key_findings"] = items

        bool_match = re.search(r'"is_disaster"\s*:\s*(true|false)', cleaned, flags=re.IGNORECASE)
        if bool_match:
            salvaged["is_disaster"] = bool_match.group(1).lower() == "true"

        box_items = []
        for bm in re.finditer(
            r'"label"\s*:\s*"([^"]+)"[^{}]*?"(?:box_2d|bbox_norm)"\s*:\s*\[([^\]]+)\]',
            cleaned,
            flags=re.DOTALL,
        ):
            try:
                coords = [int(float(x.strip())) for x in bm.group(2).split(",")[:4]]
                if len(coords) == 4:
                    box_items.append({"label": bm.group(1).strip(), "box_2d": coords})
            except Exception:
                continue
        if box_items:
            salvaged["boxes"] = box_items[:3]

        return salvaged

    # =========================================================================
    # FAST PRE-SCAN: RAPID VISUAL OCR, HAZARD & QUERY IDENTIFICATION
    # =========================================================================
    def prescan_scene(
        self,
        pil_img: Image.Image,
        mode: str,
        metadata: Dict[str, Any],
        url_hints: Optional[Dict[str, Any]] = None,
        dis_pred: Any = _UNSET,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        engine_provider: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Visual pre-scan to read visible text, OCR clues, hazard signals, and geographic locations
        to enable precise live internet knowledge grounding (Google News, Wikipedia, NASA Library).
        """
        hint_lines = []
        loc_hint = metadata.get("location_name") or ""
        if loc_hint and not self._is_generic_location(loc_hint):
            hint_lines.append(f"Location Hint: {loc_hint}")
        if metadata.get("sensor_platform") and "pending" not in str(metadata["sensor_platform"]).lower():
            hint_lines.append(f"Sensor: {metadata['sensor_platform']}")
        if url_hints:
            if url_hints.get("official_title"):
                hint_lines.append(f"Title: {url_hints['official_title']}")
            if url_hints.get("detected_satellite"):
                hint_lines.append(f"Platform: {url_hints['detected_satellite']}")
        hints_str = "; ".join(hint_lines) if hint_lines else "None"

        if mode == "earth":
            disaster_signal = ""
            dis_pred_val: Optional[Dict[str, Any]] = dis_pred if (dis_pred is not _UNSET and isinstance(dis_pred, dict)) else None
            if dis_pred_val and dis_pred_val.get("is_disaster"):
                cat = dis_pred_val["category"].replace("_", " ").title()
                disaster_signal = f"Advisory Disaster Signal: Possible {cat} (Severity {dis_pred_val['severity_index']}/10.0).\n"

            prompt = (
                f"Clues: {hints_str}\n{disaster_signal}"
                "Examine this Earth satellite image carefully.\n"
                "1. Transcribe/read ANY visible text, place names, watermarks, agency labels, or captions (e.g. Nepal, Tibet, Lende Khola, BBC, DigitalGlobe, Planet Labs, Maxar, Sentinel, Landsat).\n"
                "2. Identify the specific geographic location ONLY if readable from visible text/watermarks or unmistakable landmarks; otherwise return \"\". Also identify the visible event or disaster.\n"
                "Output valid JSON ONLY:\n"
                '{"location": "Visible geographic place or empty string", "event": "Specific disaster or event name", "satellite": "Sensor/satellite", "search_query": "3-5 word targeted search query"}'
            )
            raw = self._generate(
                pil_img, prompt, max_new_tokens=75,
                api_key=api_key, model_name=model_name, engine_provider=engine_provider,
                response_mime_type="application/json"
            )
            parsed = self._extract_json(raw)
            if dis_pred_val and dis_pred_val.get("is_disaster"):
                if not parsed.get("event"):
                    parsed["event"] = dis_pred_val["category"].replace("_", " ").title()
                parsed["is_disaster"] = True
                parsed["disaster_type"] = dis_pred_val["category"].replace("_", " ").title()
            return parsed
        else:
            prompt = (
                f"Clues: {hints_str}\n"
                "Ignore any UI borders, web app controls, or text badge overlays on the image. Focus purely on the underlying deep space astronomical scene.\n"
                "Distinguish carefully: (1) Nebulae / interstellar gas and dust clouds (e.g. Lagoon Nebula M8, Eagle Nebula M16, Orion Nebula M42, Carina Nebula), (2) Galaxies & spiral arms (e.g. Andromeda M31), (3) Isolated planetary disks (Jupiter, Saturn, Mars - only when a distinct spherical disk surrounded by black space is visible; if glowing gas and dust clouds fill the frame, it is a NEBULA, NOT a planet or Great Red Spot), (4) Lunar cratered terrain.\n"
                "Identify: official celestial object name, category, and capturing space telescope.\n"
                "Output valid JSON ONLY:\n"
                '{"object_name": "...", "category": "...", "telescope": "...", "search_query": "..."}'
            )
            raw = self._generate(
                pil_img, prompt, max_new_tokens=80,
                api_key=api_key, model_name=model_name, engine_provider=engine_provider,
                response_mime_type="application/json"
            )
            return self._extract_json(raw)

    @staticmethod
    def _build_links_html(items: Optional[List[Dict[str, str]]], max_links: int = 2) -> str:
        """Builds clean, clickable outsourcing reference links."""
        if not items:
            return ""
        links = []
        seen = set()
        for it in items:
            if not isinstance(it, dict):
                continue
            url = str(it.get("url", "")).strip()
            title = str(it.get("title") or it.get("source") or "External Report").strip()
            if not url.startswith("http") or url in seen:
                continue
            seen.add(url)
            clean_title = re.sub(r"\s+", " ", title)[:48].strip()
            links.append(f'<a href="{url}" target="_blank" rel="noopener noreferrer" class="underline hover:opacity-80 font-medium inline-flex items-center gap-1">{clean_title} <i class="fa-solid fa-arrow-up-right-from-square text-[10px]"></i></a>')
            if len(links) >= max_links:
                break
        return " &bull; ".join(links)

    @classmethod
    def _format_news_section(cls, summary: Optional[str], items: Optional[List[Dict[str, str]]], is_disaster: bool = True) -> Optional[str]:
        """Formats the News & Journalistic Findings section with outsourced citations."""
        if not is_disaster:
            return None
        text = str(summary or "").strip()
        if not text or len(text) < 15 or "null" in text.lower() or "none" in text.lower():
            if items:
                for it in items:
                    snip = str(it.get("snippet", "")).strip()
                    if len(snip) > 20:
                        text = snip
                        break
        if not text or len(text) < 15:
            return None
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 10]
        summary_clean = " ".join(sentences[:3]) if sentences else text[:500]
        links_html = cls._build_links_html(items, max_links=2)
        if links_html:
            return f"{summary_clean}\n<div class='mt-1.5 text-[11px] font-mono flex flex-wrap gap-2'>{links_html}</div>"
        return summary_clean

    @classmethod
    def _format_damage_section(cls, summary: Optional[str], items: Optional[List[Dict[str, str]]], is_disaster: bool = True) -> Optional[str]:
        """Formats the Damage & Impact Assessment section with verified figures and citations."""
        if not is_disaster:
            return None
        text = str(summary or "").strip()
        if not text or len(text) < 15 or "null" in text.lower() or "none" in text.lower():
            if items:
                for it in items:
                    snip = str(it.get("snippet", "")).strip()
                    if len(snip) > 20:
                        text = snip
                        break
        if not text or len(text) < 15:
            return None
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 10]
        summary_clean = " ".join(sentences[:3]) if sentences else text[:500]
        links_html = cls._build_links_html(items, max_links=2)
        if links_html:
            return f"{summary_clean}\n<div class='mt-1.5 text-[11px] font-mono flex flex-wrap gap-2'>{links_html}</div>"
        return summary_clean

    @classmethod
    def _format_resolution_section(
        cls,
        actions_taken: Optional[str],
        actions_needed: Optional[str],
        items: Optional[List[Dict[str, str]]],
        is_disaster: bool = True
    ) -> Optional[str]:
        """Formats Incident Resolution & Response Actions with Actions Taken and Actions Needed by Government."""
        if not is_disaster:
            return None
        taken_txt = str(actions_taken or "").strip()
        needed_txt = str(actions_needed or "").strip()

        if not taken_txt or len(taken_txt) < 12 or "null" in taken_txt.lower():
            if items:
                taken_txt = str(items[0].get("snippet", "")).strip()
            if not taken_txt or len(taken_txt) < 12:
                taken_txt = "Emergency rescue teams mobilized, temporary evacuation shelters established, and initial humanitarian aid packages distributed to impacted populations."

        if not needed_txt or len(needed_txt) < 12 or "null" in needed_txt.lower():
            needed_txt = "Government authorities must enforce resilient infrastructure standards, implement automated early warning telemetry, and establish hazard zoning restrictions."

        taken_clean = " ".join([s.strip() for s in re.split(r"(?<=[.!?])\s+", taken_txt) if len(s.strip()) > 10][:3]) or taken_txt[:500]
        needed_clean = " ".join([s.strip() for s in re.split(r"(?<=[.!?])\s+", needed_txt) if len(s.strip()) > 10][:3]) or needed_txt[:500]

        links_html = cls._build_links_html(items, max_links=2)
        html = (
            f"<div class='space-y-1.5'>"
            f"<div><span class='font-bold text-[11px] uppercase tracking-wide opacity-90'><i class='fa-solid fa-person-military-pointing mr-1 text-emerald-600'></i> Actions Taken:</span> <span>{taken_clean}</span></div>"
            f"<div><span class='font-bold text-[11px] uppercase tracking-wide opacity-90'><i class='fa-solid fa-landmark-flag mr-1 text-blue-600'></i> Government Actions Needed:</span> <span>{needed_clean}</span></div>"
            f"</div>"
        )
        if links_html:
            html += f"\n<div class='mt-2 text-[11px] font-mono flex flex-wrap gap-2'>{links_html}</div>"
        return html

    @staticmethod
    def _parse_returned_boxes(raw_boxes: Any) -> List[Dict[str, Any]]:
        """
        Converts Gemini/VLM returned boxes (`box_2d: [ymin, xmin, ymax, xmax]` or
        `bbox_norm: [xmin, ymin, xmax, ymax]`) normalized 0.0-1.0 or 0-1000 into obb_renderer detections.
        """
        if not isinstance(raw_boxes, list):
            return []
        normalized: List[Dict[str, Any]] = []
        seen_labels = set()
        for item in raw_boxes[:3]:
            if not isinstance(item, dict):
                continue
            label = str(item.get("label") or item.get("name") or "Key Feature").strip()[:40] or "Key Feature"
            if "box_2d" in item and isinstance(item["box_2d"], (list, tuple)) and len(item["box_2d"]) == 4:
                raw_coords, order = item["box_2d"], "yx"
            elif "bbox_norm" in item and isinstance(item["bbox_norm"], (list, tuple)) and len(item["bbox_norm"]) == 4:
                raw_coords, order = item["bbox_norm"], "xy"
            else:
                continue

            try:
                vals = [float(v) for v in raw_coords]
            except Exception:
                continue
            if vals and max(abs(v) for v in vals) <= 1.0:
                vals = [v * 1000.0 for v in vals]

            scaled = [max(0, min(1000, int(round(v)))) for v in vals]
            if order == "yx":
                ymin, xmin, ymax, xmax = scaled
            else:
                xmin, ymin, xmax, ymax = scaled

            if xmax <= xmin:
                xmin, xmax = min(xmin, xmax), max(xmin, xmax)
            if ymax <= ymin:
                ymin, ymax = min(ymin, ymax), max(ymin, ymax)
            if (xmax - xmin) < 12 or (ymax - ymin) < 12:
                continue
            lbl_key = label.lower()
            if lbl_key in seen_labels:
                continue
            seen_labels.add(lbl_key)
            normalized.append({
                "label": label,
                "bbox_norm": [xmin, ymin, xmax, ymax],
                "source": "vlm"
            })
        return normalized

    @classmethod
    def refresh_report_sections(
        cls,
        report: Dict[str, Any],
        news_items: Optional[List[Dict[str, str]]] = None,
        damage_items: Optional[List[Dict[str, str]]] = None,
        resolution_items: Optional[List[Dict[str, str]]] = None
    ) -> Dict[str, Any]:
        """Refreshes news/damage/resolution HTML sections with retrieved web citations."""
        is_dis = bool(report.get("is_disaster", False))
        report["news_findings"] = cls._format_news_section(
            report.get("news_summary"), news_items, is_disaster=is_dis
        )
        report["damage_impact"] = cls._format_damage_section(
            report.get("damage_summary"), damage_items, is_disaster=is_dis
        )
        report["remediation_resolution"] = cls._format_resolution_section(
            report.get("actions_taken"), report.get("actions_needed"), resolution_items, is_disaster=is_dis
        )
        return report

    # =========================================================================
    # FAST UNIFIED ANALYSIS: COMBINES IDENTIFICATION + EDITORIAL REPORT IN 1 PASS
    # =========================================================================
    def analyze_unified(
        self,
        pil_img: Image.Image,
        mode: str,
        metadata: Dict[str, Any],
        url_hints: Optional[Dict[str, Any]] = None,
        web_context: str = "",
        news_items: Optional[List[Dict[str, str]]] = None,
        damage_items: Optional[List[Dict[str, str]]] = None,
        resolution_items: Optional[List[Dict[str, str]]] = None,
        dis_pred: Any = _UNSET,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        engine_provider: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        High-accuracy unified visual analysis and editorial report synthesis in a SINGLE forward pass.
        Drastically cuts latency while maintaining deep NASA-grade scientific accuracy grounded in live records.
        """
        raw_loc_name = str(metadata.get("location_name") or "").strip()
        is_generic_loc = self._is_generic_location(raw_loc_name)

        hint_lines = []
        if raw_loc_name and not is_generic_loc:
            hint_lines.append(f"Location Hint: {raw_loc_name}")
        if metadata.get("website_title"):
            hint_lines.append(f"Website Title: {metadata['website_title']}")
        if metadata.get("prescan_event"):
            hint_lines.append(f"Event Clue: {metadata['prescan_event']}")
        if metadata.get("embedded_description"):
            hint_lines.append(f"Embedded Description: {str(metadata['embedded_description'])[:300]}")
        if metadata.get("sensor_platform") and "pending" not in str(metadata["sensor_platform"]).lower():
            hint_lines.append(f"Sensor Platform: {metadata['sensor_platform']}")
        if url_hints:
            if url_hints.get("official_title"):
                hint_lines.append(f"Source Title: {url_hints['official_title']}")
            if url_hints.get("url_keywords"):
                hint_lines.append(f"URL Keywords: {url_hints['url_keywords']}")
            elif url_hints.get("filename_hint"):
                hint_lines.append(f"Filename Clue: {url_hints['filename_hint']}")
            if url_hints.get("official_description"):
                hint_lines.append(f"Source Description: {url_hints['official_description'][:300]}")
            if url_hints.get("detected_satellite"):
                hint_lines.append(f"Detected Platform: {url_hints['detected_satellite']}")

        hints_str = "; ".join(hint_lines) if hint_lines else "None"
        web_brief = web_context[:1400] if web_context else "Use verified scientific remote sensing facts."

        dis_pred_val: Optional[Dict[str, Any]] = dis_pred if (dis_pred is not _UNSET and isinstance(dis_pred, dict)) else None

        resolved_provider = str(engine_provider or "").strip().lower()
        resolved_key = str(api_key or os.getenv("GEMINI_API_KEY") or "").strip()
        is_gemini_active = bool(resolved_key and resolved_provider not in {"local", "local-qwen", "qwen"})

        if mode == "earth":
            disaster_hint = ""
            if dis_pred_val and dis_pred_val.get("is_disaster"):
                cat_name = dis_pred_val["category"].replace("_", " ").title()
                conf_pct = dis_pred_val["confidence"] * 100.0
                sev_idx = dis_pred_val["severity_index"]
                disaster_hint = (
                    f"\nAdvisory Visual Signal: Possible {cat_name} pattern "
                    f"(Confidence: {conf_pct:.1f}%, Severity: {sev_idx}/10.0). "
                    "Use this only as a soft hint and prioritize direct visual evidence in the image."
                )

            has_verified_loc = (
                (not is_generic_loc)
                or bool(metadata.get("has_location"))
                or bool(metadata.get("website_title"))
                or bool(web_context and len(web_context.strip()) > 50)
                or bool(url_hints and (url_hints.get("official_title") or url_hints.get("url_keywords")))
            )
            if not has_verified_loc:
                loc_guide = (
                    "\nLOCATION GUIDANCE: Carefully read any visible text, watermarks, map labels, or agency stamps "
                    "(such as Maxar, Sentinel, Planet Labs, BBC, NASA) and identify the region/country if clearly recognizable "
                    "from unmistakable coastlines, landforms, landmarks, or metadata clues. Only output "
                    '"Location Unverified (No GPS/Metadata)" if you truly cannot determine the location.'
                )
            else:
                loc_guide = (
                    "\nLOCATION GUIDANCE: Use the verified metadata/URL hints together with any visible text, watermarks, "
                    "or agency labels in the image to state the precise location and satellite platform."
                )

            prompt = (
                "You are an expert NASA Earth Observatory satellite remote sensing scientist analyzing this Earth observation scene.\n"
                "Examine strictly the underlying satellite earth terrain, landforms, and structures.\n"
                f"Verified Facts & Web Context: {web_brief}\n"
                f"Metadata Clues: {hints_str}{disaster_hint}{loc_guide}\n\n"
                "Provide a thorough, concise visual analysis and precise localization of what is happening in this satellite image.\n"
                "Instructions:\n"
                "- 'editorial_story': 4 to 5 dense, informative sentences detailing visual morphology (terrain, structures, rubble, water/vegetation, or fire/smoke) and physical processes.\n"
                "- 'news_summary': If this is a natural disaster or major incident, write 2-3 specific, event-aware journalistic sentences summarizing the real-world news context (dates/timeframe, scale, and affected areas if recognizable from the imagery, watermarks, or geographic knowledge); otherwise null.\n"
                "- 'damage_summary': If a disaster occurred, write 2-3 concrete sentences detailing structural, infrastructure, residential, ecosystem, and environmental damage/impact visible in the imagery and associated with this event; otherwise null.\n"
                "- 'actions_taken': If a disaster occurred, write 2-3 specific sentences describing WHAT ACTUALLY OCCURRED when it happened — real-world emergency response, evacuations, firefighting/rescue deployments, and government actions taken during the incident (or realistic immediate emergency operations underway if the location is unverified); otherwise null.\n"
                "- 'actions_needed': If a disaster occurred, write 2-3 actionable sentences on SUGGESTED INCIDENT RESOLUTION & ACTIONS THAT SHOULD BE TAKEN — short-term containment, community recovery/relief, and long-term infrastructure or policy mitigation steps tailored to this disaster; otherwise null.\n"
                "- 'boxes': Return 1 to 3 objects formatted STRICTLY as {\"label\": \"concise feature name\", \"box_2d\": [ymin, xmin, ymax, xmax]} where coordinates are integers normalized from 0 to 1000 (standard Gemini box_2d format) tightly framing visible disaster or terrain features (e.g., active fire front, smoke plume, burn scar, flooded zone, damaged structures).\n"
                "Output ONLY valid JSON:\n"
                "{\n"
                '  "location": "Exact location or Location Unverified (No GPS/Metadata)",\n'
                '  "capturing_satellite": "Specific satellite/sensor (e.g. Planet Labs PBC, Sentinel-2, Landsat 8 OLI, WorldView-3, Maxar)",\n'
                '  "headline": "Punchy 3-5 word headline",\n'
                '  "editorial_story": "4-5 dense, detailed sentences explaining visible terrain, landforms, structures, and physical processes.",\n'
                '  "real_world_context": "1-2 factual sentences detailing environmental dynamics or significance.",\n'
                '  "key_findings": ["Key visual feature 1", "Key visual feature 2", "Key visual feature 3"],\n'
                '  "is_disaster": false,\n'
                '  "disaster_type": "None or specific hazard (Glacier Collapse, Earthquake, Flood, Wildfire, Hurricane, Tornado)",\n'
                '  "news_summary": "2-3 sentence event-specific news & journalistic summary (dates, scale, affected areas) or null",\n'
                '  "damage_summary": "2-3 sentence concrete structural/environmental damage & impact assessment or null",\n'
                '  "actions_taken": "2-3 sentence real-world emergency response, evacuations & government actions taken or null",\n'
                '  "actions_needed": "2-3 sentence short-term containment, recovery & long-term mitigation recommendations or null",\n'
                '  "default_grounding_targets": ["2 to 3 prominent visual features/landforms to outline"],\n'
                '  "boxes": [{"label": "Feature Name", "box_2d": [ymin, xmin, ymax, xmax]}]\n'
                "}"
            )
        else:
            prompt = (
                "You are an expert NASA/ESA astrophysicist analyzing this deep space / astronomy photograph.\n"
                "Ignore any UI controls or overlay borders; examine strictly the underlying celestial bodies, gas/dust clouds, planetary features, and star fields.\n"
                "Distinguish carefully: glowing interstellar gas clouds and dust lanes are NEBULAE (e.g. Lagoon Nebula M8, Eagle Nebula M16, Orion Nebula M42, Carina Nebula), NOT planetary storms; spiral/elliptical stellar systems are GALAXIES; isolated spheres against dark space are PLANETS or MOONS.\n"
                f"Verified Astronomical Facts & Web Context: {web_brief}\n"
                f"Metadata Clues: {hints_str}\n\n"
                "Provide a thorough, scientifically accurate single-pass analysis of this astronomical scene.\n"
                "Instructions:\n"
                "- 'object_name': Identify the exact celestial object & catalog ID (e.g. 'Eagle Nebula (M16)', 'Andromeda Galaxy (M31)', 'Jupiter', 'Hubble Ultra-Deep Field') if recognizable from structure, colors, or metadata clues.\n"
                "- 'editorial_story': 3-5 dense, informative sentences describing visible morphology (molecular gas pillars, ionized emission fronts, dust lanes, galactic core, spiral arms, planetary bands/auroras, crater rims) and astrophysical processes.\n"
                "- 'discovery_history': 2-3 factual sentences summarizing discovery history (observer/year/catalog when known) and astrophysical significance.\n"
                "- 'boxes': Up to 3 bounding boxes for prominent visible celestial structures (e.g. nebula pillars, galactic bulge, dust lane, planetary storm/aurora, major crater) normalized 0 to 1000 as [ymin, xmin, ymax, xmax] (or [] if none apply).\n"
                "Output ONLY valid JSON:\n"
                "{\n"
                '  "object_name": "Official celestial name & catalog ID",\n'
                '  "object_type": "Category (Emission Nebula, Reflection Nebula, Planetary Nebula, Spiral Galaxy, Gas Giant Planet, Lunar Surface)",\n'
                '  "capturing_device": "Space telescope or spacecraft (e.g. Hubble Space Telescope, James Webb Space Telescope, Juno)",\n'
                '  "distance_from_earth": "Estimated distance from Earth (e.g. ~6,500 light-years, 2.54 million light-years, ~5.2 AU)",\n'
                '  "headline": "Punchy 3-5 word headline",\n'
                '  "editorial_story": "3-5 dense, informative sentences describing the celestial structures, emission colors, stellar fields, and physical processes.",\n'
                '  "discovery_history": "2-3 factual sentences detailing discovery history and scientific significance.",\n'
                '  "key_findings": ["Distinct cosmic observation 1", "Distinct cosmic observation 2", "Distinct cosmic observation 3"],\n'
                '  "default_grounding_targets": ["2-3 prominent cosmic structures visible in this photo"],\n'
                '  "boxes": [{"label": "Structure Name", "box_2d": [ymin, xmin, ymax, xmax]}]\n'
                "}"
            )

        max_toks = 760 if is_gemini_active else 380
        raw = self._generate(
            pil_img, prompt, max_new_tokens=max_toks,
            api_key=api_key, model_name=model_name, engine_provider=engine_provider,
            response_mime_type="application/json"
        )
        parsed = self._extract_json(raw)
        parsed["key_findings"] = self._clean_findings(parsed.get("key_findings", []))
        parsed["_raw"] = raw

        # Normalize returned bounding boxes ([ymin, xmin, ymax, xmax] -> bbox_norm [xmin, ymin, xmax, ymax])
        parsed["grounding_boxes"] = self._parse_returned_boxes(parsed.get("boxes"))

        # Ensure fallback fields
        if mode == "earth":
            parsed_loc = str(parsed.get("location") or "").strip()
            if not parsed_loc or self._is_generic_location(parsed_loc):
                parsed["location"] = raw_loc_name if not is_generic_loc else "Location Unverified (No GPS/Metadata)"
            raw_sat = str(metadata.get("sensor_platform") or "").strip()
            parsed_sat = str(parsed.get("capturing_satellite") or "").strip()
            if not parsed_sat or "pending" in parsed_sat.lower():
                parsed["capturing_satellite"] = raw_sat if (raw_sat and "pending" not in raw_sat.lower()) else "Earth Observation Satellite"
            if not parsed.get("real_world_context"):
                parsed["real_world_context"] = f"Satellite remote sensing records document the environmental and geological structure across {parsed['location']}."

            # Ensure editorial story is deep and detailed (4+ sentences)
            story = str(parsed.get("editorial_story", "")).strip()
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", story) if len(s.strip()) > 10]
            if len(sentences) < 4:
                # Enrich with detailed visual findings and physical dynamics
                findings_str = ", ".join(parsed.get("key_findings", [])[:3])
                loc = parsed.get("location", "the observed region")
                sat = parsed.get("capturing_satellite", "high-resolution satellite sensors")
                additional_narrative = (
                    f" High-resolution orbital imaging captured by {sat} provides distinct optical clarity across {loc}. "
                    f" Key visual features identified include {findings_str or 'distinct geomorphic and structural boundaries'}, "
                    f" exhibiting clear spectral contrast between surface materials. "
                    f" Regional terrain dynamics indicate ongoing environmental and physical processes shaping the surrounding landscape."
                )
                story = story + additional_narrative
            parsed["editorial_story"] = story

            # Format disaster sections (News, Damage, Government Resolution) with verified citations
            is_dis = bool(parsed.get("is_disaster", False))
            if not is_dis and dis_pred_val and dis_pred_val.get("is_disaster") and float(dis_pred_val.get("confidence", 0.0)) >= 0.75:
                is_dis = True
                parsed["is_disaster"] = True
                if not parsed.get("disaster_type"):
                    parsed["disaster_type"] = dis_pred_val["category"].replace("_", " ").title()

            parsed["news_findings"] = self._format_news_section(
                parsed.get("news_summary"), news_items, is_disaster=is_dis
            )
            parsed["damage_impact"] = self._format_damage_section(
                parsed.get("damage_summary"), damage_items, is_disaster=is_dis
            )
            parsed["remediation_resolution"] = self._format_resolution_section(
                parsed.get("actions_taken"), parsed.get("actions_needed"), resolution_items, is_disaster=is_dis
            )
        else:
            if not parsed.get("object_name"):
                parsed["object_name"] = "Deep Space Celestial Object"
            if not parsed.get("object_type"):
                parsed["object_type"] = "Astronomical Object"
            if not parsed.get("capturing_device"):
                parsed["capturing_device"] = "Space Telescope / Observatory"
            if not parsed.get("distance_from_earth"):
                parsed["distance_from_earth"] = "Deep Astronomical Distance"
            if not parsed.get("discovery_history"):
                parsed["discovery_history"] = "Observed across multiple sky surveys, providing vital data on stellar and cosmic evolution."

        return parsed

