import io
import re
import html
from html.parser import HTMLParser
from urllib.parse import unquote, urlparse, urljoin
from typing import Dict, Any, Optional, Tuple, List
import requests
from PIL import Image, ExifTags
import rasterio
from rasterio.warp import transform as transform_coords


class _HTMLMetaParser(HTMLParser):
    """Lightweight stdlib HTML parser to extract <title>, OpenGraph/Twitter meta tags, and fallback <img>."""

    def __init__(self):
        super().__init__()
        self._in_title = False
        self.title_parts: List[str] = []
        self.meta: Dict[str, str] = {}
        self.link_image: str = ""
        self.img_candidates: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "").strip() for k, v in attrs if k}
        if t == "title":
            self._in_title = True
        elif t == "meta":
            key = (attr_map.get("property") or attr_map.get("name") or "").lower()
            content = attr_map.get("content", "")
            if key and content and key not in self.meta:
                self.meta[key] = html.unescape(content)
        elif t == "link":
            rel = attr_map.get("rel", "").lower()
            href = attr_map.get("href", "")
            if "image_src" in rel and href and not self.link_image:
                self.link_image = href
        elif t == "img":
            src = attr_map.get("src") or attr_map.get("data-src") or ""
            if src and not src.startswith("data:") and not any(
                skip in src.lower() for skip in ("logo", "icon", "avatar", "sprite", "pixel", ".svg")
            ):
                self.img_candidates.append(src)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_title and data:
            self.title_parts.append(data)

    @property
    def page_title(self) -> str:
        return re.sub(r"\s+", " ", html.unescape("".join(self.title_parts))).strip()


KNOWN_SATELLITE_KEYWORDS = {
    "sentinel-2": "Copernicus Sentinel-2 (ESA)",
    "sentinel-1": "Copernicus Sentinel-1 SAR (ESA)",
    "sentinel": "Copernicus Sentinel Mission (ESA)",
    "landsat-9": "Landsat 9 (NASA/USGS)",
    "landsat-8": "Landsat 8 (NASA/USGS)",
    "landsat": "Landsat Earth Observation Satellite (NASA/USGS)",
    "maxar": "Maxar WorldView Satellite",
    "worldview": "Maxar WorldView High-Resolution Satellite",
    "planetscope": "PlanetScope Dove Constellation",
    "modis": "MODIS (NASA Terra / Aqua Satellite)",
    "viirs": "VIIRS (Suomi NPP / NOAA-20)",
    "goes": "NOAA GOES Geostationary Weather Satellite",
    "himawari": "Himawari Geostationary Satellite (JMA)",
    "jwst": "James Webb Space Telescope (NASA/ESA/CSA)",
    "webb": "James Webb Space Telescope (NASA/ESA/CSA)",
    "hubble": "Hubble Space Telescope (NASA/ESA)",
    "hst": "Hubble Space Telescope (NASA/ESA)",
    "chandra": "Chandra X-ray Observatory (NASA)",
    "spitzer": "Spitzer Space Telescope (NASA)",
    "cassini": "Cassini-Huygens Orbiter (NASA/ESA/ASI)",
    "juno": "Juno Jupiter Orbiter (NASA)",
    "hirise": "Mars Reconnaissance Orbiter - HiRISE (NASA)",
    "mro": "Mars Reconnaissance Orbiter (NASA)",
    "lro": "Lunar Reconnaissance Orbiter (NASA)",
    "voyager": "Voyager Spacecraft (NASA)",
    "iss": "International Space Station (Orbital Photography)",
    "apollo": "Apollo Mission Photography (NASA)",
    "curiosity": "Curiosity Mars Rover (NASA)",
    "perseverance": "Perseverance Mars Rover (NASA)",
    "euclid": "Euclid Space Telescope (ESA)",
    "gaia": "Gaia Space Observatory (ESA)",
    "soho": "SOHO Solar Observatory (ESA/NASA)",
    "sdo": "Solar Dynamics Observatory (NASA)"
}


class PhotoMetadataExtractor:
    """
    Extracts embedded location (GPS), camera/sensor/satellite metadata,
    live reverse-geocoded place names (via OpenStreetMap Nominatim),
    and URL provenance clues from GeoTIFFs, standard images, and web links.
    """

    @staticmethod
    def detect_satellite_from_text(text: str) -> Optional[str]:
        if not text:
            return None
        lower = text.lower()
        for key, formal_name in KNOWN_SATELLITE_KEYWORDS.items():
            if key in lower:
                return formal_name
        return None

    @staticmethod
    def get_lat_lon_from_exif(img: Image.Image) -> Optional[Tuple[float, float]]:
        """Extracts decimal latitude and longitude from standard image EXIF tags."""
        try:
            exif = img.getexif()
            if not exif:
                return None

            # Check GPS IFD (34853)
            gps_info = None
            try:
                gps_info = exif.get_ifd(0x8825)
            except Exception:
                pass

            if not gps_info:
                raw_exif = getattr(img, "_getexif", lambda: None)()
                if raw_exif:
                    for tag_id, value in raw_exif.items():
                        if ExifTags.TAGS.get(tag_id) == "GPSInfo":
                            gps_info = value
                            break

            if not gps_info:
                return None

            def convert_to_degrees(value):
                d = float(value[0])
                m = float(value[1])
                s = float(value[2])
                return d + (m / 60.0) + (s / 3600.0)

            lat = None
            lon = None

            if 2 in gps_info and 1 in gps_info:
                lat = convert_to_degrees(gps_info[2])
                if str(gps_info[1]).upper().startswith("S"):
                    lat = -lat

            if 4 in gps_info and 3 in gps_info:
                lon = convert_to_degrees(gps_info[4])
                if str(gps_info[3]).upper().startswith("W"):
                    lon = -lon

            if lat is not None and lon is not None:
                return round(lat, 6), round(lon, 6)
        except Exception:
            pass
        return None

    @classmethod
    def extract_from_geotiff(cls, file_bytes: bytes, filename: str = "") -> Dict[str, Any]:
        """Extracts spatial coordinates, CRS, tags, and live reverse-geocoded location from GeoTIFF."""
        try:
            with rasterio.io.MemoryFile(file_bytes) as memfile:
                with memfile.open() as src:
                    crs = src.crs.to_string() if src.crs else "Unprojected"
                    bounds = src.bounds
                    center_x = (bounds.left + bounds.right) / 2.0
                    center_y = (bounds.top + bounds.bottom) / 2.0

                    lat, lon = None, None
                    if src.crs:
                        try:
                            xs, ys = transform_coords(src.crs, "EPSG:4326", [center_x], [center_y])
                            lon, lat = float(xs[0]), float(ys[0])
                        except Exception:
                            if "4326" in crs:
                                lat, lon = center_y, center_x

                    pixel_size_x = abs(src.transform.a) if src.transform else None
                    pixel_size_y = abs(src.transform.e) if src.transform else None
                    if pixel_size_x and pixel_size_y and pixel_size_x > 0.01:
                        gsd = f"{round((pixel_size_x + pixel_size_y) / 2, 2)} m/px"
                    else:
                        gsd = "High-Resolution Geospatial Raster"

                    # Inspect TIFF metadata tags for satellite/sensor credit
                    tags = src.tags()
                    tag_blob = " ".join([f"{k}:{v}" for k, v in tags.items()]) + " " + filename
                    detected_sat = cls.detect_satellite_from_text(tag_blob) or "Earth Observation Satellite (GeoTIFF)"

                    location_name = cls.reverse_geocode(lat, lon) if (lat is not None and lon is not None) else "Geospatial Survey Region"

                    return {
                        "has_location": lat is not None and lon is not None,
                        "latitude": round(lat, 6) if lat is not None else None,
                        "longitude": round(lon, 6) if lon is not None else None,
                        "location_name": location_name,
                        "crs": crs,
                        "ground_resolution": gsd,
                        "sensor_platform": detected_sat,
                        "embedded_description": tags.get("TIFFTAG_IMAGEDESCRIPTION", "")[:300],
                        "capture_time": tags.get("TIFFTAG_DATETIME", "Not Embedded"),
                        "bounds": [round(float(b), 4) for b in [bounds.left, bounds.bottom, bounds.right, bounds.top]],
                        "dimensions": f"{src.width} x {src.height} px"
                    }
        except Exception as e:
            return {"error": str(e), "has_location": False, "location_name": "Unknown"}

    @classmethod
    def extract_from_image(cls, file_bytes: bytes, pil_img: Image.Image, filename: str = "") -> Dict[str, Any]:
        """Extracts EXIF, PNG text chunks, GPS coordinates, and sensor clues from standard images."""
        coords = cls.get_lat_lon_from_exif(pil_img)
        camera_make = ""
        datetime_str = "Not Embedded"
        description_parts = []

        # 1. Read standard EXIF tags
        try:
            exif = pil_img.getexif()
            if exif:
                make = str(exif.get(271, "")).strip()
                model = str(exif.get(272, "")).strip()
                software = str(exif.get(305, "")).strip()
                desc = str(exif.get(270, "")).strip()
                artist = str(exif.get(315, "")).strip()
                copyright_txt = str(exif.get(33432, "")).strip()
                dt = str(exif.get(306, "")).strip()

                if make or model:
                    camera_make = f"{make} {model}".strip()
                if dt:
                    datetime_str = dt
                for piece in [desc, software, artist, copyright_txt]:
                    if piece:
                        description_parts.append(piece)
        except Exception:
            pass

        # 2. Read PNG/JPEG info chunks (NASA/ESA/Wikimedia often store descriptions in PNG info!)
        for k, v in (pil_img.info or {}).items():
            if isinstance(v, str) and len(v) < 500 and k.lower() in {"description", "comment", "title", "source", "author", "copyright", "software"}:
                description_parts.append(f"{k}: {v}")

        combined_text = " ".join(description_parts) + " " + camera_make + " " + filename
        detected_sat = cls.detect_satellite_from_text(combined_text)
        sensor_platform = detected_sat or (camera_make if camera_make else "Pending Visual Identification")

        lat, lon = coords if coords else (None, None)
        location_name = cls.reverse_geocode(lat, lon) if coords else "Pending Visual & Web Identification"

        return {
            "has_location": coords is not None,
            "latitude": lat,
            "longitude": lon,
            "location_name": location_name,
            "crs": "WGS 84 (GPS EXIF)" if coords else "Standard Image Grid",
            "ground_resolution": "Optical / Satellite Imagery",
            "sensor_platform": sensor_platform,
            "embedded_description": " | ".join(description_parts)[:400],
            "capture_time": datetime_str,
            "dimensions": f"{pil_img.width} x {pil_img.height} px"
        }

    @staticmethod
    def _extract_url_keywords(url: str) -> Tuple[str, str]:
        """Extracts clean filename hint and meaningful path/filename keywords from a URL."""
        parsed = urlparse(url)
        raw_path = unquote(parsed.path or "")
        segments = [seg for seg in raw_path.split("/") if seg]
        filename = segments[-1] if segments else ""

        clean_name = re.sub(r"^\d+px-", "", filename)
        clean_name = re.sub(r"\.(jpg|jpeg|png|webp|tif|tiff|gif|html|htm|php|aspx)$", "", clean_name, flags=re.IGNORECASE)
        clean_name = re.sub(r"[_\-]+", " ", clean_name).strip()

        raw_tokens = []
        for seg in segments[-4:]:
            seg_clean = re.sub(r"\.(jpg|jpeg|png|webp|tif|tiff|html|htm|php|aspx)$", "", seg, flags=re.IGNORECASE)
            seg_clean = re.sub(r"^\d+px-", "", seg_clean)
            for tok in re.split(r"[^a-zA-Z0-9]+", seg_clean):
                low = tok.lower()
                if len(low) < 3 or low.isdigit():
                    continue
                if low in {"www", "http", "https", "com", "org", "gov", "edu", "net", "img", "images", "image", "media", "uploads", "upload", "thumb", "commons", "files", "file", "static", "assets", "article", "news"}:
                    continue
                if re.fullmatch(r"[0-9a-f]{12,}", low):
                    continue
                if tok not in raw_tokens:
                    raw_tokens.append(tok)
        keywords = " ".join(raw_tokens[:12]).strip()
        return clean_name, keywords

    @classmethod
    def extract_url_hints(cls, url: str, html_text: Optional[str] = None) -> Dict[str, Any]:
        """
        Extracts provenance clues from direct image URLs or HTML webpages
        (parsing <title>, og:title, og:description, og:image, Wikimedia Commons, and URL keywords).
        """
        hints: Dict[str, Any] = {
            "source_url": url,
            "domain": "",
            "filename_hint": "",
            "url_keywords": "",
            "detected_satellite": None,
            "official_title": "",
            "official_description": "",
            "image_url": "",
            "is_webpage": False
        }
        try:
            parsed = urlparse(url)
            hints["domain"] = parsed.netloc
            clean_name, keywords = cls._extract_url_keywords(url)
            hints["filename_hint"] = clean_name
            hints["url_keywords"] = keywords
            hints["detected_satellite"] = cls.detect_satellite_from_text(f"{url} {clean_name} {keywords}")

            if html_text:
                hints["is_webpage"] = True
                parser = _HTMLMetaParser()
                parser.feed(html_text[:300000])
                og_title = parser.meta.get("og:title") or parser.meta.get("twitter:title") or ""
                title_tag = parser.page_title
                best_title = (og_title or title_tag or clean_name).strip()
                og_desc = (
                    parser.meta.get("og:description")
                    or parser.meta.get("twitter:description")
                    or parser.meta.get("description")
                    or ""
                ).strip()
                raw_img = (
                    parser.meta.get("og:image")
                    or parser.meta.get("og:image:secure_url")
                    or parser.meta.get("twitter:image")
                    or parser.meta.get("twitter:image:src")
                    or parser.link_image
                    or (parser.img_candidates[0] if parser.img_candidates else "")
                )
                if raw_img:
                    hints["image_url"] = urljoin(url, html.unescape(raw_img))
                if best_title:
                    hints["official_title"] = best_title[:250]
                if og_desc:
                    hints["official_description"] = og_desc[:700]
                sat = cls.detect_satellite_from_text(f"{best_title} {og_desc} {url}")
                if sat:
                    hints["detected_satellite"] = sat

            # If Wikimedia Commons image URL, query Commons API for official caption/credit
            if "wikimedia.org" in parsed.netloc and not html_text:
                raw_path = unquote(parsed.path)
                parts = raw_path.split("/")
                file_title = None
                if "thumb" in parts:
                    idx = parts.index("thumb")
                    if idx + 3 < len(parts):
                        file_title = parts[idx + 3]
                else:
                    file_title = parts[-1]

                if file_title:
                    api_url = "https://commons.wikimedia.org/w/api.php"
                    params = {
                        "action": "query",
                        "titles": f"File:{file_title}",
                        "prop": "imageinfo",
                        "iiprop": "extmetadata",
                        "format": "json"
                    }
                    r = requests.get(api_url, params=params, headers={"User-Agent": "AeroCosmosResearchBot/2.0"}, timeout=6)
                    if r.status_code == 200:
                        pages = r.json().get("query", {}).get("pages", {})
                        for page in pages.values():
                            ii = page.get("imageinfo", [])
                            if ii:
                                ext = ii[0].get("extmetadata", {})
                                desc_html = ext.get("ImageDescription", {}).get("value", "")
                                obj_name = ext.get("ObjectName", {}).get("value", "")
                                credit = ext.get("Credit", {}).get("value", "")
                                artist = ext.get("Artist", {}).get("value", "")
                                clean_desc = re.sub(r"<[^>]+>", " ", desc_html)
                                clean_desc = re.sub(r"\s+", " ", clean_desc).strip()
                                clean_credit = re.sub(r"<[^>]+>", " ", f"{credit} {artist}").strip()
                                hints["official_title"] = re.sub(r"<[^>]+>", "", obj_name).strip() or clean_name
                                hints["official_description"] = f"{clean_desc[:600]} {clean_credit[:200]}".strip()
                                sat = cls.detect_satellite_from_text(hints["official_description"] + " " + hints["official_title"])
                                if sat:
                                    hints["detected_satellite"] = sat
        except Exception:
            pass
        return hints

    @staticmethod
    def reverse_geocode(lat: Optional[float], lon: Optional[float]) -> str:
        """
        Determines exact City/Region/Country from GPS coordinates via live
        OpenStreetMap Nominatim API, with instant offline bounding-box fallback.
        """
        if lat is None or lon is None:
            return "Geographic Coordinates Undefined"

        # 1. Try live OpenStreetMap Nominatim reverse geocoding
        try:
            url = "https://nominatim.openstreetmap.org/reverse"
            params = {"lat": lat, "lon": lon, "format": "json", "zoom": 10, "accept-language": "en"}
            headers = {"User-Agent": "AeroCosmosSatelliteAnalyzer/2.0"}
            resp = requests.get(url, params=params, headers=headers, timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                addr = data.get("address", {})
                city = addr.get("city") or addr.get("town") or addr.get("village") or addr.get("county") or ""
                state = addr.get("state") or addr.get("region") or ""
                country = addr.get("country") or ""
                parts = [p for p in [city, state, country] if p]
                if parts:
                    return ", ".join(parts)
                if data.get("display_name"):
                    return data["display_name"][:90]
        except Exception:
            pass

        # 2. Offline regional fallback
        if 24.0 <= lat <= 49.0 and -125.0 <= lon <= -66.0:
            return f"North America ({lat:.2f}°, {lon:.2f}°)"
        elif 35.0 <= lat <= 71.0 and -10.0 <= lon <= 40.0:
            return f"Europe ({lat:.2f}°, {lon:.2f}°)"
        elif 8.0 <= lat <= 37.0 and 68.0 <= lon <= 97.0:
            return f"South Asia ({lat:.2f}°, {lon:.2f}°)"
        elif -35.0 <= lat <= 37.0 and -18.0 <= lon <= 51.0:
            return f"Africa ({lat:.2f}°, {lon:.2f}°)"
        elif -56.0 <= lat <= 13.0 and -81.0 <= lon <= -34.0:
            return f"South America ({lat:.2f}°, {lon:.2f}°)"
        elif 10.0 <= lat <= 55.0 and 73.0 <= lon <= 145.0:
            return f"Asia ({lat:.2f}°, {lon:.2f}°)"
        elif -45.0 <= lat <= -10.0 and 112.0 <= lon <= 154.0:
            return f"Oceania ({lat:.2f}°, {lon:.2f}°)"
        else:
            ns = "N" if lat >= 0 else "S"
            ew = "E" if lon >= 0 else "W"
            return f"Global Coordinates ({abs(lat):.2f}° {ns}, {abs(lon):.2f}° {ew})"
