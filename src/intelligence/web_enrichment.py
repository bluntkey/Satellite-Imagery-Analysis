import re
import logging
from concurrent.futures import ThreadPoolExecutor, wait
from typing import Dict, Any, List, Optional
import requests

try:
    from ddgs import DDGS
except ImportError:
    DDGS = None

logger = logging.getLogger("WebEnrichment")

GENERIC_BLOCKLIST = {
    "earth", "planet earth", "unknown", "none", "n/a", "unidentified",
    "unidentified geographic region", "earth observation scene",
    "earth observation region", "geospatial survey region",
    "pending visual & web identification", "deep space", "space", "outer space"
}


class InternetKnowledgeEnricher:
    """
    Fast parallel live internet knowledge retriever for grounding Earth Observation
    incidents and Space/Astronomical observations in verified public records
    (Wikipedia, NASA Image API, and Web Search).
    """

    HEADERS = {"User-Agent": "AeroCosmosResearchAssistant/3.0 (Educational/Research)"}

    @staticmethod
    def _is_specific(text: str) -> bool:
        if not text:
            return False
        cleaned = text.strip().lower()
        if len(cleaned) < 3 or cleaned in GENERIC_BLOCKLIST:
            return False
        if cleaned.startswith("unidentified") or cleaned.startswith("unknown"):
            return False
        return True

    def search_wikipedia(self, query: str, max_results: int = 2) -> List[Dict[str, str]]:
        """Searches Wikipedia and fetches authoritative article summaries."""
        results = []
        if not self._is_specific(query):
            return results

        try:
            search_url = "https://en.wikipedia.org/w/api.php"
            params = {
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": max_results,
                "format": "json"
            }
            resp = requests.get(search_url, params=params, headers=self.HEADERS, timeout=2.2)
            if resp.status_code != 200:
                return results

            hits = resp.json().get("query", {}).get("search", [])
            for hit in hits:
                title = hit.get("title", "")
                if not title or title.lower() in {"earth", "satellite", "space", "outer space"}:
                    continue
                summary_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{requests.utils.quote(title)}"
                s_resp = requests.get(summary_url, headers=self.HEADERS, timeout=2.2)
                if s_resp.status_code == 200:
                    s_data = s_resp.json()
                    extract = s_data.get("extract", "").strip()
                    page_url = s_data.get("content_urls", {}).get("desktop", {}).get("page", "")
                    if extract:
                        results.append({
                            "source": "Wikipedia",
                            "title": s_data.get("title", title),
                            "url": page_url,
                            "snippet": extract[:850]
                        })
        except Exception as e:
            logger.warning(f"Wikipedia lookup skipped: {e}")

        return results

    def search_nasa_library(self, query: str, max_results: int = 2) -> List[Dict[str, str]]:
        """Queries the official NASA Image and Video Library API."""
        results = []
        if not self._is_specific(query):
            return results

        try:
            url = "https://images-api.nasa.gov/search"
            params = {"q": query, "media_type": "image", "page_size": max_results}
            resp = requests.get(url, params=params, headers=self.HEADERS, timeout=2.2)
            if resp.status_code != 200:
                return results

            items = resp.json().get("collection", {}).get("items", [])
            for item in items[:max_results]:
                data_list = item.get("data", [])
                if not data_list:
                    continue
                d = data_list[0]
                title = d.get("title", "")
                desc = re.sub(r"<[^>]+>", " ", d.get("description", "")).strip()
                nasa_id = d.get("nasa_id", "")
                date_created = d.get("date_created", "")[:10]
                center = d.get("center", "NASA")
                if desc:
                    results.append({
                        "source": f"NASA ({center})",
                        "title": f"{title} ({date_created})" if date_created else title,
                        "url": f"https://images.nasa.gov/details/{nasa_id}" if nasa_id else "https://images.nasa.gov",
                        "snippet": desc[:700]
                    })
        except Exception as e:
            logger.warning(f"NASA API lookup skipped: {e}")

        return results

    def search_web(self, query: str, max_results: int = 3) -> List[Dict[str, str]]:
        """Performs live web search via DuckDuckGo."""
        results = []
        if not self._is_specific(query) or DDGS is None:
            return results

        try:
            with DDGS() as ddgs:
                hits = list(ddgs.text(query, max_results=max_results))
                for h in hits:
                    title = h.get("title", "").strip()
                    body = h.get("body", "").strip()
                    href = h.get("href", "").strip()
                    if body:
                        results.append({
                            "source": "Web Search",
                            "title": title or "Web Source",
                            "url": href,
                            "snippet": body[:500]
                        })
        except Exception as e:
            logger.warning(f"Web search skipped: {e}")

        return results

    def search_google_news(self, query: str, max_results: int = 4) -> List[Dict[str, str]]:
        """Searches Google News RSS for live disaster reports, breaking journalistic articles, and citations."""
        results = []
        if not self._is_specific(query):
            return results
        try:
            import urllib.parse
            import xml.etree.ElementTree as ET
            q_enc = urllib.parse.quote(query)
            url = f"https://news.google.com/rss/search?q={q_enc}&hl=en-US&gl=US&ceid=US:en"
            resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}, timeout=2.2)
            if resp.status_code == 200:
                root = ET.fromstring(resp.content)
                for it in root.findall(".//item")[:max_results]:
                    t_el = it.find("title")
                    l_el = it.find("link")
                    s_el = it.find("source")
                    d_el = it.find("description")
                    if t_el is not None and t_el.text:
                        full_title = t_el.text.strip()
                        source_name = s_el.text.strip() if s_el is not None and s_el.text else "News Article"
                        clean_url = l_el.text.strip() if l_el is not None and l_el.text else ""
                        desc_text = re.sub(r"<[^>]+>", " ", d_el.text).strip() if d_el is not None and d_el.text else full_title
                        results.append({
                            "source": f"News ({source_name})",
                            "title": full_title,
                            "url": clean_url,
                            "snippet": desc_text[:600]
                        })
        except Exception as e:
            logger.warning(f"Google News RSS lookup skipped: {e}")
        return results

    def _deduplicate_and_compile(
        self,
        sources: List[Dict[str, str]],
        query_used: str,
        news_items: Optional[List[Dict[str, str]]] = None,
        damage_items: Optional[List[Dict[str, str]]] = None,
        resolution_items: Optional[List[Dict[str, str]]] = None
    ) -> Dict[str, Any]:
        seen = set()
        unique_sources = []
        for s in sources:
            key = s.get("url") or s.get("title")
            if key not in seen:
                seen.add(key)
                unique_sources.append(s)

        top = unique_sources[:7]
        
        # Build structured compiled context
        context_sections = []
        
        # 1. General Background
        general_lines = [f"[{s['source']}] {s['title']}: {s['snippet']}" for s in top[:3]]
        if general_lines:
            context_sections.append("=== VERIFIED GEOGRAPHIC & SATELLITE BACKGROUND ===\n" + "\n".join(general_lines))
            
        # 2. News Findings
        news_lines = []
        if news_items:
            for n in news_items[:3]:
                news_lines.append(f"[{n['source']}] {n['title']}: {n['snippet']}")
        if news_lines:
            context_sections.append("=== JOURNALISTIC & PUBLISHED NEWS FINDINGS ===\n" + "\n".join(news_lines))

        # 3. Damage & Impact
        dmg_lines = []
        if damage_items:
            for d in damage_items[:3]:
                dmg_lines.append(f"[{d['source']}] {d['title']}: {d['snippet']}")
        if dmg_lines:
            context_sections.append("=== DAMAGE & IMPACT REPORTS ===\n" + "\n".join(dmg_lines))

        # 4. Resolution & Response
        res_lines = []
        if resolution_items:
            for r in resolution_items[:3]:
                res_lines.append(f"[{r['source']}] {r['title']}: {r['snippet']}")
        if res_lines:
            context_sections.append("=== INCIDENT RESOLUTION & EMERGENCY RESPONSE ===\n" + "\n".join(res_lines))

        compiled_context = "\n\n".join(context_sections)

        return {
            "query_used": query_used,
            "sources": top,
            "news_items": news_items or [],
            "damage_items": damage_items or [],
            "resolution_items": resolution_items or [],
            "compiled_context": compiled_context[:4000]
        }

    def enrich_earth_observation(
        self,
        location: str,
        event_summary: str,
        search_query: str,
        url_hints: Optional[Dict[str, Any]] = None,
        total_timeout: float = 2.5
    ) -> Dict[str, Any]:
        """Concurrently gathers internet context about an Earth location, capped at total_timeout seconds."""
        sources: List[Dict[str, str]] = []
        news_items: List[Dict[str, str]] = []
        damage_items: List[Dict[str, str]] = []
        resolution_items: List[Dict[str, str]] = []

        if url_hints and url_hints.get("official_description"):
            sources.append({
                "source": "Source Archive",
                "title": url_hints.get("official_title") or url_hints.get("filename_hint") or "Image Source",
                "url": url_hints.get("source_url", ""),
                "snippet": url_hints["official_description"]
            })

        q_clean = search_query.strip() if self._is_specific(search_query) else ""
        if not q_clean and self._is_specific(location):
            q_clean = f"{location} {event_summary} satellite".strip()

        base_entity = f"{location} {event_summary}".strip() if self._is_specific(location) else q_clean
        news_query = f"{base_entity} breaking news disaster" if base_entity else ""
        damage_query = f"{base_entity} damage casualties destroyed impact" if base_entity else ""
        resolution_query = f"{base_entity} government response relief emergency reconstruction" if base_entity else ""

        # Non-blocking pool with a hard total_timeout cap (never waits on slow requests at exit)
        pool = ThreadPoolExecutor(max_workers=5)
        try:
            future_roles: Dict[Any, str] = {}
            if self._is_specific(location):
                future_roles[pool.submit(self.search_wikipedia, location, 1)] = "wiki"
            if q_clean:
                future_roles[pool.submit(self.search_nasa_library, q_clean, 1)] = "nasa"
            if news_query:
                future_roles[pool.submit(self.search_google_news, news_query, 3)] = "news"
            if damage_query:
                future_roles[pool.submit(self.search_google_news, damage_query, 3)] = "damage"
            if resolution_query:
                future_roles[pool.submit(self.search_google_news, resolution_query, 3)] = "resolution"

            if future_roles:
                done, not_done = wait(future_roles.keys(), timeout=max(0.2, float(total_timeout)))
                for fut in done:
                    role = future_roles[fut]
                    try:
                        res = fut.result()
                    except Exception:
                        continue
                    if not res:
                        continue
                    if role == "news":
                        news_items.extend(res)
                    elif role == "damage":
                        damage_items.extend(res)
                    elif role == "resolution":
                        resolution_items.extend(res)
                    sources.extend(res)
                for fut in not_done:
                    fut.cancel()
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        return self._deduplicate_and_compile(
            sources=sources,
            query_used=q_clean,
            news_items=news_items,
            damage_items=damage_items,
            resolution_items=resolution_items
        )

    def enrich_space_observation(
        self,
        object_name: str,
        search_query: str,
        url_hints: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Concurrently gathers verified astronomical records from Wikipedia, NASA, and Web."""
        sources: List[Dict[str, str]] = []

        if url_hints and url_hints.get("official_description"):
            sources.append({
                "source": "Official Archive",
                "title": url_hints.get("official_title") or url_hints.get("filename_hint") or "Archive Record",
                "url": url_hints.get("source_url", ""),
                "snippet": url_hints["official_description"]
            })

        q_primary = object_name if self._is_specific(object_name) else (search_query if self._is_specific(search_query) else "")

        if q_primary:
            with ThreadPoolExecutor(max_workers=3) as pool:
                f_wiki = pool.submit(self.search_wikipedia, q_primary, 1)
                f_nasa = pool.submit(self.search_nasa_library, q_primary, 1)
                f_web = pool.submit(self.search_web, f"{q_primary} distance from Earth first discovered telescope", 2)

                for fut in [f_wiki, f_nasa, f_web]:
                    try:
                        sources.extend(fut.result(timeout=2.5))
                    except Exception:
                        pass

        return self._deduplicate_and_compile(sources, q_primary)
