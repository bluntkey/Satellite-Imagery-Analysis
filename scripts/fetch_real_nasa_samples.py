import sys
from pathlib import Path
import requests

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "app" / "static" / "samples"
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "AeroCosmosSampleFetcher/2.0"}

TARGETS = [
    ("real_earth_flood.jpg", "Mississippi river flooding satellite earth observatory"),
    ("real_earth_wildfire.jpg", "California wildfire smoke plume satellite MODIS"),
    ("real_earth_hurricane.jpg", "Hurricane eye satellite view earth"),
    ("real_earth_city.jpg", "Nile River Delta Cairo satellite"),
    ("real_space_pillars.jpg", "Pillars of Creation James Webb Telescope"),
    ("real_space_andromeda.jpg", "Andromeda Galaxy M31 Hubble"),
    ("real_space_jupiter.jpg", "Jupiter Great Red Spot Hubble Juno"),
    ("real_space_crater.jpg", "Tycho Crater Moon Lunar Reconnaissance Orbiter")
]


def fetch_nasa_sample(filename: str, query: str):
    out_path = SAMPLES_DIR / filename
    try:
        r = requests.get(
            "https://images-api.nasa.gov/search",
            params={"q": query, "media_type": "image", "page_size": 5},
            headers=HEADERS,
            timeout=10
        )
        r.raise_for_status()
        items = r.json().get("collection", {}).get("items", [])
        for item in items:
            links = item.get("links", [])
            img_url = None
            for lk in links:
                if lk.get("render") == "image" and lk.get("href"):
                    img_url = lk["href"]
                    break
            if img_url:
                # Try larger version if ~thumb.jpg exists, fallback to thumb
                medium_url = img_url.replace("~thumb.jpg", "~medium.jpg")
                img_resp = requests.get(medium_url, headers=HEADERS, timeout=15)
                if img_resp.status_code != 200:
                    img_resp = requests.get(img_url, headers=HEADERS, timeout=15)
                if img_resp.status_code == 200 and len(img_resp.content) > 8000:
                    out_path.write_bytes(img_resp.content)
                    title = item.get("data", [{}])[0].get("title", "")
                    print(f"Saved {filename} ({len(img_resp.content)//1024} KB) <- {title[:60]}")
                    return True
    except Exception as e:
        print(f"Failed {filename}: {e}")
    return False


if __name__ == "__main__":
    for fname, q in TARGETS:
        fetch_nasa_sample(fname, q)
