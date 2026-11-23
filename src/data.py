"""Download Sentinel-2 imagery for each site from Copernicus Data Space Ecosystem (CDSE).

For each site and each date (before / after) in config/sites.yaml:
  1. Search the CDSE catalog for scenes within +/- SEARCH_DAYS of the target date.
  2. Try scenes from closest to farthest date; keep the first one whose AOI is
     mostly cloud-free according to the SCL band.
  3. Save a 6-band GeoTIFF (B02, B03, B04, B08, B11, SCL) and a JSON with the
     actual acquisition date and scene id to data/<site>/<label>.tif / .json.
     L2A (surface reflectance) is used for NDBI, the SCL cloud mask and display.
  4. For the same acquisition day, save Sentinel-2 L1C (top of atmosphere) B02, B03, B04, B08
     to data/<site>/<label>_l1c.tif. The change model was trained on OSCD, which is L1C.

Usage:  python -m src.data            (all sites)
        python -m src.data site_1     (one site)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import rasterio
import yaml
from dotenv import load_dotenv
from rasterio.transform import from_bounds
from sentinelhub import (
    BBox,
    DataCollection,
    MimeType,
    MosaickingOrder,
    SentinelHubCatalog,
    SentinelHubRequest,
    SHConfig,
)
from sentinelhub import CRS
from sentinelhub.geo_utils import get_utm_crs, transform_point

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "sites.yaml"
DATA_DIR = ROOT / "data"

TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
BASE_URL = "https://sh.dataspace.copernicus.eu"

RESOLUTION = 10          # metres per pixel
DEFAULT_SIZE_KM = 4.0    # AOI side length if a site has no size_km
SEARCH_DAYS = 30         # search window around each target date
MAX_TILE_CLOUD = 20      # % cloud cover of the whole tile, catalog pre-filter
MAX_AOI_INVALID = 0.05   # accept a scene if <5% of AOI pixels are cloud/shadow/no-data
MAX_TRIES = 6            # max scenes downloaded per date before taking the best one

BANDS = ["B02", "B03", "B04", "B08", "B11", "SCL"]
L1C_BANDS = ["B02", "B03", "B04", "B08"]
SCL_INVALID = (0, 1, 3, 8, 9, 10)  # no data, saturated, cloud shadow, cloud med/high, cirrus

# Optical bands come back as reflectance (0-1), SCL as class number (DN).
EVALSCRIPT = """
//VERSION=3
function setup() {
  return {
    input: ["B02", "B03", "B04", "B08", "B11", "SCL"],
    output: { bands: 6, sampleType: "FLOAT32" }
  };
}
function evaluatePixel(s) {
  return [s.B02, s.B03, s.B04, s.B08, s.B11, s.SCL];
}
"""

# L1C top-of-atmosphere reflectance (0-1), harmonized across processing baselines by Sentinel Hub.
L1C_EVALSCRIPT = """
//VERSION=3
function setup() {
  return {
    input: ["B02", "B03", "B04", "B08", "dataMask"],
    output: { bands: 5, sampleType: "FLOAT32" }
  };
}
function evaluatePixel(s) {
  return [s.B02, s.B03, s.B04, s.B08, s.dataMask];
}
"""


def load_sites(path: Path = CONFIG_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)["sites"]


def pipeline_sites() -> list[dict]:
    """Sites the pipeline may download / recompute: everything except read-only test cases."""
    return [s for s in load_sites() if not s.get("test_case")]


def site_paths(name: str) -> dict:
    """Where a site's files live. Test cases keep their own folder and file prefix
    (e.g. data/test_cases/<case>/ with outputs/<prefix>_*.json); normal sites use data/<name>/ and outputs/<name>_*."""
    site = next((s for s in load_sites() if s["name"] == name), {})
    if site.get("test_case"):
        d = ROOT / site["test_case"]
        return {"data": d, "out": d / "outputs", "prefix": site.get("file_prefix", name), "test_case": True}
    return {"data": DATA_DIR / name, "out": ROOT / "outputs", "prefix": name, "test_case": False}


def get_config() -> SHConfig:
    load_dotenv(ROOT / ".env")
    client_id = os.getenv("SH_CLIENT_ID")
    client_secret = os.getenv("SH_CLIENT_SECRET")
    if not client_id or not client_secret:
        sys.exit("Missing SH_CLIENT_ID / SH_CLIENT_SECRET. Copy .env.example to .env and fill them in.")
    config = SHConfig()
    config.sh_client_id = client_id
    config.sh_client_secret = client_secret
    config.sh_token_url = TOKEN_URL
    config.sh_base_url = BASE_URL
    return config


def s2_collection(config: SHConfig, level: str = "L2A") -> DataCollection:
    base = DataCollection.SENTINEL2_L2A if level == "L2A" else DataCollection.SENTINEL2_L1C
    return base.define_from(f"s2{level.lower()}_cdse", service_url=config.sh_base_url)


def site_bbox(site: dict) -> BBox:
    """Square AOI in the site's UTM zone, centred on lat/lon, snapped to the 10 m grid."""
    lat, lon = float(site["lat"]), float(site["lon"])
    if lat == 0.0 and lon == 0.0:
        sys.exit(f"Site '{site['name']}' still has placeholder coordinates (0, 0) in config/sites.yaml.")
    crs = get_utm_crs(lon, lat)
    x, y = transform_point((lon, lat), CRS.WGS84, crs)
    x, y = round(x / RESOLUTION) * RESOLUTION, round(y / RESOLUTION) * RESOLUTION
    half = float(site.get("size_km", DEFAULT_SIZE_KM)) * 1000 / 2
    return BBox((x - half, y - half, x + half, y + half), crs=crs)


def scene_rules(site: dict, label: str) -> dict:
    """Scene selection thresholds; a site can tighten them per date in sites.yaml, e.g.
    `after_max_tile_cloud: 1` and `after_max_aoi_invalid: 0` (SCL can miss cloud shadows,
    so a near-zero tile cloud cover is the safer test)."""
    return {"max_tile_cloud": float(site.get(f"{label}_max_tile_cloud", MAX_TILE_CLOUD)),
            "max_aoi_invalid": float(site.get(f"{label}_max_aoi_invalid", MAX_AOI_INVALID))}


def find_scenes(catalog: SentinelHubCatalog, collection: DataCollection, bbox: BBox, target: date,
                max_tile_cloud: float = MAX_TILE_CLOUD) -> list[dict]:
    """Scenes around `target`, one per acquisition day, sorted by distance to target
    (ties: lower tile cloud cover, then earlier date)."""
    start, end = target - timedelta(days=SEARCH_DAYS), target + timedelta(days=SEARCH_DAYS)
    results = catalog.search(
        collection,
        bbox=bbox,
        time=(start.isoformat(), end.isoformat()),
        filter=f"eo:cloud_cover <= {max_tile_cloud}",
        fields={"include": ["id", "properties.datetime", "properties.eo:cloud_cover"], "exclude": []},
    )
    by_day: dict[date, dict] = {}
    for r in results:
        day = datetime.fromisoformat(r["properties"]["datetime"].replace("Z", "+00:00")).date()
        cc = r["properties"].get("eo:cloud_cover", 100.0)
        if day not in by_day or cc < by_day[day]["tile_cloud_cover"]:
            by_day[day] = {"date": day, "id": r["id"], "tile_cloud_cover": cc}
    return sorted(by_day.values(), key=lambda s: (abs((s["date"] - target).days), s["tile_cloud_cover"], s["date"]))


def download_day(config: SHConfig, collection: DataCollection, bbox: BBox, day: date,
                 evalscript: str = EVALSCRIPT) -> np.ndarray:
    """Return array (H, W, bands) for a single acquisition day."""
    width, height = (round((bbox.max_x - bbox.min_x) / RESOLUTION), round((bbox.max_y - bbox.min_y) / RESOLUTION))
    request = SentinelHubRequest(
        evalscript=evalscript,
        input_data=[
            SentinelHubRequest.input_data(
                data_collection=collection,
                time_interval=(day.isoformat(), (day + timedelta(days=1)).isoformat()),
                mosaicking_order=MosaickingOrder.LEAST_CC,
            )
        ],
        responses=[SentinelHubRequest.output_response("default", MimeType.TIFF)],
        bbox=bbox,
        size=(width, height),
        config=config,
    )
    return request.get_data()[0]


def invalid_fraction(arr: np.ndarray) -> float:
    scl = arr[..., 5].astype(np.uint8)
    return float(np.isin(scl, SCL_INVALID).mean())


def save_geotiff(arr: np.ndarray, bbox: BBox, path: Path, band_names: list[str] = BANDS) -> None:
    h, w, n = arr.shape
    transform = from_bounds(bbox.min_x, bbox.min_y, bbox.max_x, bbox.max_y, w, h)
    with rasterio.open(
        path, "w", driver="GTiff", height=h, width=w, count=n, dtype="float32",
        crs=bbox.crs.pyproj_crs(), transform=transform, compress="deflate",
    ) as dst:
        dst.write(np.moveaxis(arr.astype(np.float32), -1, 0))
        dst.descriptions = tuple(band_names)


def download_site(site: dict, config: SHConfig, force: bool = False) -> None:
    name = site["name"]
    bbox = site_bbox(site)
    collection = s2_collection(config, "L2A")
    l1c_collection = s2_collection(config, "L1C")
    catalog = SentinelHubCatalog(config=config)
    out_dir = DATA_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)

    for label in ("before", "after"):
        tif_path, meta_path = out_dir / f"{label}.tif", out_dir / f"{label}.json"
        target = date.fromisoformat(str(site[label]))
        rules = scene_rules(site, label)
        meta = None
        if tif_path.exists() and meta_path.exists() and not force:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            same_rules = meta.get("selection_rules", scene_rules({}, label)) == rules
            if meta.get("target_date") == target.isoformat() and same_rules:
                print(f"[{name}] {label}: L2A already downloaded ({meta['acquisition_date']}), skipping")
            else:
                print(f"[{name}] {label}: target date or selection rules changed, re-selecting scene")
                meta = None
        if meta is None:
            meta = download_l2a(name, label, target, config, collection, catalog, bbox, tif_path, rules)
        download_l1c(name, label, meta, config, l1c_collection, bbox, out_dir / f"{label}_l1c.tif", force)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def download_l2a(name: str, label: str, target: date, config: SHConfig, collection: DataCollection,
                 catalog: SentinelHubCatalog, bbox: BBox, tif_path: Path, rules: dict) -> dict:
    """Pick the closest clear L2A scene under `rules`, save it, return its metadata."""
    scenes = find_scenes(catalog, collection, bbox, target, rules["max_tile_cloud"])
    if not scenes:
        sys.exit(f"[{name}] {label}: no scenes within +/-{SEARCH_DAYS} days of {target} "
                 f"with tile cloud cover <= {rules['max_tile_cloud']}%")

    best = None  # (invalid_fraction, scene, array)
    for scene in scenes[:MAX_TRIES]:
        arr = download_day(config, collection, bbox, scene["date"])
        frac = invalid_fraction(arr)
        print(f"[{name}] {label}: {scene['date']} tile cloud {scene['tile_cloud_cover']:.2f}%, "
              f"AOI invalid (cloud/shadow/no-data) = {frac:.2%}")
        if best is None or frac < best[0]:
            best = (frac, scene, arr)
        if frac <= rules["max_aoi_invalid"]:
            break

    frac, scene, arr = best
    rules_met = frac <= rules["max_aoi_invalid"]
    if not rules_met:
        print(f"[{name}] {label}: WARNING no scene met AOI invalid <= {rules['max_aoi_invalid']:.2%}; "
              f"keeping the clearest ({scene['date']}, {frac:.2%})")
    save_geotiff(arr, bbox, tif_path)
    meta = {
        "site": name,
        "label": label,
        "processing_level": "L2A",
        "target_date": target.isoformat(),
        "acquisition_date": scene["date"].isoformat(),
        "scene_id": scene["id"],
        "tile_cloud_cover_pct": scene["tile_cloud_cover"],
        "aoi_invalid_fraction": round(frac, 4),
        "selection_rules": rules,
        "selection_rules_met": rules_met,
        "crs": f"EPSG:{bbox.crs.epsg}",
        "bbox": list(bbox),
        "resolution_m": RESOLUTION,
        "bands": BANDS,
    }
    print(f"[{name}] {label}: saved {tif_path.relative_to(ROOT)} (acquired {scene['date']})")
    return meta


def download_l1c(name: str, label: str, meta: dict, config: SHConfig, collection: DataCollection,
                 bbox: BBox, path: Path, force: bool) -> None:
    """L1C B02 B03 B04 B08 for the same day as the L2A scene, on the same grid. Updates `meta`."""
    day = meta["acquisition_date"]
    if path.exists() and not force and meta.get("l1c", {}).get("acquisition_date") == day:
        print(f"[{name}] {label}: L1C already downloaded ({day}), skipping")
        return
    arr = download_day(config, collection, bbox, date.fromisoformat(day), L1C_EVALSCRIPT)
    covered = float(arr[..., 4].mean())
    if covered < 0.99:
        sys.exit(f"[{name}] {label}: L1C for {day} covers only {covered:.1%} of the AOI")
    save_geotiff(arr[..., :4], bbox, path, L1C_BANDS)
    meta["l1c"] = {"file": path.name, "acquisition_date": day, "bands": L1C_BANDS,
                   "processing_level": "L1C (top of atmosphere reflectance, harmonized)"}
    print(f"[{name}] {label}: saved {path.relative_to(ROOT)} (L1C, acquired {day})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Sentinel-2 imagery for configured sites.")
    parser.add_argument("sites", nargs="*", help="site names (default: all)")
    parser.add_argument("--force", action="store_true", help="re-download even if files exist")
    args = parser.parse_args()

    config = get_config()
    sites = [s for s in pipeline_sites() if not args.sites or s["name"] in args.sites]  # test cases are read-only
    for site in sites:
        download_site(site, config, force=args.force)


if __name__ == "__main__":
    main()
