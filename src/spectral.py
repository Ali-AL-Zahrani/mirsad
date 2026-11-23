"""NDBI difference with SCL cloud mask: a cheap filter that keeps only pixels that changed.

NDBI = (SWIR1 - NIR) / (SWIR1 + NIR) = (B11 - B08) / (B11 + B08)

Steps per site:
  1. Valid pixels = SCL not in {no data, saturated, cloud shadow, cloud, cirrus} on BOTH dates.
  2. dNDBI = NDBI_after - NDBI_before, minus its median over valid pixels
     (removes a global shift between dates, e.g. season or illumination).
  3. Changed = valid & |dNDBI| > threshold.
  4. Group changed pixels into 8-connected objects (increase and decrease together)
     and drop objects smaller than min_pixels (default 9 px = 30x30 m at 10 m).

Outputs in outputs/:
  <site>_before.png, <site>_after.png
  <site>_change.png           (all changed pixels, before size filter)
  <site>_change_filtered.png  (objects >= min_pixels only)
  <site>_spectral.npz  (dndbi, change, change_filtered, valid arrays for the next stage)
  <site>_spectral.json (numbers printed below)

Usage:  python -m src.spectral                  (all sites, threshold 0.10, min 9 px)
        python -m src.spectral site_1 --threshold 0.15 --min-pixels 16
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import rasterio  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy import ndimage  # noqa: E402

from src.data import DATA_DIR, ROOT, SCL_INVALID, load_sites, pipeline_sites  # noqa: E402

OUTPUT_DIR = ROOT / "outputs"
ATTRIBUTION = "Contains modified Copernicus Sentinel data 2026"
DEFAULT_THRESHOLD = 0.10
DEFAULT_MIN_PIXELS = 9  # 30 x 30 m at 10 m resolution
EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)

# band order written by src/data.py
B02, B03, B04, B08, B11, SCL = range(6)


def load_scene(path: Path) -> tuple[np.ndarray, float]:
    """Return (bands (6, H, W) float32, pixel area in m^2)."""
    with rasterio.open(path) as src:
        arr = src.read().astype(np.float32)
        px_area = abs(src.transform.a * src.transform.e)
    return arr, px_area


def ndbi(arr: np.ndarray) -> np.ndarray:
    nir, swir = arr[B08], arr[B11]
    denom = swir + nir
    return np.where(denom > 0, (swir - nir) / np.where(denom > 0, denom, 1), 0.0).astype(np.float32)


def valid_mask(arr: np.ndarray) -> np.ndarray:
    return ~np.isin(arr[SCL].astype(np.uint8), SCL_INVALID)


def ndbi_change(before: np.ndarray, after: np.ndarray, threshold: float = DEFAULT_THRESHOLD) -> dict:
    valid = valid_mask(before) & valid_mask(after)
    d = ndbi(after) - ndbi(before)
    offset = float(np.median(d[valid])) if valid.any() else 0.0
    d = np.where(valid, d - offset, 0.0).astype(np.float32)
    change = valid & (np.abs(d) > threshold)
    return {"dndbi": d, "valid": valid, "change": change, "offset": offset}


def filter_small_objects(change: np.ndarray, min_pixels: int = DEFAULT_MIN_PIXELS) -> tuple[np.ndarray, int, int]:
    """Drop 8-connected objects smaller than min_pixels. Returns (mask, objects_before, objects_after)."""
    labels, n_before = ndimage.label(change, structure=EIGHT_CONNECTED)
    sizes = np.bincount(labels.ravel())
    keep = sizes >= min_pixels
    keep[0] = False  # background
    return keep[labels], n_before, int(keep.sum())


def true_color(arrs: list[np.ndarray]) -> list[np.ndarray]:
    """RGB images with one shared 2-98% stretch so both dates are visually comparable."""
    rgbs = [np.moveaxis(a[[B04, B03, B02]], 0, -1) for a in arrs]
    stacked = np.concatenate([r.reshape(-1, 3) for r in rgbs])
    lo, hi = np.percentile(stacked, 2, axis=0), np.percentile(stacked, 98, axis=0)
    return [np.clip((r - lo) / np.maximum(hi - lo, 1e-6), 0, 1) for r in rgbs]


def save_png(img: np.ndarray, path: Path, title: str, legend: list[Patch] | None = None) -> None:
    fig, ax = plt.subplots(figsize=(7, 7.4), dpi=120)
    ax.imshow(img, interpolation="nearest")
    ax.set_title(title, fontsize=11)
    ax.axis("off")
    if legend:
        ax.legend(handles=legend, loc="lower right", fontsize=8, framealpha=0.85)
    fig.text(0.5, 0.015, ATTRIBUTION, ha="center", fontsize=8, color="#333333")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


CHANGE_LEGEND = [
    Patch(color=(1.0, 0.1, 0.1), label="NDBI increase"),
    Patch(color=(0.1, 0.8, 1.0), label="NDBI decrease"),
    Patch(color=(0.15, 0.15, 0.15), label="masked (cloud/shadow/no data)"),
]


def change_overlay(rgb_after: np.ndarray, change: np.ndarray, dndbi: np.ndarray, valid: np.ndarray) -> np.ndarray:
    gray = rgb_after.mean(axis=-1, keepdims=True).repeat(3, axis=-1) * 0.8
    img = gray.copy()
    img[~valid] = [0.15, 0.15, 0.15]
    img[change & (dndbi > 0)] = [1.0, 0.1, 0.1]
    img[change & (dndbi < 0)] = [0.1, 0.8, 1.0]
    return img


def process_site(site: dict, threshold: float, min_pixels: int = DEFAULT_MIN_PIXELS) -> dict:
    name = site["name"]
    site_dir = DATA_DIR / name
    before, px_area = load_scene(site_dir / "before.tif")
    after, _ = load_scene(site_dir / "after.tif")
    if before.shape != after.shape:
        raise ValueError(f"[{name}] before {before.shape} and after {after.shape} differ in shape")
    meta_b = json.loads((site_dir / "before.json").read_text(encoding="utf-8"))
    meta_a = json.loads((site_dir / "after.json").read_text(encoding="utf-8"))
    date_b, date_a = meta_b["acquisition_date"], meta_a["acquisition_date"]

    result = ndbi_change(before, after, threshold)
    change, valid, dndbi = result["change"], result["valid"], result["dndbi"]
    kept, n_objects_raw, n_objects_kept = filter_small_objects(change, min_pixels)
    rgb_b, rgb_a = true_color([before, after])

    OUTPUT_DIR.mkdir(exist_ok=True)
    save_png(rgb_b, OUTPUT_DIR / f"{name}_before.png", f"{name} - before - Sentinel-2 {date_b}")
    save_png(rgb_a, OUTPUT_DIR / f"{name}_after.png", f"{name} - after - Sentinel-2 {date_a}")
    save_png(
        change_overlay(rgb_a, change, dndbi, valid),
        OUTPUT_DIR / f"{name}_change.png",
        f"{name} - NDBI change {date_b} -> {date_a} (|dNDBI| > {threshold})",
        legend=CHANGE_LEGEND,
    )
    save_png(
        change_overlay(rgb_a, kept, dndbi, valid),
        OUTPUT_DIR / f"{name}_change_filtered.png",
        f"{name} - NDBI change {date_b} -> {date_a}\n"
        f"|dNDBI| > {threshold}, objects >= {min_pixels} px: {n_objects_kept:,} of {n_objects_raw:,} kept",
        legend=CHANGE_LEGEND,
    )
    np.savez_compressed(OUTPUT_DIR / f"{name}_spectral.npz",
                        dndbi=dndbi, change=change, change_filtered=kept, valid=valid)

    summary = {
        "site": name,
        "before_date": date_b,
        "after_date": date_a,
        "threshold": threshold,
        "median_offset_removed": round(result["offset"], 4),
        "pixel_area_m2": px_area,
        "total_pixels": int(change.size),
        "valid_fraction": round(float(valid.mean()), 4),
        "min_object_pixels": min_pixels,
        "connectivity": 8,
        "raw": {
            "objects": n_objects_raw,
            "changed_pixels": int(change.sum()),
            "changed_area_m2": float(change.sum() * px_area),
            "increase_area_m2": float((change & (dndbi > 0)).sum() * px_area),
            "decrease_area_m2": float((change & (dndbi < 0)).sum() * px_area),
        },
        "filtered": {
            "objects": n_objects_kept,
            "changed_pixels": int(kept.sum()),
            "changed_area_m2": float(kept.sum() * px_area),
            "increase_area_m2": float((kept & (dndbi > 0)).sum() * px_area),
            "decrease_area_m2": float((kept & (dndbi < 0)).sum() * px_area),
            "changed_fraction_of_valid": round(float(kept.sum() / max(valid.sum(), 1)), 4),
        },
    }
    (OUTPUT_DIR / f"{name}_spectral.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="NDBI change filter with SCL cloud mask.")
    parser.add_argument("sites", nargs="*", help="site names (default: all)")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="|dNDBI| threshold")
    parser.add_argument("--min-pixels", type=int, default=DEFAULT_MIN_PIXELS,
                        help="drop change objects smaller than this many pixels")
    args = parser.parse_args()

    sites = [s for s in pipeline_sites() if not args.sites or s["name"] in args.sites]  # test cases are read-only
    w = max([len("site")] + [len(s["name"]) for s in sites]) + 2
    print(f"{'site':<{w}}{'before':<12}{'after':<12}{'valid':>7}{'stage':>10}{'objects':>9}"
          f"{'area ha':>10}{'+NDBI ha':>10}{'-NDBI ha':>10}")
    for site in sites:
        s = process_site(site, args.threshold, args.min_pixels)
        for stage, label in (("raw", "raw"), ("filtered", f">={s['min_object_pixels']} px")):
            r = s[stage]
            lead = (f"{s['site']:<{w}}{s['before_date']:<12}{s['after_date']:<12}{s['valid_fraction']:>7.1%}"
                    if stage == "raw" else " " * (w + 31))
            print(f"{lead}{label:>10}{r['objects']:>9,}{r['changed_area_m2'] / 1e4:>10.2f}"
                  f"{r['increase_area_m2'] / 1e4:>10.2f}{r['decrease_area_m2'] / 1e4:>10.2f}")
    print(f"Images and summaries saved to {OUTPUT_DIR.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
