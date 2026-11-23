"""Sentinel-1 radar change detection and fusion with the optical alerts (no training).

DEFINITIONS -- v3 (see RULES_LOG). Values fixed before computing; never tuned on results.

  Data        Sentinel-1 GRD IW, dual pol (VV+VH), CDSE Sentinel Hub: gamma0 terrain-corrected
              (backCoeff GAMMA0_TERRAIN, COPERNICUS_30 DEM), linear power, 10 m on the optical grid.
  Scenes      Per date, the N_SCENES (3) scenes nearest to the optical date within +/-S1_SEARCH_DAYS
              (30), or, if the date is within 30 days of today, within the RECENT_WINDOW_DAYS (60)
              days up to that date; from ONE (relative orbit, pass) group used for both dates. A group qualifies only
              with >= 3 scenes in each window. A pixel is valid on a date only if all 3 scenes are
              valid there; its value is the per-pixel median (linear) of the 3, to damp soil-moisture
              events and speckle.
  Orbit       Groups are tried in order of date proximity (sum of |days| of the 6 scenes). A group
              is used only if >= MIN_COVERAGE (95%) of the site is valid on both dates (pre-screened
              with catalog footprints, confirmed on the downloaded data masks). If no group reaches
              95%, radar is skipped for the site (status "skipped").
  Filter      Lee filter, 5x5, on the median composites (linear), then dB.
  Water       Water on a date = S1 VV < -18 dB AND optical NDWI = (B03 - B08) / (B03 + B08) > 0
              on that date; excluded if water on either date.
  Change      dVV = dB(after) - dB(before); change where |dVV| > 3 dB, or |dVH| > 3 dB on pixels
              where VH > -25 dB on both dates (below that VH is near the noise floor). Valid, not
              water; 8-connected objects >= 9 px.
  Radiometry  median(VV - VH) in dB over valid land pixels, per date. If the two medians differ by
              more than 2 dB the pair is "unreliable" (results kept, flagged in the UI).
  Agreement   Per optical object: share of its pixels that are radar change; radar support if
              >= 25% (same 25% as the strict rule in src/severity.py). Coverage reported next to it.
  Fusion      On pixels the optical SCL mask removed (cloud, shadow, cirrus, no data), radar change
              is used directly: radar-only objects (>= 9 px) there get source "radar".

RULES_LOG -- every rule change, with the reason. Corrections of definition errors, not tuning.
  v1 2026-11-23  One S1 scene per date (nearest), Lee 5x5, |dVV| or |dVH| > 3 dB, water = SCL 6 on both
                 dates. Result unreliable: King Salman Park's 2019-12-31 scene was anomalous (VV-VH
                 2.1 dB vs ~7.5, likely wet soil); The Line's orbit covered 36% of the site; Sindalah
                 sea mislabelled as cloud by SCL produced false radar alerts.
  v2 2026-11-23  Median of the 3 nearest scenes per date (+/-30 d, same orbit and pass), orbit must
                 cover >= 95% of the site or radar is skipped, change on VV (VH only where > -25 dB),
                 radiometric check |d median(VV-VH)| <= 2 dB, water = VV < -18 dB OR NDWI > 0.
  v3 2026-11-23  (1) Water = VV < -18 dB AND NDWI > 0. Reason: dry desert sand is dark in radar; with
                 OR, VV alone labelled 44.7% of The Line's land (NDWI <= 0, not SCL water) as water
                 (land VV median -16.8 dB, 25th percentile -18.7 dB).
                 (2) If a date is within 30 days of today, use the 3 nearest scenes from the 60 days
                 up to that date instead of +/-30 days. Reason: the window cannot extend into the
                 future; King Salman Park's after date (2026-11-20) had only 2 scenes in +/-30 d
                 because the later half of the window had not happened yet.
                 All other values unchanged (3 dB, -25 dB, -18 dB, 2 dB, 95%, 3 scenes, 9 px, 25%).

Usage:
  python -m src.radar run king_salman_park
  python -m src.radar run the_line_west --data-dir data/test_cases/the_line_west_cloudy_20261023 \\
         --out-dir data/test_cases/the_line_west_cloudy_20261023/outputs --compare
  python -m src.radar summary
"""
from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import rasterio
from scipy import ndimage
from sentinelhub import DataCollection, MimeType, MosaickingOrder, SentinelHubCatalog, SentinelHubRequest

from src import data as D
from src.data import DATA_DIR, ROOT, SCL_INVALID

OUTPUT_DIR = ROOT / "outputs"
METHOD = "median3-v3"
S1_SEARCH_DAYS = 30
RECENT_DAYS = 30            # a date this close to today cannot use a window that reaches past today
RECENT_WINDOW_DAYS = 60     # ... so it uses the 60 days up to the date instead
N_SCENES = 3
MIN_COVERAGE = 0.95
DB_THRESHOLD = 3.0          # fixed, not tuned
VH_MIN_DB = -25.0
WATER_VV_DB = -18.0
RADIOMETRIC_MAX_DIFF_DB = 2.0
MIN_OBJECT_PX = 9
SUPPORT_FRACTION = 0.25     # fixed, not tuned
LEE_WINDOW = 5
EIGHT = np.ones((3, 3), dtype=bool)

S1_EVALSCRIPT = """
//VERSION=3
function setup() {
  return { input: ["VV", "VH", "dataMask"], output: { bands: 3, sampleType: "FLOAT32" } };
}
function evaluatePixel(s) { return [s.VV, s.VH, s.dataMask]; }
"""
S1_PROCESSING = {"backCoeff": "GAMMA0_TERRAIN", "orthorectify": True, "demInstance": "COPERNICUS_30"}


# ---------------------------------------------------------------- scenes, orbit choice, composites

def s1_collection(config) -> DataCollection:
    return DataCollection.SENTINEL1_IW.define_from("s1iw_cdse", service_url=config.sh_base_url)


def search_window(center: date, today: date) -> tuple[date, date]:
    if abs((today - center).days) <= RECENT_DAYS:
        return center - timedelta(days=RECENT_WINDOW_DAYS), center
    return center - timedelta(days=S1_SEARCH_DAYS), center + timedelta(days=S1_SEARCH_DAYS)


def s1_scenes(catalog, collection, bbox, center: date, today: date | None = None) -> list[dict]:
    start, end = search_window(center, today or date.today())
    out = []
    for r in catalog.search(collection, bbox=bbox, time=(start.isoformat(), end.isoformat())):
        p = r["properties"]
        if p.get("sar:instrument_mode") != "IW" or p.get("s1:polarization") != "DV":
            continue
        t = datetime.fromisoformat(p["datetime"].replace("Z", "+00:00"))
        out.append({"id": r["id"], "datetime": t, "relative_orbit": p["sat:relative_orbit"],
                    "orbit_state": p["sat:orbit_state"], "platform": p.get("platform"), "geometry": r.get("geometry")})
    return out


def footprint_coverage(scenes: list[dict], bbox) -> float:
    """Share of the site inside the footprints of ALL scenes (catalog geometry), for pre-screening."""
    from pyproj import Transformer
    from shapely.geometry import box, shape
    from shapely.ops import transform

    aoi = box(bbox.min_x, bbox.min_y, bbox.max_x, bbox.max_y)
    to_utm = Transformer.from_crs("EPSG:4326", bbox.crs.pyproj_crs(), always_xy=True).transform
    inter = aoi
    for s in scenes:
        if not s.get("geometry"):
            return 0.0
        inter = inter.intersection(transform(to_utm, shape(s["geometry"])))
    return inter.area / aoi.area


def candidate_groups(before_c: list[dict], after_c: list[dict], before: date, after: date, bbox) -> list[dict]:
    def nearest(cands, d):
        return sorted(cands, key=lambda s: (abs((s["datetime"].date() - d).days), s["datetime"]))[:N_SCENES]

    groups = []
    for key in {(s["relative_orbit"], s["orbit_state"]) for s in before_c} & \
               {(s["relative_orbit"], s["orbit_state"]) for s in after_c}:
        b = nearest([s for s in before_c if (s["relative_orbit"], s["orbit_state"]) == key], before)
        a = nearest([s for s in after_c if (s["relative_orbit"], s["orbit_state"]) == key], after)
        if len(b) < N_SCENES or len(a) < N_SCENES:
            continue
        cost = sum(abs((s["datetime"].date() - before).days) for s in b) + \
            sum(abs((s["datetime"].date() - after).days) for s in a)
        groups.append({"relative_orbit": key[0], "orbit_state": key[1], "before": b, "after": a, "cost": cost,
                       "footprint_coverage": round(footprint_coverage(b + a, bbox), 4)})
    return sorted(groups, key=lambda g: (g["cost"], -g["footprint_coverage"]))


def download_scene(config, collection, bbox, scene: dict) -> np.ndarray:
    t = scene["datetime"]
    w, h = (round((bbox.max_x - bbox.min_x) / D.RESOLUTION), round((bbox.max_y - bbox.min_y) / D.RESOLUTION))
    req = SentinelHubRequest(
        evalscript=S1_EVALSCRIPT,
        input_data=[SentinelHubRequest.input_data(
            data_collection=collection, time_interval=(t - timedelta(minutes=2), t + timedelta(minutes=2)),
            mosaicking_order=MosaickingOrder.MOST_RECENT, other_args={"processing": S1_PROCESSING})],
        responses=[SentinelHubRequest.output_response("default", MimeType.TIFF)],
        bbox=bbox, size=(w, h), config=config)
    return req.get_data()[0]


def composite(arrays: list[np.ndarray]) -> np.ndarray:
    """(H, W, 3): per-pixel median VV, VH over the scenes; band 3 = 1 where ALL scenes are valid."""
    stack = np.stack(arrays)                                   # (N, H, W, 3)
    valid = (stack[..., 2] > 0).all(0) & np.isfinite(stack[..., :2]).all((0, 3))
    med = np.median(stack[..., :2], axis=0)
    return np.dstack([np.where(valid, med[..., 0], 0), np.where(valid, med[..., 1], 0), valid]).astype(np.float32)


def _scene_info(s: dict, optical: date) -> dict:
    return {"id": s["id"], "date": s["datetime"].date().isoformat(), "datetime": s["datetime"].isoformat(),
            "platform": s["platform"], "days_from_optical": (s["datetime"].date() - optical).days}


def fetch_s1(site: dict, data_dir: Path, before: date, after: date) -> dict:
    meta_path = data_dir / "s1_pair.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        same = (meta.get("method") == METHOD and meta["optical_before"] == before.isoformat()
                and meta["optical_after"] == after.isoformat())
        if same and (meta["status"] == "skipped" or (data_dir / "s1_after.tif").exists()):
            print(f"[{site['name']}] S1 {METHOD} already prepared (status {meta['status']})")
            return meta
    config = D.get_config()
    bbox, col = D.site_bbox(site), s1_collection(config)
    cat = SentinelHubCatalog(config=config)
    today = date.today()
    cands = {lab: s1_scenes(cat, col, bbox, d, today) for lab, d in (("before", before), ("after", after))}
    groups = candidate_groups(cands["before"], cands["after"], before, after, bbox)
    windows = {lab: [w.isoformat() for w in search_window(d, today)] for lab, d in (("before", before), ("after", after))}
    meta = {"site": site["name"], "method": METHOD, "optical_before": before.isoformat(),
            "optical_after": after.isoformat(), "processing": S1_PROCESSING, "n_scenes": N_SCENES,
            "search_days": S1_SEARCH_DAYS, "today": today.isoformat(), "search_windows": windows,
            "min_coverage": MIN_COVERAGE,
            "groups_considered": [{k: g[k] for k in ("relative_orbit", "orbit_state", "cost", "footprint_coverage")}
                                  for g in groups]}
    for g in groups:
        tag = f"orbit {g['relative_orbit']} {g['orbit_state']}"
        if g["footprint_coverage"] < MIN_COVERAGE:
            print(f"[{site['name']}] {tag}: footprints cover {g['footprint_coverage']:.0%} < {MIN_COVERAGE:.0%}, skipped")
            continue
        comps = {lab: composite([download_scene(config, col, bbox, s) for s in g[lab]]) for lab in ("before", "after")}
        cov = float(((comps["before"][..., 2] > 0) & (comps["after"][..., 2] > 0)).mean())
        print(f"[{site['name']}] {tag}: data valid on both dates (all 3 scenes) {cov:.1%}")
        if cov < MIN_COVERAGE:
            continue
        for lab in ("before", "after"):
            D.save_geotiff(comps[lab], bbox, data_dir / f"s1_{lab}.tif", ["VV_median", "VH_median", "valid_all"])
        optical = {"before": before, "after": after}
        meta.update({"status": "ok", "relative_orbit": g["relative_orbit"], "orbit_state": g["orbit_state"],
                     "coverage": round(cov, 4),
                     **{lab: {"scenes": [_scene_info(s, optical[lab]) for s in g[lab]],
                              "date_from": min(s["datetime"] for s in g[lab]).date().isoformat(),
                              "date_to": max(s["datetime"] for s in g[lab]).date().isoformat()}
                        for lab in ("before", "after")}})
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta
    best = max((g["footprint_coverage"] for g in groups), default=None)
    if not groups:  # say which rule failed: too few scenes, or too little coverage
        skip = "too_few_scenes"
        reason = f"no (relative orbit, pass) has >= {N_SCENES} scenes in the search windows of both dates {windows}"
    else:
        skip = "coverage"
        reason = f"no orbit with >= {N_SCENES} scenes per date covers >= {MIN_COVERAGE:.0%} of the site"
    meta.update({"status": "skipped", "skip_reason": skip, "reason": reason, "best_footprint_coverage": best,
                 "scene_counts": {lab: _group_counts(c) for lab, c in cands.items()}})
    for f in ("s1_before.tif", "s1_after.tif"):
        (data_dir / f).unlink(missing_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[{site['name']}] radar skipped: {reason}; scenes per (orbit, pass): {meta['scene_counts']}")
    return meta


def _group_counts(scenes: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for s in scenes:
        k = f"{s['relative_orbit']} {s['orbit_state']}"
        out[k] = out.get(k, 0) + 1
    return out


# ---------------------------------------------------------------- change detection

def lee_filter(img: np.ndarray, valid: np.ndarray, size: int = LEE_WINDOW) -> np.ndarray:
    """Lee filter on linear power: mean + k (x - mean), k = var_local / (var_local + var_global)."""
    x = np.where(valid, img, np.median(img[valid]) if valid.any() else 0).astype(np.float64)
    mean = ndimage.uniform_filter(x, size)
    var = np.maximum(ndimage.uniform_filter(x * x, size) - mean * mean, 0)
    k = var / (var + x[valid].var() + 1e-12)
    return (mean + k * (x - mean)).astype(np.float32)


def to_db(x: np.ndarray) -> np.ndarray:
    return (10 * np.log10(np.maximum(x, 1e-6))).astype(np.float32)


def drop_small(mask: np.ndarray, min_px: int = MIN_OBJECT_PX) -> np.ndarray:
    lab, _ = ndimage.label(mask, structure=EIGHT)
    keep = np.bincount(lab.ravel()) >= min_px
    keep[0] = False
    return keep[lab]


def read(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read().astype(np.float32)


def ndwi(arr: np.ndarray) -> np.ndarray:
    g, nir = arr[1], arr[3]   # B03, B08 in the L2A file
    den = g + nir
    return np.where(den > 0, (g - nir) / np.where(den > 0, den, 1), 0)


def radar_change(data_dir: Path) -> dict:
    b, a = read(data_dir / "s1_before.tif"), read(data_dir / "s1_after.tif")
    valid = (b[2] > 0) & (a[2] > 0)
    db = {(lab, band): to_db(lee_filter(arr[i], valid))
          for lab, arr in (("b", b), ("a", a)) for i, band in enumerate(("vv", "vh"))}
    opt_b, opt_a = read(data_dir / "before.tif"), read(data_dir / "after.tif")
    # water on a date needs BOTH: radar-dark AND optically wet (dry sand is radar-dark too)
    water = ((db["b", "vv"] < WATER_VV_DB) & (ndwi(opt_b) > 0)) | ((db["a", "vv"] < WATER_VV_DB) & (ndwi(opt_a) > 0))
    dvv, dvh = db["a", "vv"] - db["b", "vv"], db["a", "vh"] - db["b", "vh"]
    vh_ok = (db["b", "vh"] > VH_MIN_DB) & (db["a", "vh"] > VH_MIN_DB)
    land = valid & ~water
    raw = land & ((np.abs(dvv) > DB_THRESHOLD) | (vh_ok & (np.abs(dvh) > DB_THRESHOLD)))
    pol_b = float(np.median((db["b", "vv"] - db["b", "vh"])[land])) if land.any() else float("nan")
    pol_a = float(np.median((db["a", "vv"] - db["a", "vh"])[land])) if land.any() else float("nan")
    return {"dvv": np.where(valid, dvv, 0), "dvh": np.where(valid & vh_ok, dvh, 0), "valid": valid, "water": water,
            "vh_used": valid & vh_ok, "raw": raw, "change": drop_small(raw),
            "radiometry": {"median_vv_minus_vh_before_db": round(pol_b, 2), "median_vv_minus_vh_after_db": round(pol_a, 2),
                           "difference_db": round(pol_a - pol_b, 2), "max_difference_db": RADIOMETRIC_MAX_DIFF_DB,
                           "reliable": bool(abs(pol_a - pol_b) <= RADIOMETRIC_MAX_DIFF_DB)}}


# ---------------------------------------------------------------- fusion

def optical_valid(data_dir: Path) -> np.ndarray:
    scl_b, scl_a = read(data_dir / "before.tif")[5], read(data_dir / "after.tif")[5]
    return ~np.isin(scl_b.astype(np.uint8), SCL_INVALID) & ~np.isin(scl_a.astype(np.uint8), SCL_INVALID)


def fuse(name: str, data_dir: Path, out_dir: Path, r: dict, top_k: int = 20) -> dict:
    objects = json.loads((out_dir / f"{name}_objects.json").read_text(encoding="utf-8"))
    labels = np.load(out_dir / f"{name}_objects.npz")["labels"]
    optical_change = np.load(out_dir / f"{name}_model.npz")["change_filtered"]
    ov = optical_valid(data_dir)
    with rasterio.open(data_dir / "before.tif") as src:
        transform, crs = src.transform, src.crs
    px_area = abs(transform.a * transform.e)

    ids = [o["id"] for o in objects["objects"]]
    agree = ndimage.mean(r["change"].astype(np.float32), labels, index=ids) if ids else []
    cover = ndimage.mean(r["valid"].astype(np.float32), labels, index=ids) if ids else []
    per_object = []
    for o, ag, cv in zip(objects["objects"], agree, cover):
        supported = bool(ag >= SUPPORT_FRACTION)
        per_object.append({"id": o["id"], "rank": o["rank"], "area_m2": o["area_m2"],
                           "radar_agreement": round(float(ag), 4), "radar_coverage": round(float(cv), 4),
                           "radar_supported": supported, "source": "both" if supported else "optical"})

    from pyproj import Transformer
    to_wgs = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    ro = drop_small(r["change"] & ~ov)          # water already excluded from radar change
    rlab, n = ndimage.label(ro, structure=EIGHT)
    radar_only = []
    if n:
        rid = list(range(1, n + 1))
        sizes = np.bincount(rlab.ravel())
        cents = ndimage.center_of_mass(ro, rlab, rid)
        mvv = ndimage.mean(np.abs(r["dvv"]), rlab, rid)
        mvh = ndimage.mean(np.abs(r["dvh"]), rlab, rid)
        slices = ndimage.find_objects(rlab)
        for i, (cr, cc), a_vv, a_vh, sl in zip(rid, cents, mvv, mvh, slices):
            lon, lat = to_wgs.transform(*(transform * (cc + 0.5, cr + 0.5)))
            radar_only.append({"id": int(i), "area_m2": float(sizes[i] * px_area), "area_px": int(sizes[i]),
                               "mean_abs_dvv_db": round(float(a_vv), 2), "mean_abs_dvh_db": round(float(a_vh), 2),
                               "centroid_lat": round(lat, 6), "centroid_lon": round(lon, 6),
                               "bbox_rc": [sl[0].start, sl[1].start, sl[0].stop, sl[1].stop], "source": "radar"})
        radar_only.sort(key=lambda x: -x["area_px"])
        for k, x in enumerate(radar_only, 1):
            x["rank"] = f"R{k}"

    fused = (optical_change & ov) | ro
    top = per_object[:top_k]
    summary = {
        "radar_change_area_m2": float(r["change"].sum() * px_area),
        "radar_change_fraction": round(float(r["change"].mean()), 4),
        "radar_valid_fraction": round(float(r["valid"].mean()), 4),
        "water_excluded_fraction": round(float((r["water"] & r["valid"]).mean()), 4),
        "vh_used_fraction": round(float(r["vh_used"].mean()), 4),
        "optical_masked_fraction": round(float((~ov).mean()), 4),
        "optical_change_area_m2": float(optical_change.sum() * px_area),
        "fused_change_area_m2": float(fused.sum() * px_area),
        "radar_only_objects": len(radar_only),
        "radar_only_area_m2": float(ro.sum() * px_area),
        f"top{top_k}_alerts": len(top),
        f"top{top_k}_radar_supported": sum(o["radar_supported"] for o in top),
        f"top{top_k}_supported_share": round(sum(o["radar_supported"] for o in top) / len(top), 4) if top else None,
        f"top{top_k}_median_agreement": round(float(np.median([o["radar_agreement"] for o in top])), 4) if top else None,
        "all_alerts_supported": sum(o["radar_supported"] for o in per_object),
        "all_alerts": len(per_object),
        "unsupported_radar_saw": sum(not o["radar_supported"] and o["radar_coverage"] >= 0.5 for o in per_object),
        "unsupported_no_radar": sum(not o["radar_supported"] and o["radar_coverage"] < 0.5 for o in per_object),
    }
    np.savez_compressed(out_dir / f"{name}_radar.npz", change=r["change"], dvv=r["dvv"], dvh=r["dvh"],
                        valid=r["valid"], water=r["water"], fused=fused, radar_only=ro,
                        radar_only_labels=rlab.astype(np.int32), optical_valid=ov)
    return {"summary": summary, "objects": per_object, "radar_only": radar_only}


def compare_figure(name: str, data_dir: Path, out_dir: Path, result: dict, s1: dict) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    from src import spectral
    b, a = read(data_dir / "before.tif"), read(data_dir / "after.tif")
    _, rgb = spectral.true_color([b, a])
    gray = rgb.mean(-1, keepdims=True).repeat(3, -1) * 0.85
    z = np.load(out_dir / f"{name}_radar.npz")
    optical = np.load(out_dir / f"{name}_model.npz")["change_filtered"]
    masked = ~z["optical_valid"]
    sup = {o["id"] for o in result["objects"] if o["radar_supported"]}
    supported_px = np.isin(np.load(out_dir / f"{name}_objects.npz")["labels"], list(sup))
    left, right = gray.copy(), gray.copy()
    for img in (left, right):
        img[z["water"]] = [0.35, 0.45, 0.6]
        img[masked] = [0.55, 0.55, 0.6]
    left[optical] = [1.0, 0.85, 0.0]
    right[optical & ~supported_px] = [1.0, 0.85, 0.0]
    right[supported_px] = [0.9, 0.2, 0.2]
    right[z["radar_only"]] = [0.2, 0.5, 1.0]
    s, rad = result["summary"], result["radiometry"]
    fig, ax = plt.subplots(1, 2, figsize=(15, 7.6), dpi=110)
    ax[0].imshow(left)
    ax[0].set_title(f"optical only: {s['optical_change_area_m2'] / 1e4:.1f} ha, {s['all_alerts']} objects")
    ax[1].imshow(right)
    ax[1].set_title(f"fused: {s['fused_change_area_m2'] / 1e4:.1f} ha | radar-supported {s['all_alerts_supported']}"
                    f"/{s['all_alerts']} | radar-only {s['radar_only_objects']}")
    for x in ax:
        x.axis("off")
    ax[1].legend(handles=[Patch(color=(1.0, 0.85, 0.0), label="optical, no radar support"),
                          Patch(color=(0.9, 0.2, 0.2), label="optical + radar (>= 25% of object)"),
                          Patch(color=(0.2, 0.5, 1.0), label="radar only (optically masked)"),
                          Patch(color=(0.55, 0.55, 0.6), label="optical cloud/shadow mask (SCL)"),
                          Patch(color=(0.35, 0.45, 0.6), label="water (VV < -18 dB and NDWI > 0)")],
                 loc="lower right", fontsize=8)
    fig.suptitle(f"{name}: optical {s1['optical_before']} -> {s1['optical_after']} | S1 orbit {s1['relative_orbit']} "
                 f"{s1['orbit_state']}, median of 3: {s1['before']['date_from']}..{s1['before']['date_to']} -> "
                 f"{s1['after']['date_from']}..{s1['after']['date_to']} | |dB| > {DB_THRESHOLD:g} | "
                 f"radiometry {'ok' if rad['reliable'] else 'UNRELIABLE'} ({rad['difference_db']:+.1f} dB)")
    fig.text(0.5, 0.012, spectral.ATTRIBUTION, ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    path = out_dir / f"{name}_radar_compare.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# ---------------------------------------------------------------- CLI

def run(name: str, data_dir: Path, out_dir: Path, compare: bool = False) -> dict:
    site = next(s for s in D.load_sites() if s["name"] == name)
    ob = json.loads((data_dir / "before.json").read_text(encoding="utf-8"))
    oa = json.loads((data_dir / "after.json").read_text(encoding="utf-8"))
    before, after = date.fromisoformat(ob["acquisition_date"]), date.fromisoformat(oa["acquisition_date"])
    s1 = fetch_s1(site, data_dir, before, after)
    base = {"site": name, "method": METHOD, "definition": __doc__.split("Usage:")[0].strip(),
            "threshold_db": DB_THRESHOLD, "support_fraction": SUPPORT_FRACTION, "s1": s1}
    if s1["status"] == "skipped":
        result = {**base, "status": "skipped", "reason": s1["reason"]}
        (out_dir / f"{name}_radar.npz").unlink(missing_ok=True)
        (out_dir / f"{name}_radar.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result
    r = radar_change(data_dir)
    result = {**base, "status": "ok" if r["radiometry"]["reliable"] else "unreliable", "radiometry": r["radiometry"],
              **fuse(name, data_dir, out_dir, r)}
    (out_dir / f"{name}_radar.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    s, rad = result["summary"], r["radiometry"]
    print(f"[{name}] status {result['status']}: median VV-VH {rad['median_vv_minus_vh_before_db']} -> "
          f"{rad['median_vv_minus_vh_after_db']} dB ({rad['difference_db']:+.2f}); coverage {s1['coverage']:.1%}; "
          f"water {s['water_excluded_fraction']:.1%}; VH used on {s['vh_used_fraction']:.1%}")
    print(f"[{name}] radar change {s['radar_change_fraction']:.1%} of site ({s['radar_change_area_m2'] / 1e4:.1f} ha); "
          f"top {s['top20_alerts']}: {s['top20_radar_supported']} supported, median agreement "
          f"{s['top20_median_agreement']:.0%}; all {s['all_alerts_supported']}/{s['all_alerts']}; radar-only "
          f"{s['radar_only_objects']} ({s['radar_only_area_m2'] / 1e4:.1f} ha); fused {s['fused_change_area_m2'] / 1e4:.1f} ha")
    if compare:
        print(f"[{name}] saved {compare_figure(name, data_dir, out_dir, result, s1).relative_to(ROOT)}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Sentinel-1 change + fusion with optical alerts.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("site")
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--compare", action="store_true")
    sub.add_parser("summary")
    args = parser.parse_args()
    if args.cmd == "run":
        run(args.site, (args.data_dir or DATA_DIR / args.site).resolve(), (args.out_dir or OUTPUT_DIR).resolve(),
            args.compare)
        return
    print(f"{'site':<18}{'status':<12}{'orbit':<16}{'VV-VH diff':>11}{'radar chg':>10}{'top20 sup.':>11}"
          f"{'median agr.':>12}{'radar-only':>11}")
    for s in D.pipeline_sites():
        f = OUTPUT_DIR / f"{s['name']}_radar.json"
        if not f.exists():
            print(f"{s['name']:<18}(not run)")
            continue
        r = json.loads(f.read_text(encoding="utf-8"))
        if r["status"] == "skipped":
            print(f"{s['name']:<18}{'skipped':<12}{r['reason']}")
            continue
        m, x = r["s1"], r["summary"]
        print(f"{s['name']:<18}{r['status']:<12}{str(m['relative_orbit']) + ' ' + m['orbit_state']:<16}"
              f"{r['radiometry']['difference_db']:>+10.2f} {x['radar_change_fraction']:>9.1%}"
              f"{str(x['top20_radar_supported']) + '/' + str(x['top20_alerts']):>11}"
              f"{x['top20_median_agreement']:>12.0%}{x['radar_only_objects']:>11}")


if __name__ == "__main__":
    main()
