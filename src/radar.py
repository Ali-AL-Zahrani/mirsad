"""Sentinel-1 radar change detection and fusion with the optical alerts (no training).

DEFINITIONS -- fixed on 2026-11-23 before any radar result was computed; not tuned.

  Data        Sentinel-1 GRD IW, dual pol (VV+VH), from CDSE Sentinel Hub: gamma0 terrain-corrected
              backscatter (backCoeff GAMMA0_TERRAIN, orthorectified with COPERNICUS_30 DEM), linear
              power, on the same 10 m UTM grid as the optical data.
  Pairing     Before and after scenes share the same relative orbit and pass direction. Among
              (relative orbit, pass) groups with scenes within +/-S1_SEARCH_DAYS of both optical
              dates, take the group whose nearest scenes minimise |d_before| + |d_after|.
  Filter      Lee filter, 5x5 window, on linear power per band and date.
  Change      d = dB(after) - dB(before) per band; change where |dVV| > 3 dB or |dVH| > 3 dB,
              radar data valid on both dates, and the pixel is not water (SCL class 6) on both
              optical dates (wind changes sea backscatter; that is not land change).
              8-connected objects >= 9 px are kept.
  Agreement   For each optical change object: share of its pixels that are radar change.
              The alert has radar support if agreement >= 25% (same 25% as the strict rule in
              src/severity.py). Source: "both" if supported, else "optical".
  Fusion      On pixels the optical SCL mask removed (cloud, shadow, cirrus, no data), radar change
              is used directly: radar-only objects (>= 9 px) there get source "radar".
              fused = (optical change on optically valid pixels) | (radar change on masked pixels).

Usage:
  python -m src.radar run king_salman_park            # download S1 + change + fusion
  python -m src.radar run the_line_west --data-dir data/test_cases/the_line_west_cloudy_20261023 \\
         --out-dir data/test_cases/the_line_west_cloudy_20261023/outputs --compare
  python -m src.radar summary                          # top-20 agreement on the configured sites
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import rasterio
from scipy import ndimage
from sentinelhub import DataCollection, MimeType, MosaickingOrder, SentinelHubCatalog, SentinelHubRequest

from src import data as D
from src.data import DATA_DIR, ROOT, SCL_INVALID

OUTPUT_DIR = ROOT / "outputs"
S1_SEARCH_DAYS = 45
DB_THRESHOLD = 3.0          # fixed, not tuned
MIN_OBJECT_PX = 9
SUPPORT_FRACTION = 0.25     # fixed, not tuned
LEE_WINDOW = 5
SCL_WATER = 6
EIGHT = np.ones((3, 3), dtype=bool)
SOURCE_AR = {"optical": "بصري", "radar": "رادار", "both": "الاثنين"}

S1_EVALSCRIPT = """
//VERSION=3
function setup() {
  return { input: ["VV", "VH", "dataMask"], output: { bands: 3, sampleType: "FLOAT32" } };
}
function evaluatePixel(s) { return [s.VV, s.VH, s.dataMask]; }
"""
S1_PROCESSING = {"backCoeff": "GAMMA0_TERRAIN", "orthorectify": True, "demInstance": "COPERNICUS_30"}


# ---------------------------------------------------------------- scene pairing + download

def s1_collection(config) -> DataCollection:
    return DataCollection.SENTINEL1_IW.define_from("s1iw_cdse", service_url=config.sh_base_url)


def s1_scenes(catalog, collection, bbox, center: date) -> list[dict]:
    start, end = center - timedelta(days=S1_SEARCH_DAYS), center + timedelta(days=S1_SEARCH_DAYS)
    out = []
    for r in catalog.search(collection, bbox=bbox, time=(start.isoformat(), end.isoformat())):
        p = r["properties"]
        if p.get("sar:instrument_mode") != "IW" or p.get("s1:polarization") != "DV":
            continue
        t = datetime.fromisoformat(p["datetime"].replace("Z", "+00:00"))
        out.append({"id": r["id"], "datetime": t, "relative_orbit": p["sat:relative_orbit"],
                    "orbit_state": p["sat:orbit_state"], "platform": p.get("platform")})
    return out


def choose_pair(before_c: list[dict], after_c: list[dict], before: date, after: date) -> dict:
    """Same (relative orbit, pass) for both dates, minimising |d_before| + |d_after|."""
    def nearest(cands, d):
        return min(cands, key=lambda s: (abs((s["datetime"].date() - d).days), s["datetime"]))

    best = None
    for key in {(s["relative_orbit"], s["orbit_state"]) for s in before_c} & \
               {(s["relative_orbit"], s["orbit_state"]) for s in after_c}:
        b = nearest([s for s in before_c if (s["relative_orbit"], s["orbit_state"]) == key], before)
        a = nearest([s for s in after_c if (s["relative_orbit"], s["orbit_state"]) == key], after)
        db, da = abs((b["datetime"].date() - before).days), abs((a["datetime"].date() - after).days)
        cand = (db + da, max(db, da), key, b, a)
        if best is None or cand[:2] < best[:2]:
            best = cand
    if best is None:
        sys.exit(f"no Sentinel-1 pair with the same relative orbit and pass within +/-{S1_SEARCH_DAYS} days")
    _, _, (orbit, state), b, a = best
    return {"relative_orbit": orbit, "orbit_state": state, "before": b, "after": a}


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


def fetch_s1(site: dict, data_dir: Path, before: date, after: date) -> dict:
    meta_path = data_dir / "s1_pair.json"
    if meta_path.exists() and (data_dir / "s1_before.tif").exists() and (data_dir / "s1_after.tif").exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta["optical_before"] == before.isoformat() and meta["optical_after"] == after.isoformat():
            print(f"[{site['name']}] S1 pair already downloaded ({meta['before']['date']} / {meta['after']['date']})")
            return meta
    config = D.get_config()
    bbox, col = D.site_bbox(site), s1_collection(config)
    cat = SentinelHubCatalog(config=config)
    pair = choose_pair(s1_scenes(cat, col, bbox, before), s1_scenes(cat, col, bbox, after), before, after)
    meta = {"site": site["name"], "optical_before": before.isoformat(), "optical_after": after.isoformat(),
            "relative_orbit": pair["relative_orbit"], "orbit_state": pair["orbit_state"],
            "processing": S1_PROCESSING, "bands": ["VV", "VH", "dataMask"], "units": "linear gamma0"}
    for label in ("before", "after"):
        s = pair[label]
        arr = download_scene(config, col, bbox, s)
        D.save_geotiff(arr, bbox, data_dir / f"s1_{label}.tif", ["VV", "VH", "dataMask"])
        optical = before if label == "before" else after
        meta[label] = {"id": s["id"], "date": s["datetime"].date().isoformat(), "datetime": s["datetime"].isoformat(),
                       "platform": s["platform"], "days_from_optical": (s["datetime"].date() - optical).days,
                       "valid_fraction": round(float(arr[..., 2].mean()), 4)}
        print(f"[{site['name']}] S1 {label}: {s['datetime']:%Y-%m-%d %H:%M} {s['platform']} orbit "
              f"{pair['relative_orbit']} {pair['orbit_state']} ({meta[label]['days_from_optical']:+d} d from optical), "
              f"valid {meta[label]['valid_fraction']:.1%}")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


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


def radar_change(data_dir: Path) -> dict:
    b, a = read(data_dir / "s1_before.tif"), read(data_dir / "s1_after.tif")
    valid = (b[2] > 0) & (a[2] > 0) & np.isfinite(b[:2]).all(0) & np.isfinite(a[:2]).all(0)
    scl_b, scl_a = read(data_dir / "before.tif")[5], read(data_dir / "after.tif")[5]
    water = (scl_b == SCL_WATER) & (scl_a == SCL_WATER)
    d = {}
    for i, band in enumerate(("vv", "vh")):
        d[band] = to_db(lee_filter(a[i], valid)) - to_db(lee_filter(b[i], valid))
    raw = valid & ~water & ((np.abs(d["vv"]) > DB_THRESHOLD) | (np.abs(d["vh"]) > DB_THRESHOLD))
    return {"dvv": np.where(valid, d["vv"], 0), "dvh": np.where(valid, d["vh"], 0), "valid": valid,
            "water": water, "raw": raw, "change": drop_small(raw)}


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
    # reported next to agreement: an unsupported alert outside the radar swath was not contradicted, just not seen
    cover = ndimage.mean(r["valid"].astype(np.float32), labels, index=ids) if ids else []
    per_object = []
    for o, ag, cv in zip(objects["objects"], agree, cover):
        supported = bool(ag >= SUPPORT_FRACTION)
        per_object.append({"id": o["id"], "rank": o["rank"], "area_m2": o["area_m2"],
                           "radar_agreement": round(float(ag), 4), "radar_coverage": round(float(cv), 4),
                           "radar_supported": supported, "source": "both" if supported else "optical"})

    # radar-only objects where the optical mask removed the pixels
    from pyproj import Transformer
    to_wgs = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    ro = drop_small(r["change"] & ~ov)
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
        "radar_valid_fraction": round(float(r["valid"].mean()), 4),
        "water_excluded_fraction": round(float(r["water"].mean()), 4),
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
        # unsupported alerts split by radar coverage of the object (>= 50% of its pixels have radar data)
        "unsupported_radar_saw": sum(not o["radar_supported"] and o["radar_coverage"] >= 0.5 for o in per_object),
        "unsupported_no_radar": sum(not o["radar_supported"] and o["radar_coverage"] < 0.5 for o in per_object),
        f"top{top_k}_covered": sum(o["radar_coverage"] >= 0.5 for o in top),
        f"top{top_k}_supported_of_covered": sum(o["radar_supported"] and o["radar_coverage"] >= 0.5 for o in top),
    }
    np.savez_compressed(out_dir / f"{name}_radar.npz", change=r["change"], dvv=r["dvv"], dvh=r["dvh"],
                        valid=r["valid"], water=r["water"], fused=fused, radar_only=ro,
                        radar_only_labels=rlab.astype(np.int32), optical_valid=ov)
    return {"summary": summary, "objects": per_object, "radar_only": radar_only}


def compare_figure(name: str, data_dir: Path, out_dir: Path, result: dict, s1_meta: dict) -> Path:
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
    labels = np.load(out_dir / f"{name}_objects.npz")["labels"]
    supported_px = np.isin(labels, list(sup))

    left = gray.copy()
    left[masked] = [0.55, 0.55, 0.6]
    left[optical] = [1.0, 0.85, 0.0]
    right = gray.copy()
    right[masked] = [0.55, 0.55, 0.6]
    right[optical & ~supported_px] = [1.0, 0.85, 0.0]
    right[supported_px] = [0.9, 0.2, 0.2]
    right[z["radar_only"]] = [0.2, 0.5, 1.0]
    s = result["summary"]
    fig, ax = plt.subplots(1, 2, figsize=(15, 7.6), dpi=110)
    ax[0].imshow(left)
    ax[0].set_title(f"optical only: {s['optical_change_area_m2'] / 1e4:.1f} ha, {s['all_alerts']} objects")
    ax[1].imshow(right)
    ax[1].set_title(f"fused: {s['fused_change_area_m2'] / 1e4:.1f} ha | radar-supported {s['all_alerts_supported']}"
                    f"/{s['all_alerts']} optical objects | radar-only {s['radar_only_objects']}")
    for x in ax:
        x.axis("off")
    ax[1].legend(handles=[Patch(color=(1.0, 0.85, 0.0), label="optical, no radar support"),
                          Patch(color=(0.9, 0.2, 0.2), label="optical + radar (>= 25% of object)"),
                          Patch(color=(0.2, 0.5, 1.0), label="radar only (optically masked)"),
                          Patch(color=(0.55, 0.55, 0.6), label="optical cloud/shadow mask (SCL)")],
                 loc="lower right", fontsize=8)
    fig.suptitle(f"{name}: optical {s1_meta['optical_before']} -> {s1_meta['optical_after']} | "
                 f"S1 orbit {s1_meta['relative_orbit']} {s1_meta['orbit_state']}, "
                 f"{s1_meta['before']['date']} -> {s1_meta['after']['date']}, |dB| > {DB_THRESHOLD:g}")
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
    r = radar_change(data_dir)
    result = fuse(name, data_dir, out_dir, r)
    result = {"site": name, "definition": __doc__.split("Usage:")[0].strip(), "threshold_db": DB_THRESHOLD,
              "support_fraction": SUPPORT_FRACTION, "s1": s1, **result}
    (out_dir / f"{name}_radar.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    s = result["summary"]
    print(f"[{name}] radar change {s['radar_change_area_m2'] / 1e4:.1f} ha (valid {s['radar_valid_fraction']:.1%}, "
          f"water excluded {s['water_excluded_fraction']:.1%}); optical masked {s['optical_masked_fraction']:.1%}")
    print(f"[{name}] top {s['top20_alerts']}: {s['top20_radar_supported']} radar-supported "
          f"({s['top20_supported_share']:.0%}), median agreement {s['top20_median_agreement']:.0%}; "
          f"all: {s['all_alerts_supported']}/{s['all_alerts']}; radar-only objects {s['radar_only_objects']} "
          f"({s['radar_only_area_m2'] / 1e4:.1f} ha); optical {s['optical_change_area_m2'] / 1e4:.1f} ha -> "
          f"fused {s['fused_change_area_m2'] / 1e4:.1f} ha")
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
        data_dir = (args.data_dir or DATA_DIR / args.site).resolve()
        out_dir = (args.out_dir or OUTPUT_DIR).resolve()
        run(args.site, data_dir, out_dir, args.compare)
    else:
        print(f"{'site':<18}{'S1 pair':<26}{'orbit':<16}{'top20 supported':>17}{'median agr.':>13}{'radar-only':>12}")
        for s in D.load_sites():
            f = OUTPUT_DIR / f"{s['name']}_radar.json"
            if not f.exists():
                print(f"{s['name']:<18}(not run)")
                continue
            r = json.loads(f.read_text(encoding="utf-8"))
            m, x = r["s1"], r["summary"]
            print(f"{s['name']:<18}{m['before']['date'] + ' -> ' + m['after']['date']:<26}"
                  f"{str(m['relative_orbit']) + ' ' + m['orbit_state']:<16}"
                  f"{str(x['top20_radar_supported']) + '/' + str(x['top20_alerts']) + ' (' + format(x['top20_supported_share'], '.0%') + ')':>17}"
                  f"{x['top20_median_agreement']:>13.0%}{x['radar_only_objects']:>12}")


if __name__ == "__main__":
    main()
