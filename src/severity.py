"""Group model change pixels into objects, score each object's severity, and rank them.

DEFINITIONS -- fixed on 2026-11-23 before any severity results were computed; not tuned.

  Object      8-connected component of (p_change > threshold) with >= min_px pixels.
              threshold and min_px come from models/fc_siam_diff_4band_config.json (0.15, 9 px).
  Severity    severity = mean_confidence * log10(area_m2)
              mean_confidence = mean model p(change) over the object's pixels.
              log10 keeps one huge object from dominating: 900 m2 -> 2.95, 1 km2 -> 6.0.
  Rank        descending severity; ties broken by larger area.

  Evaluation  Precision@K, K in {10, 20}, per OSCD test image:
              take that image's predicted objects ranked by severity, keep the top K
              (all of them if the image has fewer than K), and count the fraction that are
              correct. Two rules for "correct", both reported side by side:
                lenient  the object overlaps any ground-truth change pixel (the same rule as
                         object precision in src/model.py);
                strict   at least 25% of the object's pixels are ground-truth change
                         (GT change pixels inside the object / object pixels >= 0.25).
                         The 25% is fixed here and not tuned.
              Reported per image, as the mean over the 10 images, and pooled (sum correct /
              sum considered). Shown next to each image's overall object precision (what a
              random ranking would give on average) and the overall false alarm rate
              (1 - pooled object precision over all objects), under the same rule.

Usage:
  python -m src.severity eval                 # Precision@10/@20 on OSCD test
  python -m src.severity site king_salman_park
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from scipy import ndimage

from src.data import DATA_DIR, ROOT

OUTPUT_DIR = ROOT / "outputs"
EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)
TOP_K = (10, 20)
STRICT_GT_FRACTION = 0.25  # fixed before computing results; not tuned
RULES = ("lenient", "strict")


# Display tiers for the UI (colours / legend). Fixed on 2026-11-23, not validated against ground truth.
# For scale: 1 ha at 80% confidence -> 3.2; 3 ha at 75% -> 3.4; 900 m2 at 100% -> 2.95.
SEVERITY_TIERS = (("high", 3.5), ("medium", 2.5), ("low", float("-inf")))
SEVERITY_TIER_AR = {"high": "عالية", "medium": "متوسطة", "low": "منخفضة"}


def severity_score(mean_confidence: float, area_m2: float) -> float:
    return float(mean_confidence * np.log10(area_m2))


def severity_tier(score: float) -> str:
    return next(name for name, lower in SEVERITY_TIERS if score >= lower)


def extract_objects(prob: np.ndarray, threshold: float, min_px: int, px_area_m2: float,
                    valid: np.ndarray | None = None) -> tuple[np.ndarray, list[dict]]:
    """Return (label image, objects ranked by severity). Labels in the image are object ids."""
    mask = prob > threshold
    if valid is not None:
        mask &= valid
    labels, n = ndimage.label(mask, structure=EIGHT_CONNECTED)
    if n == 0:
        return labels, []
    sizes = np.bincount(labels.ravel())
    ids = np.flatnonzero(sizes >= min_px)
    ids = ids[ids > 0]
    keep = np.zeros(n + 1, dtype=bool)
    keep[ids] = True
    labels = np.where(keep[labels], labels, 0)
    if len(ids) == 0:
        return labels, []

    means = ndimage.mean(prob, labels, index=ids)
    maxes = ndimage.maximum(prob, labels, index=ids)
    centroids = ndimage.center_of_mass(mask, labels, index=ids)
    slices = ndimage.find_objects(labels)
    objects = []
    for oid, mean_c, max_c, (cr, cc) in zip(ids, means, maxes, centroids):
        area_m2 = float(sizes[oid] * px_area_m2)
        sl = slices[oid - 1]
        objects.append({
            "id": int(oid),
            "area_px": int(sizes[oid]),
            "area_m2": area_m2,
            "mean_confidence": round(float(mean_c), 4),
            "max_confidence": round(float(max_c), 4),
            "severity": round(severity_score(float(mean_c), area_m2), 4),
            "centroid_rc": [round(float(cr), 1), round(float(cc), 1)],
            "bbox_rc": [sl[0].start, sl[1].start, sl[0].stop, sl[1].stop],
        })
    objects.sort(key=lambda o: (-o["severity"], -o["area_px"]))
    for rank, o in enumerate(objects, 1):
        o["rank"] = rank
    return labels, objects


def precision_at_k(objects: list[dict], correct: dict[int, bool], k: int) -> tuple[int, int]:
    """(correct, considered) among the top-k ranked objects."""
    top = objects[:k]
    return sum(correct[o["id"]] for o in top), len(top)


# ---------------------------------------------------------------- OSCD evaluation

def evaluate_oscd() -> None:
    import torch

    from src import model as M

    config = json.loads(M.CONFIG_PATH.read_text(encoding="utf-8"))
    threshold, min_px = config["threshold"], config["min_px"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_file = M.deployed_model(config)
    net = M.load_model(model_file, device)
    items = M.load_oscd("test")

    rows = []
    for it in items:
        gt = it["mask"].astype(bool)
        prob = M.predict_proba(net, it["img1"], it["img2"], device)
        labels, objects = extract_objects(prob, threshold, min_px, px_area_m2=100.0)
        ids = [o["id"] for o in objects]
        gt_px = ndimage.sum(gt, labels, index=ids) if ids else []
        correct = {
            "lenient": {o["id"]: bool(g > 0) for o, g in zip(objects, gt_px)},
            "strict": {o["id"]: bool(g / o["area_px"] >= STRICT_GT_FRACTION) for o, g in zip(objects, gt_px)},
        }
        row = {"name": it["name"], "objects": len(objects)}
        for rule in RULES:
            row[rule] = {"correct": sum(correct[rule].values()),
                         **{f"p@{k}": precision_at_k(objects, correct[rule], k) for k in TOP_K}}
        rows.append(row)

    def frac(a: int, b: int) -> float:
        return a / b if b else float("nan")

    print(f"model {model_file.name}, threshold {threshold}, min {min_px} px; "
          f"severity = mean_confidence * log10(area_m2)")
    print(f"lenient = overlaps any GT pixel | strict = >= {STRICT_GT_FRACTION:.0%} of object pixels are GT\n")
    head = "".join(f"{f'{rule} P':>11}{'P@10':>13}{'P@20':>13}" for rule in RULES)
    print(f"{'image':<9}{'objects':>8}{head}")
    for r in rows:
        cells = "".join(f"{frac(r[rule]['correct'], r['objects']):>11.3f}"
                        + "".join(f"{frac(*r[rule][f'p@{k}']):>8.3f} ({r[rule][f'p@{k}'][1]:>2})" for k in TOP_K)
                        for rule in RULES)
        print(f"{r['name']:<9}{r['objects']:>8}{cells}")

    total_obj = sum(r["objects"] for r in rows)
    summary = {"model": model_file.name, "threshold": threshold, "min_px": min_px,
               "severity": "mean_confidence * log10(area_m2)", "total_objects": total_obj,
               "strict_gt_fraction": STRICT_GT_FRACTION}
    for rule in RULES:
        total_correct = sum(r[rule]["correct"] for r in rows)
        s = {"overall_precision_pooled": round(frac(total_correct, total_obj), 4),
             "overall_false_alarm_rate": round(1 - frac(total_correct, total_obj), 4),
             "overall_precision_mean_per_image": round(float(np.mean(
                 [frac(r[rule]["correct"], r["objects"]) for r in rows])), 4)}
        for k in TOP_K:
            c, n = sum(r[rule][f"p@{k}"][0] for r in rows), sum(r[rule][f"p@{k}"][1] for r in rows)
            s[f"precision_at_{k}_mean_per_image"] = round(float(np.mean([frac(*r[rule][f"p@{k}"]) for r in rows])), 4)
            s[f"precision_at_{k}_pooled"] = round(frac(c, n), 4)
            s[f"false_alarm_rate_top_{k}_pooled"] = round(1 - frac(c, n), 4)
        summary[rule] = s

    print(f"\n{'':<20}" + "".join(f"{rule + ' mean/img':>16}{'pooled':>9}{'FA pooled':>11}" for rule in RULES))
    lines = [("all objects", "overall_precision_mean_per_image", "overall_precision_pooled", "overall_false_alarm_rate")]
    lines += [(f"top {k} by severity", f"precision_at_{k}_mean_per_image", f"precision_at_{k}_pooled",
               f"false_alarm_rate_top_{k}_pooled") for k in TOP_K]
    for label, mean_key, pooled_key, fa_key in lines:
        print(f"{label:<20}" + "".join(f"{summary[rule][mean_key]:>16.3f}{summary[rule][pooled_key]:>9.3f}"
                                       f"{summary[rule][fa_key]:>11.1%}" for rule in RULES))

    OUTPUT_DIR.mkdir(exist_ok=True)
    out = {"definition": __doc__.split("Usage:")[0].strip(), "summary": summary,
           "per_image": [{"name": r["name"], "objects": r["objects"],
                          **{rule: {"correct": r[rule]["correct"],
                                    **{f"p@{k}": list(r[rule][f"p@{k}"]) for k in TOP_K}} for rule in RULES}}
                         for r in rows]}
    (OUTPUT_DIR / "severity_oscd_eval.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nsaved outputs/severity_oscd_eval.json")


# ---------------------------------------------------------------- site ranking

def rank_site(name: str, top_n: int = 10) -> None:
    import matplotlib.pyplot as plt
    import rasterio
    from pyproj import Transformer

    from src import model as M
    from src import spectral

    config = json.loads(M.CONFIG_PATH.read_text(encoding="utf-8"))
    threshold, min_px = config["threshold"], config["min_px"]
    model_info = json.loads((OUTPUT_DIR / f"{name}_model.json").read_text(encoding="utf-8"))
    expected = M.deployed_model(config).name
    if model_info["model"] != expected:
        raise RuntimeError(f"outputs/{name}_model.npz was made by {model_info['model']}, expected {expected}; "
                           f"run `python -m src.model predict {name}` first")
    prob = np.load(OUTPUT_DIR / f"{name}_model.npz")["prob"]

    site_dir = DATA_DIR / name
    with rasterio.open(site_dir / "before.tif") as src:
        before = src.read().astype(np.float32)
        transform, crs = src.transform, src.crs
    with rasterio.open(site_dir / "after.tif") as src:
        after = src.read().astype(np.float32)
    valid = spectral.valid_mask(before) & spectral.valid_mask(after)
    px_area = abs(transform.a * transform.e)

    labels, objects = extract_objects(prob, threshold, min_px, px_area, valid)
    to_wgs84 = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    for o in objects:
        r, c = o["centroid_rc"]
        x, y = transform * (c + 0.5, r + 0.5)
        lon, lat = to_wgs84.transform(x, y)
        o["centroid_lat"], o["centroid_lon"] = round(lat, 6), round(lon, 6)

    meta = {k: model_info[k] for k in ("before_date", "after_date", "model", "threshold", "min_object_pixels")}
    result = {"site": name, **meta, "severity": "mean_confidence * log10(area_m2)",
              "n_objects": len(objects), "total_area_m2": float(sum(o["area_m2"] for o in objects)),
              "objects": objects}
    (OUTPUT_DIR / f"{name}_objects.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.savez_compressed(OUTPUT_DIR / f"{name}_objects.npz", labels=labels.astype(np.int32))

    print(f"{name}: {len(objects)} objects, {result['total_area_m2'] / 1e4:.1f} ha "
          f"({meta['before_date']} -> {meta['after_date']})")
    print(f"{'rank':>4}{'area ha':>10}{'mean conf':>11}{'severity':>10}{'lat':>12}{'lon':>12}")
    for o in objects[:top_n]:
        print(f"{o['rank']:>4}{o['area_m2'] / 1e4:>10.2f}{o['mean_confidence']:>11.3f}{o['severity']:>10.3f}"
              f"{o['centroid_lat']:>12.5f}{o['centroid_lon']:>12.5f}")

    # map: objects coloured by severity, top N labelled with their rank
    _, rgb_a = spectral.true_color([before, after])
    gray = rgb_a.mean(axis=-1)
    sev_img = np.full(labels.shape, np.nan, dtype=np.float32)
    for o in objects:
        sev_img[labels == o["id"]] = o["severity"]
    fig, ax = plt.subplots(figsize=(7.5, 7.8), dpi=120)
    ax.imshow(gray, cmap="gray", vmin=0, vmax=1)
    im = ax.imshow(sev_img, cmap="plasma", interpolation="nearest")
    for o in objects[:top_n]:
        r, c = o["centroid_rc"]
        ax.text(c, r, str(o["rank"]), color="white", fontsize=9, fontweight="bold", ha="center", va="center",
                bbox={"boxstyle": "circle,pad=0.2", "fc": "black", "ec": "white", "lw": 0.8})
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="severity = mean conf x log10(area m2)")
    ax.set_title(f"{name} - ranked change objects {meta['before_date']} -> {meta['after_date']}\n"
                 f"{len(objects)} objects, top {top_n} labelled", fontsize=11)
    ax.axis("off")
    fig.text(0.5, 0.015, spectral.ATTRIBUTION, ha="center", fontsize=8, color="#333333")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUTPUT_DIR / f"{name}_severity.png")
    plt.close(fig)
    print(f"saved outputs/{name}_objects.json, outputs/{name}_objects.npz (label map), outputs/{name}_severity.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Severity scoring and ranking of change objects.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("eval")
    s = sub.add_parser("site")
    s.add_argument("name")
    args = parser.parse_args()
    evaluate_oscd() if args.cmd == "eval" else rank_site(args.name)


if __name__ == "__main__":
    main()
