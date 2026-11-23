"""FC-Siam-diff change detection (Daudt, Le Saux, Boulch, 2018) trained on OSCD.

Only 4 bands are used -- B02, B03, B04, B08 at 10 m. OSCD is Sentinel-2 L1C (top of
atmosphere), so site inference also uses L1C (data/<site>/<label>_l1c.tif from src/data.py).
Each image is standardized per band, per date.

Data: data/oscd/{train,test}.parquet from the Hugging Face mirror blanchon/OSCD_MSI
(13 bands, order B01 B02 B03 B04 B05 B06 B07 B08 B8A B09 B10 B11 B12).

Protocol (no tuning on the OSCD test split):
  - 3 of the 14 OSCD train pairs (VAL_IDX, fixed with seed 0) are held out as validation.
  - Every choice (augmentation, class weights, threshold, min object size) is made on validation by `tune`
    and written to models/fc_siam_diff_4band_config.json.
  - `eval` runs the chosen configuration on the test split once.
  - `train --all` then retrains with the chosen settings on all 14 train pairs (validation was only
    for choosing settings) -> models/fc_siam_diff_4band_final.pt; `eval --final` tests it once.

Usage:
  python -m src.model train --augment / --no-augment  [--weights full|sqrt] [--all]
  python -m src.model tune
  python -m src.model eval [--final]
  python -m src.model predict king_salman_park
"""
from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

from src.data import DATA_DIR, ROOT

OSCD_DIR = DATA_DIR / "oscd"
MODELS_DIR = ROOT / "models"
CONFIG_PATH = MODELS_DIR / "fc_siam_diff_4band_config.json"
OUTPUT_DIR = ROOT / "outputs"

OSCD_BANDS = [1, 2, 3, 7]   # B02 B03 B04 B08 in the 13-band OSCD stack
L1C_BANDS = [0, 1, 2, 3]    # B02 B03 B04 B08 in data/<site>/<label>_l1c.tif
GT_MIN_PX = 9               # GT objects smaller than 30x30 m are not counted (our constraint)
EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)

VAL_IDX = (7, 8, 10)        # sorted(np.random.default_rng(0).choice(14, 3, replace=False))
RECALL_FLOOR = 0.75         # object-level recall constraint when choosing threshold / min size
THRESHOLDS = [round(t, 2) for t in np.arange(0.05, 0.96, 0.05)]
MIN_SIZES = [9, 16, 25, 36, 49, 64]

# training hyper-parameters (fixed in advance)
PATCH = 128
BATCH = 32
EPOCHS = 50
STEPS_PER_EPOCH = 64
LR = 1e-3
SEED = 0


FINAL_MODEL = "fc_siam_diff_4band_final.pt"


def deployed_model(config: dict) -> Path:
    """Final model (all 14 pairs) if trained, else the validation-selection model."""
    final = MODELS_DIR / FINAL_MODEL
    return final if final.exists() else MODELS_DIR / config["model"]


def model_path(augment: bool, weights: str = "full") -> Path:
    return MODELS_DIR / f"fc_siam_diff_4band_{'aug' if augment else 'noaug'}_{weights}.pt"


def class_weights(f_change: float, mode: str) -> list[float]:
    """full: Daudt et al. inverse frequency [2f, 2(1-f)], ratio (1-f)/f.
    sqrt: same total (2) but the change/no-change ratio is sqrt((1-f)/f)."""
    if mode == "full":
        return [2 * f_change, 2 * (1 - f_change)]
    ratio = ((1 - f_change) / f_change) ** 0.5
    return [2 / (1 + ratio), 2 * ratio / (1 + ratio)]


# ---------------------------------------------------------------- data

def standardize(img: np.ndarray) -> np.ndarray:
    """Per-band zero mean / unit std over one image (C, H, W)."""
    img = img.astype(np.float32)
    mean = img.mean(axis=(1, 2), keepdims=True)
    std = img.std(axis=(1, 2), keepdims=True)
    return (img - mean) / np.maximum(std, 1e-6)


def _array3d(scalar) -> np.ndarray:
    """pyarrow list<list<list<uint16>>> scalar -> numpy (C, H, W) without going through Python lists."""
    bands = scalar.values                 # C lists of rows
    rows = bands.flatten()                # C*H lists of pixels
    pixels = rows.flatten().to_numpy(zero_copy_only=False)
    c, h = len(bands), len(rows) // len(bands)
    return pixels.reshape(c, h, -1)


def load_oscd(split: str) -> list[dict]:
    table = pq.read_table(OSCD_DIR / f"{split}.parquet", columns=["image1", "image2", "mask"])
    items = []
    for i in range(table.num_rows):
        mask_struct = table.column("mask")[i].as_py()
        mask = (np.array(Image.open(io.BytesIO(mask_struct["bytes"]))) > 0).astype(np.uint8)
        img1 = _array3d(table.column("image1")[i])[OSCD_BANDS]
        img2 = _array3d(table.column("image2")[i])[OSCD_BANDS]
        name = Path(mask_struct.get("path") or f"{split}_{i}").stem
        items.append({"name": name, "img1": standardize(img1), "img2": standardize(img2), "mask": mask})
    return items


def load_train_val() -> tuple[list[dict], list[dict]]:
    items = load_oscd("train")
    return [it for i, it in enumerate(items) if i not in VAL_IDX], [items[i] for i in VAL_IDX]


# ---------------------------------------------------------------- model

def _cbr(cin: int, cout: int) -> list[nn.Module]:
    return [nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True), nn.Dropout2d(0.2)]


class FCSiamDiff(nn.Module):
    """Shared encoder on both dates; decoder skips are |enc(t1) - enc(t2)|."""

    def __init__(self, in_ch: int = 4, n_classes: int = 2):
        super().__init__()
        self.enc1 = nn.Sequential(*_cbr(in_ch, 16), *_cbr(16, 16))
        self.enc2 = nn.Sequential(*_cbr(16, 32), *_cbr(32, 32))
        self.enc3 = nn.Sequential(*_cbr(32, 64), *_cbr(64, 64), *_cbr(64, 64))
        self.enc4 = nn.Sequential(*_cbr(64, 128), *_cbr(128, 128), *_cbr(128, 128))

        def up(c: int) -> nn.ConvTranspose2d:
            return nn.ConvTranspose2d(c, c, 3, stride=2, padding=1, output_padding=1)

        self.up4, self.dec4 = up(128), nn.Sequential(*_cbr(256, 128), *_cbr(128, 128), *_cbr(128, 64))
        self.up3, self.dec3 = up(64), nn.Sequential(*_cbr(128, 64), *_cbr(64, 64), *_cbr(64, 32))
        self.up2, self.dec2 = up(32), nn.Sequential(*_cbr(64, 32), *_cbr(32, 16))
        self.up1 = up(16)
        self.dec1 = nn.Sequential(*_cbr(32, 16), nn.Conv2d(16, n_classes, 3, padding=1))

    def _encode(self, x: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        skips = []
        for enc in (self.enc1, self.enc2, self.enc3, self.enc4):
            x = enc(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        return skips, x

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        s1, _ = self._encode(x1)
        s2, x = self._encode(x2)
        for upc, dec, a, b in zip((self.up4, self.up3, self.up2, self.up1),
                                  (self.dec4, self.dec3, self.dec2, self.dec1),
                                  reversed(s1), reversed(s2)):
            x = dec(torch.cat([upc(x), torch.abs(a - b)], dim=1))
        return x  # logits (N, 2, H, W)


# ---------------------------------------------------------------- training

def _random_batch(gpu: list[tuple], probs: np.ndarray, rng: np.random.Generator, augment: bool):
    x1s, x2s, ys = [], [], []
    for idx in rng.choice(len(gpu), size=BATCH, p=probs):
        a, b, m = gpu[idx]
        h, w = m.shape
        r, c = rng.integers(0, h - PATCH + 1), rng.integers(0, w - PATCH + 1)
        p1, p2, pm = a[:, r:r + PATCH, c:c + PATCH], b[:, r:r + PATCH, c:c + PATCH], m[r:r + PATCH, c:c + PATCH]
        if augment:
            k = int(rng.integers(0, 4))  # rot90 x hflip = all 8 orientations
            p1, p2, pm = (torch.rot90(t, k, dims=(-2, -1)) for t in (p1, p2, pm))
            if rng.random() < 0.5:
                p1, p2, pm = (torch.flip(t, dims=(-1,)) for t in (p1, p2, pm))
            if rng.random() < 0.5:  # change is symmetric in time
                p1, p2 = p2, p1
        x1s.append(p1), x2s.append(p2), ys.append(pm)
    return torch.stack(x1s), torch.stack(x2s), torch.stack(ys).long()


def train(augment: bool, weights_mode: str = "full", all_pairs: bool = False) -> None:
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}  augment={augment} weights={weights_mode}")

    items, val = (load_oscd("train"), []) if all_pairs else load_train_val()
    print(f"train pairs: {[it['name'] for it in items]}\nval pairs (held out): {[it['name'] for it in val]}")
    gpu = [(torch.from_numpy(it["img1"]).to(device), torch.from_numpy(it["img2"]).to(device),
            torch.from_numpy(it["mask"]).to(device)) for it in items]
    areas = np.array([it["mask"].size for it in items], dtype=np.float64)
    probs = areas / areas.sum()

    f_change = sum(int(it["mask"].sum()) for it in items) / areas.sum()
    weights = torch.tensor(class_weights(f_change, weights_mode), dtype=torch.float32, device=device)
    print(f"train: {len(items)} pairs, {int(areas.sum()):,} px, change fraction {f_change:.3%}, "
          f"class weights {[round(w, 4) for w in weights.tolist()]} (ratio {weights[1].item() / weights[0].item():.1f})")

    model = FCSiamDiff(in_ch=len(OSCD_BANDS)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.95)

    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for _ in range(STEPS_PER_EPOCH):
            x1, x2, y = _random_batch(gpu, probs, rng, augment)
            loss = F.cross_entropy(model(x1, x2), y, weight=weights)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        sched.step()
        if epoch == 1 or epoch % 10 == 0:
            print(f"epoch {epoch:3d}/{EPOCHS}  loss {total / STEPS_PER_EPOCH:.4f}  {time.time() - t0:6.1f}s", flush=True)

    MODELS_DIR.mkdir(exist_ok=True)
    path = MODELS_DIR / FINAL_MODEL if all_pairs else model_path(augment, weights_mode)
    torch.save({"state_dict": model.state_dict(), "bands": ["B02", "B03", "B04", "B08"], "augment": augment,
                "weights": weights_mode, "class_weights": weights.tolist(),
                "epochs": EPOCHS, "val_idx": [] if all_pairs else list(VAL_IDX), "train_seconds": round(time.time() - t0, 1)}, path)
    print(f"saved {path.relative_to(ROOT)}  (training took {time.time() - t0:.1f}s)")


# ---------------------------------------------------------------- inference + metrics

def load_model(path: Path, device: torch.device) -> FCSiamDiff:
    ckpt = torch.load(path, map_location=device)
    model = FCSiamDiff(in_ch=len(ckpt["bands"])).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()


@torch.no_grad()
def predict_proba(model: FCSiamDiff, img1: np.ndarray, img2: np.ndarray, device: torch.device) -> np.ndarray:
    """Change probability (H, W) for standardized (C, H, W) images."""
    _, h, w = img1.shape
    ph, pw = (-h) % 16, (-w) % 16
    x1 = F.pad(torch.from_numpy(img1)[None].to(device), (0, pw, 0, ph), mode="reflect")
    x2 = F.pad(torch.from_numpy(img2)[None].to(device), (0, pw, 0, ph), mode="reflect")
    return torch.softmax(model(x1, x2), dim=1)[0, 1, :h, :w].cpu().numpy()


def drop_small(mask: np.ndarray, min_px: int) -> np.ndarray:
    labels, _ = ndimage.label(mask, structure=EIGHT_CONNECTED)
    keep = np.bincount(labels.ravel()) >= min_px
    keep[0] = False
    return keep[labels]


def object_counts(pred_obj: np.ndarray, gt: np.ndarray) -> dict:
    """Object-level matching on 8-connected objects. `pred_obj` is already size-filtered.

    - GT objects: components of gt with >= GT_MIN_PX pixels. Detected if any predicted-object
      pixel falls inside it.
    - Predicted objects: correct if they overlap any GT change pixel (any size); else false alarm.
    """
    gt_lab, _ = ndimage.label(gt, structure=EIGHT_CONNECTED)
    gt_sizes = np.bincount(gt_lab.ravel())
    pr_lab, n_pr = ndimage.label(pred_obj, structure=EIGHT_CONNECTED)
    big_gt = np.flatnonzero(gt_sizes >= GT_MIN_PX)
    big_gt = big_gt[big_gt > 0]
    detected = int(np.isin(big_gt, np.unique(gt_lab[pred_obj & (gt_lab > 0)])).sum())
    correct = len(np.unique(pr_lab[(pr_lab > 0) & (gt > 0)]))
    return {"gt_objects": int(len(big_gt)), "gt_detected": detected, "pred_objects": int(n_pr), "pred_correct": correct}


def _prf(p_num: int, p_den: int, r_num: int, r_den: int) -> dict:
    p = p_num / p_den if p_den else 0.0
    r = r_num / r_den if r_den else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0}


def score(probs: list[np.ndarray], gts: list[np.ndarray], threshold: float, min_px: int) -> dict:
    """Pixel and object metrics of the final output (threshold, then drop objects < min_px)."""
    tp = fp = fn = 0
    obj = {"gt_objects": 0, "gt_detected": 0, "pred_objects": 0, "pred_correct": 0}
    for prob, gt in zip(probs, gts):
        pred = drop_small(prob > threshold, min_px)
        tp += int((pred & gt).sum())
        fp += int((pred & ~gt).sum())
        fn += int((~pred & gt).sum())
        for k, v in object_counts(pred, gt).items():
            obj[k] += v
    o = _prf(obj["pred_correct"], obj["pred_objects"], obj["gt_detected"], obj["gt_objects"])
    return {"threshold": threshold, "min_px": min_px, "pixel": _prf(tp, tp + fp, tp, tp + fn),
            "object": {**o, **obj, "false_alarm_rate": round(1 - o["precision"], 4)}}


def _print_row(label: str, s: dict) -> None:
    p, o = s["pixel"], s["object"]
    print(f"{label:<22}{p['precision']:>7.3f}{p['recall']:>7.3f}{p['f1']:>7.3f}   "
          f"{o['precision']:>7.3f}{o['recall']:>7.3f}{o['f1']:>7.3f}{o['false_alarm_rate']:>7.3f}"
          f"{o['gt_detected']:>6}/{o['gt_objects']:<5}{o['pred_correct']:>6}/{o['pred_objects']:<6}")


def _print_header(title: str) -> None:
    print(f"\n{title}\n{'':<22}{'pixel P':>7}{'R':>7}{'F1':>7}   {'obj P':>7}{'R':>7}{'F1':>7}{'FA':>7}"
          f"{'GT found':>12}{'pred correct':>13}")


# ---------------------------------------------------------------- tuning (validation only)

def _best(rows: list[dict]) -> dict | None:
    ok = [r for r in rows if r["object"]["recall"] >= RECALL_FLOOR]
    return max(ok, key=lambda r: r["object"]["f1"]) if ok else None


def tune() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, val = load_train_val()
    gts = [it["mask"].astype(bool) for it in val]
    print(f"validation pairs: {[it['name'] for it in val]}")
    log: dict = {"val_pairs": [it["name"] for it in val], "recall_floor": RECALL_FLOOR}

    # Training choices change probability calibration, so each candidate is compared at its own
    # best threshold (max object F1 with object recall >= floor, min 9 px), not at a fixed 0.5.
    def candidate(path: Path, label: str) -> tuple[list[np.ndarray], dict | None]:
        model = load_model(path, device)
        p = [predict_proba(model, it["img1"], it["img2"], device) for it in val]
        best = _best([score(p, gts, t, 9) for t in THRESHOLDS])
        if best:
            _print_row(f"{label} t={best['threshold']:.2f}", best)
        else:
            print(f"{label:<22}no threshold reaches object recall >= {RECALL_FLOOR}")
        return p, best

    def f1_of(best: dict | None) -> float:
        return best["object"]["f1"] if best else -1.0

    # step 1: augmentation on/off (full class weights)
    _print_header("step 1 - augmentation, each at its best threshold, validation")
    step1 = {a: candidate(model_path(a, "full"), f"augment={a}") for a in (False, True)}
    augment = max((False, True), key=lambda a: f1_of(step1[a][1]))
    print(f"-> chosen augment={augment}")
    log["step1"] = {str(a): b for a, (_, b) in step1.items()}
    log["augment"] = augment

    # step 1b: class weights full vs sqrt, with the chosen augmentation
    _print_header("step 1b - class weights, each at its best threshold, validation")
    step1b = {"full": step1[augment], "sqrt": candidate(model_path(augment, "sqrt"), "weights=sqrt")}
    _print_row(f"weights=full t={step1b['full'][1]['threshold']:.2f}", step1b["full"][1]) if step1b["full"][1] \
        else print("weights=full          no threshold reaches the recall floor")
    weights = max(("full", "sqrt"), key=lambda w: f1_of(step1b[w][1]))
    probs = step1b[weights][0]
    print(f"-> chosen weights={weights}")
    log["step1b"], log["weights"] = {w: b for w, (_, b) in step1b.items()}, weights

    # step 2: threshold, maximize object F1 subject to object recall >= floor (min 9 px)
    _print_header(f"step 2 - threshold sweep (min 9 px), validation; constraint object recall >= {RECALL_FLOOR}")
    step2 = [score(probs, gts, t, 9) for t in THRESHOLDS]
    for r in step2:
        _print_row(f"t={r['threshold']:.2f}", r)
    best2 = _best(step2)
    threshold = best2["threshold"] if best2 else 0.5
    print(f"-> chosen threshold {threshold}" + ("" if best2 else " (no threshold met the recall floor; kept 0.5)"))
    log["step2"], log["threshold"] = step2, threshold

    # step 3: min object size at the chosen threshold; keep 9 unless a larger size raises F1
    _print_header(f"step 3 - min object size (threshold {threshold}), validation")
    step3 = [score(probs, gts, threshold, m) for m in MIN_SIZES]
    for r in step3:
        _print_row(f"min={r['min_px']} px", r)
    best3 = _best(step3)
    base_f1 = step3[0]["object"]["f1"]
    min_px = best3["min_px"] if best3 and best3["object"]["f1"] > base_f1 else 9
    print(f"-> chosen min object size {min_px} px")
    log["step3"], log["min_px"] = step3, min_px

    config = {"model": model_path(augment, weights).name, "augment": augment, "weights": weights,
              "threshold": threshold, "min_px": min_px,
              "val": score(probs, gts, threshold, min_px), "chosen_on": "validation pairs " + str(list(VAL_IDX))}
    CONFIG_PATH.write_text(json.dumps(config, indent=2), encoding="utf-8")
    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "val_tuning.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(f"\nsaved {CONFIG_PATH.relative_to(ROOT)} and outputs/val_tuning.json")


# ---------------------------------------------------------------- test evaluation (run once)

def evaluate(final: bool = False) -> None:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = FINAL_MODEL if final else config["model"]
    model = load_model(MODELS_DIR / model_name, device)
    items = load_oscd("test")
    gts = [it["mask"].astype(bool) for it in items]
    t0 = time.time()
    probs = [predict_proba(model, it["img1"], it["img2"], device) for it in items]
    seconds = time.time() - t0
    after = score(probs, gts, config["threshold"], config["min_px"])
    per_image = [{"name": it["name"], **score([p], [g], config["threshold"], config["min_px"])}
                 for it, p, g in zip(items, probs, gts)]

    v1 = json.loads((OUTPUT_DIR / "oscd_test_metrics_v1.json").read_text(encoding="utf-8"))
    vo = v1["object_min9"]
    before = {"pixel": v1["pixel_min9"], "object": {**vo, "false_alarm_rate": round(1 - vo["precision"], 4)}}

    _print_header("OSCD test split (10 pairs)")
    _print_row("v1", before)
    if final:
        v2 = json.loads((OUTPUT_DIR / "oscd_test_metrics_v2.json").read_text(encoding="utf-8"))["after"]
        _print_row("v2 (11 pairs)", v2)
        _print_row("final (14 pairs)", after)
    else:
        _print_row("v2 (11 pairs)", after)
    print(f"v1 = 14 train pairs, augment, t=0.5, min 9 px\n"
          f"v2 = 11 train pairs, no augment, full weights, t={config['threshold']}, min {config['min_px']} px "
          f"(settings chosen on validation)")
    if final:
        print("final = v2 settings, retrained on all 14 train pairs")

    out = OUTPUT_DIR / ("oscd_test_metrics_final.json" if final else "oscd_test_metrics_v2.json")
    metrics = {"split": "OSCD test (10 pairs), blanchon/OSCD_MSI mirror", "model": model_name, "config": config,
               "before_v1": before, "after": after, "per_image": per_image,
               "inference_seconds_all_test_images": round(seconds, 2)}
    out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"saved outputs/{out.name}")


# ---------------------------------------------------------------- site prediction

def predict_site(name: str) -> None:
    import matplotlib.pyplot as plt
    import rasterio
    from matplotlib.patches import Patch

    from src import spectral

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    threshold, min_px = config["threshold"], config["min_px"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_file = deployed_model(config)
    model = load_model(model_file, device)
    site_dir = DATA_DIR / name

    def read(path: Path) -> np.ndarray:
        with rasterio.open(path) as src:
            return src.read().astype(np.float32)

    for label in ("before", "after"):
        if not (site_dir / f"{label}_l1c.tif").exists():
            raise FileNotFoundError(f"{site_dir / f'{label}_l1c.tif'} missing - run `python -m src.data {name}`")
    before_l2a, after_l2a = read(site_dir / "before.tif"), read(site_dir / "after.tif")
    before_l1c, after_l1c = read(site_dir / "before_l1c.tif"), read(site_dir / "after_l1c.tif")
    if before_l1c.shape[1:] != before_l2a.shape[1:]:
        raise ValueError("L1C and L2A grids differ")
    with rasterio.open(site_dir / "before.tif") as src:
        px_area = abs(src.transform.a * src.transform.e)
    date_b = json.loads((site_dir / "before.json").read_text(encoding="utf-8"))["acquisition_date"]
    date_a = json.loads((site_dir / "after.json").read_text(encoding="utf-8"))["acquisition_date"]

    t0 = time.time()
    prob = predict_proba(model, standardize(before_l1c[L1C_BANDS]), standardize(after_l1c[L1C_BANDS]), device)
    seconds = time.time() - t0
    valid = spectral.valid_mask(before_l2a) & spectral.valid_mask(after_l2a)  # SCL from L2A
    model_raw = (prob > threshold) & valid
    model_obj = drop_small(model_raw, min_px)
    _, n_model = ndimage.label(model_obj, structure=EIGHT_CONNECTED)

    ndbi_obj = np.load(OUTPUT_DIR / f"{name}_spectral.npz")["change_filtered"]
    _, n_ndbi = ndimage.label(ndbi_obj, structure=EIGHT_CONNECTED)

    _, rgb_a = spectral.true_color([before_l2a, after_l2a])  # display from L2A
    gray = rgb_a.mean(axis=-1, keepdims=True).repeat(3, axis=-1) * 0.8
    gray[~valid] = [0.15, 0.15, 0.15]

    model_img = gray.copy()
    model_img[model_obj] = [1.0, 0.85, 0.0]
    spectral.save_png(model_img, OUTPUT_DIR / f"{name}_change_model.png",
                      f"{name} - FC-Siam-diff (L1C input) {date_b} -> {date_a}\n"
                      f"p(change) > {threshold}, objects >= {min_px} px: {n_model:,}",
                      legend=[Patch(color=(1.0, 0.85, 0.0), label="model change"),
                              Patch(color=(0.15, 0.15, 0.15), label="masked (cloud/shadow/no data)")])

    both, ndbi_only, model_only = ndbi_obj & model_obj, ndbi_obj & ~model_obj, model_obj & ~ndbi_obj
    cmp_img = gray.copy()
    cmp_img[ndbi_only] = [0.1, 0.8, 1.0]
    cmp_img[model_only] = [1.0, 0.85, 0.0]
    cmp_img[both] = [1.0, 0.1, 0.1]
    ndbi_img = gray.copy()
    ndbi_img[ndbi_obj] = [0.1, 0.8, 1.0]

    ha = lambda m: m.sum() * px_area / 1e4  # noqa: E731
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.6), dpi=110)
    panels = [(ndbi_img, f"NDBI |d| > 0.1, >= 9 px\n{n_ndbi:,} objects, {ha(ndbi_obj):.1f} ha"),
              (model_img, f"FC-Siam-diff p > {threshold}, >= {min_px} px\n{n_model:,} objects, {ha(model_obj):.1f} ha"),
              (cmp_img, f"agreement: both {ha(both):.1f} ha | NDBI only {ha(ndbi_only):.1f} | "
                        f"model only {ha(model_only):.1f}")]
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img, interpolation="nearest")
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    axes[2].legend(handles=[Patch(color=(1.0, 0.1, 0.1), label="both"),
                            Patch(color=(0.1, 0.8, 1.0), label="NDBI only"),
                            Patch(color=(1.0, 0.85, 0.0), label="model only")], loc="lower right", fontsize=9)
    fig.suptitle(f"{name}: NDBI vs FC-Siam-diff, Sentinel-2 {date_b} -> {date_a}", fontsize=13)
    fig.text(0.5, 0.015, spectral.ATTRIBUTION, ha="center", fontsize=9, color="#333333")
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(OUTPUT_DIR / f"{name}_compare.png")
    plt.close(fig)

    np.savez_compressed(OUTPUT_DIR / f"{name}_model.npz", prob=prob.astype(np.float32),
                        change=model_raw, change_filtered=model_obj)
    summary = {
        "site": name, "before_date": date_b, "after_date": date_a, "input": "Sentinel-2 L1C B02 B03 B04 B08",
        "model": model_file.name, "threshold": threshold, "min_object_pixels": min_px,
        "inference_seconds": round(seconds, 3),
        "model_objects": int(n_model), "model_area_m2": float(model_obj.sum() * px_area),
        "ndbi_objects": int(n_ndbi), "ndbi_area_m2": float(ndbi_obj.sum() * px_area),
        "both_area_m2": float(both.sum() * px_area), "ndbi_only_area_m2": float(ndbi_only.sum() * px_area),
        "model_only_area_m2": float(model_only.sum() * px_area),
    }
    (OUTPUT_DIR / f"{name}_model.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"saved outputs/{name}_change_model.png, outputs/{name}_compare.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="FC-Siam-diff on OSCD (B02, B03, B04, B08).")
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    t.add_argument("--weights", choices=["full", "sqrt"], default="full")
    t.add_argument("--all", action="store_true", help="train on all 14 pairs (no validation hold-out)")
    sub.add_parser("tune")
    e = sub.add_parser("eval")
    e.add_argument("--final", action="store_true", help="evaluate models/fc_siam_diff_4band_final.pt")
    p = sub.add_parser("predict")
    p.add_argument("site")
    args = parser.parse_args()
    if args.cmd == "train":
        train(args.augment, args.weights, args.all)
    elif args.cmd == "tune":
        tune()
    elif args.cmd == "eval":
        evaluate(args.final)
    else:
        predict_site(args.site)


if __name__ == "__main__":
    main()
