"""Mirsad (مرصاد) - Streamlit UI.

Loads precomputed results from outputs/ and data/, so the demo needs no GPU and no internet
(Leaflet and the Arabic font are served from ./static). The "إعادة التحليل" button reruns the
pipeline for the selected site (that step does need the internet and the GPU).

Run:  .venv\\Scripts\\python -m streamlit run app.py
"""
from __future__ import annotations

import base64
import html
import io
import json
import os
import subprocess
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

import folium
import numpy as np
import rasterio
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image
from rasterio import features
from scipy import ndimage
from rasterio.warp import Resampling, calculate_default_transform, reproject, transform_bounds, transform_geom

from src import spectral
from src.data import DATA_DIR, ROOT, load_sites, site_paths
from src.report import CONFIRMATION_LINE, LLM_MODEL, render_report_html
from src.severity import SEVERITY_TIER_AR, SEVERITY_TIERS, severity_tier

OUTPUT_DIR = ROOT / "outputs"
DECISIONS_PATH = OUTPUT_DIR / "decisions.jsonl"
# Streamlit Community Cloud mounts the repo under /mount/src; there is no GPU or Ollama there,
# so the online demo shows the saved results only.
ONLINE_DEMO = os.getenv("MIRSAD_ONLINE_DEMO") == "1" or Path("/mount/src").exists()
ATTRIBUTION = spectral.ATTRIBUTION
TOP_N = 10
REVIEW_TOP_N = 20
FOCUS_MARGIN_M = 500   # chips: object bounding box + this margin on every side
CHIP_PX = 320          # target chip size; small crops are upscaled by an integer factor (nearest)  # ground-truth review session: rank more alerts for the analyst

# Two themes as CSS variables (--m-<name>). Light is the original palette.
# Red/amber appear only as severity colours. on-accent = text drawn on the accent colour.
THEMES = {
    "light": {"page": "#F7F7F5", "card": "#FFFFFF", "border": "#E5E4DF", "text": "#1F1F1D", "muted": "#6B6A66",
              "accent": "#185FA5", "on-accent": "#FFFFFF", "high": "#E24B4A", "medium": "#EF9F27", "low": "#888780",
              "confirmed": "#3B6D11", "rejected": "#6B6A66"},
    "dark": {"page": "#141413", "card": "#1F1F1D", "border": "#3A3936", "text": "#ECEBE6", "muted": "#A3A29C",
             "accent": "#5B9BE0", "on-accent": "#141413", "high": "#F06A69", "medium": "#EF9F27", "low": "#9C9B95",
             "confirmed": "#7FB33A", "rejected": "#A3A29C"},
}
STATUS = {"pending": ("بانتظار المراجعة", "accent"), "confirmed": ("مؤكَّد", "confirmed"),
          "rejected": ("مرفوض", "rejected")}


def ltr(x, style: str = "") -> str:
    """Number / date / coordinate / Latin token isolated as LTR inside Arabic text (escaped)."""
    st_attr = f' style="{style}"' if style else ""
    return f'<bdi dir="ltr" class="m-num"{st_attr}>{html.escape(str(x))}</bdi>'


def theme_vars(theme: str) -> str:
    return ("<style>:root, .stApp {" + "".join(f"--m-{k}: {v};" for k, v in THEMES[theme].items())
            + f"color-scheme: {theme};}}</style>")


# Streamlit Cloud serves the app under a proxied path, so absolute /app/static URLs do not resolve
# inside the map iframe there; the online demo loads the same Leaflet 1.9.4 and fonts from jsDelivr.
STATIC_URL = "https://cdn.jsdelivr.net/npm" if ONLINE_DEMO else "/app/static"
if ONLINE_DEMO:
    LEAFLET_JS = f"{STATIC_URL}/leaflet@1.9.4/dist/leaflet.js"
    LEAFLET_CSS = f"{STATIC_URL}/leaflet@1.9.4/dist/leaflet.css"
    FONT_URL = f"{STATIC_URL}/@fontsource/ibm-plex-sans-arabic/files"
else:
    LEAFLET_JS, LEAFLET_CSS = "/app/static/vendor/leaflet/leaflet.js", "/app/static/vendor/leaflet/leaflet.css"
    FONT_URL = "/app/static/fonts"
FONT_STACK = "'IBM Plex Sans Arabic', 'Segoe UI', Tahoma, sans-serif"
_AR = "U+0600-06FF, U+0750-077F, U+0870-088E, U+0890-0891, U+0897-08E1, U+08E3-08FF, U+200C-200E, U+FB50-FDFF, U+FE70-FEFC"
_LAT = "U+0000-00FF, U+0131, U+0152-0153, U+2000-206F, U+20AC, U+2122, U+2190-2193, U+2212"
FONT_FACES = "\n".join(
    f"@font-face {{font-family:'IBM Plex Sans Arabic'; font-weight:{w}; font-display:swap; unicode-range:{rng};"
    f" src:url('{FONT_URL}/ibm-plex-sans-arabic-{sub}-{w}-normal.woff2') format('woff2');}}"
    for sub, rng in (("arabic", _AR), ("latin", _LAT)) for w in (400, 600))

CSS = f"""
<style>
{FONT_FACES}
.stApp *:not([data-testid="stIconMaterial"]):not([class*="material-symbols"]):not([role="img"]),
[data-baseweb="popover"] li {{ font-family: {FONT_STACK} !important; }}
.stApp, [data-testid="stApp"] {{ background: var(--m-page) !important; color: var(--m-text); }}
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stMarkdownContainer"] li, .stApp [data-testid="stMarkdownContainer"] strong,
.stApp [data-testid="stMarkdownContainer"] td, .stApp [data-testid="stMarkdownContainer"] th,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp label,
.stApp [data-testid="stWidgetLabel"] * {{ color: var(--m-text); }}
[data-testid="stMainBlockContainer"], [data-baseweb="popover"] {{ direction: rtl; text-align: right; }}
/* Streamlit sets text-align:left on every markdown block; the page is RTL, so align them right */
[data-testid="stMainBlockContainer"] [data-testid="stMarkdownContainer"],
[data-testid="stMainBlockContainer"] [data-testid="stMarkdownContainer"] * {{ text-align: right; }}
[data-testid="stMainBlockContainer"] [data-testid="stMarkdownContainer"] .m-attr {{ text-align: center; }}
bdi.m-num, .m-num {{ direction: ltr; unicode-bidi: isolate; }}
[data-testid="stMainBlockContainer"] {{ max-width: 1440px; padding: 2.2rem 3rem 4rem; }}
header[data-testid="stHeader"] {{ background: transparent; height: 0; }}
[data-testid="stToolbar"], [data-testid="stDecoration"], footer {{ display: none; }}
h1, h2, h3, h4 {{ font-weight: 600; letter-spacing: 0; }}

/* own components */
.m-title {{ font-size: 2.1rem !important; font-weight: 600; margin: 0; line-height: 1.25; color: var(--m-text); }}
.m-logo {{ display: block; height: 56px; width: auto; max-width: 260px; object-fit: contain; margin: 0;
           border: 0; box-shadow: none; background: transparent; }}
.m-section {{ font-size: 1.15rem; font-weight: 600; margin: 2.4rem 0 .9rem; color: var(--m-text); }}
.m-sub, .m-cap, .m-head, .m-attr, .m-card .lbl, .m-card .val small {{ color: var(--m-muted) !important; }}
.m-sub {{ margin: .25rem 0 0; font-size: .98rem; }}
.m-card {{ background: var(--m-card); border: 1px solid var(--m-border); border-radius: 10px; padding: 1.1rem 1.3rem;
           color: var(--m-text); }}
.m-card .lbl {{ font-size: .88rem; }}
.m-card .val {{ font-size: 1.55rem; font-weight: 600; margin-top: .35rem; }}
.m-card .val small {{ font-size: .95rem; font-weight: 400; }}
.m-attr {{ direction: ltr; text-align: center; font-size: .78rem; margin-top: .35rem; }}
.m-cap {{ font-size: .9rem; margin-bottom: .4rem; }}
.m-tier {{ display: inline-flex; align-items: center; gap: .35rem; padding: .08rem .6rem; border-radius: 999px;
           font-size: .82rem; border: 1px solid; color: var(--m-text); }}
.m-dot {{ width: .55rem; height: .55rem; border-radius: 50%; display: inline-block; }}
.m-status {{ font-size: .9rem; font-weight: 600; }}
.m-src {{ white-space: nowrap; }}
.m-src-pct {{ color: var(--m-muted) !important; font-size: .8rem; margin-inline-start: .35rem; }}
.m-head {{ font-size: .82rem; }}
.m-warn {{ border: 1px solid var(--m-border); border-right: 3px solid var(--m-accent); background: var(--m-card);
           color: var(--m-text); border-radius: 8px; padding: .9rem 1.1rem; margin-top: 1.2rem; font-weight: 600; }}
.m-report {{ background: var(--m-card); border: 1px solid var(--m-border); border-radius: 10px; padding: 1.4rem 1.8rem;
             direction: rtl; text-align: right !important; color: var(--m-text); }}
.m-report h3 {{ font-size: 1.35rem; margin: 0 0 .8rem; padding: 0; }}
.m-report h4 {{ font-size: 1.08rem; margin: 1.3rem 0 .5rem; padding: 0; }}
.m-report h5 {{ font-size: .98rem; margin: 1.2rem 0 .4rem; padding: 0; }}
.m-report p, .m-report li {{ color: var(--m-text); line-height: 1.8; }}
.m-report .m-formula {{ color: var(--m-muted) !important; font-size: .88rem; margin-top: .5rem; }}
.m-report table {{ direction: rtl; width: 100%; border-collapse: collapse; font-size: .92rem; background: transparent; }}
.m-report th, .m-report td {{ border: 0; border-bottom: 1px solid var(--m-border); padding: .35rem .6rem;
                              text-align: right; background: transparent; }}
.m-report th {{ color: var(--m-muted) !important; font-weight: 600; }}
.m-report blockquote {{ display: none; }}
.m-report ul {{ list-style: none; padding: 0; margin: 0 0 1rem; }}
.m-report li {{ margin: .2rem 0; }}

/* focus panel (bordered container keyed "focus_panel") */
.st-key-focus_panel {{ background: var(--m-card); border-color: var(--m-border) !important; padding: 1rem 1.2rem !important; }}
.m-focus-title {{ font-weight: 600; font-size: 1.02rem; color: var(--m-text); }}
.m-pair {{ color: var(--m-muted) !important; font-size: .85rem; font-weight: 600; margin-bottom: .3rem; }}

/* alerts table (bordered container keyed "alerts") */
.st-key-alerts {{ gap: 0 !important; padding: .4rem 1.2rem !important; background: var(--m-card);
                  border-color: var(--m-border) !important; }}
.st-key-alerts > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] {{ padding: .6rem 0; }}
.st-key-alerts > [data-testid="stLayoutWrapper"] + [data-testid="stLayoutWrapper"] {{ border-top: 1px solid var(--m-border); }}
.st-key-alerts .st-key-focus_panel {{ margin: .1rem 0 .9rem; border-color: var(--m-accent) !important;
                                      background: var(--m-page); }}

/* native widgets follow the variables too */
.stButton button {{ border-radius: 8px; padding: .2rem .9rem; min-height: 2.1rem; }}
[data-testid="stBaseButton-secondary"] {{ background: var(--m-card) !important; border: 1px solid var(--m-border) !important; }}
[data-testid="stBaseButton-secondary"] p {{ color: var(--m-text) !important; }}
[data-testid="stBaseButton-secondary"]:hover {{ border-color: var(--m-accent) !important; }}
[data-testid="stBaseButton-primary"] {{ background: var(--m-accent) !important; border: 1px solid var(--m-accent) !important; }}
[data-testid="stBaseButton-primary"] p {{ color: var(--m-on-accent) !important; }}
.stButton button:disabled {{ background: transparent !important; border: 1px solid var(--m-border) !important; }}
.stButton button:disabled p {{ color: var(--m-muted) !important; }}
[data-testid="stSelectbox"] [role="group"] {{ background: var(--m-card) !important; border-color: var(--m-border) !important; }}
[data-testid="stSelectbox"] input {{ color: var(--m-text) !important; -webkit-text-fill-color: var(--m-text); }}
[data-testid="stSelectbox"] svg {{ fill: var(--m-muted) !important; color: var(--m-muted) !important; }}
[data-testid="stSelectboxVirtualDropdown"] {{ background: var(--m-card) !important; border: 1px solid var(--m-border);
    border-radius: 8px; direction: rtl; }}
[data-testid="stSelectboxVirtualDropdown"] [role="option"] {{ color: var(--m-text) !important; background: transparent; }}
[data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover,
[data-testid="stSelectboxVirtualDropdown"] [role="option"][aria-selected="true"] {{ background: var(--m-border) !important; }}
[data-baseweb="select"] > div {{ background: var(--m-card) !important; border-color: var(--m-border) !important; }}
[data-baseweb="select"] * {{ color: var(--m-text) !important; }}
[data-baseweb="select"] svg {{ fill: var(--m-muted) !important; }}
[data-baseweb="popover"] ul, [data-baseweb="popover"] [role="listbox"], [data-baseweb="popover"] > div {{
    background: var(--m-card) !important; }}
[data-baseweb="popover"] li {{ color: var(--m-text) !important; background: transparent; }}
[data-baseweb="popover"] li:hover, [data-baseweb="popover"] li[aria-selected="true"] {{ background: var(--m-border) !important; }}
[data-testid="stExpander"] details, [data-testid="stExpander"] summary {{ background: var(--m-card) !important;
    border-color: var(--m-border) !important; color: var(--m-text) !important; }}
[data-testid="stTooltipIcon"] svg, [data-testid="stTooltipHoverTarget"] svg {{ stroke: var(--m-muted); color: var(--m-muted); }}
</style>
"""


# ---------------------------------------------------------------- loading (cached, file-stamp keyed)

def out_file(name: str, suffix: str) -> Path:
    sp = site_paths(name)
    return sp["out"] / f"{sp['prefix']}_{suffix}"


def data_file(name: str, filename: str) -> Path:
    return site_paths(name)["data"] / filename


def _stamp(name: str) -> tuple:
    files = [out_file(name, s) for s in ("objects.json", "objects.npz", "report.md", "report_check.json")]
    files += [data_file(name, f"{s}.tif") for s in ("before", "after")]
    files += [out_file(name, "radar.json"), out_file(name, "radar.npz")]  # optional (Sentinel-1)
    return tuple(p.stat().st_mtime if p.exists() else None for p in files)


def has_results(name: str) -> bool:
    return all(_stamp(name)[:6])


SOURCE_AR = {"optical": "بصري", "radar": "رادار", "both": "الاثنين"}


def radar_info(name: str) -> dict | None:
    """The radar run summary (any status: ok / unreliable / skipped), or None if never run."""
    j = out_file(name, "radar.json")
    return json.loads(j.read_text(encoding="utf-8")) if j.exists() else None


def radar_status_html(info: dict | None, rad: dict | None) -> tuple[str, str | None]:
    """(caption under the map, warning or None). Radar values only; numbers isolated with <bdi>."""
    if info is None:
        return f'رادار {ltr("Sentinel-1")}: لم يُشغَّل لهذا الموقع', None
    m1 = info["s1"]
    if info.get("status") == "skipped":
        counts = m1.get("scene_counts", {})
        detail = "، ".join(f'المدار {ltr(k.split()[0])} {"صاعد" if k.endswith("ascending") else "هابط"}: '
                          f'{ltr(counts.get("before", {}).get(k, 0))} قبل و{ltr(counts.get("after", {}).get(k, 0))} بعد'
                          for k in sorted(set(counts.get("before", {})) | set(counts.get("after", {}))))
        too_few = m1.get("skip_reason", "too_few_scenes" if "scenes" in info["reason"] else "coverage") == "too_few_scenes"
        why = (f"لا يوجد مدار فيه {ltr(3)} صور على الأقل ضمن نافذة البحث لكلا التاريخين" if too_few
               else f"لا يوجد مدار يغطي {ltr('95%')} من الموقع على الأقل")
        return f'رادار {ltr("Sentinel-1")}: لم يُستخدم لهذا الموقع — {why}' + (f" ({detail})" if detail else ""), None
    state = "صاعد" if m1["orbit_state"] == "ascending" else "هابط"
    cap = (f'رادار {ltr("Sentinel-1")}: وسيط {ltr(m1["n_scenes"])} صور لكل تاريخ '
           f'({ltr(m1["before"]["date_from"])} إلى {ltr(m1["before"]["date_to"])} / '
           f'{ltr(m1["after"]["date_from"])} إلى {ltr(m1["after"]["date_to"])}) · '
           f'المدار {ltr(m1["relative_orbit"])} {state} · تغطية {ltr(format(m1["coverage"], ".0%"))}')
    warn = None
    if info.get("status") == "unreliable":
        r = info["radiometry"]
        warn = (f'زوج الرادار غير موثوق إشعاعيًا: تغيّر وسيط {ltr("VV − VH")} بين التاريخين بمقدار '
                f'{ltr(format(r["difference_db"], "+.1f") + " dB")} (الحد {ltr(format(r["max_difference_db"], "g") + " dB")}). '
                f'طبقة الرادار للاسترشاد فقط.')
    return cap, warn


@st.cache_data(show_spinner=False)
def load_radar(name: str, stamp: tuple) -> dict | None:
    """Sentinel-1 change + fusion from src/radar.py, or None if the site has no usable radar run."""
    j, z = out_file(name, "radar.json"), out_file(name, "radar.npz")
    if not (j.exists() and z.exists()):
        return None
    r = json.loads(j.read_text(encoding="utf-8"))
    if r.get("status") == "skipped":
        return None
    npz = np.load(z)
    return {"by_id": {o["id"]: o for o in r["objects"]}, "radar_only": r["radar_only"], "s1": r["s1"],
            "summary": r["summary"], "threshold_db": r["threshold_db"], "support_fraction": r["support_fraction"],
            "change": npz["change"], "radar_only_labels": npz["radar_only_labels"], "status": r.get("status", "ok")}


def alert_rows(s: dict, rad: dict | None, top_n: int) -> list[dict]:
    """Optical alerts (top N by severity) with their radar source, then radar-only alerts (top N by area)."""
    rows = []
    for o in s["objects"]["objects"][:top_n]:
        ro = rad["by_id"].get(o["id"]) if rad else None
        rows.append({**o, "kind": "optical", "key": f"o{o['id']}", "source": ro["source"] if ro else "optical",
                     "agreement": ro["radar_agreement"] if ro else None,
                     "coverage": ro["radar_coverage"] if ro else None})
    for x in (rad["radar_only"][:top_n] if rad else []):
        rows.append({**x, "kind": "radar", "key": f"r{x['id']}", "tier": None, "source": "radar",
                     "mean_confidence": None, "severity": None, "agreement": None, "coverage": 1.0})
    return rows


@st.cache_data(show_spinner=False)
def load_site(name: str, stamp: tuple) -> dict:
    objects = json.loads(out_file(name, "objects.json").read_text(encoding="utf-8"))
    labels = np.load(out_file(name, "objects.npz"))["labels"]
    with rasterio.open(data_file(name, "before.tif")) as src:
        before, transform, crs, bounds = src.read().astype(np.float32), src.transform, src.crs, src.bounds
    with rasterio.open(data_file(name, "after.tif")) as src:
        after = src.read().astype(np.float32)
    rgb_b, rgb_a = spectral.true_color([before, after])
    for o in objects["objects"]:
        o["tier"] = severity_tier(o["severity"])
    return {"objects": objects, "labels": labels, "transform": transform, "crs": crs.to_string(),
            "bounds": tuple(bounds), "rgb_before": (rgb_b * 255).astype(np.uint8),
            "rgb_after": (rgb_a * 255).astype(np.uint8)}


def _hex_rgb(h: str) -> np.ndarray:
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.float32)


@st.cache_data(show_spinner=False)
def overlay(name: str, stamp: tuple, which: str, theme: str) -> np.ndarray:
    """RGB image with change objects blended in their severity colour (per theme)."""
    s = load_site(name, stamp)
    img = s[f"rgb_{which}"].astype(np.float32)
    lut = np.zeros((int(s["labels"].max()) + 1, 3), dtype=np.float32)
    for o in s["objects"]["objects"]:
        lut[o["id"]] = _hex_rgb(THEMES[theme][o["tier"]])
    mask = s["labels"] > 0
    img[mask] = 0.6 * img[mask] + 0.4 * lut[s["labels"][mask]]
    return img.astype(np.uint8)


def _png_data_url(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@st.cache_data(show_spinner=False)
def _basemap(name: str, stamp: tuple) -> dict:
    """The after image reprojected to Web Mercator (so it lines up with the polygons), as a PNG data URL."""
    s = load_site(name, stamp)
    src_crs, (left, bottom, right, top) = s["crs"], s["bounds"]
    h, w = s["labels"].shape
    dst_t, dw, dh = calculate_default_transform(src_crs, "EPSG:3857", w, h, left, bottom, right, top)
    merc = np.zeros((3, dh, dw), dtype=np.uint8)
    reproject(np.moveaxis(s["rgb_after"], -1, 0), merc, src_transform=s["transform"], src_crs=src_crs,
              dst_transform=dst_t, dst_crs="EPSG:3857", resampling=Resampling.bilinear)
    mx0, my1 = dst_t * (0, 0)
    mx1, my0 = dst_t * (dw, dh)
    west, south, east, north = transform_bounds("EPSG:3857", "EPSG:4326", mx0, my0, mx1, my1)
    return {"url": _png_data_url(np.moveaxis(merc, 0, -1)), "bounds": [[south, west], [north, east]]}


@st.cache_data(show_spinner=False)
def _polygons(name: str, stamp: tuple) -> list[dict]:
    """Change objects as WGS84 GeoJSON features (theme-independent)."""
    s = load_site(name, stamp)
    by_id = {o["id"]: o for o in s["objects"]["objects"]}
    feats = []
    for geom, val in features.shapes(s["labels"], mask=s["labels"] > 0, transform=s["transform"], connectivity=8):
        o = by_id[int(val)]
        feats.append({"type": "Feature", "geometry": transform_geom(s["crs"], "EPSG:4326", geom),
                      "properties": {"id": o["id"], "rank": o["rank"], "rank_txt": iso(o["rank"]),
                                     "area": iso(f"{o['area_m2'] / 1e4:,.2f}"),
                                     "conf": iso(f"{o['mean_confidence'] * 100:.0f}%"), "tier_key": o["tier"],
                                     "tier": SEVERITY_TIER_AR[o["tier"]]}})
    feats.sort(key=lambda f: -f["properties"]["rank"])  # draw high-ranked last (on top)
    return feats


def focus_window(s: dict, o: dict) -> tuple[int, int, int, int]:
    """Pixel window (r0, c0, r1, c1): object bounding box + FOCUS_MARGIN_M, clipped to the image."""
    pad = int(round(FOCUS_MARGIN_M / abs(s["transform"].a)))
    r0, c0, r1, c1 = o["bbox_rc"]
    h, w = s["labels"].shape
    return max(0, r0 - pad), max(0, c0 - pad), min(h, r1 + pad), min(w, c1 + pad)


def _window_latlon(s: dict, win: tuple) -> list[list[float]]:
    r0, c0, r1, c1 = win
    x0, y0 = s["transform"] * (c0, r1)
    x1, y1 = s["transform"] * (c1, r0)
    west, south, east, north = transform_bounds(s["crs"], "EPSG:4326", x0, y0, x1, y1)
    return [[south, west], [north, east]]


def iso(x) -> str:
    """Unicode LRI ... PDI: keeps "80%", "1,205.19", "R1" in order inside the RTL popup table."""
    return chr(0x2066) + str(x) + chr(0x2069)


def _mask_polygons(s: dict, labels: np.ndarray) -> list[tuple[int, dict]]:
    return [(int(v), transform_geom(s["crs"], "EPSG:4326", g))
            for g, v in features.shapes(labels.astype(np.int32), mask=labels > 0, transform=s["transform"],
                                        connectivity=8)]


@st.cache_data(show_spinner=False)
def _radar_polygons(name: str, stamp: tuple) -> dict:
    """Radar change layer and radar-only alert polygons (theme-independent)."""
    s, rad = load_site(name, stamp), load_radar(name, stamp)
    if rad is None:
        return {"change": [], "alerts": []}
    lab, _ = ndimage.label(rad["change"], structure=np.ones((3, 3), dtype=bool))
    change = [{"type": "Feature", "geometry": g, "properties": {}} for _, g in _mask_polygons(s, lab)]
    by_id = {x["id"]: x for x in rad["radar_only"]}
    alerts = [{"type": "Feature", "geometry": g,
               "properties": {"key": f"r{v}", "rank": iso(by_id[v]["rank"]),
                              "area": iso(f"{by_id[v]['area_m2'] / 1e4:,.2f}"),
                              "src": SOURCE_AR["radar"]}}
              for v, g in _mask_polygons(s, rad["radar_only_labels"]) if v in by_id]
    return {"change": change, "alerts": alerts}


def find_row(s: dict, rad: dict | None, key: str | None) -> dict | None:
    if not key:
        return None
    if key.startswith("o"):
        return next((o for o in s["objects"]["objects"] if o["id"] == int(key[1:])), None)
    return next((x for x in (rad["radar_only"] if rad else []) if x["id"] == int(key[1:])), None)


@st.cache_data(show_spinner=False)
def map_html(name: str, stamp: tuple, theme: str, focus_key: str | None = None, show_radar: bool = False) -> str:
    s, c = load_site(name, stamp), THEMES[theme]
    rad = load_radar(name, stamp)
    rad_usable = rad is not None and rad["status"] != "unreliable"
    base = _basemap(name, stamp)
    focus = find_row(s, rad, focus_key)
    focus_id = int(focus_key[1:]) if focus is not None and focus_key.startswith("o") else None
    fit_bounds = _window_latlon(s, focus_window(s, focus)) if focus else base["bounds"]
    (south, west), (north, east) = base["bounds"]

    m = folium.Map(location=[(south + north) / 2, (west + east) / 2], tiles=None, control_scale=True,
                   attribution_control=False, zoom_snap=0.25)
    m.default_js = [("leaflet", LEAFLET_JS)]       # local copies: no CDN, no internet
    m.default_css = [("leaflet_css", LEAFLET_CSS)]
    folium.raster_layers.ImageOverlay(base["url"], bounds=base["bounds"]).add_to(m)
    rpoly = _radar_polygons(name, stamp)
    if show_radar and rpoly["change"]:  # under the alerts, so their popups stay clickable
        folium.GeoJson({"type": "FeatureCollection", "features": rpoly["change"]},
                       style_function=lambda f: {"color": c["accent"], "fillColor": c["accent"], "weight": 1,
                                                 "dashArray": "4 3", "fillOpacity": 0.12}).add_to(m)

    feats = [{**f, "properties": {**f["properties"], "color": c[f["properties"]["tier_key"]],
                                  "focus": f["properties"]["id"] == focus_id}} for f in _polygons(name, stamp)]
    if focus_id is not None:  # focused object drawn last, on top
        feats.sort(key=lambda f: f["properties"]["focus"])

    def style(f):
        p = f["properties"]
        if p["focus"]:
            return {"color": p["color"], "fillColor": p["color"], "weight": 3.5, "fillOpacity": 0.12}
        return {"color": p["color"], "fillColor": p["color"], "weight": 1.2,
                "fillOpacity": 0.2 if focus_id is not None else 0.4}

    folium.GeoJson(
        {"type": "FeatureCollection", "features": feats},
        style_function=style,
        highlight_function=lambda f: {"weight": 2.5, "fillOpacity": 0.6},
        popup=folium.GeoJsonPopup(fields=["rank_txt", "area", "conf", "tier"],
                                  aliases=["الترتيب", "المساحة (هكتار)", "متوسط الثقة", "الخطورة"],
                                  labels=True, localize=False,
                                  style=f"direction:rtl; text-align:right; font-family:{FONT_STACK};"),
    ).add_to(m)
    if rpoly["alerts"] and rad_usable:
        folium.GeoJson(
            {"type": "FeatureCollection", "features": rpoly["alerts"]},
            style_function=lambda f: {"color": c["accent"], "fillColor": c["accent"],
                                      "weight": 3.5 if f["properties"]["key"] == focus_key else 2,
                                      "fillOpacity": 0.15 if f["properties"]["key"] == focus_key else 0.3},
            popup=folium.GeoJsonPopup(fields=["rank", "area", "src"], aliases=["الترتيب", "المساحة (هكتار)", "المصدر"],
                                      labels=True, localize=False,
                                      style=f"direction:rtl; text-align:right; font-family:{FONT_STACK};"),
        ).add_to(m)
    m.fit_bounds(fit_bounds)

    hi, med = SEVERITY_TIERS[0][1], SEVERITY_TIERS[1][1]
    rows = "".join(
        f'<div style="display:flex;align-items:center;gap:8px;margin-top:4px">'
        f'<span style="width:12px;height:12px;border-radius:3px;background:{c[k]};display:inline-block"></span>'
        f'{SEVERITY_TIER_AR[k]} <bdi dir="ltr" style="color:{c["muted"]}">{rng}</bdi></div>'
        for k, rng in (("high", f"≥ {hi}"), ("medium", f"{med}–{hi}"), ("low", f"< {med}")))
    if rpoly["alerts"] and rad_usable:
        rows += (f'<div style="display:flex;align-items:center;gap:8px;margin-top:6px">'
                 f'<span style="width:12px;height:12px;border-radius:3px;background:{c["accent"]};display:inline-block">'
                 f'</span>رادار فقط (تحت قناع الغيوم)</div>')
    if show_radar and rpoly["change"]:
        rows += (f'<div style="display:flex;align-items:center;gap:8px;margin-top:4px">'
                 f'<span style="width:10px;height:10px;border:1.5px dashed {c["accent"]};display:inline-block"></span>'
                 f'طبقة تغيّر الرادار</div>')
    legend = (f'<div style="position:absolute;bottom:14px;right:14px;z-index:1000;background:{c["card"]};'
              f'border:1px solid {c["border"]};border-radius:8px;padding:8px 12px;direction:rtl;font-size:12.5px;'
              f'color:{c["text"]};font-family:{FONT_STACK}"><b>الخطورة</b>{rows}</div>')
    m.get_root().html.add_child(folium.Element(
        f"<style>{FONT_FACES} body{{margin:0;background:{c['page']}}} .leaflet-container{{background:{c['page']}}}"
        f" .leaflet-bar a{{background:{c['card']};color:{c['text']};border-color:{c['border']}}}"
        f" .leaflet-popup-content-wrapper,.leaflet-popup-tip{{background:{c['card']};color:{c['text']}}}"
        f" .leaflet-popup-content th,.leaflet-popup-content td{{color:{c['text']}}}"
        f" .leaflet-container a.leaflet-popup-close-button{{color:{c['muted']}}}"
        f" .leaflet-control-scale-line{{background:{c['card']}cc;color:{c['text']};border-color:{c['text']}}}"
        f"</style>{legend}"))
    fit = json.dumps(fit_bounds)
    m.get_root().script.add_child(folium.Element(
        f"function mFit(){{ {m.get_name()}.invalidateSize(); {m.get_name()}.fitBounds({fit}); }}"
        f"window.addEventListener('load', function(){{ setTimeout(mFit, 150); }});"
        f"window.addEventListener('resize', mFit);"))
    return m.get_root().render()


@st.cache_data(show_spinner=False)
def focus_chips(name: str, stamp: tuple, key: str, theme: str) -> dict:
    """Cropped before/after around one alert from the precomputed images: plain, and with only its outline."""
    s, rad = load_site(name, stamp), load_radar(name, stamp)
    o, oid = find_row(s, rad, key), int(key[1:])
    labels = s["labels"] if key.startswith("o") else rad["radar_only_labels"]
    r0, c0, r1, c1 = focus_window(s, o)
    scale = max(1, CHIP_PX // max(r1 - r0, c1 - c0))

    def up(a: np.ndarray) -> np.ndarray:
        return a.repeat(scale, axis=0).repeat(scale, axis=1)

    before, after = up(s["rgb_before"][r0:r1, c0:c1]), up(s["rgb_after"][r0:r1, c0:c1])
    mask = up(labels[r0:r1, c0:c1] == oid)
    # 2 px outline on the displayed grid; border_value=1 so no line where the crop cuts the object
    edge = mask & ~ndimage.binary_erosion(mask, iterations=2, border_value=1)
    # 1 px dark halo just outside the outline so it reads on bright desert and on grey city alike
    # (the grey "low" colour alone disappears on urban imagery)
    halo = ndimage.binary_dilation(mask, iterations=1) & ~mask
    colour = _hex_rgb(THEMES[theme][o["tier"] if key.startswith("o") else "accent"]).astype(np.uint8)
    before_o, after_o = before.copy(), after.copy()
    before_o[halo], after_o[halo] = (20, 20, 19), (20, 20, 19)
    before_o[edge], after_o[edge] = colour, colour
    px = abs(s["transform"].a)
    return {"before": before, "after": after, "before_outline": before_o, "after_outline": after_o,
            "width_m": (c1 - c0) * px, "height_m": (r1 - r0) * px, "scale": scale}


# ---------------------------------------------------------------- analyst decisions

def alert_id(name: str, meta: dict, o: dict) -> str:
    return (f"{name}|{meta['before_date']}|{meta['after_date']}|{meta['model']}|"
            f"{o['rank']}|{o['centroid_lat']:.5f},{o['centroid_lon']:.5f}")


def load_decisions() -> dict[str, dict]:
    latest: dict[str, dict] = {}
    if DECISIONS_PATH.exists():
        for line in DECISIONS_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                latest[rec["alert_id"]] = rec  # file is append-only, last one wins
    return latest


def record_decision(name: str, meta: dict, o: dict, decision: str, source_hidden: bool = False) -> None:
    rec = {"timestamp": datetime.now().astimezone().isoformat(timespec="seconds"), "site": name,
           "alert_id": alert_id(name, meta, o), "decision": decision, "rank": o["rank"],
           "area_m2": o["area_m2"], "mean_confidence": o.get("mean_confidence"), "severity": o.get("severity"),
           "kind": o.get("kind", "optical"), "source": o.get("source", "optical"),
           "lat": o["centroid_lat"], "lon": o["centroid_lon"], "before_date": meta["before_date"],
           "after_date": meta["after_date"], "model": meta["model"], "source_hidden": bool(source_hidden)}
    DECISIONS_PATH.parent.mkdir(exist_ok=True)
    with DECISIONS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- re-analysis

PIPELINE = [("تنزيل الصور", ["src.data"]), ("مرشح NDBI", ["src.spectral"]),
            ("نموذج كشف التغيّر", ["src.model", "predict"]), ("ترتيب الخطورة", ["src.severity", "site"]),
            ("التقرير العربي", ["src.report", "generate"])]


def _unload_llm() -> None:
    """Free VRAM before the change model runs (8 GB card: LLM and model must not overlap)."""
    body = json.dumps({"model": LLM_MODEL, "keep_alive": 0}).encode()
    try:
        urllib.request.urlopen(urllib.request.Request("http://localhost:11434/api/generate", data=body,
                                                      headers={"Content-Type": "application/json"}), timeout=30)
    except OSError:
        pass  # Ollama not running: nothing to unload


def rerun_pipeline(name: str) -> bool:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    with st.status("جارٍ إعادة التحليل…", expanded=True) as status:
        for label, module in PIPELINE:
            st.write(label)
            if module[0] == "src.model":
                _unload_llm()
            proc = subprocess.run([sys.executable, "-m", *module, name], cwd=ROOT, env=env,
                                  capture_output=True, text=True, encoding="utf-8")
            if proc.returncode != 0:
                status.update(label=f"توقف التحليل عند: {label}", state="error")
                st.code((proc.stdout + proc.stderr)[-3000:], language=None)
                return False
        status.update(label="اكتملت إعادة التحليل", state="complete")
    st.cache_data.clear()
    return True


# ---------------------------------------------------------------- page

def set_focus(name: str, key: str) -> None:
    st.session_state["focus"] = {"site": name, "key": key}


def clear_focus() -> None:
    st.session_state.pop("focus", None)


def card(label: str, value: str) -> str:
    return f'<div class="m-card"><div class="lbl">{label}</div><div class="val">{value}</div></div>'


def attribution() -> None:
    st.markdown(f'<div class="m-attr">{ATTRIBUTION}</div>', unsafe_allow_html=True)


def report_html(name: str) -> str:
    """RTL report built from the same facts JSON and narrative as outputs/<site>_report.md."""
    facts = json.loads(out_file(name, "report_input.json").read_text(encoding="utf-8"))
    narrative = json.loads(out_file(name, "report_check.json").read_text(encoding="utf-8"))["narrative"]
    return render_report_html(facts, narrative)


def focus_panel(name: str, stamp: tuple, theme: str, meta: dict, focus: dict, hide_source: bool = False) -> None:
    """Comparison panel for the viewed alert, rendered directly under its row in the alerts table."""
    ch = focus_chips(name, stamp, focus["key"], theme)
    area_ha = format(focus["area_m2"] / 1e4, ",.2f")
    window = format(ch["width_m"], ",.0f") + " × " + format(ch["height_m"], ",.0f")
    if focus["kind"] == "optical":
        conf = format(focus["mean_confidence"] * 100, ".0f") + "%"
        detail = f'ثقة {ltr(conf)} · خطورة {SEVERITY_TIER_AR[focus["tier"]]}'
        if not hide_source:
            detail += f' · المصدر {SOURCE_AR[focus["source"]]}'
    else:
        dvv, dvh = format(focus["mean_abs_dvv_db"], ".1f"), format(focus["mean_abs_dvh_db"], ".1f")
        detail = (f'رادار فقط تحت قناع الغيوم · متوسط {ltr("|ΔVV| " + dvv + " dB")} · '
                  f'{ltr("|ΔVH| " + dvh + " dB")}')
    with st.container(border=True, key="focus_panel"):
        t1, t2 = st.columns([6, 1], vertical_alignment="center")
        t1.markdown(
            f'<div class="m-focus-title">التغيّر رقم {ltr(focus["rank"])} · '
            f'{ltr(area_ha)} هكتار · {detail}</div>'
            f'<div class="m-cap">نافذة القص: حدود التغيّر مع {ltr(FOCUS_MARGIN_M)} م من كل جهة '
            f'({ltr(window)} م)، من الصور المحفوظة دون إعادة تحليل</div>', unsafe_allow_html=True)
        t2.button("إغلاق", key="close_focus", on_click=clear_focus, use_container_width=True)
        cols = st.columns([1, 1, 0.12, 1, 1], gap="small")
        chips = [(cols[0], "before", "دون تراكب · قبل", meta["before_date"]),
                 (cols[1], "after", "دون تراكب · بعد", meta["after_date"]),
                 (cols[3], "before_outline", "حدود التغيّر فقط · قبل", meta["before_date"]),
                 (cols[4], "after_outline", "حدود التغيّر فقط · بعد", meta["after_date"])]
        for col, key, label, date in chips:
            with col:
                st.markdown(f'<div class="m-pair">{label} · {ltr(date)}</div>', unsafe_allow_html=True)
                st.image(ch[key], use_container_width=True)
                attribution()


BRAND_DIR = ROOT / "static" / "brand"


@st.cache_resource
def brand_uri(filename: str) -> str:
    """Brand image as a base64 data URI (no external URL, works offline)."""
    return "data:image/png;base64," + base64.b64encode((BRAND_DIR / filename).read_bytes()).decode()


def main() -> None:
    st.set_page_config(page_title="مرصاد", page_icon=str(BRAND_DIR / "favicon.png"), layout="wide")
    theme = "dark" if st.session_state.get("theme_toggle", False) else "light"  # default light, kept per session
    st.markdown(theme_vars(theme) + CSS, unsafe_allow_html=True)

    sites = load_sites()
    names = {s["name"]: s.get("name_ar", s["name"]) for s in sites}

    c_title, c_site, c_btn, c_theme = st.columns([5, 3, 1.4, 0.7], vertical_alignment="bottom")
    with c_title:
        logo = brand_uri("logo_dark.png" if theme == "dark" else "logo_light.png")
        st.markdown(f'<div class="m-brand"><img class="m-logo" src="{logo}" alt="مرصاد"></div>'
                    '<p class="m-sub">رصد التغيّرات من صور الأقمار الصناعية المفتوحة وإصدار تنبيهات مبكرة للمحللين</p>', unsafe_allow_html=True)
    with c_site:
        name = st.selectbox("الموقع", list(names), format_func=names.get)
    with c_btn:
        fixed_case = site_paths(name)["test_case"]
        reanalyse = st.button("إعادة التحليل", use_container_width=True, disabled=fixed_case or ONLINE_DEMO,
                              help="النسخة المنشورة تعرض النتائج المحفوظة؛ إعادة التحليل تعمل على الجهاز المحلي (بطاقة الرسوميات وALLaM)" if ONLINE_DEMO else
                              "حالة اختبار ثابتة: صورها ونتائجها محفوظة ولا يُعاد تحليلها" if fixed_case else
                              "يعيد تنزيل الصور وتشغيل النموذج والتقرير لهذا الموقع (يتطلب الإنترنت وبطاقة الرسوميات)")
    with c_theme:
        st.toggle(":material/dark_mode:" if theme == "dark" else ":material/light_mode:", key="theme_toggle",
                  help="الوضع الداكن / الفاتح")
    if reanalyse and rerun_pipeline(name):  # progress shown full width, under the header
        st.rerun()

    if not has_results(name):
        st.info("لا توجد نتائج محفوظة لهذا الموقع بعد. اضغط «إعادة التحليل» لتشغيل التحليل.")
        return

    stamp = _stamp(name)
    s = load_site(name, stamp)
    rad = load_radar(name, stamp)
    info = radar_info(name)
    radar_cap, radar_warn = radar_status_html(info, rad)
    no_radar_note = ("الرادار غير مستخدم" if info and info.get("status") == "skipped" else "لا توجد بيانات رادار")
    meta = s["objects"]
    top_n = REVIEW_TOP_N if st.session_state.get("review_mode", False) else TOP_N  # kept per session
    # an unreliable radar pair never feeds the table: every alert is optical, no agreement shown
    rad_src = rad if rad is not None and rad["status"] != "unreliable" else None
    # blind review: no source column, no radar layer, no radar filter, no radar support anywhere
    hide_source = st.session_state.get("hide_source", False)
    all_rows = alert_rows(s, rad_src, top_n)
    radar_filter = rad_src is not None and not hide_source and st.session_state.get("radar_filter", False)
    rows = [r for r in all_rows if r["source"] in ("both", "radar")] if radar_filter else all_rows
    decisions = load_decisions()
    status_of = {r["key"]: decisions.get(alert_id(name, meta, r), {}).get("decision", "pending") for r in rows}
    pending = sum(v == "pending" for v in status_of.values())
    f = st.session_state.get("focus")
    focus = next((r for r in all_rows if f and f.get("site") == name and r["key"] == f.get("key")), None)

    st.write("")
    k1, k2, k3 = st.columns(3)
    k1.markdown(card("تنبيهات بانتظار المراجعة", f'{ltr(pending)} <small>من {ltr(len(rows))}</small>'), unsafe_allow_html=True)
    k2.markdown(card("إجمالي مساحة التغيّرات",
                     f'{ltr(format(meta["total_area_m2"] / 1e4, ",.1f"))} <small>هكتار · '
                     f'{ltr(meta["n_objects"])} تغيّرًا</small>'), unsafe_allow_html=True)
    k3.markdown(card("فترة المقارنة", f'{ltr(meta["before_date"], "font-size:1.2rem")}'
                     f' <small>إلى</small> {ltr(meta["after_date"], "font-size:1.2rem")}'),
                unsafe_allow_html=True)

    st.markdown('<div class="m-section">الخريطة والصور</div>', unsafe_allow_html=True)
    c_map, c_before, c_after = st.columns([1.25, 1, 1], gap="medium")
    with c_map:
        cap = (f"مكبّرة على التغيّر رقم {ltr(focus['rank'])} — «إغلاق» تحت الصف المعروض يعيد العرض الكامل" if focus
               else "التغيّرات ملوّنة حسب الخطورة — اضغط على أي تغيّر للتفاصيل")
        st.markdown(f'<div class="m-cap">{cap}</div>', unsafe_allow_html=True)
        show_radar = st.toggle("طبقة تغيّر الرادار", key="radar_layer", disabled=rad is None or hide_source,
                               help="مخفية أثناء المراجعة دون عمود المصدر" if hide_source else
                               "تغيّر Sentinel-1 (|ΔVV| > 3 dB، أو |ΔVH| > 3 dB حيث VH > -25 dB) بحدود متقطعة"
                               if rad else "الرادار غير متاح لهذا الموقع (انظر السطر تحت الخريطة)")
        components.html(map_html(name, stamp, theme, focus["key"] if focus else None,
                                 show_radar and rad is not None and not hide_source), height=470)
        st.markdown(f'<div class="m-cap">{radar_cap}</div>', unsafe_allow_html=True)
        if radar_warn:
            st.markdown(f'<div class="m-warn" style="margin-top:.5rem;font-weight:400">{radar_warn}</div>',
                        unsafe_allow_html=True)
        attribution()
    with c_before:
        show = st.toggle("إظهار التغيّرات على الصور", value=True)
        st.image(overlay(name, stamp, "before", theme) if show else s["rgb_before"], use_container_width=True)
        st.markdown(f'<div class="m-cap">قبل · {ltr(meta["before_date"])}</div>',
                    unsafe_allow_html=True)
        attribution()
    with c_after:
        st.markdown('<div style="height:2.35rem"></div>', unsafe_allow_html=True)
        st.image(overlay(name, stamp, "after", theme) if show else s["rgb_after"], use_container_width=True)
        st.markdown(f'<div class="m-cap">بعد · {ltr(meta["after_date"])}</div>',
                    unsafe_allow_html=True)
        attribution()

    c_head, c_filter, c_hide, c_review = st.columns([2.3, 1.25, 1.15, 1.3], vertical_alignment="bottom")
    with c_head:
        st.markdown(f'<div class="m-section">التنبيهات مرتبة حسب الخطورة ({ltr(len(rows))})</div>',
                    unsafe_allow_html=True)
    with c_filter:
        st.toggle("عرض المؤكَّد بالرادار فقط", key="radar_filter", disabled=rad_src is None or hide_source,
                  help=(f"يعرض التنبيهات التي يدعمها الرادار («الاثنين»: {int(rad['support_fraction'] * 100)}% "
                        f"على الأقل من بكسلات التغيّر يرصدها الرادار) والتنبيهات الرادارية تحت قناع الغيوم («رادار»)"
                        if rad_src else "الرادار غير متاح أو غير موثوق لهذا الموقع"))
    with c_hide:
        st.toggle("إخفاء عمود المصدر", key="hide_source",
                  help="مراجعة دون رؤية دعم الرادار: يُخفي عمود المصدر وطبقة الرادار وفلتره، "
                       "ويُحفظ مع كل قرار أنه اتُّخذ والمصدر مخفي")
    with c_review:
        # widget labels take no HTML: isolate the number with Unicode LRI ... PDI instead of <bdi>
        st.toggle(f"جلسة مراجعة: أعلى {chr(0x2066)}{REVIEW_TOP_N}{chr(0x2069)} تنبيهًا", key="review_mode",
                  help=f"يعرض أعلى {REVIEW_TOP_N} تنبيهًا بدل {TOP_N} لجمع قرارات المحلل كبيانات مرجعية")
    if hide_source:
        pass  # nothing about radar support next to the table during blind review
    elif rad is not None and rad["status"] == "unreliable":  # one line, next to the column it affects
        st.markdown('<div class="m-warn" style="margin:0 0 .6rem;font-weight:400">'
                    'الرادار غير موثوق لهذا الموقع، فالتنبيهات بصرية فقط</div>', unsafe_allow_html=True)
    elif rad is None:
        st.markdown(f'<div class="m-cap" style="margin-bottom:.4rem">{radar_cap}</div>', unsafe_allow_html=True)
    headers = ["الترتيب", "الخطورة", "المساحة (هكتار)", "متوسط الثقة", "المصدر", "الإحداثيات", "الحالة", "", "", ""]
    widths = [0.55, 1.05, 0.95, 0.8, 1.35, 1.8, 1.2, 0.75, 0.75, 0.75]
    if hide_source:  # drop the source column entirely
        del headers[4], widths[4]
    with st.container(border=True, key="alerts"):
        head = st.columns(widths, vertical_alignment="center")
        for col, text in zip(head, headers):
            col.markdown(f'<span class="m-head">{text}</span>', unsafe_allow_html=True)
        if not rows:
            st.markdown('<div class="m-cap" style="padding:.8rem 0">لا توجد تنبيهات يدعمها الرادار في هذه القائمة.</div>',
                        unsafe_allow_html=True)
        for o in rows:
            cols = st.columns(widths, vertical_alignment="center")
            if hide_source:  # keep the same column indices below; index 4 (source) is never written when hidden
                cols = cols[:4] + [None] + cols[4:]
            label, s_key = STATUS[status_of[o["key"]]]
            cols[0].markdown(f'<strong>{ltr(o["rank"])}</strong>', unsafe_allow_html=True)
            if o["kind"] == "optical":
                color = f'var(--m-{o["tier"]})'
                # severity colour on the dot and border; label text stays in the text colour for contrast
                cols[1].markdown(f'<span class="m-tier" style="border-color:{color}">'
                                 f'<span class="m-dot" style="background:{color}"></span>'
                                 f'{SEVERITY_TIER_AR[o["tier"]]} {ltr(format(o["severity"], ".2f"))}</span>',
                                 unsafe_allow_html=True)
                cols[3].markdown(ltr(f"{o['mean_confidence'] * 100:.0f}%"), unsafe_allow_html=True)
            else:  # radar-only: no model confidence, so no severity score
                cols[1].markdown('<span class="m-cap">—</span>', unsafe_allow_html=True)
                cols[3].markdown('<span class="m-cap">—</span>', unsafe_allow_html=True)
            cols[2].markdown(ltr(f"{o['area_m2'] / 1e4:,.2f}"), unsafe_allow_html=True)
            # one line: the source word, plus the radar agreement as a small muted, isolated percentage
            pct, tip = "", ""
            if o["kind"] == "radar":
                tip = "رادار فقط، تحت قناع الغيوم"
            elif rad_src is None:
                tip = ("الرادار غير موثوق لهذا الموقع" if rad is not None else no_radar_note)
            elif o["coverage"] is not None and o["coverage"] < 0.5:
                tip = "خارج تغطية الرادار"
            elif o["agreement"] is not None:
                tip = "نسبة بكسلات التغيّر التي يرصدها الرادار"
                pct = f'<span class="m-src-pct">{ltr(format(o["agreement"], ".0%"))}</span>'
            if not hide_source:
                cols[4].markdown(f'<span class="m-src" title="{tip}">{SOURCE_AR[o["source"]]}{pct}</span>',
                                 unsafe_allow_html=True)
            cols[5].markdown(ltr(f"{o['centroid_lat']:.5f}, {o['centroid_lon']:.5f}"),
                             unsafe_allow_html=True)
            cols[6].markdown(f'<span class="m-status" style="color:var(--m-{s_key})">{label}</span>', unsafe_allow_html=True)
            current = status_of[o["key"]]
            viewing = focus is not None and focus["key"] == o["key"]
            cols[7].button("معروض" if viewing else "عرض", key=f"v-{name}-{o['key']}", use_container_width=True,
                           disabled=viewing, on_click=set_focus, args=(name, o["key"]),
                           help="تكبير الخريطة على هذا التغيّر وعرض قصاصات قبل/بعد تحت هذا الصف")
            cols[8].button("تأكيد", key=f"c-{name}-{o['key']}", type="primary", use_container_width=True,
                           disabled=current == "confirmed", on_click=record_decision,
                           args=(name, meta, o, "confirmed", hide_source))
            cols[9].button("رفض", key=f"r-{name}-{o['key']}", use_container_width=True,
                           disabled=current == "rejected", on_click=record_decision,
                           args=(name, meta, o, "rejected", hide_source))
            if viewing:  # comparison right under the row: view and decide without scrolling
                focus_panel(name, stamp, theme, meta, focus, hide_source)
    st.markdown(f'<div class="m-cap" style="margin-top:.5rem">تُحفظ القرارات مع وقتها في '
                f'{ltr("outputs/decisions.jsonl")}</div>', unsafe_allow_html=True)

    st.markdown('<div class="m-section">التقرير</div>', unsafe_allow_html=True)
    st.markdown(report_html(name), unsafe_allow_html=True)
    st.markdown(f'<div class="m-warn">{CONFIRMATION_LINE}</div>', unsafe_allow_html=True)


if __name__ == "__main__":  # streamlit runs the script as __main__
    main()
