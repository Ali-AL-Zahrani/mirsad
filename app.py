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
from src.data import DATA_DIR, ROOT, load_sites
from src.report import CONFIRMATION_LINE, LLM_MODEL, render_report_html
from src.severity import SEVERITY_TIER_AR, SEVERITY_TIERS, severity_tier

OUTPUT_DIR = ROOT / "outputs"
DECISIONS_PATH = OUTPUT_DIR / "decisions.jsonl"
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


LEAFLET_JS, LEAFLET_CSS = "/app/static/vendor/leaflet/leaflet.js", "/app/static/vendor/leaflet/leaflet.css"
FONT_STACK = "'IBM Plex Sans Arabic', 'Segoe UI', Tahoma, sans-serif"
_AR = "U+0600-06FF, U+0750-077F, U+0870-088E, U+0890-0891, U+0897-08E1, U+08E3-08FF, U+200C-200E, U+FB50-FDFF, U+FE70-FEFC"
_LAT = "U+0000-00FF, U+0131, U+0152-0153, U+2000-206F, U+20AC, U+2122, U+2190-2193, U+2212"
FONT_FACES = "\n".join(
    f"@font-face {{font-family:'IBM Plex Sans Arabic'; font-weight:{w}; font-display:swap; unicode-range:{rng};"
    f" src:url('/app/static/fonts/ibm-plex-sans-arabic-{sub}-{w}-normal.woff2') format('woff2');}}"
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

def _stamp(name: str) -> tuple:
    files = [OUTPUT_DIR / f"{name}_{s}" for s in ("objects.json", "objects.npz", "report.md", "report_check.json")]
    files += [DATA_DIR / name / f"{s}.tif" for s in ("before", "after")]
    return tuple(p.stat().st_mtime if p.exists() else None for p in files)


def has_results(name: str) -> bool:
    return all(_stamp(name))


@st.cache_data(show_spinner=False)
def load_site(name: str, stamp: tuple) -> dict:
    objects = json.loads((OUTPUT_DIR / f"{name}_objects.json").read_text(encoding="utf-8"))
    labels = np.load(OUTPUT_DIR / f"{name}_objects.npz")["labels"]
    with rasterio.open(DATA_DIR / name / "before.tif") as src:
        before, transform, crs, bounds = src.read().astype(np.float32), src.transform, src.crs, src.bounds
    with rasterio.open(DATA_DIR / name / "after.tif") as src:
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
                      "properties": {"id": o["id"], "rank": o["rank"], "area": f"{o['area_m2'] / 1e4:,.2f}",
                                     "conf": f"{o['mean_confidence'] * 100:.0f}%", "tier_key": o["tier"],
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


@st.cache_data(show_spinner=False)
def map_html(name: str, stamp: tuple, theme: str, focus_id: int | None = None) -> str:
    s, c = load_site(name, stamp), THEMES[theme]
    base = _basemap(name, stamp)
    focus = next((o for o in s["objects"]["objects"] if o["id"] == focus_id), None)
    fit_bounds = _window_latlon(s, focus_window(s, focus)) if focus else base["bounds"]
    (south, west), (north, east) = base["bounds"]

    m = folium.Map(location=[(south + north) / 2, (west + east) / 2], tiles=None, control_scale=True,
                   attribution_control=False, zoom_snap=0.25)
    m.default_js = [("leaflet", LEAFLET_JS)]       # local copies: no CDN, no internet
    m.default_css = [("leaflet_css", LEAFLET_CSS)]
    folium.raster_layers.ImageOverlay(base["url"], bounds=base["bounds"]).add_to(m)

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
        popup=folium.GeoJsonPopup(fields=["rank", "area", "conf", "tier"],
                                  aliases=["الترتيب", "المساحة (هكتار)", "متوسط الثقة", "الخطورة"],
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
def focus_chips(name: str, stamp: tuple, oid: int, theme: str) -> dict:
    """Cropped before/after around one object from the precomputed images: plain, and with only its outline."""
    s = load_site(name, stamp)
    o = next(o for o in s["objects"]["objects"] if o["id"] == oid)
    r0, c0, r1, c1 = focus_window(s, o)
    scale = max(1, CHIP_PX // max(r1 - r0, c1 - c0))

    def up(a: np.ndarray) -> np.ndarray:
        return a.repeat(scale, axis=0).repeat(scale, axis=1)

    before, after = up(s["rgb_before"][r0:r1, c0:c1]), up(s["rgb_after"][r0:r1, c0:c1])
    mask = up(s["labels"][r0:r1, c0:c1] == oid)
    # 2 px outline on the displayed grid; border_value=1 so no line where the crop cuts the object
    edge = mask & ~ndimage.binary_erosion(mask, iterations=2, border_value=1)
    # 1 px dark halo just outside the outline so it reads on bright desert and on grey city alike
    # (the grey "low" colour alone disappears on urban imagery)
    halo = ndimage.binary_dilation(mask, iterations=1) & ~mask
    colour = _hex_rgb(THEMES[theme][o["tier"]]).astype(np.uint8)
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


def record_decision(name: str, meta: dict, o: dict, decision: str) -> None:
    rec = {"timestamp": datetime.now().astimezone().isoformat(timespec="seconds"), "site": name,
           "alert_id": alert_id(name, meta, o), "decision": decision, "rank": o["rank"],
           "area_m2": o["area_m2"], "mean_confidence": o["mean_confidence"], "severity": o["severity"],
           "lat": o["centroid_lat"], "lon": o["centroid_lon"], "before_date": meta["before_date"],
           "after_date": meta["after_date"], "model": meta["model"]}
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

def set_focus(name: str, oid: int) -> None:
    st.session_state["focus"] = {"site": name, "id": oid}


def clear_focus() -> None:
    st.session_state.pop("focus", None)


def card(label: str, value: str) -> str:
    return f'<div class="m-card"><div class="lbl">{label}</div><div class="val">{value}</div></div>'


def attribution() -> None:
    st.markdown(f'<div class="m-attr">{ATTRIBUTION}</div>', unsafe_allow_html=True)


def report_html(name: str) -> str:
    """RTL report built from the same facts JSON and narrative as outputs/<site>_report.md."""
    facts = json.loads((OUTPUT_DIR / f"{name}_report_input.json").read_text(encoding="utf-8"))
    narrative = json.loads((OUTPUT_DIR / f"{name}_report_check.json").read_text(encoding="utf-8"))["narrative"]
    return render_report_html(facts, narrative)


def focus_panel(name: str, stamp: tuple, theme: str, meta: dict, focus: dict) -> None:
    """Comparison panel for the viewed alert, rendered directly under its row in the alerts table."""
    ch = focus_chips(name, stamp, focus["id"], theme)
    area_ha = format(focus["area_m2"] / 1e4, ",.2f")
    conf = format(focus["mean_confidence"] * 100, ".0f") + "%"
    window = format(ch["width_m"], ",.0f") + " × " + format(ch["height_m"], ",.0f")
    with st.container(border=True, key="focus_panel"):
        t1, t2 = st.columns([6, 1], vertical_alignment="center")
        t1.markdown(
            f'<div class="m-focus-title">التغيّر رقم {ltr(focus["rank"])} · '
            f'{ltr(area_ha)} هكتار · ثقة {ltr(conf)} · خطورة {SEVERITY_TIER_AR[focus["tier"]]}</div>'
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


def main() -> None:
    st.set_page_config(page_title="مرصاد", page_icon="🛰️", layout="wide")
    theme = "dark" if st.session_state.get("theme_toggle", False) else "light"  # default light, kept per session
    st.markdown(theme_vars(theme) + CSS, unsafe_allow_html=True)

    sites = load_sites()
    names = {s["name"]: s.get("name_ar", s["name"]) for s in sites}

    c_title, c_site, c_btn, c_theme = st.columns([5, 3, 1.4, 0.7], vertical_alignment="bottom")
    with c_title:
        st.markdown('<div class="m-title">مرصاد</div><p class="m-sub">رصد التغيّرات من صور الأقمار الصناعية المفتوحة '
                    'وإصدار تنبيهات مبكرة للمحللين</p>', unsafe_allow_html=True)
    with c_site:
        name = st.selectbox("الموقع", list(names), format_func=names.get)
    with c_btn:
        reanalyse = st.button("إعادة التحليل", use_container_width=True,
                              help="يعيد تنزيل الصور وتشغيل النموذج والتقرير لهذا الموقع "
                                   "(يتطلب الإنترنت وبطاقة الرسوميات)")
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
    meta, objects = s["objects"], s["objects"]["objects"]
    top_n = REVIEW_TOP_N if st.session_state.get("review_mode", False) else TOP_N  # kept per session
    top = objects[:top_n]
    decisions = load_decisions()
    status_of = {o["id"]: decisions.get(alert_id(name, meta, o), {}).get("decision", "pending") for o in top}
    pending = sum(v == "pending" for v in status_of.values())
    f = st.session_state.get("focus")
    focus = next((o for o in objects if f and f["site"] == name and o["id"] == f["id"]), None)

    st.write("")
    k1, k2, k3 = st.columns(3)
    k1.markdown(card("تنبيهات بانتظار المراجعة", f'{ltr(pending)} <small>من {ltr(len(top))}</small>'), unsafe_allow_html=True)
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
        components.html(map_html(name, stamp, theme, focus["id"] if focus else None), height=470)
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

    c_head, c_review = st.columns([3, 1.3], vertical_alignment="bottom")
    with c_head:
        st.markdown(f'<div class="m-section">التنبيهات مرتبة حسب الخطورة (أعلى {ltr(len(top))})</div>',
                    unsafe_allow_html=True)
    with c_review:
        # widget labels take no HTML: isolate the number with Unicode LRI ... PDI instead of <bdi>
        st.toggle(f"جلسة مراجعة: أعلى {chr(0x2066)}{REVIEW_TOP_N}{chr(0x2069)} تنبيهًا", key="review_mode",
                  help=f"يعرض أعلى {REVIEW_TOP_N} تنبيهًا بدل {TOP_N} لجمع قرارات المحلل كبيانات مرجعية")
    widths = [0.55, 1.05, 1.1, 0.95, 2.0, 1.35, 0.8, 0.8, 0.8]
    with st.container(border=True, key="alerts"):
        head = st.columns(widths, vertical_alignment="center")
        for col, text in zip(head, ["الترتيب", "الخطورة", "المساحة (هكتار)", "متوسط الثقة", "الإحداثيات",
                                    "الحالة", "", "", ""]):
            col.markdown(f'<span class="m-head">{text}</span>', unsafe_allow_html=True)
        for o in top:
            cols = st.columns(widths, vertical_alignment="center")
            color = f'var(--m-{o["tier"]})'
            label, s_key = STATUS[status_of[o["id"]]]
            cols[0].markdown(f'<strong>{ltr(o["rank"])}</strong>', unsafe_allow_html=True)
            # severity colour on the dot and border; label text stays in the text colour for contrast
            cols[1].markdown(f'<span class="m-tier" style="border-color:{color}">'
                             f'<span class="m-dot" style="background:{color}"></span>'
                             f'{SEVERITY_TIER_AR[o["tier"]]} {ltr(format(o["severity"], ".2f"))}</span>',
                             unsafe_allow_html=True)
            cols[2].markdown(ltr(f"{o['area_m2'] / 1e4:,.2f}"), unsafe_allow_html=True)
            cols[3].markdown(ltr(f"{o['mean_confidence'] * 100:.0f}%"), unsafe_allow_html=True)
            cols[4].markdown(ltr(f"{o['centroid_lat']:.5f}, {o['centroid_lon']:.5f}"),
                             unsafe_allow_html=True)
            cols[5].markdown(f'<span class="m-status" style="color:var(--m-{s_key})">{label}</span>', unsafe_allow_html=True)
            current = status_of[o["id"]]
            viewing = focus is not None and focus["id"] == o["id"]
            cols[6].button("معروض" if viewing else "عرض", key=f"v-{name}-{o['id']}", use_container_width=True,
                           disabled=viewing, on_click=set_focus, args=(name, o["id"]),
                           help="تكبير الخريطة على هذا التغيّر وعرض قصاصات قبل/بعد تحت هذا الصف")
            cols[7].button("تأكيد", key=f"c-{name}-{o['id']}", type="primary", use_container_width=True,
                           disabled=current == "confirmed", on_click=record_decision,
                           args=(name, meta, o, "confirmed"))
            cols[8].button("رفض", key=f"r-{name}-{o['id']}", use_container_width=True,
                           disabled=current == "rejected", on_click=record_decision,
                           args=(name, meta, o, "rejected"))
            if viewing:  # comparison right under the row: view and decide without scrolling
                focus_panel(name, stamp, theme, meta, focus)
    st.markdown(f'<div class="m-cap" style="margin-top:.5rem">تُحفظ القرارات مع وقتها في '
                f'{ltr("outputs/decisions.jsonl")}</div>', unsafe_allow_html=True)

    st.markdown('<div class="m-section">التقرير</div>', unsafe_allow_html=True)
    st.markdown(report_html(name), unsafe_allow_html=True)
    st.markdown(f'<div class="m-warn">{CONFIRMATION_LINE}</div>', unsafe_allow_html=True)


if __name__ == "__main__":  # streamlit runs the script as __main__
    main()
