<p align="center"><img src="static/brand/logo_readme.png" alt="Mirsad logo" width="420"></p>

<p align="center"><b>🥉 3rd Place, GeoSpace Hackathon 2026: Defense & Geospatial Applications</b><br>
Center for Innovation and Entrepreneurship, Imam Mohammad Ibn Saud Islamic University</p>

<p align="center"><a href="https://ali-al-zahrani.github.io/mirsad/"><b>🌐 Live demo: ali-al-zahrani.github.io/mirsad</b></a></p>

# Mirsad (مرصاد)

Mirsad is an AI early-warning system that detects changes at sites from free satellite imagery (Sentinel-2 and Sentinel-1) and writes an early-warning report in Arabic for analysts. The reports are generated in Arabic by ALLaM-7B (SDAIA), running locally. Mirsad takes no automatic action: an analyst confirms or rejects every alert, and the decision is saved.

Built for the GeoSpace hackathon (AI & Defense Data Analytics track).

> **Demo sites are a simulation.** The three sites are public civilian construction sites in Saudi Arabia (King Salman Park in Riyadh; The Line and Sindalah Island in NEOM). They are used only as a simulation and are not military sites.

## How it works

1. **Imagery:** Sentinel-2 scenes for two dates from Copernicus Data Space (L2A for display, the NDBI index and the SCL cloud mask; L1C as model input).
2. **Spectral filter:** the NDBI difference with the cloud mask removes areas that did not change.
3. **Change detection model:** FC-Siam-diff (PyTorch) trained on OSCD with 4 bands (B02, B03, B04, B08); reference code: [rcdaudt/fully_convolutional_change_detection](https://github.com/rcdaudt/fully_convolutional_change_detection).
4. **Severity ranking:** changed pixels are grouped into objects (8-connected, at least 9 px); severity = mean confidence × log10(area in m²).
5. **Radar check:** Sentinel-1 (VV/VH, median of 3 scenes per date) shows whether radar supports each optical alert and finds change under clouds. If the radiometric check fails, the radar pair is marked "unreliable" and alerts are shown as optical only.
6. **Arabic report:** ALLaM-7B-Instruct (SDAIA), running locally through Ollama at temperature 0, writes only a short narrative with no digits. All numbers are written by code from the detection output (JSON), and every number in the report is then checked automatically against that input.
7. **UI:** a right-to-left Arabic Streamlit app with a map, before/after images, a ranked alerts table and confirm/reject buttons. It runs offline from saved results.

## Measured results

All numbers below are copied from the JSON files in `outputs/`; none are estimated.

**1) Model on the OSCD test set (10 image pairs)** — `outputs/oscd_test_metrics_final.json`
The threshold (0.15) and minimum object size (9 px) were chosen on separate validation pairs; the test set was then measured once.

| Level | Precision | Recall | F1 |
|---|---|---|---|
| Objects | 32.2% | 88.3% (574 of 650 real changes) | 47.2% |
| Pixels | 23.5% | 75.3% | 35.8% |

False alarm rate over all objects: 67.8%. Inference time for the 10 test images: 1.32 s.

**2) Severity ranking on OSCD** — `outputs/severity_oscd_eval.json`
Precision of the top K objects per image. "Lenient": the object touches a real change. "Strict": at least 25% of its pixels are real change.

| | All objects | Top 10 | Top 20 |
|---|---|---|---|
| Precision (lenient) | 32.2% | 75.0% | 64.5% |
| Precision (strict) | 27.6% | 53.0% | 45.0% |

**3) Analyst review on the sites** — `outputs/review_precision.json`
Share of the reviewed alerts that the analyst confirmed.

| Site | Top 10 | Top 20 |
|---|---|---|
| King Salman Park | 9 of 10 (90%) | 13 of 20 (65%) |
| The Line (west) | 3 of 8 (37.5%) | 6 of 14 (42.9%) |
| Sindalah Island (6 alerts only) | 4 of 4 (100%) | 4 of 4 (100%) |
| The Line, cloudy day (test case) | 10 of 10 (100%) | 14 of 20 (70%) |

On the cloudy day, the analyst reviewed the top 20 alerts with the radar source column hidden: 0 of 7 radar-supported alerts were rejected, against 6 of 13 (46.2%) unsupported ones.

**4) Arabic report** — `outputs/*_report_check.json`
Report step time (LLM narrative and checks): 11.6 s (King Salman Park), 5.6 s (The Line), 10.1 s (Sindalah). The number check passed on all three: 0 numbers flagged out of 95, 67 and 43. The model ran 100% on the GPU.

## Setup

Full Windows setup steps are in [SETUP_LAPTOP.md](SETUP_LAPTOP.md). In short:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -r requirements.txt
Copy-Item .env.example .env   # SH_CLIENT_ID and SH_CLIENT_SECRET from Copernicus Data Space
.venv\Scripts\python -m streamlit run app.py
```

**Note:** this repository does not contain the satellite scenes (`data/`) or the intermediate `*.npz` files, so they must be generated before the UI can show a site:

```powershell
.venv\Scripts\python -m src.data
.venv\Scripts\python -m src.spectral
.venv\Scripts\python -m src.model predict king_salman_park
.venv\Scripts\python -m src.severity site king_salman_park
.venv\Scripts\python -m src.radar run king_salman_park
.venv\Scripts\python -m src.report zones king_salman_park
.venv\Scripts\python -m src.report generate king_salman_park
```

Repeat the per-site commands for `the_line_west` and `sindalah_island`. Review statistics: `.venv\Scripts\python -m src.review`.

## Not included in this repository

- **ALLaM weights:** pulled through Ollama with `ollama pull hf.co/DevQuasar-8/ALLaM-AI.ALLaM-7B-Instruct-preview-GGUF:Q4_K_M`. Source: [ALLaM-AI/ALLaM-7B-Instruct-preview](https://huggingface.co/ALLaM-AI/ALLaM-7B-Instruct-preview); GGUF build: [DevQuasar-8/ALLaM-AI.ALLaM-7B-Instruct-preview-GGUF](https://huggingface.co/DevQuasar-8/ALLaM-AI.ALLaM-7B-Instruct-preview-GGUF).
- **OSCD data:** from [Onera Satellite Change Detection](https://rcdaudt.github.io/oscd/); the copy used here is [blanchon/OSCD_MSI](https://huggingface.co/datasets/blanchon/OSCD_MSI).
- **Sentinel scenes:** downloaded from [Copernicus Data Space Ecosystem](https://dataspace.copernicus.eu/) with `src.data`.
- **Model weights:** only the deployed model `models/fc_siam_diff_4band_final.pt` and its config are included.

## License

| Part | License |
|---|---|
| Source code | MIT, see [LICENSE](LICENSE) |
| Model weights in `models/` (trained on OSCD labels) | CC BY-NC-SA 4.0 (non-commercial, attribution, share-alike), see [models/LICENSE.md](models/LICENSE.md) |
| Satellite imagery and images derived from it | Contains modified Copernicus Sentinel data 2026 |
| Vendored Leaflet and IBM Plex Sans Arabic in `static/` | their own licenses, in their folders |

OSCD data and ALLaM weights are not included in this repository (sources linked above).

## OSCD citation

Daudt, R.C., Le Saux, B., Boulch, A., Gousseau, Y. "Urban Change Detection for Multispectral Earth Observation Using Convolutional Neural Networks", IGARSS 2018.
