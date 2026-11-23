# Mirsad (مرصاد)

AI system that detects changes at sensitive sites from free satellite imagery and generates early-warning reports in Arabic for analysts.
Built for the GeoSpace hackathon (track: AI and Defense Data Analysis). Solo developer.

## Deadlines
- Development week: Nov 23–27, 2026. Submission: Fri Nov 27. Judging starts Nov 29.
- Rule: every day ends with a working end-to-end version, even if simple.

## Prototype scope
1. User selects one of 3 sites on a map.
2. System shows Sentinel-2 imagery (and Sentinel-1 if time allows) for the site on two dates.
3. Spectral filter (NDBI difference) removes unchanged areas, then a deep learning model detects changes.
4. Each change gets a severity score based on its area.
5. An open LLM writes an Arabic alert report from detection results only, with before/after images.
6. User confirms or rejects the alert; the decision is saved.

Priority if time runs short: (1) change detection + map + Arabic report, (2) Sentinel-1, (3) saving analyst decisions.

## Hard constraints
- Open data only: Copernicus (Sentinel-1/2) and OSCD. No commercial or classified imagery.
- Demo sites are public civilian construction sites in Saudi Arabia (Riyadh and NEOM) as a simulation, not real military sites.
- The system takes no automatic action; every alert requires user confirmation.
- Reports are generated only from structured detection output (JSON) and must not add facts not present in it.
- Open-source tools/models with permissive licenses (e.g. Apache 2.0).
- Every displayed map/image carries: "Contains modified Copernicus Sentinel data 2026".
- Never hardcode or commit secrets. Read them from `.env` and add `.env` to `.gitignore`.

## Stack
- Python 3.11, numpy, rasterio, matplotlib
- Data access: `sentinelhub` via Copernicus Data Space Ecosystem (CDSE)
  - token url: https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token
  - base url: https://sh.dataspace.copernicus.eu
  - `.env` vars: `SH_CLIENT_ID`, `SH_CLIENT_SECRET`
- Hardware: Windows, NVIDIA RTX 5060 Ti (8 GB VRAM, Blackwell). All training and inference run locally.
  - Install CUDA PyTorch, not the CPU default: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`
  - Verify with `torch.cuda.is_available()` before training.
  - 8 GB VRAM: keep batch sizes small; do not run the LLM and training at the same time.
- Model: PyTorch, starting from the OSCD reference code (FC-Siam-diff): https://github.com/rcdaudt/fully_convolutional_change_detection
- Report: ALLaM-7B-Instruct-preview (SDAIA, apache-2.0 per HF metadata) via Ollama, model hf.co/DevQuasar-8/ALLaM-AI.ALLaM-7B-Instruct-preview-GGUF:Q4_K_M, num_ctx 1280 / num_predict 256 to stay 100% on GPU with the UI open (measured: worst retry prompt 783 tokens). Fallback: qwen2.5:7b.
- UI: Streamlit + Folium/Leafmap, RTL for Arabic text

## Project structure
```
mirsad/
  CLAUDE.md
  .env               # not committed
  config/sites.yaml  # name, lat, lon, before date, after date
  src/data.py        # download imagery from CDSE into data/
  src/spectral.py    # NDBI difference + cloud mask from SCL
  src/model.py       # change detection model (train + inference)
  src/severity.py    # group pixels into changes + severity score
  src/report.py      # Arabic report generation from JSON
  app.py             # Streamlit UI
  data/  models/  outputs/
  tests/
```

## Success metrics (measure, never assume)
- Detection rate: 80% of known changes (object level, not pixel level)
- False alarms: under 20%
- Report time: under 10 minutes from image input
- Radar detection under clouds: 70%
- Report clarity: 80% of 5 testers understand it without help

## Daily plan
- Mon 23: fix The Line + start Streamlit UI
- Tue 24: full UI
- Wed 25: Sentinel-1 on the cloudy pair + manual ground truth for king_salman_park
- Thu 26: tests, presentation, backup video
- Fri 27: buffer and early submission

## Working style
- Simple, direct code that works today; no over-engineering.
- Run and verify each part before moving on.
- Explain to the developer in Arabic; code and comments in English.
- For any metric (accuracy, time), state how it was measured; never estimate.
