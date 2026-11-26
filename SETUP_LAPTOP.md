# Mirsad - laptop setup (Windows)

This package contains the full project: code, config, Sentinel-1/2 scenes, the cloudy The Line test case,
OSCD parquet files, trained model weights, all precomputed outputs (reports, PNGs, radar results,
`decisions.jsonl`, `review_precision.json`), slide images, the vendored Leaflet and IBM Plex Sans Arabic fonts.
Not included: `.venv\` (rebuild it below), `.env` (your secrets; recreate it below), `__pycache__\`.

All commands are for **PowerShell**, run from the project folder.

## 1. Unzip

Unzip to a local folder that is **not** inside OneDrive, for example:

```powershell
Expand-Archive -Path .\mirsad_portable.zip -DestinationPath C:\Users\$env:USERNAME\Desktop
cd C:\Users\$env:USERNAME\Desktop\mirsad
```

## 2. Python 3.11 and the virtual environment

Install Python 3.11 from https://www.python.org/downloads/ (tick "Add python.exe to PATH"), or:

```powershell
winget install -e --id Python.Python.3.11
```

Create the venv with 3.11 explicitly (the `py` launcher picks the version even if a newer Python is installed):

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
```

## 3. PyTorch (install BEFORE requirements.txt)

`requirements.txt` lists `torch` without a build; installing PyTorch first makes pip keep the build you chose.

NVIDIA GPU (CUDA 12.8 build; needs a recent NVIDIA driver):

```powershell
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

No NVIDIA GPU (CPU build):

```powershell
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Check which one you got (`True` = GPU build working):

```powershell
.venv\Scripts\python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The demo UI does not need the GPU or PyTorch at runtime; PyTorch is only used to re-run the change model.

## 4. Other packages

```powershell
.venv\Scripts\python -m pip install -r requirements.txt
```

Versions tested on the development machine (Python 3.11.18). If the UI layout looks wrong, pin these:

```powershell
.venv\Scripts\python -m pip install streamlit==1.67.0 folium==1.0.0 streamlit-folium==0.27.4 numpy==2.4.6 scipy==1.17.1 rasterio==1.4.4 matplotlib==3.11.2 pyarrow==26.0.1 sentinelhub==3.12.1 shapely==2.2.0 python-dotenv==1.2.4 PyYAML==6.0.4
```

## 5. Ollama and the ALLaM model (only needed to regenerate reports)

Install Ollama from https://ollama.com/download (or `winget install -e --id Ollama.Ollama`), then pull the exact tag
used in `src/report.py` (`LLM_MODEL`); `ollama list` shows 4.3 GB on the development machine:

```powershell
ollama pull hf.co/DevQuasar-8/ALLaM-AI.ALLaM-7B-Instruct-preview-GGUF:Q4_K_M
```

No Modelfile is needed: the code sends its own options with every request
(`src/report.py`, `LLM_OPTIONS`): `temperature 0`, `seed 0`, `num_ctx 1280`, `num_predict 256`.
On the development GPU (8 GB) this kept the model 100% on the GPU; check yours while a report is generating:

```powershell
ollama ps
```

Fallback model named in CLAUDE.md (not wired into the code): `ollama pull qwen2.5:7b`.

## 6. Secrets: `.env`

Copy the template and fill in your own Copernicus Data Space credentials (Sentinel Hub OAuth client):

```powershell
Copy-Item .env.example .env
notepad .env
```

Variables (names only):

- `SH_CLIENT_ID`
- `SH_CLIENT_SECRET`

`.env` is only read when downloading new imagery (`src.data`, `src.radar`). It is in `.gitignore`; never commit it.

## 7. Run the app

```powershell
.venv\Scripts\python -m streamlit run app.py
```

Open http://localhost:8501 . Four sites: King Salman Park, The Line (west), Sindalah Island, and the fixed cloudy
The Line test case ("ذا لاين - يوم غائم").

## 8. Review statistics

P@10 / P@20 from your confirm/reject decisions (`outputs/decisions.jsonl`), plus the radar-support rejection
table for the cloudy pair:

```powershell
.venv\Scripts\python -m src.review
```

## 9. What works offline

Works with **no internet, no GPU, no Ollama**, from the cached files in this package:

- The whole Streamlit UI: map (Sentinel-2 overlays from `data\`, no online tiles), Leaflet and fonts from `static\`,
  alerts table, "عرض" before/after chips, radar layer and source column, the Arabic reports
  (read from `outputs\*_report*.json/md`), confirm/reject buttons (append to `outputs\decisions.jsonl`).
- `python -m src.review`.
- Re-running local stages on cached imagery: `src.spectral`, `src.model predict <site>` (GPU recommended, CPU works
  but slower), `src.severity site <site>`, `src.report zones <site>`.

Needs Ollama running locally with the ALLaM model (no internet once pulled):

- `python -m src.report generate <site>` (the Arabic narrative).

Needs internet and `.env`:

- `python -m src.data` and `python -m src.radar run ...` (download from Copernicus Data Space).
- The "إعادة التحليل" button in the UI (it starts with the download step). It is disabled for the cloudy test case.

For the demo, do not press "إعادة التحليل": everything shown is already computed.

Contains modified Copernicus Sentinel data 2026.
