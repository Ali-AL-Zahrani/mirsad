"""Arabic early-warning report from ranked change objects.

Step 1 (zones): change objects larger than ZONE_PARENT_MIN_M2 (100 ha) are split into activity
zones for reporting: 8-connected regions inside the object where p(change) >= ZONE_PROB and
>= ZONE_MIN_PX pixels. Parent objects and their ranking are unchanged.
-> outputs/<site>_zones.json

Step 2 (generate):
  - All numbers are written by code from the facts JSON: header, top-10 table (area, confidence,
    severity, lat/lon), activity zones, and a fixed line that every alert needs analyst confirmation.
  - The LLM (ALLaM via Ollama, temperature 0) writes only a short Arabic narrative, at most
    MAX_SENTENCES sentences, with no digits. If the narrative contains any digit it is regenerated
    (up to MAX_REGENERATIONS times, telling the model what was wrong); if it still has digits the
    narrative is dropped and the report is published without it.
  - The site's Arabic name comes from config/sites.yaml (name_ar), so the model never invents names.
-> outputs/<site>_report_input.json   (facts JSON; the narrative prompt uses a subset of it)
   outputs/<site>_report.md           (report)
   outputs/<site>_report_check.json   (narrative attempts, digit check, number check, GPU use)

Usage:
  python -m src.report zones king_salman_park
  python -m src.report generate king_salman_park
"""
from __future__ import annotations

import argparse
import html
import json
import re
import time
import urllib.request

import numpy as np
from scipy import ndimage

from src.data import DATA_DIR, ROOT, load_sites

OUTPUT_DIR = ROOT / "outputs"
EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)

ZONE_PARENT_MIN_M2 = 1_000_000   # 100 ha
ZONE_PROB = 0.5
ZONE_MIN_PX = 9
TOP_N = 10
ZONES_LISTED = 5                 # largest zones per object shown in the report (count is always given)

OLLAMA = "http://localhost:11434"
LLM_MODEL = "hf.co/DevQuasar-8/ALLaM-AI.ALLaM-7B-Instruct-preview-GGUF:Q4_K_M"
# Measured 2026-11-23 with the Streamlit UI and browser open (8 GB card):
#   narrative prompt 439-445 tokens, outputs 70-103 tokens; worst-case retry prompt 783 tokens.
#   num_ctx 2048 -> model 5.29 GB, 382 MiB VRAM left; 1280 -> 4.89 GB, 655 MiB left; speed ~75 tok/s for both.
# 1280 fits the worst retry (783 + 256 = 1039) with margin; 1024 would not.
LLM_OPTIONS = {"temperature": 0, "seed": 0, "num_ctx": 1280, "num_predict": 256}
MAX_SENTENCES = 5
MAX_REGENERATIONS = 2            # attempts = 1 + MAX_REGENERATIONS

ATTRIBUTION = "Contains modified Copernicus Sentinel data 2026"
CONFIRMATION_LINE = "تنبيه: كل إنذار في هذا التقرير يتطلب تأكيد المحلل قبل اتخاذ أي إجراء، ولا يتخذ النظام أي إجراء تلقائي."
SCENARIO_AR = "محاكاة على موقع إنشاءات مدني عام"


# ---------------------------------------------------------------- step 1: activity zones

def _site_geo(name: str):
    import rasterio
    from pyproj import Transformer

    with rasterio.open(DATA_DIR / name / "before.tif") as src:
        transform, crs = src.transform, src.crs
    to_wgs84 = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)

    def latlon(r: float, c: float) -> tuple[float, float]:
        lon, lat = to_wgs84.transform(*(transform * (c + 0.5, r + 0.5)))
        return round(lat, 5), round(lon, 5)

    return latlon, abs(transform.a * transform.e)


def activity_zones(name: str, verbose: bool = True) -> dict:
    objects = json.loads((OUTPUT_DIR / f"{name}_objects.json").read_text(encoding="utf-8"))
    labels = np.load(OUTPUT_DIR / f"{name}_objects.npz")["labels"]
    prob = np.load(OUTPUT_DIR / f"{name}_model.npz")["prob"]
    latlon, px_area = _site_geo(name)

    result = {"site": name, "parent_min_area_m2": ZONE_PARENT_MIN_M2, "zone_prob": ZONE_PROB,
              "zone_min_px": ZONE_MIN_PX, "connectivity": 8, "parents": []}
    for obj in objects["objects"]:
        if obj["area_m2"] <= ZONE_PARENT_MIN_M2:
            continue
        inside = (labels == obj["id"]) & (prob >= ZONE_PROB)
        zl, n = ndimage.label(inside, structure=EIGHT_CONNECTED)
        sizes = np.bincount(zl.ravel())
        ids = [i for i in range(1, n + 1) if sizes[i] >= ZONE_MIN_PX]
        means = ndimage.mean(prob, zl, index=ids) if ids else []
        cents = ndimage.center_of_mass(inside, zl, index=ids) if ids else []
        zones = []
        for zid, m, (r, c) in zip(ids, means, cents):
            lat, lon = latlon(r, c)
            zones.append({"area_m2": float(sizes[zid] * px_area), "area_px": int(sizes[zid]),
                          "mean_confidence": round(float(m), 4), "centroid_lat": lat, "centroid_lon": lon})
        zones.sort(key=lambda z: -z["area_px"])
        for i, z in enumerate(zones, 1):
            z["zone"] = i
        zone_area = sum(z["area_m2"] for z in zones)
        result["parents"].append({"rank": obj["rank"], "id": obj["id"], "area_m2": obj["area_m2"],
                                  "n_zones": len(zones), "zones_area_m2": zone_area, "zones": zones})
        if verbose:
            print(f"[{name}] object rank {obj['rank']} ({obj['area_m2'] / 1e4:.2f} ha): {len(zones)} activity zones "
                  f"with p >= {ZONE_PROB}, >= {ZONE_MIN_PX} px, covering {zone_area / 1e4:.2f} ha")
    (OUTPUT_DIR / f"{name}_zones.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


# ---------------------------------------------------------------- facts JSON

def _pct(x: float) -> int:
    return int(x * 100 + 0.5)


def site_name_ar(name: str) -> str:
    site = next((s for s in load_sites() if s["name"] == name), None)
    if not site or not site.get("name_ar"):
        raise ValueError(f"config/sites.yaml has no name_ar for site '{name}'")
    return site["name_ar"]


def build_facts(name: str) -> dict:
    objects = json.loads((OUTPUT_DIR / f"{name}_objects.json").read_text(encoding="utf-8"))
    zones = {p["id"]: p for p in activity_zones(name)["parents"]}
    items = []
    for o in objects["objects"][:TOP_N]:
        item = {"rank": o["rank"], "area_ha": round(o["area_m2"] / 1e4, 2),
                "mean_confidence_pct": _pct(o["mean_confidence"]), "severity": round(o["severity"], 2),
                "lat": round(o["centroid_lat"], 5), "lon": round(o["centroid_lon"], 5)}
        if o["id"] in zones:
            p = zones[o["id"]]
            item["activity_zones_count"] = p["n_zones"]
            item["activity_zones"] = [
                {"zone": z["zone"], "area_ha": round(z["area_m2"] / 1e4, 2),
                 "mean_confidence_pct": _pct(z["mean_confidence"]), "lat": z["centroid_lat"], "lon": z["centroid_lon"]}
                for z in p["zones"][:ZONES_LISTED]]
        items.append(item)
    return {
        "site": name,
        "name_ar": site_name_ar(name),
        "scenario_ar": SCENARIO_AR,
        "satellite": "Sentinel-2",
        "before_date": objects["before_date"],
        "after_date": objects["after_date"],
        "total_change_objects": objects["n_objects"],
        "total_change_area_ha": round(objects["total_area_m2"] / 1e4, 2),
        "objects_listed": len(items),
        "severity_definition": "mean_confidence * log10(area_m2)",
        "objects": items,
        "requires_analyst_confirmation": True,
    }


def narrative_facts(facts: dict) -> dict:
    """Number-free facts for the narrative prompt: the model gets nothing it could copy as a digit.

    Every value is text or a boolean derived by code from `facts`. Comparisons are spelled out as
    Arabic sentences (booleans like "most_of_area" were misread as "most of the site"):
      changes_detected     total_change_objects > 0
      multiple_changes     total_change_objects > 1
      largest_change_ar    whether rank-1 area > 50% of the total *changed* area (never the site area)
      activity_zones_ar    whether the rank-1 object was split into activity zones (> 100 ha)
    """
    objs = facts["objects"]
    n, total = facts["total_change_objects"], facts["total_change_area_ha"]
    majority = bool(objs) and total > 0 and objs[0]["area_ha"] > 0.5 * total
    zoned = bool(objs) and "activity_zones" in objs[0]
    payload = {
        "name_ar": facts["name_ar"],
        "scenario_ar": facts["scenario_ar"],
        "imagery_ar": "صور أقمار صناعية مفتوحة قبل التغيّر وبعده",
        "changes_detected": n > 0,
        "multiple_changes": n > 1,
        "detection_status_ar": "التغيّرات مرصودة آليًا وغير مؤكدة، وتنتظر مراجعة المحلل",
        "ranked_by_ar": "الخطورة، وتجمع بين متوسط ثقة النموذج ومساحة التغيّر",
        "largest_change_ar": ("التغيّر الأعلى خطورة يشكّل معظم مساحة التغيّرات المرصودة (وليس معظم مساحة الموقع)"
                              if majority else
                              "التغيّر الأعلى خطورة لا يشكّل معظم مساحة التغيّرات المرصودة"),
        "activity_zones_ar": ("قُسِّم التغيّر الأعلى خطورة إلى مناطق نشاط لأنه كبير المساحة" if zoned else
                              "لم يُقسَّم التغيّر الأعلى خطورة إلى مناطق نشاط"),
        "numbers_location_ar": "المساحات ونسب الثقة ودرجات الخطورة والإحداثيات والتواريخ معروضة في الجداول أسفل الملخص",
        "requires_analyst_confirmation": facts["requires_analyst_confirmation"],
    }
    if _ANY_DIGIT.search(json.dumps(payload, ensure_ascii=False)):
        raise ValueError("narrative facts must not contain digits")
    return payload


# ---------------------------------------------------------------- narrative (LLM, no digits)

SYSTEM_PROMPT = f"""أنت محلل يكتب ملخصات قصيرة لتقارير الإنذار المبكر باللغة العربية الفصحى، اعتمادًا على بيانات JSON فقط.
قواعد إلزامية:
1. استخدم فقط المعلومات الموجودة في JSON. ممنوع إضافة أي حقيقة أو سبب أو تفسير أو نوع نشاط أو توقع غير موجود فيه.
2. اسم الموقع هو قيمة name_ar حرفيًا. لا تذكر أي اسم مكان أو جهة آخر.
3. ممنوع كتابة أي رقم: لا أرقام ولا تواريخ ولا أعداد مكتوبة بالحروف. الأرقام تُعرض في جدول منفصل.
4. لا تصف طبيعة التغيّر (بناء أو هدم أو غيره) لأن البيانات لا تحددها؛ استخدم عبارة "تغيّر مرصود".
5. لا تصف أي تغيّر بأنه مؤكد أو ثابت؛ التغيّرات مرصودة آليًا وتنتظر تأكيد المحلل.
6. اكتب فقرة واحدة من {MAX_SENTENCES} جمل كحد أقصى، بلا عناوين ولا قوائم."""

USER_TEMPLATE = """اكتب فقرة الملخص لتقرير الإنذار المبكر عن هذا الموقع، اعتمادًا على JSON التالي فقط:
```json
{payload}
```"""

RETRY_MESSAGE = ("النص السابق يحتوي على أرقام، وهذا ممنوع. أعد كتابة الفقرة نفسها دون أي رقم أو تاريخ أو عدد، "
                 f"في {MAX_SENTENCES} جمل كحد أقصى.")

_ANY_DIGIT = re.compile(r"[0-9٠-٩۰-۹]")
_SENTENCE_END = re.compile(r"(?<=[.!؟?])\s+")


def allam_prompt(system: str, turns: list[tuple[str, str | None]]) -> str:
    """ALLaM-7B-Instruct-preview chat format, from its tokenizer_config.json chat_template:
    bos + ' [INST] ' + ('<<SYS>>\\n' + system + '\\n<</SYS>>\\n\\n' on the first turn) + user + ' [/INST]'
    and ' ' + assistant + ' ' + eos after each answered turn. The GGUF has no chat template (Ollama falls
    back to ChatML) and add_bos_token is False, so the prompt is built here and sent with raw=True."""
    out = []
    for i, (user, answer) in enumerate(turns):
        content = (f"<<SYS>>\n{system}\n<</SYS>>\n\n" if i == 0 else "") + user.strip()
        out.append(f"<s> [INST] {content} [/INST]")
        if answer is not None:
            out.append(f" {answer.strip()} </s>")
    return "".join(out)


def ollama_generate(prompt: str) -> tuple[str, dict]:
    body = {"model": LLM_MODEL, "stream": False, "raw": True, "options": LLM_OPTIONS, "prompt": prompt}
    req = urllib.request.Request(f"{OLLAMA}/api/generate", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as resp:
        out = json.loads(resp.read().decode("utf-8"))
    prompt_tokens, output_tokens = out.get("prompt_eval_count") or 0, out.get("eval_count") or 0
    if prompt_tokens + LLM_OPTIONS["num_predict"] > LLM_OPTIONS["num_ctx"]:
        raise RuntimeError(f"prompt ({prompt_tokens} tokens) + num_predict does not fit num_ctx "
                           f"{LLM_OPTIONS['num_ctx']}; the prompt may have been truncated")
    eval_s = (out.get("eval_duration") or 0) / 1e9
    return out.get("response", ""), {
        "seconds": round(time.time() - t0, 1), "done_reason": out.get("done_reason"),
        "prompt_tokens": prompt_tokens, "output_tokens": output_tokens,
        "output_tokens_per_s": round(output_tokens / eval_s, 1) if eval_s else None}


def gpu_share() -> dict | None:
    """What `ollama ps` shows: share of the loaded model held in VRAM."""
    with urllib.request.urlopen(f"{OLLAMA}/api/ps", timeout=10) as resp:
        models = json.loads(resp.read().decode("utf-8")).get("models", [])
    m = next((m for m in models if m["name"] == LLM_MODEL), None)
    if not m:
        return None
    return {"size_bytes": m["size"], "size_vram_bytes": m["size_vram"],
            "gpu_pct": round(100 * m["size_vram"] / m["size"], 1), "context_length": m.get("context_length")}


def limit_sentences(text: str) -> tuple[str, int]:
    sentences = [s for s in _SENTENCE_END.split(text.strip()) if s.strip()]
    return " ".join(sentences[:MAX_SENTENCES]), len(sentences)


def write_narrative(facts: dict) -> dict:
    user = USER_TEMPLATE.format(payload=json.dumps(narrative_facts(facts), ensure_ascii=False, indent=1))
    turns: list[tuple[str, str | None]] = [(user, None)]
    attempts = []
    for attempt in range(1 + MAX_REGENERATIONS):
        text, stats = ollama_generate(allam_prompt(SYSTEM_PROMPT, turns))
        text = text.strip()
        digits = sorted(set(_ANY_DIGIT.findall(text)))
        attempts.append({"attempt": attempt + 1, "text": text, "digits_found": digits, **stats})
        print(f"  narrative attempt {attempt + 1}: {stats['output_tokens']} tokens in {stats['seconds']}s "
              f"({stats['output_tokens_per_s']} tok/s), digits: {digits or 'none'}")
        if text and not digits:
            kept, n_sentences = limit_sentences(text)
            return {"status": "ok", "text": kept, "sentences_generated": n_sentences,
                    "truncated_to_max_sentences": n_sentences > MAX_SENTENCES, "attempts": attempts}
        turns = [(turns[0][0], text), (RETRY_MESSAGE, None)]
    return {"status": "dropped", "text": None,
            "reason": f"digits still present after {MAX_REGENERATIONS} regenerations" if text
            else "empty output", "attempts": attempts}


# ---------------------------------------------------------------- number check (whole report)

_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_NUM_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")


def _normalize(text: str) -> str:
    return text.translate(_DIGITS).replace("٫", ".").replace("٬", ",")


def allowed_values(payload) -> tuple[set[float], set[str]]:
    """All numbers in the JSON (values, numbers inside strings, date parts) and all dates."""
    nums, dates = set(), set()

    def walk(v):
        if isinstance(v, bool):
            return
        if isinstance(v, (int, float)):
            nums.add(float(v))
        elif isinstance(v, str):
            s = _normalize(v)
            for d in _DATE_RE.findall(s):
                dates.add(d)
                nums.update(float(p) for p in d.split("-"))
            for n in _NUM_RE.findall(_DATE_RE.sub(" ", s)):
                nums.add(float(n.replace(",", "")))
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)

    walk(payload)
    return nums, dates


def check_numbers(text: str, payload: dict) -> dict:
    nums, dates = allowed_values(payload)
    s = _normalize(text)
    found = []
    for m in _DATE_RE.finditer(s):
        found.append({"value": m.group(), "kind": "date", "in_json": m.group() in dates,
                      "context": s[max(0, m.start() - 30): m.end() + 30].replace("\n", " ")})
    rest = _DATE_RE.sub(lambda m: " " * len(m.group()), s)
    for m in _NUM_RE.finditer(rest):
        v = float(m.group().replace(",", ""))
        found.append({"value": m.group(), "kind": "number", "in_json": v in nums,
                      "context": s[max(0, m.start() - 30): m.end() + 30].replace("\n", " ")})
    flagged = [f for f in found if not f["in_json"]]
    problems = []
    if not text.strip():
        problems.append("empty report")
    elif not found:
        problems.append("report contains no numbers")
    return {"numbers_checked": len(found), "numbers_flagged": len(flagged),
            "passed": not flagged and not problems, "problems": problems, "flagged": flagged, "all": found}


# ---------------------------------------------------------------- report

def _ltr(s) -> str:
    """Unicode LTR isolate (LRI ... PDI) so dates and Latin tokens keep their order inside Arabic text."""
    return chr(0x2066) + str(s) + chr(0x2069)  # LRI ... PDI


def render_report(facts: dict, narrative: dict) -> str:
    """Arabic Markdown. Every number below comes from `facts`, formatted by code."""
    f = facts
    lines = [
        '<div dir="rtl">', "",
        f"# تقرير إنذار مبكر: {f['name_ar']}", "",
        f"- **السيناريو:** {f['scenario_ar']}",
        f"- **مصدر الصور:** {_ltr(f['satellite'])}",
        f"- **الفترة:** من {_ltr(f['before_date'])} إلى {_ltr(f['after_date'])}",
        f"- **عدد التغيّرات المرصودة:** {_ltr(f['total_change_objects'])}",
        f"- **المساحة الإجمالية للتغيّرات:** {_ltr(f['total_change_area_ha'])} هكتار", "",
        "## الملخص", "",
        narrative["text"] if narrative["status"] == "ok"
        else "_لم يُدرج ملخص نصي لأن النص المولَّد لم يجتز فحص الأرقام._", "",
        f"## أعلى {f['objects_listed']} تغيّرات حسب الخطورة", "",
        "| الترتيب | المساحة (هكتار) | متوسط الثقة (%) | الخطورة | خط العرض | خط الطول |",
        "|---|---|---|---|---|---|",
    ]
    for o in f["objects"]:
        lines.append(f"| {o['rank']} | {o['area_ha']} | {o['mean_confidence_pct']} | {o['severity']} "
                     f"| {o['lat']} | {o['lon']} |")
    lines += ["", "الخطورة = متوسط الثقة × لوغاريتم المساحة بالمتر المربع للأساس 10", ""]
    for o in f["objects"]:
        if "activity_zones" not in o:
            continue
        lines += [f"### مناطق النشاط داخل التغيّر رقم {o['rank']}", "",
                  f"عدد مناطق النشاط: {o['activity_zones_count']} (تُعرض أكبر {len(o['activity_zones'])} منها)", "",
                  "| المنطقة | المساحة (هكتار) | متوسط الثقة (%) | خط العرض | خط الطول |", "|---|---|---|---|---|"]
        lines += [f"| {z['zone']} | {z['area_ha']} | {z['mean_confidence_pct']} | {z['lat']} | {z['lon']} |"
                  for z in o["activity_zones"]]
        lines.append("")
    lines += [f"> **{CONFIRMATION_LINE}**", "", "</div>", "", "---", ""]
    return "\n".join(lines)


_LATIN_RUN = re.compile(r"[A-Za-z][A-Za-z0-9._/-]*")


def _bdi(x) -> str:
    """LTR-isolated, HTML-escaped token (number, date, coordinate, Latin word)."""
    return f'<bdi dir="ltr">{html.escape(str(x))}</bdi>'


def _ar_text(s: str) -> str:
    """Escape Arabic text (it may come from the LLM) and isolate any Latin runs inside it."""
    out, pos = [], 0
    for m in _LATIN_RUN.finditer(s):
        out += [html.escape(s[pos:m.start()]), _bdi(m.group())]
        pos = m.end()
    return "".join(out + [html.escape(s[pos:])])


def _table(headers: list[str], rows: list[list]) -> str:
    head = "".join(f"<th>{_ar_text(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{_bdi(v)}</td>" for v in r) + "</tr>" for r in rows)
    return f'<table dir="rtl"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def render_report_html(facts: dict, narrative: dict) -> str:
    """Same content as render_report(), as an RTL HTML fragment for the UI.

    Everything is inside dir="rtl"; every number, date, coordinate and Latin word is in
    <bdi dir="ltr">; all text is HTML-escaped (the narrative is LLM output). No blank lines
    or indentation, so Markdown renderers pass it through as one HTML block."""
    f = facts
    meta = [("السيناريو", _ar_text(f["scenario_ar"])),
            ("مصدر الصور", _bdi(f["satellite"])),
            ("الفترة", f"من {_bdi(f['before_date'])} إلى {_bdi(f['after_date'])}"),
            ("عدد التغيّرات المرصودة", _bdi(f["total_change_objects"])),
            ("المساحة الإجمالية للتغيّرات", f"{_bdi(f['total_change_area_ha'])} هكتار")]
    parts = [f'<div class="m-report" dir="rtl" lang="ar">',
             f"<h3>تقرير إنذار مبكر: {_ar_text(f['name_ar'])}</h3>",
             '<ul class="m-meta">' + "".join(f"<li><strong>{k}:</strong> {v}</li>" for k, v in meta) + "</ul>",
             "<h4>الملخص</h4>",
             f"<p>{_ar_text(narrative['text'])}</p>" if narrative.get("status") == "ok"
             else "<p><em>لم يُدرج ملخص نصي لأن النص المولَّد لم يجتز فحص الأرقام.</em></p>",
             f"<h4>أعلى {_bdi(f['objects_listed'])} تغيّرات حسب الخطورة</h4>",
             _table(["الترتيب", "المساحة (هكتار)", "متوسط الثقة (%)", "الخطورة", "خط العرض", "خط الطول"],
                    [[o["rank"], o["area_ha"], o["mean_confidence_pct"], o["severity"], o["lat"], o["lon"]]
                     for o in f["objects"]]),
             f'<p class="m-formula">الخطورة = متوسط الثقة × لوغاريتم المساحة بالمتر المربع للأساس {_bdi(10)}</p>']
    for o in f["objects"]:
        if "activity_zones" not in o:
            continue
        parts += [f"<h5>مناطق النشاط داخل التغيّر رقم {_bdi(o['rank'])}</h5>",
                  f"<p>عدد مناطق النشاط: {_bdi(o['activity_zones_count'])} "
                  f"(تُعرض أكبر {_bdi(len(o['activity_zones']))} منها)</p>",
                  _table(["المنطقة", "المساحة (هكتار)", "متوسط الثقة (%)", "خط العرض", "خط الطول"],
                         [[z["zone"], z["area_ha"], z["mean_confidence_pct"], z["lat"], z["lon"]]
                          for z in o["activity_zones"]])]
    parts.append("</div>")
    return "".join(parts)


def generate(name: str) -> None:
    t0 = time.time()
    facts = build_facts(name)
    (OUTPUT_DIR / f"{name}_report_input.json").write_text(json.dumps(facts, ensure_ascii=False, indent=2),
                                                          encoding="utf-8")
    print(f"[{name}] narrative with {LLM_MODEL} (temperature 0, num_ctx {LLM_OPTIONS['num_ctx']})")
    narrative = write_narrative(facts)
    gpu = gpu_share()

    body = render_report(facts, narrative)
    images = (f"![before](./{name}_before.png) ![after](./{name}_after.png) ![severity](./{name}_severity.png)\n\n"
              f"{ATTRIBUTION}\n\n<sub>Summary paragraph: {LLM_MODEL}, temperature 0 "
              f"({narrative['status']}). All numbers are written by code from {name}_report_input.json.</sub>\n")
    (OUTPUT_DIR / f"{name}_report.md").write_text(body + "\n" + images, encoding="utf-8")

    number_check = check_numbers(body, facts)
    check = {"model": LLM_MODEL, "options": LLM_OPTIONS, "max_sentences": MAX_SENTENCES,
             "max_regenerations": MAX_REGENERATIONS, "narrative": narrative, "ollama_ps": gpu,
             "number_check_report_body": number_check, "total_seconds": round(time.time() - t0, 1)}
    (OUTPUT_DIR / f"{name}_report_check.json").write_text(json.dumps(check, ensure_ascii=False, indent=2),
                                                          encoding="utf-8")

    print(f"narrative: {narrative['status']}"
          + (f" ({narrative['sentences_generated']} sentences generated"
             f"{', truncated to ' + str(MAX_SENTENCES) if narrative['truncated_to_max_sentences'] else ''})"
             if narrative["status"] == "ok" else f" - {narrative['reason']}"))
    if gpu:
        print(f"ollama ps: {gpu['gpu_pct']}% of {gpu['size_bytes'] / 1e9:.2f} GB in VRAM, context {gpu['context_length']}")
    print(f"number check (report body): {number_check['numbers_checked']} numbers, "
          f"{number_check['numbers_flagged']} not in JSON -> {'PASS' if number_check['passed'] else 'FAIL'}")
    print(f"total {check['total_seconds']}s; saved outputs/{name}_report.md, outputs/{name}_report_check.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Arabic report from ranked change objects.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for cmd in ("zones", "generate"):
        sub.add_parser(cmd).add_argument("site")
    args = parser.parse_args()
    activity_zones(args.site) if args.cmd == "zones" else generate(args.site)


if __name__ == "__main__":
    main()
