<p align="center">
  <img src="static/brand/logo_light.png" alt="مرصاد - Mirsad" height="110">
</p>

<div dir="rtl">

# مرصاد

نظام ذكاء اصطناعي يرصد التغيّرات في المواقع من صور الأقمار الصناعية المجانية (Sentinel-2 وSentinel-1)، ويكتب للمحلل تقرير إنذار مبكر باللغة العربية. لا يتخذ النظام أي إجراء تلقائي: كل تنبيه يحتاج تأكيد المحلل أو رفضه، ويُحفظ القرار.

بُني لهاكاثون GeoSpace (مسار الذكاء الاصطناعي وتحليل البيانات الدفاعية).

> **مواقع العرض محاكاة:** المواقع الثلاثة مواقع إنشاءات مدنية عامة في السعودية (حديقة الملك سلمان في الرياض، وذا لاين وجزيرة سندالة في نيوم)، تُستعمل محاكاةً فقط، وليست مواقع عسكرية.

## كيف يعمل

1. **الصور:** Sentinel-2 من Copernicus Data Space لتاريخين (L2A للعرض ومؤشر NDBI وقناع السحب SCL، وL1C لمدخلات النموذج).
2. **مرشح طيفي:** فرق NDBI مع قناع السحب يستبعد المناطق التي لم تتغيّر.
3. **نموذج كشف التغيّر:** FC-Siam-diff (PyTorch) مدرَّب على بيانات OSCD بأربع نطاقات (B02, B03, B04, B08).
4. **ترتيب الخطورة:** تُجمَّع البكسلات المتغيّرة في كائنات (8-متصلة، 9 بكسل على الأقل)، والخطورة = متوسط الثقة × log10(المساحة بالمتر المربع).
5. **فحص الرادار:** Sentinel-1 (VV/VH، وسيط 3 مشاهد لكل تاريخ) يُظهر هل يدعم الرادار كل تنبيه بصري، ويرصد تغيّرات تحت السحب. إذا فشل الفحص الإشعاعي يُعلَّم الرادار "غير موثوق" ويُعرض التنبيه بصريًا فقط.
6. **التقرير العربي:** نموذج ALLaM-7B-Instruct (عبر Ollama محليًا، temperature 0) يكتب فقرة سردية فقط بلا أرقام. كل الأرقام يكتبها الكود من مخرجات الكشف (JSON)، ثم يُفحص آليًا أن كل رقم في التقرير موجود في المدخلات.
7. **الواجهة:** Streamlit عربية من اليمين لليسار، فيها خريطة وصور قبل/بعد وجدول تنبيهات وأزرار تأكيد ورفض، وتعمل دون إنترنت من النتائج المحفوظة.

## النتائج المقيسة

كل الأرقام التالية منقولة من ملفات JSON في `outputs/`، ولم يُقدَّر أي رقم.

**1) النموذج على مجموعة اختبار OSCD (10 أزواج صور)** — `outputs/oscd_test_metrics_final.json`
اختيرت العتبة (0.15) وأصغر كائن (9 بكسل) على أزواج تحقق منفصلة، ثم قيس الاختبار مرة واحدة.

| المستوى | الدقة (Precision) | الاسترجاع (Recall) | F1 |
|---|---|---|---|
| الكائنات | 32.2% | 88.3% (574 من 650 تغيّرًا حقيقيًا) | 47.2% |
| البكسلات | 23.5% | 75.3% | 35.8% |

معدل الإنذارات الكاذبة على كل الكائنات: 67.8%. زمن الاستدلال لصور الاختبار العشر: 1.32 ثانية.

**2) ترتيب الخطورة على OSCD** — `outputs/severity_oscd_eval.json`
الدقة في أعلى K كائنًا لكل صورة. القاعدة "المتساهلة": الكائن يلامس تغيّرًا حقيقيًا. "الصارمة": 25% من بكسلاته على الأقل تغيّر حقيقي.

| | كل الكائنات | أعلى 10 | أعلى 20 |
|---|---|---|---|
| الدقة (متساهلة) | 32.2% | 75.0% | 64.5% |
| الدقة (صارمة) | 27.6% | 53.0% | 45.0% |

**3) مراجعة المحلل على المواقع** — `outputs/review_precision.json`
نسبة التنبيهات التي أكّدها المحلل من بين ما راجعه.

| الموقع | أعلى 10 | أعلى 20 |
|---|---|---|
| حديقة الملك سلمان | 9 من 10 (90%) | 13 من 20 (65%) |
| ذا لاين - الموقع الغربي | 3 من 8 (37.5%) | 6 من 14 (42.9%) |
| جزيرة سندالة (6 تنبيهات فقط) | 4 من 4 (100%) | 4 من 4 (100%) |
| ذا لاين - يوم غائم (حالة اختبار) | 10 من 10 (100%) | 14 من 20 (70%) |

في اليوم الغائم، راجع المحلل أعلى 20 تنبيهًا وعمود مصدر الرادار مخفي: رُفض 0 من 7 تنبيهات يدعمها الرادار، و6 من 13 (46.2%) لا يدعمها.

**4) التقرير العربي** — `outputs/*_report_check.json`
زمن خطوة التقرير (السرد بالنموذج اللغوي والفحص): 11.6 ث (حديقة الملك سلمان)، 5.6 ث (ذا لاين)، 10.1 ث (سندالة). فحص الأرقام نجح في الثلاثة: 0 رقم مُعلَّم من 95 و67 و43. النموذج عمل 100% على بطاقة الرسوميات.

## التشغيل

خطوات التثبيت الكاملة على Windows في [SETUP_LAPTOP.md](SETUP_LAPTOP.md). باختصار:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -r requirements.txt
Copy-Item .env.example .env   # SH_CLIENT_ID و SH_CLIENT_SECRET من Copernicus Data Space
.venv\Scripts\python -m streamlit run app.py
```

**ملاحظة:** هذا المستودع لا يحوي صور الأقمار الصناعية (`data/`) ولا ملفات `*.npz` الوسيطة، فالواجهة تحتاج توليدها أولًا:

```powershell
.venv\Scripts\python -m src.data
.venv\Scripts\python -m src.spectral
.venv\Scripts\python -m src.model predict king_salman_park
.venv\Scripts\python -m src.severity site king_salman_park
.venv\Scripts\python -m src.radar run king_salman_park
.venv\Scripts\python -m src.report zones king_salman_park
.venv\Scripts\python -m src.report generate king_salman_park
```

(كرّر الأوامر لكل موقع: `the_line_west` و`sindalah_island`.) إحصاءات المراجعة: `.venv\Scripts\python -m src.review`.

## ما لا يحويه المستودع

- **أوزان ALLaM:** تُنزَّل عبر Ollama: `ollama pull hf.co/DevQuasar-8/ALLaM-AI.ALLaM-7B-Instruct-preview-GGUF:Q4_K_M`. المصدر: [ALLaM-AI/ALLaM-7B-Instruct-preview](https://huggingface.co/ALLaM-AI/ALLaM-7B-Instruct-preview)، ونسخة GGUF: [DevQuasar-8/ALLaM-AI.ALLaM-7B-Instruct-preview-GGUF](https://huggingface.co/DevQuasar-8/ALLaM-AI.ALLaM-7B-Instruct-preview-GGUF).
- **بيانات OSCD:** من [Onera Satellite Change Detection](https://rcdaudt.github.io/oscd/)، والنسخة المستعملة هنا [blanchon/OSCD_MSI](https://huggingface.co/datasets/blanchon/OSCD_MSI).
- **صور Sentinel:** تُنزَّل من [Copernicus Data Space Ecosystem](https://dataspace.copernicus.eu/) بالأمر `src.data`.
- **الأوزان المرفقة:** فقط النموذج المستعمل `models/fc_siam_diff_4band_final.pt` وإعداده.

</div>

---

# Mirsad (English summary)

Mirsad detects changes at sites from free satellite imagery (Sentinel-2 and Sentinel-1) and writes an Arabic early-warning report for analysts. It takes no automatic action: every alert needs an analyst to confirm or reject it, and the decision is saved. Built for the GeoSpace hackathon (AI and Defense Data Analysis track).

> **Demo sites are a simulation:** the three sites are public civilian construction sites in Saudi Arabia (King Salman Park in Riyadh; The Line and Sindalah Island in NEOM), used only as a simulation, not real military sites.

**Pipeline**

1. Sentinel-2 imagery for two dates from Copernicus Data Space (L2A for display, NDBI and the SCL cloud mask; L1C as model input).
2. NDBI-difference filter with the cloud mask removes unchanged areas.
3. FC-Siam-diff change detection (PyTorch), trained on OSCD with 4 bands (B02, B03, B04, B08); reference code: [rcdaudt/fully_convolutional_change_detection](https://github.com/rcdaudt/fully_convolutional_change_detection).
4. Severity ranking: 8-connected objects of at least 9 px; severity = mean confidence × log10(area in m²).
5. Radar check: Sentinel-1 VV/VH (3-scene median per date) marks which optical alerts radar supports and finds change under clouds; a failed radiometric check marks the radar pair "unreliable" and alerts are shown as optical only.
6. Arabic report: ALLaM-7B-Instruct (local, via Ollama, temperature 0) writes only a short narrative with no digits; all numbers are rendered by code from the detection JSON and checked automatically.
7. Streamlit RTL UI with map, before/after images, ranked alerts and confirm/reject buttons; it runs offline from saved results.

**Measured results** (copied from `outputs/*.json`; nothing estimated)

| Measure | Result | Source |
|---|---|---|
| OSCD test, object level (10 pairs) | precision 32.2%, recall 88.3% (574/650), F1 47.2% | `oscd_test_metrics_final.json` |
| OSCD test, pixel level | precision 23.5%, recall 75.3%, F1 35.8% | `oscd_test_metrics_final.json` |
| OSCD false alarm rate, all objects | 67.8% | `oscd_test_metrics_final.json` |
| OSCD precision of top 10 / top 20 by severity | lenient 75.0% / 64.5%; strict (≥ 25% GT pixels) 53.0% / 45.0% | `severity_oscd_eval.json` |
| Analyst-confirmed share, top 10 / top 20 | King Salman Park 90% / 65%; The Line 37.5% (3/8) / 42.9% (6/14); Sindalah 100% (4/4, 6 alerts only); cloudy The Line 100% / 70% | `review_precision.json` |
| Cloudy The Line, blind review of top 20 | rejected 0 of 7 radar-supported vs 6 of 13 (46.2%) unsupported | `review_precision.json` |
| Report step time (LLM narrative + checks) | 11.6 s, 5.6 s, 10.1 s; number check passed on all three (0 flagged) | `*_report_check.json` |

**Setup:** see [SETUP_LAPTOP.md](SETUP_LAPTOP.md). This repository does not contain the satellite scenes (`data/`) or the intermediate `*.npz` files; run the pipeline commands above (Copernicus credentials in `.env`) before starting the UI.

**Not included:** ALLaM weights ([ALLaM-AI/ALLaM-7B-Instruct-preview](https://huggingface.co/ALLaM-AI/ALLaM-7B-Instruct-preview), pulled through Ollama from [the GGUF build](https://huggingface.co/DevQuasar-8/ALLaM-AI.ALLaM-7B-Instruct-preview-GGUF)); OSCD data ([official site](https://rcdaudt.github.io/oscd/), [Hugging Face mirror used here](https://huggingface.co/datasets/blanchon/OSCD_MSI)); Sentinel scenes ([Copernicus Data Space](https://dataspace.copernicus.eu/)). Only the deployed model weights `models/fc_siam_diff_4band_final.pt` and its config are included.

## License

| Part | License |
|---|---|
| Source code | MIT, see [LICENSE](LICENSE) |
| Model weights in `models/` (trained on OSCD labels) | CC BY-NC-SA 4.0 (non-commercial, attribution, share-alike), see [models/LICENSE.md](models/LICENSE.md) |
| Satellite imagery and images derived from it | Contains modified Copernicus Sentinel data 2026 |
| Vendored Leaflet and IBM Plex Sans Arabic in `static/` | their own licenses, in their folders |

OSCD data and ALLaM weights are not included in this repository (sources linked above).

<div dir="rtl">

**الترخيص:** الكود برخصة MIT ([LICENSE](LICENSE))، وأوزان النموذج في `models/` برخصة CC BY-NC-SA 4.0 لأنها مدرّبة على تسميات OSCD ([models/LICENSE.md](models/LICENSE.md)). الصور: Contains modified Copernicus Sentinel data 2026. بيانات OSCD وأوزان ALLaM غير مرفقة.

</div>
