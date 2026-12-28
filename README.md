# Smart Pest Monitoring System Using Distributed AI Agents in Uganda

A final-year Computer Science project exploring offline-capable, multi-agent pest monitoring for smallholder maize farmers in Uganda.

## Current prototype

- YOLOv8 Nano object detection for maize pests and plant conditions.
- Streamlit image-upload dashboard with detection bounding boxes and confidence scores.
- Grad-CAM visualization for model interpretation (requires the matching PyTorch model weights).
- Basic English advisory text based on detected classes.

## Validation baseline

[Local validation results](VALIDATION.md) record the automated tests, PyTorch and
ONNX smoke checks, Grad-CAM generation, and detector evaluation on the provided
test split. The dataset has augmented source photos crossing its train and test
folders, so the reported test metrics are not a field-performance claim. Fall
Armyworm egg detection is a particular weakness. No pest outbreak forecast has
been scientifically validated.

[Detection error analysis](docs/detection_error_analysis/README.md) audits saved
YOLO predictions on 998 test photos whose source filenames were absent from train
and validation. At confidence 0.10 and class-aware IoU 0.50, it includes per-class
matched, extra and missed box counts plus six annotated examples. Egg labels had
6 matches, 27 extra predictions and 47 misses. This is a diagnostic of the
provided dataset, not a field accuracy result. Re-run it with
`python scripts/analyze_detection_errors.py` when the local weights and dataset
are available; the script never retrains the model. The audit found that
**1,420 of 1,552 reference boxes cover the whole photo**. Only 18 selected
images have localized labels; none of those labels matched a prediction at
the stated confidence and IoU settings. Overall box scores are therefore
mostly photo-level class agreement, not evidence of precise pest locations.

## Planned SYE3104 module (18 November – 2 December 2026)

- WP 2.1 synthetic microclimate telemetry (implemented below).
- WP 2.2 standalone rule-based assessment of telemetry and visual detections.
- WP 3.1 English and draft Luganda farmer SMS previews.
- WP 3.2 dashboard integration and automated Streamlit smoke tests.

Farmer acceptance testing and field validation are planned work.

## Regional weather evidence and outlook

The dashboard's **Climate data** selector offers a repeatable simulation, two regional
weather options, and an on-farm sensor CSV upload. For the two regional modes, enter the farm's latitude
and longitude (the defaults are example coordinates near Mukono) and click **Load**.
The historical mode ends at least six days ago to allow reanalysis updates. The weather
outlook starts at the current hour in Uganda and shows the hours covered. Both regional
modes require an internet connection. The dashboard displays the provider, requested
and grid coordinates, and a dated temperature and humidity chart. Historical soil
moisture covers 0–7 cm and the outlook uses 0–1 cm, as provided by the respective APIs.
The app checks the hours, measurement units and completeness before running the rule.

If a request fails or Open-Meteo returns invalid data, the app shows a warning and runs
the labeled simulation demo. It uses the entire synthetic window and keeps the fallback
visible for that request until you retry with **Load** or change the weather inputs.

Transient network and HTTP errors can be retried up to twice (three attempts total).
The default delays are one and two seconds. If the provider supplies a valid
`Retry-After` delay or HTTP date, the app waits at least that long, up to a
10-second delay per retry. A longer requested wait ends the current request with a
warning instead of contacting the provider too early. Invalid headers fall back to
the default delays. No network request is made by the retry regression tests.

Source: [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)
and [Open-Meteo Weather Forecast API](https://open-meteo.com/en/docs). Open-Meteo's
regional model output is **not an on-farm sensor measurement**. The future option
forecasts **weather**, not pest incidence. The existing temperature/humidity rule now
accepts physically plausible external ranges, but its 25 °C, 72% RH and 18-hour
cutoffs remain illustrative, not locally calibrated outbreak thresholds. Rainfall and
topsoil moisture are shown and checked, but do not contribute to that rule.
The displayed category is a **demonstration scouting priority**; confirm any suspected
infestation by systematic field scouting. A genuine 48–72-hour pest forecast requires
dated pest observations, baseline comparison and held-out field validation.

For a supervisor demonstration, show the simulation first, then load the weather
outlook for a farm location. Explain that this expands a photo-only workflow to
field-level context while the early-warning claim remains under evaluation. The
outlook is kept in the active Streamlit session. On each dashboard rerun, it keeps
the current Uganda hour and later hours. If fewer than 72 hours remain, the chart
shows the remaining weather and asks you to click **Load** before it can calculate
a scouting priority. A cached outlook older than six hours also requires a refresh.

## On-farm sensor CSV

Choose **Climate data → On-farm sensor CSV** in either dashboard view to use recorded
weather from a field sensor. Upload a UTF-8 CSV with 72 consecutive hourly observations
in chronological order. Use ISO 8601 timestamps with a UTC offset, such as `+03:00` or `Z`.
Use degrees Celsius for temperature, percent for humidity and soil moisture, and
millimetres per hour for rainfall. The header and one example row are shown below.

```csv
timestamp,temperature_c,relative_humidity_pct,rainfall_mm_per_hour,soil_moisture_pct
2026-11-18T06:00:00+03:00,24.1,79.5,0,36.2
```

The dashboard shows the covered hours in East Africa Time and identifies the CSV as
user-supplied. It rejects incomplete windows, future readings, and invalid values. It
also classifies the newest reading as fresh (up to 6 hours), delayed (over 6 and up to
24 hours), or stale (over 24 hours). Only fresh sensor telemetry can produce the
current demonstration scouting priority and farmer advisory; delayed or stale readings
remain visible for historical review but do not produce a current recommendation.
These are provisional operational thresholds, not scientifically validated agronomic
limits. If a file is rejected, upload a corrected CSV or select another climate source.
The sensor path can run offline when Streamlit runs locally. Field location, sensor
calibration, and pest forecasting accuracy require separate evidence.

## Offline field scouting log

Open **Developer/Research View → Field scouting log** to record a manual observation.
Use a consistent field code and section code, such as `MZ-01` and `North-1`. Enter the
date and time in East Africa Time, the number of plants inspected, and how many showed
possible Fall Armyworm signs. Enter zero when you inspected plants and saw no signs.
Use one entry per field section and minute. A repeat submission keeps the original entry.

The log is stored on the device running Streamlit in `data/local/scouting.sqlite3` and
persists across restarts. People using that app installation share one log. The scouting
screen runs offline and uses no model or weather service. Select **Prepare CSV export**
and then **Download scouting CSV** to export the full log for backup or analysis.

The entries record suspected signs reported by a scout. Field validation still requires
a consistent sampling method and comparison with independently checked observations.

## WP 2.1 microclimate simulator

`microclimate_sim.py` uses the Python standard library. From the repository root:

```python
from microclimate_sim import export_scenario, generate_telemetry

normal = generate_telemetry("normal", seed=42)
higher_risk = generate_telemetry("higher_risk", seed=42)
print(normal[0])

# Optional exports. Repeating an export replaces that scenario's file.
export_scenario("normal", "csv", seed=42)        # data/generated/normal.csv
export_scenario("higher_risk", "json", seed=42)  # data/generated/higher_risk.json
```

Each call generates 72 hourly readings, starting at midnight on 18 November 2026 in Uganda (UTC+03:00) by default. Pass a timezone-aware `datetime` as `start` to choose another whole hour. The same scenario, seed, and start reproduce the same records in memory and in either export format.

| Synthetic scenario | Temperature (°C) | Relative humidity (%) | Rainfall (mm/hour) | Soil moisture (%) |
|---|---:|---:|---:|---:|
| Normal maize field (`normal`) | 19–29 | 55–85 | 0–4 | 34–42 |
| Simulated higher Fall Armyworm risk (`higher_risk`) | 22–32 | 65–95 | 0–6 | 42–52 |

Temperature peaks around mid-afternoon, humidity rises overnight, and occasional rain increases the simulated soil moisture for that hour. The ranges and relationships are illustrative choices for testing. The scenario labels carry no validated outbreak thresholds or predictive meaning. The 72 hours describe the generated telemetry window rather than a forecast horizon.

Run the simulator tests with `python -m unittest discover -s tests -p test_microclimate_sim.py -v`.

## WP 2.2 Fall Armyworm forecasting agent

`assess_risk()` evaluates two demonstration rules. Each can contribute one point.

| Evidence | Default rule for one point |
|---|---|
| Hourly climate data | At least 18 of 72 hours have **both** temperature ≥25 °C and relative humidity ≥72%. Matching hours can occur anywhere in the window. |
| Submitted image | At least one Fall Armyworm egg, frass, larva, or larval-damage box has YOLO confidence ≥0.50. Only the strongest Fall Armyworm score counts. |

Zero points gives **Low**, one gives **Moderate**, and two gives **High**. Rainfall and soil moisture are validated as part of every record. Only temperature and humidity affect the climate point. Healthy maize and maize streak disease are accepted detector classes and contribute zero points.

```python
from forecasting_agent import RiskRules, assess_risk
from microclimate_sim import generate_telemetry

rows = generate_telemetry("higher_risk", seed=42)
boxes = {"fall-armyworm-larval-damage": [0.92945], "maize-streak-disease": [0.10267]}
result = assess_risk(rows, boxes)  # Grouped scores in the dashboard's format
print(result.risk_level, result.contributing_factors, result.image_status)
print(result.limitation)

# Optionally override inclusive cutoffs for another demonstration.
custom = assess_risk(rows, boxes, rules=RiskRules(min_matching_hours=24))
```

Pass `None` for an unsubmitted image (`no_image`) or `{}` for a processed image with zero boxes (`zero_detections`). Both contribute zero visual points. A nonempty class-to-scores mapping gives `detections_present`. A Low result can therefore reflect missing visual evidence. Read the image status alongside the level.

The agent requires 72 consecutive timezone-aware, whole-hour observations in order. It validates all four measurements against physical input bounds; the narrower scenario ranges above describe only generated data. Incomplete telemetry, unknown labels, empty per-class score lists, and invalid scores raise `ValueError`. YOLO confidence describes a box in the current photo. The thresholds and categories are illustrative and have no validated relationship to infestation probability or outbreaks in the next 48–72 hours.

## WP 3.1 bilingual farmer advisory

```python
from advisory_agent import build_advisory
from forecasting_agent import assess_risk
from microclimate_sim import generate_telemetry

forecast = assess_risk(generate_telemetry("higher_risk", seed=42), detections=None)
preview = build_advisory(forecast)
print(preview.english)
print(preview.luganda)
```

Each preview names the simulated level, describes the photo evidence, and suggests a field check. A missing photo, an empty photo result, other maize detections, and a weak Fall Armyworm score each receive different wording. The agent uses the visual rule outcome from the forecast, including custom cutoffs. It describes qualifying photo evidence as possible signs. The original assessment and its limitations are available as `preview.assessment`. The dashboard still uses its original photo advisory.

**Luganda drafts require human review before farmer deployment** (`preview.luganda_requires_review`). Ask a fluent Luganda-speaking agricultural adviser to review the pest terminology and field instructions. The module generates previews in memory.

Each rendered message is checked against a 160-character limit and a restricted alphabet in which each character costs one GSM-7 septet. A future translation with extension characters such as brackets uses two septets per such character. Smart quotes or other Unicode characters can switch the entire message to Unicode encoding, typically allowing 70 UTF-16 code units in a single segment. The preview rejects unsupported characters so an editor can review them. [SMS encoding and segment limits](https://www.twilio.com/docs/glossary/what-sms-character-limit)

Run all automated tests with `python -m unittest discover -s tests -v`.

## WP 3.2 integrated dashboard

Launch `python -m streamlit run app.py` from the repository root with the project environment.

### Faster detection on this laptop

The existing CPU `.venv` uses CPU-only PyTorch. In PowerShell, launch the same
dashboard with the available RTX 3050 using
`.\scripts\run_dashboard_gpu.ps1` from the repository root. The script uses the sibling
`Pest_detection_project/venv_gpu` Python without changing that environment.
For another CUDA environment, pass its executable with
`-PythonPath 'C:\path\to\venv\Scripts\python.exe'`. It checks CUDA and the
required dashboard packages before starting Streamlit. PyTorch detection
automatically selects the GPU; ONNX still uses the CPU in this dashboard.
Select the PyTorch model format in Developer/Research View for GPU detection.

On one existing 640 × 640 validation photo at confidence 0.10, five warmed-up
runs in the same GPU-capable environment had median wall times of 41.7 ms for
PyTorch on the RTX 3050, 241.1 ms for PyTorch on CPU, and 463.0 ms for ONNX on
CPU. The first GPU prediction took 2222.3 ms while CUDA initialized. These are
single-image laptop timings, not a guarantee for other photos or devices.

- **Farmer View** opens by default. It shows the simulated risk and one recommended-action message near the top. Select English or draft Luganda for the advisory. The Luganda translation awaits human review. A photo is optional, and missing weights or failed inference leave the simulated assessment and guidance available. Photo results use plain-language labels for possible findings. Expand **Marked photo and explanation heatmap** to see the boxes and request the heatmap. Expand **Simulated weather readings** to see the summary for the Normal maize field scenario with seed 42. The photo check uses the first available backend (PyTorch, then ONNX) and the original 0.10 detection confidence threshold.
- **Climate data** can switch either view to a regional weather window or an on-farm sensor CSV. Click **Load** to request a regional window. A failed regional request shows the labeled simulation fallback. The optional photo still contributes to the demonstration rule. The default is the synthetic scenario.
- **Developer/Research View** provides backend, confidence threshold, Grad-CAM, scenario and seed controls. It shows the technical risk rules and evidence, all 72 readings from the active source, per-box classes, confidence scores and coordinates, inference timings, the original photo advisory and both SMS previews with character counts. Grad-CAM uses the matching PyTorch checkpoint, including when ONNX supplies the boxes. The heatmap is off by default so the initial photo check finishes sooner; turn it on when an explanation is needed.

The risk estimate is an unvalidated demonstration for every climate source. Detection and explanation models are still stored separately per session. The app reuses the latest successful prediction in that session while the photo contents, checkpoint and detection threshold match. It also reuses a successful Grad-CAM overlay on unrelated reruns of the same photo. Changing the photo, model or threshold runs detection again, and failed predictions can be retried on the next interaction. Farmer View skips Grad-CAM until requested. Displayed inference timings describe the prediction that produced the boxes, including when the result is reused.

## Benchmark on an edge device

Run the benchmark on the device with an existing local checkpoint and representative maize photos.
Use the same photos, ordering, and settings in a separate command for each checkpoint you compare.

```bash
python scripts/benchmark_edge.py --weights path/to/best.onnx --image path/to/maize.jpg --runs 20
```

Repeat `--image` to rotate through several photos. The JSON report includes checkpoint size,
model setup time, the first photo check, and the median and 95th percentile of subsequent checks.
Linux and Windows also report peak process memory. The check includes image decoding, CPU
inference, and the scouting rule and advisory using a fixed simulated weather window. The
app interface, online weather, image annotation, and Grad-CAM are outside the measurement.
The command uses local files, sets Ultralytics to offline mode, and disables automatic dependency installs.
See [validation results](VALIDATION.md#offline-cpu-benchmark-on-the-development-computer) for a development-computer run.

## Source files

| File | Purpose |
|---|---|
| `app.py` | Streamlit web interface |
| `scouting_log.py` | Offline storage and CSV export for manual field observations |
| `scripts/benchmark_edge.py` | Offline CPU benchmark for photo checks and peak process memory |
| `sensor_csv.py` | Validation and import of uploaded hourly sensor readings |
| `inference.py` | YOLO inference and Grad-CAM helper |
| `train.py` | Train model on a local dataset |
| `export.py` | Export trained model to ONNX |
| `test.py` | Manual single-image inference demo (not an automated test suite) |
| `data.yaml` | Local dataset configuration |
| `requirements.txt` | Full research installation dependencies |

## Local setup

Choose the installation that fits the device. Each file includes the requirements of the row above it.

| Requirements file | Workflows |
|---|---|
| `requirements-field.txt` | Weather, on-farm sensor CSV, scouting log and climate-based advisory. This option skips the detection libraries. |
| `requirements-edge.txt` | Field workflows and photo detection with local PyTorch or ONNX weights. |
| `requirements.txt` | Full research installation, including optional Grad-CAM heatmaps. |

For example, use `requirements-edge.txt` on a device that runs photo checks. The same launch command applies to all three installations.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-edge.txt
streamlit run app.py
```

Photo detection requires trained weights at one of the locations referenced in `app.py`, such as `runs/detect/pest_detection_model-6/weights/best.pt`. These files are excluded from version control. The dataset specified in `data.yaml` must also be obtained separately before training. Additional dependencies, including PyTorch, may be resolved by the Ultralytics package; GPU configurations require a suitable PyTorch/CUDA installation.

The dashboard runs the photo detector with Ultralytics offline mode enabled by default
and automatic package installs disabled. Set up packages and weights on the device
before going offline. Regional weather still needs a connection when you request it.
Photo checks and the CPU benchmark run without Grad-CAM. The prototype smoke check
reports a skipped heatmap when that optional package is absent.

## Notes

- Benchmarks reported on a development laptop should not be interpreted as Raspberry Pi 4 benchmarks.
- Simulated microclimate scenarios do not establish real-world forecasting accuracy.
- Review all files before publishing the repository publicly; datasets and model weights may have their own license conditions.

## Project status

Development prototype. Further forecasting, advisory, physical deployment and field validation work is ongoing.
