import os
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from statistics import mean
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st
from PIL import Image

from advisory_agent import build_advisory
from forecasting_agent import RiskRules, assess_risk
from microclimate_sim import generate_telemetry
from scouting_log import (
    CODE_LENGTH, EAT, RECENT_LIMIT, export_observations, recent_observations, save_observation,
)
from sensor_csv import SENSOR_COLUMNS, load_sensor_csv
from image_validation import open_validated_photo
import telemetry_quality
from weather_archive import (
    HOURS, WeatherDataError, load_historical_window, load_weather_outlook, remaining_forecast_records,
)


os.environ.setdefault("YOLO_OFFLINE", "True")
os.environ.setdefault("YOLO_AUTOINSTALL", "False")
ROOT = Path(__file__).resolve().parent

if TYPE_CHECKING:
    from ultralytics.engine.results import Results

FARMER_VIEW = "Farmer View"
RESEARCH_VIEW = "Developer/Research View"
SCENARIOS = {"Normal maize field": "normal", "Higher-risk scenario": "higher_risk"}
SIMULATED_SOURCE = "Simulated demo"
HISTORICAL_SOURCE = "Historical regional weather"
OUTLOOK_SOURCE = "Next 72 hours: regional weather outlook"
SENSOR_SOURCE = "On-farm sensor CSV"
CLIMATE_SOURCES = (SIMULATED_SOURCE, HISTORICAL_SOURCE, OUTLOOK_SOURCE, SENSOR_SOURCE)
WEATHER_HEADINGS = {
    SIMULATED_SOURCE: ("Simulated microclimate", "Simulated weather readings"),
    HISTORICAL_SOURCE: ("Microclimate observations", "Historical weather readings"),
    OUTLOOK_SOURCE: ("Regional weather outlook", "Weather outlook"),
    SENSOR_SOURCE: ("Uploaded sensor readings", "Uploaded sensor readings"),
}
RISK_CAPTIONS = {
    SIMULATED_SOURCE: "Demonstration using simulated weather. The risk estimate is unvalidated and cannot forecast your field.",
    HISTORICAL_SOURCE: "Demonstration using regional historical weather; not a pest forecast or proof of infestation in your field.",
    OUTLOOK_SOURCE: "Demonstration using a regional weather outlook; the weather is forecast, but the pest alert is unvalidated.",
    SENSOR_SOURCE: "Demonstration using uploaded past sensor readings. The scouting priority is unvalidated.",
}
FARMER_LABELS = {
    "fall-armyworm-egg": "Possible Fall Armyworm eggs",
    "fall-armyworm-frass": "Possible Fall Armyworm droppings",
    "fall-armyworm-larva": "Possible Fall Armyworm caterpillars",
    "fall-armyworm-larval-damage": "Possible Fall Armyworm leaf damage",
    "healthy-maize": "Maize that looks healthy in this photo",
    "maize-streak-disease": "Possible maize streak disease",
}


def available_checkpoints() -> dict[str, Path]:
    options = {}
    for label, filename in (("PyTorch (.pt)", "best.pt"), ("ONNX (.onnx)", "best.onnx")):
        for run in ("pest_detection_model", "pest_detection_model-6"):
            path = ROOT / "runs" / "detect" / run / "weights" / filename
            if path.is_file():
                options[label] = path
                break
    return options


def session_model(path: Path, role: str):
    """Keep prediction and gradient models private to this Streamlit session."""
    from ultralytics import YOLO

    cached = st.session_state.get(role)
    if cached is None or cached[0] != path:
        cached = (path, YOLO(str(path)))
        st.session_state[role] = cached
    return cached[1]


ADVISORIES = {
    "fall-armyworm-egg": (
        "Fall armyworm eggs may be on the leaves. Check under nearby leaves "
        "for small caterpillars."
    ),
    "fall-armyworm-frass": (
        "Small droppings may mean caterpillars are inside the maize plant. "
        "Check inside the whorl and nearby plants."
    ),
    "fall-armyworm-larva": (
        "Fall armyworm caterpillars may be present. Check nearby plants and "
        "ask your local farm adviser what to do."
    ),
    "fall-armyworm-larval-damage": (
        "Caterpillar damage may be present. Check inside the maize plant "
        "and look for caterpillars on nearby plants."
    ),
    "healthy-maize": (
        "This plant looks healthy in the photo. Keep checking your other plants."
    ),
    "maize-streak-disease": (
        "The leaves may have maize streak disease. Ask your local farm adviser "
        "to check the plant."
    ),
}


def photo_advisory(detections: dict[str, list[float]]) -> str:
    if not detections:
        return (
            "I did not find any of the listed pests or diseases in this photo. "
            "Check your other plants too."
        )

    messages = []
    for label, confidences in sorted(
        detections.items(), key=lambda item: (-len(item[1]), item[0])
    ):
        guidance = ADVISORIES.get(
            label,
            "Please ask your local farm adviser to check this plant.",
        )
        class_name = label.replace("-", " ")
        messages.append(
            f"{class_name.capitalize()} seen ({len(confidences)}). {guidance}"
        )

    return (
        "Message for the farmer: "
        + " ".join(messages)
        + " This is only a photo check. Please look at the plants in the field."
    )


def render_gradcam(result, image, checkpoint, device, *, research=True):
    if research:
        st.subheader("Grad-CAM explanation")
    if result.boxes is None or len(result.boxes) == 0:
        st.info("A Grad-CAM explanation needs at least one detected object.")
        return
    weights = checkpoint.with_suffix(".pt")
    if not weights.is_file():
        st.info(
            f"Grad-CAM requires the matching PyTorch weights at {weights.relative_to(ROOT)}."
            if research else "The explanation heatmap is unavailable for this photo check."
        )
        return
    if find_spec("pytorch_grad_cam") is None:
        st.info("Install the full research requirements to generate a Grad-CAM heatmap."
                if research else "This installation does not include explanation heatmaps.")
        return
    try:
        from inference import generate_gradcam

        best = int(result.boxes.conf.argmax().item())
        class_id = int(result.boxes.cls[best].item())
        cached = st.session_state.get("gradcam_result")
        if (cached is not None and cached[0] is image
                and cached[1:4] == (weights, class_id, device)):
            overlay = cached[4]
        else:
            with st.spinner("Generating Grad-CAM explanation..."):
                overlay = generate_gradcam(session_model(weights, "gradcam_model"), image, class_id, device)
            st.session_state["gradcam_result"] = (image, weights, class_id, device, overlay)
        st.image(overlay, caption="Grad-CAM heatmap overlay")
        if research:
            st.caption(f"Class heatmap for {result.names[class_id]} "
                       f"(highest detection confidence {float(result.boxes.conf[best]):.0%}).")
    except Exception as error:
        st.error(f"Could not generate the Grad-CAM explanation: {error}"
                 if research else "The explanation heatmap could not be created.")


@dataclass
class PhotoResult:
    image: Image.Image
    checkpoint: Path
    device: int | str
    device_name: str
    result: "Results"
    detections: dict[str, list[float]]


def check_photo(photo, checkpoint, confidence) -> PhotoResult:
    cache_key = (photo, checkpoint, confidence)
    cached = st.session_state.get("photo_result")
    if cached is not None and cached[0] == cache_key:
        return cached[1]
    st.session_state.pop("photo_result", None)
    st.session_state.pop("gradcam_result", None)

    import torch
    from inference import predict_image

    image = open_validated_photo(photo)
    onnx = checkpoint.suffix == ".onnx"
    device = "cpu" if onnx or not torch.cuda.is_available() else 0
    device_name = "CPU (ONNX Runtime)" if onnx else (
        torch.cuda.get_device_name(0) if device == 0 else "CPU"
    )
    model = session_model(checkpoint, "detection_model")
    result = predict_image(model, image, confidence, device)
    detections = defaultdict(list)
    if result.boxes is not None:
        for class_id, score in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist()):
            detections[str(result.names[int(class_id)])].append(float(score))
    checked = PhotoResult(image, checkpoint, device, device_name, result, dict(detections))
    st.session_state["photo_result"] = (cache_key, checked)
    return checked


def render_annotated_photo(photo, *, research=True):
    try:
        annotated = photo.result.plot(boxes=True, labels=True, conf=True)
        st.image(
            annotated[:, :, ::-1].copy(),
            caption="Maize photo with boxes marking possible findings",
        )
    except Exception as error:
        st.warning(f"Could not display the marked photo: {error}"
                   if research else "The marked photo could not be displayed.")


def render_farmer_photo(photo, photo_error):
    if photo_error:
        st.warning("The photo check is unavailable. Try uploading a clear maize photo again.")
    elif photo is None:
        st.caption("No photo submitted. You can still see the demonstration.")
    elif not photo.detections:
        st.info("The photo check found no signs it recognises in this image.")
        st.caption(
            "This result does not rule out pests elsewhere in the field. Inspect several plants."
        )
    else:
        st.markdown("\n".join(
            f"- {FARMER_LABELS.get(label, 'Possible sign on maize')} · highest model score: "
            f"{max(photo.detections[label]):.0%}"
            for label in sorted(photo.detections)
        ))
        st.caption(
            "Model scores are not calibrated probabilities or estimates of field prevalence. "
            "These are possible signs from one photo; check other plants in the field."
        )

    if photo is not None:
        with st.expander("Marked photo and explanation heatmap"):
            render_annotated_photo(photo, research=False)
            if st.checkbox("Show explanation heatmap", key="farmer_heatmap"):
                st.caption("The heatmap highlights areas used by the model.")
                render_gradcam(photo.result, photo.image, photo.checkpoint, photo.device, research=False)


def render_research_photo(photo, photo_error, explain):
    if photo_error:
        st.error(photo_error)
    if photo is None:
        return

    st.header("Detection result")
    render_annotated_photo(photo)
    if not photo.detections:
        st.info("No boxes at this confidence setting. Try a lower threshold or a clearer photo.")
        st.caption(
            "No detections in one photo do not establish that the field is pest-free. "
            "Inspect several plants and sections."
        )
    elif photo.result.boxes is not None:
        boxes = photo.result.boxes
        st.dataframe([
            {"Class": photo.result.names[int(class_id)], "Confidence": score,
             "x1": bounds[0], "y1": bounds[1], "x2": bounds[2], "y2": bounds[3]}
            for class_id, score, bounds in zip(
                boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist()
            )
        ])
    if explain:
        render_gradcam(photo.result, photo.image, photo.checkpoint, photo.device)

    speed = photo.result.speed
    columns = st.columns(4)
    columns[0].metric("Inference", f"{speed.get('inference', 0):.1f} ms")
    columns[1].metric("Device", photo.device_name)
    columns[2].metric("Detections", sum(map(len, photo.detections.values())))
    columns[3].metric(
        "Pre / post-process",
        f"{speed.get('preprocess', 0):.1f} / {speed.get('postprocess', 0):.1f} ms",
    )
    with st.expander("Photo advisory"):
        st.write(photo_advisory(photo.detections))


def render_weather(rows, source_label, research):
    st.caption(f"{source_label} · {len(rows)} hourly values.")
    if research:
        st.caption(f"{rows[0]['timestamp']} to {rows[-1]['timestamp']}")
    columns = st.columns(2)
    columns[0].metric("Average temperature", f"{mean(r['temperature_c'] for r in rows):.1f} °C")
    columns[1].metric("Average humidity", f"{mean(r['relative_humidity_pct'] for r in rows):.1f}%")
    columns[0].metric("Total rainfall", f"{sum(r['rainfall_mm_per_hour'] for r in rows):.1f} mm")
    columns[1].metric("Average soil moisture", f"{mean(r['soil_moisture_pct'] for r in rows):.1f}%")
    st.caption("Temperature and relative humidity (Uganda time)")
    st.line_chart(pd.DataFrame({
        "Time": pd.to_datetime([r["timestamp"] for r in rows]),
        "Temperature (°C)": [r["temperature_c"] for r in rows],
        "Humidity (%)": [r["relative_humidity_pct"] for r in rows],
    }).set_index("Time"))
    if research:
        st.dataframe(rows)


def render_risk(rows, photo, image_unprocessed, research, language, source):
    try:
        assessment = assess_risk(
            rows, None if photo is None else photo.detections,
            image_unprocessed=image_unprocessed,
        )
    except ValueError as error:
        st.error(f"Assessment could not use the supplied evidence: {error}")
        return

    metric = "Simulated Fall Armyworm risk" if source == SIMULATED_SOURCE else "Illustrative scouting priority"
    st.metric(metric, assessment.risk_level)
    if research:
        for factor in assessment.contributing_factors:
            st.write(factor)
        with st.expander("Risk rules"):
            rules = RiskRules()
            st.write(
                f"One climate point requires at least {rules.min_matching_hours} of "
                f"{assessment.telemetry_hours} hours with both temperature ≥ "
                f"{rules.min_temperature_c:g} °C and relative humidity ≥ "
                f"{rules.min_humidity_pct:g}%."
            )
            st.write(
                f"One photo point requires a Fall Armyworm box with confidence ≥ "
                f"{rules.min_detection_confidence:.0%}."
            )
            st.write("0 points = Low · 1 point = Moderate · 2 points = High")
        st.caption(assessment.limitation)
        st.subheader("Farmer SMS previews")
    else:
        st.caption(RISK_CAPTIONS[source])
        st.subheader("Recommended action")

    try:
        advisory = build_advisory(assessment)
    except ValueError as error:
        st.warning(f"SMS preview unavailable: {error}")
        return
    messages = {"English": advisory.english, "Draft Luganda": advisory.luganda}
    for name in messages if research else (language,):
        st.markdown(f"**{name}**")
        st.write(messages[name])
        if name == "Draft Luganda" and advisory.luganda_requires_review:
            st.caption("Draft translation awaiting human review before use with farmers.")
        if research:
            st.caption(f"{len(messages[name])}/160 characters · GSM-7")


def render_scouting_log(path: Path):
    st.header("Field scouting log")
    st.caption("Observations are saved on this app's device and shared by people using this installation.")
    now = datetime.now(EAT).replace(second=0, microsecond=0)
    with st.form("scouting_observation"):
        field = st.text_input("Field code", max_chars=CODE_LENGTH, placeholder="MZ-01", key="scout_field")
        section = st.text_input("Section code", max_chars=CODE_LENGTH, placeholder="North-1", key="scout_section")
        observed_date = st.date_input("Observation date", value=now.date(), max_value=now.date(), key="scout_date")
        observed_time = st.time_input("Observation time (EAT)", value=now.time(), step=60, key="scout_time")
        checked = st.number_input("Plants checked", min_value=1, value=1, step=1, key="scout_checked")
        signs = st.number_input("Plants with possible Fall Armyworm signs", min_value=0, value=0, step=1, key="scout_signs")
        submitted = st.form_submit_button("Save observation")

    try:
        if submitted and observed_date is not None and observed_time is not None:
            try:
                saved = save_observation(
                    path, observed_at=datetime.combine(observed_date, observed_time, EAT),
                    field_code=field, section_code=section, plants_checked=checked, plants_with_possible_signs=signs,
                )
            except ValueError as error:
                st.error(str(error) + ".")
            else:
                if saved:
                    st.success("Observation saved on this device.")
                else:
                    st.warning("An observation already exists for that field, section and minute.")
        elif submitted:
            st.error("Enter an observation date and time.")

        entries = recent_observations(path)
        if entries:
            st.subheader("Recent observations")
            st.caption(f"Showing up to {RECENT_LIMIT} observations. The CSV includes the full log.")
            st.dataframe(pd.DataFrame(entries).rename(columns={
                "observed_at_eat": "Observation time (EAT)",
                "field_code": "Field code", "section_code": "Section code",
                "plants_checked": "Plants checked", "plants_with_possible_signs": "Plants with possible signs",
            }), hide_index=True)
            if st.button("Prepare CSV export", key="prepare_scouting_csv"):
                st.download_button(
                    "Download scouting CSV", export_observations(path),
                    file_name="field-scouting.csv", mime="text/csv",
                )
        else:
            st.info("No observations saved yet.")
    except (OSError, sqlite3.Error):
        st.error("The local scouting log could not be accessed. Check available storage and try again.")


st.set_page_config(page_title="Maize pest monitoring", page_icon="🌱", layout="centered")
st.title("Maize pest monitoring")
view = st.selectbox("View", (FARMER_VIEW, RESEARCH_VIEW), key="view")
research = view == RESEARCH_VIEW
if research:
    research_tool = st.radio("Research tools", ("Monitoring", "Field scouting log"), horizontal=True, key="research_tool")
    if research_tool == "Field scouting log":
        render_scouting_log(ROOT / "data" / "local" / "scouting.sqlite3")
        st.stop()
climate_source = st.selectbox("Climate data", CLIMATE_SOURCES, key="climate_source")
language = "English"
scenario, seed = "Normal maize field", 42
options = available_checkpoints()
checkpoint = next(iter(options.values()), None)
confidence, explain = 0.10, True
if research:
    with st.sidebar:
        st.header("Inference settings")
        if options:
            checkpoint = options[st.selectbox("Model format", list(options), key="backend")]
        else:
            st.caption("Detection weights are missing.")
        confidence = st.slider("Confidence threshold", 0.01, 0.95, 0.10, 0.01, key="confidence")
        explain = st.checkbox("Show Grad-CAM explanation", value=False, key="gradcam")
        st.header("Simulation settings")
        scenario = st.selectbox("Scenario", list(SCENARIOS), key="scenario")
        seed = st.number_input("Random seed", value=42, step=1, key="seed")
else:
    language = st.selectbox("Advisory language", ("English", "Draft Luganda"), key="language")

rows = None
sensor_freshness = None
source_label = ""
active_source = climate_source
weather_error = None
if climate_source == SENSOR_SOURCE:
    sensor_file = st.file_uploader(
        "Upload hourly sensor readings", type="csv", key="sensor_csv",
        help=f"CSV header\n\n`{','.join(SENSOR_COLUMNS)}`",
    )
    if sensor_file is None:
        st.info("Upload 72 consecutive hourly readings with a UTC offset on each timestamp.")
    else:
        try:
            rows = load_sensor_csv(sensor_file.getvalue())
            sensor_freshness = telemetry_quality.classify_telemetry_freshness(
                rows, now=datetime.now(ZoneInfo("Africa/Kampala")),
            )
        except ValueError as error:
            rows = None
            sensor_freshness = None
            st.error(f"Cannot use this sensor CSV. {error}.")
        else:
            first = datetime.fromisoformat(rows[0]["timestamp"])
            last = datetime.fromisoformat(rows[-1]["timestamp"])
            source_label = "Uploaded sensor CSV (source reported by the uploader)"
            st.caption(f"{source_label} · {first:%Y-%m-%d %H:%M} to {last:%Y-%m-%d %H:%M} EAT.")
            if sensor_freshness == "fresh":
                st.success("Sensor telemetry is fresh (latest reading within 6 hours).")
            else:
                st.warning(
                    f"Sensor telemetry is {sensor_freshness}. Current scouting priority "
                    "and farmer advisory are withheld; the uploaded readings remain available "
                    "for historical review. Upload a fresh 72-hour window to restore them."
                )
elif climate_source in (HISTORICAL_SOURCE, OUTLOOK_SOURCE):
    wants_outlook = climate_source == OUTLOOK_SOURCE
    with st.expander("Regional weather location and dates", expanded=True):
        st.caption("Example coordinates near Mukono; enter your farm location for a relevant regional estimate.")
        latitude = st.number_input("Latitude", min_value=-90.0, max_value=90.0, value=0.35, format="%.4f", key="weather_lat")
        longitude = st.number_input("Longitude", min_value=-180.0, max_value=180.0, value=32.75, format="%.4f", key="weather_lon")
        local_today = datetime.now(ZoneInfo("Africa/Kampala")).date()
        last_date = None
        if not wants_outlook:
            last_date = st.date_input(
                "Last observation day", value=local_today - timedelta(days=7),
                min_value=datetime(2017, 1, 3).date(), max_value=local_today - timedelta(days=6),
                key="weather_date",
            )
        request_key = (climate_source, latitude, longitude, last_date)
        if st.button("Load 72 hours of weather outlook" if wants_outlook else "Load 72 hours of historical weather", key="load_weather"):
            try:
                with st.spinner("Loading regional weather..."):
                    result = (load_historical_window(latitude, longitude, last_date) if last_date is not None
                              else load_weather_outlook(latitude, longitude))
            except WeatherDataError as error:
                result = str(error)
            st.session_state["weather_window"] = (request_key, result)
        cached = st.session_state.get("weather_window")
        weather = cached[1] if cached and cached[0] == request_key else None
        if isinstance(weather, str):
            weather_error = weather
        elif weather is not None:
            try:
                rows = remaining_forecast_records(weather) if wants_outlook else weather.records
            except WeatherDataError as error:
                st.warning(f"{error}. Click Load to retrieve updated weather.")
            else:
                if wants_outlook and len(rows) < HOURS:
                    st.warning(
                        f"{len(rows)} of {HOURS} hourly values remain in this outlook. "
                        "Click Load to refresh before viewing a scouting priority."
                    )
                source_label = (f"{weather.source}: retrieved {weather.retrieved_at.astimezone(EAT):%Y-%m-%d %H:%M EAT}"
                                if wants_outlook else f"{weather.source}: {weather.first_date} to {weather.last_date}")
                st.caption(source_label)
                st.caption(
                    f"Requested ({weather.requested_latitude:.4f}, {weather.requested_longitude:.4f}); "
                    f"weather grid ({weather.grid_latitude:.4f}, {weather.grid_longitude:.4f}). "
                    "Regional model estimates, not a sensor at this farm."
                )
                if wants_outlook:
                    first = datetime.fromisoformat(rows[0]["timestamp"])
                    last = datetime.fromisoformat(rows[-1]["timestamp"])
                    st.caption(f"Outlook from {first:%Y-%m-%d %H:%M} to {last:%Y-%m-%d %H:%M} EAT.")
                st.caption(f"Modelled soil moisture depth: {'0–1 cm' if wants_outlook else '0–7 cm'}.")
        else:
            st.info("Load regional weather to see the demonstration scouting priority.")

if climate_source == SIMULATED_SOURCE or weather_error is not None:
    active_source = SIMULATED_SOURCE
    rows = generate_telemetry(SCENARIOS[scenario], seed=seed)
    source_label = f"{scenario} (synthetic seed {seed})"
    if weather_error is not None:
        st.warning(f"{weather_error.rstrip('.')}. Showing simulated weather. Click Load to retry.")
        source_label = f"Simulation fallback · {source_label}"

risk_panel = st.container(border=True)
st.subheader("Maize photo check")
upload = st.file_uploader("Upload a maize photo (optional)", type=("jpg", "jpeg", "png", "webp"), key="photo")
photo, photo_error = None, None
if upload is None or checkpoint is None:
    st.session_state.pop("photo_result", None)
if upload is not None:
    if checkpoint is None:
        photo_error = "Detection weights are missing. Place best.pt or best.onnx in a configured weights folder."
    else:
        try:
            with st.spinner("Checking your maize photo…"):
                photo = check_photo(upload.getvalue(), checkpoint, confidence)
        except Exception as error:
            if isinstance(error, ModuleNotFoundError) and error.name in {"torch", "ultralytics", "onnxruntime"}:
                photo_error = "Photo detection packages are missing. Install requirements-edge.txt to enable photo checks."
            else:
                photo_error = f"Photo processing failed: {error}"

with risk_panel:
    if rows is not None and active_source == SENSOR_SOURCE and sensor_freshness != "fresh":
        st.info(
            "Current scouting priority is unavailable because the uploaded sensor "
            "telemetry is not fresh. Historical readings remain available below."
        )
    elif rows is not None and (active_source != OUTLOOK_SOURCE or len(rows) == HOURS):
        render_risk(rows, photo, upload is not None and photo is None, research, language, active_source)
    elif rows is None and climate_source != SENSOR_SOURCE:
        st.info("No climate window loaded. Select a location and load regional weather.")
if research:
    if checkpoint is not None:
        st.caption(f"Checkpoint: {checkpoint.relative_to(ROOT)}")
    render_research_photo(photo, photo_error, explain)
    if rows is not None:
        st.header(WEATHER_HEADINGS[active_source][0])
        render_weather(rows, source_label, research)
else:
    render_farmer_photo(photo, photo_error)
    if rows is not None:
        with st.expander(WEATHER_HEADINGS[active_source][1]):
            render_weather(rows, source_label, research)
