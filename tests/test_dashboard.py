"""Exercise the Streamlit entry point without requiring trained weights."""

from csv import DictWriter
from importlib.util import find_spec
from io import BytesIO, StringIO
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

from forecasting_agent import LIMITATION
from microclimate_sim import generate_telemetry
from sensor_csv import SENSOR_COLUMNS
from weather_archive import EAT, ForecastWindow, HistoricalWindow, WeatherDataError, remaining_forecast_records
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo


class DashboardTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        script = Path(folder) / "app.py"
        copyfile(Path(__file__).resolve().parents[1] / "app.py", script)
        self.script = script
        self.app = AppTest.from_file(str(script), default_timeout=60)
        self.weights = script.parent / "runs/detect/pest_detection_model-6/weights/best.pt"
        self.weights.parent.mkdir(parents=True)
        photo = BytesIO()
        Image.new("RGB", (32, 32)).save(photo, format="PNG")
        self.photo = photo.getvalue()

    def assert_assessment(self, level, evidence):
        self.assertFalse(self.app.exception)
        self.assertEqual(self.metric("Simulated Fall Armyworm risk"), level)
        self.assertIn(evidence, self.markdown_text())

    def metric(self, label):
        return next(m.value for m in self.app.metric if m.label == label)

    def markdown_text(self):
        return "\n".join(m.value for m in self.app.markdown)

    def research_view(self):
        return self.app.selectbox(key="view").select("Developer/Research View")

    def upload_photo(self):
        self.app.file_uploader[0].upload("maize.png", self.photo).run()

    def use_weather_outlook(self):
        self.app.run()
        self.app.selectbox(key="climate_source").select("Next 72 hours: regional weather outlook").run()
        self.outlook_now = datetime(2026, 12, 10, 23, 30, tzinfo=EAT)
        self.enterContext(patch(
            "weather_archive.remaining_forecast_records",
            side_effect=lambda window: remaining_forecast_records(window, now=self.outlook_now),
        ))

    def outlook_window(self, scenario="normal", *, offset=timedelta(0)):
        retrieved = self.outlook_now + offset
        start = retrieved.replace(minute=0, second=0, microsecond=0)
        return ForecastWindow(
            generate_telemetry(scenario, start=start), 0.35, 32.75, 0.3163, 32.7656, retrieved,
        )

    def test_farmer_view_default_without_photo(self):
        self.app.run()
        self.assertEqual(self.app.selectbox(key="view").value, "Farmer View")
        self.assert_assessment("Low", "No photo submitted")
        self.assertIn("Keep checking under maize leaves", self.markdown_text())
        self.assertNotIn("Okugezesa", self.markdown_text())
        self.assertEqual([h.value for h in self.app.subheader].count("Recommended action"), 1)
        self.assertTrue(any("unvalidated" in c.value for c in self.app.caption))
        self.assertFalse(self.app.sidebar.slider)
        self.assertIn("Simulated weather readings", [e.label for e in self.app.expander])

    def test_historical_weather_requires_load_and_identifies_source(self):
        self.app.run()
        self.app.selectbox(key="climate_source").select("Historical regional weather").run()
        self.assertFalse(self.app.exception)
        self.assertFalse(any(m.label == "Illustrative scouting priority" for m in self.app.metric))
        day = self.app.date_input(key="weather_date").value
        window = HistoricalWindow(
            generate_telemetry("normal"), 0.35, 32.75, 0.3163, 32.7656,
            day - timedelta(days=2), day,
        )
        with patch("weather_archive.load_historical_window", return_value=window) as loader:
            self.app.button(key="load_weather").click().run()
        self.assertFalse(self.app.exception)
        loader.assert_called_once_with(0.35, 32.75, day)
        self.assertEqual(self.metric("Illustrative scouting priority"), "Low")
        self.assertTrue(any("regional" in c.value.lower() for c in self.app.caption))
        self.assertTrue(any("0–7 cm" in c.value for c in self.app.caption))
        self.assertIn("Historical weather readings", [e.label for e in self.app.expander])

    def test_future_weather_is_labelled_as_weather_outlook(self):
        self.use_weather_outlook()
        window = self.outlook_window()
        with patch("weather_archive.load_weather_outlook", return_value=window) as loader:
            self.app.button(key="load_weather").click().run()
        self.assertFalse(self.app.exception)
        loader.assert_called_once_with(0.35, 32.75)
        self.assertEqual(self.metric("Illustrative scouting priority"), "Low")
        self.assertTrue(any("pest alert is unvalidated" in c.value for c in self.app.caption))
        self.assertTrue(any("0–1 cm" in c.value for c in self.app.caption))
        self.assertIn("Weather outlook", [e.label for e in self.app.expander])

    def test_stale_outlook_hides_risk_and_requests_refresh(self):
        self.use_weather_outlook()
        stale = self.outlook_window("higher_risk", offset=-timedelta(hours=7))
        with patch("weather_archive.load_weather_outlook", return_value=stale):
            self.app.button(key="load_weather").click().run()
        self.assertFalse(self.app.exception)
        self.assertNotIn("Illustrative scouting priority", [m.label for m in self.app.metric])
        self.assertTrue(any("stale (older than 6 hours)" in w.value for w in self.app.warning))
        self.assertTrue(any("Click Load" in w.value for w in self.app.warning))
        self.assertFalse(any("weather grid" in c.value for c in self.app.caption))

    def test_cached_outlook_shows_remaining_hours_and_waits_for_refresh_to_score(self):
        self.use_weather_outlook()
        self.research_view().run()
        original = self.outlook_window("higher_risk")
        with patch("weather_archive.load_weather_outlook", return_value=original) as loader:
            self.app.button(key="load_weather").click().run()
            self.assertFalse(self.app.exception)
            self.assertEqual(self.metric("Illustrative scouting priority"), "Moderate")

            self.outlook_now += timedelta(hours=5)
            with patch("forecasting_agent.assess_risk") as assessor:
                self.app.run()
            self.assertFalse(self.app.exception)
            assessor.assert_not_called()
            loader.assert_called_once()
            self.assertNotIn("Illustrative scouting priority", [m.label for m in self.app.metric])
            self.assertNotIn("Simulated Fall Armyworm risk", [m.label for m in self.app.metric])
            self.assertTrue(any("67 of 72 hourly values remain" in w.value for w in self.app.warning))
            self.assertTrue(any("Click Load to refresh" in w.value for w in self.app.warning))
            self.assertTrue(any("Outlook from 2026-12-11 04:00" in c.value for c in self.app.caption))
            self.assertEqual(len(self.app.dataframe[0].value), 67)
            self.assertEqual(self.app.dataframe[0].value.iloc[0]["timestamp"],
                             original.records[5]["timestamp"])

            loader.return_value = self.outlook_window("higher_risk")
            self.app.button(key="load_weather").click().run()
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.warning)
        self.assertEqual(loader.call_count, 2)
        self.assertEqual(self.metric("Illustrative scouting priority"), "Moderate")
        self.assertEqual(len(self.app.dataframe[0].value), 72)

    def test_forecast_with_invalid_retrieval_time_shows_warning(self):
        self.use_weather_outlook()
        invalid = ForecastWindow(
            self.outlook_window().records, 0.35, 32.75, 0.3163, 32.7656,
            self.outlook_now.replace(tzinfo=None),
        )
        with patch("weather_archive.load_weather_outlook", return_value=invalid):
            self.app.button(key="load_weather").click().run()
        self.assertFalse(self.app.exception)
        self.assertNotIn("Illustrative scouting priority", [m.label for m in self.app.metric])
        self.assertTrue(any("timezone offset" in w.value for w in self.app.warning))

    def test_failed_outlook_refresh_replaces_old_weather_with_simulation_until_retry(self):
        self.use_weather_outlook()
        window = self.outlook_window("higher_risk")
        failure = WeatherDataError("Could not reach or read Open-Meteo.")
        with patch("weather_archive.load_weather_outlook", side_effect=[window, failure, window]) as loader:
            self.app.button(key="load_weather").click().run()
            self.assertEqual(self.metric("Illustrative scouting priority"), "Moderate")
            self.app.button(key="load_weather").click().run()
            self.app.selectbox(key="language").select("Draft Luganda").run()
            self.assert_assessment("Low", "Draft Luganda")
            self.assertNotIn("Illustrative scouting priority", [m.label for m in self.app.metric])
            self.assertNotIn("Weather outlook", [e.label for e in self.app.expander])
            self.assertTrue(any("Showing simulated weather" in w.value for w in self.app.warning))
            self.assertTrue(any("Simulation fallback" in c.value for c in self.app.caption))
            self.assertFalse(any("weather grid" in c.value for c in self.app.caption))
            self.assertEqual(loader.call_count, 2)
            self.app.button(key="load_weather").click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.metric("Illustrative scouting priority"), "Moderate")
        self.assertFalse(self.app.warning)
        self.assertEqual(loader.call_count, 3)

    def test_historical_fallback_is_scoped_to_the_failed_request(self):
        self.app.run()
        self.research_view().run()
        self.app.selectbox(key="climate_source").select("Historical regional weather").run()
        with patch("weather_archive.load_historical_window", side_effect=WeatherDataError("Incomplete weather")):
            self.app.button(key="load_weather").click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.metric("Simulated Fall Armyworm risk"), "Low")
        self.assertTrue(any("Showing simulated weather" in w.value for w in self.app.warning))
        self.assertTrue(any("Simulation fallback" in c.value for c in self.app.caption))
        self.app.number_input(key="weather_lat").set_value(0.5).run()
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.warning)
        self.assertFalse(any(m.label.endswith("risk") for m in self.app.metric))

    def test_sensor_csv_supplies_readings_and_clears_an_assessment_if_replaced(self):
        self.app.run()
        self.app.selectbox(key="climate_source").select("On-farm sensor CSV").run()
        self.assertFalse(self.app.metric)

        csv_text = StringIO(newline="")
        writer = DictWriter(csv_text, fieldnames=SENSOR_COLUMNS)
        writer.writeheader()
        start = datetime.now(ZoneInfo("Africa/Kampala")).replace(minute=0, second=0, microsecond=0) - timedelta(hours=71)
        writer.writerows(generate_telemetry("higher_risk", start=start))
        self.app.file_uploader(key="sensor_csv").upload("field.csv", csv_text.getvalue().encode()).run()

        self.assertFalse(self.app.exception)
        self.assertTrue(any("Sensor telemetry is fresh" in message.value for message in self.app.success))
        self.assertEqual(self.metric("Illustrative scouting priority"), "Moderate")
        self.assertTrue(any("source reported by the uploader" in c.value for c in self.app.caption))
        self.assertTrue(any("Uploaded sensor CSV" in c.value for c in self.app.caption))
        self.assertIn("Uploaded sensor readings", [e.label for e in self.app.expander])
        self.assertIn("No photo submitted", self.markdown_text())

        self.app.file_uploader(key="sensor_csv").clear().upload("broken.csv", b"bad,header\n").run()
        self.assertFalse(self.app.exception)
        self.assertTrue(any("Cannot use this sensor CSV" in e.value for e in self.app.error))
        self.assertFalse(self.app.metric)
        self.assertNotIn("Uploaded sensor readings", [e.label for e in self.app.expander])
        self.app.selectbox(key="climate_source").select("Simulated demo").run()
        self.assertFalse(self.app.error)
        self.assertEqual(self.metric("Simulated Fall Armyworm risk"), "Low")

    def test_delayed_and_stale_sensor_telemetry_withhold_current_advisory(self):
        for freshness in ("delayed", "stale"):
            with self.subTest(freshness=freshness):
                app = AppTest.from_file(str(self.script), default_timeout=60).run()
                app.selectbox(key="climate_source").select("On-farm sensor CSV").run()
                csv_text = StringIO(newline="")
                writer = DictWriter(csv_text, fieldnames=SENSOR_COLUMNS)
                writer.writeheader()
                start = datetime(2024, 5, 2, tzinfo=ZoneInfo("Africa/Kampala"))
                writer.writerows(generate_telemetry("higher_risk", start=start))
                with patch("telemetry_quality.classify_telemetry_freshness", return_value=freshness):
                    app.file_uploader(key="sensor_csv").upload(
                        "field.csv", csv_text.getvalue().encode()
                    ).run()
                self.assertFalse(app.exception)
                self.assertFalse(any(m.label == "Illustrative scouting priority" for m in app.metric))
                self.assertTrue(any(f"Sensor telemetry is {freshness}" in w.value for w in app.warning))
                self.assertTrue(any("Current scouting priority is unavailable" in i.value for i in app.info))
                self.assertIn("Uploaded sensor readings", [e.label for e in app.expander])
                self.assertTrue(any("Uploaded sensor CSV" in caption.value for caption in app.caption))

    def test_scouting_log_saves_offline_and_reopens_in_a_new_session(self):
        self.app.run()
        self.assertFalse(self.app.radio)
        self.research_view().run()
        self.app.radio(key="research_tool").set_value("Field scouting log").run()
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.file_uploader)
        self.assertIn("No observations saved yet.", [message.value for message in self.app.info])

        self.app.text_input(key="scout_field").set_value("MZ-01")
        self.app.text_input(key="scout_section").set_value("North-1")
        self.app.date_input(key="scout_date").set_value(date(2025, 9, 9))
        self.app.time_input(key="scout_time").set_value(time(10, 15))
        self.app.number_input(key="scout_checked").set_value(4)
        self.app.number_input(key="scout_signs").set_value(5)
        self.app.button[0].click().run()
        self.assertTrue(any("between zero and plants checked" in e.value for e in self.app.error))
        self.assertFalse(self.app.dataframe)

        self.app.number_input(key="scout_signs").set_value(0)
        self.app.button[0].click().run()
        self.assertFalse(self.app.exception)
        self.assertIn("Observation saved on this device.", [message.value for message in self.app.success])
        second = AppTest.from_file(str(self.script), default_timeout=60).run()
        second.selectbox(key="view").select("Developer/Research View").run()
        second.radio(key="research_tool").set_value("Field scouting log").run()
        self.assertFalse(second.exception)
        entry = second.dataframe[0].value.iloc[0]
        self.assertEqual(entry["Field code"], "MZ-01")
        self.assertEqual(entry["Plants with possible signs"], 0)
        second.button(key="prepare_scouting_csv").click().run()
        self.assertTrue(second.get("download_button"))

    def test_farmer_language_selection_shows_only_draft_luganda(self):
        self.app.run()
        self.app.selectbox(key="language").select("Draft Luganda").run()
        self.assert_assessment("Low", "Tewali kifaananyi")
        self.assertIn("Keberanga wansi", self.markdown_text())
        self.assertNotIn("Keep checking under maize leaves", self.markdown_text())
        self.assertTrue(any("awaiting human review" in c.value for c in self.app.caption))

    def test_research_view_without_photo_and_scenario_selection(self):
        self.weights.touch()
        self.weights.with_suffix(".onnx").touch()
        self.app.run()
        self.research_view().run()
        self.assert_assessment("Low", "No photo submitted")
        self.assertIn("Okugezesa", self.markdown_text())
        self.assertIn("requires at least 18", self.markdown_text())
        self.assertIn("confidence ≥ 50%", self.markdown_text())
        self.assertIn(LIMITATION, [c.value for c in self.app.caption])
        self.assertEqual(sum("GSM-7" in c.value for c in self.app.caption), 2)
        self.assertEqual(self.app.selectbox(key="backend").options, ["PyTorch (.pt)", "ONNX (.onnx)"])
        self.app.selectbox(key="backend").select("ONNX (.onnx)")
        self.app.selectbox(key="scenario").select("Higher-risk scenario").run()
        self.assert_assessment("Moderate", "No photo submitted")
        self.assertTrue(any("best.onnx" in c.value for c in self.app.caption))
        self.assertEqual(len(self.app.dataframe[0].value), 72)

    def test_missing_model_with_upload(self):
        self.app.run()
        self.upload_photo()
        self.assert_assessment("Low", "Photo check unavailable")
        self.assertTrue(any("photo check is unavailable" in w.value for w in self.app.warning))
        self.research_view().run()
        self.assert_assessment("Low", "Photo check unavailable")
        self.assertTrue(any("weights are missing" in e.value for e in self.app.error))

    def test_research_empty_result_then_failed_prediction(self):
        self.weights.touch()
        result = Mock(boxes=None, speed={})
        result.plot.return_value = np.zeros((32, 32, 3), dtype=np.uint8)
        with patch("ultralytics.YOLO"), patch("inference.predict_image", return_value=result) as predict:
            self.app.run()
            self.research_view().run()
            self.upload_photo()
            self.assert_assessment("Low", "Photo check flagged nothing")
            self.assertEqual(self.metric("Detections"), "0")
            self.assertTrue(any(
                "do not establish that the field is pest-free" in caption.value
                for caption in self.app.caption
            ))
            predict.side_effect = RuntimeError("test prediction failure")
            self.app.slider(key="confidence").set_value(0.2).run()
            self.assert_assessment("Low", "Photo check unavailable")
            self.assertTrue(any("test prediction failure" in e.value for e in self.app.error))
            self.assertFalse(any(m.label == "Detections" for m in self.app.metric))

    def test_farmer_zero_detections_does_not_claim_field_is_pest_free(self):
        self.weights.touch()
        result = Mock(boxes=None, speed={})
        result.plot.return_value = np.zeros((32, 32, 3), dtype=np.uint8)
        with patch("ultralytics.YOLO"), patch("inference.predict_image", return_value=result):
            self.app.run()
            self.upload_photo()
        self.assertFalse(self.app.exception)
        self.assertTrue(any(
            "found no signs it recognises" in message.value for message in self.app.info
        ))
        self.assertTrue(any(
            "does not rule out pests elsewhere in the field" in caption.value
            for caption in self.app.caption
        ))
        self.assertIn("Keep checking under maize leaves", self.markdown_text())

    def test_field_install_keeps_monitoring_when_photo_packages_are_absent(self):
        self.weights.touch()
        original_import = __import__

        def import_field_packages(name, *args, **kwargs):
            if name in {"torch", "ultralytics", "onnxruntime"}:
                raise ModuleNotFoundError(name=name)
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=import_field_packages):
            self.app.run()
            self.research_view().run()
            self.upload_photo()
        self.assert_assessment("Low", "Photo check unavailable")
        self.assertTrue(any("requirements-edge.txt" in message.value for message in self.app.error))

    def test_farmer_failed_prediction_keeps_risk_and_action_visible(self):
        self.weights.touch()
        with patch("ultralytics.YOLO"), patch("inference.predict_image", side_effect=RuntimeError("test prediction failure")):
            self.app.run()
            self.upload_photo()
        self.assert_assessment("Low", "Photo check unavailable")
        self.assertTrue(any("photo check is unavailable" in w.value for w in self.app.warning))
        self.assertFalse(self.app.error)
        self.assertIn("Keep checking under maize leaves", self.markdown_text())

    def test_farmer_detection_language_and_optional_heatmap(self):
        self.weights.touch()
        result = self.detection_result()
        with (
            patch("ultralytics.YOLO"),
            patch("inference.predict_image", return_value=result) as predict,
            patch("inference.generate_gradcam", return_value=Image.new("RGB", (32, 32))) as cam,
        ):
            self.app.run()
            self.upload_photo()
            self.assert_assessment("Moderate", "Possible Fall Armyworm leaf damage")
            self.assertIn("highest model score: 80%", self.markdown_text())
            self.assertTrue(any(
                "not calibrated probabilities" in caption.value for caption in self.app.caption
            ))
            self.assertNotIn("Message for the farmer", self.markdown_text())
            cam.assert_not_called()
            self.app.selectbox(key="language").select("Draft Luganda").run()
            self.assert_assessment("Moderate", "Okugezesa")
            self.app.checkbox(key="farmer_heatmap").check().run()
            cam.assert_called_once()
            predict.assert_called_once()

    def test_gradcam_failure_preserves_positive_detection(self):
        self.weights.touch()
        result = self.detection_result()
        with (
            patch("ultralytics.YOLO", side_effect=[Mock(), Mock()]),
            patch("inference.predict_image", return_value=result) as predict,
            patch("inference.generate_gradcam", side_effect=RuntimeError("test heatmap failure")) as cam,
        ):
            self.app.run()
            self.research_view().run()
            self.app.checkbox(key="gradcam").check().run()
            self.app.selectbox(key="scenario").select("Higher-risk scenario")
            self.upload_photo()
            self.assert_assessment("High", "Photo suggests possible armyworm signs")
            self.assertTrue(any("test heatmap failure" in e.value for e in self.app.error))
            self.assertIsNot(predict.call_args.args[0], cam.call_args.args[0])
            self.assertEqual(self.metric("Detections"), "1")
            self.assertEqual(self.metric("Inference"), "12.5 ms")
            box = self.app.dataframe[0].value.iloc[0]
            self.assertEqual(box["Class"], "fall-armyworm-larval-damage")
            self.assertAlmostEqual(box["Confidence"], 0.8)
            self.assertEqual(box["x2"], 20)
            self.assertIn("Message for the farmer", self.markdown_text())

    def test_detection_only_install_skips_loading_the_explanation_model(self):
        self.weights.touch()
        result = self.detection_result()

        def find_detection_packages(name, package=None):
            return None if name == "pytorch_grad_cam" else find_spec(name, package)

        with (
            patch("importlib.util.find_spec", side_effect=find_detection_packages),
            patch("ultralytics.YOLO") as model,
            patch("inference.predict_image", return_value=result),
        ):
            self.app.run()
            self.research_view().run()
            self.app.checkbox(key="gradcam").check().run()
            self.upload_photo()
        self.assert_assessment("Moderate", "Photo suggests possible armyworm signs")
        self.assertTrue(any("full research requirements" in message.value for message in self.app.info))
        self.assertFalse(self.app.error)
        model.assert_called_once()

    def test_research_heatmap_is_reused_on_unrelated_rerun(self):
        self.weights.touch()
        result = self.detection_result()
        with (
            patch("ultralytics.YOLO"),
            patch("inference.predict_image", return_value=result) as predict,
            patch("inference.generate_gradcam", return_value=Image.new("RGB", (32, 32))) as cam,
        ):
            self.app.run()
            self.research_view().run()
            self.assertFalse(self.app.checkbox(key="gradcam").value)
            self.app.checkbox(key="gradcam").check().run()
            self.upload_photo()
            self.app.selectbox(key="scenario").select("Higher-risk scenario").run()
            self.assertFalse(self.app.exception)
            predict.assert_called_once()
            cam.assert_called_once()

    @staticmethod
    def detection_result():
        from ultralytics.engine.results import Boxes

        result = Mock(names={0: "fall-armyworm-larval-damage"}, speed={"inference": 12.5})
        result.boxes = Boxes(np.array([[0, 0, 20, 20, 0.8, 0]]), (32, 32))
        result.plot.return_value = np.zeros((32, 32, 3), dtype=np.uint8)
        return result
