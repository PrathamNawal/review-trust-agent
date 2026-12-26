"""The trained model in the app, tested with a stand-in that has the same interface."""

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dashboard import config_store, mlflow_tracking, trained_model
from dashboard.agent_architectures import run_investigation_stream
from dashboard.mechanism import build_stage_dot, build_stages, describe_mechanism
from trust_model import train
from trust_model.data import DEV_END, Data

APP = str(ROOT / "dashboard" / "app.py")


class FakeTrustModel:
    cutoff = 0.5

    def fit(self, data, split):
        self.latest_training_date = data.index.loc[split.train_text, "date"].max()

    def score(self, data, ids):
        return (data.index.loc[ids, "rating"].to_numpy(dtype=float) - 1) / 4

    def explain(self, data, review_id):
        return [("Short review", "lowers", 0.1), ("Extreme rating", "raises", 0.9)]


FAKE_MODULE = types.ModuleType("trust_model.model")
FAKE_MODULE.TrustModel = FakeTrustModel


class TrainedModelCase(unittest.TestCase):
    """Fake model, no saved file, no stored config, nothing written to MLflow."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.temp = Path(temp.name)
        for patcher in (
            patch.dict(sys.modules, {"trust_model.model": FAKE_MODULE}),
            patch.object(train, "MODEL_FILE", self.temp / "model.pkl"),
            patch.object(config_store, "STORE_PATH", str(self.temp / "configs.json")),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        # On a fresh machine the app first loads its historical baselines, which also calls log_judgment.
        patch.object(mlflow_tracking, "seed_historical_baselines").start()
        self.log = patch.object(mlflow_tracking, "log_judgment").start()
        self.addCleanup(patch.stopall)
        trained_model.load_model.clear()
        self.addCleanup(trained_model.load_model.clear)


class SavedModelTests(TrainedModelCase):
    def test_trains_only_on_reviews_up_to_2013_and_rejects_a_stale_file(self):
        bundle = train.build(Data.load())
        self.assertLessEqual(bundle["model"].latest_training_date, DEV_END)
        self.assertIsNone(train.load(), "no file yet")
        train.save(bundle)
        self.assertEqual(train.load()["training_ids"], bundle["training_ids"])
        other = {**train.fingerprint(), "scikit-learn": "0.0"}
        with patch.object(train, "fingerprint", return_value=other):
            self.assertIsNone(train.load(), "made with other library versions")


class RunnerTests(TrainedModelCase):
    def run_review(self, row):
        review = {"review_id": int(row.name), "user_id": str(row["user_id"]), "prod_id": str(row["prod_id"]),
                  "rating": row["rating"], "date": str(row["date"].date()), "review_text": row["review_text"]}
        return list(run_investigation_stream(review, {"architecture": "trained"}))

    def test_result_is_a_rank_with_reasons_and_always_goes_to_a_person(self):
        data = Data.load()
        old = data.sample[(data.sample["date"] <= DEV_END) & (data.sample["rating"] == 5)].iloc[0]
        new = data.sample[data.sample["date"] > DEV_END].iloc[0]
        events = self.run_review(old)
        self.assertEqual([e["type"] for e in events], ["turn"] + ["tool_call"] * 4 + ["final"])
        final = events[-1]
        self.assertTrue(final["predicted_filtered"])
        self.assertIsNone(final["confidence"])
        self.assertEqual(final["primary_signal"], "Extreme rating")
        self.assertIn(f"Ranked higher than {final['rank_percentile']}% of past reviews", final["reasoning"])
        self.assertTrue(final["in_training"])
        self.assertIn(trained_model.TRAINING_NOTE, final["reasoning"])
        self.assertFalse(self.run_review(new)[-1]["in_training"])

    def test_a_review_outside_the_bundled_data_is_an_error_not_a_verdict(self):
        events = list(run_investigation_stream({"review_id": -1}, {"architecture": "trained"}))
        self.assertEqual(events[-1]["type"], "error")


class ConfigAndPageTests(TrainedModelCase):
    def test_new_install_defaults_to_trained_and_saved_configs_still_load(self):
        self.assertEqual(config_store.get_active_config()["architecture"], "trained")
        Path(config_store.STORE_PATH).write_text('{"versions": [{"version": "v0"}], "active": "v0"}')
        self.assertEqual(config_store.get_active_config()["architecture"], "agno")

    def test_how_it_works_describes_the_trained_model(self):
        mechanism = describe_mechanism(config_store.get_active_config())
        self.assertIn("router -> human", build_stage_dot(mechanism, build_stages(mechanism)))

    def open_page(self, page):
        app = AppTest.from_file(APP, default_timeout=120)
        app.session_state["welcomed"] = True
        app.session_state["nav"] = page
        app.run()
        self.assertFalse(app.exception, app.exception)
        return app

    def test_a_visitor_can_investigate_with_no_api_key(self):
        app = self.open_page("4. Try it — Agent")
        button = next(b for b in app.button if b.label == "Investigate review")
        self.assertFalse(button.disabled)
        button.click().run()
        self.assertFalse(app.exception, app.exception)
        # "Does not match" (the reveal against Yelp's label) is also an st.error, and depends on the review drawn.
        failures = [e.value for e in app.error if not e.value.startswith("✗")]
        self.assertFalse(failures)
        self.assertTrue(any(m.label == "Ranked higher than" for m in app.metric))
        self.log.assert_called_once()
        self.assertIsNone(self.log.call_args.kwargs["confidence"])

    def test_the_other_pages_open_with_the_trained_default(self):
        for page in ("2. How it works", "3. Try it — Human", "5. Analyst Queue",
                     "6. Check My Review", "7. Play — Tweak the Agent"):
            with self.subTest(page):
                self.open_page(page)


if __name__ == "__main__":
    unittest.main()
