"""Validate the committed smoke experiment as a connected set of artifacts."""
import unittest
import xml.etree.ElementTree as ET

from src.data_collection.episodes import location
from src.models.train import load_model
from src.utils.config import ROOT, settings
import numpy as np
import pandas as pd


class SmokeArtifacts(unittest.TestCase):
    profile = "smoke"

    @classmethod
    def setUpClass(cls):
        cls.c = settings(cls.profile)
        cls.states = pd.read_csv(location(cls.c, "processed") / "states.csv")
        cls.actions = pd.read_csv(location(cls.c, "processed") / "actions.csv")
        cls.results = location(cls.c, "results")

    def test_best_green_and_shared_inputs(self):
        keys = ["episode", "time"]
        states = self.states.set_index(keys).sort_index()
        best = self.actions.sort_values(["cost", "candidate"]).drop_duplicates(keys)
        best = best.set_index(keys).sort_index()
        np.testing.assert_array_equal(best.candidate, states.best_green)
        pd.testing.assert_frame_equal(best[states.columns.drop("best_green")], states.drop(columns="best_green"))
        self.assertEqual(set(states.upcoming), {0, 1, 2, 3})
        self.assertEqual(self.actions.duplicated(keys + ["candidate"]).sum(), 0)

    def test_episode_conservation(self):
        ev = pd.read_csv(self.results / "evaluation.csv")
        self.assertEqual(len(ev), 4 * len(self.c.get("evaluation_seeds", [701, 702])) * len(self.c["rates"]))
        self.assertTrue((ev.groupby(["scenario", "seed"]).controller.nunique() == 4).all())
        for (scenario, seed), rows in ev.groupby(["scenario", "seed"]):
            path = ROOT / "simulation/scenarios" / self.profile / f"{scenario}-{seed}" / "traffic.rou.xml"
            demand = ET.parse(path).findall("vehicle")
            due = sum(int(v.get("depart")) < self.c["seconds"] for v in demand)
            # The smoke warm-up ends before the first vehicle could traverse both roads.
            before_warmup = due - rows.unfinished - rows.completed
            self.assertTrue((before_warmup >= 0).all())
            if self.profile == "smoke":
                self.assertTrue((before_warmup == 0).all())
            self.assertTrue((rows.pending <= rows.unfinished).all())
            self.assertTrue((rows.avg_wait >= 0).all())
        signals = pd.read_csv(self.results / "decisions.csv")
        self.assertFalse(signals.override.eq("rule fallback").any())

    def test_cost_pipeline_reproduces_held_out_predictions(self):
        model = load_model(self.c, "xgb")
        inputs = list(model.named_steps["encode"].feature_names_in_)
        self.assertNotIn("cost", inputs)
        forbidden = {"best_green","terminal","completed","scenario","seed","episode","time","deficit"}
        self.assertTrue(forbidden.isdisjoint(inputs))
        pred = pd.read_csv(self.results / "predictions.csv")
        pred = pred[pred.model == "xgb"]
        joined = pred.merge(self.actions, on=["episode","time","scenario","candidate"], validate="one_to_one")
        base = self.states.columns.drop(["best_green","scenario","seed","time","episode"]).tolist()
        actual = model.predict(joined[base + ["candidate"]])
        np.testing.assert_allclose(actual, joined.predicted, rtol=1e-5)


    def test_service_deadlines(self):
        signals = pd.read_csv(self.results / "decisions.csv")
        clearance = self.c["yellow"] + self.c["all_red"]
        for _, group in signals.groupby(["scenario", "seed", "policy"]):
            previous = None
            last_end = dict.fromkeys("NESW", 0)
            for row in group.sort_values("time").itertuples():
                self.assertLessEqual(row.time - last_end[row.approach], self.c["max_red"])
                self.assertTrue(self.c["min_green"] <= row.green <= self.c["max_green"])
                if previous is not None:
                    self.assertEqual(row.time - previous.time, previous.green + clearance)
                last_end[row.approach] = row.time + row.green
                previous = row
            self.assertLessEqual(self.c["seconds"] - min(last_end.values()), self.c["max_red"])

class FullArtifacts(SmokeArtifacts):
    """Run the same checks against the independent reserved-seed experiment."""
    profile = "full"