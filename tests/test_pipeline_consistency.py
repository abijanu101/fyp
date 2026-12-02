"""Evaluation and inference agree: the same model inputs, the same engaged decision, one training
row per entry and track (fixes from the 1 December 2026 audit)."""

import unittest

import numpy as np
import pandas as pd

from src.core.types import TRACK_PREFIX, Window
from src.evaluation.metrics import rating_metrics
from src.experts.columns import REL_COLUMNS, track_inputs
from src.experts.levels import late_rows
from src.experts.per_labeler import join_entries
from src.labels.interp import is_engaged, rating_levels
from src.output.graph import build_rating_graph

YAW, HEIGHT = TRACK_PREFIX + "hp.yaw.mean", TRACK_PREFIX + "hp.head_height.mean"


class TestClassRelativeAtInference(unittest.TestCase):
    def tracks(self):
        return pd.DataFrame({"window": [0, 0], "tid": [1, 2], YAW: [-1.0, 1.0], HEIGHT: [0.4, 0.6]})

    def test_rel_columns_reach_the_model(self):
        cols = [YAW, HEIGHT, *REL_COLUMNS]
        windows = pd.DataFrame({"t_start": [0.0], "t_end": [4.0]})
        X, _, _ = late_rows(windows, track_inputs(self.tracks(), cols), context=False, cols=cols)
        np.testing.assert_allclose(X[:, cols.index("rel.hp.yaw_dev")], [-1.0, 1.0])
        self.assertFalse(np.isnan(X[:, cols.index("rel.hp.height_dev")]).any())

    def test_untouched_without_rel_columns(self):
        t = self.tracks()
        self.assertIs(track_inputs(t, [YAW, HEIGHT]), t)

    def test_predict_uses_the_shared_preparation(self):
        import inspect

        from src.core.pipeline import Pipeline
        src = inspect.getsource(Pipeline.predict)
        self.assertIn("track_inputs(", src)
        self.assertNotIn("late_rows(df, to_track_frame(feats)", src)


class TestOneEngagedDecision(unittest.TestCase):
    def test_boundary(self):
        self.assertTrue(is_engaged(3.8, 4))
        self.assertFalse(is_engaged(3.4, 4))
        self.assertFalse(is_engaged(np.nan, 4))

    def test_graph_matches_evaluation(self):
        rating = np.array([3.8, 3.4, 4.6])
        windows = [Window(0, 4), Window(2, 6), Window(4, 8)]
        rec = build_rating_graph(windows, np.tile([[1.0, 0.0]], (3, 1)), ["01", "02"], rating, {}, np.ones(3), 4, "median")
        graph = [r["engaged"] == "Y" for r in rec]
        m = rating_metrics(np.array([4.0, 3.0, 5.0]), rating, 4)
        pred_engaged = np.asarray(m["confusion_binary"]).sum(0)[1]       # column 1: predicted engaged
        self.assertEqual(graph, [True, False, True])
        self.assertEqual(pred_engaged, sum(graph))

    def test_four_group_collapse_scores(self):
        lv = rating_levels([[1], [2], [3], [4, 5]])                       # 1, 2.333, 3.667, 5
        m = rating_metrics(np.array([1.0, 2.333, 3.667, 5.0, 5.0]), np.array([1.2, 2.5, 3.5, 4.9, 3.0]), 4, lv)
        self.assertEqual(len(m["confusion"]), 4)
        self.assertGreater(m["macro_f1"], 0)


class TestJoinOncePerEntry(unittest.TestCase):
    def test_centres_under_half_a_millisecond_apart(self):
        entries = pd.DataFrame({"t": [10.0001, 10.0003], "sid": ["s1", "s1"], "labeler": ["labeler_01", "labeler_02"],
                                "rating": [3.0, 4.0]})
        feats = pd.DataFrame({"t_centre": [10.0001, 10.0003], "tid": [7, 7], TRACK_PREFIX + "x": [0.1, 0.1]})
        rows = join_entries(entries, feats, {7: "s1"})
        self.assertEqual(len(rows), 2)                                    # was 4: each entry joined twice
        self.assertEqual(sorted(rows["labeler"]), ["labeler_01", "labeler_02"])


if __name__ == "__main__":
    unittest.main()
