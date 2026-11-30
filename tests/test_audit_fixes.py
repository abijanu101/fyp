"""Fixes from the audit of 1 December 2026 not covered elsewhere: run identity, the label-row cache
key, the graph's unobserved windows, strict JSON, the gate registry, binary-search slicing, a shared
expert evaluated once, the classroom-curve score and the test report's partial status."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from src.core.types import Tracklet, Window


def scope_cfg(root: Path, out: Path) -> dict:
    from src.core.config import load_config
    cfg = load_config("configs/deliverable3.json")
    cfg["dataset"]["root"], cfg["output_dir"] = str(root), str(out)
    return cfg


class TestRunIdentity(unittest.TestCase):
    def manifest_with(self, drop: list[str]):
        import scripts.train_models as tm
        from scripts.run_pipeline import features_dir, session_stem
        from src.core.types import SessionKey

        with tempfile.TemporaryDirectory() as d:
            cfg = scope_cfg(Path(d) / "data", Path(d) / "out")
            fd = features_dir(cfg)
            fd.mkdir(parents=True)
            ds = cfg["dataset"]
            for g in ds["groups"]:
                for e in ds["experiments"]:
                    for c in ds["cameras"]:
                        stem = session_stem(SessionKey(g, e, c))
                        if stem not in drop:
                            (fd / f"{stem}.csv").write_text("t_start,t_end\n0,4\n")
            keys = [SessionKey(*p.stem.split("__")) for p in fd.glob("*.csv")]
            with mock.patch.object(tm.DipserIndex, "sessions", lambda self: keys):
                m = tm.data_manifest(cfg)
                try:
                    rid = tm.run_identity(cfg, partial=False)[0]
                except SystemExit:
                    rid = None
                rid_partial = tm.run_identity(cfg, partial=True)[0]
            return m, rid, rid_partial, tm.config_hash(cfg)

    def test_the_known_missing_cameras_still_count_as_complete(self):
        m, rid, _, h = self.manifest_with(["group_02__experiment_05__context_cam_02",
                                           "group_02__experiment_05__context_cam_03"])
        self.assertTrue(m["complete"])
        self.assertEqual(rid, h)                       # the full run keeps the config hash

    def test_a_partial_run_must_be_asked_for_and_gets_its_own_id(self):
        m, rid, rid_partial, h = self.manifest_with(["group_01__experiment_01__context_cam_01"])
        self.assertFalse(m["complete"])
        self.assertIsNone(rid)                         # refused without --partial
        self.assertNotEqual(rid_partial, h)
        self.assertIn("-partial-", rid_partial)


class TestRowCacheKey(unittest.TestCase):
    def test_changes_with_the_manual_boxes(self):
        from scripts.clustering.common import _rows_cache_key

        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "data"
            cfg = scope_cfg(root, Path(d) / "out")
            z = root / "DIPSEER" / "group_01" / "experiment_01" / "context_cam_01.zip"
            z.parent.mkdir(parents=True)
            z.write_bytes(b"")
            boxes = root / "abi_labels" / "group_01" / "experiment_01.json"
            boxes.parent.mkdir(parents=True)
            boxes.write_text(json.dumps({"context_cam_01": {"subject_01": [0, 0, 10, 10]}}))
            k1 = _rows_cache_key(cfg)
            boxes.write_text(json.dumps({"context_cam_01": {"subject_01": [0, 0, 12, 10]}}))
            self.assertNotEqual(k1, _rows_cache_key(cfg))


class TestGraphGaps(unittest.TestCase):
    def test_unobserved_windows_are_null_and_plot_as_gaps(self):
        from src.output.graph import build_rating_graph, coverage, write_graph_png

        windows = [Window(0, 4), Window(2, 6), Window(4, 8)]
        rec = build_rating_graph(windows, np.tile([[1.0, 0.0]], (3, 1)), ["01", "02"], np.array([3.0, 2.9, 4.2]),
                                 {"labeler_01": np.array([3.0, 2.9, 4.2])}, np.array([2, 0, 1]), 4, "per_labeler")
        self.assertEqual([r["observed"] for r in rec], [True, False, True])
        self.assertIsNone(rec[1]["rating"])
        self.assertIsNone(rec[1]["engaged"])
        self.assertIsNone(rec[1]["labeler_ratings"]["labeler_01"])
        self.assertEqual(rec[2]["engaged"], "Y")
        self.assertAlmostEqual(coverage(rec)["observed_share"], 2 / 3)
        with tempfile.TemporaryDirectory() as d:
            self.assertTrue(write_graph_png(rec, Path(d), 3).is_file())


class TestStrictJson(unittest.TestCase):
    def test_nan_round_trip(self):
        from src.core import jsonio

        text = jsonio.dumps({"a": float("nan"), "b": [1.0, np.float32(np.inf)], "c": np.int64(3)})
        self.assertNotIn("NaN", text)
        json.loads(text, parse_constant=lambda c: self.fail(f"non-standard token {c}"))
        back = jsonio.loads(text)
        self.assertTrue(np.isnan(back["a"]) and np.isnan(back["b"][1]))
        self.assertEqual(back["c"], 3)


class TestGates(unittest.TestCase):
    def test_every_gate_gives_probabilities(self):
        from src.spu import GATES

        self.assertNotIn("knn_regression", GATES._items)
        X = np.random.default_rng(0).normal(size=(40, 3))
        y = np.array(["01", "02"] * 20)
        for name in GATES._items:
            p = GATES.build(name, classes=["01", "02"], seed=0).fit(X, y).predict_proba(X)
            np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-6)


class TestSpeedups(unittest.TestCase):
    def test_slice_matches_the_mask(self):
        rng = np.random.default_rng(0)
        t = np.sort(rng.uniform(0, 100, 500))
        tr = Tracklet(1, t, np.zeros((500, 4)), np.ones(500), np.zeros((500, 2)), {"s": t * 2})
        for t0, t1 in ((0, 4), (10.5, 14.5), (99, 120), (-5, 0)):
            m = (t >= t0) & (t < t1)
            s = tr.slice(t0, t1)
            np.testing.assert_array_equal(s.t, t[m])
            np.testing.assert_array_equal(s.signals["s"], t[m] * 2)
        u = Tracklet(1, t[::-1].copy(), np.zeros((500, 4)), np.ones(500), np.zeros((500, 2)), {})
        np.testing.assert_array_equal(u.slice(10, 20).t, t[::-1][(t[::-1] >= 10) & (t[::-1] < 20)])

    def test_shared_expert_is_evaluated_once(self):
        from src.experts.mixture import ExpertMixture

        class Expert:
            calls = 0

            def fit(self, X, y):
                return self

            def predict_proba(self, X):
                Expert.calls += 1
                return np.full(len(X), 0.7)

        mix = ExpertMixture(["01", "02", "03"], lambda c: Expert(), scope="shared")
        P = mix.expert_probs(np.zeros((4, 2)))
        self.assertEqual(Expert.calls, 1)
        self.assertEqual(P.shape, (4, 3))
        np.testing.assert_allclose(P, 0.7)


class TestCurveScore(unittest.TestCase):
    def test_reference_aggregates_like_the_graph(self):
        from scripts.analysis.curve_score import class_reference, scores
        from src.labels.attention import AttentionTrack

        tr = lambda v: AttentionTrack(np.array([0.0]), np.array([v]))
        tracks = {("s/a", "labeler_01"): tr(2.0), ("s/b", "labeler_01"): tr(4.0),     # labeler 1: mean 3
                  ("s/a", "labeler_02"): tr(5.0),                                   # labeler 2: 5
                  ("s/a", "labeler_03"): tr(4.0),                                   # labeler 3: 4
                  ("s/a", "self_labeling"): tr(1.0)}
        ref = class_reference(tracks, {"s": ["s/a", "s/b"]}, np.array([1.0]), np.array(["s"]), False)
        self.assertEqual(ref[0], 4.0)                                              # median of 3, 5, 4
        self.assertEqual(class_reference(tracks, {"s": ["s/a", "s/b"]}, np.array([1.0]), np.array(["s"]), True)[0], 1.0)
        y = np.r_[np.full(10, 3.0), np.full(10, 4.0)]
        m = scores(y.copy(), y, np.repeat(["r1", "r2"], 10), np.repeat(["g1", "g2"], 10), 4)
        self.assertEqual(m["mae"], 0.0)
        self.assertEqual(m["engaged_agreement"], 1.0)


class TestReportStatus(unittest.TestCase):
    def test_partly_skipped_case_is_not_passed(self):
        from scripts.reporting import test_cases as tc

        with tempfile.TemporaryDirectory() as d:
            spec = [{"id": "TC-1", "component": "x", "file": "tests/test_x.py", "class": "T", "references": [],
                     "design_refs": "", "steps": [{"method": "a"}, {"method": "b"}]}]
            Path(d, "test_x.json").write_text(json.dumps(spec))
            with mock.patch.object(tc, "git_history", lambda f: []):
                c = tc.cases(Path(d), {"tests.test_x.T.a": "Passed", "tests.test_x.T.b": "Not Executed"})[0]
        self.assertEqual(c["status"], "Partially Executed")
        self.assertEqual(c["counts"], {"Passed": 1, "Failed": 0, "Not Executed": 1})


if __name__ == "__main__":
    unittest.main()
