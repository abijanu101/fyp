"""Experiment 13's per-second inputs and models, with known answers."""

import unittest

import numpy as np
import pandas as pd

from scripts.clustering.sequence_inputs import CHANNELS, Z_CLIP, frame_channels, normalise, per_second, recording_table, sequences
from scripts.clustering.temporal import consensus_both, fit_seq, subject_folds
from src.core.types import Tracklet
from src.labels.attention import AttentionTrack


def track(tid, t, sig_value=None):
    t = np.asarray(t, float)
    n = len(t)
    xyxy = np.tile([0.0, 0.0, 30.0, 40.0], (n, 1))                     # diagonal 50
    vel = np.tile([3.0, 4.0], (n, 1))                                   # speed 5 -> 0.1 of the diagonal
    sig = {"scb.write": np.asarray(sig_value if sig_value is not None else t, float)}
    return Tracklet(tid, t, xyxy, np.ones(n), vel, sig)


class TestPerSecond(unittest.TestCase):
    def test_channels_and_whole_frame_bins(self):
        V = frame_channels(np.array([0.1, 0.2]), np.tile([0.0, 0.0, 30.0, 40.0], (2, 1)),
                           np.tile([3.0, 4.0], (2, 1)), {"hp.yaw": np.array([np.nan, 0.4])})
        np.testing.assert_allclose(V[:, CHANNELS.index("kg.speed")], 0.1)
        self.assertTrue(np.isnan(V[0, CHANNELS.index("hp.yaw")]))
        sec, M, vis = per_second(np.array([10.0, 10.2, 10.4, 10.6, 11.1]), V[[0, 1, 1, 1, 0]], fps=5)
        np.testing.assert_array_equal(sec, [10, 11])
        self.assertAlmostEqual(M[0, CHANNELS.index("hp.yaw")], 0.4)            # defined in 3 of 4 frames
        self.assertTrue(np.isnan(M[1, CHANNELS.index("hp.yaw")]))
        np.testing.assert_allclose(vis, [4 / 5, 1 / 5])

    def test_normalise_per_student(self):
        a = np.column_stack([np.arange(10.0), np.full(10, np.nan)])
        b = np.column_stack([100 + 3 * np.arange(10.0), np.full(10, np.nan)])
        Z = normalise({1: a, 2: b})
        np.testing.assert_allclose(Z[1][:, 0], Z[2][:, 0], atol=1e-9)     # level and scale removed
        self.assertTrue(np.all(Z[1][:, 1] == 0))                          # undefined -> the mean
        self.assertTrue(np.all(np.abs(Z[1]) <= Z_CLIP))


class TestSequences(unittest.TestCase):
    def setUp(self):
        # student 1 everywhere from 0 to 30 s at 5 fps, with scb.write equal to the time
        self.tab = recording_table([track(1, np.arange(0, 30, 0.2)), track(2, np.arange(20, 30, 0.2))], fps=5)

    def test_causal_and_ordered(self):
        X, cov = sequences(self.tab, np.array([1]), np.array([15.7]), steps=10)
        j = CHANNELS.index("scb.write")
        # seconds 5..14 (the second 15 reaches past 15.7 and is left out), oldest first
        self.assertTrue(np.all(np.diff(X[0, :, j]) > 0))
        self.assertEqual(cov[0], 1.0)
        self.assertTrue(np.all(X[0, :, -1] == 1.0))
        # no frame after t: shifting t within the same second changes nothing
        X2, _ = sequences(self.tab, np.array([1]), np.array([15.0]), steps=10)
        np.testing.assert_array_equal(X[0], X2[0])

    def test_missing_seconds_are_zero_and_counted(self):
        X, cov = sequences(self.tab, np.array([2]), np.array([25.0]), steps=10)
        self.assertAlmostEqual(cov[0], 0.5)                               # seconds 20-24 of 15-24
        self.assertTrue(np.all(X[0, :5] == 0))
        self.assertTrue(np.all(X[0, 5:, -1] == 1.0))
        X, cov = sequences(self.tab, np.array([9]), np.array([25.0]), steps=10)   # unknown track
        self.assertEqual(cov[0], 0.0)


class TestSplitsAndTargets(unittest.TestCase):
    def test_subject_folds_hold_out_whole_students(self):
        r = pd.DataFrame({"group": ["g1"] * 6 + ["g2"] * 6, "sid": ["s1", "s2", "s3"] * 4,
                          "aug": [False] * 12})
        seen = []
        for _, tr, te in subject_folds(r, 3):
            person = (r["group"] + "/" + r["sid"])
            self.assertFalse(set(person[tr]) & set(person[te]))
            seen += list(person[te])
        self.assertEqual(sorted(set(seen)), sorted(set(r["group"] + "/" + r["sid"])))

    def test_consensus_both(self):
        tracks = {("s", "labeler_01"): AttentionTrack(np.array([0.0]), np.array([2.0])),
                  ("s", "labeler_02"): AttentionTrack(np.array([0.0]), np.array([4.0])),
                  ("s", "self_labeling"): AttentionTrack(np.array([0.0]), np.array([5.0]))}
        ent = pd.DataFrame({"entry_id": ["a", "b"], "sess": "s", "labeler": ["labeler_01", "self_labeling"], "t": [1.0, 1.0]})
        a, o = consensus_both(ent, tracks, "self_labeling")
        self.assertEqual(a, {"a": 3.0, "b": 3.0})
        self.assertEqual(o, {"a": 4.0, "b": 3.0})


class TestSequenceModel(unittest.TestCase):
    def data(self, seed=0):
        rng = np.random.default_rng(seed)
        n = 1200
        cls = np.repeat([f"g{i // 4}/{i % 4}" for i in range(12)], n // 12)
        X = rng.normal(size=(n, 10, 4)).astype(np.float32)
        y = np.clip(np.round(3 + X[:, -1, 0] + 0.5 * rng.normal(size=n)), 2, 5)
        r = pd.DataFrame({"entry_id": [f"e{i}" for i in range(n)], "rating": y, "labeler": "labeler_01",
                          "group": [c.split("/")[0] for c in cls], "cls": cls, "aug": False})
        return r, X, rng.normal(size=(n, 3)), y

    def test_learns_the_last_step_and_never_sees_test_labels(self):
        r, X, S, y = self.data()
        test = (r["group"] == "g0").to_numpy()
        p, _ = fit_seq(r, X, S, y, ~test, test, False, [0], epochs=15, patience=15, device="cpu")
        self.assertGreater(np.corrcoef(p[test], X[test, -1, 0])[0, 1], 0.5)
        y2 = y.copy()
        y2[test] = np.random.default_rng(1).permutation(y2[test])
        p2, _ = fit_seq(r, X, S, y2, ~test, test, False, [0], epochs=15, patience=15, device="cpu")
        np.testing.assert_allclose(p[test], p2[test], rtol=1e-5, atol=1e-5)

    def test_gated_model_starts_as_the_linear_base(self):
        import torch

        from scripts.clustering.temporal import make_net
        net = make_net(4, 1, 3, gated=True)
        x, lab, s = torch.randn(5, 10, 4), torch.ones(5, 1), torch.randn(5, 3)
        base = net.base(torch.cat([s, lab], 1)).squeeze(1)
        torch.testing.assert_close(net(x, lab, s), base)                  # correction layer starts at zero


if __name__ == "__main__":
    unittest.main()
