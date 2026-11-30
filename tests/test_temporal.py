"""Experiment 13's per-second inputs and models, with known answers."""

import unittest

import numpy as np
import pandas as pd

from scripts.clustering.sequence_inputs import CHANNELS, Z_CLIP, frame_channels, normalise, per_second, recording_table, sequences
from scripts.clustering.temporal import consensus_both, fit_seq, fold_entries, subject_folds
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
        sec = np.arange(10)
        a = np.column_stack([np.arange(10.0), np.full(10, np.nan)])
        b = np.column_stack([100 + 3 * np.arange(10.0), np.full(10, np.nan)])
        Z = normalise({1: (sec, a), 2: (sec, b)})
        np.testing.assert_allclose(Z[1][:, 0], Z[2][:, 0], atol=1e-9)     # level and scale removed
        self.assertTrue(np.all(Z[1][:, 1] == 0))                          # undefined -> the mean
        self.assertTrue(np.all(np.abs(Z[1]) <= Z_CLIP))
        self.assertEqual(Z[1][0, 0], 0.0)                                 # one second: no spread yet

    def test_normalise_uses_no_later_second(self):
        sec = np.arange(3)
        Z1 = normalise({1: (sec, np.array([[0.0], [2.0], [0.0]])), 2: (sec, np.array([[1.0], [1.5], [1.0]]))})
        Z2 = normalise({1: (sec, np.array([[0.0], [2.0], [100.0]])), 2: (sec, np.array([[1.0], [1.5], [1.0]]))})
        np.testing.assert_array_equal(Z1[1][:2], Z2[1][:2])
        np.testing.assert_array_equal(Z1[2][:2], Z2[2][:2])               # nor, before it, another student's floor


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

    def test_frames_after_a_cutoff_change_no_earlier_input(self):
        """End to end from tracklets: alter every frame at or after 15 s (and add a student who appears
        then); every input of an entry at or before 15 s stays identical."""
        t = np.arange(0, 30, 0.2)
        later = np.where(t >= 15, 1000.0 * np.sin(t), t)
        tab2 = recording_table([track(1, t, later), track(2, np.arange(20, 30, 0.2), 50 * np.arange(20, 30, 0.2)),
                                track(3, np.arange(16, 30, 0.2))], fps=5)
        for k, ts in ((1, [15.0, 12.3, 9.9]), (2, [15.0])):
            X1, c1 = sequences(self.tab, np.full(len(ts), k), np.array(ts), steps=10)
            X2, c2 = sequences(tab2, np.full(len(ts), k), np.array(ts), steps=10)
            np.testing.assert_array_equal(X1, X2)
            np.testing.assert_array_equal(c1, c2)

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

    def test_decoded_classes_never_use_held_out_ratings(self):
        """Subject folds span groups: the cut points of a fold come from the other folds' entries
        only, so changing every rating of a held-out fold leaves its decoded classes unchanged."""
        from scripts.analysis.imbalance_scoring import levels_of
        from scripts.analysis.imbalance_variants import cut

        rng = np.random.default_rng(0)
        n = 600
        r = pd.DataFrame({"entry_id": [f"e{i}" for i in range(n)], "labeler": "labeler_01",
                          "group": rng.choice(["g1", "g2", "g3"], n), "sid": rng.choice(list("abcdefgh"), n),
                          "aug": False, "rating": rng.choice([2.0, 3.0, 4.0, 5.0], n, p=[.4, .4, .15, .05])})
        r["cls"] = r["group"] + "/x"
        score = rng.normal(size=n)
        lv = levels_of("experts")

        def decode(rr):
            parts = [fold_entries(rr, te, score[te], name) for name, _, te in subject_folds(rr, 4)]
            e = pd.concat(parts, ignore_index=True).sort_values("entry_id").reset_index(drop=True)
            return e, cut(e, lv, "own")

        e1, c1 = decode(r)
        held = [te for _, _, te in subject_folds(r, 4)][0]
        r2 = r.copy()
        r2.loc[held, "rating"] = rng.permutation(np.where(r2.loc[held, "rating"] == 5.0, 2.0, 5.0))
        e2, c2 = decode(r2)
        ids = set(r.loc[held, "entry_id"])
        m = e1["entry_id"].isin(ids).to_numpy()
        np.testing.assert_array_equal(c1[m], c2[m])
        self.assertFalse(np.array_equal(c1[~m], c2[~m]))   # the other folds' cut points do use them (training)


class TestSequenceModel(unittest.TestCase):
    def data(self, seed=0):
        rng = np.random.default_rng(seed)
        n = 1200
        cls = np.repeat([f"g{i // 4}/{i % 4}" for i in range(12)], n // 12)
        X = rng.normal(size=(n, 10, 4)).astype(np.float32)
        y = np.clip(np.round(3 + X[:, -1, 0] + 0.5 * rng.normal(size=n)), 2, 5)
        r = pd.DataFrame({"entry_id": [f"e{i}" for i in range(n)], "rating": y, "labeler": "labeler_01",
                          "group": [c.split("/")[0] for c in cls], "cls": cls, "aug": False})
        return r, X, y

    def test_learns_the_last_step_and_never_sees_test_labels(self):
        r, X, y = self.data()
        test = (r["group"] == "g0").to_numpy()
        p, _ = fit_seq(r, X, y, ~test, test, None, [0], epochs=15, patience=15, device="cpu")
        self.assertGreater(np.corrcoef(p[test], X[test, -1, 0])[0, 1], 0.5)
        y2 = y.copy()
        y2[test] = np.random.default_rng(1).permutation(y2[test])
        p2, _ = fit_seq(r, X, y2, ~test, test, None, [0], epochs=15, patience=15, device="cpu")
        np.testing.assert_allclose(p[test], p2[test], rtol=1e-5, atol=1e-5)
        base = 3 + 0.1 * np.random.default_rng(2).normal(size=len(y))       # G2 too
        g1, _ = fit_seq(r, X, y, ~test, test, base, [0], epochs=5, patience=5, device="cpu")
        g2, _ = fit_seq(r, X, y2, ~test, test, base, [0], epochs=5, patience=5, device="cpu")
        np.testing.assert_allclose(g1[test], g2[test], rtol=1e-5, atol=1e-5)
        self.assertLessEqual(np.max(np.abs(g1[test] - base[test])), 0.5 + 1e-5)   # the correction is capped

    def test_g2_validates_against_a_base_fitted_without_the_validation_sessions(self):
        r, X, y = self.data()
        test = (r["group"] == "g0").to_numpy()
        seen = []

        def base_fit(mask):
            seen.append(mask.copy())
            return np.full(len(y), 3.0)

        base = np.full(len(y), 3.0)
        fit_seq(r, X, y, ~test, test, base, [0, 1], epochs=2, patience=2, device="cpu", base_fit=base_fit)
        self.assertEqual(len(seen), 2)                                    # once per seed
        cls = r["cls"].to_numpy()
        for m in seen:
            self.assertFalse((m & test).any())                            # never the test rows
            left_out = set(cls[~test]) - set(cls[m])
            self.assertTrue(left_out)                                     # the validation sessions are out
            self.assertTrue(set(cls[m]) <= set(cls[~test]))

    def test_gated_model_starts_at_r0(self):
        import torch

        from scripts.clustering.temporal import make_net
        net = make_net(4, 1, gated=True)
        x, lab, base = torch.randn(5, 10, 4), torch.ones(5, 1), torch.randn(5)
        torch.testing.assert_close(net(x, lab, base), base)               # starts exactly at the given base (R0)


if __name__ == "__main__":
    unittest.main()
