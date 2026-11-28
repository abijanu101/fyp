"""Experiment 12's emotion inputs, with known answers."""

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.clustering.emotion import (COLUMNS, EMOTIONS, Z_CLIP, data_checks, descriptive, emotion_columns, frame_signals, load_all,
                                        load_emotion, student_key, window_features)


def write_zip(path: Path, emotion: dict | None, extra: dict | None = None):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("labels/labeler_01.json", "[]")
        if emotion is not None:
            z.writestr("emotion.json", json.dumps(emotion))
        for k, v in (extra or {}).items():
            z.writestr(k, v)


def pct(**kw):
    """DeepFace-style percentages, unspecified emotions 0."""
    return {e: float(kw.get(e, 0.0)) for e in EMOTIONS}


class TestLoad(unittest.TestCase):
    def test_reads_sorts_normalises_and_drops_bad_frames(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "subject_01.zip"
            write_zip(p, {"10_00_01_500000": pct(happy=50, neutral=50),
                          "10_00_00_000000": pct(sad=100),
                          "10_00_02_000000": {**pct(neutral=100), "fear": None},     # a missing value
                          "bad_key": pct(neutral=100),
                          "10_00_03_000000": pct(angry=1, neutral=3)})                # sums to 4, not 100
            t, P = load_emotion(p, offset_s=2.0)
            np.testing.assert_allclose(t, [36002.0, 36003.5, 36005.0])
            np.testing.assert_allclose(P.sum(1), 1.0)
            self.assertEqual(P[0, EMOTIONS.index("sad")], 1.0)
            self.assertAlmostEqual(P[1, EMOTIONS.index("happy")], 0.5)
            self.assertAlmostEqual(P[2, EMOTIONS.index("neutral")], 0.75)

    def test_no_file_or_no_usable_frame(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a.zip", Path(d) / "b.zip"
            write_zip(a, None)
            write_zip(b, {"10_00_00_0": {e: None for e in EMOTIONS}})
            self.assertIsNone(load_emotion(a))
            self.assertIsNone(load_emotion(b))
            self.assertIsNone(load_emotion(Path(d) / "missing.zip"))


class TestSignals(unittest.TestCase):
    def test_valence_and_entropy(self):
        P = np.array([np.eye(7)[EMOTIONS.index("happy")], np.eye(7)[EMOTIONS.index("sad")], np.full(7, 1 / 7)])
        S = frame_signals(P)
        np.testing.assert_allclose(S[:, 7], [1.0, -1.0, (1 - 4) / 7])
        np.testing.assert_allclose(S[:, 8], [0.0, 0.0, np.log2(7)])

    def test_window_means_and_face_share(self):
        t = np.array([0.1, 0.2, 0.6, 1.1, 3.9, 10.0])
        S = np.arange(6, dtype=float)[:, None]
        W = window_features(t, S, np.array([2.0, 7.0]), 4.0)     # [0, 4] and [5, 9]
        self.assertAlmostEqual(W[0, 0], np.mean([0, 1, 2, 3, 4]))
        # bins of 0.5 s from 0: frames in bins 0, 0, 1, 2, 7 -> 4 of 8
        self.assertAlmostEqual(W[0, 1], 4 / 8)
        self.assertTrue(np.isnan(W[1, 0]))
        self.assertEqual(W[1, 1], 0.0)                            # no face: share 0, not NaN


class TestColumns(unittest.TestCase):
    def test_normalised_removes_the_students_level(self):
        rng = np.random.default_rng(0)
        t = np.arange(0, 300, 0.12)
        base = rng.dirichlet(np.ones(7), size=len(t))
        sad = np.eye(7)[EMOTIONS.index("sad")]
        # student b: the same changes over time, but DeepFace sees much more 'sad' in their face
        emo = {"g/e/a": (t, base), "g/e/b": (t, 0.5 * base + 0.5 * sad), "g/e/c": None}
        rows = pd.DataFrame({"student_key": ["g/e/a", "g/e/b", "g/e/c"] * 3, "t": np.repeat([50.0, 150.0, 250.0], 3)})
        raw, norm = emotion_columns(rows, emo, 4.0)
        a, b, c = (rows["student_key"] == k for k in ("g/e/a", "g/e/b", "g/e/c"))
        self.assertTrue(np.all(raw.loc[b, "trk.em.sad"].to_numpy() > raw.loc[a, "trk.em.sad"].to_numpy() + 0.3))
        np.testing.assert_allclose(norm.loc[a, "trk.em.sad.z"].to_numpy(), norm.loc[b, "trk.em.sad.z"].to_numpy(), atol=1e-9)
        self.assertTrue(raw.loc[c].isna().all().all() and norm.loc[c].isna().all().all())
        self.assertEqual(list(raw.columns), [f"trk.{x}" for x in COLUMNS])

    def test_normalised_is_clipped(self):
        t = np.arange(0, 300, 0.1)
        P = np.tile(np.eye(7)[EMOTIONS.index("neutral")], (len(t), 1))
        P[(t > 100) & (t < 101)] = np.eye(7)[EMOTIONS.index("disgust")]     # one second of disgust in a neutral face
        other = np.random.default_rng(1).dirichlet(np.ones(7), size=len(t))
        rows = pd.DataFrame({"student_key": ["a", "b"], "t": [100.5, 100.5]})
        raw, norm = emotion_columns(rows, {"a": (t, P), "b": (t, other)}, 4.0)
        self.assertGreater(raw.loc[0, "trk.em.disgust"], 0.2)
        self.assertEqual(norm.loc[0, "trk.em.disgust.z"], Z_CLIP)
        self.assertTrue(np.all(np.abs(norm.to_numpy()[np.isfinite(norm.to_numpy())]) <= Z_CLIP))

    def test_descriptive_within_student_removes_levels(self):
        # within each student the column rises with the rating; the student rated lower has the higher
        # level, so pooled over students the relation is weaker
        rng = np.random.default_rng(0)
        rows, x = [], []
        for s_, level, shift in (("s1", 10.0, 0.0), ("s2", 0.0, 2.0)):
            for i in range(30):
                rating = 2.0 + rng.integers(0, 2) + shift
                rows.append({"entry_id": f"{s_}/{i}", "labeler": "labeler_01", "sess": s_, "rating": rating, "aug": False})
                x.append(level + rating)
        r = pd.DataFrame(rows)
        d = descriptive(r, pd.DataFrame({"x": x}), np.ones(len(r), bool))
        self.assertAlmostEqual(d["x"]["within_student"], 1.0)
        self.assertLess(d["x"]["within_labeler"], 0.0)

    def test_load_all_maps_each_student_to_its_archive(self):
        with tempfile.TemporaryDirectory() as d:
            sub = Path(d) / "DIPSEER" / "group_01" / "experiment_03" / "subjects"
            sub.mkdir(parents=True)
            write_zip(sub / "subject_01.zip", {"10_00_00_000000": pct(happy=100)})
            write_zip(sub / "subject_02.zip", {"10_00_00_000000": pct(sad=100)})
            cfg = {"dataset": {"root": d, "groups": ["group_01"], "experiments": ["experiment_03"],
                               "cameras": ["context_cam_01"]}, "labels": {"offset_s": 0.0}}
            r = pd.DataFrame({"session": ["group_01/experiment_03/context_cam_01", "group_01/experiment_03/context_cam_02#aug1-x",
                                          "group_01/experiment_03/context_cam_01"],
                              "sid": ["subject_01", "subject_02", "subject_09"]})
            emo = load_all(cfg, r)
            self.assertEqual(emo["group_01/experiment_03/subject_01"][1][0, EMOTIONS.index("happy")], 1.0)
            self.assertEqual(emo["group_01/experiment_03/subject_02"][1][0, EMOTIONS.index("sad")], 1.0)
            self.assertIsNone(emo["group_01/experiment_03/subject_09"])         # no archive

    def test_data_checks(self):
        t = np.concatenate([np.arange(0, 10, 0.1), np.arange(20, 30, 0.1)])      # 10 fps, 10 s without a face
        P = np.tile(np.eye(7)[EMOTIONS.index("sad")], (len(t), 1))
        P[:50] = np.eye(7)[EMOTIONS.index("happy")]
        c = data_checks({"a": (t, P), "b": None}, 4.0)
        self.assertAlmostEqual(c["frame_spacing_s"]["median"], 0.1, places=6)
        self.assertAlmostEqual(c["share_of_seconds_without_frame"]["median"], 10 / 30, places=6)
        self.assertAlmostEqual(c["dominant_emotion_share"]["median"], 150 / 200)

    def test_student_key_is_camera_free(self):
        r = pd.DataFrame({"session": ["group_01/experiment_03/context_cam_01", "group_01/experiment_03/context_cam_02#aug1-x"],
                          "sid": ["subject_04", "subject_04"]})
        self.assertEqual(student_key(r).tolist(), ["group_01/experiment_03/subject_04"] * 2)


if __name__ == "__main__":
    unittest.main()
