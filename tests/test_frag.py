"""Tests for the frag pipeline (frag/). Run from the repository root:

    python -m unittest discover -s tests -t .
"""

import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from frag import seat_crops as sc


class ClockAndLabels(unittest.TestCase):
    def test_parse_clock_both_formats(self):
        self.assertAlmostEqual(sc.parse_clock("10_56_17_164720"), 10 * 3600 + 56 * 60 + 17.16472)
        self.assertAlmostEqual(sc.parse_clock("10:56:17:027710"), 10 * 3600 + 56 * 60 + 17.02771)
        self.assertAlmostEqual(sc.parse_clock("9:00:00:5"), 9 * 3600 + 0.5)
        with self.assertRaises(ValueError):
            sc.parse_clock("10-56-17")

    def test_track_drops_invalid_values(self):
        events = [
            {"datetime": "10:00:00:0", "attention": "3"},
            {"datetime": "10:00:01:0", "attention": "7"},    # out of range
            {"datetime": "10:00:02:0", "attention": ""},     # empty
            {"datetime": "10:00:03:0", "attention": "abc"},  # not a number
            {"datetime": "10:00:04:0", "attention": "3.5"},  # not an integer rating
            {"datetime": "10:00:05:0", "emotion": "1"},      # emotion only
            {"datetime": "10:00:06:0", "attention": 5},      # int, valid
        ]
        times, values = sc.attention_track(events)
        self.assertEqual(values.tolist(), [3.0, 5.0])
        self.assertEqual(len(times), 2)

    def test_tied_times_later_event_wins(self):
        events = [{"datetime": "10:00:00:0", "attention": "2"},
                  {"datetime": "10:00:00:0", "attention": "4"}]
        times, values = sc.attention_track(events)
        t = sc.parse_clock("10:00:00:0")
        self.assertEqual(sc.value_at(times, values, np.array([t]))[0], 4.0)

    def test_value_at_step_function(self):
        times, values = np.array([10.0, 20.0]), np.array([2.0, 4.0])
        got = sc.value_at(times, values, np.array([5.0, 10.0, 19.999, 20.0, 99.0]))
        self.assertTrue(np.isnan(got[0]))  # before the first rating
        self.assertEqual(got[1:].tolist(), [2.0, 2.0, 4.0, 4.0])
        self.assertTrue(np.isnan(sc.value_at(np.array([]), np.array([]), np.array([1.0]))[0]))

    def test_labeler_mean_excludes_self_and_unrated(self):
        labels = {
            "labeler_01": [{"datetime": "10:00:00:0", "attention": "2"}],
            "labeler_02": [{"datetime": "10:00:10:0", "attention": "4"}],
            "self_labeling": [{"datetime": "10:00:00:0", "attention": "5"}],
        }
        t0 = sc.parse_clock("10:00:00:0")
        mean, n = sc.labeler_mean(labels, np.array([t0 - 1, t0 + 1, t0 + 11]))
        self.assertTrue(np.isnan(mean[0]))
        self.assertEqual(n.tolist(), [0, 1, 2])
        self.assertEqual(mean[1], 2.0)
        self.assertEqual(mean[2], 3.0)

    def test_labeler_mean_only_self(self):
        mean, n = sc.labeler_mean({"self_labeling": [{"datetime": "10:00:00:0", "attention": "5"}]},
                                  np.array([sc.parse_clock("10:00:01:0")]))
        self.assertTrue(np.isnan(mean[0]))
        self.assertEqual(n[0], 0)


class FramesAndBoxes(unittest.TestCase):
    def test_one_frame_per_second_keeps_first_and_skips_gaps(self):
        frames = pd.DataFrame({"member": list("abcdef"),
                               "t": [100.0, 100.2, 100.9999, 101.0, 103.4, 103.8]})
        out = sc.one_frame_per_second(frames)
        self.assertEqual(out["time_sec"].tolist(), [0, 1, 3])
        self.assertEqual(out["member"].tolist(), ["a", "d", "e"])

    def test_one_frame_per_second_empty(self):
        out = sc.one_frame_per_second(pd.DataFrame(columns=["member", "t"]))
        self.assertTrue(out.empty)

    def test_clip_box_edges(self):
        self.assertEqual(sc.clip_box({"x": 0, "y": 10, "w": 50, "h": 40}, 100, 100), (0, 10, 50, 50))
        self.assertEqual(sc.clip_box({"x": 80, "y": 90, "w": 50, "h": 40}, 100, 100), None)  # 20x10 left
        self.assertEqual(sc.clip_box({"x": 60, "y": 50, "w": 60, "h": 60}, 100, 100), (60, 50, 100, 100))
        self.assertIsNone(sc.clip_box({"x": 200, "y": 0, "w": 50, "h": 50}, 100, 100))
        self.assertIsNone(sc.clip_box({"x": 0, "y": 0, "w": 0, "h": 50}, 100, 100))
        self.assertEqual(sc.clip_box({"x": 20, "y": 20, "w": 40, "h": 40}, 100, 100, margin=0.25),
                         (10, 10, 70, 70))

    def test_choose_cameras(self):
        boxes = {
            "cam_a": {"s1": {"x": 0, "y": 0, "w": 10, "h": 10}, "s2": {"x": 0, "y": 0, "w": 20, "h": 20}},
            "cam_b": {"s1": {"x": 0, "y": 0, "w": 20, "h": 20}, "s2": {"x": 0, "y": 0, "w": 20, "h": 20}},
            "cam_c": {"s3": {"x": 0, "y": 0, "w": 99, "h": 99}},  # not on disk
        }
        largest = sc.choose_cameras(boxes, ["cam_b", "cam_a"], "largest")
        self.assertEqual(largest, {"s1": ["cam_b"], "s2": ["cam_a"]})  # s2 tie -> lowest name
        everything = sc.choose_cameras(boxes, ["cam_a", "cam_b"], "all")
        self.assertEqual(everything, {"s1": ["cam_a", "cam_b"], "s2": ["cam_a", "cam_b"]})
        with self.assertRaises(ValueError):
            sc.choose_cameras(boxes, ["cam_a"], "best")


def _png(color, size=(200, 120)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def make_fake_dipser(root: Path) -> None:
    """Two groups, one experiment each, one camera, two boxed subjects (one unlabelled), 12 s."""
    for g, color in (("group_01", (255, 0, 0)), ("group_02", (0, 0, 255))):
        session = root / "DIPSEER" / g / "experiment_01"
        (session / "subjects").mkdir(parents=True)
        (root / "abi_labels" / g).mkdir(parents=True)
        boxes = {"context_cam_01": {"subject_01": {"x": 0, "y": 0, "w": 60, "h": 60},
                                    "subject_02": {"x": 100, "y": 20, "w": 80, "h": 120},
                                    "subject_03": {"x": 120, "y": 0, "w": 40, "h": 40}}}
        (root / "abi_labels" / g / "experiment_01.json").write_text(json.dumps(boxes))
        with zipfile.ZipFile(session / "context_cam_01.zip", "w") as zf:
            for s in range(12):
                for frac in ("000000", "500000"):
                    if s == 5:
                        continue  # a one-second gap
                    zf.writestr(f"images/10_00_{s:02d}_{frac}.png", _png(color))
            zf.writestr("images/notes.txt", "ignored")
        for subject, rating in (("subject_01", "2"), ("subject_02", "4")):
            with zipfile.ZipFile(session / "subjects" / f"{subject}.zip", "w") as zf:
                zf.writestr("labels/labeler_01.json", json.dumps([{"datetime": "10:00:00:0", "attention": rating}]))
                zf.writestr("labels/labeler_02.json", json.dumps([{"datetime": "10:00:03:0", "attention": "3"}]))
                zf.writestr("labels/self_labeling.json", json.dumps([{"datetime": "10:00:00:0", "attention": "5"}]))
        # subject_03 has a box but no subject ZIP


class EndToEnd(unittest.TestCase):
    def test_build_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            make_fake_dipser(tmp / "DIPSER")
            out = tmp / "Data"
            code = sc.main(["--dipser-root", str(tmp / "DIPSER"), "--output-dir", str(out),
                            "--groups", "group_01", "group_02", "--experiments", "experiment_01",
                            "--cameras", "context_cam_01", "--num-workers", "1"])
            self.assertEqual(code, 0)
            df = pd.read_parquet(out / "fyp_seat_crops.parquet")
            manifest = json.loads((out / "fyp_seat_crops_manifest.json").read_text())

            self.assertEqual(sorted(df["subject_id"].unique()),
                             ["group_01_subject_01", "group_01_subject_02",
                              "group_02_subject_01", "group_02_subject_02"])
            self.assertEqual(len(df), 4 * 11)  # 12 seconds minus the gap, per subject
            self.assertNotIn(5, df["time_sec"].unique())
            self.assertFalse(df.duplicated(["subject_experiment_id", "time_sec"]).any())
            reasons = [s["reason"] for s in manifest["skipped"]]
            self.assertIn("no subject ZIP (no labels)", reasons)

            s1 = df[df["subject_id"] == "group_01_subject_01"].set_index("time_sec")
            self.assertEqual(s1.loc[0, "attention"], 2.0)       # only labeler_01 has rated
            self.assertEqual(s1.loc[4, "attention"], 2.5)       # mean of 2 and 3, self excluded
            self.assertEqual(s1.loc[4, "n_labelers"], 2)

            s2 = df[df["subject_id"] == "group_02_subject_02"].iloc[0]
            with Image.open(s2["image_path"]) as crop:
                self.assertEqual(crop.size, (80, 100))           # clipped at the frame's bottom
                self.assertEqual(crop.getpixel((0, 0)), (0, 0, 255))

            # A rerun that reuses the crops gives the same rows.
            code = sc.main(["--dipser-root", str(tmp / "DIPSER"), "--output-dir", str(out),
                            "--groups", "group_01", "group_02", "--experiments", "experiment_01",
                            "--cameras", "context_cam_01", "--num-workers", "1", "--skip-existing"])
            self.assertEqual(code, 0)
            again = pd.read_parquet(out / "fyp_seat_crops.parquet")
            pd.testing.assert_frame_equal(df, again)

    def test_nothing_in_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            code = sc.main(["--dipser-root", tmp, "--output-dir", str(Path(tmp) / "out"),
                            "--num-workers", "1"])
            self.assertEqual(code, 1)


try:
    import torch
    from frag import visual_gru as vg
except ImportError:  # torch missing: skip the training tests
    vg = None


@unittest.skipIf(vg is None, "torch not installed")
class Training(unittest.TestCase):
    def frames(self):
        rows = []
        for g in ("group_01", "group_02", "group_03"):
            for s in range(4):
                sid = f"{g}_subject_{s:02d}"
                for t in range(15):
                    if t == 6 and s == 0:
                        continue  # a missing second
                    rows.append({"subject_experiment_id": f"{g}_experiment_01_subject_{s:02d}",
                                 "subject_id": sid, "group": g, "time_sec": t,
                                 "feature_row": len(rows),
                                 "attention": np.nan if t < 2 else 1.0 + (s % 5)})
        return pd.DataFrame(rows)

    def test_grid_and_sequences(self):
        grid = vg.per_second_grid(self.frames())
        gap = grid[(grid["subject_id"] == "group_01_subject_00") & (grid["time_sec"] == 6)].iloc[0]
        self.assertEqual(gap["feature_row"], -1)
        self.assertEqual(gap["missing_visual_input"], 1.0)
        seq = vg.build_sequences(grid)
        # 15 seconds, length 10 -> ends at 9..14, all with targets: 6 per subject, 12 subjects
        self.assertEqual(len(seq), 72)
        one = seq[(seq["subject_id"] == "group_01_subject_00") & (seq["time_sec"] == 9)].iloc[0]
        self.assertEqual(one["missing_flags"].tolist(), [0, 0, 0, 0, 0, 0, 1, 0, 0, 0])
        self.assertEqual(one["feature_rows"][6], -1)

    def test_sequences_skip_short_and_unlabelled(self):
        frames = self.frames()
        short = frames[frames["time_sec"] < 9]                    # 9 seconds: too short
        self.assertTrue(vg.build_sequences(vg.per_second_grid(short)).empty)
        unlabelled = frames.assign(attention=np.nan)
        self.assertTrue(vg.build_sequences(vg.per_second_grid(unlabelled)).empty)
        all_missing = frames.assign(feature_row=-1)
        self.assertTrue(vg.build_sequences(vg.per_second_grid(all_missing)).empty)

    def test_logo_folds(self):
        seq = vg.build_sequences(vg.per_second_grid(self.frames()))
        folds = vg.logo_folds(seq)
        self.assertEqual([f["fold"] for f in folds], ["group_01", "group_02", "group_03"])
        for fold in folds:
            vg.check_fold(fold)
            self.assertTrue(all(s.startswith(fold["fold"]) for s in fold["test"]))
            self.assertFalse(any(s.startswith(fold["fold"]) for s in fold["train"] | fold["val"]))
            self.assertEqual(len(fold["test"]), 4)
        bad = seq.copy()
        bad.loc[bad.index[0], "group"] = "group_02"
        with self.assertRaises(ValueError):
            vg.logo_folds(bad)

    def test_random_split(self):
        subjects = [f"s{i}" for i in range(20)]
        (fold,) = vg.random_subject_split(subjects)
        vg.check_fold(fold)
        self.assertEqual(fold["train"] | fold["val"] | fold["test"], set(subjects))
        self.assertEqual((len(fold["train"]), len(fold["val"]), len(fold["test"])), (14, 3, 3))
        with self.assertRaises(ValueError):
            vg.random_subject_split(["a", "b"])

    def test_bin_weights_from_train_only(self):
        train = pd.DataFrame({"target": [1.0, 1.0, 1.0, 4.0]})
        other = pd.DataFrame({"target": [5.0, 2.7]})
        tr, va, te, table = vg.add_attention_bin_weights(train, other, other)
        self.assertAlmostEqual(tr["sample_weight"].mean(), 1.0)
        self.assertGreater(tr.loc[3, "sample_weight"], tr.loc[0, "sample_weight"])
        self.assertAlmostEqual(va.loc[0, "sample_weight"], tr.loc[3, "sample_weight"])  # same bin (3.5, 5]
        self.assertFalse(va["sample_weight"].isna().any())  # bin unseen in train -> neutral weight
        self.assertEqual(int(table["train_count"].sum()), 4)

    def test_batch_zeroes_missing_frames(self):
        seq = vg.build_sequences(vg.per_second_grid(self.frames()))
        seq = seq.assign(sample_weight=1.0)
        features = torch.ones(200, 4)
        split = vg.SplitTensors(seq, "cpu")
        i = int(np.flatnonzero((seq["subject_id"] == "group_01_subject_00") & (seq["time_sec"] == 9))[0])
        x, flags, y, w = split.batch(features, torch.tensor([i]))
        self.assertEqual(x.shape, (1, 10, 4))
        self.assertEqual(x[0, 6].abs().sum().item(), 0.0)
        self.assertEqual(x[0, 5].sum().item(), 4.0)
        self.assertEqual(flags[0, 6].item(), 1.0)

    def test_train_run_tiny(self):
        seq = vg.build_sequences(vg.per_second_grid(self.frames()))
        fold = vg.logo_folds(seq)[0]
        parts = [seq[seq["subject_id"].isin(fold[k])] for k in ("train", "val", "test")]
        tr, va, te, _ = vg.add_attention_bin_weights(*parts)
        features = torch.randn(200, 8)
        with tempfile.TemporaryDirectory() as tmp:
            model, info = vg.train_run(vg.SplitTensors(tr, "cpu"), vg.SplitTensors(va, "cpu"), features,
                                       seed=1, model_path=Path(tmp) / "m.pt", device="cpu",
                                       epochs=2, patience=5, batch_size=8, log=lambda *_: None)
            self.assertTrue((Path(tmp) / "m.pt").is_file())
            self.assertIn(info["best_epoch"], (1, 2))
            pred = vg.predict(model, vg.SplitTensors(te, "cpu"), features, 8)
            self.assertEqual(len(pred), len(te))

    def test_qwk_rounded(self):
        self.assertAlmostEqual(vg.qwk_rounded(np.array([1, 2, 3, 4, 5.0]), np.array([1, 2, 3, 4, 5.0])), 1.0)
        self.assertTrue(np.isnan(vg.qwk_rounded(np.array([3.0, 3.0]), np.array([3.1, 2.9]))))


@unittest.skipIf(vg is None, "torch not installed")
class LossArms(unittest.TestCase):
    def test_unweighted_gives_every_sample_weight_one(self):
        train = pd.DataFrame({"target": [1.0, 1.0, 1.0, 4.0, 2.7]})
        other = pd.DataFrame({"target": [5.0, 2.7, 9.0]})
        tr, va, te, _ = vg.add_attention_bin_weights(train, other, other, alpha=vg.LOSS_ALPHA["unweighted"])
        for d in (tr, va, te):
            self.assertTrue(np.allclose(d["sample_weight"], 1.0))

    def test_run_arm_names(self):
        self.assertEqual(vg.run_arm("logo", "weighted"), "logo")  # earlier runs keep their folder
        self.assertEqual(vg.run_arm("logo", "unweighted"), "logo_unweighted")


from frag import compare as cmp


def write_arm(root: Path, name: str, preds: dict, train_means: dict, rows: pd.DataFrame) -> None:
    """A fake visual_gru results folder: predictions/<run>_seed<seed>_test.csv + split_description.csv."""
    d = root / name
    (d / "predictions").mkdir(parents=True)
    for seed, pred in preds.items():
        for fold, part in rows.assign(pred=pred).groupby("fold"):
            part.to_csv(d / "predictions" / f"visual_gru_{name}_{fold}_seed{seed}_test.csv", index=False)
    pd.DataFrame([{"fold": f, "split": "train", "target_mean": m} for f, m in train_means.items()]
                 ).to_csv(d / "split_description.csv", index=False)


class Compare(unittest.TestCase):
    def rows(self):
        rng = np.random.default_rng(0)
        out = []
        for fold in ("group_01", "group_02"):
            for s in range(6):
                for t in range(5):
                    out.append({"fold": fold, "subject_experiment_id": f"{fold}_e_s{s}", "time_sec": t,
                                "subject_id": f"{fold}_s{s}", "true": float(rng.integers(2, 5))})
        return pd.DataFrame(out)

    def test_paired_report(self):
        rows = self.rows()
        means = {"group_01": 3.0, "group_02": 3.0}
        perfect = rows["true"].to_numpy()
        constant = np.full(len(rows), 3.0)          # identical to the baseline
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_arm(root, "logo", {42: constant, 100: constant}, means, rows)
            write_arm(root, "logo_unweighted", {42: perfect, 100: perfect}, means, rows)
            table = cmp.compare_split(root, "logo", n_boot=200, seed=0).set_index("row")
        w, u = table.loc["weighted model"], table.loc["unweighted model"]
        self.assertAlmostEqual(w["d_mae"], 0.0)                     # same as the baseline
        self.assertAlmostEqual(w["d_mae_ci_low"], 0.0)
        self.assertAlmostEqual(w["d_mae_ci_high"], 0.0)
        self.assertAlmostEqual(u["mae_mean"], 0.0)
        self.assertAlmostEqual(u["r2_mean"], 1.0)
        base_mae = table.loc["train-mean baseline", "mae_mean"]
        self.assertAlmostEqual(base_mae, float(np.mean(np.abs(rows["true"] - 3.0))))
        diff = table.loc["unweighted - weighted"]
        self.assertAlmostEqual(diff["d_mae"], -base_mae)
        self.assertLessEqual(diff["d_mae_ci_low"], diff["d_mae"])
        self.assertGreaterEqual(diff["d_mae_ci_high"], diff["d_mae"])
        self.assertLess(diff["d_mae_ci_high"], 0)
        self.assertEqual(int(w["seeds"]), 2)

    def test_mismatched_rows_and_splits_are_refused(self):
        rows = self.rows()
        means = {"group_01": 3.0, "group_02": 3.0}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_arm(root, "logo", {42: np.full(len(rows), 3.0)}, means, rows)
            write_arm(root, "logo_unweighted", {42: np.full(len(rows) - 5, 3.0)}, means, rows.iloc[5:])
            with self.assertRaises(ValueError):
                cmp.compare_split(root, "logo", n_boot=10, seed=0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_arm(root, "logo", {42: np.full(len(rows), 3.0)}, means, rows)
            write_arm(root, "logo_unweighted", {42: np.full(len(rows), 3.0)}, {"group_01": 2.0, "group_02": 3.0}, rows)
            with self.assertRaises(ValueError):
                cmp.compare_split(root, "logo", n_boot=10, seed=0)

    def test_one_arm_only_and_none(self):
        rows = self.rows()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(cmp.compare_split(root, "logo", n_boot=10, seed=0))
            write_arm(root, "logo", {42: np.full(len(rows), 3.0)}, {"group_01": 3.0, "group_02": 3.0}, rows)
            table = cmp.compare_split(root, "logo", n_boot=10, seed=0)
            self.assertEqual(table["row"].tolist(), ["weighted model", "train-mean baseline"])


if __name__ == "__main__":
    unittest.main()
