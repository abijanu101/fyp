# frag: the Thesis visual GRU on our annotated DIPSER classroom cameras

This folder runs the **visual baseline** of Christoforos Fragkiadakis's MSc thesis
([cfragiadakis/Thesis](https://github.com/cfragiadakis/Thesis), MIT licence, see
`THESIS_LICENSE`) on our data. That baseline turns CLIP ViT-L/14 frame features into an attention
rating with a GRU.

The thesis used DIPSER's close-up per-student face images, which our download does not keep. Here
each student is cropped out of the **classroom (context) camera** frame instead, using our manual
seat boxes (`data/DIPSER/abi_labels`).

The thesis's sensor and fusion models are not included, because they need smartwatch data, which
this project does not use. No demographic attribute (age, gender, race) is read anywhere.

**These are not the thesis's results.** The input differs: seat crops about 110–230 px wide from a
classroom camera, not face close-ups. Call the results "visual GRU on classroom-camera seat crops".

## Run it (one command)

From the repository root, in PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File frag\run_frag.ps1 -Quick
```

`-Quick` is a short trial (one seed, 3 epochs) to check everything works end to end. Then run the
full version, 10 seeds per split:

```powershell
powershell -ExecutionPolicy Bypass -File frag\run_frag.ps1
```

The script:

1. Finds conda and the `fyp-local` environment, and creates it from `abi_local.yml` if it is
   missing.
2. Adds what frag needs: `ftfy`, `regex`, `pyarrow`, `tqdm` and OpenAI CLIP. CLIP is installed
   with `--no-deps`, so the pinned torch 2.9.0 is not touched. If CLIP's old `setup.py` fails on a
   new setuptools, the script retries with `setuptools<81`.
3. Checks the DIPSER data. If none is there and `.env` holds the FTP credentials, it downloads the
   data with `scripts/downloading/dipser.py`.
4. Runs the frag tests (`tests/test_frag.py`).
5. Crops the students (`frag/seat_crops.py`).
6. Extracts CLIP features (`frag/clip_features.py`). The first run downloads the free ViT-L/14
   weights once, about 900 MB, into `~/.cache/clip`.
7. Trains and evaluates the GRU with both splits and both loss arms (`frag/visual_gru.py`).
8. Compares the two loss arms with each other and with the train-mean baseline (`frag/compare.py`).

The crop and feature steps are skipped when their output is already there and current, so a rerun
resumes where it stopped.

Options:

| Option | What it does |
|---|---|
| `-Split logo` or `-Split random` | run only one split |
| `-Loss weighted` or `-Loss unweighted` | train only one loss arm |
| `-Workers 8` | number of worker processes |
| `-Force` | redo the crops and features |
| `-SetupOnly` | stop after the installs and tests |
| `-CondaExe <path>` | where conda is, if it is not on PATH |

The full log goes to `outputs/frag/logs/`.

## What it does

1. **`frag/seat_crops.py`** goes through every in-scope group, experiment and camera: groups 1–3,
   experiments 1–6 and cameras 1–3, the same as `configs/deliverable3.json`.
   - It reads the camera ZIP at one frame per second and crops each annotated student.
   - It writes `outputs/frag/data/fyp_seat_crops.parquet`, one row per crop.
   - **Camera:** each student uses the one camera where their box is largest
     (`--camera-mode largest`), so nobody appears as near-duplicate sequences.
   - **Target:** the mean over the non-self labelers of each labeler's last rating at or before the
     frame (the thesis's definition). Ratings outside 1–5 are ignored.
   - `fyp_seat_crops_manifest.json` lists counts, the target distribution and everything skipped,
     with the reason.
2. **`frag/clip_features.py`** is the thesis's CLIP extractor, with only its default paths changed.
3. **`frag/visual_gru.py`** is the thesis's `Visual Baseline.ipynb` as a script. The sequences,
   model, loss, optimiser, early stopping and 10 seeds are the same. It has two evaluation schemes:
   - `--split logo` (**headline**, as in the rest of the FYP): each group is the test set once.
     Validation subjects for early stopping come from the training groups only.
   - `--split random`: one random 70/15/15 subject split, for a rough comparison with the thesis.

   It also has **two loss arms**, both fixed before the full run, and both are reported:
   - `--loss weighted`: the thesis's MSE, with inverse-frequency weights per attention bin
     (alpha 0.5).
   - `--loss unweighted`: plain MSE.

   The arm was added after the quick trial: the weighting gave rare ratings up to 17.5× weight,
   which pulls predictions away from the mean, while MAE and RMSE are scored unweighted.

   Every difference from the notebook is listed in the module docstring. In short: no demographic
   split or fairness metrics; loss-weight bins over the full 1–5 scale; a crop with no CLIP feature
   counts as a missing frame; features held in memory.
4. **`frag/compare.py`** lines the two arms up row by row and reports each against the
   train-mean baseline, and the two against each other. Each difference comes with a 95% CI from
   resampling students. It does not pick a winner.

Nothing is chosen on test data. The split, the hyperparameters and the early-stopping rule are
fixed beforehand, and early stopping sees only validation subjects.

Each step can also be run on its own, from the repository root in `fyp-local`:

```powershell
python -m frag.seat_crops --num-workers 4 --skip-existing
python -m frag.clip_features --num-workers 4
python -m frag.visual_gru --split logo --loss weighted --quiet
python -m frag.visual_gru --split logo --loss unweighted --quiet
python -m frag.visual_gru --split random --loss weighted --quiet
python -m frag.visual_gru --split random --loss unweighted --quiet
python -m frag.compare
```

## Outputs

| Path | Contents | In git |
|---|---|---|
| `outputs/frag/data/fyp_seat_crops/…` | crops, `<group>/<experiment>/<camera>/<subject>/<frame>.png` (about 5–6 GB for the full scope) | no |
| `outputs/frag/data/fyp_seat_crops.parquet`, `…_manifest.json` | the dataset and its build report | no |
| `outputs/frag/data/clip_vitl14_features/` | CLIP features and index | no |
| `outputs/frag/models/<split>[_unweighted]/*.pt` | trained weights, one per fold and seed | no (`*.pt` is ignored repository-wide); about 1.6 MB each, so share them some other way if needed |
| `outputs/frag/results/comparison_<split>.csv` | **start here**: both arms and the baseline, with paired differences and their CIs | yes |
| `outputs/frag/results/<split>[_unweighted]/` | `seed_summary.csv` (headline: per-seed test MAE/RMSE/R², pooled over folds), `seed_results.csv`, `fold_seed_results.csv`, `reference_baselines.csv`, `subject_bootstrap_summary.csv`, `split_membership.csv`, `split_description.csv`, `train_bin_weights.csv`, `run_manifest.json` | yes |
| `outputs/frag/results/<split>[_unweighted]/predictions/`, `seed_ensemble_test_predictions.csv` | per-run test predictions | no (large, regenerable) |
| `outputs/frag/logs/` | run logs | no |

**Read the results against the train-mean baseline**: `comparison_<split>.csv` (or `reference_baselines.csv` for one arm). A model that
does not beat a constant prediction has learnt nothing usable.

`qwk_rounded`, the quadratic kappa after rounding to 1–5, is a diagnostic only. The FYP's own QWK is
computed on a different target (window labels per labeler), so the two are not comparable.

## Checks done before handing over

- **`tests/test_frag.py`** (20 tests) covers:
  - both clock formats
  - invalid and tied ratings, self-labels excluded, students not yet rated
  - one frame per second, with gaps and exact second boundaries
  - boxes at and beyond the frame edge
  - camera choice, including ties
  - an end-to-end build on a small synthetic DIPSER tree, including a rerun that reuses the crops
  - missing seconds, short or unlabelled sequences, and all-missing windows
  - no subject shared between train, validation and test
  - groups held out whole
  - loss weights learnt on train only
  - a tiny training run
- **Real-data smoke run** on the two recordings on the development PC (group 1 experiment 3 and
  group 2 experiment 1, camera 1): the crop build, then both splits of the training script. CLIP was
  not installed there, so training used random stand-in features. That checks only that the code
  runs; its numbers are meaningless and are not reported.
- **Not run before handing over:** CLIP extraction on real crops, `run_frag.ps1`'s install steps
  on a fresh machine, and the full-scope run.
