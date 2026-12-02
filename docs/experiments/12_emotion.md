# Facial emotion as inputs

*29 November 2026. Config [`12_emotion.json`](12_emotion.json): experiment 10's config, unchanged
(byte-identical to [`10_clustering.json`](10_clustering.json) and [`09_vfoa.json`](09_vfoa.json)).
Script `python -m scripts.clustering.emotion`, or `python -m scripts.clustering.followups --only
emotion` on the machine with the full data (CPU only); results in
`outputs/experiments/10_clustering_v2/emotion/emotion.json`. Run on the full data on 29 November
(4.9 minutes). Bold numbers in the tables are the ones the conclusions rest on.*

**Why this experiment.** Experiments 10 and 11 exhausted what the classroom cameras' body and motion inputs give:
- class-relative features, clustering, a within-session model, other output mappings, an ordinal
  model, a consensus target and body posture all tie or lose;
- the best 1–5 output is a QWK of about 0.10–0.11 on the experts' labels, against 0.138 between
  two experts (experiment [11b](11b_training_variants.md));
- on the self-report, every model is at or below chance.

Experiment 11 concluded that more needs information the features do not carry. Faces were kept out
until now. This experiment lifts that for one source: **does what a student's face shows add to the
ratings?** It matters most for the self-report, where a student rates their own state and the body
inputs found nothing.

---

## 1. The data

DIPSER gives, for every frame of each student's own desk camera, the seven emotion probabilities of
DeepFace: angry, disgust, fear, happy, sad, surprise, neutral. The downloader keeps them as
`subject_XX.zip/emotion.json`, on the same clock as the labels (the dataset paper puts the clocks
within 0.5 s of each other). DeepFace's demographic attributes are in the same metadata and are
**never read**. The face images themselves were not downloaded, so nothing else from the face is
available without a new download.

**From the dataset paper:**
- the desk cameras record at about 10 fps, at 640×480;
- clocks are synchronised from a central server, checked against forced brightness changes:
  under 0.5 s apart;
- the expert labelers were shown one frame per second; the paper does not say which cameras;
- the students made their self-ratings after each session, labelling the previous day's session;
- the paper does not say how DeepFace treats a frame without a face.

**What the run checks first, on the full data** (`data_checks` in `emotion.json`):
- **Frame spacing**, against the cameras' 10 fps.
- **The share of whole seconds without a frame,** per student. The design reads a missing frame
  as a face not found, and so uses `em.face`. This is supported if spacing within runs stays at
  about 0.1 s while the empty share varies between students; it is not if some students' cameras
  simply record fewer frames.
- **The dominant emotion's share of each student's frames.** DeepFace reads resting faces
  differently, so a student can come out 'sad' or 'angry' nearly all session. Large differences
  between students are what the normalised inputs (§2) are for.
- **How often the SD floor and the clip apply,** per column.

## 2. Design

**Inputs per label row.** As every other input, over the frames within half a window (2 s) either
side of the entry's time:

| Column | What it is |
|---|---|
| `em.angry` … `em.neutral` | the mean probability of each of the seven emotions (0–1) |
| `em.valence` | mean of happy minus (angry + disgust + fear + sad) |
| `em.entropy` | mean entropy of the seven, in bits: low = one clear expression, high = DeepFace unsure |
| `em.face` | share of the window's half-second bins with a face found: low = face turned away, down or covered |

- A window with no face keeps `em.face` = 0 and NaN elsewhere (median-imputed in the fit).
- A student without an emotion file has NaN in every column, `em.face` included: no camera is not
  the same as no face.
- **Normalised** (`.z`): each column minus the student's own mean over the session, over the
  student's SD, floored at a quarter of the median SD over students (as experiment [10b](10b_normalisation.md)'s
  TrackStandardiser), clipped to ±5. It removes each face's resting level, which experiment [10c](10c_within_between.md)
  suggests is where the noise is: between students the inputs carry nothing, within a session a
  little. It uses the whole session's frames but no labels. A deployed system would need a running
  baseline instead; experiment [10c](10c_within_between.md) §6 found a causal version costs nothing. The clip is needed
  because a column that is near 0 for most of a student's frames (disgust or surprise, say) has a
  tiny SD. Even floored, noise there becomes very large z-scores, which would dominate a linear
  model. The run reports how often the clip applies.
- Emotion is per student, not per camera, so a photometric copy of a camera has the same emotion and
  the augmented copies are kept, as in every model so far.

**Arms.** Each is a ridge per labeler, exactly experiment [11b](11b_training_variants.md)'s O0 pipeline: the strength chosen
by an inner cross-validation grouped by class session inside the training groups; group split;
experiment [11a](11a_cut_points.md)'s cut points per labeler and metrics.

| Arm | Inputs |
|---|---|
| E0 | experiment 10's `base` inputs (36 columns): the reference, identical to 11b's O0 |
| E1 | base + emotion, raw (10 columns) |
| E2 | base + emotion, normalised per student (10 columns) |
| E3 | emotion only, normalised: emotion's own signal, for context |

**Fixed before the run:**
- four primary comparisons, QWK E1 − E0 and E2 − E0, on the experts' labels and on the
  self-report, each at 98.75% (Bonferroni for four);
- the self-report is primary too. The students rated the previous day's session afterwards, most
  plausibly from their own images, so their face is a likely basis for their rating. The body inputs
  found nothing there;
- bootstrap over class sessions (1,000), paired on the same entries;
- E0 against experiment 10's saved `base` predictions as a pipeline check (95%; experiment 11b
  found O0 − `base` 0.000 [−0.005, +0.005]);
- E3 − E0 for context (95%);
- descriptive: each emotion column's Spearman with the rating (original rows, one value per entry),
  in two ways. Within each labeler, averaged over labelers, which mixes in differences between
  students. Within each student-labeler pair with at least 10 entries, averaged over pairs, which is
  change within a session only.

**Supported** means the interval is above 0. A gain the size of posture's (+0.005) would not be.

**Uncertain.** What the raters looked at. The dataset paper says the experts were shown one frame
per second, and that the students labelled the previous day's session, but not which cameras either
saw. If the desk-camera faces were among them, emotion is part of what they rated from, and a gain
would be expected. If not, a gain needs the face to carry the student's state on its own.

---

## 3. Results

### 3.1 The data checks

| Check | Median over students | Range |
|---|---|---|
| Frame spacing | 0.100 s | 0.093–0.112 s |
| Share of whole seconds without a frame | 7.7% | **0.7%–93.1%** |
| The dominant emotion's share of frames | 49% | **23%–98%** |

- **Coverage:** every one of the 313 students has an emotion file (100% of original rows). A face
  was found in 96.9% of the label windows; the mean face share per window is 0.79.
- **A missing frame is a face not found.** The spacing is 0.1 s for every student, the cameras'
  10 fps, while the share of empty seconds runs from under 1% to 93%. Fewer frames come from faces
  not found, not from slower cameras, so `em.face` measures what it was meant to.
- **DeepFace's level differs between faces, as expected:** a student's most common emotion takes
  between 23% and 98% of their frames.
- **The floor and the clip.**
  - The SD floor applies most to the near-zero columns: disgust for 26% of students, surprise for
    23%, happy for 16%; for every other column it is under 9%.
  - The clip touches at most 1.2% of values (disgust), and under 0.1% for most columns.

### 3.2 The experts' labels

21,519 entries scored by every arm.

| Arm | QWK | Macro-F1 | Balanced accuracy | Recall of 2 / 3 / 4 / 5 | MAE | Macro-MAE | Spearman (score) | Spearman within labeler |
|---|---|---|---|---|---|---|---|---|
| `base` (experiment 10) | +0.103 | 0.286 | 0.287 | 44% / 44% / 18% / 9% | 0.781 | 1.115 | +0.055 | +0.025 |
| E0 base | **+0.103** | 0.284 | 0.285 | 44% / 44% / 18% / 8% | 0.783 | 1.115 | +0.052 | +0.020 |
| E1 base + emotion, raw | **+0.089** | 0.284 | 0.285 | 44% / 44% / 17% / 9% | 0.787 | 1.130 | +0.044 | +0.026 |
| E2 base + emotion, normalised | **+0.099** | 0.285 | 0.286 | 44% / 44% / 18% / 9% | 0.784 | 1.117 | +0.050 | +0.033 |
| E3 emotion only, normalised | **+0.014** | 0.261 | 0.261 | 41% / 43% / 12% / 7% | 0.833 | 1.197 | −0.016 | −0.070 |
| *Human: another expert's rating in force (experiment 11a)* | **+0.138** | 0.351 | 0.350 | 44% / 60% / 27% / 9% | 0.682 | 1.041 | – | – |

| Comparison | QWK | Macro-F1 | Balanced accuracy | Macro-MAE | Verdict |
|---|---|---|---|---|---|
| E1 − E0 (98.75%) | **−0.013 [−0.023, −0.004]** | +0.001 [−0.007, +0.008] | +0.001 [−0.007, +0.009] | +0.015 [+0.000, +0.030] | worse |
| E2 − E0 (98.75%) | **−0.004 [−0.012, +0.005]** | +0.001 [−0.003, +0.006] | +0.001 [−0.004, +0.006] | +0.002 [−0.009, +0.013] | not supported |
| E3 − E0 (95%) | −0.088 [−0.119, −0.057] | −0.022 [−0.034, −0.010] | −0.023 [−0.035, −0.009] | +0.081 [+0.043, +0.112] | context |
| E0 − `base` (95%, check) | **−0.000 [−0.005, +0.005]** | −0.002 [−0.006, +0.001] | −0.002 [−0.006, +0.002] | −0.001 [−0.008, +0.006] | the same |

**QWK per labeler:**

| Arm | labeler_01 | labeler_02 | labeler_03 | labeler_04 | labeler_05 |
|---|---|---|---|---|---|
| `base` (experiment 10) | +0.099 | +0.281 | +0.098 | +0.024 | −0.171 |
| E0 base | +0.097 | +0.288 | +0.099 | +0.017 | −0.149 |
| E1 base + emotion, raw | +0.085 | +0.291 | +0.077 | +0.009 | −0.136 |
| E2 base + emotion, normalised | +0.094 | +0.273 | +0.094 | +0.007 | −0.109 |
| E3 emotion only, normalised | −0.007 | +0.109 | +0.016 | −0.042 | −0.013 |

- **The pipeline reproduces experiment 10:** E0 − `base` 0.000 [−0.005, +0.005], and E0 matches
  experiment 11b's O0 to the third decimal.
- **Raw emotion makes the output worse** (−0.013, the interval below 0). DeepFace's level is mostly
  the face, not the moment (§3.1), and between held-out students that level is noise to the model.
- **Normalised emotion changes nothing** (−0.004), and emotion alone is at chance (QWK 0.014). E2's
  Spearman within labeler (+0.033 against +0.020) is the only sign of anything, and it is too small
  to matter.

### 3.3 The self-report

2,463 entries scored by every arm.

| Arm | QWK | Macro-F1 | Balanced accuracy | Recall of 1 / 2 / 3 / 4 / 5 | MAE | Macro-MAE | Spearman (score) |
|---|---|---|---|---|---|---|---|
| `base` (experiment 10) | −0.079 | 0.194 | 0.194 | 3% / 34% / 44% / 11% / 6% | 0.986 | 1.490 | −0.130 |
| E0 base | **−0.087** | 0.191 | 0.191 | 3% / 34% / 44% / 12% / 4% | 0.991 | 1.487 | −0.136 |
| E1 base + emotion, raw | −0.054 | 0.200 | 0.200 | 3% / 36% / 43% / 12% / 6% | 0.969 | 1.492 | −0.094 |
| E2 base + emotion, normalised | **−0.026** | 0.208 | 0.208 | 3% / 38% / 44% / 12% / 7% | 0.946 | 1.521 | −0.083 |
| E3 emotion only, normalised | **+0.001** | 0.194 | 0.194 | 0% / 38% / 40% / 10% / 9% | 0.949 | 1.491 | −0.065 |
| *Human: another expert's rating in force (experiment 11a)* | **+0.197** | 0.310 | 0.310 | 0% / 43% / 70% / 27% / 16% | 0.690 | 1.102 | – |

| Comparison | QWK | Macro-F1 | Balanced accuracy | Verdict |
|---|---|---|---|---|
| E1 − E0 (98.75%) | +0.031 [−0.036, +0.092] | +0.008 [−0.011, +0.025] | +0.008 [−0.010, +0.025] | not supported |
| E2 − E0 (98.75%) | **+0.061 [+0.005, +0.113]** | +0.017 [−0.001, +0.035] | +0.017 [−0.001, +0.036] | supported, as a correction |
| E3 − E0 (95%) | +0.089 [+0.019, +0.160] | +0.003 [−0.020, +0.025] | +0.002 [−0.021, +0.025] | context |
| E0 − `base` (95%, check) | −0.008 [−0.026, +0.009] | −0.003 [−0.014, +0.005] | −0.003 [−0.015, +0.006] | the same |

- **The pre-registered E2 − E0 is supported** (+0.061, the interval above 0), but E2 is still below
  chance (QWK −0.026, Spearman −0.083).
- **It is a correction, not a gain.** Emotion alone gives exactly chance (QWK +0.001), so it carries
  no self-report signal of its own. The base inputs rank the self-report backwards (experiment 11a
  §3.2), and adding ten uninformative columns dilutes them toward zero. It is the same kind of
  result as experiment 10b's normalisation (from below chance to chance). Macro-F1 and balanced
  accuracy do not move significantly.

### 3.4 What each column says on its own

Spearman with the rating, one value per entry. "Within student" is change within a session only:
the mean over student-labeler pairs with at least 10 entries. The six strongest within students, for
each:

| Experts | Within labeler | Within student | Self-report | Within labeler | Within student |
|---|---|---|---|---|---|
| valence (normalised) | +0.019 | **+0.016** | sad (normalised) | −0.038 | **−0.040** |
| valence | +0.022 | +0.016 | valence (normalised) | +0.037 | +0.031 |
| happy | +0.016 | +0.015 | valence | +0.002 | +0.031 |
| surprise | +0.002 | +0.015 | happy | +0.034 | +0.031 |
| happy (normalised) | −0.010 | +0.015 | surprise | +0.071 | +0.029 |
| surprise (normalised) | +0.007 | +0.015 | surprise (normalised) | +0.041 | +0.028 |

- **No column moves with the rating by more than 0.04 within a session.** The directions are the
  expected ones (a happier face goes with a higher rating, a sadder one with a lower), most clearly
  in the self-report. But the effects are far smaller than what the experts share with each other
  (experiment 11a: Spearman 0.156 for the other experts' mean).
- **The face share does not matter within a session** (+0.005 for the experts, +0.023 for the
  self-report). Within labeler it is +0.032 for the experts: a difference between students that does
  not carry over to held-out students.
- **The chosen ridge strengths sit at both ends of the grid,** for E0 too: the inner
  cross-validation has no signal to tune on.

---

## 4. Conclusion

- **Facial emotion does not help the experts' ratings.** Raw, it makes the output worse (QWK −0.013
  [−0.023, −0.004]); normalised per student, it changes nothing (−0.004). Emotion alone is at chance
  (QWK 0.014).
- **On the self-report it corrects, not predicts.** The pre-registered E2 − E0 is supported (+0.061
  [+0.005, +0.113]), but only by pulling a backwards model toward chance (QWK −0.087 → −0.026). On
  its own, emotion gives exactly chance (+0.001).
- **Within a session, no emotion column relates to the ratings by more than 0.04.** DeepFace's
  emotion is mostly each face's resting level, and its changes do not follow what the experts or
  the students rated.
- **The ceiling stands:** experiments 11a–11b's QWK of about 0.10 on the experts' labels, against 0.138
  between experts. Body, motion, posture, head pose and now facial emotion all give about the same.
  What the raters respond to is not in any input we have.
- **Not run:** the other face metadata in DIPSER (desk-camera head pose, the MediaPipe face mesh),
  which the downloader did not keep; a non-linear model on the emotion inputs; other window lengths.

## Appendix A: reproducing

```
python -m scripts.clustering.followups --only emotion        # or: python -m scripts.clustering.emotion
```

Needs experiment 10's label rows and feature cache, the subject archives (with `emotion.json`) and,
for the pipeline check, `outputs/experiments/10_clustering_v2/ablation/ablation_predictions.csv.gz`.
Options: `--boot`, `--seed`, `--out`. Tests: `tests/test_emotion.py`.
