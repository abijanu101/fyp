# Facial emotion as inputs

*29 November 2026. Config [`12_emotion.json`](12_emotion.json): experiment 10's config, unchanged
(byte-identical to [`10_clustering.json`](10_clustering.json) and [`09_vfoa.json`](09_vfoa.json)).
Script `python -m scripts.clustering.emotion`, or `python -m scripts.clustering.followups --only
emotion` on the machine with the full data (CPU only; an estimate of 20–40 minutes); results in
`outputs/experiments/10_clustering_v2/emotion/emotion.json`. **Status: designed, not yet run.**
§4 is to be filled from the run.*

## 1. Why this experiment

Experiments 10 and 11 exhausted what the classroom cameras' body and motion inputs give:
- class-relative features, clustering, a within-session model, other output mappings, an ordinal
  model, a consensus target and body posture all tie or lose;
- the best 1–5 output is a QWK of about 0.10–0.11 on the experts' labels, against 0.138 between
  two experts (experiment 11 §5.4);
- on the self-report, every model is at or below chance.

Experiment 11 concluded that more needs information the features do not carry. Faces were kept out
until now. This experiment lifts that for one source: **does what a student's face shows add to the
ratings?** It matters most for the self-report, where a student rates their own state and the body
inputs found nothing.

## 2. The data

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
  between students are what the normalised inputs (§3) are for.
- **How often the SD floor and the clip apply,** per column.

## 3. Design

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
  student's SD, floored at a quarter of the median SD over students (as experiment 10's
  TrackStandardiser), clipped to ±5. It removes each face's resting level, which experiment 10
  suggests is where the noise is: between students the inputs carry nothing, within a session a
  little. It uses the whole session's frames but no labels. A deployed system would need a running
  baseline instead; experiment 10 Appendix D found a causal version costs nothing. The clip is needed
  because a column that is near 0 for most of a student's frames (disgust or surprise, say) has a
  tiny SD. Even floored, noise there becomes very large z-scores, which would dominate a linear
  model. The run reports how often the clip applies.
- Emotion is per student, not per camera, so a photometric copy of a camera has the same emotion and
  the augmented copies are kept, as in every model so far.

**Arms.** Each is a ridge per labeler, exactly experiment 11 §5.4's O0 pipeline: the strength chosen
by an inner cross-validation grouped by class session inside the training groups; group split;
experiment 11's cut points per labeler; experiment 11's metrics.

| Arm | Inputs |
|---|---|
| E0 | experiment 10's `base` inputs (36 columns): the reference, identical to §5.4's O0 |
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
- E0 against experiment 10's saved `base` predictions as a pipeline check (95%; experiment 11 §5.4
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

## 4. Results

*To be filled from `emotion.json` after the run on the full data:*
- coverage and the data checks of §2;
- every arm for the experts and the self-report, as in experiment 11 §5.4;
- the differences with their intervals;
- QWK per labeler;
- the strongest emotion columns.

## Appendix A: reproducing

```
python -m scripts.clustering.followups --only emotion        # or: python -m scripts.clustering.emotion
```

Needs experiment 10's label rows and feature cache, the subject archives (with `emotion.json`) and,
for the pipeline check, `outputs/experiments/10_clustering_v2/ablation/ablation_predictions.csv.gz`.
Options: `--boot`, `--seed`, `--out`. Tests: `tests/test_emotion.py`.
