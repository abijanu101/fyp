# Other training: an ordinal model, a consensus target, body posture

*28–29 November 2026. Config [`11_class_imbalance.json`](11_class_imbalance.json): experiment 10's
config, unchanged (hash `b1c2d485d3db`). Run on the GPU machine with `python -m
scripts.clustering.followups` (steps `posture` and `training_variants`); results
`outputs/experiments/10_clustering_v2/training_variants/training_variants.json`. Bold numbers in the
tables are the ones the conclusions rest on.*

**Why this experiment.** Experiment [11a](11a_cut_points.md) found the best 1–5 output that
experiment 10's scores give: cut points per labeler, QWK about 0.10 on the experts' labels against
0.138 for another expert. No other way of reading the same scores did better. What is left is to
**train differently** or to **add information**. Three candidates, each tested against a reference
that differs from it in one thing only:

- **Ordinal:** the ratings are ordered classes, not numbers on a line; a model built for that might use
  the scale better than ridge regression.
- **Consensus:** each labeler's ratings are noisy; training one model on the mean of every expert's
  rating in force might learn the shared signal and weigh one labeler's noise less.
- **Posture:** body posture (lean, shoulders, hands at the head, crossed arms) is a new input, measured
  from the body keypoints the pose detector already gives.

---

## 1. Design

**Arms** (all with experiment 11a's output, cut points per labeler at the labeler's own shares, and its
scoring):

| Arm | Model | Inputs | Target | Rows |
|---|---|---|---|---|
| O0 | ridge, per labeler | `base` (36 columns) | the entry's own rating | originals + augmented copies |
| **O1** | **proportional-odds (cumulative-logit) model**, per labeler | `base` | the rating as ordered classes | as O0 |
| C0 | ridge, **one model for all experts** | `base` | the entry's own rating | as O0 |
| **C1** | ridge, one model for all experts | `base` | **the mean of every expert's rating in force** at the entry's time | as O0 |
| P0 | ridge, per labeler | `base` | the entry's own rating | **originals only** |
| **P1** | ridge, per labeler | `base` + **13 posture columns** | the entry's own rating | originals only |

- **O1:** one set of feature weights and a threshold per boundary between ratings; its score is the
  expected rating.
- **C1:** the consensus exists for 89.6% of rows (elsewhere no expert rating is in force). It is a
  **training target only**: every arm is scored on each entry's own rating.
- **P1's posture:** shoulder height in the box, shoulder tilt, lean, torso length, wrist height, a
  raised hand, a hand at the head, crossed arms, elbow spread, keypoint visibility and pose matching
  (window means, and SDs of shoulder and wrist height; 13 columns). From the COCO body keypoints only
  (shoulders, elbows, wrists, hips; the face keypoints are never used), lengths over shoulder width,
  so that distance to the camera does not scale them (the raw features do vary with it:
  [10c](10c_within_between.md) §3). Posture exists for the original recordings only, so P0 and P1 both
  train on originals; the other arms train on the augmented copies too, as every model so far.

**Common to all:** experiment 10's `base` inputs, median-imputed and standardised on the training rows;
group split; every model's strength chosen by an inner cross-validation grouped by class session,
inside the training groups only.

**Fixed before the run:**
- three primary comparisons on the experts' labels, QWK **O1 − O0**, **C1 − C0** and **P1 − P0**, each
  at 98.33% (Bonferroni for three);
- bootstrap over class sessions (1,000), paired on the same entries;
- **O0 against experiment 10's saved `base` predictions** as a check of the pipeline (95%).

**Posture coverage** (checked on the run's cache): all 52 original recordings; a pose matched to the
track in **100%** of tracked frames (the person detector is the pose model, so every track carries its
keypoints); both shoulders above the keypoint threshold, which every length needs, in **96.6%**.
Posture was measured, not missing, for nearly every row. The posture pass took 86.5 minutes on the GPU.

---

## 2. Results

### 2.1 The experts' labels (21,519 entries)

| Arm | QWK | Macro-F1 | Balanced accuracy | Recall of 2 / 3 / 4 / 5 | MAE | Macro-MAE | Spearman (score) | Spearman within labeler |
|---|---|---|---|---|---|---|---|---|
| `base` (experiment 10, 11a §3.1) | **+0.103** | 0.286 | 0.287 | 44% / 44% / 18% / 9% | 0.781 | 1.115 | +0.055 | +0.025 |
| O0 ridge, per labeler | **+0.103** | 0.284 | 0.285 | 44% / 44% / 18% / 8% | 0.783 | 1.115 | +0.052 | +0.020 |
| O1 ordinal, per labeler | +0.102 | 0.288 | 0.289 | 45% / 44% / 17% / 9% | 0.780 | 1.121 | +0.050 | +0.022 |
| C0 ridge, pooled, own rating | +0.099 | 0.281 | 0.282 | 44% / 44% / 15% / 9% | 0.786 | 1.125 | +0.039 | +0.009 |
| C1 ridge, pooled, consensus | **+0.064** | 0.280 | 0.281 | 43% / 45% / 15% / 10% | 0.801 | 1.163 | −0.009 | −0.029 |
| P0 ridge, per labeler, originals | +0.104 | 0.285 | 0.286 | 44% / 44% / 18% / 8% | 0.781 | 1.111 | +0.058 | +0.036 |
| P1 the same + posture | **+0.110** | 0.289 | 0.290 | 44% / 44% / 17% / 10% | 0.779 | 1.101 | +0.064 | **+0.044** |
| *Human: another expert's rating in force (11a §3.1)* | **+0.138** | 0.351 | 0.350 | 44% / 60% / 27% / 9% | 0.682 | 1.041 | – | – |

**The comparisons** (98.33% intervals for the three primary ones, 95% for the check):

| Comparison | QWK | Macro-F1 | Balanced accuracy | Macro-MAE | Verdict |
|---|---|---|---|---|---|
| O1 − O0 (ordinal) | **−0.002 [−0.012, +0.008]** | +0.004 [−0.002, +0.012] | +0.004 [−0.002, +0.012] | +0.007 [−0.006, +0.022] | not supported |
| C1 − C0 (consensus) | **−0.038 [−0.075, −0.010]** | −0.002 [−0.013, +0.007] | −0.001 [−0.012, +0.009] | +0.040 [−0.000, +0.091] | **worse** |
| P1 − P0 (posture) | **+0.005 [−0.009, +0.019]** | +0.004 [−0.001, +0.008] | +0.004 [−0.002, +0.009] | −0.009 [−0.024, +0.007] | not supported |
| O0 − `base` (check) | **−0.000 [−0.005, +0.005]** | −0.002 [−0.006, +0.001] | −0.002 [−0.006, +0.002] | −0.001 [−0.008, +0.006] | the same |

**QWK per labeler:**

| Arm | labeler_01 | labeler_02 | labeler_03 | labeler_04 | labeler_05 |
|---|---|---|---|---|---|
| `base` (experiment 10) | +0.099 | +0.281 | +0.098 | +0.024 | −0.171 |
| O0 ridge, per labeler | +0.097 | **+0.288** | +0.099 | +0.017 | −0.149 |
| O1 ordinal, per labeler | +0.082 | +0.281 | +0.115 | +0.029 | −0.158 |
| C0 ridge, pooled, own rating | +0.105 | **+0.050** | +0.096 | +0.013 | +0.044 |
| C1 ridge, pooled, consensus | **+0.052** | +0.042 | **+0.067** | +0.015 | +0.047 |
| P0 ridge, per labeler, originals | +0.100 | +0.279 | +0.097 | +0.029 | −0.171 |
| P1 the same + posture | +0.109 | +0.266 | +0.097 | +0.052 | −0.155 |

- **The pipeline reproduces experiment 10.** O0, a ridge per labeler trained afresh, scores the same as
  experiment 10's saved `base` predictions (QWK 0.103 both, difference 0.000 [−0.005, +0.005]), so the
  differences below come from the variants, not from the new code.
- **An ordinal model changes nothing** (−0.002). Treating the ratings as ordered classes cannot add
  signal that the inputs do not carry, and with cut points at the labeler's shares, only the order of
  the scores matters, which ridge already gives.
- **Training on the consensus is worse** (−0.038, the only clear result). Every arm is scored on each
  labeler's own ratings, and the consensus removes what is particular to each labeler, which is part of
  what is being predicted: the labelers differ in how they use the scale (11a §1.1) and in what they
  respond to ([10c](10c_within_between.md) §§3–4). Pooling alone already costs labeler_02
  (0.288 → 0.050, as in 11a §3.3); the consensus then costs labeler_01 and labeler_03 too.
- **Posture adds at most a sliver.** P1 is the best arm (QWK 0.110, Spearman within labeler 0.044
  against 0.036), but +0.005 [−0.009, +0.019] is not supported, and per labeler it gains on labeler_01
  and labeler_04 and loses on labeler_02. With posture measured for nearly every row, this is a negative
  result, not a coverage problem.

### 2.2 The self-report (2,463 entries)

The consensus is the experts', so only O and P apply.

| Arm | QWK | Macro-F1 | Balanced accuracy | MAE | Spearman (score) |
|---|---|---|---|---|---|
| `base` (experiment 10, 11a §3.2) | −0.079 | 0.194 | 0.194 | 0.986 | −0.130 |
| O0 ridge | **−0.087** | 0.191 | 0.191 | 0.991 | −0.136 |
| O1 ordinal | −0.069 | 0.196 | 0.196 | 0.977 | −0.128 |
| P0 ridge, originals | −0.085 | 0.179 | 0.179 | 0.999 | −0.125 |
| P1 the same + posture | **−0.051** | 0.191 | 0.191 | 0.972 | −0.100 |

| Comparison | QWK | Macro-F1 | Balanced accuracy |
|---|---|---|---|
| O1 − O0 | +0.018 [−0.029, +0.065] | +0.005 [−0.004, +0.013] | +0.005 [−0.004, +0.013] |
| P1 − P0 | **+0.033 [−0.006, +0.082]** | +0.012 [−0.001, +0.028] | +0.012 [−0.001, +0.029] |
| O0 − `base` (check) | −0.008 [−0.026, +0.009] | −0.003 [−0.014, +0.005] | −0.003 [−0.015, +0.006] |

- **The self-report stays below chance in every arm.** Posture moves it closest to zero (−0.051,
  +0.033 [−0.006, +0.082]), not significantly. The raw features rank the self-report slightly backwards,
  as in 11a §3.2, whatever the model ([10b](10b_normalisation.md) explains why).

---

## 3. Conclusion

- **An ordinal model ties ridge** (QWK −0.002): the order of the scores is all the cut points use, and
  the inputs set it.
- **Training on the experts' consensus is worse** (**−0.038 [−0.075, −0.010]**) when scored on each
  labeler's own ratings: the consensus removes what is particular to each labeler. (Scoring *against*
  the consensus is a different question: [10c](10c_within_between.md) §7 and experiment 13.)
- **Body posture adds at most a sliver** (QWK **0.110** against 0.104, +0.005 [−0.009, +0.019], not
  supported), with posture measured for 96.6% of tracked frames.
- **The ceiling with these inputs is a QWK of about 0.10–0.11, against 0.138 between experts.** More
  would need information the features do not carry; experiment [12](12_emotion.md) tries the face.

**Not run:** posture with per-student normalisation; posture on the augmented copies.

## Appendix A: reproducing

```
python -m scripts.clustering.followups --only posture training_variants --device 0
    # posture ~1.5 h on a GPU (cached, resumes per recording), then the training variants
```

Results: `outputs/experiments/10_clustering_v2/training_variants/training_variants.json`. Tests, with
known answers (the posture signals and that face keypoints are never used, the ordinal gradient
against a numerical one, that no held-out label reaches a fit, the consensus):
`tests/test_training_variants.py`.
