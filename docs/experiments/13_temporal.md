# Temporal context, a subject split and a consensus target

*29 November 2026. Config [`13_temporal.json`](13_temporal.json): experiment 10's config, unchanged
(byte-identical to [`10_clustering.json`](10_clustering.json)). Script
`python -m scripts.clustering.temporal`, or `python -m scripts.clustering.followups --only temporal
[--device 0]` on the machine with the full data (a GPU is used if present); results in
`outputs/experiments/10_clustering_v2/temporal/temporal.json`. **Status: designed, not yet run.**
§4 is to be filled from the run.*

## 1. Why this experiment

Experiments 10–12 found the same ceiling with every input: about QWK 0.10 on the experts' labels
(experiment 11), against 0.138 between two experts. After experiment 12, two analyses on the full
data narrowed down where any signal is:
- **Within a session, not between students.** Experiment 10 found the features carry a little
  information within a session and none between students. Most of the experts' rating variation
  (about 85%) is change within one labeler's ratings of one student.
- **Clearer against the experts' consensus.** Re-scoring experiment 10's saved predictions, the
  within-session Spearman roughly doubles when the target is the mean of every expert's rating in
  force (0.061 against each labeler's own rating, 0.104 against the consensus).

The closest published work on DIPSER (Fragkiadakis et al., arXiv 2026; docs/misc/benchmarks.md §3.3)
reads 10-second sequences with a recurrent network, splits by subject, and predicts the experts'
mean. This experiment takes the parts of that design that fit this project:
1. **a sequence model** over the seconds before each rating, to use how a student's behaviour changes
   rather than a window's averages;
2. **a gated correction** ("primary prediction, gated sensor correction"): a new input can only
   nudge the reference model, a safer way to add it after experiment 12's raw emotion made the output
   worse;
3. **a subject split** next to the group split, for comparability;
4. **the consensus target** for scoring, next to each labeler's own rating.

It does not take their face embeddings (experiment 12 found faces add nothing; their own model gained
R² 0.005 on new subjects), their smartwatch branch, their re-weighted loss (experiments 09 and 11),
or their fairness penalty.

It avoids four faults found in their code:
- inputs from after the rating (their sensor window looks 0.5 s ahead);
- one second's values taken from different frames (a per-column `first()`);
- missing features silently filled with zeros;
- different subject splits in different notebooks.

## 2. Inputs

**Per-second inputs** (`scripts/clustering/sequence_inputs.py`, cached per original recording in
`outputs/cache/sequence/`):
- **19 channels per frame of each tracked student:**
  - Kalman centre speed over the box diagonal;
  - the residual-flow total and its nine cells;
  - head pose: yaw, head height, face confidence, ear asymmetry;
  - the SCB behaviours: read, write, object, hand raising.
- **Per second:** the mean of each channel over that second's frames. Every channel comes from the
  same frames, which are binned whole.
- **A visibility input:** the share of the second's expected frames in which the student was
  tracked.
- **Normalised per student:** each channel minus the student's own mean over the session, over their
  SD. The SD is floored at a quarter of the recording's median SD over students, and values are
  clipped to ±5. This uses no labels.
- **Missing values:** a second without the student is zeros (their mean) with visibility 0. A
  channel undefined in a second is also zero. The run reports the share of seconds with the student.

**A sequence per rating entry:** the 10 whole seconds that end at or before the entry's time, oldest
first. No frame after the entry is used.

**The rows:** the original recordings only, because the frame pass of the augmented copies is not
read. Every arm uses the same rows, so the reference is retrained on them too (as experiment 11
§5.4's P0).

## 3. Design

**Arms:**

| Arm | Model | Inputs |
|---|---|---|
| R0 | ridge per labeler | experiment 10's `base` window inputs (36 columns): the reference, as experiment 11's P0 |
| R1 | ridge per labeler | the per-second inputs averaged over the same 10 s: G1's information without its order in time |
| G1 | GRU, one network for all labelers with the labeler as an input | the 10 s sequence |
| G2 | the `base` inputs through a linear model, plus a gated correction from the GRU capped at ±0.5 | both |

- **The GRU:**
  - inputs projected to 32, hidden size 64, dropout 0.2;
  - Adam (learning rate 1e-3, weight decay 1e-4), batch 256, up to 40 epochs;
  - trained on the rating minus the labeler's training mean, so that each labeler's level is not
    what it learns;
  - early stopping (patience 5) on the within-labeler Spearman of an inner validation set: a fifth of
    the training class sessions;
  - the mean of three seeds.
- **G2's gate** starts nearly closed (bias −2) and its correction layer at zero, so G2 begins as the
  linear reference and moves only as far as the sequence earns.
- **Ridge strengths** come from the inner cross-validation of experiment 11 §5.4.

**Splits:**
- **group** (primary): leave one group out. The test students' class is never seen.
- **subject:** five folds over students (a student is a group and subject id, across activities), as
  Fragkiadakis et al. split. Classmates of the test students are in training.

**Scoring:**
- **Own rating:** experiment 11's output and metrics. These are the cut points per labeler, QWK,
  macro-F1, balanced accuracy and per-class recall.
- **Consensus:** the mean of every expert's rating in force at the entry's time on the same student.
  It is rebuilt from the label archives, in two versions:
  - with all experts, like their target;
  - with the entry's own labeler left out, the fair version.
  Reported as Spearman pooled, within each student and between students, plus MAE and RMSE against a
  constant at the consensus mean.

**Fixed before the run:**
- two primary comparisons on the experts' labels, group split:
  - QWK **G1 − R1**: does the order in time add to the same inputs?
  - QWK **G2 − R0**: does the sequence add to the reference?
  - each at 97.5% (Bonferroni for two);
- bootstrap over class sessions (1,000), paired on the same entries;
- everything else at 95%, as context:
  - G1 − R0 and R1 − R0;
  - the self-report;
  - the subject split;
  - R0 on the subject split against R0 on the group split;
  - the consensus scores.
- R0 should come close to experiment 11's P0 (QWK 0.104): the pipeline check.

**Supported** means the interval is above 0. A gain the size of posture's (+0.005) would not be.

**What would change the plan.** If G1 or G2 is supported, the next step is item 4 of the
Fragkiadakis comparison: frozen image embeddings of the classroom-camera crops, normalised per
student, as a second sequence input. If neither is, the sequence route is closed as well.

## 4. Results

*To be filled from `temporal.json` after the run on the full data:*
- coverage (seconds with the student, consensus defined);
- every arm on both splits, for the experts and the self-report;
- the differences with their intervals;
- what the subject split changes;
- the consensus scores against their constants;
- the GRUs' epochs and validation scores.

## Appendix A: reproducing

```
python -m scripts.clustering.followups --only temporal [--device 0]   # or: python -m scripts.clustering.temporal
```

Needs experiment 10's label rows and track and feature caches, and the subject archives (for the
consensus). Options: `--steps`, `--seeds`, `--epochs`, `--patience`, `--device`, `--boot`,
`--subject-folds`, `--splits`, `--out`. Tests: `tests/test_temporal.py`.
