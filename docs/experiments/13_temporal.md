# Temporal context, a subject split and a consensus target

*29 November 2026. Config [`13_temporal.json`](13_temporal.json): experiment 10's config, unchanged
(byte-identical to [`10_clustering.json`](10_clustering.json)). Script
`python -m scripts.clustering.temporal`, or `python -m scripts.clustering.followups --only temporal
[--device 0]` on the machine with the full data (a GPU is used if present); results in
`outputs/experiments/10_clustering_v2/temporal/temporal.json`. **Status: first run done (29
November); faults found by an audit (1 December) are fixed in the code and the experiment is to be
run again.** The design (§1–3) was fixed before the first run; §1–3 now describe the corrected
version, and §6 lists what changed. §4–5 report the first run and will be replaced.*

## 1. Why this experiment

Experiments 10–12 found the same ceiling with every input: about QWK 0.10 on the experts' labels
(experiments 11a–11b), against 0.138 between two experts. After experiment 12, two analyses on the full
data narrowed down where any signal is:
- **Within a session, not between students.** Experiment [10c](10c_within_between.md) found the features carry a little
  information within a session and none between students. Most of the experts' rating variation
  (about 85%) is change within one labeler's ratings of one student.
- **Clearer against the experts' consensus.** Re-scoring experiment 10's saved predictions ([10c](10c_within_between.md) §7), the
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
- inputs from after the rating (their sensor window looks 0.5 s ahead). This holds for the sequence
  arms (G1, G1s, R1); the reference's window inputs are offline (§2);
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
- **Normalised per student, from the past only:** each second's channels minus the student's own
  mean over their seconds so far, over their SD so far. The SD is floored at a quarter of the median,
  over the recording's students, of each one's SD so far, and values are clipped to ±5. This uses no
  labels, and nothing after the second. (The first run normalised over the whole session, so a later
  second could change an earlier input: §6.)
- **Missing values:** a second without the student is zeros (their mean) with visibility 0. A
  channel undefined in a second is also zero. The run reports the share of seconds with the student.

**A sequence per rating entry:** the 10 whole seconds that end at or before the entry's time, oldest
first. No frame after the entry is used, in the sequence or in its normalisation.

**The reference's inputs are offline.** R0 (and G2's base) use experiment 10's `base` inputs: 4 s
windows centred on the entry, so they reach about 2 s past it, normalised per track over the
session. Like the rest of the project, they are made for a recording that is already complete. The
comparisons with R0 therefore set a causal sequence against an offline reference.

**The rows:** the original recordings only, because the frame pass of the augmented copies is not
read. Every arm uses the same rows, so the reference is retrained on them too (as experiment 11
§5.4's P0).

## 3. Design

**Arms:**

| Arm | Model | Inputs |
|---|---|---|
| R0 | ridge per labeler | experiment 10's `base` window inputs (36 columns): the reference, as experiment 11b's P0 |
| R1 | ridge per labeler | the per-second inputs averaged over the same 10 s: G1's information without its order in time |
| G1 | GRU, one network for all labelers with the labeler as an input | the 10 s sequence |
| G1s | the same GRU | the same sequence, each entry's seconds in a fixed random order: G1 without order in time (added after the first run) |
| G2 | R0's fitted prediction, fixed, plus a gated correction from the GRU capped at ±0.5 | both |

- **The GRU:**
  - inputs projected to 32, hidden size 64, dropout 0.2;
  - Adam (learning rate 1e-3, weight decay 1e-4), batch 256, up to 40 epochs;
  - trained on the rating minus the labeler's mean, so that each labeler's level is not what it
    learns;
  - early stopping (patience 5) on the within-labeler Spearman of an inner validation set: a fifth of
    the training class sessions, chosen first, so the labeler means come from the other four fifths
    only. The epochs run and the best epoch are recorded separately;
  - the mean of three seeds.
- **G2** starts exactly at R0: the correction layer starts at zero and the gate nearly closed
  (bias −2), so it moves only as far as the sequence earns. For training and early stopping, R0 is
  refitted per seed without the inner validation sessions, so the base is out of sample on the rows
  where the correction is judged; the test rows use the fold's R0 itself. (In the first run G2
  learned its own new linear base; in the second its base was R0 fitted on the validation rows too:
  §6.)
- **Ridge strengths** come from the inner cross-validation of experiment [11b](11b_training_variants.md).

**Splits:**
- **group** (primary): leave one group out. The test students' class is never seen.
- **subject:** five folds over students (a student is a group and subject id, across activities), as
  Fragkiadakis et al. split. Classmates of the test students are in training.

**Scoring:**
- **Own rating:** experiment [11a](11a_cut_points.md)'s output and metrics. These are the cut points per labeler, QWK,
  macro-F1, balanced accuracy and per-class recall.
  - The cut points are fitted per fold: a fold's scores are cut at the shares of each labeler's
    ratings in that fold's training entries. Under the group split this is experiment 11a's rule.
    Under the subject split no held-out rating enters (in the first run the shares came from other
    classroom groups, which included held-out students of the same fold: §6).
  - As in experiment 11a, the cut ranks a fold's test scores together. It is a retrospective measure
    of how well the scores order the entries, not a rule fixed before the test scores are seen.
- **Consensus:** the mean of every expert's rating in force at the entry's time on the same student.
  It is rebuilt from the label archives, in two versions:
  - with all experts, like their target;
  - with the entry's own labeler left out, the fair version.
  Reported as Spearman pooled, within each student-activity, between student-activities and between
  persons (a person's mean over all their activities), plus MAE and RMSE against a constant at the
  consensus mean.

**Fixed before the run:**
- two primary comparisons on the experts' labels, group split:
  - QWK **G1 − R1**: does the order in time add to the same inputs?
  - QWK **G2 − R0**: does the sequence add to the reference?
  - each at 97.5% (Bonferroni for two);
- bootstrap over class sessions (1,000), paired on the same entries;
- everything else at 95%, as context:
  - G1 − R0 and R1 − R0;
  - G1 − G1s, what the order in time adds with the model held fixed (added after the first run);
  - the self-report;
  - the subject split;
  - R0 on the subject split against R0 on the group split;
  - the consensus scores.
- R0 should come close to experiment 11b's P0 (QWK 0.104): the pipeline check.

**Supported** means the interval is above 0. A gain the size of posture's (+0.005) would not be.

**What would change the plan.** If G1 or G2 is supported, the next step is item 4 of the
Fragkiadakis comparison: frozen image embeddings of the classroom-camera crops, normalised per
student, as a second sequence input. If neither is, the sequence route is closed as well.
(After the first run, a further condition was considered: that a supported arm also beat R0. That
condition was not fixed before the run; §5 says how it was used.)

## 4. Results of the first run

**To be replaced after the rerun.** These numbers come from the first run (commit `b26adca`), before
the fixes in §6. A second run (commit `b0e772d`) had the first five fixes but not the last (G2's
base), so it is superseded too; the next run has all of them. What they are still good for:
- R0 on the group split, and the pipeline check, are unaffected (same inputs, same cut points).
- R1, G1 and G2 change: the sequence inputs are now normalised from the past, and G2 starts from R0.
- Every decoded metric on the subject split (QWK, macro-F1, balanced accuracy) and the split's cost
  (+0.021) are withdrawn until rescored: their cut points used held-out students' ratings.
- "Between students" in §4.4–4.5 is between student-activities: a student in six activities counts
  six times. The person-level version comes with the rerun.

From `outputs/experiments/10_clustering_v2/temporal/temporal.json` (full data, GPU, 15 minutes;
settings as §3: 10 steps, 3 seeds, up to 40 epochs, patience 5, 1,000 bootstrap draws, 5 subject
folds).

### 4.1 Coverage and the pipeline check

- 44,378 original rows from 52 recordings; 21,519 expert entries and 2,463 self-report entries scored.
- The student is tracked in 90.6% of the seconds of an entry's sequence on average; no row has a
  sequence without any second of the student.
- The consensus is defined for every expert entry, with all experts and with the others only.
- **R0 reproduces experiment 11b's P0:** QWK 0.104 on the group split, against 0.104 there.

### 4.2 The experts, group split (primary)

| Arm | QWK | Macro-F1 | Balanced accuracy | QWK per labeler (01 / 02 / 03 / 04 / 05) |
|---|---|---|---|---|
| R0 reference | **0.104** | 0.285 | 0.286 | 0.100 / 0.279 / 0.097 / 0.029 / −0.171 |
| R1 per-second inputs, averaged | 0.045 | 0.268 | 0.268 | 0.075 / −0.038 / 0.024 / −0.102 / −0.005 |
| G1 GRU | 0.099 | 0.279 | 0.279 | 0.135 / 0.080 / 0.045 / 0.003 / 0.118 |
| G2 reference + gated GRU | 0.091 | 0.281 | 0.281 | 0.100 / 0.083 / 0.076 / 0.007 / 0.025 |

| Difference (QWK) | Value | Interval | Level | |
|---|---|---|---|---|
| **G1 − R1** | +0.053 | [+0.018, +0.085] | 97.5% | supported |
| **G2 − R0** | −0.014 | [−0.038, +0.009] | 97.5% | not supported |
| G1 − R0 | −0.004 | [−0.030, +0.019] | 95% | none |
| R1 − R0 | −0.057 | [−0.083, −0.027] | 95% | R1 worse |

Macro-F1 and balanced accuracy move the same way, by about a fifth as much (G1 − R1 +0.011, G2 − R0
−0.005). Every arm predicts each class in the same shares (the cut points per labeler set them).

How to read the supported comparison:
- G1 beats the averaged per-second inputs, but only ties the reference. The GRU gets back what
  averaging the 19 channels loses, and no more than the reference's window inputs already hold.
- It is not a clean test of order in time. R1 is a ridge per labeler; G1 is one non-linear network
  for all labelers. The model changes along with the order.
- The gate does not help: G2 is below R0 for labeler 02, the labeler the reference fits best
  (0.083 against 0.279), and level elsewhere.

### 4.3 The self-report (context, 95%)

| Arm | Group split QWK | Subject split QWK |
|---|---|---|
| R0 | −0.085 | −0.127 |
| R1 | −0.016 | −0.062 |
| G1 | **0.046** | **0.033** |
| G2 | −0.059 | −0.073 |

- G1 − R0 is +0.132 [+0.058, +0.206] on the group split and +0.161 [+0.110, +0.215] on the subject
  split; G1 − R1 +0.062 [+0.017, +0.112].
- G1 is the first arm in experiments 10–13 with a QWK above 0 on the self-report (experiment 12's
  best was −0.026). Most of the gain is the reference's backwards ranking removed, as in experiments
  10 and 12; 0.046 is still close to chance.

### 4.4 The subject split

| Experts | R0 | R1 | G1 | G2 |
|---|---|---|---|---|
| QWK, subject split | **0.125** | 0.037 | 0.085 | 0.116 |
| QWK, group split | 0.104 | 0.045 | 0.099 | 0.091 |

- **The split's cost:** R0 on the subject split minus R0 on the group split is +0.021 [+0.010,
  +0.032] for the experts, and −0.043 [−0.107, +0.029] for the self-report.
- **Where it comes from:** R0's Spearman between student-activities, against the consensus, is
  −0.166 on the group split and +0.200 on the subject split (no decoder involved). With classmates in training the model learns the
  class's level; it still learns nothing about the student.
- The sequence does not help on this split either: G1 − R0 −0.039 [−0.056, −0.023], G2 − R0 −0.010
  [−0.029, +0.008].

### 4.5 Against the experts' consensus

Spearman of each arm's score against the mean of the experts' ratings in force (all experts / the
entry's own labeler left out), and MAE against a constant at the consensus mean:

| Split | Arm | Within student-activity | Between student-activities | MAE (all) | Constant |
|---|---|---|---|---|---|
| group | R0 | 0.105 / 0.105 | −0.166 / −0.172 | 0.361 | 0.321 |
| group | R1 | 0.116 / 0.109 | −0.276 / −0.258 | 0.344 | 0.321 |
| group | G1 | **0.133** / 0.117 | −0.262 / −0.254 | 0.348 | 0.321 |
| group | G2 | 0.121 / 0.109 | −0.235 / −0.231 | 0.354 | 0.321 |
| subject | R0 | 0.143 / 0.121 | 0.200 / 0.143 | 0.323 | 0.321 |
| subject | G1 | **0.159** / 0.134 | 0.126 / 0.087 | 0.320 | 0.321 |
| subject | G2 | 0.155 / 0.128 | 0.016 / −0.043 | 0.327 | 0.321 |

- Within a student, R0 reproduces the 0.104 found when re-scoring experiment 10 (§1). G1 follows
  the consensus a little better (0.133 against 0.105, without an interval). Leaving the entry's own
  labeler out lowers it to 0.117.
- Between students every arm is negative on the group split.
- No arm beats the constant on MAE. On the subject split they tie (0.320–0.327 against 0.321), the
  same result as Fragkiadakis et al.'s code (MAE 0.341 against a constant's 0.344, §1).

### 4.6 Training

- **Early stopping often stops at once.** Of the GRU fits on the experts' group split, 2 of 9
  (fold × seed) stopped at epoch 6, the best validation score at epoch 1; on the subject split 7 of
  15 did.
- **The seeds disagree.** Within one fold the inner-validation Spearman ranges from −0.015 to 0.228
  (group_01). The mean of three seeds smooths this, but the signal the network finds is small next
  to its noise.
- **A metric to read with care.** G1's within-labeler Spearman on the raw scores is −0.033, while
  its QWK is positive for every labeler. The Spearman pools raw scores across folds, so each fold's
  level shift counts against it; the cut points are fitted per fold and remove the shift. QWK is
  the pre-registered metric.

## 5. Conclusion of the first run

*Provisional: to be revised after the rerun (§6).*

- **The sequence adds nothing over the reference.** G1 ties R0 (−0.004) and G2 is slightly below
  it (−0.014, not supported). The supported G1 − R1 (+0.053) only says the GRU recovers what
  averaging the per-second channels loses.
- **The ceiling is unchanged:** about QWK 0.10 on the experts' labels, the same as experiments
  10–12 with every input and model.
- **The self-report reaches chance, not signal:** G1 is at 0.046, the first arm above 0, mainly by
  not ranking backwards.
- **The subject split is easier for a reason that does not help:** +0.021 QWK from learning the
  class's level, with between-student rankings that flip from negative to positive. Published
  results on DIPSER with subject splits should be read with this in mind.
- **Against the consensus, the literature's result is reproduced:** a tie with a constant on MAE.
  The useful signal stays within a student, at a Spearman of 0.10–0.16.

**The plan.** §3 said that if G1 or G2 is supported, the next step is image embeddings of the
classroom-camera crops. By that rule, G1's support against R1 met the condition. Closing the route
anyway, because G1 does not beat the reference, was a decision made after seeing the result, not
part of the plan. It also rested on a comparison that does not isolate order in time (R1 and G1
differ in model as well), which is why the rerun adds G1s. The decision waits for the rerun.

## 6. Audit and fixes (1 December)

An audit of the code after the first run found these faults. Each is fixed in
`scripts/clustering/temporal.py` and `scripts/clustering/sequence_inputs.py`, with a test in
`tests/test_temporal.py`:

| Fault in the first run | Effect | Fix |
|---|---|---|
| The subject split's cut points took each labeler's class shares from other classroom groups, which held out students of the same fold | held-out ratings shaped the decoded classes of the subject split | cut points fitted per fold, on that fold's training entries; tested by changing every held-out rating and checking that no decoded class changes |
| The per-student normalisation of the sequence inputs used the whole session | a later second could change an earlier input; the sequence arms were not causal | mean, SD and floor from the past only; tested by altering every frame after a cutoff and checking that no earlier input changes |
| The GRU's labeler means were fitted before the inner validation set was chosen | the validation rows shaped the training target used to pick the epoch (not the test fold) | the validation set is chosen first; means from the other rows only |
| G2 learned a new linear base, not R0 | G2 − R0 measured a different model plus a correction, not a correction to R0 | G2's base is the fold's fitted R0 prediction; tested that it starts exactly there |
| "Between students" grouped by student-activity | the between-student figures counted a student once per activity | person-level and student-activity figures reported separately |
| Entry scores were not saved | rescoring needed a full rerun | every arm's entry scores saved next to `temporal.json` |
| Found after the second run (`b0e772d`): G2's base was R0 fitted on all training rows, the inner validation rows included | on the validation rows the base was in sample, so it looked far better there than on new data, early stopping rejected any correction at the first epoch, and G2 stayed within 0.01 of R0 | per seed, R0 is refitted without the inner validation sessions for G2's training and early stopping; the test rows use R0 itself; tested that the refit never sees the validation sessions or the test rows |

Also stated more precisely now: the reference's inputs reach about 2 s past the entry (§2), and
the cut points are a retrospective batch measure (§3). A shuffled-order GRU (G1s) is added to
separate order in time from the change of model.

## Appendix A: reproducing

```
python -m scripts.clustering.followups --only temporal [--device 0]   # or: python -m scripts.clustering.temporal
```

Needs experiment 10's label rows and track and feature caches, and the subject archives (for the
consensus). Options: `--steps`, `--seeds`, `--epochs`, `--patience`, `--device`, `--boot`,
`--subject-folds`, `--splits`, `--out`. Tests: `tests/test_temporal.py`.
