# Per-student normalisation of the inputs

*25–27 November 2026. The same run as [10a](10a_clustering.md): config
[`10_clustering.json`](10_clustering.json) (experiment 09's, unchanged, hash `b1c2d485d3db`),
settings [`10_clustering_settings.json`](10_clustering_settings.json), experiment 09's tracks and
features, the rerun of 26–27 November (commit `086f28e`; results
`outputs/experiments/10_clustering_v2/`, ablation `b1c2d485d3db-ff78da54`). Every number is from the
rerun unless it says otherwise. Bold numbers in the tables are the ones the conclusions rest on.*

**Why this experiment.** From experiment 09 on, the models rank the held-out group's self-report in
the **wrong direction**: logistic regression on 09's inputs reaches Spearman −0.09 to −0.11 (09 §4.1),
and in experiment 10's run `base` is at −0.081 (fold mean) and −0.130 (pooled). What the models learn
about the self-report on two groups reverses on the third. A likely cause is that the raw inputs carry
who a student is (how they sit, how much they move in general, how near the camera they are) as much
as what they do at the moment, and those levels differ between groups in ways that do not carry over.

**Per-track normalisation** removes them: each student's columns are standardised against their own
track, so every input says how the student behaves **compared with their own usual**. The clustering
of [10a](10a_clustering.md) needs it as its input, and it can also be given to the model directly.
The question: **does it help either label set, and does it stop the self-report reversing?**

---

## 1. Design

**The normalisation** (experiment 10's `TrackStandardiser`): each per-student column minus the
student's mean over their track, over the student's SD over the track, with the SD floored at 0.25 of
the typical (median) student's SD, so a student who barely moves is not inflated. It uses the whole
recording and no labels. (A causal version, using only each student's past, is tested in
[10c](10c_within_between.md) §6 and loses nothing.)

**Arms**, in the same run, models and splits as [10a](10a_clustering.md) (logistic regression per
labeler; group split primary, activity split as context):

| Arm | Inputs |
|---|---|
| `base` | experiment 09's input (36 columns, raw): the reference |
| `normalised` | the same columns, normalised per track |
| `normalised+sync` | normalised columns plus the synchrony features (option 0, [10a](10a_clustering.md)) |
| `normalised+sync+agglomerative` | the same plus the agglomerative cluster features |

**Fixed before the run.** One of experiment 10's two primary tests: **`normalised` against `base` on
the self-report**, group split, pooled Spearman, cluster bootstrap over recordings (2,000 resamples),
at 98.75% (Bonferroni over the two primary tests; the other is in 10a). Everything else at 95%,
uncorrected.

**What is read:** as in 10a (ranking, spread, MAE; human ceiling and constants from 09).

---

## 2. Results

### 2.1 Group split

Every data cell is train / test (the same fold's model on its own training groups' original entries,
then on its held-out group), fold means over 3 folds. \* threshold (AUC: labels split at rating ≥ 3);
\*\* discretisation (prediction rounded to a whole rating, halves toward 3). `base` and the references
are repeated from 10a for comparison.

**Expert entries** (21,519 held-out)

| | Mean | Median | SD | Share predicted 3 | MAE | RMSE | AUC* | Spearman | Macro F1** | Accuracy** |
|---|---|---|---|---|---|---|---|---|---|---|
| `base` | 2.794 / 2.798 | 2.761 / 2.748 | 0.176 / 0.204 | 0.99 / 0.96 | 0.639 / 0.675 | 0.788 / 0.835 | 0.574 / 0.535 | 0.199 / **0.103** | 0.136 / 0.138 | 0.433 / 0.422 |
| `normalised` | 2.788 / 2.793 | 2.753 / 2.746 | 0.153 / 0.171 | 0.99 / 0.98 | 0.642 / 0.671 | 0.794 / 0.828 | 0.568 / 0.533 | 0.171 / **0.093** | 0.131 / 0.133 | 0.431 / 0.423 |
| `normalised+sync` | 2.792 / 2.797 | 2.760 / 2.754 | 0.168 / 0.190 | 0.98 / 0.97 | 0.637 / 0.671 | 0.789 / 0.830 | 0.575 / 0.531 | 0.191 / **0.090** | 0.139 / 0.136 | 0.434 / 0.422 |
| `normalised+sync+agglomerative` | 2.802 / 2.802 | 2.775 / 2.762 | 0.180 / 0.204 | 0.97 / 0.96 | 0.633 / 0.672 | 0.784 / 0.832 | 0.585 / 0.533 | 0.214 / 0.094 | 0.143 / 0.138 | 0.435 / 0.421 |
| Constant 3 | 3.000 / 3.000 | 3.000 / 3.000 | 0 / 0 | 1.00 / 1.00 | 0.618 / **0.619** | 0.841 / 0.839 | 0.500 / 0.500 | – | 0.120 / 0.119 | 0.426 / 0.423 |
| *Mean of experts* | | | | | 0.668 | 0.860 | 0.563 | **0.143** | 0.208 | 0.447 |

**Self-report entries** (2,463 held-out)

| | Mean | Median | SD | Share predicted 3 | MAE | RMSE | AUC* | Spearman | Macro F1** | Accuracy** |
|---|---|---|---|---|---|---|---|---|---|---|
| `base` | 2.870 / 2.883 | 2.861 / 2.875 | 0.091 / 0.090 | 1.00 / 1.00 | 0.691 / 0.712 | 0.890 / 0.920 | 0.549 / **0.461** | 0.120 / **−0.081** | 0.118 / 0.117 | 0.415 / 0.412 |
| `normalised` | 2.865 / 2.862 | 2.871 / 2.872 | 0.109 / 0.113 | 0.99 / 0.99 | 0.684 / 0.703 | 0.888 / 0.912 | 0.589 / **0.546** | 0.151 / **0.060** | 0.124 / 0.127 | 0.419 / 0.418 |
| `normalised+sync` | 2.873 / 2.871 | 2.878 / 2.875 | 0.150 / 0.151 | 0.98 / 0.98 | 0.679 / 0.705 | 0.880 / 0.911 | 0.608 / **0.548** | 0.201 / **0.079** | 0.130 / 0.129 | 0.422 / 0.417 |
| `normalised+sync+agglomerative` | 2.883 / 2.876 | 2.884 / 2.880 | 0.163 / 0.164 | 0.98 / 0.97 | 0.678 / 0.712 | 0.875 / 0.918 | 0.613 / 0.540 | 0.224 / 0.063 | 0.132 / 0.132 | 0.422 / 0.420 |
| Constant 3 | 3.000 / 3.000 | 3.000 / 3.000 | 0 / 0 | 1.00 / 1.00 | 0.666 / **0.668** | 0.908 / 0.908 | 0.500 / 0.500 | – | 0.117 / 0.117 | 0.413 / 0.412 |
| *Mean of experts* | | | | | 0.689 | 0.884 | **0.619** | **0.241** | 0.179 | 0.435 |

**Paired against `base`**, pooled Spearman over all held-out entries, cluster bootstrap over
recordings (primary 2 at 98.75%, the rest at 95%):

| Arm | Experts: difference [interval] | Self-report: difference [interval] |
|---|---|---|
| `normalised` | **−0.010 [−0.026, +0.008]** | **+0.115 [+0.053, +0.184]** (primary 2: **supported**) |
| `normalised+sync` | −0.007 [−0.022, +0.011] | **+0.147 [+0.089, +0.205]** |
| `normalised+sync+agglomerative` | −0.000 [−0.019, +0.018] | +0.128 [+0.063, +0.192] |

Pooled `base`: experts 0.055, self-report **−0.130**; pooled `normalised` on the self-report −0.015.
Against `sync` alone (10a), `normalised+sync` is the one arm clearly better on the self-report:
**+0.047 [+0.008, +0.089]**.

What it shows:

- **Primary 2 is supported, but it is a correction, not a gain.** `base` ranks the self-report in the
  wrong direction; normalising each student against their own track takes away whatever differs
  between groups and brings the ranking to **chance** (pooled −0.015, fold mean +0.060). Nothing ranks
  the self-report as well as the experts do (Spearman 0.21–0.24).
- **Normalisation plus synchrony is the best self-report input** (fold mean 0.079, pooled +0.147 over
  `base`), and the only combination clearly ahead of synchrony alone.
- **On the experts, normalisation costs about 0.01** (−0.010 pooled, 0.093 against 0.103 in fold
  means), within its interval. The raw levels that hurt the self-report carry a little of what the
  experts rate (they vary with where a student sits, and so do the experts' ratings a little:
  [10c](10c_within_between.md) §3).
- **It narrows the experts' predictions** (test SD 0.17 against 0.20, 98% at 3) and lowers MAE
  slightly (0.671 against 0.675). A constant 3 still has the lowest MAE on both label sets.

### 2.2 Activity split

Held-out, fold means (15 folds), and the pooled difference against `base` (95%). Full train / test
tables: Appendix A.

| Arm | Experts: Spearman | Experts: difference | Self-report: Spearman | Self-report: difference |
|---|---|---|---|---|
| `base` | 0.107 | – | **−0.046** | – |
| `normalised` | 0.108 | −0.008 [−0.029, +0.014] | **0.039** | **+0.105 [+0.039, +0.176]** |
| `normalised+sync` | 0.100 | −0.012 [−0.031, +0.009] | **0.067** | **+0.147 [+0.077, +0.219]** |
| `normalised+sync+agglomerative` | 0.109 | −0.001 [−0.021, +0.020] | 0.048 | +0.132 [+0.065, +0.201] |

The activity split repeats the group split: normalisation lifts the self-report from below chance to
chance (+0.105) and costs the experts about 0.01. Constant 3's MAE (0.615 and 0.669) again beats every
arm (0.648–0.650 and 0.700–0.717 over all of experiment 10's arms).

### 2.3 Against the first run, and what else points the same way

| Group split, fold-mean Spearman, difference against `base` | First run | Rerun |
|---|---|---|
| `normalised`, self-report | **+0.145** | **+0.142** |
| `normalised`, experts | −0.012 | −0.010 |

Normalisation's effect repeats almost exactly in the run with the fixed design.

Other results that agree with the explanation (raw inputs carry who a student is and where they sit,
which reverses across groups):
- **Head pose is the input that reverses.** In 10a's importance analysis, shuffling the raw head-pose
  columns *raises* the held-out group's self-report Spearman by **0.033** (the only clearly harmful
  group); with the students already seen (the activity split) it is neutral (−0.005).
- **Seat.** The raw-input model's predictions follow where a student sits (Spearman **−0.21** with a
  front seat, experts' models), the normalised model's far less (**−0.06**): [10c](10c_within_between.md)
  §3.
- **Within students** the normalised models track a student's own self-report changes (+0.053 for
  `normalised`, +0.065 for `normalised+sync`), where `base` goes the wrong way (−0.056):
  [10c](10c_within_between.md) §2.
- **Turned into 1–5 ratings** (experiment [11a](11a_cut_points.md)), the normalised arms are the only
  ones at or above chance on the self-report (QWK +0.044 and +0.051), and slightly lower on the
  experts (QWK 0.081–0.085 against 0.103).

---

## 3. Conclusion

- **Per-track normalisation fixes the self-report baseline, but doesn't make the self-report
  predictable.** The pre-registered test is supported (**+0.115 [+0.053, +0.184]**) and repeats from
  the first run (+0.145 → +0.142); it brings a backwards ranking to chance, not to prediction.
- **A self-report model should use normalised (or normalised + synchrony) inputs,** so that it at least
  does not reverse.
- **On the experts' labels it costs about 0.01,** within its interval: the raw levels carry a little of
  what the experts rate, partly where a student sits.
- **Why the self-report stays at chance even then,** and what is left within a student, is
  [10c](10c_within_between.md).

## Appendix A: full tables, activity split

Train / test, fold means (15 folds). `base` and the references as in 10a Appendix B.

**Expert entries**

| | Mean | Median | SD | Share predicted 3 | MAE | RMSE | AUC* | Spearman | Macro F1** | Accuracy** |
|---|---|---|---|---|---|---|---|---|---|---|
| `base` | 2.787 / 2.779 | 2.758 / 2.750 | 0.163 / 0.154 | 0.99 / 0.99 | 0.639 / 0.648 | 0.787 / 0.802 | 0.568 / 0.541 | 0.188 / 0.107 | 0.133 / 0.129 | 0.433 / 0.431 |
| `normalised` | 2.782 / 2.779 | 2.752 / 2.748 | 0.140 / 0.138 | 0.99 / 0.99 | 0.641 / 0.649 | 0.793 / 0.803 | 0.563 / 0.542 | 0.161 / 0.108 | 0.128 / 0.126 | 0.432 / 0.430 |
| `normalised+sync` | 2.785 / 2.783 | 2.759 / 2.756 | 0.157 / 0.155 | 0.98 / 0.98 | 0.638 / 0.650 | 0.788 / 0.805 | 0.570 / 0.539 | 0.182 / 0.100 | 0.135 / 0.129 | 0.435 / 0.431 |
| `normalised+sync+agglomerative` | 2.795 / 2.793 | 2.772 / 2.769 | 0.170 / 0.169 | 0.98 / 0.98 | 0.634 / 0.649 | 0.784 / 0.805 | 0.579 / 0.543 | 0.205 / 0.109 | 0.140 / 0.132 | 0.436 / 0.431 |
| Constant 3 | 3.000 / 3.000 | 3.000 / 3.000 | 0 / 0 | 1.00 / 1.00 | 0.617 / 0.615 | 0.840 / 0.836 | 0.500 / 0.500 | – | 0.120 / 0.120 | 0.428 / 0.428 |

**Self-report entries**

| | Mean | Median | SD | Share predicted 3 | MAE | RMSE | AUC* | Spearman | Macro F1** | Accuracy** |
|---|---|---|---|---|---|---|---|---|---|---|
| `base` | 2.869 / 2.866 | 2.861 / 2.862 | 0.092 / 0.088 | 1.00 / 1.00 | 0.693 / 0.709 | 0.891 / 0.912 | 0.546 / 0.483 | 0.109 / -0.046 | 0.118 / 0.117 | 0.414 / 0.410 |
| `normalised` | 2.865 / 2.871 | 2.870 / 2.876 | 0.111 / 0.109 | 0.99 / 0.99 | 0.684 / 0.700 | 0.888 / 0.905 | 0.590 / 0.533 | 0.151 / 0.039 | 0.124 / 0.120 | 0.418 / 0.413 |
| `normalised+sync` | 2.872 / 2.878 | 2.877 / 2.879 | 0.151 / 0.149 | 0.98 / 0.99 | 0.679 / 0.703 | 0.879 / 0.905 | 0.610 / 0.542 | 0.206 / 0.067 | 0.129 / 0.124 | 0.421 / 0.415 |
| `normalised+sync+agglomerative` | 2.881 / 2.891 | 2.883 / 2.893 | 0.163 / 0.163 | 0.98 / 0.98 | 0.678 / 0.707 | 0.875 / 0.910 | 0.617 / 0.531 | 0.229 / 0.048 | 0.131 / 0.124 | 0.422 / 0.413 |
| Constant 3 | 3.000 / 3.000 | 3.000 / 3.000 | 0 / 0 | 1.00 / 1.00 | 0.666 / 0.669 | 0.908 / 0.908 | 0.500 / 0.500 | – | 0.117 / 0.116 | 0.413 / 0.410 |

## Appendix B: reproducing

The arms are part of experiment 10's run ([10a](10a_clustering.md) Appendix A:
`python -m scripts.clustering.run_all`). The normalisation is `TrackStandardiser` in
`scripts/clustering/common.py`; its tests are in `tests/test_clustering_fixes.py`.
