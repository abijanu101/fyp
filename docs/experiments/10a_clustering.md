# Class-relative features: synchrony and dynamic clustering

*25–27 November 2026. Config [`10_clustering.json`](10_clustering.json): experiment 09's
[`09_vfoa.json`](09_vfoa.json), unchanged (the same hash, `b1c2d485d3db`). Every setting of the
experiment's own steps (the screens, the choices between them, the candidates, the ablation) is in
[`10_clustering_settings.json`](10_clustering_settings.json), a record, not a config. Experiment 09's
tracks (`2a11240a2d42`) and features (`4c761244568f`), 52 recordings with 4 augmented copies each;
no new extraction. Design: guide 15 (§15.4 the options, §15.9 the screens). Two full runs: the first
(25–26 November, run report [`docs/run_reports/10_clustering.md`](../run_reports/10_clustering.md))
and the rerun with the fixed design (26–27 November, `python -m scripts.clustering.run_all`, commit
`086f28e`; results `outputs/experiments/10_clustering_v2/`, ablation `b1c2d485d3db-ff78da54`).
Every number is from the rerun unless it says otherwise.*

*Experiment 10 is reported in three parts. The same run tested per-student normalisation of the
inputs, reported in [10b](10b_normalisation.md); the analyses after the run, on where the signal
in the features is, are [10c](10c_within_between.md). This part is the class-relative features.*

**Why this experiment.** Experiment 09 added the head and found nothing that ranks: head direction
moved the experts' ranking by at most 0.01 and left the self-report at chance. Every input so far
describes a student on their own. But a rating is a judgement made while watching a whole class: a
student who writes while everyone else writes looks different from one who writes while everyone
else looks up. The classroom literature measures exactly this, as synchrony across the class (Raca,
Tormey and Dillenbourg, 2016; guide 15 §15.1). So this experiment describes each student **against
the class**, in two ways (guide 15 §15.4):

- **Synchrony (option 0):** how closely a student's signal follows the class's over the last 24 s
  (correlation, lag, how many classmates they move with), and how far their descriptors sit from the
  class's.
- **Clustering (options 1, 2 and 4):** group the students of each window, and describe each student
  by their group: the share of the class in it, whether they are alone, whether they are in the
  largest group, how far from its centre. Three families: threshold-based agglomerative clustering
  (Ward, threshold τ), HDBSCAN, and a prototype codebook fitted per training fold.

The question: **does describing a student relative to the class improve the ranking of either label
set over experiment 09's inputs?**

---

## 1. Design

### 1.1 Screens before any label is used

Six label-free screens choose the inputs by fixed rules, written before the run (`run_all.py`;
guide 15 §15.9). Nothing in them sees a rating.

| Screen | Question | Rule | Chosen |
|---|---|---|---|
| 1–3. `signal_screen` | which channels move together across the class, beyond a surrogate null | per-recording Wilcoxon test, BH over channels (`pass_sync`); repeated on the calmest third of windows by scene motion (camera check) | all 10 channels: `rf.total`, `scb.read`, `scb.write`, `scb.m0.obj`, `scb.hand_raising`, `kg.speed`, `hp.head_height`, `hp.ear_asym`, `hp.yaw`, `hp.face_conf` |
| 4. `event_check` | do students react together at the big moments of a recording | share above threshold at events against random times, per recording; camera-like events removed | (reported, no choice) |
| 5. `descriptor_subset` | which descriptors to cluster on | within-student share ≥ 0.3, redundancy < 0.9, Laplacian score, 10 kept | `trk.kg.events`, `trk.rf.mag_01`, `trk.scb.write`, `trk.scb.write.max`, `trk.rf.mag_21`, `trk.scb.m0.obj.max`, `trk.kg.energy`, `trk.rf.mag_22`, `trk.hp.yaw.std`, `trk.rf.mag_20` |
| 6. `stability` | which threshold τ gives groups that persist | the highest temporal ARI in excess of a null (windows ≥ 20 s apart), agglomerative, usable | τ-desc **2.0**, τ-sync **0.7** |

### 1.2 Candidates

`candidates` computes 151 features per student and window, on the windows centred on the rating
entries (the same rows the models train on, augmented copies included): per student
`trk.cluster.*`, per window `cluster.*` (repeated on its students). Synchrony uses a 24 s context
ending with the window, a lag of up to ±3 s, and pairs of students sharing at least half its frames.
Descriptors are standardised per track, with the SD floored at 0.25 of the typical student's, so a
student who barely moves is not inflated.

### 1.3 Arms

Fixed before the run: each is experiment 09's input (input 1 + head pose, context off; the `base`
arm, 36 columns) plus one family.

| Arm | Adds to `base` |
|---|---|
| `base` | nothing (09's input 2): the reference |
| `sync` | option 0: synchrony, lag, degree per channel; deviation in descriptor space |
| `agglomerative` | option 1: agglomerative cluster features, descriptor and synchrony space |
| `hdbscan` | option 2 |
| `prototype` | option 4: the codebook, fitted on each training fold |
| `sync+agglomerative`, `sync+hdbscan`, `sync+prototype` | option 0 and one clustering family |
| `window` | the per-window `cluster.*` features only, centred per recording |

The run also had three arms with per-student normalised inputs (`normalised`, `normalised+sync`,
`normalised+sync+agglomerative`); they are reported in [10b](10b_normalisation.md).

### 1.4 Models and scoring

As in 06–09: logistic regression, one model per labeler, soft targets, with the shared expert. Two
splits:
- **group** (primary): leave one group out, 3 folds;
- **activity:** train on 4 of the 6 activities, test on the other 2, all 15 pairs (the activity is
  given to the model as an oracle). The same students are in training and test, so this tests new
  activities, not new students.

Augmented copies are used for training only. Every number is on held-out entries.

**What is read.** Ranking: Spearman and AUC (engaged = rating ≥ 3), fold means as in 06–09, and the
paired pooled Spearman difference against `base`. Spread, as in 09: the predictions' SD over the
labels' SD, and the share of predictions that round to 3 (halves toward 3), fold means
(`src/evaluation/metrics.py` `spread_metrics`). Calibration: MAE. The human ceiling and the constant
baselines are 09's (same config).

**Fixed before the run.** Two primary tests on the group split, paired against `base` on the same
entries:
1. **`sync+agglomerative` on the experts' labels** (this part);
2. `normalised` on the self-report ([10b](10b_normalisation.md)).

The difference in pooled Spearman is tested with a cluster bootstrap over recordings (2,000
resamples), at 98.75% (Bonferroni over the two tests). Every other comparison is exploratory, at 95%,
and not corrected.

---

## 2. Results

### 2.1 The screens: students do move together

**Synchrony** (screens 1–3), per channel: the excess of the real class correlation over the
surrogate null, the share of recordings where it is positive, and the same excess on the calmest
third of windows.

| Channel | Excess | Recordings positive | Excess, calm windows | ρ with camera motion |
|---|---|---|---|---|
| `rf.total` | **0.145** | **52 / 52** | **0.133** | 0.046 |
| `scb.read` | 0.060 | 52 / 52 | 0.059 | −0.055 |
| `scb.write` | 0.058 | 52 / 52 | 0.059 | −0.073 |
| `scb.m0.obj` | 0.057 | 52 / 52 | 0.056 | −0.052 |
| `scb.hand_raising` | 0.052 | 52 / 52 | 0.052 | −0.029 |
| `kg.speed` | 0.033 | 52 / 52 | 0.027 | **0.121** |
| `hp.head_height` | 0.013 | 49 / 52 | 0.012 | 0.053 |
| `hp.ear_asym` | 0.012 | 48 / 52 | 0.013 | 0.034 |
| `hp.yaw` | **0.011** | **44 / 52** | 0.013 | 0.015 |
| `hp.face_conf` | 0.010 | 49 / 52 | 0.011 | 0.011 |

Every channel passes (q ≈ 0 over recordings), in the calm windows too, and none tracks camera motion
(|ρ| ≤ 0.12). Optical flow is the most synchronous, then behaviour; head pose is weak (0.01) but
consistent. (The first run passed 7 channels, failing three of the four head-pose ones, with a sign
test over pooled windows; the rerun tests recordings, the unit that is independent.)

**Event reactions** (screen 4): at the biggest moments of a recording, the share of students above
threshold against random times.

| Channel | Ratio, all events | Camera-like events | Ratio without them | p | q |
|---|---|---|---|---|---|
| `rf.total` | **1.60** | **78%** | **1.20** | 0.047 | 0.139 |
| `scb.m0.obj` | 1.21 | 56% | **1.18** | 0.011 | **0.087** |
| `scb.hand_raising` | 1.18 | 51% | 1.11 | 0.017 | 0.087 |
| `scb.read` | 1.19 | 54% | 1.10 | 0.056 | 0.139 |
| `scb.write` | 1.25 | 53% | 1.08 | 0.199 | 0.397 |
| `kg.speed` | 1.26 | 61% | 1.04 | 0.486 | 0.694 |
| head pose (4 channels) | 1.08–1.15 | 52–58% | 0.97–1.04 | 0.26–0.86 | 0.44–0.86 |

Every channel reacts when all events are counted, but more than half of the events look like camera
movement. Without them, behaviour and flow keep a reaction of 1.1–1.2, and none survives the
correction (every q ≥ 0.087). Head pose shows no reaction.

**Stability** (screen 6), agglomerative clustering on the descriptor subset:

| τ-desc | 0.4 | 0.6 | 0.8 | 1.0 | 1.5 | **2.0** | 3.0 |
|---|---|---|---|---|---|---|---|
| Temporal ARI | 0.230 | 0.219 | 0.246 | 0.264 | 0.308 | **0.382** | 0.595 |
| Null ARI | 0.058 | 0.007 | 0.006 | 0.005 | 0.007 | **0.049** | 0.348 |
| Excess | 0.172 | 0.211 | 0.240 | 0.259 | 0.301 | **0.332** | 0.247 |
| Clusters per student | 0.84 | 0.66 | 0.52 | 0.41 | 0.25 | **0.17** | 0.11 |

The excess peaks inside the grid. The first run chose τ on the temporal ARI alone, which keeps rising
as the clusters merge (3.0 scores 0.595, mostly null); the null fixes that. In synchrony space the
excess peaks at τ 0.7 (0.146, mean over channels), with 0.9 at 0.143.

So the groups are real and they persist: what follows is whether they say anything about the
ratings.

### 2.2 The feature screen

Each of the 151 candidates against the ratings, on training folds only: Spearman with a
within-student circular-shift null (200 shifts), BH within each fold.

- **Experts, group split: 13 candidates significant in every fold**, all agglomerative or prototype
  features, all |ρ| ≤ 0.036.
- **Experts, activity split:** the same features lead, significant in 11 of 15 folds; none in every
  fold.
- **Self-report: no candidate is significant in any fold**, on either split. The largest is
  `trk.cluster.sync.desc.dev` (ρ −0.047, median q 0.19).
- **Missing values carry no recording identity.** 1.3% of values are NaN, and the NaN pattern
  predicts the recording at 4.8% accuracy (the largest recording is 3.6% of rows).

The 13 candidates significant (q < 0.05) in every group fold, on the experts' labels. ρ: mean over
the training folds, with its SD; held-out: the same candidate on each fold's held-out group, mean
over folds; activity: the mean over the 15 activity folds, and in how many it is significant.

| Candidate | ρ, group split | SD | ρ, held-out | ρ, activity split | Activity folds significant |
|---|---|---|---|---|---|
| `trk.cluster.agg.desc.in_largest` | **−0.036** | 0.010 | **−0.036** | **−0.035** | 11 / 15 |
| `trk.cluster.agg.desc.share` | −0.032 | 0.007 | −0.033 | −0.031 | 11 / 15 |
| `trk.cluster.proto.subset.conformity` | −0.030 | 0.004 | −0.030 | −0.030 | 11 / 15 |
| `cluster.agg.desc.largest_share` | −0.030 | 0.006 | −0.030 | −0.029 | 11 / 15 |
| `cluster.proto.subset.proto_7` | +0.027 | 0.008 | +0.038 | +0.012 | 5 / 15 |
| `cluster.proto.subset.entropy` | +0.026 | 0.005 | +0.026 | +0.026 | 11 / 15 |
| `cluster.agg.scb.write.n_clusters` | −0.026 | 0.004 | −0.027 | −0.025 | 11 / 15 |
| `trk.cluster.proto.subset.nearest_dist` | +0.026 | 0.007 | +0.026 | +0.026 | 11 / 15 |
| `trk.cluster.proto.subset.hard_share` | −0.022 | 0.004 | −0.022 | −0.022 | 11 / 15 |
| `cluster.agg.desc.n_clusters` | +0.022 | 0.002 | +0.022 | +0.021 | 10 / 15 |
| `cluster.agg.desc.fragmentation` | +0.020 | 0.004 | +0.020 | +0.019 | 10 / 15 |
| `trk.cluster.agg.desc.centroid_dist` | +0.018 | 0.004 | +0.018 | +0.017 | 9 / 15 |
| `trk.cluster.agg.scb.write.singleton` | −0.016 | 0.001 | −0.014 | −0.017 | 6 / 15 |

They tell one story: a student in the largest, most typical group, near a prototype, is rated a
little lower; a student far from it, in a fragmented class, a little higher. They hold on the
held-out groups at the size seen in training. Every one is below 0.04 in absolute value.

### 2.3 The ablation: group split

Every data cell is train / test: the same fold's model on its own training groups' original
entries, then on its held-out group, as in 07–09; fold means (3 folds). Rows in italics are
references with one value per cell, on all entries of the track (experiment 06 Part 1). \* threshold
(AUC: labels split at rating ≥ 3); \*\* discretisation (prediction rounded to a whole rating, halves
toward 3). Share predicted 3: the same rounding (09's median-hugging check). Constant 3 on the
training entries is computed from their rating counts.

#### Expert entries (21,519 held-out)

**Profile** (train / test)

| | Mean | Median | SD | Share predicted 3 |
|---|---|---|---|---|
| `base` | 2.794 / 2.798 | 2.761 / 2.748 | 0.176 / 0.204 | 0.99 / 0.96 |
| `sync` | 2.794 / 2.798 | 2.760 / 2.751 | 0.190 / 0.220 | 0.98 / 0.95 |
| `agglomerative` | 2.800 / 2.803 | 2.768 / 2.757 | 0.190 / 0.221 | 0.98 / 0.95 |
| `hdbscan` | 2.794 / 2.798 | 2.761 / 2.749 | 0.177 / 0.205 | 0.98 / 0.96 |
| `prototype` | 2.793 / 2.798 | 2.759 / 2.749 | 0.179 / 0.206 | 0.98 / 0.96 |
| `sync+agglomerative` | 2.800 / 2.802 | 2.768 / 2.757 | 0.199 / 0.231 | 0.97 / 0.94 |
| `sync+hdbscan` | 2.795 / 2.799 | 2.760 / 2.751 | 0.190 / 0.220 | 0.97 / 0.95 |
| `sync+prototype` | 2.795 / 2.799 | 2.760 / 2.752 | 0.191 / 0.221 | 0.97 / 0.95 |
| `window` | 2.795 / 2.800 | 2.761 / 2.755 | 0.189 / 0.216 | 0.97 / 0.95 |
| Constant 3 | 3.000 / 3.000 | 3.000 / 3.000 | 0.000 / 0.000 | 1.00 / 1.00 |
| *Self-report labels* | 2.885 | 3.000 | 0.895 | |
| *Median of expert labels* | 2.895 | 3.000 | 0.510 | |

**Metrics** (train / test)

| | MAE | RMSE | AUC* | Spearman | Macro F1** | Accuracy** |
|---|---|---|---|---|---|---|
| `base` | 0.639 / 0.675 | 0.788 / 0.835 | 0.574 / **0.535** | **0.199 / 0.103** | 0.136 / 0.138 | 0.433 / 0.422 |
| `sync` | 0.635 / 0.676 | 0.783 / 0.837 | 0.582 / 0.535 | 0.217 / 0.104 | 0.144 / 0.143 | 0.435 / 0.421 |
| `agglomerative` | 0.635 / 0.676 | 0.783 / 0.836 | 0.583 / 0.536 | 0.221 / **0.106** | 0.143 / 0.142 | 0.434 / 0.421 |
| `hdbscan` | 0.638 / 0.675 | 0.787 / 0.835 | 0.575 / 0.536 | 0.201 / 0.104 | 0.137 / 0.139 | 0.433 / 0.423 |
| `prototype` | 0.638 / 0.675 | 0.787 / 0.835 | 0.577 / 0.538 | 0.204 / 0.107 | 0.138 / 0.139 | 0.433 / 0.422 |
| `sync+agglomerative` | 0.632 / 0.678 | 0.779 / 0.839 | 0.589 / 0.535 | **0.234 / 0.105** | 0.149 / 0.145 | 0.436 / 0.420 |
| `sync+hdbscan` | 0.635 / 0.677 | 0.783 / 0.837 | 0.582 / 0.535 | 0.218 / 0.104 | 0.145 / 0.143 | 0.435 / 0.422 |
| `sync+prototype` | 0.635 / 0.677 | 0.783 / 0.837 | 0.583 / 0.536 | 0.220 / 0.106 | 0.145 / 0.143 | 0.435 / 0.421 |
| `window` | 0.635 / 0.676 | 0.784 / 0.838 | 0.581 / 0.535 | 0.215 / 0.103 | 0.145 / 0.142 | 0.434 / 0.420 |
| Constant 3 | 0.618 / **0.619** | 0.841 / 0.839 | 0.500 / 0.500 | - / - | 0.120 / 0.119 | 0.426 / 0.423 |
| *Mean of experts* | 0.668 | 0.860 | **0.563** | **0.143** | 0.208 | 0.447 |
| *Median of experts* | 0.638 | 0.913 | 0.543 | **0.120** | 0.222 | 0.451 |

#### Self-report entries (2,463 held-out)

**Profile** (train / test)

| | Mean | Median | SD | Share predicted 3 |
|---|---|---|---|---|
| `base` | 2.870 / 2.883 | 2.861 / 2.875 | 0.091 / 0.090 | 1.00 / 1.00 |
| `sync` | 2.872 / 2.885 | 2.870 / 2.884 | 0.148 / 0.141 | 0.98 / 0.99 |
| `agglomerative` | 2.879 / 2.897 | 2.871 / 2.892 | 0.133 / 0.129 | 0.99 / 1.00 |
| `hdbscan` | 2.870 / 2.884 | 2.862 / 2.875 | 0.099 / 0.097 | 1.00 / 1.00 |
| `prototype` | 2.869 / 2.880 | 2.867 / 2.874 | 0.113 / 0.109 | 0.99 / 1.00 |
| `sync+agglomerative` | 2.880 / 2.893 | 2.874 / 2.893 | 0.163 / 0.156 | 0.98 / 0.98 |
| `sync+hdbscan` | 2.872 / 2.886 | 2.871 / 2.884 | 0.151 / 0.143 | 0.98 / 0.99 |
| `sync+prototype` | 2.873 / 2.885 | 2.870 / 2.883 | 0.152 / 0.144 | 0.98 / 0.99 |
| `window` | 2.867 / 2.879 | 2.861 / 2.874 | 0.128 / 0.129 | 0.99 / 0.99 |
| Constant 3 | 3.000 / 3.000 | 3.000 / 3.000 | 0.000 / 0.000 | 1.00 / 1.00 |
| *Self-report labels* | 2.885 | 3.000 | 0.895 | |
| *Median of expert labels* | 2.876 | 3.000 | 0.428 | |

**Metrics** (train / test)

| | MAE | RMSE | AUC* | Spearman | Macro F1** | Accuracy** |
|---|---|---|---|---|---|---|
| `base` | 0.691 / 0.712 | 0.890 / 0.920 | 0.549 / **0.461** | 0.120 / **-0.081** | 0.118 / 0.117 | 0.415 / 0.412 |
| `sync` | 0.684 / 0.711 | 0.880 / 0.916 | 0.591 / **0.511** | 0.194 / **0.029** | 0.128 / 0.124 | 0.419 / 0.415 |
| `agglomerative` | 0.687 / 0.713 | 0.883 / 0.922 | 0.583 / 0.489 | 0.175 / -0.024 | 0.121 / 0.119 | 0.415 / 0.414 |
| `hdbscan` | 0.690 / 0.712 | 0.889 / 0.919 | 0.558 / 0.475 | 0.133 / -0.054 | 0.118 / 0.118 | 0.414 / 0.413 |
| `prototype` | 0.689 / 0.714 | 0.887 / 0.921 | 0.564 / 0.484 | 0.140 / -0.037 | 0.122 / 0.119 | 0.417 / 0.413 |
| `sync+agglomerative` | 0.683 / 0.716 | 0.875 / 0.921 | 0.600 / 0.506 | 0.217 / 0.017 | 0.127 / 0.125 | 0.418 / 0.415 |
| `sync+hdbscan` | 0.684 / 0.711 | 0.879 / 0.915 | 0.593 / 0.516 | 0.197 / 0.036 | 0.128 / 0.123 | 0.419 / 0.413 |
| `sync+prototype` | 0.683 / 0.713 | 0.879 / 0.918 | 0.594 / 0.511 | 0.197 / 0.024 | 0.129 / 0.123 | 0.421 / 0.414 |
| `window` | 0.689 / 0.724 | 0.884 / 0.931 | 0.572 / 0.446 | 0.166 / -0.104 | 0.122 / 0.119 | 0.416 / 0.412 |
| Constant 3 | 0.666 / **0.668** | 0.908 / 0.908 | 0.500 / 0.500 | - / - | 0.117 / 0.117 | 0.413 / 0.412 |
| *Mean of experts* | 0.689 | 0.884 | **0.619** | **0.241** | 0.179 | 0.435 |
| *Median of experts* | 0.661 | 0.914 | 0.609 | 0.213 | 0.179 | 0.439 |

**Paired against `base`**, pooled Spearman over all held-out entries, cluster bootstrap over
recordings (primary 1 at 98.75%, the rest at 95%):

| Arm | Experts: difference [interval] | Self-report: difference [interval] |
|---|---|---|
| `sync` | +0.003 [−0.004, +0.010] | **+0.100 [+0.059, +0.142]** |
| `agglomerative` | **+0.010 [+0.001, +0.019]** | +0.055 [+0.016, +0.098] |
| `hdbscan` | +0.001 [−0.000, +0.003] | +0.023 [+0.004, +0.043] |
| `prototype` | +0.003 [−0.001, +0.006] | +0.029 [−0.000, +0.058] |
| `sync+agglomerative` | **+0.008 [−0.003, +0.020]** (primary 1: **not supported**) | +0.088 [+0.035, +0.144] |
| `sync+hdbscan` | +0.004 [−0.004, +0.011] | +0.107 [+0.061, +0.154] |
| `sync+prototype` | +0.004 [−0.003, +0.012] | +0.090 [+0.045, +0.138] |
| `window` | +0.003 [−0.002, +0.008] | **−0.015 [−0.046, +0.015]** |

Pooled `base`: experts 0.055, self-report −0.130. The 95% interval of primary 1 is [−0.002, +0.018].

What it shows:

- **Primary 1 is not supported.** `sync+agglomerative` adds +0.008 to the experts' pooled Spearman,
  and its interval includes zero. In fold means it adds +0.002.
- **On the experts, only agglomerative clustering helps, by about 0.01.** It is the one arm whose
  interval excludes zero (exploratory, uncorrected), and it uses the features the screen picked
  (§2.2).
- **On the self-report, every arm with synchrony features lifts the ranking from below chance to
  chance or a little above** (+0.09 to +0.11). `base` ranks the held-out group's self-report in the
  wrong direction (pooled −0.130, fold mean −0.081), as logistic regression did in 09 §4.1. Against
  `sync` itself, the clustering families add nothing on top (−0.012 to +0.007). The same lift by
  normalising the inputs is [10b](10b_normalisation.md).
- **The per-window features help neither label set** (experts +0.003; self-report −0.015, the lowest
  arm).
- **A constant 3 still has the lowest MAE** on both label sets (0.619 and 0.668 against 0.675–0.678
  and 0.711–0.724). No arm improves calibration.
- **The predictions still sit at the middle.** `base` spreads its predictions over 0.25 of the
  labels' SD with 96% rounding to 3, exactly 09's logistic regression on the same input (09 §4.2:
  0.25 and 0.96); on the self-report 0.10 and 100% (09: 0.10 and 1.00). The class-relative features
  widen the spread a little (up to 0.29 on the experts, 0.18 on the self-report) without improving
  the ranking. By 06's rule (§1.2: the squared-error-optimal spread is r × the label SD), even that is
  too wide: pooled, `base` has Pearson r 0.058 on the experts' labels, an optimum of 0.047 against an
  actual SD of 0.232. So a constant 3 wins on MAE because the models spread noise, not because they
  are too cautious.

### 2.4 The ablation: activity split

Held-out, fold means (15 folds), and the pooled difference against `base` (95%). Full profile and
metrics tables, train / test: Appendix B.

| Arm | Experts: Spearman | Experts: difference | Self-report: Spearman | Self-report: difference |
|---|---|---|---|---|
| `base` | **0.107** | – | **−0.046** | – |
| `sync` | 0.108 | +0.005 [−0.002, +0.013] | **0.037** | **+0.125 [+0.062, +0.194]** |
| `agglomerative` | **0.118** | **+0.016 [+0.006, +0.027]** | −0.003 | +0.076 [+0.028, +0.132] |
| `hdbscan` | 0.108 | +0.002 [−0.000, +0.003] | −0.025 | +0.027 [+0.005, +0.049] |
| `prototype` | 0.109 | +0.003 [−0.001, +0.008] | −0.016 | +0.050 [+0.011, +0.091] |
| `sync+agglomerative` | 0.117 | **+0.016 [+0.004, +0.030]** | 0.026 | +0.114 [+0.050, +0.180] |
| `sync+hdbscan` | 0.109 | +0.006 [−0.001, +0.014] | 0.040 | +0.128 [+0.063, +0.198] |
| `sync+prototype` | 0.108 | +0.005 [−0.002, +0.013] | 0.035 | +0.124 [+0.054, +0.196] |
| `window` | 0.103 | −0.003 [−0.010, +0.002] | −0.048 | +0.009 [−0.024, +0.045] |

The activity split repeats the group split: agglomerative features add +0.016 to the experts,
synchrony lifts the self-report to chance, and the per-window features do nothing. Constant 3's MAE
(0.615 and 0.669) again beats every arm (0.648–0.649 and 0.704–0.716). On the experts' labels its
models spread less than the group split's (test SD 0.15–0.18 against 0.20–0.23); on the self-report
about the same.

### 2.5 Importance and overfitting

**Importance** (`importance`, 2 repeats). The model is `base` plus every candidate family (sync,
agglomerative, HDBSCAN, prototype). Each of the 51 feature groups is shuffled across the held-out
rows and the fall in Spearman is recorded: positive, the model uses the group on unseen data;
negative, the group hurts. The SD is over folds. `base:` marks the original inputs; `win:` per-window
features, centred per recording.

**Experts' labels**, group split:

| Rank | Feature group | Spearman fall | SD | MAE rise |
|---|---|---|---|---|
| 1 | `base:trk.rf` (optical flow) | **0.038** | 0.005 | 0.003 |
| 2 | `base:trk.kg` (kinematics) | **0.023** | 0.006 | 0.003 |
| 3 | `base:trk.hp` (head pose) | 0.010 | 0.010 | 0.004 |
| 4 | `agg.desc` | **0.006** | **0.011** | 0.001 |
| 5 | `sync.scb.m0.obj` | 0.004 | 0.002 | 0.001 |
| 6 | `win:sync.scb.m0.obj` | 0.004 | 0.002 | 0.001 |
| 7 | `agg.rf.total` | 0.004 | 0.005 | 0.000 |
| 8 | `win:agg.desc` | 0.004 | 0.001 | 0.000 |
| 9 | `sync.desc` | 0.003 | 0.002 | 0.001 |
| 10 | `base:trk.scb` (behaviour) | 0.003 | 0.003 | 0.001 |

**Self-report**, group split:

| Rank | Feature group | Spearman fall | SD | MAE rise |
|---|---|---|---|---|
| 1 | `sync.desc` | **0.036** | 0.006 | 0.008 |
| 2 | `sync.scb.m0.obj` | 0.017 | 0.020 | 0.008 |
| 3 | `base:trk.rf` (optical flow) | 0.011 | 0.018 | 0.002 |
| 4 | `agg.scb.write` | 0.011 | 0.009 | 0.000 |
| 5 | `win:hdb.desc` | 0.009 | 0.005 | 0.003 |
| 6 | `base:trk.kg` (kinematics) | 0.008 | 0.018 | 0.001 |
| 7 | `agg.rf.total` | 0.007 | 0.004 | 0.002 |
| 8 | `agg.hp.head_height` | 0.007 | 0.004 | 0.001 |
| 9 | `win:sync.hp.head_height` | 0.005 | 0.002 | 0.001 |
| 10 | `sync.kg.speed` | 0.005 | 0.008 | 0.000 |
| 16 | `base:trk.scb` (behaviour) | 0.003 | 0.003 | |
| 51 (last) | `base:trk.hp` (head pose) | **−0.033** | 0.014 | |

**The base inputs on both splits** (fall in Spearman, rank of 51):

| Feature group | Experts, group | Experts, activity | Self-report, group | Self-report, activity |
|---|---|---|---|---|
| `base:trk.rf` (optical flow) | 0.038 (1) | 0.023 (2) | 0.011 (3) | −0.005 (47) |
| `base:trk.kg` (kinematics) | 0.023 (2) | 0.030 (1) | 0.008 (6) | 0.006 (6) |
| `base:trk.hp` (head pose) | 0.010 (3) | 0.011 (3) | −0.033 (51) | −0.005 (50) |
| `base:trk.scb` (behaviour) | 0.003 (10) | 0.010 (4) | 0.003 (16) | −0.005 (49) |

- **The base columns carry the experts' models.** Optical flow and kinematics lead on both splits,
  and head pose is third. The best clustering group, `agg.desc`, is fourth on the group split, at
  0.006, with an SD (0.011) larger than its effect.
- **On the self-report, synchrony in descriptor space leads** (`sync.desc`, 0.036 on the group split,
  0.026 on the activity split), which matches the gain of the synchrony arms. The base groups matter
  little.
- **Head pose hurts the self-report on new students.** Shuffling it raises the held-out group's
  Spearman by 0.033, the only clearly negative group. Whatever the model learns from head pose on two
  groups' self-reports reverses on the third, as in 09 §4.1. With the students already seen (the
  activity split) it is about neutral (−0.005).
- **Every arm overfits by the same margin.** Training Spearman on the experts is 0.20–0.23 against
  0.10–0.11 held-out, and the class-relative features widen the gap (`base` 0.199 → 0.103;
  `sync+agglomerative` 0.234 → 0.105).
- **Side result: the cluster features help predict the activity.** The gate's activity accuracy rises
  from 0.335 (scene features only) to 0.401 (scene and cluster features).

### 2.6 Against the first run

The first run (25–26 November) tested four arms on fold means. Its design had faults that the rerun
fixed:
- a `sync+best` arm chosen on the test folds;
- τ chosen at the edge of the grid;
- channels tested over pooled windows;
- a mutual-information screen that reports about 4 nats on independent tied data.

| Group split, fold-mean Spearman, difference against `base` | First run | Rerun |
|---|---|---|
| `sync`, self-report | +0.073 | +0.110 |
| `sync+agglomerative`, experts | **+0.010** | **+0.002** |

The small expert gain of the first run's `sync+agglomerative` shrinks once τ is chosen against a null
and nothing is chosen on test folds. (The first run's `normalised` arm: [10b](10b_normalisation.md).)

---

## 3. Conclusion

- **Students in these classrooms do move together, and the groups persist.** All 10 channels are
  synchronous beyond a null in every recording, the camera does not explain it, and agglomerative
  groups at τ 2.0 persist well beyond chance (temporal ARI excess 0.33).
- **But describing a student against the class does not improve the experts' ranking by more than
  0.01.** The pre-registered test (`sync+agglomerative`) is not supported. Agglomerative clustering
  alone gives about +0.01 to +0.016 on both splits, consistently and with the screen's backing, but too
  little to matter: the models stay below the median expert (Spearman 0.11 against 0.12).
- **Synchrony lifts the self-report from below chance to chance,** the same correction as normalising
  the inputs ([10b](10b_normalisation.md)); it does not make the self-report predictable.
- **Neither the per-window features nor HDBSCAN nor the prototype codebook helps.**
- **Calibration is not the way either.** A constant 3 keeps the lowest MAE, and every arm overfits its
  training groups by about two to one.
- **Where the little signal there is lies, and why the features cannot rank students against each
  other,** is the subject of [10c](10c_within_between.md).

**Not run:** per-labeler tables, the classifier and k-NN models of 06–09, and a single pre-registered
test of `agg.desc.in_largest` on its own.

---

## Appendix A: reproducing

```
python -m scripts.clustering.run_all --config docs/experiments/10_clustering.json \
    --out outputs/experiments/10_clustering_v2          # resumable; steps 4-7 of scripts/clustering/README.md
```

The runner chains `signal_screen`, `event_check`, `descriptor_subset`, `stability`, `candidates`,
`feature_screen`, `importance --gate` and `ablation`, and then `report`. It picks the channels and τ
by the rules in §1.1 and saves them in `run_choices.json`. Each step resumes inside itself; a step
that finished with the same command is skipped. The results are in
`outputs/experiments/10_clustering_v2/`:
- `clustering_report.json` (with the completeness check);
- `ablation/ablation.csv` (fold means);
- `ablation/ablation_intervals.csv` (paired differences);
- `feature_screen.csv`;
- `importance_summary.csv`.

Runtime on the run machine (Ryzen 5 3600, 16 GB, CPU only; 10 workers for the per-recording steps, 1
for the label steps), in minutes, from the runner's markers:

| Step | Minutes |
|---|---|
| `signal_screen` | 3 |
| `event_check` | 1 |
| `descriptor_subset` | < 1 |
| `stability` | 39 |
| `candidates` | 160 |
| `feature_screen` | 3 |
| `importance` | 24 |
| `ablation` | 199 |
| `report` | < 1 |

The `feature_screen` and `importance` times are for the last invocation: both resumed from per-fold
caches left by an earlier, interrupted one.

Unit tests: `tests/test_clustering_fixes.py`. The real-data end-to-end test (two recordings, with and
without augmented copies) is `tests/test_clustering_sample.py`, run with `FYP_SAMPLE_TEST=1`.
The clustering can be watched on the footage with `scripts/data_visualization/cluster_viewer.py`.

## Appendix B: full tables, activity split

Every data cell is train / test: the same fold's model on its own training groups' original
entries, then on its held-out group, as in 07–09; fold means (15 folds; an entry is held out in 5 of
them). Rows in italics are references with one value per cell, on all entries of the track
(experiment 06 Part 1). \* threshold (AUC: labels split at rating ≥ 3); \*\* discretisation
(prediction rounded to a whole rating, halves toward 3). Share predicted 3: the same rounding.
Constant 3 on the training entries is computed from their rating counts.

### Expert entries

**Profile** (train / test)

| | Mean | Median | SD | Share predicted 3 |
|---|---|---|---|---|
| `base` | 2.787 / 2.779 | 2.758 / 2.750 | 0.163 / 0.154 | 0.99 / 0.99 |
| `sync` | 2.788 / 2.782 | 2.757 / 2.753 | 0.177 / 0.167 | 0.98 / 0.98 |
| `agglomerative` | 2.793 / 2.787 | 2.765 / 2.761 | 0.179 / 0.171 | 0.98 / 0.98 |
| `hdbscan` | 2.787 / 2.779 | 2.757 / 2.751 | 0.164 / 0.155 | 0.99 / 0.99 |
| `prototype` | 2.787 / 2.780 | 2.756 / 2.752 | 0.167 / 0.157 | 0.99 / 0.99 |
| `sync+agglomerative` | 2.794 / 2.788 | 2.765 / 2.762 | 0.188 / 0.179 | 0.97 / 0.97 |
| `sync+hdbscan` | 2.788 / 2.782 | 2.758 / 2.753 | 0.178 / 0.168 | 0.98 / 0.98 |
| `sync+prototype` | 2.788 / 2.781 | 2.758 / 2.753 | 0.179 / 0.169 | 0.98 / 0.98 |
| `window` | 2.789 / 2.781 | 2.757 / 2.754 | 0.178 / 0.167 | 0.98 / 0.98 |
| Constant 3 | 3.000 / 3.000 | 3.000 / 3.000 | 0.000 / 0.000 | 1.00 / 1.00 |
| *Self-report labels* | 2.885 | 3.000 | 0.895 | |
| *Median of expert labels* | 2.895 | 3.000 | 0.510 | |

**Metrics** (train / test)

| | MAE | RMSE | AUC* | Spearman | Macro F1** | Accuracy** |
|---|---|---|---|---|---|---|
| `base` | 0.639 / 0.648 | 0.787 / 0.802 | 0.568 / 0.541 | 0.188 / 0.107 | 0.133 / 0.129 | 0.433 / 0.431 |
| `sync` | 0.636 / 0.649 | 0.783 / 0.802 | 0.575 / 0.541 | 0.205 / 0.108 | 0.140 / 0.132 | 0.434 / 0.431 |
| `agglomerative` | 0.635 / 0.648 | 0.783 / 0.801 | 0.578 / 0.546 | 0.211 / 0.118 | 0.140 / 0.133 | 0.435 / 0.430 |
| `hdbscan` | 0.638 / 0.648 | 0.787 / 0.801 | 0.569 / 0.541 | 0.190 / 0.108 | 0.133 / 0.129 | 0.433 / 0.431 |
| `prototype` | 0.638 / 0.648 | 0.787 / 0.801 | 0.571 / 0.542 | 0.193 / 0.109 | 0.134 / 0.130 | 0.433 / 0.431 |
| `sync+agglomerative` | 0.633 / 0.648 | 0.779 / 0.802 | 0.583 / 0.545 | 0.222 / 0.117 | 0.146 / 0.136 | 0.436 / 0.430 |
| `sync+hdbscan` | 0.635 / 0.648 | 0.783 / 0.802 | 0.576 / 0.541 | 0.206 / 0.109 | 0.141 / 0.133 | 0.435 / 0.431 |
| `sync+prototype` | 0.635 / 0.649 | 0.782 / 0.802 | 0.577 / 0.541 | 0.208 / 0.108 | 0.141 / 0.133 | 0.435 / 0.431 |
| `window` | 0.635 / 0.649 | 0.783 / 0.804 | 0.576 / 0.539 | 0.204 / 0.103 | 0.141 / 0.133 | 0.435 / 0.430 |
| Constant 3 | 0.617 / 0.615 | 0.840 / 0.836 | 0.500 / 0.500 | - / - | 0.120 / 0.120 | 0.428 / 0.428 |
| *Mean of experts* | 0.668 | 0.860 | 0.563 | 0.143 | 0.208 | 0.447 |
| *Median of experts* | 0.638 | 0.913 | 0.543 | 0.120 | 0.222 | 0.451 |

### Self-report entries

**Profile** (train / test)

| | Mean | Median | SD | Share predicted 3 |
|---|---|---|---|---|
| `base` | 2.869 / 2.866 | 2.861 / 2.862 | 0.092 / 0.088 | 1.00 / 1.00 |
| `sync` | 2.871 / 2.874 | 2.869 / 2.874 | 0.147 / 0.137 | 0.99 / 0.99 |
| `agglomerative` | 2.879 / 2.884 | 2.873 / 2.879 | 0.133 / 0.128 | 1.00 / 1.00 |
| `hdbscan` | 2.869 / 2.867 | 2.861 / 2.863 | 0.099 / 0.093 | 1.00 / 1.00 |
| `prototype` | 2.869 / 2.871 | 2.864 / 2.871 | 0.109 / 0.101 | 1.00 / 1.00 |
| `sync+agglomerative` | 2.879 / 2.887 | 2.877 / 2.884 | 0.161 / 0.152 | 0.98 / 0.99 |
| `sync+hdbscan` | 2.871 / 2.875 | 2.869 / 2.873 | 0.149 / 0.139 | 0.99 / 0.99 |
| `sync+prototype` | 2.873 / 2.877 | 2.870 / 2.877 | 0.150 / 0.140 | 0.98 / 0.99 |
| `window` | 2.866 / 2.865 | 2.859 / 2.859 | 0.125 / 0.127 | 1.00 / 0.99 |
| Constant 3 | 3.000 / 3.000 | 3.000 / 3.000 | 0.000 / 0.000 | 1.00 / 1.00 |
| *Self-report labels* | 2.885 | 3.000 | 0.895 | |
| *Median of expert labels* | 2.876 | 3.000 | 0.428 | |

**Metrics** (train / test)

| | MAE | RMSE | AUC* | Spearman | Macro F1** | Accuracy** |
|---|---|---|---|---|---|---|
| `base` | 0.693 / 0.709 | 0.891 / 0.912 | 0.546 / 0.483 | 0.109 / -0.046 | 0.118 / 0.117 | 0.414 / 0.410 |
| `sync` | 0.685 / 0.704 | 0.880 / 0.906 | 0.586 / 0.524 | 0.187 / 0.037 | 0.127 / 0.122 | 0.419 / 0.413 |
| `agglomerative` | 0.687 / 0.708 | 0.885 / 0.912 | 0.578 / 0.504 | 0.164 / -0.003 | 0.119 / 0.118 | 0.414 / 0.411 |
| `hdbscan` | 0.692 / 0.708 | 0.890 / 0.910 | 0.555 / 0.493 | 0.125 / -0.025 | 0.118 / 0.117 | 0.414 / 0.410 |
| `prototype` | 0.691 / 0.705 | 0.889 / 0.909 | 0.557 / 0.500 | 0.124 / -0.016 | 0.119 / 0.118 | 0.414 / 0.411 |
| `sync+agglomerative` | 0.683 / 0.709 | 0.876 / 0.910 | 0.597 / 0.517 | 0.213 / 0.026 | 0.128 / 0.121 | 0.419 / 0.411 |
| `sync+hdbscan` | 0.685 / 0.705 | 0.879 / 0.906 | 0.589 / 0.525 | 0.192 / 0.040 | 0.127 / 0.121 | 0.419 / 0.412 |
| `sync+prototype` | 0.685 / 0.704 | 0.880 / 0.907 | 0.588 / 0.524 | 0.189 / 0.035 | 0.128 / 0.121 | 0.419 / 0.412 |
| `window` | 0.691 / 0.716 | 0.886 / 0.918 | 0.565 / 0.478 | 0.151 / -0.048 | 0.120 / 0.118 | 0.415 / 0.409 |
| Constant 3 | 0.666 / 0.669 | 0.908 / 0.908 | 0.500 / 0.500 | - / - | 0.117 / 0.116 | 0.413 / 0.410 |
| *Mean of experts* | 0.689 | 0.884 | 0.619 | 0.241 | 0.179 | 0.435 |
| *Median of experts* | 0.661 | 0.914 | 0.609 | 0.213 | 0.179 | 0.439 |
