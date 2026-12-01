# Where the signal is: within a session, not between students

*27 November – 1 December 2026. Analyses after experiment 10's run ([10a](10a_clustering.md),
[10b](10b_normalisation.md)), on its full-data outputs (`outputs/experiments/10_clustering_v2/`,
config [`10_clustering.json`](10_clustering.json)). None trains a new model except §6. Which were
fixed before they were run is stated in each section; the rest are exploratory. Bold numbers in the
tables are the ones the conclusions rest on.*

**Why this experiment.** Experiments 06–10 found the same ceiling with every input and model. Before
adding new inputs, this part asks **where any signal in the ratings and the features is**: in how
students differ from each other (*between*), or in how one student changes over a session
(*within*). Within a session the student, seat, camera and labeler are fixed and only behaviour
changes; between students all of those differ too. Seven analyses:

| § | Question | Fixed before the run |
|---|---|---|
| 1 | What do the experts' ratings depend on: labeler, activity, student, or change over time? | no |
| 2 | Is the self-report a trait or a state, and who follows it within a student? | no |
| 3 | Do the ratings, the features or the models depend on where a student sits? | the primary seat test |
| 4 | Which behaviours do the labelers respond to, within and between? | no (BH-corrected) |
| 5 | Do entries that look alike in the features get alike ratings? | no |
| 6 | Does a model trained only on the within-session part do better? | **yes** |
| 7 | Do the models follow the experts' consensus better than each labeler's own rating? | no |

---

## 1. What the experts' ratings depend on

`python -m scripts.analysis.rating_sources` (on the 21,519 held-out expert entries and 2,463
self-report entries of experiment 10's group split; no model is used).

**Share of the experts' rating variance explained** (entries; each factor fitted as a set of levels):

| Factor | Share explained |
|---|---|
| labeler | 0.009 |
| activity (class session) | 0.031 |
| student-session | 0.079 |
| labeler + student-session (additive) | 0.086 |
| **labeler × student-session** (each labeler's own level for each student) | **0.155** |
| **left: change within one labeler's ratings of one student** | **0.845** |

- **85% of the experts' rating variance is change within one labeler's ratings of one student.** The
  student's level explains 8%, the labeler's general level 1%, the activity 3%; each labeler's own
  level for each student adds as much again (15.5% together).
- **That change is not a trend.** The rating's Spearman with time in the session, within each
  labeler-student pair, is **−0.002** (591 pairs). Activity means range from 2.57 (activity 03) to
  2.90 (02).

**Do the experts agree on who is attentive?** Spearman of two experts' means for the same
student-session:

| Pair | Spearman | Students |
|---|---|---|
| labeler_01 vs 02 | 0.224 | 159 |
| labeler_01 vs 03 | 0.208 | 286 |
| labeler_01 vs 04 | 0.338 | 148 |
| labeler_01 vs 05 | **0.570** | 116 |
| labeler_02 vs 03 | **0.061** | 154 |
| labeler_02 vs 04 | 0.390 | 92 |
| labeler_02 vs 05 | **−0.069** | 52 |
| labeler_03 vs 04 | 0.091 | 141 |
| labeler_03 vs 05 | 0.247 | 104 |
| **Mean over pairs** | **0.229** | |

- **The experts share a weak, uneven view of who is attentive:** 0.23 on average, from −0.07 to 0.57
  depending on the pair. (Experiment 06 §1.7 found 0.11 on all 321 student-sessions with a
  time-weighted mean; this is the plain mean of the entries on the model's entries.)
- **A student's level partly carries across activities:** the same labeler's means for the same
  student in two different activities correlate at 0.23–0.56 (labeler_01 0.335, 02 0.230, 03 0.239,
  04 **0.556**, 05 0.256).
- **The self-report agrees with the experts on who is attentive at 0.316** (student-session means,
  277), more than two experts agree with each other on average. In the self-report the student-session
  explains 25% of the variance, the activity 4.5%, and a student's level carries across activities at
  0.300.

**How each labeler uses the scale** (shares of 2 / 3 / 4 / 5; entries per student-session):
labeler_01 0.42 / 0.47 / 0.09 / 0.02, 41.9; labeler_02 0.33 / 0.47 / 0.19 / 0.01, 7.6; labeler_03
0.46 / 0.33 / 0.11 / 0.10, 18.7; labeler_04 0.37 / 0.42 / 0.16 / 0.05, 9.0; labeler_05 0.31 / 0.39 /
0.25 / 0.05, 4.5.

## 2. The self-report: trait or state?

`python -m scripts.analysis.self_within_student` (experiment 10's saved held-out predictions, group
split; no model is trained). Student = group and subject, the same person across activities.

| | |
|---|---|
| Self-report entries | 2,463 from 56 students (277 student-sessions, 3 groups) |
| Entries per student | median 40 (9–121); one about every 8 s within a session |
| Distinct scores per student | 2: 7 students; 3: 19; 4: 24; 5: 6. **None gives a single score** |
| Variance within a student | **86%** (0.693 of 0.809); within a student-session, 75% |
| Within-student SD | median 0.79 (quartiles 0.69–0.92) |
| Drift with time in session | Spearman −0.027 (experts' labels: −0.015) |

So the self-report is mostly a **state**: students move up and down their own scale, and not with the
time since the start.

**Who follows it within students?** Held-out Spearman, pooled over all entries and within students
(rating and prediction each minus the student's mean):

| Predictor | Pooled | Within student |
|---|---|---|
| The nearest expert rating (same student and session, within 5 s; 2,231 entries) | **+0.232** | **+0.234** |
| … within 15 s (2,414 entries) | +0.219 | +0.225 |
| The expert models' prediction at that entry (`base`, within 5 s) | +0.006 | **+0.049** |
| Self-report models: `base` | **−0.130** | **−0.056** |
| `normalised` | −0.015 | +0.053 |
| `sync` | −0.030 | +0.027 |
| `normalised+sync` | +0.017 | **+0.065** |
| `normalised+sync+agglomerative` | −0.003 | +0.045 |
| `sync+agglomerative` | −0.043 | +0.009 |
| `agglomerative`, `hdbscan`, `prototype` | −0.107 to −0.075 | −0.028 to −0.019 |
| `window` | −0.145 | −0.073 |

- **What changes in a student's own report is visible on video.** When a student rates themselves
  above their own mean, an expert watching the same moment tends to rate them higher too (+0.234
  within students), as strongly as the experts follow the self-report overall.
- **The models catch about a quarter of it at best.** `normalised+sync` reaches +0.065 within
  students; `base` is below zero. Normalisation is what turns the sign ([10b](10b_normalisation.md)).
- **Training on the experts does not transfer.** The expert models' prediction follows the self-report
  at +0.049 within students, no better than the self-report models, although the experts' own ratings
  reach +0.234. The gap is not a lack of labels: the experts see something the features do not carry.

## 3. Where a student sits

`python -m scripts.clustering.seat_check` (results `seat_check/seat_check.json`; 52 recordings, 322
student-sessions, 1,565 rating levels).

**Seat**, from the manual boxes (one static box per student and camera; no labels). Every in-scope
camera faces the class from the front and the activities use the grid layout, so per recording each
student's percentile rank (0 back … 1 front) of:
- **front:** box area (nearer the front camera = bigger);
- **low:** the box's bottom edge in the image (nearer = lower);
- **central:** closeness to the class's median position, horizontally;

averaged over the cameras that see the student. A real seat effect shows in both `front` and `low`
(a box is also bigger for a bigger student; its bottom edge hardly depends on size).

**Rating level**, per labeler and student-session: the time-weighted mean of the rating track over the
class session (from the labeler's first entry); robustness: the plain mean of the labeler's entries.
Seat and level are both centred within (labeler, class session), so neither a labeler's habit, a
class's level nor a camera's zoom can create an effect. p: permutation of seats among the students of
each class session (5,000); interval: bootstrap over class sessions (2,000).

**Fixed before the run:** `front` against the level, experts and self-report, Bonferroni for the two.
Everything else exploratory, BH over all.

| Analysis | Spearman | Interval (Bonferroni-adjusted) | p | Verdict |
|---|---|---|---|---|
| **Level, experts, front (primary)** | **+0.027** | [−0.089, +0.133] | 0.40 | **not supported** |
| **Level, self-report, front (primary)** | **+0.062** | [−0.030, +0.143] | 0.30 | **not supported** |
| Level, experts, low | +0.011 | [−0.121, +0.123] | 0.74 | – |
| Level, experts, central | +0.004 | [−0.052, +0.067] | 0.91 | – |
| Level, self-report, low / central | −0.014 / +0.072 | | 0.81 / 0.20 | – |
| Plain entry mean, experts, front | **−0.125** | [−0.215, −0.048] | 0.0004 | exploratory |
| Plain entry mean, experts, low | **−0.118** | [−0.220, −0.022] | 0.0004 | exploratory |

Per labeler (level against `front`): labeler_01 **−0.17**, labeler_02 **−0.17**, labeler_03 **+0.34**,
labeler_04 +0.20, labeler_05 −0.11 (the same pattern on `low`). Per camera, `front` from one camera at
a time: camera 01 +0.084 (experts) / +0.088 (self), camera 02 +0.008 / +0.087, camera 03 −0.001 /
−0.037.

**What seat explains in the rest of the pipeline:**

| | Value |
|---|---|
| The experts' shared view of who is attentive (each expert's level against the others' mean, between students within class) | **0.143**, after removing seat **0.137**: seat explains **4%** of it |
| The models' predictions against `front`, experts' models: raw inputs (`base`) / normalised | **−0.208** / **−0.057** (`low`: −0.237 / −0.060) |
| The same, self-report models | +0.070 / +0.023 |
| The raw features against `front` (strongest): head height, share of frames with the head low, writing, stillness, velocity reversals | **−0.46**, **+0.36**, −0.24, −0.21, −0.19 |
| Neighbours (students sitting next to each other) rated alike, beyond random seating: experts / self-report | +0.065 (p 0.056) / −0.069 (p 0.22) |

- **The ratings do not depend on seat overall.** Neither pre-registered test is supported, for the
  experts or the self-report.
- **But the labelers disagree about it:** labeler_01 and labeler_02 rate students near the front
  slightly lower, labeler_03 and labeler_04 slightly higher; pooled, they cancel. The plain mean of the
  experts' entries is lower near the front (−0.125, exploratory), which the time-weighted level is not:
  front students get more of their low entries in the moments labelers clicked, not a lower level over
  time.
- **The raw features depend strongly on seat** (head height −0.46: the camera's angle, not the
  student), **and so do the raw-input models' predictions** (−0.21). Normalising per student removes
  most of it (−0.06): one reason the raw inputs fail between students and reverse on the self-report
  ([10b](10b_normalisation.md)).
- **Seat explains only 4% of what the experts share about students,** so their weak agreement on who
  is attentive is not about where students sit.

## 4. Which behaviours do the labelers respond to?

`python -m scripts.clustering.behaviour_profile` (results `behaviour_profile/`). For every model input
and three visibility measures, Spearman with the ratings:
- **within:** an entry's feature value (its window) against its rating, both centred within the
  labeler-session: does the feature follow a student's own ups and downs? Interval: bootstrap over
  class sessions.
- **between:** the student's mean of the feature over the whole session (every window, every camera:
  their behaviour profile, not tied to when labelers clicked) against their time-weighted rating
  level, both centred within (labeler, class session): are students who behave differently rated
  differently? p: students permuted within each class session.

BH within each (analysis, label set).

| | Significant (q < 0.05) | Strongest |
|---|---|---|
| **Experts, within** | **27 of 35** | residual flow cells **+0.063 to +0.078** (`trk.rf.mag_10` +0.078, `mag_11` +0.076, `mag_21` +0.072, `mag_00` +0.071, `mag_12` +0.067, `mag_20` +0.063) |
| **Experts, between** | **0 of 38** | hand raising peak −0.070, hand raising −0.056, `rf.mag_11` −0.043 (all q 0.93) |
| Self-report, within | 0 of 35 | head height +0.072, vertical velocity −0.045 (q ≥ 0.54) |
| Self-report, between | 0 of 38 | vertical trend −0.114, reading peak +0.113, reading +0.101 (q ≥ 0.92) |

Visibility between students (tracked share of the recording, detection confidence, box size): experts
+0.024 / +0.004 / +0.038, self-report +0.048 / +0.005 / −0.020, none significant.

- **Within a session, the experts' ratings follow a student's own movement:** 27 of 35 features are
  significant, led by residual flow inside the box (a student moving more than their usual is rated
  slightly higher).
- **Between students, no feature separates who the experts rate higher.** Not one of 38, and not
  visibility either: a student who is tracked less, detected with less confidence or sits further away
  is not rated differently.
- **The self-report follows no feature,** within or between, after correction.

## 5. Do entries that look alike get alike ratings?

`python -m scripts.clustering.feature_similarity --out outputs/experiments/10_clustering_v2` (script at
commit `87b40e5`; results `feature_similarity.json`, run on 28 November, commit `49c4c05`).

**The question.** When two entries have nearly the same feature vector, do they get the same rating?
Each entry's vector is its window's model inputs, standardised. Its rating is compared with the rating
of its nearest neighbour, and that agreement with the agreement of a **reference**: a random partner
that shares everything with the neighbour except the feature match. Only the difference counts.
- **Between students:** the nearest entry in another group (other students, other recordings),
  against a random entry of another group; also with both rated by the entry's own labeler.
- **Classmates:** where the nearest is a classmate, against a random classmate at the same time gap.
- **Within a session:** the student's own nearest moment at least 20 s away, against a random moment
  of the same session at the same time gap (nearby moments agree in rating through time alone).

Each entry counts once (one camera per student-session; 99.7% of entries come from the student's main
camera); 15 entries with a missing value are left out. Feature spaces: `base`, `normalised` and
`base+agglomerative`, each also **learned**: every column weighted by the size of its ridge
coefficient predicting the rating, fitted on the other two groups only, so that "near" means alike in
what predicts ratings for other students. Intervals: a cluster bootstrap over class sessions, two ways.
The two-way version (each pair weighs its entry's class times its partner's) is valid but about 1.5
times too wide on synthetic data with known answers; the one-sided version (the entry's class only)
covered only 87–93% there where pairs share dependence (a shared moment, drift in time). A difference
is **firm** if the two-way interval excludes 0, **borderline** if only the one-sided one does.

**The labels' own agreement, the yardstick** (Spearman, 95% interval):

| | Experts' labels | Self-report |
|---|---|---|
| Another expert's rating in force at the same moment, same student | **0.089** [0.041, 0.134] | – |
| The mean of the other experts in force (experiment 06: 0.143) | **0.150** [0.076, 0.201] | – |
| The mean of the experts in force (experiment 06: 0.241) | – | **0.244** [0.151, 0.319] |

**Experts' labels**, nearest neighbour minus its reference (two-way interval; verdict):

| Space | Another group | Another group, same labeler | Within the session |
|---|---|---|---|
| `base` | **−0.002** [−0.040, +0.030] none | +0.031 [−0.019, +0.077] none | **+0.047 [+0.013, +0.073] firm** |
| `base@learned` | +0.009 [−0.026, +0.042] none | +0.029 borderline | **+0.032 [+0.003, +0.059] firm** |
| `normalised` | +0.001 [−0.042, +0.025] none | +0.013 none | **+0.044 [+0.005, +0.068] firm** |
| `normalised@learned` | −0.004 [−0.044, +0.032] none | +0.027 borderline | **+0.046 [+0.017, +0.065] firm** |
| `base+agglomerative` | +0.014 [−0.017, +0.050] none | **+0.037 [+0.007, +0.065] firm** | +0.025 borderline |
| `base+agglomerative@learned` | +0.005 [−0.027, +0.034] none | +0.032 borderline | +0.030 borderline |

In `base`, the nearest entry of another group agrees at 0.006 and a random one at 0.008. Within a
session, the nearest moment agrees at 0.116 and a random moment at the same time gap at 0.069. A
classmate who looks alike agrees no more than a random classmate at the same time gap (+0.026, none).

**Self-report**, the same:

| Space | Another group | Within the session |
|---|---|---|
| `base` | +0.031 [−0.106, +0.116] none | +0.037 [−0.038, +0.116] none |
| `base@learned` | −0.006 none | **+0.076 [+0.028, +0.118] firm** |
| `normalised` | +0.008 none | +0.054 borderline |
| `normalised@learned` | +0.023 none | **+0.079 [+0.042, +0.151] firm** |
| `base+agglomerative` | +0.059 borderline | **+0.054 [+0.003, +0.106] firm** |
| `base+agglomerative@learned` | −0.007 none | +0.038 borderline |

The nearest entry of another group is 0.24 below the experts' reading of the self-report (`base`:
−0.238 [−0.344, −0.129], firm).

**The features are not degenerate.** The 35 `base` columns need 11 principal components for 80% of
their variance and 20 for 95% (the first holds 27%), and 42% of entries are someone's nearest
neighbour. **But look-alikes are common and rated as if random:** **39%** of expert entries have a
near-duplicate in another group (nearer than a quarter of the median random distance; 69% in the
learned space), and such a near-duplicate's rating differs from the entry's by **0.76** on average,
against **0.79** for a random partner. The learned weights pick sensible columns (`base`, experts:
`trk.scb.m0.obj.max` 2.5, `trk.scb.read` 1.8, `trk.rf.mag_11` 1.8, `trk.scb.read.max` 1.6), and
neighbours in that space still agree at chance.

- **Between students, the features carry none of what the labelers rate.** Students who look the same
  to every feature, in another group, are rated no more alike than random students, with the columns
  weighted equally or by what predicts ratings. Two experts on the same moment agree at 0.09–0.15, so
  the information is in the video, but not in these features in a form that carries from one student
  to another. The one exception is small and labeler-specific: with the clustering columns, the same
  labeler rates look-alikes slightly more alike (+0.037, firm), consistent with 10a's +0.01.
- **Within a student's session, they carry a small amount** beyond what time alone gives: +0.03 to
  +0.05 for the experts, +0.05 to +0.08 for the self-report with learned weights.
- **A null between students does not prove that no model could use the features:** this is a
  look-alike test, not a trained model, although the learned weighting narrows that gap. Ratings and
  features are autocorrelated in time, so the effective sample is smaller than the entry count; the
  intervals allow for that by resampling whole class sessions.

## 6. A model trained within the session

`python -m scripts.clustering.within_session --out outputs/experiments/10_clustering_v2` (script at
commit `0ede76e`; results `within_session/`, run on 28 November, commit `d098f25`). **Its test was
fixed before it was run.**

**The question.** §§4–5 say the features carry a little information within a student's session and
none between students. Does a model trained only on the within-session part (the rating minus that
labeler's mean for that student in that session) rank a student's own moments better than a model
trained on the rating itself?

**Design.** Pooled ridge regression, one model for all experts and one for the self-report; the ridge
strength chosen by an inner cross-validation grouped by class session, inside the training groups
only. Only labeler-sessions with at least 3 entries and 2 distinct ratings: 21,285 of 21,519 expert
entries and 2,380 of 2,463 self-report entries. An entry seen by several cameras is scored once. The
score is **within-session Spearman**: prediction and rating each centred on their labeler-session
mean. It is also computed **detrended** (each labeler-session's linear trend in time removed from
both), so drift that features and ratings share cannot pass for skill.

| Arm | Model | Inputs | Target |
|---|---|---|---|
| W0 | experiment 10's `normalised` arm (per-labeler logistic regression) | `normalised` | rating |
| **W0′** | pooled ridge | `normalised` | rating |
| **W1** | pooled ridge | `normalised` | **deviation** from the labeler-session mean |
| W2 | pooled ridge | + the synchrony candidates | deviation |
| W3 | pooled ridge | + the student's own features over the trailing 30 s and 120 s | deviation |
| W1c | pooled ridge | **causal**: each student standardised by their own past only | deviation |
| T | pooled ridge | the time since the student's first tracked window only | deviation |

**Fixed before the run:** W1 against W0′ (only the target differs), group split, experts and
self-report, each at 98.75%. A gain counts only if it also holds detrended, W1 beats T, and it holds
for each of the three labelers with the most entries.

**Results**, group split, within-session Spearman (95% interval):

| | Experts | Self-report |
|---|---|---|
| Human ceiling (the other experts' ratings in force, on the same entries) | **0.137** [0.083, 0.180] | **0.271** [0.219, 0.323] |
| W0, the current model | 0.079 [0.052, 0.108] | 0.058 [0.005, 0.110] |
| **W0′** | **0.075** [0.043, 0.102] | **0.056** [0.003, 0.108] |
| **W1** | **0.077** [0.048, 0.102] | **0.024** [−0.030, 0.078] |
| W2 | 0.077 | 0.003 |
| W3 | 0.082 | 0.037 |
| W1c (causal) | 0.076 | 0.027 |
| T (time only) | 0.011 | 0.018 |
| **W1 − W0′** (98.75%) | **+0.002 [−0.003, +0.007]** | **−0.032 [−0.059, −0.004]** |
| W1 − W0′, detrended | +0.001 | −0.032 |
| W1 − T | **+0.066 [+0.043, +0.086]** | +0.006 [−0.044, +0.053] |
| W3 − W1 (detrended) | +0.005 (−0.000) | +0.013 (+0.012) |
| W1c − W1 | **−0.001 [−0.009, +0.005]** | +0.003 [−0.028, +0.038] |

On the experts' labels, W1 against W0′ per labeler: labeler_01 +0.006, labeler_03 +0.003, labeler_04
−0.012. The activity split agrees: on the experts' labels W1 and W0′ both score 0.070, and on the
self-report W1 is lower (−0.020); there the current model, with its activity gate, is ahead of the
pooled ridge (W0 0.088, +0.018).

- **The test is not supported.** On the experts' labels, training on the deviation ties training on
  the rating (+0.002, a tight interval around 0), and labeler_04 goes the other way. On the
  self-report it is **worse** (−0.032, its interval excludes 0): a self-report session has about 10
  entries, so subtracting its noisy mean adds noise to every target.
- **The within-session skill is real, not drift.** Detrending leaves every score in place (experts W1
  0.077 → 0.078), time alone gives 0.011, and every feature arm beats it (+0.066, firm).
- **More inputs add nothing.** Synchrony (W2) and longer context (W3) are within 0.005 of W1, and W3's
  +0.005 disappears after detrending.
- **The causal version loses nothing** (W1c − W1: −0.001): standardising each student by their own
  past only, as a live system would, ranks their moments as well as using the whole session.
- **Models reach about 55–60% of human agreement within a session** on the experts' labels
  (0.075–0.082 against 0.137), and about 20% on the self-report (0.056 against 0.271). Over all
  entries this is lower than §7's re-scoring suggests (0.10–0.12 against the consensus), which counts
  only the entries where the experts' consensus is defined.

**Limit.** For 7 of the 18 group-split fits, the chosen ridge strength was the strongest tested (10⁵),
with the inner score still rising by about 0.002–0.004 from 10⁴. Stronger settings converge to a limit,
so at most a few thousandths are left, for W1 and W0′ alike.

## 7. The models against the experts' consensus

`python -m scripts.analysis.consensus_rescoring` (experiment 10's saved held-out predictions, group
split, expert entries; no model is trained). Each prediction is scored against the entry's own rating
and against the **consensus**: the mean of every expert's rating in force at the entry's time on the
same student (all experts, or the entry's own labeler left out). Rating tracks are rebuilt from the
saved entries, which lack moments when a student was not tracked: an approximation. A median of 3
experts are in force at an entry; the consensus has SD 0.511 against 0.812 for single ratings.

**Human yardstick:** an entry's own rating against the other experts' consensus, Spearman **0.156**
(experiment 06: 0.143).

| Arm | Own rating | Consensus (all) | Consensus (others) | Within student: own → consensus | Between students: own → consensus |
|---|---|---|---|---|---|
| `base` | 0.055 | 0.066 | 0.047 | **0.061 → 0.104** | **−0.042 → −0.106** |
| `agglomerative` | 0.065 | 0.074 | 0.049 | 0.056 → 0.094 | +0.044 → −0.045 |
| `hdbscan` | 0.056 | 0.067 | 0.048 | 0.060 → 0.102 | −0.036 → −0.103 |
| `prototype` | 0.058 | 0.069 | 0.048 | 0.059 → 0.099 | −0.004 → −0.073 |
| `sync` | 0.058 | 0.071 | 0.051 | 0.063 → 0.107 | +0.015 → −0.061 |
| `sync+agglomerative` | 0.063 | 0.072 | 0.046 | 0.057 → 0.094 | +0.054 → −0.037 |
| `sync+hdbscan` | 0.058 | 0.071 | 0.050 | 0.062 → 0.105 | +0.017 → −0.062 |
| `sync+prototype` | 0.059 | 0.071 | 0.049 | 0.064 → 0.104 | +0.022 → −0.055 |
| `normalised` | 0.045 | 0.066 | 0.060 | **0.069 → 0.120** | −0.167 → −0.192 |
| `normalised+sync` | 0.048 | 0.068 | 0.059 | 0.065 → 0.110 | −0.114 → −0.163 |
| `normalised+sync+agglomerative` | 0.055 | 0.069 | 0.051 | 0.059 → 0.100 | −0.034 → −0.110 |
| `window` | 0.058 | 0.062 | 0.038 | 0.060 → 0.092 | −0.038 → −0.100 |

Constants for scale: MAE **0.618** and RMSE 0.812 on the entries' own ratings; MAE **0.407** and RMSE
0.511 on the consensus.

- **Within a student, every model follows the consensus better than each labeler's own rating:** about
  0.06 becomes about 0.10–0.12. Averaging the experts removes each one's moment-to-moment noise, and
  the features' within-session signal shows more clearly. (`normalised` is best within students,
  0.120.)
- **Between students it goes the other way:** every arm ranks students against the consensus at
  −0.04 to −0.19. What the models carry between students runs against the experts' shared view.
- **Leaving the entry's own labeler out lowers the pooled score** (0.066 → 0.047 for `base`), so part
  of the "consensus" gain is the labeler's own rating inside the mean.
- **The consensus is easier only in scale:** a constant's MAE falls from 0.618 to 0.407 because the
  mean of several ratings varies less. That is why published DIPSER work on a consensus target reports
  small errors; it is not evidence of a better model. Experiment [11b](11b_training_variants.md) trains
  on the consensus and experiment 13 scores against it.

---

## 8. Conclusion

- **The experts' ratings are mostly change within one labeler's view of one student** (85% of their
  variance), not a trend and not a stable difference between students; the student's level explains
  8%, and experts agree on it only weakly (0.23).
- **The self-report is mostly a state** (86% within a student), and **the video shows its changes**:
  the experts follow them at +0.23 within students. The best model follows them at +0.065, an
  expert-trained model at +0.05. This is the one gap left that is not set by the labels.
- **Between students, the features carry none of what the labelers rate.** No feature separates
  students the experts rate differently (0 of 38); entries that look nearly the same in another group
  are rated no more alike than random pairs (−0.002); and what the models do carry between students
  runs against the experts' consensus (−0.04 to −0.19).
- **Part of that is seat.** The raw features and the raw-input models depend strongly on where a
  student sits (head height −0.46, predictions −0.21), while the ratings do not (the pre-registered
  test is not supported) and seat explains only 4% of the experts' agreement. Per-student
  normalisation removes most of it.
- **Within a session, the features carry a little:** the experts' ratings follow a student's own
  movement (27 of 35 features, residual flow +0.06–0.08), look-alike moments agree beyond time
  (+0.03 to +0.08), and models reach 55–60% of human agreement within a session on the experts'
  labels, 20% on the self-report.
- **Training on the within-session part does not help** (the pre-registered test: +0.002 on the
  experts, −0.032 on the self-report), and a causal version loses nothing.
- **Further gains need new information in the input** (the face, expression, where the student looks),
  not new models or targets on these features. Experiment [12](12_emotion.md) tries facial emotion.

**Not run:** a self-consistency check over a wider window around each entry; a person-level analysis
across activities with the models' predictions.

---

## Appendix A: reproducing

```
python -m scripts.analysis.rating_sources                # §1, ~1 min
python -m scripts.analysis.self_within_student           # §2, from ablation/ablation_predictions.csv.gz
python -m scripts.clustering.seat_check                  # §3 (results seat_check/)
python -m scripts.clustering.behaviour_profile           # §4 (results behaviour_profile/)
python -m scripts.clustering.feature_similarity --out outputs/experiments/10_clustering_v2   # §5, ~15 min
python -m scripts.clustering.within_session --out outputs/experiments/10_clustering_v2       # §6, ~35 min
python -m scripts.analysis.consensus_rescoring           # §7, ~1 min
```

`seat_check` and `behaviour_profile` are also steps of `python -m scripts.clustering.followups`. Tests,
on synthetic data with known answers: `tests/test_feature_similarity.py`, `tests/test_within_session.py`
`tests/test_seat_check.py` and `tests/test_behaviour_profile.py`.
