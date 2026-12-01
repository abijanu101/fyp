# Experiments

Records of what we did to the data and the components, why, and what we found. Where
`docs/guide/` explains how the code works, these documents explain the decisions behind it and
the evidence for them. They are the raw material for the write-up.

**The story so far.**
- 01–03 build and tune the components: the dataset, the person detector, the tracker. (The SCB
  behaviour detector was integrated and checked, not experimented on; that record is in guide
  Chapter 5.)
- 04 runs the whole pipeline on six sessions: at chance, but the features carry some signal.
- 05 moves training and evaluation to each labeler's own entries.
- 06 runs it at full scale and measures the labels. The labels allow little (a human ceiling barely
  above chance), and the model underfits with every classical decoder. That points at the
  features.
- 07 tunes k for k-NN, the most spread-out decoder in 06, on 06's input.
- 08 tries dimensionality reduction (PCA, and dropping the class context) with logistic regression,
  the random forest and 07's k-NN. Nothing moves the result by more than ±0.02: the limit is the
  signal in the input, not how it is transformed.
- 09 therefore adds new information: where each student's head points (visual focus of attention,
  VFoA), estimated from the classroom cameras. It also tries two strategies against the class
  imbalance that keeps every model near the middle of the scale: scale shrinking (1–2 LOW, 3 MID,
  4–5 HIGH) and filtered training data (each level's entries kept with a set probability).
- 10 is in three parts, all from one run. 10a describes each student against the class (synchrony
  and dynamic clustering): the groups are real, but they move the ranking by at most 0.01. 10b
  normalises each student's inputs against their own track: it stops the self-report ranking
  backwards, but only brings it to chance. 10c asks where the signal is: a little within a session,
  none between students.
- 11 is in two parts. 11a gathers the class imbalance: it is not what limits the models, but it hid
  that their output never used the scale; cut points per labeler turn the same scores into 1–5
  ratings with real agreement. 11b trains differently (an ordinal model, the experts' consensus as
  target) or adds body posture: none beats the cut points.
- 12 adds the students' facial emotion (DIPSER's DeepFace output from the desk cameras): no gain
  for the experts, and only a correction toward chance for the self-report.
- 13 goes after the only signal left, change within a session: in a first run a sequence model over
  the seconds before each rating ties the reference (QWK about 0.10 again). Faults found afterwards
  are fixed, and it is to be run again.

| # | Document | Status |
|---|---|---|
| 1 | [DIPSER: dataset work and manual annotation](01_dipser.md) | current; the label analysis is in experiment 06 Part 1 |
| 2 | [Person detection](02_detection.md) | done: D2 sets `detector.conf` 0.1098, the highest threshold that keeps every student within 10 recall points of the floor on augmented footage (0.22 lost 22); D3 (the pose model as detector, 1-point criterion, for experiment 09) sets 0.0535, at the floor; BoT-SORT's own `track_low_thresh` (0.1745) is the effective floor in the tracked pipeline |
| 3 | [Multi-object tracking](03_tracking.md) | done: T2 picks BoT-SORT + ReID + CMC (0.930 IDF1 on augmented data, against 0.914 without ReID and 0.877 for StrongSORT); T3 re-tunes it for experiment 09's pose detector (0.901 IDF1, coverage 0.982 against T2's 0.958; `track_low_thresh` rose to 0.2373, so the low detector threshold does not reach the tracks) |
| 4 | [The first full-length run: six sessions, end to end](04_six_session_run.md) | short: every stage runs at full length, at about real time (185 ms per frame); engagement at chance, in a design that cannot test the models fairly (one session per activity); the features carry a consistent within-session signal (class motion against attention) that the models do not use. Led to per-labeler training (05) and the full-scale run (06) |
| 5 | [Per-labeler training: first runs on the six sessions](05_per_labeler.md) | short: the per-labeler path runs; at chance by construction; one expert made 59% of the entries; constant 3 has the lowest MAE; a six-session augmentation gain that 06 does not confirm |
| 6 | [The labels and the full pipeline](06_full_pipeline_and_labels.md) ([config](06_full_pipeline_and_labels.json)) | **frozen**: the labels set a low ceiling (Krippendorff's α −0.06 to +0.04 on every unit and interpolation; the other experts predict an entry at AUC 0.564 and no human combination beats constant 3 on MAE); the model predicts 3 for 96% of entries (AUC 0.527, MAE 0.674 against constant 3's 0.619) and underfits, with logistic regression, a random forest or k-NN (SVM dropped as too slow). Includes the label analysis promised in row 1, perspectivism, and interpolation |
| 7 | [k-NN tuning: which k?](07_knn.md) ([config](07_knn.json)) | **frozen**: a larger k generalises better (test Spearman 0.017 at k 1, 0.038 at k 5, 0.083 at k 500); k = 500 chosen (k 1,000 degenerates for the smallest labeler); still below logistic regression; the self-report at chance for every k |
| 8 | [PCA and dimensionality reduction](08_pca.md) ([config](08_pca.json)) | **frozen**: the vector (95 inputs, every column against every labeler: the features look fine for what the labels allow, optical flow tracking the experts at ρ ≈ 0.08). PCA helps no model (logistic regression, the forest, k-NN at k = 500 and k = 5; PCA 5 worst everywhere); the 27 per-student columns alone tie or beat all 95, so the class context goes. Every arm within ±0.02, below the experts' mean, the self-report at chance: the limit is the input's information |
| 9 | [Visual focus of attention, and class-imbalance strategies](09_vfoa.md) ([config](09_vfoa.json)) | done (24 November): head direction from the context cameras (pose model as the detector, 9 head-pose columns) moves the experts' ranking by at most 0.01 and leaves the self-report at chance; scale shrinking and filtered training data widen the predictions without improving the ranking; k-NN regression beats the k-NN classifier at the same k but not logistic regression. 176 runs |
| 10a | [Class-relative features: synchrony and dynamic clustering](10a_clustering.md) ([config](10_clustering.json): 09's, unchanged; [settings](10_clustering_settings.json)) | done (27 November): students move together on all 10 channels and the groups persist, but describing a student against the class moves the experts' ranking by at most +0.01–0.016 (agglomerative clustering; the pre-registered `sync+agglomerative` test is not supported). Synchrony lifts the self-report from below chance to chance. Constant 3 keeps the lowest MAE |
| 10b | [Per-student normalisation of the inputs](10b_normalisation.md) (the same run) | done (27 November): normalising each student's columns against their own track takes the self-report from below chance to chance (+0.115, pre-registered, supported): a fix to the baseline, not a gain; it costs the experts about 0.01. Raw head pose and seat are what reverse across groups |
| 10c | [Where the signal is: within a session, not between students](10c_within_between.md) (analyses after the run) | done (1 December): 85% of the experts' rating variance is change within one labeler's view of one student; the self-report is mostly a state (86% within a student) that the experts can see (+0.23) and the models barely follow (+0.065). Between students the features carry nothing the labelers rate (no feature separates students; look-alikes rated as random), and seat explains little of the experts' agreement. A model trained within the session does no better (pre-registered, not supported) |
| 11a | [Class imbalance and the 1–5 output: cut points per labeler](11a_cut_points.md) ([config](11_class_imbalance.json): 10's, unchanged) | done (28 November): the imbalance sits in the tails (4s and 5s are 16% of expert entries, 1s absent) and is not what limits the models; rounded, they answer 3 for 96% of entries with no agreement (QWK 0.000). Cut points per labeler on the same scores give QWK 0.10 (about 75% of another expert's 0.138), macro-F1 0.29 against 0.17, every class predicted; no gain on the self-report. Report QWK, macro-F1 and balanced accuracy; MAE favours a constant 3 |
| 11b | [Other training: an ordinal model, a consensus target, body posture](11b_training_variants.md) (the same config) | done (29 November): an ordinal model ties ridge (−0.002), the experts' consensus as target is worse (−0.038), body posture adds at most +0.005 (QWK 0.110, not supported). The ceiling with these inputs is QWK about 0.10–0.11 |
| 12 | [Facial emotion as inputs](12_emotion.md) ([config](12_emotion.json): 10's, unchanged) | done (29 November): DIPSER's per-frame DeepFace emotion from each student's desk camera, added to experiment 10's inputs, does not help the experts (raw −0.013, worse; normalised per student −0.004). On the self-report the normalised version is supported (+0.061) only as a correction: it pulls a backwards model toward chance (QWK −0.087 → −0.026), and emotion alone is at chance. No emotion column moves with the ratings by more than 0.04 within a session |
| 13 | [Temporal context, a subject split and a consensus target](13_temporal.md) ([config](13_temporal.json): 10's, unchanged) | first run done (29 November), **to be run again**: an audit (1 December) found faults, now fixed (§6): the subject split's cut points used held-out ratings, the sequence inputs were normalised over the whole session (not causal), G2 did not start from the reference. First run: a GRU over the 10 s before each entry ties the reference on the group split (QWK 0.099 against 0.104); the gated version is slightly worse (−0.014, not supported). The rerun adds a shuffled-order GRU to isolate order in time |

**Delayed (18 November 2026).** The original plan after 08, kept here so the work is not lost; it
will likely change once 09 shows what new information buys.
- **Mixture of experts against a single decoder.** A gate predicts the instructional activity from
  scene features and weights activity-specific experts. Its one full-scale run tied with a single
  decoder (expert-entry AUC 0.526 against 0.527, results `38c985c0f859` / `c5341cb6385e`, archived
  with 06). To be redone on whichever input wins.
- **Dynamic-clustering synchrony features** (guide 15). Class-relative features: the student
  against the rest of the class (option 0, the baseline any clustering must beat), threshold-based
  agglomerative clustering, and a prototype codebook fitted per fold. Needs the per-track CFMU
  contract change (guide 15 §15.7). Head direction from 09 is its natural input: the classroom
  synchrony in the literature is head-rotation synchrony.

Status as of 18 November 2026. Augmentation is covered in 06 §2.3 (one copy changes nothing; heavier augmentation not pursued). From experiment 06 on, each document has its frozen config next to it
(`NN_name.json`): run its commands with `--config docs/experiments/NN_name.json`.

**Limits shared by every experiment** (stated after the audit of 1 December 2026):
- **The front end was tuned on the same recordings.** The detector threshold and tracker settings
  (experiments 02–03) were searched on all 52 recordings, including the manual boxes of groups that
  are later held out. The group-held-out results therefore describe rating models on a front end
  tuned on these classrooms, not a fully end-to-end result on a new classroom. That would need the
  front end tuned inside each outer fold, or on a separate calibration set. The tracking scores
  also rest on static manual boxes, not frame-by-frame annotation.
- **Cut points per labeler are retrospective** (experiment [11a](11a_cut_points.md) §2): they rank a held-out group's
  scores together.
- **The per-entry metrics do not score the exported graph.** The graph averages students per
  labeler, then takes the median over labelers; `scripts/analysis/curve_score.py` scores that curve
  against a classroom-level reference built the same way. Not yet run on the full data.

Conventions: every number states the configuration or command that produced it; anything not
yet verified on data says so.
