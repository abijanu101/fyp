# Hossen & Uddin "Students Attention Detection Dataset": dataset work and data issues

A public table of numbers extracted from students' webcams during online classes, with one label per row
(attentive / inattentive). We audited it as an example of a "feature-table attention dataset". It has no video and
is not used by the pipeline.

Hossen & Uddin, *A dataset for assessing real-time attention levels of the students during online classes*,
Data in Brief 51 (2023) 109771. Data: Mendeley Data, DOI 10.17632/smzggbnkd2 (versions 1–3). Downloaded 27 Nov 2026
to `Downloads/fyp/HossenUddin_Attention/`. Script: `classroom_attention_fyp/dcs/hossen_audit.py`
→ `dcs/outputs/hossen_uddin/summary.json`.

## 1. What it provides

Webcam frames (20 fps) from online classes were run through face, hand, head-pose and phone detectors; each row is
one frame's detector outputs plus a label (0 = attentive, 1 = inattentive). **No video, no images, no student or
session ID.** As downloaded:

```
HossenUddin_Attention/
├── v1_attention_detection_dataset_v1.csv    version 1 (2023, the paper's data)
├── v2_attention_detection_dataset_v1.csv    identical copy of v1 (same MD5)
├── v2_attention_detection_dataset_v2.csv    version 2 (Dec 2024)
├── v3_attention_detection_dataset_v1.csv    identical copy of v1
├── v3_attention_detection_dataset_v2.csv    identical copy of v2
└── v3_attention_detection_dataset_v3.csv    version 3 (Aug 2026)
```
Each Mendeley version re-ships the earlier files, so there are **three distinct tables in six files**.

**Columns, v1 and v2 (17):** `no_of_face, face_x, face_y, face_w, face_h, face_con, no_of_hand, pose, pose_x,
pose_y, phone, phone_x, phone_y, phone_w, phone_h, phone_con, label`.

**Columns, v3 (38):** face presence and box, eye / nose / mouth points, face confidence, hand count and positions,
`hand_obj_interaction`, head pose (pitch / yaw / roll), phone presence and position, `gaze_on_screen`,
`gaze_direction`, gaze point, pupil positions, `label`.

### 1.1 Size

| | v1 (paper) | v2 | v3 |
|---|---|---|---|
| Rows × columns | 4,000 × 17 | 6,000 × 17 | 6,244 × 38 |
| Label 0 / 1 | 2,314 / 1,686 | 3,369 / 2,631 | 3,244 / 3,000 |
| Missing values | 0 | 0 | 1,438 |
| Exact duplicate rows | 30 | 119 | 1 |

v2 = v1 + 2,000 new rows. **v3 is a different table under the same name and DOI** (new features; ≤ 7% of rows match
v1/v2 on the six shared columns).

## 2. How the labels were made

The paper describes v1 only. The label behaves like a rule over the features: a decision tree of depth 3 on v1
("phone detected and large → inattentive; head turned (pose_x ≤ −8 or pose_y ≤ −8.5) → inattentive; else attentive")
reproduces 92% of labels, depth 5 reproduces 99%. We have not confirmed from the paper's text whether the labels were
produced by such a rule; if so, a model trained on them learns the rule back.

## 3. How we use it

Not at all in the pipeline (no video, no classroom). In the DCS it illustrates (a) attention defined as "face visible,
facing the camera, no phone", (b) labels that a short flowchart reproduces, and (c) version drift under one DOI.

## 4. Data-quality issues found

| Issue | Where | Effect | Handling |
|---|---|---|---|
| Three different tables under one DOI and name; earlier files re-shipped in later versions | Mendeley v1–v3 | results "on this dataset" are not comparable unless the version is named | always name the version |
| No video, frames, student or session ID | all | can't relabel, inspect, check demographics or split by student; consecutive 20-fps frames from one student can sit in train and test | none possible |
| Labels reproducible by a 5-question tree (v1: 99%) | v1, v2 | label probably rule-made → circular | check the paper's labelling section |
| Exact duplicate rows | v1 30, v2 119 | small leakage between folds | deduplicate |
| 1,438 missing values | v3 | – | impute or drop |
| v3 undocumented | v3 | new features not described in the paper | treat as a separate dataset |
