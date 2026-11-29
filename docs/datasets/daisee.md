# DAiSEE: dataset work and data issues

DAiSEE (Dataset for Affective States in E-Environments, IIT Hyderabad) is an online, one-person-per-clip
dataset. We studied it as a comparison dataset; it is not used by the pipeline. This document records what it
provides, how it is stored, how we read it, and the data issues found. The analysis is in the
[DCS study](../dcs/03_daisee.md).

Gupta, D'Cunha, Awasthi, Balasubramanian, *DAiSEE: Towards User Engagement Recognition in the Wild*, arXiv 1609.01885.

## 1. What DAiSEE provides

Students watching two videos (one educational, one recreational, 20 min in total) at a computer, filmed by
its webcam, in dorm rooms, labs and libraries. The footage is cut into 10-s clips. Every clip has four labels,
each 0–3 (very low, low, high, very high): **Boredom, Engagement, Confusion, Frustration**. Raw data, as
downloaded (Kaggle mirror `olgaparfenova/daisee`, 15.5 GB → `Downloads/fyp/DAiSEE/DAiSEE/`):

```
DAiSEE/
├── DataSet/
│   ├── Train/<person>/<clip>/<clip>.avi|.mp4        e.g. Train/110001/1100011002/1100011002.avi
│   ├── Validation/…   Test/…
│   └── Train.txt  Validation.txt  Test.txt           clip file names per split
├── Labels/
│   ├── AllLabels.csv                                 ClipID,Boredom,Engagement,Confusion,Frustration
│   └── TrainLabels.csv  ValidationLabels.csv  TestLabels.csv
├── GenderClips/Females  GenderClips/Males            plain text lists of clip file names (not folders)
├── README.txt   extractFrames.py (ffmpeg)   hog.py
```

- **Person ID = the first 6 digits** of the clip ID; the rest numbers the clip (`1100011002` = person 110001, clip 1002).
  The README warns of "holes" in the numbering from data cleaning.
- **Labels are one row per clip**, integers 0–3. The header of `AllLabels.csv` has a trailing space
  (`"Frustration "`); strip column names before use.
- **The split is by person** (README: "each folder inside Test contains all the videos of a particular individual").

### 1.1 Clips and runtime

Measured by `classroom_attention_fyp/dcs/daisee_audit.py` → `dcs/outputs/daisee/clips.csv`.

| | Train | Validation | Test | **All** |
|---|---|---|---|---|
| People (folders) | 70 | 22 | 21 | **113** |
| Clips | 5,482 | 1,720 | 1,866 | **9,068** |
| Clips with a label | 5,482 | 1,720 | 1,784 | **8,986** |
| Duration | 15.2 h | 4.8 h | 5.2 h | **25.2 h** |
| Size | 10.3 GB | 2.7 GB | 2.5 GB | 15.5 GB |
| Clips per person: median | 86.5 | 81.5 | 86 | 85 (min 1, max 142) |

- **Every clip is 640×480 at 30 fps and 10 s long** (a few 10.07–10.47 s). The paper filmed at 1920×1080, so the
  published clips were shrunk. All 9,068 open.
- **Two containers:** `AllLabels.csv` lists 8,089 `.avi` and 836 `.mp4` clips. Look up both extensions.
- **No person appears in two splits.**

### 1.2 People

| Source | People | Women / men |
|---|---|---|
| Paper | 112, aged 18–30, students, "Asian" | 32 / 80 (a later ratio 2.13:1 contradicts this) |
| Folders on disk | 113 | – |
| `GenderClips` lists | 111 | 30 / 81 (2,397 / 6,228 clips) |

IDs 400030 and 410030 look like the same man (same glasses, shirt, chair, wall; both in validation), which may
explain part of the mismatch.

## 2. How the labels were made (from the paper)

12,583 ten-second snippets were cut; 9,068 kept. Each was labelled on CrowdFlower by **10 workers** (1,690 in
total). Workers were screened against a "gold standard" set (1,157 snippets labelled by two teams of psychologists);
workers with weighted κ < 0.5 against it were removed, snippets with fewer than 4 remaining votes dropped, and the
votes merged with Dawid–Skene (a vote merge that trusts reliable workers more). **Merged labels matched the gold
standard for 70% of snippets.** Only the merged value is released, so agreement cannot be re-measured.
The paper gives no written definition of the four states.

## 3. How we use it

DAiSEE is a **comparison dataset only** (online, one face, not a classroom). We read clips with OpenCV,
take the person ID from the clip ID, and merge labels from all four label files (no conflicts between them, §5).
DCS scripts: `scripts/dcs/daisee_scan.py`, `daisee_tests.py`, `daisee_contact.py`, `daisee_ids.py`,
`daisee_blind_kit.py`.

## 4. Label distribution

| Level | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| Engagement | 0.7% | 5.1% | 49.4% | 44.8% |
| Frustration = 0 / Confusion = 0 / Boredom = 0 | 77% / 67% / 43% of clips | | | |

95.1% of test clips are engaged (2–3); the test set has 4 clips at engagement 0. "Always 2" scores 49.4% on test,
above two of the paper's models (47.1%, 48.6%) and close to the best (57.9%).

## 5. Data-quality issues found

| Issue | Where | Effect | Handling |
|---|---|---|---|
| Label files disagree on coverage | `AllLabels.csv` lists 8,925 clips; the three split files 8,571; `AllLabels` misses 61 clips the split files have; split files miss 415 that `AllLabels` has (Train 124, Validation 291) | using one file silently drops clips | merge all four files (8,986 labelled; values never conflict) |
| 82 clips with no label anywhere | Test | 1,784 of 1,866 test clips usable | dropped |
| Clip count per split differs between label files and folders | e.g. `TrainLabels.csv` 5,358 rows vs 5,482 Train clips | confusing counts | use folders for the split, merged files for labels |
| Mixed containers | 8,089 `.avi`, 836 `.mp4` | lookups by one extension miss clips | search both |
| Trailing space in a column name | `AllLabels.csv` (`"Frustration "`) | KeyError | strip names |
| People count 113 / 112 / 111 | folders / paper / gender lists | demographics uncertain | report all three |
| Probable duplicate person | 400030 and 410030 (both validation) | slight over-count; no leak | noted |
| Rooms shared across splits | 11 of 15 thumbnail scenes span splits | a model can learn a room a little | room-held-out check changes little (DCS §5.3) |
| Engagement almost constant | 95% engaged in test | accuracy misleading | always report the majority baseline and macro-F1 |
| Licence | Kaggle mirror lists "Unknown" | – | fill the official form; cite the paper |

## 6. Shortcuts to beat

| Model (never sees the clip's content) | Engagement on the official test split |
|---|---|
| Always 2 | accuracy 49.4%, macro-F1 0.17 |
| File properties (all files identical) | macro-F1 0.24 (no shortcut) |
| 16×9 thumbnail, random forest | 51.8%, macro-F1 0.22 |
| The person's usual label (not possible on the official split, shown for scale) | **59.9%** |

The person-independent split is what keeps the thumbnail and "who is it" shortcuts off the official test.

## 7. Human check of the labels

Blind kit `classroom_attention_fyp/dcs/daisee_blind_kit/` (40 clips, 10 per engagement level, ≤ 2 per person per
level). Results: pending.
