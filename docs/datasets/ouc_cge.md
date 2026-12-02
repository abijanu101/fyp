# OUC-CGE: dataset work and data issues

OUC-CGE (Ocean University of China, Classroom Group Engagement) was the first dataset this project looked
at. This document records what it provides, how it is stored, how we read it, and the data issues found.
Why it is *not* our main dataset is argued in the [DCS study](../dcs/01_ouc_cge.md).

Lu et al., *A Video Dataset for Classroom Group Engagement Recognition*, Scientific Data 12:644 (2025).
Videos on OSF (10.17605/OSF.IO/BRD2C); split files and SlowFast configs on GitHub (`OUC-CGE-main`).

## 1. What OUC-CGE provides

Undergraduates doing group work around one round table, filmed from above, in 21 sessions. Every clip has
**one engagement label for the whole group**: low (0), mid (1) or high (2). Raw data, as downloaded
(`Downloads/fyp/OUC-CGE/`):

```
OUC-CGE/
├── Low/                     (capital L; the other two are lower case)
│   ├── low sample/low/view*.mp4          12 sample clips (not in the splits)
│   ├── low-3028(1-1000)/low-3028(1-1000)/view*.mp4      clips, extracted from .7z archives
│   ├── low-3028(1001-2000)/…   low-3028(2001-3028)/…
├── mid/   mid sample/  mid-2041(1-500)/ … mid-2041(1501-2041)/
└── high/  high sample/ high-2636(1-1000)/ … high-2636(2501-2636)/   (some inner folder names use full-width brackets （ ）)
OUC-CGE-main/                (GitHub)
├── train.csv  val.csv  test.csv     one line per clip: "videos/<level>/view<N>.mp4 <label>"
├── configs/Kinetics/…               SlowFast configs (no trained weights)
└── slowfast/  tools/  cal_metrics.py
```

- **Clips are named `view<N>.mp4` inside each level's folders.** The number restarts per level, so a clip is
  identified by level + number (`low_view866`). Our index (`src/datasets/ouc_cge.py`) finds a clip by searching
  the nested archive folders recursively.
- **Labels live only in the split files**, as the number after the path (0 = low, 1 = mid, 2 = high). The folder
  a clip sits in always agrees with its label.
- **No session, camera, group or person ID is published.** Nothing says which clips come from the same recording.

### 1.1 Clips and runtime

Measured with `python -m scripts.ouc_cge.audit` → `outputs/ouc_cge/data/clips.csv` (one row per clip).

| | low | mid | high | **All** |
|---|---|---|---|---|
| Clips in the split files | 3,028 | 2,041 | 2,636 | **7,705** |
| Decodable | 3,028 | 2,041 | **2,520** | **7,589** |
| Train / val / test (decodable) | 2,396 / 307 / 325 | 1,653 / 199 / 189 | 2,013 / 257 / 250 | 6,062 / 763 / 764 |
| Total duration | 5.10 h | 3.99 h | 4.73 h | **13.8 h** |
| Clip length: median (min–max) | 5.4 s (0.4–15.1) | 5.5 s (4.5–15.2) | 5.4 s (0.07–180) | 5.4 s |
| Size on disk | 10.3 GB | 9.0 GB | 9.7 GB | 29.0 GB |

- **Clips are not 10 s.** The paper says 10-s clips; the median is 5.4 s (5th–95th percentile 4.0–10.7 s).
- **Very short clips are almost all low:** 305 of the 341 clips under 3 s are low; none is mid.
- **Frame rate:** 30 fps in 7,204 decodable clips; 22–29 fps in most of the rest; 9 under 20 fps
  (`high_view1394`: 180 s at 0.73 fps; `high_view1898`: 47 s at 1.8 fps).
- **Resolution:** 1920×1080 in 6,774 clips (89%), then 1280×720 (355), 854×480 (224), 1064×598 (180) and
  1092×614 (56). The paper describes 1280×720 cameras. **1064×598 occurs only in low, 1092×614 only in high, and
  every mid clip is 1920×1080** (DCS §2.1).

## 2. How the labels were made (from the paper)

- 17 undergraduates, **16 women and 1 man**, aged 23–24; groups of 7–9, re-drawn each session.
- 70% of activities were **designed to elicit a level** (e.g. a 15-min slideshow without interaction for low,
  role-play debates for high); teacher prompts "induce state transitions"; 30% open.
- One certified expert labelled every clip; a second double-coded 20%: Cohen's κ 0.75. The ground truth was also
  "derived from the structured instructional design". Only the final label per clip is released.
- Rubric: **low** = most of the group disengaged (eyes barely open, yawning, slumped); **mid** = leaning forward,
  head often on one hand, neutral; **high** = leaning forward intently, taking notes, listening, positive.

## 3. How we use it

- **Index and video reader** (branch `ouc-cge-benchmark`): `src/datasets/ouc_cge.py` turns the split files into
  clips (`SessionKey = ("ouc_cge", level, viewN)`); `src/ingestion/video.py` reads mp4 with OpenCV and subsamples to
  5 fps (DIPSER's rate) so tracker and motion settings keep their meaning. Config: `configs/ouc_cge.json`.
- **One window per clip** (the label unit). Short clips: `ouc_cge.min_duration_s` = 1 s drops the 116 undecodable
  clips; tracklets need 3 s, so 341 clips under 3 s produce no tracklet.
- **Not used:** the context gate and expert mixture (no activities), per-labeler models (one label per clip),
  manual boxes (no identities needed: the label is for the whole group).
- **Evaluation must not use the official split alone** (§5). The DCS builds "scene" groups from thumbnails
  (`outputs/dcs/ouc_cge/clips_scenes.csv`) for a scene-held-out split; a proper session split needs the authors' IDs.
- **The pipeline has not been run on the full dataset** (parked until the baseline is frozen; run request in
  [`docs/ouc_cge/RUN_REQUEST.md`](../ouc_cge/RUN_REQUEST.md)).

## 4. Camera views and rooms

The paper describes three cameras (front, side, back). Clips do not say which camera they come from. By eye there
are about **three rooms** (a lab with a dark blue wall, a white room with a dark door, a room with long desks and a
blackboard), filmed from high up. The same people and clothes appear across sessions and in all three levels.
Thumbnail clustering finds 40 "scenes"; the 20 largest are shown in
[`t5_scene_examples.jpg`](../dcs/figures/ouc_cge/t5_scene_examples.jpg).

## 5. Data-quality issues found

| Issue | Where | Effect | Handling |
|---|---|---|---|
| 116 clips undecodable, all high | 112 in `high-2636(1001-2000).7z` (report 4 frames despite 1.4–8 MB); 4 in `high-2636(2501-2636)` ("moov atom not found") | high has 2,520 usable clips, not 2,636 | excluded (`min_duration_s` = 1 s). Bytes match the archive CRC32: defect is in the published data |
| Placeholder row | `test.csv`: `videos/anonymity/a.mp4` | matches no clip | skipped; original kept as `test_original.csv` |
| Clips ~5.4 s, not 10 s; short clips almost all low | all levels | clip length predicts the label | report the file-property shortcut (§6) |
| Five resolutions; two occur in one level only | 1064×598 (low), 1092×614 (high), mid all 1080p | resolution predicts the label | resize everything to one size before features |
| Very low frame rates | `high_view1394` (0.73 fps), `high_view1898` (1.8 fps), 9 clips < 20 fps | odd clips | kept; measured per clip |
| Stray file | `7.mp4` in a low archive | none | ignored |
| No session/camera IDs; per-clip shuffled split | official split | **near-duplicate clips in train and test** (30% of test clips) | scene-held-out split for any claim |
| Paper inconsistencies | paper | 7,705 vs 7,057 clips; "10 s" vs 5.4 s measured; 12 h 50 min vs ~21 h implied | noted |
| Mixed folder casing and bracket characters | `Low/`, `（1001-2000）` | breaks naive path building | recursive lookup |
| Two copies of some archives | `.7z` next to extracted folders | 29 GB + archives on disk | none |

## 6. Shortcuts to beat before trusting any result

Measured in the DCS ([full study](../dcs/01_ouc_cge.md) §2, §4):

| Model (never sees engagement) | Test result on the official split |
|---|---|
| Always "low" | accuracy 0.42, macro-F1 0.20 |
| File properties (length, fps, size, bytes/s), random forest | macro-F1 **0.57** |
| 16×9 thumbnail of one frame, random forest | accuracy **0.97** |
| Same, with whole scenes held out (6 groups) | macro-F1 0.53 |

Any model on OUC-CGE must be reported against these, on a scene-held-out split, with all clips resized to one resolution.

## 7. Human check of the labels

Blind kit `classroom_attention_fyp/dcs/ouc_cge_blind_kit/` (60 clips, 20 per level, labels hidden;
`scripts/dcs/ouc_cge_blind_kit.py`). Rater 1 (Hareem): **38% agreement with the label, κ 0.08**; mid and high
reversed (mid clips rated high 15/20). Rater 2: pending.
