# PUZZLED: dataset work and data issues

PUZZLED (University of Edinburgh) films students watching one recorded lecture and labels how they cope with it,
both by the student (live) and by three researchers (afterwards). We studied it because it has the same
"self-report + observers" design as DIPSER. It is not used by the pipeline. The analysis is in the
[DCS study](../dcs/02_puzzled.md).

Page: groups.inf.ed.ac.uk/vision/DATASETS/PUZZLED. Cite: A. Linson, Y. Xu, A. R. English, R. B. Fisher,
*Identifying student struggle by analyzing facial expressions during asynchronous video lecture viewing*, AIED 2022.
Free for research use, direct download.

## 1. What PUZZLED provides

Ten volunteers, each filmed by a webcam (head and shoulders) while watching the same 9:35 lecture (575 s), online and
alone. Raw data, as downloaded (`Downloads/fyp/PUZZLED/`):

```
PUZZLED/
├── VIDEOS/<video id>.webm        10 webcam recordings (VP9, 1280×720), 164–335 MB each, 2.0 GB in total
├── LABELS/<video id>.csv         label change points, no header: video, annotator, start_seconds, label
└── pzld_lecvid_main.mp4          the lecture itself (848×480, 30 fps, 575.7 s, 80 MB)
```

- **Labels:** 1 = OK, 2 = Challenged, 3 = Lost, 4 = Bored. Each row means "from this second on, this annotator says X";
  a value holds until the annotator's next row. Every video is assumed to start at OK.
- **Annotators:** 0 = **the student**, labelling live while watching by looking away to a labelling panel;
  1–3 = three researchers, labelling the recordings afterwards.
- **Times are in seconds of the lecture** (whole numbers), not video frames (§5 for the exception).

### 1.1 Recordings and runtime

Measured by decoding every video once with OpenCV (`scripts/dcs/puzzled_video.py`; the per-frame timestamps,
because the headers are broken).

| Video | Size | Duration | Frames | Real fps | Label rows (student / R1 / R2 / R3) |
|---|---|---|---|---|---|
| 163904405748 | 220 MB | 577.8 s | 17,377 | 30.1 | 19 / 21 / 26 / 39 |
| 163904657409 | 207 MB | 576.8 s | 14,796 | 25.7 | 6 / 14 / 11 / 34 |
| **163949565032** | 335 MB | **1,169.8 s** | 13,790 | **11.8** | 34 / 19 / 25 / 100 |
| 163965258378 | 194 MB | 576.6 s | 17,305 | 30.0 | 25 / 11 / 15 / 47 |
| 163974758282 | 203 MB | 580.1 s | 13,650 | 23.5 | 8 / 20 / 11 / 94 |
| 164002054426 | 188 MB | 578.1 s | 17,389 | 30.1 | 5 / 7 / 6 / 30 |
| 16400282145 | 164 MB | 578.2 s | **7,217** | **12.5** | 17 / 9 / 15 / 30 |
| 164006412052 | 234 MB | 576.4 s | 16,669 | 28.9 | 8 / 14 / 25 / 36 |
| 164007913498 | 216 MB | 573.9 s | 17,219 | 30.0 | 12 / 13 / 13 / 44 |
| 164008493608 | 177 MB | 577.9 s | 17,350 | 30.0 | **0** / 9 / 24 / 33 |
| **All** | 2.0 GB | ~96 min (lecture time) | 152,762 | 11.8–30.1 | 134 / 137 / 171 / 487 |

- **Headers are wrong** (they claim 1000 fps, 12.5 fps or no duration): browser-style recordings. Read times from each
  frame's own timestamp, never from frame count ÷ header fps.
- **Real frame rates differ:** 12.5 to 30 fps between students.

## 2. How the labels were made

The student labels *while watching*, by looking to a panel and choosing a state. The three researchers watch the
recordings afterwards and mark changes. Researcher 3 makes far more entries (487, 61% of the researchers' entries,
5.1 per minute) than researchers 1 and 2. "Lost" and "Bored" are almost never used (the student: never;
researchers ≤ 1.3% of time).

## 3. How we use it

A **label-reliability comparison** only: we rebuild each annotator's label as a value per second of the lecture
(step function from the change points, start = OK, cut at 575 s) and compute Krippendorff's α and κ, as repeat
experiment 06 does for DIPSER. Script: `classroom_attention_fyp/dcs/puzzled_labels.py`
(results `dcs/outputs/puzzled/puzzled_labels.json`). Video scripts: `scripts/dcs/puzzled_video.py`
(movement around label entries), `scripts/dcs/puzzled_examples.py` (figure).

| Result (per second, 575 s) | All 10 videos | Without 163949565032 |
|---|---|---|
| Researchers' α (nominal) | 0.094 | 0.093 |
| Researchers' majority agrees with student | 76.9% | 77.4% |
| Constant "OK" agrees with student | 83.8% | 82.4% |

## 4. Data-quality issues found

| Issue | Where | Effect | Handling |
|---|---|---|---|
| Broken video headers (fps 1000 / 12.5; no duration; impossible frame counts) | all `.webm` | naive frame→time conversion is wrong | use per-frame timestamps |
| Real fps 12.5–30 between videos | e.g. `16400282145` 7,217 frames for 578 s | uneven sampling | resample by time |
| **Video twice as long, and two clocks** | `163949565032`: 1,170 s; student's labels stop at 556 s (lecture time), researchers' go to 649 / 1,101 / 1,159 s (video time; 64 entries > 575 s) | student and researchers not on the same timeline for this video | analysis cut at 575 s; re-run without it (§3): same conclusions. Align by eye before any frame-level use |
| No student labels | `164008493608` | 9 videos with self-report, not 10 | excluded from student comparisons |
| Live labelling may show in the footage | all (student looks away to a panel) | a model could learn "looking away = label change" | movement test inconclusive (DCS §2.3) |
| Times are whole seconds | all labels | ±0.5 s jitter | fine at per-second resolution |
| "Lost" / "Bored" almost unused | all | effectively 2 classes | report OK vs Challenged |
| One annotator dominates | researcher 3: 487 entries | agreement driven by style | report per annotator |
| Tiny | 10 students, one lecture | no generalisation claims | comparison use only |
