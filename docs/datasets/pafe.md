# PAFE: dataset work and data issues

PAFE (Predicting Attention with Facial Expression, KAIST) films students' faces during a one-hour online lecture and
asks them every 40 seconds whether they were focused. We studied it as the dataset with the most direct attention
label. It is not used by the pipeline. The analysis is in the [DCS study](../dcs/06_pafe.md).

Lee, Kim, Park, Kim, Lee, *Predicting Mind-Wandering with Facial Videos in Online Lectures*, CVPR Workshops (CVPM)
2022, pp. 2104–2113. Access: by email request (taeckyung at kaist.ac.kr); received and extracted to
`Downloads/fyp/pafe/` (20 GB).

## 1. What PAFE provides

15 Korean university students, each at home in front of their own webcam, watching an 8-minute demo and then a
1-hour lecture (Andrew Ng's "AI For Everyone", week 1). Every 40 s a ding plays and the student presses a key:
focused, not focused, or skip. Raw data, as received:

```
pafe/
├── README.md                     describes the four files; warns that OpenCV skips repeated frames
├── extract_frames.py             extracts every frame with ffmpeg (-vsync 0) into data/pN/frames/
└── data/pN/                      one folder per student: p0 p1 p3 p5 p8 p10 p11 p15 p21 p22 p35 p40 p42 p49 p50
    ├── recording.mp4             face video: MPEG-2, 640×480, constant 30 fps (calibration + demo + lecture)
    ├── video_timeline.txt        one Unix time per video frame; last line ends with ",end"
    ├── main_log.txt              the experiment program's log: <unix time>,<state>,<event>,…
    └── probe_main_video.txt      the answers (below)
```

**`probe_main_video.txt`** comes in pairs of lines:
```
45166.000000,1622964455.673642,sound      ← the ding: lecture time (ms), Unix time
46468.000000,1622964457.139880,probe,y    ← the answer, 1.3 s later
```
Answers are `y`, `n` or `p`. The paper's options are Focused, Not-Focused (mind-wandering) and Skip; it does not say
which key is which. **We read y = Focused, n = Not-Focused, p = Skip** (inferred; to confirm with the authors).

**`main_log.txt`** records program states (`State.SET_CAMERA`, `CALIBRATION` for the eye tracker, `DEMO_VIDEO`,
`MAIN_VIDEO`, `FINISH`), the camera setting (`cameraCapture,640,480`), the monitor size, the video files played
(`./resources/pre-video.webm`, `./resources/main-video.webm`) and window focus changes (`focus,True/False`).

**Time mapping.** `recording.mp4` has exactly as many frames as `video_timeline.txt` has lines (e.g. p5: 125,093 and
125,093), so frame *i* happened at Unix time `timeline[i]`. With OpenCV, take *i* from each frame's own timestamp
(`i = round(ms × 30 / 1000)`), not from a counter, because OpenCV may skip repeated frames.

### 1.1 Recordings and runtime

| Student | Frames | Recording | Video size | Answers y / n / p | "Not focused" share of y+n |
|---|---|---|---|---|---|
| p0 | 124,005 | 68.9 min | 2.5 GB | 63 / 25 / 0 | 28% |
| p1 | 122,242 | 68.4 min | 0.6 GB | 42 / 13 / 33 | 24% |
| p3 | 122,210 | 68.3 min | 1.0 GB | 72 / **0** / 16 | **0%** |
| p5 | 125,093 | 69.3 min | 2.0 GB | 55 / 28 / 5 | **34%** |
| p8 | 122,923 | 68.7 min | 1.5 GB | 63 / 25 / 0 | 28% |
| p10 | 123,812 | 68.6 min | 0.8 GB | 76 / 10 / 2 | 12% |
| p11 | 122,718 | 67.9 min | 2.4 GB | 46 / 22 / 20 | 32% |
| p15 | 119,563 | 68.4 min | 1.1 GB | 67 / 21 / 0 | 24% |
| p21 | 123,555 | 68.8 min | 0.9 GB | 73 / 15 / 0 | 17% |
| p22 | 123,061 | 68.7 min | 0.9 GB | 86 / 2 / 0 | 2% |
| p35 | 123,813 | 68.6 min | 0.7 GB | 83 / 4 / 0 (**87 answers, 88 dings**) | 5% |
| p40 | 123,274 | 69.3 min | 1.9 GB | 83 / 5 / 0 | 6% |
| p42 | 133,326 | 74.1 min | 1.6 GB | 65 / 23 / 0 | 26% |
| p49 | 124,524 | 68.7 min | 1.3 GB | 87 / 1 / 0 | 1% |
| p50 | 123,142 | 68.8 min | 1.4 GB | 53 / 12 / 23 | 18% |
| **All** | 1.86 M | ~17.2 h recorded, 14.8 h of lecture | 20 GB | **1,014 / 206 / 99** | 17% |

- The lecture lasts **59.3 min for everyone**; 88 dings, one every 40.0 s, starting 45 s in.
- Frame rate: 29.1–30.2 frames per second of recording (constant 30 fps in the file; repeated frames fill gaps).

## 2. How the labels were made (from the paper)

51 students recruited from 7 universities; 37 finished; **15 kept** after removing videos that were too dark,
bright or unstable, people with eye-tracking error ≥ 5°, **2 people who answered "focused" less than 40% of the time
("possibly sleeping")**, and people whose answers disagreed with drowsiness coding. The student answers about the
moment **just before** the ding. The paper's model uses the last 20 s of each 40-s interval and is evaluated with
folds split by participant (AUROC 0.67; gaze-only 0.56).

## 3. How we use it

A **reference dataset** for "can attention be seen from outside, when the label is the student's own word".
`scripts/dcs/pafe_scan.py` reads each video once (movement and brightness every 0.5 s; frames from 20 s before to 5 s
after every ding), `pafe_tests.py` runs the checks, `pafe_examples.py` draws the figures, `pafe_blind_kit.py` cuts the
20 s before each ding for a human check. Results: `outputs/dcs/pafe/tests.json`.

## 4. Data-quality issues found

| Issue | Where | Effect | Handling |
|---|---|---|---|
| Answer keys not documented | `probe_main_video.txt` (`y` / `n` / `p`) | mapping is our inference | ask the authors |
| 1,220 Focused + Not-Focused answers in the files vs ~1,100 in the paper | all | counts don't match the paper | report ours; ask |
| A student who never answers "not focused" | p3 (0 n, 16 p) | may have used skip for "not focused" | keep; flag |
| One answer missing | p35: 88 dings but 87 answers | one probe without a label | skipped |
| OpenCV skips repeated frames | all videos | frame counter ≠ frame index | use frame timestamps (README warns too) |
| Kept students lean "focused" | paper's filtering (< 40% focused removed) | biased label balance (83% focused) | report balance; use AUC |
| Reaction after the ding reveals the answer | all | any window crossing the ding leaks the label (movement after ding: AUC 0.60) | use only video before the ding |
| Students differ a lot (1%–34% not focused) | all | random folds over probes recognise the person (thumbnail AUC 0.75 vs 0.55 on new students) | split by participant |
| Window focus logged but almost never lost | `main_log.txt` (once, p10 at 12 min) | no extra distraction signal | none |
| Program crash on exit | every `main_log.txt` ends with `exception: access violation` | after the lecture; harmless | none |
| Large, uneven video files | 0.6–2.5 GB per student (MPEG-2) | slow to read | one pass, cached results |
