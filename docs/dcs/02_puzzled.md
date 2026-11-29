# DCS 2: PUZZLED (secondary dataset, lighter study)

**DCS = Dataset Comparison Study.** Index: [README](README.md). Status: first draft, 28 Nov 2026.

## In one paragraph

PUZZLED is tiny (10 students, one lecture) and online, but it is the only free dataset we found that,
like DIPSER, has **both a self-report and several observers** on the same video. That makes it a fair
second test of DIPSER's most uncomfortable result: **observers barely agree with each other
(α ≈ 0.09), and saying "OK" every second matches the student better than the observers do.**
The same thing happened on DIPSER (repo experiment 06). So weak attention labels look like a property
of judging attention from video, not a flaw of one dataset.

## 1. What it is

| | |
|---|---|
| Source | *PUZZLED: Watching Students Watching Educational Videos*, University of Edinburgh. Cite: Linson, Xu, English, Fisher, AIED 2022 |
| Setting | Online, asynchronous. A webcam films one volunteer watching the same 9:35 lecture |
| Size | 10 videos (.webm, 1280×720, ~10 min, 2.1 GB) + the lecture video |
| Labels | OK / Challenged / Lost / Bored, as change points ("from second t, the label is X") |
| Labellers | **Annotator 0 = the student, live, while watching** (by looking away to a labelling panel); annotators 1–3 = three researchers, afterwards |
| Access | Free, direct download, no form |
| Scripts | `classroom_attention_fyp/dcs/puzzled_labels.py` (labels), [`scripts/dcs/puzzled_video.py`](../../scripts/dcs/puzzled_video.py) (movement test), [`scripts/dcs/puzzled_examples.py`](../../scripts/dcs/puzzled_examples.py) (figure) |

**Words used here.** *Krippendorff's α* = a 0-to-1 agreement score that removes agreement by luck
(1 = perfect, 0 = no better than chance; ≥ 0.67 is the usual bar for usable labels). *Cohen's κ* = the same idea for two raters.

## 2. What we measured

### 2.1 Labels (per second over the 575-s lecture)

| | Student | Researcher 1 | Researcher 2 | Researcher 3 |
|---|---|---|---|---|
| Entries | 134 (9 videos) | 137 | 171 | **487** |
| Entries per minute | 1.6 | 1.4 | 1.8 | **5.1** |
| Time OK / Challenged / Lost / Bored | 84 / 16 / **0** / **0**% | 58 / 40 / 0.5 / 1.3% | 87 / 13 / 0 / 0% | 70 / 29 / 0.2 / 0.6% |

- **Researchers' agreement: α = 0.094** (nominal), 0.087 (ordinal), 0.091 for "struggling vs OK". Adding the student: 0.107.
- Pairwise κ 0.07–0.18. Raw agreement looks high (59–78%) only because everyone says OK most of the time.
- **Researchers' majority vote vs the student: 76.9%. Saying "OK" every second: 83.8%.** A constant beats the observers at matching the student. Per video the majority-vs-student agreement ranges from 65% to 94%.
- **"Lost" and "Bored" are almost never used** (student: never; researchers ≤ 1.3%). In practice the dataset has 2 classes, OK vs Challenged.
- **One rater dominates:** researcher 3 made 61% of the researchers' entries, at 3.5× the others' rate (in DIPSER, labeler_01 made 61.5%).
- **One video has no student labels** (164008493608).

![OK vs Challenged](figures/puzzled/puzzled_ok_vs_challenged.jpg)
*Left: a second when all four labellers say OK. Right: a second when the student says Challenged (the three
researchers' labels at that second are written in the header, O/C/L/B). From one frame, the two columns are hard to tell apart.*

### 2.2 The videos themselves
- All 10 open at 1280×720, but the file headers are broken (they claim 1000, 30 or 12.5 fps and impossible
  frame counts): these are browser recordings. Time must come from each frame's own timestamp.
- **Real frame rates differ a lot:** 7,217 to 17,389 frames for ~577 s, i.e. about 12.5 to 30 fps.
- **One video (163949565032) runs to 1,170 s,** about twice the lecture length, and **its labellers used two
  different clocks:** the student's entries stop at 556 s (lecture time), but the researchers' run to 649, 1,101 and
  1,159 s (the stretched video's own time; 64 entries beyond 575 s). Our per-second analysis cuts at 575 s, so for this
  one video it compared mismatched timelines. **Re-run without it (29 Nov): researchers' α 0.093 (was 0.094); majority
  vs student 77.4%; constant "OK" 82.4%. The conclusions do not change.**

### 2.3 Does the student's live labelling show in the video? (inconclusive)
The student labelled by looking away to a panel, so we expected a visible movement at each student entry.
We measured whole-picture movement every 0.25 s and averaged it around all 134 student entries, and, as a
control, around the 795 researcher entries (researchers labelled afterwards, so their entries should not
cause movement).

![Movement around entries](figures/puzzled/puzzled_movement_around_entries.png)

Result: a small bump about 1.5 s **after** student entries (z 0.58), but also a bump just **before**
researcher entries (z 0.47), and random times reach z up to 0.51 at a single point. So **we cannot claim
the labelling is visible** from this test. Whole-picture movement is a crude measure (a glance with the
eyes only barely changes the picture); a gaze or head-pose measure would be the proper test. The researcher
bump hints that observers tend to mark a change when the student moves, which is worth checking later.

## 3. Pros and cons

| Pros | Cons |
|---|---|
| Free, direct download | Tiny: 10 students, ~96 min, one lecture |
| Self-report + 3 observers on the same seconds (same design as DIPSER) | Online, one face; no classroom, no group |
| Per-second change-point labels | Effectively 2 classes; heavily OK |
| | Broken video headers; one video twice as long; one video without student labels |
| | Live self-labelling may disturb the student (and possibly the video) |

## 4. What it means for us
PUZZLED cannot train or test our system (wrong setting, far too small). Its value is as **independent
evidence**: with the same "student + observers" design, observers again agree at chance level and lose to
a constant. That supports how we read DIPSER: its weak labels are expected for this task, and DIPSER at
least lets us measure that, while OUC-CGE (one label per clip, see [OUC-CGE](01_ouc_cge.md)) does not.
