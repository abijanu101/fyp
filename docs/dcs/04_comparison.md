# DCS 4: comparing the datasets

**DCS = Dataset Comparison Study.** Index: [README](README.md). Status: first draft, 28 Nov 2026.
Sources: [OUC-CGE](01_ouc_cge.md), [PUZZLED](02_puzzled.md), [DAiSEE](03_daisee.md), [PAFE](06_pafe.md), DIPSER from repo
experiments [01](../experiments/01_dipser.md) and [06](../experiments/06_full_pipeline_and_labels.md).

## 1. Summary table

| | **DIPSER** (our main) | **OUC-CGE** | **PUZZLED** | **DAiSEE** | **PAFE** |
|---|---|---|---|---|---|
| Year, place | 2025, Alicante (Spain) | 2025, Qingdao (China) | 2022, Edinburgh (UK) | 2016, Hyderabad (India) | 2022, Korea (KAIST) |
| Setting | **In-person university classes**, 9 activities | In-person group work at one round table; activities staged to elicit levels | Online, one person watching a recorded lecture | Online, one person at a webcam | Online, one person at home, 1-h lecture |
| Footage | Room cameras, PNG frames ~5 fps, ~14% of time missing | mp4, mostly 30 fps, 5 resolutions | webm, broken headers, 12–30 fps | 10-s clips, all 640×480 30 fps | Face video 640×480 30 fps, frame clock for every frame |
| What is labelled | **Attention 1–5** (+ emotion) | Group **engagement** low/mid/high | OK / Challenged / Lost / Bored | Engagement, boredom, confusion, frustration 0–3 | Focused / not focused (mind-wandering) |
| Label unit | Per student, change points (seconds) | One label per clip | Per person, change points | One label per 10-s clip | One answer every 40 s |
| Who labels | 4–5 experts + **self-report** | 1 expert (+ 2nd on 20%), partly from lesson plan | **Student (live) + 3 researchers** | Crowd (10 votes, merged) | **The student only** |
| Agreement we can measure | Experts α ≈ 0 | Paper κ 0.75; **our blind rater vs label κ 0.08** | Researchers α 0.094 | Crowd vs psychologists 70% (paper); not re-checkable | Not applicable (one labeller: the student) |
| Constant beats observers? | Yes: constant 3 beats every expert | – | Yes: "OK" 83.8% vs observers 76.9% | Person's usual label (59.9%) beats paper's best model (57.9%) | – |
| Label balance | Narrow: 85% of expert entries are 2 or 3 | 39 / 26 / 34% | 84% OK; Lost/Bored ≈ 0 | 95% of test "engaged"; 4 test clips at 0 | 83% focused; per student 0–34% not focused |
| Scale | 3 groups, 54 students; 11.2 h room footage | 7,705 clips, 13.8 h, 17 people | 10 videos, ~96 min, 10 people | 9,068 clips, 25 h, ~112 people | 15 people, ~15 h, 1,220 answers |
| People | Mixed; paper stresses under-represented ethnicities | **16 of 17 women** | 10 volunteers | ~72% men, one country | 15 of 51 recruited kept; filtered towards "focused" |
| Split / leakage | We evaluate leave-one-group-out | **Official split leaks:** 16×9 thumbnail → 97% | No official split | Split by person: thumbnail ≈ "always 2" (good); rooms shared | Paper splits by person (good); random folds would inflate 0.55 → 0.75 |
| Visible signal | (under study) | Standing/moving goes with "high" | Inconclusive | **Engaged = still** | **Nothing before the ding** (AUC ≈ 0.5); reaction after the ding 0.60 |
| Data defects | Missing camera in 1 session; gaps; camera numbers swap | 116 broken high clips; length ≠ 10 s | Broken headers; 1 video 2× long; 1 video no self-labels | 82 unlabelled; ID count 113/112/111 | Keys undocumented; 1,220 vs ~1,100 probes; p3 never "not focused" |
| Access | Public | Public (OSF + GitHub) | Free download | Form (we used a mirror) | Email request (received) |
| Fits our task? | **Best fit** | Partly: group level, but one table, staged, leaky | No (online, one face) | No (online, one face) | No, but best *label* type; good reference |

## 2. What the comparison shows (in plain words)

1. **Attention labels from video are weak everywhere we can check.** On the two datasets that let us measure
   agreement (DIPSER and PUZZLED), observers agree at chance level and lose to a constant at predicting the
   person's own report. This is not a DIPSER defect; it seems to be how hard the task is.
2. **Where agreement looks good, it cannot be re-checked.** OUC-CGE reports κ 0.75 but releases one label per
   clip and partly derives labels from the lesson plan; DAiSEE releases only the crowd's final value.
3. **High published accuracy can come from the split, not the task.** On OUC-CGE a 16×9 thumbnail matches the
   best video network (97%). On DAiSEE the majority answer already gets 49%. Always report the floor and a
   shortcut model next to any accuracy.
4. **Clean files ≠ good labels.** DAiSEE is the tidiest dataset (uniform format, person split) and its main
   label is almost constant. OUC-CGE is the messiest (broken clips, mixed formats, leaky split).
5. **Even the best label shows little on the outside.** PAFE asks the student directly, yet nothing measurable before
   the question separates "focused" from "not focused". What datasets call "engaged" also differs: DAiSEE's engaged
   people sit still, OUC-CGE's "high" groups move and stand.
6. **Only DIPSER is an in-person classroom with per-second attention labels and several raters plus a
   self-report.** That is why it stays our main dataset, with its weak labels stated openly (experiment 06).

## 3. Why the team moved OUC-CGE → SCB → DIPSER
- **OUC-CGE first:** group-level label, real classroom, high published scores. Dropped as the main dataset
  because the scores do not survive a scene-held-out test, the labels are partly staged, and the setting is
  one table of mostly the same 17 people.
- **SCB next:** labels behaviours (hand raising, reading, writing), not attention. Kept as a **component**
  (it trains the behaviour detector), not as the dataset we predict.
- **DIPSER now:** the only in-person classroom dataset with attention labels over time, several raters and a
  self-report, so label reliability can be measured, and room cameras that fit an aggregate, no-face system.
