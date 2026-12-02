# DCS 6: PAFE (full study)

**DCS = Dataset Comparison Study.** Index: [README](README.md). Status: full study, 29 Nov 2026.
No model from our pipeline was run here: these are properties of the dataset.

## In one paragraph
PAFE is the dataset with the **best kind of attention label**: every 40 seconds a "ding" asks the student
"were you focused just now?", and the student answers. No outsider guesses. The catch: **mind-wandering hardly shows
on the outside.** Before a "not focused" answer the student moves no more, sits no differently and looks no different
than before a "focused" answer. A student stretching with hands behind his head said "focused"; the same student
sitting perfectly still, eyes on the screen, said "not focused". What *does* show is the moment **after** the ding,
when the student reacts and presses a key. A model shown random probes can also score well just by recognising
*who* tends to mind-wander. It's online, one face, 15 Korean students: a different setting from ours, but the
cleanest test of "can attention be seen at all".

**Words used here.** *Probe* = the ding plus the student's answer. *Mind-wandering* = thinking about something other
than the lecture. *AUC* = a 0–1 score for "can this separate the two answers": 0.5 is a coin flip, 1 is perfect
(used because 83% of answers are "focused", so plain accuracy would mislead). *Within-person* = comparing a student
only with themselves, so their camera, room or habits can't explain the result. *Leave-one-person-out* = train on 14
students, test on the 15th, repeat.

## 1. What the paper says
Lee, Kim, Park, Kim, Lee (KAIST), *Predicting Mind-Wandering with Facial Videos in Online Lectures*, CVPR Workshops (CVPM) 2022, pp. 2104–2113.

| Topic | Paper |
|---|---|
| People | 51 recruited from 7 Korean universities; 37 finished; **15 kept** |
| Why people were dropped | Program failed or webcam couldn't do 640p 30 fps, schedule, quitting; then videos too dark/bright/unstable, eye-tracking error ≥ 5°, **2 people who said "focused" less than 40% of the time ("possibly sleeping")**, and people whose answers disagreed with drowsiness coding |
| Session | 8-min demo, then a 1-hour lecture (Andrew Ng's "AI For Everyone", week 1), at home ("in the wild") |
| Probes | A ding every 40 s from 45 s in: 88 per student. Options: Focused / Not-Focused / Skip ("could not decide") |
| Model and score | Folds split by participant (new students in test). PAFE AUROC **0.67**; gaze-only 0.56; random 0.50. They note ~5× more Focused than Not-Focused and include a "most frequent" baseline |

## 2. The files

`data/pN/` for 15 students, each with `recording.mp4` (face video), `video_timeline.txt` (clock time of every frame),
`main_log.txt` (the experiment program's diary) and `probe_main_video.txt` (the answers). Details: project note
`claude/DCS_PAFE_Structure.md`.

What we checked:
- **The video and the timeline match exactly** (e.g. p5: 125,093 frames and 125,093 timeline lines; constant 30 fps,
  mpeg2, 640×480). So every frame has a known clock time, and every answer can be placed on the video to the frame.
  The README warns that OpenCV skips repeated frames; we used each frame's own timestamp, so this does not shift our times.
- 88 probes per student (p35: 87), every 40.0 s; the lecture lasts 59.3 min for everyone.
- **Answers: y 1,014, n 206, p 99** (1,319). The paper doesn't say which key is which; y = Focused, n = Not-Focused,
  p = Skip is our inference. The paper counts ~1,100 Focused + Not-Focused; the files hold 1,220.
- The program crashes on exit for every student ("access violation"), after the lecture; harmless.
- The log records when the lecture window loses focus (e.g. switching apps): **only once in 15 hours** (p10, minute 12).
  The players probably couldn't leave the window, so this gives no extra "distraction" signal.

## 3. The answers

![Answers](figures/pafe/p1_labels.png)

- **Students differ a lot:** "not focused" ranges from 34% (p5) and 32% (p11) to 1% (p49) and **0% (p3)**.
- **p3 never pressed "not focused" but pressed "skip" 16 times.** Maybe p3 used skip to mean "not focused", or mixed
  up the keys. We can't tell.
- **No tiredness trend:** "not focused" share by quarter of the lecture is 16%, 17%, 21%, 13%. It even drops in the last 15 minutes.
- **Answering "not focused" takes a bit longer:** median 1.76 s after the ding vs 1.64 s for "focused"; 9 of 12
  students (with ≥ 3 "not focused" answers) were slower. "Skip" is slowest (2.08 s).
- **The kept 15 lean "focused" by design:** the paper dropped people who said "focused" less than 40% of the time.

## 4. Looking at the footage (manual inspection)
Frames at 15, 10, 5 and 1 s before the ding and 2 s after it, for 2 "focused" and 2 "not focused" answers per
student ([`scripts/dcs/pafe_examples.py`](../../scripts/dcs/pafe_examples.py)).

![All students](figures/pafe/manual_all_participants.jpg)
*All 15 students, 1 s before their first probe. Homes, bedrooms and offices; Korean university students, men and
women; nearly everyone faces the camera straight on. p8 has her eyes closed here, yet answered
"focused" (possibly a blink).*

![p0](figures/pafe/manual_p0_focused_vs_not.jpg)
*p0. Top two rows "focused": he stretches, hands behind his head. Bottom two rows "not focused": he sits still,
eyes on the screen.*

![p5](figures/pafe/manual_p5_focused_vs_not.jpg)
*p5 (most "not focused" answers). Rows 1–2 focused, rows 3–4 not focused. Hard to tell apart; one "not focused"
row has a hand to the head.*

Also drawn: [p1](figures/pafe/manual_p1_focused_vs_not.jpg) (practically identical frames for both answers) and
[p11](figures/pafe/manual_p11_focused_vs_not.jpg).

**Impression:** to our eye, "not focused" mostly can't be seen from outside. The blind kit (§6) tests this properly.

## 5. Automated tests
Scripts: [`scripts/dcs/pafe_scan.py`](../../scripts/dcs/pafe_scan.py) (reads every video once: movement every
0.5 s, frames around every ding), [`scripts/dcs/pafe_tests.py`](../../scripts/dcs/pafe_tests.py) →
`outputs/dcs/pafe/tests.json`. 1,220 focused / not-focused probes; within-person comparisons use the 12 students
with ≥ 3 "not focused" answers.

### 5.1 Nothing before the ding gives the answer away

| Measured before the ding | AUC (within-person) | Students where it's higher before "not focused" |
|---|---|---|
| Movement, last 20 s | 0.48 | 8 of 12 |
| Movement, last 5 s | 0.47 | 6 of 12 |
| "Unusual pose" (frame 1 s before vs the student's usual frame) | 0.49 | 5 of 12 |
| Brightness | 0.49 | 5 of 12 |

All at coin-flip level (0.5). Moving more, sitting oddly or looking away (as far as these simple measures see) does not
go with mind-wandering here.

### 5.2 But the moment *after* the ding does
Movement in the 5 s **after** the ding: **AUC 0.60**, higher for "not focused" in **10 of 12** students. Overall the
picture moves 1.5× more after the ding than before (pressing the key). When caught mind-wandering, students seem to
react more (a startle, re-settling). **Warning for anyone modelling PAFE:** if the video window used for a prediction
includes even a second after the ding, the model can learn the *reaction to the question* instead of attention. The
paper uses "the last 20 seconds of 40-second intervals" without saying exactly where the window ends; worth checking
before comparing with their 0.67.

### 5.3 Recognising the person looks like skill

| 16×12 thumbnail of the frame 1 s before the ding | AUC |
|---|---|
| Random folds over probes (same students in train and test) | **0.75** |
| Leave-one-person-out (new students) | **0.55** |
| Just "this student's usual rate of 'not focused'" (no picture) | 0.69 |

With random folds a tiny picture looks good (0.75), but most of that is recognising *who* it is: someone like p5 says
"not focused" a third of the time, someone like p49 almost never. On new students it falls to 0.55. **The paper
avoided this trap** (its folds keep students apart; 0.67), which makes PAFE's own result trustworthy.

## 6. Blind check (kit ready)
Kit: `classroom_attention_fyp/dcs/pafe_blind_kit/` ([`scripts/dcs/pafe_blind_kit.py`](../../scripts/dcs/pafe_blind_kit.py)):
40 clips of the **20 s before the ding** (no sound, nothing after the ding), 20 "focused" and 20 "not focused", from
students with ≥ 3 "not focused" answers, shuffled. Question: *"In the last seconds, was the student thinking about the
lecture?"* Answer `focused` or `not`. The script reports agreement with the student's own answer and between raters.
**Results: to fill.** Our prediction from §4–5: humans will be close to chance (50%).

## 7. Pros and cons

| Pros | Cons |
|---|---|
| **The student labels themselves, at a known second** (no observer guessing) | Online, one face, close-up: not a classroom, no group |
| Real homes ("in the wild"), real 1-hour lecture | Only 15 students (51 recruited); one country, one lecture |
| Video and timeline match frame for frame | One answer every 40 s; 83% "focused"; students differ a lot (0–34%) |
| Paper evaluates on new students (fair) | Kept students filtered towards "focused" (people < 40% focused dropped) |
| Free on request (we have it) | The ding itself changes behaviour: the reaction after it reveals the answer |
| | Answer keys not documented (y/n/p inferred); 1,220 vs ~1,100 probes; p3 never says "not focused" |

## 8. What it means for us
PAFE gives the strongest version of a lesson we keep meeting: **attention is hard to see from outside.** Even with
the best label (the student's own word), simple visible signals before the question carry no information, and the
published model reaches only AUC 0.67. For our classroom system this says:
(1) expect modest numbers, (2) aggregate over many students and over time (single moments are noise),
(3) be careful with any label that is collected *by interrupting* people, because the interruption shows in the video.
It is not a training set for us (online, one face), but it is a good **reference point** in the report.

## 9. Still open
- Score the blind kit (§6).
- Confirm the y / n / p key mapping with the authors (taeckyung at kaist.ac.kr), and the 1,220 vs ~1,100 count.
- Check the paper's exact window end (before or after the ding).
