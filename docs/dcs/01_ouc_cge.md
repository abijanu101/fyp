# DCS 1: OUC-CGE (main study)

**DCS = Dataset Comparison Study.** Index: [README](README.md).
Status: **first draft, 28 Nov 2026.** No model from our pipeline has been run on OUC-CGE yet; every number
below is a property of the dataset (files, labels, simple statistics), not a result of our system.

## In one paragraph

OUC-CGE looked like the ideal second dataset: real classroom, whole group, one engagement label per clip,
published accuracies near 98%. Looking closely, those accuracies say little about engagement.
**A random forest that sees only a 16×9-pixel thumbnail of one frame scores 97% on the official test split,
the same as the paper's best video model.** The reason is the split: clips are cut from a few long
recordings and shuffled clip by clip, so almost every test clip has a near-identical twin in training,
with the same label. When whole scenes are held out, the same thumbnail model drops towards
0.5 macro-F1. On top of that, the labels are partly *planned* (70% of activities were designed to produce
a given level), all 17 participants but one are women, and the files themselves leak the label
(some resolutions occur in only one level), and "high" clips simply have more people standing
(83% vs 60% for low, also inside the same scene). In a blind check, a human rater agreed with the label only 38% of the time (κ 0.08), and rated "mid" clips as more engaged than "high" ones (§5.3).

**Words used in this page.**
*Clip* = one short video file with one label. *Split* = how clips are divided into training (to learn),
validation (to tune) and test (to grade). *Leakage* = test clips are so similar to training clips that a
model can pass the test by recognising them instead of learning the task (like seeing the exam questions
in the homework). *Macro-F1* = a 0-to-1 score that treats the three levels equally (chance ≈ 0.33).
*Random forest* = many small decision trees voting; *nearest neighbour* = "copy the label of the most
similar training clip". *Thumbnail* = the middle frame shrunk to 16×9 pixels (432 numbers): too small to
see a face, a posture or a hand, but enough to see the room, the lighting and where the people sit.

## 1. What the dataset is (from the paper)

Lu et al., *A Video Dataset for Classroom Group Engagement Recognition*, Scientific Data 12:644 (2025);
data on OSF (10.17605/OSF.IO/BRD2C), split files and SlowFast configs on GitHub (`OUC-CGE-main`).

| | Paper says | We found |
|---|---|---|
| Participants | **17 undergraduates, 16 women and 1 man**, aged 23–24; gender ratio "reflects the program's enrollment" | Every person visible in the 24 clips we inspected appears to be a young woman (§3) |
| Sessions | 21 sessions; groups of 7–9, members re-drawn each session | Same faces and clothes recur across sessions and levels (§3) |
| Lesson design | **70% of activities "deliberately structured" to elicit a level** (e.g. role-play debates for high, a 15-min slideshow without interaction for low); teacher prompts to "induce state transitions"; 30% open | Labels can follow the lesson plan, i.e. the time of the recording (§4) |
| Cameras | 3 × Logitech C922 Pro, 1280×720, 30 fps (front / side / back) | 89% of clips are 1920×1080; five resolutions in total (§2) |
| Clips | 7,705 clips of 10 s; "12 h 50 min" | 7,705 listed; 116 high clips broken; median length 5.4 s; 13.8 h decodable (§2) |
| Labels | One certified expert labelled all clips (low / mid / high); a second expert double-coded 20%: **Cohen's κ 0.75**; "baseline arbitration (93% agreement)" not explained; ground truth also "derived from the instructional design" | One label per clip, no per-rater labels released: agreement cannot be re-checked |
| Split | 8:1:1, "stratified", filenames randomised | Split is per clip; no session or camera ID published (§4) |
| Results | SlowFast 93.2%, C2D 93.3%, I3D 94.3%, X3D 96.8%, SLOW-NLN 97.4%, SLOW 97.8% accuracy | A 16×9 thumbnail reaches 93–97% (§4.1) |

The paper itself has internal inconsistencies: 7,705 clips in most places but 7,057 in the technical
validation; "21 sessions" and "21 videos"; 7,705 × 10 s would be ~21 h, not 12 h 50 min.

The rubric (paper's words, shortened): **low** = most students disengaged, eyes barely open, yawning,
slumped; **mid** = leaning forward, often resting the head on one hand, neutral expressions;
**high** = leaning forward intently, taking notes, listening, positive emotions.

## 2. The files (audit, 26 Nov)

Script: `python -m scripts.ouc_cge.audit` (details: [OUC-CGE benchmark notes](../experiments/ouc_cge_benchmark.md)).

| | low | mid | high | total |
|---|---|---|---|---|
| Clips in the split files | 3,028 | 2,041 | 2,636 | 7,705 |
| Decodable | 3,028 | 2,041 | **2,520** | 7,589 |

- **116 clips do not decode, all labelled high.** 112 come from one archive (`high-2636(1001-2000).7z`) whose
  files report 4 frames despite 1.4–8 MB each; 4 more have no index ("moov atom not found"). The bytes match
  the archive's checksum, so the defect is in the published data, not our download.
- **Clips are not 10 s.** Median 5.4 s (5th–95th percentile 4.0–10.7 s). Very short clips are almost all
  low: of 341 clips under 3 s, 305 are low and none is mid. Two oddities: `high_view1394` is 180 s at 0.73 fps,
  `high_view1898` 47 s at 1.8 fps.
- **`test.csv` contains a placeholder row** (`videos/anonymity/a.mp4`) that matches no file.

### 2.1 The resolution gives part of the label away

| Resolution | low | mid | high |
|---|---|---|---|
| 1920×1080 | 2,540 | **2,041** | 2,147 |
| 1280×720 (the paper's camera setting) | 243 | 0 | 112 |
| 854×480 | 55 | 0 | 169 |
| **1064×598** | **180** | 0 | 0 |
| **1092×614** | 0 | 0 | **56** |

![Resolution by level](figures/ouc_cge/t1_format_by_level.png)

Every mid clip is 1920×1080; 1064×598 occurs only in low, 1092×614 only in high. Different resolutions mean
the clips went through different export steps, and those steps differ by label. A model sees the resolution
for free (it changes the image's aspect ratio and sharpness), so this is a shortcut.
**A random forest on file properties alone (length, frame rate, resolution, bytes per second) reaches test
macro-F1 0.57** against 0.20 for "always low" and 0.33 for random guessing (26 Nov, `scripts/ouc_cge/metadata_baseline.py`).

## 3. Looking at the footage (manual inspection)

We drew 8 random clips per level (seed 0) and looked at 4 frames of each
([`scripts/dcs/ouc_cge_contact.py`](../../scripts/dcs/ouc_cge_contact.py)). Each row is one clip; the header
gives clip, split and length.

![8 random low clips](figures/ouc_cge/manual_low_8clips.jpg)
*8 random **low** clips.*

![8 random mid clips](figures/ouc_cge/manual_mid_8clips.jpg)
*8 random **mid** clips.*

![8 random high clips](figures/ouc_cge/manual_high_8clips.jpg)
*8 random **high** clips.*

What we saw (observations, to be confirmed by the blind check in §5.3):

1. **Everyone appears to be a young woman.** This matches the paper (16 of 17). Any model trained here has
   seen almost no men; this is the "demographic issue" and it is worse than DIPSER's or DAiSEE's.
2. **It is group work at one table, not a whole class.** One table of 6–9 students fills the frame, filmed from
   above. There is no lecture-style seating, no teacher-facing rows, and no clip of a full class.
3. **Few rooms and set-ups.** We count three: a lab room with a dark blue wall, a white room with a dark
   door, and a room with long desks and a blackboard. The camera looks down from high up.
4. **The same people appear in every level.** The student in a black hoodie with pink writing is in
   `low_view2795`, `mid_view248` and `high_view128`:

   ![Same people, three levels](figures/ouc_cge/manual_same_people_all_levels.jpg)
   *Same table, same people, three different labels. Good in one way (the label is not simply "which
   group"), but it means the levels differ in subtle ways, not in who is there.*

5. **The same scene sits in train, validation and test.** `mid_view1537` (test) and `mid_view1075` (train) are
   the same table, people and moment; so are `high_view1661` (test), `high_view213` (validation) and
   `high_view1185` (train):

   ![Same scene across splits](figures/ouc_cge/manual_same_scene_across_splits.jpg)

6. **Several "low" clips do not look like the rubric.** The rubric describes low as yawning and slumped, but in
   our sample "low" clips show students talking, writing and laughing (`low_view1203`, `low_view1362`),
   someone walking through the frame (`low_view1820`) or a teacher standing at the table. Low clips often look
   like moments *between* activities. To an untrained eye, `low_view2795` and `high_view797` look alike.
   **This is our impression, not a measurement**; §5.3 turns it into one.
7. **A standing adult (teacher or helper) is often next to the table in high clips** (`high_view647`, `1185`,
   `213`, `1661`, `743`). If the teacher's presence goes with "high", a model can learn "teacher nearby"
   instead of student engagement. **Measured in §4.7:** someone standing in 60% of low clips vs 83% of high,
   and more often in high than low inside 19 of 25 scenes.

## 4. Automated tests (fun facts found with numbers, not eyes)

Scripts: [`scripts/dcs/ouc_cge_scan.py`](../../scripts/dcs/ouc_cge_scan.py) (one pass over 7,589 decodable clips:
middle frame, thumbnail, movement, brightness, sharpness; 7,543 had enough frames),
[`scripts/dcs/ouc_cge_tests.py`](../../scripts/dcs/ouc_cge_tests.py) and
[`scripts/dcs/ouc_cge_group_sensitivity.py`](../../scripts/dcs/ouc_cge_group_sensitivity.py).
Numbers: `outputs/dcs/ouc_cge/tests.json`, `group_sensitivity.json`.

### 4.1 A 16×9 thumbnail matches the paper's video models

| Model (official split) | What it sees | Test accuracy | Test macro-F1 |
|---|---|---|---|
| Always "low" | nothing | 0.42 | 0.20 |
| Random forest | file properties | 0.58 | 0.57 |
| **Nearest neighbour** | **16×9 thumbnail of 1 frame** | **0.93** | **0.93** |
| **Random forest** | **16×9 thumbnail of 1 frame** | **0.97** | **0.97** |
| SlowFast (paper) | full video | 0.93 | – |
| SLOW (paper, best) | full video | 0.98 | – |

A picture with 432 numbers, in which no face, hand or posture is visible, does as well as the best published
video network. So **the official test split cannot tell a model that reads engagement from a model that
recognises the scene.** The paper's 93–98% (and DualEngage's 96%, on random 5-fold) should be read this way.

### 4.2 Almost every test clip has a twin in training

For each test clip we found the most similar training clip (by thumbnail).

- Median difference to the nearest training clip: **0.048**; between two random clips: **0.31** (scale 0–1).
- **30% of test clips have a near-duplicate in training** (difference < 0.03), and **100% of those
  near-duplicates carry the same label.**
- The nearest training clip has the same label for 93% of test clips.

![Nearest neighbour distances](figures/ouc_cge/t3_nearest_neighbour_distance.png)

![Test clip vs nearest train clip](figures/ouc_cge/t3_test_vs_nearest_train.jpg)
*Six random test clips (left) and their nearest training clip (right). Note `low_view866` (test) next to
`low_view865` (train): neighbouring clip numbers, nearly the same frame.*

### 4.3 Clip numbers follow time (for "low")
Clips with neighbouring numbers look far more alike than random pairs for low (median difference 0.09 vs 0.31),
and a little for high (0.23 vs 0.31) and mid (0.26 vs 0.30). So `low_viewN` and `low_viewN+1` are usually
back-to-back pieces of one recording, and the per-clip shuffle puts them on both sides of the split.
This also means **sessions can be partly reconstructed** even though no session ID was published.

### 4.4 Holding out whole scenes
We grouped clips into "scenes" (same room, camera and seating) by clustering the thumbnails, then trained on
some scenes and tested on others (5 folds), instead of shuffling clips. Fewer groups = bigger scenes = a
stricter test.

| Model (macro-F1) | Random per-clip folds | 160 scene groups | 80 | 40 | 20 | 10 | 6 |
|---|---|---|---|---|---|---|---|
| Thumbnail, random forest | **0.98** | 0.86 | 0.81 | 0.78 | 0.60 | 0.58 | 0.53 |
| Thumbnail, nearest neighbour | **0.95** | 0.68 | 0.62 | 0.58 | 0.56 | 0.47 | 0.45 |
| File properties, random forest | 0.57 | – | – | 0.49 | – | – | – |
| Movement only, random forest | 0.47 | – | – | 0.40 | – | – | – |

A second grouping, by runs of clip numbers within a level (blocks of 25 / 100 / 400 numbers), gives
0.94 / 0.83 / 0.76 for the thumbnail forest: the same downward trend.

![Score vs grouping](figures/ouc_cge/t6_group_sensitivity.png)

The score keeps falling as the held-out scenes get bigger: most of the 0.98 is recognising the scene.
Something remains above chance (macro-F1 ≈ 0.33) even at 6 groups (0.53); it could be real (e.g. how many people stand,
how spread out the group is) or still a confound (lighting, room). Our scene groups are an approximation:
without the authors' session IDs we cannot build the exact session-held-out split.

### 4.5 Scenes are mixed, but not evenly
With 40 scene groups, the most common label inside a scene covers 63% of its clips on average (the overall
most common label covers 40%). Some scenes are almost one label (one scene: 104 mid, nothing else; another:
227 low, 28 mid, 0 high), others are fully mixed.

![Label mix per scene](figures/ouc_cge/t5_scene_label_mix.png)
![One frame per scene](figures/ouc_cge/t5_scene_examples.jpg)
*One frame from each of the 20 largest scenes, with its label counts (L/M/H).*

### 4.6 Simple picture statistics

| Median | low | mid | high |
|---|---|---|---|
| Share of pixels that move | 0.067 | 0.061 | **0.087** |
| Brightness (0–255) | **114** | 120 | 119 |
| Sharpness | 584 | 588 | 599 |

![Simple statistics](figures/ouc_cge/t7_simple_stats_by_level.png)

High clips move a bit more; **mid moves least, less than low**, so the levels are not a simple "more
movement = more engaged" scale. Low clips are darker on average, which points to time of day or room
(lighting), not engagement. A movement-only model scores 0.40 macro-F1 with scenes held out (chance 0.33):
movement alone carries little label signal.

### 4.7 People standing (added after the critique)
YOLO person boxes on every middle frame ([`scripts/dcs/ouc_cge_fixes.py`](../../scripts/dcs/ouc_cge_fixes.py), F2).
A "tall" box (height ≥ 1.8 × width) is our rough sign of someone standing.

| | low | mid | high |
|---|---|---|---|
| People detected (median / mean) | 6 / 5.5 | 6 / 5.6 | 6 / 5.8 |
| Clips with someone standing | **60%** | 74% | **83%** |

Inside the 25 scenes that have at least 10 low and 10 high clips, high clips have more standing people in
**19 of 25** (median difference +17 points), so this is not just a room difference.

![People standing](figures/ouc_cge/f2_people_standing.png)

Reading: in OUC-CGE, "high" goes with people being up and moving around the table (the teacher, or
students during role-play), "low" with everyone seated. That fits a label built from the activity type.
It is also a cue a model can use without reading anyone's engagement.

### 4.8 The thumbnail result is not the resolution shortcut
Repeating §4.1 on 1920×1080 clips only: random forest **96.5%** accuracy (95% CI 95.0–97.8%, n = 686),
nearest neighbour 92.3%. On all clips: 97.0% (95.7–98.0%, n = 761) vs 42.7% for "always low".

## 5. Is the labelling valid?

### 5.1 What supports it
Two experts, κ 0.75 on 20% of clips: that is good agreement on paper, much better than DIPSER (α ≈ 0) or
PUZZLED (α ≈ 0.09).

### 5.2 What weakens it
- **The labels may come from the lesson plan as much as from the footage.** The paper says the ground truth was
  also "derived from the structured instructional design", and 70% of activities were built to produce a level.
  If a whole activity is "low", every clip cut from it is low, including the moments where students are chatting
  or walking (§3, point 6). Agreement between two experts who both know the lesson plan can be high without
  either of them judging the clip itself.
- Only one label per clip, and only the final label is released: the 20% double-coding cannot be re-checked.
- The levels differ in lighting and set-up (§4.5–4.6), and the split leaks (§4.1–4.4), so a high model score
  does not show the labels are visible in the video.

### 5.3 The blind check (first rater done, 28 Nov)
Kit: `classroom_attention_fyp/dcs/ouc_cge_blind_kit/` ([`scripts/dcs/ouc_cge_blind_kit.py`](../../scripts/dcs/ouc_cge_blind_kit.py)):
60 clips (20 per level, ≥ 4 s, shuffled, label hidden). Each rater rates the **group** low / mid / high with the
paper's rubric, watching each clip once. Rater 1 = Hareem (ratings + notes: `hareem.csv`). Rater 2 (Abi): pending.

**Hareem vs the dataset label: 38% agreement, Cohen's κ 0.08** (κ = agreement after removing luck; 0 = chance, 1 = perfect;
chance agreement here is about 33%).

| Dataset label ↓ / Hareem → | low | mid | high |
|---|---|---|---|
| **low** (20) | **12** | 5 | 3 |
| **mid** (20) | 1 | **4** | 15 |
| **high** (20) | 4 | 9 | **7** |

What this says, in plain words:
- **Low vs not-low partly works.** 12 of 20 low clips were seen as low, and only 5 of 40 other clips were called low
  (78% agreement on "low or not", κ ≈ 0.49).
- **Mid vs high does not work at all, and runs backwards.** Hareem called 15 of 20 *mid* clips "high", but only 7 of 20
  *high* clips. To a human eye, OUC-CGE's "mid" clips look *more* engaged than its "high" clips.
- **The same visible activity gets different labels.** Folding coloured paper / paper planes at the table is labelled
  **low** in `low_view160` and `low_view168`, and **high** in `high_view418`. Everyone taking pictures with phones
  (`high_view245`) is labelled high. Hareem's notes for these clips: "everyone making paper planes",
  "everyone taking pictures", "no one is working, either making planes or talking".

![Paper planes low vs high](figures/ouc_cge/blind_planes_low_vs_high.jpg)
*Rows 1 and 4: `low_view160` (validation) and `low_view168` (train), labelled low; also the same moment split across
validation and train. Row 2: `high_view245`, phones out, labelled high. Row 3: `high_view418`, folding coloured paper, labelled high.*

**Reading.** This fits §5.2: the labels seem to follow the planned activity (some paper-folding or photo tasks were
"high engagement" activities by design) rather than what the group visibly does in the clip. It also fits §4.7 (high
clips have more people standing and moving).

**Limits.** One rater so far; she knew the dataset's problems before rating (not naive); 60 clips; notes show
occlusion and no audio made some clips hard to judge (clips 26, 30, 31). Abi's ratings will tell whether two humans
agree with *each other* more than with the label; that comparison is what makes the result strong.

## 6. Pros and cons

| Pros | Cons |
|---|---|
| Real classroom, group work, whole table in view | One table, not a whole class; one programme, one university, one country |
| Group-level label (our unit is also aggregate) | 16 of 17 participants are women; 17 people in total |
| 7,705 clips, public, free (OSF + GitHub) | 116 high clips broken; clips 5.4 s not 10 s; very short clips are almost all low |
| Two experts, κ 0.75 on 20% | Labels partly from the lesson plan; one label per clip; no per-rater labels |
| Published baselines (SlowFast family) | Official split leaks: a 16×9 thumbnail scores 97%; no session IDs |
| | Resolution and length give part of the label away (file-property model 0.57) |
| | Activities staged to elicit levels (70%): engagement is partly acted out by design |

## 7. What it means for us
OUC-CGE stays useful as a **second test bed**, but only under a protocol that removes the shortcuts:
held-out scenes (or reconstructed sessions), every clip resized to one resolution, and the thumbnail and
file-property models reported as the bar to beat. A result on the official split is not evidence that a model
reads engagement. This, together with the label questions in §5, is why OUC-CGE is not our main dataset.

## 8. Still open
- Blind check: second rater (Abi), then rater-vs-rater agreement (§5.3).
- Ask the authors for session and camera IDs (and the instructional-design mapping).
- Measure "teacher next to the table" vs label with the person detector (§3, point 7).
- Reconstruct sessions from clip-number runs + thumbnails (§4.3) and repeat §4.4 on them.
