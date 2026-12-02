# DCS 3: DAiSEE (full study)

**DCS = Dataset Comparison Study.** Index: [README](README.md). Status: full study, 29 Nov 2026 (replaces the
lighter draft of 28 Nov). Every number was measured on our copy unless it says "paper". No model from our
pipeline was run here: these are properties of the dataset.

## In one paragraph
DAiSEE is the tidy one: 9,068 ten-second webcam clips of ~112 Indian students, every file in the same format,
and a split that keeps people apart. Its weak spots are the labels. "Engagement" is almost always high
(95% of test clips are "engaged"), the crowd labels matched psychologists only 70% of the time, and **just knowing
who the person is (their usual label) predicts a clip better than every model in the DAiSEE paper.** To our eye,
"engagement 0" and "engagement 3" clips look alike, and the same man is labelled 0 while smiling at the screen and
3 while slumped back. It is an online, one-face dataset, a different task from ours.

**Words used here.** *Clip* = one short video. *Label* = the answer attached to it (here 0–3 for four feelings).
*Majority answer* = always guessing the most common label; any real model must beat it. *Accuracy* = share of
right guesses. *Macro-F1* = a 0–1 score that treats every level equally, so "always 2" scores low on it.
*Person-independent split* = no person appears in both training and test. *Thumbnail* = the middle frame shrunk
to 16×9 pixels (no face details visible). *Crowdsourcing* = paying many online workers to label.

## 1. What the paper says
Gupta, D'Cunha, Awasthi, Balasubramanian, *DAiSEE: Towards User Engagement Recognition in the Wild*, arXiv 1609.01885 (IIT Hyderabad).

| Topic | Paper |
|---|---|
| People | 112 students aged 18–30, 32 women and 80 men (a later sentence gives a ratio 2.13:1, which does not match 80:32); "the race of the subjects is Asian" |
| Recording | Full-HD webcam (1920×1080, 30 fps). Each person watched two videos (one educational, one recreational), 20 min in total, in 6 places (dorm rooms, crowded labs, libraries) under 3 lighting settings |
| Clips | 12,583 ten-second snippets cut; 9,068 kept after cleaning (~25 h) |
| Labels | Engagement, boredom, confusion, frustration, each very low / low / high / very high (0–3). No written definition of each state |
| Who labelled | CrowdFlower workers, **10 votes per clip** (1,690 workers in total). Workers were screened against a "gold standard" made by psychologists on 1,157 clips; final label merged with the Dawid–Skene method (a voting method that trusts reliable workers more) |
| Agreement | **Merged labels matched the psychologists' gold standard for 70% of clips.** In a 10-person check of 100 clips, the majority agreed with the label for 84 |
| Split | 60:20:20 by person, keeping the male:female ratio |
| Results (engagement, 4 levels) | InceptionNet 47.1%, C3D 48.6–56.1%, LRCN **57.9%** (best). Binary engaged/not: 94.6% |

## 2. The files (audit)
Script: `classroom_attention_fyp/dcs/daisee_audit.py`; scan: [`scripts/dcs/daisee_scan.py`](../../scripts/dcs/daisee_scan.py).
- All 9,068 clips open. **Every clip is exactly 10.0 s, 640×480, 30 fps** (the paper filmed in 1920×1080, so the
  published clips were shrunk). 82 clips have no label (8,986 labelled).
- **113 person folders** (paper: 112; the dataset's own gender lists name 111: 30 women, 81 men; paper: 32 / 80).
- Our copy is the Kaggle mirror (licence "Unknown"); the official route is a form on the IIT Hyderabad page.

## 3. The labels

![Clips per engagement level](figures/daisee/d1_engagement_counts.png)

| Affect | Most common answer | "Always guess it" on test: accuracy | macro-F1 |
|---|---|---|---|
| Engagement | 2 | **49.4%** | 0.17 |
| Boredom | 0 | 46.1% | 0.16 |
| Confusion | 0 | 67.3% | 0.20 |
| Frustration | 0 | **77.8%** | 0.22 |

- **95.1% of test clips are "engaged" (2 or 3).** So the paper's 94.6% for "engaged vs not" is *below* the 95.1%
  you get by always saying "engaged".
- The test set has only **4 clips at engagement 0**.
- Two of the paper's engagement models (InceptionNet 47.1%, C3D 48.6%) score *below* "always guess 2" (49.4% on the
  official test set; we assume the paper used the same test clips, which its split description suggests).

## 4. Looking at the footage (manual inspection)
8 random clips per engagement level (seed 0), 4 frames each
([`scripts/dcs/daisee_contact.py`](../../scripts/dcs/daisee_contact.py)). Header: clip, person, split, and
E(ngagement) B(oredom) C(onfusion) F(rustration).

![Engagement 0](figures/daisee/manual_engagement_0.jpg)
*8 random clips labelled **engagement 0**.*

![Engagement 3](figures/daisee/manual_engagement_3.jpg)
*8 random clips labelled **engagement 3**.*

What we saw (impressions, to be checked by the blind kit in §6):
1. **The two sheets look alike.** Most people in both just sit and look at the screen.
2. **The same man (IDs 400030 / 410030, see §5.4) is "engagement 0" while smiling and laughing at the screen,
   and "engagement 3" while slumped back with his hands behind his head.** That is the opposite of what most people
   would guess.
3. **Person 310082 appears in both sheets**, looking much the same.
4. Engagement 0 clips include someone **eating or touching their face** (110017) and someone **looking down
   at the keyboard** (310082). These are visible actions, which suggests workers labelled "not looking at the
   screen" as disengaged.
5. Backgrounds repeat: the same lab with orange desks, the same room with posters and a green door, the same white wall.

Also drawn: the clips rated 3 on boredom, confusion and frustration
([boredom](figures/daisee/manual_boredom_3.jpg), [confusion](figures/daisee/manual_confusion_3.jpg),
[frustration](figures/daisee/manual_frustration_3.jpg)). Most show a neutral face; strong expressions are rare.

## 5. Automated tests
Script: [`scripts/dcs/daisee_tests.py`](../../scripts/dcs/daisee_tests.py) → `outputs/dcs/daisee/tests.json`.

### 5.1 Knowing *who* beats every model in the paper
For each clip we guessed "this person's most common engagement label (from their other clips)".
**Accuracy 59.9%** (macro-F1 0.31), higher than the paper's best video model (LRCN 57.9%), without looking at the clip.
"Who the person is" explains 14% of the spread in engagement, 20% in boredom, 11% in confusion, 10% in frustration.
*Why it matters:* the person-independent split blocks this shortcut on the official test. That's a good thing, and
it's why the split matters.

### 5.2 A stamp-sized picture does little here (good)

| 16×9 thumbnail model | Official split (new people) | Random per-clip folds (same people on both sides) | Person-held-out folds |
|---|---|---|---|
| Random forest, accuracy | 51.8% | 56.0% | 51.3% |
| Random forest, macro-F1 | 0.22 | **0.37** | 0.26 |
| Nearest neighbour, macro-F1 | 0.27 | 0.34 | 0.27 |
| "Always 2" | 49.4% / 0.17 | | |

On the official split the thumbnail is barely above "always 2". If the split had mixed people (random folds), the
same thumbnail would jump to macro-F1 0.37 and 56% accuracy, almost the paper's best (57.9%). **DAiSEE's split
design is what stops the shortcut**, the opposite of OUC-CGE (thumbnail 97% on the official split).

### 5.3 Rooms do cross the split
We grouped clips into 15 "scenes" by thumbnail. **11 of the 15 scenes contain clips from more than one split**
(median 7 people per scene). A model can partly learn a room, but holding whole scenes out changes little
(random forest 48.6% / macro-F1 0.23), so rooms don't carry much label information.

![Scenes across splits](figures/daisee/d4_scenes_across_splits.jpg)
*One frame per scene; header = people in the scene and clips per split (tr / va / te).*

### 5.4 One person, possibly two IDs
Comparing every pair of the 113 person folders by thumbnail ([`scripts/dcs/daisee_ids.py`](../../scripts/dcs/daisee_ids.py)):
the closest pairs are mostly different people in the same room. One pair, **400030 and 410030**, looks like the
same man (same glasses, shirt, chair, wall), both in validation, so nothing leaks, but it fits the ID-count mismatch
(113 / 112 / 111).

![ID check](figures/daisee/daisee_id_check.jpg)

### 5.5 "Engaged" = sitting still

| Median | E0 | E1 | E2 | E3 |
|---|---|---|---|---|
| Share of pixels that move | **0.018** | 0.013 | 0.008 | **0.006** |
| Brightness | 133 | 132 | 130 | 128 |

![Simple stats](figures/daisee/d7_simple_stats_by_engagement.png)

The more "engaged" the label, the less the picture moves (3× less at E3 than E0). In DAiSEE, **engaged means
still**. In OUC-CGE it's the other way round: "high" clips had *more* people standing and moving. The two datasets
use the same word for opposite visible behaviour.

### 5.6 Smaller checks
- **Labels barely "stick" in time:** neighbouring clips of the same person share the engagement label 51% of the
  time, vs 49% if that person's clips are shuffled. The crowd labelled each clip on its own.
- **Clip numbering changes between batches of people:** clip codes start with 0, 1 or 2 (2,307 / 3,498 / 3,143
  clips). Code-0 clips average engagement 2.55, codes 1–2 average 2.32. Possibly different recording or labelling
  batches; we can't tell which from the files.

## 6. Blind check (kit ready)
Kit: `classroom_attention_fyp/dcs/daisee_blind_kit/` ([`scripts/dcs/daisee_blind_kit.py`](../../scripts/dcs/daisee_blind_kit.py)):
40 clips, 10 per engagement level, at most 2 per person per level, shuffled, labels hidden. Rate each clip 0–3
(0 = clearly elsewhere, 3 = fully absorbed). The script reports exact agreement, "engaged or not" agreement, and a
weighted κ (agreement that counts "off by one" as a small miss). **Results: to fill.**

## 7. Pros and cons

| Pros | Cons |
|---|---|
| Large: 9,068 clips, ~112 people | Online, one face, close-up: not a classroom, no group |
| Every file the same format, none broken | Engagement almost constant: 95% of test clips "engaged", 4 test clips at level 0 |
| **Person-independent split blocks shortcuts** (thumbnail ≈ "always 2") | The person's usual label beats the paper's best model; published accuracies sit at or below "always 2" |
| 10 crowd votes per clip, screened against psychologists | Crowd matched psychologists only 70%; only the merged label is released, so agreement can't be re-checked |
| Four affects, not one | Clips look alike across levels to our eye; same man is 0 when smiling, 3 when slumped |
| Widely used, many published results | ~72% men, one country; rooms shared across splits; one probable duplicate ID; official access via form |

## 8. What it means for us
DAiSEE shows that **a clean, well-split dataset can still have weak labels.** Its split is the model to copy (keep
people, and ideally rooms, apart). Its "engagement" is a crowd's judgement of a face, mostly "is the person still
and looking at the screen", which is close to our motion idea but measured on one face, not a class. It is not a
candidate for our task.

## 9. Still open
- Score the blind kit (§6).
- Fill the official form (licence cover) and expire the Kaggle API token used for the download.
