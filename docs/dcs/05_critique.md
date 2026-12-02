# DCS 5: hard critique of the OUC-CGE study (and what was fixed)

**Why this page.** Abi's plan: after the first draft, attack it as a sceptical reviewer would, then fix what
can be fixed the same day. Each point says what is wrong, how bad it is, and what was done.
Status: 28 Nov 2026, evening.

## A. Problems that were fixed today

| # | Criticism | Fix | Result |
|---|---|---|---|
| A1 | "The thumbnail model may only be reading the resolution (the known file shortcut) in disguise." | Re-ran the official-split thumbnail models on **1920×1080 clips only** ([`ouc_cge_fixes.py`](../../scripts/dcs/ouc_cge_fixes.py), F1) | Random forest still **96.5%** accuracy (macro-F1 0.96); nearest neighbour 92.3%. The thumbnail shortcut is separate from the resolution shortcut. |
| A2 | "97% on 764 test clips: how sure is that number?" | Bootstrap 95% intervals over test clips (F1) | Forest accuracy 0.970 (95% CI 0.957–0.980, n = 761); majority 0.427 (0.393–0.463). The gap is far outside any noise. |
| A3 | "Scene-held-out 0.78 is still high: maybe the scene groups are wrong, maybe the signal is real." | Repeated with 6–160 scene groups and with clip-number blocks ([`ouc_cge_group_sensitivity.py`](../../scripts/dcs/ouc_cge_group_sensitivity.py)) | Score falls steadily as groups get coarser (0.86 → 0.53): the 0.78 was still mostly leakage. ≈0.5 remains at the strictest grouping; we report it as unexplained, not as engagement signal. |
| A4 | "'Teacher next to the table in high clips' was seen in 5 clips; that is an anecdote." | YOLO person boxes on all 7,543 middle frames; tall boxes (h/w ≥ 1.8) as "someone standing"; compared levels overall **and inside each scene** (F2) | Someone standing in **60% of low, 74% of mid, 83% of high** clips. Inside the same scene, high clips have more standing people than low in **19 of 25** scenes (median +17 points). So "people up and moving around the table" goes with the label: a model can learn it without reading anyone's engagement. Caveat: a tall box is a crude proxy (it also catches some seated people seen side-on). |
| A5 | "The DualEngage comparison was vague." | Put the like-for-like number next to it | DualEngage: random 5-fold, accuracy 0.96. Our 16×9 thumbnail forest on random 5-fold: macro-F1 **0.98**. Their protocol cannot separate engagement from scene recognition. |

## B. Problems that remain (stated openly in the report)

1. **Manual inspection is small and not blind.** 24 clips, looked at with the labels visible, by someone who
   expected the labels to be weak. Observations 6–7 in §3 are impressions. → The blind rating kit (60 clips,
   labels hidden) is the proper test. **Rater 1 (Hareem) done: 38% agreement with the label, κ 0.08; mid and high
   are reversed** (01 §5.3). Still needed: Abi, and a naive rater who has not read our findings.
2. **"Scene" ≠ session.** Our groups are clusters of what a frame looks like. A real session-held-out split needs
   the authors' session and camera IDs. → Email the authors; meanwhile try reconstructing sessions from runs of
   clip numbers (works well for low, weakly for mid/high).
3. **Paper details came through a summary of the PMC page,** not a line-by-line reading of the PDF. → Before
   anything goes into the FYP report, check each quoted fact (17 participants / 16 women, 70% structured,
   κ 0.75, 12 h 50 min, model accuracies) against the PDF and add page numbers.
4. **"Low clips look like moments between activities"** is a hypothesis built on 8 clips. → Blind check; then,
   if it holds, measure it (e.g. share of clips with people standing or walking, per level, inside scenes: A4).
5. **Brightness differs by level** (low darker). We do not know if it is time of day, room or camera. Not tested.
6. **Movement is measured over the whole frame**, so a person walking through counts the same as the group
   working. It is a crude measure; per-person motion from the pipeline would be fairer (after E12, with the
   frozen baseline).
7. **The comparison is not symmetric.** We ran the thumbnail and scene tests on OUC-CGE only. DIPSER has
   per-student labels over time, so the same test needs adapting (e.g. thumbnail of a context-camera frame →
   class-mean attention, leave-one-group-out). Until then, "DIPSER does not have this problem" is an assumption.
8. **46 decodable clips were too short for the scan** and 116 broken high clips are excluded, so "high" is
   slightly under-represented in every test (2,484 of 2,636).
9. **No pipeline result.** Everything here is a property of the data. Whether *our* features (motion +
   behaviour + synchrony) read engagement on OUC-CGE under a scene-held-out split is the real question, and it
   waits for the frozen baseline (benchmark parked until after E12).

## C. Next steps so OUC-CGE gets the analysis it deserves
1. Score Abi's ratings (and ideally one naive rater) and update §5.3 of [01_ouc_cge.md](01_ouc_cge.md).
2. Email Lu et al.: session/camera IDs per clip, the instructional-design mapping, the per-rater labels for the
   20% double-coded set, and the 116 broken high clips.
3. Reconstruct sessions (clip-number runs + thumbnails) and publish a "scene-held-out" split file for OUC-CGE
   in `outputs/dcs/ouc_cge/`, so later pipeline runs use it instead of the official split.
4. Run the same thumbnail test on DIPSER (point B7) so the comparison is fair.
5. After E12: run the pipeline on OUC-CGE with the scene-held-out split; report it against the thumbnail and
   file-property bars, not against the majority baseline.
