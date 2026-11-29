# DCS: Dataset Comparison Study

**What this is.** Evidence for *why* the project uses DIPSER, built by studying each candidate dataset the
same way: (1) what it is, (2) its metadata, (3) looking at the footage by eye, (4) automated tests
(measurements that find "fun facts" without watching). Weekend of 27–29 Nov 2026 (Hareem).

**Status: first draft.** No model from our pipeline was run here; every number is a dataset property.

| Page | Dataset | Depth |
|---|---|---|
| [01_ouc_cge.md](01_ouc_cge.md) | OUC-CGE (group engagement, in-person, China) | Full study |
| [02_puzzled.md](02_puzzled.md) | PUZZLED (online, self + 3 observers, UK) | Lighter |
| [03_daisee.md](03_daisee.md) | DAiSEE (online, crowd labels, India) | Full study |
| [04_comparison.md](04_comparison.md) | All four incl. DIPSER: summary table and conclusions | – |
| [05_critique.md](05_critique.md) | Hard self-critique of the OUC-CGE study, and what was fixed | – |
| [06_pafe.md](06_pafe.md) | PAFE (online, student's own answer every 40 s, Korea) | Full study |

**Top findings**
- OUC-CGE: a random forest on a **16×9-pixel thumbnail of one frame scores 97%** on the official test split,
  the same as the paper's best video model; with whole scenes held out it falls towards 0.5 macro-F1.
  16 of 17 participants are women; 70% of activities were staged to produce a level. In a blind check a human
  agreed with the label 38% of the time (κ 0.08) and saw "mid" clips as more engaged than "high" ones.
- PUZZLED: observers agree at chance (α 0.09) and a constant "OK" matches the student better than they do,
  the same pattern as DIPSER.
- DAiSEE: clean files and a person-independent split (which blocks the thumbnail shortcut), but 95% of test clips
  are "engaged", and guessing each clip from the person's usual label (59.9%) beats the paper's best model (57.9%).
  In DAiSEE "engaged" means sitting still; in OUC-CGE "high" means people moving.
- PAFE: the student labels themselves, but nothing visible before the question separates "focused" from "not
  focused" (AUC ≈ 0.5); the reaction *after* the ding does (0.60). Random folds over probes look good (0.75) only
  because they recognise who mind-wanders; on new students 0.55.

**Reproduce** (from the repo root; heavy steps run on Windows Python with OpenCV + scikit-learn):

```
python scripts/dcs/ouc_cge_scan.py --root <OUC-CGE> --clips outputs/ouc_cge/data/clips.csv --out <scan dir>   # ~1.5 h, 6 workers
python scripts/dcs/ouc_cge_tests.py --clips outputs/ouc_cge/data/clips.csv --scan <scan dir> --out outputs/dcs/ouc_cge --fig docs/dcs/figures/ouc_cge
python scripts/dcs/ouc_cge_group_sensitivity.py --clips outputs/ouc_cge/data/clips.csv --scan <scan dir> --out outputs/dcs/ouc_cge --fig docs/dcs/figures/ouc_cge
python scripts/dcs/ouc_cge_contact.py --root <OUC-CGE> --clips outputs/ouc_cge/data/clips.csv --out <dir> --n 8 --seed 0
python scripts/dcs/ouc_cge_blind_kit.py make --root <OUC-CGE> --clips outputs/ouc_cge/data/clips.csv --kit <kit dir>
python scripts/dcs/ouc_cge_blind_kit.py score --kit <kit dir> --sheets hareem.csv abi.csv
python scripts/dcs/puzzled_video.py --videos <PUZZLED/VIDEOS> --labels <PUZZLED/LABELS> --out <dir> --fig docs/dcs/figures/puzzled
python scripts/dcs/puzzled_examples.py --videos <PUZZLED/VIDEOS> --labels <PUZZLED/LABELS> --fig docs/dcs/figures/puzzled
python scripts/dcs/daisee_ids.py --root <DAiSEE/DataSet> --out <dir> --fig docs/dcs/figures/daisee
python scripts/dcs/daisee_scan.py --root <DAiSEE/DAiSEE> --clips <daisee clips.csv> --out <scan dir>   # ~45 min
python scripts/dcs/daisee_tests.py --clips <daisee clips.csv> --scan <scan dir> --out outputs/dcs/daisee --fig docs/dcs/figures/daisee
python scripts/dcs/daisee_contact.py --root <DAiSEE/DAiSEE> --clips <daisee clips.csv> --out docs/dcs/figures/daisee
python scripts/dcs/daisee_blind_kit.py make --root <DAiSEE/DAiSEE> --clips <daisee clips.csv> --kit <kit dir>
python scripts/dcs/pafe_scan.py --data <pafe/data> --out <scan dir>   # ~40 min
python scripts/dcs/pafe_tests.py --data <pafe/data> --scan <scan dir> --out outputs/dcs/pafe --fig docs/dcs/figures/pafe
python scripts/dcs/pafe_examples.py --data <pafe/data> --scan <scan dir> --fig docs/dcs/figures/pafe --people p0,p1,p5,p11 --all
python scripts/dcs/pafe_blind_kit.py make --data <pafe/data> --kit <kit dir>   # needs ffmpeg
```
Blind kits (labels hidden; do not open `_key.csv` before rating): `classroom_attention_fyp/dcs/ouc_cge_blind_kit/`,
`daisee_blind_kit/`, `pafe_blind_kit/`.
Earlier label/audit scripts for PUZZLED, DAiSEE, Hossen & Uddin and SCB live outside the repo in
`classroom_attention_fyp/dcs/` (to be moved in).
