# Datasets: reference documents

One document per dataset the project has worked with, in the same format as the DIPSER document
([`experiments/01_dipser.md`](../experiments/01_dipser.md)). Each one covers: what the dataset provides and how it
is stored on disk, recording and runtime numbers measured on our copy, how the labels were made, how we use it, and
a table of data-quality issues found. The *comparison* between them (which dataset is better for what, and why we
chose DIPSER) is in the Dataset Comparison Study: [`dcs/README.md`](../dcs/README.md).

| Dataset | Document | Setting | Label | Role in the project |
|---|---|---|---|---|
| DIPSER | [`experiments/01_dipser.md`](../experiments/01_dipser.md) | In-person university classes, room cameras | Attention 1–5 per student, experts + self-report | **Main dataset** |
| OUC-CGE | [`ouc_cge.md`](ouc_cge.md) | In-person group work at one table | Group engagement low / mid / high per clip | Studied; second test bed (parked) |
| DAiSEE | [`daisee.md`](daisee.md) | Online, one person, webcam | Engagement, boredom, confusion, frustration 0–3 per clip (crowd) | Comparison only |
| PUZZLED | [`puzzled.md`](puzzled.md) | Online, one person watching a lecture | OK / Challenged / Lost / Bored, student + 3 researchers | Comparison only (label reliability) |
| PAFE | [`pafe.md`](pafe.md) | Online, one person at home, 1-h lecture | Focused / not focused, student's own answer every 40 s | Comparison only (reference label) |
| Hossen & Uddin | [`hossen_uddin.md`](hossen_uddin.md) | Online classes, feature table (no video) | Attentive / inattentive per row | Comparison only (example of rule-like labels) |

Not yet documented: SCB (behaviour labels; trains the behaviour detector), MWDET (downloaded, gaze only, not analysed).
