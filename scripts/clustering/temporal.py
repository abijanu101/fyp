"""Experiment 13: temporal context, a subject split and a consensus target, the parts of
Fragkiadakis et al.'s design (docs/misc/benchmarks.md §3.3) that fit this project.

  python -m scripts.clustering.temporal [--config docs/experiments/13_temporal.json] [--set k=v ...]
         [--steps 10] [--seeds 3] [--epochs 40] [--patience 5] [--device cuda] [--boot 1000]
         [--subject-folds 5] [--out outputs/experiments/10_clustering_v2]

Arms, all on the original recordings' rows (the per-second inputs exist for originals only), each a
model per labeler or one model with the labeler as an input; scores become 1-5 ratings by experiment
11's cut points per labeler, and are also scored against the experts' consensus:
  R0  ridge per labeler on experiment 10's `base` window inputs (36 columns): the reference
      (experiment 11 §5.4's P0, QWK 0.104 on the group split)
  R1  ridge per labeler on the per-second inputs averaged over the same `steps` seconds: the same
      information as G1 without its order in time
  G1  a GRU over the `steps` seconds before the entry (scripts/clustering/sequence_inputs.py:
      19 channels and visibility, normalised per student, causal), one network for all labelers
      with the labeler as an input, trained on the rating minus the labeler's training mean
  G2  the base inputs through a linear model, plus a gated correction from the GRU capped at +-0.5
      ("primary prediction, gated correction", as Fragkiadakis et al.'s fusion): the GRU can only
      nudge the reference, and starts near zero (gate bias -2, correction layer zero-initialised)
GRUs: inputs projected to 32, hidden 64, dropout 0.2, Adam (lr 1e-3, weight decay 1e-4), batch 256,
early stopping on the within-labeler Spearman of an inner validation set (a fifth of the training
class sessions), the mean of --seeds seeds. Ridge strengths by the inner cross-validation of
training_variants.fit_predict.

Splits:
  group    leave one group out (primary; the test students' class is never seen)
  subject  --subject-folds folds over students (a student = group and subject id, across
           activities), as Fragkiadakis et al. split: classmates of the test students are in training.
           For comparability with the literature, and to show what the stricter split costs.

Targets for scoring (training is always on each entry's own rating):
  own        each entry's rating, per labeler (experiment 11's cut points, QWK and the rest)
  consensus  the mean of every expert's rating in force at the entry's time on the same student
             (rating tracks from the label archives, as feature_similarity.load_tracks reads them),
             with all experts (like Fragkiadakis et al.'s target) and with the entry's own labeler
             left out (the fair one); Spearman pooled, within each student and between students
             (student means); MAE and RMSE of the score against a constant at the consensus mean

Fixed before the run: two primary comparisons on the experts' labels, group split, QWK G1 - R1 (does
the order in time add to the same inputs?) and G2 - R0 (does the sequence add to the reference?),
each at 97.5% (Bonferroni for two); bootstrap over class sessions (1,000), paired on the same entries.
Everything else at 95%, as context: the self-report, the subject split, R0 on the subject split
against R0 on the group split, and the consensus scores.
Written to <out>/temporal/temporal.json.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

PRIMARY = [("G1", "R1"), ("G2", "R0")]
PRIMARY_ALPHA = 0.05 / 2


# ------------------------------------------------------------------ splits
def subject_folds(r: pd.DataFrame, k: int, seed: int = 0):
    """(name, train, test) over students (group/subject id), k folds; test = original rows only."""
    person = (r["group"].astype(str) + "/" + r["sid"].astype(str)).to_numpy()
    persons = np.random.default_rng(seed).permutation(sorted(set(person.tolist())))
    aug = r["aug"].to_numpy(bool)
    for i, part in enumerate(np.array_split(persons, k)):
        test = np.isin(person, part)
        yield f"subjects_{i + 1}", ~test, test & ~aug


# ------------------------------------------------------------------ consensus
def consensus_both(ent: pd.DataFrame, tracks: dict, self_name: str) -> tuple[dict, dict]:
    """({entry_id: mean of every expert in force}, {entry_id: the same without the entry's own
    labeler}) at each entry's time on the same student (ent: entry_id, sess, labeler, t)."""
    by_sess: dict = {}
    for (sess, lab), tr in tracks.items():
        if lab != self_name:
            by_sess.setdefault(sess, []).append((lab, tr))
    all_, oth = {}, {}
    for eid, sess, lab, t in zip(ent["entry_id"], ent["sess"], ent["labeler"], ent["t"].astype(float)):
        v = [(l2, tr.at(t)) for l2, tr in by_sess.get(sess, [])]
        v = [(l2, x) for l2, x in v if np.isfinite(x)]
        if v:
            all_[eid] = float(np.mean([x for _, x in v]))
        o = [x for l2, x in v if l2 != lab]
        if o:
            oth[eid] = float(np.mean(o))
    return all_, oth


def consensus_scores(e: pd.DataFrame) -> dict:
    """e: entry-level pred, cons_all, cons_oth, sess. Spearman pooled / within student / between
    students against each consensus; MAE and RMSE of the score and of a constant (the consensus mean)."""
    from scripts.clustering.training_variants import rank_corr

    out = {}
    for col in ("cons_all", "cons_oth"):
        d = e[np.isfinite(e[col]) & np.isfinite(e["pred"])]
        if len(d) < 20:
            continue
        within = [rank_corr(g["pred"], g[col]) for _, g in d.groupby("sess") if len(g) >= 10]
        within = [x for x in within if np.isfinite(x)]
        m = d.groupby("sess")[["pred", col]].mean()
        y, p = d[col].to_numpy(float), d["pred"].to_numpy(float)
        out[col] = {"entries": int(len(d)), "spearman": rank_corr(p, y),
                    "spearman_within_student": float(np.mean(within)) if within else np.nan,
                    "spearman_between_students": rank_corr(m["pred"], m[col]),
                    "mae": float(np.mean(np.abs(p - y))), "rmse": float(np.sqrt(np.mean((p - y) ** 2))),
                    "constant_mae": float(np.mean(np.abs(y.mean() - y))), "constant_rmse": float(y.std())}
    return out


# ------------------------------------------------------------------ the sequence models
def make_net(c_in: int, n_lab: int, n_static: int, gated: bool):
    import torch
    from torch import nn

    class SeqNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Sequential(nn.Linear(c_in, 32), nn.ReLU(), nn.Dropout(0.2))
            self.gru = nn.GRU(32, 64, batch_first=True)
            self.head = nn.Sequential(nn.Linear(64 + n_lab, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1))
            self.gated = gated
            if gated:
                self.base = nn.Linear(n_static + n_lab, 1)
                self.gate = nn.Sequential(nn.Linear(64 + n_lab, 16), nn.ReLU(), nn.Linear(16, 1))
                nn.init.constant_(self.gate[-1].bias, -2.0)
                nn.init.zeros_(self.head[-1].weight)
                nn.init.zeros_(self.head[-1].bias)

        def forward(self, x, lab, s=None):
            _, h = self.gru(self.proj(x))
            z = torch.cat([h[-1], lab], 1)
            if not self.gated:
                return self.head(z).squeeze(1)
            base = self.base(torch.cat([s, lab], 1)).squeeze(1)
            return base + 0.5 * torch.sigmoid(self.gate(z)).squeeze(1) * torch.tanh(self.head(z)).squeeze(1)

    return SeqNet()


def fit_seq(r: pd.DataFrame, Xseq: np.ndarray, Xs: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray,
            gated: bool, seeds: list[int], epochs: int, patience: int, device: str) -> tuple[np.ndarray, dict]:
    """The mean over seeds of a sequence model's test scores (rating scale); info: epochs used and
    the inner validation Spearman per seed."""
    import torch

    from scripts.clustering.training_variants import entry_scores, within_labeler_spearman

    labs = sorted(r.loc[train, "labeler"].unique())
    L = np.zeros((len(r), len(labs)), np.float32)
    li = r["labeler"].map({l: i for i, l in enumerate(labs)}).to_numpy()
    okl = pd.notna(li)
    L[np.flatnonzero(okl), li[okl].astype(int)] = 1.0
    tr_all = train & np.isfinite(y)
    lab_mean = pd.Series(y[tr_all]).groupby(r.loc[tr_all, "labeler"].to_numpy()).mean()
    off = r["labeler"].map(lab_mean).to_numpy(float)
    yc = (y - off).astype(np.float32)
    # static inputs (G2): train medians and SDs
    med = np.nanmedian(Xs[tr_all], 0)
    med = np.where(np.isfinite(med), med, 0.0)
    Z = np.where(np.isfinite(Xs), Xs, med)
    mu, sd = Z[tr_all].mean(0), Z[tr_all].std(0)
    sd[sd < 1e-9] = 1.0
    S = ((Z - mu) / sd).astype(np.float32)
    cls = r["cls"].to_numpy()
    tcls = np.unique(cls[tr_all])
    preds, info = [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        if len(tcls) >= 3:
            val_cls = rng.choice(tcls, max(1, len(tcls) // 5), replace=False)
            vm = tr_all & np.isin(cls, val_cls) & ~r["aug"].to_numpy(bool)
            fm = tr_all & ~np.isin(cls, val_cls)
        else:                                      # too few class sessions to hold one out: no early stopping
            vm, fm = np.zeros(len(r), bool), tr_all
        torch.manual_seed(seed)
        net = make_net(Xseq.shape[2], len(labs), S.shape[1], gated).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        T = lambda a: torch.as_tensor(a, device=device)
        fi = np.flatnonzero(fm)

        def predict(mask):
            net.eval()
            idx = np.flatnonzero(mask)
            out = np.zeros(len(idx), np.float32)
            with torch.no_grad():
                for a in range(0, len(idx), 2048):
                    b = idx[a:a + 2048]
                    out[a:a + len(b)] = net(T(Xseq[b]), T(L[b]), T(S[b])).cpu().numpy()
            return out

        best, best_state, bad, used = -np.inf, None, 0, 0
        for ep in range(epochs):
            net.train()
            perm = rng.permutation(fi)
            for a in range(0, len(perm), 256):
                b = perm[a:a + 256]
                opt.zero_grad()
                loss = torch.mean((net(T(Xseq[b]), T(L[b]), T(S[b])) - T(yc[b])) ** 2)
                loss.backward()
                opt.step()
            score = within_labeler_spearman(entry_scores(r, vm, predict(vm))) if vm.any() else float(ep)
            used = ep + 1
            if np.isfinite(score) and score > best + 1e-4:          # without a validation set: the last epoch
                best, bad = score, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        if best_state is not None:
            net.load_state_dict(best_state)
        p = np.full(len(r), np.nan)
        p[test] = predict(test) + off[test]
        preds.append(p)
        info.append({"seed": seed, "epochs": used, "val_spearman": float(best)})
    return np.nanmean(np.stack(preds), 0), {"seeds": info}


# ------------------------------------------------------------------ the run
def main() -> None:
    import warnings

    from scripts.analysis.imbalance_scoring import levels_of, to_levels
    from scripts.clustering.common import SELF, base_columns, base_parser, folds, label_table, load
    from scripts.clustering.feature_similarity import load_tracks
    from scripts.clustering.sequence_inputs import CHANNELS, build_cache, row_sequences
    from scripts.clustering.training_variants import RIDGE_GRID, entry_scores, evaluate, fit_predict

    warnings.filterwarnings("ignore", message="Mean of empty slice")
    ap = base_parser(__doc__)
    ap.set_defaults(config="docs/experiments/13_temporal.json", out="outputs/experiments/10_clustering_v2")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--device", default=None, help="torch device (default: cuda if available, else cpu)")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--subject-folds", type=int, default=5)
    ap.add_argument("--splits", nargs="*", default=["group", "subject"], choices=["group", "subject"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg, out = load(args)
    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device.isdigit():                       # followups passes a GPU index, as for posture
        device = f"cuda:{device}"
    rng = np.random.default_rng(args.seed)
    t_start = time.monotonic()

    r = label_table(cfg)
    r = r[~r["aug"].astype(bool)].reset_index(drop=True).copy()
    parts = r["session"].str.split("/")
    r["cls"] = parts.str[0] + "/" + parts.str[1]
    r["sess"] = r["cls"] + "/" + r["sid"].astype(str)
    cols = base_columns(cfg, r)
    Xs = r[cols].to_numpy(float)
    stems = sorted(r["stem"].unique())
    cdir = build_cache(cfg, stems)
    Xseq, cov = row_sequences(cdir, r, args.steps)
    Xmean = Xseq.mean(1)
    ent = r.drop_duplicates("entry_id")
    c_all, c_oth = consensus_both(ent, load_tracks(cfg, ent), SELF)
    r["cons_all"] = r["entry_id"].map(c_all).astype(float)
    r["cons_oth"] = r["entry_id"].map(c_oth).astype(float)
    coverage = {"rows": int(len(r)), "recordings": len(stems), "channels": CHANNELS, "steps": args.steps,
                "mean_share_of_seconds_with_the_student": float(cov.mean()),
                "rows_without_any_second": float(np.mean(cov == 0)),
                "consensus_all_defined": float(r["cons_all"].notna().mean()),
                "consensus_others_defined": float(r["cons_oth"].notna().mean()), "device": device}
    print(f"{len(r)} original rows, {len(stems)} recordings, {len(cols)} base columns, sequences of {args.steps} s x "
          f"{Xseq.shape[2]} inputs (cache {cdir}); the student is in {cov.mean():.1%} of the seconds, "
          f"{np.mean(cov == 0):.1%} of rows have none; consensus defined for {r['cons_all'].notna().mean():.1%} "
          f"(others {r['cons_oth'].notna().mean():.1%}); device {device}", flush=True)
    rating = r["rating"].to_numpy(float)
    seeds = [args.seed + i for i in range(args.seeds)]
    res = {"settings": {k: v for k, v in vars(args).items() if k != "set"}, "coverage": coverage, "splits": {}}
    saved_e = {}
    for split in args.splits:
        res["splits"][split] = {}
        fold_list = list(folds(r, "group")) if split == "group" else list(subject_folds(r, args.subject_folds, args.seed))
        for track in ("experts", "self"):
            in_track = (r["labeler"] != SELF).to_numpy() if track == "experts" else (r["labeler"] == SELF).to_numpy()
            y = to_levels(rating, levels_of(track)).astype(float)
            preds = {a: [] for a in ("R0", "R1", "G1", "G2")}
            info = {a: {} for a in preds}
            for name, tr, te in fold_list:
                trm, tem = tr & in_track, te & in_track
                if trm.sum() < 50 or tem.sum() == 0:
                    continue
                for arm, XX in (("R0", Xs), ("R1", Xmean)):
                    p, ch = fit_predict(r, XX, y, trm, tem, "ridge", True, RIDGE_GRID, rng=rng)
                    ok = tem & np.isfinite(p)
                    preds[arm].append(entry_scores(r, ok, p[ok]))
                    info[arm][name] = ch
                for arm, gated in (("G1", False), ("G2", True)):
                    p, inf = fit_seq(r, Xseq, Xs, y, trm, tem, gated, seeds, args.epochs, args.patience, device)
                    ok = tem & np.isfinite(p)
                    preds[arm].append(entry_scores(r, ok, p[ok]))
                    info[arm][name] = inf
                print(f"  {split} / {track} fold {name}: done ({time.monotonic() - t_start:.0f} s)", flush=True)
            if not all(preds.values()):
                res["splits"][split][track] = {"skipped": "no fold had enough rows"}
                continue
            e_by_arm = {a: pd.concat(v, ignore_index=True) for a, v in preds.items()}
            n_cls = r.loc[in_track, "cls"].nunique()
            W = (rng.multinomial(n_cls, np.full(n_cls, 1 / n_cls), size=args.boot) if args.boot and n_cls >= 3
                 else np.zeros((0, n_cls)))
            pairs = PRIMARY + [("G1", "R0"), ("R1", "R0")]
            alpha = (lambda a, b: PRIMARY_ALPHA if (a, b) in PRIMARY and split == "group" and track == "experts"
                     else 0.05)
            ev = evaluate(e_by_arm, track, W, pairs, alpha)
            emap = r.drop_duplicates("entry_id").set_index("entry_id")[["sess", "cons_all", "cons_oth"]]
            ev["consensus"] = {a: consensus_scores(e.join(emap, on="entry_id")) for a, e in e_by_arm.items()}
            ev["fits"] = info
            res["splits"][split][track] = ev
            saved_e[(split, track)] = e_by_arm["R0"]
            print(f"\n=== {split} split, {track}: {next(iter(ev['arms'].values()))['entries']} entries")
            for arm, m in ev["arms"].items():
                cs = ev["consensus"].get(arm, {}).get("cons_oth", {})
                print(f"  {arm}  QWK {m['qwk']:+.3f}  macro-F1 {m['macro_f1']:.3f}  Spearman {m['spearman']:+.3f} "
                      f"(within labeler {m['spearman_within_labeler']:+.3f})  | vs others' consensus: Spearman "
                      f"{cs.get('spearman', np.nan):+.3f}, within student {cs.get('spearman_within_student', np.nan):+.3f}, "
                      f"between {cs.get('spearman_between_students', np.nan):+.3f}")
            for name, d in ev["differences"].items():
                q = d["qwk"]
                print(f"  {name:10s} QWK {q['diff']:+.3f} [{q['lo']:+.3f}, {q['hi']:+.3f}] ({q['level']:.2%})")
    # what the stricter split costs: R0 on the subject split against R0 on the group split
    res["split_cost"] = {}
    for track in ("experts", "self"):
        if ("group", track) in saved_e and ("subject", track) in saved_e:
            in_track = (r["labeler"] != SELF) if track == "experts" else (r["labeler"] == SELF)
            n_cls = r.loc[in_track, "cls"].nunique()
            W = rng.multinomial(n_cls, np.full(n_cls, 1 / n_cls), size=args.boot) if args.boot else np.zeros((0, n_cls))
            res["split_cost"][track] = evaluate({"R0 subject split": saved_e[("subject", track)],
                                                 "R0 group split": saved_e[("group", track)]}, track, W,
                                                [("R0 subject split", "R0 group split")], lambda a, b: 0.05)
            q = res["split_cost"][track]["differences"]["R0 subject split - R0 group split"]["qwk"]
            print(f"\nR0, subject split - group split ({track}): QWK {q['diff']:+.3f} [{q['lo']:+.3f}, {q['hi']:+.3f}]")
    res["minutes"] = (time.monotonic() - t_start) / 60
    d = out / "temporal"
    d.mkdir(parents=True, exist_ok=True)
    (d / "temporal.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(f"\nwrote {d / 'temporal.json'} ({res['minutes']:.1f} min)")


if __name__ == "__main__":
    main()
