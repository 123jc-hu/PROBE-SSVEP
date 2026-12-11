"""Per-trial predictions -> per-subject measures in results/*.csv. Needs the predictions of all experiments.

Besides one file per experiment: session.csv (Fig. 3), commands.csv (Fig. 2) and accepted.csv, the trials whose
labels MLS learns from (Supplementary Section S7).
"""

from common import MAIN, NAMES, WINDOWS, path

import csv
from collections import defaultdict

import numpy as np

from probe.datasets import CACHE, ROOT, SPECS
from probe.protocol import EARLY, SPLITS, measures

BIN = 20                                                     # presentations per point of Fig. 3
SESSION = ("fbcca", "fbcca_mls", "oacca", "oaeca", "probe")


def write(name, rows):
    """One column per method; a method that was not run in a condition leaves its cells empty."""
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with open(ROOT / f"results/{name}.csv", "w", newline="") as fh:
        out = csv.DictWriter(fh, columns, lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def subject_rows(experiment, name, window, split, s):
    with np.load(path(experiment, name, window, split, s)) as d:
        d = dict(d)
    y, new, seen = (d.pop(k) for k in ("y", "new", "seen"))
    by_method = {k: measures(pred, y, new, seen, window) for k, pred in d.items()}
    for k in {m.rsplit("_", 1)[0] for m in by_method if m.startswith("probe_k")}:       # average over the draws of source subjects
        draws = [by_method.pop(f"{k}_{i}") for i in range(3)]
        by_method[k] = {m: np.mean([v[m] for v in draws]) for m in draws[0]}
    if experiment in ("main", "baselines"):                                             # share of new-command trials decided as a seen command
        early = np.isin(y[:, :EARLY], new)
        for k, pred in d.items():
            by_method[k]["new_as_seen_early"] = np.mean(~np.isin(pred[:, :EARLY], new)[early])
    key = dict(dataset=name, window=window, split=split, subject=s + 1)
    out = defaultdict(list)
    out[experiment] = [dict(key, measure=m, **{k: float(by_method[k][m]) for k in sorted(by_method)}) for m in next(iter(by_method.values()))]
    if experiment == "main":
        take, label = d["oaeca_bta"] == d["mls"], d["oaeca_bta"]                       # the decisions of PROBE that update the prior
        out["accepted"].append(dict(key, trials=y.size, accepted=int(take.sum()), correct=int((take & (label == y)).sum()),
                                    accepted_new=int((take & np.isin(label, new)).sum()), correct_new=int((take & np.isin(label, new) & (label == y)).sum())))
    if experiment == "main" and window == MAIN:
        is_new = np.isin(y, new)
        for j in range(y.shape[1] // BIN):
            part = slice(j * BIN, (j + 1) * BIN)
            out["session"].append(dict(key, last_presentation=part.stop, **{k: float((d[k] == y)[:, part][is_new[:, part]].mean()) for k in SESSION}))
        with np.load(CACHE / f"{name}_{MAIN}s.npz") as z:
            freqs = z["freqs"]
        for segment, cut in (("early", EARLY), ("all", y.shape[1])):
            for c in range(len(new) + len(seen)):
                hit = y[:, :cut] == c
                out["commands"].append(dict(key, segment=segment, command=c, freq=freqs[c], new=bool(np.isin(c, new)),
                                            **{k: float((d[k][:, :cut] == y[:, :cut])[hit].mean()) for k in ("oaeca", "probe")}))
    return out


if __name__ == "__main__":
    (ROOT / "results").mkdir(exist_ok=True)
    out = defaultdict(list)
    for experiment in ("main", "baselines", "ablations", "demonstration"):
        for name in NAMES:
            for window in (MAIN,) if experiment == "ablations" else WINDOWS:
                for split in SPLITS:
                    for s in range(SPECS[name].subjects):
                        for k, v in subject_rows(experiment, name, window, split, s).items():
                            out[k] += v
        print(experiment, flush=True)
    for name, rows in out.items():
        write(name, rows)
