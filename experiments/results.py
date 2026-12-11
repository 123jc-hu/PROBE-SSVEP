"""Reading results/*.csv and the paired tests of Section 5.2."""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from probe.datasets import NAMES, ROOT
from probe.protocol import SPLITS

WINDOWS, MAIN = ("0.3", "0.5", "0.7", "1.0"), "0.5"
COLUMNS = [(nm, b) for nm in NAMES for b in SPLITS]          # the twelve combinations of dataset and split
TITLE = {"Kim2025": "Kim 2025"}
PUBLISHED = ("fbcca", "ttcca", "ottcca", "cssft", "oacca", "omscca", "omstrca", "otdca", "oaeca")
LABEL = dict(fbcca="FBCCA", ttcca="tt-CCA", ottcca="ott-CCA", cssft="CSSFT", oacca="OACCA", omscca="Online msCCA", omstrca="Online msTRCA",
             otdca="Online TDCA", oaeca="OAECA", pilot="PILOT", probe="PROBE", mls="Fixed MLS alone", oaeca_mls="OAECA + MLS",
             oaeca_bta="OAECA + BTA", fbcca_mls="FBCCA + MLS", oacca_mls="OACCA + MLS", probe_fixed="PROBE, fixed MLS",
             probe_own=r"PROBE, $\delta=0$")
KEYS = ("dataset", "window", "split", "subject", "measure")


def rows(name):
    with open(ROOT / f"results/{name}.csv") as fh:
        return list(csv.DictReader(fh))


def read(*names):
    """{(measure, window, split, dataset, method): values by subject}."""
    out = {}
    for name in names:
        for r in rows(name):
            for k, v in r.items():
                if k not in KEYS and v != "":
                    out.setdefault((r["measure"], r["window"], r["split"], r["dataset"], k), {})[int(r["subject"])] = float(v)
    return {k: np.array([v[s] for s in sorted(v)]) for k, v in out.items()}


def holm(p):
    """Holm-corrected p values in the order of the input."""
    p = np.asarray(p, float)
    order, out, running = np.argsort(p), np.empty(len(p)), 0.0
    for i, k in enumerate(order):
        running = out[k] = max(running, min(1.0, (len(p) - i) * p[k]))
    return out


def compare(pairs):
    """Two-sided Wilcoxon signed-rank tests of (a, b), corrected over the list: [(mean of a - b, p)]."""
    diffs = [np.round(a - b, 12) for a, b in pairs]          # equal differences of proportions must get equal ranks
    p = [wilcoxon(d).pvalue if d.any() else 1.0 for d in diffs]
    return [(float(np.round(d.mean(), 12)), float(q)) for d, q in zip(diffs, holm(p))]
