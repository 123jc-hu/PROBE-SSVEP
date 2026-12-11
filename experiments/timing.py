"""Computation time on one thread (Section 6.6, Supplementary Table S17): Benchmark, high split, 0.5 s, subject 1, first presentation order.

Writes results/timing.json; median of three runs.
"""

from common import MAIN

import json
from time import perf_counter

import numpy as np

from probe import oacca, oaeca
from probe.bta import BTA
from probe.datasets import ROOT, SPECS, load, load_broadband
from probe.fbcca import fbcca_scores
from probe.mls import MLS, fuse
from probe.online_ls import online_ls_scores
from probe.pilot import fit_pilot, pilot_scores
from probe.prior import fit_prior
from probe.protocol import command_split
from probe.transfer import cssft_fit, cssft_scores, ottcca_predictions, transferred_templates, ttcca_scores

REPEATS = 3


def timed(fn):
    times = []
    for _ in range(REPEATS):
        start = perf_counter()
        out = fn()
        times.append(perf_counter() - start)
    return float(np.median(times)), out


if __name__ == "__main__":
    name, s = "Benchmark", 0
    ds, spec, wide = load(name, MAIN), SPECS[name], load_broadband(name, MAIN)
    train = next(train for train, test in ds.folds if s in test)
    x, o, f, p = ds.x[s], ds.orders[0], ds.freqs, ds.phases
    seen = command_split(f, "high").seen
    offline = {}
    offline["probe"], prior = timed(lambda: fit_prior(ds, train, "high"))
    offline["pilot"], model = timed(lambda: fit_pilot(ds, train, seen))
    offline["ttcca"], templates = timed(lambda: transferred_templates(wide, ds.y, train, seen, spec.blocks))
    offline["ottcca"] = offline["ttcca"]
    offline["cssft"], filters = timed(lambda: cssft_fit(ds, train, seen))
    prepare = lambda: oaeca.prepare(x, f, p, spec.neighbors)

    def probe():
        trials = prepare()
        host = oaeca.oaeca_scores(trials, o, coefficients=BTA(trials, prior, f, p))[0]
        return fuse(host, MLS(x, prior, f, p).learn(host, o))

    online = dict(fbcca=lambda: fbcca_scores(x, f), oacca=lambda: oacca.oacca_scores(oacca.prepare(x, f, p), o),
                  oaeca=lambda: oaeca.oaeca_scores(prepare(), o), otdca=lambda: online_ls_scores("otdca", x[o], f, p, np.random.default_rng(0)),
                  ttcca=lambda: ttcca_scores(wide[s], f, seen, templates), ottcca=lambda: ottcca_predictions(wide[s], f, seen, templates, len(train), o),
                  cssft=lambda: cssft_scores(x, f, seen, filters), pilot=lambda: pilot_scores(prepare(), x, fbcca_scores(x, f), o, model, f, p, seen), probe=probe)
    per_decision = {k: 1000 * timed(fn)[0] / len(o) for k, fn in online.items()}
    out = dict(threads=1, repeats=REPEATS, condition="Benchmark, high split, 0.5-s window, subject 1, first presentation order, 31 source subjects",
               offline_s=offline, per_decision_ms=per_decision)
    (ROOT / "results/timing.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
