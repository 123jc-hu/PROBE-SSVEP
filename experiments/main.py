"""PROBE, its parts and variants, the decoders it extends and PILOT on all datasets, splits and window lengths
(Sections 6.1-6.6, Supplementary Sections S3, S4, S7, S8, S10 and S11).

Names: `_mls` fuses a decoder with MLS that learns the user, `_mls_fixed` with MLS of the session start.
"""

from common import MAIN, NAMES, WINDOWS, fold, n_folds, path, run, save, stack, test_outputs

import numpy as np

from probe import oacca, oaeca
from probe.bta import BTA
from probe.datasets import SPECS
from probe.fbcca import fbcca_scores
from probe.mls import MLS, decreasing_weight, fuse, measured_noise
from probe.pilot import fit_pilot, pilot_scores
from probe.prior import fit_prior
from probe.protocol import SPLITS

WEIGHTS = (0.25, 0.5, 2, 4)                                  # fusion weights of Section 6.6
DESIGNS = ("Benchmark", "BETA")                              # where the designs that were not adopted were compared (S7)


def job(name, window, i):
    ds, train, test = fold(name, window, i)
    f, p = ds.freqs, ds.phases
    priors = {b: fit_prior(ds, train, b) for b in SPLITS}
    pilots = {b: fit_pilot(ds, train, priors[b].seen) for b in SPLITS}
    noise = {b: measured_noise(ds, train, priors[b]) for b in SPLITS} if name in DESIGNS else {}
    for s in test:
        x = ds.x[s]
        trials = oaeca.prepare(x, f, p, SPECS[name].neighbors)
        fb = fbcca_scores(x, f)
        # The decoders do not depend on the split.
        decoders = [dict(fbcca=fb[o], oacca=oacca.oacca_scores(oacca.prepare(x, f, p), o), oaeca=oaeca.oaeca_scores(trials, o)[0]) for o in ds.orders]
        for b, prior in priors.items():
            mls, bta, pred = MLS(x, prior, f, p), BTA(trials, prior, f, p), {}
            measured = MLS(x, prior, f, p, noise=noise[b]) if b in noise else None
            for o, dec in zip(ds.orders, decoders):
                bo = oaeca.oaeca_scores(trials, o, coefficients=bta)[0]
                start, learned = mls.start[o], mls.learn(bo, o)
                mean, var = mls.posterior(mls.gains[o], mls.accepted(bo, o))
                scores = dict(dec, pilot=pilot_scores(trials, x, fb, o, pilots[b], f, p, prior.seen), mls=start, oaeca_bta=bo,
                              probe=fuse(bo, learned), probe_fixed=fuse(bo, start),
                              probe_decreasing=fuse(bo, learned, decreasing_weight(len(o), len(f))),
                              probe_own=fuse(bo, mls.learn(bo, o, shared=False)), probe_true_labels=fuse(bo, mls.learn(bo, o, labels=ds.y[o])),
                              probe_zero_variance=fuse(bo, mls.score(mls.pe[o], mean, 0 * var)))
                for k, v in dec.items():
                    scores |= {f"{k}_mls": fuse(v, mls.learn(v, o)), f"{k}_mls_fixed": fuse(v, start)}
                if window == MAIN:
                    scores |= {f"probe_w{v}": fuse(bo, learned, v) for v in WEIGHTS}
                if measured is not None:
                    scores |= dict(probe_noise=fuse(bo, measured.learn(bo, o)), probe_noise_fixed=fuse(bo, measured.start[o]))
                for k, v in scores.items():
                    pred.setdefault(k, []).append(v.argmax(1))
            save(path("main", name, window, b, s), y=ds.y[ds.orders], new=prior.new, seen=prior.seen, **stack(pred))


if __name__ == "__main__":
    run(job, [(nm, w, i) for nm in NAMES for w in WINDOWS for i in range(n_folds(nm))], lambda *j: test_outputs("main", *j))
