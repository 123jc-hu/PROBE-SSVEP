"""Further analyses at 0.5 s: parts of the MLS score and the harmonics it uses (Table 4, S5), in-band variance at the
new commands (Section 6.3, S6), number of source subjects (Section 6.6, S11) and true labels in the host (S14)."""

from common import MAIN, NAMES, fold, n_folds, path, run, save, stack, test_outputs

import numpy as np

from probe import oaeca
from probe.bta import BTA
from probe.datasets import SPECS
from probe.fbcca import band_weights
from probe.mls import MLS, fuse
from probe.prior import fit_prior, project, templates
from probe.protocol import SPLITS

LABELS = ("Benchmark", "BETA", "UCSD", "Wearable")
K, DRAWS = (5, 10, 20), 3


def source_counts(name):
    return K[:1] if name == "UCSD" else K                    # nine source subjects per fold


def draw_sources(name, i, k, draw, train):
    """k source subjects of fold i without replacement; the same for both splits."""
    rng = np.random.default_rng([NAMES.index(name), i, k, draw])
    return [int(s) for s in np.sort(rng.choice(np.asarray(train), k, replace=False))]


def correlation(e, t):
    t = t - t.mean(-1, keepdims=True)
    t /= np.linalg.norm(t, axis=-1, keepdims=True) + 1e-6
    return np.einsum("nkt,fkt,k->nf", e, t, band_weights(e.shape[1]))


def parts(x, prior, mls, f, p):
    """Frozen scores of all trials: the prior mean as a template, MLS without variance or without mean, and MLS and the
    template with the first one or two harmonics only, at all commands."""
    e = project(x, prior.w)
    template = lambda g: correlation(e, templates(g, f, p, x.shape[-1]))
    out = dict(template=template(prior.mean), mls_zero_variance=mls.frozen(prior.mean, 0 * prior.var),
               mls_zero_mean=mls.frozen(0 * prior.mean, prior.var))
    for k in (1, 2):
        g, v = prior.mean.copy(), prior.var.copy()
        g[:, k:], v[:, k:] = 0, 0
        out |= {f"template_h{k}": template(g), f"mls_h{k}": mls.frozen(g, v)}
    return out


def in_band(prior, f):
    """The variance at the new commands as at the seen ones, and the shared deviation transferred to them in full."""
    seen = prior.seen[:1]
    return prior._replace(var=np.repeat(prior.var[:, :, seen], len(f), 2), own=np.repeat(prior.own[:, :, seen], len(f), 2),
                          load=np.ones_like(prior.load))


def true_labels(trials, order, y, use):
    """OAECA that updates with the true label where `use`: a one-hot baseline always wins the label cleaning."""
    cca = oaeca.cca_baseline(trials, order)
    scores, labels = oaeca.oaeca_scores(trials, order, baseline=np.where(use[:, None], np.eye(cca.shape[1])[y], cca))
    scores[0] = cca[0]                                       # the first output is the baseline and would reveal the label
    assert np.array_equal(labels[use], y[use])
    return scores


def job(name, window, i):
    ds, train, test = fold(name, window, i)
    f, p = ds.freqs, ds.phases
    trials = {s: oaeca.prepare(ds.x[s], f, p, SPECS[name].neighbors) for s in test}
    for b in SPLITS:
        prior = fit_prior(ds, train, b)
        variants = {"in_band": in_band(prior, f)}
        variants |= {f"k{k}_{d}": fit_prior(ds, draw_sources(name, i, k, d, train), b) for k in source_counts(name) for d in range(DRAWS)}
        for s in test:
            x, pred = ds.x[s], {}
            frozen = parts(x, prior, MLS(x, prior, f, p), f, p)
            mls = {k: MLS(x, v, f, p) for k, v in variants.items()}
            bta = {k: BTA(trials[s], v, f, p) for k, v in variants.items()}
            for o in ds.orders:
                scores = {k: v[o] for k, v in frozen.items()}
                for k in variants:
                    host = oaeca.oaeca_scores(trials[s], o, coefficients=bta[k])[0]
                    scores[f"probe_{k}"] = fuse(host, mls[k].learn(host, o))
                    if k == "in_band":
                        scores |= dict(oaeca_bta_in_band=host, mls_in_band=mls[k].start[o])
                if name in LABELS:
                    y = ds.y[o]
                    scores |= dict(true_labels_new=true_labels(trials[s], o, y, np.isin(y, prior.new)),
                                   true_labels_all=true_labels(trials[s], o, y, np.ones(len(o), bool)))
                    pred.setdefault("labels_oaeca", []).append(oaeca.oaeca_scores(trials[s], o)[1])
                for k, v in scores.items():
                    pred.setdefault(k, []).append(v.argmax(1))
            save(path("ablations", name, window, b, s), y=ds.y[ds.orders], new=prior.new, seen=prior.seen, **stack(pred))


if __name__ == "__main__":
    run(job, [(nm, MAIN, i) for nm in NAMES for i in range(n_folds(nm))], lambda *j: test_outputs("ablations", *j))
