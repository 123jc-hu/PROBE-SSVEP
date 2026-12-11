"""Published baselines other than the decoders of main.py (Table 3, Fig. 4): online TDCA, msTRCA, msCCA, tt-CCA,
ott-CCA and CSSFT; and the three UOA methods with BTA, MLS or both (Section 6.5, S9).

Online TDCA runs at all window lengths, the others at 0.5 s.
"""

from common import MAIN, NAMES, WINDOWS, fold, n_folds, path, run, save, selected, stack, test_outputs

import numpy as np

from probe.datasets import SPECS, load_broadband
from probe.mls import MLS, fuse
from probe.online_ls import online_ls_scores
from probe.prior import fit_prior
from probe.protocol import SPLITS, command_split
from probe.transfer import cssft_fit, cssft_scores, ottcca_predictions, transferred_templates, ttcca_scores

ONLINE = ("otdca", "omstrca", "omscca")
REFRESH = {"Kim2025": 120}                                   # Hz; all other monitors 60


def online(name, window, s, ds, priors):
    """Scores of each method in each presentation order; at 0.5 s also with BTA for each split."""
    out = {}
    for j, o in enumerate(ds.orders):
        for m, method in enumerate(ONLINE if window == MAIN else ONLINE[:1]):
            rng = lambda: np.random.default_rng([NAMES.index(name), s, j, int(window * 10), m])
            run_ = lambda prior=None: online_ls_scores(method, ds.x[s][o], ds.freqs, ds.phases, rng(), REFRESH.get(name, 60), prior)
            out.setdefault(method, []).append(run_())
            for b, prior in priors.items():
                out.setdefault((method, b), []).append(run_(prior))
    return out


def job(name, window, i):
    ds, train, test = fold(name, window, i)
    f, y = ds.freqs, ds.y[ds.orders]
    priors = {b: fit_prior(ds, train, b) for b in SPLITS} if window == MAIN else {}
    scores = {s: online(name, window, s, ds, priors) for s in test}
    if window == MAIN:
        wide = load_broadband(name, window)
    for b in SPLITS:
        new, seen, _ = command_split(f, b)
        if window == MAIN:
            templates = transferred_templates(wide, ds.y, train, seen, SPECS[name].blocks)
            filters = cssft_fit(ds, train, seen)
        for s in test:
            sc = scores[s]
            pred = {m: [v.argmax(1) for v in sc[m]] for m in ONLINE if m in sc}
            if window == MAIN:
                mls = MLS(ds.x[s], priors[b], f, ds.phases)
                for m in ONLINE:
                    for o, u, ub in zip(ds.orders, sc[m], sc[m, b]):
                        for k, v in {f"{m}_bta": ub, f"{m}_mls": fuse(u, mls.learn(u, o)), f"{m}_mls_fixed": fuse(u, mls.start[o]),
                                     f"{m}_bta_mls": fuse(ub, mls.learn(ub, o))}.items():
                            pred.setdefault(k, []).append(v.argmax(1))
                pred |= dict(ttcca=ttcca_scores(wide[s], f, seen, templates).argmax(1)[ds.orders],
                             ottcca=[ottcca_predictions(wide[s], f, seen, templates, len(train), o) for o in ds.orders],
                             cssft=cssft_scores(ds.x[s], f, seen, filters).argmax(1)[ds.orders])
            save(path("baselines", name, window, b, s), y=y, new=new, seen=seen, **stack(pred))


if __name__ == "__main__":
    for name in selected():
        load_broadband(name, MAIN)                           # written once, before the workers start
    run(job, [(nm, w, i) for nm in NAMES for w in WINDOWS for i in range(n_folds(nm))], lambda *j: test_outputs("baselines", *j))
