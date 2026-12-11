"""Demonstration with a flicker that is not a command (Supplementary Section S13).

The middle new command serves as the demonstration: windows of its first trial enter the update with their known
label, and its trials are removed from the session. All decisions are made among the remaining commands.
"""

from common import MAIN, NAMES, WINDOWS, fold, n_folds, path, run, save, stack, test_outputs

import numpy as np

from probe import oaeca
from probe.bta import BTA
from probe.datasets import SPECS, raw_subject, window_subbands
from probe.mls import MLS, fuse
from probe.preprocess import FS
from probe.prior import fit_prior, project, trial_gains
from probe.protocol import SPLITS

SECONDS, N_WINDOWS = 2.0, 4                                  # demonstration flicker and windows taken from it


def aligned_shifts(freq, targets, latest, half):
    """Samples near each target time at which the stimulus phase is closest to that at onset; seconds after the first window."""
    out = []
    for t in targets:
        lo, hi = (0, round(half * FS)) if t == 0 else (round((t - half) * FS), round((t + half) * FS))
        n = np.arange(lo, min(hi, int(np.floor(latest * FS))) + 1)
        cycles = n * freq / FS
        out.append(n[np.argmin(np.abs(cycles - np.round(cycles)))] / FS)
    return np.array(out)


def demonstration_shifts(name, freq, window):
    latest = SECONDS - window
    main = aligned_shifts(freq, np.linspace(0, latest, N_WINDOWS), latest, min(0.25, latest / (N_WINDOWS - 1) / 2))
    out = {"demo": main}
    if window == MAIN:                                       # amount of demonstration data; 4 s only on Benchmark, which flickers for 5 s
        out |= {"demo_0.5s": main[:1], "demo_1s": main[:2]}
        if name == "Benchmark":
            out["demo_4s"] = aligned_shifts(freq, np.arange(8) * 0.5, 5 - window, 0.25)
    return out


def update_with_demonstration(prior, gains, demo):
    """The prior after the demonstration gains (n, K, H): (for BTA, for MLS).

    The phase error of the demonstrated command, averaged per sub-band and harmonic, rotates the mean and the phase of
    all new commands. BTA receives the windows themselves as trials. MLS takes the posterior of the demonstrated
    command, which it keeps during the session: the shared deviation does not reach it.
    """
    mean, var, phase, load, own = (a.copy() for a in (prior.mean, prior.var, prior.phase, prior.load, prior.own))
    turn = np.angle((gains * np.conj(prior.mean[:, :, demo])).sum(0))
    mean[:, :, prior.new] *= np.exp(1j * turn)[:, :, None]
    phase[:, :, prior.new] += turn[:, :, None]
    n, v = len(gains), var[:, :, demo]
    posterior, posterior_var = mean.copy(), var.copy()
    posterior[:, :, demo] += n * v / (n * v + prior.noise) * (gains.mean(0) - mean[:, :, demo])
    posterior_var[:, :, demo] = v * prior.noise / (n * v + prior.noise)
    load[:, :, demo], own[:, :, demo] = 0, posterior_var[:, :, demo]
    return prior._replace(mean=mean), prior._replace(mean=posterior, var=posterior_var, phase=phase, load=load, own=own)


def job(name, window, i):
    ds, train, test = fold(name, window, i)
    f, p, nf = ds.freqs, ds.phases, len(ds.freqs)
    for b in SPLITS:
        prior = fit_prior(ds, train, b)
        new = prior.new
        demo = int(new[np.argmin(np.abs(f[new] - f[new].mean()))])
        orders = np.stack([o[ds.y[o] != demo] for o in ds.orders])
        shifts = demonstration_shifts(name, f[demo], window)
        for s in test:
            x = ds.x[s]
            first = raw_subject(name, s)[0][demo:demo + 1]                              # trial of the command in the first block
            windows = {k: np.stack([window_subbands(name, first, window, d)[0] for d in v]) for k, v in shifts.items()}
            start = np.cumsum([len(x)] + [len(v) for v in windows.values()])
            index = {k: np.arange(a, a + len(v)) for (k, v), a in zip(windows.items(), start)}
            trials = oaeca.prepare(np.concatenate([x, *windows.values()]), f, p, SPECS[name].neighbors)
            n_demo = len(shifts["demo"])
            gains = trial_gains(project(windows["demo"], prior.w), np.full(n_demo, f[demo]), p[demo] + 2 * np.pi * f[demo] * shifts["demo"])
            for_bta, for_mls = update_with_demonstration(prior, gains, demo)
            mls = MLS(x, for_mls, f, p, hidden=demo)
            bta, pred = BTA(trials, for_bta, f, p), {}

            def with_demo(key, o, **kw):
                known = np.eye(nf)[np.full(len(index[key]), demo)]                      # a one-hot baseline fixes the label
                scores, labels = oaeca.oaeca_scores(trials, np.concatenate([index[key], o]),
                                                    baseline=np.concatenate([known, oaeca.cca_baseline(trials, o)]), **kw)
                assert (labels[:len(known)] == demo).all()
                return scores[len(known):]

            for o in orders:
                host = with_demo("demo", o, coefficients=bta)
                scores = dict(oaeca=oaeca.oaeca_scores(trials, o)[0], oaeca_bta_demo=host, probe_demo=fuse(host, mls.learn(host, o)),
                              probe_demo_fixed=fuse(host, mls.start[o]), **{f"oaeca_{k}": with_demo(k, o) for k in index})
                for k, v in scores.items():
                    v[:, demo] = -np.inf
                    pred.setdefault(k, []).append(v.argmax(1))
            save(path("demonstration", name, window, b, s), y=ds.y[orders], new=np.setdiff1d(new, [demo]), seen=prior.seen, **stack(pred))


if __name__ == "__main__":
    run(job, [(nm, w, i) for nm in NAMES for w in WINDOWS for i in range(n_folds(nm))], lambda *j: test_outputs("demonstration", *j))
