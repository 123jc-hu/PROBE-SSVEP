"""How the extrapolated prior compares with the responses it predicts, at 0.5 s (Section 6.3, Figs. 6 and 7,
Supplementary Section S6), and the variances of the prior (Sections 4.2 and 4.4, S7).

The reference prior is fitted at all commands, which the zero-calibration setting does not provide; it serves only for
these diagnostics, as do the true labels and the average responses of the test subjects. Writes to results/:
phase.csv, frozen_templates.csv, templates.csv, calibration.csv and prior_variance.csv.
"""

from common import DATA, MAIN, NAMES, n_folds

import csv
import multiprocessing as mp
import sys

import numpy as np

from probe.datasets import ROOT, SPECS, load
from probe.fbcca import band_weights, fbcca_scores
from probe.mls import MLS
from probe.prior import H, extrapolate, fit_prior, fit_response, harmonic_basis, kernel_gains, phase_fit, phase_lines, project, templates
from probe.protocol import SPLITS, command_split

SHIFT = 0.004                                                # s
TRACE = (13.8, 14.0, 14.8, 15.8)                             # Fig. 7: the seen command next to the band edge and three new commands


def shared_lines(g, freqs, seen):
    """Phase lines (K, H, F) with one latency for all harmonics, estimated from harmonics 1 and 2."""
    out, f = np.empty(g.shape), freqs[seen]
    for k in range(len(g)):
        taus = [-phase_fit(g[k, h, seen], f)[0] / (2 * np.pi * (h + 1)) for h in (0, 1)]
        tau = np.average(taus, weights=np.abs(g[k, :2, seen]).mean(0))
        for h in range(H):
            slope = -2 * np.pi * (h + 1) * tau
            out[k, h] = np.angle((g[k, h, seen] * np.exp(-1j * slope * f)).sum()) + slope * freqs
    return out


def deviation(phase, ref):
    """|phase - phase of ref| in degrees, (K, H, F)."""
    return np.abs(np.rad2deg(np.angle(np.exp(1j * phase) / ref)))


def align(g, ref, seen):
    """The spatial filter and the kernel may flip sign together: per sub-band, to the sign of ref at the seen commands."""
    sign = np.sign((g[:, :, seen] * np.conj(ref[:, :, seen])).real.sum((1, 2)))
    return g * sign[:, None, None], sign


def with_phase(g, phase, commands, harmonics):
    """g with the phase replaced at `commands` and `harmonics`; the magnitude is kept."""
    out, idx = g.copy(), np.ix_(range(len(g)), harmonics, commands)
    out[idx] = np.abs(g[idx]) * np.exp(1j * phase[idx])
    return out


def correlation(e, t):
    t = t - t.mean(-1, keepdims=True)
    t /= np.linalg.norm(t, axis=-1, keepdims=True) + 1e-6
    return np.einsum("nkt,fkt,k->nf", e, t, band_weights(e.shape[1]))


def phase(name, split, i):
    """Phase of the extrapolated prior against the reference, and new-command accuracy of frozen templates."""
    ds = DATA[name, MAIN]
    (train, test), f, p = ds.folds[i], ds.freqs, ds.phases
    every, (new, seen, _) = np.arange(len(f)), command_split(f, split)
    w_ref, r_ref = fit_response(ds, train, every)
    w, r = fit_response(ds, train, seen)
    ref = kernel_gains(r_ref, f)
    g, sign = align(kernel_gains(r, f), ref, seen)
    perm = np.random.default_rng(i).permutation(train)
    half = [kernel_gains(fit_response(ds, sorted(int(s) for s in q), every)[1], f) for q in (perm[:len(perm) // 2], perm[len(perm) // 2:])]
    half[1] = align(half[1], half[0], seen)[0]
    line, shared = phase_lines(g, f, seen), shared_lines(g, f, seen)
    dev = dict(extrapolated=deviation(line, ref)[0][:, new], shared_latency=deviation(shared, ref)[0][:, new],
               within_band=deviation(np.angle(g), ref)[0][:, seen], split_half=deviation(np.angle(half[0]), half[1])[0][:, new])
    rows = [dict(dataset=name, split=split, fold=i + 1, harmonic=h + 1, **{k: v[h].mean() for k, v in dev.items()},
                 latency_ms=-phase_fit(ref[0, h], f)[0] / (2 * np.pi * (h + 1)) * 1000) for h in range(H)]   # reference, first sub-band
    size = np.abs(extrapolate(g, f, seen))
    shifted = ref.copy()
    shifted[:, 1:, new] *= np.exp(-1j * 2 * np.pi * np.arange(2, H + 1)[:, None] * f[new] * SHIFT)
    models = dict(reference=(w_ref, ref), harmonic_1_replaced=(w_ref, with_phase(ref, line, new, [0])),
                  harmonics_2_5_replaced=(w_ref, with_phase(ref, line, new, range(1, H))), reference_shifted=(w_ref, shifted))
    for k, ph in (("extrapolated", line), ("shared_latency", shared)):
        mixed = g.copy()
        mixed[:, :, new] = (size * np.exp(1j * ph))[:, :, new]
        models[k] = (w * sign[:, None], mixed)
    trials = np.isin(ds.y, new)
    accuracy = []
    for s in test:
        x, y = ds.x[s][trials], ds.y[trials]
        acc = {k: (correlation(project(x, v), templates(m, f, p, x.shape[-1])).argmax(1) == y).mean() for k, (v, m) in models.items()}
        accuracy.append(dict(dataset=name, split=split, subject=s + 1, fbcca=(fbcca_scores(x, f).argmax(1) == y).mean(), **acc))
    return rows, accuracy


def interpretation(name, split, i):
    """Fig. 7 and Table S9: the prior mean as a time course next to the average response of the test subjects, and the
    squared deviation of the test subjects from the prior mean, less their trial noise, next to the prior variance."""
    ds = DATA[name, MAIN]
    (train, test), f, p, n = ds.folds[i], ds.freqs, ds.phases, ds.x.shape[-1]
    prior, blocks = fit_prior(ds, train, split), SPECS[name].blocks
    assert np.array_equal(ds.y, np.tile(np.arange(len(f)), blocks))
    g0, v0 = prior.mean.transpose(2, 0, 1), prior.var.transpose(2, 0, 1)                      # (F, K, H)
    trace, calib = [], []
    for s in test:
        z = MLS(ds.x[s], prior, f, p).gains
        own = z[np.arange(len(ds.y)), ds.y].reshape(blocks, len(f), *z.shape[2:])               # gains at the true command
        mean, var = own.mean(0), (np.abs(own - own.mean(0)) ** 2).sum(0) / (blocks - 1)
        for group, cs in (("new", prior.new), ("seen", prior.seen)):
            dev = (np.abs(mean[cs, 0] - g0[cs, 0]) ** 2 - var[cs, 0] / blocks).mean(0)
            calib += [dict(dataset=name, split=split, fold=i + 1, subject=s + 1, group=group, harmonic=h + 1, deviation=dev[h], variance=v0[cs, 0, h].mean())
                      for h in range(H)]
        if split == "high" and name in ("Benchmark", "BETA"):
            e = project(ds.x[s], prior.w).astype(np.float64)
            for fr in TRACE:
                c = int(np.flatnonzero(np.isclose(f, fr))[0])
                template = harmonic_basis(f[c], p[c], n) @ np.concatenate([g0[c, 0].real, g0[c, 0].imag])
                trace.append(dict(subject=s + 1, fold=i + 1, freq=fr, new=bool(np.isin(c, prior.new)), measured=e[ds.y == c, 0].mean(0),
                                  template=template, sd=np.sqrt(v0[c, 0].sum() / 2), sign_ref=prior.mean[0]))
    return trace, calib


def variances(name, i, split):
    prior = fit_prior(DATA[name, MAIN], DATA[name, MAIN].folds[i][0], split)
    size = np.abs(prior.mean) ** 2
    new, seen = prior.new[0], prior.seen[0]
    return [dict(dataset=name, split=split, fold=i + 1, subband=k + 1, harmonic=h + 1, noise=prior.noise[k, h], var_seen=prior.var[k, h, seen],
                 var_new=prior.var[k, h, new], size_seen=size[k, h, prior.seen].mean(), size_new=size[k, h, prior.new].mean(),
                 shared=prior.shared[k, h], load_real=prior.load[k, h, new].real, load_abs=np.abs(prior.load[k, h, new]))
            for k in range(size.shape[0]) for h in range(H)]


def write(name, rows):
    with open(ROOT / f"results/{name}.csv", "w", newline="") as fh:
        out = csv.DictWriter(fh, list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def templates_rows(trace):
    """The spatial filter and the gains may flip sign together: per dataset, to the sign of the prior of fold 1."""
    out = []
    for name in ("Benchmark", "BETA"):
        rs = [r for r in trace if r["dataset"] == name]
        ref = next(r["sign_ref"] for r in rs if r["fold"] == 1)
        for r in rs:
            sign = np.sign((np.conj(ref) * r["sign_ref"]).sum().real)
            out += [dict(dataset=name, subject=r["subject"], fold=r["fold"], freq=r["freq"], new=r["new"], sample=j, measured=sign * r["measured"][j],
                         template=sign * r["template"][j], prior_sd=r["sd"]) for j in range(len(r["measured"]))]
    return out


if __name__ == "__main__":
    for name in NAMES:
        DATA[name, MAIN] = load(name, MAIN)
    jobs = [(nm, b, i) for nm in NAMES for b in SPLITS for i in range(n_folds(nm))]
    with mp.get_context("fork").Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as pool:
        mech = pool.starmap(phase, jobs)
        interp = pool.starmap(interpretation, jobs)
        prior = pool.starmap(variances, [(nm, i, b) for nm, b, i in jobs])
    (ROOT / "results").mkdir(exist_ok=True)
    write("phase", [r for rows, _ in mech for r in rows])
    write("frozen_templates", sorted((r for _, acc in mech for r in acc), key=lambda r: (NAMES.index(r["dataset"]), r["split"], r["subject"])))
    write("templates", templates_rows([dict(r, dataset=nm) for (nm, _, _), (trace, _) in zip(jobs, interp) for r in trace]))
    write("calibration", [r for _, calib in interp for r in calib])
    write("prior_variance", [r for rows in prior for r in rows])
