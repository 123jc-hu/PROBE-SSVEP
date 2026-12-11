"""PILOT, the deterministic population prior that PROBE is compared with, on OAECA (Section 5.3, Supplementary Section S2).

The population template adapts to the user every ten trials through a spatial filter and a low-rank change of the
impulse response; its scores clean the labels of the host and are fused with the host's scores. For out-of-band
commands the templates use the linear extrapolation of the gains of PROBE.
"""

import numpy as np
from scipy.linalg import cho_solve

from .datasets import SPECS
from .fbcca import band_weights
from .mls import zscore
from .oaeca import oaeca_scores, reliability
from .prior import block_means, design_matrix, extrapolate, fit_response, kernel_gains, project, ridge_factor, templates

EVERY, ROUNDS, RANK = 10, 5, 3


def fit_pilot(ds, subjects, seen):
    """Filter, impulse response and, per sub-band, the leading directions in which the source subjects deviate from it."""
    w, r = fit_response(ds, subjects, seen)
    design = design_matrix(ds.freqs[seen], ds.phases[seen], ds.x.shape[-1])
    ridge, dev = ridge_factor(design), []
    for s in subjects:
        means = block_means(ds.x[s], ds.y, seen, SPECS[ds.name].blocks)
        target = np.einsum("fkct,kc->kft", means, w).reshape(len(w), -1)
        dev.append(cho_solve(ridge, design.T @ target.T).T - r)
    dev = np.stack(dev)
    return w, r, [np.linalg.svd(dev[:, k], full_matrices=False)[2][:RANK] for k in range(len(r))]


def template_correlation(x, w, r, freqs, phases, seen):
    """Weighted correlation of the projected trials with the templates of the current impulse response."""
    n = x.shape[-1]
    t = (design_matrix(freqs, phases, n) @ r.T).reshape(len(freqs), n, len(r)).transpose(0, 2, 1)
    outside = np.setdiff1d(np.arange(len(freqs)), seen)
    t[outside] = templates(extrapolate(kernel_gains(r, freqs), freqs, seen), freqs, phases, n)[outside]
    t = t - t.mean(-1, keepdims=True)
    t /= np.linalg.norm(t, axis=-1, keepdims=True) + 1e-6
    return np.einsum("nkt,fkt,k->nf", project(x, w), t, band_weights(len(w)))


def adapt(x, fb, w, r, basis, freqs, phases, seen):
    """Refits filter and impulse response to the unlabeled trials so far; each pseudo-label comes from the more reliable of prior and FBCCA."""
    r0 = r
    for _ in range(ROUNDS):
        scores = template_correlation(x, w, r, freqs, phases, seen)
        pred = np.where(reliability(scores) < reliability(fb), fb.argmax(1), scores.argmax(1))
        commands = np.unique(pred)
        means = np.stack([x[pred == c].mean(0, dtype=np.float64) for c in commands])
        design = design_matrix(freqs[commands], phases[commands], x.shape[-1])
        w = spatial_filter(means, r, design)
        target = np.einsum("fkct,kc->kft", means, w).reshape(len(w), -1)
        r = r0.copy()
        for k, u in enumerate(basis):
            r[k] = r0[k] + np.linalg.lstsq(design @ u.T, target[k] - design @ r0[k], rcond=None)[0] @ u
    return w, r


def spatial_filter(means, r, design):
    k, c, n = means.shape[1:]
    t = (design @ r.T).reshape(len(means), n, k)
    cross = np.einsum("fkct,ftk->kc", means, t)
    cov = np.einsum("fkct,fkdt->kcd", means, means)
    cov += (1e-6 * cov.diagonal(axis1=-2, axis2=-1).mean(-1))[:, None, None] * np.eye(c)
    w = np.linalg.solve(cov, cross[..., None])[..., 0]
    return w / np.linalg.norm(w, axis=-1, keepdims=True)


def pilot_scores(trials, x, fb, order, model, freqs, phases, seen):
    """x (N, K, C, T) and its FBCCA scores fb by trial index; returns scores in presentation order."""
    w, r, basis = model
    x, fb = x[order], fb[order]
    teacher, current = np.empty((len(order), len(freqs))), (w, r)
    for i in range(0, len(order), EVERY):
        if i:
            current = adapt(x[:i], fb[:i], w, r, basis, freqs, phases, seen)
        teacher[i:i + EVERY] = template_correlation(x[i:i + EVERY], *current, freqs, phases, seen)
    return zscore(teacher) + zscore(oaeca_scores(trials, order, baseline=teacher)[0])
