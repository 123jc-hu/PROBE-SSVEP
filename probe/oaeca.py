"""OAECA (Chen et al., 2026), the host of PROBE, implemented from the paper."""

from typing import NamedTuple

import numpy as np
from scipy.linalg import eigh

from .fbcca import band_weights
from .oacca import cca_trials, mscca_filters, mscca_scores, prototype_filters, prototype_scores, unit

DELTA = 0.015               # threshold of the label cleaning


class Trials(NamedTuple):
    eeg: np.ndarray         # (N, K, T, C)
    ref: np.ndarray         # R_c, (F, T, 2H)
    ref_centered: np.ndarray
    ref_q: np.ndarray
    ref_q_by_time: np.ndarray
    ref_gram: np.ndarray    # R_c' R_c
    cca: np.ndarray
    cca_rx: np.ndarray
    cca_u: np.ndarray
    xx: np.ndarray
    weights: np.ndarray
    neighbors: np.ndarray   # (F, F), 1 where the column belongs to N(row)
    nearest: np.ndarray     # (F, F), commands by distance in frequency


def prepare(x, freqs, phases, n_neighbors):
    """Everything that does not depend on the presentation order. x (N, K, C, T)."""
    eeg, ref, centered, qy, rx, u, cca = cca_trials(x, freqs, phases, first_sample=1)
    by_freq = np.argsort(freqs)
    rank = np.argsort(by_freq)
    # An even-sized neighborhood takes one more command on the low side; at the edges it keeps its size.
    start = np.clip(rank - n_neighbors // 2, 0, len(freqs) - n_neighbors)
    neighbors = (rank >= start[:, None]) & (rank < start[:, None] + n_neighbors)
    nearest = by_freq[np.argsort(abs(rank[:, None] - np.arange(len(freqs))), axis=1, kind="stable")]
    return Trials(eeg, ref, centered, qy, np.ascontiguousarray(qy.transpose(1, 0, 2)), ref.swapaxes(-1, -2) @ ref, cca, rx, u,
                  eeg.swapaxes(-1, -2) @ eeg, band_weights(eeg.shape[1]), neighbors.astype(np.float64), nearest)


def cca_baseline(trials, order):
    return np.stack([trials.weights @ trials.cca[i] for i in order])


def reliability(scores):
    shifted = scores - scores.min(axis=-1, keepdims=True)
    total = shifted.sum(axis=-1)
    top = np.partition(shifted, -2, axis=-1)[..., -2:]
    return np.divide(top[..., 1] - top[..., 0], total, out=np.zeros_like(total, dtype=float), where=total != 0)


def normal_equations(trials, counts, sum_rx, commands=slice(None)):
    """Left side (F, 2H, 2H) and right side (K, F, 2H, C) of the least-squares problem, summed over the neighbors N(c)."""
    f, n_ref = len(trials.ref), trials.ref.shape[-1]
    nb = trials.neighbors[commands]
    gram = nb @ (counts[:, None] * trials.ref_gram.reshape(f, -1))
    cross = nb @ sum_rx.transpose(1, 0, 2, 3).reshape(f, -1)
    return gram.reshape(-1, n_ref, n_ref), cross.reshape(-1, len(sum_rx), n_ref, sum_rx.shape[-1]).transpose(1, 0, 2, 3)


def least_squares(trials, counts, sum_rx, mean_cov):
    """Template coefficients beta (K, F, 2H, C) of OAECA. A command without data nearby copies the nearest one that has some."""
    valid = trials.neighbors @ counts > 0
    beta = np.empty_like(sum_rx)
    beta[:, valid] = np.linalg.solve(*normal_equations(trials, counts, sum_rx, valid))
    nearest = trials.nearest[~valid]
    beta[:, ~valid] = beta[:, nearest[np.arange(len(nearest)), valid[nearest].argmax(axis=1)]]
    return beta


def group_filters(templates, beta, gram, counts, xx, sum_rx):
    """Spatial filters that maximize the spread of the templates over the residual of all past trials."""
    centered = templates - templates.mean(axis=1, keepdims=True)
    between = (centered.swapaxes(-1, -2) @ centered).mean(axis=1)
    beta_t = beta.swapaxes(-1, -2)
    mixed = (beta_t @ sum_rx).sum(axis=1)
    energy = np.einsum("f,kfcd->kcd", counts, beta_t @ gram @ beta)
    within = (xx - mixed - mixed.swapaxes(-1, -2) + energy) / counts.sum()
    spectrum, n = np.linalg.eigvalsh(within), within.shape[-1]
    valid = spectrum[:, 0] > n * np.finfo(float).eps * spectrum[:, -1]
    spatial = np.empty((len(within), n))
    for k in np.flatnonzero(valid):
        spatial[k] = eigh(between[k], within[k], check_finite=False, subset_by_index=(n - 1, n - 1))[1][:, 0]
    return spatial, valid


def template_scores(eeg, templates, spatial, usable, ref_q, ref_q_by_time):
    added = eeg[:, None] + templates
    added -= added.mean(axis=-2, keepdims=True)
    r4 = np.linalg.svd(np.linalg.qr(added)[0].swapaxes(-1, -2) @ ref_q, compute_uv=False)[..., 0]
    r5, r6 = np.zeros_like(r4), np.zeros_like(r4)
    if usable.any():
        active = spatial[usable]
        r5[usable] = prototype_scores(eeg[usable], active, ref_q_by_time)
        template = (templates[usable] @ active[:, None, :, None])[..., 0]
        template -= template.mean(axis=-1, keepdims=True)
        r6[usable] = np.einsum("kt,kft->kf", unit((eeg[usable] @ active[..., None])[..., 0]), unit(template))
    return r4, r5, r6


def oaeca_scores(trials, order, coefficients=least_squares, baseline=None):
    """Scores (presentations, F) and the cleaned labels used for the update. Each trial is scored before the update.

    coefficients: rule for the template coefficients; PROBE passes bta.BTA here and changes nothing else.
    baseline: scores (presentations, F) that replace CCA in the label cleaning, for PILOT and for trials of known label.
    """
    _, n_bands, _, n_ch = trials.eeg.shape
    n_commands, _, n_ref = trials.ref.shape
    weights = trials.weights
    baseline = cca_baseline(trials, order) if baseline is None else baseline
    scores, labels = np.empty((len(order), n_commands)), np.empty(len(order), dtype=int)
    counts = np.zeros(n_commands, dtype=np.int64)
    uu, xx = np.zeros((n_bands, n_ch, n_ch)), np.zeros((n_bands, n_ch, n_ch))
    xy = np.zeros((n_bands, n_ch, n_ref))
    sum_rx = np.zeros((n_bands, n_commands, n_ref, n_ch))                               # R_c' S_c
    for step, i in enumerate(order):
        eeg, base = trials.eeg[i], baseline[step]
        if step:
            r2 = prototype_scores(eeg, prototype, trials.ref_q_by_time)
            r3 = mscca_scores(eeg, wx, wy, trials.ref_centered)
            r4, r5, r6 = template_scores(eeg, templates, spatial, usable, trials.ref_q, trials.ref_q_by_time)
            scores[step] = weights @ (trials.cca[i] + r2 + r3 + r4 + r5 + r6)
        else:
            scores[step] = base
        use_model = reliability(scores[step]) - reliability(base) >= DELTA
        label = labels[step] = int(scores[step].argmax() if use_model else base.argmax())

        counts[label] += 1
        rx = trials.ref[label].T @ eeg
        sum_rx[:, label] += rx
        xx += trials.xx[i]
        xy += rx.swapaxes(-1, -2)
        wx, wy = mscca_filters(xx, xy)
        u = unit(np.linalg.solve(trials.cca_rx[i], trials.cca_u[i, :, label, :, None])[..., 0])
        uu += u[..., :, None] * u[..., None, :]
        prototype = prototype_filters(uu)
        beta = coefficients(trials, counts, sum_rx, xx / (step + 1))
        templates = trials.ref @ beta
        spatial, usable = group_filters(templates, beta, trials.ref_gram, counts, xx, sum_rx)
    return scores, labels
