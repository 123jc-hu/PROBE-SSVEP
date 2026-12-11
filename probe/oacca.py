"""OACCA (Wong et al., 2022), after the authors' MATLAB code (github.com/edwin465/SSVEP-OACCA, commit 50892d9, GPL-3.0)."""

from typing import NamedTuple

import numpy as np
from scipy.linalg import eigh

from .fbcca import band_weights
from .preprocess import FS


def phased_ref(freqs, phases, n, n_harm=5, first_sample=0):
    """(F, T, 2H), cosines first. first_sample=1 starts the time axis at 1/FS, as OAECA does."""
    t = (np.arange(n) + first_sample) / FS
    angle = (2 * np.pi * freqs[:, None, None] * t[None, :, None] + phases[:, None, None]) * np.arange(1, n_harm + 1)
    return np.concatenate((np.cos(angle), np.sin(angle)), axis=-1)


def unit(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def cca_trials(x, freqs, phases, first_sample):
    """CCA of every trial with every command; independent of the presentation order."""
    x = x.astype(np.float64)
    x -= x.mean(axis=-1, keepdims=True)
    x /= x.std(axis=-1, ddof=1, keepdims=True)
    eeg = np.ascontiguousarray(x.transpose(0, 1, 3, 2))
    ref = phased_ref(freqs, phases, eeg.shape[-2], first_sample=first_sample)
    centered = ref - ref.mean(axis=1, keepdims=True)
    qy, _ = np.linalg.qr(centered)
    qx, rx = np.linalg.qr(eeg)
    u, s, _ = np.linalg.svd(np.einsum("nktc,fth->nkfch", qx, qy, optimize=True), full_matrices=False)
    return eeg, ref, centered, qy, rx, u[..., 0].copy(), s[..., 0].copy()


def prototype_filters(uu):
    return np.linalg.eigh(uu)[1][..., -1]


def prototype_scores(eeg, spatial, ref_q):
    series = unit((eeg @ spatial[..., None])[..., 0])
    projected = series @ ref_q.reshape(ref_q.shape[0], -1)
    return np.linalg.norm(projected.reshape(len(eeg), *ref_q.shape[1:]), axis=-1)


def mscca_filters(xx, xy):
    n_bands, n_ch, n_ref = xy.shape
    a = np.zeros((n_ch + n_ref, n_ch + n_ref))
    b = np.eye(n_ch + n_ref)
    wx, wy = np.empty((n_bands, n_ch)), np.empty((n_bands, n_ref))
    for k in range(n_bands):
        a[:n_ch, n_ch:], a[n_ch:, :n_ch], b[:n_ch, :n_ch] = xy[k], xy[k].T, xx[k]
        _, vec = eigh(a, b, check_finite=False, subset_by_index=(len(a) - 1, len(a) - 1))
        wx[k], wy[k] = vec[:n_ch, 0], vec[n_ch:, 0]
        if wx[k, 0] == 1:                                    # special case of the authors' code
            wx[k] = 0
            wx[k, -3:] = 1
    return wx, wy


def mscca_scores(eeg, wx, wy, ref_centered):
    projected = ref_centered.reshape(-1, ref_centered.shape[-1]) @ wy.T
    projected = projected.reshape(*ref_centered.shape[:2], len(wy)).transpose(2, 0, 1)
    return np.einsum("kft,kt->kf", unit(projected), unit((eeg @ wx[..., None])[..., 0]))


class Trials(NamedTuple):
    eeg: np.ndarray
    ref: np.ndarray
    ref_centered: np.ndarray
    ref_q: np.ndarray
    cca: np.ndarray
    uu: np.ndarray
    xx: np.ndarray
    weights: np.ndarray


def prepare(x, freqs, phases):
    eeg, ref, centered, qy, rx, u, cca = cca_trials(x, freqs, phases, first_sample=0)
    weights = band_weights(eeg.shape[1])
    labels = (cca.transpose(0, 2, 1) @ weights).argmax(axis=1)
    spatial = unit(np.linalg.solve(rx, u[np.arange(len(eeg)), :, labels][..., None])[..., 0])
    return Trials(eeg, ref, centered, np.ascontiguousarray(qy.transpose(1, 0, 2)), cca,
                  spatial[..., :, None] * spatial[..., None, :], eeg.transpose(0, 1, 3, 2) @ eeg, weights)


def oacca_scores(trials, order):
    """Scores (presentations, F). Each trial is scored before it enters the update."""
    _, n_bands, _, n_ch = trials.eeg.shape
    weights = trials.weights
    scores = np.empty((len(order), len(trials.ref)))
    uu, xx = np.zeros((n_bands, n_ch, n_ch)), np.zeros((n_bands, n_ch, n_ch))
    xy = np.zeros((n_bands, n_ch, trials.ref.shape[-1]))
    for step, i in enumerate(order):
        eeg, r1 = trials.eeg[i], trials.cca[i]
        r2 = mscca_scores(eeg, wx, wy, trials.ref_centered) if step else 0
        r3 = prototype_scores(eeg, spatial, trials.ref_q) if step else 0
        scores[step] = weights @ (r1 + r2 + r3)
        if (weights @ r1).argmax() == scores[step].argmax():
            uu += trials.uu[i]
            spatial = prototype_filters(uu)
        xx += trials.xx[i]
        xy += eeg.transpose(0, 2, 1) @ trials.ref[(weights @ (r1 + r3)).argmax()]
        wx, wy = mscca_filters(xx, xy)
    return scores
