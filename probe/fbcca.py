"""FBCCA (Chen et al., 2015) and the sub-band weights shared by all filter-bank scores."""

import numpy as np

from .preprocess import FS


def band_weights(n_bands):
    return np.arange(1, n_bands + 1, dtype=np.float64) ** -1.25 + 0.25


def sincos_ref(freqs, n, n_harm=5):
    """(commands, 2H, T), rows sin h1, cos h1, sin h2, ..."""
    t = np.arange(n) / FS
    return np.stack([np.stack([fn(2 * np.pi * h * f * t) for h in range(1, n_harm + 1) for fn in (np.sin, np.cos)]) for f in freqs])


def orth(a):
    """(..., T, P) -> orthonormal basis of the centered columns."""
    return np.linalg.qr(a - a.mean(-2, keepdims=True))[0]


def fbcca_scores(x, freqs, power=2):
    """x (N, K, C, T) -> (N, commands). power=1 sums the correlations without squaring them, as in CSSFT."""
    x = x.astype(np.float64)
    qy = orth(sincos_ref(freqs, x.shape[-1]).transpose(0, 2, 1))
    qx = orth(x.transpose(0, 1, 3, 2))
    scores = np.zeros((len(x), len(freqs)))
    for k, weight in enumerate(band_weights(x.shape[1])):
        rho = np.linalg.svd(np.einsum("ntc,fth->nfch", qx[:, k], qy), compute_uv=False)[..., 0]
        scores += weight * rho ** power
    return scores
