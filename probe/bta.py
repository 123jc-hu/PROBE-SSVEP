"""BTA: Bayesian template adaptation of the OAECA host (Section 4.3)."""

import numpy as np

from .oaeca import normal_equations
from .prior import templates

M_CAP = 1e6


def prior_terms(ref, ref_gram, prior, freqs, phases):
    """The prior in a reference ref (F, T, 2H) whose first H columns and last H columns each hold harmonics 1 to H:
    gamma = R_c^+ s0_c (K, F, 2H), the prior template, and Lambda = D R'R D (K, F, 2H, 2H) with D from Eq. (8)."""
    gamma = np.einsum("fpt,fkt->kfp", np.linalg.pinv(ref), templates(prior.mean, freqs, phases, ref.shape[1]))
    m = np.minimum(prior.noise[:, :, None] / np.maximum(prior.var, 1e-300), M_CAP)    # the prior counts as m trials
    d = np.sqrt(np.concatenate([m, m], 1)).transpose(0, 2, 1)
    return gamma, d[..., :, None] * ref_gram[None] * d[..., None, :]


class BTA:
    """Template coefficients of the host as the posterior mean under the population prior, Eq. (7).

    Passed to oaeca.oaeca_scores as `coefficients`.
    """

    def __init__(self, trials, prior, freqs, phases):
        self.w = prior.w
        self.gamma, self.precision = prior_terms(trials.ref, trials.ref_gram, prior, freqs, phases)

    def __call__(self, trials, counts, sum_rx, mean_cov):
        pattern = np.einsum("kcd,kd->kc", mean_cov, self.w)
        pattern = pattern / np.sqrt(np.einsum("kc,kc->k", self.w, pattern))[:, None]    # a_k, from unlabeled trials
        prior_beta = self.gamma[..., None] * pattern[:, None, None, :]
        gram, cross = normal_equations(trials, counts, sum_rx)
        return np.linalg.solve(gram + self.precision, cross + self.precision @ prior_beta)
