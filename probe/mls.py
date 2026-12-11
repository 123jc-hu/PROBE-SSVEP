"""MLS: marginal-likelihood scoring that learns the user during the session, and score fusion (Section 4.4)."""

import numpy as np

from .datasets import SPECS
from .fbcca import band_weights
from .prior import H, harmonic_basis, project


class MLS:
    """Scores of the trials x (N, K, C, T) of one subject under the prior.

    `start` holds the scores under the prior of the session start (N, F). `learn` corrects the prior before each
    presentation with the earlier trials of the session. hidden: a command that is never decided (Supplementary
    Section S13). noise: variance of the noise along each column of Phi (F, K, 2H); white noise if None.
    """

    def __init__(self, x, prior, freqs, phases, hidden=None, noise=None):
        e = project(x, prior.w).astype(np.float64)
        n = e.shape[-1]
        phi = np.stack([harmonic_basis(f, p, n) for f, p in zip(freqs, phases)])            # (F, T, 2H)
        self.prior, self.hidden = prior, hidden
        self.ptp = phi.swapaxes(1, 2) @ phi
        self.noise = np.full((len(freqs), len(prior.w), 2 * H), 1.0 / n) if noise is None else noise
        self.pe = np.einsum("ftp,nkt->nfkp", phi, e)
        coef = np.einsum("fpt,nkt->nfkp", np.linalg.pinv(phi), e)
        self.gains = coef[..., :H] + 1j * coef[..., H:]                                      # least-squares gains (N, F, K, H)
        self.start = self.frozen(prior.mean, prior.var)

    def frozen(self, mean, var):
        """Scores of all trials (N, F) under a prior that does not change; mean and var (K, H, F)."""
        back = lambda a: a.transpose(2, 0, 1)[None]
        return self.score(self.pe, back(mean), back(var))

    def decide(self, scores):
        if self.hidden is None:
            return scores.argmax(1)
        scores = scores.copy()
        scores[:, self.hidden] = -np.inf
        return scores.argmax(1)

    def score(self, pe, mean, var):
        """Eq. (9) as a log-likelihood ratio against noise alone, summed over sub-bands. pe (N, F, K, 2H) = Phi' e;
        mean, var (N or 1, F, K, H)."""
        a = self.ptp[:, None] / np.sqrt(self.noise[..., :, None] * self.noise[..., None, :])  # (F, K, 2H, 2H)
        mu = np.concatenate([mean.real, mean.imag], -1)
        q, a_mu = pe / self.noise, np.einsum("fkij,nfkj->nfki", a, mu)
        out = (q * mu).sum(-1) - 0.5 * (mu * a_mu).sum(-1)
        root = np.sqrt(np.concatenate([var, var], -1) / 2)
        chol = np.linalg.cholesky(np.eye(a.shape[-1]) + root[..., :, None] * a * root[..., None, :])
        y = np.linalg.solve(np.broadcast_to(chol, q.shape + q.shape[-1:]), (root * (q - a_mu))[..., None])[..., 0]
        out = out + 0.5 * (y ** 2).sum(-1) - np.log(np.diagonal(chol, axis1=-2, axis2=-1)).sum(-1)
        return out @ band_weights(pe.shape[2])

    def posterior(self, gains, labels, shared=True):
        """Mean and variance of the gains before each presentation (steps, F, K, H), Eqs. (10) and (11).

        gains (steps, F, K, H) in presentation order; labels[t] = -1 leaves trial t out. Row t uses trials before t
        only. shared=False sets the shared deviation to zero, so that each command learns from its own trials only.
        """
        p, back = self.prior, lambda a: a.transpose(2, 0, 1)
        g0, rot = back(p.mean), np.exp(1j * back(p.phase))
        var_delta, load, own = (p.shared, back(p.load), back(p.own)) if shared else (np.zeros_like(p.shared), np.ones_like(g0), back(p.var))
        steps, n_commands = len(labels), len(g0)
        count, total = np.zeros((steps + 1, n_commands)), np.zeros((steps + 1,) + g0.shape, complex)
        for t in np.flatnonzero(labels >= 0):
            c = labels[t]
            count[t + 1, c] = 1
            total[t + 1, c] = (gains[t, c] - g0[c]) * np.conj(rot[c])
        count, total = count.cumsum(0)[:steps, :, None, None], total.cumsum(0)[:steps]
        den = count * own + p.noise                                                          # nu_c of Eq. (10)
        v_shared = var_delta / (1 + var_delta * (count * np.abs(load) ** 2 / den).sum(1, keepdims=True))
        m_shared = v_shared * (np.conj(load) * total / den).sum(1, keepdims=True)
        keep = p.noise / den
        deviation = keep * load * m_shared + own * total / den
        return g0 + rot * deviation, keep ** 2 * np.abs(load) ** 2 * v_shared + own * keep

    def accepted(self, host, order):
        """Labels of the trials that update the prior: the decision of the decoder, from its scores `host`, where it agrees
        with that of MLS at the session start, and -1 elsewhere."""
        decision = self.decide(host)
        return np.where(decision == self.decide(self.start[order]), decision, -1)

    def learn(self, host, order, labels=None, shared=True):
        """Scores (presentations, F) in presentation `order`. labels: true labels instead of the accepted ones."""
        labels = self.accepted(host, order) if labels is None else labels
        return self.score(self.pe[order], *self.posterior(self.gains[order], labels, shared))


def measured_noise(ds, subjects, prior):
    """A design that was not adopted (Supplementary Section S7): the noise variance along each column of Phi (F, K, 2H),
    from the residuals of the seen-command trials of the source subjects about their block means."""
    blocks, seen = SPECS[ds.name].blocks, prior.seen
    keep = np.flatnonzero(np.isin(ds.y, seen))
    assert np.array_equal(ds.y[keep], np.tile(seen, blocks))
    cov = 0
    for s in subjects:
        e = project(ds.x[s][keep], prior.w).astype(np.float64).reshape(blocks, len(seen), *prior.w.shape[:1], -1)
        res = e - e.mean(0)
        cov = cov + np.einsum("bfkt,bfku->ktu", res, res) / ((blocks - 1) * len(seen) * len(subjects))
    n = cov.shape[-1]
    phi = np.stack([harmonic_basis(f, p, n) for f, p in zip(ds.freqs, ds.phases)])
    power = np.einsum("ftp,ktu,fup->kfp", phi, cov, phi, optimize=True).transpose(1, 0, 2)    # residual energy along each column
    pair = lambda a: a[..., :H] + a[..., H:]                                                 # cosine and sine together
    return np.tile(pair(power) / pair((phi ** 2).sum(1))[:, None], 2)


def zscore(scores):
    """Standardizes each trial across commands."""
    return (scores - scores.mean(1, keepdims=True)) / scores.std(1, keepdims=True)


def fuse(host, mls, weight=1.0):
    """Eq. (12); both inputs (presentations, F) in presentation order. weight: scalar or one value per presentation."""
    return zscore(host) + weight * zscore(mls)


def decreasing_weight(n_presentations, n_commands):
    """Supplementary Section S10: 1 / (1 + t / N_f), t = 0, 1, ..."""
    return (1 / (1 + np.arange(n_presentations) / n_commands))[:, None]
