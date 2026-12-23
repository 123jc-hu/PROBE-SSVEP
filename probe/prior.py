"""UPE: uncertainty-aware prior extrapolation (Sections 4.1 and 4.2).

A population prior over the harmonic response to every command, fitted to trials of the seen commands of the source
subjects. Its mean is the average gain of the source subjects at the seen commands and a straight line in frequency
elsewhere. Array axes: K sub-bands, H harmonics, F commands.
"""

from typing import NamedTuple

import numpy as np
from scipy.linalg import eigh

from .datasets import SPECS
from .preprocess import FS
from .protocol import command_split

H = 5                       # harmonics
LATENCY = 0.14              # time of the first sample after stimulus onset (s)


class Prior(NamedTuple):
    new: np.ndarray
    seen: np.ndarray
    w: np.ndarray           # (K, C) spatial filters
    mean: np.ndarray        # (K, H, F) complex gains G0
    noise: np.ndarray       # (K, H) sigma2_n, trial-to-trial variance of a gain
    var: np.ndarray         # (K, H, F) sigma2_Delta, deviation of a user from the mean
    phase: np.ndarray       # (K, H, F) theta, phase of the mean; defined also where the extrapolated magnitude is zero
    shared: np.ndarray      # (K, H) sigma2_delta, variance of the deviation shared by all commands, Eq. (6)
    load: np.ndarray        # (K, H, F) rho, transfer of the shared deviation: 1 at the seen commands
    own: np.ndarray         # (K, H, F) sigma2_xi, variance of the deviation of each command; |rho|^2 sigma2_delta + sigma2_xi = sigma2_Delta


# ------------------------------------------------------------------ prior mean, Section 4.1
def block_means(x, y, commands, blocks):
    """Trials x (..., trials, K, C, T) of `commands` averaged over blocks -> (..., commands, K, C, T)."""
    keep = np.flatnonzero(np.isin(y, commands))
    assert np.array_equal(y[keep], np.tile(commands, blocks))
    x = np.take(x, keep, axis=-4)
    return x.reshape(*x.shape[:-4], blocks, len(commands), *x.shape[-3:]).mean(-5, dtype=np.float64)


def spatial_filter(ds, subjects, commands):
    """w (K, C): per sub-band, the generalized eigenvector that maximizes the power of the stimulus harmonics in the
    average response of the source subjects, relative to the power of their block-averaged trials."""
    means = block_means(ds.x[subjects], ds.y, commands, SPECS[ds.name].blocks)          # (S, F, K, C, T)
    average, n, c = means.mean(0), means.shape[-1], means.shape[3]
    harmonic = 0
    for a, command in zip(average, commands):
        phi = harmonic_basis(ds.freqs[command], ds.phases[command], n)
        a = a @ phi                                                                     # (K, C, 2H)
        harmonic = harmonic + a @ np.linalg.solve(phi.T @ phi, a.swapaxes(1, 2))
    cov = np.einsum("sfkct,sfkdt->kcd", means, means) / len(subjects)
    cov += (1e-6 * cov.diagonal(axis1=-2, axis2=-1).mean(-1))[:, None, None] * np.eye(c)
    w = np.stack([eigh(h, v)[1][:, -1] for h, v in zip(harmonic, cov)])
    return w / np.linalg.norm(w, axis=-1, keepdims=True)


def phase_fit(z, freqs):
    """Slope and intercept of the straight line in frequency through the unwrapped phase of z, weighted by magnitude."""
    order = np.argsort(freqs)
    return np.polyfit(freqs[order], np.unwrap(np.angle(z[order])), 1, w=np.abs(z[order]))


def phase_lines(g, freqs, fitted):
    """(K, H, F): the lines of phase_fit through the `fitted` commands."""
    out = np.empty(g.shape)
    for k in range(g.shape[0]):
        for h in range(g.shape[1]):
            slope, intercept = phase_fit(g[k, h, fitted], freqs[fitted])
            out[k, h] = intercept + slope * freqs
    return out


def extrapolate(g, freqs, fitted):
    """Straight lines in frequency through the unwrapped phase and the magnitude of the `fitted` commands, per harmonic."""
    order = fitted[np.argsort(freqs[fitted])]
    phase, out = phase_lines(g, freqs, fitted), np.empty_like(g)
    for k in range(g.shape[0]):
        for h in range(g.shape[1]):
            a1, a0 = np.polyfit(freqs[order], np.abs(g[k, h, order]), 1)
            out[k, h] = np.maximum(a0 + a1 * freqs, 0) * np.exp(1j * phase[k, h])
    return out


def population_gains(ds, subjects, fitted):
    """Spatial filter, prior mean G0 (K, H, F) and single-trial gains of the source subjects (S, blocks, F, K, H).

    G0 is the average gain of the source subjects at the `fitted` commands and its extrapolation at all others; only
    trials of the fitted commands enter it.
    """
    f, p, blocks = ds.freqs, ds.phases, SPECS[ds.name].blocks
    w = spatial_filter(ds, subjects, fitted)
    single = np.stack([trial_gains(project(ds.x[s], w), f[ds.y], p[ds.y]).reshape(blocks, len(f), len(w), H) for s in subjects])
    g = np.zeros((len(w), H, len(f)), complex)
    g[:, :, fitted] = single[:, :, fitted].mean((0, 1)).transpose(1, 2, 0)
    outside = np.setdiff1d(np.arange(len(f)), fitted)
    g[:, :, outside] = extrapolate(g, f, fitted)[:, :, outside]
    return w, g, single


def templates(g, freqs, phases, n):
    """Gains -> time courses (F, K, n)."""
    t = LATENCY + np.arange(n) / FS
    h = np.arange(1, H + 1)
    carrier = np.exp(1j * h[:, None, None] * (2 * np.pi * freqs[None, :, None] * t + phases[None, :, None]))
    return np.einsum("khf,hfn->fkn", g, carrier).real


def project(x, w):
    """e_k: projected trials, centered, unit norm. (N, K, C, T) -> (N, K, T)."""
    e = np.einsum("nkct,kc->nkt", x, w)
    e -= e.mean(-1, keepdims=True)
    e /= np.linalg.norm(e, axis=-1, keepdims=True) + 1e-6
    return e


def harmonic_basis(freq, phase, n):
    """Phi_c (T, 2H): e ~ Phi_c [Re g, Im g]."""
    t = LATENCY + np.arange(n) / FS
    carrier = np.exp(1j * np.arange(1, H + 1)[:, None] * (2 * np.pi * freq * t + phase))
    return np.concatenate([carrier.real, -carrier.imag]).T


def trial_gains(e, freqs, phases):
    """Least-squares gains (N, K, H) of projected trials e (N, K, T), with one frequency and phase per trial."""
    out = []
    for trial, f, p in zip(e, freqs, phases):
        coef = np.linalg.lstsq(harmonic_basis(f, p, e.shape[-1]), trial.T, rcond=None)[0]
        out.append((coef[:H] + 1j * coef[H:]).T)
    return np.stack(out)


# ------------------------------------------------------------------ variances, Sections 4.2 and 4.4
def moments(single, g, commands):
    """Method of moments on the source subjects: sigma2_n and sigma2_Delta (K, H), both estimated at `commands`, and the
    block means of the single-trial gains of every subject (S, F, K, H)."""
    blocks, mean, ref = single.shape[1], single.mean(1), g.transpose(2, 0, 1)
    noise = ((np.abs(single[:, :, commands] - mean[:, None, commands]) ** 2).sum(1) / (blocks - 1)).mean((0, 1))
    var = np.maximum((np.abs(mean[:, commands] - ref[commands]) ** 2).mean((0, 1)) - noise / blocks, 0)
    return noise, var, mean


def mean_phase(g, freqs, fitted):
    """theta (K, H, F): phase of the mean at the fitted commands and of its straight line elsewhere; defined also where
    the extrapolated magnitude is zero."""
    out = np.angle(g)
    rest = np.setdiff1d(np.arange(len(freqs)), fitted)
    out[:, :, rest] = phase_lines(g, freqs, fitted)[:, :, rest]
    return out


def deviations(subject_means, g, phase, commands):
    """Deviations of the source subjects from the prior mean at `commands`, rotated to the prior phase, (S, commands, K, H)."""
    return (subject_means[:, commands] - g.transpose(2, 0, 1)[commands]) * np.exp(-1j * phase.transpose(2, 0, 1)[commands])


def shared_variance(u):
    """sigma2_delta (K, H) from the products of the deviations at different commands; unbiased because the trial noise of
    different commands is independent."""
    n = u.shape[1]
    return ((np.abs(u.sum(1)) ** 2 - (np.abs(u) ** 2).sum(1)) / (n * (n - 1))).mean(0)


def fit_prior(ds, subjects, side):
    """The prior of PROBE for one split. Only trials of the seen commands of the source `subjects` are used."""
    f = ds.freqs
    new, seen, held_out = command_split(f, side)
    w, mean, single = population_gains(ds, subjects, seen)
    noise, var_seen, gains = moments(single, mean, seen)
    phase = mean_phase(mean, f, seen)
    shared = np.clip(shared_variance(deviations(gains, mean, phase, seen)), 0, var_seen)
    # Pseudo-extrapolation: refit without the seen commands next to the new ones and measure the deviation there.
    rest = np.setdiff1d(seen, held_out)
    _, mean2, single2 = population_gains(ds, subjects, rest)
    _, var_new, gains2 = moments(single2, mean2, held_out)
    # Transfer of the shared deviation to the held-out commands, rho = E[u_held conj(u_rest)] / sigma2_delta of the refit.
    phase2 = mean_phase(mean2, f, rest)
    u_rest, u_held = (deviations(gains2, mean2, phase2, c) for c in (rest, held_out))
    t2 = shared_variance(u_rest)
    rho = np.where(t2 > 0, (u_held.mean(1) * np.conj(u_rest.mean(1))).mean(0) / np.where(t2 > 0, t2, 1), 0)
    used = np.abs(rho) ** 2 * shared
    rho = rho * np.where(used > var_new, np.sqrt(var_new / np.where(used > 0, used, 1)), 1)       # |rho|^2 sigma2_delta <= sigma2_Delta
    var = np.repeat(var_seen[:, :, None], len(f), 2)
    var[:, :, new] = var_new[:, :, None]
    load = np.where(np.isin(np.arange(len(f)), new), rho[..., None], 1)
    own = np.maximum(var - np.abs(load) ** 2 * shared[..., None], 0)
    return Prior(new, seen, w, mean, noise, var, phase, shared, load, own)
