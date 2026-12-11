"""Checks of the steps that could fail silently. Synthetic data; no download needed."""

import sys
from pathlib import Path

import numpy as np
from scipy.stats import multivariate_normal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from probe import oaeca
from probe.bta import BTA
from probe.datasets import NAMES, SPECS, Dataset, folds, presentation_order, window_subbands
from probe.fbcca import band_weights
from probe.mls import MLS, fuse
from probe.prior import H, fit_prior, harmonic_basis, kernel_gains, design_matrix, project, templates
from probe.protocol import command_split, itr

N = 125


def synthetic(seed=0):
    """Six subjects in the format of UCSD with a phase-locked response plus noise."""
    rng, spec = np.random.default_rng(seed), SPECS["UCSD"]
    f, p = 9.25 + 0.5 * np.arange(12), np.mod(0.5 * np.pi * np.arange(12), 2 * np.pi)
    y = np.tile(np.arange(12), spec.blocks)
    t = 0.14 + np.arange(N) / 250
    wave = np.stack([sum(np.cos(h * (2 * np.pi * fc * (t - 0.1) + pc)) / h for h in range(1, 4)) for fc, pc in zip(f, p)])
    pattern = np.linspace(0.2, 1, 8)
    x = wave[y][None, :, None, None, :] * pattern[:, None] + 1.5 * rng.standard_normal((6, len(y), 5, 8, N))
    orders = np.stack([presentation_order("UCSD", s) for s in range(2)])
    return Dataset("UCSD", x.astype(np.float32), y, f, p, [([1, 2, 3, 4, 5], [0])], orders)


DS = synthetic()


def test_folds_and_orders():
    for name in NAMES:
        tested = [s for _, test in folds(name) for s in test]
        assert sorted(tested) == list(range(SPECS[name].subjects))
        assert all(not set(train) & set(test) and len(train) + len(test) == SPECS[name].subjects for train, test in folds(name))
        n, order = SPECS[name].commands, presentation_order(name, 3)
        assert (np.sort(order.reshape(-1, n), 1) == np.arange(len(order)).reshape(-1, n)).all()       # blocks stay in sequence


def test_command_split():
    f = np.array([8.2, 8.0, 8.6, 8.4, 9.0, 8.8, 9.4, 9.2, 9.6])
    high, low = command_split(f, "high"), command_split(f, "low")
    assert set(f[high.new]) == {9.2, 9.4, 9.6} and set(f[high.held_out]) == {8.6, 8.8, 9.0}
    assert set(f[low.new]) == {8.0, 8.2, 8.4} and set(f[low.held_out]) == {8.6, 8.8, 9.0}
    assert not set(high.new) & set(high.seen)


def test_prior_ignores_new_commands_and_test_subjects():
    for side in ("high", "low"):
        a = fit_prior(DS, [1, 2, 3, 4, 5], side)
        x = DS.x.copy()
        x[0] = np.nan                                                                                 # test subject
        x[:, np.isin(DS.y, a.new)] = np.random.default_rng(1).standard_normal(x[:, np.isin(DS.y, a.new)].shape)
        b = fit_prior(DS._replace(x=x), [1, 2, 3, 4, 5], side)
        for u, v in zip(a, b):
            assert np.allclose(u, v)


def test_windows_do_not_use_later_samples():
    rng = np.random.default_rng(2)
    for name, spec in SPECS.items():
        x = rng.standard_normal((1, 2, 4 * spec.raw_fs))
        end = int(np.ceil((spec.onset + spec.latency + 0.5) * spec.raw_fs)) + 1
        changed = x.copy()
        changed[..., end:] += 100
        assert np.array_equal(window_subbands(name, x, 0.5), window_subbands(name, changed, 0.5)), name


def test_gains_reproduce_kernel_templates():
    r = np.random.default_rng(3).standard_normal((5, 900))
    direct = (design_matrix(DS.freqs, DS.phases, N) @ r.T).reshape(12, N, 5).transpose(0, 2, 1)
    assert np.allclose(direct, templates(kernel_gains(r, DS.freqs), DS.freqs, DS.phases, N), atol=1e-4)


def test_mls_is_the_gaussian_marginal_likelihood():
    """Eq. (9): the score at the session start is the log ratio of the marginal likelihood to that of noise alone."""
    prior = fit_prior(DS, [1, 2, 3, 4, 5], "high")
    x = DS.x[0][:3]
    e = project(x, prior.w)
    expected = np.zeros((3, 12))
    for c in range(12):
        phi = harmonic_basis(DS.freqs[c], DS.phases[c], N)
        for k, weight in enumerate(band_weights(5)):
            g, v = prior.mean[k, :, c], np.tile(prior.var[k, :, c] / 2, 2)
            dist = multivariate_normal(phi @ np.concatenate([g.real, g.imag]), np.eye(N) / N + (phi * v) @ phi.T)
            expected[:, c] += weight * (dist.logpdf(e[:, k]) - multivariate_normal(np.zeros(N), np.eye(N) / N).logpdf(e[:, k]))
    assert np.allclose(MLS(x, prior, DS.freqs, DS.phases).start, expected)


def test_mls_posterior_is_the_gaussian_posterior():
    """Eqs. (10) and (11) against conditioning the joint complex Gaussian of the gains and the earlier trials."""
    prior = fit_prior(DS, [1, 2, 3, 4, 5], "high")
    shared = 0.6 * prior.var[..., prior.seen].mean(-1)                         # the synthetic subjects share no deviation; set one
    load = np.where(np.isin(np.arange(12), prior.new), 0.8 * np.exp(0.3j), 1)[None, None] * np.ones_like(prior.var)
    prior = prior._replace(shared=shared, load=load, own=prior.var + 0.1 * shared[..., None])
    mls = MLS(DS.x[0][:2], prior, DS.freqs, DS.phases)
    rng = np.random.default_rng(5)
    steps = 30
    labels = np.where(rng.random(steps) < 0.3, -1, rng.integers(0, 12, steps))
    gains = prior.mean.transpose(2, 0, 1)[None] + 0.05 * (rng.standard_normal((steps, 12, 5, H)) + 1j * rng.standard_normal((steps, 12, 5, H)))
    mean, var = mls.posterior(gains, labels)
    for k, h in ((0, 0), (1, 2), (4, 4)):
        rot, load = np.exp(1j * prior.phase[k, h]), prior.load[k, h]
        cov = np.outer(rot * load, np.conj(rot * load)) * prior.shared[k, h] + np.diag(prior.own[k, h])
        for t in (0, 10, steps - 1):
            seen = [s for s in range(t) if labels[s] >= 0]
            c = labels[seen]
            z = gains[seen, c, k, h] - prior.mean[k, h, c]
            gain = cov[:, c] @ np.linalg.inv(cov[np.ix_(c, c)] + prior.noise[k, h] * np.eye(len(c)))
            assert np.allclose(mean[t, :, k, h], prior.mean[k, h] + gain @ z)
            assert np.allclose(var[t, :, k, h], np.real(np.diag(cov - gain @ cov[c])))


def test_mls_without_updates_keeps_the_prior():
    prior = fit_prior(DS, [1, 2, 3, 4, 5], "high")
    o = DS.orders[0][:40]
    mls = MLS(DS.x[0], prior, DS.freqs, DS.phases)
    assert np.allclose(mls.learn(None, o, labels=np.full(len(o), -1)), mls.start[o])


def test_bta_limits():
    """A flat prior gives the least-squares templates of OAECA, a certain one the prior templates."""
    prior, f, p = fit_prior(DS, [1, 2, 3, 4, 5], "high"), DS.freqs, DS.phases
    trials = oaeca.prepare(DS.x[0], f, p, 5)
    rng = np.random.default_rng(4)
    counts = np.full(12, 2)
    sum_rx = rng.standard_normal((5, 12, 10, 8)) * 50
    cov = trials.xx[:10].mean(0)
    flat = BTA(trials, prior._replace(var=np.full_like(prior.var, 1e12)), f, p)(trials, counts, sum_rx, cov)
    assert np.allclose(flat, oaeca.least_squares(trials, counts, sum_rx, cov), rtol=1e-6)
    bta = BTA(trials, prior._replace(var=np.zeros_like(prior.var)), f, p)
    pattern = np.einsum("kcd,kd->kc", cov, prior.w)
    pattern /= np.sqrt(np.einsum("kc,kc->k", prior.w, pattern))[:, None]
    assert np.allclose(bta(trials, counts, sum_rx, cov), bta.gamma[..., None] * pattern[:, None, None], atol=1e-3)


def test_decisions_are_causal():
    """Scores of a presentation do not depend on later ones."""
    prior, f, p = fit_prior(DS, [1, 2, 3, 4, 5], "high"), DS.freqs, DS.phases
    trials, o = oaeca.prepare(DS.x[0], f, p, 5), DS.orders[0][:30]
    other = np.concatenate([o[:20], DS.orders[1][40:50]])
    for rule in (oaeca.least_squares, BTA(trials, prior, f, p)):
        assert np.array_equal(oaeca.oaeca_scores(trials, o, rule)[0][:20], oaeca.oaeca_scores(trials, other, rule)[0][:20])
    mls = MLS(DS.x[0], prior, f, p)
    probe = [fuse(host, mls.learn(host, order)) for order in (o, other) for host in [oaeca.oaeca_scores(trials, order, BTA(trials, prior, f, p))[0]]]
    assert np.allclose(probe[0][:20], probe[1][:20])


def test_itr():
    assert np.isclose(itr(1.0, 40, 1.0), 60 * np.log2(40)) and itr(0.01, 40, 1.0) == 0
