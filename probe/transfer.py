"""Cross-subject baselines: tt-CCA and ott-CCA (Yuan et al., 2015) and CSSFT (Yan et al., 2022).

Templates and filters come from the seen commands of the source subjects, the same data as the prior of PROBE. A new
command has no transferred template and is scored by the remaining terms of each method.
"""

import numpy as np
from scipy.linalg import svd

from .datasets import SPECS
from .fbcca import band_weights, fbcca_scores, orth, sincos_ref
from .prior import block_means

TTCCA_HARMONICS = 2


# ------------------------------------------------------------------ tt-CCA and ott-CCA, broadband signals
def transferred_templates(wide, y, subjects, seen, blocks):
    """(seen commands, C, T): average over source subjects and blocks. wide (subjects, trials, C, T)."""
    keep = np.flatnonzero(np.isin(y, seen))
    assert np.array_equal(y[keep], np.tile(seen, blocks))
    t = wide[np.ix_(subjects, keep)]
    return t.reshape(len(subjects), blocks, len(seen), *t.shape[-2:]).mean((0, 1))


def _projected_corr(eeg, templates, weights):
    x = np.einsum("ntc,nfc->nft", eeg, weights)
    y = np.einsum("ftc,nfc->nft", templates, weights)
    return (x * y).sum(axis=-1) / (np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1))


def ttcca_scores(wide, freqs, have, templates):
    """wide (N, C, T). CCA correlation, plus two template correlations for the commands in `have`."""
    center = lambda a: a - a.mean(axis=-2, keepdims=True)
    eeg = center(wide.astype(np.float64).swapaxes(-1, -2))
    qx, rx = np.linalg.qr(eeg)
    qy = orth(sincos_ref(freqs, eeg.shape[-2], TTCCA_HARMONICS).swapaxes(-1, -2))
    u, s, _ = np.linalg.svd(np.einsum("ntc,fth->nfch", qx, qy, optimize=True), full_matrices=False)
    scores = s[..., 0].copy()
    from_test = np.linalg.solve(rx[:, None], u[:, have, :, :1])[..., 0]
    templates = center(templates.swapaxes(-1, -2))
    qt, rt = np.linalg.qr(templates)
    v = np.linalg.svd(qt.swapaxes(-1, -2) @ qy[have], full_matrices=False)[0]
    from_template = np.linalg.solve(rt, v[..., :1])[..., 0]
    scores[:, have] += _projected_corr(eeg, templates, np.broadcast_to(from_template, from_test.shape))
    scores[:, have] += _projected_corr(eeg, templates, from_test)
    return scores


def ottcca_predictions(wide, freqs, seen, transferred, n_subjects, order):
    """Every trial joins the template of its predicted command; a new command gets a template with its first trial."""
    templates = {c: transferred[i].copy() for i, c in enumerate(seen)}
    counts = dict.fromkeys(seen, n_subjects)
    pred = np.empty(len(order), dtype=np.int16)
    for step, i in enumerate(order):
        have = np.array(sorted(templates))
        c = pred[step] = int(ttcca_scores(wide[i][None], freqs, have, np.stack([templates[k] for k in have]))[0].argmax())
        if c in templates:
            templates[c] = (counts[c] * templates[c] + wide[i]) / (counts[c] + 1)
            counts[c] += 1
        else:
            templates[c], counts[c] = wide[i].copy(), 1
    return pred


# ------------------------------------------------------------------ CSSFT
def cssft_filters(means, freqs, seen):
    """CCA filters between the block means (seen commands, K, C, T) of the transfer subject and the references."""
    n_bands, n = means.shape[1], means.shape[-1]
    refs = sincos_ref(freqs, n)
    wz = np.zeros((len(freqs), n_bands, means.shape[2]))
    wy = np.zeros((len(freqs), n_bands, refs.shape[1]))
    for i, c in enumerate(seen):
        for k in range(n_bands):
            a, b = means[i, k].T - means[i, k].T.mean(0), refs[c].T - refs[c].T.mean(0)
            qa, ra = np.linalg.qr(a)
            qb, rb = np.linalg.qr(b)
            u, _, vh = svd(qa.T @ qb)
            wz[c, k], wy[c, k] = np.linalg.solve(ra, u[:, 0]), np.linalg.solve(rb, vh[0])
    return wz, wy, refs


def cssft_scores(x, freqs, seen, filters):
    """Transferred-filter correlation fused with FBCCA: signed squares for 40 commands, a plain sum for fewer, as in the paper."""
    wz, wy, refs = filters
    px = fbcca_scores(x, freqs, power=1)
    pz, weights = np.zeros_like(px), band_weights(x.shape[1])
    for c in seen:
        for k in range(x.shape[1]):
            a, b = np.einsum("nct,c->nt", x[:, k], wz[c, k]), wy[c, k] @ refs[c]
            a, b = a - a.mean(1, keepdims=True), b - b.mean()
            pz[:, c] += weights[k] * (a @ b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b))
    if len(freqs) == 40:
        return np.sign(pz) * pz ** 2 + np.sign(px) * px ** 2
    return pz + px


def cssft_fit(ds, subjects, seen):
    """Transfer subject: of the five source subjects with the best FBCCA accuracy, the one that serves the other source subjects best."""
    keep, y = np.isin(ds.y, seen), ds.y[np.isin(ds.y, seen)]
    accuracy = lambda scores: (scores.argmax(1) == y).mean()
    own = [accuracy(fbcca_scores(ds.x[s][keep], ds.freqs)) for s in subjects]
    best, best_acc = None, -1.0
    for c in [subjects[i] for i in np.argsort(own)[::-1][:5]]:
        filters = cssft_filters(block_means(ds.x[c], ds.y, seen, SPECS[ds.name].blocks), ds.freqs, seen)
        acc = np.mean([accuracy(cssft_scores(ds.x[s][keep], ds.freqs, seen, filters)) for s in subjects if s != c])
        if acc > best_acc:
            best, best_acc = filters, acc
    return best
