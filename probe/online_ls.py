"""Online msCCA, msTRCA and TDCA of the UOA framework (Wang et al., 2026): a Python port of the authors' MATLAB code.

github.com/pikipity/Online-Adaptation-Framework-of-CA-based-SSVEP-Spatial-Filtering-Methods, commit b87ac31, MIT License,
Copyright (c) 2026 Ze Wang (see LICENSE-online-adaptation-framework). Two steps are rewritten in an equivalent form: the
alternating least squares of cal_ir.m uses Gram matrices instead of all past trials, and the F update of online_tdca.m
is written out instead of using a 3 x 3 block matrix. One object per sub-band.
"""

import warnings
from functools import lru_cache

import numpy as np
from scipy.linalg import LinAlgWarning, lu_factor, lu_solve, qr, svd

from .bta import prior_terms
from .fbcca import band_weights
from .preprocess import FS

warnings.filterwarnings("ignore", category=LinAlgWarning)    # the authors' scripts also switch these warnings off

ERP_PERIOD = 1.05 / 8                                        # conv_H_0725.m, fundamental of 8 Hz


def mround(x):
    """MATLAB round: halves away from zero."""
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def ref_signals(freqs, phases, fs, n, n_harm=5):
    """(commands, n, 2H), columns sin1, cos1, sin2, cos2, ..."""
    t = np.arange(n) / fs
    out = np.empty((len(freqs), n, 2 * n_harm))
    for h in range(1, n_harm + 1):
        arg = 2 * np.pi * h * np.outer(freqs, t) + h * np.asarray(phases)[:, None]
        out[:, :, 2 * h - 2], out[:, :, 2 * h - 1] = np.sin(arg), np.cos(arg)
    return out


def _conv_h(f0, ph, fs, tw, refresh):
    """conv_H_0725.m: one pulse per flicker cycle of the stimulus sampled at the refresh rate, shifted copies in (erp_len, n)."""
    n = int(np.floor(tw * fs))
    t = np.arange(n) / fs
    h0 = np.cos(2 * np.pi * f0 * t + ph) + 1
    sel = mround(fs / refresh * np.arange(int(np.floor(refresh * tw - 1)) + 1)).astype(int) + 1  # 1-based
    h = np.empty(n)
    val, cn = h0[0], 0
    for m in range(n):
        if m + 1 == sel[cn]:
            val = h0[m]
            if cn < len(sel) - 1:
                cn += 1
        h[m] = val
    phase = np.mod(2 * np.pi * f0 * t + ph, 2 * np.pi)
    hs = np.where(phase < 0.2 * 2 * np.pi, 2.0, 0.0)  # square(·, 20) + 1
    thres = int(np.floor(0.9 * fs / f0))
    count = thres + 1
    for m in range(n):
        if hs[m] == 0:
            count = thres + 1
        elif count >= thres:
            hs[m] = h[m]
            count = 1
        else:
            count += 1
            hs[m] = 0
    hs[hs > 1] = 2
    erp_len = int(mround(ERP_PERIOD * fs))
    H = np.zeros((erp_len, n + erp_len))
    for k in range(erp_len):
        H[k, k:k + n] = hs
    return H[:, :n]


@lru_cache(maxsize=None)
def common_h(f0, ph, fs, n, refresh):
    """gen_common_H.m and common_H.m: the time axis of the response is stretched by 8 / f0 so that all frequencies share one."""
    H = _conv_h(f0, ph, fs, n / fs, refresh)
    rows, cols = H.shape
    out = np.zeros_like(H)
    trans = 8 / f0
    for i in range(rows):
        for j in range(i, cols):
            if i == 0 or out[i - 1, j] == 0:
                out[i, j] = H[int(np.ceil(trans * (i + 1))) - 1, j]
    return out


def _orth(x):
    """Column space as in canoncorr: pivoted QR after centering, dependent columns dropped at the MATLAB tolerance."""
    x = x - x.mean(0)
    q, r, _ = qr(x, mode="economic", pivoting=True)
    d = np.abs(np.diag(r))
    tol = max(x.shape) * np.finfo(float).eps * (d[0] if len(d) else 0)
    return q[:, d > tol]


def canoncorr1(x, y=None, qy=None):
    """First canonical correlation of MATLAB canoncorr."""
    qx = _orth(x)
    qy = _orth(y) if qy is None else qy
    if qx.shape[1] == 0 or qy.shape[1] == 0:
        return 0.0
    return min(np.linalg.svd(qx.T @ qy, compute_uv=False)[0], 1.0)


def corrcoef(a, b):
    """MATLAB corrcoef(A, B): matrices are flattened; constant input gives NaN."""
    a, b = a.ravel(order="F") - a.mean(), b.ravel(order="F") - b.mean()
    den = np.sqrt((a @ a) * (b @ b))
    return np.nan if den == 0 else (a @ b) / den


def matlab_inv(M):
    """MATLAB inv: all Inf at a zero pivot, which happens for HH' while few commands have occurred."""
    lu, piv = lu_factor(M, check_finite=False)
    if np.any(np.diag(lu) == 0):
        return np.full_like(M, np.inf)
    return lu_solve((lu, piv), np.eye(len(M)))


def solve_lsframe(F, K):
    """solve_lsframe.m: R = K^(-1/2); W and M alternate until M converges, at most 100 rounds."""
    dk, vk = np.linalg.eigh((K + K.T) / 2)
    idx = np.argsort(dk)[::-1]
    dk, vk = dk[idx], vk[:, idx]
    if dk.min() > 0:  # R is real and R'FR symmetric when K is positive definite
        R = (vk / np.sqrt(dk)) @ vk.T
        dm, vm = np.linalg.eigh((R.T @ F @ R + (R.T @ F @ R).T) / 2)
        order = np.argsort(dm)[::-1]
    else:
        R = (vk / np.sqrt(dk.astype(complex))) @ vk.T
        dm, vm = np.linalg.eig(R.T @ F @ R)
        order = np.lexsort((np.angle(dm), np.abs(dm)))[::-1]
    m_old = vm[:, order]
    W = None
    for _ in range(100):
        W = np.linalg.solve(F, F @ R @ m_old)
        # gesvd: the default driver gesdd may fail to converge when the matrix is a multiple of an orthogonal one
        u, _, vh = svd(R.T @ F @ W, full_matrices=False, lapack_driver="gesvd")
        m = u @ vh
        diff = np.mean(np.abs(m - m_old) ** 2)
        m_old = m
        if diff < 1e-10:
            break
    return W


def cal_ir(A, B, G, rng):
    """cal_ir.m without regularization. A = SS' (C, C), B = SH' (C, E), G = HH' (E, E). Returns (response, filter)."""
    if A.shape[0] == 1:
        return B @ np.linalg.pinv(G), np.ones(1)
    g_inv, a_inv = matlab_inv(G), matlab_inv(A)
    err = lambda w, x: np.sqrt(max(w @ A @ w - 2 * w @ B @ x + x @ G @ x, 0.0))
    w_old = rng.standard_normal(A.shape[0])
    x_old = w_old @ B @ g_inv
    e_old = err(w_old, x_old)
    it_err, it = 100.0, 1
    while it_err > 1e-4 and it < 200:
        w_new = x_old @ B.T @ a_inv
        x_new = w_new @ B @ g_inv
        e_new = err(w_new, x_new)
        it += 1
        it_err = abs(e_old - e_new)
        w_old, x_old, e_old = w_new / np.std(w_new, ddof=1), x_new / np.std(x_new, ddof=1), e_new
    return x_new, w_new


class _Base:
    """Shared by the three methods: references, online estimate of the common impulse response, generated templates."""

    def __init__(self, freqs, phases, fs, ch, n, rng, refresh, n_harm=5):
        self.S, self.fs, self.ch, self.n, self.rng = len(freqs), fs, ch, n, rng
        self.ref = ref_signals(freqs, phases, fs, n, n_harm)
        self.qref = [_orth(r) for r in self.ref]
        self.com_h = [common_h(float(f), float(p), fs, n, refresh) for f, p in zip(freqs, phases)]
        self.remove = [int(np.floor(1 / f * fs)) for f in freqs]
        self.com_h_ext = [common_h(float(f), float(p), fs, n + r, refresh) for f, p, r in zip(freqs, phases, self.remove)]
        self.raw_sum = np.zeros((self.S, n, ch))   # sum of the trials of each pseudo-label
        self.w_com = None
        self.gen = np.zeros((self.S, n, ch))
        self.gen_template = None

    def update_ir(self):
        present = [s for s in range(self.S) if self.raw_sum[s].sum() != 0]
        X = [self.raw_sum[s] for s in present]
        H = [self.com_h[s] for s in present]
        A = sum(x.T @ x for x in X)
        B = sum(x.T @ h.T for x, h in zip(X, H))
        G = sum(h @ h.T for h in H)
        ir, w = cal_ir(A, B, G, self.rng)
        self.w_com = w
        g_pinv = np.linalg.pinv(G)
        ir_ch = B @ g_pinv  # one response per channel
        self.gen = np.stack([(ir_ch @ h)[:, r:].T for h, r in zip(self.com_h_ext, self.remove)])
        self.gen_template = np.stack([(ir @ h)[r:] for h, r in zip(self.com_h_ext, self.remove)])

    def r56(self, X):
        r5, r6 = np.zeros(self.S), np.zeros(self.S)
        if self.w_com is not None and not np.all(np.isnan(self.w_com)):  # MATLAB `if isnan(w)` is true only if all are NaN
            xw = X @ self.w_com
            for s in range(self.S):
                r5[s] = corrcoef(xw, self.gen_template[s])
                r6[s] = canoncorr1(xw[:, None], qy=self.qref[s])
        return r5, r6

    def r1(self, X):
        qx = _orth(X)
        return np.array([min(np.linalg.svd(qx.T @ q, compute_uv=False)[0], 1.0) for q in self.qref])


class OnlineMSCCA(_Base):
    def __init__(self, freqs, phases, fs, ch, n, rng, refresh):
        super().__init__(freqs, phases, fs, ch, n, rng, refresh)
        self.omega_y = np.zeros((self.ref.shape[2], ch))
        self.omega_x = np.zeros((self.S, n, ch))
        self.F, self.K = np.zeros((ch, ch)), np.zeros((ch, ch))
        self.W = self.V = None

    def update(self, X, s):
        q = self.ref[s].T @ X
        self.F += self.omega_y.T @ q + q.T @ self.omega_y + q.T @ q
        self.omega_y += q
        o = self.omega_x[s]
        self.K += o.T @ X + X.T @ o + X.T @ X
        self.omega_x[s] += X
        self.raw_sum[s] += X
        self.W = solve_lsframe(self.F, self.K)
        self.V = self.omega_y @ self.W
        self.update_ir()

    def eval(self, X):
        r1 = self.r1(X)
        r2, r3, r4 = np.zeros(self.S), np.zeros(self.S), np.zeros(self.S)
        if self.W is not None:
            xw = X @ self.W[:, 0]
            for s in range(self.S):
                r2[s] = corrcoef(xw, self.ref[s] @ self.V[:, 0])
                r = corrcoef(xw, (self.gen[s] + self.omega_x[s]) @ self.W[:, 0])
                r3[s] = corrcoef(xw, self.gen[s] @ self.W[:, 0]) if np.isnan(r) else r
                r4[s] = canoncorr1(xw[:, None], qy=self.qref[s])
        return (r1, r2, r3, r4, *self.r56(X))


class OnlineMSTRCA(_Base):
    def __init__(self, freqs, phases, fs, ch, n, rng, refresh):
        super().__init__(freqs, phases, fs, ch, n, rng, refresh)
        self.omega_x = np.zeros((self.S, n, ch))
        self.F, self.K = np.zeros((ch, ch)), np.zeros((ch, ch))
        self.W = None

    def update(self, X, s):
        o = self.omega_x[s]
        self.F += o.T @ X + X.T @ o + X.T @ X
        self.K += X.T @ X
        self.omega_x[s] += X
        self.raw_sum[s] += X
        self.W = np.real(solve_lsframe(self.F, self.K))
        self.update_ir()

    def eval(self, X):
        r1 = self.r1(X)
        r3, r4 = np.zeros(self.S), np.zeros(self.S)
        if self.W is not None:
            xw = X @ self.W[:, 0]
            for s in range(self.S):
                r = corrcoef(xw, (self.gen[s] + self.omega_x[s]) @ self.W[:, 0])
                if np.isnan(r):
                    r3 = np.zeros(self.S)
                else:
                    r3[s] = r
                r4[s] = canoncorr1(xw[:, None], qy=self.qref[s])
        return (r1, np.zeros(self.S), r3, r4, *self.r56(X))


class OnlineTDCA(_Base):
    def __init__(self, freqs, phases, fs, ch, n, rng, refresh, n_delay=6, nt=5, n_comp=8):
        super().__init__(freqs, phases, fs, ch, n, rng, refresh)
        self.d, self.nt, self.n_comp = n_delay - 1, nt, n_comp
        dim = ch * n_delay
        self.omega_x = np.zeros((self.S, 2 * n, dim))
        self.omega_all = np.zeros((2 * n, dim))
        self.F, self.K = np.zeros((dim, dim)), np.zeros((dim, dim))
        self.W = None
        self.ref_pinv = [np.linalg.pinv(r - r.mean(0)) for r in self.ref]

    def delay(self, X):
        return np.hstack([X] + [np.vstack([X[i:], np.zeros((i, X.shape[1]))]) for i in range(1, self.d + 1)])

    def ext(self, Xd, s):
        """get_ext_X: the lower half is Y Y' Xd / (n / 2)."""
        r = self.ref[s]
        return np.vstack([Xd, r @ (r.T @ Xd) / (self.n / 2)])

    def update(self, X, s):
        self.raw_sum[s] += X
        x = self.ext(self.delay(X), s)
        S = self.S
        self.F += (-S * (self.omega_all.T @ x + x.T @ self.omega_all)
                   + S ** 2 * (self.omega_x[s].T @ x + x.T @ self.omega_x[s])
                   + S * (S - 1) * (x.T @ x))
        self.omega_x[s] += x
        e = self.nt * x - self.omega_x[s]
        self.K += e.T @ e
        self.omega_all += x
        self.W = None if self.K.sum() == 0 else np.real(solve_lsframe(self.F, self.K))
        self.update_ir()

    def eval(self, X):
        r1 = self.r1(X)
        r2, r3, r4 = np.zeros(self.S), np.zeros(self.S), np.zeros(self.S)
        if self.W is not None:
            W = self.W[:, :self.n_comp]
            Xd = self.delay(X)
            xdw = Xd @ W
            for s in range(self.S):
                Xi = self.ext(Xd, s)
                tmpl = self.omega_x[s] + self.ext(self.delay(self.gen[s]), s)
                xiw = Xi @ W
                r = corrcoef(xiw, tmpl @ W)
                if np.isnan(r):
                    r3 = np.zeros(self.S)
                else:
                    r3[s] = r
                # r2 of the authors' code is not part of Eq. (26) of the paper and stays 0
                v = self.ref_pinv[s] @ (xdw - xdw.mean(0))
                r4[s] = canoncorr1(xdw, self.ref[s] @ v)
        return (r1, r2, r3, r4, *self.r56(X))


def sq(r):
    return np.sign(r) * r ** 2


# Feature combinations of Eq. (26) of the paper
COMBINE = {
    "omscca": lambda r: sum(sq(r[i]) for i in (0, 1, 2, 3, 4, 5)),
    "omstrca": lambda r: sum(sq(r[i]) for i in (0, 2, 3, 4, 5)),
    "otdca": lambda r: sum(sq(r[i]) for i in (0, 2, 3, 4, 5)),
}
CLASSES = {"omscca": OnlineMSCCA, "omstrca": OnlineMSTRCA, "otdca": OnlineTDCA}


class _WithPrior:
    """BTA in UOA (Section 6.5): the normal equations of the impulse response of each command get the prior of PROBE,
    (sum_s H_s H_s' + A_c Lambda_c A_c' / n) rho_c = sum_s H_s S_s + A_c Lambda_c gamma_c a', with A_c = H_c R_c^+'.

    UOA sums the trials of a command and does not count them on the left side, so the precision is divided by the mean
    number of trials n of the commands decided so far. The spatial pattern a comes from the covariance of all trials.
    """

    def set_prior(self, ref, gamma, precision, w):
        h = np.stack(self.com_h)                                                       # (F, E, n)
        a = h @ np.linalg.pinv(ref).swapaxes(-1, -2)                                   # (F, E, 2H)
        self.hh = h @ h.swapaxes(-1, -2)
        self.prior_gram = a @ precision @ a.swapaxes(-1, -2)
        self.prior_cross = np.einsum("fep,fpq,fq->fe", a, precision, gamma)
        self.w_prior = w
        self.counts, self.xx = np.zeros(self.S), np.zeros((self.ch, self.ch))

    def update(self, X, s):
        self.counts[s] += 1
        self.xx += X.T @ X
        super().update(X, s)

    def update_ir(self):
        super().update_ir()                                                            # w_com and the template of the original method
        on = self.counts > 0
        cross = sum(self.raw_sum[s].T @ self.com_h[s].T for s in np.flatnonzero(on))   # (C, E)
        sw = self.xx @ self.w_prior / self.counts.sum()
        pattern = sw / np.sqrt(self.w_prior @ sw)
        lhs = self.hh[on].sum(0) + self.prior_gram / self.counts[on].mean()
        ir = (cross + pattern[:, None] * self.prior_cross[:, None, :]) @ np.linalg.pinv(lhs, hermitian=True)
        self.gen = np.stack([(i @ h)[:, r:].T for i, h, r in zip(ir, self.com_h_ext, self.remove)])
        self.gen_template = self.gen @ self.w_com


WITH_PRIOR = {k: type(c.__name__ + "WithPrior", (_WithPrior, c), {}) for k, c in CLASSES.items()}


def cos_sin_reference(freqs, phases, n):
    """(F, n, 2H): cosines of harmonics 1 to 5, then sines."""
    arg = 2 * np.pi * np.einsum("f,t,h->fth", freqs, np.arange(n) / FS, np.arange(1, 6)) + np.einsum("f,h->fh", phases, np.arange(1, 6))[:, None]
    return np.concatenate([np.cos(arg), np.sin(arg)], -1)


def online_ls_scores(method, x, freqs, phases, rng, refresh=60, prior=None):
    """x (presentations, K, C, T) in presentation order -> scores. Each method updates with its own predictions.

    refresh: refresh rate of the monitor (Hz), 120 for Kim 2025. prior: the prior of PROBE, for BTA.
    """
    x = np.ascontiguousarray(x.transpose(0, 1, 3, 2))
    models = [(CLASSES if prior is None else WITH_PRIOR)[method](freqs, phases, FS, x.shape[3], x.shape[2], rng, refresh) for _ in range(x.shape[1])]
    if prior is not None:
        ref = cos_sin_reference(freqs, phases, x.shape[2])
        gamma, precision = prior_terms(ref, ref.swapaxes(-1, -2) @ ref, prior, freqs, phases)
        for k, m in enumerate(models):
            m.set_prior(ref, gamma[k], precision[k], prior.w[k])
    scores = np.empty((len(x), len(freqs)))
    for t in range(len(x)):
        scores[t] = band_weights(x.shape[1]) @ np.stack([COMBINE[method](m.eval(x[t, k])) for k, m in enumerate(models)])
        for k, m in enumerate(models):
            m.update(x[t, k], int(scores[t].argmax()))
    return scores
