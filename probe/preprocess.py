"""Preprocessing shared by all datasets (Section 5.1). Every filter sees the decoding window only, so no later sample is used."""

import numpy as np
from scipy import signal

FS = 250
BUTTERWORTH = signal.butter(3, (7, 90), btype="bandpass", fs=FS)
SUBBANDS = [(6, 4), (14, 10), (22, 16), (30, 24), (38, 32)]      # lower pass-band and stop-band edges (Hz)


def _bank():
    out = []
    for pass_low, stop_low in SUBBANDS:
        order, edges = signal.cheb1ord((pass_low, 90), (stop_low, 100), 3, 40, fs=FS)
        out.append(signal.cheby1(order, 0.5, edges, btype="bandpass", fs=FS))
    return out


BANK = _bank()


def notch(mains):
    return signal.iirnotch(mains, 35, fs=FS)


def _filtfilt(ba, x):
    b, a = ba
    return signal.filtfilt(b, a, x, axis=-1, padlen=3 * (len(b) - 1))


def broadband(x, window, start, notch_filter):
    """x (..., C, L) at 250 Hz. Cuts the window that begins `start` seconds into the epoch; notch and 7-90 Hz band-pass."""
    first, n = round(start * FS), round(window * FS)
    x = x[..., first:first + n]
    x = x - x.mean(-1, keepdims=True)
    x = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(n, n)], mode="symmetric")
    return _filtfilt(BUTTERWORTH, _filtfilt(notch_filter, x))[..., n:-n]


def filterbank(x):
    """(..., C, T) -> (..., K, C, T), float32."""
    return np.stack([_filtfilt(ba, x) for ba in BANK], axis=-3).astype(np.float32)


def resample_until(x, raw_fs, end):
    """To 250 Hz from the samples before `end` (s) only: the resampling filter is two-sided and would otherwise leak later EEG."""
    n = int(np.ceil(end * raw_fs))
    g = np.gcd(FS, raw_fs)
    return signal.resample_poly(x[..., :n], FS // g, raw_fs // g, axis=-1, padtype="symmetric")
