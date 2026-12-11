"""The six public datasets in one format: trial index = block * n_commands + command.

Raw files are read from $SSVEP_RAW (default data/raw), preprocessed arrays and predictions are written to
$SSVEP_CACHE (default data/cache). The README lists the expected files.
"""

import os
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.io import loadmat

from .preprocess import FS, broadband, filterbank, notch, resample_until

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("SSVEP_RAW", ROOT / "data/raw"))
CACHE = Path(os.environ.get("SSVEP_CACHE", ROOT / "data/cache"))
SEEDS = range(10)                                            # ten presentation orders


class Spec(NamedTuple):
    subjects: int
    commands: int
    blocks: int
    onset: float        # stimulus onset within the epoch (s)
    latency: float      # visual latency (s)
    mains: int          # Hz
    raw_fs: int
    neighbors: int      # N_neig of OAECA


# The order of the datasets enters the random seeds of the online baselines and of the source-subject draws.
SPECS = dict(
    Benchmark=Spec(35, 40, 6, 0.5, 0.14, 50, 250, 12),
    BETA=Spec(70, 40, 4, 0.5, 0.14, 50, 250, 10),
    UCSD=Spec(10, 12, 15, 38 / 256, 0.135, 60, 256, 5),      # stimulus onset at sample 39 of the 256-Hz epoch
    Wearable=Spec(102, 12, 10, 0.5, 0.14, 50, 250, 5),
    Kim2025=Spec(40, 40, 6, 2.0, 0.14, 60, 1024, 12),
    eldBETA=Spec(100, 9, 7, 0.5, 0.14, 50, 250, 5),
)
NAMES = tuple(SPECS)

CHANNELS = ["PZ", "PO5", "PO3", "POZ", "PO4", "PO6", "O1", "OZ", "O2"]
CH64 = [47, 53, 54, 55, 56, 57, 60, 61, 62]                  # CHANNELS in the 64-channel layout of Benchmark, BETA and eldBETA
KIM_CHANNELS = ["PZ", "PO3", "POZ", "PO4", "PO7", "PO8", "O1", "OZ", "O2"]   # no PO5 and PO6 in this montage
# Command order in the files of UCSD and of the wearable dataset (Hz).
ORDER12 = np.array([9.25, 11.25, 13.25, 9.75, 11.75, 13.75, 10.25, 12.25, 14.25, 10.75, 12.75, 14.75])


class Dataset(NamedTuple):
    name: str
    x: np.ndarray           # (subjects, trials, sub-bands, channels, samples)
    y: np.ndarray           # (trials,)
    freqs: np.ndarray
    phases: np.ndarray
    folds: list             # [(training subjects, test subjects)], indices from 0
    orders: np.ndarray      # (10, trials)


def _mat(path, key):
    return loadmat(RAW / path, squeeze_me=True, struct_as_record=False)[key]


def _table40():
    m = loadmat(RAW / "benchmark/Freq_Phase.mat")
    return m["freqs"].ravel().astype(np.float64), m["phases"].ravel().astype(np.float64)


def _table12():
    k = np.arange(12)
    return 9.25 + 0.5 * k, np.mod(0.5 * np.pi * k, 2 * np.pi)


def raw_subject(name, s):
    """Subject s (from 0): x (trials, C, L) at the raw sampling rate, frequencies and phases of the commands."""
    spec = SPECS[name]
    n_trials = spec.blocks * spec.commands
    if name == "Benchmark":
        x = loadmat(RAW / f"benchmark/S{s + 1}.mat")["data"]                          # (64, 1500, 40, 6)
        return x.transpose(3, 2, 0, 1).reshape(n_trials, 64, -1)[:, CH64], *_table40()
    if name == "BETA":
        d = _mat(f"beta/S{s + 1}.mat", "data")
        freqs, phases = _table40()
        # Commands are renumbered as in Benchmark; both frequency and phase must agree.
        to = np.array([np.flatnonzero(np.isclose(freqs, f))[0] for f in d.suppl_info.freqs])
        assert np.array_equal(np.sort(to), np.arange(40))
        assert np.allclose(np.mod(phases[to] - d.suppl_info.phases, 2 * np.pi), 0)
        assert list(np.asarray(d.suppl_info.chan)[CH64, 3]) == CHANNELS
        x = d.EEG.transpose(2, 3, 0, 1)[:, np.argsort(to)]                            # (4, 40, 64, L)
        return x.reshape(n_trials, 64, -1)[:, CH64], freqs, phases
    if name in ("UCSD", "Wearable"):
        freqs, phases = _table12()
        to = np.argsort(ORDER12)
        assert np.allclose(ORDER12[to], freqs)
        if name == "UCSD":
            x = loadmat(RAW / f"ucsd/s{s + 1}.mat")["eeg"].astype(np.float64)[to]     # (12, 8, 1114, 15)
            return x.transpose(3, 0, 1, 2).reshape(n_trials, 8, -1), freqs, phases
        # Electrode index 1 is the wet recording, although the Readme says 0: index 0 has ten times the impedance,
        # more mains noise and lower accuracy.
        x = loadmat(RAW / f"wearable/S{s + 1:03d}.mat")["data"][:, :, 1][..., to]     # (8, 710, 10, 12)
        return x.transpose(2, 3, 0, 1).reshape(n_trials, 8, -1), freqs, phases
    if name == "Kim2025":
        e = _mat(f"kim2025/raw_eeg_ssvep_subj_{s + 1:02d}.mat", "eeg")
        ch = [str(c).upper() for c in e.chan_locs]
        assert e.srate == spec.raw_fs and tuple(e.window) == (-2000, 5000)
        x = e.data.astype(np.float64)                                                 # (33, 7168, 40, 6)
        x = x - x[[ch.index("M1"), ch.index("M2")]].mean(0)                           # mastoid reference
        x = x.transpose(3, 2, 0, 1).reshape(n_trials, len(ch), -1)
        return x[:, [ch.index(c) for c in KIM_CHANNELS]], e.freq.astype(np.float64), e.phase.astype(np.float64)
    d = _mat(f"eldbeta/S{s + 1}.mat", "data")
    info = d.Suppl_info
    assert [str(c) for c in info.Channel[CH64, 3]] == CHANNELS
    x = d.EEG.Epoch.transpose(3, 2, 0, 1).reshape(n_trials, 64, -1)[:, CH64]
    return x, info.Frequency.astype(np.float64), info.Phase.astype(np.float64)


def window_broadband(name, x, window, shift=0.0):
    """Raw epochs -> broadband window that starts at onset + latency + shift."""
    spec = SPECS[name]
    start = spec.onset + (spec.latency + shift)
    if spec.raw_fs != FS:
        x = resample_until(x, spec.raw_fs, start + window)
    return broadband(x, window, start, notch(spec.mains))


def window_subbands(name, x, window, shift=0.0):
    return filterbank(window_broadband(name, x, window, shift))


def folds(name):
    n = SPECS[name].subjects
    if name in ("Benchmark", "BETA"):
        out = []
        for line in (ROOT / "splits/10fold_subjects.csv").read_text(encoding="utf-8-sig").splitlines()[1:]:
            dataset, _, _, _, train, test = line.split(",")
            if dataset == name:
                out.append(tuple([int(t[1:]) - 1 for t in part.split()] for part in (train, test)))
    else:
        k = 10 if name != "UCSD" else n                      # fold k tests the subjects with index mod 10 = k; UCSD leaves one out
        out = [([s for s in range(n) if s % k != i], [s for s in range(n) if s % k == i]) for i in range(k)]
    assert sorted(s for _, test in out for s in test) == list(range(n))
    assert all(not set(train) & set(test) for train, test in out)
    return out


def presentation_order(name, seed):
    """Blocks stay in sequence, commands are permuted within each block."""
    rng, n = np.random.default_rng(seed), SPECS[name].commands
    return np.concatenate([b * n + rng.permutation(n) for b in range(SPECS[name].blocks)])


def load(name, window):
    """Preprocessed dataset; the first call reads the raw files and writes the cache."""
    path, spec = CACHE / f"{name}_{window}s.npz", SPECS[name]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        out = []
        for s in range(spec.subjects):
            x, freqs, phases = raw_subject(name, s)
            table = (freqs, phases) if s == 0 else table
            assert np.array_equal(freqs, table[0]) and np.array_equal(phases, table[1])
            out.append(window_subbands(name, x, window))
        partial = path.with_suffix(".partial.npz")
        np.savez(partial, x=np.stack(out), freqs=freqs, phases=phases)
        partial.replace(path)
    with np.load(path) as d:
        x, freqs, phases = d["x"], d["freqs"], d["phases"]
    assert x.shape[:2] == (spec.subjects, spec.blocks * spec.commands) and x.shape[-1] == round(window * FS)
    return Dataset(name, x, np.tile(np.arange(spec.commands), spec.blocks), freqs, phases, folds(name),
                   np.stack([presentation_order(name, seed) for seed in SEEDS]))


def load_broadband(name, window):
    """(subjects, trials, C, T) before the filter bank, for tt-CCA and ott-CCA; cached like `load`."""
    path = CACHE / f"{name}_{window}s_broadband.npy"
    if not path.exists():
        wide = np.stack([window_broadband(name, raw_subject(name, s)[0], window) for s in range(SPECS[name].subjects)])
        partial = path.with_suffix(".partial.npy")
        np.save(partial, wide)
        partial.replace(path)
    return np.load(path)
