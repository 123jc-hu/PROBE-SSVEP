"""Job pool and files of per-trial predictions, shared by the experiments.

Predictions of subject n are written to $SSVEP_CACHE/predictions/<experiment>/<dataset>_<window>s_<split>/S<n>.npz:
arrays (presentation orders, presentations) with one entry per method, and y, new and seen.
"""

import multiprocessing as mp
import os
import sys
from pathlib import Path
from time import perf_counter

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")                          # one thread per worker; set before numpy is imported
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from probe.datasets import CACHE, NAMES, SPECS, folds, load
from probe.protocol import SPLITS

WINDOWS, MAIN = (0.3, 0.5, 0.7, 1.0), 0.5
PREDICTIONS = CACHE / "predictions"
DATA = {}                                                    # (dataset, window) -> Dataset, inherited by the forked workers


def path(experiment, name, window, split, s):
    return PREDICTIONS / experiment / f"{name}_{window}s_{split}" / f"S{s + 1}.npz"


def save(file, **arrays):
    """Writes to a temporary file first, so that an existing file is always complete."""
    file.parent.mkdir(parents=True, exist_ok=True)
    partial = file.with_suffix(".partial.npz")
    np.savez(partial, **arrays)
    partial.replace(file)


def stack(lists):
    return {k: np.stack(v).astype(np.int16) for k, v in lists.items()}


def selected():
    return sys.argv[2:] or NAMES


def _timed(args):
    fn, job = args
    start = perf_counter()
    fn(*job)
    print(" ".join(map(str, job)), f"| {perf_counter() - start:.1f} s", flush=True)


def run(fn, jobs, outputs):
    """Runs fn(*job) for every job with a missing output. jobs start with (dataset, window, fold).

    Command line: number of workers, then optionally the datasets, e.g. `python experiments/main.py 16 UCSD eldBETA`.
    """
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else os.cpu_count() // 2
    jobs = [j for j in jobs if j[0] in selected() and not all(f.exists() for f in outputs(*j))]
    for key in dict.fromkeys(j[:2] for j in jobs):
        DATA[key] = load(*key)
    size = lambda j: SPECS[j[0]].subjects * SPECS[j[0]].blocks * SPECS[j[0]].commands ** 2 * j[1]
    print(f"{len(jobs)} jobs, {workers} workers", flush=True)
    with mp.get_context("fork").Pool(workers) as pool:
        for _ in pool.imap_unordered(_timed, [(fn, j) for j in sorted(jobs, key=size, reverse=True)]):
            pass


def n_folds(name):
    return SPECS[name].subjects if name == "UCSD" else 10


def fold(name, window, i):
    ds = DATA[name, window]
    return ds, *ds.folds[i]


def test_outputs(experiment, name, window, i, splits=SPLITS):
    return [path(experiment, name, window, b, s) for b in splits for s in folds(name)[i][1]]
