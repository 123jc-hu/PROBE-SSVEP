"""The zero-calibration out-of-band (ZOOB) protocol: splits of the commands and accuracy measures (Sections 3.2 and 5.2)."""

from typing import NamedTuple

import numpy as np
from scipy.special import xlogy

SPLITS = ("high", "low")
EARLY = 40                                                   # presentations of the cold start


class Split(NamedTuple):
    new: np.ndarray         # out-of-band commands; none of their trials enters any training
    seen: np.ndarray
    held_out: np.ndarray    # seen commands next to the new ones, for the pseudo-extrapolation


def command_split(freqs, side):
    """The highest or lowest 10 of 40 commands, or 3 of 12 or 9, are new."""
    k = 10 if len(freqs) == 40 else 3
    order = np.argsort(freqs) if side == "low" else np.argsort(freqs)[::-1]
    return Split(np.sort(order[:k]), np.sort(order[k:]), np.sort(order[k:2 * k]))


def itr(acc, n_commands, seconds):
    """Information transfer rate (bits/min); zero below chance level."""
    bits = np.log2(n_commands) + (xlogy(acc, acc) + xlogy(1 - acc, (1 - acc) / (n_commands - 1))) / np.log(2)
    return float(np.where(acc < 1 / n_commands, 0, 60 * bits / seconds))


def measures(pred, y, new, seen, window):
    """pred, y (orders, presentations) of one subject; all orders are pooled. Selection time = window + 0.5 s."""
    ok, is_new, is_seen = pred == y, np.isin(y, new), np.isin(y, seen)
    n = len(new) + len(seen)
    acc = lambda part, group: ok[:, part][group[:, part]].mean()
    early, rest, session = slice(0, EARLY), slice(EARLY, None), slice(None)
    return dict(new_early=acc(early, is_new), new_rest=acc(rest, is_new), new_all=acc(session, is_new), seen_all=acc(session, is_seen),
                itr=itr(ok.mean(), n, window + 0.5), itr_early=itr(ok[:, early].mean(), n, window + 0.5))
