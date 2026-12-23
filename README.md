# PROBE-SSVEP

English | [中文](README.zh-CN.md)

Code and per-subject results of **PROBE: prior-based online Bayesian extrapolation for zero-calibration SSVEP decoding of out-of-band commands** (manuscript under review).

When the command set of an SSVEP brain–computer interface is extended beyond the recorded frequency band, a new user provides no calibration and no other user has provided data at the new frequencies. Templates extrapolated beyond the band are accurate at the fundamental but not at the higher harmonics. PROBE therefore treats them as uncertain. It has three modules:

| Module | When | What it does | File |
|---|---|---|---|
| **UPE**, uncertainty-aware prior extrapolation | offline, other users' data | Gaussian population prior on the harmonic response to every command; its mean is the average harmonic gain of the other users at the seen commands and a straight line in frequency beyond them, and its variance at the new commands comes from pseudo-extrapolation within the recorded band | `probe/prior.py` |
| **BTA**, Bayesian template adaptation | online, unlabeled | puts this prior on the template coefficients of the host decoder OAECA | `probe/bta.py` |
| **MLS**, marginal-likelihood scoring | online, from the first trial | scores every command by the marginal likelihood of the trial under the prior and learns the deviation of the user, partly shared by all commands, from the unlabeled trials of the session; the standardized scores are added to those of the host | `probe/mls.py` |

## Use

```python
from probe import oaeca
from probe.bta import BTA
from probe.datasets import SPECS, load
from probe.mls import MLS, fuse
from probe.prior import fit_prior

ds = load("UCSD", 0.5)                                  # 0.5-s windows
train, test = ds.folds[0]
prior = fit_prior(ds, train, "high")                    # the highest frequencies are new; their trials are not used

x, order = ds.x[test[0]], ds.orders[0]                  # a new user and one presentation order
trials = oaeca.prepare(x, ds.freqs, ds.phases, SPECS["UCSD"].neighbors)
host, _ = oaeca.oaeca_scores(trials, order, coefficients=BTA(trials, prior, ds.freqs, ds.phases))
mls = MLS(x, prior, ds.freqs, ds.phases).learn(host, order)
decisions = fuse(host, mls).argmax(1)                   # decision t uses trials 1..t only
```

## Contents

| Path | What it holds |
|---|---|
| `probe/` | The three modules, the hosts (`oaeca.py`, `oacca.py`, `fbcca.py`), the other compared methods (`online_ls.py`, `transfer.py`, `pilot.py`), data loading (`datasets.py`, `preprocess.py`) and the ZOOB evaluation protocol (`protocol.py`) |
| `experiments/` | The experiments of the paper and the scripts that turn their predictions into tables, statistics and figures |
| `results/` | Accuracy and ITR of every subject under every condition (`*.csv`), and the tables, statistics and figures made from them |
| `splits/` | The 10-fold subject split of Benchmark and BETA |
| `tests/` | Tests on synthetic data: no training on new commands or test subjects, no use of later samples or trials, MLS and its posterior against direct Gaussian computations, limits of BTA |

## Reproducing the tables and figures

The per-subject results are included, so this needs no EEG data and takes less than a minute:

```bash
pip install -r requirements.txt
python experiments/tables.py         # results/tables/*.tex: Tables 3-6 and Supplementary Tables S3-S20
python experiments/statistics.py     # results/statistics.md: counts, ranges and corrected p values quoted in the text
python experiments/figures.py        # results/figures/*.pdf: Figs. 2-7
python -m pytest tests
```

Columns of `results/main.csv`, `baselines.csv`, `ablations.csv` and `demonstration.csv`: dataset, window (s), split, subject, measure, and one column per method. Measures: accuracy on new commands in the first 40 presentations (`new_early`), after them (`new_rest`) and over the session (`new_all`), accuracy on seen commands (`seen_all`), ITR over the session (`itr`) and over the first 40 presentations (`itr_early`), and the share of new-command trials in the first 40 presentations decided as a seen command (`new_as_seen_early`). `session.csv` and `commands.csv` hold the new-command accuracy in bins of 20 presentations and the accuracy of each command (Figs. 2 and 3), `accepted.csv` the trials that update the prior of MLS, and `phase.csv`, `frozen_templates.csv`, `calibration.csv`, `templates.csv` and `prior_variance.csv` the outputs of `mechanism.py`.

## Running the experiments

| Script | Content | Paper |
|---|---|---|
| `main.py` | PROBE and its variants (fixed MLS, delta = 0, true labels, no variance in the score, decreasing weight, fusion weights, measured noise), FBCCA, OACCA and OAECA alone and with MLS, PILOT | Tables 3, 5 and 6, Figs. 2-5, S3, S4, S7, S8, S10, S11 |
| `baselines.py` | Online msCCA, msTRCA and TDCA, also with BTA and MLS, tt-CCA, ott-CCA, CSSFT | Table 3, Fig. 4, S9 |
| `ablations.py` | Parts of the MLS score, harmonics used, in-band variance, true labels in the host, number of source subjects | Table 4, S5, S6, S11, S14 |
| `demonstration.py` | Demonstration with a flicker that is not a command | S13 |
| `mechanism.py` | Phase and accuracy of extrapolated templates, prior variance against new users, variances of the prior | Section 6.3, Figs. 6 and 7, S6, S7 |
| `timing.py` | Computation time | Section 6.6, S12 |
| `summarize.py` | Predictions of the first four scripts to `results/*.csv` | |

```bash
export SSVEP_RAW=/path/to/raw SSVEP_CACHE=/path/to/cache     # defaults: data/raw and data/cache
python experiments/main.py 16                                # 16 worker processes
python experiments/main.py 16 UCSD                           # one dataset only
```

Finished subjects are skipped, so an interrupted run can be restarted. Together the experiments take many hours on a 24-thread CPU; UCSD is the fastest dataset to start with. No GPU is used.

## Data

The six datasets are public and are not redistributed here. Expected files under `$SSVEP_RAW`:

| Dataset | Source | Files |
|---|---|---|
| Benchmark (Wang et al., 2017) | http://bci.med.tsinghua.edu.cn/download.html | `benchmark/S1.mat` … `S35.mat`, `benchmark/Freq_Phase.mat` |
| BETA (Liu et al., 2020) | same site | `beta/S1.mat` … `S70.mat` |
| UCSD (Nakanishi et al., 2015) | https://github.com/mnakanishi/12JFPM_SSVEP, commit `2d4e281` | `ucsd/s1.mat` … `s10.mat` |
| Wearable (Zhu et al., 2021) | https://doi.org/10.6084/m9.figshare.13560281 | `wearable/S001.mat` … `S102.mat` |
| Kim 2025 (Kim et al., 2025) | https://doi.org/10.6084/m9.figshare.28806815 | `kim2025/raw_eeg_ssvep_subj_01.mat` … `_40.mat` |
| eldBETA (Liu et al., 2022) | https://doi.org/10.6084/m9.figshare.18032669 | `eldbeta/S1.mat` … `S100.mat`, the epoch files inside `S{n}.tar.gz` |

In the wearable dataset, the electrode index documented as wet behaves as the dry recording and vice versa. `probe/datasets.py` uses the corrected assignment.

## Third-party code and license

* `probe/oacca.py` follows the MATLAB code of OACCA by Wong et al. (https://github.com/edwin465/SSVEP-OACCA, commit `50892d9`), GNU General Public License v3.0.
* `probe/online_ls.py` is a Python port of the MATLAB code of online msCCA, msTRCA and TDCA by Wang et al. (https://github.com/pikipity/Online-Adaptation-Framework-of-CA-based-SSVEP-Spatial-Filtering-Methods, commit `b87ac31`), MIT License, Copyright (c) 2026 Ze Wang; see `LICENSE-online-adaptation-framework`.

This repository is distributed under the GNU General Public License v3.0 (`LICENSE`). The datasets belong to their authors and follow their terms.
