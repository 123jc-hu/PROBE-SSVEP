"""Figs. 2-7 of the paper from results/*.csv, as PDF in results/figures/."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D

from results import COLUMNS, LABEL, MAIN, NAMES, ROOT, SPLITS, TITLE, WINDOWS, read, rows
from tables import over_windows
from probe.preprocess import FS

WIDTH = 7.2                                                  # inches, double column
INK, INK2, GRID, GRAY, SHADE = "#0b0b0b", "#52514e", "#e4e3df", "#a3a29d", "#f1f0ec"
BLUE, GREEN, ORANGE, VIOLET = "#2a78d6", "#1baf7a", "#eb6834", "#6250d6"
DASH, DOT = (0, (3, 1.8)), (0, (1, 1.2))
STYLE = dict(fbcca=(GRAY, DOT), fbcca_mls=(GRAY, "-"), oacca=(BLUE, DASH), otdca=(VIOLET, DASH), oaeca=(GREEN, DASH), pilot=(INK, "-"), probe=(ORANGE, "-"))
SPLIT_MARK = dict(high=dict(color=ORANGE, mec="white", mew=0.5), low=dict(color="white", mec=ORANGE, mew=0.9))   # filled: high split

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"], "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 8, "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8, "legend.fontsize": 6.8, "axes.linewidth": 0.6, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.labelcolor": INK, "lines.linewidth": 1.3,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold"})


def panel(ax, letter, text=""):
    ax.set_title(f"{letter}  {text}" if text else letter, loc="left", fontweight="bold", pad=4, color=INK)


def curve(ax, x, values, method):
    """Mean and s.e.m. over subjects; values (subjects, points)."""
    color, ls = STYLE[method]
    mean, sem = values.mean(0), values.std(0, ddof=1) / np.sqrt(len(values))
    ax.fill_between(x, mean - sem, mean + sem, color=color, alpha=0.13, lw=0)
    ax.plot(x, mean, color=color, ls=ls, lw=1.5 if method == "probe" else 1.1, label=LABEL[method])


def save(fig, name, legend_from=None, **legend):
    if legend_from is not None:
        fig.legend(*legend_from.get_legend_handles_labels(), **{"loc": "lower center", "handlelength": 2.6, "columnspacing": 1.4, "bbox_to_anchor": (0.5, 1.0), **legend})
    out = ROOT / "results/figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def per_command():
    """Fig. 2: PROBE - OAECA for each command in the first 40 presentations, mean over subjects."""
    gain = {}
    for r in rows("commands"):
        if (r["window"], r["segment"]) == (MAIN, "early"):
            gain.setdefault((r["dataset"], r["split"], float(r["freq"]), r["new"] == "True"), []).append(100 * (float(r["probe"]) - float(r["oaeca"])))
    fig, axes = plt.subplots(2, 6, figsize=(WIDTH, 3.5), sharey=True)
    for (nm, b), letter in zip([(nm, b) for b in SPLITS for nm in NAMES], "abcdefghijkl"):
        ax = axes[SPLITS.index(b), NAMES.index(nm)]
        mine = {(f, new): np.mean(v) for (n, s, f, new), v in gain.items() if (n, s) == (nm, b)}
        for new, color, label in ((False, GRAY, "Seen command"), (True, ORANGE, "New command")):
            ax.plot(*zip(*sorted((f, v) for (f, n), v in mine.items() if n == new)), "o", ms=2.6, color=color, mec="white", mew=0.25, label=label, zorder=3)
        freqs, new = sorted(f for f, _ in mine), sorted(f for f, n in mine if n)
        half = 0.5 * min(np.diff(freqs))
        ax.axvspan(new[0] - half, new[-1] + half, color=SHADE, lw=0, zorder=0)
        ax.axhline(0, color=INK2, lw=0.6, zorder=1)
        ax.set_ylim(-5, 37)
        panel(ax, letter, TITLE.get(nm, nm) if b == "high" else "")
    for ax in axes[1]:
        ax.set_xlabel("Frequency (Hz)")
    for ax, b in zip(axes[:, 0], SPLITS):
        ax.set_ylabel(f"{b.capitalize()} split\nPROBE − OAECA (points)")
    fig.tight_layout(w_pad=0.5, h_pad=0.9)
    save(fig, "fig2_per_command", axes[0, 0], ncol=2)


def session():
    """Fig. 3: new-command accuracy in bins of 20 presentations."""
    data, methods = {}, ("fbcca", "fbcca_mls", "oacca", "oaeca", "probe")
    for r in rows("session"):
        for m in methods:
            data.setdefault((r["dataset"], r["split"], m), {}).setdefault(int(r["last_presentation"]), []).append(100 * float(r[m]))
    fig, axes = plt.subplots(2, 6, figsize=(WIDTH, 3.75))
    for (nm, b), letter in zip([(nm, b) for b in SPLITS for nm in NAMES], "abcdefghijkl"):
        ax = axes[SPLITS.index(b), NAMES.index(nm)]
        ax.axvspan(0, 40, color=SHADE, lw=0, zorder=0)
        for m in methods:
            last = np.array(sorted(data[nm, b, m]))
            curve(ax, last - 10, np.array([data[nm, b, m][k] for k in last]).T, m)
        ax.set_xlim(0, last[-1])
        panel(ax, letter, TITLE.get(nm, nm) if b == "high" else "")
    for ax in axes[1]:
        ax.set_xlabel("Presentation")
    for ax, b in zip(axes[:, 0], SPLITS):
        ax.set_ylabel(f"New commands, {b} split (%)")
    fig.tight_layout(w_pad=0.5, h_pad=0.9)
    save(fig, "fig3_session", axes[0, 0], ncol=5)


def window(d):
    """Fig. 4: each subject is averaged over the two splits."""
    w = np.array([float(x) for x in WINDOWS])
    fig, axes = plt.subplots(3, 6, figsize=(WIDTH, 5.1), sharex=True)
    for i, (measure, label, scale) in enumerate((("new_early", "New commands, first 40 (%)", 100), ("itr_early", "ITR, first 40 (bits/min)", 1),
                                                 ("itr", "ITR, whole session (bits/min)", 1))):
        for j, nm in enumerate(NAMES):
            ax = axes[i, j]
            for m in ("fbcca", "oacca", "otdca", "oaeca", "pilot", "probe"):
                curve(ax, w, scale * np.stack([np.mean([d[measure, x, b, nm, m] for b in SPLITS], 0) for x in WINDOWS], 1), m)
            ax.set_xticks(w, WINDOWS)
            panel(ax, "abcdefghijklmnopqr"[6 * i + j], "" if i else TITLE.get(nm, nm))
        axes[i, 0].set_ylabel(label)
    for ax in axes[2]:
        ax.set_xlabel("Window (s)")
    fig.tight_layout(w_pad=0.5, h_pad=0.8)
    save(fig, "fig4_window", axes[0, 0], ncol=6)


def host(d):
    """Fig. 5: filled, a gain with a corrected p < 0.05 (Holm over the 4 windows)."""
    shades = lambda color: [tuple(np.array(to_rgb(color)) * (1 - a) + a) for a in (0.62, 0.42, 0.2, 0.0)]
    markers = dict(zip(NAMES, "os^DvP"))
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.75), sharey=True)
    for ax, letter, method, ref, color in zip(axes, "ab", ("probe", "oacca_mls"), ("oaeca", "oacca"), (ORANGE, BLUE)):
        tests, filled = over_windows(d, "new_early", method, ref), []
        for nm, b in COLUMNS:
            for w, shade in zip(WINDOWS, shades(color)):
                x, (gain, p) = 100 * d["new_early", w, b, nm, ref].mean(), tests[nm, b][w]
                filled.append(gain > 0 and p < 0.05)
                ax.plot(x, 100 * gain, markers[nm], ms=4.6, mfc=shade if filled[-1] else "white", mec=shade, mew=0.9, zorder=3)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.text(0.98, 0.93, f"{sum(filled)}/{len(filled)} significant", ha="right", fontsize=6.5, color=INK, transform=ax.transAxes)
        ax.set_xlabel(f"New-command accuracy of {LABEL[ref]} (%)")
        panel(ax, letter, f"{LABEL[method]} − {LABEL[ref]}")
    axes[0].set(ylabel="Gain on new commands, first 40 (points)", ylim=(-5, 29))
    fig.tight_layout(w_pad=1.2)
    handles = [Line2D([], [], ls="", marker=markers[nm], ms=4.6, color=INK2, label=TITLE.get(nm, nm)) for nm in NAMES]
    handles += [Line2D([], [], ls="", marker="s", ms=4.6, color=c, label=f"{w} s") for w, c in zip(WINDOWS, shades(INK2))]
    fig.legend(handles=handles, loc="lower center", ncol=10, bbox_to_anchor=(0.5, 1.0), handletextpad=0.2, columnspacing=1.0)
    save(fig, "fig5_host")


def mechanism():
    """Fig. 6: phase of the extrapolated prior (a, c) and frozen templates on new-command trials (b, d)."""
    phase, acc = rows("phase"), rows("frozen_templates")
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 2.15), gridspec_kw=dict(width_ratios=(1.25, 0.8, 0.9, 1.35)))
    h = np.arange(1, 6)
    mean = lambda key, nm, b, k: np.mean([float(r[key]) for r in phase if (r["dataset"], r["split"], int(r["harmonic"])) == (nm, b, k)])
    ax = axes[0]
    for k in h:
        points = [(b, mean("extrapolated", nm, b, k)) for nm, b in COLUMNS if (nm, b, k) != ("Kim2025", "high", 5)]   # above the pass band
        for b, dx in (("high", -0.17), ("low", 0.17)):
            v = np.sort([y for s, y in points if s == b])
            ax.plot(k + dx + np.where(np.arange(len(v)) % 2, 0.06, -0.06), v, "o", ms=4, label=f"{b.capitalize()} split" if k == 1 else None, zorder=3, **SPLIT_MARK[b])
        ax.plot([k - 0.36, k + 0.36], [np.median([y for _, y in points])] * 2, color=INK, lw=1.3, zorder=4, label="Median" if k == 1 else None)
    ax.axhline(22, color=INK2, lw=0.7, ls=(0, (3, 2)), zorder=1, label="22°")
    ax.set(xticks=h, xlim=(0.5, 5.5), ylim=(0, 135), yticks=[0, 45, 90, 135], xlabel="Harmonic", ylabel="Phase deviation (deg)")
    panel(ax, "a", "Extrapolated phase")
    ax = axes[1]
    for nm, b in COLUMNS:
        mine = [r for r in acc if (r["dataset"], r["split"]) == (nm, b)]
        v = [100 * np.mean([float(r["reference"]) - float(r[k]) for r in mine]) for k in ("harmonic_1_replaced", "harmonics_2_5_replaced")]
        ax.plot([0, 1], v, color=GRAY, lw=0.7, zorder=2)
        ax.plot([0, 1], v, "o", ms=4, zorder=3, **SPLIT_MARK[b])
    ax.axhline(0, color=INK2, lw=0.6, zorder=1)
    ax.set(xticks=[0, 1], xticklabels=["1", "2–5"], xlim=(-0.4, 1.4), xlabel="Harmonics replaced", ylabel="Loss of accuracy (points)")
    panel(ax, "b", "Phase replaced")
    ax = axes[2]
    for nm, marker, color in (("Benchmark", "o", INK), ("BETA", "s", INK2)):
        v = np.array([[float(r["latency_ms"]) for r in phase if (r["dataset"], r["split"], int(r["harmonic"])) == (nm, "high", k)] for k in h])
        ax.errorbar(h, v.mean(1), v.std(1, ddof=1), color=color, marker=marker, ms=3.2, lw=1.0, capsize=1.5, elinewidth=0.7, mec="white", mew=0.5, label=nm)
    ax.set(xticks=h, xlabel="Harmonic", ylabel="Apparent latency (ms)")
    ax.legend(loc="upper left", handletextpad=0.3, frameon=True, facecolor="white", edgecolor="none", framealpha=1, borderpad=0.1)
    panel(ax, "c", "Reference prior")
    ax, width = axes[3], 0.16
    for j, (key, label, color, hatch) in enumerate((("fbcca", "FBCCA", GRAY, None), ("extrapolated", "Extrapolated,\nper harmonic", ORANGE, None),
                                                    ("shared_latency", "Extrapolated,\nshared latency", ORANGE, "////"), ("reference", "Reference", INK2, None),
                                                    ("reference_shifted", "Reference,\nh2–5 +4 ms", INK2, "////"))):
        for i, nm in enumerate(("Benchmark", "BETA")):
            v = 100 * np.array([float(r[key]) for r in acc if (r["dataset"], r["split"]) == (nm, "high")])
            x = i + (j - 2) * width
            ax.bar(x, v.mean(), width * 0.9, color="white" if hatch else color, edgecolor=color, hatch=hatch, lw=0.8, label=None if i else label)
            ax.errorbar(x, v.mean(), v.std(ddof=1) / np.sqrt(len(v)), color=INK, lw=0.7, capsize=1.2)
    ax.axhline(100 / 40, color=INK2, lw=0.6, ls=(0, (3, 2)))
    ax.set(xticks=[0, 1], xticklabels=["Benchmark", "BETA"], xlim=(-0.5, 1.5), ylabel="Out-of-band accuracy (%)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=6.3, handlelength=1.4, labelspacing=0.6)
    panel(ax, "d", "Frozen templates")
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig6_mechanism", axes[0], ncol=4, bbox_to_anchor=(0.27, 1.0), handlelength=1.8)


def templates():
    """Fig. 7: prior mean, prior SD and average response of the test subjects, high split, first sub-band; a single trial has unit RMS."""
    allr = rows("templates")
    fig, axes = plt.subplots(2, 4, figsize=(WIDTH, 3.7), sharey=True, gridspec_kw=dict(wspace=0.1, hspace=0.62))
    for row, nm in enumerate(("Benchmark", "BETA")):
        mine = [r for r in allr if r["dataset"] == nm]
        scale = np.sqrt(len({r["sample"] for r in mine}))
        for i, f in enumerate(sorted({float(r["freq"]) for r in mine})):
            ax, v = axes[row, i], [r for r in mine if float(r["freq"]) == f]
            n = np.array(sorted({int(r["sample"]) for r in v}))
            get = lambda k: scale * np.array([np.mean([float(r[k]) for r in v if int(r["sample"]) == j]) for j in n])
            measured, template = get("measured"), get("template")
            sd = scale * np.sqrt(np.mean([float(r["prior_sd"]) ** 2 for r in v if r["sample"] == "0"]))
            t = 1000 * n / FS
            ax.fill_between(t, template - sd, template + sd, color=ORANGE, alpha=0.15, lw=0, label="Prior mean ± 1 SD")
            ax.plot(t, measured, color=INK2, lw=1.0, label="Average of the test subjects")
            ax.plot(t, template, color=ORANGE, lw=1.1, ls=(0, (3, 1.5)), label="Extrapolated prior mean")
            ax.text(0.98, 0.03, f"r = {np.corrcoef(measured, template)[0, 1]:.2f}", transform=ax.transAxes, ha="right", fontsize=6.6, color=INK)
            ax.set(ylim=(-1.0, 1.0), xlabel="Time in window (ms)")
            panel(ax, "abcdefgh"[4 * row + i], f"{f:.1f} Hz, {'new' if v[0]['new'] == 'True' else 'seen'}")
        axes[row, 0].set_ylabel(f"{TITLE.get(nm, nm)}\nSignal (a.u.)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend([h[1], h[2], h[0]], [l[1], l[2], l[0]], loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.93), handlelength=2.6, columnspacing=1.4)
    save(fig, "fig7_templates")


if __name__ == "__main__":
    d = read("main", "baselines")
    per_command()
    session()
    window(d)
    host(d)
    mechanism()
    templates()
    print("figures in", ROOT / "results/figures")
