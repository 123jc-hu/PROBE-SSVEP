"""Counts, ranges and corrected p values quoted in the text of the paper, from results/*.csv to results/statistics.md.

Each line gives one comparison over the combinations of dataset and split (or over datasets): the range of the mean
difference, and the combinations in which it is significantly positive or negative. Accuracy in percentage points, ITR
in bits/min.
"""

import numpy as np
from scipy.stats import spearmanr

from results import COLUMNS, MAIN, NAMES, PUBLISHED, ROOT, SPLITS, WINDOWS, compare, read, rows
from tables import UOA, by_dataset, over_columns, over_windows, unit

THREE = ("new_early", "new_all", "seen_all")
FIVE = (*THREE, "itr", "itr_early")


def ceil2(p):
    """Upper bound of p with two significant digits."""
    e = int(np.floor(np.log10(p))) - 1
    return float(f"{np.ceil(round(p / 10.0 ** e, 9)) * 10.0 ** e:.2g}")


def line(title, tests, scale=100):
    """tests: {label: (difference, p)}."""
    diff = [scale * d for d, _ in tests.values()]
    up = [t for t in tests.values() if t[0] > 0 and t[1] < 0.05]
    down = {k: t for k, t in tests.items() if t[0] < 0 and t[1] < 0.05}
    rest = {k: t for k, t in tests.items() if t[1] >= 0.05}
    text = f"- {title}: {min(diff):+.1f} to {max(diff):+.1f}; significantly higher in {len(up)} of {len(tests)}"
    if up:
        text += f" ({min(scale * d for d, _ in up):+.1f} to {max(scale * d for d, _ in up):+.1f}, p <= {ceil2(max(p for _, p in up)):g})"
    show = lambda g: ", ".join(f"{k} {scale * d:+.1f} (p = {p:.2g})" for k, (d, p) in g.items())
    text += f"; lower in {len(down)}" + (f" ({show(down)})" if down else "")
    return text + (f"; not significant: {show(rest)}" if 0 < len(rest) <= 14 else "")


def name(column, window=""):
    return " ".join((*column, window)).strip()


def at_main(d, measure, pairs):
    """{pair: {combination: test}}, corrected over the pairs (method, reference) within each combination."""
    out = {p: {} for p in pairs}
    for nm, b in COLUMNS:
        v = lambda m: d.get((measure, MAIN, b, nm, m))
        have = [p for p in pairs if v(p[0]) is not None]
        for p, t in zip(have, compare([(v(a), v(r)) for a, r in have])):
            out[p][name((nm, b))] = t
    return out


def section(title, d, pairs, measures=THREE):
    out = [f"## {title}", ""]
    for m in measures:
        out += [line(f"{m}, {a} - {r}", t, unit(m)) for (a, r), t in at_main(d, m, pairs).items()]
    return out + [""]


def windows_section(title, d, pairs, measures=FIVE):
    out = [f"## {title}", ""]
    for m in measures:
        for a, r in pairs:
            tests = over_windows(d, m, a, r)
            out.append(line(f"{m}, {a} - {r}, 48 conditions", {name(c, w): tests[c][w] for c in COLUMNS for w in WINDOWS}, unit(m)))
            out += ["  " + line(f"{w} s", {name(c): tests[c][w] for c in COLUMNS}, unit(m)) for w in WINDOWS]
    return out + [""]


def dataset_section(title, d, pairs, measures=(*THREE, "itr"), names=NAMES, windows=WINDOWS):
    """Each subject averaged over windows and splits, corrected over the datasets; also each of the 48 conditions."""
    out = [f"## {title}", ""]
    for m in measures:
        for a, r in pairs:
            tests = dict(zip(names, by_dataset(d, m, a, r, names, windows)))
            out.append(line(f"{m}, {a} - {r}", tests, unit(m)))
            out.append("  " + "; ".join(f"{k} {unit(m) * x:+.2f} (p = {p:.2g})" for k, (x, p) in tests.items()))
            if len(windows) == len(WINDOWS) and names == NAMES:
                tw = over_windows(d, m, a, r)
                out.append("  " + line("48 conditions", {name(c, w): tw[c][w] for c in COLUMNS for w in WINDOWS}, unit(m)))
    return out + [""]


def peaks(d):
    """ITR of each method at the window length where its mean is highest, against OAECA at its own peak."""
    out = ["## ITR at the best window length of each method (Section 6.2)", ""]
    for m in ("itr", "itr_early"):
        for a in ("oaeca_bta", "probe"):
            tests = {}
            for nm, b in COLUMNS:
                best = {k: max(WINDOWS, key=lambda w: d[m, w, b, nm, k].mean()) for k in (a, "oaeca")}
                tests[f"{name((nm, b))} @{best[a]}/{best['oaeca']}"] = (over_windows(d, m, a, "oaeca")[nm, b][best[a]] if best[a] == best["oaeca"]
                                                                       else compare([(d[m, best[a], b, nm, a], d[m, best["oaeca"], b, nm, "oaeca"])])[0])
            out.append(line(f"{m} at the peak, {a} - oaeca", tests, 1))
    return out + [""]


def gain_and_accuracy(d):
    out = ["## Gain and decoder accuracy, new commands, first 40 presentations (Section 6.5, Fig. 5)", ""]
    for a, ref in (("probe", "oaeca"), ("oacca_mls", "oacca")):
        tests = over_windows(d, "new_early", a, ref)
        acc = [100 * d["new_early", w, b, nm, ref].mean() for nm, b in COLUMNS for w in WINDOWS]
        gains = [tests[c][w][0] for c in COLUMNS for w in WINDOWS]
        out.append(line(f"{a} - {ref}, 48 conditions", {name(c, w): tests[c][w] for c in COLUMNS for w in WINDOWS}))
        out.append(f"  Spearman correlation of the gain with the accuracy of {ref}: {spearmanr(acc, gains).statistic:.2f}")
    return out + [""]


def sources(d):
    out = ["## Number of source subjects, 0.5 s (Section 6.6; corrected over the numbers)", ""]
    for m in THREE:
        tests = at_main(d, m, [(f"probe_k{k}", "oaeca") for k in (5, 10, 20)])
        for (a, _), t in tests.items():
            out.append(line(f"{m}, {a} - oaeca", t))
            keep = [(nm, b) for nm, b in COLUMNS if nm != "eldBETA" and name((nm, b)) in t]
            part = [100 * t[name(c)][0] for c in keep]
            full = [100 * (d[m, MAIN, b, nm, "probe"] - d[m, MAIN, b, nm, "oaeca"]).mean() for nm, b in keep]
            out.append(f"  without eldBETA: {a} - all source subjects {min(p - f for p, f in zip(part, full)):+.1f} to {max(p - f for p, f in zip(part, full)):+.1f}")
    return out + [""]


def mechanism():
    """Phase of the extrapolated prior (Fig. 6, Table S8) and how the prior describes new users (Fig. 7, Table S9)."""
    phase, acc, calib = rows("phase"), rows("frozen_templates"), rows("calibration")
    out = ["## Phase of the extrapolated prior, 0.5 s (Section 6.3)", ""]
    mean = lambda key, c, h: np.mean([float(r[key]) for r in phase if (r["dataset"], r["split"], r["harmonic"]) == (*c, str(h))])
    valid = lambda c, h: (c, h) != (("Kim2025", "high"), 5)                                    # above the pass band
    for h in range(1, 6):
        v = [mean("extrapolated", c, h) for c in COLUMNS if valid(c, h)]
        out.append(f"- harmonic {h}: deviation {min(v):.0f} to {max(v):.0f} deg, median {np.median(v):.0f} over {len(v)} combinations")
    worse = sum(np.mean([mean("shared_latency", c, h) - mean("extrapolated", c, h) for h in range(1, 6) if valid(c, h)]) > 0 for c in COLUMNS)
    out.append(f"- one latency for all harmonics: larger mean deviation over the harmonics in {worse} of 12 combinations")
    v = lambda m, c: np.array([float(r[m]) for r in acc if (r["dataset"], r["split"]) == c])
    out += [""] + [line(f"new_all, reference - {m}, corrected over 12", {name(c): t for c, t in over_columns(lambda *c: (v("reference", c), v(m, c))).items()})
                   for m in ("harmonic_1_replaced", "harmonics_2_5_replaced", "extrapolated")]
    pairs = (("extrapolated", "fbcca"), ("extrapolated", "shared_latency"), ("extrapolated", "reference"), ("reference_shifted", "reference"))
    for nm in ("Benchmark", "BETA"):
        c = (nm, "high")
        out += [f"- {nm} high, frozen templates (corrected over 4): " + "; ".join(f"{a} - {r} {100 * x:+.1f} (p = {p:.2g})"
                                                                              for (a, r), (x, p) in zip(pairs, compare([(v(a, c), v(r, c)) for a, r in pairs])))]
    out += ["", "## Prior variance against the deviation of the test subjects, first sub-band (Table S9)", ""]
    for group in ("new", "seen"):
        for h in range(1, 6):
            ratio = [np.mean([float(r["deviation"]) for r in calib if (r["dataset"], r["split"], r["group"], r["harmonic"]) == (*c, group, str(h))])
                     / np.mean([float(r["variance"]) for r in calib if (r["dataset"], r["split"], r["group"], r["harmonic"]) == (*c, group, str(h))]) for c in COLUMNS]
            out.append(f"- {group} commands, harmonic {h}: ratio {min(ratio):.2f} to {max(ratio):.2f}, median {np.median(ratio):.2f}")
    temp = rows("templates")
    out += ["", "## Prior mean and average response of the test subjects, high split, first sub-band (Fig. 7)", ""]
    for nm in ("Benchmark", "BETA"):
        for fr in sorted({r["freq"] for r in temp if r["dataset"] == nm}, key=float):
            rs = [r for r in temp if (r["dataset"], r["freq"]) == (nm, fr)]
            n = max(int(r["sample"]) for r in rs) + 1
            avg = lambda k: np.array([np.mean([float(r[k]) for r in rs if int(r["sample"]) == j]) for j in range(n)])
            out.append(f"- {nm} {fr} Hz ({'new' if rs[0]['new'] == 'True' else 'seen'}): r = {np.corrcoef(avg('measured'), avg('template'))[0, 1]:.2f}")
    return out + [""]


def accepted():
    acc = rows("accepted")
    out = ["## Trials that update the prior of MLS: decisions of OAECA + BTA that agree with MLS at the session start (S7)", "",
           "Pooled over the subjects of each combination.", ""]
    for w in WINDOWS:
        share = []
        for nm, b in COLUMNS:
            rs = [r for r in acc if (r["dataset"], r["split"], r["window"]) == (nm, b, w)]
            s = lambda k: sum(int(r[k]) for r in rs)
            share.append((name((nm, b)), 100 * s("accepted") / s("trials"), 100 * s("correct") / s("accepted"), 100 * s("correct_new") / s("accepted_new")))
        out.append(f"- {w} s: accepted {min(x[1] for x in share):.0f}% to {max(x[1] for x in share):.0f}%, correct {min(x[2] for x in share):.0f}% to "
                   f"{max(x[2] for x in share):.0f}%, labels of new commands correct {min(x[3] for x in share):.0f}% to {max(x[3] for x in share):.0f}%")
        out.append("  " + "; ".join(f"{k} {a:.1f}/{c:.1f}/{n:.1f}" for k, a, c, n in share))
    return out + [""]


def prior_variance():
    out = ["## Variances of the prior, 0.5 s (Section 4.3, S7)", "",
           "m = noise / variance, the number of trials that the prior counts for; first sub-band, median over folds. The ratio is the median over "
           "folds of the median over sub-bands and harmonics with a non-zero denominator. Shared: sigma2_delta / sigma2_Delta at the seen commands; "
           "transfer: real part of rho_o; explained: |rho_o|^2 sigma2_delta / sigma2_Delta at the new commands; harmonics 1 to 5.", "",
           "| Dataset | Split | var_new / var_seen | m at harmonic 1, new | m at harmonic 1, seen | m at harmonic 5, new | m at harmonic 5, seen | shared | transfer | explained |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    variance = rows("prior_variance")
    for nm, b in COLUMNS:
        mine = [{k: float(v) for k, v in r.items() if k not in ("dataset", "split")} for r in variance if (r["dataset"], r["split"]) == (nm, b)]
        ratio = np.median([np.median([r["var_new"] / r["var_seen"] for r in mine if r["fold"] == i and r["var_seen"]]) for i in {r["fold"] for r in mine}])
        first = lambda h: [r for r in mine if r["subband"] == 1 and r["harmonic"] == h]
        m = lambda h, k: np.median([r["noise"] / r[k] if r[k] else np.inf for r in first(h)])
        per = lambda fn: " ".join(f"{np.median([fn(r) for r in first(h)]):.2f}" for h in range(1, 6))
        with np.errstate(divide="ignore", invalid="ignore"):
            out.append(f"| {nm} | {b} | {ratio:.2f} | " + " | ".join(f"{m(h, k):.1f}" for h in (1, 5) for k in ("var_new", "var_seen")) + " | "
                       + " | ".join(per(fn) for fn in (lambda r: np.float64(r["shared"]) / r["var_seen"], lambda r: r["load_real"],
                                                        lambda r: r["load_abs"] ** 2 * np.float64(r["shared"]) / r["var_new"])) + " |")
    return out + [""]


def main():
    d, demo = read("main", "baselines", "ablations"), read("demonstration")
    out = ["# Statistics quoted in the paper", "", "Two-sided Wilcoxon signed-rank tests, Holm-corrected as each heading says.", ""]
    out += section("Other methods, 0.5 s (Section 6.1, Table 3; corrected over 10 methods)", d, [("probe", m) for m in (*PUBLISHED, "pilot")])
    out += ["## Strongest published method of each combination (Section 6.1)", ""]
    for m in THREE:
        tests = at_main(d, m, [("probe", r) for r in PUBLISHED + ("pilot",)])
        best = {(nm, b): max(PUBLISHED, key=lambda r: d[m, MAIN, b, nm, r].mean()) for nm, b in COLUMNS}
        out.append(line(f"{m}, probe - strongest", {f"{name(c)} [{best[c]}]": tests["probe", best[c]][name(c)] for c in COLUMNS}))
        out.append(line(f"{m}, probe - each of the 9 published methods", {f"{name(c)} [{r}]": tests["probe", r][name(c)] for c in COLUMNS for r in PUBLISHED}))
    out += [""] + section("Cross-subject methods against FBCCA (Section 6.1; corrected over 3 methods)", d, [(m, "fbcca") for m in ("ttcca", "ottcca", "cssft")],
                          ("new_early", "new_all"))[2:]
    out += ["- new-command trials of the first 40 presentations decided as a seen command, %: " + "; ".join(
        f"{m} {min(100 * d['new_as_seen_early', MAIN, b, nm, m].mean() for nm, b in COLUMNS):.1f} to {max(100 * d['new_as_seen_early', MAIN, b, nm, m].mean() for nm, b in COLUMNS):.1f}"
        for m in ("ttcca", "ottcca", "cssft", "fbcca", "probe")), ""]
    out += section("Rest of the session after the first 40 presentations, 0.5 s (Section 6.2)", d, [("probe", "oaeca")], ("new_rest",))
    out += windows_section("Window lengths (Section 6.2, S8; corrected over 4 windows)", d,
                           [("oaeca_bta", "oaeca"), ("probe_fixed", "oaeca"), ("probe", "oaeca"), ("probe", "pilot"), ("probe", "oaeca_bta")])
    out += peaks(d)
    out += mechanism()
    out += section("Ablation, 0.5 s (Section 6.4, Table 5; corrected over 6 variants)", d,
                   [("probe", m) for m in ("oaeca", "mls", "oaeca_mls", "oaeca_bta", "probe_fixed", "probe_own")])
    out += section("Each module added to OAECA, 0.5 s (Section 6.4; corrected over 2 modules)", d, [("oaeca_mls", "oaeca"), ("oaeca_bta", "oaeca")])
    out += windows_section("BTA at all window lengths (Section 6.4, S8; corrected over 4 windows)", d, [("oaeca_bta", "oaeca")], ("new_early",))
    out += dataset_section("Learning the user (Section 6.4, S7; corrected over 6 datasets)", d,
                           [("probe", "oaeca"), ("probe", "probe_fixed"), ("probe", "probe_own"), ("probe_own", "probe_fixed"),
                            ("probe", "probe_zero_variance"), ("probe_true_labels", "probe")])
    out += windows_section("Fixed MLS and learning the user against OAECA (Section 6.4; corrected over 4 windows)", d,
                           [("probe_fixed", "oaeca"), ("probe", "oaeca")], ("new_all",))
    out += dataset_section("Designs that were not adopted, Benchmark and BETA (S7; corrected over 2 datasets)", d,
                           [(m, "probe_fixed") for m in ("probe", "probe_noise_fixed", "probe_noise")], THREE, ("Benchmark", "BETA"))
    out += dataset_section("Learning the user with each decoder (Section 6.5; corrected over 6 datasets)", d,
                           [(f"{m}_mls", f"{m}_mls_fixed") for m in ("oaeca", "oacca", "fbcca")], THREE)
    out += dataset_section("Learning the user with the UOA methods, 0.5 s (Section 6.5; corrected over 6 datasets)", d,
                           [(f"{m}_mls", f"{m}_mls_fixed") for m in UOA], THREE, windows=(MAIN,))
    out += accepted()
    out += gain_and_accuracy(d)
    out += section("MLS with other decoders, 0.5 s (Section 6.5, Table 6; corrected over 2 decoders)", d, [("oacca_mls", "oacca"), ("fbcca_mls", "fbcca")])
    out += section("PROBE and the other decoders with MLS, 0.5 s (Section 6.5; corrected over 2 decoders)", d, [("probe", "oacca_mls"), ("probe", "fbcca_mls")])
    for k, title in (("bta", "BTA"), ("mls", "MLS"), ("bta_mls", "BTA and MLS")):
        out += section(f"{title} in the UOA methods, 0.5 s (Section 6.5, S9; corrected over 3 methods)", d, [(f"{m}_{k}", m) for m in UOA])
    out += section("PROBE and the UOA methods with BTA and MLS, 0.5 s (Section 6.5; corrected over 3 methods)", d, [("probe", f"{m}_bta_mls") for m in UOA])
    out += sources(d)
    out += section("Fusion weight, 0.5 s (Section 6.6; corrected over 4 weights)", d, [(f"probe_w{w}", "oaeca") for w in (0.25, 0.5, 2, 4)])
    out += windows_section("Decreasing MLS weight (Section 6.6, S10; corrected over 4 windows)", d, [("probe_decreasing", r) for r in ("oaeca", "probe", "oaeca_bta")])
    out += section("Pseudo-extrapolated and in-band variance, 0.5 s (Section 6.3, S6; corrected over 3 scores)", d,
                   [(m, f"{m}_in_band") for m in ("probe", "mls", "oaeca_bta")])
    out += section("Parts of the MLS score at the session start, 0.5 s (Table 4, S5; corrected over 4 scores)", d,
                   [("mls", m) for m in ("template", "mls_zero_variance", "mls_zero_mean", "fbcca")], ("new_all", "seen_all"))
    out += ["## Harmonics used by the score at the session start, 0.5 s (S5; corrected over 12 combinations)", ""]
    for m in ("new_all", "seen_all"):
        for score in ("mls", "template"):
            for k in (2, 1):
                v = lambda c, q: d[m, MAIN, c[1], c[0], q]
                out.append(line(f"{m}, {score} with harmonics 1-5 - 1-{k}", {name(c): t for c, t in over_columns(lambda *c: (v(c, score), v(c, f"{score}_h{k}"))).items()}))
    out += [""] + section("True labels in the update of OAECA, 0.5 s (S14; corrected over 2 conditions)", d,
                          [("true_labels_new", "oaeca"), ("true_labels_all", "oaeca")])
    out += section("Demonstration, 0.5 s (S13; corrected over 3 comparisons)", demo,
                   [("oaeca_demo", "oaeca"), ("oaeca_bta_demo", "oaeca_demo"), ("probe_demo", "oaeca_demo")], (*THREE, "itr"))
    out += windows_section("Demonstration at all window lengths (S13; corrected over 4 windows)", demo,
                           [("oaeca_demo", "oaeca"), ("oaeca_bta_demo", "oaeca_demo"), ("probe_demo", "oaeca_demo"), ("probe_demo", "oaeca_bta_demo"),
                            ("probe_demo", "probe_demo_fixed")], (*THREE, "itr"))
    out += prior_variance()
    (ROOT / "results/statistics.md").write_text("\n".join(out) + "\n")
    print(f"results/statistics.md, {len(out)} lines")


if __name__ == "__main__":
    main()
