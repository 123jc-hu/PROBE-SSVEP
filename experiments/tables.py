"""Result tables of the paper and its supplement from results/*.csv, as LaTeX in results/tables/, named by their number.

* and + mark a corrected p < 0.05 in favor of the first method of the comparison named in each docstring, a dagger and
- one against it. Unless a docstring says otherwise, each test is corrected within its dataset and split.
"""

import json

import numpy as np

from results import COLUMNS, LABEL, MAIN, NAMES, PUBLISHED, ROOT, SPLITS, TITLE, WINDOWS, compare, read, rows

NEW_EARLY, NEW_ALL, SEEN_ALL = PANELS = (("new_early", "New commands, first 40 presentations"), ("new_all", "New commands, whole session"),
                                         ("seen_all", "Seen commands, whole session"))
ITR = (("itr", "ITR over all commands, whole session (bits/min)"), ("itr_early", "ITR over all commands, first 40 presentations (bits/min)"))
FOUR = NAMES[:4]
UOA = ("omscca", "omstrca", "otdca")


def star(test, marks=("$^{*}$", r"$^{\dagger}$")):
    diff, p = test
    return "" if p >= 0.05 else marks[0] if diff > 0 else marks[1]


def unit(measure):
    return 1 if measure.startswith("itr") else 100


def difference(test, measure):
    return f"${unit(measure) * test[0]:+.1f}${star(test)}"


def head(first, datasets=NAMES):
    return [r"\begin{tabular}{@{}l" + "r" * 2 * len(datasets) + "@{}}", r"\toprule",
            f"{first} & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{TITLE.get(nm, nm)}}}" for nm in datasets) + r" \\",
            " ".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(datasets))),
            " & " + " & ".join(["High", "Low"] * len(datasets)) + r" \\"]


def tabular(first, panels, datasets=NAMES, tail=()):
    """panels: [(title, [(row label, cells)])]; two columns per dataset."""
    lines = head(first, datasets)
    for i, (title, body) in enumerate(panels):
        lines.append(r"\midrule")
        if title:
            lines.append(rf"\multicolumn{{{1 + 2 * len(datasets)}}}{{@{{}}l}}{{\textit{{({'abcdefg'[i]}) {title}}}}} \\")
        lines += [f"{label} & " + " & ".join(cells) + r" \\" for label, cells in body]
    return "\n".join([*lines, *tail, r"\bottomrule", r"\end{tabular}"]) + "\n"


def by_column(tests):
    """tests(dataset, split) -> {row: test}; evaluated once per column."""
    return {c: tests(*c) for c in COLUMNS}


def over_columns(pairs):
    """pairs(dataset, split) -> (a, b); corrected over the twelve columns."""
    return dict(zip(COLUMNS, compare([pairs(*c) for c in COLUMNS])))


def main_table(d):
    """Table 3: PROBE against each other method, corrected over the ten comparisons."""
    methods, panels = (*PUBLISHED, "pilot", "probe"), []
    for measure, title in PANELS:
        v = lambda m, c: d[measure, MAIN, c[1], c[0], m]
        tests = by_column(lambda *c: dict(zip(methods[:-1], compare([(v("probe", c), v(m, c)) for m in methods[:-1]]))))
        best = {c: max(round(100 * v(m, c).mean(), 1) for m in methods) for c in COLUMNS}
        cell = lambda m, c: ((r"\textbf{%.1f}" if round(100 * v(m, c).mean(), 1) == best[c] else "%.1f") % (100 * v(m, c).mean())
                             + (star(tests[c][m]) if m != "probe" else ""))
        panels.append((title, [(LABEL[m], [cell(m, c) for c in COLUMNS]) for m in methods]))
    return tabular("Method", panels)


def against(d, methods, labels, reference, first, panels=PANELS, datasets=NAMES, tail=()):
    """Accuracy of all methods; marks for `reference` against each other one."""
    cols, out = [c for c in COLUMNS if c[0] in datasets], []
    for measure, title in panels:
        v = lambda m, c: d[measure, MAIN, c[1], c[0], m]
        others = [m for m in methods if m != reference]
        tests = {c: dict(zip(others, compare([(v(reference, c), v(m, c)) for m in others]))) for c in cols}
        out.append((title, [(lab, [f"{100 * v(m, c).mean():.1f}" + (star(tests[c][m]) if m != reference else "") for c in cols])
                            for m, lab in zip(methods, labels)]))
    return tabular(first, out, datasets, tail)


def parts_table(d, measure):
    """Table 4 (new commands) and Supplementary Table S6 (seen commands): the complete MLS score at the session start
    against its parts and FBCCA, corrected over the four comparisons."""
    return against(d, ("template", "mls_zero_variance", "mls_zero_mean", "fbcca", "mls"),
                   ("Prior mean as template", "MLS, zero variance", "MLS, zero mean", "FBCCA", "MLS, mean and variance"), "mls", "Score",
                   ((measure, ""),))


def ablation_table(d):
    """Table 5: PROBE against its variants."""
    methods = ("oaeca", "mls", "oaeca_mls", "oaeca_bta", "probe_fixed", "probe_own", "probe")
    return against(d, methods, [LABEL[m] for m in methods], "probe", "Variant")


def with_reference(d, spec, groups, first, panels=PANELS, datasets=NAMES, marks=("$^{*}$", r"$^{\dagger}$"), tail=()):
    """spec: [(method, label, reference or None)]; marks for a method against its reference, corrected within each group of methods."""
    cols, out, ref = [c for c in COLUMNS if c[0] in datasets], [], {m: r for m, _, r in spec}
    for measure, title in panels:
        v, tests = lambda m, c: d[measure, MAIN, c[1], c[0], m], {}
        for c in cols:
            for group in groups:
                have = [m for m in group if (measure, MAIN, c[1], c[0], m) in d]
                tests.update({(m, c): t for m, t in zip(have, compare([(v(m, c), v(ref[m], c)) for m in have]))})
        cell = lambda m, c: f"{unit(measure) * v(m, c).mean():.1f}" + (star(tests[m, c], marks) if ref[m] else "") \
            if (measure, MAIN, c[1], c[0], m) in d else "--"
        out.append((title, [(label, [cell(m, c) for c in cols]) for m, label, _ in spec]))
    return tabular(first, out, datasets, tail)


def decoder_table(d):
    """Table 6: MLS with other decoders, against the decoder alone."""
    return with_reference(d, [("fbcca", "FBCCA", None), ("fbcca_mls", "FBCCA + MLS", "fbcca"), ("oacca", "OACCA", None),
                              ("oacca_mls", "OACCA + MLS", "oacca"), ("probe", "PROBE", None)],
                          [("fbcca_mls", "oacca_mls")], "Method", marks=("$^{+}$", "$^{-}$"))


def itr_table(d):
    """Supplementary Table S3: mean and SD over subjects of the ITR, averaged over the two splits."""
    lines = [r"\begin{tabular}{@{}l" + "r" * len(NAMES) + "@{}}", r"\toprule", "Method, window & " + " & ".join(TITLE.get(nm, nm) for nm in NAMES) + r" \\"]
    for i, (measure, title) in enumerate((("itr", "Whole session"), ("itr_early", "First 40 presentations"))):
        lines += [r"\midrule", rf"\multicolumn{{{1 + len(NAMES)}}}{{@{{}}l}}{{\textit{{({'ab'[i]}) {title}}}}} \\"]
        for m in ("fbcca", "oacca", "otdca", "oaeca", "pilot", "oaeca_bta", "probe"):
            for w in WINDOWS:
                v = [(d[measure, w, "high", nm, m] + d[measure, w, "low", nm, m]) / 2 for nm in NAMES]
                lines.append(f"{LABEL[m]}, {w}~s & " + " & ".join(f"{x.mean():.1f} $\\pm$ {x.std(ddof=1):.1f}" for x in v) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}"]) + "\n"


def sd_table(d):
    """Supplementary Table S4: SD over subjects of the cells of Table 3."""
    return tabular("Method", [(title, [(LABEL[m], [f"{100 * d[measure, MAIN, b, nm, m].std(ddof=1):.1f}" for nm, b in COLUMNS])
                                       for m in (*PUBLISHED, "pilot", "probe")]) for measure, title in PANELS])


def share_table(d):
    """Supplementary Table S5: shares of subjects, new commands, first 40 presentations."""
    v = lambda m, c: d["new_early", MAIN, c[1], c[0], m]
    body = [(label, [f"{100 * np.mean(v(low, c) < v(high, c)):.0f}" for c in COLUMNS])
            for label, low, high in (("OAECA below FBCCA", "oaeca", "fbcca"), ("PROBE below FBCCA", "probe", "fbcca"),
                                     ("PROBE below OAECA", "probe", "oaeca"), ("PROBE above OAECA", "oaeca", "probe"))]
    return tabular(r"Subjects (\%)", [("", body)])


def harmonics_table(d):
    """Supplementary Table S7: MLS and the prior mean as a template with harmonics 1-5 against the first one or two at all
    commands, at the session start; corrected over the twelve columns."""
    panels = []
    for measure, title in (("new_all", "New commands"), ("seen_all", "Seen commands")):
        v = lambda m, c: d[measure, MAIN, c[1], c[0], m]
        body = []
        for score, label in (("mls", "MLS"), ("template", "Prior mean as template")):
            body.append((f"{label}, 1--5", [f"{100 * v(score, c).mean():.1f}" for c in COLUMNS]))
            for k in (2, 1):
                tests = over_columns(lambda *c: (v(score, c), v(f"{score}_h{k}", c)))
                body.append((f"{label}, {'1--2' if k == 2 else '1'}", [f"{100 * v(f'{score}_h{k}', c).mean():.1f}" + star(tests[c]) for c in COLUMNS]))
        panels.append((title, body))
    return tabular("Score, harmonics", panels)


def mean_by(table, key, value, **match):
    rs = [r for r in table if all(r[k] == str(v) for k, v in match.items())]
    return np.mean([float(r[value]) for r in rs if r[key[0]] == key[1]]) if key else np.mean([float(r[value]) for r in rs])


def phase_table():
    """Supplementary Table S8: phase deviation of the extrapolated prior, averaged over folds, and new-command accuracy of
    frozen templates; marks for the reference against each other template, corrected over the twelve columns."""
    phase, acc = rows("phase"), rows("frozen_templates")
    panels = []
    for key, title in (("extrapolated", "Extrapolated harmonic by harmonic, deviation from the reference ($^\\circ$)"),
                       ("shared_latency", "Extrapolated with one latency for all harmonics, deviation from the reference ($^\\circ$)"),
                       ("split_half", "Reference, difference between two halves of the source subjects ($^\\circ$)")):
        cell = lambda c, h: "--" if (c, h) == (("Kim2025", "high"), 5) else f"{mean_by(phase, ('harmonic', str(h)), key, dataset=c[0], split=c[1]):.0f}"
        panels.append((title, [(f"Harmonic {h}", [cell(c, h) for c in COLUMNS]) for h in range(1, 6)]))   # harmonic 5 above the pass band
    v = lambda m, c: np.array([float(r[m]) for r in acc if (r["dataset"], r["split"]) == c])
    body = [("Reference", [f"{100 * v('reference', c).mean():.1f}" for c in COLUMNS])]
    for m, label in (("harmonic_1_replaced", "Harmonic 1 replaced"), ("harmonics_2_5_replaced", "Harmonics 2--5 replaced"), ("extrapolated", "Extrapolated")):
        tests = over_columns(lambda *c: (v("reference", c), v(m, c)))
        body.append((label, [f"{100 * v(m, c).mean():.1f}" + star(tests[c]) for c in COLUMNS]))
    panels.append(("New-command accuracy of frozen templates (\\%)", body))
    return tabular("", panels)


def calibration_table():
    """Supplementary Table S9: squared deviation of the test subjects from the prior mean, less their trial noise, over the
    prior variance; first sub-band."""
    calib, panels = rows("calibration"), []
    for group, title in (("new", "New commands"), ("seen", "Seen commands")):
        ratio = lambda c, h: (mean_by(calib, ("harmonic", str(h)), "deviation", dataset=c[0], split=c[1], group=group)
                              / mean_by(calib, ("harmonic", str(h)), "variance", dataset=c[0], split=c[1], group=group))
        panels.append((title, [(f"Harmonic {h}", [f"{ratio(c, h):.2f}" for c in COLUMNS]) for h in range(1, 6)]))
    return tabular("", panels)


def variance_table(d):
    """Supplementary Table S10: variance at the new commands from pseudo-extrapolation minus in-band variance, corrected
    over the three scores."""
    methods, panels = ("probe", "mls", "oaeca_bta"), []
    for measure, title in PANELS:
        v = lambda m, c: d[measure, MAIN, c[1], c[0], m]
        tests = by_column(lambda *c: dict(zip(methods, compare([(v(m, c), v(f"{m}_in_band", c)) for m in methods]))))
        panels.append((title, [(LABEL[m], [difference(tests[c][m], measure) for c in COLUMNS]) for m in methods]))
    return tabular("Score", panels)


def by_dataset(d, measure, a, ref, names=NAMES, windows=WINDOWS):
    """Each subject averaged over the window lengths and the splits; one test per dataset, corrected over the datasets."""
    avg = lambda nm, m: np.mean([d[measure, w, b, nm, m] for w in windows for b in SPLITS], 0)
    return compare([(avg(nm, a), avg(nm, ref)) for nm in names])


def designs_table(d):
    """Supplementary Table S11: the adopted design and the two that were not, against MLS at the session start."""
    two = ("Benchmark", "BETA")
    lines = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
             r"Design & \multicolumn{2}{c}{New, first 40} & \multicolumn{2}{c}{New, whole session} & \multicolumn{2}{c}{Seen, whole session} \\",
             r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}", " & " + " & ".join(two * 3) + r" \\", r"\midrule"]
    for m, label in (("probe", "Learning the user"), ("probe_noise_fixed", "Measured noise"), ("probe_noise", "Both")):
        lines.append(f"{label} & " + " & ".join(difference(t, measure) for measure, _ in PANELS for t in by_dataset(d, measure, m, "probe_fixed", two)) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}"]) + "\n"


def learning_table(d):
    """Supplementary Table S12: effect of each part of learning the user."""
    lines = [r"\begin{tabular}{@{}l" + "r" * len(NAMES) + "@{}}", r"\toprule", "Effect of & " + " & ".join(TITLE.get(nm, nm) for nm in NAMES) + r" \\"]
    for i, (measure, title) in enumerate((*PANELS, ITR[0])):
        lines += [r"\midrule", rf"\multicolumn{{{1 + len(NAMES)}}}{{@{{}}l}}{{\textit{{({'abcd'[i]}) {title}}}}} \\"]
        for a, ref, label in (("probe", "probe_fixed", "Learning the user"), ("probe", "probe_own", "Shared deviation"),
                              ("probe", "probe_zero_variance", "Variance in the score"), ("probe_true_labels", "probe", "True labels for the update")):
            lines.append(f"{label} & " + " & ".join(difference(t, measure) for t in by_dataset(d, measure, a, ref)) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}"]) + "\n"


def over_windows(d, measure, method, reference):
    """{(dataset, split): {window: test}}, corrected over the four window lengths."""
    return {(nm, b): dict(zip(WINDOWS, compare([(d[measure, w, b, nm, method], d[measure, w, b, nm, reference]) for w in WINDOWS]))) for nm, b in COLUMNS}


def window_table(d, comparisons, first):
    """Supplementary Tables S13 and S15: differences at every window length; comparisons [(method, reference, label)]."""
    panels = []
    for measure, title in (*PANELS, *ITR):
        body = []
        for m, ref, label in comparisons:
            tests = over_windows(d, measure, m, ref)
            body += [(f"{label}, {w}~s", [difference(tests[c][w], measure) for c in COLUMNS]) for w in WINDOWS]
        panels.append((title, body))
    return tabular(first, panels)


def uoa_table(d):
    """Supplementary Table S14: the UOA methods, and the gain from BTA, MLS or both; corrected over the three methods."""
    panels = []
    for measure, title in PANELS:
        v = lambda m, c: d[measure, MAIN, c[1], c[0], m]
        tests = {(k, c): dict(zip(UOA, compare([(v(f"{m}_{k}", c), v(m, c)) for m in UOA]))) for k in ("bta", "mls", "bta_mls") for c in COLUMNS}
        body = []
        for m in UOA:
            body.append((LABEL[m], [f"{100 * v(m, c).mean():.1f}" for c in COLUMNS]))
            body += [(rf"\quad with {name}", [difference(tests[k, c][m], measure) for c in COLUMNS])
                     for k, name in (("bta", "BTA"), ("mls", "MLS"), ("bta_mls", "BTA and MLS"))]
        panels.append((title, body))
    return tabular("Method", panels)


def sensitivity_table(d):
    """Supplementary Table S16: number of source subjects and fusion weight, against OAECA."""
    k, w = [f"probe_k{i}" for i in (5, 10, 20)], [f"probe_w{i}" for i in (0.25, 0.5, 2, 4)]
    return with_reference(d, [("oaeca", "OAECA", None), ("probe", "PROBE", None)] + [(m, f"{m[7:]} source subjects", "oaeca") for m in k]
                          + [(m, rf"$\omega={m[7:]}$", "oaeca") for m in w], [k, w], "Method")


def cost_table():
    """Supplementary Table S17, from results/timing.json."""
    t = json.loads((ROOT / "results/timing.json").read_text())
    lines = [r"\begin{tabular}{@{}lrr@{}}", r"\toprule", r"Method & Per decision (ms) & Offline, per fold (s) \\", r"\midrule"]
    for m in sorted(t["per_decision_ms"], key=t["per_decision_ms"].get):
        offline = f"{t['offline_s'][m]:.2f}" if m in t["offline_s"] else "--"
        lines.append(f"{LABEL[m]} & {t['per_decision_ms'][m]:.2f} & {offline} \\\\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}"]) + "\n"


def demonstration_table(demo):
    """Supplementary Table S18: each row against the one named in its third entry."""
    spec = [("oaeca", "OAECA", None), ("oaeca_demo", "OAECA + demonstration", "oaeca"),
            ("oaeca_bta_demo", "OAECA + BTA + demonstration", "oaeca_demo"), ("probe_demo", "PROBE + demonstration", "oaeca_demo")]
    return with_reference(demo, spec, [("oaeca_demo", "oaeca_bta_demo", "probe_demo")], "Method",
                          (NEW_ALL, NEW_EARLY, SEEN_ALL, ("itr", "ITR over all commands (bits/min)")))


def demonstration_gain_table(demo):
    """Supplementary Table S19: gain of OAECA from the demonstration by window length and by amount of data."""
    panels = []
    for measure, title in (NEW_ALL, SEEN_ALL, ("itr", "ITR over all commands (bits/min)")):
        tests = over_windows(demo, measure, "oaeca_demo", "oaeca")
        panels.append((f"{title}, by window length", [(f"{w}~s", [difference(tests[c][w], measure) for c in COLUMNS]) for w in WINDOWS]))
    amounts, tests = (("oaeca_demo_0.5s", "0.5~s"), ("oaeca_demo_1s", "1~s"), ("oaeca_demo", "2~s"), ("oaeca_demo_4s", "4~s")), {}
    for nm, b in COLUMNS:
        v = lambda m: demo.get(("new_all", MAIN, b, nm, m))
        have = [m for m, _ in amounts if v(m) is not None]
        tests[nm, b] = dict(zip(have, compare([(v(m), v("oaeca")) for m in have])))
    panels.append(("New commands, whole session, by amount of demonstration data, 0.5-s window",
                   [(label, [difference(tests[c][m], "new_all") if m in tests[c] else "--" for c in COLUMNS]) for m, label in amounts]))
    return tabular("Window or amount", panels)


def true_label_table(d):
    """Supplementary Table S20: OAECA that updates with true labels, against OAECA."""
    correct = [f"{100 * d['new_all', MAIN, b, nm, 'labels_oaeca'].mean():.1f}" for nm, b in COLUMNS if nm in FOUR]
    return with_reference(d, [("oaeca", "OAECA, pseudo-labels", None), ("true_labels_new", "True labels, new-command trials", "oaeca"),
                              ("true_labels_all", "True labels, all trials", "oaeca")], [("true_labels_new", "true_labels_all")],
                          "Labels used for the update", datasets=FOUR,
                          tail=(r"\midrule", "Correct pseudo-labels, new commands & " + " & ".join(correct) + r" \\"))


if __name__ == "__main__":
    d, demo = read("main", "baselines", "ablations"), read("demonstration")
    tables = dict(table3_main=main_table(d), table4_mls_parts=parts_table(d, "new_all"), table5_ablation=ablation_table(d),
                  table6_decoders=decoder_table(d), s3_itr=itr_table(d), s4_sd=sd_table(d), s5_subjects=share_table(d),
                  s6_mls_parts_seen=parts_table(d, "seen_all"), s7_harmonics=harmonics_table(d), s8_phase=phase_table(),
                  s9_calibration=calibration_table(), s10_variance=variance_table(d), s11_designs=designs_table(d), s12_learning=learning_table(d),
                  s13_windows=window_table(d, [("oaeca_bta", "oaeca", "OAECA + BTA"), ("probe", "oaeca", "PROBE")], "Method, window"),
                  s14_uoa=uoa_table(d), s15_decreasing_weight=window_table(d, [("probe_decreasing", "oaeca", "OAECA"), ("probe_decreasing", "probe", "Equal weights")],
                                                                           "Reference, window"),
                  s16_sensitivity=sensitivity_table(d), s17_cost=cost_table(), s18_demonstration=demonstration_table(demo),
                  s19_demonstration_gain=demonstration_gain_table(demo), s20_true_labels=true_label_table(d))
    out = ROOT / "results/tables"
    out.mkdir(parents=True, exist_ok=True)
    for name, text in tables.items():
        (out / f"{name}.tex").write_text(text)
    print(f"{len(tables)} tables in {out}")
