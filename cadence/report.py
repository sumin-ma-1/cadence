"""LaTeX tables, macros and figures for the paper."""
from __future__ import annotations

import json
import os

CAT_LABEL = {"abs": "Absolute", "relday": "Rel. day", "week": "Week+WD", "bare": "Bare WD",
             "month": "Month-rel.", "time": "Clock", "range": "Range", "multiday": "Multi-day",
             "recur": "Recurrence", "remind": "Reminder", "underspec": "Underspec.", "conflict": "Contradictory"}
CAT_ORDER = list(CAT_LABEL)

BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#191919", "#666666"

MAIN = ["SP", "SPT", "SPSC", "SPSCV", "LF", "CADENCE"]
ABL = ["CADENCEKone", "CADENCEKthree", "CADENCE", "CADENCENOV", "CADENCESTR", "LF", "LFNA"]


def pct(x):
    return "--" if x != x else f"{100 * x:.1f}"


def _best(vals, low=False):
    v = [x for x in vals if x == x]
    return (min(v) if low else max(v)) if v else None


def _row(cells, best_flags):
    return " & ".join(f"\\textbf{{{c}}}" if b else c for c, b in zip(cells, best_flags)) + r" \\"


def main_table(results, mock=False):
    lines = [r"\begin{tabular}{@{}l c c c c c c c c@{}}", r"\toprule",
             r"Method & Calls & EM$\uparrow$ & Date & Time & Rec. & Rem. & Unsafe$\downarrow$ & Cons.$\uparrow$ \\"]
    for model, res in results:
        m = res["methods"]
        names = [n for n in MAIN if n in m]
        lines += [r"\midrule", rf"\multicolumn{{9}}{{@{{}}l}}{{\textit{{{model}}}}} \\"]
        cols = {
            "em": [m[n]["em"] for n in names],
            "date": [m[n]["fields"]["date"] for n in names],
            "time": [m[n]["fields"]["time"] for n in names],
            "rec": [m[n]["fields"]["recurrence"] for n in names],
            "rem": [m[n]["fields"]["reminder"] for n in names],
            "hall": [m[n]["hallucinated_date"] for n in names],
            "cons": [m[n]["anchor_consistency"] for n in names],
        }
        best = {k: _best(v, low=(k == "hall")) for k, v in cols.items()}
        for i, n in enumerate(names):
            label = m[n]["label"]
            cells = [label, str(m[n]["llm_calls"])] + [pct(cols[k][i]) for k in cols]
            flags = [False, False] + [cols[k][i] == best[k] for k in cols]
            lines.append(_row(cells, flags))
    lines += [r"\bottomrule", r"\end{tabular}"]
    return _wrap(lines, mock)


def risk_table(results, mock=False):
    lines = [r"\begin{tabular}{@{}l c c c c c c@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{$\varepsilon=5\%$} & \multicolumn{3}{c}{$\varepsilon=10\%$} \\",
             r"\cmidrule(lr){3-4}\cmidrule(l){5-7}",
             r"Method & AURC$\downarrow$ & Cov. & Valid & Cov. & Risk & Valid \\"]
    for model, res in results:
        m = res["methods"]
        lines += [r"\midrule", rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{model}}}}} \\"]
        names = ["SP", "SPSC", "SPSCV", "CADENCE"]
        a = [m[n]["aurc"] for n in names]
        c5 = [m[n]["sgr"]["0.05"]["coverage"] for n in names]
        c10 = [m[n]["sgr"]["0.1"]["coverage"] for n in names]
        ba, b5, b10 = _best(a, True), _best(c5), _best(c10)
        for i, n in enumerate(names):
            g5, g10 = m[n]["sgr"]["0.05"], m[n]["sgr"]["0.1"]
            cells = [m[n]["label"], pct(a[i]), pct(c5[i]), pct(g5["valid_rate"]),
                     pct(c10[i]), pct(g10["risk"]), pct(g10["valid_rate"])]
            flags = [False, a[i] == ba, c5[i] == b5, False, c10[i] == b10, False, False]
            lines.append(_row(cells, flags))
    lines += [r"\bottomrule", r"\end{tabular}"]
    return _wrap(lines, mock)


def main_table_wide(results, mock=False):
    """Paper table: methods as rows, models side by side (EM, anchor consistency, unsafe commits,
    AURC, certified coverage at eps=10%)."""
    nm = len(results)
    spec = "@{}l c " + " ".join(["c c c c c"] * nm) + "@{}"
    head1 = " & " + " & ".join(rf"\multicolumn{{5}}{{c}}{{\texttt{{{mname}}}}}" for mname, _ in results) + r" \\"
    rules = "".join(rf"\cmidrule(lr){{{3 + 5 * i}-{7 + 5 * i}}}" for i in range(nm))
    head2 = "Method & Calls & " + " & ".join(
        [r"EM$\uparrow$ & Cons.$\uparrow$ & Unsafe$\downarrow$ & AURC$\downarrow$ & Cov.$\uparrow$"] * nm) + r" \\"
    lines = [rf"\begin{{tabular}}{{{spec}}}", r"\toprule", head1, rules, head2, r"\midrule"]
    names = [n for n in MAIN if any(n in r["methods"] for _, r in results)]
    keys = [("em", False), ("cons", False), ("unsafe", True), ("aurc", True), ("cov", False)]

    def val(v, k):
        if v is None:   # optional baseline not run for this model yet
            return float("nan")
        return {"em": v["em"], "cons": v["anchor_consistency"], "unsafe": v["hallucinated_date"],
                "aurc": v["aurc"], "cov": v["sgr"]["0.1"]["coverage"]}[k]
    best = {}
    for mi, (_, r) in enumerate(results):
        for k, low in keys:
            best[mi, k] = _best([val(r["methods"].get(n), k) for n in names], low)
    for n in names:
        m0 = next(r["methods"][n] for _, r in results if n in r["methods"])
        cells, flags = [m0["label"], str(m0["llm_calls"])], [False, False]
        for mi, (_, r) in enumerate(results):
            for k, _ in keys:
                x = val(r["methods"].get(n), k)
                cells.append(pct(x))
                flags.append(x == best[mi, k])
        lines.append(_row(cells, flags))
    lines += [r"\bottomrule", r"\end{tabular}"]
    return _wrap(lines, mock)


def risk_table_compact(results, mock=False):
    """Paper table: certified policy of CADENCE per model."""
    lines = [r"\begin{tabular}{@{}l c c c c c c c@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{$\varepsilon=5\%$} & \multicolumn{4}{c}{$\varepsilon=10\%$} \\",
             r"\cmidrule(lr){2-4}\cmidrule(l){5-8}",
             r"Model & Cov. & Risk & Valid & Cov. & Risk & Valid & Splits \\", r"\midrule"]
    for mname, r in results:
        g5, g10 = r["methods"]["CADENCE"]["sgr"]["0.05"], r["methods"]["CADENCE"]["sgr"]["0.1"]
        lines.append(" & ".join([rf"\texttt{{{mname}}}", pct(g5["coverage"]), pct(g5["risk"]), pct(g5["valid_rate"]),
                                 pct(g10["coverage"]), pct(g10["risk"]), pct(g10["valid_rate"]),
                                 pct(g10["commit_splits"])]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return _wrap(lines, mock)


def ablation_table(results, mock=False):
    lines = [r"\begin{tabular}{@{}l c c c c c@{}}", r"\toprule",
             r"Variant & Calls & EM$\uparrow$ & Cons.$\uparrow$ & AURC$\downarrow$ & Cov@10\% \\"]
    for model, res in results[:1]:  # ablation for the primary (deployed) model only
        m = res["methods"]
        names = [n for n in ABL if n in m]
        lines += [r"\midrule", rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{{model}}}}} \\"]
        for n in names:
            calls = "1/utt." if n == "LFNA" else str(m[n]["llm_calls"])
            lines.append(" & ".join([m[n]["label"], calls, pct(m[n]["em"]), pct(m[n]["anchor_consistency"]),
                                     pct(m[n]["aurc"]), pct(m[n]["sgr"]["0.1"]["coverage"])]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return _wrap(lines, mock)


def error_table(results, mock=False):
    from .evaluate import ERR_TYPES
    model, res = results[0]
    m = res["methods"]
    names = ["SP", "SPSC", "CADENCE"]
    errs = {n: m[n]["errors"] for n in names}
    rows = [t for t in ERR_TYPES if any(errs[n].get(t, 0) for n in names)]
    lines = [r"\begin{tabular}{@{}l r r r@{}}", r"\toprule",
             r"Error type & Single & SC (abs.) & \method{} \\", r"\midrule"]
    for t in rows:
        lines.append(f"{t} & " + " & ".join(str(errs[n].get(t, 0)) for n in names) + r" \\")
    lines += [r"\midrule", "Total & " + " & ".join(str(sum(errs[n].values())) for n in names) + r" \\",
              r"\bottomrule", r"\end{tabular}"]
    return _wrap(lines, mock)


ANCHOR_LABEL = {"2026-12-11": "Fri.\\ 2026-12-11", "2026-12-30": "Wed.\\ 2026-12-30 (year end)",
                "2027-01-31": "Sun.\\ 2027-01-31 (month end)", "2027-02-26": "Fri.\\ 2027-02-26 (Feb.)"}


def anchor_table(results, mock=False):
    model, res = results[0]
    m = res["methods"]
    names = ["SP", "SPSC", "LF", "CADENCE"]
    anchors = list(m["SP"]["per_anchor"])
    lines = [r"\begin{tabular}{@{}l c c c c@{}}", r"\toprule",
             r"Anchor & Single & SC (abs.) & LF & \method{} \\", r"\midrule"]
    for a in anchors:
        vals = [m[n]["per_anchor"][a] for n in names]
        b = max(vals)
        lines.append(_row([ANCHOR_LABEL.get(a, a)] + [pct(v) for v in vals],
                          [False] + [v == b for v in vals]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    return _wrap(lines, mock)


GLOSS = {
    "6월 5일까지 변압기 절연 점검": "Transformer insulation check by June 5",
    "내일까지 예방정비 작업": "PM work by tomorrow",
    "다음 주 화요일까지 안전교육 이수": "Complete safety training by Tue. next week",
    "수요일까지 변압기 절연 점검": "Transformer insulation check by Wednesday",
    "다음 달 첫째 주 목요일까지 변압기 절연 점검": "Transformer insulation check by the first Thursday of next month",
    "다음 주 화요일 14시에 현장 출장": "Site visit Tue. next week at 14:00",
    "11월 5일 오후 5시부터 7시까지 고객사 미팅": "Customer meeting Nov. 5, 5--7 p.m.",
    "다음 주 월요일부터 목요일까지 배터리 팩 시험": "Battery-pack test Mon.--Thu. next week",
    "매주 화, 목요일 14시 생산회의 8회": "Production meeting every Tue./Thu. 14:00, 8 times",
    "4월 15일 오전 10시 반에 PLC 펌웨어 업데이트, 알림은 필요 없어": "PLC firmware update Apr. 15, 10:30 a.m.; no reminder",
    "조만간 고객사 미팅 하자": "Let's meet the customer soon",
    "12월 18일 수요일까지 배터리 팩 시험": "Battery-pack test by Wed., Dec. 18 (never a Wed. in 2026--28)",
}


def bench_table(items):
    from collections import Counter, OrderedDict
    n = Counter(it["category"] for it in items)
    nu = {c: len({it["uid"] for it in items if it["category"] == c}) for c in n}
    ex = OrderedDict()
    for it in items:
        ex.setdefault(it["category"], it["text"])
    lines = [r"\begin{tabular}{@{}l r r p{4.1cm}@{}}", r"\toprule", r"Category & Utt. & Req. & Example \\", r"\midrule"]
    for c in CAT_ORDER:
        if c in n:
            t = ex[c].replace("%", r"\%")
            # the paper shows English translations only (caption: examples translated from Korean)
            gl = GLOSS.get(ex[c])
            cell = gl if gl else f"\\ko{{{t}}}"
            lines.append(f"{CAT_LABEL[c]} & {nu[c]} & {n[c]} & {cell} \\\\")
    lines += [r"\midrule", f"Total & {sum(nu.values())} & {sum(n.values())} & \\\\", r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def _wrap(lines, mock):
    if mock:
        # outer one-column tabular keeps the note inside one box (safe in \resizebox)
        lines = [r"% MOCK MODEL OUTPUT - NOT REAL RESULTS", r"\begin{tabular}{@{}c@{}}"] + lines + \
                [r"\\[-2pt]{\color{red}\scriptsize MOCK -- not real results}", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def macros(results, n_items, n_utt, n_anchor, mock=False):
    model, res = results[0]
    m = res["methods"]
    out = [f"% generated by run.py evaluate{' (MOCK)' if mock else ''}",
           rf"\newcommand{{\rModel}}{{{model}}}",
           rf"\newcommand{{\rModels}}{{{', '.join(x for x, _ in results)}}}",
           rf"\newcommand{{\rNitems}}{{{n_items}}}", rf"\newcommand{{\rNutt}}{{{n_utt}}}",
           rf"\newcommand{{\rNanchor}}{{{n_anchor}}}", rf"\newcommand{{\rK}}{{{res['k']}}}"]
    out.append(rf"\newcommand{{\rNconflict}}{{{N_CONFLICT[0]}}}")
    for n, v in m.items():
        out += [rf"\newcommand{{\r{n}EM}}{{{pct(v['em'])}}}",
                rf"\newcommand{{\r{n}Cons}}{{{pct(v['anchor_consistency'])}}}",
                rf"\newcommand{{\r{n}Hall}}{{{pct(v['hallucinated_date'])}}}",
                rf"\newcommand{{\r{n}AURC}}{{{pct(v['aurc'])}}}",
                rf"\newcommand{{\r{n}Cov}}{{{pct(v['sgr']['0.05']['coverage'])}}}",
                rf"\newcommand{{\r{n}Risk}}{{{pct(v['sgr']['0.05']['risk'])}}}",
                rf"\newcommand{{\r{n}Date}}{{{pct(v['fields']['date'])}}}",
                rf"\newcommand{{\r{n}CovTwo}}{{{pct(v['sgr']['0.02']['coverage'])}}}",
                rf"\newcommand{{\r{n}CovTen}}{{{pct(v['sgr']['0.1']['coverage'])}}}",
                rf"\newcommand{{\r{n}RiskTen}}{{{pct(v['sgr']['0.1']['risk'])}}}",
                rf"\newcommand{{\r{n}Over}}{{{pct(v['over_ask'])}}}",
                rf"\newcommand{{\r{n}UnsafeConf}}{{{pct(v['unsafe_conflict'])}}}",
                rf"\newcommand{{\r{n}UnsafeVague}}{{{pct(v['unsafe_underspec'])}}}",
                rf"\newcommand{{\r{n}Valid}}{{{pct(v['sgr']['0.05']['valid_rate'])}}}",
                rf"\newcommand{{\r{n}ValidTen}}{{{pct(v['sgr']['0.1']['valid_rate'])}}}",
                rf"\newcommand{{\r{n}RiskPninety}}{{{pct(v['sgr']['0.05']['risk_p90'])}}}",
                rf"\newcommand{{\r{n}Ncommit}}{{{v['sgr']['0.05']['n_commit']:.0f}}}"]
    pa_sp, pa_c = m["SP"]["per_anchor"], m["CADENCE"]["per_anchor"]
    worst_a = min(pa_sp, key=pa_sp.get)
    out += [rf"\newcommand{{\rSPWorstAnchor}}{{{worst_a}}}", rf"\newcommand{{\rSPWorstAnchorEM}}{{{pct(pa_sp[worst_a])}}}",
            rf"\newcommand{{\rSPAnchorMax}}{{{pct(max(pa_sp.values()))}}}",
            rf"\newcommand{{\rCADENCEAnchorMin}}{{{pct(min(pa_c.values()))}}}",
            rf"\newcommand{{\rCADENCEAnchorMax}}{{{pct(max(pa_c.values()))}}}",
            rf"\newcommand{{\rGainLF}}{{{_d(m['CADENCE']['em'], m['LF']['em'])}}}",
            rf"\newcommand{{\rGainGround}}{{{_d(m['LF']['em'], m['SP']['em'])}}}"]
    out += [rf"\newcommand{{\rGainSP}}{{{_d(m['CADENCE']['em'], m['SP']['em'])}}}",
            rf"\newcommand{{\rGainSPSC}}{{{_d(m['CADENCE']['em'], m['SPSC']['em'])}}}"]
    # worst category for the single prompt and its CADENCE counterpart
    pc_sp, pc_c = m["SP"]["per_category"], m["CADENCE"]["per_category"]
    worst = min(pc_sp, key=pc_sp.get)
    out += [rf"\newcommand{{\rWorstCat}}{{{CAT_LABEL[worst]}}}",
            rf"\newcommand{{\rWorstSP}}{{{pct(pc_sp[worst])}}}",
            rf"\newcommand{{\rWorstCADENCE}}{{{pct(pc_c[worst])}}}"]
    lo, hi = m["CADENCE"]["em_ci"]
    lo2, hi2 = m["SP"]["em_ci"]
    out += [rf"\newcommand{{\rCADENCECI}}{{[{pct(lo)}, {pct(hi)}]}}", rf"\newcommand{{\rSPCI}}{{[{pct(lo2)}, {pct(hi2)}]}}"]
    def fmt_p(p):
        return r"<10^{-4}" if p < 1e-4 else f"={p:.3f}" if p >= 0.001 else f"={p:.1e}"
    for b in ("SP", "SPSC", "SPSCV", "LF"):
        p, nb, nc = res["tests"][f"CADENCE_vs_{b}"]
        out += [rf"\newcommand{{\rP{b}}}{{p{fmt_p(p)}}}", rf"\newcommand{{\rWin{b}}}{{{nb}}}",
                rf"\newcommand{{\rLoss{b}}}{{{nc}}}"]
    for mode, tag in (("abs", "Abs"), ("dsl", "Dsl")):
        u = res.get(f"tokens_{mode}") or {"prompt": 0, "completion": 0, "latency_s": 0}
        out += [rf"\newcommand{{\rPtok{tag}}}{{{u['prompt']:.0f}}}", rf"\newcommand{{\rCtok{tag}}}{{{u['completion']:.0f}}}",
                rf"\newcommand{{\rLat{tag}}}{{{u['latency_s']:.2f}}}"]
    e_sp, e_c = m["SP"]["errors"], m["CADENCE"]["errors"]
    top = max(e_sp, key=e_sp.get) if e_sp else "none"
    out += [rf"\newcommand{{\rTopErr}}{{{top.lower()}}}", rf"\newcommand{{\rTopErrSP}}{{{e_sp.get(top, 0)}}}",
            rf"\newcommand{{\rTopErrCADENCE}}{{{e_c.get(top, 0)}}}"]
    if mock:
        out.append(r"\newcommand{\rMock}{\textcolor{red}{[MOCK RESULTS]}}")
    else:
        out.append(r"\newcommand{\rMock}{}")
    for idx, (mname, r) in enumerate(results[:4]):
        out += _extra_macros(["", "Two", "Three", "Four"][idx], r)
    # macros for the additional models (prefix Two, Three, Four) and cross-model ranges
    for idx, (mname, r) in enumerate(results[1:4]):
        pre = ["Two", "Three", "Four"][idx]
        out.append(rf"\newcommand{{\rModel{pre}}}{{{mname}}}")
        for n, v in r["methods"].items():
            out += [rf"\newcommand{{\r{pre}{n}EM}}{{{pct(v['em'])}}}",
                    rf"\newcommand{{\r{pre}{n}Cons}}{{{pct(v['anchor_consistency'])}}}",
                    rf"\newcommand{{\r{pre}{n}AURC}}{{{pct(v['aurc'])}}}",
                    rf"\newcommand{{\r{pre}{n}UnsafeConf}}{{{pct(v['unsafe_conflict'])}}}",
                    rf"\newcommand{{\r{pre}{n}Cov}}{{{pct(v['sgr']['0.05']['coverage'])}}}",
                    rf"\newcommand{{\r{pre}{n}Risk}}{{{pct(v['sgr']['0.05']['risk'])}}}",
                    rf"\newcommand{{\r{pre}{n}Valid}}{{{pct(v['sgr']['0.05']['valid_rate'])}}}",
                    rf"\newcommand{{\r{pre}{n}CovTen}}{{{pct(v['sgr']['0.1']['coverage'])}}}",
                    rf"\newcommand{{\r{pre}{n}RiskTen}}{{{pct(v['sgr']['0.1']['risk'])}}}",
                    rf"\newcommand{{\r{pre}{n}ValidTen}}{{{pct(v['sgr']['0.1']['valid_rate'])}}}"]
    gains = [round(100 * r["methods"]["CADENCE"]["em"], 1) - round(100 * r["methods"]["SP"]["em"], 1) for _, r in results]
    uc_sp = [r["methods"]["SP"]["unsafe_conflict"] for _, r in results]
    uc_cd = [r["methods"]["CADENCE"]["unsafe_conflict"] for _, r in results]
    clean = lambda v: [x for x in v if x == x] or [float("nan")]
    out += [rf"\newcommand{{\rGainMin}}{{{min(gains):.1f}}}", rf"\newcommand{{\rGainMax}}{{{max(gains):.1f}}}",
            rf"\newcommand{{\rUnsafeConfSPMin}}{{{pct(min(clean(uc_sp)))}}}",
            rf"\newcommand{{\rUnsafeConfSPMax}}{{{pct(max(clean(uc_sp)))}}}",
            rf"\newcommand{{\rUnsafeConfCADMax}}{{{pct(max(clean(uc_cd)))}}}",
            rf"\newcommand{{\rNmodels}}{{{len(results)}}}"]
    return "\n".join(out) + "\n"


def _d(a, b):
    """Difference of two rates as printed in the tables (rounded first), e.g. '+4.9'."""
    return f"{round(100 * a, 1) - round(100 * b, 1):+.1f}"


def _extra_macros(pre, r):
    m = r["methods"]
    out = []
    for b, (d, lo, hi, p) in r.get("diff", {}).items():
        out += [rf"\newcommand{{\r{pre}Diff{b}}}{{{_d(m['CADENCE']['em'], m[b]['em'])}}}",
                rf"\newcommand{{\r{pre}Diff{b}CI}}{{[{100 * lo:+.1f}, {100 * hi:+.1f}]}}"]
    for n, v in m.items():
        pb = v.get("per_batch", {})
        out += [rf"\newcommand{{\r{pre}{n}BatchOne}}{{{pct(pb.get('b1', float('nan')))}}}",
                rf"\newcommand{{\r{pre}{n}BatchTwo}}{{{pct(pb.get('b2', float('nan')))}}}",
                rf"\newcommand{{\r{pre}{n}CommitTen}}{{{pct(v['sgr']['0.1']['commit_splits'])}}}",
                rf"\newcommand{{\r{pre}{n}CovGivenTen}}{{{pct(v['sgr']['0.1']['cov_given_commit'])}}}",
                rf"\newcommand{{\r{pre}{n}AnchorFri}}{{{pct(v['per_anchor'].get('2026-12-11', float('nan')))}}}"]
        if pre:  # the primary model already defines these
            out += [rf"\newcommand{{\r{pre}{n}Date}}{{{pct(v['fields']['date'])}}}",
                    rf"\newcommand{{\r{pre}{n}Over}}{{{pct(v['over_ask'])}}}"]
    cd = r.get("cons_diag", {"lost": 0, "via_abstention": 0, "via_wrong_entry": 0})
    out += [rf"\newcommand{{\r{pre}ConsLost}}{{{cd['lost']}}}",
            rf"\newcommand{{\r{pre}ConsLostAbst}}{{{cd['via_abstention']}}}",
            rf"\newcommand{{\r{pre}ConsLostWrong}}{{{cd['via_wrong_entry']}}}"]
    if "CADENCENOV" in m and "LF" in m:
        out += [rf"\newcommand{{\r{pre}GainVerifier}}{{{_d(m['CADENCE']['em'], m['CADENCENOV']['em'])}}}",
                rf"\newcommand{{\r{pre}GainVoting}}{{{_d(m['CADENCENOV']['em'], m['LF']['em'])}}}"]
    for n, c in r.get("cost", {}).items():
        out += [rf"\newcommand{{\r{pre}Cost{n}Lat}}{{{c['lat_median']:.1f}}}",
                rf"\newcommand{{\r{pre}Cost{n}LatP}}{{{c['lat_p95']:.1f}}}",
                rf"\newcommand{{\r{pre}Cost{n}Tok}}{{{c['tokens']:,.0f}}}"]
    return out


def figures(res, outdir, mock=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.edgecolor": "#bbbbbb",
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    m = res["methods"]

    # risk-coverage
    fig, ax = plt.subplots(figsize=(3.4, 1.8))
    series = [("SPSC", "Self-consistency (abs.)", ORANGE, "o"),
              ("SPSCV", "Self-consistency + verifiers", AQUA, "s"),
              ("CADENCE", "CADENCE (ours)", BLUE, "D")]
    for key, lab, col, mk in series:
        pts = sorted(m[key]["rc"])
        if not pts:
            continue
        xs = [100 * p[0] for p in pts]
        ys = [100 * p[1] for p in pts]
        ax.plot(xs, ys, color=col, lw=1.6, marker=mk, ms=3.5, label=lab, zorder=3)
    if m["SP"]["rc"]:
        c, r, _ = m["SP"]["rc"][0]
        ax.scatter([100 * c], [100 * r], color=GRAY, marker="X", s=28, zorder=4, label="Single prompt")
    if "SPT" in m and m["SPT"]["rc"]:
        c, r, _ = m["SPT"]["rc"][0]
        ax.scatter([100 * c], [100 * r], color=INK, marker="P", s=28, zorder=4, label="Single prompt + reasoning")
    ax.axhline(5, color="#b0b0b0", lw=0.8, ls="--", zorder=1)
    ax.text(1, 5.4, r"$\varepsilon=5\%$", color=INK2, fontsize=6.5)
    ax.set_xlabel("Coverage (% of requests committed)")
    ax.set_ylabel("Selective risk (% wrong)")
    ax.set_xlim(0, 100)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#eeeeee", lw=0.6)
    ax.legend(frameon=False, fontsize=6.3, loc="upper left")
    if mock:
        ax.text(50, ax.get_ylim()[1] * 0.5, "MOCK - NOT REAL", color="red", alpha=0.35, fontsize=14,
                ha="center", rotation=20)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(outdir, "fig_risk_coverage.pdf"))
    plt.close(fig)

    # per-category
    cats = [c for c in CAT_ORDER if c in m["SP"]["per_category"]]
    fig, ax = plt.subplots(figsize=(3.4, 1.65))
    w = 0.38
    xs = range(len(cats))
    sp = [100 * m["SP"]["per_category"][c] for c in cats]
    ca = [100 * m["CADENCE"]["per_category"][c] for c in cats]
    ax.bar([x - w / 2 - 0.01 for x in xs], sp, w, color=ORANGE, label="Single prompt", zorder=3)
    ax.bar([x + w / 2 + 0.01 for x in xs], ca, w, color=BLUE, label="CADENCE (ours)", zorder=3)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([CAT_LABEL[c] for c in cats], rotation=35, ha="right", fontsize=6.3)
    ax.set_ylabel("Exact match (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", color="#eeeeee", lw=0.6, zorder=0)
    ax.legend(frameon=False, fontsize=6.3, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0))
    if mock:
        ax.text(len(cats) / 2, 50, "MOCK - NOT REAL", color="red", alpha=0.35, fontsize=14, ha="center", rotation=15)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(outdir, "fig_per_category.pdf"))
    plt.close(fig)


N_CONFLICT = [0]


def write_all(results, outdir, n_items, n_utt, n_anchor, mock=False, items=None):
    os.makedirs(outdir, exist_ok=True)
    if items:
        N_CONFLICT[0] = len({it["uid"] for it in items if it["category"] == "conflict"})
    if items:
        with open(os.path.join(outdir, "tab_bench.tex"), "w", encoding="utf-8") as f:
            f.write(bench_table(items))
    with open(os.path.join(outdir, "tab_main.tex"), "w", encoding="utf-8") as f:
        f.write(main_table_wide(results, mock))
    with open(os.path.join(outdir, "tab_risk.tex"), "w", encoding="utf-8") as f:
        f.write(risk_table_compact(results, mock))
    # per-model long versions with field accuracies, for the repository / arXiv appendix
    with open(os.path.join(outdir, "tab_main_full.tex"), "w", encoding="utf-8") as f:
        f.write(main_table(results, mock))
    with open(os.path.join(outdir, "tab_risk_full.tex"), "w", encoding="utf-8") as f:
        f.write(risk_table(results, mock))
    with open(os.path.join(outdir, "tab_ablation.tex"), "w", encoding="utf-8") as f:
        f.write(ablation_table(results, mock))
    with open(os.path.join(outdir, "tab_errors.tex"), "w", encoding="utf-8") as f:
        f.write(error_table(results, mock))
    with open(os.path.join(outdir, "tab_anchor.tex"), "w", encoding="utf-8") as f:
        f.write(anchor_table(results, mock))
    with open(os.path.join(outdir, "macros.tex"), "w", encoding="utf-8") as f:
        f.write(macros(results, n_items, n_utt, n_anchor, mock))
    figures(results[0][1], outdir, mock)
    slim = [(mname, {k: v for k, v in r.items()}) for mname, r in results]
    with open(os.path.join(outdir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(slim, f, indent=1, default=str)
