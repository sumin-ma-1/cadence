"""External validation on BIG-bench Date Understanding (Srivastava et al., 2023).

369 human-written questions ("Yesterday was April 30, 2021. What is the date
one week from today in MM/DD/YYYY?"). The absolute-date baseline answers the
date directly; the logical-form variant writes two programs, `today` (built
from absolute dates) and `answer` (relative to today), which the interpreter
evaluates. The data are downloaded from the BIG-bench GitHub repository
(Apache-2.0) and are not redistributed here.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import random
import re
import urllib.request
from collections import Counter

from . import dsl
from . import evaluate as E

URL = ("https://raw.githubusercontent.com/google/BIG-bench/main/bigbench/benchmark_tasks/"
       "date_understanding/task.json")

# ------------------------------------------------------------------ oracle programs (one per context)
ORACLE_TODAY = [
    "ADD(DATE(2021,4,30),1,D)", "ADD(DATE(2021,6,1),-2,D)", "ADD(DATE(2019,11,12),-1,D)", "DATE(1997,8,3)",
    "DATE(1909,9,9)", "DATE(1969,4,19)", "ADD(DATE(2000,2,END),16,Y)", "ADD(DATE(2001,2,END),16,Y)",
    "ADD(DATE(1958,1,2),50,Y)", "ADD(ADD(DATE(2016,12,2),-1,D),3,Y)", "ADD(DATE(2020,3,20),176,D)",
    "2014-12-30", "DATE(1987,1,2)", "ADD(DATE(2002,7,29),-1,D)", "ADD(DATE(2009,10,16),4,M)",
    "DATE(2002,3,12)", "DATE(2007,1,1)", "DATE(1985,4,10)", "DATE(1973,3,5)", "ADD(DATE(2011,1,21),1,D)",
    "DATE(2019,6,18)", "DATE(2019,6,19)", "ADD(DATE(1992,5,6),10,Y)", "DATE(1937,12,24)", "DATE(2020,2,2)",
    "DATE(1899,12,31)", "ADD(DATE(1943,6,1),1,D)", "ADD(DATE(1972,7,9),-1,D)", "DATE(2004,5,4)",
    "DATE(1966,3,2)", "DATE(2003,9,7)", "ADD(DATE(1929,12,31),1,D)", "ADD(DATE(1933,11,23),2,D)",
    "NTHOF(2001,11,4,TH)", "ADD(DATE(1924,10,16),-1,D)", "DATE(2012,1,END)", "ADD(DATE(2021,9,1),7,D)",
    "ADD(DATE(1958,1,2),5,Y)", "ADD(DATE(2017,5,9),40,D)", "DATE(2008,3,END)", "NTHOF(2019,1,1,MO)",
]
ORACLE_Q = [
    (r"^What is the date today in", "TODAY"), (r"^What is the date tomorrow in", "DAY(1)"),
    (r"^What is the date yesterday in", "DAY(-1)"), (r"(\d+) days ago", "DAY(-{0})"),
    (r"a month ago", "ADD(TODAY,-1,M)"), (r"one year ago from today", "ADD(TODAY,-1,Y)"),
    (r"one week ago from today", "DAY(-7)"), (r"one week from today", "DAY(7)"), (r"(\d+) hours later", "DAY(1)"),
]


def _split(inp):
    m = re.match(r"(.*?)(What is the date.*)", inp, re.S)
    return m.group(1).strip(), m.group(2)


def fetch(path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with urllib.request.urlopen(URL, timeout=60) as r:
        data = r.read()
    with open(path, "wb") as f:
        f.write(data)


def load(path):
    ex = json.load(open(path, encoding="utf-8"))["examples"]
    ctxs = []
    for e in ex:
        c, _ = _split(e["input"])
        if c not in ctxs:
            ctxs.append(c)
    items = []
    for i, e in enumerate(ex):
        c, q = _split(e["input"])
        gold = dt.datetime.strptime([k for k, v in e["target_scores"].items() if v == 1][0], "%m/%d/%Y").date()
        oracle = None
        if len(ctxs) == len(ORACLE_TODAY):
            t = dsl.evaluate(dsl.parse(ORACLE_TODAY[ctxs.index(c)]), None)
            for pat, prog in ORACLE_Q:
                m = re.search(pat, q)
                if m:
                    oracle = dsl.evaluate(dsl.parse(prog.format(*m.groups())), t)
                    break
        items.append({"id": f"du{i:03d}", "uid": f"ctx{ctxs.index(c):02d}", "text": e["input"],
                      "anchor": "", "gold": gold.isoformat(),
                      "clean": oracle is not None and oracle == gold})
    return items


# ------------------------------------------------------------------ prompts
SYS_COMMON = "You answer questions about calendar dates. Reply with one JSON object and nothing else."
ABS = 'Write the requested date as MM/DD/YYYY. Output: {"answer": "MM/DD/YYYY"}'
DSL = """Do not compute dates yourself. Write two date expressions; the system evaluates them.
"today": the date of today described in the question, built only from absolute dates:
  DATE(Y,M,D), DATE(Y,M,END) (last day of the month), NTHOF(Y,M,n,WD) (n-th weekday WD of that month, n=-1 for the last), YYYY-MM-DD
"answer": the requested date, relative to today:
  TODAY, DAY(n) (today + n days, n may be negative)
Any expression can be wrapped in ADD(expr,n,U) with U in D, W, M, Y (n may be negative; adding months or years keeps the day of the month, clipped to the month's last day).
WD is one of MO TU WE TH FR SA SU.
Output: {"today": "<expression>", "answer": "<expression>"}"""
EXAMPLES = [
    ("Yesterday was March 3, 2015. What is the date 10 days from today in MM/DD/YYYY?",
     "03/14/2015", "ADD(DATE(2015,3,3),1,D)", "DAY(10)"),
    ("The meeting was moved from Oct 3, 1985 to three weeks later, and today is the day of the moved meeting. "
     "What is the date one year ago from today in MM/DD/YYYY?", "10/24/1984", "ADD(DATE(1985,10,3),3,W)",
     "ADD(TODAY,-1,Y)"),
    ("Today is the last Friday of May 2024. What is the date tomorrow in MM/DD/YYYY?",
     "06/01/2024", "NTHOF(2024,5,-1,FR)", "DAY(1)"),
]


def system_prompt(mode):
    lines = [SYS_COMMON, ABS if mode == "abs" else DSL, "", "Examples:"]
    for q, a, t, p in EXAMPLES:
        lines.append(f"Q: {q}")
        out = {"answer": a} if mode == "abs" else {"today": t, "answer": p}
        lines.append("A: " + json.dumps(out))
    return "\n".join(lines)


def messages(mode, it):
    return [{"role": "system", "content": system_prompt(mode)}, {"role": "user", "content": it["text"]}]


def check_examples():
    for q, a, t, p in EXAMPLES:
        today = dsl.evaluate(dsl.parse(t), None)
        got = dsl.evaluate(dsl.parse(p), today)
        assert got.strftime("%m/%d/%Y") == a, (q, got, a)


# ------------------------------------------------------------------ parsing
def parse(content, mode):
    """Raw LLM text -> ISO date string, or None."""
    from .frame import extract_json
    obj = extract_json(content) if content else None
    if not isinstance(obj, dict):
        return None
    try:
        if mode == "abs":
            s = str(obj.get("answer", "")).strip()
            for fmt in ("%m/%d/%Y", "%Y-%m-%d"):
                try:
                    return dt.datetime.strptime(s, fmt).date().isoformat()
                except ValueError:
                    pass
            return None
        today = dsl.evaluate(dsl.parse(str(obj["today"])), None)
        return dsl.evaluate(dsl.parse(str(obj["answer"])), today).isoformat()
    except (dsl.DSLError, KeyError, TypeError, AttributeError, ValueError, OverflowError):
        return None


def mock_fn(it, mode, idx):
    """Pipeline test only: literal gold with noise. Never report."""
    rnd = random.Random(f"{it['id']}|{mode}|{idx}")
    d = dt.date.fromisoformat(it["gold"])
    if rnd.random() < (0.4 if mode == "abs" else 0.15):
        d += dt.timedelta(days=rnd.choice([1, -1, 7, 365]))
    if mode == "abs":
        return json.dumps({"answer": d.strftime("%m/%d/%Y")}), 0.0, 0, 0
    return json.dumps({"today": d.isoformat(), "answer": "TODAY"}), 0.0, 0, 0


# ------------------------------------------------------------------ evaluation
def _vote(ans):
    valid = [a for a in ans if a]
    if not ans or not valid:
        return None, 0.0
    cnt = Counter(valid)
    best = max(cnt.values())
    return next(a for a in valid if cnt[a] == best), best / len(ans)


def evaluate_model(items, raw_path, k):
    out = {it["id"]: {"abs": {"g": None, "s": {}}, "dsl": {"g": None, "s": {}}} for it in items}
    for line in open(raw_path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r["id"] not in out:
            continue
        a = parse(r["content"], r["mode"])
        if r["idx"] == "g":
            out[r["id"]][r["mode"]]["g"] = a
        else:
            out[r["id"]][r["mode"]]["s"][int(r["idx"][1:])] = a
    methods = {
        "SP": lambda o: (o["abs"]["g"], 1.0),
        "SPSC": lambda o: _vote([o["abs"]["s"].get(i) for i in range(k)]),
        "LF": lambda o: (o["dsl"]["g"], 1.0),
        "CADENCE": lambda o: _vote([o["dsl"]["s"].get(i) for i in range(k)]),
    }
    res = {"k": k, "n": len(items), "n_clean": sum(it["clean"] for it in items), "methods": {}}
    for name, fn in methods.items():
        pred = {it["id"]: fn(out[it["id"]]) for it in items}
        ok = {it["id"]: pred[it["id"]][0] == it["gold"] for it in items}
        em = sum(ok.values()) / len(items)
        clean = [it for it in items if it["clean"]]
        em_clean = sum(ok[it["id"]] for it in clean) / max(1, len(clean))
        rows = sorted(((pred[i][1], ok[i]) for i in ok if pred[i][0]), key=lambda x: -x[0])
        pts = []
        for tau in sorted({c for c, _ in rows}, reverse=True):
            sel = [o for c, o in rows if c >= tau]
            pts.append((len(sel) / len(items), 1 - sum(sel) / len(sel), tau))
        res["methods"][name] = {"em": em, "em_clean": em_clean, "aurc": E.aurc(pts), "rc": pts,
                                "invalid": sum(pred[i][0] is None for i in pred) / len(items)}
    return res


def oracle_agreement(items):
    return sum(it["clean"] for it in items) / len(items)


# ------------------------------------------------------------------ report
def write_report(results, items, outdir, mock=False):
    os.makedirs(outdir, exist_ok=True)
    pct = lambda x: "--" if x != x else f"{100 * x:.1f}"
    names = ["SP", "SPSC", "LF", "CADENCE"]
    lines = [r"\begin{tabular}{@{}l c c c c c@{}}", r"\toprule",
             r"Model & Single & SC & LF & \method{} & AURC$\downarrow$ SC/\method{} \\",
             r"\midrule"]
    for model, res in results:
        m = res["methods"]
        best = max(m[n]["em"] for n in names)
        cells = []
        for n in names:
            c = f"{pct(m[n]['em'])} ({pct(m[n]['em_clean'])})"
            cells.append(rf"\textbf{{{c}}}" if m[n]["em"] == best else c)
        lines.append(f"{model} & " + " & ".join(cells) +
                     f" & {pct(m['SPSC']['aurc'])} / {pct(m['CADENCE']['aurc'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if mock:
        lines.insert(0, "% MOCK MODEL OUTPUT - NOT REAL RESULTS")
    with open(os.path.join(outdir, "tab_du.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    model, res = results[0]
    m = res["methods"]
    mac = [rf"\newcommand{{\rDuN}}{{{res['n']}}}", rf"\newcommand{{\rDuNclean}}{{{res['n_clean']}}}",
           rf"\newcommand{{\rDuOracle}}{{{pct(oracle_agreement(items))}}}"]
    for n in names:
        mac += [rf"\newcommand{{\rDu{n}EM}}{{{pct(m[n]['em'])}}}",
                rf"\newcommand{{\rDu{n}Clean}}{{{pct(m[n]['em_clean'])}}}",
                rf"\newcommand{{\rDu{n}AURC}}{{{pct(m[n]['aurc'])}}}",
                rf"\newcommand{{\rDu{n}Invalid}}{{{pct(m[n]['invalid'])}}}"]
    with open(os.path.join(outdir, "macros_du.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(mac) + "\n")
