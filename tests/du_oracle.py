"""Hand-written oracle programs for the 41 contexts of BIG-bench Date Understanding.
Measures how much of the task the DSL can express and exposes label noise.
Usage: python tests/du_oracle.py data/bigbench_date_understanding.json"""
import datetime as dt, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cadence import dsl

TODAY = [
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
QUESTION = [
    (r"^What is the date today in", "TODAY"), (r"^What is the date tomorrow in", "DAY(1)"),
    (r"^What is the date yesterday in", "DAY(-1)"),
    (r"(\d+) days ago", "DAY(-{0})"), (r"a month ago", "ADD(TODAY,-1,M)"),
    (r"one year ago from today", "ADD(TODAY,-1,Y)"), (r"one week ago from today", "DAY(-7)"),
    (r"one week from today", "DAY(7)"), (r"(\d+) hours later", "DAY(1)"),
]


def split(inp):
    m = re.match(r"(.*?)(What is the date.*)", inp, re.S)
    return m.group(1).strip(), m.group(2)


def question_prog(q):
    for pat, prog in QUESTION:
        m = re.search(pat, q)
        if m:
            return prog.format(*m.groups())
    raise ValueError(q)


def main(path):
    ex = json.load(open(path, encoding="utf-8"))["examples"]
    ctx = []
    for e in ex:
        c, _ = split(e["input"])
        if c not in ctx:
            ctx.append(c)
    assert len(ctx) == len(TODAY), (len(ctx), len(TODAY))
    ok, bad = 0, []
    for e in ex:
        c, q = split(e["input"])
        gold = [k for k, v in e["target_scores"].items() if v == 1][0]
        t = dsl.evaluate(dsl.parse(TODAY[ctx.index(c)]), None)
        a = dsl.evaluate(dsl.parse(question_prog(q)), t)
        if a.strftime("%m/%d/%Y") == gold:
            ok += 1
        else:
            bad.append((c[:60], q[17:45], a.strftime("%m/%d/%Y"), gold))
    print(f"oracle agreement: {ok}/{len(ex)} = {100 * ok / len(ex):.1f}%")
    for b in bad:
        print("  disagree:", b)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/bigbench_date_understanding.json")
