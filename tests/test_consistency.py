"""Cross-checks: interpreter(reference program) == independent gold, for every item."""
import datetime as dt, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cadence import bench, frame as F, verify

def main():
    items, dropped = bench.generate()
    items = items + bench.extension(items)
    bad = 0
    vfail = 0
    for it in items:
        today = dt.date.fromisoformat(it["anchor"])
        gold = F.from_json(it["gold"])
        got = F.build(it["ref_prog"], today, "dsl")
        if got != gold:
            bad += 1
            print("MISMATCH", it["id"], it["text"], got, gold)
        if gold != F.ASK and not verify.passes(it["text"], gold):
            vfail += 1
            print("VERIFIER REJECTS GOLD", it["id"], it["text"], gold, verify.report(it["text"], gold))
    # contradictory requests: the obvious readings must be vetoed
    import re
    leak = 0
    for it in items:
        if it["category"] != "conflict":
            continue
        today = dt.date.fromisoformat(it["anchor"])
        m = re.match(r"(\d+)월 (\d+)일(?: (.)요일)?", it["text"])
        cands = [f"DATE({m.group(1)},{m.group(2)})"]
        if m.group(3):
            cands.append("NEXT(" + verify.WD[verify.KO_WD.index(m.group(3))] + ")")
        for c in cands:
            try:
                fr = F.build({"due": c, "due_time": None}, today, "dsl")
            except F.FrameError:
                continue
            if verify.passes(it["text"], fr):
                leak += 1
                print("CONFLICT NOT VETOED", it["id"], it["text"], c)
    print(f"items={len(items)} dropped={dropped} interp_mismatch={bad} verifier_false_reject={vfail} conflict_leaks={leak}")
    assert bad == 0 and vfail == 0 and leak == 0

if __name__ == "__main__":
    main()
