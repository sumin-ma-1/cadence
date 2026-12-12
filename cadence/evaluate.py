"""Aggregation methods, metrics, risk-controlled abstention, tables and figures."""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import random
from collections import Counter, defaultdict

from . import frame as F
from . import verify

FAIL = ("FAIL",)  # unparseable / invalid output: counts as wrong, and as a non-commit


# ------------------------------------------------------------------ loading
def load_outputs(items, raw_path):
    """Returns outputs[id][mode] = {"g": rec, "s": {i: rec}} with rec = {frame, str, latency, tokens}.
    Modes: abs, dsl (main runs), abs_think (single prompt with reasoning), dsl_noanchor (one call per
    utterance, executed at every anchor of that utterance)."""
    by_id = {it["id"]: it for it in items}
    by_uid = defaultdict(list)
    for it in items:
        by_uid[it["uid"]].append(it)
    out = defaultdict(lambda: defaultdict(lambda: {"g": None, "s": {}}))
    usage = defaultdict(list)

    def rec_for(content, it, base, r):
        today = dt.date.fromisoformat(it["anchor"])
        fr = F.from_text(content, today, base) if content else None
        obj = F.extract_json(content) if content else None
        s_ = json.dumps(obj, sort_keys=True, ensure_ascii=False) if obj is not None else None
        return {"frame": fr, "str": s_, "latency": r.get("latency") or 0.0,
                "tokens": (r.get("prompt_tokens") or 0) + (r.get("completion_tokens") or 0)}

    with open(raw_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            it = by_id.get(r["id"])
            if it is None:
                continue
            if not r.get("content"):
                # an empty answer is retried by the next query pass; for the reasoning baseline an
                # answer that is still empty (budget spent on reasoning) counts as a failure
                if r["mode"] != "abs_think":
                    continue
                r = dict(r, content="")
                usage["abs_think_empty"].append(r["id"])
            mode, base = r["mode"], r["mode"].split("_")[0]
            targets = by_uid[it["uid"]] if mode == "dsl_noanchor" else [it]
            for t in targets:
                rec = rec_for(r["content"], t, base, r)
                if r["idx"] == "g":
                    out[t["id"]][mode]["g"] = rec
                else:
                    out[t["id"]][mode]["s"][int(r["idx"][1:])] = rec
            usage[mode].append((r.get("prompt_tokens") or 0, r.get("completion_tokens") or 0,
                                r.get("latency") or 0.0))
    return out, usage


# ------------------------------------------------------------------ aggregation
def vote(samples, text, use_verifier=True, by="denotation"):
    """Denotation-level (or string-level) majority vote with verifier veto.
    Returns (frame, confidence = vote share of the winner among K)."""
    K = len(samples)
    if K == 0:
        return FAIL, 0.0
    keys, frames = [], {}
    for i, s in enumerate(samples):
        fr = s["frame"]
        if fr is None:
            keys.append(None)
            continue
        if use_verifier and not verify.passes(text, fr):
            keys.append(None)
            continue
        k = fr if by == "denotation" else s["str"]
        keys.append(k)
        frames.setdefault(k, fr)
    cnt = Counter(k for k in keys if k is not None)
    if not cnt:
        return FAIL, 0.0
    best = max(cnt.values())
    winner = next(k for k in keys if k is not None and cnt[k] == best)  # earliest sample breaks ties
    return frames[winner], best / K


def single(rec, text, use_verifier=False):
    if rec is None or rec["frame"] is None:
        return FAIL, 0.0
    if use_verifier and not verify.passes(text, rec["frame"]):
        return FAIL, 0.0
    return rec["frame"], 1.0


def method_table(k, extra=()):
    """name -> (label, fn(outputs_for_item, text) -> (frame, conf), llm_calls)"""
    def samples(o, mode, kk):
        return [o[mode]["s"][i] for i in range(kk) if i in o[mode]["s"]]

    m = {
        "SP": ("Single prompt (deployed)", lambda o, x: single(o["abs"]["g"], x), 1),
    }
    if "abs_think" in extra:
        m["SPT"] = ("Single prompt + reasoning", lambda o, x: single(o["abs_think"]["g"], x), 1)
    m |= {
        "SPSC": (f"Self-consistency, abs. ($K{{=}}{k}$)", lambda o, x: vote(samples(o, "abs", k), x, False), k),
        "SPSCV": (f"Self-consistency + verifiers ($K{{=}}{k}$)", lambda o, x: vote(samples(o, "abs", k), x, True), k),
        "LF": ("Logical form, greedy", lambda o, x: single(o["dsl"]["g"], x), 1),
        "CADENCENOV": (r"\method{} w/o verifiers", lambda o, x: vote(samples(o, "dsl", k), x, False), k),
        "CADENCESTR": (r"\method{} string-level vote", lambda o, x: vote(samples(o, "dsl", k), x, True, "string"), k),
        "CADENCE": (rf"\method{{}} ($K{{=}}{k}$)", lambda o, x: vote(samples(o, "dsl", k), x, True), k),
    }
    if "dsl_noanchor" in extra:
        m["LFNA"] = ("Logical form, no date in prompt", lambda o, x: single(o["dsl_noanchor"]["g"], x), 1)
    for kk, word in ((1, "one"), (3, "three")):
        if kk < k:
            m[f"CADENCEK{word}"] = (rf"\method{{}} ($K{{=}}{kk}$)",
                               (lambda kk_: lambda o, x: vote(samples(o, "dsl", kk_), x, True))(kk), kk)
    return m


# ------------------------------------------------------------------ metrics
def predictions(items, outputs, k):
    # an optional baseline is reported only once (almost) all of its calls have finished
    n_g = Counter(mode for it in items for mode, v in outputs.get(it["id"], {}).items() if v["g"] is not None)
    present = {mode for mode, c in n_g.items() if c >= 0.98 * len(items)}
    table = method_table(k, extra=present)
    preds = {name: {} for name in table}
    for it in items:
        o = outputs.get(it["id"])
        if o is None:
            continue
        for name, (_, fn, _) in table.items():
            preds[name][it["id"]] = fn(o, it["text"])
    return table, preds


def _committed(fr):
    return fr not in (F.ASK, FAIL)


def match(p, g):
    """Correctness. On unanswerable requests (gold ASK) any non-commitment counts as asking."""
    return p == g or (g == F.ASK and p == FAIL)


def core_metrics(items, pred):
    n = len(items)
    gold = {it["id"]: F.from_json(it["gold"]) for it in items}
    ans = [it for it in items if gold[it["id"]] != F.ASK]
    und = [it for it in items if gold[it["id"]] == F.ASK]
    em = sum(match(pred[it["id"]][0], gold[it["id"]]) for it in items) / n
    em_ans = sum(pred[it["id"]][0] == gold[it["id"]] for it in ans) / max(1, len(ans))
    hall = sum(_committed(pred[it["id"]][0]) for it in und) / max(1, len(und))
    conf = [it for it in und if it["category"] == "conflict"]
    vague = [it for it in und if it["category"] != "conflict"]
    unsafe_conf = sum(_committed(pred[it["id"]][0]) for it in conf) / len(conf) if conf else float("nan")
    unsafe_vague = sum(_committed(pred[it["id"]][0]) for it in vague) / len(vague) if vague else float("nan")
    over = sum(not _committed(pred[it["id"]][0]) for it in ans) / max(1, len(ans))
    fields = {}
    for fld in F.FIELDS:
        fields[fld] = sum(F.field_view(pred[it["id"]][0])[fld] == F.field_view(gold[it["id"]])[fld]
                          for it in ans) / max(1, len(ans))
    by_uid = defaultdict(list)
    for it in ans:
        by_uid[it["uid"]].append(pred[it["id"]][0] == gold[it["id"]])
    multi = [v for v in by_uid.values() if len(v) >= 2]
    cons = sum(all(v) for v in multi) / max(1, len(multi))
    cats = defaultdict(list)
    for it in items:
        cats[it["category"]].append(match(pred[it["id"]][0], gold[it["id"]]))
    return {"em": em, "em_ans": em_ans, "hallucinated_date": hall, "over_ask": over,
            "unsafe_conflict": unsafe_conf, "unsafe_underspec": unsafe_vague,
            "anchor_consistency": cons, "fields": fields,
            "per_category": {c: sum(v) / len(v) for c, v in cats.items()}, "n": n,
            "n_answerable": len(ans), "n_underspec": len(und)}


def rc_points(items, pred):
    """Risk-coverage curve over confidence thresholds. Coverage = commits / N."""
    gold = {it["id"]: F.from_json(it["gold"]) for it in items}
    rows = [(pred[it["id"]][1], match(pred[it["id"]][0], gold[it["id"]])) for it in items
            if _committed(pred[it["id"]][0])]
    n = len(items)
    pts = []
    for tau in sorted({c for c, _ in rows}, reverse=True):
        sel = [ok for c, ok in rows if c >= tau]
        pts.append((len(sel) / n, 1 - sum(sel) / len(sel), tau))
    return pts


def aurc(pts):
    if not pts:
        return float("nan")
    area, prev_c, prev_r = 0.0, 0.0, pts[0][1]
    for c, r, _ in pts:
        area += (c - prev_c) * (r + prev_r) / 2
        prev_c, prev_r = c, r
    return area / max(prev_c, 1e-9)


# ---- Clopper-Pearson upper bound without scipy
def _binom_cdf(e, n, p):
    if p <= 0:
        return 1.0
    if p >= 1:
        return 0.0 if e < n else 1.0
    lp, lq = math.log(p), math.log1p(-p)
    tot = 0.0
    for i in range(e + 1):
        tot += math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq)
    return min(1.0, tot)


def cp_upper(e, n, delta):
    """Smallest p with P(Bin(n,p) <= e) <= delta (one-sided Clopper-Pearson)."""
    if n == 0:
        return 1.0
    if e >= n:
        return 1.0
    lo, hi = e / n, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if _binom_cdf(e, n, mid) > delta:
            lo = mid
        else:
            hi = mid
    return hi


def select_threshold(rows, eps, delta, grid):
    """Fixed-sequence testing from the most conservative threshold downwards.
    rows: list of (conf, committed, correct). Returns tau* or None (abstain on all)."""
    chosen = None
    for tau in sorted(grid, reverse=True):
        sel = [ok for c, com, ok in rows if com and c >= tau]
        e = sum(not ok for ok in sel)
        if cp_upper(e, len(sel), delta) <= eps:
            chosen = tau
        else:
            break
    return chosen


def sgr(items, pred, eps, delta, k, splits=200, seed=0):
    """Repeated calibration/test splits of the certified threshold.

    Target distribution of the guarantee: draw an utterance uniformly, then one of its plausible
    anchors uniformly. Calibration therefore uses one random anchor per calibration utterance
    (independent outcomes), and test coverage/risk weight each request by 1/(#anchors of its
    utterance), so that both halves follow the same distribution.
    risk: mean realized test risk over splits with commitments; valid_rate: share of splits whose
    realized test risk is <= eps (no commitment counts as valid); a pessimistic proxy, because each
    test half adds sampling noise to the population risk controlled by the bound."""
    gold = {it["id"]: F.from_json(it["gold"]) for it in items}
    by_u = defaultdict(list)
    for it in items:
        by_u[it["uid"]].append(it)
    uids = sorted(by_u)
    grid = [j / k for j in range(1, k + 1)]
    rnd = random.Random(seed)
    covs, risks, valid, ncom, cgc = [], [], [], [], []
    for _ in range(splits):
        rnd.shuffle(uids)
        cal = set(uids[: len(uids) // 2])
        rows_cal, rows_test = [], []
        for u in uids:
            its = sorted(by_u[u], key=lambda x: x["id"])
            if u in cal:
                it = rnd.choice(its)
                c, fr = pred[it["id"]][1], pred[it["id"]][0]
                rows_cal.append((c, _committed(fr), match(fr, gold[it["id"]])))
            else:
                w = 1.0 / len(its)
                for it in its:
                    c, fr = pred[it["id"]][1], pred[it["id"]][0]
                    rows_test.append((c, _committed(fr), match(fr, gold[it["id"]]), w))
        tau = select_threshold(rows_cal, eps, delta, grid)
        wtot = sum(w for *_, w in rows_test)
        sel = [] if tau is None else [(ok, w) for c, com, ok, w in rows_test if com and c >= tau]
        wsel = sum(w for _, w in sel)
        covs.append(wsel / wtot)
        ncom.append(len(sel))
        if sel:
            r = sum(w for ok, w in sel if not ok) / wsel
            risks.append(r)
            valid.append(r <= eps)
            cgc.append(wsel / wtot)
        else:
            valid.append(True)
    mean = lambda v: sum(v) / len(v) if v else float("nan")
    p90 = sorted(risks)[int(0.9 * (len(risks) - 1))] if risks else float("nan")
    return {"coverage": mean(covs), "risk": mean(risks), "risk_p90": p90, "valid_rate": mean(valid),
            "n_commit": mean(ncom), "commit_splits": len(risks) / splits, "cov_given_commit": mean(cgc)}


def diff_ci(items, pa, pb, reps=2000, seed=0, alpha=0.05):
    """Paired cluster bootstrap over utterances of the EM difference a - b (all anchors of an
    utterance are resampled together). Returns (diff, lo, hi, one-sided p = share of diffs <= 0)."""
    by_uid = defaultdict(list)
    for it in items:
        g = F.from_json(it["gold"])
        by_uid[it["uid"]].append(int(match(pa[it["id"]][0], g)) - int(match(pb[it["id"]][0], g)))
    groups = list(by_uid.values())
    n = sum(len(g) for g in groups)
    diff = sum(sum(g) for g in groups) / n
    rnd = random.Random(seed)
    stats = []
    for _ in range(reps):
        smp = [rnd.choice(groups) for _ in groups]
        stats.append(sum(sum(g) for g in smp) / sum(len(g) for g in smp))
    stats.sort()
    p = sum(x <= 0 for x in stats) / reps
    return diff, stats[int(alpha / 2 * reps)], stats[int((1 - alpha / 2) * reps) - 1], p


def per_batch(items, pred):
    """EM on batch 1 (seed 7; used while the pipeline was built), batch 2 (seed 8; generated after the
    prompts, language and verifiers were frozen) and the contradictory split."""
    d = defaultdict(list)
    for it in items:
        u = it["uid"]
        b = "conflict" if u.startswith("c") else ("b2" if int(u[1:]) >= 1000 else "b1")
        d[b].append(match(pred[it["id"]][0], F.from_json(it["gold"])))
    return {b: sum(v) / len(v) for b, v in d.items()}


def consistency_diag(items, pa, pb):
    """Utterances correct at every anchor under method a but not under b, split by b's failure."""
    by_uid = defaultdict(list)
    for it in items:
        g = F.from_json(it["gold"])
        if g != F.ASK:
            by_uid[it["uid"]].append((match(pa[it["id"]][0], g), match(pb[it["id"]][0], g), pb[it["id"]][0]))
    lost = [v for v in by_uid.values() if len(v) >= 2 and all(x[0] for x in v) and not all(x[1] for x in v)]
    abst = sum(any((not ok_b) and not _committed(fb) for _, ok_b, fb in v) for v in lost)
    return {"lost": len(lost), "via_abstention": abst, "via_wrong_entry": len(lost) - abst}


def cost_stats(items, outputs, k):
    """Per-request latency (K calls in parallel -> the slowest call) and total tokens."""
    def lat_tok(o, mode, kk):
        if kk == 0:
            r = o[mode]["g"]
            return (r["latency"], r["tokens"]) if r else None
        rs = [o[mode]["s"].get(i) for i in range(kk)]
        if any(r is None for r in rs):
            return None
        return max(r["latency"] for r in rs), sum(r["tokens"] for r in rs)
    spec = {"SP": ("abs", 0), "SPT": ("abs_think", 0), "SPSC": ("abs", k), "CADENCE": ("dsl", k)}
    res = {}
    for name, (mode, kk) in spec.items():
        vals = [v for it in items if (v := lat_tok(outputs[it["id"]], mode, kk))]
        if not vals:
            continue
        lats = sorted(v[0] for v in vals)
        res[name] = {"lat_median": lats[len(lats) // 2], "lat_p95": lats[int(0.95 * (len(lats) - 1))],
                     "tokens": sum(v[1] for v in vals) / len(vals)}
    return res


# ------------------------------------------------------------------ reporting
def evaluate_model(items, raw_path, k, eps_list=(0.02, 0.05, 0.10), delta=0.1):
    outputs, usage = load_outputs(items, raw_path)
    empty = set(usage.pop("abs_think_empty", []))
    items = [it for it in items if it["id"] in outputs]
    table, preds = predictions(items, outputs, k)
    res = {"k": k, "methods": {}}
    for name, (label, _, calls) in table.items():
        m = core_metrics(items, preds[name])
        pts = rc_points(items, preds[name])
        m.update(label=label, llm_calls=calls, aurc=aurc(pts), rc=pts,
                 sgr={str(e): sgr(items, preds[name], e, delta, k if calls > 1 else 1) for e in eps_list})
        m.update(errors=error_taxonomy(items, preds[name]), per_anchor=per_anchor(items, preds[name]),
                 em_ci=bootstrap_ci(items, preds[name]))
        res["methods"][name] = m
    res["tests"] = {f"CADENCE_vs_{b}": mcnemar_p(items, preds["CADENCE"], preds[b]) for b in ("SP", "SPSC", "SPSCV", "LF")}
    res["diff"] = {b: diff_ci(items, preds["CADENCE"], preds[b]) for b in ("SP", "SPSC", "SPSCV", "LF", "SPT")
                   if b in preds}
    res["spt_empty"] = sum(1 for i in empty if (outputs[i]["abs_think"]["g"] or {}).get("frame") is None
                           and not (outputs[i]["abs_think"]["g"] or {}).get("str"))
    for name in res["methods"]:
        res["methods"][name]["per_batch"] = per_batch(items, preds[name])
    res["cons_diag"] = consistency_diag(items, preds["LF"], preds["CADENCE"])
    res["cost"] = cost_stats(items, outputs, k)
    for mode, u in usage.items():
        if u:
            res[f"tokens_{mode}"] = {"prompt": sum(x[0] for x in u) / len(u),
                                     "completion": sum(x[1] for x in u) / len(u),
                                     "latency_s": sum(x[2] for x in u) / len(u)}
    return res, preds


def claim_checks(res):
    m = res["methods"]
    g = lambda n, key="em": m[n][key]
    checks = [
        ("CADENCE EM > single prompt EM", g("CADENCE") > g("SP")),
        ("CADENCE EM > self-consistency (abs) EM, same K", g("CADENCE") > g("SPSC")),
        ("CADENCE EM > self-consistency + verifiers (abs)", g("CADENCE") > g("SPSCV")),
        ("Logical form greedy EM > single prompt EM", g("LF") > g("SP")),
        ("Verifiers help: CADENCE >= CADENCE w/o verifiers", g("CADENCE") >= g("CADENCENOV")),
        ("Denotation vote AURC <= string vote AURC (Lemma 1)", m["CADENCE"]["aurc"] <= m["CADENCESTR"]["aurc"]),
        ("Consensus adds confidence: CADENCE AURC < greedy LF AURC", m["CADENCE"]["aurc"] < m["LF"]["aurc"]),
        ("CADENCE anchor consistency > single prompt", g("CADENCE", "anchor_consistency") > g("SP", "anchor_consistency")),
        ("CADENCE AURC < SPSC AURC", m["CADENCE"]["aurc"] < m["SPSC"]["aurc"]),
        ("CADENCE certified coverage at eps=10% > SPSC", m["CADENCE"]["sgr"]["0.1"]["coverage"] > m["SPSC"]["sgr"]["0.1"]["coverage"]),
        ("Guarantee met: CADENCE valid share >= 90% at eps=10%", m["CADENCE"]["sgr"]["0.1"]["valid_rate"] >= 0.9),
        ("Guarantee met: CADENCE valid share >= 90% at eps=5%", m["CADENCE"]["sgr"]["0.05"]["valid_rate"] >= 0.9),
    ]
    for b in ("SP", "SPSC"):
        d = res["diff"][b]
        checks.append((f"Cluster-bootstrap 95% CI of EM(CADENCE) - EM({b}) excludes 0", d[1] > 0))
    if "SPT" in m:
        checks.append(("CADENCE EM > single prompt with reasoning (if FAIL: drop the gap claim, keep the confidence argument)",
                       g("CADENCE") > g("SPT")))
    base = [n for n in ("SP", "SPT", "SPSC", "SPSCV", "LF") if n in m]
    checks.append(("No baseline certifies any coverage at eps=5% or 10% (text: 'none of the baselines certifies')",
                   all(m[n]["sgr"][e]["coverage"] == 0 for n in base for e in ("0.05", "0.1"))))
    if m["CADENCE"]["unsafe_conflict"] == m["CADENCE"]["unsafe_conflict"]:
        checks.append(("Fewer unsafe commits on contradictory requests than the single prompt",
                       m["CADENCE"]["unsafe_conflict"] < m["SP"]["unsafe_conflict"]))
    return [(c, bool(ok)) for c, ok in checks]


# ------------------------------------------------------------------ analysis extras
ERR_TYPES = ["Invalid output", "Hallucinated date", "Unnecessary question", "Week offset",
             "Off by 1--3 days", "Wrong year", "Span start/end", "Other date", "Meridiem (12 h)",
             "Missing range start", "Other time", "Recurrence rule", "Reminder"]


def error_type(p, g):
    if p == g:
        return None
    if p == FAIL or p is None:
        return "Invalid output"
    if g == F.ASK:
        return "Hallucinated date"
    if p == F.ASK:
        return "Unnecessary question"
    ps, pst, pd, pdt, pr, prem = p
    gs, gst, gd, gdt, gr, grem = g
    if pd != gd or ps != gs:
        if pd != gd:
            delta = (dt.date.fromisoformat(pd) - dt.date.fromisoformat(gd)).days
            if abs(delta) >= 300:
                return "Wrong year"
            if delta % 7 == 0:
                return "Week offset"
            if abs(delta) <= 3:
                return "Off by 1--3 days"
            return "Other date"
        return "Span start/end"
    if pst != gst or pdt != gdt:
        def mins(t):
            return int(t[:2]) * 60 + int(t[3:]) if t else None
        if pdt and gdt and abs(mins(pdt) - mins(gdt)) == 720:
            return "Meridiem (12 h)"
        if pst and gst and abs(mins(pst) - mins(gst)) == 720:
            return "Meridiem (12 h)"
        if gst and not pst:
            return "Missing range start"
        return "Other time"
    if pr != gr:
        return "Recurrence rule"
    return "Reminder"


def error_taxonomy(items, pred):
    c = Counter()
    for it in items:
        g = F.from_json(it["gold"])
        t = None if match(pred[it["id"]][0], g) else error_type(pred[it["id"]][0], g)
        if t:
            c[t] += 1
    return dict(c)


def per_anchor(items, pred):
    d = defaultdict(list)
    for it in items:
        d[it["anchor"]].append(match(pred[it["id"]][0], F.from_json(it["gold"])))
    return {a: sum(v) / len(v) for a, v in sorted(d.items())}


def bootstrap_ci(items, pred, reps=2000, seed=0, alpha=0.05):
    """Cluster bootstrap over utterances (all anchors of an utterance move together)."""
    by_uid = defaultdict(list)
    for it in items:
        by_uid[it["uid"]].append(match(pred[it["id"]][0], F.from_json(it["gold"])))
    groups = list(by_uid.values())
    rnd = random.Random(seed)
    stats = []
    for _ in range(reps):
        s = [rnd.choice(groups) for _ in groups]
        n = sum(len(g) for g in s)
        stats.append(sum(sum(g) for g in s) / n)
    stats.sort()
    return stats[int(alpha / 2 * reps)], stats[int((1 - alpha / 2) * reps) - 1]


def mcnemar_p(items, pa, pb):
    """Exact two-sided McNemar test on paired correctness."""
    b = c = 0
    for it in items:
        g = F.from_json(it["gold"])
        a_ok, b_ok = match(pa[it["id"]][0], g), match(pb[it["id"]][0], g)
        b += a_ok and not b_ok
        c += b_ok and not a_ok
    n = b + c
    if n == 0:
        return 1.0, b, c
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail), b, c
