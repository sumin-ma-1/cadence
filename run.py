#!/usr/bin/env python3
"""CADENCE experiments: one entry point.

  python run.py generate
  python run.py query    --base-url http://HOST:11434/v1 --model qwen2.5:7b
  python run.py query    --base-url https://api.openai.com/v1 --model gpt-4.1-mini --api-key $OPENAI_API_KEY
  python run.py evaluate --models qwen2.5:7b gpt-4.1-mini
  python run.py mock     # pipeline self-test with a synthetic model (NOT real results)
"""
import argparse
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from cadence import bench, dateund, evaluate, llm, report  # noqa: E402

DATA = os.path.join(HERE, "data", "kosched.jsonl")
RAW = os.path.join(HERE, "results", "raw")
DU_DATA = os.path.join(HERE, "data", "bigbench_date_understanding.json")


def du_items():
    if not os.path.exists(DU_DATA):
        print(f"[du] downloading BIG-bench Date Understanding -> {DU_DATA}")
        dateund.fetch(DU_DATA)
    items = dateund.load(DU_DATA)
    print(f"[du] {len(items)} questions, oracle-consistent labels: {sum(i['clean'] for i in items)}")
    return items


def du_eval(models, k, outdir, mock=False, raw_dir=None):
    items = du_items()
    results = []
    for mname in models:
        raw = os.path.join(raw_dir or RAW, f"du_{slug(mname)}.jsonl")
        if not os.path.exists(raw):
            sys.exit(f"no Date Understanding outputs for {mname}: {raw}")
        res = dateund.evaluate_model(items, raw, k)
        results.append((mname, res))
        print(f"\n=== Date Understanding: {mname} === (EM all / EM on oracle-consistent labels / AURC / invalid)")
        for n, v in res["methods"].items():
            print(f"{n:8s} {100*v['em']:6.1f} {100*v['em_clean']:6.1f} {100*v['aurc']:6.1f} {100*v['invalid']:6.1f}")
        m = res["methods"]
        print(f"  [{'PASS' if m['CADENCE']['em'] > m['SP']['em'] else 'FAIL'}] CADENCE EM > single prompt EM")
        print(f"  [{'PASS' if m['CADENCE']['em'] > m['SPSC']['em'] else 'FAIL'}] CADENCE EM > self-consistency EM")
        print(f"  [{'PASS' if m['CADENCE']['aurc'] < m['SPSC']['aurc'] else 'FAIL'}] CADENCE AURC < self-consistency AURC")
    dateund.write_report(results, items, outdir, mock)
    print(f"\n[du report] tab_du.tex, macros_du.tex -> {outdir}")


def slug(model):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model)


def ensure_data(scale=1.0):
    if not os.path.exists(DATA):
        items, dropped = bench.generate(scale=scale)
        os.makedirs(os.path.dirname(DATA), exist_ok=True)
        bench.save(items, DATA)
        print(f"[data] wrote {len(items)} items ({dropped} implausible pairs dropped) -> {DATA}")
    return bench.load(DATA)


def subset(items, limit):
    if not limit:
        return items
    uids = sorted({it["uid"] for it in items})[:limit]
    keep = set(uids)
    return [it for it in items if it["uid"] in keep]


def do_eval(models, k, outdir, mock=False, items=None):
    items = items or ensure_data()
    results = []
    for mname in models:
        raw = os.path.join(RAW, f"{slug(mname)}.jsonl")
        if not os.path.exists(raw):
            sys.exit(f"no outputs for {mname}: {raw}")
        res, _ = evaluate.evaluate_model(items, raw, k)
        results.append((mname, res))
        print(f"\n=== {mname} ===")
        print(f"{'method':10s} {'EM':>6s} {'date':>6s} {'hall':>6s} {'cons':>6s} {'AURC':>6s} {'cov@5%':>7s} {'risk@5%':>7s}")
        for n, v in res["methods"].items():
            s5 = v["sgr"]["0.05"]
            print(f"{n:10s} {100*v['em']:6.1f} {100*v['fields']['date']:6.1f} {100*v['hallucinated_date']:6.1f} "
                  f"{100*v['anchor_consistency']:6.1f} {100*v['aurc']:6.1f} {100*s5['coverage']:7.1f} {100*s5['risk']:7.1f}")
        for e in ("0.05", "0.1"):
            g = res["methods"]["CADENCE"]["sgr"][e]
            print(f"CADENCE at eps={float(e):.0%}: coverage {100*g['coverage']:.1f}, mean test risk {100*g['risk']:.1f}, "
                  f"valid share {100*g['valid_rate']:.1f}, splits with commitments {100*g['commit_splits']:.0f}%")
        for b, d in res["diff"].items():
            print(f"EM(CADENCE) - EM({b}) = {100*d[0]:+.1f}  95% cluster CI [{100*d[1]:+.1f}, {100*d[2]:+.1f}]")
        pb = res["methods"]["CADENCE"]["per_batch"]; ps = res["methods"]["SP"]["per_batch"]
        print("EM by batch (SP -> CADENCE): " + ", ".join(f"{b} {100*ps[b]:.1f}->{100*pb[b]:.1f}" for b in sorted(pb)))
        if "SPT" in res["methods"]:
            print(f"reasoning baseline: {res['spt_empty']} requests with no answer after reasoning (counted as failures)")
        print(f"consistency diag (correct at all anchors with greedy LF but not with CADENCE): {res['cons_diag']}")
        for n, c in res["cost"].items():
            print(f"cost {n:8s} latency median {c['lat_median']:.2f}s p95 {c['lat_p95']:.2f}s  tokens/request {c['tokens']:.0f}")
        print("\nClaim checks (the paper's wording assumes all PASS; edit the text for any FAIL):")
        for c, ok in evaluate.claim_checks(res):
            print(f"  [{'PASS' if ok else 'FAIL'}] {c}")
    n_utt = len({it["uid"] for it in items})
    n_anchor = len({it["anchor"] for it in items})
    report.write_all(results, outdir, len(items), n_utt, n_anchor, mock, items)
    print(f"\n[report] tables, macros and figures -> {outdir}")


# tables, macros and figures go next to the paper sources when they exist, else to results/tables
DEFAULT_OUT = (os.path.join(HERE, "paper", "generated") if os.path.isdir(os.path.join(HERE, "paper"))
               else os.path.join(HERE, "results", "tables"))


def main():
    global RAW
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--scale", type=float, default=1.0)
    sub.add_parser("extend", help="append the second batch and the contradictory split to the benchmark")
    q = sub.add_parser("query")
    q.add_argument("--base-url", required=True)
    q.add_argument("--model", required=True)
    q.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    q.add_argument("--k", type=int, default=5)
    q.add_argument("--concurrency", type=int, default=4)
    q.add_argument("--temperature", type=float, default=0.7)
    q.add_argument("--limit-utterances", type=int, default=0, help="quick trial on the first N utterances")
    q.add_argument("--no-json-mode", action="store_true")
    q.add_argument("--max-tokens", type=int, default=400, help="raise for reasoning models that think first")
    q.add_argument("--api", choices=["openai", "ollama"], default="openai",
                   help="ollama = native Ollama API with thinking disabled and a 4k context (recommended for Ollama)")
    q.add_argument("--num-ctx", type=int, default=4096)
    e = sub.add_parser("evaluate")
    e.add_argument("--models", nargs="+", required=True)
    e.add_argument("--k", type=int, default=5)
    e.add_argument("--out", default=DEFAULT_OUT)
    qx = sub.add_parser("query-extra", help="extra baselines: single prompt with reasoning, anchor-free logical form")
    qx.add_argument("--variant", choices=["think", "noanchor"], required=True)
    qx.add_argument("--base-url", required=True)
    qx.add_argument("--model", required=True)
    qx.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    qx.add_argument("--concurrency", type=int, default=4)
    qx.add_argument("--api", choices=["openai", "ollama"], default="ollama")
    qx.add_argument("--max-tokens", type=int, default=0, help="default: 6144 for think, 400 for noanchor")
    qx.add_argument("--num-ctx", type=int, default=0, help="default: 8192 for think, 4096 for noanchor")
    dq = sub.add_parser("du-query", help="BIG-bench Date Understanding (external validation)")
    dq.add_argument("--base-url", required=True)
    dq.add_argument("--model", required=True)
    dq.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    dq.add_argument("--k", type=int, default=5)
    dq.add_argument("--concurrency", type=int, default=4)
    dq.add_argument("--temperature", type=float, default=0.7)
    dq.add_argument("--api", choices=["openai", "ollama"], default="openai")
    dq.add_argument("--max-tokens", type=int, default=200)
    de = sub.add_parser("du-evaluate")
    de.add_argument("--models", nargs="+", required=True)
    de.add_argument("--k", type=int, default=5)
    de.add_argument("--out", default=DEFAULT_OUT)
    sub.add_parser("du-mock")
    mk = sub.add_parser("mock")
    mk.add_argument("--k", type=int, default=5)
    mk.add_argument("--models", type=int, default=1, help="copies of the mock model, to test a multi-model layout")
    a = ap.parse_args()

    if a.cmd == "generate":
        if os.path.exists(DATA):
            os.remove(DATA)
        ensure_data(a.scale)
    elif a.cmd == "extend":
        items = ensure_data()
        new = bench.extension(items)
        if new:
            with open(DATA, "a", encoding="utf-8") as f:
                for it in new:
                    f.write(json.dumps(it, ensure_ascii=False) + "\n")
        print(f"[data] {len(items)} existing + {len(new)} new = {len(items) + len(new)} requests")
    elif a.cmd == "query":
        items = subset(ensure_data(), a.limit_utterances)
        llm.run(items, os.path.join(RAW, f"{slug(a.model)}.jsonl"), a.model, k=a.k, base_url=a.base_url,
                api_key=a.api_key, concurrency=a.concurrency, temperature=a.temperature,
                json_mode=not a.no_json_mode, max_tokens=a.max_tokens, api=a.api, num_ctx=a.num_ctx)
    elif a.cmd == "evaluate":
        do_eval(a.models, a.k, a.out)
    elif a.cmd == "query-extra":
        items = ensure_data()
        from cadence import prompts
        if a.variant == "think":
            # deployed single prompt, greedy, with the model's reasoning mode switched ON
            jobs = [(it, "abs_think", "g") for it in items]
            fn = lambda mode, it: prompts.messages("abs", it["text"], it["anchor"])
            mt, ctx, think = a.max_tokens or 6144, a.num_ctx or 8192, True
        else:
            # logical form without today's date in the prompt: one call per utterance
            reps = {}
            for it in items:
                reps.setdefault(it["uid"], it)
            jobs = [(it, "dsl_noanchor", "g") for it in reps.values()]
            fn = lambda mode, it: prompts.messages("dsl", it["text"], it["anchor"], no_anchor=True)
            mt, ctx, think = a.max_tokens or 400, a.num_ctx or 4096, False
        llm.run(items, os.path.join(RAW, f"{slug(a.model)}.jsonl"), a.model, base_url=a.base_url,
                api_key=a.api_key, concurrency=a.concurrency, max_tokens=mt, api=a.api, num_ctx=ctx,
                messages_fn=fn, jobs=jobs, think=think)
    elif a.cmd == "du-query":
        items = du_items()
        llm.run(items, os.path.join(RAW, f"du_{slug(a.model)}.jsonl"), a.model, k=a.k, base_url=a.base_url,
                api_key=a.api_key, concurrency=a.concurrency, temperature=a.temperature, max_tokens=a.max_tokens,
                api=a.api, messages_fn=dateund.messages)
    elif a.cmd == "du-evaluate":
        du_eval(a.models, a.k, a.out)
    elif a.cmd == "du-mock":
        raw_dir = os.path.join(HERE, "results_mock", "raw")
        shutil.rmtree(raw_dir, ignore_errors=True)
        items = du_items()
        llm.run(items, os.path.join(raw_dir, "du_mock.jsonl"), "mock", k=5, mock=True, progress=False,
                messages_fn=dateund.messages, mock_fn=dateund.mock_fn)
        du_eval(["mock"], 5, os.path.join(HERE, "results_mock"), mock=True, raw_dir=raw_dir)
    elif a.cmd == "mock":
        RAW = os.path.join(HERE, "results_mock", "raw")
        shutil.rmtree(RAW, ignore_errors=True)
        items = ensure_data()
        llm.run(items, os.path.join(RAW, "mock.jsonl"), "mock", k=a.k, mock=True, progress=False)
        reps = {}
        for it in items:
            reps.setdefault(it["uid"], it)
        llm.run(items, os.path.join(RAW, "mock.jsonl"), "mock", mock=True, progress=False,
                jobs=[(it, "abs_think", "g") for it in items] + [(it, "dsl_noanchor", "g") for it in reps.values()])
        names = ["mock"]
        for extra in range(2, a.models + 1):   # copies only exercise the multi-model layout
            shutil.copy(os.path.join(RAW, "mock.jsonl"), os.path.join(RAW, f"mock{extra}.jsonl"))
            names.append(f"mock{extra}")
        do_eval(names, a.k, os.path.join(HERE, "results_mock"), mock=True, items=items)


if __name__ == "__main__":
    main()
