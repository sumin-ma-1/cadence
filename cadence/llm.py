"""Query an OpenAI-compatible chat endpoint (OpenAI, Ollama /v1, vLLM, ...)
for every (item, mode, sample) and cache raw outputs as JSONL.

Standard library only, so it runs on any machine with Python >= 3.9.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

from . import frame as F
from . import prompts

MODES = ("abs", "dsl")


def job_keys(items, k: int):
    for it in items:
        for mode in MODES:
            yield it, mode, "g"
            for i in range(k):
                yield it, mode, f"s{i}"


def _key(model, it, mode, idx):
    return hashlib.sha1(f"{model}|{mode}|{it['id']}|{idx}".encode()).hexdigest()[:16]


def load_cache(path):
    cache = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r.get("content"):  # failed or empty calls are retried on the next run
                        cache[r["key"]] = r
    return cache


class Client:
    def __init__(self, base_url, model, api_key="", json_mode=True, timeout=300, max_tokens=400,
                 api="openai", num_ctx=4096, think=False):
        self.api = api
        base = base_url.rstrip("/")
        if api == "ollama":
            base = base[:-3] if base.endswith("/v1") else base
            self.url = base + "/api/chat"
        else:
            self.url = base + "/chat/completions"
        self.model, self.key, self.json_mode = model, api_key, json_mode
        self.timeout, self.max_tokens, self.num_ctx, self.think = timeout, max_tokens, num_ctx, think

    def chat(self, msgs, temperature, seed):
        if self.api == "ollama":
            return self._chat_ollama(msgs, temperature, seed)
        return self._chat_openai(msgs, temperature, seed)

    def _chat_ollama(self, msgs, temperature, seed):
        """Native Ollama API: reasoning ("thinking") disabled, small context window."""
        body = {"model": self.model, "messages": msgs, "stream": False, "think": self.think,
                "options": {"temperature": temperature, "seed": seed, "num_predict": self.max_tokens,
                            "num_ctx": self.num_ctx}}
        if self.json_mode:
            body["format"] = "json"
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            data = json.loads(r.read().decode())
        return (data["message"].get("content"), time.time() - t0,
                data.get("prompt_eval_count"), data.get("eval_count"))

    def _chat_openai(self, msgs, temperature, seed):
        body = {"model": self.model, "messages": msgs, "temperature": temperature,
                "max_tokens": self.max_tokens, "seed": seed}
        if self.json_mode:
            body["response_format"] = {"type": "json_object"}
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json",
                                              **({"Authorization": f"Bearer {self.key}"} if self.key else {})})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            data = json.loads(r.read().decode())
        usage = data.get("usage") or {}
        return (data["choices"][0]["message"].get("content"),
                time.time() - t0, usage.get("prompt_tokens"), usage.get("completion_tokens"))


# ------------------------------------------------------------------ mock (pipeline test only)
MOCK_P = {"abs": {"abs": .08, "relday": .10, "week": .30, "bare": .18, "month": .40, "time": .20,
                  "range": .22, "multiday": .30, "recur": .40, "remind": .20, "underspec": .25, "conflict": .7},
          "dsl": {"abs": .05, "relday": .05, "week": .10, "bare": .08, "month": .15, "time": .12,
                  "range": .15, "multiday": .15, "recur": .25, "remind": .15, "underspec": .25, "conflict": .7}}


def mock_chat(it, mode, idx):
    """Synthetic noisy model. Its numbers are meaningless and must never be reported."""
    rnd = random.Random(f"{it['id']}|{mode}|{idx}")
    mode = mode.split("_")[0]
    p = MOCK_P[mode][it["category"]] * (0.7 if idx == "g" else 1.0)
    gold = F.from_json(it["gold"])
    if rnd.random() >= p:
        out = it["ref_prog"] if mode == "dsl" else F.to_abs_output(gold)
        return json.dumps(out, ensure_ascii=False), 0.0, 0, 0
    if gold == F.ASK:
        d = dt.date.fromisoformat(it["anchor"]) + dt.timedelta(days=rnd.choice([0, 1, 7]))
        return json.dumps({"ask": False, "title": "x", "due": d.isoformat()}), 0.0, 0, 0
    out = F.to_abs_output(gold)
    shift = rnd.choice([1, -1, 7, -7, 2])
    out["due"] = (dt.date.fromisoformat(out["due"]) + dt.timedelta(days=shift)).isoformat()
    if rnd.random() < 0.3 and out.get("due_time"):
        h = int(out["due_time"][:2])
        out["due_time"] = f"{(h + 12) % 24:02d}{out['due_time'][2:]}"
    if rnd.random() < 0.1:
        return "not json", 0.0, 0, 0
    return json.dumps(out, ensure_ascii=False), 0.0, 0, 0


# ------------------------------------------------------------------ runner
def run(items, out_path, model, k=5, base_url=None, api_key="", concurrency=4, temperature=0.7,
        json_mode=True, mock=False, retries=3, progress=True, max_tokens=400, api="openai", num_ctx=4096,
        messages_fn=None, mock_fn=None, jobs=None, think=False):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    cache = load_cache(out_path)
    all_jobs = list(jobs) if jobs is not None else list(job_keys(items, k))
    todo = [(it, m, i) for it, m, i in all_jobs if _key(model, it, m, i) not in cache]
    # same (mode, anchor) back to back -> identical system prompt -> server-side prefix cache reuse
    todo.sort(key=lambda j: (j[1], j[0].get("anchor") or "", j[0]["id"], j[2]))
    total = len(all_jobs)
    print(f"[run] {total} calls total, {total - len(todo)} cached, {len(todo)} to go")
    if not todo:
        return
    client = None if mock else Client(base_url, model, api_key, json_mode and not think,
                                      timeout=1200 if think else 300, max_tokens=max_tokens, api=api,
                                      num_ctx=num_ctx, think=think)
    # with reasoning on, no JSON grammar is imposed (Ollama versions differ in how they combine the two);
    # the answer is extracted from the final message as for every other system
    lock = threading.Lock()
    done = [0]
    warned = [False]

    def work(job):
        it, mode, idx = job
        msgs = messages_fn(mode, it) if messages_fn else prompts.messages(mode, it["text"], it["anchor"])
        temp = 0.0 if idx == "g" else temperature
        seed = 0 if idx == "g" else int(idx[1:]) + 1
        err = None
        for attempt in range(retries):
            try:
                if mock:
                    content, lat, pt, ct = (mock_fn or mock_chat)(it, mode, idx)
                else:
                    content, lat, pt, ct = client.chat(msgs, temp, seed)
                break
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError, OSError) as e:
                err = repr(e)
                time.sleep(2 ** attempt)
        else:
            content, lat, pt, ct = None, None, None, None
        rec = {"key": _key(model, it, mode, idx), "id": it["id"], "mode": mode, "idx": idx,
               "content": content, "latency": lat, "prompt_tokens": pt, "completion_tokens": ct,
               "error": err if content is None else None, "final": content is None}
        with lock:
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done[0] += 1
            if content is None:
                print(f"[run] call failed ({it['id']} {mode} {idx}): {err}", flush=True)
            elif not content.strip() and not warned[0]:
                warned[0] = True
                print("[run] WARNING: empty answer (the model may be spending all tokens on reasoning). "
                      "For Ollama use --api ollama; otherwise raise --max-tokens. Stop with Ctrl+C.", flush=True)
            if progress and (done[0] % 50 == 0 or done[0] == len(todo)):
                print(f"[run] {done[0]}/{len(todo)}", flush=True)

    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(work, j) for j in todo]
        for f in as_completed(futs):
            f.result()
