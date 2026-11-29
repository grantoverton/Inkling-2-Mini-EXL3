#!/usr/bin/env python3
"""decode_think.py BASE DOMAIN N REPS OUT: the board's decode method (protocol think-high-v1).

Thinking ON at the model's default effort ("high" = 0.9): the server must be started WITHOUT --no-thinking.
Greedy (temperature 0) so token_sha compares across arms; max_tokens 512 (reasoning + answer).
Each rep sends N concurrent chat requests; stream i of rep r takes prompt (r*N + i) % 8 of DOMAIN
(code / prose / chat) from configs/decode-prompts.json. Per-stream decode tok/s from the tensorfold block;
aggregate = completion tokens / batch wall. Board cells (decode_per_stream / decode_total) pool the three
domains: run all three, per-stream = median over all requests, total = summed tokens / summed wall.
"""
import json, sys, time, threading, urllib.request, urllib.error, statistics, os

BASE, DOMAIN, N, REPS, OUT = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
MODEL = os.environ.get("BENCH_MODEL", "Inkling-2-Mini-EXL3")
MAXTOK = int(os.environ.get("BENCH_MAX_TOKENS", "512"))
TEMP = float(os.environ.get("BENCH_TEMPERATURE", "0"))  # 0 = greedy (the board); 1.0 = sampled
THINK = os.environ.get("BENCH_THINKING", "1")  # "0" sends reasoning_effort=none (thinking off)
PROMPTS = json.load(open(os.environ.get("BENCH_PROMPTS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "configs", "decode-prompts.json"))))[DOMAIN]

def ask(idx, prompt):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": MAXTOK,
            "temperature": TEMP, "reasoning_effort": os.environ.get("BENCH_EFFORT", "high"), "stream": False}
    if THINK == "0":
        body["reasoning_effort"] = "none"
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    status, payload, retries = -1, b"", 0
    for attempt in range(9):
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                status, payload = r.status, r.read()
        except urllib.error.HTTPError as e:
            status, payload = e.code, e.read()
        except Exception as e:
            status, payload = -1, str(e).encode()[:200]
        blob = payload.decode("utf-8", "replace")
        retryable = status == 503 or status == -1 or "memory_pressure" in blob or "critical memory pressure" in blob
        if not retryable or attempt == 8:
            break
        retries += 1
        time.sleep(15 + attempt * 5 + (idx % 7))
    wall = time.time() - t0
    rec = {"prompt_idx": idx, "status": status, "wall": round(wall, 3), "retries": retries}
    try:
        j = json.loads(payload)
    except Exception:
        rec["error"] = "bad json"
        return rec
    if status != 200:
        rec["error"] = str(j.get("error", j))[:200]
        return rec
    tf = j.get("tensorfold") or {}
    spec = j.get("speculative") or {}
    rec["completion_tokens"] = j["usage"]["completion_tokens"]
    rec["prompt_tokens"] = j["usage"]["prompt_tokens"]
    rec["finish"] = j["choices"][0].get("finish_reason")
    rec["token_sha"] = (j.get("token_sha") or tf.get("token_sha") or "")
    rec["tok_s"] = tf.get("tokens_per_second")
    rec["tf_seconds"] = tf.get("seconds")
    rec["prefill_seconds"] = tf.get("prefill_seconds")
    rec["drafted"] = spec.get("drafted") if spec.get("drafted") is not None else tf.get("drafted")
    rec["accepted"] = spec.get("accepted") if spec.get("accepted") is not None else tf.get("accepted")
    rec["rounds"] = spec.get("rounds")
    rec["spec_keys"] = sorted(spec.keys())
    if not rec["tok_s"]:
        ct = rec["completion_tokens"]
        dec = (tf.get("seconds") or wall) - (tf.get("prefill_seconds") or 0)
        rec["tok_s"] = (ct - 1) / max(dec, 0.01) if ct > 1 else 0.0
        rec["tok_s_fallback"] = True
    rec["tok_s"] = round(rec["tok_s"], 3)
    return rec

def cell(rep):
    results = [None] * N
    def worker(i):
        idx = (rep * N + i) % len(PROMPTS)
        results[i] = ask(idx, PROMPTS[idx])
    t0 = time.time()
    ts = [threading.Thread(target=worker, args=(i,)) for i in range(N)]
    for t in ts: t.start()
    for t in ts: t.join()
    wall = time.time() - t0
    ok = [r for r in results if r and r.get("status") == 200]
    toks = sum(r.get("completion_tokens") or 0 for r in ok)
    agg = round(toks / wall, 3)
    tps = [r["tok_s"] for r in ok]
    # identity: aggregate can never exceed the sum of the per-stream rates (5% slack for prefill accounting)
    ident_ok = (not tps) or agg <= sum(tps) * 1.05
    return {"rep": rep, "t_start": t0, "wall": round(wall, 3), "tokens": toks, "ok": len(ok), "of": N,
            "agg_tok_s": agg, "identity_ok": ident_ok, "retried": sum(r.get("retries", 0) for r in results),
            "streams": results}

load0 = os.getloadavg(); tstart = time.time()
cells = [cell(r) for r in range(REPS)]
load1 = os.getloadavg()
allreq = [s for c in cells for s in c["streams"] if s.get("status") == 200]
tps = [s["tok_s"] for s in allreq]
okc = [c for c in cells if c["ok"] == N]
dr = sum(s.get("drafted") or 0 for s in allreq); ac = sum(s.get("accepted") or 0 for s in allreq)
rd = [s.get("rounds") for s in allreq]
rounds = sum(rd) if rd and all(isinstance(x, (int, float)) for x in rd) else None
toks = sum(s["completion_tokens"] for s in allreq)
summary = {"domain": DOMAIN, "n": N, "reps": REPS, "max_tokens": MAXTOK, "temperature": TEMP, "thinking": THINK, "base": BASE,
           "t_start": tstart, "t_end": time.time(), "load_start": load0, "load_end": load1,
           "requests_ok": len(allreq), "requests": N * REPS,
           "stream_med": round(statistics.median(tps), 3) if tps else 0,
           "stream_min": min(tps) if tps else 0, "stream_max": max(tps) if tps else 0,
           "agg_med": round(statistics.median(c["agg_tok_s"] for c in okc), 3) if okc else 0,
           "agg_all": [c["agg_tok_s"] for c in cells],
           "identity_ok": all(c["identity_ok"] for c in cells),
           "tokens": toks, "drafted": dr, "accepted": ac, "rounds": rounds,
           "acc_rate": round(ac / dr, 4) if dr else None,
           "tok_per_round": round(toks / rounds, 3) if rounds else None,
           "retried": sum(c["retried"] for c in cells),
           "shas": {"%d.%d" % (c["rep"], i): s.get("token_sha", "") for c in cells for i, s in enumerate(c["streams"])},
           "sha_set": sorted({s.get("token_sha", "")[:16] for s in allreq}),
           "cells": cells}
tmp = OUT + ".new"
with open(tmp, "w") as f:
    json.dump(summary, f, indent=1)
os.replace(tmp, OUT)
print("SUMMARY " + json.dumps({k: summary[k] for k in ("domain", "n", "requests_ok", "stream_med", "stream_min", "agg_med", "identity_ok", "drafted", "accepted", "rounds", "tok_per_round", "retried", "load_start", "load_end")}))
