#!/usr/bin/env python3
"""prefill_real.py BASE NTOK REPS N [OUT.jsonl]: the board's prefill and time-to-first-token method (real-text-v1).

N concurrent cold prompts of about NTOK tokens each, cut from the fixed real-text set in BENCH_PREFILL_TEXT_DIR (default scripts/bench/prefill-text/)
(repo prose and engine source). Stream i in rep r starts at text (i + r * N) of the rotation, so streams in one
rep read different text and every rep differs. A unique first line keeps any prompt cache from matching.
Random-word prompts are not used: they route to about 36 of 128 experts per layer where real text routes to
about 110 (#83), which changes prefill cost.

Per request: prompt tokens, prefill seconds, time to first token, wall, token_sha. Per rep: total prompt
tokens / wall of the batch. Summary line: medians for the board.
  prefill_tps (1 stream)  = median over reps of prompt tokens / prefill seconds
  prefill_tps (N streams) = median over reps of total prompt tokens / batch wall
  ttft_ms                 = median over all requests of time to first token
"""
import json, os, statistics as S, sys, threading, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
TEXT_DIR = os.environ.get("BENCH_PREFILL_TEXT_DIR", os.path.join(HERE, "prefill-text"))
TEXTS = sorted(os.path.join(TEXT_DIR, f) for f in os.listdir(TEXT_DIR))
CORPUS = [open(p, encoding="utf-8", errors="replace").read() for p in TEXTS]
CHARS_PER_TOKEN = 3.2  # measured roughly on this set; the reported rate uses the server's own prompt count


def prompt(start, ntok, tag):
    want = int(ntok * CHARS_PER_TOKEN)
    out, i = [], start
    while sum(map(len, out)) < want:
        out.append(CORPUS[i % len(CORPUS)])
        i += 1
    return f"Request {tag}. Read the following.\n" + "".join(out)[:want]


def ask(base, text, out, i):
    body = {"model": os.environ.get("BENCH_MODEL", "Inkling-2-Mini-EXL3"), "prompt": text, "max_tokens": 4,
            "temperature": 0, "stream": False}
    req = urllib.request.Request(base + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    j = json.loads(urllib.request.urlopen(req, timeout=900).read())
    tf = j.get("tensorfold") or {}
    out[i] = {"ptok": j["usage"]["prompt_tokens"], "prefill_s": tf.get("prefill_seconds"),
              "ttft_s": tf.get("time_to_first_token"), "wall": round(time.time() - t0, 3),
              "sha": (j.get("token_sha") or tf.get("token_sha") or "")[:12]}


def main():
    base, ntok, reps, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    dest = open(sys.argv[5], "a") if len(sys.argv) > 5 else None
    rates, ttfts = [], []
    for r in range(reps):
        res = [None] * n
        # The tag is unique per (rep, stream) but identical across runs, so token_sha compares across arms.
        ts = [threading.Thread(target=ask, args=(base, prompt(i + r * n, ntok, f"{ntok}-{n}-{r}-{i}"), res, i))
              for i in range(n)]
        t0 = time.time()
        [t.start() for t in ts]
        [t.join() for t in ts]
        wall = time.time() - t0
        tok = sum(x["ptok"] for x in res)
        rate = tok / res[0]["prefill_s"] if n == 1 and res[0]["prefill_s"] else tok / wall
        rates.append(rate)
        ttfts += [x["ttft_s"] * 1e3 for x in res if x["ttft_s"]]
        line = {"ntok": ntok, "n": n, "rep": r, "tokens": tok, "wall": round(wall, 3), "prefill_tps": round(rate, 1),
                "requests": res}
        print(json.dumps(line), flush=True)
        if dest:
            dest.write(json.dumps(line) + "\n")
    summ = {"ntok": ntok, "n": n, "reps": reps, "prefill_tps_med": round(S.median(rates), 1),
            "ttft_ms_med": round(S.median(ttfts), 1) if ttfts else None, "load": os.getloadavg()}
    print("SUMMARY " + json.dumps(summ), flush=True)
    if dest:
        dest.write("SUMMARY " + json.dumps(summ) + "\n")


if __name__ == "__main__":
    main()
