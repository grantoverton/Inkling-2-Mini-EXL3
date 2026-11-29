#!/usr/bin/env python3
"""pool_decode_think.py DIR: pool think-high-v1 decode arm files into board-cell arguments.

Expects DIR/{arm}-{code,prose,chat}-n{1,2,4,8}.json. POOL_ARMS selects the arm prefixes;
the default is "A1 C1 A3 C3". Arms beginning with A form the control group and arms beginning
with C form the candidate group, matching the board's control/candidate/control harness.
"""
import json
import os
import statistics
import sys

D = sys.argv[1]
ARMS = os.environ.get("POOL_ARMS", "A1 C1 A3 C3").split()
DOM = ("code", "prose", "chat")
NS = (1, 2, 4, 8)
J = {(a, d, n): json.load(open("%s/%s-%s-n%d.json" % (D, a, d, n))) for a in ARMS for d in DOM for n in NS}


def cell(arms, doms, n):
    tps, tok, wall = [], 0, 0.0
    for a in arms:
        for d in doms:
            j = J[(a, d, n)]
            for c in j["cells"]:
                wall += c["wall"]
                tok += c["tokens"]
                tps += [s["tok_s"] for s in c["streams"] if s.get("status") == 200]
    return round(statistics.median(tps), 2), round(tok / wall, 2), min(tps), len(tps), tok, round(wall, 3)


out = {"arms": ARMS, "cells": {}}
print("requests ok:", {a: "%d/%d" % (sum(J[(a, d, n)]["requests_ok"] for d in DOM for n in NS), sum(J[(a, d, n)]["requests"] for d in DOM for n in NS)) for a in ARMS})
print("identity_ok (agg <= sum per-stream):", all(J[k]["identity_ok"] for k in J), " retried:", sum(J[k]["retried"] for k in J))
loads = [J[k]["load_start"][0] for k in J] + [J[k]["load_end"][0] for k in J]
print("loadavg(1m) range over all cells: %.2f-%.2f" % (min(loads), max(loads)))
bad = 0
total = 0
for d in DOM:
    for n in NS:
        ref = J[(ARMS[0], d, n)]["shas"]
        for k, v in ref.items():
            total += 1
            if not v or any(J[(a, d, n)]["shas"].get(k) != v for a in ARMS):
                bad += 1
print("token_sha: %d of %d outputs identical across %s" % (total - bad, total, "/".join(ARMS)))
out["sha_total"] = total
out["sha_bad"] = bad
groups = {"A": [a for a in ARMS if a.startswith("A")], "C": [a for a in ARMS if a.startswith("C")]}
print("\npooled (code+prose+chat):")
for n in NS:
    for a in ARMS:
        out["cells"]["%s:%d" % (a, n)] = cell([a], DOM, n)
    for g, arms in groups.items():
        if arms:
            out["cells"]["%s:%d" % (g, n)] = cell(arms, DOM, n)
    ca = cell(groups["A"], DOM, n)
    cc = cell(groups["C"], DOM, n)
    print("| %d | %.2f / %.2f | %.2f / %.2f | %+.1f%% | %+.1f%% |" % (n, ca[0], ca[1], cc[0], cc[1], (cc[0] / ca[0] - 1) * 100, (cc[1] / ca[1] - 1) * 100))
print("\nper-domain per-stream / total:")
for d in DOM:
    print("  %-5s " % d + "  ".join(
        "n=%d %.2f/%.2f vs %.2f/%.2f" % (
            n,
            cell(groups["A"], [d], n)[0], cell(groups["A"], [d], n)[1],
            cell(groups["C"], [d], n)[0], cell(groups["C"], [d], n)[1],
        ) for n in NS))
    for n in NS:
        out["cells"]["A:%s:%d" % (d, n)] = cell(groups["A"], [d], n)
        out["cells"]["C:%s:%d" % (d, n)] = cell(groups["C"], [d], n)


def board_args(group):
    parts = []
    for n in NS:
        pooled = out["cells"]["%s:%d" % (group, n)]
        ctrl = out["cells"]["A:%d" % n]
        suffix = ":%.2f" % ctrl[0] if group == "C" else ""
        parts.append("--cell decode_per_stream:%d:%.2f%s" % (n, pooled[0], suffix))
        suffix = ":%.2f" % ctrl[1] if group == "C" else ""
        parts.append("--cell decode_total:%d:%.2f%s" % (n, pooled[1], suffix))
        for d in DOM:
            vals = out["cells"]["%s:%s:%d" % (group, d, n)]
            base = out["cells"]["A:%s:%d" % (d, n)]
            suffix = ":%.2f" % base[0] if group == "C" else ""
            parts.append("--cell decode_%s_per_stream:%d:%.2f%s" % (d, n, vals[0], suffix))
            suffix = ":%.2f" % base[1] if group == "C" else ""
            parts.append("--cell decode_%s_total:%d:%.2f%s" % (d, n, vals[1], suffix))
    return " ".join(parts)


print("\nboard cells:")
print("A: " + board_args("A"))
print("C: " + board_args("C"))
json.dump(out, open(D + "/pooled.json.new", "w"), indent=1)
os.replace(D + "/pooled.json.new", D + "/pooled.json")
