#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inkling2_exl3 import data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    from mlx_lm.utils import load

    print("loading tokenizer")
    _model, tokenizer = None, None
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)

    eval_rows = {}
    calib_rows = {}

    print("eval: chat (ultrachat test_sft)")
    eval_rows["chat"] = data.build_chat(tokenizer, "test_sft", data.DOMAINS["chat"][0])
    print("calib: chat (ultrachat train_sft)")
    calib_rows["chat"] = data.build_chat(tokenizer, "train_sft", data.DOMAINS["chat"][1])

    print("eval: code (last 2000)")
    n = 20000
    from datasets import load_dataset

    code_len = load_dataset("m-a-p/CodeFeedback-Filtered-Instruction", split="train").num_rows
    eval_rows["code"] = data.build_code(
        tokenizer, code_len - 2000, code_len, data.DOMAINS["code"][0])
    calib_rows["code"] = data.build_code(tokenizer, 0, 20000, data.DOMAINS["code"][1])

    print("tools")
    tools_len = load_dataset("glaiveai/glaive-function-calling-v2", split="train").num_rows
    eval_rows["tools"] = data.build_tools(
        tools_len - 2000, tools_len, data.DOMAINS["tools"][0], tokenizer)
    calib_rows["tools"] = data.build_tools(0, 20000, data.DOMAINS["tools"][1], tokenizer)

    print("wiki")
    eval_rows["wiki"] = data.build_wiki(tokenizer, "test", data.DOMAINS["wiki"][0])
    calib_rows["wiki"] = data.build_wiki(tokenizer, "train", data.DOMAINS["wiki"][1])

    print("multilingual")
    eval_rows["multilingual"] = data.build_multilingual(
        tokenizer, 1000, 2000, data.DOMAINS["multilingual"][0])
    calib_rows["multilingual"] = data.build_multilingual(
        tokenizer, 0, 1000, data.DOMAINS["multilingual"][1])

    # self rows: reference-model self-generations
    print("loading model for self-generation rows")
    model, _tok = load(args.model_dir)
    eval_prompts = data.user_prompts("eval", data.DOMAINS["self"][0])
    eval_rows["self"] = data.build_self(tokenizer, model, eval_prompts, data.DOMAINS["self"][0], "eval")
    calib_prompts = data.user_prompts("calib", data.DOMAINS["self"][1])
    calib_rows["self"] = data.build_self(tokenizer, model, calib_prompts, data.DOMAINS["self"][1], "calib")

    for name, (ne, nc) in data.DOMAINS.items():
        ge, gc = len(eval_rows[name].rows), len(calib_rows[name].rows)
        print(f"  {name}: eval {ge}/{ne} calib {gc}/{nc}")
        if ge < ne or gc < nc:
            raise SystemExit(f"domain {name} underfilled: eval {ge}/{ne} calib {gc}/{nc}")

    out = Path(args.out_dir)
    m_eval = data.write_split(eval_rows, out / "eval", {d: n[0] for d, n in data.DOMAINS.items()})
    m_calib = data.write_split(calib_rows, out / "calib", {d: n[1] for d, n in data.DOMAINS.items()})
    ok = data.check_disjoint(m_eval, m_calib)
    print(f"eval rows={m_eval['n_rows']} calib rows={m_calib['n_rows']} disjoint={ok}")
    for r in m_eval["rows"]:
        print("  eval", r["domain"], r["sha256"][:12])


if __name__ == "__main__":
    main()
