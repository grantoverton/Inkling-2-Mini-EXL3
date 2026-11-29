"""Calibration/eval data builder: disjoint, domain-covered, exact 2048-token rows."""

import hashlib
import json
from pathlib import Path

import numpy as np

DOMAINS = {
    "chat": (12, 60),
    "code": (12, 60),
    "tools": (6, 30),
    "wiki": (9, 50),
    "multilingual": (6, 30),
    "self": (3, 20),
}
ROW_TOKENS = 2048
SEED = 0


def sha_tokens(ids):
    return hashlib.sha256(np.asarray(ids, dtype=np.int64).tobytes()).hexdigest()


class RowBuilder:
    """Packs concatenated documents into exact-2048-token rows."""

    def __init__(self, domain):
        self.domain = domain
        self.buf = []
        self.buf_docs = []
        self.rows = []

    def feed(self, ids, doc_id):
        while len(ids) > 0:
            need = ROW_TOKENS - len(self.buf)
            take = ids[:need]
            ids = ids[need:]
            self.buf += take
            if doc_id not in self.buf_docs:
                self.buf_docs.append(doc_id)
            if len(self.buf) == ROW_TOKENS:
                self.rows.append((self.buf, self.buf_docs))
                self.buf = []
                self.buf_docs = []

    def emit(self, count):
        return self.rows[:count]


def _ids(x):
    return x["input_ids"] if not isinstance(x, list) else x


def chat_ids(tokenizer, messages):
    return _ids(
        tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    )


def _chat_pool_split(tokenizer, name, split, ds, conf, doc_id_fn, render_fn):
    rb = RowBuilder(name)
    for i, rec in enumerate(ds):
        try:
            ids = render_fn(rec)
        except Exception:
            continue
        if not ids:
            continue
        rb.feed(ids, doc_id_fn(i, rec))
        if len(rb.rows) >= (DOMAINS[name][0] if "eval" in split else DOMAINS[name][1]):
            break
    return rb


def _hf_load(name, *args, **kw):
    from datasets import load_dataset

    return load_dataset(name, *args, **kw)


def build_chat(tokenizer, split, count):
    ds = _hf_load("HuggingFaceH4/ultrachat_200k", split=split)
    rb = RowBuilder("chat")
    for i, rec in enumerate(ds):
        try:
            ids = chat_ids(tokenizer, rec["messages"])
        except Exception:
            continue
        rb.feed(ids, f"ultrachat_200k/{split}/{i}")
        if len(rb.rows) >= count:
            break
    return rb


def build_code(tokenizer, idx_lo, idx_hi, count):
    ds = _hf_load("m-a-p/CodeFeedback-Filtered-Instruction", split="train")
    rb = RowBuilder("code")
    n = 0
    for i in range(idx_lo, min(idx_hi, len(ds))):
        rec = ds[i]
        try:
            ids = chat_ids(
                tokenizer,
                [
                    {"role": "user", "content": rec["query"]},
                    {"role": "assistant", "content": rec["answer"]},
                ],
            )
        except Exception:
            continue
        rb.feed(ids, f"codefeedback/train/{i}")
        n += 1
        if len(rb.rows) >= count:
            break
    return rb


def build_tools(idx_lo, idx_hi, count, tokenizer):
    ds = _hf_load("glaiveai/glaive-function-calling-v2", split="train")
    rb = RowBuilder("tools")
    for i in range(idx_lo, min(idx_hi, len(ds))):
        ids = tokenizer.encode(ds[i]["chat"])
        if not ids:
            continue
        rb.feed(ids, f"glaive-fc-v2/train/{i}")
        if len(rb.rows) >= count:
            break
    return rb


def build_wiki(tokenizer, split, count):
    ds = _hf_load("Salesforce/wikitext", "wikitext-103-raw-v1", split=split)
    rb = RowBuilder("wiki")
    for i, rec in enumerate(ds):
        text = rec["text"].strip()
        if not text or text.startswith("="):
            continue
        ids = tokenizer.encode(text)
        rb.feed(ids, f"wikitext-103/{split}/{i}")
        if len(rb.rows) >= count:
            break
    return rb


def build_multilingual(tokenizer, art_lo, art_hi, count):
    rb = RowBuilder("multilingual")
    langs = ["de", "zh", "es", "ja", "fr"]
    per = -(-count // len(langs))
    for lang in langs:
        rows_before = len(rb.rows)
        ds = _hf_load("wikimedia/wikipedia", f"20231101.{lang}", split="train", streaming=True)
        for i, rec in enumerate(ds):
            if i < art_lo:
                continue
            if i >= art_hi or len(rb.rows) - rows_before >= per:
                break
            ids = tokenizer.encode(rec["text"])
            rb.feed(ids, f"wikipedia-20231101.{lang}/train/{i}")
    return rb


def build_self(tokenizer, model, prompt_texts, count, tag):
    """Rows from the reference model's own generations (temp 1.0)."""
    import mlx.core as mx
    from mlx_lm.generate import generate_step
    from mlx_lm.sample_utils import make_sampler

    rb = RowBuilder("self")
    j = [0]
    it = iter(prompt_texts)
    pending = []
    while len(rb.rows) < count:
        if not pending:
            try:
                prompt = next(it)
            except StopIteration:
                break
            ids = _ids(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=True,
                    add_generation_prompt=True,
                )
            )
            gen = []
            sampler = make_sampler(temp=1.0)
            for tok, _n in generate_step(
                mx.array(ids), model, max_tokens=ROW_TOKENS, sampler=sampler
            ):
                gen.append(int(tok))
            pending = [ids + gen]
            j[0] += 1
        rb.feed(pending.pop(0), f"self/{tag}-gen{j[0] - 1}")
    return rb


def user_prompts(pool, n):
    """User-prompt texts for self-generation. pool in {"eval","calib"}."""
    prompts = []
    split = "test_sft" if pool == "eval" else "train_sft"
    ds = _hf_load("HuggingFaceH4/ultrachat_200k", split=split)
    for i, rec in enumerate(ds):
        if len(prompts) >= n:
            break
        if rec["messages"] and rec["messages"][0]["role"] == "user":
            prompts.append(rec["messages"][0]["content"])
    return prompts


def _write_rows(rows_by_domain, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"row_tokens": ROW_TOKENS, "seed": SEED, "rows": []}
    lines = []
    for domain, rows in rows_by_domain.items():
        for toks, docs in rows:
            manifest["rows"].append(
                {
                    "domain": domain,
                    "documents": docs,
                    "sha256": sha_tokens(toks),
                }
            )
            lines.append(json.dumps({"domain": domain, "documents": docs, "token_ids": toks}))
    manifest["n_rows"] = len(manifest["rows"])
    manifest["total_tokens"] = manifest["n_rows"] * ROW_TOKENS
    m_bytes = json.dumps(manifest, indent=2).encode()
    manifest["manifest_sha256"] = hashlib.sha256(m_bytes).hexdigest()
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (out_dir / "rows.jsonl").write_text("\n".join(lines) + "\n")
    return manifest


def write_split(rows_by_domain, out_dir, counts=None):
    rows = {}
    for domain, rb in rows_by_domain.items():
        r = rb.rows if hasattr(rb, "rows") else rb
        rows[domain] = r[: counts[domain]] if counts else r
    return _write_rows(rows, out_dir)


def rewrite_split(rows_jsonl, out_dir, counts):
    """Trim an existing rows.jsonl to exact per-domain counts and rewrite."""
    rows = {}
    for line in Path(rows_jsonl).read_text().splitlines():
        r = json.loads(line)
        rows.setdefault(r["domain"], []).append((r["token_ids"], r["documents"]))
    return _write_rows(
        {d: v[: counts.get(d, len(v))] for d, v in rows.items()}, out_dir
    )


def check_disjoint(manifest_a, manifest_b):
    a = {d for r in manifest_a["rows"] for d in r["documents"]}
    b = {d for r in manifest_b["rows"] for d in r["documents"]}
    return a.isdisjoint(b)
