"""Build the fixed inputs for the weekend test.

Writes, as token ids so tokenization can never differ between runs:
  data/prompts.jsonl      200 chat prompts of mixed length. Every one starts
                          with the same ~1,500-token system message, which is
                          what gives run D its prefix-cache hits.
  data/long_context.json  one 32,000-token prompt for run E.

Source text is the Dolly 15k dataset (CC BY-SA 3.0), shuffled with a fixed seed.
The data/ folder is not committed; this script recreates it byte for byte, and
every result records the files' sha256.
"""

import json
import random

from common import (
    DATA,
    LONG_CONTEXT_TOKENS,
    MAX_USER_TOKENS,
    MODEL,
    NUM_PROMPTS,
    SHARED_PREFIX_TOKENS,
    sha256,
)

SYSTEM_HEAD = (
    "You are a careful assistant. Answer the user's question directly and "
    "accurately. The reference notes below may or may not be relevant.\n\n"
    "Reference notes:\n"
)
LONG_QUESTION = "\n\nList the five most important facts in the notes above, one line each."


def main() -> None:
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    ds = load_dataset("databricks/databricks-dolly-15k", split="train")
    order = list(range(len(ds)))
    random.Random(0).shuffle(order)
    rows = (ds[i] for i in order)

    def n_tokens(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=False))

    def truncate(text: str, limit: int) -> str:
        ids = tok.encode(text, add_special_tokens=False)
        return tok.decode(ids[:limit])

    def chat_ids(system: str, user: str) -> list[int]:
        text = tok.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return tok.encode(text, add_special_tokens=False)

    # Shared system message: reference notes until ~SHARED_PREFIX_TOKENS
    notes = []
    while n_tokens(SYSTEM_HEAD + "\n\n".join(notes)) < SHARED_PREFIX_TOKENS:
        row = next(rows)
        if row["context"]:
            notes.append(row["context"])
    system = truncate(SYSTEM_HEAD + "\n\n".join(notes), SHARED_PREFIX_TOKENS)

    # 200 prompts of mixed length
    prompts = []
    while len(prompts) < NUM_PROMPTS:
        row = next(rows)
        user = row["instruction"]
        if row["context"]:
            user += "\n\n" + row["context"]
        if n_tokens(user) > MAX_USER_TOKENS:
            continue
        prompts.append({"id": len(prompts), "category": row["category"], "prompt_token_ids": chat_ids(system, user)})

    # One 32,000-token prompt for run E
    doc = []
    budget = LONG_CONTEXT_TOKENS - 200  # room for the template and the question
    while n_tokens("\n\n".join(doc)) < budget:
        row = next(rows)
        if row["context"]:
            doc.append(row["context"])
    while True:  # shrink the notes, never the template, until the prompt fits
        doc_text = truncate("\n\n".join(doc), budget)
        long_ids = chat_ids("You are a careful assistant.", doc_text + LONG_QUESTION)
        if len(long_ids) <= LONG_CONTEXT_TOKENS:
            break
        budget -= len(long_ids) - LONG_CONTEXT_TOKENS
    assert len(long_ids) >= LONG_CONTEXT_TOKENS - 500, len(long_ids)

    # Run D's cache hits depend on every prompt starting with the same tokens.
    first = prompts[0]["prompt_token_ids"]
    shared = min(
        next((i for i, (a, b) in enumerate(zip(first, p["prompt_token_ids"])) if a != b),
             min(len(first), len(p["prompt_token_ids"])))
        for p in prompts[1:]
    )
    assert shared >= SHARED_PREFIX_TOKENS, f"prompts share only {shared} leading tokens"

    DATA.mkdir(exist_ok=True)
    with (DATA / "prompts.jsonl").open("w") as f:
        for p in prompts:
            f.write(json.dumps(p) + "\n")
    (DATA / "long_context.json").write_text(json.dumps({"prompt_token_ids": long_ids}))

    lengths = sorted(len(p["prompt_token_ids"]) for p in prompts)
    print(f"prompts: {len(prompts)}, length min {lengths[0]}, median {lengths[len(lengths) // 2]}, max {lengths[-1]}")
    print(f"long context: {len(long_ids)} tokens")
    print(f"shared prefix: {shared} tokens")
    for name in ("prompts.jsonl", "long_context.json"):
        print(f"sha256 {name}: {sha256(DATA / name)}")


if __name__ == "__main__":
    main()
