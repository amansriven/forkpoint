"""Step 1 of the core engine: forkpoint's Qwen3 matches HuggingFace token for token.

Both run greedy decoding on the CPU in float32 with eager attention, so any
mismatch is a bug in forkpoint's model, not a difference in kernels. Downloads
Qwen3-0.6B (about 1.5 GB) on the first run.

    uv run pytest tests/test_model_vs_hf.py
"""

import pytest
import torch

from forkpoint.model import Qwen3, greedy

MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"  # pinned so results can't drift
NEW_TOKENS = 48

CHATS = [
    "What is the capital of Australia? Answer in one sentence.",
    "Write a Python function that reverses a linked list.",
    "Explain why the sky is blue to a ten-year-old.",
]
RAW = [
    "The quick brown fox",
    # long enough that the prompt spans several hundred positions
    "In the beginning " + "the river ran through the valley and " * 60 + "then",
]


@pytest.fixture(scope="module")
def setup():
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    torch.manual_seed(0)
    path = snapshot_download(MODEL, revision=REVISION)
    tok = AutoTokenizer.from_pretrained(path)
    hf = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float32, attn_implementation="eager").eval()
    ours = Qwen3.from_pretrained(path, dtype=torch.float32)
    stop = GenerationConfig.from_pretrained(path).eos_token_id
    stop = set(stop if isinstance(stop, list) else [stop])

    prompts = [tok.apply_chat_template([{"role": "user", "content": c}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
               for c in CHATS] + RAW
    ids = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
    return hf, ours, stop, ids, tok


def hf_greedy(hf, prompt, stop):
    out = hf.generate(torch.tensor([prompt]), attention_mask=torch.ones(1, len(prompt), dtype=torch.long),
                      do_sample=False, temperature=None, top_p=None, top_k=None,
                      max_new_tokens=NEW_TOKENS, eos_token_id=sorted(stop), pad_token_id=min(stop))
    return out[0, len(prompt):].tolist()


def test_prompt_logits_match(setup):
    """Every position's logits, not just the argmax: catches errors greedy hides."""
    hf, ours, _, ids, _ = setup
    for prompt in ids:
        with torch.inference_mode():
            ref = hf(torch.tensor([prompt])).logits[0].float()
        got = ours(torch.tensor(prompt), ours.new_kv(), last_only=False)
        assert got.shape == ref.shape
        diff = (got - ref).abs().max().item()
        assert diff < 1e-3, f"prompt of {len(prompt)} tokens: max logit difference {diff}"


def test_greedy_tokens_match(setup):
    hf, ours, stop, ids, tok = setup
    assert max(len(p) for p in ids) > 400
    for prompt in ids:
        want = hf_greedy(hf, prompt, stop)
        got = greedy(ours, prompt, NEW_TOKENS, stop)
        assert got == want, (f"prompt of {len(prompt)} tokens\n"
                              f"want: {tok.decode(want)!r}\n got: {tok.decode(got)!r}")


def test_decode_matches_full_pass(setup):
    """Feeding tokens one at a time through the cache equals one pass over all of them."""
    _, ours, _, ids, _ = setup
    prompt = ids[0]
    full = ours(torch.tensor(prompt), ours.new_kv(), last_only=False)
    kv = ours.new_kv()
    ours(torch.tensor(prompt[:-5]), kv)
    for i in range(len(prompt) - 5, len(prompt)):
        step = ours(torch.tensor([prompt[i]]), kv)
        assert (step - full[i]).abs().max().item() < 1e-3
    assert kv.length == len(prompt)


def test_engine_matches_hf(setup):
    """The batched engine, with its fixed-shape kernels, still gives HuggingFace's
    greedy tokens, all prompts at once."""
    from forkpoint.scheduler import Engine, SamplingParams

    hf, ours, stop, ids, tok = setup
    e = Engine(ours, num_blocks=200, max_batch_tokens=128)
    reqs = [e.add(p, SamplingParams(max_new_tokens=NEW_TOKENS, stop_ids=frozenset(stop))) for p in ids]
    e.run()
    for prompt, r in zip(ids, reqs, strict=True):
        want = hf_greedy(hf, prompt, stop)
        assert r.output == want, f"want: {tok.decode(want)!r}\n got: {tok.decode(r.output)!r}"
