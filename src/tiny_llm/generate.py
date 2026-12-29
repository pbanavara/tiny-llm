import mlx.core as mx
from mlx_lm.tokenizer_utils import TokenizerWrapper
from .qwen3_week1 import Qwen3ModelWeek1
from .qwen3_week2 import Qwen3ModelWeek2
from typing import Callable


def _release_kv_cache(kv_cache):
    if kv_cache is None:
        return
    for layer in kv_cache:
        layer.release()


def simple_generate(
    model: Qwen3ModelWeek1,
    tokenizer: TokenizerWrapper,
    prompt: str,
    sampler: Callable[[mx.array], mx.array] | None,
    max_tokens: int = 256,
) -> None:
    def _step(model, y):
        y = mx.array(y)
        y = mx.reshape(y, (1, y.shape[0]))
        output_logits = model(y)
        output_logits = output_logits[:, -1, :]
        c = output_logits.max(axis=-1, keepdims=True)
        log_sum_exp = c + mx.log(mx.sum(mx.exp(output_logits - c),
                            axis=-1, keepdims=True))
        log_probs = output_logits - log_sum_exp
        if sampler is None:
            return mx.argmax(log_probs, axis=-1)
        else:
            return sampler(log_probs)
    
    tokens = tokenizer.encode(prompt, add_special_tokens=False)
    if len(tokens) == 0:
        raise ValueError("Empty prompt")
    detokenizer = tokenizer.detokenizer
    detokenizer.reset()
    start = 0
    while start < max_tokens:
        next_token = _step(model, tokens).item()
        if next_token == tokenizer.eos_token_id:
            break
        tokens.append(next_token)
        detokenizer.add_token(next_token)
        print(detokenizer.last_segment, end="", flush=True)
        start += 1

    detokenizer.finalize()
    print(detokenizer.last_segment, end="", flush=True)

def simple_generate_with_kv_cache(
    model: Qwen3ModelWeek2,
    tokenizer: TokenizerWrapper,
    prompt: str,
    max_tokens: int = 256,
    use_bounded_kv_capacity: bool | None = None,
) -> str:
    def _step(model, y, offset, kv_cache):
        y = mx.array(y)
        y = mx.reshape(y, (1, y.shape[0]))
        output_logits = model(y, offset, kv_cache, logits_to_keep = 1)[:, -1, :]
        return mx.argmax(output_logits, axis=-1)
    tokens = tokenizer.encode(prompt, add_special_tokens = False)
    if not tokens:
        raise ValueError("Empty prompt")
    if use_bounded_kv_capacity is None:
        use_bounded_kv_capacity = getattr(model, "use_bounded_kv_capacity", False)
    if use_bounded_kv_capacity:
        kv_cache = model.create_kv_cache(capacity = len(prompt) + max_tokens)
    else:
        kv_cache = model.create_kv_cache()
    detokenizer = tokenizer.detokenizer
    detokenizer.reset()
    try:
        next_token = _step(model, tokens, 0, kv_cache).item()
        offset = len(tokens)
        generated = 0
        while True:
            if next_token == tokenizer.eos_token_id: break
            detokenizer.add_token(next_token)
            print(detokenizer.last_segment, end="", flush=True)
            generated += 1
            if generated >= max_tokens: break
            next_token = _step(model, [next_token], offset, kv_cache).item()
            offset += 1
    finally:
        _release_kv_cache(kv_cache)
    detokenizer.finalize()
    print(detokenizer.last_segment, end="", flush=True)
    return detokenizer.text

def speculative_generate(
    draft_model: Qwen3ModelWeek2,
    model: Qwen3ModelWeek2,
    draft_tokenizer: TokenizerWrapper,
    tokenizer: TokenizerWrapper,
    prompt: str,
    proposal_length: int = 4,
    max_tokens: int = 256,
) -> str:
    pass
