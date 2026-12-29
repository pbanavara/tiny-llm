import mlx.core as mx
from mlx_lm.tokenizer_utils import TokenizerWrapper
from datetime import datetime

from .kv_cache import BatchingKvCache


def _step(model, y, offsets, kv_cache):
    logits = model(y, offsets, kv_cache, logits_to_keep=1)
    logits = logits[:, -1, :]
    logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    y = mx.argmax(logprobs, axis=-1)
    return y


class Request:
    def __init__(
        self,
        model: any,
        tokenizer: TokenizerWrapper,
        prompt: str,
        prefill_max_step: int = 128,
        prompt_idx: int = 0,
        max_seq_len : int | None = None,
    ):
        self.prompt = prompt
        self.prefill_tokens = mx.array(tokenizer.encode(prompt, add_special_tokens=False))
        if max_seq_len is not None and self.prefill_tokens.size > max_seq_len:
            raise ValueError(f"prompt has {self.prefill_tokens.size} tokens, over max_seq_len={max_seq_len}")
        self.kv_cache = model.create_kv_cache()
        self.model = model
        self.detokenizer = tokenizer.detokenizer.__class__(tokenizer._tokenizer)
        self.prefill_max_step = prefill_max_step
        self.is_done = False
        self.is_prefill_done = False
        self.eos_token_id = tokenizer.eos_token_id
        self.next_token = None
        self.offset = 0
        self.prompt_idx = prompt_idx
        self.max_seq_len = max_seq_len

    def reaches_max_seq_len(self, max_seq_len: int) -> bool:
        return self.next_token is not None and self.offset +1 >= max_seq_len

    def try_prefill(self):
        """
        Prefill this request's complete remaining prompt on Day 1.

        Week 3 Day 2 Task 1 makes ``prefill_max_step`` an active per-iteration
        budget and introduces chunked prefill.
        """
        L = self.prefill_tokens.size - self.offset
        if self.is_prefill_done:
            raise ValueError("prefill called after done")
        # TODO: in Day 1 Task 4, prefill the complete remaining prompt at once.
        start = self.offset
        n = min(self.prefill_max_step, self.prefill_tokens.size - start) 
        token = _step(self.model, self.prefill_tokens[start : start + n][None], 
                        start, self.kv_cache)
        self.offset += n
        for layer_cache in self.kv_cache:
            layer_cache.materialize()
        if self.offset == self.prefill_tokens.size:
            self.is_prefill_done = True
            if self.max_seq_len is not None and self.offset >= self.max_seq_len:
                self.is_done = True
            else:
                self.decode_done(token.item(), update_offset=False)

    def decode_done(self, token, update_offset=True):
        if self.is_done:
            raise ValueError("decode called after done")
        if token == self.eos_token_id:
            self.is_done = True
            return
        # TODO: update the offset and add the token to the detokenizer
        self.detokenizer.add_token(token)
        self.next_token = token
        if update_offset:
            self.offset += 1

    def text(self):
        return self.detokenizer.text


def _print_progress(
    requests: list[Request | None],
    pending_prefill_request: Request | None,
    queue_size: int,
    progress_cnt: int,
    start_time: datetime,
):
    print(f"  --- {datetime.now() - start_time}")
    animation_frames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
    animation_frame = animation_frames[progress_cnt % len(animation_frames)]
    for i, request in enumerate(requests):
        if request is None:
            print(f"  Decode #{i}: idle", flush=True)
        else:
            text_preview = request.text()[-80:].replace("\n", " ")
            print(
                f"{animation_frame} Decode [req {request.prompt_idx}, {request.offset}]: {text_preview}",
                flush=True,
            )
    if pending_prefill_request is not None:
        if pending_prefill_request.is_prefill_done:
            print(
                f"  Prefill [req {pending_prefill_request.prompt_idx}]: done, waiting for slot, {queue_size} requests in queue",
                flush=True,
            )
            return
        percentage = (
            pending_prefill_request.offset / pending_prefill_request.prefill_tokens.size
        ) * 100
        print(
            f"{animation_frame} Prefill [req {pending_prefill_request.prompt_idx}]: {percentage:.2f}% ({pending_prefill_request.prefill_tokens.size - pending_prefill_request.offset} remaining tokens)",
            flush=True,
        )
    else:
        print(f"  Prefill: idle, {queue_size} requests in queue", flush=True)


def batch_generate(
    model: any,
    tokenizer: TokenizerWrapper,
    prompts: list[str],
    max_seq_len=512,
    batch_size=5,
    prefill_step=128,
):
    decode_requests: list[Request | None] = [None] * batch_size
    kv_cache = [
        BatchingKvCache(max_active_requests=batch_size, max_seq_len=max_seq_len)
        for _ in range(model.num_hidden_layers)
    ]
    result = []
    pending_prefill_request = None
    next_request_idx = 0
    progress_cnt = 0
    start_time = datetime.now()
    try:

        while True:
            if (
                len(prompts) == 0
                and pending_prefill_request is None
                and all(req is None for req in decode_requests)
            ):
                break
            # prefill until no idle slots
            if len(prompts) > 0 and pending_prefill_request is None:
                prompt = prompts.pop(0)
                pending_prefill_request = Request(
                    model, tokenizer, prompt, prefill_step, next_request_idx,max_seq_len=max_seq_len
                )
                next_request_idx += 1

            # In every iteration, we do a prefill first
            if pending_prefill_request is not None:
                made_progress = False
                if not pending_prefill_request.is_prefill_done:
                    pending_prefill_request.try_prefill()
                    made_progress = True
                if pending_prefill_request.is_prefill_done:
                    # Implement this: find an idle slot and add the request to the decode requests
                    req = pending_prefill_request
                    if req.is_done or req.reaches_max_seq_len(max_seq_len):
                        for layer_cache in req.kv_cache:
                            layer_cache.release()
                        result.append((req.prompt_idx, req.text()))
                        pending_prefill_request = None
                        made_progress = True
                    else:
                        for i in range(batch_size):
                            if decode_requests[i] is None:
                                for request_cache, batch_cache in zip(req.kv_cache, kv_cache):
                                    batch_cache.add_request(request_cache, i)
                                decode_requests[i] = req
                                pending_prefill_request = None
                                made_progress = True
                                break

                if made_progress:
                    _print_progress(
                        decode_requests,
                        pending_prefill_request,
                        len(prompts),
                        progress_cnt,
                        start_time,
                    )
                    progress_cnt += 1

            # After the prefill request moves forward one step, we do the decode
            if any(req is not None for req in decode_requests):
                next_tokens = []
                offsets = []
                # TODO: collect the next tokens and offsets from the decode requests
                for req in decode_requests:
                    if req is not None:
                        next_tokens.append(req.next_token)
                        offsets.append(req.offset)
                    else:
                        next_tokens.append(0)
                        offsets.append(0)
                next_tokens = mx.array(next_tokens, dtype=mx.int32)
                next_tokens = _step(model, next_tokens.reshape(-1, 1), offsets, kv_cache)
                for i in range(batch_size):
                    req = decode_requests[i]
                    if req is None:
                        continue
                    req.decode_done(next_tokens[i].item())
                    if req.is_done or req.reaches_max_seq_len(max_seq_len):
                        for batch_cache in kv_cache:
                            batch_cache.remove_request(i)
                        result.append((req.prompt_idx, req.text()))
                        decode_requests[i] = None
                _print_progress(
                    decode_requests,
                    pending_prefill_request,
                    len(prompts),
                    progress_cnt,
                    start_time,
                )
                progress_cnt += 1
    finally:
        live_caches = {}
        if pending_prefill_request is not None:
            for request_cache in pending_prefill_request.kv_cache:
                live_caches[id(request_cache)] = request_cache
        for batch_cache in kv_cache:
            for request_cache in batch_cache.kv_caches:
                if request_cache is not None:
                    live_caches[id(request_cache)] = request_cache
            batch_cache.kv_caches = [None] * batch_cache.max_active_requests
        for request_cache in live_caches.values():
            request_cache.release()

    return result
