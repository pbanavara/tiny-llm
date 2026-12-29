import mlx.core as mx
from .basics import softmax, linear


def scaled_dot_product_attention_simple(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    scale: float | None = None,
    mask: mx.array | None = None,
) -> mx.array:
    #factor = scale if scale is not None else 1.0 / (query.shape[-1] ** 0.5)
    factor = scale if scale is not None else 1.0 / (query.shape[-1] ** 0.5)
    scores = mx.matmul(query, mx.swapaxes(key, -2, -1)) * factor
    if mask is not None:
        scores = scores + mask
    s = softmax(scores, axis=-1)
    return mx.matmul(s, value)



class SimpleMultiHeadAttention:
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        wq: mx.array,
        wk: mx.array,
        wv: mx.array,
        wo: mx.array,
    ):
        self.wq = wq
        self.wk = wk
        self.wv = wv
        self.wo = wo
        self.D = hidden_size // num_heads
        self.H = num_heads
        self.wo = wo

    def __call__(
        self,
        query: mx.array,
        key: mx.array,
        value: mx.array,
        mask: mx.array | None = None,
    ) -> mx.array:
        q_proj = mx.reshape(linear(query, self.wq), (query.shape[0], query.shape[1], self.H, self.D))
        q_proj = mx.swapaxes(q_proj, 2, 1)
        k_proj = mx.reshape(linear(key, self.wk), (key.shape[0], key.shape[1], self.H, self.D))
        k_proj = mx.swapaxes(k_proj, 2, 1)
        v_proj = mx.reshape(linear(value, self.wv), (value.shape[0], value.shape[1], self.H, self.D))
        v_proj = mx.swapaxes(v_proj, 2, 1)
        sdpa = scaled_dot_product_attention_simple(q_proj, k_proj, v_proj, mask=mask)
        sdpa = mx.swapaxes(sdpa, 2, 1)
        sdpa = mx.reshape(sdpa, (sdpa.shape[0], sdpa.shape[1], query.shape[2]))
        return linear(sdpa, self.wo)



def causal_mask(L: int, S: int, dtype: mx.Dtype) -> mx.array:
    if L > S:
        raise ValueError("L cannot be greater than S")
    c_m = mx.tril(mx.ones((L, S)), k = S-L)
    c_m = mx.where(c_m == 1, 0, float("-inf")).astype(dtype)
    return c_m


def scaled_dot_product_attention_grouped(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    scale: float | None = None,
    mask: mx.array | str | None = None,
) -> mx.array:
    h_q = query.shape[-3]
    H = key.shape[-3]
    num_repeats = h_q // H
    q_proj = mx.reshape(query, (*query.shape[:-3], H, num_repeats, query.shape[-2], query.shape[-1]))
    k_proj = mx.reshape(key, (*key.shape[:-3], H, 1, key.shape[-2], key.shape[-1]))
    v_proj = mx.reshape(value, (*value.shape[:-3], H, 1, value.shape[-2], value.shape[-1]))

    #call the sdpa
    if mask == "causal":
        mask = causal_mask(query.shape[-2], key.shape[-2], dtype=query.dtype)
    elif mask is not None:
        mask = mx.broadcast_to(mask, (*query.shape[:-2], query.shape[-2], key.shape[-2]))  # B, Hq, L, S
        mask = mx.reshape(mask, (*mask.shape[:-3], H, num_repeats, mask.shape[-2], mask.shape[-1]))
    out = scaled_dot_product_attention_simple(q_proj, k_proj, v_proj, scale=scale, mask=mask)
    out = mx.reshape(out, (*query.shape[:-3], h_q, query.shape[-2], query.shape[-1]))
    return out



def paged_attention(
    query: mx.array,
    key_pages: mx.array,
    value_pages: mx.array,
    block_table: mx.array,
    context_lens: mx.array,
    page_size: int,
    scale: float | None = None,
    mask: mx.array | str | None = None,
) -> mx.array:
    """Attend to paged K/V storage without reconstructing a dense cache.

    Week 3 Day 4 owns the correctness-first decode and long-prefill paths for
    both float32 and BF16. Day 5 optimizes the same public boundary.
    """
    pass
