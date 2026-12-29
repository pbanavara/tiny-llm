from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import mlx.core as mx

from .attention import scaled_dot_product_attention_grouped  # noqa: F401
from .basics import linear, silu
from .embedding import Embedding, QuantizedEmbedding  # noqa: F401 - learner checkpoint dependency
from .layer_norm import RMSNorm
from .positional_encoding import RoPE
from .kv_cache import TinyKvCache, TinyKvFullCache
from .quantize import QuantizedWeights, dequantize_linear, quantized_linear
from .week2_kernels import (
    FastRMSNorm,  # noqa: F401 - learner checkpoint dependency
    FastRoPE,  # noqa: F401 - learner checkpoint dependency
    scaled_dot_product_attention,  # noqa: F401 - learner checkpoint dependency
    swiglu,  # noqa: F401 - learner checkpoint dependency
    DENSE_PREFILL_MIN_QUERY,
    dense_prefill_attention_mma
)


@dataclass(frozen=True)
class Week2CheckpointFeatures:
    bounded_kv_capacity: bool = False
    quantized_weights: bool = False
    fast_rms_norm: bool = False
    fast_rope: bool = False
    fast_swiglu: bool = False
    simdgroup_matvec: bool = False
    simdgroup_matmul: bool = False
    tiled_prefill_attention: bool = False

def _linear(x: mx.array, weight: mx.array | QuantizedWeights) -> mx.array:
    if isinstance(weight, QuantizedWeights):
        return quantized_linear(x, weight)
    return linear(x, weight)

WEEK2_CHECKPOINT_FEATURES = MappingProxyType(
    {
        "kv-cache": Week2CheckpointFeatures(),
        "packed-weights": Week2CheckpointFeatures(quantized_weights=True),
        "quantized-matvec": Week2CheckpointFeatures(
            quantized_weights=True, simdgroup_matvec=True
        ),
        "simd-matmul": Week2CheckpointFeatures(
            quantized_weights=True,
            simdgroup_matvec=True,
            simdgroup_matmul=True,
        ),
        "rmsnorm": Week2CheckpointFeatures(
            quantized_weights=True,
            simdgroup_matvec=True,
            simdgroup_matmul=True,
            fast_rms_norm=True,
        ),
        "rope": Week2CheckpointFeatures(
            quantized_weights=True,
            simdgroup_matvec=True,
            simdgroup_matmul=True,
            fast_rms_norm=True,
            fast_rope=True,
        ),
        "swiglu": Week2CheckpointFeatures(
            quantized_weights=True,
            simdgroup_matvec=True,
            simdgroup_matmul=True,
            fast_rms_norm=True,
            fast_rope=True,
            fast_swiglu=True,
        ),
        "tiled-prefill": Week2CheckpointFeatures(
            quantized_weights=True,
            simdgroup_matvec=True,
            simdgroup_matmul=True,
            fast_rms_norm=True,
            fast_rope=True,
            fast_swiglu=True,
            tiled_prefill_attention=True,
        ),
        "selected": Week2CheckpointFeatures(
            quantized_weights=True,
            simdgroup_matvec=True,
            simdgroup_matmul=True,
            fast_rms_norm=True,
            fast_rope=True,
            fast_swiglu=True,
            tiled_prefill_attention=True,
        ),
    }
)
WEEK2_CHECKPOINTS = tuple(WEEK2_CHECKPOINT_FEATURES)
# Old cache commands select the same evolving cache, never a second cache policy.
WEEK2_CHECKPOINT_ALIASES = MappingProxyType({"capacity-cache": "kv-cache"})
WEEK2_CHECKPOINT_CHOICES = (*WEEK2_CHECKPOINTS, *WEEK2_CHECKPOINT_ALIASES)


def canonical_week2_checkpoint(checkpoint: str) -> str:
    return WEEK2_CHECKPOINT_ALIASES.get(checkpoint, checkpoint)


class Qwen3MultiHeadAttention:
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        wq: mx.array | QuantizedWeights,
        wk: mx.array | QuantizedWeights,
        wv: mx.array | QuantizedWeights,
        wo: mx.array | QuantizedWeights,
        q_norm: mx.array,
        k_norm: mx.array,
        max_seq_len: int = 32768,
        theta: int = 1000000,
        rms_norm_eps: float = 1e-5,
        use_fast_rms_norm: bool = True,
        use_fast_rope: bool = True,
        use_tiled_prefill_attention: bool = False,
    ):
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.wq = wq
        self.wk = wk
        self.wv = wv
        self.wo = wo
        self.max_seq_len = max_seq_len
        self.theta = theta
        self.rms_norm_eps = rms_norm_eps
        # Fast-kernel flags are accepted but unused at the kv-cache checkpoint:
        # Day 1 keeps the Week 1 Python operators.
        self.use_fast_rms_norm = use_fast_rms_norm
        self.use_fast_rope = use_fast_rope
        self.use_tiled_prefill_attention = use_tiled_prefill_attention
        self.attention_dispatch_counts = {
            "tiled_prefill": 0,
            "tiled_prefill_fallback": 0,
            "readable": 0,
        }
        self.scale = head_dim**-0.5
        Norm = FastRMSNorm if use_fast_rms_norm else RMSNorm
        Rope = FastRoPE if use_fast_rope else RoPE
        self.rope = Rope(head_dim, max_seq_len, base=theta, traditional=False)
        self.q_norm = Norm(head_dim, q_norm, eps=rms_norm_eps)
        self.k_norm = Norm(head_dim, k_norm, eps=rms_norm_eps)

    def __call__(
        self,
        x: mx.array,
        offsets: int | list[int] | mx.array,
        cache: TinyKvCache,
        mask: mx.array | str | None = None,
    ) -> mx.array:
        B, L, _ = x.shape
        # TODO(you): Week 1 attention, plus
        #   rope(..., offset=slice(offsets, offsets + L)) on q and k
        #   k, v, _, _ = cache.update_and_fetch(k, v)   after transposing to B, H, L, D
        dtype = x.dtype
        q = _linear(x, self.wq)
        q = mx.reshape(q,(q.shape[-3], q.shape[-2], self.num_heads, self.head_dim))
        k = _linear(x, self.wk)
        k = mx.reshape(k,(k.shape[-3], k.shape[-2], self.num_kv_heads, self.head_dim))
        v = _linear(x, self.wv)
        v = mx.reshape(v,(v.shape[-3], v.shape[-2], self.num_kv_heads, self.head_dim))
        q = self.q_norm(q)
        k = self.k_norm(k)
        if self.use_fast_rope:
            # FastRoPE takes each batch row's start position; the kernel adds l.
            q = self.rope(q, offsets)
            k = self.rope(k, offsets)
        else:
            q = self.rope(q, offset=slice(offsets, offsets + L))
            k = self.rope(k, offset=slice(offsets, offsets + L))
        
        #Swap axes to match the attention function params
        q = mx.swapaxes(q, 2,1)
        k = mx.swapaxes(k, 2, 1)
        v = mx.swapaxes(v, 2, 1)

        k, v, _, mask = cache.update_and_fetch(k, v, mask_length=L, mask=mask)
        can_tiled_prefill = (
            L >= DENSE_PREFILL_MIN_QUERY
            and self.head_dim == 128
            and q.dtype == k.dtype == v.dtype == mx.bfloat16
        )

        if self.use_tiled_prefill_attention and can_tiled_prefill:
            self.attention_dispatch_counts["tiled_prefill"] += 1
            x = dense_prefill_attention_mma(q, k, v, scale=self.scale, mask=mask).astype(dtype)
        else:
            if self.use_tiled_prefill_attention:
                self.attention_dispatch_counts["tiled_prefill_fallback"] += 1
            self.attention_dispatch_counts["readable"] += 1
            x = scaled_dot_product_attention_grouped(
                q.astype(mx.float32),
                k.astype(mx.float32),
                v.astype(mx.float32),
                scale = self.scale,
                mask = mask
            ).astype(dtype)

        q = q.astype(mx.float32)
        k = k.astype(mx.float32)
        v = v.astype(mx.float32)
        x = scaled_dot_product_attention_grouped(q, k, v, scale=self.scale, mask=mask).astype(dtype=dtype)
        x = mx.swapaxes(x, 2, 1)
        x = mx.reshape(x, (x.shape[-4], x.shape[-3], x.shape[-2] * x.shape[-1]))
        out = _linear(x, self.wo)
        return out


class Qwen3MLP:
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        w_gate: mx.array | QuantizedWeights,
        w_up: mx.array | QuantizedWeights,
        w_down: mx.array | QuantizedWeights,
        use_fast_swiglu: bool = True,
    ):
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.w_gate = w_gate
        self.w_up = w_up
        self.w_down = w_down
        self.use_fast_swiglu = use_fast_swiglu

    def __call__(self, x: mx.array) -> mx.array:
        dtype = x.dtype
        gate = _linear(x, self.w_gate)
        up = _linear(x, self.w_up)
        if self.use_fast_swiglu:
            hidden = swiglu(gate, up)
        else:
            hidden = silu(gate) * up
        return _linear(hidden, self.w_down).astype(dtype)


class Qwen3TransformerBlock:
    def __init__(
        self,
        num_attention_heads: int,
        num_kv_heads: int,
        hidden_size: int,
        head_dim: int,
        intermediate_size: int,
        rms_norm_eps: float,
        wq: mx.array | QuantizedWeights,
        wk: mx.array | QuantizedWeights,
        wv: mx.array | QuantizedWeights,
        wo: mx.array | QuantizedWeights,
        q_norm: mx.array,
        k_norm: mx.array,
        w_gate: mx.array | QuantizedWeights,
        w_up: mx.array | QuantizedWeights,
        w_down: mx.array | QuantizedWeights,
        w_input_layernorm: mx.array,
        w_post_attention_layernorm: mx.array,
        max_seq_len: int = 32768,
        theta: int = 1000000,
        use_fast_rms_norm: bool = True,
        use_fast_rope: bool = True,
        use_fast_swiglu: bool = True,
        use_tiled_prefill_attention: bool = False,
    ):
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        Norm = FastRMSNorm if use_fast_rms_norm else RMSNorm
        self.input_layernorm = Norm(hidden_size, w_input_layernorm, eps=rms_norm_eps)
        self.post_attention_layernorm = Norm(
            hidden_size, w_post_attention_layernorm, eps=rms_norm_eps
        )
        self.self_attn = Qwen3MultiHeadAttention(
            hidden_size=hidden_size,
            num_heads=num_attention_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            wq=wq,
            wk=wk,
            wv=wv,
            wo=wo,
            q_norm=q_norm,
            k_norm=k_norm,
            max_seq_len=max_seq_len,
            theta=theta,
            rms_norm_eps=rms_norm_eps,
            use_fast_rms_norm=use_fast_rms_norm,
            use_fast_rope=use_fast_rope,
            use_tiled_prefill_attention=use_tiled_prefill_attention,
        )
        self.mlp = Qwen3MLP(
            hidden_size,
            intermediate_size,
            w_gate,
            w_up,
            w_down,
            use_fast_swiglu=use_fast_swiglu,
        )

    def __call__(
        self,
        x: mx.array,
        offset: int,
        cache: TinyKvCache,
        mask: mx.array | str | None = None,
    ) -> mx.array:
        h = x + self.self_attn(self.input_layernorm(x), offset, cache, mask=mask)
        return h + self.mlp(self.post_attention_layernorm(h))


class Qwen3ModelWeek2:
    def __init__(
        self,
        mlx_model: Any,
        checkpoint: str = "selected",
        use_mlx_quantized_linear: bool = False,
        use_bounded_kv_capacity: bool | None = None,
        use_register_cached_rms_norm: bool | None = None,
        use_tiled_prefill_attention: bool | None = None,
    ):
        # 'capacity-cache' is now an alias for the one evolving cache checkpoint.
        checkpoint = canonical_week2_checkpoint(checkpoint)
        if checkpoint not in WEEK2_CHECKPOINT_FEATURES:
            raise ValueError(
                f"unknown Week 2 checkpoint {checkpoint!r}; expected one of {WEEK2_CHECKPOINTS}"
            )
        self.checkpoint = checkpoint
        self.features = WEEK2_CHECKPOINT_FEATURES[checkpoint]
        self.use_mlx_quantized_linear = use_mlx_quantized_linear
        # None means "use what the checkpoint says"; an explicit bool overrides it.
        self.use_bounded_kv_capacity = (
            self.features.bounded_kv_capacity
            if use_bounded_kv_capacity is None
            else use_bounded_kv_capacity
        )
        self.use_register_cached_rms_norm = (
            self.features.fast_rms_norm
            if use_register_cached_rms_norm is None
            else use_register_cached_rms_norm
        )
        self.use_tiled_prefill_attention = (
            self.features.tiled_prefill_attention
            if use_tiled_prefill_attention is None
            else use_tiled_prefill_attention
        )

        args = mlx_model.args
        weights = mlx_model.model
        self.num_hidden_layers = args.num_hidden_layers
        self.hidden_size = args.hidden_size
        self.vocab_size = args.vocab_size
        self.precision = mx.bfloat16

        # Dense BF16 for kv-cache/capacity-cache; packed W4 from quantized-matvec on.
        # Nested so it closes over self; no self parameter needed.
        def model_weight(mlx_layer):
            if self.features.quantized_weights:
                return QuantizedWeights.from_mlx_layer(
                    mlx_layer,
                    use_simdgroup_matvec=self.features.simdgroup_matvec,
                    use_simdgroup_matmul=self.features.simdgroup_matmul,
                    use_mlx_quantized_linear=self.use_mlx_quantized_linear,
                )
            return dequantize_linear(mlx_layer).astype(mx.bfloat16)

        emb_w = model_weight(weights.embed_tokens)
        if isinstance(emb_w, QuantizedWeights):
            self.embedding = QuantizedEmbedding(args.vocab_size, args.hidden_size, emb_w)
        else:
            self.embedding = Embedding(args.vocab_size, args.hidden_size, emb_w)
        self.layers_inner = []
        for i in range(args.num_hidden_layers):
            layer = weights.layers[i]
            self.layers_inner.append(
                Qwen3TransformerBlock(
                    num_attention_heads=args.num_attention_heads,
                    num_kv_heads=args.num_key_value_heads,
                    hidden_size=args.hidden_size,
                    head_dim=args.head_dim,
                    intermediate_size=args.intermediate_size,
                    rms_norm_eps=args.rms_norm_eps,
                    wq=model_weight(layer.self_attn.q_proj),
                    wk=model_weight(layer.self_attn.k_proj),
                    wv=model_weight(layer.self_attn.v_proj),
                    wo=model_weight(layer.self_attn.o_proj),
                    q_norm=layer.self_attn.q_norm.weight,
                    k_norm=layer.self_attn.k_norm.weight,
                    w_gate=model_weight(layer.mlp.gate_proj),
                    w_up=model_weight(layer.mlp.up_proj),
                    w_down=model_weight(layer.mlp.down_proj),
                    w_input_layernorm=layer.input_layernorm.weight,
                    w_post_attention_layernorm=layer.post_attention_layernorm.weight,
                    max_seq_len=args.max_position_embeddings,
                    theta=args.rope_theta,
                    use_fast_rms_norm=self.use_register_cached_rms_norm,
                    use_fast_rope=self.features.fast_rope,
                    use_fast_swiglu=self.features.fast_swiglu,
                    use_tiled_prefill_attention=self.use_tiled_prefill_attention,
                )
            )
        Norm = FastRMSNorm if self.use_register_cached_rms_norm else RMSNorm
        self.norm = Norm(args.hidden_size, weights.norm.weight, eps=args.rms_norm_eps)
        self.tie_word_embeddings = args.tie_word_embeddings
        self.w_lm_head = (
            None if self.tie_word_embeddings else model_weight(mlx_model.lm_head)
        )

    def create_kv_cache(self, capacity: int | None = None) -> list[TinyKvCache]:
        """One cache per layer, owned by a single request."""
        # capacity is an optional hard bound; storage still grows in chunks.
        return [TinyKvFullCache(capacity=capacity) for _ in range(self.num_hidden_layers)]

    def __call__(
        self,
        inputs: mx.array,
        offset: int,
        cache: list[TinyKvCache],
        logits_to_keep: int | None = None,
    ) -> mx.array:
        if len(cache) != len(self.layers_inner):
            raise ValueError(
                f"expected {len(self.layers_inner)} layer caches, got {len(cache)}"
            )
        for i, layer_cache in enumerate(cache):
            cache_offset = getattr(layer_cache, "offset", None)
            if cache_offset is not None and cache_offset != offset:
                raise ValueError(
                    f"offset {offset} disagrees with layer {i} cache offset {layer_cache.offset}"
                )

        h = self.embedding(inputs)
        for block, layer_cache in zip(self.layers_inner, cache):
            h = block(h, offset, layer_cache, mask="causal")
        h = self.norm(h)
        if logits_to_keep is not None:
            h = h[:, -logits_to_keep:, :]
        if self.tie_word_embeddings:
            return self.embedding.as_linear(h)
        return _linear(h, self.w_lm_head)
