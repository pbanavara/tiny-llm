import mlx.core as mx
from .basics import linear, silu
from .attention import scaled_dot_product_attention_grouped
from .layer_norm import RMSNorm
from .positional_encoding import RoPE
from typing import Any
from .embedding import Embedding
from .quantize import dequantize_linear


class Qwen3MultiHeadAttention:
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        wq: mx.array,
        wk: mx.array,
        wv: mx.array,
        wo: mx.array,
        q_norm: mx.array,
        k_norm: mx.array,
        max_seq_len: int = 32768,
        theta: int = 1000000,
        rms_norm_eps: float = 1e-5,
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
       self.rope = RoPE(dims = self.head_dim, seq_len = self.max_seq_len, base=theta, traditional = False)
       self.q_norm = RMSNorm(self.head_dim, q_norm, eps=self.rms_norm_eps)
       self.k_norm = RMSNorm(self.head_dim, k_norm, eps=self.rms_norm_eps)


    def __call__(
        self,
        x: mx.array,
        mask: mx.array | str | None = None,
    ) -> mx.array:
        dtype = x.dtype
        q = linear(x, self.wq)
        q = mx.reshape(q, (q.shape[-3], q.shape[-2], self.num_heads, self.head_dim))
        k = linear(x, self.wk)
        k = mx.reshape(k, (k.shape[-3], k.shape[-2], self.num_kv_heads, self.head_dim))
        v = linear(x, self.wv)
        v = mx.reshape(v, (v.shape[-3], v.shape[-2], self.num_kv_heads, self.head_dim))
        q = self.q_norm(q)
        k = self.k_norm(k)
        q = self.rope(q, offset = slice(0, q.shape[-3]))
        k = self.rope(k, offset = slice(0, k.shape[-3]))

        #Swap axes to match the attention function params
        q = mx.swapaxes(q, 2,1)
        k = mx.swapaxes(k, 2, 1)
        v = mx.swapaxes(v, 2, 1)
        q = q.astype(mx.float32)
        k = k.astype(mx.float32)
        v = v.astype(mx.float32)
        x = scaled_dot_product_attention_grouped(q, k, v, scale=None, mask=mask).astype(dtype=dtype)
        x = mx.swapaxes(x, 2, 1)
        print("Final x shape", x.shape)
        x = mx.reshape(x, (x.shape[-4], x.shape[-3], x.shape[-2] * x.shape[-1]))
        out = linear(x, self.wo)
        return out

class Qwen3MLP:
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        w_gate: mx.array,
        w_up: mx.array,
        w_down: mx.array,
    ):
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.w_gate = w_gate
        self.w_up = w_up
        self.w_down = w_down

    def __call__(self, x: mx.array) -> mx.array:
        dtype = x.dtype
        u = linear(x, self.w_up)
        g = silu(linear(x, self.w_gate))
        out = linear(g*u, self.w_down)
        out = out.astype(dtype)
        return out


class Qwen3TransformerBlock:
    def __init__(
        self,
        num_attention_heads: int,
        num_kv_heads: int,
        hidden_size: int,
        head_dim: int,
        intermediate_size: int,
        rms_norm_eps: float,
        wq: mx.array,
        wk: mx.array,
        wv: mx.array,
        wo: mx.array,
        q_norm: mx.array,
        k_norm: mx.array,
        w_gate: mx.array,
        w_up: mx.array,
        w_down: mx.array,
        w_input_layernorm: mx.array,
        w_post_attention_layernorm: mx.array,
        max_seq_len: int = 32768,
        theta: int = 1000000,
    ):
        self.num_attention_heads = num_attention_heads
        self.num_kv_heads = num_kv_heads
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.intermediate_size = intermediate_size
        self.rms_norm_eps = rms_norm_eps
        self.wq = wq
        self.wk = wk
        self.wv = wv
        self.wo = wo
        self.q_norm = q_norm
        self.k_norm = k_norm
        self.w_down = w_down
        self.w_gate = w_gate
        self.w_up = w_up
        self.w_input_layernorm = w_input_layernorm
        self.w_post_attention_layernorm = w_post_attention_layernorm
        self.max_seq_len = max_seq_len
        self.theta = theta
        self.attention = Qwen3MultiHeadAttention(
            hidden_size = self.hidden_size,
            num_heads = self.num_attention_heads,
            num_kv_heads = self.num_kv_heads,
            head_dim= self.head_dim,
            wq= self.wq,
            wk= self.wk,
            wv= self.wv,
            wo= self.wo,
            q_norm= self.q_norm,
            k_norm= self.k_norm,
            max_seq_len= self.max_seq_len,
            theta= self.theta,
            rms_norm_eps= self.rms_norm_eps,                        
            )
        

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | str | None = None,
    ) -> mx.array:
        input_dtype = x.dtype
        layer_norm = RMSNorm(self.hidden_size, self.w_input_layernorm, self.rms_norm_eps)
        h = layer_norm(x)
        a = self.attention(h, mask=mask)
        x = x + a
        post_layer_norm = RMSNorm(self.hidden_size, self.w_post_attention_layernorm, self.rms_norm_eps)
        p_l = post_layer_norm(x)
        mlp = Qwen3MLP(
                    self.hidden_size,
                    self.intermediate_size, 
                    self.w_gate,
                    self.w_up,
                    self.w_down)
        mlp_x = mlp(p_l)
        out = x + mlp_x
        return out

class Qwen3ModelWeek1:
    def __init__(self, mlx_model: Any):
        """
        Build the model parameters from the loaded weights
        """
        model_args = mlx_model.args
        model_weights = mlx_model.model
        print(f"Model args ::: {model_args}")
        self.num_attention_heads = model_args.num_attention_heads
        self.num_kv_heads = model_args.num_key_value_heads
        self.hidden_size = model_args.hidden_size
        self.head_dim = model_args.head_dim
        self.intermediate_size = model_args.intermediate_size
        self.rms_norm_eps = model_args.rms_norm_eps
        self.max_seq_len = model_args.max_position_embeddings
        self.theta = model_args.rope_theta
        self.vocab_size = model_args.vocab_size
        num_layers = model_args.num_hidden_layers
        self.layers = []
        for i in range(num_layers):
            layer = model_weights.layers[i]
            block = Qwen3TransformerBlock(
                        self.num_attention_heads,
                        self.num_kv_heads,
                        self.hidden_size,
                        self.head_dim,
                        self.intermediate_size,
                        self.rms_norm_eps,
                        dequantize_linear(layer.self_attn.q_proj),
                        dequantize_linear(layer.self_attn.k_proj),
                        dequantize_linear(layer.self_attn.v_proj),
                        dequantize_linear(layer.self_attn.o_proj),
                        layer.self_attn.q_norm.weight,
                        layer.self_attn.k_norm.weight,
                        dequantize_linear(layer.mlp.gate_proj),
                        dequantize_linear(layer.mlp.up_proj),
                        dequantize_linear(layer.mlp.down_proj),
                        layer.input_layernorm.weight,
                        layer.post_attention_layernorm.weight,
                        self.max_seq_len,
                        self.theta
            )
            self.layers.append(block)
        self.embedding = Embedding(self.vocab_size, self.hidden_size, dequantize_linear(model_weights.embed_tokens))
        self.final_norm = RMSNorm(self.hidden_size, model_weights.norm.weight, self.rms_norm_eps)
        self.tie_word_embeddings = model_args.tie_word_embeddings
        if not self.tie_word_embeddings:
            self.lm_head = dequantize_linear(mlx_model.lm_head)

    def __call__(
        self,
        inputs: mx.array,
    ) -> mx.array:
        h = self.embedding(inputs)
        for block in self.layers:
            h = block(h, mask="causal")
        norm = self.final_norm(h)
        if not self.tie_word_embeddings:
            logits = linear(norm, self.lm_head)
        else:
            logits = self.embedding.as_linear(norm) 
        return logits