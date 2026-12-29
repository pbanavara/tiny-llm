from typing import Any
import math

import mlx.core as mx
from extensions import tiny_llm_ext


def dequantize_linear(mx_layer: Any) -> mx.array:
    w = mx.dequantize(
        mx_layer.weight,
        mx_layer.scales,
        mx_layer.biases,
        mx_layer.group_size,
        mx_layer.bits,
    )
    return w.astype(mx.bfloat16)


class QuantizedWeights:
    def __init__(
        self,
        scales: mx.array,
        biases: mx.array,
        group_size: int,
        bits: int,
        weight: mx.array,
        use_simdgroup_matmul: bool = False,
        use_simdgroup_matvec: bool = True,
        use_split_k_matmul: bool = False,
        use_mlx_quantized_linear: bool = False,
    ):
        self.scales = scales
        self.biases = biases
        self.group_size = group_size
        self.bits = bits
        self.weight = weight
        self.use_simdgroup_matmul = use_simdgroup_matmul
        self.use_simdgroup_matvec = use_simdgroup_matvec
        self.use_split_k_matmul = use_split_k_matmul
        self.use_mlx_quantized_linear = use_mlx_quantized_linear

    @staticmethod
    def from_mlx_layer(
        mlx_layer: Any,
        use_simdgroup_matmul: bool = False,
        use_simdgroup_matvec: bool = True,
        use_split_k_matmul: bool = False,
        use_mlx_quantized_linear: bool = False,
    ) -> "QuantizedWeights":
        biases = mlx_layer.biases
        return QuantizedWeights(
            scales=mlx_layer.scales.astype(mx.bfloat16),
            biases=None if biases is None else biases.astype(mx.bfloat16),
            group_size=mlx_layer.group_size,
            bits=mlx_layer.bits,
            weight=mlx_layer.weight,
            use_simdgroup_matmul=use_simdgroup_matmul,
            use_simdgroup_matvec=use_simdgroup_matvec,
            use_split_k_matmul=use_split_k_matmul,
            use_mlx_quantized_linear=use_mlx_quantized_linear,
        )


def mlx_quantized_linear(
    x: mx.array,
    w: QuantizedWeights,
    bias: mx.array | None = None,
) -> mx.array:
    if bias is not None:
        return mx.quantized_matmul(x, w) + bias
    else:
        return mx.quantized_matmul(x, w)


def quantized_matmul(
    scales: mx.array,
    biases: mx.array,
    group_size: int,
    bits: int,
    a: mx.array,
    b: mx.array,
    transpose_b: bool = False,
    use_simdgroup: bool = False,
    use_split_k: bool = False,
) -> mx.array:
    *lead,N = a.shape
    out = tiny_llm_ext.quantized_matmul(
        mx.contiguous(scales),
        mx.contiguous(biases),
        group_size,
        bits,
        mx.contiguous(a.reshape(-1, N)),
        mx.contiguous(b),
        transpose_b,
        use_simdgroup,
        use_split_k
    )
    return out.reshape(*lead, -1)


def dequantize_weights(
    weight: mx.array,
    scales: mx.array,
    biases: mx.array | None,
    group_size: int,
    bits: int,
) -> mx.array:
    codes_per_word = 32 // bits
    mask = (1 << bits) - 1
    shifts = mx.arange(codes_per_word, dtype=mx.uint32) * bits
    q = (weight[..., None] >> shifts) & mask
    q = q.reshape(*weight.shape[:-1], -1, group_size)
    w = q.astype(mx.float32) * scales[..., None].astype(mx.float32)
    if biases is not None:
        w= w + biases[..., None].astype(mx.float32)
    return w.reshape(*weight.shape[:-1], -1).astype(mx.bfloat16)



def quantized_matvec_custom(
    scales: mx.array,
    biases: mx.array,
    group_size: int,
    bits: int,
    a: mx.array,
    b: mx.array,
    transpose_b: bool = False,
) -> mx.array:
    *lead, _ = a.shape
    if math.prod(lead) > 8:
        raise ValueError("quantized_matvec_custom supports at most 8 input rows")
    return quantized_matmul(scales, biases, group_size, bits, a, b, transpose_b, use_simdgroup=True)


def quantized_matmul_vanilla(
    scales: mx.array,
    biases: mx.array,
    group_size: int,
    bits: int,
    a: mx.array,
    b: mx.array,
    transpose_b: bool = False,
) -> mx.array:
    return quantized_matmul(
        scales,
        biases,
        group_size,
        bits,
        a,
        b,
        transpose_b,
        use_simdgroup=False
    )


def quantized_linear(
    x: mx.array,
    w: QuantizedWeights,
    bias: mx.array | None = None,
) -> mx.array:
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    if x2.shape[0] <= 8 and w.use_simdgroup_matvec:
        out = quantized_matvec_custom(
            w.scales, w.biases, w.group_size, w.bits, 
            x2, w.weight, transpose_b=True
            )
    else:
        out = quantized_matmul(
            w.scales, w.biases, w.group_size, w.bits,
            x2, w.weight,
            transpose_b = True,
            use_simdgroup = w.use_simdgroup_matmul,
            use_split_k = w.use_split_k_matmul
        )
    out = out.reshape(*lead, -1)
    return out + bias if bias is not None else out

