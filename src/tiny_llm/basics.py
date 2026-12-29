import mlx.core as mx
import math


def softmax(x: mx.array, axis: int) -> mx.array:
    # Supplied for Day 1; a manual implementation is an optional bonus exercise.
    return mx.softmax(x, axis=axis)


def linear(
    x: mx.array,
    w: mx.array,
    bias: mx.array | None = None,
) -> mx.array:
    return mx.matmul(x, w.T) + bias if bias is not None else mx.matmul(x, w.T)


def silu(x: mx.array) -> mx.array:
    e = mx.exp(-mx.abs(x))
    out = mx.where(x >= 0, (1 / (1 + e)), ( e / (1 + e)))
    return x * out
    
