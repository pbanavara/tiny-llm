import mlx.core as mx


class RoPE:
    def __init__(
        self,
        dims: int,
        seq_len: int,
        base: int = 10000,
        traditional: bool = False,
    ):
        self.M = dims // 2
        self.angular_rate = mx.arange(self.M)
        self.angular_rate = mx.power(base, (-1 * self.angular_rate) / ( self.M ))
        self.positions = mx.arange(seq_len)
        self.angular_positions = mx.outer(self.positions, self.angular_rate)
        self.cos_positions = mx.cos(self.angular_positions)
        self.sin_positions = mx.sin(self.angular_positions)
        self.dims = dims
        self.traditional = traditional

    def __call__(
        self, x: mx.array, offset: list[slice] | slice | None = None
    ) -> mx.array:
        dtype = x.dtype
        x = x.astype(mx.float32)
        N, L, H, D = x.shape
        if offset is None:
            cos_result = self.cos_positions[:L]
            sin_result = self.sin_positions[:L]
        else:
            cos_result = self.cos_positions[offset]
            sin_result = self.sin_positions[offset]
        cos_result = mx.reshape(cos_result, (1, cos_result.shape[0], 1, cos_result.shape[1]))
        sin_result = mx.reshape(sin_result, (1, sin_result.shape[0], 1, sin_result.shape[1]))

        if self.traditional:
            x = mx.reshape(x, (x.shape[0], x.shape[1], x.shape[2], self.dims // 2, 2))
            x1 = x[..., 0]
            x2 = x[..., 1]
        else:
            x1 = x[..., :self.M]
            x2 = x[..., self.M:]
   
        out1 = x1 * cos_result - x2 * sin_result
        out2 = x1 * sin_result + x2 * cos_result
        if self.traditional:
            out = mx.stack((out1, out2), axis=-1)
            out = mx.reshape(out , (N, L, H, D))
        else:
            out = mx.concatenate([out1, out2], axis=-1)
        out = out.astype(dtype)
        return out
        

                


