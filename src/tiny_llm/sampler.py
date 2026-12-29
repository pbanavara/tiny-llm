import mlx.core as mx
import copy


def make_sampler(temp: float, top_p: float | None, top_k: int | None):
    def sample(logprobs: mx.array):
        if temp == 0:
            return mx.argmax(logprobs, axis=-1)
        # copy the logprobs
        lp = mx.array(logprobs)
        if top_k is not None and top_k > 0:
            mask_idx = mx.argpartition(-lp, top_k - 1, axis=-1)[..., top_k:]
            lp = mx.put_along_axis(lp, mask_idx, mx.array(-mx.inf, dtype=lp.dtype), axis=-1)
        if top_p is not None and 0 < top_p < 1:
            sorted_idx = mx.argsort(-lp, axis=-1)
            sorted_lp = mx.take_along_axis(lp, sorted_idx, axis=-1)
            sorted_probs = mx.exp(sorted_lp)
            cum_sum = mx.cumsum(sorted_probs, axis=-1)
            keep = (cum_sum - sorted_probs) < top_p
            keep_mask = mx.where(keep, sorted_lp, -mx.inf)
            lp = mx.put_along_axis(lp, sorted_idx, keep_mask, axis=-1)
        lp = lp / temp
        s = mx.random.categorical(lp, axis=-1)
        return s
    return sample
