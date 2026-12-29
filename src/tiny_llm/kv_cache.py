from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Optional
from .attention import causal_mask

import mlx.core as mx

if TYPE_CHECKING:
    from .paged_kv_cache import PagedKvMetadata


class TinyKvCache(ABC):
    @abstractmethod
    def update_and_fetch(
        self,
        key: mx.array,
        value: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
    ) -> tuple[mx.array, mx.array, int, Optional[mx.array]]:
        """
        Update the key-value cache and fetch the updated key-value cache.

        Args:
            key: The key to update the cache with.
            value: The value to update the cache with.
            mask_length: The length of the mask (only used in batching mode)
            mask: The mask to use (only used in batching mode)

        Returns:
            The updated keys, updated values, sequence length, and mask. On
            On Week 2 Day 1, the mask is passed through unchanged. Week 3 Day 1
            uses the sequence length and mask to construct a dense batch.
        """

    def release(self):
        pass

    def materialize(self):
        """Evaluate owned K/V storage without changing its logical layout."""
        pass

    def update_and_fetch_paged(
        self,
        key: mx.array,
        value: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
    ) -> "PagedKvMetadata":
        pass

    def rewind(self, n: int):
        pass


class BatchingKvCache(TinyKvCache):
    def __init__(self, max_active_requests: int, max_seq_len: int | None = None):
        self.max_active_requests = max_active_requests
        self.max_seq_len = max_seq_len
        self.kv_caches : list[TinyKvCache | None] = [None] * max_active_requests

    def update_and_fetch(
        self,
        keys: mx.array,
        values: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
    ) -> tuple[mx.array, mx.array, int, Optional[mx.array]]:
        B, H, L, D = keys.shape
        fetched = [None] * B
        for i in range(B):
            if self.kv_caches[i] is not None:
                k_i, v_i, _, _ = self.kv_caches[i].update_and_fetch(keys[i:i+1], values[i:i+1])
                fetched[i] = (k_i, v_i)      # each is (1, H, S_i, D)

        S = max((k.shape[2] for k, _ in filter(None, fetched)), default=L)

        # Pass 2: left-pad every row to S, build its mask row.
        key_rows, value_rows, mask_rows = [], [], []
        for i in range(B):
            if fetched[i] is None:                                   # idle slot
                key_rows.append(mx.zeros((1, H, S, D), dtype=keys.dtype))
                value_rows.append(mx.zeros((1, H, S, D), dtype=values.dtype))
                mask_rows.append(mx.full((1, 1, L, S), -mx.inf, dtype=mx.float32))
                continue
            k_i, v_i = fetched[i]
            pad = S - k_i.shape[2]                                   # empty columns on the left
            key_rows.append(mx.pad(k_i, [(0, 0), (0, 0), (pad, 0), (0, 0)]))
            value_rows.append(mx.pad(v_i, [(0, 0), (0, 0), (pad, 0), (0, 0)]))
            row_mask = mx.concatenate(
                [mx.full((L, pad), -mx.inf, dtype=mx.float32),            # padding: never attend
                causal_mask(L, k_i.shape[2], dtype=mx.float32)],         # real tokens: causal
                axis=1,
            )
            mask_rows.append(row_mask.reshape(1, 1, L, S))

        return (mx.concatenate(key_rows, axis=0),
                mx.concatenate(value_rows, axis=0),
                None,
                mx.concatenate(mask_rows, axis=0))


    def update_and_fetch_paged(
        self,
        keys: mx.array,
        values: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
    ) -> "PagedKvMetadata":
        pass

    def add_request(self, prefilled: TinyKvCache, id: int):
        self.kv_caches[id] = prefilled

    def remove_request(self, id: int):
        if self.kv_caches[id] is None:
            raise ValueError(f"slot {id} is already empty")
        self.kv_caches[id].release()
        self.kv_caches[id] = None

class TinyKvFullCache(TinyKvCache):
    def __init__(self, capacity: int | None = None, growth_step: int = 256):
        if capacity is not None and (
            not isinstance(capacity, int) or isinstance(capacity, bool) or capacity < 0
        ):
            raise ValueError("capacity must be a non-negative integer or None")
        if type(growth_step) is not int or growth_step <= 0:
            raise ValueError("growth_step must be a positive integer")
        self.key_values = None
        self.offset = 0
        self.capacity = capacity
        self.growth_step = growth_step
        self.logical_copy_bytes = 0
        self.physical_growth_copy_bytes = 0
        self.slice_write_bytes = 0
        self.growth_copy_bytes = 0

    @property
    def uses_capacity(self) -> bool:
        return self.capacity is not None

    @property
    def allocated_capacity(self) -> int:
        """Number of allocated slots; distinct from the optional hard bound."""
        # Derived from the storage itself, so it can never drift out of sync.
        return 0 if self.key_values is None else self.key_values[0].shape[2]

    def _logical_key_values(self) -> tuple[mx.array, mx.array]:
        """Return only initialized tokens, never the unused physical tail."""
        k, v = self.key_values
        return k[:, :, : self.offset, :], v[:, :, : self.offset, :]

    def _grow(self, key: mx.array, value: mx.array, end: int):
        """Allocate storage for at least `end` tokens, rounded up to whole chunks."""
        new_capacity = -(-end // self.growth_step) * self.growth_step  # ceil to a chunk
        if self.capacity is not None:
            new_capacity = min(new_capacity, self.capacity)  # never grow past the bound
        B, H, _, D = key.shape
        new_k = mx.zeros((B, H, new_capacity, D), dtype=key.dtype)
        new_v = mx.zeros((B, H, new_capacity, value.shape[3]), dtype=value.dtype)
        if self.offset > 0:
            # Copy only the logical prefix; rewound or abandoned slots are dropped.
            old_k, old_v = self._logical_key_values()
            start = mx.array([0])
            new_k = mx.slice_update(new_k, old_k, start, axes=(2,))
            new_v = mx.slice_update(new_v, old_v, start, axes=(2,))
            copied = old_k.nbytes + old_v.nbytes
            self.logical_copy_bytes += copied
            self.physical_growth_copy_bytes += copied
            self.growth_copy_bytes += copied
        self.key_values = (new_k, new_v)

    def update_and_fetch(
        self,
        key: mx.array,
        value: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
    ) -> tuple[mx.array, mx.array, int, Optional[mx.array]]:
        end = self.offset + key.shape[2]
        # Check the hard bound before touching anything, so a rejected append
        # leaves the cache exactly as it was.
        if self.capacity is not None and end > self.capacity:
            raise ValueError(f"capacity {self.capacity} exceeded")
        if end > self.allocated_capacity:
            self._grow(key, value, end)  # once per chunk, not once per token
        k_store, v_store = self.key_values
        start = mx.array([self.offset])
        k_store = mx.slice_update(k_store, key, start, axes=(2,))
        v_store = mx.slice_update(v_store, value, start, axes=(2,))
        self.key_values = (k_store, v_store)
        self.slice_write_bytes += key.nbytes + value.nbytes
        self.offset = end
        return *self._logical_key_values(), self.offset, mask

    def materialize(self):
        pass

    def reset(self):
        """Reset logical length while retaining the allocated chunks."""
        self.offset = 0

    def rewind(self, n: int):
        if not isinstance(n, int) or isinstance(n, bool) or n < 0 or n > self.offset:
            raise ValueError(f"cannot rewind {n!r} tokens from offset {self.offset}")
        self.offset -= n
