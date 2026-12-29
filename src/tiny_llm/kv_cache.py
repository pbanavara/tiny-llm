from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Optional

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

    def update_and_fetch(
        self,
        keys: mx.array,
        values: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
    ) -> tuple[mx.array, mx.array, int, Optional[mx.array]]:
        pass

    def update_and_fetch_paged(
        self,
        keys: mx.array,
        values: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
    ) -> "PagedKvMetadata":
        pass

    def add_request(self, prefilled: TinyKvCache, id: int):
        pass

    def remove_request(self, id: int):
        pass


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
        self.allocated_capacity = 0
        self.logical_key_value = None

    @property
    def uses_capacity(self) -> bool:
        return self.capacity is not None

    def _logical_key_values(self) -> tuple[mx.array, mx.array]:
        """Return only initialized tokens, never the unused physical tail."""
        k, v = self.key_values
        return k[:, :, :self.offset, :], v[:, :, :self.offset, :]


    def update_and_fetch(
        self,
        key: mx.array,
        value: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
    ) -> tuple[mx.array, mx.array, int, Optional[mx.array]]:
        L_new = key.shape[2]
        end = self.offset + L_new
        if end > self.allocated_capacity:
            if self.capacity is None:
                if self.key_values is None:
                    self.key_values = (key, value)
                else:
                    cached_key, cached_value = self.key_values
                    # concat copies the whole old prefix into a new buffer
                    copied = cached_key.nbytes + cached_value.nbytes
                    self.logical_copy_bytes += copied
                    self.growth_copy_bytes += copied
                    self.key_values = (
                        mx.concat([cached_key, key], axis=2),
                        mx.concat([cached_value, value], axis=2),
                    )
                self.offset = end
                return self.key_values[0], self.key_values[1], self.offset, mask

            if end > self.capacity: # Does not fit in current storage
                raise ValueError(f"capacity {self.capacity} exceeded")
            else: # First append
                B, H, _, D = key.shape
                self.key_values = (
                    mx.zeros((B, H, self.capacity, D), dtype=key.dtype),
                    mx.zeros((B, H, self.capacity, value.shape[3]), dtype=value.dtype),
                )
                self.allocated_capacity = self.capacity
        # slice and copy from existing key and value vector to self.key_values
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
        """Reset logical length while retaining bounded physical storage."""
        self.offset = 0
        if self.capacity is None:
            self.key_values = None

    def rewind(self, n: int):
        if n < 0 or n > self.offset:
            raise ValueError(f"cannot rewind {n} tokens from offset {self.offset}")
        self.offset -= n
