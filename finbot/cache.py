"""A small thread-safe LRU cache that counts its hits and misses.

functools.lru_cache would work for a pure function, but we need (a) to share
one cache across Streamlit sessions and benchmark threads, (b) to bypass it
on demand (`use_cache=False` for the no-cache benchmark), and (c) hit/miss
counts for the benchmark report. Hence this tiny class.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any, Hashable

_MISSING = object()


class LRUCache:
    def __init__(self, maxsize: int = 512):
        self.maxsize = maxsize
        self._data: OrderedDict[Hashable, Any] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: Hashable) -> tuple[bool, Any]:
        with self._lock:
            value = self._data.get(key, _MISSING)
            if value is _MISSING:
                self.misses += 1
                return False, None
            self._data.move_to_end(key)  # mark as most recently used
            self.hits += 1
            return True, value

    def put(self, key: Hashable, value: Any) -> None:
        if self.maxsize <= 0:
            return
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self.maxsize:
                self._data.popitem(last=False)  # evict least recently used

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self.hits = 0
            self.misses = 0

    def __len__(self) -> int:
        return len(self._data)

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {
            "size": len(self._data),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": (self.hits / total) if total else 0.0,
        }
