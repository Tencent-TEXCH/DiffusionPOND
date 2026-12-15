"""Bounded CPU cache for a frozen encoder owned by one rollout pipeline."""

from collections import OrderedDict


class FrozenTextCache:
    def __init__(self, max_bytes):
        self.max_bytes = max_bytes
        self.entries = OrderedDict()
        self.bytes = self.hits = self.misses = 0

    def get(self, key, device):
        entry = self.entries.pop(key, None)
        if entry is None:
            self.misses += 1
            return None
        self.entries[key] = entry
        self.hits += 1
        # Always isolate the consumer, including CPU tests: no alias can mutate
        # the stored value. CPU storage survives rollout allocator sleep/wake.
        return tuple(value.to(device=device, copy=True) for value in entry)

    def put(self, key, values):
        size = sum(value.numel() * value.element_size() for value in values)
        if size > self.max_bytes:
            return
        previous = self.entries.pop(key, None)
        if previous is not None:
            self.bytes -= sum(value.numel() * value.element_size() for value in previous)
        while self.entries and self.bytes + size > self.max_bytes:
            _, old = self.entries.popitem(last=False)
            self.bytes -= sum(value.numel() * value.element_size() for value in old)
        self.entries[key] = tuple(value.detach().to(device="cpu", copy=True) for value in values)
        self.bytes += size
