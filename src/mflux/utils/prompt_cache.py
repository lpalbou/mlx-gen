from typing import TypeVar

Value = TypeVar("Value")


class PromptCache:
    # A bounded least-recently-used cache over the plain dict a model holds as prompt_cache. A FLUX.2 Klein 9B entry
    # holds about 12-13 MB of embeddings, so 8 entries stay near 100 MB while covering the multi-seed and edit-host
    # repeat patterns; hosts that stream many prompts through one resident model are why it is bounded at all.
    MAX_ENTRIES = 8

    @staticmethod
    def get(cache: dict[str, Value] | None, key: str) -> Value | None:
        if cache is None or key not in cache:
            return None
        # A hit moves the entry to the end, so the oldest unused prompt is the first one out.
        cache[key] = cache.pop(key)
        return cache[key]

    @staticmethod
    def put(cache: dict[str, Value] | None, key: str, value: Value) -> Value:
        if cache is not None:
            cache[key] = value
            while len(cache) > PromptCache.MAX_ENTRIES:
                cache.pop(next(iter(cache)))
        return value
