"""BM25-style lexical sparse vectors from token ids."""

from collections import Counter

from tokenizers import Tokenizer


def _special_token_ids(tokenizer: Tokenizer) -> set[int]:
    return {
        token_id
        for token_id, added in tokenizer.get_added_tokens_decoder().items()
        if added.special
    }


def _encode_without_special(tokenizer: Tokenizer, text: str) -> list[int]:
    special_ids = _special_token_ids(tokenizer)
    encoding = tokenizer.encode(text.lower(), add_special_tokens=False)
    return [token_id for token_id in encoding.ids if token_id not in special_ids]


def lexical_vector(
    tokenizer: Tokenizer,
    text: str,
    k1: float = 1.2,
    b: float = 0.75,
    avgdl: float = 256.0,
) -> tuple[list[int], list[float]]:
    """Build sorted token ids and BM25-style term-frequency weights for text."""
    token_ids = _encode_without_special(tokenizer, text)
    dl = len(token_ids)
    if dl == 0:
        return [], []
    counts = Counter(token_ids)
    denominator_base = k1 * (1 - b + b * dl / avgdl)
    indices: list[int] = []
    values: list[float] = []
    for token_id in sorted(counts):
        tf = counts[token_id]
        weight = tf * (k1 + 1) / (tf + denominator_base)
        indices.append(token_id)
        values.append(weight)
    return indices, values


def lexical_query_vector(tokenizer: Tokenizer, text: str) -> tuple[list[int], list[float]]:
    """Build sorted unique token ids with unit weights for a query."""
    indices = sorted(set(_encode_without_special(tokenizer, text)))
    return indices, [1.0] * len(indices)
