import numpy as np

def paged_attention(
    query: np.ndarray,
    key_cache: np.ndarray,
    value_cache: np.ndarray,
    block_table: list,
    context_len: int
) -> np.ndarray:
    """
    Perform scaled dot-product attention with paged KV cache.

    Args:
        query:       (num_heads, head_dim) query for a single token
        key_cache:   (num_physical_blocks, block_size, num_heads, head_dim)
        value_cache: (num_physical_blocks, block_size, num_heads, head_dim)
        block_table: list of physical block indices (logical -> physical)
        context_len: number of valid KV tokens in the sequence

    Returns:
        (num_heads, head_dim) attention output, rounded to 4 decimal places
    """

    num_heads, head_dim = query.shape
    block_size = key_cache.shape[1]

    num_blocks = -(-context_len // block_size) # ceiling(context_len / block_size)

    physical = np.asarray(block_table[:num_blocks], dtype=np.intp)

    keys = key_cache[physical].reshape(-1, *key_cache.shape[2:])[:context_len]        # (T, H, D)
    values = value_cache[physical].reshape(-1, *value_cache.shape[2:])[:context_len]  # (T, H, D)

    scores = np.einsum("hd,thd->ht", query, keys) * (1.0 / np.sqrt(head_dim))         # (H, T)


    scores = scores - scores.max(axis=1, keepdims=True)
    weights = np.exp(scores)
    weights /= weights.sum(axis=1, keepdims=True)

    out = np.einsum("ht,thd->hd", weights, values)                                     # (H, D)

    return np.round(out, 4)