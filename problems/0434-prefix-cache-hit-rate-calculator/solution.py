def prefix_cache_hit_rate(prompts: list, cache: list) -> dict:
    """
    Calculate the prefix cache hit rate for a batch of tokenized prompts.

    Args:
        prompts: List of tokenized prompts (list of list of ints).
        cache: List of cached prefixes (list of list of ints).

    Returns:
        Dictionary with 'hit_rate', 'cached_tokens', and 'total_tokens'.
    """
    # Your code here
    cached_tokens, total_tokens = 0, 0
    for prompt in prompts:
        curr_prompt_cache_tokens = 0 
        for curr_cache in cache: 
            curr_cache_tokens = 0 
            for i in range(min(len(prompt), len(curr_cache))):
                if prompt[i] == curr_cache[i]:
                    curr_cache_tokens += 1 
                else:
                    curr_cache_tokens = 0 
                    break 
            curr_prompt_cache_tokens = max(curr_cache_tokens, curr_prompt_cache_tokens)
        total_tokens += len(prompt) 
        cached_tokens += curr_prompt_cache_tokens
    
    return {
        'hit_rate': round(cached_tokens / total_tokens, 4),
        'cached_tokens': cached_tokens,
        "total_tokens": total_tokens
    }
