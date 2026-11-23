import torch

def estimate_kv_cache_size(model_config: dict, batch_size: int, seq_len: int) -> dict:
    """
    Estimate the KV cache memory footprint for a Transformer model using PyTorch.

    Args:
        model_config: Dictionary with model architecture parameters:
            - 'num_layers': Number of transformer layers
            - 'num_attention_heads': Number of query attention heads
            - 'num_kv_heads' (optional): Number of KV heads (defaults to num_attention_heads)
            - 'hidden_size': Model hidden dimension
            - 'dtype_bytes': Bytes per element (e.g., 2 for FP16)
        batch_size: Number of sequences in the batch
        seq_len: Number of cached tokens

    Returns:
        Dictionary with keys:
            - 'kv_cache_elements': Total scalar elements in KV cache (int)
            - 'kv_cache_size_bytes': Total memory in bytes (int)
            - 'kv_cache_size_mb': Total memory in MB, rounded to 4 decimal places
            - 'per_layer_size_mb': Memory per layer in MB, rounded to 4 decimal places
            - 'per_token_size_kb': Memory per token (single seq) in KB, rounded to 4 decimal places
    """
    # Your code here
    head_dim = model_config['hidden_size'] / model_config['num_attention_heads']
    num_kv_heads = model_config['num_attention_heads'] if "num_kv_heads" not in model_config else model_config['num_kv_heads']
    total_elements = batch_size * seq_len * model_config["num_layers"] * num_kv_heads * head_dim * 2 
    total_bytes = total_elements * model_config["dtype_bytes"]
    total_mb = total_bytes / (1024 ** 2)
    per_layer_size_mb = total_mb / model_config["num_layers"]
    per_token_size_kb = model_config["num_layers"] * model_config["dtype_bytes"] * num_kv_heads * head_dim * 2 / 1024

    return {
        "kv_cache_elements": int(total_elements),
        "kv_cache_size_bytes": int(total_bytes),
        "kv_cache_size_mb": round(total_mb, 4),
        "per_layer_size_mb": round(per_layer_size_mb, 4),
        "per_token_size_kb": round(per_token_size_kb) 
    }