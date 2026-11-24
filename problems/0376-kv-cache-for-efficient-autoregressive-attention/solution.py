import torch

def kv_cache_attention_step(x_new: torch.Tensor, W_Q: torch.Tensor, W_K: torch.Tensor, W_V: torch.Tensor, cache: tuple) -> tuple:
    """
    Perform a single attention step with KV caching.
    
    Args:
        x_new: New token embedding, shape (d_model,)
        W_Q: Query projection matrix, shape (d_model, d_k)
        W_K: Key projection matrix, shape (d_model, d_k)
        W_V: Value projection matrix, shape (d_model, d_v)
        cache: Tuple (K_cache, V_cache) of tensors or None if first step
    
    Returns:
        Tuple (output, updated_cache) where output is shape (d_v,)
        and updated_cache is (K_new, V_new)
    """
    
    q = x_new @ W_Q 
    k = x_new @ W_K 
    k = k.unsqueeze(0) # 1 x d_k  
    v = x_new @ W_V 
    v = v.unsqueeze(0) 

    if cache is None: 
        K, V = k, v 
    else:
        K_cache, V_cache = cache 
        K = torch.cat([K_cache, k], dim = 0)
        V = torch.cat([V_cache, v], dim = 0)
     
    d_k = W_K.shape[1] 
    scores = K @ q / (d_k ** 0.5) 
    probs = torch.softmax(scores, dim = 0) 
    output = probs @ V 
    return (output, (K, V)) 