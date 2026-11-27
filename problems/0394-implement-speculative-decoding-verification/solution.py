import torch

def speculative_decode_verify(draft_tokens: list, draft_probs: torch.Tensor, target_probs: torch.Tensor, coin_flips: list, resample_coin: float) -> torch.Tensor:
    """
    Verify draft tokens using speculative decoding.
    
    Args:
        draft_tokens: List of K drafted token indices
        draft_probs: K x V tensor, draft model distributions at each position
        target_probs: K x V tensor, target model distributions at each position
        coin_flips: K random values in [0,1) for acceptance decisions
        resample_coin: Random value in [0,1) for resampling on rejection
    
    Returns:
        torch.Tensor of accepted/resampled token indices
    """
    draft_probs = torch.as_tensor(draft_probs, dtype=torch.float64)
    target_probs = torch.as_tensor(target_probs, dtype=torch.float64)
    res = [] 
    K = len(draft_tokens) 
    for i in range(K): 
        draft_token_idx = draft_tokens[i] 
        draft_prob = draft_probs[i][draft_token_idx]
        target_prob = target_probs[i][draft_token_idx] 

        acceptance_prob = min(1, target_prob / draft_prob)

        if acceptance_prob > coin_flips[i]: 
            # move to next position
            res.append(draft_token_idx) 

        else:
            residual = torch.clamp(target_probs[i] - draft_probs[i], min=0)
            residual = residual / torch.sum(residual) 
            cdf = torch.cumsum(residual, dim = 0) 

            valid = torch.nonzero(residual > 0).flatten()   # nonzero-mass tokens only
            hits = valid[cdf[valid] >= resample_coin]       # those whose cdf reached the coin
            res.append(int(hits[0]) if len(hits) else int(valid[-1]))  # first hit, else fallback
                
            break 
    
    return torch.tensor(res)

