import numpy as np

def speculative_decode(draft_probs, target_probs, draft_tokens, random_coins):
    """
    Simulate one round of speculative decoding.
    
    Args:
        draft_probs: List of K numpy arrays, each a probability distribution over vocabulary
        target_probs: List of K+1 numpy arrays, each a probability distribution over vocabulary
        draft_tokens: List of K token indices proposed by the draft model
        random_coins: List of K floats in [0,1) for acceptance decisions
    
    Returns:
        Dictionary with keys:
            - 'accepted_tokens': list of int token indices
            - 'num_generated': int total tokens produced
            - 'acceptance_rate': float fraction of draft tokens accepted (rounded to 4 decimals)
    """
    K = len(draft_tokens)

    accepted_tokens = []
    num_accepted = 0

    for i in range(K):
        token_index = draft_tokens[i]

        draft_prob = draft_probs[i][token_index]
        target_prob = target_probs[i][token_index]

        alpha = min(1.0, target_prob / draft_prob)

        if random_coins[i] < alpha:
            accepted_tokens.append(token_index)
            num_accepted += 1

        else:
            residual = np.maximum(
                target_probs[i] - draft_probs[i],
                0
            )

            residual = residual / residual.sum()

            replacement_token_idx = np.argmax(residual)

            accepted_tokens.append(replacement_token_idx)
            break

    # All draft tokens accepted: generate bonus token
    if num_accepted == K:
        bonus_token = np.argmax(target_probs[K])
        accepted_tokens.append(bonus_token)

    return {
        "accepted_tokens": accepted_tokens,
        "num_generated": len(accepted_tokens),
        "acceptance_rate": round(num_accepted / K, 4) if K > 0 else 0.0
    }


        

            
