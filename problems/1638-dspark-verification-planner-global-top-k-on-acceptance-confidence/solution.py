import numpy as np


def marginal_values(conf):
    """Cumulative product of confidences along each row."""
    return np.cumprod(np.asarray(conf, dtype=float), axis=1)



def plan_verification(conf, budget):
    """Global top-k of marginal values; return per-sequence lengths and the expected accepted length."""
    
    mv = marginal_values(conf)
    R, D = mv.shape
    cands = sorted((-mv[r, j], r, j) for r in range(R) for j in range(D))
    k = min(budget, R * D)
    lengths = [0] * R

    for _, r, _ in cands[:k]:
        lengths[r] += 1

    total = sum(mv[r, :L].sum() for r, L in enumerate(lengths))
    
    return {"lengths": [int(L) for L in lengths],
            "expected_accepted": round(float(total), 4),
            "verified": int(sum(lengths))}


def fixed_length_plan(conf, m):
    """Verify the first m drafts of every sequence."""
    mv = marginal_values(conf)
    R, D = mv.shape
    m = max(0, min(m, D))
    lengths = [m] * R  
    total = sum(mv[r, :L].sum() for r, L in enumerate(lengths))
    return {"lengths": [int(L) for L in lengths],
            "expected_accepted": round(float(total), 4),
            "verified": int(sum(lengths))}