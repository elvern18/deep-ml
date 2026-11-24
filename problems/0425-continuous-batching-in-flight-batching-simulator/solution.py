import queue 
def continuous_batching_sim(requests: list[dict], max_batch_size: int) -> dict:
    """
    Simulate continuous batching for LLM inference.
    
    Args:
        requests: List of dicts with 'arrival_time' (int) and 'tokens_needed' (int)
        max_batch_size: Maximum concurrent sequences in the batch
    
    Returns:
        Dict with 'total_time', 'avg_latency', 'avg_ttft', 'throughput'
    """
    
    q = queue.Queue() 
    active = []
    results = [] 
    completed = 0 
    t = 0 
    while completed < len(requests): 
        for i, request in enumerate(requests):

            # 1. arrive 
            if request["arrival_time"] == t: 
                # if len(active) >= max_batch_size: 
                request["remaining_tokens"] = request["tokens_needed"]
                q.put(request)
            
            # 2. fill
        
        while len(active) < max_batch_size and not q.empty(): 
            req = q.get()
            req["start_time"] = t
            active.append(req) 
        
        # 3. generate 
        for req in active:
            req["remaining_tokens"] -= 1 

        # 4. complete 
        still_active = [] 
        for req in active:
            if req["remaining_tokens"] <= 0:
                req["completion_time"] = t 
            
                results.append(req)

                completed += 1 
            else: 
                still_active.append(req) 
        
        active = still_active 

        if completed == len(requests):
            break 
            

        if q.empty() and len(active) == 0: 
            next_t = float("inf")
            for req in requests:
                if req["arrival_time"] > t:
                    next_t = min(req["arrival_time"], next_t) 
            t = next_t 
        
        else:
            t += 1 

    # metrics 
    total_time = t + 1 
    avg_latency = sum(
        r["completion_time"] - r["arrival_time"]
        for r in results
    ) / len(requests)

    avg_ttft = sum(
        r["start_time"] - r["arrival_time"]
        for r in results
    ) / len(requests)

    throughput = sum(r["tokens_needed"] for r in requests) / total_time
    
    return {
        "total_time": total_time,
        "avg_latency": round(avg_latency, 4),
        "avg_ttft": round(avg_ttft, 4),
        "throughput": round(throughput, 4),
    }
            
                



    