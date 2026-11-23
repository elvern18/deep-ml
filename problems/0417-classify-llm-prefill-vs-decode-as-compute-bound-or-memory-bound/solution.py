def classify_llm_phases(num_params: int, sequence_length: int, batch_size: int, bytes_per_param: int, peak_flops: float, peak_bandwidth: float) -> dict:
    """
    Analyze prefill and decode phases of LLM inference using the Roofline Model.

    Args:
        num_params: Total number of model parameters
        sequence_length: Number of input tokens processed during prefill
        batch_size: Number of sequences processed in parallel during decode
        bytes_per_param: Memory footprint per parameter (e.g., 2 for FP16)
        peak_flops: Hardware peak compute throughput (FLOP/s)
        peak_bandwidth: Hardware peak memory bandwidth (bytes/s)

    Returns:
        Dictionary containing ridge_point and analysis dicts for 'prefill' and 'decode',
        each with total_flops, memory_bytes, arithmetic_intensity, bottleneck,
        achieved_flops, and utilization_percent.
    """
    ridge_point = peak_flops / peak_bandwidth

    prefill_flops = num_params * 2 * sequence_length
    prefill_memory_bytes = num_params * bytes_per_param
    prefill_ai = prefill_flops / prefill_memory_bytes
    prefill_bottle_neck = "" 
    if prefill_ai >= ridge_point:
        prefill_bottle_neck = "compute-bound"
    else:
        prefill_bottle_neck = "memory-bound"
    prefill_acheived_performance = min(prefill_ai * peak_bandwidth, peak_flops)
    prefill_hardware_utilization_percenateg = prefill_acheived_performance / peak_flops * 100 

    prefill_dict = {
        "total_flops": prefill_flops,
        "memory_bytes": prefill_memory_bytes,
        "arithmetic_intensity": prefill_ai,
        "bottleneck": prefill_bottle_neck,
        "achieved_flops": prefill_acheived_performance,
        "utilization_percent": prefill_hardware_utilization_percenateg
    }

    decode_flops = num_params * 2 * batch_size
    decode_memory = num_params * bytes_per_param
    decode_ai = decode_flops / decode_memory
    decode_bottleneck = "" 
    if decode_ai < ridge_point:
        decode_bottleneck = "memory-bound"
    else:
        decode_bottleneck = "compute-bound"
    decode_achieved_flops = min(decode_ai * peak_bandwidth, peak_flops) 
    decode_utilization = decode_achieved_flops / peak_flops * 100 
    decode_dict = {
        "total_flops": decode_flops,
        "memory_bytes": decode_memory,
        "arithmetic_intensity": decode_ai,
        "bottleneck": decode_bottleneck,
        "achieved_flops": decode_achieved_flops,
        "utilization_percent": decode_utilization
    }

    return {
        "ridge_point": ridge_point,
        "prefill": prefill_dict,
        "decode": decode_dict
    }
