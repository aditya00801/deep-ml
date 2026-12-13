def classify_llm_phases(num_params: int, sequence_length: int, batch_size: int, bytes_per_param: int, peak_flops: float, peak_bandwidth: float) -> dict:
    """
    Analyze prefill and decode phases of LLM inference using the Roofline Model.
    """
    ridge_point = peak_flops / peak_bandwidth
    memory_bytes = num_params * bytes_per_param  # weights loaded once per phase

    def analyze(tokens: int) -> dict:
        total_flops = 2 * num_params * tokens
        intensity = total_flops / memory_bytes

        # Equality with the ridge point counts as compute-bound
        bottleneck = "compute-bound" if intensity >= ridge_point else "memory-bound"

        # Roofline: the lower of the compute roof and the bandwidth roof
        achieved = min(peak_flops, intensity * peak_bandwidth)
        utilization = achieved / peak_flops * 100

        return {
            "total_flops": total_flops,
            "memory_bytes": memory_bytes,
            "arithmetic_intensity": round(intensity, 4),
            "bottleneck": bottleneck,
            "achieved_flops": round(float(achieved), 4),
            "utilization_percent": round(utilization, 4),
        }

    return {
        "ridge_point": round(ridge_point, 4),
        "prefill": analyze(sequence_length),
        "decode": analyze(batch_size),
    }