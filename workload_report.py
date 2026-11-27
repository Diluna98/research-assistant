
def format_diagnosis_report(result):

    evaluation = result["evaluation"]

    benchmark = evaluation["benchmark"]
    comparison = evaluation["comparison"]

    status = comparison["status"]

    lines = [
        "GPU Workload Evaluation",
        "",
        f"Model: {benchmark['model']}",
        f"Runs: {benchmark['runs']}",
        f"Average speed: "
        f"{benchmark['average_speed']:.2f} tokens/s",
        f"Average latency: "
        f"{benchmark['average_latency']:.3f} seconds",
        "",
        "Baseline comparison:",
        f"Speed change: "
        f"{comparison['speed_change_percent']:+.2f}%",
        f"Latency change: "
        f"{comparison['latency_change_percent']:+.2f}%",
        f"Status: {status}"
    ]

    telemetry_status = benchmark.get(
        "gpu_telemetry_status",
        "unavailable"
    )

    gpu_metrics = benchmark.get("gpu_metrics")

    lines.extend([
        "",
        "GPU telemetry:",
        f"Status: {telemetry_status}"
    ])

    if gpu_metrics is not None:

        lines.extend([
            f"Samples collected: "
            f"{gpu_metrics['sample_count']}",

            f"Average GPU utilization: "
            f"{gpu_metrics['average_utilization_percent']:.1f}%",

            f"Peak GPU memory: "
            f"{gpu_metrics['peak_memory_used_mib']} MiB",

            f"Maximum GPU temperature: "
            f"{gpu_metrics['maximum_temperature_c']} °C"
        ])

    else:

        lines.append(
            "No GPU telemetry measurements available."
        )

    if telemetry_status == "partial":

        lines.append(
            "Warning: GPU telemetry is incomplete."
        )

    elif telemetry_status == "unavailable":

        lines.append(
            "Warning: GPU performance cannot be assessed "
            "from telemetry."
        )

    if status == "within_tolerance":
        lines.append(
            "No regression detected under the configured "
            "tolerance. Additional diagnostics were skipped."
        )

    elif status == "possible_regression":
        lines.append(
            "Possible performance regression detected."
        )

        diagnostics = result.get("diagnostics")

        if diagnostics is not None:
            lines.append(
                f"Diagnostics: {diagnostics}"
            )

    return "\n".join(lines)