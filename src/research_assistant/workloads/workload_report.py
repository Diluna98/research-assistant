from research_assistant.gpu.gpu_clock_reasons import decode_clock_reasons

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
        additional_metrics = [
            (
                "Average GPU power",
                "average_power_w",
                "W"
            ),
            (
                "Peak GPU power",
                "peak_power_w",
                "W"
            ),
            (
                "Average GPU processing clock",
                "average_sm_clock_mhz",
                "MHz"
            ),
            (
                "Minimum sampled processing clock",
                "minimum_sm_clock_mhz",
                "MHz"
            ),
            (
                "Average GPU memory clock",
                "average_memory_clock_mhz",
                "MHz"
            )
        ]

        for label, key, unit in additional_metrics:

            value = gpu_metrics.get(key)

            if value is None:
                displayed_value = "unavailable"

            else:
                displayed_value = f"{value:.1f} {unit}"

            lines.append(
                f"{label}: {displayed_value}"
            )

        clock_masks = gpu_metrics.get(
            "clock_event_reasons_observed",
            []
        )

        if clock_masks:

            lines.append("Clock events observed:")

            for mask in clock_masks:

                reasons = decode_clock_reasons(mask)

                lines.append(
                    f"  {mask}: {', '.join(reasons)}"
                )

        else:

            lines.append(
                "Clock event reasons: unavailable"
            )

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

        lines.extend([
            "",
            "Possible performance regression detected.",
            "",
            "GPU evidence assessment:"
        ])

        diagnostics = result.get("diagnostics") or {}

        analysis = diagnostics.get("evidence_analysis")

        plan = diagnostics.get("plan")

        if plan is not None:

            lines.extend([
                "",
                "Selected diagnostic action:",
                f"Tools: {', '.join(plan['tools'])}",
                f"Reason: {plan['reason']}"
            ])

        if analysis is None:

            lines.append(
                "GPU evidence analysis unavailable."
            )

        else:

            thermal = analysis["thermal_restriction_observed"]
            power = analysis["power_restriction_observed"]
            hardware = analysis["hardware_slowdown_observed"]

            signals = [thermal, power, hardware]

            if any(value is None for value in signals):

                lines.append(
                    "Insufficient clock event telemetry "
                    "to assess GPU restrictions."
                )

            else:

                if thermal:

                    lines.append(
                        "Observed: GPU thermal clock "
                        "restriction signal."
                    )

                if power:

                    lines.append(
                        "Observed: GPU power management "
                        "restriction signal."
                    )

                if hardware:

                    lines.append(
                        "Observed: GPU hardware slowdown signal."
                    )

                if not any(signals):

                    lines.append(
                        "No thermal, power, or hardware slowdown "
                        "flags were observed in the samples."
                    )

            events = analysis.get("clock_events", [])

            if any(
                event.startswith("unknown_bits:")
                for event in events
            ):

                lines.append(
                    "Warning: Some GPU clock event bits "
                    "were not recognized."
                )

            lines.append(
                "These observations do not establish "
                "the cause of the performance regression."
            )

            lines.append("")
            lines.append("Recommended investigations:")

            if any(value is None for value in signals):

                lines.append(
                    "Restore GPU telemetry and repeat the benchmark "
                    "before assessing clock restrictions."
                )

            if thermal:

                lines.append(
                    "Inspect GPU temperature and clock "
                    "behavior during repeated inference."
                )

            if power:

                lines.append(
                    "Inspect GPU power limits and the "
                    "active laptop power configuration."
                )

            if hardware:

                lines.append(
                    "Investigate hardware slowdown events "
                    "using detailed GPU telemetry."
                )

            if not any(value is True for value in signals):

                lines.append(
                    "Investigate CPU activity, competing "
                    "workloads, and inference execution timing."
                )

    return "\n".join(lines)


def format_diagnosis_markdown(result):
    evaluation = result["evaluation"]
    benchmark = evaluation["benchmark"]
    comparison = evaluation["comparison"]
    diagnostics = result.get("diagnostics") or {}

    status = comparison["status"]

    lines = [
        "### Inference Performance Diagnosis",
        "",
        f"**Model:** `{benchmark['model']}`",
        "",
        f"**Status:** {status.replace('_', ' ').title()}",
        "",
        "#### Performance Comparison",
        "",
        "| Metric | Measurement |",
        "| :--- | ---: |",
        f"| Generation speed | {benchmark['average_speed']:.2f} tokens/s |",
        f"| Speed change | {comparison['speed_change_percent']:+.2f}% |",
        f"| Average latency | {benchmark['average_latency']:.3f} s |",
        f"| Latency change | {comparison['latency_change_percent']:+.2f}% |",
        "",
    ]

    if status != "possible_regression":
        lines.append(
            "**Conclusion:** Performance is within the "
            "configured regression tolerance."
        )
        return "\n".join(lines)

    lines.extend([
        "#### Hardware Evidence",
        "",
    ])

    metrics = benchmark.get("gpu_metrics") or {}

    if metrics:
        lines.extend([
            f"**Average GPU utilization:** "
            f"{metrics['average_utilization_percent']:.1f}%",
            "",
            f"**Maximum temperature:** "
            f"{metrics['maximum_temperature_c']} °C",
            "",
            f"**Peak VRAM:** "
            f"{metrics['peak_memory_used_mib']} MiB",
            "",
        ])
    else:
        lines.extend([
            "GPU telemetry was unavailable.",
            "",
        ])

    analysis = diagnostics.get("evidence_analysis") or {}
    events = analysis.get("clock_events", [])

    if events:
        lines.extend([
            "**Clock events observed:** "
            + ", ".join(f"`{event}`" for event in events),
            "",
        ])
    else:
        lines.extend([
            "Clock restriction evidence is unavailable.",
            "",
        ])

    lines.extend([
        "#### Additional Investigation",
        "",
    ])

    plan = diagnostics.get("plan")

    if plan:
        lines.extend([
            f"**Selected tools:** "
            f"`{', '.join(plan.get('tools', []))}`",
            "",
            plan.get("reason", ""),
            "",
        ])

    processes = diagnostics.get("gpu_processes")

    if processes:
        if "error" in processes:
            lines.extend([
                f"Process inspection failed: {processes['error']}",
                "",
            ])
        else:
            count = processes.get("count", 0)

            lines.extend([
                f"**GPU processes reported:** {count}",
                "",
                f"Showing up to 8 of {count} reported processes.",
                "",
            ])

            for process in processes.get("processes", [])[:8]:
                name = process.get("name") or "Unknown"
                pid = process.get("pid", "Unknown")

                lines.append(f"* `{name}` (PID: {pid})")

            lines.extend([
                "",
                "These processes were observed after inference. "
                "Their presence does not establish that they "
                "caused the performance regression.",
                "",
            ])

    lines.extend([
        "#### Diagnostic Conclusion",
        "",
        "**Confirmed:** The benchmark exceeded the configured "
        "regression tolerance.",
        "",
        "**Cause:** Not yet established.",
        "",
        "**Next investigation:** Compare repeated benchmarks "
        "under controlled power conditions and examine CPU "
        "activity, competing workloads, and inference timing.",
    ])

    return "\n".join(lines)