from research_assistant.gpu.gpu_clock_reasons import decode_clock_reasons


THERMAL_REASONS = {
    "software_thermal_slowdown",
    "hardware_thermal_slowdown"
}

POWER_REASONS = {
    "software_power_cap",
    "hardware_power_brake"
}


def analyze_gpu_evidence(benchmark):

    quality = benchmark.get(
        "gpu_telemetry_status",
        "unavailable"
    )

    metrics = benchmark.get("gpu_metrics")

    if not metrics:

        return {
            "telemetry_status": quality,
            "clock_events": [],
            "thermal_restriction_observed": None,
            "power_restriction_observed": None,
            "hardware_slowdown_observed": None
        }

    masks = metrics.get(
        "clock_event_reasons_observed",
        []
    )

    if not masks:

        return {
            "telemetry_status": quality,
            "clock_events": [],
            "thermal_restriction_observed": None,
            "power_restriction_observed": None,
            "hardware_slowdown_observed": None
        }

    events = set()

    for mask in masks:

        events.update(
            decode_clock_reasons(mask)
        )

    return {
        "telemetry_status": quality,

        "clock_events": sorted(events),

        "thermal_restriction_observed": bool(
            events & THERMAL_REASONS
        ),

        "power_restriction_observed": bool(
            events & POWER_REASONS
        ),

        "hardware_slowdown_observed": (
            "hardware_slowdown" in events
        )
    }