def plan_diagnostics(analysis):

    telemetry_status = analysis.get(
        "telemetry_status",
        "unavailable"
    )

    signals = [
        analysis.get("thermal_restriction_observed"),
        analysis.get("power_restriction_observed"),
        analysis.get("hardware_slowdown_observed")
    ]

    events = analysis.get("clock_events", [])

    if (
        telemetry_status != "available"
        or any(signal is None for signal in signals)
    ):

        return {
            "tools": ["read_gpu_telemetry"],
            "reason": (
                "GPU telemetry is missing or incomplete. "
                "Check whether current measurements "
                "can be recovered."
            )
        }

    if (
        any(signal is True for signal in signals)
        or any(
            event.startswith("unknown_bits:")
            for event in events
        )
    ):

        return {
            "tools": ["read_gpu_telemetry"],
            "reason": (
                "GPU clock restriction events were observed. "
                "Inspect the current GPU state."
            )
        }

    return {
        "tools": ["read_gpu_processes"],
        "reason": (
            "No known thermal, power, or hardware slowdown "
            "events were observed. Investigate competing "
            "GPU processes."
        )
    }