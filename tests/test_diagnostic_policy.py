import pytest

from research_assistant.workloads.diagnostic_policy import plan_diagnostics


@pytest.mark.parametrize(
    "changes, expected_tool",
    [
        (
            {},
            "read_gpu_processes"
        ),
        (
            {"thermal_restriction_observed": True},
            "read_gpu_telemetry"
        ),
        (
            {"power_restriction_observed": True},
            "read_gpu_telemetry"
        ),
        (
            {"hardware_slowdown_observed": True},
            "read_gpu_telemetry"
        ),
        (
            {"telemetry_status": "unavailable"},
            "read_gpu_telemetry"
        ),
        (
            {"thermal_restriction_observed": None},
            "read_gpu_telemetry"
        ),
        (
            {"clock_events": ["unknown_bits:0x200"]},
            "read_gpu_telemetry"
        )
    ]
)
def test_diagnostic_policy(changes, expected_tool):

    analysis = {
        "telemetry_status": "available",
        "thermal_restriction_observed": False,
        "power_restriction_observed": False,
        "hardware_slowdown_observed": False,
        "clock_events": ["none"]
    }

    analysis.update(changes)

    plan = plan_diagnostics(analysis)

    assert plan["tools"] == [expected_tool]

    assert isinstance(plan["reason"], str)

    assert plan["reason"]