import pytest

from research_assistant.workloads.workload_analysis import analyze_gpu_evidence


@pytest.mark.parametrize(
    "masks, thermal, power, hardware",
    [
        (["0x0"], False, False, False),
        (["0x1"], False, False, False),
        (["0x20"], True, False, False),
        (["0x4"], False, True, False),
        (["0x8"], False, False, True),
        (["0x24"], True, True, False)
    ]
)
def test_clock_restriction_analysis(
    masks,
    thermal,
    power,
    hardware
):

    benchmark = {
        "gpu_telemetry_status": "available",
        "gpu_metrics": {
            "clock_event_reasons_observed": masks
        }
    }

    result = analyze_gpu_evidence(benchmark)

    assert result["thermal_restriction_observed"] == thermal

    assert result["power_restriction_observed"] == power

    assert result["hardware_slowdown_observed"] == hardware


def test_missing_gpu_telemetry():

    benchmark = {
        "gpu_telemetry_status": "unavailable",
        "gpu_metrics": None
    }

    result = analyze_gpu_evidence(benchmark)

    assert result["thermal_restriction_observed"] is None

    assert result["power_restriction_observed"] is None

    assert result["hardware_slowdown_observed"] is None


def test_missing_clock_events():

    benchmark = {
        "gpu_telemetry_status": "available",
        "gpu_metrics": {
            "clock_event_reasons_observed": []
        }
    }

    result = analyze_gpu_evidence(benchmark)

    assert result["thermal_restriction_observed"] is None

    assert result["power_restriction_observed"] is None

    assert result["hardware_slowdown_observed"] is None