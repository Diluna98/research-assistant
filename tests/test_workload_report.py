import pytest

from research_assistant.workloads.workload_report import format_diagnosis_report


GPU_METRICS = {
    "sample_count": 30,
    "average_utilization_percent": 92.0,
    "peak_memory_used_mib": 4208,
    "maximum_temperature_c": 56
}


def make_result(telemetry_status, gpu_metrics):

    return {
        "evaluation": {
            "benchmark": {
                "model": "test-model",
                "runs": 5,
                "average_speed": 60.0,
                "average_latency": 3.5,
                "gpu_telemetry_status": telemetry_status,
                "gpu_metrics": gpu_metrics
            },
            "comparison": {
                "status": "within_tolerance",
                "speed_change_percent": 0.0,
                "latency_change_percent": 0.0
            }
        },
        "diagnostics": None
    }


@pytest.mark.parametrize(
    "telemetry_status, gpu_metrics, expected",
    [
        (
            "available",
            GPU_METRICS,
            "Average GPU utilization: 92.0%"
        ),
        (
            "partial",
            GPU_METRICS,
            "Warning: GPU telemetry is incomplete."
        ),
        (
            "unavailable",
            None,
            "No GPU telemetry measurements available."
        )
    ]
)
def test_gpu_telemetry_report(
    telemetry_status,
    gpu_metrics,
    expected
):

    result = make_result(
        telemetry_status,
        gpu_metrics
    )

    report = format_diagnosis_report(result)

    assert expected in report

    assert f"Status: {telemetry_status}" in report

    if gpu_metrics is None:
        assert "Average GPU utilization:" not in report

    else:
        assert "Peak GPU memory: 4208 MiB" in report
        assert "Maximum GPU temperature: 56 °C" in report

def test_report_explains_gpu_restrictions():

    result = make_result(
        "available",
        GPU_METRICS
    )

    result["evaluation"]["comparison"].update({
        "status": "possible_regression",
        "speed_change_percent": -12.0,
        "latency_change_percent": 15.0
    })

    result["diagnostics"] = {
        "evidence_analysis": {
            "thermal_restriction_observed": True,
            "power_restriction_observed": True,
            "hardware_slowdown_observed": False,
            "clock_events": [
                "software_power_cap",
                "software_thermal_slowdown"
            ]
        }
    }

    report = format_diagnosis_report(result)

    assert "Possible performance regression detected." in report

    assert (
        "Observed: GPU thermal clock restriction signal."
        in report
    )

    assert (
        "Observed: GPU power management restriction signal."
        in report
    )

    assert (
        "These observations do not establish "
        "the cause of the performance regression."
        in report
    )

    assert (
        "Inspect GPU temperature and clock "
        "behavior during repeated inference."
        in report
    )

    assert (
        "Inspect GPU power limits and the "
        "active laptop power configuration."
        in report
    )

def test_report_when_no_gpu_restrictions_observed():

    result = make_result(
        "available",
        GPU_METRICS
    )

    result["evaluation"]["comparison"].update({
        "status": "possible_regression",
        "speed_change_percent": -12.0,
        "latency_change_percent": 15.0
    })

    result["diagnostics"] = {
        "evidence_analysis": {
            "thermal_restriction_observed": False,
            "power_restriction_observed": False,
            "hardware_slowdown_observed": False,
            "clock_events": ["none"]
        }
    }

    report = format_diagnosis_report(result)

    assert (
        "No thermal, power, or hardware slowdown "
        "flags were observed in the samples."
        in report
    )

    assert (
        "Investigate CPU activity, competing "
        "workloads, and inference execution timing."
        in report
    )

    assert (
        "Observed: GPU thermal clock restriction signal."
        not in report
    )

    assert (
        "Observed: GPU power management restriction signal."
        not in report
    )

def test_report_when_gpu_telemetry_unavailable():

    result = make_result(
        "unavailable",
        None
    )

    result["evaluation"]["comparison"].update({
        "status": "possible_regression",
        "speed_change_percent": -12.0,
        "latency_change_percent": 15.0
    })

    result["diagnostics"] = {
        "evidence_analysis": {
            "thermal_restriction_observed": None,
            "power_restriction_observed": None,
            "hardware_slowdown_observed": None,
            "clock_events": []
        }
    }

    report = format_diagnosis_report(result)

    assert (
        "No GPU telemetry measurements available."
        in report
    )

    assert (
        "Insufficient clock event telemetry "
        "to assess GPU restrictions."
        in report
    )

    assert (
        "Restore GPU telemetry and repeat the benchmark "
        "before assessing clock restrictions."
        in report
    )

    assert (
        "Observed: GPU thermal clock restriction signal."
        not in report
    )