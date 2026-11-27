import pytest

from workload_report import format_diagnosis_report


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