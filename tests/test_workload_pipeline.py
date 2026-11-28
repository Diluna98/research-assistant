from research_assistant.workloads import workload_diagnostics

from research_assistant.workloads.workload_report import format_diagnosis_report


def test_regression_selects_diagnostic_tool(monkeypatch):

    evaluation = {
        "benchmark": {
            "model": "test-model",
            "runs": 2,
            "average_speed": 45.0,
            "average_latency": 4.0,
            "gpu_telemetry_status": "available",
            "gpu_telemetry_errors": [],
            "gpu_metrics": {
                "sample_count": 8,
                "average_utilization_percent": 85.0,
                "peak_memory_used_mib": 3000,
                "maximum_temperature_c": 55,
                "clock_event_reasons_observed": ["0x0"]
            }
        },
        "comparison": {
            "status": "possible_regression",
            "speed_change_percent": -10.0,
            "latency_change_percent": 12.0
        }
    }

    calls = []

    def fake_processes():

        calls.append("read_gpu_processes")

        return {
            "count": 2,
            "processes": []
        }

    def forbidden_telemetry():

        raise AssertionError(
            "GPU telemetry should not be selected"
        )

    monkeypatch.setattr(
        workload_diagnostics,
        "evaluate_workload",
        lambda: evaluation
    )

    monkeypatch.setattr(
        workload_diagnostics,
        "read_gpu_processes",
        fake_processes
    )

    monkeypatch.setattr(
        workload_diagnostics,
        "read_gpu_telemetry",
        forbidden_telemetry
    )

    result = workload_diagnostics.diagnose_workload()

    report = format_diagnosis_report(result)

    assert calls == ["read_gpu_processes"]

    assert result["diagnostics"]["plan"]["tools"] == [
        "read_gpu_processes"
    ]

    assert "Selected diagnostic action:" in report

    assert "Tools: read_gpu_processes" in report

    assert "Possible performance regression detected." in report