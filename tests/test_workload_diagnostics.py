
from unittest import result

from research_assistant.workloads.workload_diagnostics import diagnose_workload
from research_assistant.workloads.diagnostic_policy import plan_diagnostics

def test_investigates_regression(monkeypatch):

    calls = []

    monkeypatch.setattr(
        "research_assistant.workloads.workload_diagnostics.evaluate_workload",
        lambda: {
            "benchmark": {
                "gpu_telemetry_status": "available",
                "gpu_telemetry_errors": [],
                "gpu_metrics": {
                    "sample_count": 30,
                    "average_utilization_percent": 92.0,
                    "peak_memory_used_mib": 4208,
                    "clock_event_reasons_observed": ["0x24"],
                    "maximum_temperature_c": 56
                }
            },
            "comparison": {
                "status": "possible_regression"
            }
        }
    )

    def fake_telemetry():
        calls.append("telemetry")
        return {"utilization_percent": 95}

    def fake_processes():
        calls.append("processes")
        return {"count": 2}

    monkeypatch.setattr(
        "research_assistant.workloads.workload_diagnostics.read_gpu_telemetry",
        fake_telemetry
    )

    monkeypatch.setattr(
        "research_assistant.workloads.workload_diagnostics.read_gpu_processes",
        fake_processes
    )

    result = diagnose_workload()

    analysis = result["diagnostics"]["evidence_analysis"]

    assert analysis["thermal_restriction_observed"] is True

    assert analysis["power_restriction_observed"] is True

    assert analysis["hardware_slowdown_observed"] is False

    assert analysis["clock_events"] == [
        "software_power_cap",
        "software_thermal_slowdown"
    ]

    assert calls == ["telemetry"]

    assert result["diagnostics"]["plan"]["tools"] == [
    "read_gpu_telemetry"
]

    assert "gpu_processes" not in result["diagnostics"]

    assert (
        result["diagnostics"]
        ["gpu_telemetry"]["utilization_percent"]
        == 95
    )


def test_skips_diagnostics_without_regression(monkeypatch):

    def fake_evaluation():
        return {
            "comparison": {
                "status": "within_tolerance"
            }
        }

    def forbidden_diagnostic():
        raise AssertionError(
            "Diagnostics should not execute"
        )

    monkeypatch.setattr(
        "research_assistant.workloads.workload_diagnostics.evaluate_workload",
        fake_evaluation
    )

    monkeypatch.setattr(
        "research_assistant.workloads.workload_diagnostics.read_gpu_telemetry",
        forbidden_diagnostic
    )

    monkeypatch.setattr(
        "research_assistant.workloads.workload_diagnostics.read_gpu_processes",
        forbidden_diagnostic
    )

    result = diagnose_workload()

    assert result["diagnostics"] is None

    assert (
        result["evaluation"]["comparison"]["status"]
        == "within_tolerance"
    )