from research_assistant.workloads import workload_benchmark


def test_benchmark_continues_when_gpu_monitor_fails(monkeypatch):

    workload_calls = 0

    def fake_workload():

        nonlocal workload_calls

        workload_calls += 1

        return {
            "model": "test-model",
            "tokens_per_second": 50.0,
            "wall_time_s": 4.0
        }

    class FailedGpuMonitor:

        def __init__(self, interval_s=0.5):
            pass

        def start(self):
            pass

        def stop(self):
            raise RuntimeError(
                "GPU telemetry collection failed"
            )

    monkeypatch.setattr(
        workload_benchmark,
        "run_workload",
        fake_workload
    )

    monkeypatch.setattr(
        workload_benchmark,
        "GpuMonitor",
        FailedGpuMonitor
    )

    summary = workload_benchmark.benchmark_workload(runs=2)

    assert workload_calls == 3

    assert summary["runs"] == 2

    assert summary["average_speed"] == 50.0

    assert summary["average_latency"] == 4.0

    assert summary["gpu_metrics"] is None

    assert summary["gpu_telemetry_status"] == "unavailable"

    assert len(summary["gpu_telemetry_errors"]) == 2