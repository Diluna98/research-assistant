from threading import Event
import pytest
from research_assistant.gpu.gpu_monitor import GpuMonitor


def test_gpu_monitor_collects_samples(monkeypatch):

    sample_received = Event()

    def fake_gpu_telemetry():

        sample_received.set()

        return {
            "name": "Test GPU",
            "utilization_percent": 75,
            "memory_used_mib": 3000,
            "memory_total_mib": 6000,
            "temperature_c": 50
        }

    monkeypatch.setattr(
        "research_assistant.gpu.gpu_monitor.read_gpu_telemetry",
        fake_gpu_telemetry
    )

    monitor = GpuMonitor(interval_s=0.01)

    monitor.start()

    try:
        assert sample_received.wait(timeout=2)

    finally:
        samples = monitor.stop()

    assert len(samples) >= 1

    assert samples[0]["name"] == "Test GPU"

    assert samples[0]["utilization_percent"] == 75

    assert samples[0]["memory_used_mib"] == 3000

    assert samples[0]["temperature_c"] == 50

    assert samples[0]["elapsed_s"] >= 0

def test_gpu_monitor_handles_failure(monkeypatch):

    collection_attempted = Event()

    def fake_gpu_telemetry():

        collection_attempted.set()

        raise RuntimeError(
            "GPU telemetry unavailable"
        )

    monkeypatch.setattr(
        "research_assistant.gpu.gpu_monitor.read_gpu_telemetry",
        fake_gpu_telemetry
    )

    monitor = GpuMonitor(interval_s=0.01)

    monitor.start()

    assert collection_attempted.wait(timeout=2)

    with pytest.raises(
        RuntimeError,
        match="GPU telemetry collection failed"
    ) as error:

        monitor.stop()

    assert isinstance(
        error.value.__cause__,
        RuntimeError
    )