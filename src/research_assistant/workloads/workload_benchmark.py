
import statistics
from pathlib import Path
from research_assistant.workloads.workload_runner import run_workload
from research_assistant.core.logging_config import configure_logging
from research_assistant.workloads.workload_regression import compare_with_baseline
from research_assistant.gpu.gpu_monitor import GpuMonitor
from research_assistant.gpu.power_environment import read_power_environment


def collect_power_environment():
    try:
        return read_power_environment()
    except RuntimeError as error:
        return {"error": str(error)}

def benchmark_workload(runs=5):

    if type(runs) is not int or not 1 <= runs <= 20:
        raise ValueError("runs must be between 1 and 20")

    power_before = collect_power_environment()
    # Warm up the model
    run_workload()

    results = []
    gpu_samples = []
    telemetry_errors = []

    for i in range(runs):

        monitor = GpuMonitor(interval_s=0.5)

        monitor.start()

        try:
            result = run_workload()

        finally:

            try:
                samples = monitor.stop()

            except RuntimeError as error:

                samples = []

                reason = str(error.__cause__ or error)

                telemetry_errors.append(reason)

                print(
                    f"Warning: GPU telemetry unavailable: {reason}"
                )

        results.append(result)
        gpu_samples.extend(samples)

        print(f"GPU samples collected: {len(samples)}")

        if samples:

            average_utilization = statistics.mean(
                sample["utilization_percent"]
                for sample in samples
            )

            peak_memory = max(
                sample["memory_used_mib"]
                for sample in samples
            )

            maximum_temperature = max(
                sample["temperature_c"]
                for sample in samples
            )

            print(
                f"Average GPU utilization: "
                f"{average_utilization:.1f}%"
            )

            print(
                f"Peak GPU memory: {peak_memory} MiB"
            )

            print(
                f"Maximum GPU temperature: "
                f"{maximum_temperature}°C"
            )

        print(
            f"Run {i + 1}: "
            f"{result['tokens_per_second']:.2f} tokens/s, "
            f"{result['wall_time_s']:.3f} s"
        )

    speeds = [
        result["tokens_per_second"]
        for result in results
    ]

    latencies = [
        result["wall_time_s"]
        for result in results
    ]

    gpu_metrics = None

    if gpu_samples:

        gpu_metrics = {
            "sample_count": len(gpu_samples),

            "average_utilization_percent": statistics.mean(
                sample["utilization_percent"]
                for sample in gpu_samples
            ),

            "peak_memory_used_mib": max(
                sample["memory_used_mib"]
                for sample in gpu_samples
            ),

            "maximum_temperature_c": max(
                sample["temperature_c"]
                for sample in gpu_samples
            )
        }

        power_values = [
            sample["power_w"]
            for sample in gpu_samples
            if sample.get("power_w") is not None
        ]

        sm_clock_values = [
            sample["sm_clock_mhz"]
            for sample in gpu_samples
            if sample.get("sm_clock_mhz") is not None
        ]

        memory_clock_values = [
            sample["memory_clock_mhz"]
            for sample in gpu_samples
            if sample.get("memory_clock_mhz") is not None
        ]

        clock_reasons = sorted({
            sample["clock_event_reasons_mask"]
            for sample in gpu_samples
            if sample.get("clock_event_reasons_mask") is not None
        })

        gpu_metrics.update({
            "average_power_w": (
                statistics.mean(power_values)
                if power_values else None
            ),

            "peak_power_w": (
                max(power_values)
                if power_values else None
            ),

            "average_sm_clock_mhz": (
                statistics.mean(sm_clock_values)
                if sm_clock_values else None
            ),

            "minimum_sm_clock_mhz": (
                min(sm_clock_values)
                if sm_clock_values else None
            ),

            "average_memory_clock_mhz": (
                statistics.mean(memory_clock_values)
                if memory_clock_values else None
            ),

            "clock_event_reasons_observed": clock_reasons
        })

    if not gpu_samples:

        telemetry_status = "unavailable"

    elif telemetry_errors:

        telemetry_status = "partial"

    else:

        telemetry_status = "available"

    power_after = collect_power_environment()
    return {
        "model": results[0]["model"],
        "runs": runs,
        "run_results": results,
        "average_speed": statistics.mean(speeds),
        "speed_std": (
            statistics.stdev(speeds)
            if runs > 1 else 0.0
        ),
        "average_latency": statistics.mean(latencies),
        "median_latency": statistics.median(latencies),
        "min_latency": min(latencies),
        "max_latency": max(latencies),
        "gpu_telemetry_status": telemetry_status,
        "gpu_telemetry_errors": telemetry_errors,
        "power_environment_before": power_before,
        "power_environment_after": power_after,
        "gpu_metrics": gpu_metrics
    }


if __name__ == "__main__":

    summary = benchmark_workload()

    logger = configure_logging()

    logger.info(
        "Workload benchmark completed",
        extra={
            "event": "workload_benchmark",
            "model": summary["model"],
            "metrics": summary
        }
    )


    baseline_path = Path(
        "results/workload_baseline_monitored.json"
    )

    if baseline_path.exists():

        comparison = compare_with_baseline(
            summary,
            baseline_path=baseline_path
        )

        print("\nPerformance comparison:")

        for key, value in comparison.items():
            print(f"{key}: {value}")

        logger.info(
            "Workload performance comparison completed",
            extra={
                "event": "workload_comparison",
                "model": summary["model"],
                "metrics": comparison
            }
        )

    else:
        print("\nNo baseline available for comparison.")


    print("\nBenchmark summary:")

    for key, value in summary.items():
        print(f"{key}: {value}")
