
from workload_evaluator import evaluate_workload
from gpu_telemetry import read_gpu_telemetry
from gpu_processes import read_gpu_processes
from workload_analysis import analyze_gpu_evidence

def diagnose_workload():

    evaluation = evaluate_workload()

    status = evaluation["comparison"]["status"]

    if status != "possible_regression":
        return {
            "evaluation": evaluation,
            "diagnostics": None
        }

    benchmark = evaluation["benchmark"]

    diagnostics = {
        "during_inference": {
            "telemetry_status": benchmark.get(
                "gpu_telemetry_status",
                "unavailable"
            ),

            "gpu_metrics": benchmark.get(
                "gpu_metrics"
            ),

            "telemetry_errors": benchmark.get(
                "gpu_telemetry_errors",
                []
            )
        },

        "snapshot_timing": "after_inference"
    }
    diagnostics["evidence_analysis"] = analyze_gpu_evidence(
        benchmark
    )

    for name, diagnostic in {
        "gpu_telemetry": read_gpu_telemetry,
        "gpu_processes": read_gpu_processes
    }.items():

        try:
            diagnostics[name] = diagnostic()

        except RuntimeError as error:
            diagnostics[name] = {
                "error": str(error)
            }

    return {
        "evaluation": evaluation,
        "diagnostics": diagnostics
    }