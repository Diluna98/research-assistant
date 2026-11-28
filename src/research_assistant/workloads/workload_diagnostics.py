
from research_assistant.workloads.workload_evaluator import evaluate_workload
from research_assistant.gpu.gpu_telemetry import read_gpu_telemetry
from research_assistant.gpu.gpu_processes import read_gpu_processes
from research_assistant.workloads.workload_analysis import analyze_gpu_evidence
from research_assistant.workloads.diagnostic_policy import plan_diagnostics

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
    analysis = analyze_gpu_evidence(benchmark)

    plan = plan_diagnostics(analysis)

    diagnostics["evidence_analysis"] = analysis

    diagnostics["plan"] = plan

    available_tools = {
        "read_gpu_telemetry": (
            "gpu_telemetry",
            read_gpu_telemetry
        ),

        "read_gpu_processes": (
            "gpu_processes",
            read_gpu_processes
        )
    }

    for tool_name in plan["tools"]:

        result_key, diagnostic = available_tools[tool_name]

        try:

            diagnostics[result_key] = diagnostic()

        except RuntimeError as error:

            diagnostics[result_key] = {
                "error": str(error)
            }

    return {
        "evaluation": evaluation,
        "diagnostics": diagnostics
    }