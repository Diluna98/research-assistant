import json
from pathlib import Path
import argparse
from research_assistant.agent.gpu_agent import run_gpu_agent


CASES_PATH = Path(__file__).with_name(
    "tool_routing_cases.json"
)


def evaluate_tool_routing(cases_path=CASES_PATH):

    cases = json.loads(
        cases_path.read_text(encoding="utf-8")
    )

    if not cases:
        raise ValueError("No evaluation cases found")

    correct = 0

    for case in cases:

        selected = run_gpu_agent(
            case["question"],
            dry_run=True
        )

        if selected is None:
            raise RuntimeError(
                "Evaluation stopped because Ollama is unavailable"
            )

        expected = case["expected_tools"]

        passed = sorted(selected) == sorted(expected)

        if passed:
            correct += 1

        print(f"\nCase: {case['id']}")
        print(f"Expected: {expected}")
        print(f"Selected: {selected}")
        print(f"Result: {'PASS' if passed else 'FAIL'}")

    total = len(cases)
    accuracy = correct / total * 100

    print("\n=== TOOL ROUTING EVALUATION ===")
    print(f"Cases: {total}")
    print(f"Correct: {correct}")
    print(f"Accuracy: {accuracy:.2f}%")

    return {
        "total": total,
        "correct": correct,
        "accuracy_percent": accuracy
    }


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--cases",
        type=Path,
        default=CASES_PATH,
        help="Path to the evaluation dataset"
    )

    args = parser.parse_args()

    evaluate_tool_routing(args.cases)