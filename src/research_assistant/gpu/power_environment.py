
import re
import subprocess


def read_power_environment():
    command = [
        "nvidia-smi",
        "-i", "0",
        "-q",
        "-d", "POWER",
    ]

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )

    except (
        FileNotFoundError,
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
    ) as error:
        raise RuntimeError(
            "Could not retrieve GPU power information"
        ) from error

    output = result.stdout

    if "GPU Power Readings" not in output:
        raise RuntimeError("GPU power section not found")

    section = output.split("GPU Power Readings", 1)[1]
    section = section.split("GPU Base Power", 1)[0]

    def extract_watts(field):
        pattern = rf"^\s*{re.escape(field)}\s*:\s*([\d.]+)\s*W"

        match = re.search(
            pattern,
            section,
            flags=re.MULTILINE,
        )

        return float(match.group(1)) if match else None

    return {
        "current_power_limit_w": extract_watts(
            "Current Power Limit"
        ),
        "default_power_limit_w": extract_watts(
            "Default Power Limit"
        ),
    }