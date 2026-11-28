
import subprocess


def read_gpu_telemetry():

    command = [
        "nvidia-smi",
        (
            "--query-gpu="
            "name,utilization.gpu,memory.used,memory.total,"
            "temperature.gpu,power.draw,clocks.current.sm,"
            "clocks.current.memory,clocks_throttle_reasons.active"
        ),
        "--format=csv,noheader,nounits"
    ]


    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=True,
            timeout=10
        )

    except FileNotFoundError as error:
        raise RuntimeError(
            "nvidia-smi is not available"
        ) from error


    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            "nvidia-smi command failed"
        ) from error

    except subprocess.TimeoutExpired as error:
        raise RuntimeError(
            "nvidia-smi timed out"
        ) from error



    values = [
        value.strip()
        for value in result.stdout.strip().split(",")
    ]

    if len(values) != 9:
        raise RuntimeError(
            f"Expected 9 GPU telemetry fields, got {len(values)}"
        )

    (
        name,
        utilization,
        used,
        total,
        temperature,
        power,
        sm_clock,
        memory_clock,
        clock_reasons
    ) = values


    unavailable = {"N/A", "[Not Supported]", ""}


    def optional_float(value):

        if value in unavailable:
            return None

        return float(value)


    def optional_int(value):

        if value in unavailable:
            return None

        return int(value)


    return {
        "name": name,

        "utilization_percent": int(utilization),

        "memory_used_mib": int(used),

        "memory_total_mib": int(total),

        "temperature_c": int(temperature),

        "power_w": optional_float(power),

        "sm_clock_mhz": optional_int(sm_clock),

        "memory_clock_mhz": optional_int(memory_clock),

        "clock_event_reasons_mask": (
            None
            if clock_reasons in unavailable
            else clock_reasons
        )
    }