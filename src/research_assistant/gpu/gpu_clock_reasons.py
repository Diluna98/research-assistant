CLOCK_REASON_FLAGS = {
    0x1: "gpu_idle",
    0x2: "application_clock_setting",
    0x4: "software_power_cap",
    0x8: "hardware_slowdown",
    0x10: "sync_boost",
    0x20: "software_thermal_slowdown",
    0x40: "hardware_thermal_slowdown",
    0x80: "hardware_power_brake",
    0x100: "display_clock_setting"
}


def decode_clock_reasons(mask):

    if mask is None:
        return ["unavailable"]

    try:
        value = int(mask, 0) if isinstance(mask, str) else int(mask)

    except (TypeError, ValueError) as error:
        raise ValueError("Invalid clock event mask") from error

    if value < 0:
        raise ValueError("Clock event mask cannot be negative")

    if value == 0:
        return ["none"]

    reasons = []
    known_mask = 0

    for flag, name in CLOCK_REASON_FLAGS.items():

        known_mask |= flag

        if value & flag:
            reasons.append(name)

    unknown_bits = value & ~known_mask

    if unknown_bits:
        reasons.append(
            f"unknown_bits:{hex(unknown_bits)}"
        )

    return reasons