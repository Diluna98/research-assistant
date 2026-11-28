import pytest

from research_assistant.gpu.gpu_clock_reasons import decode_clock_reasons


@pytest.mark.parametrize(
    "mask, expected",
    [
        (
            "0x0",
            ["none"]
        ),
        (
            "0x1",
            ["gpu_idle"]
        ),
        (
            "0x4",
            ["software_power_cap"]
        ),
        (
            "0x24",
            [
                "software_power_cap",
                "software_thermal_slowdown"
            ]
        ),
        (
            0x8,
            ["hardware_slowdown"]
        ),
        (
            None,
            ["unavailable"]
        ),
        (
            "0x200",
            ["unknown_bits:0x200"]
        )
    ]
)
def test_decode_clock_reasons(mask, expected):

    result = decode_clock_reasons(mask)

    assert result == expected


@pytest.mark.parametrize(
    "mask",
    [
        "invalid",
        -1
    ]
)
def test_invalid_clock_masks(mask):

    with pytest.raises(ValueError):
        decode_clock_reasons(mask)