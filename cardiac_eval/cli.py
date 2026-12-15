"""Small command-line helpers of the shared evaluation (argparse types: str2bool, int_list)."""


def str2bool(v) -> bool:
    """argparse type of on/off options: 1 / true / yes / y / on and 0 / false / no / n / off."""
    if isinstance(v, bool):
        return v
    if v.lower() in ("1", "true", "yes", "y", "on"):
        return True
    if v.lower() in ("0", "false", "no", "n", "off"):
        return False
    raise ValueError(f"not a boolean: {v}")


def int_list(v: str) -> list[int]:
    return [int(s) for s in v.split(",") if s.strip()]
