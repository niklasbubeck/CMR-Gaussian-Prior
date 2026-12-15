"""Runtime options of the training scripts: device / precision / compilation arguments, autocast, learning-rate
schedules and small argument parsers."""
import importlib.util
import math

import torch

from cardiac_eval.cli import str2bool  # noqa: F401  (the shared argparse type)

PHASE_SENSITIVE = ("sine", "gauss")       # pre-activations scaled by omega: bf16 rounding is amplified (sin(30 h) is off
                                          # by ~0.1 rad), so --precision auto runs these in fp32
PRECISION_HELP = {"bf16": "bf16: mixed precision (autocast)", "fp16": "fp16: mixed precision with loss scaling",
                  "tf32": "tf32: float32 with TF32 matmuls", "fp32": "fp32: full float32"}


def float_list(v: str) -> list[float]:
    return [float(x) for x in v.split(",") if x.strip()]


def int_list(v: str) -> list[int]:
    return [int(x) for x in v.split(",") if x.strip()]


def add_runtime_args(ap, precisions: tuple, inherit: bool = False, compile_default: str = "auto",
                     compile_help: str = "torch.compile the training step (needs triton; auto: when available).",
                     ) -> None:
    """The hardware group: --device, --precision (choices `precisions`; inherit: default None = the training run's),
    --compile, --workers, --seed."""
    g = ap.add_argument_group("hardware")
    g.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="Default: %(default)s")
    g.add_argument("--precision", choices=precisions, default=None if inherit else "auto",
                   help=", ".join(PRECISION_HELP[p] for p in precisions if p in PRECISION_HELP)
                   + "; auto: fp32 for sine / gauss, else bf16. The input encoding is always computed in float32. "
                   + "Default: " + ("the training run's" if inherit else "%(default)s"))
    g.add_argument("--compile", choices=["auto", "on", "off"], default=compile_default,
                   help=compile_help + " Default: %(default)s")
    g.add_argument("--workers", type=int, default=8, help="Threads for loading the data. Default: %(default)s")
    g.add_argument("--seed", type=int, default=0, help="Sampling seed. Default: %(default)s")


def setup_precision(precision: str, activation: str) -> tuple[torch.dtype | None, bool, str]:
    """Resolve --precision (auto: fp32 for phase-sensitive activations, else bf16) and set the TF32 flags.
    Returns (autocast dtype or None, whether a GradScaler is needed, resolved name)."""
    if precision == "auto":
        precision = "fp32" if activation in PHASE_SENSITIVE else "bf16"
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = precision != "fp32"
    dtype, scaler = {"bf16": (torch.bfloat16, False), "fp16": (torch.float16, True)}.get(precision, (None, False))
    return dtype, scaler, precision


def autocast(device: torch.device, dtype: torch.dtype | None):
    return torch.autocast(device.type, dtype=dtype or torch.float32, enabled=dtype is not None)


def maybe_compile(module, mode: str, device: torch.device, dynamic: bool = False):
    if mode == "off" or (mode == "auto" and (device.type != "cuda" or importlib.util.find_spec("triton") is None)):
        return module
    return torch.compile(module, dynamic=dynamic)


def add_schedule_args(g, schedule: str, warmup: int | None, warmup_help: str = "") -> None:
    g.add_argument("--lr-schedule", choices=["constant", "cosine", "exponential", "linear", "step"], default=schedule,
                   help="constant (after --warmup-steps), cosine / exponential (geometric) / linear decay to "
                        "--lr-min-factor x lr at the last step, or step: x --lr-gamma "
                        "every --lr-step-every steps. Default: %(default)s")
    g.add_argument("--warmup-steps", type=int, default=warmup,
                   help="Linear learning-rate warm-up (steps). Default: " + (warmup_help or "%(default)s"))
    g.add_argument("--lr-min-factor", type=float, default=0.01, help="Default: %(default)s")
    g.add_argument("--lr-step-every", type=int, default=0, help="0: a quarter of the steps. Default: %(default)s")
    g.add_argument("--lr-gamma", type=float, default=0.5, help="Default: %(default)s")


def lr_factor(args, total: int):
    """Learning-rate multiplier per completed step (for LambdaLR)."""
    every = args.lr_step_every or max(total // 4, 1)

    def f(step):
        w = min(1.0, (step + 1) / args.warmup_steps) if args.warmup_steps > 0 else 1.0
        p = min(step / max(total, 1), 1.0)                          # decay progress
        if args.lr_schedule == "cosine":
            return w * (args.lr_min_factor + (1 - args.lr_min_factor) * 0.5 * (1 + math.cos(math.pi * p)))
        if args.lr_schedule == "step":
            return w * args.lr_gamma ** (step // every)
        if args.lr_schedule == "exponential":                       # geometric: 1 -> lr_min_factor at the last step
            return w * args.lr_min_factor ** p
        if args.lr_schedule == "linear":                            # straight line: 1 -> lr_min_factor at the last step
            return w * (args.lr_min_factor + (1 - args.lr_min_factor) * (1 - p))
        return w

    return f
