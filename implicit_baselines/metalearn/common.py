"""metalearn-specific defaults of meta_train.py and finetune.py: the output root, precisions without fp16, compilation, and
the runtime arguments. What the pipelines share (data, runtime, run files, coordinates, PSF, metrics, evaluation,
videos, W&B) is in the repository's shared/ package."""
from implicit_baselines.shared import run, runtime

DEFAULT_OUT_ROOT = run.results_root() / "metalearn"
PRECISIONS = ("auto", "bf16", "tf32", "fp32")             # no fp16: the per-subject gradients would need loss scaling


def add_runtime_args(ap, inherit: bool = False) -> None:
    runtime.add_runtime_args(ap, PRECISIONS, inherit, compile_default="off",
                             compile_help="torch.compile the network (the Reptile inner loop and fine-tuning "
                                          "are first-order steps). Needs triton; auto: when available. Untested.")
