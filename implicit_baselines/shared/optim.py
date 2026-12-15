"""
The optimiser of every pipeline: Adam (default) or the hybrid Muon of Jordan et al. (2024), as used for INRs by McGinnis
et al., "Optimizing Rank for High-Fidelity Implicit Neural Representations" (ICML 2026). There, Adam lets the stable
rank of the hidden layers collapse during training (a low-frequency bias); Muon's orthogonalised updates keep it high.

  --optimizer muon
    hidden weight matrices (hidden layer -> hidden layer)   Muon (torch.optim.Muon): Nesterov momentum
        (--muon-momentum 0.95), the update orthogonalised by --muon-ns-steps (5) Newton-Schulz iterations, no weight
        decay (the paper's vanilla setting), learning rate --muon-lr scaled per matrix (--muon-scale original:
        sqrt(max(1, rows / cols)), Jordan et al.; rms: 0.2 sqrt(max(rows, cols)), which matches AdamW's update size,
        Liu et al. 2025)
    everything else -- input and output weight matrices, biases, encodings, learned inner learning rates, latent-code
        layers --   Adam (betas 0.9 / 0.999) with the pipeline's --lr ("auxiliary" learning rate)
  --optimizer adam   Adam with --lr on everything (as before).
  --optimizer sgd    plain gradient descent with --lr on everything (metalearn only: the outer step of plain Reptile,
                     theta <- theta + lr (mean phi - theta), on the pseudo-gradient theta - mean phi).

The paper sweeps both learning rates per architecture; its picks on image fitting were e.g. Muon 3e-3 / Adam 1e-3 for
SIREN and Muon 0.1 / Adam 1e-2 for ReLU + Fourier features. Muon only acts on networks with at least two hidden layers
(depth >= 2); the learning-rate schedule applies to both groups.

batched_muon_update() is the same update for stacks of per-subject matrices (S, rows, cols) -- metalearn's per-subject
fine-tuning.
"""
import math

import torch

OPTIMIZERS = ("adam", "muon")                            # + "sgd" where a pipeline allows it (add_optimizer_args)
NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)               # torch.optim.Muon / Jordan et al.
NS_EPS = 1e-7


def add_optimizer_args(g, inherit: bool = False, adam_lr_name: str = "--lr", sgd: bool = False) -> None:
    """--optimizer and the Muon options (inherit: defaults None = the training run's; sgd: also offer plain SGD)."""
    d = (lambda v: None) if inherit else (lambda v: v)
    tail = "Default: the training run's" if inherit else "Default: %(default)s"
    g.add_argument("--optimizer", choices=OPTIMIZERS + (("sgd",) if sgd else ()), default=d("adam"),
                   help=f"adam: Adam on every parameter ({adam_lr_name}); muon: Muon on the hidden weight matrices "
                        f"(--muon-lr), Adam ({adam_lr_name}) on the rest (shared/optim.py)"
                        + (f"; sgd: plain gradient descent ({adam_lr_name})" if sgd else "") + f". {tail}")
    add_muon_args(g, inherit)


def add_muon_args(g, inherit: bool = False) -> None:
    d = (lambda v: None) if inherit else (lambda v: v)
    tail = "Default: the training run's" if inherit else "Default: %(default)s"
    g.add_argument("--muon-lr", type=float, default=d(0.02),
                   help=f"Muon learning rate of the hidden weight matrices (the paper's SIREN pick: 3e-3, ReLU + FF: "
                        f"0.1). {tail}")
    g.add_argument("--muon-momentum", type=float, default=d(0.95), help=f"Muon (Nesterov) momentum. {tail}")
    g.add_argument("--muon-scale", choices=("original", "rms"), default=d("original"),
                   help=f"Per-matrix scaling of the Muon step: original = sqrt(max(1, rows / cols)) (Jordan et al.), "
                        f"rms = 0.2 sqrt(max(rows, cols)) (matches AdamW's update RMS). {tail}")
    g.add_argument("--muon-ns-steps", type=int, default=d(5), help=f"Newton-Schulz iterations. {tail}")


def config(args, stored: dict | None = None) -> dict:
    """The optimiser settings of the arguments; options left at None take the stored (training run's) values."""
    stored = stored or {}
    pick = lambda k, d: getattr(args, k, None) if getattr(args, k, None) is not None else stored.get(k, d)  # noqa
    return dict(optimizer=pick("optimizer", "adam"), muon_lr=pick("muon_lr", 0.02),
                muon_momentum=pick("muon_momentum", 0.95), muon_scale=pick("muon_scale", "original"),
                muon_ns_steps=pick("muon_ns_steps", 5))


def build(cfg: dict, hidden: list[torch.Tensor], params, lr: float, device) -> list[torch.optim.Optimizer]:
    """The optimisers of a model: [Adam(params)] for adam; for muon [Muon(hidden), Adam(params without hidden)].
    params: all trainable parameters (in their usual order), hidden: the hidden weight matrices among them."""
    params = list(params)
    fused = torch.device(device).type == "cuda"
    if cfg["optimizer"] == "adam":
        return [torch.optim.Adam(params, lr=lr, fused=fused)]
    if cfg["optimizer"] == "sgd":
        return [torch.optim.SGD(params, lr=lr)]
    if cfg["optimizer"] != "muon":
        raise ValueError(f"unknown optimizer {cfg['optimizer']}")
    if not hidden:
        raise SystemExit("--optimizer muon needs hidden weight matrices (depth >= 2)")
    hid = {id(p) for p in hidden}
    if any(p.ndim != 2 for p in hidden):
        raise ValueError("Muon parameters must be 2D weight matrices")
    muon = torch.optim.Muon(hidden, lr=cfg["muon_lr"], weight_decay=0.0, momentum=cfg["muon_momentum"],
                            nesterov=True, ns_steps=cfg["muon_ns_steps"],
                            adjust_lr_fn="match_rms_adamw" if cfg["muon_scale"] == "rms" else "original")
    return [muon, torch.optim.Adam([p for p in params if id(p) not in hid], lr=lr, fused=fused)]


def describe(cfg: dict, opts: list, lr: float) -> str:
    if cfg["optimizer"] in ("adam", "sgd"):
        return f"optimizer: {'Adam' if cfg['optimizer'] == 'adam' else 'SGD'} (lr {lr:g})"
    n = sum(p.numel() for p in opts[0].param_groups[0]["params"])
    return (f"optimizer: Muon on {len(opts[0].param_groups[0]['params'])} hidden weight matrices ({n} params; lr "
            f"{cfg['muon_lr']:g}, momentum {cfg['muon_momentum']:g}, {cfg['muon_scale']} scaling, "
            f"{cfg['muon_ns_steps']} Newton-Schulz steps) + Adam on the rest (lr {lr:g})")


def learning_rates(opts: list, cfg: dict) -> dict:
    """The current learning rates for the logs: lr (Adam) and, with Muon, lr_muon."""
    out = dict(lr=opts[-1].param_groups[0]["lr"])
    if cfg["optimizer"] == "muon":
        out["lr_muon"] = opts[0].param_groups[0]["lr"]
    return out


def state_dicts(opts: list) -> list[dict]:
    return [o.state_dict() for o in opts]


def load_state_dicts(opts: list, states) -> None:
    states = states if isinstance(states, list) else [states]
    if len(states) != len(opts):
        raise SystemExit(f"the checkpoint holds {len(states)} optimiser states, this run has {len(opts)} optimisers "
                         f"(changed --optimizer?)")
    for o, s in zip(opts, states):
        o.load_state_dict(s)


# ---------------------------------------------------------------------------------- batched (per-subject) Muon

def newton_schulz(G: torch.Tensor, steps: int = 5, eps: float = NS_EPS) -> torch.Tensor:
    """The orthogonalisation of torch.optim.Muon (quintic Newton-Schulz in bf16) for a stack of matrices (..., m, n)."""
    a, b, c = NS_COEFFICIENTS
    X = G.bfloat16()
    tall = G.size(-2) > G.size(-1)
    if tall:
        X = X.mT
    X = X / X.norm(dim=(-2, -1), keepdim=True).clamp_min(eps)
    for _ in range(steps):
        A = X @ X.mT
        X = a * X + (b * A + c * (A @ A)) @ X
    return X.mT if tall else X


def lr_scale(shape, mode: str) -> float:
    """torch.optim.Muon's per-matrix learning-rate adjustment for a matrix of shape (..., rows, cols)."""
    A, B = shape[-2], shape[-1]
    return 0.2 * math.sqrt(max(A, B)) if mode == "rms" else math.sqrt(max(1, A / B))


@torch.no_grad()
def batched_muon_update(grad: torch.Tensor, buf: torch.Tensor, cfg: dict) -> torch.Tensor:
    """The Muon step (before -lr) of a stack of matrices (S, rows, cols) with momentum buffers buf (updated in
    place): Nesterov momentum, Newton-Schulz orthogonalisation per matrix, per-matrix scaling."""
    m = cfg["muon_momentum"]
    buf.lerp_(grad, 1 - m)
    u = grad.lerp(buf, m)
    return newton_schulz(u, cfg["muon_ns_steps"]).to(grad.dtype) * lr_scale(grad.shape, cfg["muon_scale"])
