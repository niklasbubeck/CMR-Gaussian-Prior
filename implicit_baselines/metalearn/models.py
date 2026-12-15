"""
Coordinate MLP (implicit neural representation) for meta-learning (Reptile) on cine CMR intensities, written as a
function of an explicit parameter dict: the inner loop and fine-tuning update per-subject copies of those parameters,
and many subjects run in parallel -- every weight may carry a leading subject dimension S and each layer is one batched
matmul (baddbmm) over (S subjects, P points).

  (x, y, z, t) -> time features -> encoding -> depth x [linear(width) -> activation] -> linear(1) -> intensity

Architecture options, encodings, activations and initialisation are shared with the other pipelines
(shared/layers.py; defaults: SIREN, no encoding, depth 5, the width from the parameter budget, shared/sizing.py).
Encodings, the output layer and the loss are float32 under bf16 autocast.
"""
import torch
import torch.nn as nn

from implicit_baselines.shared import layers, recipe
from implicit_baselines.shared.coords import time_features

ModelConfig = layers.ArchConfig
Encoding = layers.Encoding


def add_model_args(ap) -> None:
    layers.add_arch_args(ap.add_argument_group("model (defaults: the recipe of shared/recipe.py)"), omega=recipe.OMEGA)


def model_config(args) -> ModelConfig:
    return ModelConfig(**layers.arch_kwargs(args))


class INR(nn.Module):
    """f(x (S, P, 4), params) -> intensities (S, P): S subjects with P points each. Parameters: self.params {'w0',
    'b0', 'w1', ...}, weights stored (fan_in, fan_out). forward evaluates any parameter dict -- the module's own
    (theta, shared by all subjects) or per-subject copies with a leading dimension S (inner loop, fine-tuning)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.omega = layers.omega_of(cfg)
        self.enc = Encoding(cfg)
        init = layers.mlp_init(cfg, self.enc.out_dim)
        self.n_layers = len(init)
        self.params = nn.ParameterDict()
        for l, (w, b) in enumerate(init):
            self.params[f"w{l}"] = nn.Parameter(w)
            self.params[f"b{l}"] = nn.Parameter(b)

    def forward(self, x: torch.Tensor, params: dict | None = None) -> torch.Tensor:
        """x (S, P, 4) normalised coordinates -> (S, P) float32. params: {name: (S, ...) per subject, or (...)
        shared}."""
        params = self.params if params is None else params
        S = x.shape[0]
        with torch.autocast(x.device.type, enabled=False):
            h = self.enc(time_features(x, self.cfg.time_mode))
        for l in range(self.n_layers):
            W, b = params[f"w{l}"], params[f"b{l}"]
            if W.dim() == 2:
                W, b = W.expand(S, -1, -1), b.expand(S, -1)
            if l == self.n_layers - 1:
                with torch.autocast(x.device.type, enabled=False):
                    y = torch.baddbmm(b.float().unsqueeze(1), h.float(), W.float()).squeeze(-1)
                return torch.sigmoid(y) if self.cfg.output_act == "sigmoid" else y
            h = layers.activate(torch.baddbmm(b.unsqueeze(1), h, W), self.cfg.activation, self.omega)


def hidden_keys(net: INR) -> list[str]:
    """Names of the weight matrices between hidden layers (w1 .. w_{depth-1}): what Muon orthogonalises."""
    return [f"w{l}" for l in range(1, net.n_layers - 1)]


def describe(net: INR) -> str:
    c = net.cfg
    n = sum(p.numel() for p in net.params.values())
    return (f"INR: {c.depth} x {c.width} {c.activation}"
            + (f" (omega {net.omega:g})" if c.activation in ("sine", "gauss") else "")
            + f", {c.encoding} encoding ({net.enc.out_dim} dims, {c.time_mode} time), {n / 1e6:.3f} M parameters")
