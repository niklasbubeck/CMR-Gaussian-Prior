"""
The network input of every pipeline (metalearn/, single_subject/): fixed physical scales of the canonical
world of the preprocessing, never a min / max over the subjects of a run, so every run and every subject sees the same
map.

  x, y   world mm / the sampling radius of the preprocessing (crop_radius_mm, 100 mm): the sampling cylinder of every
         subject becomes the unit disc
  z      world mm / Z_SCALE_MM (100 mm, about ten SAX slices at 10 mm spacing; the origin is at the LV centre, so a
         typical stack spans about [-0.5, 0.5])
  t      frame / T, T = the cine's frame count (50): the cardiac phase in [0, 1). A strided or ED-only load keeps the
         original frame numbers

Every model then applies time_features: (x, y, z, t) -> (x, y, z, sin 2 pi t, cos 2 pi t) (--time-mode periodic, the
default), so the last frame lies next to the first.
"""
import math

import torch

TIME_MODES = ("periodic", "linear")
N_SPACE = 3                                           # x, y, z come first, then the time features
Z_SCALE_MM = 100.0


def time_feature_count(time_mode: str) -> int:
    """Time inputs of the network: 2 (sin, cos) when periodic, 1 (t) when linear."""
    return 2 if time_mode == "periodic" else 1


def time_features(x: torch.Tensor, time_mode: str = "periodic") -> torch.Tensor:
    """(..., 4) normalised coordinates (x, y, z, t), t in [0, 1) -> float32 (..., 5) = (x, y, z, sin(2 pi t),
    cos(2 pi t)) when periodic, or (x, y, z, t) unchanged when linear. Applied by every model before its encoding."""
    x = x.float()
    if time_mode == "linear":
        return x
    if time_mode != "periodic":
        raise ValueError(f"unknown time mode {time_mode}")
    a = 2 * math.pi * x[..., N_SPACE:N_SPACE + 1]
    return torch.cat([x[..., :N_SPACE], torch.sin(a), torch.cos(a)], -1)


class CoordNorm:
    """World mm and cardiac phase -> network input: (x / xy_mm, y / xy_mm, z / z_mm, t)."""

    def __init__(self, xy_mm: float, z_mm: float = Z_SCALE_MM):
        self.xy_mm, self.z_mm = float(xy_mm), float(z_mm)

    def __call__(self, pts_mm: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """pts_mm (..., 3) world mm, t (...) phase in [0, 1) -> (..., 4) float32."""
        s = torch.tensor([self.xy_mm, self.xy_mm, self.z_mm], dtype=torch.float32, device=pts_mm.device)
        return torch.cat([pts_mm.float() / s, t.float().unsqueeze(-1)], -1)

    def to_dict(self) -> dict:
        return dict(xy_mm=self.xy_mm, z_mm=self.z_mm)

    @classmethod
    def from_dict(cls, d: dict) -> "CoordNorm":
        return cls(d["xy_mm"], d["z_mm"])

    def describe(self) -> str:
        return f"x, y / {self.xy_mm:g} mm, z / {self.z_mm:g} mm, t = frame / T"
