"""
Image metrics shared by every method of the repository (implicit_baselines, gaussgen). The conventions are the
package's (cardiac_eval/README.md):

  intensity   [0, 1] (the implicit baselines' preprocessing: uint8 / 255, each image clipped at its 99.5th percentile),
              data range 1. Callers remap their predictions to [0, 1] before calling anything here.
  region      the sampling region (the in-radius circle of a SAX slice, its counterpart on a long-axis view).
  PSNR        the only metric restricted to the region: squared error over region pixels only (psnr / squared_error
              with mask), pooled over all pixels of all images passed (a subject's slices x frames).
  SSIM, LPIPS, FID, KID
              need whole images (sliding windows / convolutional networks), so they see the full square image with
              everything outside the region black -- in the prediction AND in the ground truth (blackout) -- and the
              black background therefore counts towards them, identically in both images.

  psnr, squared_error, psnr_from_mse    PSNR (region) and its pieces
  ssim, ssim2d, ssim3d                  SSIM: 2D Gaussian window (11 x 11, sigma 1.5; Wang et al. 2004) per image;
                                        ssim3d the 7^3 box-window volume SSIM gaussgen's Gaussian fitter reports
  LPIPS, lpips2d, lpips_2_5d            LPIPS (AlexNet; the lpips package, as gaussgen), per image / per volume along
                                        the three axes
  FeatureExtractor, fid, kid, feature_distances
                                        FID / KID with torch-fidelity's implementations (feature extractor
                                        'inception-v3-compat' by default, or a medical one of torch-fidelity-med,
                                        FEATURE_EXTRACTORS); features are extracted once and pooled by the caller
  fid_2_5d, write_nifti_set             gaussgen's 2.5D FID over sets of volumes (torch-fidelity-med's vol_mode)
  image_metrics, volume_metrics, volume_scores
                                        the per-image / per-volume bundles gaussgen's evaluations use
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

DATA_RANGE = 1.0
DEFAULT_EXTRACTOR = "inception-v3-compat"


# ------------------------------------------------------------------------------------------------------------ helpers
def _t(x, dtype=None, device=None) -> torch.Tensor:
    """numpy / torch -> torch (no copy for tensors on the right device / dtype)."""
    t = x if torch.is_tensor(x) else torch.as_tensor(np.asarray(x))
    return t.to(device=device or t.device, dtype=dtype or (t.dtype if t.is_floating_point() else torch.float32))


def blackout(img, mask):
    """img with every pixel outside mask set to 0 (black); mask broadcasts over leading axes (frames / slices).
    numpy in, numpy out; torch in, torch out."""
    if mask is None:
        return img
    if torch.is_tensor(img):
        return img * _t(mask, img.dtype, img.device)
    return np.asarray(img) * np.asarray(mask, bool)


# --------------------------------------------------------------------------------------------------------------- PSNR
def psnr_from_mse(mse: float) -> float:
    """PSNR of a mean squared error on the [0, 1] scale."""
    mse = float(mse)
    return float("inf") if mse <= 0 else 10 * math.log10(DATA_RANGE ** 2 / mse)


def squared_error(pred, gt, mask=None) -> tuple[float, float]:
    """(sum of squared errors, number of pixels) over the region pixels (all pixels without mask); mask broadcasts
    over the leading axes of pred / gt, so a (H, W) region scores (T, H, W) frames. Pool these over images, then
    psnr_from_mse(sse / n)."""
    p = _t(pred, torch.float64)
    g = _t(gt, torch.float64, p.device)
    e = (p - g).square()
    if mask is None:
        return float(e.sum()), float(e.numel())
    m = _t(mask, torch.bool, p.device).expand_as(e)
    return float(e[m].sum()), float(m.sum())


def psnr(pred, gt, mask=None) -> float:
    """PSNR over the region pixels of pred vs gt (data range 1); nan for an empty region."""
    sse, n = squared_error(pred, gt, mask)
    return float("nan") if n == 0 else psnr_from_mse(sse / n)


# --------------------------------------------------------------------------------------------------------------- SSIM
def ssim(pred, gt, win: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """SSIM of each image pair (N, H, W) or (H, W) -> (N,) (Wang et al. 2004: Gaussian window, constants for data
    range 1, the mean of the SSIM map over the valid window positions of the whole image). Black the images outside
    the region first (blackout): the background then counts, identically black in both."""
    a = _t(pred, torch.float32)
    b = _t(gt, torch.float32, a.device)
    if a.dim() == 2:
        a, b = a[None], b[None]
    x = torch.arange(win, dtype=torch.float32, device=a.device) - (win - 1) / 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()

    def blur(t):
        return F.conv2d(F.conv2d(t, g.view(1, 1, 1, -1)), g.view(1, 1, -1, 1))

    a, b = a[:, None], b[:, None]
    mu_a, mu_b = blur(a), blur(b)
    s_aa, s_bb, s_ab = blur(a * a) - mu_a ** 2, blur(b * b) - mu_b ** 2, blur(a * b) - mu_a * mu_b
    c1, c2 = (0.01 * DATA_RANGE) ** 2, (0.03 * DATA_RANGE) ** 2
    s = (2 * mu_a * mu_b + c1) * (2 * s_ab + c2) / ((mu_a ** 2 + mu_b ** 2 + c1) * (s_aa + s_bb + c2))
    return s.flatten(1).mean(1)


def ssim2d(pred, gt, mask=None) -> float:
    """SSIM of one 2D image pair; with mask, both are blacked out outside it first (the full image is scored)."""
    return float(ssim(blackout(_t(pred), mask), blackout(_t(gt), mask))[0])


def ssim3d(pred, gt, window: int = 7) -> float:
    """3D SSIM with a box window over a whole volume (gaussgen's estimator for its Gaussian fits; data range 1).
    Black the volumes outside the region first."""
    p = _t(pred, torch.float32)[None, None]
    t = _t(gt, torch.float32, p.device)[None, None]
    window = min(window, *[s - (1 - s % 2) for s in p.shape[2:]])     # odd, no larger than the volume
    pad = window // 2
    pool = lambda v: F.avg_pool3d(v, window, stride=1, padding=pad, count_include_pad=False)  # noqa: E731
    mu_p, mu_t = pool(p), pool(t)
    sp, st, spt = pool(p * p) - mu_p ** 2, pool(t * t) - mu_t ** 2, pool(p * t) - mu_p * mu_t
    c1, c2 = (0.01 * DATA_RANGE) ** 2, (0.03 * DATA_RANGE) ** 2
    return float((((2 * mu_p * mu_t + c1) * (2 * spt + c2)) / ((mu_p ** 2 + mu_t ** 2 + c1) * (sp + st + c2))).mean())


# -------------------------------------------------------------------------------------------------------------- LPIPS
_LPIPS: dict = {}


class LPIPS:
    """LPIPS (Zhang et al. 2018) with the lpips package's AlexNet (as gaussgen): grayscale [0, 1] images, mapped to
    [-1, 1] and replicated to RGB, scored as whole images (black the region's outside first). One network per
    (net, device), loaded once (AlexNet weights from the torch hub cache)."""

    def __init__(self, device="cpu", net: str = "alex"):
        key = (net, str(device))
        if key not in _LPIPS:
            import lpips
            _LPIPS[key] = lpips.LPIPS(net=net, verbose=False).to(device).eval()
        self.model, self.device = _LPIPS[key], torch.device(device)

    @torch.no_grad()
    def __call__(self, pred, gt, batch: int = 32) -> torch.Tensor:
        """(N, H, W) or (H, W) pairs -> (N,) distances (lower is better)."""
        a = _t(pred, torch.float32, self.device)
        b = _t(gt, torch.float32, self.device)
        if a.dim() == 2:
            a, b = a[None], b[None]
        out = []
        for s in range(0, len(a), batch):
            x = (a[s:s + batch].clamp(0, 1) * 2 - 1)[:, None].expand(-1, 3, -1, -1)
            y = (b[s:s + batch].clamp(0, 1) * 2 - 1)[:, None].expand(-1, 3, -1, -1)
            out.append(self.model(x, y).flatten().float())
        return torch.cat(out) if out else torch.zeros(0, device=self.device)


def lpips2d(pred, gt, mask=None, device="cpu", net: str = "alex") -> float:
    """LPIPS of one 2D image pair (with mask: both blacked out outside it; the full image is scored); nan for images
    smaller than AlexNet's receptive field needs (16 px)."""
    p, g = blackout(_t(pred), mask), blackout(_t(gt), mask)
    if min(p.shape[-2:]) < 16:
        return float("nan")
    return float(LPIPS(device, net)(p, g)[0])


ORIENTATIONS = ("axial", "sagittal", "coronal")


@torch.no_grad()
def lpips_2_5d(pred, gt, net: str = "alex", device="cuda", size: int = 128, batch: int = 32,
               max_slices: int = 0, mask=None) -> dict[str, float]:
    """Mean LPIPS over the slices of two (X, Y, Z) volumes along each axis (gaussgen's 2.5D LPIPS): lpips_axial,
    lpips_sagittal, lpips_coronal and lpips_mean. Slices are resized to size x size (the through-plane axis of a
    sparse stack is short), identically for both; max_slices > 0 takes that many evenly spaced slices per axis. With
    mask (X, Y, Z) both volumes are blacked out outside it. {} without the lpips package."""
    try:
        model = LPIPS(device, net)
    except Exception as e:                                # noqa: BLE001 (an optional metric never fails a run)
        print(f"  [lpips] skipped: {type(e).__name__}: {e}")
        return {}
    a_vol = np.asarray(blackout(np.asarray(pred, np.float32), mask), np.float32)
    b_vol = np.asarray(blackout(np.asarray(gt, np.float32), mask), np.float32)
    out = {}
    for o in ORIENTATIONS:
        ax = {"sagittal": 0, "coronal": 1, "axial": 2}[o]
        a, b = np.moveaxis(a_vol, ax, 0), np.moveaxis(b_vol, ax, 0)
        n = a.shape[0]
        idx = (np.linspace(0, n - 1, min(max_slices, n)).round().astype(int) if max_slices else np.arange(n))
        vals = []
        for s in range(0, len(idx), batch):
            sel = idx[s:s + batch]
            ta = F.interpolate(torch.from_numpy(a[sel])[:, None].to(model.device), size=(size, size), mode="bilinear",
                               align_corners=False)[:, 0]
            tb = F.interpolate(torch.from_numpy(b[sel])[:, None].to(model.device), size=(size, size), mode="bilinear",
                               align_corners=False)[:, 0]
            vals.append(model(ta, tb).cpu().numpy())
        out[f"lpips_{o}"] = float(np.concatenate(vals).mean())
    out["lpips_mean"] = float(np.mean([out[f"lpips_{o}"] for o in ORIENTATIONS]))
    return out


# ------------------------------------------------------------------------------------------------------------ FID/KID
MEDICAL_EXTRACTORS = ("radimagenet-resnet50", "medmnist-resnet18", "medmnist-resnet50", "med3dnet-10", "med3dnet-18",
                      "med3dnet-34", "med3dnet-50", "med3dnet-101", "med3dnet-152", "med3dnet-200")
"""torch-fidelity-med's medical extractors (https://github.com/niklasbubeck/torch-fidelity-med; installs as
torch_fidelity, replacing upstream torch-fidelity): radimagenet-resnet50 (RadImageNet ResNet50, 2D, weights via torch
hub), medmnist-resnet18 / -50 (2D, need a weights path: a MedMNIST _224 checkpoint), med3dnet-<depth> (MedicalNet 3D
ResNets: whole volumes, weights via gdown from Google Drive or a local checkpoint)."""


HUB_REPOS = {"radimagenet": "Warvito_radimagenet-models", "dinov2": "facebookresearch_dinov2"}
"""The torch-hub repositories torch-fidelity(-med) loads these extractors from: added to torch hub's trusted list
(what answering its interactive trust prompt does), so a non-interactive job can load them."""


def _trust_hub_repo(owner_repo: str) -> None:
    path = Path(torch.hub.get_dir()) / "trusted_list"
    try:
        known = path.read_text().split() if path.exists() else []
        if owner_repo not in known:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a") as f:
                f.write(owner_repo + "\n")
    except OSError:
        pass


def available_extractors() -> list[str]:
    """Feature extractor names registered with the installed torch-fidelity (torch-fidelity-med adds the medical
    ones, MEDICAL_EXTRACTORS)."""
    from torch_fidelity.registry import FEATURE_EXTRACTORS_REGISTRY
    return sorted(FEATURE_EXTRACTORS_REGISTRY)


def extractor_tag(name: str) -> str:
    """The metric-name tag of a feature extractor: '' for the default (fid_<set>), else e.g. 'radimagenet' ->
    fid_radimagenet_<set> (results of different extractors are not comparable)."""
    if name == DEFAULT_EXTRACTOR:
        return ""
    short = {"radimagenet-resnet50": "radimagenet"}.get(name, name)
    return short.replace("-", "").replace("_", "")


def parse_extractors(spec) -> list[str]:
    """'inception-v3-compat,radimagenet-resnet50' (or a list) -> the names (default: [DEFAULT_EXTRACTOR])."""
    if spec is None or spec == "":
        return [DEFAULT_EXTRACTOR]
    names = [s.strip() for s in spec.split(",")] if isinstance(spec, str) else list(spec)
    return list(dict.fromkeys(n for n in names if n))


class FeatureExtractor:
    """Features for FID / KID from a torch-fidelity(-med) feature extractor (`name` as registered there; default
    'inception-v3-compat', the standard FID Inception; the medical ones of torch-fidelity-med, MEDICAL_EXTRACTORS;
    `layer`: its default FID layer unless given; `weights_path`: local weights, e.g. medmnist's checkpoint).
    2D extractors take grayscale images (N, H, W) in [0, 1], quantised to uint8 and replicated to RGB as
    torch-fidelity's extractors expect (they resize internally); 3D extractors (med3dnet-*: is_3d) take volumes
    (N, D, H, W) in [0, 1], fed as float64 (N, 1, D, H, W), unnormalised, as torch-fidelity-med feeds NIfTI volumes.
    Black the region's outside first: the networks see whole images."""

    def __init__(self, name: str = DEFAULT_EXTRACTOR, device="cuda", batch: int = 64, layer: str | None = None,
                 weights_path: str | None = None):
        try:
            from torch_fidelity.registry import FEATURE_EXTRACTORS_REGISTRY
            from torch_fidelity.utils import create_feature_extractor
        except ImportError as e:
            raise ImportError("FID / KID need torch-fidelity (pip install torch-fidelity; the medical extractors: "
                              "torch-fidelity-med, pip install git+https://github.com/niklasbubeck/torch-fidelity-med "
                              "einops monai-generative)") from e
        if name not in FEATURE_EXTRACTORS_REGISTRY:
            raise ValueError(f"feature extractor {name!r} is not registered with the installed torch-fidelity "
                             f"(available: {', '.join(sorted(FEATURE_EXTRACTORS_REGISTRY))})"
                             + ("; it needs torch-fidelity-med" if name in MEDICAL_EXTRACTORS else ""))
        cls = FEATURE_EXTRACTORS_REGISTRY[name]
        self.name, self.batch, self.device = name, int(batch), torch.device(device)
        self.tag, self.is_3d = extractor_tag(name), name.startswith("med3dnet")
        self.layer = layer or cls.get_default_feature_layer_for_metric("fid")
        kw = {"feature_extractor_weights_path": weights_path} if weights_path else {}
        for prefix, repo in HUB_REPOS.items():            # torch.hub would ask interactively (and fail in a job)
            if name.startswith(prefix) and not weights_path:
                _trust_hub_repo(repo)
        self.model = create_feature_extractor(name, [self.layer], cuda=self.device.type == "cuda", **kw).eval()

    @torch.no_grad()
    def __call__(self, imgs) -> torch.Tensor:
        """2D: (N, H, W) / (H, W) in [0, 1]; 3D: (N, D, H, W) / (D, H, W) -> (N, d) float32 features on
        self.device."""
        x = _t(imgs, torch.float32)
        if x.dim() == (3 if self.is_3d else 2):
            x = x[None]
        out = []
        for b in x.split(self.batch):
            if self.is_3d:
                inp = b.clamp(0, 1).double()[:, None].to(self.device)
            else:
                inp = (b.clamp(0, 1) * 255).round().to(torch.uint8)[:, None].expand(-1, 3, -1, -1).contiguous()
                inp = inp.to(self.device)
            f = self.model(inp)
            f = f[0] if isinstance(f, (tuple, list)) else f[self.layer] if isinstance(f, dict) else f
            out.append(f.reshape(len(b), -1).float())
        return torch.cat(out) if out else torch.zeros(0, 1, device=self.device)


class InceptionFeatures(FeatureExtractor):
    """The default extractor ('inception-v3-compat'), under the name the evaluation code has always used."""

    def __init__(self, device="cuda", batch: int = 64):
        super().__init__(DEFAULT_EXTRACTOR, device, batch)


def fid(f1: torch.Tensor, f2: torch.Tensor) -> float:
    """FID between two feature sets (N, d) with torch-fidelity's statistics and Frechet distance; nan below 2
    samples. Biased upwards for small sets: compare only FIDs of equally sized sets."""
    if len(f1) < 2 or len(f2) < 2:
        return float("nan")
    from torch_fidelity.metric_fid import KEY_METRIC_FID, fid_features_to_statistics, fid_statistics_to_metric
    s1, s2 = fid_features_to_statistics(f1.double().cpu()), fid_features_to_statistics(f2.double().cpu())
    return float(fid_statistics_to_metric(s1, s2, verbose=False)[KEY_METRIC_FID])


def kid(f1: torch.Tensor, f2: torch.Tensor, subsets: int = 100, subset_size: int = 1000,
        seed: int = 0) -> tuple[float, float]:
    """KID (Binkowski et al. 2018; torch-fidelity's: unbiased MMD^2, cubic polynomial kernel) as (mean, std) over
    `subsets` random subsets of min(subset_size, N1, N2) features; nan below 2 samples."""
    n = min(len(f1), len(f2), int(subset_size))
    if n < 2:
        return float("nan"), float("nan")
    from torch_fidelity.metric_kid import KEY_METRIC_KID_MEAN, KEY_METRIC_KID_STD, kid_features_to_metric
    r = kid_features_to_metric(f1.double().cpu(), f2.double().cpu(), kid_subsets=int(subsets), kid_subset_size=n,
                               rng_seed=int(seed), verbose=False)
    return float(r[KEY_METRIC_KID_MEAN]), float(r[KEY_METRIC_KID_STD])


def reference_set(key: str) -> str:
    """The real-image set a rendered-image feature set is compared with: la -> the real long-axis views, volume ->
    the real SAX stacks (3D extractors), every other set (recon, holdout, interp, holdout_linear) -> the real SAX
    slices."""
    return key if key in ("la", "volume") else "sax"


def feature_distances(features: dict, refs: dict, want, kid_subsets: int = 100, kid_subset_size: int = 1000,
                      seed: int = 0, tag: str = "") -> dict:
    """fid[_<tag>]_<set>, kid[_<tag>]_<set>, kid[_<tag>]_<set>_std (those in want) of rendered-image feature sets
    {set: (N, d)} against the real-image features refs {"sax", "la", "volume": (M, d) or None} (reference_set); a set
    without its reference is skipped. tag: the extractor's (extractor_tag; '' for the default Inception)."""
    out, t = {}, f"_{tag}" if tag else ""
    for key, f in features.items():
        ref = refs.get(reference_set(key))
        if ref is None:
            continue
        if "fid" in want:
            out[f"fid{t}_{key}"] = fid(f, ref)
        if "kid" in want:
            out[f"kid{t}_{key}"], out[f"kid{t}_{key}_std"] = kid(f, ref, kid_subsets, kid_subset_size, seed)
    return out


def write_nifti_set(volumes: dict, out_dir: Path, affine=None) -> Path:
    """Volumes {id: (X, Y, Z) in [0, 1]} as NIfTIs (clipped to [0, 1]) for fid_2_5d."""
    import nibabel as nib
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    aff = np.eye(4) if affine is None else np.asarray(affine, np.float64)
    for sid, vol in volumes.items():
        nib.save(nib.Nifti1Image(np.clip(np.asarray(vol, np.float32), 0.0, 1.0), aff), out_dir / f"{sid}.nii.gz")
    return out_dir


def fid_2_5d(dir_a: Path, dir_b: Path, extractor: str = DEFAULT_EXTRACTOR, batch_size: int = 1, gpu: int | None = 0,
             extra: dict | None = None) -> dict[str, float]:
    """gaussgen's 2.5D FID between two directories of NIfTI volumes (write_nifti_set): torch-fidelity-med's
    vol_mode '2_5d' (axial, sagittal and coronal slices separately, plus their mean). batch_size 1 is required for
    volumes of different depth. {} with a printed reason when it cannot be computed (e.g. upstream torch-fidelity
    without vol_mode)."""
    try:
        from torch_fidelity import calculate_metrics
    except Exception as e:                                # noqa: BLE001
        print(f"  [fid] skipped: torch-fidelity-med not importable ({e})")
        return {}
    kw = dict(input1=str(dir_a), input2=str(dir_b), fid=True, feature_extractor=extractor, vol_mode="2_5d",
              batch_size=batch_size, save_cpu_ram=True, verbose=False)
    if gpu is not None:
        kw["cuda"] = True
    if extra:
        kw.update(extra)
    try:
        res = calculate_metrics(**kw)
    except Exception as e:                                # noqa: BLE001
        print(f"  [fid] skipped: {type(e).__name__}: {e}")
        return {}
    return {k: float(v) for k, v in res.items() if isinstance(v, (int, float, np.floating))}


# ------------------------------------------------------------------------------------------------------------ bundles
def image_metrics(pred, gt, mask=None, device="cpu", lpips: bool = True) -> dict:
    """PSNR (region) / SSIM / LPIPS (whole images, blacked out outside the region) of two 2D images."""
    out = {"psnr": psnr(pred, gt, mask), "ssim": ssim2d(pred, gt, mask)}
    if lpips:
        out["lpips"] = lpips2d(pred, gt, mask, device)
    return out


def volume_metrics(pred, gt, mask=None, device="cpu", lpips: bool = True) -> dict:
    """PSNR / SSIM / LPIPS of two (X, Y, Z) volumes, Z = the SAX slice axis: psnr pools the squared error over the
    region voxels of all slices, psnr2d is the mean of the per-slice PSNRs (every slice weighs the same); ssim and
    lpips are the means over the slices of the 2D metrics (whole slices, blacked out outside the region; a 3D window
    would straddle slices 10 mm apart)."""
    p, r = np.asarray(pred, np.float32), np.asarray(gt, np.float32)
    m = None if mask is None else np.asarray(mask, bool)
    ps, ss, ll = [], [], []
    for z in range(p.shape[2]):
        mz = None if m is None else m[..., z]
        if mz is not None and not mz.any():
            continue
        ps.append(psnr(p[..., z], r[..., z], mz))
        ss.append(ssim2d(p[..., z], r[..., z], mz))
        if lpips:
            ll.append(lpips2d(p[..., z], r[..., z], mz, device))
    fin = lambda v: float(np.nanmean(v)) if len(v) and np.isfinite(v).any() else float("nan")  # noqa: E731
    out = {"psnr": psnr(p, r, m), "psnr2d": fin(ps), "ssim": fin(ss)}
    if lpips:
        out["lpips"] = fin(ll)
    return out


def volume_scores(pred, gt, mask=None) -> dict:
    """MAE, MSE, RMSE and PSNR over the region voxels of two volumes, and the 3D SSIM of the whole volumes blacked
    out outside the region (ssim3d)."""
    p, r = np.asarray(pred, np.float64), np.asarray(gt, np.float64)
    if mask is not None:
        m = np.asarray(mask, bool)
        if not m.any():
            return {k: float("nan") for k in ("mae", "mse", "rmse", "psnr", "ssim")}
        err = p[m] - r[m]
    else:
        err = (p - r).ravel()
    mse = float((err ** 2).mean())
    return {"mae": float(np.abs(err).mean()), "mse": mse, "rmse": math.sqrt(mse), "psnr": psnr_from_mse(mse),
            "ssim": ssim3d(blackout(np.asarray(pred, np.float32), mask), blackout(np.asarray(gt, np.float32), mask))}
