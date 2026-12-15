"""
The evaluation of every method of the repository: the Evaluator renders a set of subjects (cardiac_eval.sax.SaxSet)
through a callback render(plane, frames) -> (F, X, Y) in [0, 1], black outside the plane's sampling region -- the INR
baselines' Monte Carlo renderer, gaussgen's Gaussians, any model -- and scores them with the shared metrics
(cardiac_eval.metrics; README there). PSNR counts region pixels only; SSIM, LPIPS, FID and KID score whole images, the
ground truth blacked out outside the region like the prediction:
  psnr, ssim, lpips            the acquired (fitted) SAX slices (every eval_frame_stride-th loaded frame): PSNR pooled
                               over a subject's slices and frames, SSIM / LPIPS the mean over its images; per subject,
                               then averaged over subjects
  *_holdout                    the held-out slices (cardiac_eval.holdout: every2 as the protocol, stride<K>, keep<N>)
  *_holdout_linear             their linear-interpolation reference (the nearest kept neighbours; model-independent)
  *_la                         the long-axis views loaded with the subjects (never fitted: interpolation across the SAX
                               slices with ground truth), per view too (psnr_la_2ch, ...)
  fid[_<extractor>]_<set>, kid[_<extractor>]_<set>
                               features of rendered vs real images of the same subjects (every fid_frame_stride-th
                               frame), per extractor (--fid-extractors; the default Inception without a tag), pooled
                               over the subjects: recon, holdout, holdout_linear, interp (planes halfway between
                               slices, no ground truth) vs the real SAX slices; la vs the real LA views; volume (3D
                               extractors) the rendered SAX stacks vs the real ones

  Evaluator, held_out, make_extractors, add_eval_args, feature_distances, METRICS, PRINTED, GRID_METRICS, FEATURE_SETS
"""
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

from . import holdout as holdout_lib, metrics as ce

METRICS = ("psnr", "ssim", "lpips", "fid", "kid")
GRID_METRICS = ("psnr", "ssim", "lpips", "psnr_holdout", "psnr_holdout_linear", "psnr_la", "lpips_la", "fid_interp",
                "kid_interp", "fid_la", "kid_la")
PRINTED = ("psnr", "ssim", "lpips", "psnr_holdout", "psnr_holdout_linear", "psnr_la", "ssim_la", "lpips_la",
           "fid_recon", "fid_interp", "fid_la", "kid_recon", "kid_interp", "kid_la")
FEATURE_SETS = ("recon", "holdout", "holdout_linear", "interp", "la", "volume")
feature_distances = ce.feature_distances


def held_out(spec):
    """The hold-out protocol of spec (cardiac_eval.holdout.Holdout: 0 / none, K / every<K>, stride<K>, keep<N>).
    Called with a slice index it is the legacy every<K> predicate; stride<K> and keep<N> need the stack size
    (held(n_slices), is_held(k, n_slices))."""
    return holdout_lib.Holdout(spec)


def make_extractors(args, device) -> list:
    """The FID / KID feature extractors of --fid-extractors (comma-separated torch-fidelity(-med) names; default the
    Inception), or [] without fid / kid in --metrics."""
    want = {m.strip() for m in str(getattr(args, "metrics", "")).split(",")}
    if not want & {"fid", "kid"}:
        return []
    return [ce.FeatureExtractor(n, device, getattr(args, "fid_batch", 64),
                                weights_path=getattr(args, "fid_extractor_weights", None))
            for n in ce.parse_extractors(getattr(args, "fid_extractors", None))]


def add_eval_args(ap) -> None:
    g = ap.add_argument_group("evaluation (cardiac_eval: PSNR over the sampling region; SSIM, LPIPS, FID, KID on whole "
                              "images, black outside the region)")
    g.add_argument("--metrics", default=",".join(METRICS), help="Subset of " + ", ".join(METRICS) +
                                                                ". Default: %(default)s")
    g.add_argument("--eval-frame-stride", type=int, default=1,
                   help="Loaded frames for PSNR / SSIM / LPIPS. Default: %(default)s")
    g.add_argument("--fid-frame-stride", type=int, default=5, help="Loaded frames for FID / KID. Default: %(default)s")
    g.add_argument("--fid-extractors", default=ce.DEFAULT_EXTRACTOR,
                   help="Comma-separated FID / KID feature extractors (torch-fidelity names): inception-v3-compat, or "
                        "the medical ones of torch-fidelity-med (radimagenet-resnet50, medmnist-resnet18 / -50, "
                        "med3dnet-10 ... -200 (3D: whole SAX stacks), dinov2-vit-b-14, ...); every extractor but the "
                        "default gets its own metric names (fid_<extractor>_<set>). Default: %(default)s")
    g.add_argument("--fid-extractor-weights", default=None,
                   help="Local weights for the extractor(s) (e.g. a MedMNIST _224 checkpoint). Default: downloaded")
    g.add_argument("--fid-batch", type=int, default=64, help="Feature-extractor batch size. Default: %(default)s")
    g.add_argument("--kid-subsets", type=int, default=100, help="Default: %(default)s")
    g.add_argument("--kid-subset-size", type=int, default=1000, help="Default: %(default)s")
    g.add_argument("--eval-chunk", type=int, default=1 << 18,
                   help="Network points per rendering pass (pixels x PSF samples). Default: %(default)s")
    g.add_argument("--previews", action="store_true",
                   help="Save a PNG per evaluation: real | rendered middle fitted SAX slice and the plane halfway to the "
                        "next slice (first subject, frame 0)")


# --------------------------------------------------------------------------------------------------------- evaluator

class Evaluator:
    """Renders the subjects of a SaxSet through a callback and computes the metrics of `want` (subset of METRICS;
    module docstring): the fitted slices, the held-out ones (holdout: a cardiac_eval.holdout spec) next to their
    linear-interpolation reference, the long-axis views loaded with the SaxSet and, for FID / KID, the planes halfway
    between slices. extractors: FID / KID feature extractors to reuse (cardiac_eval.metrics.FeatureExtractor, one or
    a list; incep is the older name of the argument), else those of extractor_names. The real-image features (the
    references: SAX slices, LA views, SAX stacks) and everything about the linear reference are computed once."""

    def __init__(self, sax, holdout, want, device, eval_frame_stride: int = 1, fid_frame_stride: int = 5,
                 fid_batch: int = 64, kid_subsets: int = 100, kid_subset_size: int = 1000, seed: int = 0,
                 incep=None, extractor_names=None, extractor_weights: str | None = None, lpips_net=None):
        self.sax, self.holdout = sax, holdout_lib.Holdout(holdout)
        self.want = set(want)
        if self.want - set(METRICS):
            raise ValueError(f"unknown metrics {sorted(self.want - set(METRICS))}")
        self.device = torch.device(device)
        self.eval_stride, self.fid_stride = max(1, eval_frame_stride), max(1, fid_frame_stride)
        self.kid_subsets, self.kid_subset_size, self.seed = kid_subsets, kid_subset_size, seed
        self.extractors = []
        if self.want & {"fid", "kid"}:
            if incep is not None:
                self.extractors = list(incep) if isinstance(incep, (list, tuple)) else [incep]
            else:
                self.extractors = [ce.FeatureExtractor(n, self.device, fid_batch, weights_path=extractor_weights)
                                   for n in ce.parse_extractors(extractor_names)]
        self.lpips = (lpips_net or ce.LPIPS(self.device)) if "lpips" in self.want else None
        self.features = {}                                # the last call's features {tag: {set: (N, d)}}
        self.refs_by = {e.tag: self._reference(e) for e in self.extractors}
        self._linear = [self._linear_reference(si) for si in range(len(sax))] if self.holdout else [{}] * len(sax)
        if self.extractors:
            r = self.refs_by[self.extractors[0].tag]
            print(f"FID / KID reference ({', '.join(e.name for e in self.extractors)}): {len(r['sax'])} real SAX images"
                  + (f", {len(r['la'])} real LA images" if r.get("la") is not None else ""))

    # ------------------------------------------------------------------------------------------------ references
    def _gt(self, si: int, p: dict, frames) -> torch.Tensor:
        """Ground truth of an acquired plane at frames, blacked out outside its region (as the metrics see it)."""
        return ce.blackout(self.sax.plane_image(p, frames).to(self.device), p["mask"].to(self.device))

    def _ff(self, si: int) -> list[int]:
        return list(range(0, self.sax.n_frames(si), self.fid_stride))

    @torch.no_grad()
    def _reference(self, ext) -> dict:
        """The real-image features of one extractor: {"sax": SAX slices, "la": LA views or None, "volume": SAX stacks
        (3D extractors) or None}."""
        sax_f, la_f, vol_f = [], [], []
        for si in range(len(self.sax)):
            ff = self._ff(si)
            gts = [self._gt(si, p, ff) for p in self.sax.planes(si)]
            if ext.is_3d:
                vol_f.append(ext(torch.stack(gts, 1)))    # (T, S, X, Y): one stack per frame
                continue
            sax_f += [ext(g) for g in gts]
            for p in self.sax.la_planes(si):
                la_f.append(ext(self._gt(si, p, range(0, p["F"], self.fid_stride))))
        cat = lambda v: torch.cat(v) if v else None       # noqa: E731
        return {"sax": cat(sax_f), "la": cat(la_f), "volume": cat(vol_f)}

    @torch.no_grad()
    def _linear_reference(self, si: int) -> dict:
        """The linear-interpolation reference of subject si's held-out slices (model-independent): its per-subject
        metrics (psnr / ssim / lpips_holdout_linear) and FID / KID features {tag: (N, d)}."""
        S = self.sax.n_slices(si)
        held, kept = self.holdout.held(S), self.holdout.kept(S)
        if not held or not kept:
            return {}
        pf, ff = list(range(0, self.sax.n_frames(si), self.eval_stride)), self._ff(si)
        frames = sorted(set(pf) | set(ff))
        pos = {f: i for i, f in enumerate(frames)}
        planes = self.sax.planes(si)
        stack = torch.stack([self.sax.image(si, k, frames).to(self.device) for k in range(S)])   # (S, T, X, Y) raw
        lin = holdout_lib.linear(stack, kept, held, axis=0)
        acc, feats = self._acc(), {e.tag: [] for e in self.extractors if not e.is_3d}
        for h in held:
            m = planes[h]["mask"].to(self.device)
            ref = ce.blackout(lin[h], m)                  # the reference, masked like every prediction
            g = ce.blackout(stack[h], m)
            self._score(acc, ref[[pos[f] for f in pf]], g[[pos[f] for f in pf]], m)
            for e in self.extractors:
                if not e.is_3d:
                    feats[e.tag].append(e(ref[[pos[f] for f in ff]]))
        return {"row": self._finish(acc, "_holdout_linear"), "feats": {t: torch.cat(v) for t, v in feats.items() if v}}

    # ------------------------------------------------------------------------------------------------- scoring
    @staticmethod
    def _acc() -> dict:
        return dict(sse=0.0, n=0.0, ssim=[], lpips=[])

    def _score(self, acc: dict, pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> None:
        """Accumulate pred vs gt (T, X, Y), both black outside mask: PSNR pieces over the region, SSIM and LPIPS of
        the whole images."""
        sse, n = ce.squared_error(pred, gt, mask)
        acc["sse"] += sse
        acc["n"] += n
        if "ssim" in self.want:
            acc["ssim"].append(ce.ssim(pred, gt))
        if self.lpips is not None:
            acc["lpips"].append(self.lpips(pred, gt))

    def _finish(self, acc: dict, tag: str) -> dict:
        out = {}
        if "psnr" in self.want and acc["n"]:
            out[f"psnr{tag}"] = ce.psnr_from_mse(acc["sse"] / acc["n"])
        if acc["ssim"]:
            out[f"ssim{tag}"] = float(torch.cat(acc["ssim"]).mean())
        if acc["lpips"]:
            out[f"lpips{tag}"] = float(torch.cat(acc["lpips"]).mean())
        return out

    @classmethod
    def from_args(cls, sax, args, device, incep=None) -> "Evaluator":
        """With the evaluation arguments (add_eval_args) and --holdout; incep: feature extractor(s) to reuse."""
        return cls(sax, args.holdout_every, [m.strip() for m in args.metrics.split(",") if m.strip()], device,
                   args.eval_frame_stride, args.fid_frame_stride, args.fid_batch, args.kid_subsets,
                   args.kid_subset_size, args.seed, incep, getattr(args, "fid_extractors", None),
                   getattr(args, "fid_extractor_weights", None))

    @property
    def incep(self):
        """The feature extractors (a list; pass it on as incep / extractors to reuse them), or None."""
        return self.extractors or None

    def split_planes(self, si: int) -> tuple[list[dict], list[dict]]:
        """(fitted, held-out) acquired planes of subject si."""
        held = set(self.holdout.held(self.sax.n_slices(si)))
        ps = self.sax.planes(si)
        return [p for p in ps if p["index"] not in held], [p for p in ps if p["index"] in held]

    def held_names(self, si: int) -> list[str]:
        """The held-out slices of subject si as image names (s<k>), for the montages."""
        return [f"s{k}" for k in self.holdout.held(self.sax.n_slices(si))]

    def distances(self, features: dict) -> dict:
        """FID / KID of feature sets {tag: {set: (N, d)}} against this evaluator's references."""
        out = {}
        for e in self.extractors:
            if features.get(e.tag):
                out.update(ce.feature_distances(features[e.tag], self.refs_by[e.tag], self.want, self.kid_subsets,
                                                self.kid_subset_size, self.seed, e.tag))
        return out

    # -------------------------------------------------------------------------------------------------- calls
    @torch.no_grad()
    def plane_features(self, render) -> dict:
        """The FID / KID features {tag: {set: (N, d)}} of the rendered images at the FID / KID frames -- those __call__
        computes its FID / KID from (the same renders: fixed per-plane seeds) -- without the distances, for pooling
        over subjects (shared/cohort.py). Includes the linear reference (holdout_linear)."""
        if not self.extractors:
            return {}
        feats = {e.tag: {k: [] for k in FEATURE_SETS} for e in self.extractors}
        for si in range(len(self.sax)):
            ff = self._ff(si)
            fitted, held = self.split_planes(si)
            renders = {p["index"]: render(p, ff) for p in fitted + held}
            mids = [render(p, ff) for p in self.sax.intermediate_planes(si)]
            las = [render(p, list(range(0, p["F"], self.fid_stride))) for p in self.sax.la_planes(si)]
            for e in self.extractors:
                f = feats[e.tag]
                if e.is_3d:
                    f["volume"].append(e(torch.stack([renders[k] for k in sorted(renders)], 1)))
                    continue
                f["recon"] += [e(renders[p["index"]]) for p in fitted]
                f["holdout"] += [e(renders[p["index"]]) for p in held]
                f["interp"] += [e(r) for r in mids]
                f["la"] += [e(r) for r in las]
                if self._linear[si].get("feats", {}).get(e.tag) is not None:
                    f["holdout_linear"].append(self._linear[si]["feats"][e.tag])
        return {t: {k: torch.cat(v) for k, v in f.items() if v} for t, f in feats.items()}

    @torch.no_grad()
    def __call__(self, render, distances: bool = True) -> tuple[dict, list[dict]]:
        """Metrics of the subjects as render(plane, frames) shows them: (means over subjects + FID / KID pooled over
        them, per-subject rows). distances=False extracts the FID / KID features (self.features) without computing
        the distances (torch-fidelity's FID takes ~1.5 s each on the CPU): for single subjects, whose handful of
        images only make sense pooled over a cohort."""
        sax, dev = self.sax, self.device
        feats = {e.tag: {k: [] for k in FEATURE_SETS} for e in self.extractors}
        flat = [e for e in self.extractors if not e.is_3d]
        rows = []
        for si, sid in enumerate(sax.subjects):
            row = dict(subject=sid)
            n_frames = sax.n_frames(si)
            pf = list(range(0, n_frames, self.eval_stride))
            ff = self._ff(si) if self.extractors else []
            frames = sorted(set(pf) | set(ff))
            pos = {f: i for i, f in enumerate(frames)}
            fitted, held = self.split_planes(si)
            stack = {}                                    # slice index -> rendered FID frames (3D extractors)
            for tag, planes in (("", fitted), ("_holdout", held)):
                acc = self._acc()
                for p in planes:
                    m = p["mask"].to(dev)
                    pred = render(p, frames)
                    g = self._gt(si, p, pf)
                    self._score(acc, pred[[pos[f] for f in pf]], g, m)
                    if ff:
                        pff = pred[[pos[f] for f in ff]]
                        stack[p["index"]] = pff
                        for e in flat:
                            feats[e.tag]["holdout" if tag else "recon"].append(e(pff))
                if planes:
                    row.update(self._finish(acc, tag))
            row.update(self._linear[si].get("row", {}))
            for e in flat:
                if self._linear[si].get("feats", {}).get(e.tag) is not None:
                    feats[e.tag]["holdout_linear"].append(self._linear[si]["feats"][e.tag])
            for e in self.extractors:
                if e.is_3d and stack:
                    feats[e.tag]["volume"].append(e(torch.stack([stack[k] for k in sorted(stack)], 1)))
            la, la_all = {}, self._acc()                  # per view, and the views pooled
            for p in sax.la_planes(si):
                lf = list(range(0, p["F"], self.eval_stride))
                lff = list(range(0, p["F"], self.fid_stride)) if flat else []
                lframes = sorted(set(lf) | set(lff))
                lpos = {f: i for i, f in enumerate(lframes)}
                m = p["mask"].to(dev)
                pred_all = render(p, lframes)
                for e in flat:
                    feats[e.tag]["la"].append(e(pred_all[[lpos[f] for f in lff]]))
                pred, g = pred_all[[lpos[f] for f in lf]], self._gt(si, p, lf)
                self._score(la.setdefault(p["view"], self._acc()), pred, g, m)
                self._score(la_all, pred, g, m)
            if la:
                row.update(self._finish(la_all, "_la"))
                if "psnr" in self.want:
                    row.update({f"psnr_la_{v}": ce.psnr_from_mse(a["sse"] / a["n"]) for v, a in la.items()})
            if flat:
                for p in sax.intermediate_planes(si):
                    r = render(p, ff)
                    for e in flat:
                        feats[e.tag]["interp"].append(e(r))
            rows.append(row)
        summary = pd.DataFrame(rows).drop(columns="subject").mean(numeric_only=True).to_dict()
        self.features = {t: {k: torch.cat(v) for k, v in f.items() if v} for t, f in feats.items()}
        if distances:
            summary.update(self.distances(self.features))
        return summary, rows

    @torch.no_grad()
    def preview(self, render, path: Path) -> None:
        """Frame 0 of the first subject: real (masked to the sampling region, as the metrics see it) | rendered middle
        fitted SAX slice | the plane halfway to the next slice."""
        import matplotlib.image
        fitted, _ = self.split_planes(0)
        if not fitted:
            return
        p = fitted[len(fitted) // 2]
        panels = [self._gt(0, p, [0])[0], render(p, [0])[0]]
        mid = [q for q in self.sax.intermediate_planes(0) if q["between"][0] == p["index"]]
        if mid:
            panels.append(render(mid[0], [0])[0])
        H = max(q.shape[0] for q in panels)
        canvas = torch.cat([F.pad(q, (0, 4, 0, H - q.shape[0]), value=1.0) for q in panels], 1)
        path.parent.mkdir(parents=True, exist_ok=True)
        matplotlib.image.imsave(path, canvas.clamp(0, 1).cpu().numpy(), cmap="gray", vmin=0, vmax=1)
