"""
Checks of the shared INR data pipeline against the files of a preprocessed directory:

  selection   the split lists {train,val,test}_subjects.txt are disjoint, sorted and complete on disk; ranges of
              the train list; out-of-range and overlapping ranges are refused
  store       the stored crops and masks equal SAX.nii.gz / SAX_region.nii.gz (all subjects, all loaded frames)
  sampling    without PSF, every drawn voxel maps back (inverse affine of the normalised coordinates) to a region pixel
              of a kept slice, its value equals the image there and its t to a loaded frame; draws are uniform over
              slices in proportion to their region pixels; batch(step) is reproducible
  geometry    region pixel centres lie within the sampling radius of the canonical z axis; the z range in network units
  psf         the Monte Carlo offsets have the configured standard deviations along the pixel axes and slice normal
  long axis   LA views load for the requested subjects only and equal the files; their region pixels lie inside the
              sampling cylinder; the LA PSF has the LA thickness along each view's own normal; LA NIfTI round trip
  frames      ed / stride loads and their phases
  devices     the cpu (pinned RAM) store gives the same images and draws valid batches
  nifti       a saved volume reads back with the same values and affine

Usage: python -m implicit_baselines.shared.check_data --data-dir DIR [--start-index 0] [--n-subjects 8] [--out FILE]
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from cardiac_eval import subjects
from cardiac_eval.psf import PSF

from . import coords
from .render import plane_points
from .sampler import VoxelSampler
from cardiac_eval.sax import LA_VIEWS, SaxSet


def check(cond: bool, msg: str, report: dict) -> None:
    report.setdefault("checks", []).append(dict(ok=bool(cond), check=msg))
    print(f"  [{'ok' if cond else 'FAIL'}] {msg}", flush=True)


def to_voxels(sax: SaxSet, subj: torch.Tensor, x: torch.Tensor, norm: coords.CoordNorm) -> torch.Tensor:
    """Normalised network coordinates (S, P, 4) -> voxel indices (S, P, 3) float via the inverse affines."""
    s = torch.tensor([norm.xy_mm, norm.xy_mm, norm.z_mm], device=x.device)
    w = x[..., :3].double() * s.double()
    A = sax.A[subj].double().to(x.device)                                    # (S, 3, 4)
    M = torch.linalg.inv(A[:, :, :3])
    return torch.einsum("sij,spj->spi", M, w - A[:, None, :, 3])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--start-index", type=int, default=0)
    ap.add_argument("--n-subjects", type=int, default=8)
    ap.add_argument("--out", type=Path, default=None, help="Write the report as JSON")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    report = dict(data_dir=str(args.data_dir), start_index=args.start_index, n_subjects=args.n_subjects)

    print("selection")
    sp = subjects.read_splits(args.data_dir)                  # refuses overlapping lists
    check(True, "split lists pairwise disjoint: " + ", ".join(f"{s} {len(v)}" for s, v in sp.items()), report)
    missing = [s for v in sp.values() for s in v if not subjects.is_subject(args.data_dir, s)]
    check(not missing, f"every listed subject has {', '.join(subjects.SUBJECT_FILES)}"
          + (f" ({len(missing)} missing, e.g. {', '.join(missing[:5])})" if missing else ""), report)
    universe = sp["train"]
    b = subjects.block(universe, args.start_index, args.n_subjects, "check", "train")
    check(b["subjects"] == universe[args.start_index:args.start_index + args.n_subjects]
          and len(b["subjects"]) == args.n_subjects, f"block of exactly {args.n_subjects} from index "
          f"{args.start_index} of the {len(universe)} training subjects", report)
    check(all(v == sorted(v, key=int) for v in sp.values()), "the lists are in ascending subject ID order", report)
    for start, n in ((len(universe) - 2, 5), (-1, 2), (0, 0)):
        try:
            subjects.block(universe, start, n, "check")
            ok = False
        except SystemExit:
            ok = True
        check(ok, f"range start {start}, n {n} refused", report)
    try:
        subjects._disjoint(dict(subjects=b["subjects"]), dict(subjects=b["subjects"][-1:]), "test ranges")
        ok = False
    except SystemExit:
        ok = True
    check(ok, "overlapping ranges refused", report)

    print("store")
    t0 = time.perf_counter()
    sax = SaxSet(args.data_dir, b["subjects"], "all", dev, workers=8)
    report["load_seconds"] = time.perf_counter() - t0
    report["summary"] = sax.summary()
    report["bytes_per_subject"] = {k: v / len(sax) for k, v in sax.nbytes.items()}
    print(f"  {sax.summary()} ({report['load_seconds']:.1f} s)")
    same = True
    for si, sid in enumerate(sax.subjects):
        d = args.data_dir / sid
        a = np.asanyarray(nib.load(str(d / "SAX.nii.gz")).dataobj).transpose(2, 3, 0, 1)
        m = np.asanyarray(nib.load(str(d / "SAX_region.nii.gz")).dataobj).reshape(a.shape[2:] + (a.shape[0],))
        same &= np.array_equal(sax.volume_u8(si).cpu().numpy(), a)
        same &= all(np.array_equal(sax.mask(si, k).cpu().numpy(), m[:, :, k] > 0) for k in range(a.shape[0]))
    check(same, "stored crops (S, F, X, Y) and masks equal the files for every subject", report)
    check(sax.images.dtype == torch.uint8 and sax.rows_ij.dtype == torch.int16 and sax.rows_k.dtype == torch.uint8,
          "images uint8, region index int16 (i, j) + uint8 (slice)", report)

    print("geometry")
    norm = coords.CoordNorm(sax.radius_mm)
    r_max, z_lo, z_hi = 0.0, 1e9, -1e9
    for si in range(len(sax)):
        o, n = int(sax.row_off[si]), int(sax.row_off[si + 1])
        ijk = torch.cat([sax.rows_ij[o:n].float(), sax.rows_k[o:n, None].float()], 1)
        w = sax.world_points(torch.full((n - o,), si, device=sax.device), ijk)[:, 0]
        r_max = max(r_max, float(w[:, :2].norm(dim=1).max()))
        z_lo, z_hi = min(z_lo, float(w[:, 2].min())), max(z_hi, float(w[:, 2].max()))
    report.update(region_r_max_mm=r_max, region_z_mm=[z_lo, z_hi])
    check(r_max <= sax.radius_mm + 1e-3, f"region pixel centres within {sax.radius_mm:g} mm of the z axis "
          f"(max {r_max:.2f} mm)", report)
    print(f"  z of region pixel centres: {z_lo:.1f} .. {z_hi:.1f} mm -> network z {z_lo / norm.z_mm:.2f} .. "
          f"{z_hi / norm.z_mm:.2f}")

    print("sampling")
    hold = lambda k: k % 2 == 1                                                # noqa: E731
    sp = VoxelSampler(sax, 4, 4096, psf=PSF(samples=0), norm=norm, device=dev, seed=3, epoch_order=True,
                      keep_slice=lambda k: not hold(k))
    ok_mask = ok_val = ok_frame = ok_hold = True
    counts = torch.zeros(len(sax), 32, device=sax.device)
    for step in range(3 * sp.steps_per_epoch):
        subj, x, y = sp.batch(step)
        v = to_voxels(sax, subj, x, norm)
        ijk = v.round().long()
        ok_mask &= bool(((v - ijk).abs() < 1e-3).all())
        for r, si in enumerate(subj.tolist()):
            i, j, k = ijk[r, :, 0], ijk[r, :, 1], ijk[r, :, 2]
            f = (x[r, :, 3].double() * sax._heads[si]["T"]).round().long()
            ok_frame &= bool(((x[r, :, 3].double() * sax._heads[si]["T"] - f).abs() < 1e-3).all())
            ok_hold &= not any(hold(int(kk)) for kk in k.unique())
            m = sax.masks[int(sax._mask_off[si]):int(sax._mask_off[si + 1])].view(sax.n_slices(si), *sax.shape(si))
            ok_mask &= bool(m[k, i, j].all())
            vol = sax.volume_u8(si)
            ok_val &= bool(torch.equal((vol[k, f, i, j].float() / 255), y[r]))
            counts[si].index_add_(0, k, torch.ones_like(k, dtype=torch.float32))
    check(ok_mask, "drawn voxels map back exactly to pixel centres inside the sampling region", report)
    check(ok_val, "drawn intensities equal the image at those voxels and frames", report)
    check(ok_frame, "drawn t = loaded frame / T", report)
    check(ok_hold, "no voxel drawn from a held-out slice", report)
    per_subj = []
    for si in range(len(sax)):
        kept = [k for k in range(sax.n_slices(si)) if not hold(k)]
        px = torch.tensor([float(sax.mask(si, k).sum()) for k in kept])
        expect = px / px.sum()
        got = counts[si, kept].cpu() / counts[si, kept].sum().cpu()
        per_subj.append(float((got - expect).abs().max()))
    check(max(per_subj) < 0.02, f"slice frequencies follow their region pixel counts (max deviation "
          f"{max(per_subj):.4f})", report)
    a, b2 = sp.batch(5), sp.batch(5)
    check(all(torch.equal(p, q) for p, q in zip(a, b2)), "batch(step) is reproducible", report)
    subs = [sorted(sp.subjects_at(e * sp.steps_per_epoch + s).tolist() for s in range(sp.steps_per_epoch))
            for e in range(2)]
    check(all(sorted(sum(ss, [])) == list(range(len(sax))) for ss in subs), "each epoch visits every subject once",
          report)

    print("psf")
    psf = PSF(samples=4096, inplane_fwhm_px=1.0, thickness_mm=8.0)
    si = 0
    ijk = torch.tensor([[50.0, 50.0, 2.0]], device=sax.device)
    p = sax.world_points(torch.tensor([si], device=sax.device), ijk, psf, torch.Generator(device=sax.device)
                         .manual_seed(0))[0]
    centre = sax.world_points(torch.tensor([si], device=sax.device), ijk)[0, 0]
    local = (p - centre) @ sax.axes[si].T                                     # along u_i, u_j, normal
    want = psf.sigma_mm(sax.spacing[si:si + 1])[0]
    got = local.std(0)
    report.update(psf_sigma_mm_expected=want.tolist(), psf_sigma_mm_measured=got.tolist())
    check(bool(((got - want).abs() / want < 0.05).all()) and float(local.mean(0).abs().max()) < 0.2,
          f"PSF offsets: std {[round(v, 3) for v in got.tolist()]} mm vs expected "
          f"{[round(v, 3) for v in want.tolist()]} mm (in-plane, in-plane, normal)", report)
    sp16 = VoxelSampler(sax, 2, 128, psf=PSF(samples=16), norm=norm, device=dev, seed=0)
    _, x16, y16 = sp16.batch(0)
    c = x16.view(2, 128, 16, 4)
    check(x16.shape == (2, 128 * 16, 4) and y16.shape == (2, 128) and bool((c[..., 3] == c[..., :1, 3]).all()),
          "PSF batch: (S, P * K, 4) coordinates, K samples per voxel share its phase", report)

    print("long-axis views")
    las = SaxSet(args.data_dir, b["subjects"], "all", dev, la_views=LA_VIEWS, la_subjects=[0, 1, 2])
    ok_files = ok_none = True
    for si in range(len(las)):
        if si >= 3:
            ok_none &= not las.la_planes(si)
            continue
        for p in las.la_planes(si):
            d = args.data_dir / las.subjects[si]
            a = np.asanyarray(nib.load(str(d / f"LAX_{p['view']}.nii.gz")).dataobj)[:, :, 0].transpose(2, 0, 1)
            m = np.asanyarray(nib.load(str(d / f"LAX_{p['view']}_region.nii.gz")).dataobj).reshape(a.shape[1:]) > 0
            ok_files &= np.array_equal((las.plane_image(p) * 255).round().byte().cpu().numpy(), a)
            ok_files &= np.array_equal(p["mask"].cpu().numpy(), m)
    check(ok_files and ok_none and all(len(las.la_planes(si)) == 3 for si in range(3)),
          "LA views loaded for the requested subjects only; images and region masks equal the files", report)
    r_max, z_out, n_z, sax_z = 0.0, 0.0, 0.0, []
    for si in range(3):
        sp_ = las.planes(si)
        ij0 = sp_[0]["mask"].nonzero()[:1]
        same = torch.allclose(plane_points(sp_[2], ij0)[:, 0],
                              las.world_points(torch.tensor([si], device=las.device),
                                               torch.cat([ij0.float(), torch.tensor([[2.0]], device=las.device)], 1))[:, 0])
        sax_z.append(same)
        zs = [float(plane_points(q, q["mask"].nonzero()[:1])[0, 0, 2]) for q in sp_]
        z_lo, z_hi = min(zs) - 8.0, max(zs) + 8.0                    # the cylinder: end slices moved 8 mm outwards
        for p in las.la_planes(si):
            w = plane_points(p, p["mask"].nonzero())[:, 0]
            r_max = max(r_max, float(w[:, :2].norm(dim=1).max()))
            z_out = max(z_out, float((z_lo - w[:, 2]).clamp_min(0).max()), float((w[:, 2] - z_hi).clamp_min(0).max()))
            n_z = max(n_z, float(p["axes"][2, 2].abs()))
    check(all(sax_z), "plane geometry of SAX slices matches the subject affine", report)
    check(r_max <= sax.radius_mm + 1.0 and z_out <= 1.5,
          f"LA region pixels lie in the sampling cylinder (max radius {r_max:.2f} mm, max {z_out:.2f} mm beyond its "
          f"end planes)", report)
    print(f"  LA plane normals: largest |n_z| {n_z:.3f} (the planes contain the long axis)")
    p4 = [p for p in las.la_planes(0) if p["view"] == "4ch"][0]
    psf = PSF(samples=4096)
    pts = plane_points(p4, p4["mask"].nonzero()[:1], psf, torch.Generator(device=las.device).manual_seed(0))[0]
    local = (pts - pts.mean(0)) @ p4["axes"].T
    want = psf.sigma_mm(p4["spacing"], psf.la_thickness_mm)
    check(bool(((local.std(0) - want).abs() / want < 0.05).all()),
          f"LA PSF: std {[round(v, 3) for v in local.std(0).tolist()]} mm along the 4ch plane's axes / normal vs "
          f"expected {[round(v, 3) for v in want.tolist()]} mm ({psf.la_thickness_mm:g} mm thickness)", report)
    with tempfile.TemporaryDirectory() as tmp:
        path = las.save_plane_nifti(p4, las.plane_image(p4), Path(tmp) / "la.nii.gz")
        img = nib.load(str(path))
        r4 = las.la[0]["4ch"]
        check(np.array_equal(np.asanyarray(img.dataobj)[:, :, 0].transpose(2, 0, 1), r4["image"].cpu().numpy())
              and np.allclose(img.affine, r4["affine"]), "LA prediction NIfTI reads back with the view's affine", report)

    print("frames")
    ed = SaxSet(args.data_dir, b["subjects"][:2], "ed", dev)
    st = SaxSet(args.data_dir, b["subjects"][:2], "5", dev)
    check(ed.n_frames(0) == 1 and torch.equal(ed.volume_u8(0)[:, 0], sax.volume_u8(0)[:, 0]),
          "--frames ed loads frame 0 only", report)
    check(st.n_frames(0) == 10 and torch.equal(st.volume_u8(0), sax.volume_u8(0)[:, ::5])
          and torch.allclose(st.frame_times(0, range(10)).cpu(), torch.arange(0, 50, 5) / 50.0),
          "--frames 5 loads frames 0, 5, .., 45 with t = frame / 50", report)

    print("devices")
    if dev == "cuda":
        cpu = SaxSet(args.data_dir, b["subjects"][:3], "all", "cpu")
        check(torch.equal(cpu.images, sax.images[:cpu.images.numel()].cpu()) and cpu.images.is_pinned(),
              "cpu store: same bytes, pinned memory", report)
        sc = VoxelSampler(cpu, 2, 256, psf=PSF(samples=4), norm=norm, device="cuda", seed=0)
        outs = [sc.next() for _ in range(3)]
        sc.close()
        check(all(o[1].is_cuda and o[1].shape == (2, 256 * 4, 4) for o in outs),
              "cpu store, cuda training: batches arrive on the GPU (prefetch thread)", report)

    print("nifti")
    with tempfile.TemporaryDirectory() as tmp:
        vol = sax.volume_u8(0).float() / 255
        path = sax.save_nifti(0, vol, Path(tmp) / "pred.nii.gz")
        img = nib.load(str(path))
        back = np.asanyarray(img.dataobj).transpose(2, 3, 0, 1)
        check(np.array_equal(back, sax.volume_u8(0).cpu().numpy()) and np.allclose(img.affine, sax.affine(0)),
              "saved prediction reads back with the same values and affine", report)

    n_fail = sum(not c["ok"] for c in report["checks"])
    print(f"{len(report['checks']) - n_fail} / {len(report['checks'])} checks passed")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))
        print(f"report: {args.out}")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
