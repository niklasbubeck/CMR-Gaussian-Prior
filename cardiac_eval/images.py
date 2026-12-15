"""
The logged images of every method: montages of ground truth next to predictions, with the metrics burnt in.

Every image is shown as the metrics see it: [0, 1] gray, black outside the sampling region -- the ground truth too
(blackout), so no unmasked image is ever shown. Every image carries a label strip naming what it is ("GT ..." for
ground truth, the method's label for a prediction) and, for predictions with ground truth, their PSNR over the region;
a header states the column order, what is ground truth and what is prediction, and the pooled PSNR per method.

  montage(tiles, header)       the generic grid: tiles of labelled images side by side -> frames (F, H, W) uint8
  comparison(gt, preds, masks, names, title)
                               per slice / view: GT | prediction(s), PSNR of each prediction burnt in
  between(gt_lo, mids, gt_hi, names, title)
                               planes without ground truth (halfway between slices): GT k | prediction(s) | GT k + 1
  save_stills, write_video     frame 0 (end-diastole) over ~end-systole as PNG; the cine as H.264 mp4 (or GIF)

Frames: a montage has as many frames as its longest image; frame f shows every image at cardiac phase f / F.
Resolution: the crops are small (~110 px), so every image is enlarged by one integer factor (the same for all images of
a montage, nearest neighbour: the acquired pixels stay visible as blocks) until the largest is ~DISPLAY_PX pixels, and
the labels are drawn with a TrueType font (Pillow's built-in one) at FONT_PX / HEADER_PX, so the text stays legible
wherever the image is shown; `scale` multiplies that factor.
"""
from __future__ import annotations

import functools
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from .metrics import blackout, psnr_from_mse, squared_error

DISPLAY_PX = 320                                          # each image enlarged (integer factor) to ~this size
FONT_PX = 16                                              # label text height (px)
HEADER_PX = 18                                            # header text height (px)
LABEL_H = FONT_PX + 8                                     # label strip above every image
LINE_H = HEADER_PX + 6                                    # header line height


@functools.lru_cache(maxsize=None)
def _font(size: int):
    """Pillow's built-in TrueType font at `size` px (Pillow >= 10.1), else the small bitmap default."""
    try:
        return ImageFont.load_default(size=size)
    except Exception:                                     # noqa: BLE001
        return ImageFont.load_default()


def _fit(draw, text: str, width: int, font) -> str:
    """text shortened (with '..') to fit width pixels."""
    if draw.textlength(text, font=font) <= width:
        return text
    while len(text) > 1 and draw.textlength(text + "..", font=font) > width:
        text = text[:-1]
    return text + ".."


def _wrap(draw, text: str, width: int, font) -> list[str]:
    """text word-wrapped to width pixels (a word longer than the width is cut)."""
    lines, cur = [], ""
    for word in text.split():
        cand = f"{cur} {word}" if cur else word
        if cur and draw.textlength(cand, font=font) > width:
            lines.append(cur)
            cur = word
        else:
            cur = cand
    if cur:
        lines.append(cur)
    return [_fit(draw, ln, width, font) for ln in lines]


def _np3(v) -> torch.Tensor:
    t = v if torch.is_tensor(v) else torch.as_tensor(np.asarray(v))
    t = t.float()
    return t[None] if t.dim() == 2 else t


@torch.no_grad()
def montage(tiles: list[list[tuple]], header, scale: float = 1.0, gap: int = 6, tile_gap: int = 24) -> np.ndarray:
    """tiles[i] = [(image (T, H, W) or (H, W) in [0, 1], label), ...]: the images of one tile side by side, each under
    its label; the tiles in a roughly landscape grid under the header (a string or a list of lines, word-wrapped).
    Images are enlarged by one integer factor to ~DISPLAY_PX (times `scale`) and shown with the array's first axis
    horizontal (NIfTI view). -> frames (F, H, W) uint8, H and W multiples of 16 (video codecs)."""
    tiles = [[(_np3(im).cpu(), str(lab)) for im, lab in t] for t in tiles if t]
    if not tiles:
        return np.zeros((1, 16, 16), np.uint8)
    largest = max(max(im.shape[1:]) for t in tiles for im, _ in t)
    scale = max(1, math.ceil(DISPLAY_PX / largest)) * scale
    size = lambda im: (max(1, round(im.shape[2] * scale)), max(1, round(im.shape[1] * scale)))   # noqa: E731 (h, w)
    tile_w = max(sum(size(im)[1] for im, _ in t) + gap * (len(t) - 1) for t in tiles)
    tile_h = max(size(im)[0] for t in tiles for im, _ in t) + LABEL_H
    n = len(tiles)
    cols = max(1, min(n, round(math.sqrt(1.5 * n * tile_h / tile_w))))
    rows = math.ceil(n / cols)
    W = max(cols * tile_w + (cols - 1) * tile_gap, 480)
    font, hfont = _font(FONT_PX), _font(HEADER_PX)
    probe = ImageDraw.Draw(Image.new("L", (W, LINE_H)))
    parts = [header] if isinstance(header, str) else list(header)
    lines = [ln for p in parts for ln in _wrap(probe, p, W - 8, hfont)]
    head = 8 + LINE_H * len(lines)
    H = head + rows * tile_h + (rows - 1) * tile_gap
    H16, W16 = -(-H // 16) * 16, -(-W // 16) * 16
    n_frames = max(im.shape[0] for t in tiles for im, _ in t)
    out = torch.zeros(n_frames, H16, W16, dtype=torch.uint8)
    text = Image.new("L", (W16, H16), 0)
    draw = ImageDraw.Draw(text)
    for i, ln in enumerate(lines):
        draw.text((4, 4 + LINE_H * i), ln, fill=255, font=hfont)
    for k, t in enumerate(tiles):
        r, c = divmod(k, cols)
        x0, y0 = c * (tile_w + tile_gap), head + r * (tile_h + tile_gap)
        x = x0
        for im, lab in t:
            h, w = size(im)
            idx = (torch.arange(n_frames) * im.shape[0]) // n_frames                 # same phase in every image
            img = F.interpolate(im[idx].transpose(1, 2)[:, None], size=(h, w),
                                mode="area" if scale < 1 else "nearest-exact")[:, 0]
            out[:, y0 + LABEL_H:y0 + LABEL_H + h, x:x + w] = (img.clamp(0, 1) * 255).round().to(torch.uint8)
            draw.text((x + 2, y0 + 2), _fit(draw, lab, w - 4, font), fill=255, font=font)
            x += w + gap
    frames = np.maximum(out.numpy(), np.asarray(text)[None])           # anti-aliased text on the black strips
    return frames


def comparison(gt: list, preds: list[tuple[str, list]], masks: list, names: list[str], title: str,
               scale: float = 1.0, held=()) -> tuple[np.ndarray, dict]:
    """Ground truth next to predictions, one tile per slice / view s: GT | pred_1 | pred_2 ..., every image blacked out
    outside masks[s]; each slice's PSNR over the region next to its name (on each prediction, and on the GT image
    for up to two predictions), the PSNR pooled over all images in the title line. gt[s] / preds[j][1][s]: (T, H, W) in
    [0, 1]; names[s]: the slice / view name ("s3", "2ch"); held: names of held-out slices (marked "held").
    -> (frames, {label: PSNR pooled over all slices, frames and region pixels})."""
    held = set(held)
    tiles = []
    pooled = {(lab, part): [0.0, 0.0] for lab, _ in preds for part in ("all", "fitted", "held")}
    for s, (g, m) in enumerate(zip(gt, masks)):
        g = blackout(_np3(g), m)
        part = "held" if names[s] in held else "fitted"
        name = f"{names[s]}{' held' if part == 'held' else ''}"
        tile, dbs = [], []
        for lab, ps in preds:
            p = blackout(_np3(ps[s]), m)
            sse, cnt = squared_error(p, g.to(p.device), m)
            for key in ((lab, "all"), (lab, part)):
                pooled[key][0] += sse
                pooled[key][1] += cnt
            tile.append((p, f"{lab} {names[s]}: {psnr_from_mse(sse / cnt):.1f} dB" if cnt else f"{lab} {names[s]}"))
            if cnt:
                dbs.append(f"{psnr_from_mse(sse / cnt):.1f}" if len(preds) == 1 else
                           f"{lab} {psnr_from_mse(sse / cnt):.1f}")
        # the slice's PSNR next to its name (one prediction: the number; two: each with its label; more: only on
        # the predictions, the list would not fit the label strip)
        tiles.append([(g, f"GT {name}: {', '.join(dbs)} dB" if dbs and len(preds) <= 2 else f"GT {name}"), *tile])
    db = {k: psnr_from_mse(a / b) if b else float("nan") for k, (a, b) in pooled.items()}
    scores = {lab: db[(lab, "all")] for lab, _ in preds}
    labels = " | ".join(lab for lab, _ in preds)
    if held & set(names):
        summary = "PSNR " + "; ".join(f"{lab} fitted slices {db[(lab, 'fitted')]:.2f} dB, held-out "
                                      f"{db[(lab, 'held')]:.2f} dB" for lab, _ in preds)
    else:
        summary = "PSNR " + ", ".join(f"{lab} {v:.2f} dB" for lab, v in scores.items())
    header = [f"{title} -- {summary}",                     # the subject's PSNR (pooled over all images) in the title
              f"per tile: GT = ground truth (masked to the sampling region) | {labels} = prediction; dB: PSNR over "
              f"the region, per slice next to its name, pooled over all images in the title"]
    return montage(tiles, header, scale), scores


def between(gt_lo: list, mids: list[tuple[str, list]], gt_hi: list, masks_lo: list, masks_hi: list,
            names: list[str], title: str, scale: float = 1.0) -> np.ndarray:
    """Planes without ground truth (e.g. halfway between SAX slices k and k + 1), one tile per plane: GT k |
    prediction(s) at the plane | GT k + 1, the ground truth blacked out outside its own slice's region, the
    predictions as rendered (black outside the plane's region). names[i]: e.g. ("s3", "s3.5", "s4")."""
    tiles = []
    for i, (lo, hi) in enumerate(zip(gt_lo, gt_hi)):
        a, mid, b = names[i]
        tiles.append([(blackout(_np3(lo), masks_lo[i]), f"GT {a}"),
                      *[(_np3(ps[i]), f"{lab} {mid}") for lab, ps in mids],
                      (blackout(_np3(hi), masks_hi[i]), f"GT {b}")])
    labels = " | ".join(lab for lab, _ in mids)
    header = [title, f"per tile: GT slice k (ground truth, masked) | {labels} = prediction halfway, no ground truth "
                     f"(no PSNR) | GT slice k + 1"]
    return montage(tiles, header, scale)


def save_stills(frames: np.ndarray, path: Path) -> Path:
    """Frame 0 (end-diastole) above the frame at ~40 % of the cycle (~end-systole) as a PNG; one frame alone."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img = frames[0] if len(frames) == 1 else np.concatenate([frames[0], frames[(2 * len(frames)) // 5]], 0)
    Image.fromarray(img).save(path)
    return path


def write_video(frames: np.ndarray, stem: Path, fps: int = 10) -> Path:
    """(F, H, W) uint8 frames -> <stem>.mp4 (H.264 via imageio-ffmpeg), or <stem>.gif without it."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    try:
        import imageio_ffmpeg
    except ImportError:
        path = stem.with_name(stem.name + ".gif")
        imgs = [Image.fromarray(f) for f in frames]
        imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=round(1000 / fps), loop=0)
        return path
    path = stem.with_name(stem.name + ".mp4")
    writer = imageio_ffmpeg.write_frames(str(path), (frames.shape[2], frames.shape[1]), pix_fmt_in="gray", fps=fps,
                                         quality=8, macro_block_size=16, ffmpeg_log_level="error")
    writer.send(None)
    for f in frames:
        writer.send(np.ascontiguousarray(f).tobytes())
    writer.close()
    return path


def save(frames: np.ndarray, stem: Path, fps: int = 10, video: bool = True) -> dict:
    """The still (<stem>.png) and, for a cine, the video (<stem>.mp4): {"still": path[, "video": path]}."""
    stem = Path(stem)
    out = {"still": save_stills(frames, stem.with_name(stem.name + ".png"))}
    if video and len(frames) > 1:
        out["video"] = write_video(frames, stem, fps)
    return out
