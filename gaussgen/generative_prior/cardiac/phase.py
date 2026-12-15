"""
Which moment of the cardiac cycle a store represents -- and the check that the
model's input and target agree on it.

Why this exists
---------------
Each subject is fitted as a *moving* heart: 16384 Gaussians whose parameters
are truncated Fourier series over the cardiac phase (84 channels = 12 static
+ 72 harmonic). Its first 12 channels are the series' DC term -- the heart
averaged over the whole cycle (stage 1 of `DynamicFitter` fits `vol.mean(3)`).

On LRZ every run took those 12 DC channels as the target while conditioning on
a single end-diastolic SAX frame: the model saw an ED snapshot and was asked to
produce the cycle-averaged heart. Nothing flagged it. Measured on 101 aligned
TUM subjects, the DC targets reach 28.7 dB against frame 0 but 39.4 dB once the
same fit is evaluated *at* frame 0 -- a ~10 dB ceiling lost purely to timing
(runs/registration_study_tum/).

So every target store, image store and stats cache records a phase tag, and
`check_same_phase` refuses to pair two that disagree.

Tags
----
    {'kind': 'instant', 't': 0.0, 'frame': 0, 'n_frames': 50}
        one moment: acquisition frame `frame` of `n_frames`, i.e. phase
        t = frame / n_frames of the fitted series (the fit decimates 50 -> 25
        frames with ::2, so model phase t maps to acquired frame t * 50).
    {'kind': 'cycle_mean'}
        the DC term / the cycle-averaged heart.
    {'kind': 'ed_lv_argmax'}
        a per-subject ED frame chosen by LV volume (the LRZ image store): a
        different frame for different subjects, so it matches no single phase.
"""

from __future__ import annotations

import math

CYCLE_MEAN = {'kind': 'cycle_mean'}
ED_LV_ARGMAX = {'kind': 'ed_lv_argmax'}


def instant(frame: int, n_frames: int = 50) -> dict:
    """The tag for acquisition frame `frame` of `n_frames`."""
    if not 0 <= frame < n_frames:
        raise ValueError(f'frame {frame} outside [0, {n_frames})')
    return {'kind': 'instant', 't': frame / n_frames, 'frame': int(frame),
            'n_frames': int(n_frames)}


def describe(tag: dict | None) -> str:
    if tag is None:
        return 'untagged'
    if tag.get('kind') == 'instant':
        return (f"frame {tag['frame']}/{tag['n_frames']} "
                f"(phase t={tag['t']:.4f})")
    return {'cycle_mean': 'the cycle-averaged heart (Fourier DC term)',
            'ed_lv_argmax': 'a per-subject LV-argmax ED frame'}.get(
                tag.get('kind'), str(tag))


def same_phase(a: dict | None, b: dict | None) -> bool:
    if a is None or b is None:
        return False
    if a.get('kind') != b.get('kind'):
        return False
    if a['kind'] == 'instant':
        return math.isclose(float(a['t']), float(b['t']), abs_tol=1e-9)
    return a['kind'] == 'cycle_mean'      # ed_lv_argmax never matches anything


def check_same_phase(target: dict | None, image: dict | None, *,
                     what: str = 'targets and conditioning images',
                     allow: bool = False) -> None:
    """Raise unless `target` and `image` describe the same moment."""
    if same_phase(target, image):
        return
    msg = (f'{what} are from different moments of the cardiac cycle:\n'
           f'  target: {describe(target)}\n'
           f'  image : {describe(image)}\n'
           'The model would be trained to map one moment onto another. Build '
           'both at the same phase (train_cardiac --phase-frame F and '
           'an image store of frame F), or pass '
           'allow_phase_mismatch=True to override deliberately. '
           'See gaussgen/generative_prior/cardiac/phase.py.')
    if allow:
        print('WARNING: ' + msg.replace('\n', '\n         '), flush=True)
        return
    raise ValueError(msg)
