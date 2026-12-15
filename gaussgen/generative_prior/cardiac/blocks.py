"""
The switchable blocks of the cardiac adaptation.

Everything the cardiac version changes relative to the paper is one of four
choices, and each is selected by a single flag rather than by editing code.
The point is ablation: one block moves per run, so a result is attributable.

    --coord      cardiac | plucker | none
    --encoder    dinov2 | conv | patchify
    --channels   full | no-geometry | no-intensity | image-only
    --guidance   none | cfg | photometric | both

`describe()` renders the active configuration as a dict, which goes into the
run config so a wandb run states which blocks produced it.

Why `coord` is a choice and not a fix
-------------------------------------
Plucker coordinates encode a *line*, which is the right object for a
perspective camera and the wrong one for MR: a slice is a parallel-projection
sample of a plane integrating over a ~10 mm slab. The cardiac encoding gives
position (3), normal (3) and thickness (1) instead. Keeping Plucker selectable
makes that claim testable rather than asserted -- it is the paper's own choice,
and if it performs equally well the cardiac geometry is not earning its place.

Why `photometric` was previously unavailable
--------------------------------------------
It needs `grad_z R_Seen`, which the paper obtains from a 3DGS rasteriser.
`gsplat` is not installed, so both the gradient channels and the guided Euler
update were dead: `concat_render_grad=False`, `guidance=None`, and `cfg_scale`
stored but inert. `slice_render.SliceRenderer` supplies the same gradient from
the normalised-mixture evaluator already used to fit the primitives, so the
block is now selectable without a rasteriser.
"""

from __future__ import annotations

COORD = ('cardiac', 'plucker', 'none')
ENCODER = ('dinov2', 'conv', 'patchify')
CHANNELS = ('full', 'no-geometry', 'no-intensity', 'image-only')
GUIDANCE = ('none', 'cfg', 'photometric', 'both')

# Channels contributed by each coordinate encoding.
COORD_DIMS = {'cardiac': 7, 'plucker': 6, 'none': 0}


def add_arguments(p):
    """Attach the block flags to an ArgumentParser."""
    g = p.add_argument_group('blocks')
    g.add_argument('--coord', default='cardiac', choices=COORD,
                   help='geometry channels on the image tokens: cardiac = '
                        'position+normal+thickness (7); plucker = the paper (6)')
    g.add_argument('--encoder', default='patchify', choices=ENCODER,
                   help="image feature extractor. 'patchify' is the ViT stem "
                        '-- one linear map over raw patches, no pretraining, '
                        'and the geometry channels ride inside the patch '
                        'instead of being pooled on afterwards')
    g.add_argument('--patch-size', type=int, default=8,
                   help='patchify only: patch side in pixels. Token count per '
                        'slice is (image_size / patch_size)^2 and the image '
                        'tokens are already the majority of the DiT sequence, '
                        'so this is the dominant cost knob. 8 at '
                        '--image-size 128 reproduces the DINOv2 p14@224 token '
                        'count exactly, which keeps every measured batch size '
                        'valid and leaves the encoder as the only difference')
    g.add_argument('--patch-dim', type=int, default=768,
                   help='patchify only: width the linear map produces. 768 '
                        'matches the DINOv2 feature width, so the downstream '
                        'projection has the same shape in both arms')
    g.add_argument('--channels', default='full', choices=CHANNELS,
                   help='which extra channels join the DINOv2 features')
    g.add_argument('--guidance', default='none', choices=GUIDANCE,
                   help="'cfg' classifier-free; 'photometric' concatenates "
                        'grad R_Seen as extra input channels and steers the '
                        'Euler update; \'both\' applies each')
    g.add_argument('--cfg-scale', type=float, default=2.0)
    g.add_argument('--lambda-pg', type=float, default=0.0,
                   help='photometric guidance scale of the Euler step (sampling only; the gradient channels are '
                        'used regardless). Paper: 50, which degrades our samples ('
                        'at 50 h1 / e1 lose ~3 dB on the conditioning and held-out slices against 0); default 0')
    g.add_argument('--pg-max-points', type=int, default=20000,
                   help='pixels sampled per R_Seen evaluation; this runs at '
                        'every denoising step, so the full stack is wasteful')
    return p


def resolve(args) -> dict:
    """Block choices -> the flags the rest of the pipeline reads.

    Returns a dict with:
        coord, encoder, channels, guidance   the choices themselves
        use_geometry, use_intensity          which token channels are built
        coord_dim                            geometry channels contributed
        use_cfg, use_photometric             which guidance mechanisms are on
        concat_render_grad                   whether the denoiser takes 2C input
    """
    ch = args.channels
    coord = 'none' if ch == 'image-only' else args.coord
    use_geometry = ch not in ('no-geometry', 'image-only') and coord != 'none'
    # The patchify stem takes the intensity as its input rather than as an
    # extra channel beside the features, so there is nothing for the
    # no-intensity / image-only variants to switch off there.
    use_intensity = (ch not in ('no-intensity', 'image-only')
                     and args.encoder != 'patchify')

    g = args.guidance
    use_cfg = g in ('cfg', 'both')
    use_pg = g in ('photometric', 'both')

    return {
        'coord': coord, 'encoder': args.encoder, 'channels': ch, 'guidance': g,
        'use_geometry': use_geometry, 'use_intensity': use_intensity,
        'coord_dim': COORD_DIMS[coord] if use_geometry else 0,
        'use_cfg': use_cfg, 'use_photometric': use_pg,
        # The paper concatenates grad R_Seen during *training as well as*
        # inference, so this follows the photometric block rather than being
        # an independent switch.
        'concat_render_grad': use_pg,
        'patch_size': args.patch_size, 'patch_dim': args.patch_dim,
        'cfg_scale': args.cfg_scale if use_cfg else 1.0,
        'lambda_pg': args.lambda_pg if use_pg else 0.0,
    }


def describe(blocks: dict) -> dict:
    """A flat, loggable summary of the active configuration."""
    return {f'block/{k}': v for k, v in blocks.items()}


def summary_line(blocks: dict) -> str:
    return (f"blocks: coord={blocks['coord']} encoder={blocks['encoder']} "
            f"channels={blocks['channels']} guidance={blocks['guidance']}"
            + (f" (patch={blocks['patch_size']}, dim={blocks['patch_dim']})"
               if blocks['encoder'] == 'patchify' else '')
            + (f" (cfg={blocks['cfg_scale']}, lambda_pg={blocks['lambda_pg']})"
               if blocks['guidance'] != 'none' else ''))
