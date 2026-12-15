"""
Code shared by the INR pipelines of this repository (metalearn/, single_subject/, feat_grid_cohort/): the data (SAX cines in
memory, subject selection, voxel sampling, the PSF forward model, rendering) and everything else that does not depend
on the model, so the baselines are trained, logged and evaluated the same way and their numbers are comparable. It
reads the preprocessed directory directly (nibabel); there is no dependency on the preprocessing code.

Use from a script in a pipeline folder (as metalearn/meta_train.py):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))     # the repository root
    from implicit_baselines.shared import coords, evaluation, files, psf, render, run, runtime, sampler, subjects, ...
    from implicit_baselines.shared.sax import SaxSet

Modules:
Moved to the repository's shared evaluation package cardiac_eval/ (shared with gaussgen; the names below stay
importable here as aliases of those modules): subjects.py (split lists, selection), sax.py (SaxSet, the evaluation
planes), psf.py (the slice profile and its Monte Carlo samples), files.py (run files), curves.py (learning curves),
volume.py (whole-subject montages / NIfTI); and the shared parts of evaluation.py
(the Evaluator), cohort.py (the cohort statistics), render.py (plane geometry) and runtime.py (str2bool).

  sampler.py      VoxelSampler: batches of subjects x random region voxels, with the network input computed on the fly
  coords.py       the network input: x, y / sampling radius, z / 100 mm, t = frame / T; time_features
  layers.py       the coordinate-MLP building blocks of every pipeline: architecture options (default SIREN), positional
                  encodings (without the raw inputs), activations, initialisation
  recipe.py       the locked-in SIREN recipe (single_subject, metalearn): omega 30, Adam + cosine, lr by compression
  per_subject.py  the per-subject fitting loop of single_subject/ (a Spec supplies the model)
  cohort.py       pooled FID / KID per checkpoint step from the INR checkpoints (+ cardiac_eval.cohort's statistics)
  optim.py        the optimiser: Adam, or Muon on the hidden weight matrices + Adam on the rest (--optimizer)
  sizing.py       the default width: --param-fraction of a typical subject's voxels (names the compr_<c> folder)
  render.py       the INR renderer: the network along a plane's pixels through the Monte Carlo PSF (the render callback
                  of cardiac_eval.evaluation; region pixels only, black elsewhere)
  runtime.py      hardware / precision / compilation arguments, autocast, learning-rate schedules, small parsers
  run.py          a training run: shared argument groups (paths, the checkpoint schedule in epochs or steps), the
                  results layout <out-root>/compr_<c>/<YY.MM.DD-HH.MM.SS.mmm>, start / resume, the checkpoint schedule
  metrics.py      the repository's shared metrics (cardiac_eval/metrics.py), under this package's names
  evaluation.py   the bookkeeping of a fine-tuning run (arguments, checkpoint selection, metric files and grids, the
                  --watch loop, its W&B run) + cardiac_eval.evaluation's Evaluator under the old names
  wandb_utils.py  Weights & Biases logging (never stops training; x axis epoch or step)

What stays in each baseline: its model (models.py), its optimisation step, its predict function for rendering
(volume_eval.py), its scripts, and its defaults (common.py: output root, precisions, compilation).
"""
