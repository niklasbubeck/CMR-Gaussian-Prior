# Method: where each part of the paper lives in the code

The paper describes the method; this page maps it to the code.

| paper | code |
|---|---|
| Gaussian representation: N = 1,024 anisotropic Gaussians per subject, 10 parameters each (centre, Cholesky factor of the precision, intensity) | `gaussgen/gaussian_splatting_chol/implemented/field.py` |
| Additive and partition-of-unity weighting | `field.py`, `render.py` (`--render`) |
| Slice rendering and the slice-profile point-spread function | `gaussgen/gaussian_splatting_chol/implemented/plane_splat.py`, `train_splat.py`; analytic PSF covariance in `gaussgen/gaussian_splatting/model/psf.py` |
| Single-subject Gaussian fitting (targets and baseline) | `gaussgen/gaussian_splatting_chol/implemented/train.py`, `fit.py`; training set: `scripts/data/build_gaussian_dataset.py` |
| k-nearest Gaussians against slice splatting (appendix) | `scripts/benchmarks/bench_splat_vs_knn.py`, `bench_splat_vs_knn_figure.py` |
| Diffusion transformer, register tokens, adaptive layer normalisation | `gaussgen/generative_prior/model/dit.py`, `layers.py`, `tokens.py` |
| Slice conditioning: patch embedding, acquisition geometry, 3D RoPE | `gaussgen/generative_prior/model/conditioning.py`, `rope.py`; `gaussgen/generative_prior/cardiac/conditioning.py` |
| Flow matching, logit-normal times, Hungarian noise pairing | `gaussgen/generative_prior/flow/matching.py` (`--noise-coupling`) |
| Photometric supervision: gradient channels, rendering loss with weight α | `gaussgen/generative_prior/cardiac/slice_render.py`, `gaussgen/generative_prior/scripts/train_cardiac.py` (`--guidance photometric`, `--render-loss`) |
| Photometric guidance at sampling, semi-amortised refinement | `gaussgen/generative_prior/flow/guidance.py`; `scripts/eval/guidance_sweep_clean.py`, `posthoc_guided.py`, `posthoc_fit.py` |
| Training loop, EMA | `gaussgen/generative_prior/training/loop.py`, `ema.py` |
| Hold-out protocols and metrics | `cardiac_eval/holdout.py`, `evaluation.py`, `metrics.py`; `scripts/eval/heldout_world.py` |
| Variance and error decomposition, perception against distortion | `scripts/eval/variance_decomposition.py`, `scripts/analysis/paper_charts.py` |
| Implicit baselines: SIREN, meta-learned initialisation, cohort feature grid | `implicit_baselines/single_subject`, `metalearn`, `feat_grid_cohort` |
| Slice-densification baselines: DMCVR, CaLID | `gaussgen/dmcvr`, `gaussgen/calid`; `scripts/eval/dmcvr_heldout.py`, `calid_heldout.py` |
| Attention and feature analyses, downstream probes | `scripts/analysis/h2_representations.py`, `paper_attention.py`, `paper_attention_queries.py`, `h2_pca_render.py`, `h2_subject_features.py`, `h2_register_features.py`, `downstream_probes.py` |
| Independent against Hungarian pairing | `scripts/analysis/pairing_*.py`, `attention_tissue_null.py` |
| Ablation table | the rows of stage `1 methods` and `8 final` in `configs/experiment_runs.csv` |

In file and run names `h2` is the model with the photometric terms and `h2_ot` the same model with Hungarian noise
pairing, which is the model of the paper.
