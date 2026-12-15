# Visualization Guidelines

## Purpose

This document defines the visual standard for all figures, plots, qualitative comparisons, and supplementary visualizations in this cardiac MR reconstruction project.

The goal is a **compact, scientific, paper-ready visual style** that is consistent across the main paper, appendix, and future experiments.

When modifying or creating visualizations, follow these guidelines unless a figure has an established style that should be preserved.

---

## 1. Overall visual style

Use a clean, restrained scientific style similar to figures in strong medical imaging and machine-learning papers.

Priorities, in order:

1. Scientific clarity and faithful representation of the data.
2. Consistency across figures.
3. Compact layouts with minimal wasted space.
4. Clear visual hierarchy.
5. A restrained, cohesive color palette.

Avoid decorative design elements. Figures should communicate results rather than look like dashboards or presentations.

### General principles

- Prefer simple, flat visual design.
- Use white or transparent backgrounds unless the existing figure has a justified alternative.
- Avoid unnecessary borders, shadows, gradients, rounded cards, and decorative elements.
- Avoid excessive gridlines.
- Do not use oversized titles inside figures.
- Use labels and annotations only when they help interpret the result.
- Keep figures visually dense but not cramped to the point of harming readability.

---

## 2. Color palette

### Primary palette: blue

Use blue as the primary accent color for method-related plots, highlights, and emphasis.

Preferred blue family:

- Primary blue: `#377EB8`
- Dark blue: `#1F4E79`
- Light blue: `#A6CEE3`
- Very light blue: `#DCEAF4`

These are starting points, not a reason to recolor existing figures unnecessarily. If the project already uses a consistent blue, inspect and reuse that exact color.

### Neutral colors

Use neutral colors for secondary information:

- Black or near-black for axes.
- Dark gray for secondary curves or annotations.
- Light gray for reference distributions, baselines, or background elements.

Do not introduce many competing accent colors. A figure should generally use one primary accent and a small number of neutral colors.

### Text colors

Use two text colors in every figure:

- **Panel headers** (the panel letter and its title, e.g. `(a) SPARSE CMR`): black, `#000000`.
- **All other text**: dark gray, `#4D4D4D`. This covers subheaders, labels, legends, axis titles, tick labels, annotations, and formulas.

Do not color text to match an accent or a data series. There are two exceptions:

- Text on a dark fill uses a light color so that it stays readable (e.g. white on the navy Transformer box of Figure 1).
- A label whose color identifies the element it names keeps that color (e.g. the SAX, 2CH, 3CH, and 4CH labels on the plane outlines of Figure 1).

A small arrow that belongs to a label (e.g. the "better" arrows on the axes of Figure 1c) takes the label's color.

Reference implementation: `HEAD` and `SUB` in `assets/figure1/build.py`.

### Method and baseline colors

Maintain a consistent method-to-color mapping across all figures.

- **Ours:** primary blue.
- **Reference / target:** neutral gray or black, depending on the visualization.
- **Baseline methods:** muted, distinguishable colors or grayscale, following the existing project convention.
- **Ablations:** use related shades of blue or neutral colors when the comparison is within one method family.

Do not assign a new color to the same method in a different figure.

If a method has already been assigned a color in existing figures, preserve it.

### Important: preserve existing grayscale and error maps

The grayscale appearance of the cardiac MR images is already established and must remain unchanged.

- Do not tint grayscale images blue.
- Do not change their grayscale colormap, intensity mapping, windowing, or contrast merely to match the accent palette.
- Do not apply a new colormap to existing error maps.
- Preserve the current error-map colors exactly, including their colormap, normalization, and interpretation.
- When editing an existing visualization, inspect the current implementation and reproduce its grayscale and error-map settings.

The blue palette applies to **plots and graphical accents**, not to the underlying medical image visualization.

---

## 3. Layout and whitespace

Use a **tight, compact layout** throughout the project.

Whitespace should be minimized while preserving readability.

### Figure-level spacing

- Minimize outer margins.
- Minimize gaps between panels.
- Keep panel spacing consistent.
- Avoid large empty areas around images or plots.
- Align panel edges precisely.
- Use tight bounding boxes when exporting.
- Remove unnecessary padding introduced by plotting libraries.

For Matplotlib, prefer `constrained_layout`, carefully configured `GridSpec`, or `tight_layout` when appropriate. Inspect the exported figure because automatic layout tools can sometimes introduce excessive spacing.

### Image panels

For image comparison figures:

- Place related images directly next to one another.
- Use consistent image dimensions.
- Align image boundaries.
- Keep labels close to their panels.
- Avoid large gaps between rows or columns.
- Use compact row and column labels.
- Place colorbars close to the images they describe.

Do not add whitespace simply to make a figure look more spacious.

### Multi-panel figures

Use compact panel arrangements such as:

- 2 × N grids for qualitative comparisons.
- N × 1 layouts for sequential slice comparisons.
- Small multiples for parameter or sampling sweeps.
- Shared axes and legends when they reduce clutter.

Prefer one well-organized figure over several unnecessarily separated figures.

---

## 4. Typography

Use a consistent paper-oriented typography system.

### Fonts

- Prefer a clean sans-serif font for plots.
- Use the existing paper font configuration if one is already established.
- Keep font sizes consistent across all figures.
- Ensure labels remain readable at the final paper-column width.

### Relative hierarchy

Use a restrained hierarchy:

- Panel labels: compact and clearly visible.
- Axis labels: readable but not oversized.
- Tick labels: slightly smaller than axis labels.
- Legends and annotations: compact.
- Figure titles: generally omit them if the paper caption already provides the title.

Avoid large plot titles that consume space or compete with the data.

### Panel labels

Use consistent panel labels:

`(a)`, `(b)`, `(c)`, ...

Place them in the same relative position across figures, preferably near the upper-left corner of each panel.

Do not vary panel-label font, weight, or placement arbitrarily.

---

## 5. Plot conventions

### Axes

- Use thin, unobtrusive axis lines.
- Use compact tick labels.
- Avoid unnecessary top and right spines unless the existing style requires them.
- Use consistent axis limits when comparing methods or experiments.
- Label units explicitly where applicable.

For quantitative comparisons, ensure the axis scale does not exaggerate small differences.

### Gridlines

- Use gridlines sparingly.
- Prefer subtle horizontal gridlines for plots where they improve value reading.
- Avoid heavy grids and full-background grids.
- Do not use gridlines on image panels.

### Legends

- Keep legends compact.
- Remove unnecessary legend frames.
- Use consistent method ordering.
- Place legends where they do not obscure data.
- Prefer a shared legend for multi-panel figures when possible.

Do not repeat the same legend in every panel unless each panel must stand alone.

### Line plots

- Use moderate line widths.
- Use markers only when they help distinguish discrete measurements.
- Avoid excessively large markers.
- Use the same color and line style for a method across related plots.
- For uncertainty bands, use a subtle transparent fill around the corresponding curve.

### Bar plots

- Prefer compact bars with clear labels.
- Avoid unnecessary 3D effects or decorative outlines.
- Use consistent bar widths and spacing.
- Use blue to highlight the proposed method, not every bar.

For small differences, consider a dot plot or line plot instead of a large bar chart.

---

## 6. Cardiac MR image visualizations

These figures are central to the paper and must prioritize anatomical readability.

### Grayscale images

- Preserve the project's existing grayscale convention.
- Use the same intensity windowing across comparable panels.
- Do not independently rescale images in a way that makes methods appear artificially similar or different.
- If per-image normalization is necessary for a specific analysis, state it clearly and apply it consistently.
- Keep image aspect ratios and spatial orientation correct.
- Do not interpolate images differently across methods unless required by the evaluation protocol.

### SAX comparisons

For short-axis comparisons:

- Keep the same slice ordering across methods.
- Use consistent slice selection and spacing.
- Align corresponding slices horizontally or vertically.
- Clearly distinguish observed, held-out, and reconstructed slices.
- Do not imply that a reconstructed slice is an acquired reference.

When showing sparse conditioning, make the acquired slice locations visually identifiable without overwhelming the image.

### LAX comparisons

For long-axis comparisons:

- Preserve the existing grayscale and error-map appearance.
- Use consistent anatomical orientation.
- Keep corresponding views aligned.
- Label the view or plane clearly when it is not obvious.
- Avoid implying that LAX measurements provide dense volumetric ground truth.

Use wording such as **independently acquired LAX measurements** or **cross-view consistency**, rather than claiming complete anatomical ground truth.

### Error maps

Error maps are already established in the project.

- Preserve their current colormap.
- Preserve their current normalization and range.
- Preserve the current relationship between color and error magnitude.
- Use the same error-map settings across comparable figures.
- Keep error maps spatially aligned with the corresponding image.

Do not change error-map colors to match the blue plotting palette.

If a colorbar is needed, use the existing convention and label the quantity and units appropriately.

### Image comparison grids

For method comparisons, use a consistent ordering:

1. Acquired reference or target, when appropriate.
2. Input / conditioning.
3. Baseline reconstruction.
4. Proposed reconstruction.
5. Error maps, if included.

Adapt the order when the figure's scientific purpose requires it, but maintain consistency across the paper.

Do not use a reference label that suggests unavailable slices are ground truth.

---

## 7. Figure-specific guidance for this paper

### 7.1 Reconstruction quality

For SAX and LAX qualitative results:

- Use compact image grids.
- Keep method ordering fixed.
- Use consistent slice positions and orientations.
- Preserve grayscale and error-map conventions.
- Use minimal labels and a shared legend where possible.
- Avoid excessive explanatory text inside the figure.

The figure should allow readers to compare anatomical structure directly.

### 7.2 Sparse-conditioning experiments

For experiments varying the number of conditioning SAX slices:

- Use a consistent ordering from fewer to more observed slices.
- Keep the image scale fixed across conditions.
- Clearly identify the number of conditioning slices.
- Use the same method color and image conventions throughout.
- Avoid changing contrast between conditions.

If plotting a quantitative trend, use a compact line plot with the number of observed slices on the x-axis.

### 7.3 Sampling variability

For visualizations of different generated samples:

- Keep the same subject, input slices, orientation, and intensity scale.
- Show samples in a compact grid.
- Avoid implying that sample variation is calibrated uncertainty.
- Distinguish variability in the Gaussian representation from variability in rendered image intensity when relevant.

Use neutral labels such as `Sample 1`, `Sample 2`, etc. Do not rank samples unless the ranking is based on a defined metric.

### 7.4 Ablations

For ablation figures:

- Use consistent method ordering.
- Highlight the full model in blue.
- Use muted colors or grayscale for ablated variants.
- Keep axes and scales identical across comparable panels.
- Include only completed and verified experiments.
- Do not visually exaggerate small metric differences.

If a component does not improve the reported metric, show the result honestly. The design must not imply that every component is beneficial.

### 7.5 Runtime and computational comparisons

For runtime plots:

- Use a compact axis layout.
- State the hardware and measurement protocol in the caption or accompanying text.
- Distinguish inference time from optimization or fitting time.
- Do not compare timings measured on different hardware without clearly indicating the difference.
- Use logarithmic scales only when they materially improve interpretation.

Highlight the proposed method in blue, while keeping baseline methods visually subdued.

### 7.6 Scaling and model-size experiments

For model size, primitive count, or sampling-step experiments:

- Use compact line or dot plots.
- Keep the same color mapping across related experiments.
- Use consistent axes when comparing configurations.
- Clearly distinguish model parameters, Gaussian primitive count, and sampling steps.
- Avoid adding decorative annotations that do not support the result.

---

## 8. Scientific integrity

Visual consistency must never override faithful data presentation.

- Do not crop away relevant anatomy or error regions.
- Do not change intensity ranges to make a result look better.
- Do not smooth, sharpen, or selectively enhance reconstructions for presentation.
- Do not alter error maps independently of the underlying error values.
- Do not use different interpolation settings to favor one method.
- Do not hide failed or ambiguous cases without explaining the selection.
- Do not use visual emphasis to imply statistical significance.
- Do not label an acquired image as ground truth for unobserved anatomy.

For quantitative plots, use the actual measured values and clearly state the metric and evaluation protocol.

---

## 9. Export and reproducibility

All figures should be suitable for direct inclusion in a scientific paper.

### Preferred formats

- PDF or SVG for vector plots and diagrams.
- PNG for raster image panels and medical image comparisons.
- Use high-resolution raster exports when required by the submission format.

### Export settings

- Use tight bounding boxes.
- Avoid clipping labels, tick marks, or colorbars.
- Keep the background consistent.
- Ensure the final figure remains readable at its intended paper width.
- Use consistent dimensions for figures with similar roles.
- Prefer reproducible plotting code over manual post-processing.

Do not rely on manual edits that cannot be reproduced from the source code.

---

## 10. Workflow for Claude

Before creating or modifying a visualization:

1. Inspect the existing figure, plotting code, and relevant saved outputs.
2. Identify the current grayscale convention and error-map settings.
3. Identify existing method colors and reuse them.
4. Determine the intended final paper size and panel arrangement.
5. Apply the compact layout and blue accent palette.
6. Check that the visualization is scientifically faithful.
7. Export and inspect the final figure at paper scale.

When modifying an existing figure, make the **smallest changes necessary** to bring it into the project standard.

Do not redesign an established grayscale or error-map visualization unless explicitly requested.

When creating a new figure, follow the conventions above and use the closest existing figure as a reference.

---

## Final design principle

**Compact, consistent, and scientifically faithful.**

Use blue for restrained emphasis, preserve the existing grayscale images and error maps, minimize unnecessary whitespace, and make every panel earn its space.

The figures should look like they belong to one coherent cardiac MR reconstruction paper—not like a collection of independently styled experiments.
