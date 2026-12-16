# Project 1.28 implementation brief

## Objective

Identify the most likely on-axis FluCam image in an imaging-session sweep for a crystalline sample with a known target zone axis. The supplied AlGaAs/GaAs sample has a [110] acquisition reference at (−3.08°, +2.88°).

## Workflow

1. Gather several FluCam TIFFs from the same sample area and imaging setup. Preserve the original intensities and filenames. The known ZIP contains 18 distinct FluCam TIFFs at 14 settings, three HAADF TIFFs, and one JPEG. Use the 18 FluCam TIFFs for ranking.
2. Locate the bright disk and mask unusable pixels. Remove the scale-bar footer from the analysis area. Exclude the saturated core and any detected circular cutoff from the contrast measurement.
3. Propose band segments and require a near-center crossing of three separated proposals. Rank eligible frames by the fraction of fine angular power in odd harmonics. Report short trace support and abstention reasons with overlays.
4. Review the shortlist and compare it with acquisition confirmation when available. Store that reference separately by image fingerprint. Show recorded α and β in degrees using the acquisition scale of 100 counts per degree.

## Verification

Keep all distinct FluCam views in the report, including repeats at the same recorded setting. Treat cutoff behavior and extrapolated crossings as limits on confidence. The current workflow runs locally on TIFFs and produces a review page, CSV, JSON, and PNG overlays. The [notebook](on_axis_alignment.ipynb) reproduces the review and documents the evidence from the supplied images and the procedure for testing a fresh sweep.
