# Actigraphy Transfer Analysis Scripts

This repository is a public code dump of the analysis scripts used in the `C:\shared\acc` workspace for wearable actigraphy, psychiatry, and MRI transfer-analysis projects.

## Contents

- `*.py` scripts copied from the workspace, preserving their relative paths
- `methods_script_2026-05-21.md`
  - manifest of analysis scripts used in the project
- `analysis_recipe_and_dataset_manifest_2026-05-21.md`
  - repo-level dataset, preprocessing, feature, modeling, and figure-provenance audit

## Scope

This export is intended as a methods/code companion rather than a polished package.

- Raw data are **not** included.
- Result tables, intermediate caches, and manuscript figures are **not** included.
- Many scripts retain local absolute paths from the original workstation.
- Some scripts are exploratory or upstream sensitivity analyses; they are included because they were part of the working analysis tree.

## Main themes covered by the scripts

- NHANES actigraphy feature extraction and health association analyses
- OBF psychiatric actigraphy preprocessing and cohort comparisons
- NHANES-to-OBF latent projection and phenotype transfer
- NPJ and ds006131 wearable-to-MRI integration
- pooled global and ROI-level MRI analyses
- manuscript/figure support utilities

## Notes

- The repository preserves the original script tree as closely as possible.
- No guarantee is made that every script can be run out of the box without recreating the original directory layout and dataset access.
- The two manifest files are the best starting point for understanding which scripts mattered most and how the final analysis recipe was assembled.

