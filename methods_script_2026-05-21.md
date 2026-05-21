# Methods Script Manifest

This file is a methods-oriented dump of the **preprocessing, harmonization, statistical, and ROI-analysis scripts** used to generate the actigraphy / psychiatry / MRI results in the current project workspace.

Scope rules used here:
- **Included:** preprocessing, cohort harmonization, feature derivation, PCA/clustering, transfer-analysis, ANOVA/logistic/regression, pooled MRI, ROI follow-up, and upstream MRI-feature generation scripts whose outputs were reused.
- **Omitted by request:** plotting-only scripts and figure-rendering scripts such as `generate_core_figures.py`, `plot_*.py`, and other pure layout/export utilities.
- **Interpretation:** this is a best-effort exhaustive manifest of the **analysis scripts** tied to the current results ecosystem, including direct final-paper scripts and upstream scripts that generated reused intermediate tables.

## A. Raw data download / ingestion / preprocessing

### 1. `download_ds006131_actigraphy.py`
- Role: downloads the raw ds006131 OpenNeuro actigraphy payload.
- Stage: raw data acquisition.
- Main dependency/output: local `ds006131` actigraphy source files used before Parquet conversion.

### 2. `download_ds006131_t1_dwi_metadata.py`
- Role: downloads the ds006131 BIDS MRI/metadata sidecars and participant tables.
- Stage: raw data acquisition.
- Main dependency/output: local `ds006131_T1_DWI_metadata\ds006131`.

### 3. `download_cbrain_freesurfer_outputs.py`
- Role: retrieves CBRAIN / FreeSurfer structural outputs for MRI cohorts.
- Stage: MRI derivative acquisition.
- Main dependency/output: local FreeSurfer tables/directories reused in pooled MRI analyses.

### 4. `run_fastsurfer_ds006131.py`
- Role: structural MRI processing helper for ds006131-derived cortical metrics.
- Stage: MRI derivative generation.
- Main dependency/output: ds006131 FreeSurfer/FastSurfer-style structural summaries.

### 5. `convert_ds006131_geneactiv_to_page_parquet.py`
- Role: converts ds006131 raw GeneActiv actigraphy into a fast subject-page Parquet layer.
- Stage: wearable preprocessing / caching.
- Main dependency/output: `ds006131_parquet\*.parquet` and manifest tables used throughout pooled analyses.

### 6. `clean_ds006131_subject_page_accstd.py`
- Role: cleans ds006131 subject-page actigraphy summaries and standard-deviation activity traces.
- Stage: wearable preprocessing.
- Main dependency/output: cleaned ds006131 actigraphy summary layer.

### 7. `clean_ds006131_subject_page_accstd_strict.py`
- Role: stricter cleaning/versioning pass for ds006131 actigraphy summaries.
- Stage: wearable preprocessing / QC.
- Main dependency/output: stricter ds006131 activity summaries for valid-wear screening.

### 8. `extract_nhanes_pax_summary.py`
- Role: extracts and organizes NHANES PAM summary data from raw NHANES accelerometry assets.
- Stage: NHANES preprocessing.
- Main dependency/output: NHANES summary files used to build merged subject tables and hourly/minute analyses.

### 9. `fetch_nhanes_metadata.py`
- Role: downloads / assembles NHANES metadata tables used for health-association merging.
- Stage: NHANES covariate acquisition.
- Main dependency/output: metadata layer merged into `nhanes_pam_merged_subject_table.csv`.

## B. Core cohort-level feature derivation

### 10. `analyze_group_metrics.py`
- Role: derives subject-level OBF actigraphy features from minute-level cohort CSVs and tests group separation across ADHD / clinical / control / depression / schizophrenia.
- Stage: OBF feature derivation + omnibus statistics.
- Main outputs:
  - `obf_metric_analysis\subject_metrics.csv`
  - `obf_metric_analysis\metric_test_results.csv`
  - `obf_metric_analysis\report.md`
- Importance: this is the backbone OBF feature table for the transfer and clinical-enrichment analyses.

### 11. `analyze_nhanes_actigraphy_associations.py`
- Role: builds the main NHANES merged actigraphy-health subject table and computes large-scale feature-health associations.
- Stage: NHANES feature derivation + health association screening.
- Main outputs:
  - `nhanes_actigraphy_associations\nhanes_pam_merged_subject_table.csv`
  - `nhanes_actigraphy_associations\association_results.csv`
- Importance: source table for Figure 1 derivation, health associations, and multiple downstream projections.

### 12. `analyze_shared10_obf_nhanes_crosswalk.py`
- Role: computes the shared 10-feature NHANES/OBF latent crosswalk, including NHANES IS and lag-24 autocorrelation from hourly PAXHR files.
- Stage: shared-feature harmonization + cross-dataset latent derivation.
- Main outputs:
  - `cross_dataset_results\hypothesis_nhanes_pca_loadings.csv`
  - cross-dataset phenotype/centroid/grid tables
- Importance: central script for the shared 10-feature latent space used in the final figure/manuscript logic.

### 13. `analyze_nhanes_circadian3_clustering.py`
- Role: performs NHANES clustering/PCA-style derivation on the compact circadian feature set and computes interdaily stability from hourly NHANES PAXHR data.
- Stage: NHANES latent derivation.
- Main outputs:
  - NHANES clustering result tables in `cross_dataset_results`
  - `nhanes_interdaily_stability_from_hourly.csv`
- Importance: direct precursor to the retained `k = 3` NHANES phenotype logic.

### 14. `learn_nhanes_phenotypes_and_apply_to_obf.py`
- Role: learns NHANES phenotypes and applies them to OBF using the fixed derivation space.
- Stage: phenotype transfer.
- Main outputs: transferred phenotype assignments and related OBF comparison tables.

### 15. `analyze_obf_circadian3_clustering.py`
- Role: performs the OBF-only latent decomposition on the corresponding circadian/shared-feature structure.
- Stage: OBF-only latent derivation.
- Main outputs: OBF clustering/PCA summary tables used in the clinical-dissociation branch of the project.

## C. NHANES -> OBF transfer / clinical mapping scripts

### 16. `analyze_nhanes_circadian3_two_phenotype_transfer_to_obf.py`
- Role: early two-phenotype NHANES-to-OBF transfer comparison.
- Stage: transfer-analysis branch.
- Main outputs: intermediate transfer tables used in early result development.

### 17. `analyze_nhanes_compact_clustering.py`
- Role: early compact-feature NHANES clustering variant.
- Stage: latent derivation sensitivity branch.
- Main outputs: intermediate clustering tables.

### 18. `analyze_nhanes_compact7_age_resid_k3.py`
- Role: age-residualized NHANES `k = 3` compact-feature clustering sensitivity analysis.
- Stage: sensitivity / robustness branch.
- Main outputs: intermediate age-residualized phenotype results.

### 19. `analyze_nhanes_compact7_transfer_to_obf.py`
- Role: transfers the compact7 NHANES latent solution to OBF.
- Stage: sensitivity transfer branch.
- Main outputs: intermediate OBF projection tables.

### 20. `analyze_nhanes_compact7_age_resid_k3_transfer_to_obf.py`
- Role: transfers the age-residualized compact7 solution to OBF.
- Stage: sensitivity transfer branch.
- Main outputs: age-residualized OBF transfer tables.

### 21. `analyze_nhanes_obf_depression_shared_features.py`
- Role: compares OBF depression-versus-control shared-feature contrasts against NHANES depression-positive associations.
- Stage: directed depression bridge analysis.
- Main outputs:
  - `nhanes_obf_depression_bridge\shared_feature_depression_bridge_results.csv`
  - `nhanes_obf_depression_bridge\report.md`

### 22. `compare_obf_nhanes_profiles.py`
- Role: compares OBF and NHANES profile-level feature structure.
- Stage: descriptive transfer support.
- Main outputs: descriptive profile-comparison summaries used during interpretation.

## D. NHANES / OBF transfer into MRI cohorts

### 23. `apply_nhanes_phenotypes_to_npj_ds_and_test_brain.py`
- Role: applies NHANES phenotype centroids to NPJ and ds006131 subjects and tests their brain associations.
- Stage: phenotype-to-MRI transfer.
- Main outputs:
  - projected phenotype assignments in NPJ/ds006131
  - merged brain-test tables in `cross_dataset_results`

### 24. `analyze_nhanes_compact7_full_transfer_brain.py`
- Role: transfers NHANES-derived compact-feature latent structure into NPJ/ds006131 and tests broad brain associations.
- Stage: latent transfer to MRI.
- Main outputs: intermediate global/brain association tables.

### 25. `compare_parquet_circadian_metrics_vs_global_brain.py`
- Role: compares ds006131/NPJ Parquet-derived circadian metrics against global brain measures.
- Stage: pooled wearable-to-global-brain modeling.
- Main outputs: global MRI association tables used in transfer comparisons.

### 26. `compare_core_shared_features_vs_global_brain_npj_ds.py`
- Role: tests the shared actigraphy features against pooled NPJ + ds006131 global MRI metrics.
- Stage: pooled global MRI screening.
- Main outputs:
  - merged NPJ/ds006131 global tables
  - feature-to-global-metric association summaries

### 27. `pooled_core_features_vs_roi_pial68.py`
- Role: pooled ROI-level testing of core/shared actigraphy features against 68 cortical parcels.
- Stage: parcelwise MRI follow-up.
- Main outputs:
  - `cross_dataset_results\pooled_core_features_vs_roi_pial68_merged.csv`
  - parcelwise statistics used for ROI follow-up logic

### 28. `pooled_ra_vs_roi_mean_curv_68.py`
- Role: focused ROI-level testing of relative amplitude against MeanCurv across 68 cortical parcels.
- Stage: targeted MRI follow-up / RA overlap context.
- Main outputs: RA-versus-ROI curvature result tables.

### 29. `validate_global_freesurfer_metrics_npj_vs_ds006131.py`
- Role: validates the comparability of global FreeSurfer metrics across NPJ and ds006131 before pooled modeling.
- Stage: MRI harmonization / QC.
- Main outputs:
  - `cross_dataset_results\global_freesurfer_metrics_npj_vs_ds006131_by_subject.csv`
  - `cross_dataset_results\global_freesurfer_metric_distribution_summary.csv`
  - `cross_dataset_results\global_freesurfer_metric_age_sex_models.csv`
  - `cross_dataset_results\global_freesurfer_validity_check_report.txt`
- Importance: key harmonization layer for pooled MRI analyses.

### 30. `analyze_shared_mri_acc_metrics_vs_anatomy.py`
- Role: joint actigraphy/MRI analysis across shared features and anatomical summaries.
- Stage: integrated pooled MRI analysis.
- Main outputs: cross-dataset wearable-to-anatomy tables used in synthesis.

### 31. `refine_integrated_hypotheses_roi_followup.py`
- Role: targeted follow-up script for refining the strongest ROI-level hypotheses after global screening.
- Stage: ROI refinement.
- Main outputs: targeted ROI follow-up tables / reports in `cross_dataset_results`.

## E. OBF-derived clinical-axis scripts

### 32. `analyze_obf_clinical_axis_transfer_to_brain.py`
- Role: fits supervised or PCA-derived OBF clinical axes, projects them into NPJ/ds006131, and tests global and ROI-level brain associations.
- Stage: OBF-derived axis transfer to MRI.
- Main outputs:
  - `cross_dataset_results\obf_clinical_axis_subject_scores.csv`
  - `cross_dataset_results\obf_clinical_axis_pca_loadings.csv`
  - `cross_dataset_results\obf_clinical_axis_supervised_weights.csv`
  - `cross_dataset_results\obf_clinical_axis_projected_features_npj_ds.csv`
  - `cross_dataset_results\obf_clinical_axis_projected_npj_ds_brain_merged.csv`
  - `cross_dataset_results\obf_clinical_axis_global_brain_results.csv`
  - `cross_dataset_results\obf_clinical_axis_joint_global_models.csv`
  - ROI-level GrayVol follow-up tables
- Importance: major script behind the clinically enriched OBF-axis versus anatomy branch.

### 33. `analyze_obf_dep_adhd_axes_vs_brain_and_nhanes.py`
- Role: derives depression-vs-control and ADHD-vs-control OBF axes, compares them against NHANES directions, and projects them into MRI cohorts.
- Stage: OBF clinical-separator axis analysis.
- Main outputs:
  - `cross_dataset_results\obf_dep_adhd_feature_contrasts.csv`
  - `cross_dataset_results\obf_dep_adhd_axis_weights.csv`
  - `cross_dataset_results\obf_dep_adhd_axes_projected_npj_ds_brain_merged.csv`
  - `cross_dataset_results\obf_dep_adhd_axes_global_brain_results.csv`
  - ROI-level follow-up tables

### 34. `analyze_obf_precuneus_like_phenotype.py`
- Role: OBF-focused secondary phenotype analysis centered on the precuneus-like/organization pattern.
- Stage: secondary OBF phenotype interpretation.
- Main outputs: intermediate clinical-interpretation result tables.

## F. NPJ-specific upstream scripts whose outputs were reused

These scripts are not the main current-paper transfer scripts, but they generated **source NPJ wearable/MRI tables** that were later reused in the pooled and comparative analyses.

### 35. `npj_dataset\scripts\core_analysis\quietest_hour_acc_defensible_metrics_vs_all_freesurfer.py`
- Role: derives quiet-hour accelerometry metrics and tests them against the full NPJ FreeSurfer table.
- Stage: upstream NPJ wearable-to-MRI derivation.
- Reused outputs: quiet-hour subject-level wearable metrics and NPJ MRI association tables.

### 36. `npj_dataset\scripts\core_analysis\most_active_hour_acc_defensible_metrics_vs_all_freesurfer.py`
- Role: active-hour control analysis for NPJ accelerometry features versus FreeSurfer.
- Stage: upstream NPJ control analysis.
- Reused outputs: active-hour control metrics/tables.

### 37. `npj_dataset\scripts\core_analysis\canonical_quiet_hour_10_inter_night_metrics_vs_all_freesurfer.py`
- Role: derives inter-night quiet-hour gravity/instability metrics and tests them against NPJ FreeSurfer outputs.
- Stage: upstream NPJ metric derivation.
- Reused outputs: subject-level quiet-hour instability metrics.

### 38. `npj_dataset\scripts\core_analysis\compute_ra_is_vs_all_freesurfer.py`
- Role: computes RA/IS and their associations with NPJ FreeSurfer measures.
- Stage: upstream circadian summary baseline analysis.
- Reused outputs: NPJ RA/IS comparison tables.

### 39. `npj_dataset\scripts\core_analysis\compare_quiet_vs_active_hybrid_pialcurv_dktvolthick.py`
- Role: compares NPJ wearable metrics across pial curvature, thickness, and gray-volume families.
- Stage: upstream morphometric-family comparison.
- Reused outputs: hybrid morphometric comparison summaries informing later pooled interpretation.

## G. Additional directly relevant but secondary statistical scripts

These scripts appear in the current workspace as result-generating statistical branches tied to the same cohorts and latent-space logic, even if they were not the sole backbone of the final figures.

### 40. `analyze_npj_precuneus_curvature_vs_acc_features.py`
- Role: NPJ ROI-focused testing of actigraphy features against precuneus/curvature targets.
- Stage: targeted NPJ ROI exploration.

### 41. `analyze_npj_precuneus_clinical_transfer_features.py`
- Role: NPJ transfer-focused testing of clinically relevant actigraphy features against curvature/ROI targets.
- Stage: targeted NPJ transfer exploration.

### 42. `analyze_npj_transferable_features_brainwide.py`
- Role: brainwide NPJ screen of transferable actigraphy features.
- Stage: broad NPJ structural follow-up.

### 43. `analyze_npj_depression_components_vs_global_metrics.py`
- Role: NPJ global-brain comparison for depression-related actigraphy components.
- Stage: component-to-global-brain secondary analysis.

### 44. `analyze_npj_depression_phenotype_vs_cortical_metrics.py`
- Role: NPJ cortical-metric testing of depression phenotypes.
- Stage: phenotype-to-cortex secondary analysis.

### 45. `analyze_npj_depression_score_continuous_vs_cortical_metrics.py`
- Role: continuous depression-score association testing against cortical metrics.
- Stage: secondary continuous-clinical analysis.

### 46. `analyze_npj_depression_score_pial68.py`
- Role: 68-parcel NPJ depression-score ROI analysis.
- Stage: secondary ROI analysis.

### 47. `analyze_npj_adhd_split_cortical_curv_thick_vol.py`
- Role: splits NPJ ADHD-related analyses across curvature, thickness, and volume families.
- Stage: secondary morphometric-family analysis.

### 48. `analyze_npj_adiposity_global_brain_from_actigraphy.py`
- Role: NPJ adiposity/global brain actigraphy follow-up.
- Stage: secondary phenotype-health-brain branch.

### 49. `analyze_npj_amygdala_qvc_control_hippocampus.py`
- Role: focused NPJ subcortical follow-up around quiet-value consistency and hippocampal/amygdala measures.
- Stage: secondary targeted follow-up.

### 50. `analyze_npj_quiet_consistency_grayvol_subcortical.py`
- Role: NPJ quiet-consistency gray-volume subcortical analysis.
- Stage: secondary subcortical branch.

### 51. `analyze_npj_quiet_consistency_grayvol_subcortical_control_brainvol.py`
- Role: same as above with brain-volume control.
- Stage: secondary covariate-controlled subcortical branch.

### 52. `analyze_npj_quiet_consistency_thickness_curvature_control_brainvol.py`
- Role: NPJ quiet-consistency testing against thickness/curvature with brain-volume controls.
- Stage: secondary controlled morphometric analysis.

### 53. `analyze_npj_quiet_value_consistency_vs_brain.py`
- Role: NPJ quiet-value consistency versus brain structure analysis.
- Stage: secondary wearable-feature branch.

## H. Notes on omitted scripts

The following script families were intentionally **not** included in the main body of this manifest because they are plotting-only or otherwise not part of the core statistical pipeline requested here:
- `generate_core_figures.py`
- all `plot_*.py` scripts
- figure-only manuscript/export utilities
- unrelated external datasets such as the Dryad insomnia branch and CAPTURE-24 branch

## I. Practical reading order

If you want the smallest subset that captures the current paper’s analysis logic, start here:

1. `download_ds006131_actigraphy.py`
2. `download_ds006131_t1_dwi_metadata.py`
3. `download_cbrain_freesurfer_outputs.py`
4. `convert_ds006131_geneactiv_to_page_parquet.py`
5. `extract_nhanes_pax_summary.py`
6. `fetch_nhanes_metadata.py`
7. `analyze_group_metrics.py`
8. `analyze_nhanes_actigraphy_associations.py`
9. `analyze_shared10_obf_nhanes_crosswalk.py`
10. `learn_nhanes_phenotypes_and_apply_to_obf.py`
11. `apply_nhanes_phenotypes_to_npj_ds_and_test_brain.py`
12. `compare_core_shared_features_vs_global_brain_npj_ds.py`
13. `pooled_core_features_vs_roi_pial68.py`
14. `pooled_ra_vs_roi_mean_curv_68.py`
15. `validate_global_freesurfer_metrics_npj_vs_ds006131.py`
16. `analyze_obf_clinical_axis_transfer_to_brain.py`
17. `analyze_obf_dep_adhd_axes_vs_brain_and_nhanes.py`

That reduced set captures the main NHANES derivation, OBF transfer, pooled MRI, ROI follow-up, and clinical-axis dissociation logic that fed the final figures and manuscript.
