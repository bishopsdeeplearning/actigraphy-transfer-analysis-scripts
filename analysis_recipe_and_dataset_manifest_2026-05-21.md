# Analysis Recipe and Dataset Manifest

Date: 2026-05-21  
Workspace: `C:\shared\acc`  
Purpose: repo-level audit file describing the **data assets, subject availability, preprocessing, feature extraction, latent-model implementation, projection logic, MRI pipeline, statistics, and figure provenance** behind the current actigraphy / psychiatry / MRI transfer-analysis paper.

This file complements:
- [methods_script_2026-05-21.md](C:\shared\acc\methods_script_2026-05-21.md): script manifest
- [transferable_human_rest_activity_components_dissociate_clinical_state_from_cortical_geometry_methods_revised_2026-05-11.md](C:\shared\acc\transferable_human_rest_activity_components_dissociate_clinical_state_from_cortical_geometry_methods_revised_2026-05-11.md): manuscript-level Methods
- [figure_results_dump_final_figures_2026-05-07.md](C:\shared\acc\figure_results_dump_final_figures_2026-05-07.md): figure-level quantitative dump

Scope notes:
- This is a **best-effort extraction from the local repo and local dataset manuscripts/assets**.
- It reports what could be verified directly from local code, tables, manifests, READMEs, and manuscript drafts.
- When a detail could not be fully verified from the local repo, it is marked `[VERIFY]`.

---

## 1. Dataset manifest

### 1.1 Datasets used in the current paper

#### NHANES actigraphy derivation cohort
- Full dataset: `National Health and Nutrition Examination Survey (NHANES) 2011-2014`
- Local merged table used in current paper:
  - [nhanes_pam_merged_subject_table.csv](C:\shared\acc\nhanes_actigraphy_associations\nhanes_pam_merged_subject_table.csv)
- Raw/local source layers referenced by current code:
  - `PAXMIN_G`, `PAXMIN_H`
  - `PAXHR_G`, `PAXHR_H`
  - extracted parquet mirrors under:
    - `C:\shared\acc\nhanes_pax_extracted`
    - `C:\shared\acc\nhanes_pax_summary`
- Local role in paper:
  - derivation cohort for shared actigraphy features
  - derivation cohort for NH-PC1/2/3
  - derivation cohort for practical phenotype solution
  - within-cohort health-association analyses
- Current analysis-ready subject count:
  - `n = 14,664` in the main merged subject table
- Available modalities in current merged table:
  - actigraphy-derived shared features
  - demographics
  - health variables and binary outcomes
  - no MRI
  - no psychiatric diagnostic grouping comparable to OBF

#### OBF psychiatric actigraphy cohort
- Full dataset: `OBF-Psychiatric, a motor activity dataset of patients diagnosed with major depression, schizophrenia, and ADHD`
- Local dataset root:
  - `C:\shared\acc\OBF-Psychiatric Dataset\OBF-Psychiatric Dataset`
- Local role in paper:
  - external clinical actigraphy transfer cohort
  - source of direct OBF-only PCA and clinical enrichment analyses
- Current subject counts from cohort info files:
  - control `n = 32`
  - ADHD `n = 45`
  - mixed clinical `n = 40`
  - depression `n = 23`
  - schizophrenia `n = 22`
  - total `n = 162`
- Available modalities in current repo:
  - minute-level activity time series
  - diagnosis/group labels
  - age bin
  - gender
  - days worn
  - additional clinical fields in some subcohorts
  - no MRI in current project usage

#### NPJ actigraphy + MRI cohort
- Full dataset/manuscript anchor in repo:
  - [updated_manuscript.md](C:\shared\acc\npj_dataset\submission_outputs\updated_manuscript.md)
- Local dataset roots:
  - `C:\shared\acc\npj_dataset`
  - raw project mirror: `C:\shared\smartwatch_data`
- Local role in paper:
  - primary MRI cohort for projected NHANES and OBF-derived anatomical embedding analyses
  - target for ROI follow-up of `NH-PC1 -> MeanCurv`
- Subject counts visible in local repo:
  - `52` smartwatch subjects in raw/parquet mirrors
  - `50` subjects in exported FreeSurfer global/numeric tables
  - current pooled MRI table includes `npj = 50`
- Available modalities in current repo:
  - raw watch parquet data
  - derived wearable curves/features
  - structural MRI exports
  - parcel/global FreeSurfer tables
  - age and sex
  - no OBF-style diagnosis grouping used in this paper

#### OpenNeuro ds006131 MRI + actigraphy cohort
- Dataset name from local BIDS metadata:
  - `PAFIN: PennLINC AFfective INstability`
- Local dataset roots:
  - `C:\shared\acc\ds006131_T1_DWI_metadata\ds006131`
  - actigraphy cache: `C:\shared\acc\ds006131_parquet`
  - FreeSurfer outputs: `C:\shared\acc\ds006131_T1_DWI_metadata\freesurfer_cbrain`
- Accession/identifier:
  - OpenNeuro `ds006131`
  - dataset DOI in local metadata: `10.18112/openneuro.ds006131.v2.0.1`
- Local role in paper:
  - second MRI cohort in pooled MRI analyses
- Subject counts visible in local repo:
  - participants file: `51`
  - actigraphy parquet manifest: `49`
  - pooled MRI table currently includes `ds006131 = 40`
- Available modalities in current repo:
  - structural MRI
  - DWI
  - raw actigraphy `.bin`
  - GGIR derivatives
  - age/sex and phenotype questionnaires
  - no diagnosis variable used in current pooled MRI table

---

## 2. Sample counts before/after exclusions and data availability

### 2.1 NHANES
- Main merged subject table:
  - `n = 14,664`
- Nonmissing `n_valid_days`:
  - `14,664`
- Observed `n_valid_days` range in merged table:
  - min `1`
  - max `9`
- Observed `mean_valid_minutes` range in merged table:
  - min `611`
  - max `1440`
- Main current-paper uses:
  - NHANES PCA / phenotype derivation:
    - `n = 14,664`
  - Figure 1K common complete-case binary-outcome subset:
    - `n = 8,672`

### 2.2 OBF
- Total local cohort count from `*-info.csv` files:
  - `n = 162`
- Current paper uses:
  - phenotype transfer and projected NH-PC analyses:
    - `n = 162` complete cases after dropping missing shared features in current feature table
  - OBF-only PCA and ANOVA:
    - generated from [subject_metrics.csv](C:\shared\acc\obf_metric_analysis\subject_metrics.csv)
- Days worn in cohort metadata:
  - mean approximately `9.67`
  - min approximately `2.2`
  - max `20`

### 2.3 NPJ
- Raw smartwatch universe:
  - `52`
- Exported analysis-ready FreeSurfer tables:
  - `50`
- Current pooled MRI table:
  - `50`
- Interpretation:
  - main MRI analyses use the `50` complete wearable + structural overlap subjects, consistent with the local NPJ manuscript.

### 2.4 ds006131
- Participants file:
  - `51`
- Converted actigraphy parquet manifest:
  - `49`
- Local asset audit:
  - `42` actigraphy subjects have `>= 10` valid wear days
- Current pooled MRI table:
  - `40`
- Interpretation:
  - the final pooled MRI analyses use a stricter complete-case overlap of actigraphy + MRI + covariates.
  - exact exclusion flow from `51 -> 49 -> 42 -> 40` should be treated as repo-supported but not fully formalized in a single manuscript-ready CONSORT-style table.

### 2.5 Modality coverage by dataset

| Dataset | Actigraphy | MRI | Diagnosis/grouping | Health covariates | Age/sex |
|---|---|---|---|---|---|
| NHANES | Yes | No | No OBF-style diagnosis | Yes | Yes |
| OBF | Yes | No | Yes | Limited cohort-specific clinical fields | Yes |
| NPJ | Yes | Yes | No OBF-style grouping used here | Limited | Yes |
| ds006131 | Yes | Yes | No diagnostic grouping used here | Phenotype/questionnaire files available locally, not central in current paper | Yes |

---

## 3. File sources / accession IDs / key local tables

### 3.1 Current paper source-of-truth tables

#### NHANES
- [nhanes_pam_merged_subject_table.csv](C:\shared\acc\nhanes_actigraphy_associations\nhanes_pam_merged_subject_table.csv)
- [shared10_nhanes_is_lag24.csv](C:\shared\acc\cross_dataset_results\shared10_nhanes_is_lag24.csv)
- [nhanes_obf_nhanes_subject_phenotypes.csv](C:\shared\acc\cross_dataset_results\nhanes_obf_nhanes_subject_phenotypes.csv)

#### OBF
- [subject_metrics.csv](C:\shared\acc\obf_metric_analysis\subject_metrics.csv)
- OBF raw minute files under:
  - `C:\shared\acc\OBF-Psychiatric Dataset\OBF-Psychiatric Dataset\*.csv`
- OBF cohort metadata:
  - `control-info.csv`
  - `adhd-info.csv`
  - `clinical-info.csv`
  - `depression-info.csv`
  - `schizophrenia-info.csv`

#### MRI pooled table
- [shared_mri_acc_metrics_subject_table.csv](C:\shared\acc\cross_dataset_results\shared_mri_acc_metrics_subject_table.csv)
- Current columns:
  - `dataset, subject, lh_GrayVol, rh_GrayVol, global_GrayVol, BrainSegVol, gray_fraction, lh_ThickAvg, rh_ThickAvg, global_ThickAvg, lh_MeanCurv, rh_MeanCurv, global_MeanCurv, age, male, iran, subject_dir, sex, relative_amplitude, l5_mean, daytime_mean, active_hour_value, nighttime_mean, day_night_ratio, interdaily_stability, lag24_autocorr, quietest_hour_value, hourly_entropy`

#### ROI follow-up
- [obf_clinical_axis_roi_grayvol_merged.csv](C:\shared\acc\cross_dataset_results\obf_clinical_axis_roi_grayvol_merged.csv)

### 3.2 Dataset identifiers / local manuscripts
- NHANES 2011-2012:
  - `PAXMIN_G`, `PAXHR_G`
- NHANES 2013-2014:
  - `PAXMIN_H`, `PAXHR_H`
- OBF:
  - local dataset README cites the OBF-Psychiatric Scientific Data descriptor
- NPJ:
  - local study manuscript anchor:
    - [updated_manuscript.md](C:\shared\acc\npj_dataset\submission_outputs\updated_manuscript.md)
- ds006131:
  - OpenNeuro `ds006131`
  - DOI `10.18112/openneuro.ds006131.v2.0.1`

---

## 4. Raw actigraphy input formats and resampling

### 4.1 NHANES
- Raw/local source used for raw-profile reconstruction:
  - minute-level PAM files (`PAXMIN_G/H`)
- Additional source for IS and lag-24 AC:
  - hourly PAM files (`PAXHR_G/H`)
- In local code/manuscript:
  - quarter-hour curves were reconstructed from minute-level activity
  - hourly shared features were derived from hourly or hourly-aggregated profiles
- Input field for Figure 1A raw profile:
  - `PAXMTSM`
- Notes:
  - current repo relies on local parquet/XPT mirrors rather than redownloading in the active figure script.

### 4.2 OBF
- Raw input format:
  - one CSV per participant
  - columns include `timestamp`, `date`, `activity`
- Effective epoch:
  - one-minute activity values in the released files
- Current feature derivation:
  - minute data -> hourly summaries / daily summaries -> subject-level metrics
- Quarter-hour group curves:
  - built from local aggregate output [obf_group_15min_profiles.csv](C:\shared\acc\cross_dataset_results\obf_group_15min_profiles.csv)

### 4.3 NPJ
- Raw input format:
  - one parquet per participant, e.g. `s1_raw_watch.parquet`
- Available raw channels:
  - `acc_x`, `acc_y`, `acc_z`
  - `grav_x`, `grav_y`, `grav_z`
  - plus other watch channels
- Nominal sample rate from local manuscript:
  - approximately `10 Hz`
- Current paper’s shared-feature branch:
  - raw samples were summarized into 15-minute curves and hourly profile metrics before integration with MRI tables

### 4.4 ds006131
- Raw input format:
  - `GENEActiv .bin`
- Local cached analysis layer:
  - one subject-page parquet per subject under `ds006131_parquet`
- Cached columns include:
  - `timestamp_local`
  - `local_date`
  - `clock_hour`
  - `clock_minute`
  - `bin15`
  - `page_index`
  - `n_samples`
  - `std_x, std_y, std_z`
  - `mean_acc_xyz_std`
  - `mean_enmo_mg`
  - merged GGIR day-level fields
- Current paper’s shared-feature branch:
  - page-level summaries -> 15-minute / hourly curves -> shared features -> pooled MRI table

---

## 5. Wear-time, missing-data handling, valid-day rules, and exclusions

### 5.1 NHANES
- Current merged subject table includes:
  - `n_valid_days`
  - `mean_valid_minutes`
- Observed values suggest no additional hard cutoff was reimposed in the final merged derivation script beyond the existing local table.
- `[VERIFY: exact original NHANES nonwear and valid-day logic carried into the local merged table; the final paper used the merged table as provided.]`

### 5.2 OBF
- In [analyze_group_metrics.py](C:\shared\acc\analyze_group_metrics.py):
  - day-level summaries are marked valid when `minute_count >= 720`
- Subject-level metric aggregation uses NaN-aware means across valid days/hours.
- Missing activity values in released minute files are treated as `NA` by pandas and then handled by NaN-aware aggregation.

### 5.3 ds006131
- Hard threshold visible in active transfer/MRI scripts:
  - `MIN_DS_VALID_DAYS = 10`
- Used in:
  - [apply_nhanes_phenotypes_to_npj_ds_and_test_brain.py](C:\shared\acc\apply_nhanes_phenotypes_to_npj_ds_and_test_brain.py)
  - [analyze_obf_clinical_axis_transfer_to_brain.py](C:\shared\acc\analyze_obf_clinical_axis_transfer_to_brain.py)
- Local manifest evidence:
  - `49` parquet subjects
  - `42` with `>= 10` valid wear days
  - final pooled MRI table retains `40`

### 5.4 NPJ
- No comparable wear-day threshold constant was exposed in the final pooled table itself.
- Current paper effectively used the available derived feature table for the `50` subjects with structural overlap.
- `[VERIFY: exact chunk/day-level wearable QC thresholds in the raw NPJ derivation scripts if needed for a methods appendix.]`

### 5.5 NaNs, zeros, and outliers
- Across scripts, missingness is handled primarily through:
  - `dropna(subset=...)`
  - NaN-aware `mean`, `std`, `corr`
  - complete-case modeling
- In feature computations:
  - `day_night_ratio` denominator uses `+ 1e-9`
  - entropy uses `+ 1e-12`
- NHANES exploratory clustering branches include winsorization in some older scripts, but the **current final figure-generation PCA path** does not apply winsorization before PCA.

---

## 6. Shared feature definitions and extraction details

### 6.1 Shared 10-feature panel used for PCA / transfer

The active final script [generate_core_figures.py](C:\shared\acc\generate_core_figures.py) defines:

- `relative_amplitude`
- `interdaily_stability`
- `lag24_autocorr`
- `l5_mean`
- `nighttime_mean`
- `daytime_mean`
- `active_hour_value`
- `day_night_ratio`
- `hourly_entropy`
- `quietest_hour_value`

### 6.2 Operational definitions

Let:
- `a(h)` = mean activity in clock hour `h`, `h = 0, ..., 23`
- `x_t` = the ordered hourly time series across days for a subject

Then the current repo uses:

- `Quiet hr = min_h a(h)`
- `Active hr = max_h a(h)`
- `Day = mean[a(h)] over hours 8 <= h < 20`
- `Night = mean[a(h)] over hours h >= 22 or h < 6`
- `D/N ratio = Day / (Night + 1e-9)`
- `L5 = minimum circular rolling 5-hour mean`
- `M10 = maximum circular rolling 10-hour mean`
- `RA = (M10 - L5) / (M10 + L5)`
- `Entropy = -sum_h p(h) log(p(h) + 1e-12) / log(24)`, where `p(h) = a(h) / sum_h a(h)`
- `24h AC = Pearson correlation between x_t and x_{t+24}`
- `IS = [p * sum_h (mu_h - xbar)^2] / [24 * sum_t (x_t - xbar)^2]`

### 6.3 Circular rolling windows
- `L5` and `M10` use circular rolling windows over the 24-hour profile.
- In the final figure script, when quarter-hour profiles are used for profile-derived RA:
  - `l5_bins = round(5 * bins_per_hour)`
  - `m10_bins = round(10 * bins_per_hour)`
- Missing bins are interpolated before circular rolling only in the raw-profile RA helper for plotted profile summaries.

### 6.4 Additional OBF-derived movement features used in Figure 3H left / follow-up scripts

Visible in current scripts:
- `daily_total_cv`
- `daily_mean_cv`
- `transition_rate`
- `active_value_consistency`
- `longest_inactive_bout_hours`
- `median_activity`
- `active_quiet_amplitude`
- `m10_mean`

These are not part of the shared 10-feature PCA basis, but they appear in clinical separator analyses and some OBF-to-brain follow-ups.

---

## 7. Preprocessing, scaling, harmonization, and cohort-specific rules

### 7.1 Z-scoring / scaling rules

#### NHANES PCA derivation
- Final PCA path:
  - `StandardScaler().fit(nh[FEATURES10])`
  - `PCA(n_components=3, random_state=42)`

#### OBF projection of NHANES PCA
- External OBF features are transformed with the **fixed NHANES scaler**.
- No OBF data are used to refit NHANES PCA.

#### OBF-only PCA
- `StandardScaler().fit(obf[FEATURES10])`
- PCA fit within OBF only.

#### Pooled MRI models
- Predictors and MRI outcomes are standardized **within dataset** before pooling.
- Dataset indicator retained in pooled OLS models as `C(dataset)`.

### 7.2 Cohort harmonization choices
- Shared-feature harmonization was restricted to variables reproducible across:
  - NHANES
  - OBF
  - NPJ
  - ds006131
- This is why the shared panel is limited to the 10 features above rather than richer cohort-specific measures.

### 7.3 Clipping / transformation before external projection
- No clipping or nonlinear transformation was visible in the final active NHANES-to-OBF / NHANES-to-MRI projection path.
- Projection uses raw external feature values, standardized with NHANES means/SDs.

---

## 8. PCA, clustering, sign orientation, and cluster labeling

### 8.1 NHANES PCA
- Fit only in NHANES on the 10 shared features.
- Implementation:
  - `PCA(n_components=3, random_state=42)`
- Loadings are `pca.components_.T`.

### 8.2 NHANES sign orientation rules
From the active final script:
- Flip `PC1` unless:
  - `l5_mean` loading on `PC1` is positive
  - `relative_amplitude` loading on `PC1` is negative
- Flip `PC2` unless:
  - `daytime_mean` loading on `PC2` is positive
  - `interdaily_stability` loading on `PC2` is positive
- Flip `PC3` if:
  - `day_night_ratio` loading on `PC3` is negative

Interpretation:
- `NH-PC1` is oriented toward rest disorganization / noisy-night burden
- `NH-PC2` toward daytime activation / regularity
- `NH-PC3` toward day-night ratio

### 8.3 NHANES k-means practical phenotypes

The current final figure script uses:
- `k_features =`
  - `quietest_hour_value`
  - `active_hour_value`
  - `active_quiet_amplitude`
  - `l5_mean`
  - `m10_mean`
  - `relative_amplitude`
  - `daytime_mean`
  - `nighttime_mean`
  - `day_night_ratio`
  - `hourly_entropy`
- Scaling:
  - `StandardScaler().fit_transform(...)`
- Clustering:
  - `KMeans(n_clusters=k, n_init=50, random_state=42)`
- Compared `k = 2, 3, 4`
- Reported silhouettes in final figure:
  - `k=2: 0.226894`
  - `k=3: 0.223602`
  - `k=4: 0.224509`

### 8.4 Retained phenotype logic
- `k = 3` retained because:
  - `k = 4` produced a singleton cluster
  - `k = 2` collapsed low-activity states
- Practical phenotype names used in current manuscript/figures:
  - `intermediate_1` -> `Activated`
  - `intermediate_2` -> `Noisy-night`
  - `globally_low` -> `Low-output`

### 8.5 Cluster labeling logic
- The final current figures do **not** relabel by an on-the-fly heuristic.
- They load stored assignments from:
  - [nhanes_obf_nhanes_subject_phenotypes.csv](C:\shared\acc\cross_dataset_results\nhanes_obf_nhanes_subject_phenotypes.csv)
- Older exploratory scripts used heuristic or model-based relabeling, but those are not the final figure path.

### 8.6 OBF-only PCA
- Same shared 10 features
- `StandardScaler().fit(obf[FEATURES10])`
- `PCA(n_components=3, random_state=42)`

Current sign rules in final script:
- OBF `PC1`: flip unless `daytime_mean` and `active_hour_value` both positive
- OBF `PC2`: flip logic anchored partly on `nighttime_mean` positive and `relative_amplitude` negative
- OBF `PC3`: flip if `day_night_ratio` negative

Interpretive consequence in current paper:
- `OBF-PC1` = organization / high-RA / low-entropy axis
- `OBF-PC2` = global output axis
- `OBF-PC3` = contrast / ratio axis

---

## 9. Projection pipeline

### 9.1 NHANES-to-OBF and NHANES-to-MRI projection

The active logic is:
- fit `StandardScaler` in NHANES on `FEATURES10`
- fit `PCA` in NHANES on the standardized NHANES matrix
- for external cohort feature matrix `X_ext`:
  - `X_ext_scaled = nh_scaler.transform(X_ext)`
  - projected scores = `nh_pca.transform(X_ext_scaled)`

Equivalent matrix form:
- `z_ext = (x_ext - mu_nh) / sigma_nh`
- `scores_ext = z_ext * W_nh`

where:
- `mu_nh` and `sigma_nh` are NHANES feature means/SDs
- `W_nh` is the NHANES loading matrix

### 9.2 Phenotype transfer assignment
- Current phenotype transfer in the final paper is represented through stored NHANES phenotype assignments in NHANES and fixed latent-space projection into OBF.
- For MRI phenotype-application scripts, nearest-centroid assignment is explicit:
  - subject standardized on target feature space
  - squared Euclidean distance to stored NHANES centroids in z-space
  - phenotype = nearest centroid
- Explicit script:
  - [apply_nhanes_phenotypes_to_npj_ds_and_test_brain.py](C:\shared\acc\apply_nhanes_phenotypes_to_npj_ds_and_test_brain.py)

### 9.3 Feature-meaning transportability
- Computed as correlations between projected NHANES PC scores and the original actigraphy features within the target cohort.
- Used directly in Figure 2F for OBF.

---

## 10. Exact model formulas and statistics

### 10.1 OBF projected NH-PC group separation
- One-way ANOVA by OBF cohort
- Effect size:
  - `eta2 = SS_between / SS_total`
- Pairwise contrasts shown in figures/manuscript are follow-up contrasts, not the primary model family.

### 10.2 OBF phenotype transfer
- Pearson chi-square on OBF cohort x transferred NHANES phenotype contingency table
- Effect size:
  - Cramer’s V

### 10.3 Figure 1K NHANES health panel
- Logistic regression per binary outcome using common complete-case subset
- Odds ratios interpreted per `1 SD` higher NH-PC score
- Binary outcomes visible in final panel:
  - obesity
  - diabetes
  - hypertension
  - depression-positive
  - sleep disorder
  - sleep trouble
- FDR scope:
  - within each PC across the six displayed binary outcomes
- `[VERIFY: exact local covariate set for the final Figure 1K OR panel; the manuscript currently treats this panel as an internal health-gradient summary rather than a heavily covariate-adjusted epidemiologic model.]`

### 10.4 Global pooled MRI models

Current final global model family in the active script:
- `outcome_z ~ predictor_z + age_z + male + C(dataset)`
- for GrayVol:
  - `outcome_z ~ predictor_z + age_z + male + C(dataset) + BrainSegVol_z`

Where:
- `outcome_z` is within-dataset standardized MRI metric
- `predictor_z` is within-dataset standardized PC or actigraphy feature
- `C(dataset)` is the NPJ vs ds006131 fixed effect

### 10.5 Partial correlation
- Signed partial correlation in pooled global models:
  - `partial r = t / sqrt(t^2 + df_resid)`

### 10.6 MRI outcome families
- Global families used in current shared table:
  - `global_MeanCurv`
  - `global_ThickAvg`
  - `global_GrayVol`
  - `gray_fraction`
- Figure-level emphasis in the final paper:
  - projected NH-PC matrix in Figure 2
  - OBF-derived PC matrix in Figure 3

### 10.7 Correction scopes
- BH FDR across full `12`-cell global MRI matrices:
  - `q_all12`
- targeted diagonal corrections for prespecified projected NH-PC global tests
- BH across `68` ROI tests within a metric family in targeted follow-up

---

## 11. MRI preprocessing and structural pipeline

### 11.1 NPJ
- MRI source in local repo:
  - raw project under `C:\shared\smartwatch_data`
  - exported tables under `C:\shared\acc\npj_dataset\freesurfer`
- Available structural outputs:
  - [all_freesurfer_numeric_features_by_subject.csv](C:\shared\acc\npj_dataset\freesurfer\all_freesurfer_numeric_features_by_subject.csv)
  - [global_aparc_pial_cortical_metrics_by_subject.csv](C:\shared\acc\npj_dataset\freesurfer\global_aparc_pial_cortical_metrics_by_subject.csv)
- Current project uses:
  - parcel/global FreeSurfer summaries already exported to CSV
- From the local NPJ manuscript:
  - pial-surface mean curvature from `aparc_pial`
  - cortical thickness and gray volume from `DKT`
- `[VERIFY: exact scanner field strength, T1 sequence parameters, FreeSurfer version, and formal QC statement for the current NPJ export path.]`

### 11.2 ds006131
- Structural MRI present in local BIDS mirror
- Example T1 metadata in local JSON:
  - field strength `3T`
  - manufacturer `Siemens`
  - model `Prisma`
  - `TR = 2.5 s`
  - `TE = 2.9 ms`
  - `TI = 1.07 s`
  - flip angle `8`
  - voxel size `1.0 mm isotropic`
- FreeSurfer/CBRAIN outputs downloaded locally for `51` subject folders
- `[VERIFY: exact structural processing version and whether all pooled metrics were extracted from CBRAIN FreeSurfer directly or from a secondary harmonized export script.]`

### 11.3 Extracted global metrics used in paper
- `global_MeanCurv`
- `global_ThickAvg`
- `global_GrayVol`
- `gray_fraction`
- `BrainSegVol`

### 11.4 BrainSegVol / ICV handling
- Current pooled models include `BrainSegVol_z` only for `GrayVol`
- rationale encoded in manuscript and scripts:
  - absolute gray volume scales with overall brain size more directly than MeanCurv or mean thickness

### 11.5 Within-dataset standardization
- MRI outcomes and wearable predictors are standardized within NPJ and ds006131 separately before pooled modeling.
- This is done to reduce scale and protocol differences across cohorts.

---

## 12. Figure-generation provenance

### 12.1 Active figure script
- [generate_core_figures.py](C:\shared\acc\generate_core_figures.py)
- This is the active script that generates the current main Figure 1-3 set.

### 12.2 Which panels are descriptive vs inferential vs follow-up

#### Figure 1
- `1A-1D`: descriptive raw-profile panels
- `1E`: descriptive taxonomy / feature-basis panel
- `1F`: descriptive/model-selection panel
- `1G`: descriptive centroid heatmap of retained phenotypes
- `1H-1J`: derivation-space summaries from NHANES PCA / phenotype geometry
- `1K`: inferential within-NHANES health-association panel

#### Figure 2
- `2A`: schematic
- `2B`: inferential phenotype-transfer panel
- `2C-2E`: inferential projected NH-PC group-comparison panels
- `2F`: descriptive/transportability correlation heatmap
- `2G`: inferential pooled global MRI association matrix
- `2H`: inferential scatter of strongest projected NH-PC anatomical relation
- `2I`: targeted ROI follow-up of strongest global MRI result

#### Figure 3
- `3A`: descriptive OBF-only loadings
- `3B`: descriptive cross-dataset loading-similarity matrix
- `3C`: inferential enrichment summary panel
- `3D-3F`: inferential cohort-comparison panels for OBF PCs
- `3G`: inferential pooled global MRI association matrix for OBF PCs
- `3H`: summary dissociation scatter combining clinical enrichment and global anatomical embedding

### 12.3 Panel provenance by major data source

#### Figure 1
- NHANES raw profiles:
  - NHANES minute-level raw/parquet mirrors
- NHANES shared features and PCA:
  - [nhanes_pam_merged_subject_table.csv](C:\shared\acc\nhanes_actigraphy_associations\nhanes_pam_merged_subject_table.csv)
  - [shared10_nhanes_is_lag24.csv](C:\shared\acc\cross_dataset_results\shared10_nhanes_is_lag24.csv)
- NHANES phenotypes:
  - [nhanes_obf_nhanes_subject_phenotypes.csv](C:\shared\acc\cross_dataset_results\nhanes_obf_nhanes_subject_phenotypes.csv)

#### Figure 2
- OBF transfer:
  - [subject_metrics.csv](C:\shared\acc\obf_metric_analysis\subject_metrics.csv)
  - [nhanes_obf_obf_cohort_by_phenotype_rowprops.csv](C:\shared\acc\cross_dataset_results\nhanes_obf_obf_cohort_by_phenotype_rowprops.csv)
- Pooled MRI:
  - [shared_mri_acc_metrics_subject_table.csv](C:\shared\acc\cross_dataset_results\shared_mri_acc_metrics_subject_table.csv)
- ROI follow-up:
  - NPJ parcel tables merged into current ROI outputs

#### Figure 3
- OBF-only PCA and clinical enrichment:
  - [subject_metrics.csv](C:\shared\acc\obf_metric_analysis\subject_metrics.csv)
- OBF-to-MRI global matrix:
  - [shared_mri_acc_metrics_subject_table.csv](C:\shared\acc\cross_dataset_results\shared_mri_acc_metrics_subject_table.csv)
- dissociation summary:
  - derived from OBF clinical `eta2` values and pooled global MRI signed partial `r` values

---

## 13. What each plotted value represents in the final figures

### 13.1 Heatmaps / matrices
- Figure 1G:
  - z-scored phenotype centroids across shared features
- Figure 1I:
  - NHANES PCA loading values
- Figure 2F:
  - correlations between projected NH-PC scores and OBF actigraphy features
- Figure 2G:
  - pooled global MRI effect estimates for projected NH-PCs across MRI families
- Figure 3A:
  - OBF-only PCA loading values
- Figure 3B:
  - cross-dataset loading-vector correlations between NHANES PCs and OBF PCs
- Figure 3G:
  - pooled global MRI effect estimates for OBF PCs across MRI families

### 13.2 Bar charts
- Figure 2B:
  - OBF cohort composition across transferred NHANES phenotypes
- Figure 3C:
  - `eta2` for NH-projected and OBF-derived PC clinical enrichment

### 13.3 Scatter plots
- Figure 2H:
  - subject-level pooled MRI `global_MeanCurv_z` versus `NH_PC1_z`, with dataset-specific points and pooled fit
- Figure 3H:
  - x-axis = OBF `eta2`
  - y-axis = signed global partial `r`
  - one point per `OBF-PC x MRI family` combination

### 13.4 Surface panel
- Figure 2I:
  - NPJ `NH-PC1 -> MeanCurv` parcel follow-up
  - only FDR-significant ROIs colored in current final version
  - color intensity based on FDR `q` values

---

## 14. Remaining repo-level gaps / placeholders

- `[VERIFY: exact original NHANES nonwear and valid-day rules embedded in the local merged subject table.]`
- `[VERIFY: exact NPJ MRI acquisition parameters and FreeSurfer version used for the exported tables in the current project.]`
- `[VERIFY: exact ds006131 structural-processing extraction path for the pooled global metrics if a manuscript supplement requires a line-by-line reconstruction.]`
- `[VERIFY: exact local covariate set used in the final Figure 1K logistic regressions if that panel is promoted beyond descriptive health-gradient framing.]`
- `[VERIFY: exact package versions for numpy/pandas/scipy/scikit-learn/statsmodels/matplotlib in the final manuscript environment.]`

---

## 15. Minimal “recipe” summary for Methods writing

If this paper’s Methods need to be reconstructed from repo evidence alone, the current shortest faithful recipe is:

1. Build or load harmonized actigraphy features for NHANES, OBF, NPJ, and ds006131 using the shared 10-feature panel.
2. Fit `StandardScaler + PCA(n_components=3, random_state=42)` in NHANES only.
3. Orient PC signs to preserve interpretable NH-PC1 / NH-PC2 / NH-PC3 meaning.
4. Retain the practical NHANES `k = 3` phenotype solution using `KMeans(..., n_init=50, random_state=42)` on the 10-feature clustering panel because `k = 4` creates a singleton and `k = 2` collapses low-output structure.
5. Project OBF and pooled MRI cohorts into the fixed NHANES PCA space using NHANES means/SDs and loadings only.
6. Test OBF cohort differences with chi-square for phenotype transfer and ANOVA/`eta2` for continuous projected scores.
7. Fit an OBF-only PCA on the same 10 features to compare direct clinical decomposition with the transported NHANES space.
8. Pool NPJ and ds006131 MRI data after within-dataset z-scoring and fit OLS models with `age_z + male + C(dataset)` and `+ BrainSegVol_z` for GrayVol.
9. Use BH FDR within the stated global-matrix and ROI families.
10. Treat Figure 2I as a targeted ROI follow-up of the strongest projected NH-PC global anatomical result, not a free-form discovery screen.

