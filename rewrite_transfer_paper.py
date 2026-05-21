from pathlib import Path

from docx import Document
from docx.shared import Pt


BASE = Path(r"C:\shared\acc")


FIGURE_DUMP = """# Figure Results Dump: Transferability-Focused Final Figures

Date: 2026-05-07
Supersedes: figure_results_dump_final_figures_2026-05-07.md

Purpose:
This figure dump is aligned to the current final exported Figures 1-3. It is rewritten around the main scientific claim now supported by the paper: transferable and reproducible actigraphy components exist, but their clinical relevance and cortical embedding dissociate. The most anatomically embedded component is not the most clinically relevant component.

Core framing:
- NHANES provides the derivation space for shared actigraphy components.
- Those components are reproducible enough to project into OBF and MRI cohorts.
- Their downstream relevance is selective rather than uniform.
- The strongest projected clinical relevance appears in NH-PC3 within OBF.
- The strongest anatomical embedding appears in NH-PC1, and secondarily OBF-PC1, via cortical MeanCurv.
- OBF-only decomposition reproduces the same dissociation: OBF-PC2 and OBF-PC3 are clinically enriched, whereas OBF-PC1 is the clearest anatomically embedded OBF-derived axis.

---

## Figure 1. Reproducible actigraphy components emerge in NHANES and align with raw behavior, phenotypes, and health gradients

### Panels A-D. Raw quarter-hour profiles
These panels are descriptive and establish that all four cohorts express coherent 24-hour rhythms before feature extraction or projection.

Panel 1A. NHANES:
- Total n = 14,616 usable quarter-hour profiles.
- BMI lower quartile cutoff = 20.7; BMI upper quartile cutoff = 30.5.
- Low-adiposity n = 3,697; high-adiposity n = 3,674.
- Overall daytime mean = 13.760813; nighttime mean = 3.009284; RA = 0.778359.
- Low adiposity: daytime mean = 17.168196; nighttime mean = 2.459674; RA = 0.872748.
- High adiposity: daytime mean = 11.836595; nighttime mean = 3.308540; RA = 0.698905.
- Supported interpretation: higher adiposity is descriptively associated with lower daytime output and flatter day-night contrast.

Panel 1B. OBF:
- Group sizes: Ctrl 32; ADHD 45; Clin 40; Dep 23; SCZ 22.
- Ctrl: Day 294.938472; Night 79.639383; RA 0.801603.
- ADHD: Day 340.355127; Night 94.133781; RA 0.724525.
- Clin: Day 305.730946; Night 100.180144; RA 0.718577.
- Dep: Day 237.023527; Night 66.300346; RA 0.775645.
- SCZ: Day 202.711210; Night 38.518842; RA 0.782519.
- Supported interpretation: ADHD shows the highest daytime output; the broad clinical group shows the largest nighttime burden; schizophrenia shows the lowest daytime output.

Panel 1C. NPJ:
- n = 50.
- Daytime mean = 1.308696; nighttime mean = 0.521149; RA = 0.588180.

Panel 1D. OpenNeuro / ds006131:
- n = 40.
- Daytime mean = 0.091638; nighttime mean = 0.041343; RA = 0.672101.

### Panel 1E. Shared actigraphy feature basis
- Rest / night structure: L5, Night, Quiet hr.
- Daytime activation: Day, Active hr.
- Regularity / rhythm: IS, 24h AC.
- Contrast / complexity: RA, Entropy, D/N ratio.

### Panel 1F. Practical phenotype selection
- k = 2: silhouette = 0.226894; sizes = 6,455 and 8,209.
- k = 3: silhouette = 0.223602; sizes = 4,348, 3,881, and 6,435.
- k = 4: silhouette = 0.224509; sizes = 3,873, 4,353, 1, and 6,437.
- Supported interpretation: k = 3 was retained because k = 4 produced a singleton and k = 2 collapsed distinct low-activity states.

### Panel 1G. NHANES phenotype centroids
- Activated n = 4,348.
- Noisy-night n = 3,881.
- Low-output n = 6,435.

Representative centroid values:
- Activated: RA 0.819889; Day 1112.104322; Active hr 1618.820207; Night 219.026905; L5 119.497898; Entropy 0.916622.
- Noisy-night: RA 0.609227; Day 756.501236; Active hr 1085.466657; Night 351.298443; L5 201.018800; Entropy 0.956470.
- Low-output: RA 0.756273; Day 538.316257; Active hr 784.441810; Night 153.548461; L5 79.899143; Entropy 0.920270.

### Panels 1H-I. NHANES PCA
Explained variance:
- NH-PC1 = 34.68%.
- NH-PC2 = 32.21%.
- NH-PC3 = 10.01%.

Key loadings:
- NH-PC1: L5 0.511, Quiet hr 0.475, Night 0.415, Entropy 0.361, RA -0.376.
- NH-PC2: IS 0.489, 24h AC 0.445, Day 0.481, Active hr 0.463, RA 0.329.
- NH-PC3: D/N ratio 0.992.

Supported interpretation:
- NH-PC1 is a rest-disorganization / noisy-night component.
- NH-PC2 is a daytime activation / regularity component.
- NH-PC3 is a day-night-ratio component.

### Panel 1J. Phenotype positions in NH-PC space
Phenotype means:
- Activated: NH-PC1 = -0.058; NH-PC2 = 1.913; NH-PC3 = 0.034.
- Noisy-night: NH-PC1 = 2.014; NH-PC2 = -0.797; NH-PC3 = 0.041.
- Low-output: NH-PC1 = -1.168; NH-PC2 = -0.805; NH-PC3 = -0.047.

Supported interpretation:
- Activated occupies the high-NH-PC2 region.
- Noisy-night occupies the high-NH-PC1 region.
- Low-output occupies the low-NH-PC1 / low-NH-PC2 region.

### Panel 1K. NHANES health odds ratios for NH-PC1, NH-PC2, and NH-PC3
Common complete-case subset: n = 8,672.

NH-PC1:
- Obesity OR 1.005, q 0.829103.
- Diabetes OR 0.927, q 0.062682.
- Hypertension OR 0.963, q 0.195457.
- Depression-positive OR 1.149, q 0.000840.
- Sleep disorder OR 0.959, q 0.326789.
- Sleep trouble OR 0.965, q 0.235488.

NH-PC2:
- Obesity OR 0.831, q 6.620e-16.
- Diabetes OR 0.793, q 8.005e-13.
- Hypertension OR 0.936, q 0.003029.
- Depression-positive OR 0.773, q 4.185e-12.
- Sleep disorder OR 0.793, q 3.131e-10.
- Sleep trouble OR 0.866, q 6.385e-09.

NH-PC3:
- Obesity OR 0.547, q 7.224e-15.
- Diabetes OR 0.069, q 1.231e-70.
- Hypertension OR 0.590, q 4.603e-12.
- Depression-positive OR 0.762, q 0.0291.
- Sleep disorder OR 0.335, q 2.282e-13.
- Sleep trouble OR 0.607, q 5.945e-09.

Supported interpretation:
- NH-PC1 shows a relatively selective internal health pattern, clearest for depression-positive status.
- NH-PC2 tracks a broad lower-burden health profile.
- NH-PC3 also shows strong within-NHANES health correlations, but this should remain secondary because NH-PC3 is not a stable transported feature axis outside NHANES.

### Figure 1 synthesis
Figure 1 establishes that NHANES yields reproducible actigraphy components. The raw profiles, retained phenotypes, and PCA all converge on the same shared structure. This figure is the derivation foundation for the transfer analyses, but the main value of that structure is what it enables downstream: selective clinical and cortical mapping.

---

## Figure 2. Population-derived actigraphy components transfer selectively across clinical and cortical domains

### Panel 2A. Cross-domain projection
- NHANES derivation cohort n = 14,664.
- OBF cohort n = 162.
- Pooled MRI cohort n = 90.
- Supported interpretation: the components are population-derived first and then projected outward.

### Panel 2B. NHANES phenotype transfer into OBF
Omnibus statistics:
- chi2 = 24.792
- p = 0.001686
- dof = 8
- Cramer's V = 0.277

Row proportions:
- Ctrl: Activated 0.38; Noisy-night 0.12; Low-output 0.50.
- ADHD: Activated 0.47; Noisy-night 0.20; Low-output 0.33.
- Clin: Activated 0.40; Noisy-night 0.28; Low-output 0.33.
- Dep: Activated 0.13; Noisy-night 0.17; Low-output 0.70.
- SCZ: Activated 0.09; Noisy-night 0.09; Low-output 0.82.

Supported interpretation:
- Transfer at the phenotype level is non-random.
- ADHD is enriched for Activated.
- Depression and schizophrenia are enriched for Low-output.

### Panels 2C-E. Projected NHANES components across OBF cohorts
NH-PC1:
- F = 2.181079; p = 0.073559; eta2 = 0.052644.
- Trend-level separation only.

NH-PC2:
- F = 0.237428; p = 0.916858; eta2 = 0.006013.
- No meaningful OBF separation.

NH-PC3:
- F = 5.088829; p = 0.000699; eta2 = 0.114771.
- SCZ vs Ctrl: p = 0.005010; d = -0.823685.
- Supported interpretation: among projected NHANES components, NH-PC3 is the most clinically discriminative in OBF.

### Panel 2F. OBF transportability of projected NHANES components
NH-PC1 retains expected feature meaning:
- L5 0.925; Quiet hr 0.869; Night 0.701; Entropy 0.826; RA -0.840.

NH-PC2 retains expected feature meaning:
- IS 0.872; RA 0.872; 24h AC 0.774; Day 0.680; Active hr 0.671.

NH-PC3 loses its defining NHANES identity:
- D/N ratio = -0.028.
- Night 0.476; Active hr 0.439; L5 0.390.

Supported interpretation:
- NH-PC1 and NH-PC2 are reproducibly transferable in feature meaning.
- NH-PC3 is clinically relevant in OBF but unstable as a transported feature axis.

### Panels 2G-H. Global MRI embedding of projected NHANES components
NH-PC1:
- MeanCurv beta = -0.278814; p = 0.005974; partial r = -0.292500; q_all12 = 0.071690.
- Targeted diagonal q = 0.017922.

NH-PC2:
- MeanCurv beta = 0.203131; p = 0.056671.
- ThickAvg p = 0.752654.

NH-PC3:
- GrayVol beta = 0.066530; p = 0.106483.
- Targeted diagonal q = 0.159725.

Supported interpretation:
- NH-PC1 is the strongest anatomically embedded projected NHANES axis.
- NH-PC3 is the most clinically discriminative projected NHANES axis in OBF, but not the strongest anatomical axis.

### Panel 2I. NPJ surface follow-up for NH-PC1 -> MeanCurv
Regional follow-up:
- 16 / 68 MeanCurv parcels survive FDR.
- Strongest parcels include left superior frontal (beta -0.494025, q 0.011095), right supramarginal (beta -0.491710, q 0.011095), left precentral (beta -0.464335, q 0.011095), right isthmus cingulate (beta -0.464629, q 0.017074), and left postcentral (beta -0.392688, q 0.024428).

Current display note:
- Surface intensity uses FDR q-values directly.
- Only significant parcels are colored.
- The rest of cortex is dark gray.

### Figure 2 synthesis
Figure 2 shows that transferable components exist, but their relevance is selective. NH-PC3 is the most clinically informative projected NHANES axis in OBF, whereas NH-PC1 is the strongest anatomically embedded projected NHANES axis in MRI.

---

## Figure 3. Clinical relevance and cortical embedding dissociate across reproducible actigraphy components

### Panel 3A. OBF-only PCA loadings
Explained variance:
- OBF-PC1 = 0.4836.
- OBF-PC2 = 0.2792.
- OBF-PC3 = 0.0853.

Interpretive loading structure:
- OBF-PC1: RA 0.413; IS 0.333; 24h AC 0.337; L5 -0.338; Entropy -0.411; Quiet hr -0.321.
- OBF-PC2: Day -0.511; Active hr -0.517; Night -0.450; L5 -0.334.
- OBF-PC3: D/N ratio 0.679; Quiet hr 0.473; L5 0.345.

### Panel 3B. NHANES vs OBF loading similarity
3 x 3 loading-vector correlations:
- NH-PC1 vs OBF-PC1 = -0.894.
- NH-PC1 vs OBF-PC2 = -0.433.
- NH-PC1 vs OBF-PC3 = 0.141.
- NH-PC2 vs OBF-PC1 = 0.772.
- NH-PC2 vs OBF-PC2 = -0.248.
- NH-PC2 vs OBF-PC3 = -0.419.
- NH-PC3 vs OBF-PC1 = 0.279.
- NH-PC3 vs OBF-PC2 = 0.338.
- NH-PC3 vs OBF-PC3 = 0.636.

Supported interpretation:
- A shared organization axis is reproducible across cohorts.
- The remaining axes are related but clinically reorganized.

### Panel 3C. Clinical enrichment of projected and OBF-derived components
Projected NHANES components:
- NH-PC1 eta2 = 0.052644; p = 0.073559.
- NH-PC2 eta2 = 0.006013; p = 0.916858.
- NH-PC3 eta2 = 0.114771; p = 0.000699.

OBF-derived components:
- OBF-PC1 eta2 = 0.017221; p = 0.601443.
- OBF-PC2 eta2 = 0.148886; p = 0.000040.
- OBF-PC3 eta2 = 0.133996; p = 0.000143.

Supported interpretation:
- Clinical relevance concentrates on NH-PC3 and OBF-PC2 / OBF-PC3, not on the organization axis.

### Panels 3D-F. OBF component scores by cohort
OBF-PC1:
- F = 0.687769; p = 0.601443; eta2 = 0.017221.

OBF-PC2:
- F = 6.866014; p = 0.000040; eta2 = 0.148886.
- ADHD vs Ctrl: p = 0.010797; d = -0.596503.
- SCZ vs Ctrl: p = 0.014599; d = 0.674444.

OBF-PC3:
- F = 6.073140; p = 0.000143; eta2 = 0.133996.
- SCZ vs Ctrl: p = 0.000211; d = 1.132189.

Supported interpretation:
- OBF-PC2 and OBF-PC3 are the clinically strongest OBF-derived axes.
- OBF-PC1 is not.

### Panel 3G. OBF-derived components in pooled MRI
- OBF-PC1 -> MeanCurv: beta 0.236298; p 0.023553; q_all12 0.282635.
- OBF-PC2 -> MeanCurv: beta -0.198007; p 0.068027.
- OBF-PC3 -> ThickAvg: beta 0.171196; p 0.109884.

Supported interpretation:
- The strongest OBF-derived anatomical signal is the nominal OBF-PC1 -> MeanCurv relation.
- The clinically enriched OBF-PC2 and OBF-PC3 axes do not show comparably strong structural carryover.

### Panel 3H. Clinical enrichment vs global anatomical embedding
Current panel uses all 9 OBF-PC x MRI-family combinations.

Clinical enrichment values:
- OBF-PC1 eta2 = 0.017221.
- OBF-PC2 eta2 = 0.148886.
- OBF-PC3 eta2 = 0.133996.

Global partial-r values:
- OBF-PC1: MeanCurv 0.242633; ThickAvg 0.085470; GrayVol 0.105551.
- OBF-PC2: MeanCurv -0.196572; ThickAvg -0.022418; GrayVol -0.025606.
- OBF-PC3: MeanCurv 0.064512; ThickAvg 0.172608; GrayVol 0.084514.

Across-point summary:
- r = -0.581767
- p = 0.100317

Supported interpretation:
- The component with the strongest cortical embedding is not the component with the strongest clinical relevance.
- OBF-PC1 is the clearest anatomically embedded OBF-derived axis.
- OBF-PC2 and OBF-PC3 are more clinically relevant.

### Figure 3 synthesis
Figure 3 is the paper's main conclusion figure. It demonstrates the central dissociation: the most clinically relevant components are not the most anatomically embedded components.

---

## Cross-figure synthesis for manuscript writing

1. NHANES yields reproducible actigraphy components and practical phenotypes.
2. Those components transfer into external cohorts, but transfer is selective.
3. NH-PC3 is the most clinically discriminative projected NHANES component in OBF.
4. NH-PC1 is the strongest anatomically embedded projected NHANES component in MRI.
5. OBF-only decomposition reproduces the same dissociation: OBF-PC2 and OBF-PC3 are clinically enriched, whereas OBF-PC1 is the strongest anatomically embedded OBF-derived axis.

## Required caution language
- NH-PC1 substantially overlaps RA in MRI space and should not be described as uniquely independent.
- NH-PC3 is clinically relevant after projection but unstable in transported feature meaning.
- The NH-PC3 frontal-pole GrayVol finding remains secondary and focal.
- OBF axes are not disease subtypes and not a classifier.
- All analyses are cross-sectional and non-causal.
"""


MANUSCRIPT = """# Transferable components of human rest-activity organization map selectively to clinical variation and cortical structure

**Ahmad Bahmani, Sanaz Ghaffari, Shishir Zaman, Mohammed Amin Miri, Russell Butler (senior author)**

## Abstract
Wearable actigraphy is typically interpreted one metric at a time, but it remains unclear whether reproducible actigraphy components can be derived at population scale and then transferred into external clinical and neuroimaging cohorts. We addressed that question by deriving a shared actigraphy component space in NHANES and projecting it into psychiatric and MRI-linked datasets. In NHANES, a harmonized 10-feature panel yielded three principal components explaining 34.68%, 32.21%, and 10.01% of the variance, together with a practical k = 3 phenotype solution defining Activated, Noisy-night, and Low-output states. The dominant components corresponded to rest disorganization / noisy-night burden (NH-PC1), daytime activation / regularity (NH-PC2), and a smaller day-night-ratio component (NH-PC3). When transferred into OBF, NHANES-derived phenotypes distributed non-randomly across clinical groups (chi2 = 24.792, p = 0.001686, Cramer's V = 0.277). Among the projected NHANES axes, NH-PC3 showed the strongest clinical group separation in OBF (F = 5.088829, p = 0.000699, eta2 = 0.114771), whereas NH-PC1 and NH-PC2 retained the clearest actigraphy meaning after projection. In pooled MRI analyses (n = 90), the strongest cortical embedding mapped NH-PC1 to global mean curvature (beta = -0.278814, p = 0.005974, targeted q = 0.017922), with NPJ follow-up showing 16 / 68 FDR-significant MeanCurv parcels. OBF-only decomposition reinforced the same dissociation: OBF-PC2 and OBF-PC3 were the most clinically enriched axes, whereas OBF-PC1 showed the strongest anatomical carryover. These results indicate that transferable actigraphy components exist and map selectively to clinical and cortical domains. The key result is that the strongest anatomical embedding is not the most clinically relevant component.

## Introduction
Wearable actigraphy has become central to the study of sleep-wake timing, circadian organization, and daily behavior across epidemiology, psychiatry, aging, and neuroimaging [1-4]. Frequently used measures such as relative amplitude (RA), interdaily stability (IS), L5, M10, nighttime activity, and daytime output have been associated with adiposity, diabetes, depressive symptoms, cognitive decline, dementia risk, and structural brain phenotypes [5-17]. In parallel, wearable sensing has become a major part of digital phenotyping and chronomedicine because it captures behavior continuously outside the clinic [18-23].

Despite that progress, most actigraphy findings are still interpreted metric by metric. One study emphasizes low amplitude, another elevated nighttime activity, another instability, and another reduced daytime output. That approach obscures whether apparently different wearable findings reflect distinct processes or different projections of a smaller set of shared behavioral components. It also makes cross-dataset interpretation difficult. A population cohort may foreground adiposity-linked disruption, a psychiatric cohort may foreground clinical separation, and an MRI cohort may foreground cortical morphology, without a common framework that explains why those results align or diverge.

The present study starts from a different question. Rather than asking whether a single actigraphy metric predicts a given outcome, we asked whether reproducible actigraphy components exist that can be derived in a large population cohort and then transferred into external clinical and neuroimaging cohorts. If such components exist, then the key issue becomes not low dimensionality alone, but selective mapping: which components are most clinically relevant, which are most anatomically embedded, and whether those are the same components.

We addressed that question by deriving a shared actigraphy component space in NHANES, projecting it into OBF and pooled MRI cohorts, and then estimating the latent structure directly within OBF. This design allowed us to test both transferability and dissociation. Our central hypothesis was that reproducible components would exist, but that their downstream relevance would not be uniform. Instead, the clinically strongest components and the structurally strongest components could be different. That selective mapping, rather than the embedding method itself, is the main contribution of the paper.

## Results

### Reproducible actigraphy components emerge in NHANES and align with raw behavior, phenotypes, and health gradients
We first asked whether the NHANES derivation cohort expressed a coherent rest-activity structure before any latent modeling. Quarter-hour averages showed a clear 24-hour rhythm in NHANES, with daytime mean 13.760813, nighttime mean 3.009284, and profile-derived RA 0.778359 (Fig. 1A). BMI-stratified descriptive curves showed flatter, lower-amplitude behavior in the upper BMI quartile than in the lower quartile: the lower-adiposity profile had daytime mean 17.168196 and RA 0.872748, whereas the upper-quartile profile had daytime mean 11.836595 and RA 0.698905. OBF, NPJ, and OpenNeuro / ds006131 likewise showed recognizable quarter-hour day-night structure at the cohort level (Fig. 1B-D). These panels are descriptive, but they establish that all cohorts express coherent rest-activity rhythms before projection.

We next asked whether NHANES actigraphy could be summarized by reproducible shared components. The harmonized feature basis spanned rest / night structure, daytime activation, regularity, and contrast / complexity (Fig. 1E). A practical k = 3 solution was retained because k = 4 produced a singleton cluster despite a similar silhouette, whereas k = 2 collapsed distinct low-activity states (Fig. 1F). The retained centroids defined Activated, Noisy-night, and Low-output states with readily interpretable profiles (Fig. 1G). Activated combined high daytime output with relatively preserved organization, Noisy-night combined the lowest RA with the highest night burden, and Low-output was globally compressed rather than specifically noisy at night.

Principal component analysis converged on the same structure. The first three NHANES components explained 34.68%, 32.21%, and 10.01% of the variance (Fig. 1H). NH-PC1 loaded on L5, Quiet hr, Night, Entropy, and inverse RA, identifying a rest-disorganization / noisy-night component. NH-PC2 loaded on IS, 24h AC, Day, Active hr, and positive RA, identifying a daytime activation / regularity component. NH-PC3 was dominated by D/N ratio, identifying a smaller day-night-ratio component (Fig. 1I). In the NH-PC1 / NH-PC2 plane, the retained phenotypes occupied ordered positions: Activated was high on NH-PC2, Noisy-night was high on NH-PC1, and Low-output occupied the jointly low NH-PC1 / low NH-PC2 region (Fig. 1J). Thus, raw profiles, practical phenotypes, and PCA all converged on the same component structure.

We then asked whether those NHANES-derived components tracked recognizable within-cohort health gradients. In a common complete-case subset across binary outcomes (n = 8,672), NH-PC1 showed a relatively selective pattern, with its clearest positive association being depression-positive status (OR = 1.149, q = 0.000840), while obesity, hypertension, and sleep complaints were not clearly associated in the same subset (Fig. 1K). NH-PC2 showed a broader lower-burden profile, with lower odds of obesity (OR = 0.831, q = 6.620e-16), diabetes (OR = 0.793, q = 8.005e-13), hypertension (OR = 0.936, q = 0.003029), depression-positive status (OR = 0.773, q = 4.185e-12), sleep disorder (OR = 0.793, q = 3.131e-10), and sleep trouble (OR = 0.866, q = 6.385e-09). NH-PC3 also showed strong within-NHANES health associations, but as shown below, that component did not preserve stable transported feature meaning outside NHANES. Together, Figure 1 establishes that NHANES yields reproducible actigraphy components that are coherent enough to support external transfer analyses.

### Population-derived actigraphy components transfer selectively across clinical and cortical domains
We next asked whether the NHANES-derived components transferred into external clinical and MRI cohorts (Fig. 2A). At the phenotype level, transfer into OBF was non-random. NHANES-derived phenotype composition differed across OBF groups with chi2 = 24.792, p = 0.001686, dof = 8, and Cramer's V = 0.277 (Fig. 2B). ADHD aligned most strongly with the Activated phenotype, whereas depression and schizophrenia were concentrated in the Low-output phenotype. These projected phenotypes are not disease subtypes, but they show that the NHANES-derived actigraphy structure is preserved sufficiently to organize an external clinical cohort.

We then examined the projected NHANES components directly. Projected NH-PC1 showed only trend-level OBF group separation (F = 2.181079, p = 0.073559, eta2 = 0.052644), and projected NH-PC2 showed essentially no OBF group separation (F = 0.237428, p = 0.916858, eta2 = 0.006013; Fig. 2C-D). By contrast, projected NH-PC3 showed the strongest OBF cohort effect (F = 5.088829, p = 0.000699, eta2 = 0.114771), including a schizophrenia-versus-control contrast of p = 0.005010 and d = -0.823685 (Fig. 2E). Thus, among the projected NHANES axes, NH-PC3 was the most clinically discriminative in OBF.

Feature-meaning transportability clarified that clinical relevance and feature stability were not the same thing. NH-PC1 retained its expected rest-disorganization signature in OBF, correlating with L5 (0.925), Quiet hr (0.869), Night (0.701), Entropy (0.826), and inverse RA (-0.840). NH-PC2 retained its expected activation / regularity signature, correlating with IS (0.872), RA (0.872), 24h AC (0.774), Day (0.680), and Active hr (0.671). NH-PC3 did not preserve its defining NHANES identity: its original D/N-ratio association was effectively absent in OBF (r = -0.028), even though it retained weaker correlations with Night, Active hr, and L5 (Fig. 2F). NH-PC3 therefore became a cautionary example of clinical relevance without stable transported feature meaning.

We next asked which projected NHANES component showed the clearest cortical embedding. The strongest pooled MRI association was NH-PC1 with global MeanCurv (beta = -0.278814, p = 0.005974, partial r = -0.292500, n = 90), and this association survived the prespecified targeted three-test correction (q = 0.017922; Fig. 2G-H). NH-PC2 did not show a meaningful thickness signal, and NH-PC3 did not show a convincing pooled GrayVol association. NPJ regional follow-up reinforced the NH-PC1 result: 16 / 68 MeanCurv parcels survived FDR correction, including left superior frontal, right supramarginal, left precentral, right isthmus cingulate, and left postcentral (Fig. 2I). A narrower NH-PC3 frontal-pole GrayVol effect remained focal and secondary.

Figure 2 therefore shows selective transfer rather than uniform transport. NHANES-derived components are reproducible enough to project into external cohorts, but they do not carry the same kind of downstream relevance everywhere. NH-PC3 is the most clinically discriminative projected NHANES component in OBF, whereas NH-PC1 is the strongest anatomically embedded projected NHANES component in MRI.

### Clinically relevant and anatomically embedded components dissociate across the actigraphy space
We finally asked whether latent structure estimated directly in the clinical cohort would preserve or refine the same dissociation. OBF-only PCA again yielded an interpretable structure (Fig. 3A). OBF-PC1 was an organization / high-RA / low-entropy component; OBF-PC2 was a global output component; and OBF-PC3 was a contrast / ratio component. The NHANES and OBF spaces were related but not identical. The strongest loading similarity was NH-PC1 versus OBF-PC1 (r = -0.894), indicating a strongly reproducible organization axis, whereas the remaining cross-space correspondences were weaker and more rotated (Fig. 3B).

We then compared clinical enrichment across projected NHANES components and OBF-derived components. Among projected NHANES components, NH-PC3 was the most clinically enriched in OBF (eta2 = 0.114771, p = 0.000699), whereas NH-PC1 was weaker and NH-PC2 was minimal. Among OBF-derived components, OBF-PC2 (eta2 = 0.148886, p = 0.000040) and OBF-PC3 (eta2 = 0.133996, p = 0.000143) were clearly the most clinically enriched, whereas OBF-PC1 was not (eta2 = 0.017221, p = 0.601443; Fig. 3C). Thus, across both projected and OBF-derived spaces, clinical relevance concentrated away from the organization axis.

The cohort score plots reinforced that conclusion. OBF-PC1 showed little separation across groups (Fig. 3D). OBF-PC2 separated groups strongly, with ADHD shifted toward the higher-output pole and schizophrenia toward the lower-output pole (Fig. 3E). OBF-PC3 also separated groups strongly, driven especially by schizophrenia (Fig. 3F). The clinically strongest OBF-derived axes were therefore output- and contrast-related rather than organization-related.

We next asked whether those clinically enriched OBF-derived axes also showed the strongest anatomical embedding. They did not. In the pooled global MRI matrix (Fig. 3G), the only nominal structural signal was OBF-PC1 -> MeanCurv (beta = 0.236298, p = 0.023553, q_all12 = 0.282635). OBF-PC2 showed only a weak MeanCurv trend (beta = -0.198007, p = 0.068027), and OBF-PC3 showed only a weak ThickAvg trend (beta = 0.171196, p = 0.109884). Thus, the strongest OBF-derived cortical signal was again carried by the organization-like axis rather than by the clinically strongest axes.

Figure 3H summarizes that dissociation directly by comparing clinical enrichment with pooled global anatomical embedding across all nine OBF-PC by MRI-family combinations. OBF-PC1 had the weakest clinical enrichment (eta2 = 0.017221) but the strongest global MeanCurv relation (partial r = 0.242633). OBF-PC2 had the strongest clinical enrichment (eta2 = 0.148886) but more modest and partly negative global cortical relations, including MeanCurv partial r = -0.196572. OBF-PC3 remained clinically enriched (eta2 = 0.133996) and showed a modest positive ThickAvg relation (partial r = 0.172608), but still did not surpass the OBF-PC1 curvature signal. Across all nine points, the association between clinical enrichment and global anatomical embedding was negative in direction (r = -0.581767, p = 0.100317), consistent with the same qualitative dissociation. The main result of Figure 3 is therefore that the most clinically relevant components are not the most anatomically embedded components.

## Discussion
The main contribution of this study is not low dimensionality by itself. The main contribution is that reproducible, transferable actigraphy components exist and map selectively to clinical and cortical domains. That distinction matters. A low-dimensional structure is useful only insofar as it yields components that can be reproduced across datasets and used to clarify which parts of free-living behavior are clinically informative, which are anatomically embedded, and whether those are the same components.

The NHANES derivation results provide the necessary foundation for that claim. Raw quarter-hour profiles, retained phenotypes, and PCA all converged on the same structured actigraphy space. That convergence argues against a purely method-specific artifact. The resulting components were also meaningful within NHANES itself, with NH-PC2 showing a broad lower-burden health profile and NH-PC1 showing a narrower positive relation with depression-positive status. NH-PC3 likewise showed strong internal health associations, but internal correlation alone was not enough to establish a stable transported axis.

The projection analyses make that distinction clear. At the feature level, NH-PC1 and NH-PC2 transferred cleanly into OBF. At the clinical level, however, NH-PC3 was the most discriminative projected NHANES axis. Yet NH-PC3 did not preserve its original D/N-ratio meaning after projection. Clinical relevance and feature-level transferability therefore diverged within the same projected component space. This is important because it shows that a component can be clinically informative without being a stable transported actigraphy axis in the stricter sense.

The MRI results reveal a different selective mapping. The strongest cortical embedding in the projected NHANES space was NH-PC1 to MeanCurv, not NH-PC3. This was true globally and remained true in NPJ regional follow-up. The strongest projected clinical component was therefore not the strongest cortical component. That dissociation is a more important result than the existence of three principal components per se. It shows that the actigraphy space contains multiple meaningful axes whose relevance depends on which downstream domain is being queried.

The OBF-only decomposition strengthens that point rather than merely repeating it. Within OBF, the clinically strongest axes were OBF-PC2 and OBF-PC3, whereas OBF-PC1 showed the clearest anatomical carryover. The organization / rest-quality axis was therefore reproducible across NHANES and OBF and anatomically salient in both spaces, but it was not the clinically dominant axis. Conversely, the most clinically enriched components were not the most strongly embedded in cortex. This is the central dissociation of the paper.

That pattern has broader implications for wearable phenotyping. The field often assumes that the wearable features most relevant to clinical variation should also be the features most strongly linked to biology [18-23]. Our results argue against that simplification. Some components appear more clinically expressive, whereas others appear more anatomically embedded. A population-derived actigraphy framework is valuable because it allows these selective mappings to be expressed within one common coordinate system rather than forcing them into a single biomarker narrative.

The strongest cortical result still requires caution. NH-PC1 was the clearest anatomical axis, but its MRI signal substantially overlaps with RA. The most defensible interpretation is therefore that cortical mean curvature preferentially tracks a broader organization / rest-quality component for which RA is the strongest accessible summary, rather than a uniquely latent component independent of RA. This remains an important result, but it should not be overstated.

NH-PC3 should also remain conceptually qualified. It was the most clinically discriminative projected NHANES axis in OBF and it showed strong within-NHANES health associations, but it did not preserve its defining NHANES feature identity after projection. Its narrower frontal-pole GrayVol observation was focal and secondary. NH-PC3 is therefore important to the paper not because it is a clean universal axis, but because it helps demonstrate that clinically relevant components are not necessarily the components with the clearest anatomical embedding.

In summary, the study supports a reframed view of wearable actigraphy. The key advance is not low-dimensional embedding as a methodological endpoint. The key advance is the identification of transferable actigraphy components whose clinical and cortical mappings are selective and dissociable. In the current data, the strongest anatomical embedding is not the most clinically relevant component.

## Limitations
Several limitations constrain interpretation. First, the pooled MRI sample was modest and split across NPJ and ds006131, with stronger regional support in NPJ than in ds006131. Second, the strongest MRI signal for NH-PC1 overlaps substantially with RA, limiting any claim of unique latent specificity. Third, NH-PC3 was clinically relevant after projection but unstable in transported actigraphy meaning, so it should not be treated as a fully stable cross-dataset axis. Fourth, OBF-derived clinically enriched components are not disease subtypes and should not be interpreted as a diagnostic classifier. Finally, all analyses were cross-sectional and associational, so no causal or deployment-ready interpretation is warranted.

## Methods

### Study design
The analysis used a population-first transfer framework. NHANES served as the derivation cohort for shared actigraphy features, principal components, and retained phenotypes. OBF served as the external psychiatric actigraphy cohort for projection analyses, direct clinical decomposition, and clinical enrichment analyses. NPJ and ds006131 were pooled for global MRI models, with NPJ used for ROI follow-up of the strongest projected NHANES structural signal.

### Cohorts
NHANES provided the population-scale wearable derivation cohort (n = 14,664 in the main latent analyses). OBF provided the psychiatric actigraphy cohort (n = 162; control, ADHD, broad clinical, depression, schizophrenia). NPJ contributed an actigraphy-plus-MRI cohort (n = 50), and ds006131 contributed an independent actigraphy-plus-MRI cohort (n = 40), yielding a pooled MRI sample of n = 90.

### Quarter-hour raw profiles
Figure 1 raw-profile panels used 15-minute resolution. In NHANES, raw-minute activity from PAXMIN_G and PAXMIN_H was binned into quarter-hour segments, averaged within subject, and then averaged across subjects. BMI quartiles defined the descriptive low- and high-adiposity splits. In OBF, group quarter-hour grand averages were plotted. In NPJ and ds006131, individual quarter-hour traces were retained and a cohort mean overlaid.

For descriptive summaries, daytime mean was defined from 08:00 to 19:59, nighttime mean from 22:00 to 05:59, and profile-derived RA as

RA = (M10 - L5) / (M10 + L5),

where L5 is the minimum circular rolling 5-hour mean and M10 is the maximum circular rolling 10-hour mean.

### Shared actigraphy features
The harmonized feature basis contained 10 features:
RA, IS, 24h AC, L5, Night, Day, Active hr, D/N ratio, Entropy, and Quiet hr.

Given hourly profile a(h), h = 0,...,23:
- Quiet hr = min_h a(h)
- Active hr = max_h a(h)
- Day = mean[a(h)] over hours 8-19
- Night = mean[a(h)] over hours 22-23 and 0-5
- D/N ratio = Day / (Night + 1e-9)
- L5 = minimum circular rolling 5-hour mean
- M10 = maximum circular rolling 10-hour mean
- RA = (M10 - L5) / (M10 + L5)
- Entropy = -sum_h p(h) log(p(h) + 1e-12) / log(24), where p(h) = a(h) / sum_h a(h)
- 24h AC = corr(x_t, x_{t+24}) on the hourly time series
- IS = [p * sum_h (mu_h - xbar)^2] / [24 * sum_t (x_t - xbar)^2]

### NHANES PCA and retained phenotypes
NHANES PCA was fit after feature-wise standardization using StandardScaler with n_components = 3 and random_state = 42. Signs were oriented post hoc so that NH-PC1 reflected higher L5 and lower RA, NH-PC2 reflected higher daytime activation and regularity, and NH-PC3 reflected higher D/N ratio.

Practical phenotypes were obtained by k-means clustering evaluated at k = 2, 3, and 4 on a slightly broader 12-feature panel. Features were standardized and clustered with n_init = 50 and random_state = 42. Silhouette score was used as the geometric comparison. The retained k = 3 solution was chosen because k = 4 produced a singleton cluster and k = 2 collapsed low-activity states.

### NHANES health associations
For Figure 1K, logistic regressions were fit in a common complete-case NHANES subset across the displayed binary outcomes. Odds ratios therefore reflect the change in odds per 1-SD higher NH-PC score. FDR correction was applied within each PC across the six displayed binary outcomes.

### NHANES-to-OBF projection
Projection into OBF used the fixed NHANES scaling and loadings. If x_obf is the OBF feature vector, mu_nh and sigma_nh are NHANES feature means and standard deviations, and W_nh is the NHANES loading matrix, then projected scores were computed from

z_obf = (x_obf - mu_nh) / sigma_nh

followed by NH-PC scores = z_obf * W_nh.

Phenotype transfer into OBF used Pearson's chi-square test with Cramer's V. Projected NH-PC scores were compared across OBF cohorts by one-way ANOVA with eta-squared. Feature-meaning transportability was evaluated by Pearson correlations between projected scores and OBF actigraphy features.

### OBF-only PCA and clinical enrichment
OBF-only PCA was fit on the same 10-feature panel after within-OBF standardization using PCA(n_components = 3). OBF-PCs were oriented so that OBF-PC1 reflected higher organization / RA and lower entropy, OBF-PC2 reflected the output dimension shown in the current figures, and OBF-PC3 reflected higher D/N ratio. Clinical enrichment across OBF cohorts was evaluated by one-way ANOVA with eta-squared.

### Global MRI models
All pooled MRI analyses used the combined NPJ and ds006131 table. Predictors and MRI outcomes were standardized within dataset to reduce between-dataset scale artifacts. Global models took the form

outcome_z ~ predictor_z + age_z + male + C(dataset),

with BrainSegVol_z added for global GrayVol. Partial correlation was derived from the model t statistic as

partial r = t / sqrt(t^2 + df_resid).

The projected NHANES MRI matrix included NH-PC1, NH-PC2, and NH-PC3 as predictors. The OBF-derived MRI matrix included OBF-PC1, OBF-PC2, and OBF-PC3 as predictors.

### ROI follow-up
NPJ ROI follow-up for Figure 2I used parcel-wise models of the form

ROI_MeanCurv_z ~ NH_PC1_z + age_z + male.

FDR correction was applied across the 68 parcels within the MeanCurv family. The current surface panel displays only FDR-significant parcels, with color intensity based on parcel q-values and the remainder of cortex rendered dark gray.

### Multiple-testing correction
False-discovery-rate correction used the Benjamini-Hochberg procedure. The main correction scopes were:
1. across full 12-cell global MRI matrices (q_all12)
2. across the prespecified NHANES diagonal global tests
3. across the 68 parcels within a given ROI family

### Software
Analyses and figure generation were implemented locally in Python using numpy, pandas, scipy, scikit-learn, statsmodels, and matplotlib.

## Figure legends

### Figure 1. Reproducible actigraphy components emerge in NHANES and align with raw behavior, phenotypes, and health gradients.
Panels A-D show descriptive quarter-hour activity profiles across NHANES, OBF, NPJ, and OpenNeuro / ds006131. Panel A shows NHANES grand-average activity together with low- and high-adiposity BMI-quartile profiles. Panel B shows OBF clinical-group grand-average curves for control, ADHD, broad clinical, depression, and schizophrenia. Panels C and D show NPJ and ds006131 quarter-hour subject traces in light gray with cohort means in black. Panel E summarizes the shared 10-feature actigraphy basis. Panel F compares NHANES clustering solutions at k = 2, k = 3, and k = 4. Panel G shows the retained phenotype centroids. Panel H shows NHANES PCA explained variance. Panel I shows NHANES PCA loadings. Panel J maps the retained phenotypes in NH-PC space. Panel K summarizes binary NHANES health odds ratios for NH-PC1, NH-PC2, and NH-PC3. The figure establishes the reproducible component structure that is later projected into external cohorts.

### Figure 2. Population-derived actigraphy components transfer selectively across clinical and cortical domains.
Panel A schematizes projection from NHANES into OBF and pooled MRI cohorts. Panel B shows NHANES phenotype transfer into OBF. Panels C-E show projected NH-PC1, NH-PC2, and NH-PC3 across OBF cohorts. Panel F shows feature-meaning transportability of projected NHANES components in OBF. Panel G shows pooled global MRI associations for projected NHANES components. Panel H shows the pooled MeanCurv versus NH-PC1 relation with both MRI datasets displayed separately and the pooled fit overlaid. Panel I shows the NPJ surface follow-up for NH-PC1 -> MeanCurv, with only FDR-significant parcels colored. The figure demonstrates that transfer is selective: NH-PC3 is the clinically strongest projected NHANES axis in OBF, whereas NH-PC1 is the strongest anatomically embedded projected NHANES axis in MRI.

### Figure 3. Clinical and cortical dissociation across transferable actigraphy components.
Panel A shows OBF-only PCA loadings. Panel B shows the loading-similarity matrix comparing NHANES-derived and OBF-derived components. Panel C compares clinical enrichment for projected NHANES components and OBF-derived components. Panels D-F show OBF-PC1, OBF-PC2, and OBF-PC3 across OBF cohorts. Panel G shows pooled global MRI associations for OBF-derived components. Panel H compares clinical enrichment with global anatomical embedding across all OBF-PC by MRI-family combinations. The figure shows that the most clinically relevant components are not the most anatomically embedded components.

## Conclusion
The central result of this study is that transferable actigraphy components exist and map selectively to external domains. The strongest anatomical embedding is not the most clinically relevant component. In the current data, NH-PC3 and OBF-PC2 / OBF-PC3 are the most clinically informative components, whereas NH-PC1 and OBF-PC1 show the clearest cortical embedding. The value of the population derivation framework is therefore not low dimensionality alone, but the ability to distinguish clinically expressive from anatomically embedded components within one shared actigraphy space.

## References
1. Goncalves BS, Cavalcanti PRA, Tavares GR, Campos TF, Araujo JF. Nonparametric methods in actigraphy: An update. Sleep Sci. 2014;7(3):158-164. doi:10.1016/j.slsci.2014.09.013.
2. Smith MT, McCrae CS, Cheung J, Martin JL, Harrod CG, Heald JL, et al. Use of actigraphy for the evaluation of sleep disorders and circadian rhythm sleep-wake disorders: An American Academy of Sleep Medicine clinical practice guideline. J Clin Sleep Med. 2018;14(7):1231-1237. doi:10.5664/jcsm.7230.
3. Wallace ML, Chung J, Huang T, Lutsey PL, Chen JT, Castro-Diehl C, et al. Rest-activity rhythms across the lifespan: Cross-sectional findings from the US representative National Health and Nutrition Examination Survey. Sleep. 2023;46(6):zsad052.
4. Gao C, Haghayegh S, Wagner M, Cai R, Hu K, Gao L, et al. Approaches for assessing circadian rest-activity patterns using actigraphy in cohort and population-based studies. Curr Sleep Med Rep. 2023;9:150-162. doi:10.1007/s40675-023-00267-4.
5. Makarem N, German CA, Zhang Z, Diaz KM, Palta P, Duncan DT, et al. Rest-activity rhythms are associated with prevalent cardiovascular disease, hypertension, obesity, and central adiposity in a nationally representative sample of US adults. J Am Heart Assoc. 2024;13:e032073. doi:10.1161/JAHA.122.032073.
6. Xu Y, Wang X, Belsky DW, McCall WV, Liu Y, Su S. Blunted rest-activity circadian rhythm is associated with increased rate of biological aging: An analysis of NHANES 2011-2014. J Gerontol A Biol Sci Med Sci. 2023;78(6):1010-1018. doi:10.1093/gerona/glac199.
7. Chen IM, Lin C, She GJ, Chang HC, Chuang HH, Chen TY, et al. Rest-activity rhythm patterns and their associations with depression and obesity: A study using actigraphy and human-smartphone interactions. Depress Anxiety. 2025;42:e2617282. doi:10.1155/da/2617282.
8. Haghayegh S, Gao C, Sugg E, Zheng X, Yang HW, Saxena R, et al. Association of rest-activity rhythm and risk of developing dementia or mild cognitive impairment in the middle-aged and older population: Prospective cohort study. JMIR Public Health Surveill. 2024;10:e55211. doi:10.2196/55211.
9. Posner AB, Tranah GJ, Blackwell T, Yaffe K, Ancoli-Israel S, Redline S, et al. Predicting incident dementia and mild cognitive impairment in older women with nonparametric analysis of circadian activity rhythms in the Study of Osteoporotic Fractures. Sleep. 2021;44(11):zsab119. doi:10.1093/sleep/zsab119.
10. Xiao Q, Sampson JN, LaCroix AZ, Shadyab AH, Zeitzer JM, Ancoli-Israel S, et al. Nonparametric parameters of 24-hour rest-activity rhythms and long-term cognitive decline and incident cognitive impairment in older men. J Gerontol A Biol Sci Med Sci. 2022;77(4):766-773. doi:10.1093/gerona/glab275.
11. Ho FY, Poon CY, Wong VW, Chan KW, Law KW, Yeung WF, et al. Actigraphic monitoring of sleep and circadian rest-activity rhythm in individuals with major depressive disorder or depressive symptoms: A meta-analysis. J Affect Disord. 2024;360:565-577. doi:10.1016/j.jad.2024.05.155.
12. Carpenter JS, Crouse JJ, Park SH, Shin M, Tonini E, Guo W, et al. Actigraphy-derived circadian rhythms, sleep-wake patterns, and physical activity across clinical stages and pathophysiological subgroups in young people presenting for mental health care. J Psychiatr Res. 2025;186:179-188. doi:10.1016/j.jpsychires.2025.03.003.
13. Mahmood Z, Ramsey A, Kidambi N, Hernandez A, Palmer H, Liu J, et al. Rest-activity rhythm disruption and metabolic health in schizophrenia: A cross-sectional actigraphy study of community-dwelling people living with schizophrenia and nonpsychiatric comparison participants. J Clin Sleep Med. 2024;20(8):1417-1428. doi:10.5664/jcsm.11192.
14. Walter A, Martz E, Weiner L, Comtet H, Glacet R, Kilic-Huck U, et al. Sleep, rest-activity rhythm, cognitive and emotional symptoms in adult ADHD: Unraveling the links with an actimetry-based approach. BMC Psychiatry. 2026;26:7947. doi:10.1186/s12888-026-07947-9.
15. Liu Y, Feng H, Du J, Yang L, Xue H, Zhang J, et al. Associations between accelerometer-measured circadian rest-activity rhythm, brain structural and genetic mechanisms, and dementia. Psychiatry Clin Neurosci. 2024;78(8):559-570. doi:10.1111/pcn.13671.
16. Espinosa N, Hoyos CM, McKinnon AC, Almgren H, Duffy SL, Naismith SL. Rest-activity rhythm fragmentation and synchronization are linked with reduced cortical thickness in older adults at risk for dementia. Sleep. 2025;48(4):zsaf017. doi:10.1093/sleep/zsaf017.
17. Lima Santos JP, Hayes R, Franzen PL, Goldstein TR, Hasler BP, Buysse DJ, et al. The association between cortical gyrification and sleep in adolescents and young adults. Sleep. 2024;47(3):zsad282. doi:10.1093/sleep/zsad282.
18. Reinertsen E, Clifford GD. A review of physiological and behavioral monitoring with digital sensors for neuropsychiatric illnesses. Physiol Meas. 2018;39(5):05TR01. doi:10.1088/1361-6579/aabf64.
19. Zou H, Zhou H, Yan R, Yao Z, Lu Q. Chronotype, circadian rhythm, and psychiatric disorders: Recent evidence and potential mechanisms. Front Neurosci. 2022;16:811771. doi:10.3389/fnins.2022.811771.
20. Lujan MR, Perez-Pozuelo I, Grandner MA. Past, present, and future of multisensory wearable technology to monitor sleep and circadian rhythms. Front Digit Health. 2021;3:721919. doi:10.3389/fdgth.2021.721919.
21. Gubin D, Weinert D, Stefani O, Otsuka K, Borisenkov M, Cornelissen G. Wearables in chronomedicine and interpretation of circadian health. Diagnostics (Basel). 2025;15(3):327. doi:10.3390/diagnostics15030327.
22. Smagula SF, Gujral S, Capps CS, Krafty RT. A systematic review of evidence for a role of rest-activity rhythms in dementia. Front Psychiatry. 2019;10:778. doi:10.3389/fpsyt.2019.00778.
23. Nguyen Ho PT, Hoepel SJW, Rodriguez-Ayllon M, Luik AI, Vernooij MW, Neitzel J. Sleep, 24-hour activity rhythms, and subsequent amyloid-beta pathology. JAMA Neurol. 2024;81(8):789-798. doi:10.1001/jamaneurol.2024.1755.
24. Nolan E, Sun Y, Shi H, Archer D, Perry A, Pechman K, et al. The association between poor sleep health and Alzheimer's disease structural neuroimaging biomarkers. Alzheimers Dement. 2025;21(7):e70364. doi:10.1002/alz.70364.
25. Van Egroo M, van Someren EJW, Grinberg LT, Bennett DA, Jacobs HIL. Associations of 24-hour rest-activity rhythm fragmentation, cognitive decline, and postmortem locus coeruleus hypopigmentation in Alzheimer's disease. Ann Neurol. 2024;95(4):700-713. doi:10.1002/ana.26880.
26. Ghaffari S, Demers O, Goudarzi M, Zakari A, Li C, Butler R. Long term monitoring shows phase lagged behaviorally driven locomotor autonomic coupling. Sci Rep. 2025;15:16996. doi:10.1038/s41598-025-16996-1.
27. Demers O, Ghaffari S, Li C, Butler R. Control vs. salience: A new axis of circadian brain-body organization. npj Biol Timing Sleep. 2026. doi:10.1038/s44323-025-00065-x.
"""


def write_docx(markdown_text: str, out_path: Path) -> None:
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    for raw_line in markdown_text.splitlines():
        line = raw_line.rstrip()
        if not line:
            doc.add_paragraph("")
            continue
        if line.startswith("# "):
            p = doc.add_paragraph()
            r = p.add_run(line[2:])
            r.bold = True
            r.font.size = Pt(16)
            continue
        if line.startswith("## "):
            p = doc.add_paragraph()
            r = p.add_run(line[3:])
            r.bold = True
            r.font.size = Pt(14)
            continue
        if line.startswith("### "):
            p = doc.add_paragraph()
            r = p.add_run(line[4:])
            r.bold = True
            r.font.size = Pt(12)
            continue
        if line.startswith("- "):
            doc.add_paragraph(line[2:], style="List Bullet")
            continue
        if line[:2].isdigit() and line[1:3] == ". ":
            doc.add_paragraph(line[3:], style="List Number")
            continue
        if line.startswith("|"):
            doc.add_paragraph(line)
            continue
        p = doc.add_paragraph()
        p.add_run(line)
    doc.save(out_path)


def main() -> None:
    dump_path = BASE / "figure_results_dump_transfer_reframed_final_2026-05-07.md"
    manuscript_md = BASE / "manuscript_transfer_selective_mapping_final_2026-05-07.md"
    manuscript_docx = BASE / "manuscript_transfer_selective_mapping_final_2026-05-07.docx"
    dump_path.write_text(FIGURE_DUMP, encoding="utf-8")
    manuscript_md.write_text(MANUSCRIPT, encoding="utf-8")
    write_docx(MANUSCRIPT, manuscript_docx)
    print(dump_path.name)
    print(manuscript_md.name)
    print(manuscript_docx.name)


if __name__ == "__main__":
    main()
