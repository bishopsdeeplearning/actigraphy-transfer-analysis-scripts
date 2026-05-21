from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


BASE = Path(r"C:\shared\smartwatch_data")
SRC_MD = BASE / "results2" / "manuscript_variants" / "theme1_microstructure_vs_ra_full_paper_numbered.md"
OUTDIR = BASE / "results2" / "neuroimage_reports_submission"
MD_OUT = OUTDIR / "updated_manuscript.md"
DOCX_OUT = OUTDIR / "updated_manuscript_with_affiliations.docx"


BODY = """# Nighttime quiescence microstructure reveals cortical geometry associations not captured by circadian summary metrics
Sanaz Ghaffari, Ahmad Bahmani, Arian Yavari, and Russell Butler
Department of Computer Science, Bishop's University, 2600 College St, Sherbrooke, Quebec J1M 1Z7, Canada

## Abstract
Long-duration wrist wearables are often reduced to circadian summary scores such as relative amplitude (RA) and interdaily stability (IS), although the underlying recordings contain richer state-specific structure. Here we tested whether nighttime quiescence microstructure extracted from continuous free-living monitoring better captures structural brain variation than conventional circadian summaries. Fifty-two adults contributed more than 1,500 nights of triaxial accelerometry and gravity recordings together with structural MRI; 50 had complete imaging overlap for the main brain analyses. The primary phenotype was an accelerometry-derived quiet-hour metric defined as the longest uninterrupted low-motion run during each subject's quietest clock hour. This measure showed a robust association with pial-surface mean curvature, including global MeanCurv (r = 0.471, q = 0.00168), left hemispheric MeanCurv (r = 0.503, q = 0.00120), right hemispheric MeanCurv (r = 0.423, q = 0.00441), and left precuneus (r = 0.663, q = 1.08 x 10^-5). Across the pial-curvature family, mean absolute correlation was stronger for the quiet-hour metric than for the active-hour analog, RA, or IS (quiet 0.312, active 0.153, RA 0.261, IS 0.202; Friedman p = 2.02 x 10^-12; quiet vs active p = 1.35 x 10^-9; quiet vs RA p = 0.00667), with 37 FDR-significant ROIs for the quiet-hour metric, 0 for the active-hour analog, and 13 for RA. A whole-brain RA/IS screen across 7,328 FreeSurfer features yielded no corrected discoveries. A secondary gravity-derived instability metric identified a narrower right-cingulate gray-volume pattern, supporting partial complementarity across wearable channels. In a supporting re-identification analysis, top-1 nightly subject identification reached 18.1% for rich ACC+gravity features versus 3.5% for RA alone (chance 1.9%). These findings provide evidence that state-specific nighttime quiescence microstructure preserves cortical-geometry information that is attenuated by standard circadian summary metrics.

## Introduction
Long-duration wearable recordings are now widely used in neuroscience because they preserve behavior in natural settings over days, weeks, and months. In practice, however, these data are often summarized with a small number of circadian or rest-activity descriptors. Relative amplitude (RA) captures the contrast between the most active and least active parts of the day, and interdaily stability (IS) quantifies how reproducibly a 24-hour pattern repeats across days [1-6]. These measures are useful because they compress very large recordings into interpretable quantities, and they have proved informative in population studies of age, sex, health, cognition, and neurodegenerative risk [7-18]. The same compression, however, can discard the state-specific structure that continuous recordings uniquely provide.

This issue is especially relevant for nighttime behavior. A broad 24-hour summary does not distinguish how still a person becomes during their quietest period from how rhythmic their day is overall, nor does it distinguish consolidated stillness within a night from the stability of quiet postural organization across nights. If the biologically relevant information is concentrated within these nighttime states, then whole-day summaries may underuse the analytic resolution of the original recordings. Recent long-term wearable work reinforces this possibility by showing that continuous free-living signals preserve structured phase-lag and directional coupling across behavioral and autonomic domains, again implying that rich organization remains available beyond coarse day-level summaries [43].

For structural neuroimaging, that loss of resolution may matter because cortical morphometric families are not interchangeable. Thickness, gray volume, and surface geometry capture different aspects of cortical organization and need not relate to behavior in the same way. Surface-based measures including gyrification and mean curvature have shown distinct associations with development, aging, cognition, personality, and psychopathology [23-31]. Several objective sleep and actigraphy studies have also linked wearable-derived phenotypes to brain structure, but the dominant approach remains to correlate imaging measures with broad exposures such as physical activity volume, sedentary time, sleep duration, or sleep regularity [19-22,29-36]. This literature supports the plausibility of wearable-neuroimaging associations, but it leaves open whether nighttime state parsing can sharpen those associations by matching the wearable phenotype more closely to a specific morphometric family.

The present study was designed around that question. We asked whether a state-specific nighttime accelerometry metric would outperform RA, IS, and active-hour controls for mapping cortical anatomy, with a particular focus on pial-surface geometry. The primary phenotype was a defensible quiescence measure derived from quiet-hour accelerometry: the longest uninterrupted low-motion run during each subject's quietest clock hour, using a fixed absolute threshold. This metric was chosen to quantify consolidated stillness rather than overall activity level. A secondary gravity-derived phenotype quantified inter-night instability of quiet-hour wrist orientation, providing a complementary index of nighttime postural variability rather than dynamic movement magnitude.

Our central hypothesis was that quiet-hour accelerometry microstructure would show stronger and more coherent associations with cortical geometry than RA, IS, or an active-hour analog of the same metric. A secondary hypothesis was that the gravity-derived measure would provide complementary information rather than simply reproducing the accelerometry result. We did not expect every morphometric family to behave similarly. Instead, we reasoned that a nighttime stillness phenotype might align most naturally with pial geometry, whereas other wearable features could show weaker, broader, or different anatomical relationships.

This framing places the contribution in analytic rather than clinical terms. The point is not that RA or IS are invalid, nor that continuous wearables should be reduced to a single new score. Rather, the goal is to test whether parsing long-duration recordings into nighttime microstructure preserves neuroimaging-relevant information that is diluted when behavior is collapsed into conventional circadian summaries. We therefore treat Figure 2, which compares quiet-hour accelerometry against RA, IS, and active-hour control analyses, as the primary result. Figure 3 and Figure 4 are presented as supporting analyses: the former asks whether gravity captures complementary nighttime structure, and the latter asks whether nighttime microstructure also retains more subject-specific information than RA in a re-identification setting.

As shown below, the main result is a selective pial-curvature association for quiet-hour accelerometry microstructure. The same metric shows global and hemispheric effects, strong parcel-level associations in precuneus and allied cortex, larger ROI-wise effect sizes than RA, IS, or active-hour controls, and substantially more FDR-significant discoveries within the pial-curvature family. By contrast, RA and IS do not produce corrected whole-brain discoveries across 7,328 FreeSurfer features. Gravity identifies a secondary right-cingulate gray-volume branch, supporting the idea that nighttime structure is multidimensional, but the central finding is simpler: cortical geometry is more strongly tracked by nighttime quiescence microstructure than by standard circadian summary metrics.

## Materials and Methods
Participants, structural MRI acquisition, and the smartwatch acquisition protocol followed our prior salience-vs-control study [44]. The present dataset comprised 52 adults (mean age 31.06 years, SD 7.39; 27 male, 25 female). Fifty participants had complete overlap between wearable and structural MRI data and were included in the main imaging-behavior analyses.

Raw watch data were stored as subject-level parquet tables containing triaxial accelerometer channels (`acc_x`, `acc_y`, `acc_z`) and triaxial gravity channels (`grav_x`, `grav_y`, `grav_z`) sampled at 10 Hz. Recording chunks were indexed by `csv_index`. Timestamps were converted from Unix time to America/Toronto local time before grouping data by clock hour and date.

Structural analyses focused on pial-surface mean curvature from the `aparc_pial` atlas and cortical thickness and gray volume from the DKT atlas. We additionally analyzed global and hemisphere-specific cortical summaries.

Quietest and most active hours were defined within subject. For each recording chunk we computed the standard deviation of `acc_x`, `acc_y`, and `acc_z`, averaged those values to obtain `mean_xyz_std`, and then averaged `mean_xyz_std` by local clock hour. The quietest hour was the hour with the lowest mean value; the most active hour was the hour with the highest mean value.

The primary accelerometry phenotype was `still_run_max_fraction_abs`. Within each quiet-hour recording chunk, `acc_x`, `acc_y`, and `acc_z` were mean-centered, dynamic acceleration magnitude was computed as the Euclidean norm of the centered three-dimensional signal, and a fixed absolute stillness threshold of 0.04 m/s^2 was applied. Samples below threshold were labeled still. The longest uninterrupted run of still samples was divided by total samples in the recording. Subject-level `still_run_max_fraction_abs` was the average of this fraction across quiet-hour recordings. The active-hour ACC control was computed identically using recordings from the most active hour.

The primary gravity phenotype was `qh_grav_instability_mean_nights`, which quantified inter-night instability of quiet-hour wrist orientation. For each quiet-hour recording chunk, the gravity vector was normalized to unit length, sample-to-sample angular change was computed between successive vectors, and these changes were averaged within chunk to obtain chunk-level instability. Chunk-level values were averaged within night, and the subject-level metric was the average of nightly quiet-hour instability across all available nights.

RA and IS were computed from each subject's mean 24-hour accelerometry profile represented in 96 fifteen-minute bins. RA was defined as `(M10 - L5) / (M10 + L5)`, where `M10` is the most active 10-hour window and `L5` is the least active 5-hour window. IS was defined as the ratio of between-bin variance to total variance across the 24-hour profile.

Brain-behavior analyses used Pearson correlations between subject-level wearable phenotypes and FreeSurfer metrics. False-discovery-rate correction used the Benjamini-Hochberg procedure. FDR scopes were matched to the relevant hypothesis family: global or hemispheric pial-curvature summaries for the global ACC panels, pial MeanCurv ROIs for the ACC surface family, and DKT GrayVol or DKT thickness families where appropriate.

To compare quiet-hour accelerometry against the active-hour analog, RA, and IS across anatomy families, ROI-wise absolute correlation coefficients were summarized within each family and compared using Friedman tests followed by planned paired Wilcoxon signed-rank contrasts. Re-identification analyses used leave-one-night-out subject identification. We compared a daily RA baseline with scalar nighttime microstructure models and richer nightly ACC and ACC+gravity feature sets.

## Results
### A. Behavioral definition and independence of the final metrics
Figure 1 establishes the behavioral logic of the final measures. Daily accelerometry and gravity curves showed stable day-night organization while preserving clear individual differences in nighttime structure. In raw examples, accelerometry captured dynamic movement amplitude, whereas gravity often made rhythmic orientation changes during active periods more visually explicit. The final metric schematics emphasized this distinction: `still_run_max_fraction_abs` highlighted the longest quiet-hour low-motion run within a recording, whereas `qh_grav_instability_mean_nights` summarized how quiet-hour orientation instability varied across nights.

Across subjects, the two nighttime phenotypes were only weakly related (r = 0.205, p = 0.144; n = 52), indicating partial independence rather than redundancy. Neither metric showed a strong age or sex effect. For `still_run_max_fraction_abs`, age was not significant (r = -0.133, p = 0.349), and the male-female difference was small (male mean 0.0116, female mean 0.0107; p = 0.475). For `qh_grav_instability_mean_nights`, age was also null (r = -0.113, p = 0.424), and the sex contrast was not significant (male mean 0.00535, female mean 0.00459; p = 0.215). These null demographic effects support the interpretation of the main microstructure metrics as behavioral phenotypes rather than simple demographic proxies.

### B. Primary quiet-hour ACC result: pial curvature
Figure 2 is the main result of the paper. At the global level, quiet-hour accelerometry microstructure showed a positive association with pial-surface mean curvature. Global MeanCurv correlated with `still_run_max_fraction_abs` at r = 0.471 (p = 5.62 x 10^-4, q = 0.00168; n = 50). The effect was present in both hemispheres but stronger on the left (left: r = 0.503, p = 2.01 x 10^-4, q = 0.00120; right: r = 0.423, p = 0.00221, q = 0.00441).

Parcel-level analyses showed that the global effect was accompanied by strong regional associations rather than diffuse noise. The strongest pial-curvature association localized to left precuneus, where `still_run_max_fraction_abs` correlated at r = 0.663 (p = 1.59 x 10^-7, q = 1.08 x 10^-5). A second frontal exemplar in left rostralmiddlefrontal cortex was also significant (r = 0.515, p = 1.29 x 10^-4, q = 0.00220). The surface map showed a coherent corrected geometry pattern that included left precuneus, right cuneus, left medial orbitofrontal cortex, left rostralmiddlefrontal cortex, left superior parietal cortex, bilateral insula, isthmus cingulate, superior frontal cortex, and lateral occipital cortex.

### C. Benchmark comparison against active-hour control, RA, and IS
The benchmark comparison is central to interpretation. The active-hour analog did not reproduce the global ACC finding (global MeanCurv r = -0.202, p = 0.160, q = 0.192), arguing against the idea that generic movement style drives the geometry association. RA retained some pial-curvature signal but was weaker than the quiet-hour metric, whereas IS was weaker still.

Across the pial-curvature family, mean absolute correlation was 0.312 for the quiet-hour ACC metric, 0.153 for the active-hour analog, 0.261 for RA, and 0.202 for IS. The four-way comparison was significant (Friedman p = 2.02 x 10^-12). Planned contrasts favored the quiet-hour metric over the active-hour analog (p = 1.35 x 10^-9) and over RA (p = 0.00667). The pial-curvature FDR hit count showed the same pattern: 37 significant ROIs for the quiet-hour metric, 0 for the active-hour analog, and 13 for RA. Together, the global, ROI-level, family-level, and FDR-count results indicate that state-specific quiet-hour microstructure captures pial-curvature variance more strongly than standard circadian summary metrics.

Whole-brain screening reinforced this comparison. Across 7,328 FreeSurfer features, neither RA nor IS produced any corrected discoveries. RA yielded several uncorrected trends, but all whole-brain corrected q values were non-significant. IS was weaker still.

### D. Curvature specificity versus thickness and volume
The quiet-hour ACC effect was selective to cortical geometry rather than a generic cortical anatomy correlate. In the thickness family, effect sizes were small and did not show the same nighttime advantage. In the gray-volume family, RA was numerically larger on average than the ACC still-run metric, and no corrected ACC volume effects emerged.

The hybrid comparison across pial MeanCurv, DKT ThickAvg, and DKT GrayVol sharpened this point further. All seven q < 0.05 ACC discoveries in the 192-feature hybrid screen were in pial MeanCurv. Mean absolute correlation differed strongly across morphometric families (Kruskal p = 2.28 x 10^-19), with curvature exceeding thickness and volume (0.312 vs 0.108 and 0.125). The main ACC finding is therefore best described as a specific pial-geometry result.

### E. Secondary gravity result
Figure 3 provides a secondary extension rather than a co-equal headline result. The gravity-derived phenotype did not produce corrected global or hemispheric effects, although the uncorrected direction favored global and right-hemisphere gray volume. At the parcel level, however, `qh_grav_instability_mean_nights` showed a focused right-cingulate GrayVol signature. Under DKT-scoped correction, higher instability was associated with larger right caudalanteriorcingulate gray volume (r = 0.575, p = 1.27 x 10^-5, q = 0.00237) and larger right rostralanteriorcingulate gray volume (r = 0.501, p = 2.09 x 10^-4, q = 0.0194). The active-hour gravity control was null.

This result supports the idea that nighttime structure is multidimensional: accelerometry-defined quiescence emphasized pial curvature, whereas gravity-derived instability emphasized a narrower gray-volume pattern. Because the ACC and gravity phenotypes were only weakly coupled, the gravity analysis is most useful here as evidence for partial complementarity rather than as a second primary claim.

### F. Re-identification as supporting evidence
Figure 4 asks whether nighttime microstructure also preserves subject-specific information better than RA. The 24-hour median-split curves are descriptive, but they are consistent with the idea that nighttime microstructure captures structured variation in the morning rise that is not well indexed by broad circadian summary measures.

The stronger supporting test is re-identification. A daily RA predictor was only weakly above chance (top-1 accuracy 0.0347, top-3 0.1108, top-5 0.1780; chance top-1 0.0192; median true rank 22). Scalar nighttime metrics were modest, but richer nighttime feature sets performed much better. ACC-rich features reached top-1 accuracy 0.1637, and rich ACC+gravity features reached 0.1808, with top-3 and top-5 accuracies of 0.3464 and 0.4283, respectively. These results do not establish anatomical specificity by themselves, but they support the broader interpretation that night-specific microstructure preserves more structured individual information than RA.

## Discussion
The main finding of this study is that nighttime quiescence microstructure derived from long-duration accelerometry shows stronger associations with cortical geometry than conventional circadian summary metrics. The quiet-hour accelerometry phenotype was associated with global and hemispheric pial MeanCurv, produced strong parcel-level effects in precuneus and allied cortex, and outperformed the active-hour analog, RA, and IS within the pial-curvature family. Across 7,328 FreeSurfer features, RA and IS produced no corrected discoveries, underscoring that the primary geometry result is not simply a restatement of standard circadian summaries.

This matters because the distinctive strength of continuous wearable recordings may lie in state-specific parsing rather than in increasingly reliable 24-hour summary scores. RA and IS remain useful descriptors of day-level organization, but they pool across biologically different states. The present results suggest that this pooling attenuates the anatomy-relevant signal carried by nighttime quiescence. Quiet-hour accelerometry appears to preserve a dimension of behavior that is only partially represented in broad circadian metrics.

The morphometric specificity is also important. The strongest associations were with pial-surface curvature rather than thickness or gray volume. That selectivity argues against a generic interpretation in which any nighttime metric would correlate similarly with any cortical measure. Instead, the data are consistent with the idea that consolidated nighttime quiescence aligns most naturally with cortical geometry, particularly in posterior association regions including precuneus.

The gravity and re-identification analyses provide supporting context. Gravity-derived inter-night instability showed a narrower right-cingulate GrayVol pattern and was only weakly related to the ACC quiescence metric, suggesting partial complementarity across wearable channels. Re-identification results likewise indicate that nighttime microstructure retains more person-specific information than RA. These analyses strengthen the paper, but they remain secondary to the central ACC-versus-RA/IS geometry result.

Several limitations should be kept in view. The imaging sample was moderate, sleep was not staged, and the strongest inferences come from hypothesis-family-specific FDR scopes rather than a single omnibus correction across all possible morphometric features. These choices are appropriate to the present question but will benefit from replication. Future work should test whether staged sleep, larger imaging samples, and independent cohorts reproduce the same quiet-hour curvature pattern and further clarify how nighttime microstructure relates to distinct cortical morphometric families.

## Conclusion
State-specific parsing of long-duration wearable recordings reveals cortical geometry associations that are not captured as clearly by conventional circadian summary metrics. In this dataset, a quiet-hour accelerometry measure of consolidated stillness outperformed RA, IS, and active-hour control analyses for mapping pial curvature, while a secondary gravity metric identified a narrower complementary gray-volume effect. These findings support the use of nighttime microstructure as a neuroimaging-relevant phenotype rather than relying exclusively on broad day-level summaries.

## Data Availability
Data are available from the corresponding author upon reasonable request.
"""


def set_page_number(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = p.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_end)


def markdown_to_docx(text: str, out_path: Path) -> None:
    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Inches(1)
    sec.bottom_margin = Inches(1)
    sec.left_margin = Inches(1)
    sec.right_margin = Inches(1)
    set_page_number(sec)

    for line in text.splitlines():
        if line.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(line[2:].strip())
            r.bold = True
            r.font.size = Pt(15)
        elif line.strip() == "Sanaz Ghaffari, Ahmad Bahmani, Arian Yavari, and Russell Butler":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(line.strip())
            r.font.size = Pt(11)
        elif line.strip() == "Department of Computer Science, Bishop's University, 2600 College St, Sherbrooke, Quebec J1M 1Z7, Canada":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(line.strip())
            r.font.size = Pt(10)
        elif line.startswith("## "):
            p = doc.add_paragraph()
            p.style = "Heading 1"
            r = p.add_run(line[3:].strip())
            r.bold = True
        elif not line.strip():
            doc.add_paragraph()
        else:
            p = doc.add_paragraph()
            p.paragraph_format.line_spacing = 2.0
            p.paragraph_format.space_after = Pt(3)
            if not line.startswith("["):
                p.paragraph_format.first_line_indent = Inches(0.3)
            p.add_run(line)
    doc.save(out_path)


def main() -> None:
    src = SRC_MD.read_text(encoding="utf-8", errors="replace")
    if "## References" not in src:
        raise RuntimeError("Could not find references section in source manuscript.")
    refs = src.split("## References", 1)[1].strip()
    text = BODY.strip() + "\n\n## References\n\n" + refs + "\n"
    OUTDIR.mkdir(parents=True, exist_ok=True)
    MD_OUT.write_text(text, encoding="utf-8")
    markdown_to_docx(text, DOCX_OUT)


if __name__ == "__main__":
    main()
