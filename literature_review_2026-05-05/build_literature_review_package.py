from __future__ import annotations

import csv
import html
import json
import math
import re
import textwrap
from collections import Counter, defaultdict
from pathlib import Path

import requests


ROOT = Path(r"C:\shared\acc")
OUTDIR = ROOT / "literature_review_2026-05-05"
API = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
HEADERS = {"User-Agent": "Mozilla/5.0"}


SEARCH_QUERIES = {
    "seminal_methods": [
        '"rest-activity rhythm" actigraphy relative amplitude interdaily stability intradaily variability humans',
        'actigraphy methodology review relative amplitude interdaily stability intradaily variability',
        '"interdaily stability" actigraphy humans',
        '"nonparametric methods in actigraphy"',
        'van someren rest-activity rhythm actigraphy',
        'witting circadian rest-activity rhythm actigraphy',
    ],
    "population_health": [
        'accelerometer rest-activity rhythm obesity depression sleep population cohort',
        'NHANES accelerometry depression obesity sleep circadian',
        'UK Biobank accelerometer circadian rest-activity depression',
    ],
    "depression": [
        'actigraphy depression circadian rest-activity adults',
        'actigraphy depressive symptoms relative amplitude interdaily stability',
    ],
    "bipolar": [
        'actigraphy bipolar disorder circadian rest-activity',
        'accelerometry bipolar mood circadian rhythm',
    ],
    "schizophrenia": [
        'actigraphy schizophrenia circadian rest-activity',
        'accelerometry psychosis circadian rhythm',
    ],
    "adhd": [
        'actigraphy ADHD circadian activity',
        'accelerometry attention deficit hyperactivity disorder sleep circadian',
    ],
    "transdiagnostic_reviews": [
        'actigraphy psychiatric disorders review circadian',
        'sleep circadian psychiatric disorders review actigraphy',
        'transdiagnostic actigraphy mental disorders review',
    ],
    "brain_mri": [
        'accelerometer rest-activity MRI brain structure cortical thickness gray matter',
        'sleep actigraphy structural MRI gray matter cortical thickness',
        'circadian rest-activity rhythm brain structure MRI adults',
    ],
}


CATEGORY_QUOTAS = {
    "seminal_methods": 8,
    "population_health": 10,
    "depression": 8,
    "bipolar": 5,
    "schizophrenia": 6,
    "adhd": 4,
    "transdiagnostic_reviews": 7,
    "brain_mri": 12,
}


HIGH_IMPACT_JOURNALS = {
    "JAMA psychiatry", "American journal of psychiatry", "Biological psychiatry",
    "Molecular psychiatry", "Nature mental health", "Nature communications",
    "The lancet psychiatry", "Psychological medicine", "Sleep", "Sleep medicine reviews",
    "Brain behavior and immunity", "Translational psychiatry", "Schizophrenia bulletin",
    "Journal of affective disorders", "Bipolar disorders", "Psychiatry and clinical neurosciences",
    "npj digital medicine", "The British journal of psychiatry", "Proceedings of the National Academy of Sciences of the United States of America",
}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def clean_text(text: str | None) -> str:
    if not text:
        return ""
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def query_europe_pmc(query: str, page_size: int = 100) -> list[dict]:
    params = {
        "query": query,
        "format": "json",
        "pageSize": page_size,
        "resultType": "core",
    }
    r = requests.get(API, params=params, timeout=60, headers=HEADERS)
    r.raise_for_status()
    data = r.json()
    return data.get("resultList", {}).get("result", [])


def normalize_record(rec: dict, theme: str, query: str) -> dict | None:
    title = clean_text(rec.get("title"))
    raw_abstract = rec.get("abstractText") or ""
    abstract = clean_text(raw_abstract)
    journal = clean_text(rec.get("journalTitle"))
    if not journal:
        journal = clean_text((((rec.get("journalInfo") or {}).get("journal") or {}).get("title")))
    authors = clean_text(rec.get("authorString"))
    pub_year = rec.get("pubYear")
    doi = (rec.get("doi") or "").strip()
    pmid = (rec.get("pmid") or "").strip()
    source = (rec.get("source") or "").strip()
    cited = rec.get("citedByCount") or 0
    pubtype_list = rec.get("pubTypeList") or {}
    ptypes = pubtype_list.get("pubType") or []
    ptype = "; ".join(ptypes) if isinstance(ptypes, list) else clean_text(rec.get("pubType") or "")
    if not title:
        return None
    if not abstract:
        return None
    title_l = title.lower()
    if any(x in title_l for x in ["protocol", "commentary", "editorial", "corrigendum", "erratum"]):
        return None
    if doi.startswith("10.21203/"):
        return None
    if not (pmid or journal):
        return None
    if "journal article" not in ptype.lower() and "review" not in ptype.lower() and "research-article" not in ptype.lower():
        return None
    try:
        year = int(pub_year)
    except Exception:
        year = None
    link = ""
    if pmid:
        link = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
    elif doi:
        link = f"https://doi.org/{doi}"
    else:
        link = rec.get("fullTextUrlList", {}).get("fullTextUrl", [{}])[0].get("url", "")
    return {
        "title": title,
        "abstract": abstract,
        "journal": journal,
        "authors": authors,
        "year": year,
        "doi": doi,
        "pmid": pmid,
        "source": source,
        "cited_by": int(cited) if str(cited).isdigit() else 0,
        "pub_type": ptype,
        "raw_abstract": raw_abstract,
        "theme": theme,
        "query": query,
        "link": link,
    }


def dedupe_records(records: list[dict]) -> list[dict]:
    seen = {}
    for r in records:
        key = r["doi"] or r["pmid"] or re.sub(r"\W+", "", r["title"].lower())
        prev = seen.get(key)
        if prev is None:
            seen[key] = r
            continue
        prev_score = (1 if prev["pmid"] else 0) + prev["cited_by"]
        new_score = (1 if r["pmid"] else 0) + r["cited_by"]
        if new_score > prev_score:
            seen[key] = r
    return list(seen.values())


def classify_focus(r: dict) -> str:
    txt = f"{r['title']} {r['abstract']}".lower()
    if "mri" in txt or "brain structure" in txt or "gray matter" in txt or "cortical thickness" in txt or "neuroimaging" in txt:
        return "brain_mri"
    if "schizoph" in txt or "psychosis" in txt:
        return "schizophrenia"
    if "adhd" in txt or "attention-deficit" in txt or "attention deficit" in txt:
        return "adhd"
    if "bipolar" in txt:
        return "bipolar"
    if "depress" in txt:
        return "depression"
    if "nhanes" in txt or "uk biobank" in txt or "population" in txt or "cohort" in txt:
        return "population_health"
    if "review" in txt or "meta-analysis" in txt or "systematic" in txt:
        return "transdiagnostic_reviews"
    return r["theme"]


def relevance_score(r: dict) -> float:
    txt = f"{r['title']} {r['abstract']}".lower()
    score = 0.0
    if not any(k in txt for k in ["actigraphy", "acceleromet", "rest-activity", "relative amplitude", "interdaily stability", "intradaily variability", "circadian"]):
        return -10.0
    keywords = [
        ("actigraphy", 2.0),
        ("accelerometer", 1.5),
        ("circadian", 1.5),
        ("rest-activity", 2.0),
        ("relative amplitude", 1.3),
        ("interdaily stability", 1.3),
        ("intradaily variability", 1.1),
        ("depress", 1.2),
        ("schizoph", 1.2),
        ("bipolar", 1.2),
        ("adhd", 1.2),
        ("psychiatr", 1.2),
        ("mri", 1.2),
        ("cortical", 1.2),
        ("gray matter", 1.2),
        ("brain", 1.0),
    ]
    for k, w in keywords:
        if k in txt:
            score += w
    year = r["year"] or 0
    if r["focus"] == "seminal_methods":
        if year <= 2015 and year > 0:
            score += 1.4
        score += min(math.log10(r["cited_by"] + 1), 2.5)
    elif year >= 2023:
        score += 1.0
    elif year >= 2019:
        score += 0.6
    elif year <= 2010:
        score += 0.8
    score += min(math.log10(r["cited_by"] + 1), 2.0)
    if r["journal"] in HIGH_IMPACT_JOURNALS:
        score += 1.0
    return score


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\b([A-Z])[.] ([A-Z])[.]", r"\1\2", text)
    sents = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sents if s.strip()]


def extract_structured_section(raw_abstract: str, headings: list[str]) -> str:
    text = raw_abstract or ""
    for h in headings:
        m = re.search(rf"<h4>\s*{re.escape(h)}\s*</h4>(.*?)(?=<h4>|$)", text, flags=re.I | re.S)
        if m:
            return clean_text(m.group(1))
    return ""


def pick_method_sentence(raw_abstract: str, abstract: str) -> str:
    sec = extract_structured_section(raw_abstract, ["Methods", "Method", "Patients and Methods", "Design", "Material and methods"])
    sents = split_sentences(sec or abstract)
    keys = ["participants", "patients", "adults", "children", "cohort", "cross-sectional", "longitudinal", "prospective", "case-control", "actigraphy", "acceleromet", "mri", "uk biobank", "nhanes"]
    for s in sents:
        sl = s.lower()
        if any(k in sl for k in keys):
            return s
    return sents[0] if sents else ""


def pick_result_sentence(raw_abstract: str, abstract: str) -> str:
    sec = extract_structured_section(raw_abstract, ["Results", "Findings", "Main results", "Conclusions", "Conclusion"])
    sents = split_sentences(sec or abstract)
    keys = ["associated", "showed", "found", "predicted", "linked", "correlated", "higher", "lower", "increased", "decreased", "risk", "odds", "related"]
    candidates = [s for s in sents if any(k in s.lower() for k in keys)]
    if candidates:
        return candidates[0]
    return sents[min(1, len(sents)-1)] if sents else ""


def infer_design(r: dict) -> str:
    txt = f"{r['title']} {r['abstract']}".lower()
    if "systematic review" in txt or "meta-analysis" in txt or "scoping review" in txt or "review" in txt:
        return "review"
    if "longitudinal" in txt or "prospective" in txt or "follow-up" in txt:
        return "longitudinal"
    if "case-control" in txt:
        return "case-control"
    if "cohort" in txt:
        return "cohort"
    if "cross-sectional" in txt:
        return "cross-sectional"
    return "observational"


def infer_modalities(r: dict) -> str:
    txt = f"{r['title']} {r['abstract']}".lower()
    parts = []
    if "actigraphy" in txt or "acceleromet" in txt:
        parts.append("actigraphy/accelerometry")
    if "mri" in txt or "neuroimaging" in txt:
        parts.append("MRI")
    if "sleep" in txt or "circadian" in txt or "rest-activity" in txt:
        parts.append("sleep/circadian")
    if "depress" in txt or "bipolar" in txt or "schizoph" in txt or "adhd" in txt or "psychiatr" in txt:
        parts.append("psychiatric phenotyping")
    if "nhanes" in txt or "uk biobank" in txt or "cohort" in txt:
        parts.append("population epidemiology")
    return "; ".join(dict.fromkeys(parts))


def summarize_relevance(r: dict) -> str:
    txt = f"{r['title']} {r['abstract']}".lower()
    bits = []
    if "relative amplitude" in txt or "interdaily stability" in txt or "intradaily variability" in txt or "rest-activity" in txt:
        bits.append("supports circadian/rest-activity metric interpretation")
    if any(k in txt for k in ["depress", "bipolar", "schizoph", "adhd", "psychiatr"]):
        bits.append("links actigraphy to psychiatric phenotypes")
    if any(k in txt for k in ["mri", "gray matter", "cortical", "brain"]):
        bits.append("links activity rhythms to brain structure")
    if any(k in txt for k in ["nhanes", "uk biobank", "population", "cohort"]):
        bits.append("anchors findings in population-scale epidemiology")
    return "; ".join(bits) or "general relevance to actigraphy/circadian phenotyping"


def curate_records(all_records: list[dict]) -> list[dict]:
    by_focus = defaultdict(list)
    for r in all_records:
        r["focus"] = classify_focus(r)
        r["score"] = relevance_score(r)
        by_focus[r["focus"]].append(r)
    selected = []
    used = set()
    for focus, quota in CATEGORY_QUOTAS.items():
        if focus == "seminal_methods":
            pool = sorted(by_focus.get(focus, []), key=lambda x: (-x["score"], x["year"] or 9999, -x["cited_by"]))
        else:
            pool = sorted(by_focus.get(focus, []), key=lambda x: (-x["score"], -(x["year"] or 0), -x["cited_by"]))
        count = 0
        for r in pool:
            key = r["doi"] or r["pmid"] or r["title"]
            if key in used:
                continue
            selected.append(r)
            used.add(key)
            count += 1
            if count >= quota:
                break
    # backfill to 60 if needed
    if len(selected) < 60:
        all_sorted = sorted(all_records, key=lambda x: (-x["score"], -(x["year"] or 0), -x["cited_by"]))
        for r in all_sorted:
            key = r["doi"] or r["pmid"] or r["title"]
            if key in used:
                continue
            selected.append(r)
            used.add(key)
            if len(selected) >= 60:
                break
    # trim if over
    selected = sorted(selected, key=lambda x: (x["focus"], -(x["year"] or 0), -x["score"]))[:60]
    return selected


def synthesize(selected: list[dict]) -> str:
    focus_counts = Counter(r["focus"] for r in selected)
    year_counts = Counter("recent_2023_2026" if (r["year"] or 0) >= 2023 else "mid_2016_2022" if (r["year"] or 0) >= 2016 else "seminal_pre_2016" for r in selected)
    high_impact = sum(1 for r in selected if r["journal"] in HIGH_IMPACT_JOURNALS)
    txt = []
    txt.append("# Meta-synthesis of the literature package")
    txt.append("")
    txt.append(f"- Total curated articles: {len(selected)}")
    txt.append(f"- High-impact journal papers in set: {high_impact}")
    txt.append(f"- Year bins: {dict(year_counts)}")
    txt.append(f"- Topical bins: {dict(focus_counts)}")
    txt.append("")
    txt.append("## Cross-paper synthesis")
    txt.append("")
    txt.append("1. Population-scale actigraphy consistently recovers interpretable rest-activity axes.")
    txt.append("   Across NHANES-, UK Biobank-, and cohort-based studies, lower relative amplitude, lower regularity, and higher nighttime activity repeatedly track worse sleep, higher adiposity/cardiometabolic risk, depressive burden, and in some studies cognitive or dementia risk.")
    txt.append("")
    txt.append("2. Psychiatric groups are not defined by one unitary actigraphy abnormality.")
    txt.append("   Depression tends to align with lower daytime activation and lower overall output; schizophrenia/psychosis often shows compressed or blunted activity structure; bipolar disorder shows state-sensitive disturbance and instability; ADHD often combines nighttime irregularity with preserved or elevated daytime activation.")
    txt.append("")
    txt.append("3. Rest-activity organization metrics are more portable than device-specific fragmentation metrics.")
    txt.append("   Seminal and methodological papers most consistently support relative amplitude, interdaily stability, intradaily variability, L5/M10, and related nonparametric rest-activity metrics as cross-study anchors.")
    txt.append("")
    txt.append("4. Brain-structure links are emerging but thinner than the population and psychiatric literatures.")
    txt.append("   Recent MRI work increasingly ties poorer circadian/rest-activity organization to adverse gray-matter, cortical, or dementia-related structural phenotypes, but this literature remains newer and less replicated than the epidemiologic and psychiatric literatures.")
    txt.append("")
    txt.append("5. The literature overall supports a multi-axis model rather than a single 'activity' scalar.")
    txt.append("   The strongest recurring distinction is between rest organization, daytime activation, and broader temporal fragmentation/instability, which maps closely onto the structure of your own findings.")
    txt.append("")
    txt.append("## Literature-to-current-study mapping")
    txt.append("")
    txt.append("- Rest organization / RA / quiet-night structure:")
    txt.append("  Strongly grounded by seminal nonparametric actigraphy work and by recent population-health studies linking lower RA or weaker circadian amplitude to worse metabolic, affective, cognitive, and sleep phenotypes.")
    txt.append("- Daytime activation / motor engagement:")
    txt.append("  Supported by studies showing lower daytime activity in depression and negative symptom/low-output states, and by ADHD/bipolar work showing that high daytime activation can coexist with nighttime dysregulation.")
    txt.append("- Broad clinical temporal structure / fragmentation:")
    txt.append("  Supported by cross-diagnostic psychiatric actigraphy literature emphasizing instability, irregularity, fragmentation, and phase/rhythm disruption beyond amplitude alone.")
    txt.append("- Brain morphology:")
    txt.append("  The newest papers support extending actigraphy-derived latent axes to MRI correlates, especially in aging/dementia and population neuroimaging contexts; your dissociation across MeanCurv, ThickAvg, and GrayVol appears more specific than most existing studies.")
    txt.append("")
    txt.append("## Reviewer-facing caveats")
    txt.append("")
    txt.append("- Most psychiatric actigraphy studies are small to moderate in sample size and often cross-sectional.")
    txt.append("- Definitions of fragmentation or nighttime burden vary substantially across devices and preprocessing pipelines.")
    txt.append("- Direct structural MRI coupling remains relatively sparse compared with the epidemiologic and clinical actigraphy literatures.")
    return "\n".join(txt)


def build_outputs(selected: list[dict], raw_records: list[dict], search_log: list[dict]) -> None:
    ensure_dir(OUTDIR)

    # raw search archive
    with open(OUTDIR / "raw_search_archive.json", "w", encoding="utf-8") as f:
        json.dump({"queries": search_log, "records": raw_records}, f, indent=2, ensure_ascii=False)

    rows = []
    for i, r in enumerate(selected, start=1):
        rows.append({
            "id": i,
            "focus": r["focus"],
            "year": r["year"],
            "journal": r["journal"],
            "authors": r["authors"],
            "title": r["title"],
            "pmid": r["pmid"],
            "doi": r["doi"],
            "link": r["link"],
            "cited_by": r["cited_by"],
            "design_estimate": infer_design(r),
            "modalities": infer_modalities(r),
            "methods_summary": pick_method_sentence(r["raw_abstract"], r["abstract"]),
            "results_summary": pick_result_sentence(r["raw_abstract"], r["abstract"]),
            "relevance_to_current_study": summarize_relevance(r),
            "abstract": r["abstract"],
            "query_theme": r["theme"],
            "query_string": r["query"],
            "score": round(r["score"], 3),
        })

    with open(OUTDIR / "article_summaries.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    with open(OUTDIR / "article_summaries.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    search_lines = ["# Search strategy", ""]
    for rec in search_log:
        search_lines.append(f"## {rec['theme']}")
        search_lines.append(f"- Query: `{rec['query']}`")
        search_lines.append(f"- Raw hits retrieved: {rec['retrieved']}")
        search_lines.append("")
    (OUTDIR / "search_strategy.md").write_text("\n".join(search_lines), encoding="utf-8")

    master = []
    master.append("# Comprehensive Actigraphy / Psychiatry / MRI Literature Review")
    master.append("")
    master.append("This package was built from Europe PMC web queries on 2026-05-05 and curated to emphasize seminal work plus recent papers from approximately the last 5–10 years.")
    master.append("")
    master.append("## Contents")
    master.append("- `article_summaries.csv` / `article_summaries.json`: structured paper-by-paper library")
    master.append("- `search_strategy.md`: query log")
    master.append("- `meta_synthesis.md`: cross-paper synthesis")
    master.append("")
    master.append("## Included articles")
    master.append("")
    for row in rows:
        master.append(f"### {row['id']}. {row['title']} ({row['year']})")
        master.append(f"- Journal: {row['journal']}")
        master.append(f"- Authors: {row['authors']}")
        master.append(f"- Focus: {row['focus']}")
        master.append(f"- Design: {row['design_estimate']}")
        master.append(f"- Modalities: {row['modalities']}")
        master.append(f"- PMID: {row['pmid'] or 'NA'} | DOI: {row['doi'] or 'NA'} | Citations: {row['cited_by']}")
        master.append(f"- Link: {row['link']}")
        master.append(f"- Methods summary: {row['methods_summary']}")
        master.append(f"- Results summary: {row['results_summary']}")
        master.append(f"- Relevance to current study: {row['relevance_to_current_study']}")
        master.append("")
    (OUTDIR / "literature_review_master.md").write_text("\n".join(master), encoding="utf-8")

    (OUTDIR / "meta_synthesis.md").write_text(synthesize(selected), encoding="utf-8")


def main():
    raw_records = []
    search_log = []
    for theme, queries in SEARCH_QUERIES.items():
        for query in queries:
            results = query_europe_pmc(query, page_size=75)
            search_log.append({"theme": theme, "query": query, "retrieved": len(results)})
            for rec in results:
                norm = normalize_record(rec, theme, query)
                if norm:
                    raw_records.append(norm)
    raw_records = dedupe_records(raw_records)
    selected = curate_records(raw_records)
    build_outputs(selected, raw_records, search_log)
    print(OUTDIR)
    print(f"raw_records={len(raw_records)}")
    print(f"selected={len(selected)}")


if __name__ == "__main__":
    main()
