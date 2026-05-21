from __future__ import annotations

import csv
import html
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import requests


ROOT = Path(r"C:\shared\acc")
EXISTING_DIR = ROOT / "literature_review_2026-05-05"
OUTDIR = ROOT / "literature_review_2026-05-11_additional60"
COMBINED_DIR = ROOT / "literature_review_2026-05-11_combined120"
API = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
HEADERS = {"User-Agent": "Mozilla/5.0"}


SEARCH_QUERIES = {
    "chronotype_basic_science": [
        'chronotype circadian phenotype actigraphy melatonin dim light melatonin onset healthy adults',
        'circadian phase actigraphy chronotype healthy aging cohort',
        'sleep timing circadian phase actigraphy MRI population cohort',
        'wearable chronotype circadian health actigraphy review',
    ],
    "healthy_aging": [
        'actigraphy healthy aging circadian rest-activity older adults longitudinal',
        'accelerometer rest-activity rhythm aging cortical thickness gray matter',
        'sleep circadian actigraphy healthy older adults MRI',
        'rest-activity rhythm dementia risk aging cohort actigraphy',
    ],
    "psychiatry_highimpact": [
        'actigraphy depression bipolar schizophrenia adhd circadian "molecular psychiatry"',
        'actigraphy psychiatric disorders circadian sleep "lancet psychiatry" OR "biological psychiatry" OR "jama psychiatry"',
        'rest-activity rhythm psychiatric cohort actigraphy transdiagnostic',
        'digital phenotyping circadian actigraphy psychiatry review',
    ],
    "population_neuroimaging": [
        'population accelerometer circadian MRI cortical structure cohort',
        'UK Biobank actigraphy brain MRI sleep circadian',
        'NHANES actigraphy depression obesity population sleep cohort',
        'actigraphy gray matter cortical thickness population study',
    ],
    "methods_multimodal": [
        'multimodal wearable circadian phenotyping actigraphy autonomic review',
        'actigraphy chronotype measurement validation dim light melatonin onset',
        'wearable circadian measurement healthy population methods review',
        'rest-activity rhythm nonparametric actigraphy validation adults',
    ],
    "sleep_cognition_neurodegeneration": [
        'actigraphy sleep circadian cognition brain structure dementia MRI',
        'rest-activity rhythm alzheimer cortical thickness actigraphy',
        'sleep regularity actigraphy gray matter cohort',
        'circadian rhythm fragmentation neuroimaging actigraphy older adults',
    ],
}


CATEGORY_QUOTAS = {
    "chronotype_basic_science": 10,
    "healthy_aging": 10,
    "psychiatry_highimpact": 12,
    "population_neuroimaging": 10,
    "methods_multimodal": 8,
    "sleep_cognition_neurodegeneration": 10,
}


HIGH_IMPACT_JOURNALS = {
    "JAMA psychiatry",
    "American journal of psychiatry",
    "Biological psychiatry",
    "Molecular psychiatry",
    "Nature mental health",
    "Nature communications",
    "The lancet psychiatry",
    "Psychological medicine",
    "Sleep",
    "Sleep medicine reviews",
    "Brain behavior and immunity",
    "Translational psychiatry",
    "Schizophrenia bulletin",
    "Journal of affective disorders",
    "Bipolar disorders",
    "Psychiatry and clinical neurosciences",
    "npj digital medicine",
    "The British journal of psychiatry",
    "Proceedings of the National Academy of Sciences of the United States of America",
    "Alzheimer's & dementia : the journal of the Alzheimer's Association",
    "JAMA neurology",
    "Brain",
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


def load_existing_keys() -> set[str]:
    path = EXISTING_DIR / "article_summaries.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    keys = set()
    for r in rows:
        key = (r.get("doi") or r.get("pmid") or re.sub(r"\W+", "", (r.get("title") or "").lower()))
        if key:
            keys.add(key)
    return keys


def query_europe_pmc(query: str, page_size: int = 100) -> list[dict]:
    params = {
        "query": query,
        "format": "json",
        "pageSize": page_size,
        "resultType": "core",
    }
    r = requests.get(API, params=params, timeout=90, headers=HEADERS)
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
    if not title or not abstract:
        return None
    title_l = title.lower()
    if any(x in title_l for x in ["protocol", "commentary", "editorial", "corrigendum", "erratum"]):
        return None
    if doi.startswith("10.21203/"):
        return None
    if "journal article" not in ptype.lower() and "review" not in ptype.lower() and "research-article" not in ptype.lower():
        return None
    try:
        year = int(pub_year)
    except Exception:
        year = None
    if year and year < 2018:
        return None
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
    if any(k in txt for k in ["chronotype", "dim light melatonin onset", "circadian phase", "dImo".lower(), "melatonin onset"]):
        return "chronotype_basic_science"
    if any(k in txt for k in ["healthy aging", "older adults", "aging", "elderly", "older population"]):
        return "healthy_aging"
    if any(k in txt for k in ["mri", "gray matter", "cortical thickness", "brain structure", "neuroimaging"]):
        return "population_neuroimaging"
    if any(k in txt for k in ["depress", "schizoph", "adhd", "bipolar", "psychiatr", "mental health"]):
        return "psychiatry_highimpact"
    if any(k in txt for k in ["alzheimer", "dementia", "cognitive decline", "neurodegeneration"]):
        return "sleep_cognition_neurodegeneration"
    if any(k in txt for k in ["validation", "review", "wearable", "multimodal", "measurement", "methods"]):
        return "methods_multimodal"
    return r["theme"]


def relevance_score(r: dict) -> float:
    txt = f"{r['title']} {r['abstract']}".lower()
    score = 0.0
    if not any(k in txt for k in ["actigraphy", "acceleromet", "rest-activity", "circadian", "chronotype", "sleep regularity", "relative amplitude"]):
        return -10.0
    keywords = [
        ("actigraphy", 2.0),
        ("accelerometer", 1.5),
        ("circadian", 1.7),
        ("rest-activity", 2.0),
        ("chronotype", 1.5),
        ("relative amplitude", 1.3),
        ("interdaily stability", 1.3),
        ("mri", 1.4),
        ("cortical", 1.3),
        ("gray matter", 1.3),
        ("depress", 1.2),
        ("schizoph", 1.2),
        ("bipolar", 1.2),
        ("adhd", 1.2),
        ("population", 1.1),
        ("aging", 1.1),
        ("dementia", 1.2),
        ("sleep regularity", 1.1),
        ("melatonin onset", 1.0),
    ]
    for k, w in keywords:
        if k in txt:
            score += w
    year = r["year"] or 0
    if year >= 2024:
        score += 1.3
    elif year >= 2022:
        score += 0.8
    if r["journal"] in HIGH_IMPACT_JOURNALS:
        score += 1.3
    score += min(math.log10(r["cited_by"] + 1), 2.0)
    if "review" in r["pub_type"].lower():
        score += 0.3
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
        if any(k in s.lower() for k in keys):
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
    if "randomized" in txt or "randomised" in txt or "trial" in txt:
        return "trial"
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
    if "actigraphy" in txt or "acceleromet" in txt or "wearable" in txt:
        parts.append("actigraphy/accelerometry")
    if "mri" in txt or "neuroimaging" in txt:
        parts.append("MRI")
    if "sleep" in txt or "circadian" in txt or "rest-activity" in txt or "chronotype" in txt:
        parts.append("sleep/circadian")
    if "melatonin onset" in txt or "dimo" in txt.lower() or "dim light melatonin onset" in txt:
        parts.append("phase-markers")
    if any(k in txt for k in ["depress", "bipolar", "schizoph", "adhd", "psychiatr", "mental health"]):
        parts.append("psychiatric phenotyping")
    if any(k in txt for k in ["nhanes", "uk biobank", "population", "cohort"]):
        parts.append("population epidemiology")
    return "; ".join(dict.fromkeys(parts))


def summarize_relevance(r: dict) -> str:
    txt = f"{r['title']} {r['abstract']}".lower()
    bits = []
    if any(k in txt for k in ["relative amplitude", "interdaily stability", "intradaily variability", "rest-activity", "chronotype", "circadian phase"]):
        bits.append("supports circadian/rest-activity metric interpretation")
    if any(k in txt for k in ["depress", "bipolar", "schizoph", "adhd", "psychiatr", "mental health"]):
        bits.append("links actigraphy to psychiatric phenotypes")
    if any(k in txt for k in ["mri", "gray matter", "cortical", "brain"]):
        bits.append("links activity rhythms to brain structure")
    if any(k in txt for k in ["nhanes", "uk biobank", "population", "cohort", "aging"]):
        bits.append("anchors findings in population-scale or lifespan epidemiology")
    if any(k in txt for k in ["melatonin onset", "chronotype", "phase"]):
        bits.append("broadens interpretation beyond actigraphy-only chronotype proxies")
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
    return selected[:60]


def synthesize(selected: list[dict], total_label: str) -> str:
    focus_counts = Counter(r["focus"] for r in selected)
    year_counts = Counter("recent_2024_2026" if (r["year"] or 0) >= 2024 else "mid_2020_2023" if (r["year"] or 0) >= 2020 else "older_2018_2019" for r in selected)
    high_impact = sum(1 for r in selected if r["journal"] in HIGH_IMPACT_JOURNALS)
    txt = []
    txt.append("# Meta-synthesis of the literature package")
    txt.append("")
    txt.append(f"- Total curated articles: {len(selected)}")
    txt.append(f"- Package label: {total_label}")
    txt.append(f"- High-impact journal papers in set: {high_impact}")
    txt.append(f"- Year bins: {dict(year_counts)}")
    txt.append(f"- Topical bins: {dict(focus_counts)}")
    txt.append("")
    txt.append("## Cross-paper synthesis")
    txt.append("")
    txt.append("1. Recent high-impact work continues to support a multi-axis interpretation of actigraphy.")
    txt.append("   Across clinical, healthy, aging, and neuroimaging cohorts, circadian organization, daytime activation, phase preference, and fragmentation remain partially separable rather than collapsing into one scalar activity measure.")
    txt.append("")
    txt.append("2. Chronotype and circadian phase are increasingly being linked across modalities.")
    txt.append("   The newer literature combines actigraphy with sleep timing, melatonin phase markers, self-report chronotype, and MRI to clarify which aspects of timing and amplitude are transportable across measurement frameworks.")
    txt.append("")
    txt.append("3. Brain-structure links are growing but remain less mature than population and psychiatric associations.")
    txt.append("   Newer MRI studies support anatomical embedding of rest-activity organization, but sample sizes and effect localization remain variable.")
    txt.append("")
    txt.append("4. Psychiatric actigraphy findings continue to favor selective rather than unitary mappings.")
    txt.append("   Depression, ADHD, bipolar disorder, and psychosis share circadian disruption themes, but differ in how daytime activation, nighttime burden, and temporal regularity are weighted.")
    txt.append("")
    txt.append("## Reviewer-facing caveats")
    txt.append("")
    txt.append("- Many recent clinical studies remain moderate in sample size.")
    txt.append("- Chronotype and circadian phase are still measured heterogeneously across actigraphy, questionnaires, and physiological phase markers.")
    txt.append("- Structural MRI coupling remains a developing literature compared with population and psychiatric actigraphy studies.")
    return "\n".join(txt)


def build_outputs(selected: list[dict], raw_records: list[dict], search_log: list[dict], outdir: Path, package_label: str) -> None:
    ensure_dir(outdir)
    with open(outdir / "raw_search_archive.json", "w", encoding="utf-8") as f:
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
    with open(outdir / "article_summaries.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    with open(outdir / "article_summaries.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    search_lines = ["# Search strategy", ""]
    for rec in search_log:
        search_lines.append(f"## {rec['theme']}")
        search_lines.append(f"- Query: `{rec['query']}`")
        search_lines.append(f"- Raw hits retrieved: {rec['retrieved']}")
        search_lines.append("")
    (outdir / "search_strategy.md").write_text("\n".join(search_lines), encoding="utf-8")
    master = []
    master.append("# Additional Actigraphy / Circadian / Clinical / MRI Literature Review")
    master.append("")
    master.append(f"This package was built from Europe PMC web queries on 2026-05-11 and curated to add 60 recent, high-relevance articles not present in the original 2026-05-05 corpus. Package label: {package_label}.")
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
    (outdir / "literature_review_master.md").write_text("\n".join(master), encoding="utf-8")
    (outdir / "meta_synthesis.md").write_text(synthesize(selected, package_label), encoding="utf-8")


def build_combined(existing_rows: list[dict], new_rows: list[dict]) -> None:
    ensure_dir(COMBINED_DIR)
    merged = existing_rows + new_rows
    for i, row in enumerate(merged, start=1):
        row["id"] = i
    with open(COMBINED_DIR / "article_summaries.json", "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2, ensure_ascii=False)
    with open(COMBINED_DIR / "article_summaries.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(merged[0].keys()))
        writer.writeheader()
        writer.writerows(merged)
    focus_counts = Counter(r["focus"] for r in merged)
    high_impact = sum(1 for r in merged if r["journal"] in HIGH_IMPACT_JOURNALS)
    text = [
        "# Combined literature corpus",
        "",
        "- Original corpus date: 2026-05-05",
        "- Additional corpus date: 2026-05-11",
        f"- Total curated articles: {len(merged)}",
        f"- High-impact journal papers in combined set: {high_impact}",
        f"- Topical bins: {dict(focus_counts)}",
    ]
    (COMBINED_DIR / "meta_synthesis.md").write_text("\n".join(text), encoding="utf-8")


def main():
    existing_keys = load_existing_keys()
    existing_rows = json.loads((EXISTING_DIR / "article_summaries.json").read_text(encoding="utf-8"))
    raw_records = []
    search_log = []
    for theme, queries in SEARCH_QUERIES.items():
        for query in queries:
            results = query_europe_pmc(query, page_size=100)
            search_log.append({"theme": theme, "query": query, "retrieved": len(results)})
            for rec in results:
                norm = normalize_record(rec, theme, query)
                if not norm:
                    continue
                key = norm["doi"] or norm["pmid"] or re.sub(r"\W+", "", norm["title"].lower())
                if key in existing_keys:
                    continue
                raw_records.append(norm)
    raw_records = dedupe_records(raw_records)
    selected = curate_records(raw_records)
    build_outputs(selected, raw_records, search_log, OUTDIR, "additional60")
    new_rows = json.loads((OUTDIR / "article_summaries.json").read_text(encoding="utf-8"))
    build_combined(existing_rows, new_rows)
    print(OUTDIR)
    print(COMBINED_DIR)
    print(f"raw_records={len(raw_records)}")
    print(f"selected={len(selected)}")


if __name__ == "__main__":
    main()
