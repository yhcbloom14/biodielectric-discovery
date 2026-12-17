"""Step 1. Retrieval, record filters and keyword prefilter (Supplementary Note 1, "LLM-assisted literature mining";
queries 1-4 of Supplementary Table 1).

Each query of queries/main_queries.yaml is run in OpenAlex, keeping the highest-ranked English-language research
articles published from 2015 to 2026 that have a DOI and an abstract. Duplicates, reviews and off-topic records are
then removed (queries/record_filters.yaml), and the remaining records are kept when their title or abstract
contains both a natural-polymer term and a film-form term.

    python pipeline/step1_retrieve.py --out-dir out/step1 [--per-query 2500] [--mock]

Outputs: corpus.jsonl (records after removal of duplicates, reviews and off-topic records), prefiltered.jsonl
(records with both terms; the input of steps 2, 3 and 6) and removed.csv (DOI and reason of each removed record).
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm  # noqa: E402

OPENALEX = "https://api.openalex.org/works"


def compile_terms(terms: list[str]) -> list[re.Pattern]:
    """Case-insensitive patterns with word boundaries, hyphen or space between words and an optional plural."""
    out = []
    for term in terms:
        body = r"[\s\-\u2010-\u2014]*".join(map(re.escape, re.split(r"[\s-]+", term.strip())))
        out.append(re.compile(rf"(?<![A-Za-z0-9]){body}(?:s|es)?(?![A-Za-z0-9])", re.IGNORECASE))
    return out


def hits(patterns: list[re.Pattern], text: str) -> int:
    return sum(1 for p in patterns if p.search(text))


def load_filters(path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    rev, off, pre = cfg["review"], cfg["off_topic"], cfg["prefilter"]
    return {"review_title": compile_terms(rev["title_cues"]), "review_abstract": compile_terms(rev["abstract_cues"]),
            "off_title": compile_terms(off["title_cues"]), "off_abstract": compile_terms(off["abstract_cues"]),
            "in_scope": compile_terms(off["in_scope_terms"]), "min_hits": off["abstract_min_hits"],
            "synthetic_title": compile_terms(off["synthetic_matrix_title_cues"]),
            "natural_polymer": compile_terms(pre["natural_polymer_terms"]), "film": compile_terms(pre["film_terms"])}


def fetch(query_id: str, query: str, cfg: dict, limit: int, mock: bool = False) -> list[dict]:
    """The highest-ranked OpenAlex works of one query; OPENALEX_API_KEY and OPENALEX_MAILTO are sent if set."""
    if mock:
        return llm.load_json(llm.EXAMPLES / "mock_openalex.json").get(query_id, [])[:limit]
    import requests
    flt = (f"language:{cfg['language']},type:{cfg['type']},has_doi:{str(cfg['has_doi']).lower()},"
           f"has_abstract:{str(cfg['has_abstract']).lower()},publication_year:{cfg['from_year']}-{cfg['to_year']}")
    params = {"search": query, "filter": flt, "sort": "relevance_score:desc", "per-page": 200, "cursor": "*"}
    for key, env in (("api_key", "OPENALEX_API_KEY"), ("mailto", "OPENALEX_MAILTO")):
        if os.environ.get(env):
            params[key] = os.environ[env]
    works: list[dict] = []
    while params["cursor"] and len(works) < limit:
        response = requests.get(OPENALEX, params=params, timeout=60)
        response.raise_for_status()
        page = response.json()
        works += page["results"]
        params["cursor"] = page["meta"].get("next_cursor") if page["results"] else None
        time.sleep(0.2)
    return works[:limit]


def to_record(work: dict, query_id: str) -> dict:
    """Flat record; the abstract is rebuilt from OpenAlex's inverted index."""
    words = {i: w for w, positions in (work.get("abstract_inverted_index") or {}).items() for i in positions}
    return {"doi": llm.norm_doi(work.get("doi")), "openalex_id": work.get("id"), "title": work.get("title") or "",
            "abstract": " ".join(words[i] for i in sorted(words)), "year": work.get("publication_year"),
            "language": work.get("language"), "type": work.get("type"), "queries": [query_id]}


def removal_reason(rec: dict, f: dict, cfg: dict) -> str:
    title, abstract = rec["title"], rec["abstract"]
    if not (rec["doi"] and abstract and rec["language"] == cfg["language"] and rec["type"] == cfg["type"]
            and cfg["from_year"] <= (rec["year"] or 0) <= cfg["to_year"]):
        return "retrieval_filters"          # the OpenAlex filters, checked again here
    if hits(f["review_title"], title) or hits(f["review_abstract"], abstract):
        return "review"
    if hits(f["off_title"], title):
        return "off_topic"
    if not hits(f["in_scope"], f"{title} {abstract}") and hits(f["off_abstract"], abstract) >= f["min_hits"]:
        return "off_topic"
    if hits(f["synthetic_title"], title):
        return "off_topic_synthetic_matrix"
    return ""


def retrieve(queries: list[tuple[str, str]], cfg: dict, limit: int, filters: dict, mock: bool = False):
    """Run the queries, merge duplicates (same DOI) and remove reviews and off-topic records."""
    unique: dict[str, dict] = {}
    removed, n_raw = [], 0
    for query_id, query in queries:
        works = fetch(query_id, query, cfg, limit, mock)
        n_raw += len(works)
        print(f"{query_id}: {len(works)} records")
        for work in works:
            rec = to_record(work, query_id)
            key = rec["doi"] or rec["openalex_id"]
            if key not in unique:
                unique[key] = rec
            elif query_id not in unique[key]["queries"]:
                unique[key]["queries"].append(query_id)
    kept = []
    for rec in unique.values():
        if reason := removal_reason(rec, filters, cfg):
            removed.append({"doi": rec["doi"], "title": rec["title"], "reason": reason})
        else:
            kept.append(rec)
    print(f"{n_raw} records retrieved, {len(unique)} unique; removed: "
          + ", ".join(f"{r} {sum(x['reason'] == r for x in removed)}"
                      for r in ("retrieval_filters", "review", "off_topic", "off_topic_synthetic_matrix")))
    return kept, removed


def main() -> None:
    ap = argparse.ArgumentParser(description="Step 1: OpenAlex retrieval, record filters and keyword prefilter.")
    ap.add_argument("--queries", default=llm.ROOT / "queries/main_queries.yaml")
    ap.add_argument("--filters", default=llm.ROOT / "queries/record_filters.yaml")
    ap.add_argument("--per-query", type=int, help="records kept per query (default: per_query in --queries)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--mock", action="store_true", help="read examples/mock_openalex.json instead of OpenAlex")
    a = ap.parse_args()

    cfg = yaml.safe_load(Path(a.queries).read_text(encoding="utf-8"))
    filters = load_filters(a.filters)
    queries = [(q["id"], q["query"]) for q in cfg["queries"]]
    limit = a.per_query or cfg["retrieval"]["per_query"]
    corpus, removed = retrieve(queries, cfg["retrieval"], limit, filters, a.mock)
    prefiltered = [r for r in corpus if all(hits(filters[k], f"{r['title']} {r['abstract']}")
                                            for k in ("natural_polymer", "film"))]
    llm.write_jsonl(a.out_dir / "corpus.jsonl", corpus)
    llm.write_jsonl(a.out_dir / "prefiltered.jsonl", prefiltered)
    llm.write_csv(a.out_dir / "removed.csv", removed, ["doi", "title", "reason"])
    print(f"{len(corpus)} in the corpus, {len(prefiltered)} with a natural-polymer and a film-form term -> {a.out_dir}")


if __name__ == "__main__":
    main()
