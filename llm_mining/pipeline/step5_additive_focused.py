"""Step 5. Additive-focused searches (Supplementary Note 1, "Component ranking and library construction";
"Additive-focused" rows of Supplementary Table 1).

One query template (queries/additive_focused.yaml) is filled once per additive class with natural-polymer,
film-form and class-level terms; no query names a specific material. Each query is retrieved and filtered as in
step 1 (without the keyword prefilter), and the articles are screened for eligibility with the same model: three
passes with the lenses of prompts/additive_focused_screening.md and the two-of-three rule of step 2.

    python pipeline/step5_additive_focused.py --out-dir out/step5 [--classes plasticizers oxide_fillers] [--mock]

Outputs: queries.csv (the query of each class), records.jsonl, removed.csv, votes.jsonl, screened.csv (as in step 2,
with the class) and materials.csv (the class members named in the eligible articles, taken from the "include"
answers, in the format of step 3, for the counts of step 4).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm  # noqa: E402
import step1_retrieve as step1  # noqa: E402
import step2_screen as step2  # noqa: E402


def or_terms(terms: list[str]) -> str:
    return " OR ".join(f'"{t}"' if re.search(r"[\s-]", t) else t for t in terms)


def build_queries(cfg: dict, classes: list[str]) -> list[dict]:
    """The filled query and the retrieval settings of each class."""
    out = []
    for key in classes:
        c = cfg["classes"][key]
        query = llm.fill(cfg["template"], natural_polymer_terms=or_terms(cfg["natural_polymer_terms"]),
                         film_terms=or_terms(cfg["film_terms"]), additive_class_terms=or_terms(c["terms"]))
        retrieval = {**cfg["retrieval"], **{k: c[k] for k in ("from_year", "to_year") if k in c}}
        out.append({"class": key, "label": c["label"], "terms": c["terms"], "query": query, "retrieval": retrieval})
    return out


def class_members(rows: list[dict], votes: list[dict], records: dict[str, dict], key: str) -> list[dict]:
    """Class members named in the "include" answers of the eligible articles, one row per article and name."""
    eligible = {r["doi"] for r in rows if r["eligible"] == "yes"}
    out = {}
    for v in votes:
        if v["doi"] not in eligible or v["decision"] != "include":
            continue
        for name in v["matched_additives"]:
            if not llm.verbatim(name, records[v["doi"]]):
                continue
            evidence = next((s for s in v["evidence_sentences"] if name.lower() in s.lower()), "")
            out.setdefault((v["doi"], llm.norm_name(name)), {
                "doi": v["doi"], "surface_form": name, "canonical_full_name": llm.norm_name(name),
                "broad_class": key, "role": None, "evidence_sentence": evidence, "support": "name", "runs": ""})
    return list(out.values())


def main() -> None:
    ap = argparse.ArgumentParser(description="Step 5: additive-focused searches and their screening.")
    ap.add_argument("--config", default=llm.ROOT / "queries/additive_focused.yaml")
    ap.add_argument("--filters", default=llm.ROOT / "queries/record_filters.yaml")
    ap.add_argument("--classes", nargs="+", help="additive classes to search (default: all in --config)")
    ap.add_argument("--per-query", type=int, help="records kept per query (default: per_query in --config)")
    ap.add_argument("--prompt", default=llm.ROOT / "prompts/additive_focused_screening.md")
    ap.add_argument("--schema", default=llm.ROOT / "schemas/additive_focused_screening.schema.json")
    ap.add_argument("--batch-size", type=int, default=5, help="articles per request")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--mock", action="store_true", help="synthetic records and canned answers from examples/")
    a = ap.parse_args()

    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    filters = step1.load_filters(a.filters)
    all_records, all_removed, all_votes, all_rows, all_members = [], [], [], [], []
    queries = build_queries(cfg, a.classes or list(cfg["classes"]))
    for q in queries:
        print(f"== {q['class']}: {q['query']}")
        limit = a.per_query or q["retrieval"]["per_query"]
        records, removed = step1.retrieve([(q["class"], q["query"])], q["retrieval"], limit, filters, a.mock)
        fills = {"additive_class": q["label"], "additive_class_terms": ", ".join(q["terms"])}
        votes = step2.screen(records, a.prompt, a.schema, "additive_focused_screening", a.batch_size, a.mock, fills)
        rows = [{**r, "class": q["class"]} for r in step2.consensus(records, votes)]
        all_members += class_members(rows, votes, {r["doi"]: r for r in records}, q["class"])
        all_records += [{**r, "class": q["class"]} for r in records]
        all_removed += [{**r, "class": q["class"]} for r in removed]
        all_votes += [{**v, "class": q["class"]} for v in votes]
        all_rows += rows
        print(f"{q['class']}: {sum(r['eligible'] == 'yes' for r in rows)} of {len(rows)} articles eligible")

    llm.write_csv(a.out_dir / "queries.csv", [{**q, **q["retrieval"]} for q in queries],
                  ["class", "label", "query", "from_year", "to_year", "per_query"])
    llm.write_jsonl(a.out_dir / "records.jsonl", all_records)
    llm.write_csv(a.out_dir / "removed.csv", all_removed, ["class", "doi", "title", "reason"])
    llm.write_jsonl(a.out_dir / "votes.jsonl", all_votes)
    llm.write_csv(a.out_dir / "screened.csv", all_rows,
                  ["class", "doi", "title", *step2.LENSES, "n_include", "eligible"])
    llm.write_csv(a.out_dir / "materials.csv", all_members,
                  ["doi", "surface_form", "canonical_full_name", "broad_class", "role", "evidence_sentence",
                   "support", "runs"])
    n_unique = len({r["doi"] for r in all_rows if r["eligible"] == "yes"})
    print(f"{n_unique} unique eligible articles; {len(all_members)} class-member records -> {a.out_dir}")


if __name__ == "__main__":
    main()
