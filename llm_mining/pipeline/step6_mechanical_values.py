"""Step 6. Extraction of mechanical values (Supplementary Note 1, "Reported mechanical properties"; Template 3).

Template 3 is run over the eligible articles, each given with its title, abstract and the materials found in step 3.
Each value is then checked: its evidence sentence must appear verbatim in the title or abstract; absolute values are
parsed (single values, ranges, bounds, values with an uncertainty) and converted to MPa (strength, modulus) or %
(elongation at break); relative changes are kept but not converted. The materials linked to a value are kept only if
they were found in that article, and with --merge and --families they are also mapped to their families.

    python pipeline/step6_mechanical_values.py --records out/step1/prefiltered.jsonl \
        --eligible out/step2/screened.csv --materials out/step3/materials.csv --out-dir out/step6 [--mock]

Output: values.csv, one row per value, with check = ok, relative_value, unit_not_recognized, value_not_parsed or
evidence_not_verbatim; value_min and value_max (in MPa or %) are filled for the rows that are ok.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm  # noqa: E402

GROUP = {"tensile_strength": "strength", "ultimate_tensile_strength": "strength", "youngs_modulus": "modulus",
         "tensile_modulus": "modulus", "elongation_at_break": "elongation"}
TO_MPA = {"pa": 1e-6, "kpa": 1e-3, "mpa": 1.0, "gpa": 1e3, "n/mm2": 1.0, "nmm-2": 1.0, "psi": 6.894757e-3,
          "ksi": 6.894757}
FIELDS = ["doi", "property", "group", "value", "unit", "value_type", "value_min", "value_max", "normalized_unit",
          "formulation", "sample_scope", "materials", "families", "evidence_sentence", "check"]


def parse_value(text: str | None) -> tuple[float, float] | None:
    """(min, max) of a value as written: '38.5', '12.5 ± 1.4', '>30', '10–20', '1,200', '3.5 × 10−5'."""
    s = (text or "").replace("\u2212", "-")
    sci = re.search(r"(\d+(?:\.\d+)?)\s*[x\u00d7]\s*10\s*\^?\s*([-\u2013]?)\s*(\d+)", s)
    if sci:
        v = float(sci.group(1)) * 10 ** (-int(sci.group(3)) if sci.group(2) else int(sci.group(3)))
        return v, v
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s.split("\u00b1")[0])
    s = re.sub(r"(?<=\d),(?=\d)", ".", s)
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", s)]
    if len(nums) == 1:
        return nums[0], nums[0]
    if len(nums) == 2 and re.search(r"\d\s*(?:-|\u2013|\u2014|to|~)\s*\d", s):
        return min(nums), max(nums)
    return None


def factor(unit: str | None, group: str) -> float | None:
    """Factor to MPa (strength, modulus) or % (elongation); None for an unrecognized unit."""
    u = re.sub(r"\s+", "", (unit or "").lower()).replace("\u00b2", "2").replace("\u2212", "-")
    return (1.0 if u == "%" else None) if group == "elongation" else TO_MPA.get(u)


def check_value(e: dict, rec: dict) -> dict:
    row = {**e, "group": GROUP[e["property"]], "check": "ok"}
    f, parsed = factor(e["unit"], row["group"]), parse_value(e["value"])
    if not llm.verbatim(e["evidence_sentence"], rec):
        row["check"] = "evidence_not_verbatim"
    elif e["value_type"] == "relative":
        row["check"] = "relative_value"
    elif f is None:
        row["check"] = "unit_not_recognized"
    elif parsed is None:
        row["check"] = "value_not_parsed"
    else:
        row.update(value_min=round(parsed[0] * f, 6), value_max=round(parsed[1] * f, 6),
                   normalized_unit="%" if row["group"] == "elongation" else "MPa")
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description="Step 6: mechanical values (Template 3), checks and unit conversion.")
    ap.add_argument("--records", type=Path, required=True, help="prefiltered.jsonl of step 1")
    ap.add_argument("--eligible", type=Path, nargs="+", required=True, help="screened.csv of step 2")
    ap.add_argument("--materials", type=Path, required=True, help="materials.csv of step 3")
    ap.add_argument("--merge", type=Path, help="merge table of step 4 (optional, for the families column)")
    ap.add_argument("--families", type=Path, help="family table of step 4 (optional)")
    ap.add_argument("--prompt", default=llm.ROOT / "prompts/template_3_mechanical.md")
    ap.add_argument("--schema", default=llm.ROOT / "schemas/template_3_mechanical.schema.json")
    ap.add_argument("--batch-size", type=int, default=5, help="articles per request")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--mock", action="store_true", help="canned answers from examples/ instead of the model")
    a = ap.parse_args()

    dois = llm.eligible_dois(a.eligible)
    found: dict[str, list[str]] = {}
    for r in llm.read_csv(a.materials):
        name = r["canonical_full_name"] or r["surface_form"]
        if name not in found.setdefault(llm.norm_doi(r["doi"]), []):
            found[llm.norm_doi(r["doi"])].append(name)
    articles = [{**r, "materials": found.get(r["doi"], [])} for r in llm.read_jsonl(a.records) if r["doi"] in dois]
    merge = ({llm.norm_name(r["name"]): llm.norm_name(r["merged_name"]) for r in llm.read_csv(a.merge)}
             if a.merge else {})
    family = {llm.norm_name(r["merged_name"]): r["family"] for r in llm.read_csv(a.families)} if a.families else {}

    prompt, _ = llm.load_prompt(a.prompt)
    schema = llm.load_json(a.schema)
    by_doi = {r["doi"]: r for r in articles}
    rows = []
    for batch in llm.batches(articles, a.batch_size):
        text = llm.fill(prompt, articles=llm.articles_block(batch))
        for e in llm.call_llm(text, schema, task="template_3_mechanical", ids=[r["doi"] for r in batch], mock=a.mock):
            doi = llm.norm_doi(e["doi"])
            if doi not in by_doi:
                continue
            listed = {llm.norm_name(m) for m in by_doi[doi]["materials"]}
            linked = [m for m in e["materials"] if llm.norm_name(m) in listed]
            names = {merge.get(llm.norm_name(m), llm.norm_name(m)) for m in linked}
            row = check_value({**e, "doi": doi}, by_doi[doi])
            row.update(materials="; ".join(linked),
                       families="; ".join(sorted({family[n] for n in names if n in family})))
            rows.append(row)
    llm.write_csv(a.out_dir / "values.csv", rows, FIELDS)
    checks = Counter(r["check"] for r in rows)
    ok = Counter(r["group"] for r in rows if r["check"] == "ok")
    print(f"{len(rows)} values from {len(articles)} eligible articles; checks: {dict(checks)}; "
          f"converted: {dict(ok)} -> {a.out_dir}")


if __name__ == "__main__":
    main()
