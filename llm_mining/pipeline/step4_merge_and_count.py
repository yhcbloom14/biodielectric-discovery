"""Step 4. Merging, family assignment and counting (Supplementary Note 1, "LLM-assisted literature mining" and
"Component ranking and library construction"; Supplementary Table 2).

Material names are mapped with a merge table (synonyms and morphological forms -> one name) and a family table
(name -> category and family). Both tables are drafted with LLM assistance and approved by the authors; the files in
examples/ show their format with a few rows. Counts are made over the eligible articles only, and an article counts
once per member and once per family.

    python pipeline/step4_merge_and_count.py --materials out/step3/materials.csv --eligible out/step2/screened.csv \
        --merge examples/merge_table.csv --families examples/family_table.csv --out-dir out/step4

Several --materials and --eligible files can be given (main and additive-focused searches, step 5); --family
restricts the counts to some families.

Outputs: member_counts.csv and family_counts.csv (ranked by the number of articles, with the share of all eligible
articles) and unassigned.csv (names without a family, with their article counts: synthetic polymers, names that are
not film components, and names still to be merged or assigned).
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Step 4: merge names, assign families and count articles.")
    ap.add_argument("--materials", type=Path, nargs="+", required=True, help="materials.csv of step 3 (and step 5)")
    ap.add_argument("--eligible", type=Path, nargs="+", required=True, help="screened.csv of step 2 (and step 5)")
    ap.add_argument("--merge", type=Path, required=True, help="CSV with columns name, merged_name")
    ap.add_argument("--families", type=Path, required=True, help="CSV with columns merged_name, category, family")
    ap.add_argument("--family", action="append", help="count only this family (repeatable)")
    ap.add_argument("--min-articles", type=int, default=5, help="threshold of the 'listed' column")
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()

    dois = llm.eligible_dois(a.eligible)
    merge = {llm.norm_name(r["name"]): llm.norm_name(r["merged_name"]) for r in llm.read_csv(a.merge)}
    family = {llm.norm_name(r["merged_name"]): r for r in llm.read_csv(a.families)}

    members, unassigned = set(), set()
    for path in a.materials:
        for r in llm.read_csv(path):
            doi = llm.norm_doi(r["doi"])
            if doi not in dois:
                continue
            name = llm.norm_name(r["canonical_full_name"] or r["surface_form"])
            name = merge.get(name, name)
            (members if name in family else unassigned).add((doi, name))
    if a.family:
        members = {(d, n) for d, n in members if family[n]["family"] in a.family}

    total = len(dois)
    member_n = Counter(name for _, name in members)
    family_dois: dict[str, set[str]] = defaultdict(set)
    category = {}
    for doi, name in members:
        family_dois[family[name]["family"]].add(doi)
        category[family[name]["family"]] = family[name]["category"]

    def share(n: int) -> float:
        return round(100 * n / total, 1) if total else 0.0

    member_rows = [{"category": family[m]["category"], "family": family[m]["family"], "member": m,
                    "n_articles": n, "share_pct": share(n), "listed": "yes" if n >= a.min_articles else "no"}
                   for m, n in sorted(member_n.items(), key=lambda kv: (-kv[1], kv[0]))]
    family_rows = [{"category": category[f], "family": f, "n_articles": len(d), "share_pct": share(len(d))}
                   for f, d in sorted(family_dois.items(), key=lambda kv: (-len(kv[1]), kv[0]))]
    other = Counter(name for _, name in unassigned)
    unassigned_rows = [{"name": n, "n_articles": k} for n, k in sorted(other.items(), key=lambda kv: (-kv[1], kv[0]))]

    llm.write_csv(a.out_dir / "member_counts.csv", member_rows,
                  ["category", "family", "member", "n_articles", "share_pct", "listed"])
    llm.write_csv(a.out_dir / "family_counts.csv", family_rows, ["category", "family", "n_articles", "share_pct"])
    llm.write_csv(a.out_dir / "unassigned.csv", unassigned_rows, ["name", "n_articles"])
    n_listed = sum(r["listed"] == "yes" for r in member_rows)
    print(f"{total} eligible articles; {len(member_rows)} members in {len(family_rows)} families; {n_listed} members "
          f"named in at least {a.min_articles} articles; {len(unassigned_rows)} names without a family -> {a.out_dir}")


if __name__ == "__main__":
    main()
