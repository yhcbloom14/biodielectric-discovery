"""Step 3. Extraction of materials in two independent runs (Supplementary Note 1, "LLM-assisted literature mining";
Template 2).

Template 2 is run twice, independently, over all articles of the prefiltered set (titles and abstracts only). The
two runs are merged as their union, one record per article and material name, and a record is kept only when its
supporting sentence, or for a record without one the material name, appears verbatim in the title or abstract.

    python pipeline/step3_extract_materials.py --records out/step1/prefiltered.jsonl --out-dir out/step3 [--mock]

Outputs: runs.jsonl (every entry of both runs) and materials.csv (the union after the verbatim check, with the runs
that found each record and the kind of verbatim support).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm  # noqa: E402

RUNS = ("run1", "run2")
FIELDS = ["doi", "surface_form", "canonical_full_name", "broad_class", "role", "evidence_sentence"]


def support(entry: dict, rec: dict) -> str:
    """'sentence' or 'name' when the entry is supported verbatim by the title or abstract, else ''."""
    if (entry.get("evidence_sentence") or "").strip():
        return "sentence" if llm.verbatim(entry["evidence_sentence"], rec) else ""
    return "name" if llm.verbatim(entry.get("surface_form"), rec) else ""


def union(records: list[dict], entries: list[dict]) -> tuple[list[dict], int]:
    """One record per (article, material name): the first candidate with verbatim support, from either run."""
    by_doi = {r["doi"]: r for r in records}
    groups: dict[tuple[str, str], list[dict]] = {}
    for e in entries:
        key = (e["doi"], llm.norm_name(e.get("canonical_full_name") or e.get("surface_form")))
        if key[0] in by_doi and key[1]:
            groups.setdefault(key, []).append(e)
    kept, dropped = [], 0
    for (doi, _), candidates in sorted(groups.items()):
        chosen = next((e for e in candidates if support(e, by_doi[doi])), None)
        if chosen is None:
            dropped += 1
            continue
        kept.append({**{f: chosen.get(f) for f in FIELDS}, "support": support(chosen, by_doi[doi]),
                     "runs": ";".join(sorted({e["run"] for e in candidates}))})
    return kept, dropped


def main() -> None:
    ap = argparse.ArgumentParser(description="Step 3: two-run material extraction (Template 2), union, verbatim check.")
    ap.add_argument("--records", type=Path, required=True, help="prefiltered.jsonl of step 1")
    ap.add_argument("--prompt", default=llm.ROOT / "prompts/template_2_materials.md")
    ap.add_argument("--schema", default=llm.ROOT / "schemas/template_2_materials.schema.json")
    ap.add_argument("--batch-size", type=int, default=5, help="articles per request")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--mock", action="store_true", help="canned answers from examples/ instead of the model")
    a = ap.parse_args()

    records = llm.read_jsonl(a.records)
    prompt, _ = llm.load_prompt(a.prompt)
    schema = llm.load_json(a.schema)
    entries = []
    for run in RUNS:
        n_before = len(entries)
        for batch in llm.batches(records, a.batch_size):
            text = llm.fill(prompt, articles=llm.articles_block(batch))
            reply = llm.call_llm(text, schema, task="template_2_materials", variant=run,
                                 ids=[r["doi"] for r in batch], mock=a.mock)
            entries += [{**e, "doi": llm.norm_doi(e["doi"]), "run": run} for e in reply]
        print(f"{run}: {len(entries) - n_before} entries")
    kept, dropped = union(records, entries)
    llm.write_jsonl(a.out_dir / "runs.jsonl", entries)
    llm.write_csv(a.out_dir / "materials.csv", kept, FIELDS + ["support", "runs"])
    both = sum(";" in r["runs"] for r in kept)
    print(f"union: {len(kept)} records kept ({both} found in both runs), {dropped} without verbatim support "
          f"dropped; {len({llm.norm_name(r['canonical_full_name']) for r in kept})} distinct names -> {a.out_dir}")


if __name__ == "__main__":
    main()
