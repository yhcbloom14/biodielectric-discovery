"""Step 2. Eligibility screening in three independent passes (Supplementary Note 1, "LLM-assisted literature
mining"; Template 1).

Every article is screened once with each lens of Template 1 (strict, high-recall, skeptical), in batches of
articles, using its title and abstract only. An article is eligible when at least two passes answer "include";
"uncertain" counts as excluded, and so does a missing answer.

    python pipeline/step2_screen.py --records out/step1/prefiltered.jsonl --out-dir out/step2 [--mock]

Outputs: votes.jsonl (one answer per article and pass, with a check that its evidence sentences are verbatim) and
screened.csv (the three answers, the number of "include" answers and eligible = yes or no).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm  # noqa: E402

LENSES = ("strict", "high-recall", "skeptical")
MIN_INCLUDE = 2


def screen(records: list[dict], prompt_file, schema_file, task: str, batch_size: int, mock: bool,
           fills: dict | None = None) -> list[dict]:
    """Run every lens over every batch; return one vote per article and lens."""
    prompt, lenses = llm.load_prompt(prompt_file)
    schema = llm.load_json(schema_file)
    votes = []
    for lens in LENSES:
        for batch in llm.batches(records, batch_size):
            text = llm.fill(prompt, lens=lenses[lens], **(fills or {}), articles=llm.articles_block(batch))
            ids = [r["doi"] for r in batch]
            reply = llm.call_llm(text, schema, task=task, variant=lens, ids=ids, mock=mock)
            answers = {llm.norm_doi(e["doi"]): e for e in reply}
            for rec in batch:
                e = answers.get(rec["doi"], {"decision": "missing", "reason_codes": [], "evidence_sentences": []})
                votes.append({**e, "doi": rec["doi"], "lens": lens,
                              "evidence_verbatim": all(llm.verbatim(s, rec) for s in e["evidence_sentences"])})
        print(f"{lens}: {sum(v['decision'] == 'include' for v in votes if v['lens'] == lens)} of {len(records)} "
              "answered include")
    return votes


def consensus(records: list[dict], votes: list[dict]) -> list[dict]:
    """Two-of-three rule: eligible when at least MIN_INCLUDE passes answer "include"."""
    answers: dict[str, dict[str, str]] = {}
    for v in votes:
        answers.setdefault(v["doi"], {})[v["lens"]] = v["decision"]
    rows = []
    for rec in records:
        a = answers.get(rec["doi"], {})
        n = sum(d == "include" for d in a.values())
        rows.append({"doi": rec["doi"], "title": rec["title"], **{lens: a.get(lens, "missing") for lens in LENSES},
                     "n_include": n, "eligible": "yes" if n >= MIN_INCLUDE else "no"})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Step 2: three-pass eligibility screening (Template 1).")
    ap.add_argument("--records", type=Path, required=True, help="prefiltered.jsonl of step 1")
    ap.add_argument("--prompt", default=llm.ROOT / "prompts/template_1_screening.md")
    ap.add_argument("--schema", default=llm.ROOT / "schemas/template_1_screening.schema.json")
    ap.add_argument("--batch-size", type=int, default=5, help="articles per request")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--mock", action="store_true", help="canned answers from examples/ instead of the model")
    a = ap.parse_args()

    records = llm.read_jsonl(a.records)
    votes = screen(records, a.prompt, a.schema, "template_1_screening", a.batch_size, a.mock)
    rows = consensus(records, votes)
    llm.write_jsonl(a.out_dir / "votes.jsonl", votes)
    llm.write_csv(a.out_dir / "screened.csv", rows, ["doi", "title", *LENSES, "n_include", "eligible"])
    n_yes = sum(r["eligible"] == "yes" for r in rows)
    n_one = sum(r["n_include"] == 1 for r in rows)
    print(f"{n_yes} eligible, {len(rows) - n_yes} excluded (of which {n_one} with one include) -> {a.out_dir}")


if __name__ == "__main__":
    main()
