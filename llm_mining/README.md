# llm_mining: LLM-assisted literature mining for the component library

A short, template-style version of the literature-mining pipeline of Supplementary Note 1, in six steps: OpenAlex
retrieval with record filters and a keyword prefilter; eligibility screening in three independent LLM passes;
extraction of materials in two independent runs; merging, family assignment and counting; the additive-focused
searches; and the extraction of abstract-reported mechanical values. The LLM is Claude Opus 4.8 (`claude-opus-4-8`;
Anthropic), called through the Anthropic Messages API with JSON output constrained to a schema. The prompts in
`prompts/` are the full prompts that Templates 1–3 of Supplementary Note 1 condense.

Summary counts, family rankings and mechanical-property distributions from the study are reported in Supplementary
Note 1, Supplementary Figs. 1–3 and Supplementary Tables 1 and 2. The validation workflow (Templates V1 and V2,
script checks and human reference-sample evaluation) is in `../llm_validation/`.

## Where it is used in the article

| Article item | Files |
|---|---|
| Main text, "Constructing the component library through LLM-assisted literature mining"; Fig. 2a; Methods, "LLM-assisted literature mining for component library construction" | whole folder |
| Supplementary Note 1, "LLM settings, prompt templates and validation": model and settings; "The full prompts, output schemas and scripts are available at" this folder | `pipeline/llm.py`, `prompts/`, `schemas/`, `pipeline/` |
| Supplementary Fig. 1 (workflow) | `pipeline/step1_retrieve.py` to `pipeline/step6_mechanical_values.py` |

Supplementary Note 1, step by step:

| Step (Supplementary Note 1) | Files |
|---|---|
| 1. Retrieval from OpenAlex with queries 1–4 (Supplementary Table 1): top-ranked English-language research articles, 2015–2026, with a DOI and an abstract; removal of duplicates, reviews and off-topic records; a natural-polymer and a film-form term in the title or abstract | `pipeline/step1_retrieve.py`, `queries/main_queries.yaml`, `queries/record_filters.yaml` |
| 2. Screening of titles and abstracts in three independent passes (Template 1; strict, high-recall and skeptical lenses); articles eligible in at least two passes are retained, and "uncertain" counts as excluded | `pipeline/step2_screen.py`, `prompts/template_1_screening.md`, `schemas/template_1_screening.schema.json` |
| 3. Extraction of material names with supporting sentences in two independent runs (Template 2), merged as their union; only records supported by verbatim text in the title or abstract are kept | `pipeline/step3_extract_materials.py`, `prompts/template_2_materials.md`, `schemas/template_2_materials.schema.json` |
| 4. Merging of synonyms and morphological forms, assignment of families (Supplementary Table 2), counts made by scripts, each material counted once per article, ranking (Supplementary Fig. 2) | `pipeline/step4_merge_and_count.py`; table formats in `examples/merge_table.csv`, `examples/family_table.csv` |
| 5. Additive-focused searches ("Additive-focused" rows of Supplementary Table 1), screened for eligibility with the same model; plasticizer, clay and oxide members counted in the unique articles of the main and additive-focused searches (Supplementary Fig. 2d–f) | `pipeline/step5_additive_focused.py`, `queries/additive_focused.yaml`, `prompts/additive_focused_screening.md`, `schemas/additive_focused_screening.schema.json`; counts with step 4 |
| 6. Tensile strength, elastic modulus and elongation at break reported in the abstracts, extracted with verbatim evidence (Template 3) and linked to their named materials ("Reported mechanical properties"; Supplementary Fig. 3) | `pipeline/step6_mechanical_values.py`, `prompts/template_3_mechanical.md`, `schemas/template_3_mechanical.schema.json` |

## Contents

| Path | Content |
|---|---|
| `queries/` | `main_queries.yaml` (queries 1–4 of Supplementary Table 1, verbatim, and the retrieval settings); `record_filters.yaml` (review and off-topic cues, including synthetic polymers named in the title, and the prefilter terms); `additive_focused.yaml` (one query template filled per additive class with class-level terms: plasticizers, clays and mineral fillers, oxide fillers) |
| `prompts/` | Template 1 with its three lenses, Template 2, Template 3 and the additive-focused screening prompt (one prompt for all classes; the class is filled in). Text in braces is filled in for each batch of articles |
| `schemas/` | JSON schemas of the model outputs, one per prompt (passed to the API as the output format) |
| `pipeline/` | one script per step and `llm.py` (the model call, prompt filling and file input/output) |
| `examples/` | synthetic demo inputs: `mock_openalex.json` (OpenAlex-style records with invented titles, abstracts and DOIs, prefix `10.0000`), `mock_llm_answers.json` (canned model answers for these records), and a few rows of a merge table and a family table. None of these are data of the study |

## System requirements

- Python ≥ 3.10 with the packages in `requirements.txt`; plain Python without operating-system-specific code; no
  special hardware.
- Without `--mock`: network access to the OpenAlex API (steps 1 and 5) and an Anthropic API key in
  `ANTHROPIC_API_KEY` (steps 2, 3, 5 and 6; usage is billed by Anthropic). `OPENALEX_API_KEY` and
  `OPENALEX_MAILTO` are sent to OpenAlex when set.
- The demo (`--mock`) needs neither network access nor an API key.

## Installation

```bash
python -m pip install -r requirements.txt
```

## Demo

Run from the `llm_mining/` folder. `--mock` reads the synthetic records and canned answers in `examples/`, so no
request leaves the computer.

```bash
python pipeline/step1_retrieve.py --mock --out-dir demo_output/step1
python pipeline/step2_screen.py --mock --records demo_output/step1/prefiltered.jsonl --out-dir demo_output/step2
python pipeline/step3_extract_materials.py --mock --records demo_output/step1/prefiltered.jsonl \
    --out-dir demo_output/step3
python pipeline/step4_merge_and_count.py --materials demo_output/step3/materials.csv \
    --eligible demo_output/step2/screened.csv --merge examples/merge_table.csv \
    --families examples/family_table.csv --out-dir demo_output/step4
python pipeline/step5_additive_focused.py --mock --out-dir demo_output/step5
python pipeline/step4_merge_and_count.py \
    --materials demo_output/step3/materials.csv demo_output/step5/materials.csv \
    --eligible demo_output/step2/screened.csv demo_output/step5/screened.csv \
    --merge examples/merge_table.csv --families examples/family_table.csv \
    --family Plasticizers --family "Clays and mineral fillers" --family "Inorganic oxides" \
    --out-dir demo_output/step4_additive_families
python pipeline/step6_mechanical_values.py --mock --records demo_output/step1/prefiltered.jsonl \
    --eligible demo_output/step2/screened.csv --materials demo_output/step3/materials.csv \
    --merge examples/merge_table.csv --families examples/family_table.csv --out-dir demo_output/step6
```

Expected output. Each step prints a one-line summary and writes its files to `demo_output/`. The synthetic records
are written so that each rule acts at least once:

- step 1: a record returned by two queries is merged; records without an abstract or outside 2015–2026, a review
  and two off-topic records (one with a synthetic polymer in its title) are listed in `removed.csv`; a record with
  no film-form term is left out of `prefiltered.jsonl`;
- step 2: `screened.csv` holds articles included in three, two, one and no passes; only the first two kinds are
  eligible;
- step 3: in `materials.csv`, a record found only by the second run is kept, a record whose supporting sentence is
  not in the abstract is dropped, and a record whose first run gave a non-verbatim sentence is kept with the
  sentence of the other run;
- step 4: `member_counts.csv` and `family_counts.csv` count eligible articles only, after the merge table is
  applied; a solvent, which has no family, appears in `unassigned.csv`;
- step 5: `queries.csv` shows the three filled queries; for the oxide class a record older than 2015 is kept
  (class years from 2005); an article that names only a class word is not eligible; `materials.csv` lists the
  class members of the eligible articles;
- step 4, second run: plasticizer and clay members counted over the unique eligible articles of both searches,
  each article once;
- step 6: `values.csv` with absolute values converted to MPa or %, a relative change kept with
  `check = relative_value`, and a linked material name that was not found for that article removed from the link.

## Instructions for use

```bash
export ANTHROPIC_API_KEY=...          # and optionally OPENALEX_API_KEY, OPENALEX_MAILTO
python pipeline/step1_retrieve.py --out-dir out/step1
python pipeline/step2_screen.py --records out/step1/prefiltered.jsonl --out-dir out/step2
python pipeline/step3_extract_materials.py --records out/step1/prefiltered.jsonl --out-dir out/step3
python pipeline/step4_merge_and_count.py --materials out/step3/materials.csv --eligible out/step2/screened.csv \
    --merge merge_table.csv --families family_table.csv --out-dir out/step4
python pipeline/step5_additive_focused.py --out-dir out/step5
python pipeline/step6_mechanical_values.py --records out/step1/prefiltered.jsonl \
    --eligible out/step2/screened.csv --materials out/step3/materials.csv --out-dir out/step6
```

- Inputs and outputs are JSON Lines and CSV files; each script's docstring lists its outputs, and `--help` lists
  its options (`--per-query`, `--batch-size`, `--prompt`, `--schema`, `--classes`, `--min-articles`, ...).
- Step 3 runs over all prefiltered articles, as in Supplementary Note 1; steps 4 and 6 use the eligible ones.
- The merge and family tables are drafted from `unassigned.csv` of step 4 (with LLM assistance) and approved by
  the authors; step 4 is then run again (the resulting family catalogue of the study is given in Supplementary Table 2).
- Model settings are constants in `pipeline/llm.py` (`MODEL`, `EFFORT`, `MAX_TOKENS`); each request carries one
  batch of articles (`--batch-size`, default 5), and the reply must match the schema of the prompt.
- New additive classes are added in `queries/additive_focused.yaml` (a label and class-level terms); the
  screening prompt takes the class from there.

## Licence

MIT, see LICENSE at the repository root.
