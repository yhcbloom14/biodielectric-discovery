# llm_validation: validation of the LLM literature mining

Templates and scripts for the four validation steps of Supplementary Note 1, with a small synthetic example. The
mining outputs (screening decisions, material records and mechanical values of the retained articles) are checked
by scripts (i), re-checked by a further model with Templates V1 and V2 (ii), tested for the robustness of the
reported claims (iii) and compared with a blinded human reference sample (iv). The further model is Claude Opus 4.8
(`claude-opus-4-8`), run independently of the mining pipeline and without seeing its screening decisions.

The validation protocol and summary metrics of the study are reported in Supplementary Note 1.

## Where it is used in the article

| Article item | Files |
|---|---|
| Supplementary Note 1, Validation (i) Script checks: material name in the title or abstract, supporting sentence verbatim, number/unit/range checks of the values, recount of every reported count | `validate/script_checks.py` |
| Validation (ii) Independent re-check: re-screening of all articles (Template V1) and re-check of every material record and value of the retained articles, with missed items listed with a verified quote (Template V2), without the pipeline's screening decisions | `validate/llm_check.py`, `prompts/` |
| Validation (iii) Robustness: rankings, shares and ranges recomputed without the rejected items and with the proposed items | `validate/robustness.py` |
| Validation (iv) Human reference sample: blinded, stratified sample of retained and excluded articles judged against the rules of Template V1; precision and recall with stratum weights | `validate/human_sample.py` |
| Validation table: agreement with the pipeline, articles judged unclear, retained articles judged not eligible, excluded articles judged eligible, material records judged film components, values confirmed | `validate/agreement.py` |
| Validation table: precision and recall against the human sample | `validate/human_sample.py` |
| Settings table, Validation: model; no tools; outputs checked against a schema, answers that still fail counted as unclear | `validate/llm_check.py` |
| "Templates V1 and V2 condense the validation prompts"; the system prompt restricting the model to the titles, abstracts and records given, without commands, files, web search or outside knowledge, and requiring verbatim quotes and JSON output matching a schema; "The full prompts, the system prompt, the schemas and the validation scripts are available at" this folder | `prompts/`, `validate/` |

## Contents

| Path | Content |
|---|---|
| `prompts/template_v1_eligibility.txt` | Full prompt of Template V1 (eligibility checklist C1–C3 with its rules); `{articles}` is filled with a batch of articles |
| `prompts/template_v2_record_check.txt` | Full prompt of Template V2 (record check and missed items) |
| `prompts/system.txt` | System prompt |
| `prompts/schema_v1_eligibility.json`, `prompts/schema_v2_record_check.json` | JSON schemas of the answers |
| `validate/script_checks.py` | (i) script checks and recount |
| `validate/llm_check.py` | (ii) Template V1 and V2 runs through the Anthropic Messages API, schema and quote checks; `--mock` for offline runs |
| `validate/robustness.py` | (iii) claims recomputed in three scenarios: as reported, without the rejected items, with the proposed items |
| `validate/human_sample.py` | (iv) `draw`: blinded form and key; `score`: stratum-weighted precision and recall |
| `validate/agreement.py` | Validation-table measures from the model's answers |
| `examples/articles.jsonl` | Ten synthetic articles (invented titles and abstracts, DOIs `10.0000/synthetic.N`) with pipeline decisions, material records and values |
| `examples/claims.json` | Example reported counts and claims (two rankings, a share, a range) |
| `examples/mock_answers.jsonl` | Model answers for the synthetic articles, used by `--mock` |
| `examples/human_labels.csv` | A filled human form for the demo sample |

Input format (`articles.jsonl`, one article per line): `doi`, `title`, `abstract`, `retained` (pipeline decision),
`records` (`record_id`, `name` as written, `member`, `family`, `sentence`) and `values` (`value_id`, `material`,
`family`, `property` as `tensile_strength`, `elastic_modulus` or `elongation_at_break`, `value`, `unit`). Members and
families are those assigned in `llm_mining` (merging and family assignment); records and values are given for the
retained articles.

## System requirements

- Python ≥ 3.9; the scripts use only the standard library.
- Live model calls only: the `anthropic` package (`requirements.txt`), an Anthropic API key in `ANTHROPIC_API_KEY`
  and network access. The demo needs neither.
- No special hardware.

## Installation

```bash
python -m pip install -r requirements.txt   # only needed for live model calls
```

## Demo

All steps run on `examples/` in `--mock` mode, without network access or an API key. From this folder:

```bash
python validate/script_checks.py --articles examples/articles.jsonl --claims examples/claims.json --out out
python validate/llm_check.py v1 --articles examples/articles.jsonl --out out/v1.jsonl \
    --mock examples/mock_answers.jsonl
python validate/llm_check.py v2 --articles examples/articles.jsonl --v1 out/v1.jsonl --out out/v2.jsonl \
    --mock examples/mock_answers.jsonl
python validate/agreement.py --articles examples/articles.jsonl --v1 out/v1.jsonl --v2 out/v2.jsonl \
    --out out/validation_table.csv
python validate/robustness.py --articles examples/articles.jsonl --v1 out/v1.jsonl --v2 out/v2.jsonl \
    --claims examples/claims.json --out out
python validate/human_sample.py draw --articles examples/articles.jsonl --n-retained 4 --n-excluded 4 --out out
python validate/human_sample.py score --articles examples/articles.jsonl --key out/human_key.csv \
    --labels examples/human_labels.csv --v1 out/v1.jsonl --out out
```

Expected output, in `out/` and on the console:
- `script_checks.py`: the shares of records and values that pass each check, and the recount against
  `examples/claims.json` (`records_checks.csv`, `values_checks.csv`, `recount.csv`). The synthetic data contain one
  record name that matches only when case is ignored, one supporting sentence that is not verbatim and one value
  whose number is not in the abstract.
- `llm_check.py`: one answer line per article (`v1.jsonl`: answers, quote checks and decision per article;
  `v2.jsonl`: answers per record and value, missed items with their quote check). The mock answers contain a
  retained article that fails C3, an excluded article that meets C1–C3, an article left unclear, a "yes" and a
  missed material whose quotes are not in the abstract, a record that is not a film component and two values with
  a "no".
- `agreement.py`: the measures of the validation table (`validation_table.csv`).
- `robustness.py`: whether each example claim holds in each scenario (`robustness_claims.csv`) and the rejected and
  proposed items (`robustness_items.csv`), including a proposed material that matches no recorded name.
- `human_sample.py`: the blinded form and its key (`human_form.csv`, `human_key.csv`), then the stratum-weighted
  precision and recall of the pipeline and of the model (`human_sample_metrics.csv`).

## Instructions for use

1. Build `articles.jsonl` from the mining outputs (format above) and write the reported counts and the claims to
   test in a claims file (format of `examples/claims.json`).
2. Run `script_checks.py` (i).
3. Set `ANTHROPIC_API_KEY` and run `llm_check.py v1`, then `llm_check.py v2 --v1 <v1 answers>` (ii), without
   `--mock`. Each request sends the system prompt and the template filled with a batch of articles (10 for V1,
   5 for V2) under neutral labels, in a fixed shuffled order; no tools are given and the reply is constrained to
   the schema. Defaults: `--model claude-opus-4-8`, adaptive thinking, `--effort xhigh`, `--retries 2`.
4. Run `agreement.py` and `robustness.py` (iii).
5. Run `human_sample.py draw` (iv), give `human_form.csv` to the reader without the key, and have the reader fill
   `label` (Y, N or U against the rules of Template V1) and, after re-reading the U items, `final_label`. Then run
   `human_sample.py score`.

## Licence

MIT, see `LICENSE` at the repository root.
