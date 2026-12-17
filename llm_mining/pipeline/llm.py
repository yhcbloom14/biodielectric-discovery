"""Shared helpers of the pipeline: the LLM call, prompt templates and file input/output.

call_llm() sends one filled prompt to Claude Opus 4.8 (claude-opus-4-8; Anthropic) through the Anthropic Messages
API and returns the entries of the reply, whose JSON is constrained to the output schema of the template
(schemas/). It needs the anthropic package and ANTHROPIC_API_KEY. With mock=True it returns the canned answers of
examples/mock_llm_answers.json instead, so that the demo runs offline, without an API key.
"""
from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
MODEL = "claude-opus-4-8"
EFFORT = "xhigh"
MAX_TOKENS = 64000
SYSTEM = "You follow the task instructions in the user message exactly."


def call_llm(prompt: str, schema: dict, *, task: str, variant: str = "*", ids: list[str] | tuple = (),
             mock: bool = False) -> list[dict]:
    """One request; returns the list of entries ("records") of the JSON reply."""
    if mock:
        book = load_json(EXAMPLES / "mock_llm_answers.json")[task]
        answers = book.get(variant, book.get("*", {}))
        return [entry for i in ids for entry in answers.get(i, [])]
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("Set ANTHROPIC_API_KEY to call the model, or run with --mock.")
    import anthropic

    client = anthropic.Anthropic()
    with client.messages.stream(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM,
        thinking={"type": "adaptive"},
        output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": schema}},
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        message = stream.get_final_message()
    if message.stop_reason != "end_turn":
        raise RuntimeError(f"reply stopped with {message.stop_reason!r} (request {message._request_id})")
    text = next(block.text for block in message.content if block.type == "text")
    return json.loads(text)["records"]


def load_prompt(path) -> tuple[str, dict[str, str]]:
    """Prompt text (everything above the first '---' line) and the lens texts ('### name' sections) below it."""
    text = Path(path).read_text(encoding="utf-8")
    prompt, _, rest = text.partition("\n---\n")
    lenses = re.findall(r"^### (\S+)\n(.*?)(?=^### |\Z)", rest, flags=re.M | re.S)
    return prompt.strip() + "\n", {name: body.strip() for name, body in lenses}


def fill(template: str, **values: str) -> str:
    """Replace every {name} placeholder in one pass; fails if a placeholder has no value."""
    missing = set(re.findall(r"\{([a-z_]+)\}", template)) - set(values)
    if missing:
        raise ValueError(f"no value for placeholders {sorted(missing)}")
    return re.sub(r"\{([a-z_]+)\}", lambda m: str(values[m.group(1)]), template)


def articles_block(records: list[dict]) -> str:
    """The {articles} text: DOI, title and abstract of each article (and its materials, when given)."""
    parts = []
    for r in records:
        lines = [f"DOI: {r['doi']}", f"Title: {r['title']}", f"Abstract: {r['abstract']}"]
        if "materials" in r:
            lines.append("Materials: " + ("; ".join(r["materials"]) or "none found"))
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def batches(items: list, size: int):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def norm_doi(doi: str | None) -> str:
    return re.sub(r"^https?://(dx\.)?doi\.org/", "", (doi or "").strip().lower())


def norm_name(name: str | None) -> str:
    return " ".join((name or "").lower().split())


def verbatim(snippet: str | None, record: dict) -> bool:
    """True when the snippet occurs in the title or abstract (whitespace-normalized, case-insensitive)."""
    snippet = norm_name(snippet)
    return bool(snippet) and snippet in norm_name(record["title"] + " " + record["abstract"])


def eligible_dois(paths) -> set[str]:
    """DOIs marked eligible in one or more screening tables (step 2 or step 5)."""
    return {norm_doi(r["doi"]) for p in paths for r in read_csv(p) if r["eligible"] == "yes"}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def read_csv(path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows: list[dict], fields: list[str]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
