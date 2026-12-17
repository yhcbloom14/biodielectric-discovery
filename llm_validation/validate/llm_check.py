"""Supplementary Note 1, Validation (ii): independent re-check of the mining outputs with Claude Opus 4.8.

v1: Template V1 re-screens every article. v2: Template V2 re-checks the material records
and values of the retained articles and lists missed items; excluded articles that V1
judged eligible are sent with no records, so that all their components and values are
listed. The model, Claude Opus 4.8 (claude-opus-4-8, Anthropic Messages API, no tools),
sees the system prompt and batches of articles under neutral labels (A1..., M1..., V1...)
in a fixed shuffled order, never the pipeline's screening decisions. Replies follow the
JSON schema and are checked again here; articles still failing after the retries get
status "failed" (unclear). Quotes are verified against the title and abstract: a V1 "yes"
without a verified quote counts as "unclear"; a V2 missed item counts only if verified.
V1 decision: eligible if C1-C3 are all "yes", not eligible if any is "no", else unclear.
Live calls need the anthropic package and ANTHROPIC_API_KEY; --mock answers offline.

  python validate/llm_check.py v1 --articles examples/articles.jsonl --out out/v1.jsonl
  python validate/llm_check.py v2 --articles examples/articles.jsonl --v1 out/v1.jsonl --out out/v2.jsonl
  (add --mock examples/mock_answers.jsonl to run without network access)
"""
import argparse
import collections
import functools
import hashlib
import json
import os
import re
import sys
import unicodedata

try:
    import anthropic
except ImportError:  # needed for live calls only
    anthropic = None

PROMPTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "prompts")
FILES = {"v1": ("template_v1_eligibility.txt", "schema_v1_eligibility.json"),
         "v2": ("template_v2_record_check.txt", "schema_v2_record_check.json")}
FOLD = dict([(c, "-") for c in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2212)]
            + [(0x2018, "'"), (0x2019, "'"), (0x201C, '"'), (0x201D, '"')])


def flat(s):
    return re.sub(r"\s+", " ", s or "").strip()


def quote_ok(quote, art):
    """Verbatim check ignoring case, Unicode forms, dash and quote styles and spacing;
    '...' splits a quote into parts that must occur in order."""
    def low(s):
        return flat(unicodedata.normalize("NFKC", s or "").casefold().translate(FOLD))
    hay, pos = low(art["title"]) + " " + low(art["abstract"]), 0
    parts = [p for p in (q.strip(" .,;:") for q in re.split(r"\.\.\.+", low(quote))) if p]
    for p in parts:
        pos = hay.find(p, pos)
        if pos < 0:
            return False
        pos += len(p)
    return bool(parts)


def block(label, art, task):
    """One article as filled into {articles}, with its record and value labels."""
    lines, mlab, vlab = ["[%s]" % label, "Title: " + flat(art["title"]), "Abstract: " + flat(art["abstract"])], {}, {}
    if task == "v2":
        lines.append("Material records:" if art["records"] else "Material records: none")
        for i, r in enumerate(art["records"], 1):
            mlab["M%d" % i] = r["record_id"]
            lines.append("M%d: %s | sentence: %s" % (i, flat(r["name"]), flat(r.get("sentence")) or "none"))
        lines.append("Value records:" if art["values"] else "Value records: none")
        for i, v in enumerate(art["values"], 1):
            vlab["V%d" % i] = v["value_id"]
            lines.append("V%d: %s = %s %s | material: %s" % (i, v["property"], flat(v["value"]), flat(v["unit"]),
                                                            flat(v["material"])))
    return "\n".join(lines), mlab, vlab


def valid(x, s):
    """Check against the schema subset used here (objects, arrays, string enums)."""
    if s["type"] == "object":
        return isinstance(x, dict) and all(k in x for k in s["required"]) and all(
            k in s["properties"] and valid(v, s["properties"][k]) for k, v in x.items())
    if s["type"] == "array":
        return isinstance(x, list) and all(valid(i, s["items"]) for i in x)
    return isinstance(x, str) and x in s.get("enum", [x])


def ask_claude(client, args, system, schema, prompt, batch):
    try:
        with client.messages.stream(
                model=args.model, max_tokens=64000, system=system, thinking={"type": "adaptive"},
                output_config={"effort": args.effort, "format": {"type": "json_schema", "schema": schema}},
                messages=[{"role": "user", "content": prompt}]) as stream:
            msg = stream.get_final_message()
    except (anthropic.RateLimitError, anthropic.InternalServerError, anthropic.APIConnectionError) as e:
        print("request failed (%s)" % type(e).__name__, file=sys.stderr)
        return None
    if msg.stop_reason != "end_turn":  # refusal or max_tokens: asked again
        return None
    try:
        return json.loads(next((b.text for b in msg.content if b.type == "text"), ""))
    except json.JSONDecodeError:
        return None


def ask_mock(mock, task, prompt, batch):
    """Reply as the model would, from answers keyed by DOI and by record and value ID."""
    out = []
    for label, (art, mlab, vlab) in batch.items():
        e = json.loads(json.dumps(mock.get((task, art["doi"]))))
        for field, labels in (("materials", mlab), ("values", vlab)):
            back = {v: k for k, v in labels.items()}
            for x in (e or {}).get(field, []):
                x["id"] = back.get(x["id"], x["id"])
        out += [dict(e, id=label)] if e else []
    return {"articles": out}


def to_line(task, e, art, mlab, vlab):
    if task == "v2":
        return {"doi": art["doi"], "status": "ok",
                "materials": {mlab[m["id"]]: {k: m[k] for k in ("named", "component", "role")} for m in e["materials"]},
                "values": {vlab[v["id"]]: {k: v[k] for k in ("value", "unit", "property", "material")}
                           for v in e["values"]},
                "missed": [dict(m, verified=quote_ok(m["quote"], art)) for m in e["missed"]],
                "missed_values": [dict(m, verified=quote_ok(m["quote"], art)) for m in e["missed_values"]]}
    line = {"doi": art["doi"], "status": "ok", "polymer": e["c1"]["polymer"], "basis": e["c3"]["basis"]}
    for c in ("c1", "c2", "c3"):
        ok = quote_ok(e[c]["quote"], art) if e[c]["answer"] == "yes" else None
        line[c] = dict(e[c], verified=ok, final="unclear" if ok is False else e[c]["answer"])
    finals = [line[c]["final"] for c in ("c1", "c2", "c3")]
    line["decision"] = "eligible" if finals == ["yes"] * 3 else "not_eligible" if "no" in finals else "unclear"
    return line


def run(task, arts, ask, args):
    tmpl = open(os.path.join(PROMPTS, FILES[task][0]), encoding="utf-8").read()
    item = json.load(open(os.path.join(PROMPTS, FILES[task][1]), encoding="utf-8"))["properties"]["articles"]["items"]
    order = sorted(arts, key=lambda a: hashlib.sha256(("%s|%s|%s" % (args.seed, task, a["doi"])).encode()).hexdigest())
    size, out = args.batch or (10 if task == "v1" else 5), {}
    for start in range(0, len(order), size):
        pending = order[start:start + size]
        for _ in range(1 + args.retries):
            batch, blocks = {}, []
            for i, art in enumerate(pending, 1):
                text, mlab, vlab = block("A%d" % i, art, task)
                batch["A%d" % i], blocks = (art, mlab, vlab), blocks + [text]
            reply = ask(tmpl.replace("{articles}", "\n\n".join(blocks)), batch)
            got = reply.get("articles") if isinstance(reply, dict) else None
            got = got if isinstance(got, list) else []
            for label, (art, mlab, vlab) in batch.items():
                mine = [e for e in got if isinstance(e, dict) and e.get("id") == label]
                e = mine[0] if len(mine) == 1 else None
                if e is not None and valid(e, item) and (task == "v1" or (
                        sorted(m["id"] for m in e["materials"]) == sorted(mlab)
                        and sorted(v["id"] for v in e["values"]) == sorted(vlab))):
                    out[art["doi"]] = to_line(task, e, art, mlab, vlab)
            pending = [a for a in pending if a["doi"] not in out]
            if not pending:
                break
        failed = {"status": "failed", "decision": "unclear"} if task == "v1" else {"status": "failed"}
        out.update({a["doi"]: dict(failed, doi=a["doi"]) for a in pending})
    return [dict(out[a["doi"]], model="mock" if args.mock else args.model) for a in arts]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("task", choices=("v1", "v2"))
    ap.add_argument("--articles", required=True, help="articles JSONL")
    ap.add_argument("--v1", help="V1 answers (for v2: adds the excluded articles judged eligible)")
    ap.add_argument("--out", required=True, help="answers JSONL to write")
    ap.add_argument("--mock", help="JSONL of answers to use instead of the model (no network access)")
    ap.add_argument("--model", default="claude-opus-4-8")
    ap.add_argument("--effort", default="xhigh", choices=("low", "medium", "high", "xhigh", "max"))
    ap.add_argument("--batch", type=int, help="articles per request (default 10 for v1, 5 for v2)")
    ap.add_argument("--retries", type=int, default=2, help="re-asks for articles whose answer fails the checks")
    ap.add_argument("--seed", default="20261115", help="seed of the article order")
    args = ap.parse_args()
    arts = [json.loads(line) for line in open(args.articles, encoding="utf-8") if line.strip()]
    if args.task == "v2":
        if not args.v1:
            ap.error("v2 needs --v1")
        eligible = {x["doi"] for x in map(json.loads, open(args.v1, encoding="utf-8")) if x["decision"] == "eligible"}
        arts = [a for a in arts if a["retained"] or a["doi"] in eligible]
    if args.mock:
        mock = {(x["task"], x["doi"]): x["answer"] for x in map(json.loads, open(args.mock, encoding="utf-8"))}
        ask = functools.partial(ask_mock, mock, args.task)
    elif anthropic is None or not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("Live calls need the anthropic package and ANTHROPIC_API_KEY; or use --mock FILE.")
    else:
        system = open(os.path.join(PROMPTS, "system.txt"), encoding="utf-8").read().strip()
        schema = json.load(open(os.path.join(PROMPTS, FILES[args.task][1]), encoding="utf-8"))
        ask = functools.partial(ask_claude, anthropic.Anthropic(), args, system, schema)
    lines = run(args.task, arts, ask, args)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in lines)
    tally = collections.Counter(x.get("decision", x["status"]) for x in lines)
    print("%s: %d articles %s; wrote %s" % (args.task, len(lines), json.dumps(tally), args.out))


if __name__ == "__main__":
    main()
