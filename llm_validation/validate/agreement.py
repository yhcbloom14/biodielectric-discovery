"""Supplementary Note 1, validation table: measures computed from the model's answers.

From the V1 answers and the pipeline decisions (retained or excluded):
- agreement with the pipeline, % (articles judged unclear left out);
- articles judged unclear, of all screened articles;
- retained articles judged not eligible, and excluded articles judged eligible.
From the V2 answers for the records of the retained articles:
- material records judged film components, % (component "yes" of the records answered);
- values confirmed in number, unit, property and material, % (all four "yes").
Precision and recall against the human sample are computed by human_sample.py.

Usage:
  python validate/agreement.py --articles examples/articles.jsonl --v1 out/v1.jsonl \
      --v2 out/v2.jsonl --out out/validation_table.csv
"""
import argparse
import csv
import json


def load(path):
    return [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]


def pct(k, n):
    return round(100.0 * k / n, 1) if n else ""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("articles", "v1", "v2"):
        ap.add_argument("--" + name, required=True)
    ap.add_argument("--out", required=True, help="CSV to write")
    a = ap.parse_args()
    arts = load(a.articles)
    v1 = {x["doi"]: x.get("decision", "unclear") for x in load(a.v1)}
    v2 = {x["doi"]: x for x in load(a.v2) if x["status"] == "ok"}
    kept = [x for x in arts if x["retained"]]

    decided = [(x["retained"], v1[x["doi"]] == "eligible") for x in arts
               if v1.get(x["doi"], "unclear") in ("eligible", "not_eligible")]
    mats = [v2[x["doi"]]["materials"].get(r["record_id"]) for x in kept if x["doi"] in v2 for r in x["records"]]
    vals = [v2[x["doi"]]["values"].get(v["value_id"]) for x in kept if x["doi"] in v2 for v in x["values"]]
    mats, vals = [m for m in mats if m], [v for v in vals if v]
    rows = [
        ("Agreement with the pipeline, %", pct(sum(p == m for p, m in decided), len(decided))),
        ("Articles judged unclear (of %d)" % len(arts), sum(1 for x in arts if v1.get(x["doi"], "unclear") == "unclear")),
        ("Retained articles judged not eligible (of %d)" % len(kept),
         sum(1 for x in kept if v1.get(x["doi"]) == "not_eligible")),
        ("Excluded articles judged eligible (of %d)" % (len(arts) - len(kept)),
         sum(1 for x in arts if not x["retained"] and v1.get(x["doi"]) == "eligible")),
        ("Material records judged film components, %", pct(sum(m["component"] == "yes" for m in mats), len(mats))),
        ("Values confirmed in number, unit, property and material, %",
         pct(sum(all(v[k] == "yes" for k in ("value", "unit", "property", "material")) for v in vals), len(vals))),
    ]
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["measure", "model"])
        w.writerows(rows)
    for measure, value in rows:
        print("%-62s %s" % (measure, value))
    print("(records answered: %d; values answered: %d; wrote %s)" % (len(mats), len(vals), a.out))


if __name__ == "__main__":
    main()
