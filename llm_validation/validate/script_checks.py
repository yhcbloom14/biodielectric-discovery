"""Supplementary Note 1, Validation (i): script checks of the mining outputs.

For the retained articles, using only titles and abstracts:
- name: the material name of each record appears in the title or abstract;
- sentence: the supporting sentence of each record appears there verbatim;
- values: each extracted value passes the number, unit and range checks (the number
  as written occurs in the text, its unit occurs in the same sentence, the unit fits
  the property and the converted value lies in a plausible range);
- recount: every reported count (claims file, "counts") is recounted.
Text is compared after Unicode NFKC and whitespace collapsing, case-sensitively; the
case-insensitive result is also written.

Usage:
  python validate/script_checks.py --articles examples/articles.jsonl \
      --claims examples/claims.json --out out/
"""
import argparse
import csv
import json
import os
import re
import unicodedata

UNIT_FACTOR = {"Pa": 1e-6, "kPa": 1e-3, "MPa": 1.0, "GPa": 1000.0, "%": 1.0}
PROPERTY_UNITS = {"tensile_strength": {"Pa", "kPa", "MPa", "GPa"},
                  "elastic_modulus": {"Pa", "kPa", "MPa", "GPa"},
                  "elongation_at_break": {"%"}}
RANGES = {"tensile_strength": (0.001, 5000), "elastic_modulus": (0.001, 500000),  # MPa
          "elongation_at_break": (0.01, 5000)}  # %
NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")


def norm(s, fold=False):
    s = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s or "")).strip()
    return s.casefold() if fold else s


def in_text(needle, art, fold=False):
    n = norm(needle, fold)
    return bool(n) and (n in norm(art["title"], fold) or n in norm(art["abstract"], fold))


def numbers(s):
    return [float(x) for x in NUMBER.findall(norm(s).replace("\u2212", "-"))]


def unit_in(sentence, unit):
    pat = re.escape(unit) if unit == "%" else r"(?<![A-Za-z])%s(?![A-Za-z])" % re.escape(unit)
    return re.search(pat, norm(sentence)) is not None


def check_value(v, art):
    num = (numbers(v["value"]) or [None])[0]
    sentences = [art["title"]] + re.split(r"(?<=[.!?])\s+", norm(art["abstract"]))
    hits = [s for s in sentences if num is not None and num in numbers(s)]
    unit_ok = any(unit_in(s, v["unit"]) for s in hits)
    fits = v["unit"] in PROPERTY_UNITS.get(v["property"], set())
    std = num * UNIT_FACTOR[v["unit"]] if fits and num is not None else None
    lo, hi = RANGES.get(v["property"], (None, None))
    plausible = std is not None and lo <= std <= hi
    return {"number_found": bool(hits), "unit_in_sentence": unit_ok, "unit_fits": fits, "plausible": plausible,
            "pass": bool(hits) and unit_ok and fits and plausible}


def recount(arts):
    kept = [a for a in arts if a["retained"]]
    fam, mem = {}, {}
    for a in kept:
        for f in {r["family"] for r in a["records"]}:
            fam[f] = fam.get(f, 0) + 1
        for m in {r["member"] for r in a["records"]}:
            mem[m] = mem.get(m, 0) + 1
    return {"screened": len(arts), "retained": len(kept), "excluded": len(arts) - len(kept),
            "records": sum(len(a["records"]) for a in kept), "values": sum(len(a["values"]) for a in kept),
            "family_articles": fam, "member_articles": mem}


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def pct(k, n):
    return "%d/%d (%.1f%%)" % (k, n, 100.0 * k / n) if n else "0/0"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--articles", required=True, help="articles JSONL (title, abstract, retained, records, values)")
    ap.add_argument("--claims", required=True, help="claims JSON with the reported 'counts'")
    ap.add_argument("--out", required=True, help="output folder")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    arts = [json.loads(line) for line in open(a.articles, encoding="utf-8") if line.strip()]
    kept = [x for x in arts if x["retained"]]

    rec_rows = [{"doi": x["doi"], "record_id": r["record_id"], "name": r["name"],
                 "name_found": int(in_text(r["name"], x)), "name_found_any_case": int(in_text(r["name"], x, True)),
                 "sentence_verbatim": int(in_text(r["sentence"], x)) if r.get("sentence") else ""}
                for x in kept for r in x["records"]]
    val_rows = [dict({"doi": x["doi"], "value_id": v["value_id"], "property": v["property"], "value": v["value"],
                      "unit": v["unit"]}, **{k: int(b) for k, b in check_value(v, x).items()})
                for x in kept for v in x["values"]]
    found, reported = recount(arts), json.load(open(a.claims, encoding="utf-8"))["counts"]
    cnt_rows = []
    for key, exp in reported.items():
        for name, e in (exp.items() if isinstance(exp, dict) else [("", exp)]):
            f = found[key].get(name, 0) if name else found[key]
            cnt_rows.append({"count": key, "name": name, "reported": e, "recounted": f, "same": int(e == f)})
    for name, rows in (("records_checks.csv", rec_rows), ("values_checks.csv", val_rows), ("recount.csv", cnt_rows)):
        if rows:
            write_csv(os.path.join(a.out, name), rows)

    with_s = [r for r in rec_rows if r["sentence_verbatim"] != ""]
    print("Material name in title or abstract: %s (any case: %s)" % (
        pct(sum(r["name_found"] for r in rec_rows), len(rec_rows)),
        pct(sum(r["name_found_any_case"] for r in rec_rows), len(rec_rows))))
    print("Supporting sentence verbatim:       %s" % pct(sum(r["sentence_verbatim"] for r in with_s), len(with_s)))
    print("Values passing number/unit/range:   %s" % pct(sum(r["pass"] for r in val_rows), len(val_rows)))
    print("Counts reproduced by the recount:   %s" % pct(sum(r["same"] for r in cnt_rows), len(cnt_rows)))
    for r in cnt_rows:
        if not r["same"]:
            print("  differs: %s %s reported %s, recounted %s" % (r["count"], r["name"], r["reported"], r["recounted"]))


if __name__ == "__main__":
    main()
