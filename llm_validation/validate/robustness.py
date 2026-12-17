"""Supplementary Note 1, Validation (iii): robustness of the reported claims.

The rankings, shares and ranges of the claims file are recomputed in three scenarios:
  reported          the retained articles, their material records and values;
  without_rejected  without the retained articles judged not eligible (V1), the records
                    judged not a film component and the values with any "no" (V2);
  with_proposed     with the excluded articles judged eligible (V1) and the missed
                    materials and values listed with a verified quote (V2).
A member or family is counted once per article with at least one record of it. A
proposed material counts when its name matches a recorded name or member (else it is
listed as unmapped); a proposed value takes the family of the first component in its
material that matches. A claim that fails in any scenario points to the items to check
by hand.

Usage:
  python validate/robustness.py --articles examples/articles.jsonl --v1 out/v1.jsonl \
      --v2 out/v2.jsonl --claims examples/claims.json --out out/
"""
import argparse
import csv
import json
import os
import re

UNIT_FACTOR = {"Pa": 1e-6, "kPa": 1e-3, "MPa": 1.0, "GPa": 1000.0, "%": 1.0}  # to MPa or %
PROPERTY_UNITS = {"tensile_strength": {"Pa", "kPa", "MPa", "GPa"},
                  "elastic_modulus": {"Pa", "kPa", "MPa", "GPa"}, "elongation_at_break": {"%"}}


def key(s):
    return re.sub(r"\s+", " ", s or "").strip().casefold()


def std_value(prop, value, unit):
    m = re.search(r"-?\d+(?:\.\d+)?", value or "")
    ok = m and (unit or "").strip() in PROPERTY_UNITS.get(prop, ())
    return float(m.group(0)) * UNIT_FACTOR[unit.strip()] if ok else None


def load(path):
    return [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]


def evaluate(c, mentions, values):
    fam, mem = {}, {}
    for doi, member, family in mentions:
        fam.setdefault(family, set()).add(doi)
        mem.setdefault((family, member), set()).add(doi)
    if c["type"] == "rank":
        if "member" in c:
            me, pool = c["member"], {m: len(d) for (f, m), d in mem.items() if f == c["family"]}
        else:
            me, pool = c["family"], {f: len(fam.get(f, ())) for f in c["among"]}
        n = pool.get(me, 0)
        above = sum(1 for k, v in pool.items() if k != me and v > n)
        tie = any(v == n for k, v in pool.items() if k != me)
        return above == c["rank"] - 1 and not tie, "%s: %d articles, rank %d%s" % (me, n, above + 1, " (tie)" * tie)
    if c["type"] == "share_min":
        n, d = len(mem.get((c["family"], c["member"]), ())), len(fam.get(c["family"], ()))
        return d > 0 and n / d >= c["threshold"], "%d of %d articles" % (n, d)
    if c["type"] != "range":
        raise SystemExit("unknown claim type: %s" % c["type"])
    xs = [x for f, p, x in values if p == c["property"] and f in c["families"]]
    tol = c.get("rel_tol", 0.01)
    ok = bool(xs) and abs(min(xs) - c["lo"]) <= tol * abs(c["lo"]) and abs(max(xs) - c["hi"]) <= tol * abs(c["hi"])
    return ok, "%g to %g" % (min(xs), max(xs)) if xs else "no values"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("articles", "v1", "v2", "claims"):
        ap.add_argument("--" + name, required=True)
    ap.add_argument("--out", required=True, help="output folder")
    a = ap.parse_args()
    arts, claims = load(a.articles), json.load(open(a.claims, encoding="utf-8"))["claims"]
    v1, v2 = {x["doi"]: x for x in load(a.v1)}, {x["doi"]: x for x in load(a.v2) if x["status"] == "ok"}
    names = {}
    for art in arts:
        for r in art["records"]:
            names[key(r["name"])] = names[key(r["member"])] = (r["member"], r["family"])

    # mentions (doi, member, family) and values (family, property, value in MPa or %)
    items, base_m, base_v, kept_m, kept_v, add_m, add_v = [], [], [], [], [], [], []
    for art in arts:
        doi, ans = art["doi"], v2.get(art["doi"], {})
        verdict = v1.get(doi, {}).get("decision")
        if art["retained"]:
            gone = verdict == "not_eligible"
            if gone:
                items.append(("rejected article", doi, "", "judged not eligible"))
            for r in art["records"]:
                bad = ans.get("materials", {}).get(r["record_id"], {}).get("component") == "no"
                base_m.append((doi, r["member"], r["family"]))
                kept_m += [] if gone or bad else [(doi, r["member"], r["family"])]
                items += [("rejected record", doi, r["record_id"], r["name"])] if bad else []
            for v in art["values"]:
                bad = "no" in ans.get("values", {}).get(v["value_id"], {}).values()
                x = (v["family"], v["property"], std_value(v["property"], v["value"], v["unit"]))
                base_v += [x] if x[2] is not None else []
                kept_v += [x] if x[2] is not None and not (gone or bad) else []
                if bad:
                    items.append(("rejected value", doi, v["value_id"], "%s %s %s" % (
                        v["property"], v["value"], v["unit"])))
        elif verdict == "eligible":
            items.append(("proposed article", doi, "", "judged eligible"))
        else:
            continue
        for m in ans.get("missed", []):
            hit = names.get(key(m["name"])) if m["verified"] else None
            add_m += [(doi, hit[0], hit[1])] if hit else []
            note = "" if hit else ", unmapped" if m["verified"] else ", quote not found"
            items.append(("proposed material" + note, doi, "", m["name"]))
        for m in ans.get("missed_values", []):
            parts = [names.get(key(p)) for p in re.split(r"/|,|\+| and ", m["material"])]
            x = (next((h[1] for h in parts if h), None), m["property"], std_value(m["property"], m["value"], m["unit"]))
            ok = m["verified"] and x[0] is not None and x[2] is not None
            add_v += [x] if ok else []
            note = "" if ok else ", unmapped or unit not recognized" if m["verified"] else ", quote not found"
            items.append(("proposed value" + note, doi, "", "%s %s %s (%s)" % (
                m["property"], m["value"], m["unit"], m["material"])))

    scenarios = {"reported": (base_m, base_v), "without_rejected": (kept_m, kept_v),
                 "with_proposed": (base_m + add_m, base_v + add_v)}
    rows = [{"claim": c["id"], "scenario": s, "holds": int(ok), "detail": d}
            for c in claims for s, (m, v) in scenarios.items() for ok, d in [evaluate(c, m, v)]]
    os.makedirs(a.out, exist_ok=True)
    for name, header, data in (("robustness_claims.csv", ["claim", "scenario", "holds", "detail"], rows),
                               ("robustness_items.csv", ["item", "doi", "id", "detail"],
                                [dict(zip(["item", "doi", "id", "detail"], i)) for i in items])):
        with open(os.path.join(a.out, name), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=header)
            w.writeheader()
            w.writerows(data)
    kinds = sorted({i[0] for i in items})
    print("Items: " + "; ".join("%s %d" % (k, sum(1 for i in items if i[0] == k)) for k in kinds))
    for c in claims:
        res = [r for r in rows if r["claim"] == c["id"]]
        print("%-36s %s" % (c["id"], "holds in all scenarios" if all(r["holds"] for r in res) else
                            "FAILS in " + ", ".join(r["scenario"] for r in res if not r["holds"])))


if __name__ == "__main__":
    main()
