"""Supplementary Note 1, Validation (iv): blinded human reference sample.

draw   Draws simple random samples of the retained and of the excluded articles (50 and
       50 by default; articles ranked by SHA-256 of "<seed>|<stratum>|<doi>") and writes a
       form with titles and abstracts only, in shuffled order, blind to the stratum and to
       all model outputs (human_form.csv), and a separate key (human_key.csv).
score  Reads the filled form: "label" is the blind judgment against the rules of Template
       V1 (Y, N or U), "final_label" the judgment after re-reading the U items (a U without
       a final label counts as not eligible). Precision and recall of the pipeline
       (retained) and of the model (V1 decision "eligible"; unclear counts as not eligible)
       are estimated with stratum weights N_h / n_h (N_h articles in stratum h, n_h sampled).

Usage:
  python validate/human_sample.py draw --articles examples/articles.jsonl --out out/
  python validate/human_sample.py score --articles examples/articles.jsonl --key out/human_key.csv \
      --labels examples/human_labels.csv --v1 out/v1.jsonl --out out/
"""
import argparse
import csv
import hashlib
import json
import os


def rank(seed, label, doi):
    return hashlib.sha256(("%s|%s|%s" % (seed, label, doi)).encode("utf-8")).hexdigest()


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def draw(arts, a):
    picked = []
    for stratum, n in (("retained", a.n_retained), ("excluded", a.n_excluded)):
        pool = sorted(x["doi"] for x in arts if x["retained"] == (stratum == "retained"))
        if n > len(pool):
            raise SystemExit("cannot draw %d of %d %s articles" % (n, len(pool), stratum))
        picked += [(doi, stratum) for doi in sorted(pool, key=lambda d: rank(a.seed, stratum, d))[:n]]
    picked.sort(key=lambda p: rank(a.seed, "order", p[0]))
    by_doi = {x["doi"]: x for x in arts}
    write_csv(os.path.join(a.out, "human_form.csv"),
              [{"item": i, "title": by_doi[d]["title"], "abstract": by_doi[d]["abstract"], "label": "",
                "final_label": "", "note": ""} for i, (d, _) in enumerate(picked, 1)])
    write_csv(os.path.join(a.out, "human_key.csv"),
              [{"item": i, "doi": d, "stratum": s} for i, (d, s) in enumerate(picked, 1)])
    print("Drew %d articles; form %s, key %s (keep the key from the reader)" % (
        len(picked), os.path.join(a.out, "human_form.csv"), os.path.join(a.out, "human_key.csv")))


def score(arts, a):
    key = {r["item"]: r for r in read_csv(a.key)}
    v1 = {x["doi"]: x.get("decision") for x in (json.loads(t) for t in open(a.v1, encoding="utf-8") if t.strip())}
    N = {s: sum(1 for x in arts if x["retained"] == (s == "retained")) for s in ("retained", "excluded")}
    sample = []
    for r in read_csv(a.labels):
        k = key[r["item"]]
        label = (r.get("final_label") or r["label"]).strip().upper()
        sample.append({"doi": k["doi"], "stratum": k["stratum"], "eligible": label == "Y",
                       "unclear_left": label == "U", "reread": r["label"].strip().upper() == "U"})
    n = {s: sum(1 for x in sample if x["stratum"] == s) for s in N}
    w = {s: N[s] / n[s] for s in N if n[s]}
    predictors = {"pipeline": lambda x: x["stratum"] == "retained",
                  "model (Template V1)": lambda x: v1.get(x["doi"]) == "eligible"}
    rows = []
    for name, pred in predictors.items():
        tp = sum(w[x["stratum"]] for x in sample if pred(x) and x["eligible"])
        fp = sum(w[x["stratum"]] for x in sample if pred(x) and not x["eligible"])
        fn = sum(w[x["stratum"]] for x in sample if not pred(x) and x["eligible"])
        rows.append({"predictor": name, "precision": round(tp / (tp + fp), 3) if tp + fp else "",
                     "recall": round(tp / (tp + fn), 3) if tp + fn else ""})
    write_csv(os.path.join(a.out, "human_sample_metrics.csv"), rows)
    print("Sample: %d retained of %d, %d excluded of %d; %d re-read after U, %d still U (counted as not eligible)"
          % (n["retained"], N["retained"], n["excluded"], N["excluded"], sum(x["reread"] for x in sample),
             sum(x["unclear_left"] for x in sample)))
    for r in rows:
        print("%-20s precision %s, recall %s" % (r["predictor"], r["precision"], r["recall"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draw")
    d.add_argument("--n-retained", type=int, default=50)
    d.add_argument("--n-excluded", type=int, default=50)
    d.add_argument("--seed", default="20261115")
    s = sub.add_parser("score")
    s.add_argument("--key", required=True, help="human_key.csv written by draw")
    s.add_argument("--labels", required=True, help="the filled form (item, label, final_label)")
    s.add_argument("--v1", required=True, help="V1 answers of the model")
    for p in (d, s):
        p.add_argument("--articles", required=True)
        p.add_argument("--out", required=True, help="output folder")
    a = ap.parse_args()
    arts = [json.loads(x) for x in open(a.articles, encoding="utf-8") if x.strip()]
    os.makedirs(a.out, exist_ok=True)
    if a.cmd == "draw":
        draw(arts, a)
    else:
        score(arts, a)


if __name__ == "__main__":
    main()
