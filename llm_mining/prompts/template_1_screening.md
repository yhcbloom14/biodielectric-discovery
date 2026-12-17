# Template 1. Eligibility screening (one pass per lens)

You screen research articles for a survey of natural-polymer films. Decide for each article whether it is
eligible, using only its title and abstract.

## Hard rules

- Use only the title and abstract given below as evidence. Memory and general knowledge are not evidence for
  the material facts of an article (you may use general knowledge to recognize whether a named polymer is
  natural or naturally derived, or synthetic).
- Do not name, suggest or search for any specific material beyond what the abstract states. Screening is a
  relevance decision only; do not build a material list.

## Decision rule

Answer "include" only when all of the following hold:

1. **Research article**: original primary research (not a review, overview, survey, perspective, opinion,
   commentary, news item or editorial).
2. **A specific natural or naturally derived polymer is named** in the title or abstract, e.g. cellulose and
   its derivatives (nanocellulose, CNC, CNF, cellulose acetate, CMC), chitosan or chitin, starch, alginate,
   pectin, carrageenan, agar or agarose, gelatin, collagen, silk fibroin, zein, gluten, soy, whey or casein
   protein, keratin, lignin, natural rubber, guar, xanthan or gellan gum, pullulan, dextran, hyaluronic acid,
   PHA/PHB/PHBV or bacterial cellulose. Umbrella terms alone are not enough (biopolymer, bio-based polymer,
   natural polymer, naturally derived polymer, renewable polymer), and neither are broad classes alone
   (polysaccharide, protein-based polymer). At least one specific polymer must be named.
3. **That natural polymer is the matrix**, the film-forming material (synthetic additives, plasticizers,
   crosslinkers and fillers are allowed).
4. **Film form**: film, thin film, free-standing film, membrane, sheet, foil or substrate.
5. **Use**: the natural-polymer film is used in, or characterized for, sustainable, flexible or printed
   electronics, energy or sensing, in any functional role, or it is a packaging film. This includes:
   - passive substrate, carrier or free-standing substrate films;
   - dielectric, gate-dielectric or insulating layers;
   - ion-conducting electrolyte or solid polymer electrolyte films (including for supercapacitors and other
     energy-storage devices);
   - piezoelectric, triboelectric or energy-harvesting layers;
   - sensor, transducer or actuator layers;
   - conductor, electrode or current-collector matrix films;
   - encapsulation or barrier layers for electronics;
   - food, active or edible packaging films.
   Reported electrical, dielectric, ionic-conductivity, piezoelectric, mechanical or barrier properties of such
   a film count. When the abstract shows a natural-polymer film with such properties but names no device,
   treat it as in scope.

Answer "exclude", with the matching reason code, when any rule fails:

- `review_or_non_research`: a review or another non-research item;
- `not_natural_polymer`: only umbrella or class terms, no specific natural polymer named;
- `synthetic_matrix_polymer`: a synthetic polymer is the main material (e.g. PLA, PVA, PAA, PVDF, PET, PP, PE,
  PS, PU, PMMA, PCL, PDMS, polyimide, epoxy, PEDOT, PANI). A synthetic polymer present only as a minor additive
  does not trigger exclusion; a synthetic matrix does;
- `no_film_or_substrate_form`: no film or membrane form;
- `off_topic_application`: only for these unrelated uses: water treatment, purification, filtration or
  desalination; dye, heavy-metal or pollutant removal or adsorption; (photo)catalysis; enzymes or
  biocatalysis; tissue engineering, drug delivery, wound healing or other purely biomedical or clinical uses
  with no electronics, energy, sensing or packaging angle; wastewater or environmental remediation;
  plastic-waste, microplastic or soil-biodegradation studies; purely analytical-chemistry or bioinformatics
  tools. Do not use it for electronics, energy or sensing films, which are in scope.

Answer "uncertain", with the reason code `ambiguous`, when eligibility is ambiguous: the matrix or its natural
origin is unclear, only an umbrella term is used but it strongly implies a specific polymer, or the scope is
hydrogel-only. Never guess.

## Lens for this pass

{lens}

## Articles

{articles}

## Output

Return JSON only, with one entry per article in "records":

{"doi": "<as given>", "decision": "include | exclude | uncertain", "reason_codes": ["<codes above>"],
 "evidence_sentences": ["<sentence copied verbatim from the title or abstract>"]}

A clean include has no reason codes. Copy evidence sentences exactly; do not paraphrase.

---

## Lenses

Each article is screened in three independent passes; the text of one lens replaces {lens} in each pass.

### strict

STRICT lens. Apply every inclusion rule literally and conservatively. A rule that is not clearly satisfied by
the title or abstract counts as not met. Prefer "exclude" or "uncertain" over "include" when any of the five
rules is not plainly met.

### high-recall

HIGH-RECALL lens. Your priority is not to miss a genuinely eligible natural-polymer film. When a terse abstract
plausibly satisfies all five rules, prefer "include"; use "uncertain" (never "exclude") when eligibility is
genuinely ambiguous. Do not invent facts that are not in the text.

### skeptical

SKEPTICAL lens. Actively look for a reason to exclude: is it a review or non-research item; is the matrix a
synthetic polymer; is the use out of scope (water treatment, catalysis, enzymes, purely biomedical uses,
plastic waste); is no specific natural polymer named; is there no film or membrane form? Include only when none
of these reasons can be shown from the text.
