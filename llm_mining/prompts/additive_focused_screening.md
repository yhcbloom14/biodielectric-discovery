# Additive-focused screening (one pass per lens)

You screen research articles retrieved by an additive-focused search for {additive_class}. The aim is to find
experimental studies in which a natural or naturally derived polymer and at least one member of this class
belong to the same material system. Decide for each article, using only its title and abstract.

## Evidence

- Use only the title and abstract given below. Do not browse or use full text, keywords, citations or outside
  knowledge.
- Do not infer a material, relationship, form or role that the title or abstract does not state.
- Copy evidence sentences exactly; never paraphrase.
- Retrieval by the search query is not evidence of eligibility.

## Inclusion rule

Answer "include" only when the title or abstract establishes all of the following:

1. A specific natural or naturally derived polymer is named. Umbrella terms such as "biopolymer",
   "polysaccharide" or "protein-based polymer" are not enough.
2. At least one specific member of the class ({additive_class}) is named. A class word alone, such as the terms
   of this search ({additive_class_terms}), is not enough.
3. The polymer and the class member belong to the same prepared, characterized or tested material system. A
   coincidental or background co-mention (introduction, motivation, comparison with the literature, separate
   control samples) is not enough.
4. The work reports experimental primary research. Exclude reviews, perspectives, editorials and purely
   computational or contextual mentions.

A film, membrane, coating or composite form is useful context, but it is not an additional requirement when the
same-system relation is explicit.

## Safeguards

- A name that merely contains the name of a class member (a polymer name, a salt or anion, another compound) is
  not evidence for that member. A material whose name contains the class word but that does not belong to the
  class is not a member of it.
- A class member named only as a synthesis reagent, catalyst support or unrelated background system is not
  same-system evidence.
- Abbreviations count only when they are defined in the same title or abstract or are unambiguous.
- Name each class member as the text names it; do not normalize it or give a formula that the text does not
  give.

Reason codes: `eligible_same_system` (the only code of an include), `review_or_non_experimental`,
`no_named_natural_polymer`, `no_named_class_member`, `incidental_or_background_comention`,
`same_system_not_established`, `ambiguous`. Answer "uncertain" (`ambiguous`) when eligibility is ambiguous;
never guess.

## Lens for this pass

{lens}

## Articles

{articles}

## Output

Return JSON only, with one entry per article in "records":

{"doi": "<as given>", "decision": "include | exclude | uncertain", "reason_codes": ["<codes above>"],
 "matched_polymers": ["<as written>"], "matched_additives": ["<as written>"],
 "evidence_sentences": ["<sentence copied verbatim from the title or abstract>"]}

`matched_polymers` and `matched_additives` list the named polymers and class members that the evidence supports.

---

## Lenses

The search is screened in three independent passes, as in Template 1; the text of one lens replaces {lens} in
each pass.

### strict

STRICT lens. Apply every inclusion rule literally and conservatively. A rule that is not clearly satisfied by
the title or abstract counts as not met. Prefer "exclude" or "uncertain" over "include" whenever any rule is not
plainly met.

### high-recall

HIGH-RECALL lens. Your priority is not to miss a genuinely eligible system of a natural polymer and a member of
the class. When a terse abstract plausibly satisfies the rules, prefer "include"; use "uncertain" (never
"exclude") when eligibility is genuinely ambiguous. Do not invent facts that are not in the text. Name every
member of the class that the text mentions.

### skeptical

SKEPTICAL lens. Actively look for a reason to exclude: is it a review, editorial or purely computational study;
is no specific natural polymer named; is the class member only an incidental or background co-mention rather
than part of the same prepared system; does the named material not belong to the class? Include only when none
of these reasons can be shown from the text.
