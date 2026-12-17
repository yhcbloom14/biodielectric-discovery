# Template 3. Extraction of mechanical values

You extract the mechanical values reported in the titles and abstracts of research articles on natural-polymer
films. Use only the title, abstract and list of materials given for each article. Do not use memory, web search
or unstated scientific knowledge.

## Properties

Report every value of these properties stated in the title or abstract:

- `ultimate_tensile_strength`: only when "ultimate" or UTS is explicit;
- `tensile_strength`: explicit tensile strength; do not upgrade it to ultimate tensile strength;
- `youngs_modulus`: explicit Young's modulus; use a generic elastic modulus only when the title or abstract
  explicitly establishes a tensile or Young's context;
- `tensile_modulus`: explicit tensile modulus;
- `elongation_at_break`: explicit elongation or strain at break or at failure.

A generic "strength", "modulus", "mechanical properties" or "mechanical performance" does not identify a
property. Do not infer one.

## One entry = one reported value

- `value_type` "absolute": an absolute value, closed range or bound as reported. Keep a range as a range (do
  not use its midpoint), keep inequalities (e.g. ">30") and keep an uncertainty as written (e.g. "45.2 ± 3.1").
- `value_type` "relative": a reported change such as "increased by 40%". Keep relative changes separate from
  absolute values; never calculate a baseline or an absolute value from them.
- Do not report a comparison that gives no number.
- `value` and `unit` are copied literally from the evidence sentence; a unit shared at the end of a clearly
  ordered list may be repeated. A missing unit is null. Use null for anything not stated.
- If a sentence uses "respectively", split it only when the order of properties, samples and values is unique.
- Do not report a value when the property, the material–value pairing or the value–unit pairing cannot be
  resolved.

## Material and formulation

- `formulation`: describe the whole film that was measured. The measured film may contain several materials;
  do not repeat a composite's value as a value of each component.
- `materials`: copy, from the materials listed for the article, those contained in the measured film. Never add
  a name that is not listed.
- `sample_scope`: "neat" only when the text explicitly measures the neat material; "composite" for blends,
  films with additives or fillers, composites and named formulations; "unclear" when the link between sample
  and value is not unique.
- Never present a composite's value as the value of the neat polymer.

## Evidence

`evidence_sentence` is the one sentence that contains the property–value relation, copied verbatim (original
characters and case) from the title or abstract. Do not paraphrase.

## Articles (title, abstract and the materials found in each)

{articles}

## Output

Return JSON only, with one entry per value in "records" (no entry for an article without such values):

{"doi", "property", "value", "unit", "value_type": "absolute | relative", "formulation", "materials": [...],
 "sample_scope": "neat | composite | unclear", "evidence_sentence": "<verbatim>"}
