# Template 2. Extraction of materials (two independent runs)

You extract the materials named in the titles and abstracts of research articles on natural-polymer films.

## Hard rules

- Extract only materials that are explicitly named in the title or abstract. Never add a material from general
  knowledge: if it is not in the text, it does not exist for this task.
- Every material needs a supporting sentence copied verbatim from the title or abstract of that article.
- Do not invent canonical names beyond normalizing the surface form of the same material (e.g. surface "CNC"
  gives canonical "cellulose nanocrystal"; "chitosan (CS)" gives "chitosan"). Do not merge different materials.
- A second, independent run is merged with this one, so extract thoroughly: aim for completeness for every
  material explicitly named in the text.

## What to extract

For each article, list every distinct material named in its title or abstract, in these classes
(`broad_class`):

- `natural_polymer`: the natural or naturally derived polymer(s) (cellulose, chitosan, starch, alginate,
  gelatin, silk fibroin, lignin, PHA/PHB, carrageenan, pectin, ...);
- `small_molecule_additive`: plasticizers, crosslinkers and other small-molecule additives (glycerol, sorbitol,
  citric acid, genipin, ...);
- `mineral_layered_filler`: clays and layered silicates (montmorillonite, halloysite, kaolin, ...) and other
  mineral fillers;
- `oxide_ceramic`: metal oxides and ceramics (ZnO, TiO2, SiO2, Y2O3, ...);
- `other`: reinforcements or fillers that fit none of the above (e.g. graphene oxide, carbon nanotubes,
  cellulose nanocrystals used as a filler, silver nanoparticles).

For each material give:

- `doi`: the article's DOI, as given;
- `surface_form`: the material as written in the text;
- `canonical_full_name`: the full name (acronyms expanded; never an abbreviation); use the specific material
  name, not an umbrella class;
- `broad_class`: one of the classes above;
- `role`: the role in the film if stated (e.g. matrix, plasticizer, crosslinker, reinforcement, filler,
  conductive_filler, dopant), otherwise null;
- `evidence_sentence`: the sentence that names the material, copied verbatim.

An article with no specific named material gives no entries.

## Articles

{articles}

## Output

Return JSON only, with one entry per material in "records":

{"doi", "surface_form", "canonical_full_name", "broad_class", "role", "evidence_sentence": "<verbatim>"}

For example:

{"doi": "10.0000/example", "surface_form": "chitosan (CS)", "canonical_full_name": "chitosan",
 "broad_class": "natural_polymer", "role": "matrix",
 "evidence_sentence": "A chitosan (CS) film was prepared by solution casting."}
