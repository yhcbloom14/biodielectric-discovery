"""Machine-learning code of the study: film feasibility, property prediction and sampling.

Modules and the parts of the article they implement:

- ``components``: component library, random compositions, grid enumeration and space counts (Supplementary Notes 3,
  9 and 14; equation (S6)).
- ``data``: input tables, formulation-level splits, the mechanical label filter and min-max target scaling
  (Supplementary Note 9).
- ``metrics``: prediction uncertainty and mean relative error (equations (1) and (2)).
- ``classifier``: ANN classifier ensemble for film feasibility (Supplementary Note 2).
- ``latent``: two-dimensional latent map of one classifier network (Fig. 2e; Supplementary Note 2).
- ``hierarchical``: hierarchical ANN ensemble, a shared encoder with five heads (Supplementary Note 9).
- ``uip``: uncertainty-informed perturbation, equations (S14) and (S15) (Supplementary Note 10).
- ``acquisition``: Monte Carlo selection, equations (S1)-(S5) and equation (3)/(S12)-(S13) (Supplementary Notes 2
  and 9).
- ``pipeline``: search, member selection, retraining and testing after an active-learning loop (Supplementary Note 9).
- ``attribution``: SHAP, Spearman rank correlations and the recognition score (Supplementary Notes 9 and 12).

The command-line entry points are in ``../scripts``; the README maps the article items to the code.
"""

__version__ = "0.1.0.dev0"
