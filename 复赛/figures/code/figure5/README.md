# Figure 5 — ModelViz adaptations
Data: MathorCup_A_V4_复赛论文修订稿.pdf, Appendix A.3 Table A-4, printed pp. 30–31 (PDF pp. 32–33). 14 rows; displayed precision 0.001 points. All point estimates and bounds preserved. Not a re-fit; full precision q1_decomposition.csv was not supplied.

A: adapted from 09_REL_001 棒棒糖气泡图.py (GitHub blob 1ee767f14b708e2fb892d267d217225332e12f64). Preserves colored rectangular background, horizontal positioning, zero reference and scatter markers; replaces stems with asymmetric bootstrap intervals, uses constant marker size and filled/hollow encoding.
https://github.com/hrdZhu/modelviz-skill/tree/main/templates/09_REL_relationship_correlation/09_REL_001

B: adapted from 09_REL_002 环形效应图.py (GitHub blob ac47b9b8d60cc5dd482f7c3782becaafd0a64765). Preserves original proportional angle/gap calculation, two orange colors, signed radial bars, dark red effect marks and zero circle. Groups are endpoints, not direct and indirect effects. Adds asymmetric bootstrap intervals. No causal interpretation.
https://github.com/hrdZhu/modelviz-skill/tree/main/templates/09_REL_relationship_correlation/09_REL_002

Run: `python plot_figure5.py` with numpy, pandas, matplotlib and an installed CJK font. SVG labels converted to paths for portability. PNG 360 dpi. Original templates and paper not changed. Source inspected via GitHub connector; adapted manually and run locally, not via complete ModelViz service pipeline. Technical checks: 14 unique rows, bounds contain point estimates, rounded sums agree with reported fitted gaps, PNG rendered, no warnings after font correction. Visual inspection performed.
