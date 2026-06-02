# Main Figure Status

All main figures are now assembled in LaTeX (`results.tex`) from **reproducible,
in-repo generated panels** symlinked into `article/figures/main/`. The previous
externally-composed composite PDFs (with baked-in titles, uppercase panel
letters, mismatched fonts, and — for fig1b — fabricated/contradictory data) are
no longer used, except for the architecture schematic in fig1a (see below).

## Resolved (regenerated from real data)
- **fig1b (scalability)** — regenerated from a real benchmark
  (`benchmarks/6_Scalability/run_scalability_main.py`): runtime and peak memory
  of scDistill vs scVI on COVID PBMC subsamples, 10K–93,748 (full) cells. The
  data now show the honest result (scDistill faster at smaller scales, comparable
  near 10^5 cells, modestly higher memory). The teacher-overhead breakdown
  (Harmony vs scVI vs scDistill) is in Supplementary Fig. 1, from the same data.
  Body text, fig1 caption, discussion, and Supplementary Fig. 1 were all updated
  to match.
- **fig2 (simulation)** — panels a (4-metric dotplot), b (DE F1 sweeps),
  c (confidence densities), d (S/N bars) symlinked from the benchmark scripts.
- **fig3 (ablation)** — panels a (teacher dotplot), b/c (grid sweeps),
  d (execution time) symlinked.
- **fig4 (covid)** — panels a (FPR), b (GO dotplot, with the Silvin journal
  corrected to *Cell* and references matching `references.bib`), c (UMAP),
  d (recall) symlinked.

All four now use lowercase bold panel letters set in LaTeX, no baked-in figure
titles, and consistent reproducible styling.

## Remaining (minor / out of scope)
1. **fig1a architecture schematic** — this is a hand-drawn schematic with no
   generation script (the only un-reproducible panel). It is included via
   `\includegraphics[trim=...,clip]{fig1_overview.pdf}`, which crops away the old
   baked-in title and the original "B" scalability panel. The crop also removed
   the small "Raw / Latent / Predicted Expression" column header; if desired,
   restore it by re-exporting the schematic from its original vector source
   (Illustrator/Inkscape) without the title. The boxes are self-labeling, so the
   schematic is interpretable as-is.
2. **fig5 (aging)** — still the external composite, as the aging data and panels
   live on a separate analysis machine (out of scope for this round).
3. Optional polish: the unused external composites
   (`fig2_simulation.pdf`, `fig3_ablation.pdf`, `fig4_covid.pdf`) can be deleted
   from `figures/main/`; they are no longer referenced.
