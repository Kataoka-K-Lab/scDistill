# Supplementary Figure 6 — Endothelial aging atlas

Status: **figures not yet generated in this repository**. The raw aging
atlas data, integrated AnnData objects, and per-study DE results live on
a separate analysis machine. To produce Supplementary Figure 6 here,
follow the steps below.

---

## 1. Expected inputs (place under `data/aging/`)

The Sup Fig 6 panels assume the following CSV outputs from the aging
analysis pipeline. All paths are relative to
`benchmarks/4_Aging/data/aging/`.

| File | Columns | Notes |
| --- | --- | --- |
| `studies.csv` | `study, geo_accession, n_cells_young, n_cells_old, age_def_young, age_def_old` | One row per included study (≥4 studies) |
| `meta_aging_markers.csv` | `gene, n_studies_support, direction, mean_log2fc, mean_adj_p` | 108 validated aging markers (≥2 studies) |
| `de_per_study.csv` | `study, gene, log2fc, p_val, adj_p, direction` | Per-study DESeq2 DE results, full gene list |
| `forest_extra.csv` | `gene, study, log2fc, ci_low, ci_high, adj_p, significant` | Forest-plot data for markers beyond the 8 shown in main Fig 5b |
| `pathway_counts.csv` | `method, n_sig_pathways` | GSEA significant hits per method |
| `celltype_composition.csv` | `study, age_group, celltype, n_cells, pct` | For the composition stacked bar |
| `umap_methods.csv` | `barcode, study, age_group, celltype, method, UMAP1, UMAP2` | Long-form table including `raw`, `scdistill`, `scvi`, `scanvi`, `scdisinfact` |

These files should be exported by the aging analysis machine and copied
into this directory before any of the scripts below are run.

---

## 2. Expected figure panels

Supplementary Figure 6 has **six panels** designed to extend Figure 5
without redundancy:

| Panel | Content | Source script |
| --- | --- | --- |
| A | Forest plots for the remaining validated aging markers (markers other than the 8 in Fig 5b that hit adj p < 0.05 in ≥2 studies) | `S01_forest_extra.R` |
| B | UMAP comparison across 5 methods, coloured by **age group** (young vs old) and **study** | `S02_umap_aging.R` |
| C | Per-study cell-type composition (stacked bar, young vs old) | `S03_composition.R` |
| D | Number of significant aging pathways per method (GSEA, FDR < 0.25) | `S04_pathway_counts.R` |
| E | Cross-study reproducibility heatmap of the 108 validated markers (gene × study; cell colour = signed log2FC) | `S05_marker_heatmap.R` |
| F | Per-method recovery curve for validated aging markers at top-K ranks | `S06_topk_aging.R` |

Aim for ≥16 pt fonts, ≥10 inch figure widths, and bold tile/value labels.
Use the colour palette below (matches the rest of the supplement).

```r
METHOD_COLORS <- c(
  Raw         = "#808080",
  scDistill   = "#E64B35",
  scVI        = "#4DBBD5",
  scANVI      = "#00A087",
  scDisInFact = "#3C5488"
)
```

---

## 3. Script templates

The R scripts under `figures/src/` are scaffolded with TODO comments so
they cannot be run accidentally without the data. Each script:

- Sources a common `00_setup.R` (to be authored once the data lands).
- Reads from `data/aging/` (see table above).
- Writes PDF + PNG into `figures/supplementary/`.
- Uses `BASE_SIZE <- 16` like the rest of the supplement.

When the data is available:

1. Create `figures/src/00_setup.R` mirroring the
   `benchmarks/3_RealData/figures/src/00_setup.R` style (theme,
   `theme_aging`, method palette, path constants).
2. Run the scripts in order (`Rscript figures/src/S01_*.R`, etc.).
3. Copy the resulting PDFs into `article/figures/supplementary/`
   following the naming convention `figS6{A-F}_<short_name>.pdf`.
4. Update `article/plans/supplementary.md` (Supplementary Figure 6)
   with the actual panel descriptions and update the main results
   text (`results.tex` line ~91: replace the TODO comment with the
   real Sup Fig 6 references).

---

## 4. Acceptance criteria for Nature Methods

Sup Fig 6 must establish three claims that the main figure cannot show
on its own:

- **Breadth of the meta-analysis** — that the 108 markers are not driven
  by a single study (panels A + E).
- **Method-level fairness** — that the UMAP comparison and pathway
  counts use the same five methods as the COVID supplement
  (panels B + D).
- **Composition is balanced** — that young/old cells from each study
  contribute proportionally and no method's apparent improvement is
  due to a composition shift (panel C).

If any of those three claims is weak, the figure should be revised
before submission.
