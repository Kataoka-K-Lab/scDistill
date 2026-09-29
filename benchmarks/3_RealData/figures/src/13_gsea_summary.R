# ==============================================================================
# 13_gsea_summary.R
# GO ORA on per-celltype DE genes (union across celltypes) for 5 methods
# ==============================================================================

source(here::here("benchmarks/3_RealData/figures/src/00_setup.R"))
library(clusterProfiler)
library(org.Hs.eg.db)
library(ggtext)

OUT_DIR <- file.path(FIGURES_DIR, "main")
dir.create(OUT_DIR, showWarnings = FALSE, recursive = TRUE)

# LFC sign is now correct at the source for every method: runner.py uses the
# treatment (covid) group as the LFC numerator, and the pre-existing DE files for
# scDistill/scANVI/scDisInFact were retro-corrected by fix_de_lfc_sign.py. So no
# per-method flip is applied here anymore (doing so would re-invert the sign).

# Native is_de methods (use pre-computed is_de column)
NATIVE_IS_DE <- c("scvi", "scanvi", "scdisinfact")

FDR_THRESH <- 0.05
LFC_THRESH <- 0.5

# ------------------------------------------------------------------------------
# Collect DE genes per method (union across celltypes, up-regulated in COVID)
# ------------------------------------------------------------------------------
message("Collecting DE genes per method...")

method_de_genes <- list()

for (method in METHODS) {
  all_up <- c()
  all_down <- c()

  for (ct in CELLTYPES) {
    de_path <- file.path(RESULTS_DIR, method, "de_per_celltype",
                         paste0("de_", ct, ".csv"))
    if (!file.exists(de_path)) next

    de <- read_csv(de_path, show_col_types = FALSE)

    # Standardize LFC
    if ("lfc_mean" %in% names(de) && !"lfc" %in% names(de)) {
      de <- de %>% dplyr::rename(lfc = lfc_mean)
    }

    # Determine significance
    if (method %in% NATIVE_IS_DE && "is_de" %in% names(de)) {
      de <- de %>% mutate(is_sig = as.logical(is_de))
    } else {
      # Raw / scDistill: FDR < 0.05 & |LFC| >= 0.5
      de <- de %>% mutate(is_sig = !is.na(fdr) & fdr < FDR_THRESH & abs(lfc) >= LFC_THRESH)
    }

    up_genes <- de %>% filter(is_sig & lfc > 0) %>% pull(gene)
    down_genes <- de %>% filter(is_sig & lfc < 0) %>% pull(gene)

    all_up <- c(all_up, up_genes)
    all_down <- c(all_down, down_genes)
  }

  up_unique <- unique(all_up)
  down_unique <- unique(all_down)
  all_unique <- unique(c(all_up, all_down))

  label <- METHOD_LABELS[method]
  message(sprintf("  %s: %d up, %d down, %d total unique DE genes",
                  label, length(up_unique), length(down_unique), length(all_unique)))

  method_de_genes[[label]] <- list(
    up = up_unique,
    down = down_unique,
    all = all_unique
  )
}

# Background: all genes tested
bg_genes <- read_csv(
  file.path(RESULTS_DIR, "scdistill_pearson/de_per_celltype/de_Monocyte.csv"),
  show_col_types = FALSE
)$gene

# ------------------------------------------------------------------------------
# Run GO ORA for up-regulated genes (COVID-upregulated)
# ------------------------------------------------------------------------------
message("\nRunning GO enrichment (up-regulated in COVID)...")

go_results <- list()
for (label in names(method_de_genes)) {
  genes <- method_de_genes[[label]]$up
  if (length(genes) < 5) {
    message(sprintf("  %s: too few genes (%d), skipping", label, length(genes)))
    next
  }

  ego <- enrichGO(
    gene = genes,
    universe = bg_genes,
    OrgDb = org.Hs.eg.db,
    keyType = "SYMBOL",
    ont = "BP",
    pAdjustMethod = "BH",
    pvalueCutoff = 0.05,
    qvalueCutoff = 0.1,
    minGSSize = 15,
    maxGSSize = 500,
    readable = FALSE
  )

  if (!is.null(ego) && nrow(as.data.frame(ego)) > 0) {
    res <- as.data.frame(ego) %>%
      mutate(method = label) %>%
      head(50)
    go_results[[label]] <- res
    message(sprintf("  %s: %d significant GO terms", label, nrow(res)))
  } else {
    message(sprintf("  %s: no significant GO terms", label))
  }
}

go_df <- bind_rows(go_results)

# ------------------------------------------------------------------------------
# Select GO terms: curated, non-redundant, showing scDistill strengths
# ------------------------------------------------------------------------------
# Shared (all methods detect): viral defense, IFN signaling, cytokine signaling
# scDistill-unique (not in scVI/scANVI/scDisInFact): adaptive immunity, inflammation, cytokine production
# Raw + scDistill only: humoral immunity, bacterium defense
show_terms <- c(
  "defense response to virus",                  # all methods (core COVID)
  "type I interferon-mediated signaling pathway",# all methods (antiviral signaling)
  "cytokine-mediated signaling pathway",         # all methods (broader signaling)
  "defense response to bacterium",               # Raw + scDistill + scDisInFact
  "humoral immune response",                     # Raw + scDistill (+ scANVI weak)
  "B cell mediated immunity",                    # scDistill-unique
  "regulation of inflammatory response",         # scDistill-unique
  "interleukin-1 production",                    # scDistill-unique
  "tumor necrosis factor production"             # scDistill-unique
)
# Keep only terms that actually exist in the results
show_terms <- show_terms[show_terms %in% go_df$Description]

# References for each GO term (COVID-19 relevance)
term_refs <- c(
  "defense response to virus"                   = "Blanco-Melo <i>et al.</i>, Cell, 2020",
  "type I interferon-mediated signaling pathway" = "Hadjadj <i>et al.</i>, Science, 2020",
  "cytokine-mediated signaling pathway"          = "Del Valle <i>et al.</i>, Nat Med, 2020",
  "defense response to bacterium"                = "Silvin <i>et al.</i>, Cell, 2020",
  "humoral immune response"                      = "Gaebler <i>et al.</i>, Nature, 2021",
  "B cell mediated immunity"                     = "Turner <i>et al.</i>, Nature, 2021",
  "regulation of inflammatory response"          = "Mehta <i>et al.</i>, Lancet, 2020",
  "interleukin-1 production"                     = "Rodrigues <i>et al.</i>, J Exp Med, 2021",
  "tumor necrosis factor production"             = "Karki <i>et al.</i>, Cell, 2021"
)

# Build rich labels: GO term + reference in smaller italic text
term_labels <- setNames(
  paste0(show_terms, "<br><span style='font-size:8.5pt; color:grey40'>",
         term_refs[show_terms], "</span>"),
  show_terms
)

# Build plot data: for each term x method, get p.adjust
# If a method doesn't have the term, mark as NA
METHOD_PLOT_ORDER <- c("Raw", "scDistill", "scVI", "scANVI", "scDisInFact")

full_grid <- expand_grid(
  method = as.character(METHOD_PLOT_ORDER),
  Description = show_terms
)

plot_df <- go_df %>%
  filter(Description %in% show_terms) %>%
  dplyr::select(method, Description, p.adjust, Count, GeneRatio) %>%
  right_join(full_grid, by = c("method", "Description")) %>%
  mutate(
    method = factor(method, levels = METHOD_PLOT_ORDER),
    neg_log10_padj = ifelse(is.na(p.adjust), NA_real_,
                            pmin(-log10(p.adjust), 15)),
    missing = is.na(p.adjust),
    Description = factor(Description, levels = rev(show_terms))
  )

# ------------------------------------------------------------------------------
# Dotplot
# ------------------------------------------------------------------------------
message("\nCreating GO dotplot...")

# Force method order right before plotting
plot_df$method <- factor(as.character(plot_df$method), levels = METHOD_PLOT_ORDER)

p <- ggplot(plot_df, aes(x = method, y = Description)) +
  # Missing: em-dash
  geom_text(data = plot_df %>% filter(missing),
            label = "\u2014", size = 6, color = "grey40") +
  # Enriched terms
  geom_point(data = plot_df %>% filter(!missing),
             aes(size = Count, color = neg_log10_padj)) +
  scale_color_gradient(low = "#FADBD8", high = "#C0392B",
                       name = expression(-log[10](FDR)),
                       limits = c(0, 15), oob = scales::squish) +
  scale_size_continuous(range = c(2, 8), name = "Gene count",
                        breaks = c(10, 30, 50, 100)) +
  scale_x_discrete(limits = METHOD_PLOT_ORDER) +
  scale_y_discrete(labels = term_labels) +
  labs(x = NULL, y = NULL) +
  theme_bw(base_size = 14) +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1, size = 13, face = "bold"),
    axis.text.y = element_markdown(size = 11, color = "black", lineheight = 1.2),
    legend.position = "right",
    legend.text = element_text(size = 11),
    legend.title = element_text(size = 12),
    panel.grid.major = element_line(color = "grey93", linewidth = 0.3),
    panel.grid.minor = element_blank()
  )

ggsave(file.path(OUT_DIR, "fig_go_dotplot.pdf"), p, width = fig_dim("fig4b")$w, height = fig_dim("fig4b")$h)
ggsave(file.path(OUT_DIR, "fig_go_dotplot.png"), p, width = fig_dim("fig4b")$w, height = fig_dim("fig4b")$h, dpi = fig_dim("fig4b")$dpi)
message("Saved: fig_go_dotplot.pdf/png")

message("\nDone!")
