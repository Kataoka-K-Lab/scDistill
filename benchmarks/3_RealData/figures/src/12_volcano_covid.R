# ==============================================================================
# 12_volcano_covid.R
# Volcano plots per cell type × method with COVID-related genes highlighted
# Significance thresholds match compute_covid_gene_detection.py:
#   - Raw, scDistill, scVI: FDR < 0.05 & |LFC| >= 0.5
#   - scANVI, scDisInFact: pre-computed is_de from native method
# ==============================================================================

source(here::here("benchmarks/3_RealData/figures/src/00_setup.R"))
library(ggrepel)

OUT_DIR <- file.path(FIGURES_DIR, "main")
dir.create(OUT_DIR, showWarnings = FALSE, recursive = TRUE)

# ------------------------------------------------------------------------------
# Load per-celltype COVID gene list
# ------------------------------------------------------------------------------
covid_genes_df <- read_tsv(
  file.path(BASE_DIR, "meta/covid_genes.tsv"),
  show_col_types = FALSE
)

# All 5 methods
show_methods <- METHODS
show_method_order <- unname(METHOD_LABELS)

# Representative cell types
show_celltypes <- c("Monocyte", "CD8_T", "B")

# Thresholds (matching compute_covid_gene_detection.py)
FDR_THRESHOLD <- 0.05
LFC_THRESHOLD <- 0.5

# Methods that use pre-computed is_de (native method threshold)
# scVI/scANVI: Bayesian posterior (proba_de), not frequentist FDR
# scDisInFact: gene_score 95th percentile
NATIVE_IS_DE_METHODS <- c("scvi", "scanvi", "scdisinfact")

# Methods with inverted LFC sign convention
# Raw/scDistill/scVI: positive LFC = UP in COVID (empirically verified with ISGs)
# scANVI/scDisInFact: positive LFC = UP in Healthy (inverted)
# Flip these so all methods use: positive LFC = UP in COVID
LFC_FLIP_METHODS <- c("scanvi", "scdisinfact")

# ------------------------------------------------------------------------------
# Load DE results and annotate COVID genes
# ------------------------------------------------------------------------------
all_de <- list()

for (method in show_methods) {
  for (ct in show_celltypes) {

    # Read CSV directly (not via load_de_results) to preserve native is_de
    de_path <- file.path(RESULTS_DIR, method, "de_per_celltype",
                         paste0("de_", ct, ".csv"))
    if (!file.exists(de_path)) {
      message("  Skipping: ", method, " / ", ct, " (file not found)")
      next
    }

    de <- read_csv(de_path, show_col_types = FALSE)

    # Standardize LFC column
    if ("lfc_mean" %in% names(de) && !"lfc" %in% names(de)) {
      de <- de %>% rename(lfc = lfc_mean)
    }

    # Flip LFC sign for methods with inverted convention
    # so that positive LFC = UP in COVID for all methods
    if (method %in% LFC_FLIP_METHODS) {
      de <- de %>% mutate(lfc = -lfc)
    }

    # Derive FDR for methods that don't have it natively
    if (method %in% c("scvi", "scanvi")) {
      if ("proba_not_de" %in% names(de) && !"fdr" %in% names(de)) {
        de <- de %>% mutate(fdr = proba_not_de)
      } else if ("proba_de" %in% names(de) && !"fdr" %in% names(de)) {
        de <- de %>% mutate(fdr = 1 - proba_de)
      }
    } else if (method == "scdisinfact") {
      if ("gene_score" %in% names(de) && !"fdr" %in% names(de)) {
        de <- de %>% mutate(fdr = 1 / (gene_score + 1))
      }
    }

    # Determine significance (matching compute_covid_gene_detection.py)
    if (method %in% NATIVE_IS_DE_METHODS) {
      # Use pre-computed is_de from native method
      if ("is_de" %in% names(de)) {
        de <- de %>% mutate(is_de_final = as.logical(is_de))
      } else if ("is_de_fdr_0.05" %in% names(de)) {
        de <- de %>% mutate(is_de_final = as.logical(is_de_fdr_0.05))
      } else {
        de <- de %>% mutate(is_de_final = FALSE)
      }
    } else {
      # Apply uniform threshold: FDR < 0.05 & |LFC| >= 0.5
      de <- de %>%
        mutate(is_de_final = !is.na(fdr) & fdr < FDR_THRESHOLD & abs(lfc) >= LFC_THRESHOLD)
    }

    # Direction from significance
    de <- de %>%
      mutate(
        direction = case_when(
          is_de_final & lfc > 0 ~ "up",
          is_de_final & lfc < 0 ~ "down",
          TRUE ~ "ns"
        )
      )

    # Get COVID genes for this cell type
    ct_covid <- covid_genes_df %>% filter(celltype == ct) %>% pull(gene)

    de <- de %>%
      mutate(
        is_covid = gene %in% ct_covid,
        neg_log10_fdr = -log10(pmax(fdr, 1e-300)),
        is_covid_sig = is_covid & is_de_final,
        method_key = method,
        method_label = factor(METHOD_LABELS[method], levels = show_method_order),
        celltype_label = factor(CELLTYPE_LABELS[ct], levels = CELLTYPE_LABELS)
      )

    all_de[[length(all_de) + 1]] <- de
  }
}

df <- bind_rows(all_de)

# Cap -log10(FDR) for visualization
FDR_CAP <- 50
df <- df %>% mutate(neg_log10_fdr = pmin(neg_log10_fdr, FDR_CAP))

# ------------------------------------------------------------------------------
# Volcano plot with facet_wrap for independent axes
# ------------------------------------------------------------------------------
message("Creating volcano plots...")

# Background: all non-COVID genes
df_bg <- df %>% filter(!is_covid)

# COVID genes that ARE significant -> colored
df_covid_sig <- df %>% filter(is_covid_sig)

# COVID genes that are NOT significant -> gray
df_covid_ns <- df %>% filter(is_covid & !is_covid_sig)

# Labels: ALL significant COVID genes
df_label <- df_covid_sig

# Compute per-panel threshold lines from data
# For each method × celltype, find the min -log10(FDR) among is_de=TRUE genes
# This reflects the actual native threshold boundary
df_hline <- df %>%
  filter(is_de_final) %>%
  group_by(method_label, celltype_label, method_key) %>%
  summarise(yintercept = min(neg_log10_fdr, na.rm = TRUE), .groups = "drop")

p <- ggplot() +
  # Background genes (gray)
  geom_point(
    data = df_bg,
    aes(x = lfc, y = neg_log10_fdr),
    size = 0.3, alpha = 0.15, color = "grey75"
  ) +
  # Non-significant COVID genes (gray, slightly larger)
  geom_point(
    data = df_covid_ns,
    aes(x = lfc, y = neg_log10_fdr),
    size = 1.0, alpha = 0.4, color = "grey60"
  ) +
  # Significant COVID genes (colored by direction)
  geom_point(
    data = df_covid_sig,
    aes(x = lfc, y = neg_log10_fdr, color = direction),
    size = 2.0, alpha = 0.85
  ) +
  # Labels for significant COVID genes
  geom_text_repel(
    data = df_label,
    aes(x = lfc, y = neg_log10_fdr, label = gene, color = direction),
    size = 2.5, fontface = "italic",
    max.overlaps = Inf,
    segment.size = 0.3, segment.alpha = 0.5,
    box.padding = 0.3, point.padding = 0.2,
    min.segment.length = 0.1,
    show.legend = FALSE
  ) +
  # FDR threshold line (only for methods with standard FDR)
  geom_hline(
    data = df_hline,
    aes(yintercept = yintercept),
    linetype = "dashed", color = "grey50", linewidth = 0.3
  ) +
  # LFC threshold lines
  geom_vline(xintercept = c(-LFC_THRESHOLD, LFC_THRESHOLD),
             linetype = "dashed", color = "grey50", linewidth = 0.3) +
  # Facets: each panel independent
  facet_wrap(celltype_label ~ method_label, scales = "free", ncol = length(show_methods)) +
  # Colors
  scale_color_manual(
    values = c("up" = "#E64B35", "down" = "#3C5488", "ns" = "#999999"),
    labels = c("up" = "Up in COVID", "down" = "Down in COVID", "ns" = "NS"),
    name = "COVID gene"
  ) +
  labs(
    x = "Log2 Fold Change (COVID vs Healthy)",
    y = expression(-log[10](FDR))
  ) +
  theme_bw(base_size = 11) +
  theme(
    panel.grid.minor = element_blank(),
    strip.background = element_rect(fill = "grey95", color = NA),
    strip.text = element_text(face = "bold", size = 10),
    legend.position = "bottom",
    legend.text = element_text(size = 11),
    legend.title = element_text(size = 12, face = "bold"),
    axis.title = element_text(size = 11),
    axis.text = element_text(size = 8)
  )

ggsave(file.path(OUT_DIR, "fig_volcano_covid.pdf"), p, width = 14, height = 9)
ggsave(file.path(OUT_DIR, "fig_volcano_covid.png"), p, width = 14, height = 9, dpi = 300)
message("Saved: fig_volcano_covid.pdf/png")

message("\nDone!")
