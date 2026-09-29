#!/usr/bin/env Rscript
# ==============================================================================
# S01_submetrics_heatmap.R - Supplementary Figure 1A
# Individual batch correction and bio conservation submetric scores
# (averaged across 6 simulation scenarios)
# ==============================================================================

source(here::here("benchmarks/1_Method_Comparison/figures/src/00_setup.R"))

OUTPUT_DIR <- file.path(FIGURES_DIR, "supplementary")
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

BASE_SIZE <- 16
TILE_TEXT_SIZE <- 5

# ------------------------------------------------------------------------------
# Load benchmark results from all 6 scenarios
# ------------------------------------------------------------------------------
message("Loading benchmark results from scenarios 1-6...")

records <- list()
for (scenario in 1:6) {
  csv_path <- file.path(RESULTS_DIR, paste0("scenario", scenario),
                        "benchmark_summary.csv")
  if (file.exists(csv_path)) {
    data <- read_csv(csv_path, show_col_types = FALSE) %>%
      mutate(scenario = scenario)
    records[[length(records) + 1]] <- data
  }
}
df <- bind_rows(records)

message(sprintf("Loaded %d records across %d scenarios",
                nrow(df), length(unique(df$scenario))))

df <- df %>%
  filter(method %in% names(METHOD_LABELS), method != "scgen") %>%
  mutate(method_label = METHOD_LABELS[method])

# Method ordering: place scDistill first, Raw last
method_order <- c("scDistill", "scVI", "scANVI", "scDisInFact",
                  "Harmony", "FastMNN", "Symphony", "LIGER", "BBKNN", "Raw")
df <- df %>%
  mutate(method_label = factor(method_label, levels = method_order))

# ------------------------------------------------------------------------------
# Submetric definitions
# ------------------------------------------------------------------------------
batch_submetrics <- c("ilisi", "kbet", "graph_connectivity", "pcr_comparison")
batch_labels <- c(
  "ilisi" = "iLISI",
  "kbet" = "kBET",
  "graph_connectivity" = "Graph Conn.",
  "pcr_comparison" = "PCR Comp."
)

bio_submetrics <- c("kmeans_nmi", "kmeans_ari", "silhouette_label",
                    "clisi", "isolated_labels")
bio_labels <- c(
  "kmeans_nmi" = "NMI",
  "kmeans_ari" = "ARI",
  "silhouette_label" = "Silhouette",
  "clisi" = "cLISI",
  "isolated_labels" = "Isolated Labels"
)

# ==============================================================================
# Combined heatmap (batch + bio side-by-side)
# ==============================================================================
message("Creating combined submetrics heatmap...")

batch_avg <- df %>%
  select(method_label, all_of(batch_submetrics)) %>%
  group_by(method_label) %>%
  summarise(across(everything(), ~mean(.x, na.rm = TRUE)), .groups = "drop") %>%
  pivot_longer(-method_label, names_to = "submetric", values_to = "value") %>%
  mutate(submetric_label = batch_labels[submetric],
         submetric_label = factor(submetric_label, levels = batch_labels))

bio_avg <- df %>%
  select(method_label, all_of(bio_submetrics)) %>%
  group_by(method_label) %>%
  summarise(across(everything(), ~mean(.x, na.rm = TRUE)), .groups = "drop") %>%
  pivot_longer(-method_label, names_to = "submetric", values_to = "value") %>%
  mutate(submetric_label = bio_labels[submetric],
         submetric_label = factor(submetric_label, levels = bio_labels))

base_theme <- theme_bw(base_size = BASE_SIZE) +
  theme(
    panel.grid = element_blank(),
    axis.text.x = element_text(angle = 30, hjust = 1, size = BASE_SIZE - 2),
    axis.text.y = element_text(size = BASE_SIZE - 1),
    plot.title = element_text(face = "bold", size = BASE_SIZE + 1, hjust = 0.5),
    legend.title = element_text(size = BASE_SIZE - 1, face = "bold"),
    legend.text = element_text(size = BASE_SIZE - 2),
    legend.key.height = unit(1.3, "cm")
  )

p_batch <- ggplot(batch_avg, aes(x = submetric_label, y = method_label, fill = value)) +
  geom_tile(color = "white", linewidth = 1) +
  geom_text(aes(label = sprintf("%.2f", value)), size = TILE_TEXT_SIZE,
            color = "black", fontface = "bold") +
  scale_fill_gradient2(low = "#D73027", mid = "#FFFFBF", high = "#1A9850",
                       midpoint = 0.5, limits = c(0, 1),
                       name = "Score") +
  scale_y_discrete(limits = rev) +
  labs(title = "Batch Correction Submetrics", x = NULL, y = NULL) +
  base_theme

p_bio <- ggplot(bio_avg, aes(x = submetric_label, y = method_label, fill = value)) +
  geom_tile(color = "white", linewidth = 1) +
  geom_text(aes(label = sprintf("%.2f", value)), size = TILE_TEXT_SIZE,
            color = "black", fontface = "bold") +
  scale_fill_gradient2(low = "#D73027", mid = "#FFFFBF", high = "#1A9850",
                       midpoint = 0.5, limits = c(0, 1),
                       name = "Score") +
  scale_y_discrete(limits = rev) +
  labs(title = "Biological Conservation Submetrics", x = NULL, y = NULL) +
  base_theme +
  theme(axis.text.y = element_blank(), axis.ticks.y = element_blank())

p_combined <- p_batch + p_bio +
  plot_layout(ncol = 2, widths = c(4, 5), guides = "collect") &
  theme(legend.position = "right")

p_combined <- p_combined +
  plot_annotation(
    title = "Integration submetric scores (mean across 6 simulation scenarios)",
    theme = theme(plot.title = element_text(face = "bold",
                                            size = BASE_SIZE + 2, hjust = 0.5))
  )

ggsave(file.path(OUTPUT_DIR, "figS1_submetrics_heatmap.pdf"),
       p_combined, width = fig_dim("figS2a")$w, height = fig_dim("figS2a")$h)
ggsave(file.path(OUTPUT_DIR, "figS1_submetrics_heatmap.png"),
       p_combined, width = fig_dim("figS2a")$w, height = fig_dim("figS2a")$h, dpi = fig_dim("figS2a")$dpi)
message("Saved: figS1_submetrics_heatmap.pdf/png")

# Cleanup deprecated per-scenario output if it exists
for (ext in c("pdf", "png")) {
  fp <- file.path(OUTPUT_DIR, paste0("figS1_submetrics_per_scenario.", ext))
  if (file.exists(fp)) { file.remove(fp); message("Removed: ", basename(fp)) }
}

message("\nSupplementary Figure 1A (submetrics heatmap) complete!")
