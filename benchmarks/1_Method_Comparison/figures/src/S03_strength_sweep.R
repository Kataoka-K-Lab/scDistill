#!/usr/bin/env Rscript
# ==============================================================================
# S03_strength_sweep.R - Supplementary Figure 1, integration-metric sweep panel
# Batch Correction and Bio Conservation vs batch effect strength (bio = medium).
# Only the batch-effect-strength axis is shown: it uses grid scenarios 10/12/14,
# which have complete coverage of all methods. The biological-signal sweep is
# omitted here because (i) the DE F1 biological-signal sweep is already in main
# Fig 2b, and (ii) the strong-biological-signal grid cell (scenario 16) was not
# completed for all methods, which would leave truncated lines.
# ==============================================================================

source(here::here("benchmarks/1_Method_Comparison/figures/src/00_setup.R"))

OUTPUT_DIR <- file.path(FIGURES_DIR, "supplementary")
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

BASE_SIZE <- 12

# ------------------------------------------------------------------------------
# Load grid scenario results
# ------------------------------------------------------------------------------
message("Loading grid scenario results...")

records <- list()
for (scenario in GRID_SCENARIOS) {
  csv_path <- file.path(RESULTS_DIR, paste0("scenario", scenario),
                        "benchmark_summary.csv")
  if (file.exists(csv_path)) {
    data <- read_csv(csv_path, show_col_types = FALSE) %>%
      mutate(scenario = scenario)
    records[[length(records) + 1]] <- data
  }
}
df <- bind_rows(records) %>%
  left_join(GRID_SCENARIO_INFO, by = "scenario")

df <- df %>%
  filter(method %in% names(METHOD_LABELS), method != "scgen",
         method != "scdistill_fastmnn") %>%
  mutate(
    method_label = METHOD_LABELS[method],
    method_label = factor(method_label, levels = c(
      "scDistill", "scVI", "scANVI", "scDisInFact",
      "Harmony", "FastMNN", "Symphony", "LIGER", "BBKNN", "Raw"
    )),
    batch_strength = factor(batch_strength, levels = c("weak", "medium", "strong")),
    bio_strength = factor(bio_strength, levels = c("weak", "medium", "strong"))
  )

# Batch-effect sweep with biological signal fixed at medium (scenarios 10/12/14).
df_batch_sweep <- df %>% filter(bio_strength == "medium")

# Drop method levels that are entirely absent so the legend matches the data.
present <- df_batch_sweep %>%
  filter(!is.na(batch_correction)) %>%
  distinct(method_label) %>% pull(method_label) %>% as.character()
df_batch_sweep <- df_batch_sweep %>%
  mutate(method_label = factor(as.character(method_label),
                               levels = intersect(levels(method_label), present)))

label_to_key <- setNames(names(METHOD_LABELS), unname(METHOD_LABELS))
method_colors_named <- setNames(
  unname(METHOD_COLORS[label_to_key[levels(df_batch_sweep$method_label)]]),
  levels(df_batch_sweep$method_label)
)

strength_theme <- theme_bw(base_size = BASE_SIZE) +
  theme(
    panel.grid.minor = element_blank(),
    plot.title = element_text(face = "bold", size = BASE_SIZE + 1, hjust = 0.5),
    legend.position = "bottom",
    legend.title = element_text(face = "bold", size = BASE_SIZE - 1),
    legend.text = element_text(size = BASE_SIZE - 2),
    axis.title = element_text(size = BASE_SIZE - 1),
    axis.text = element_text(size = BASE_SIZE - 2)
  )

build_panel <- function(score_var, ylab) {
  ggplot(df_batch_sweep, aes(x = batch_strength, y = .data[[score_var]],
                             color = method_label, group = method_label)) +
    geom_line(linewidth = 1.4) +
    geom_point(size = 3.5) +
    scale_color_manual(values = method_colors_named, name = "Method") +
    scale_x_discrete(labels = c("weak" = "Weak", "medium" = "Medium", "strong" = "Strong")) +
    scale_y_continuous(limits = c(0, 1.0)) +
    labs(title = ylab, x = "Batch effect strength", y = ylab) +
    strength_theme +
    guides(color = guide_legend(nrow = 2))
}

p_bc <- build_panel("batch_correction", "Batch Correction")
p_bio <- build_panel("bio_conservation", "Bio Conservation")

p_combined <- (p_bc | p_bio) +
  plot_layout(guides = "collect") &
  theme(legend.position = "bottom")

p_combined <- p_combined +
  plot_annotation(
    title = "Integration metrics vs batch effect strength\n(biological signal fixed at medium)",
    theme = theme(plot.title = element_text(face = "bold",
                                            size = BASE_SIZE + 2, hjust = 0.5))
  )

ggsave(file.path(OUTPUT_DIR, "figS1_integration_sweep.pdf"),
       p_combined, width = fig_dim("figS2c")$w, height = fig_dim("figS2c")$h)
ggsave(file.path(OUTPUT_DIR, "figS1_integration_sweep.png"),
       p_combined, width = fig_dim("figS2c")$w, height = fig_dim("figS2c")$h, dpi = fig_dim("figS2c")$dpi)
message("Saved: figS1_integration_sweep.pdf/png")

# Cleanup superseded outputs (the old split/truncated sweeps).
for (alt in c("figS1_batch_correction_sweep", "figS1_bio_conservation_sweep",
              "fig12_batch_correction_sweep", "fig13_bio_conservation_sweep")) {
  for (ext in c("pdf", "png")) {
    fp <- file.path(OUTPUT_DIR, paste0(alt, ".", ext))
    if (file.exists(fp)) { file.remove(fp); message("Removed: ", basename(fp)) }
  }
}

message("\nSupplementary Figure 1 integration sweep complete!")
