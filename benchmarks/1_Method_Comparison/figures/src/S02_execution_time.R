#!/usr/bin/env Rscript
# ==============================================================================
# S02_execution_time.R - Supplementary Figure 1B
# Method execution time across simulation scenarios (9 methods x 6 scenarios)
# ==============================================================================

source(here::here("benchmarks/1_Method_Comparison/figures/src/00_setup.R"))

OUTPUT_DIR <- file.path(FIGURES_DIR, "supplementary")
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

BASE_SIZE <- 12

# ------------------------------------------------------------------------------
# Load benchmark results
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

df <- df %>%
  filter(method %in% names(METHOD_LABELS), method != "scgen",
         method != "scdistill_fastmnn") %>%
  mutate(method_label = METHOD_LABELS[method])

# Order methods by median execution time
method_order <- df %>%
  group_by(method_label) %>%
  summarise(med_time = median(training_time, na.rm = TRUE), .groups = "drop") %>%
  arrange(med_time) %>%
  pull(method_label)

df <- df %>%
  mutate(method_label = factor(method_label, levels = method_order))

scenario_labels <- c(
  "1" = "S1: Balanced",
  "2" = "S2: Multi-cov",
  "3" = "S3: Imbalanced",
  "4" = "S4: Weak conf",
  "5" = "S5: Strong conf",
  "6" = "S6: ZINB"
)
df <- df %>%
  mutate(scenario_label = factor(scenario_labels[as.character(scenario)],
                                 levels = scenario_labels))

# ==============================================================================
# Panel A: Faceted bar plot per scenario
# ==============================================================================
message("Creating per-scenario execution time bars...")

p_facet <- ggplot(df, aes(x = method_label, y = training_time, fill = method_label)) +
  geom_col(width = 0.75, alpha = 0.92) +
  geom_text(aes(label = sprintf("%.0fs", training_time)),
            hjust = -0.15, size = 4.0, fontface = "bold") +
  coord_flip() +
  facet_wrap(~ scenario_label, nrow = 2) +
  scale_fill_manual(
    values = setNames(
      unname(METHOD_COLORS[
        setNames(names(METHOD_LABELS), unname(METHOD_LABELS))[levels(df$method_label)]
      ]),
      levels(df$method_label)
    ),
    guide = "none"
  ) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.25))) +
  labs(
    title = "Method execution time across simulation scenarios",
    subtitle = "Total time (training + correction + evaluation), seconds",
    x = NULL, y = "Execution time (s)"
  ) +
  theme_bw(base_size = BASE_SIZE) +
  theme(
    panel.grid.minor = element_blank(),
    panel.grid.major.y = element_blank(),
    strip.background = element_rect(fill = "grey92", color = NA),
    strip.text = element_text(face = "bold", size = BASE_SIZE - 1),
    plot.title = element_text(face = "bold", size = BASE_SIZE + 2, hjust = 0.5),
    plot.subtitle = element_text(size = BASE_SIZE - 1, hjust = 0.5, color = "grey30"),
    axis.text.y = element_text(size = BASE_SIZE - 1),
    axis.text.x = element_text(size = BASE_SIZE - 2)
  )

ggsave(file.path(OUTPUT_DIR, "figS1_execution_time.pdf"),
       p_facet, width = fig_dim("figS2b")$w, height = fig_dim("figS2b")$h)
ggsave(file.path(OUTPUT_DIR, "figS1_execution_time.png"),
       p_facet, width = fig_dim("figS2b")$w, height = fig_dim("figS2b")$h, dpi = fig_dim("figS2b")$dpi)
message("Saved: figS1_execution_time.pdf/png")

# Cleanup deprecated alternate filename if present
for (alt in c("fig05_execution_time")) {
  for (ext in c("pdf", "png")) {
    fp <- file.path(OUTPUT_DIR, paste0(alt, ".", ext))
    if (file.exists(fp)) { file.remove(fp); message("Removed: ", basename(fp)) }
  }
}

message("\nSupplementary Figure 1B (execution time) complete!")
