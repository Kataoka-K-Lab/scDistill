#!/usr/bin/env Rscript
# ==============================================================================
# S01_scalability.R - Supplementary Figure 9
# Runtime and peak memory across dataset sizes for Harmony / scVI / scDistill.
# ==============================================================================

library(tidyverse)
library(patchwork)

BASE_DIR    <- here::here("benchmarks/6_Scalability")
DATA_PATH   <- file.path(BASE_DIR, "results/scalability_main.csv")
OUTPUT_DIR  <- file.path(BASE_DIR, "figures/supplementary")
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

BASE_SIZE <- 16

METHOD_COLORS <- c(
  "Harmony"     = "#999999",
  "scDistill"   = "#E64B35",
  "scVI"        = "#4DBBD5",
  "scANVI"      = "#00A087",
  "scDisInFact" = "#3C5488"
)
method_levels <- c("scDistill", "scVI", "scANVI", "scDisInFact", "Harmony")

df <- read_csv(DATA_PATH, show_col_types = FALSE) %>%
  filter(!is.na(runtime_s), method %in% method_levels) %>%
  mutate(method = factor(method, levels = method_levels))

# Use peak GPU memory if available, else CPU RSS as the y-axis
df <- df %>%
  mutate(peak_mib = ifelse(peak_gpu_mib > 0, peak_gpu_mib, peak_cpu_mib),
         memory_kind = ifelse(peak_gpu_mib > 0, "GPU", "CPU"))

scal_theme <- theme_bw(base_size = BASE_SIZE) +
  theme(
    panel.grid.minor = element_blank(),
    plot.title = element_text(face = "bold", size = BASE_SIZE + 1, hjust = 0.5),
    legend.position = "bottom",
    legend.text = element_text(size = BASE_SIZE - 1),
    legend.title = element_text(face = "bold", size = BASE_SIZE - 1),
    axis.title = element_text(size = BASE_SIZE - 1),
    axis.text = element_text(size = BASE_SIZE - 2)
  )

# Panel A: runtime vs n_cells (log-log)
p_runtime <- ggplot(df, aes(x = n_cells, y = runtime_s,
                            color = method, group = method)) +
  geom_line(linewidth = 1.4) +
  geom_point(size = 4) +
  scale_color_manual(values = METHOD_COLORS, name = NULL) +
  scale_x_log10(breaks = c(10000, 25000, 50000, 93748),
                labels = c("10K", "25K", "50K", "94K")) +
  scale_y_log10() +
  labs(
    title = "Runtime vs dataset size",
    x = "# Cells", y = "Runtime (s, log scale)"
  ) +
  scal_theme

# Panel B: peak memory vs n_cells
mem_kind <- unique(df$memory_kind)[1]
p_memory <- ggplot(df, aes(x = n_cells, y = peak_mib,
                            color = method, group = method)) +
  geom_line(linewidth = 1.4) +
  geom_point(size = 4) +
  scale_color_manual(values = METHOD_COLORS, name = NULL) +
  scale_x_log10(breaks = c(10000, 25000, 50000, 93748),
                labels = c("10K", "25K", "50K", "94K")) +
  scale_y_continuous(labels = scales::comma) +
  labs(
    title = sprintf("Peak %s memory vs dataset size", mem_kind),
    x = "# Cells", y = sprintf("Peak %s memory (MiB)", mem_kind)
  ) +
  scal_theme

p_combined <- (p_runtime | p_memory) +
  plot_layout(guides = "collect") &
  theme(legend.position = "bottom")

p_combined <- p_combined +
  plot_annotation(
    title = "Scalability across methods on COVID PBMC subsamples (10K-94K cells)",
    subtitle = "Single-pass CPU measurement, 20 training epochs. Harmony (the scDistill teacher) is shown as a baseline; the gap between Harmony and scDistill is the distillation overhead.",
    theme = theme(
      plot.title = element_text(face = "bold", size = BASE_SIZE + 3, hjust = 0.5),
      plot.subtitle = element_text(size = BASE_SIZE - 1, hjust = 0.5, color = "grey30")
    )
  )

ggsave(file.path(OUTPUT_DIR, "figS9_scalability.pdf"),
       p_combined, width = 16, height = 7)
ggsave(file.path(OUTPUT_DIR, "figS9_scalability.png"),
       p_combined, width = 16, height = 7, dpi = 300)

message("Saved: figS9_scalability.pdf/png")
