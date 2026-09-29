#!/usr/bin/env Rscript
# ==============================================================================
# fig1b_scalability.R - MAIN Figure 1b
# Runtime and peak memory vs dataset size (scVI vs scDistill), real measurements
# from benchmarks/6_Scalability/results/scalability_main.csv (COVID PBMC, tiled
# beyond the native size for the largest points).
# ==============================================================================

library(tidyverse)
library(patchwork)
source(here::here("benchmarks/figure_config.R"))

BASE_DIR   <- here::here("benchmarks/6_Scalability")
DATA_PATH  <- file.path(BASE_DIR, "results/scalability_main.csv")
OUTPUT_DIR <- file.path(BASE_DIR, "figures/main")
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

BASE_SIZE <- 13

# Method colors consistent with the rest of the paper
METHOD_COLORS <- c("scDistill" = "#E64B35", "scVI" = "#4DBBD5",
                   "scANVI" = "#00A087", "scDisInFact" = "#3C5488")
method_levels <- c("scDistill", "scVI", "scANVI", "scDisInFact")

df <- read_csv(DATA_PATH, show_col_types = FALSE) %>%
  filter(!is.na(runtime_s), method %in% method_levels) %>%
  mutate(
    method = factor(method, levels = method_levels),
    runtime_min = runtime_s / 60,
    peak_gb = ifelse(peak_gpu_mib > 0, peak_gpu_mib, peak_cpu_mib) / 1024
  )

size_breaks <- sort(unique(df$n_cells))
size_labels <- ifelse(size_breaks >= 1000,
                      paste0(round(size_breaks / 1000), "K"),
                      as.character(size_breaks))

thm <- theme_bw(base_size = BASE_SIZE) +
  theme(
    panel.grid.minor = element_blank(),
    plot.title = element_text(face = "bold", size = BASE_SIZE, hjust = 0.5),
    legend.position = "top",
    legend.title = element_blank(),
    legend.text = element_text(size = BASE_SIZE - 1),
    axis.title = element_text(size = BASE_SIZE - 1),
    axis.text = element_text(size = BASE_SIZE - 2),
    axis.text.x = element_text(angle = 30, hjust = 1)
  )

p_rt <- ggplot(df, aes(n_cells, runtime_min, color = method, group = method)) +
  geom_line(linewidth = 1.2) + geom_point(size = 2.6) +
  scale_color_manual(values = METHOD_COLORS) +
  scale_x_log10(breaks = size_breaks, labels = size_labels) +
  scale_y_log10() +
  labs(title = "Runtime", x = "Number of cells", y = "Runtime (min, log scale)") +
  thm

p_mem <- ggplot(df, aes(n_cells, peak_gb, color = method, group = method)) +
  geom_line(linewidth = 1.2) + geom_point(size = 2.6) +
  scale_color_manual(values = METHOD_COLORS) +
  scale_x_log10(breaks = size_breaks, labels = size_labels) +
  labs(title = "Peak memory", x = "Number of cells", y = "Peak memory (GB)") +
  thm

p <- (p_rt | p_mem) + plot_layout(guides = "collect") &
  theme(legend.position = "top")

ggsave(file.path(OUTPUT_DIR, "fig1b_scalability.pdf"), p, width = fig_dim("fig1b")$w, height = fig_dim("fig1b")$h)
ggsave(file.path(OUTPUT_DIR, "fig1b_scalability.png"), p, width = fig_dim("fig1b")$w, height = fig_dim("fig1b")$h, dpi = fig_dim("fig1b")$dpi)
message("Saved: fig1b_scalability.pdf/png")

# Print summary for the manuscript text
df %>%
  select(method, n_cells, runtime_min, peak_gb) %>%
  arrange(n_cells, method) %>%
  print(n = Inf)
