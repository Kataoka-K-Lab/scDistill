#!/usr/bin/env Rscript
# ==============================================================================
# S01_scalability.R - Supplementary Figure 1
# Runtime and peak memory across dataset sizes for scDistill / scVI / scANVI /
# scDisInFact, with the Harmony teacher's one-time cost shown as a separate
# baseline (constructed from the teacher_s column of the scDistill rows, since
# the teacher runs inside the scDistill process and is not a method row).
# scDistill's plotted runtime is the distillation (student) network alone, so
# its end-to-end cost is the sum of the scDistill and Harmony curves.
# ==============================================================================

library(tidyverse)
library(patchwork)
source(here::here("benchmarks/figure_config.R"))

BASE_DIR    <- here::here("benchmarks/6_Scalability")
DATA_PATH   <- file.path(BASE_DIR, "results/scalability_main.csv")
OUTPUT_DIR  <- file.path(BASE_DIR, "figures/supplementary")
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

BASE_SIZE <- 16

METHOD_COLORS <- c(
  "scDistill"   = "#E64B35",
  "scVI"        = "#4DBBD5",
  "scANVI"      = "#00A087",
  "scDisInFact" = "#3C5488",
  "Harmony (teacher)" = "#999999"
)
method_levels <- c("scDistill", "scVI", "scANVI", "scDisInFact", "Harmony (teacher)")

raw <- read_csv(DATA_PATH, show_col_types = FALSE)

# The four deep generative methods (scDistill runtime = student network only).
methods_df <- raw %>%
  filter(!is.na(runtime_s),
         method %in% c("scDistill", "scVI", "scANVI", "scDisInFact")) %>%
  select(method, n_cells, runtime_s, peak_gpu_mib, peak_cpu_mib)

# Harmony teacher's one-time cost, reconstructed from scDistill's teacher_s
# (runtime only; the teacher shares the scDistill process so it has no separate
# peak-memory measurement).
harmony_df <- raw %>%
  filter(method == "scDistill", !is.na(teacher_s)) %>%
  transmute(method = "Harmony (teacher)", n_cells, runtime_s = teacher_s)

rt_df <- bind_rows(methods_df %>% select(method, n_cells, runtime_s), harmony_df) %>%
  mutate(method = factor(method, levels = method_levels))

mem_df <- methods_df %>%
  mutate(peak_mib = ifelse(peak_gpu_mib > 0, peak_gpu_mib, peak_cpu_mib),
         memory_kind = ifelse(peak_gpu_mib > 0, "GPU", "CPU"),
         method = factor(method, levels = method_levels))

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

# Panel A: runtime vs n_cells (log-log). scDistill = student network; Harmony =
# teacher one-time cost (dashed). End-to-end scDistill = scDistill + Harmony.
p_runtime <- ggplot(rt_df, aes(x = n_cells, y = runtime_s,
                               color = method, group = method,
                               linetype = method == "Harmony (teacher)")) +
  geom_line(linewidth = 1.4) +
  geom_point(size = 4) +
  scale_color_manual(values = METHOD_COLORS, name = NULL) +
  scale_linetype_manual(values = c(`FALSE` = "solid", `TRUE` = "longdash"),
                        guide = "none") +
  scale_x_log10(breaks = c(10000, 25000, 50000, 93748),
                labels = c("10K", "25K", "50K", "94K")) +
  scale_y_log10() +
  labs(
    title = "Runtime vs dataset size",
    x = "# Cells", y = "Runtime (s, log scale)"
  ) +
  scal_theme

# Panel B: peak memory vs n_cells (the four methods; Harmony has no separate
# measurement). Reported as process peak resident set size.
mem_kind <- unique(mem_df$memory_kind)[1]
p_memory <- ggplot(mem_df, aes(x = n_cells, y = peak_mib,
                               color = method, group = method)) +
  geom_line(linewidth = 1.4) +
  geom_point(size = 4) +
  scale_color_manual(values = METHOD_COLORS, name = NULL) +
  scale_x_log10(breaks = c(10000, 25000, 50000, 93748),
                labels = c("10K", "25K", "50K", "94K")) +
  scale_y_continuous(labels = scales::comma) +
  guides(color = "none") +   # single shared legend comes from the runtime panel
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
    title = "Scalability on COVID PBMC subsamples (10K-94K cells)",
    subtitle = "scDistill runtime = distillation (student) network; Harmony teacher (dashed) is a one-time cost.",
    theme = theme(
      plot.title = element_text(face = "bold", size = BASE_SIZE + 3, hjust = 0.5),
      plot.subtitle = element_text(size = BASE_SIZE - 1, hjust = 0.5, color = "grey30"),
      plot.margin = margin(t = 12, r = 8, b = 4, l = 8)
    )
  )

ggsave(file.path(OUTPUT_DIR, "figS1_scalability.pdf"),
       p_combined, width = fig_dim("figS1")$w, height = fig_dim("figS1")$h)
ggsave(file.path(OUTPUT_DIR, "figS1_scalability.png"),
       p_combined, width = fig_dim("figS1")$w, height = fig_dim("figS1")$h, dpi = fig_dim("figS1")$dpi)

message("Saved: figS1_scalability.pdf/png")
