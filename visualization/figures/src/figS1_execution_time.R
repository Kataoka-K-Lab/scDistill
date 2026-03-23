#!/usr/bin/env Rscript
# ==============================================================================
# Figure S1: Execution time - individual panels
# ==============================================================================

library(tidyverse)
library(patchwork)
library(ggsci)

OUTPUT_DIR <- here::here("visualization/figures/supplementary")
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

save_fig <- function(p, name, w, h) {
  ggsave(file.path(OUTPUT_DIR, paste0(name, ".pdf")), p, width = w, height = h)
  ggsave(file.path(OUTPUT_DIR, paste0(name, ".png")), p, width = w, height = h, dpi = 600)
  message("Saved: ", name)
}

# ==============================================================================
# S1a: Method comparison
# ==============================================================================
message("Fig S1a: method execution time...")
source(here::here("benchmarks/1_Method_Comparison/figures/src/00_setup.R"))
metrics <- load_all_metrics()

time_summary <- metrics %>%
  filter(!is.na(training_time)) %>%
  group_by(method, method_label) %>%
  summarise(mean_time = mean(training_time), sd_time = sd(training_time), .groups = "drop") %>%
  arrange(mean_time) %>%
  mutate(method_label = factor(method_label, levels = rev(method_label)))

p_a <- ggplot(time_summary, aes(x = mean_time, y = method_label, fill = method)) +
  geom_bar(stat = "identity", width = 0.7) +
  geom_errorbar(aes(xmin = pmax(mean_time - sd_time, 0), xmax = mean_time + sd_time),
                width = 0.3, linewidth = 0.4, orientation = "y") +
  geom_text(aes(label = sprintf("%.1fs", mean_time)), hjust = -0.15, size = 4) +
  scale_fill_manual(values = METHOD_COLORS) +
  labs(title = "Training Time (Method Comparison)",
       subtitle = "Mean +/- SD across 6 scenarios",
       x = "Time (seconds)", y = NULL) +
  theme_bw(base_size = 14) +
  theme(legend.position = "none",
        plot.title = element_text(face = "bold", hjust = 0.5),
        plot.subtitle = element_text(hjust = 0.5, size = 11),
        axis.text = element_text(size = 12)) +
  scale_x_continuous(expand = expansion(mult = c(0, 0.25)))

save_fig(p_a, "figS1a_execution_time_methods", 7, 5)

# ==============================================================================
# S1b: Teacher comparison
# ==============================================================================
message("Fig S1b: teacher execution time...")
source(here::here("benchmarks/2_Teachers/figures/src/00_setup.R"))
metrics_t <- load_all_metrics()

time_summary_t <- metrics_t %>%
  filter(!is.na(training_time)) %>%
  group_by(teacher, teacher_label) %>%
  summarise(mean_time = mean(training_time), sd_time = sd(training_time), .groups = "drop") %>%
  arrange(mean_time) %>%
  mutate(teacher_label = factor(teacher_label, levels = rev(teacher_label)))

p_b <- ggplot(time_summary_t, aes(x = mean_time, y = teacher_label, fill = teacher)) +
  geom_bar(stat = "identity", width = 0.7) +
  geom_errorbar(aes(xmin = pmax(mean_time - sd_time, 0), xmax = mean_time + sd_time),
                width = 0.3, linewidth = 0.4, orientation = "y") +
  geom_text(aes(label = sprintf("%.1fs", mean_time)), hjust = -0.15, size = 4) +
  scale_fill_manual(values = TEACHER_COLORS) +
  labs(title = "Training Time (Teacher Comparison)",
       subtitle = "Mean +/- SD across 6 scenarios",
       x = "Time (seconds)", y = NULL) +
  theme_bw(base_size = 14) +
  theme(legend.position = "none",
        plot.title = element_text(face = "bold", hjust = 0.5),
        plot.subtitle = element_text(hjust = 0.5, size = 11),
        axis.text = element_text(size = 12)) +
  scale_x_continuous(expand = expansion(mult = c(0, 0.25)))

save_fig(p_b, "figS1b_execution_time_teachers", 7, 4)

message("Done: Fig S1")
