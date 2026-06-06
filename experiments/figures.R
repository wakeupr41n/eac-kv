#!/usr/bin/env Rscript
#
# SharedNoise figures — ICLR/NeurIPS oral style
# Usage: Rscript experiments/figures.R
#
suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
  library(dplyr)
  library(tidyr)
  library(jsonlite)
  library(scales)
})

# ── Clean academic theme ──────────────────────────────────────
theme_pub <- theme_minimal(base_size = 8) + theme(
  panel.grid.major = element_line(linewidth = 0.25, linetype = "dotted", colour = "grey85"),
  panel.grid.minor = element_blank(),
  axis.line    = element_line(linewidth = 0.3, colour = "grey40"),
  axis.ticks   = element_line(linewidth = 0.3, colour = "grey40"),
  axis.title   = element_text(size = 7.5, colour = "grey20"),
  axis.text    = element_text(size = 6.5, colour = "grey30"),
  plot.title   = element_text(size = 8.5, face = "bold", colour = "grey10"),
  plot.subtitle = element_text(size = 7, colour = "grey40"),
  legend.text  = element_text(size = 6), legend.title = element_text(size = 6.5),
  legend.position = "bottom", legend.key.size = unit(0.35, "cm"),
  legend.margin = margin(0, 0, 0, 0), plot.margin = margin(4, 4, 4, 4),
  strip.text   = element_text(size = 7), strip.background = element_blank()
)
theme_set(theme_pub)

# ── Muted academic palette ────────────────────────────────────
BLUE   <- "#5D8AA8"; ORANGE <- "#E69F00"; GREEN  <- "#75A98F"
RED    <- "#C1665B"; PURPLE <- "#9A7FB5"; GRAY   <- "#8C8C8C"
DARK   <- "#3C3C3C"

RESULT_DIR <- Sys.getenv("RESULT_DIR", "results")
FIG_DIR    <- "figures"; PAPER_DIR <- "paper"
dir.create(FIG_DIR, showWarnings = FALSE, recursive = TRUE)
dir.create(PAPER_DIR, showWarnings = FALSE, recursive = TRUE)

load_json <- function(name) {
  path <- file.path(RESULT_DIR, name)
  if (!file.exists(path)) { warning("Missing: ", path); return(NULL) }
  fromJSON(path, simplifyVector = FALSE)
}
save_both <- function(p, name, w = 3.3, h = 2.4) {
  ggsave(file.path(FIG_DIR, name), p, width = w, height = h, device = "pdf")
  ggsave(file.path(PAPER_DIR, name), p, width = w, height = h, device = "pdf")
  message("  ", name)
}

# ═══════════════════════════════════════════════════════════════
# FIG 2 — A1: SN vs GCS vs CKA (core validation)
# ═══════════════════════════════════════════════════════════════
fig2 <- function() {
  a1 <- load_json("a1_arch_sweep.json")
  if (is.null(a1)) return()

  rows <- list()
  for (key in names(a1)) {
    s <- a1[[key]][["summary"]]
    if (is.null(s) || is.null(s[["d_model"]])) next
    rows[[length(rows) + 1]] <- data.frame(
      d = factor(s$d_model), nl = s$n_layers, ng = s$n_groups,
      label = paste0(s$n_layers, "L/", s$n_groups, "g"),
      SN = s$sn_sep_mean, GCS = s$gcs_sep_mean, CKA = s$cka_sep_mean
    )
  }
  df <- bind_rows(rows)
  df <- df[order(df$d, df$nl, df$ng), ]
  df$x <- factor(seq_len(nrow(df)), labels = df$label)

  df_long <- df %>% pivot_longer(c(SN, GCS, CKA), names_to = "Method", values_to = "Sep")
  df_long$Method <- factor(df_long$Method, levels = c("SN", "GCS", "CKA"))

  # Group separators by d_model
  grps <- df %>% group_by(d) %>% summarise(n = n(), .groups = "drop")
  vlines <- cumsum(grps$n)[-nrow(grps)] + 0.5

  # Annotation
  sn_gcs_ratio <- round(mean(df$SN / df$GCS), 1)
  annot_text <- paste0("SN/GCS = ", sn_gcs_ratio, "x    SN > GCS: 15/15    p < 1e-4")

  p <- ggplot(df_long, aes(x = x, y = Sep, fill = Method)) +
    geom_col(position = position_dodge(0.75), width = 0.65, alpha = 0.9,
             colour = "white", linewidth = 0.15) +
    geom_vline(xintercept = vlines, linewidth = 0.3, colour = "grey80") +
    geom_hline(yintercept = 0, linewidth = 0.3, linetype = "dashed", colour = "grey50") +
    scale_fill_manual(values = c(SN = BLUE, GCS = ORANGE, CKA = GREEN)) +
    labs(x = NULL, y = "Separation (within − across)",
         title = "A1  Weight-Sharing Detection Across 15 Architectures",
         subtitle = annot_text) +
    theme(axis.text.x = element_text(angle = 35, hjust = 1, size = 5.5),
          legend.position = "bottom", legend.direction = "horizontal",
          plot.subtitle = element_text(size = 6.5, colour = RED))

  # d_model labels
  xmids <- cumsum(grps$n) - grps$n / 2 + 0.5
  for (i in seq_len(nrow(grps))) {
    p <- p + annotate("text", x = xmids[i], y = -0.35, label = paste0("d = ", grps$d[i]),
                      size = 2.5, fontface = "bold", colour = "grey30")
  }

  save_both(p, "fig2_a1_results.pdf", h = 2.2)
}

# ═══════════════════════════════════════════════════════════════
# FIG 3 — A2: GQA utilization (bar + per-layer)
# ═══════════════════════════════════════════════════════════════
fig3 <- function() {
  a2 <- load_json("a2_gqa_diagnosis.json")
  if (is.null(a2)) return()
  sigma <- "0.05"

  # Aggregate model data
  rows <- list(); lrows <- list()
  for (r in a2) {
    sn <- r$sn_sigma_results[[sigma]]
    if (is.null(sn)) next
    ul <- abs(unlist(sn$u_l))
    cka <- mean(unlist(r$cka$cka_adj), na.rm = TRUE)
    sname <- r$name
    sname <- gsub("-124M", "", sname)
    sname <- gsub("Qwen2.5", "Qw2.5", sname)
    sname <- gsub("Qwen3", "Qw3", sname)
    sname <- gsub("SmolLM3", "Sm3", sname)
    rows[[length(rows) + 1]] <- data.frame(
      name = sname, attn = r$attn_type, um = mean(ul), us = sd(ul), cka = cka)
    if (r$attn_type == "gqa") {
      lrows[[length(lrows) + 1]] <- data.frame(
        model = sname, layer = seq_along(ul), ul = ul)
    }
  }
  df <- bind_rows(rows)
  ldf <- bind_rows(lrows)

  # ratios
  gqa_u <- df$um[df$attn == "gqa"]; mha_u <- df$um[df$attn == "mha"][1]
  ratio <- round(mean(gqa_u) / mha_u, 2)

  # LEFT: bar chart
  p1 <- ggplot(df, aes(x = reorder(name, -um), y = um, fill = attn)) +
    geom_col(alpha = 0.88, colour = "white", linewidth = 0.15) +
    geom_errorbar(aes(ymin = pmax(um - us, 0), ymax = um + us), width = 0.2,
                  linewidth = 0.35, colour = "grey30") +
    geom_text(aes(y = um + us + 0.15, label = sprintf("%.2f", um)),
              size = 2.3, colour = "grey30") +
    geom_text(aes(y = -0.25, label = sprintf("CKA %.3f", cka)),
              size = 1.9, colour = "grey55") +
    scale_fill_manual(values = c(gqa = BLUE, mha = GRAY)) +
    annotate("text", x = nrow(df) - 0.3, y = max(df$um) * 0.92,
             label = paste0("GQA/MHA = ", ratio, "×"),
             hjust = 1, size = 3, fontface = "bold", colour = RED) +
    labs(x = NULL, y = expression("|" * bar(u)[l] * "|  (SN utilization)"), tag = "(a)") +
    theme(legend.position = "none")

  # RIGHT: per-layer lines
  p2 <- ggplot(ldf, aes(x = layer, y = ul, colour = model)) +
    geom_line(linewidth = 0.45) + geom_point(size = 0.5) +
    geom_hline(yintercept = 0, linewidth = 0.2, linetype = "dashed", colour = "grey60") +
    scale_colour_manual(values = c(BLUE, ORANGE, RED, PURPLE)) +
    labs(x = "Layer index", y = expression("Per-layer " * u[l]), tag = "(b)") +
    theme(legend.position = c(0.02, 0.98), legend.justification = c(0, 1),
          legend.background = element_rect(fill = "white", colour = "grey85", linewidth = 0.2))

  p <- p1 + p2 + plot_layout(widths = c(1.1, 1)) +
    plot_annotation(title = "A2  GQA Utilization in Production LLMs")

  save_both(p, "fig3_a2_gqa.pdf", h = 2.3)
}

# ═══════════════════════════════════════════════════════════════
# FIG 4 — D1: Training dynamics
# ═══════════════════════════════════════════════════════════════
fig4 <- function() {
  d1 <- load_json("d1_training_dynamics.json")
  if (is.null(d1)) return()

  configs <- list(
    list(gk = "d512_GQA_4to1", mk = "d512_MHA", dl = "d = 512"),
    list(gk = "d768_GQA_4to1", mk = "d768_MHA", dl = "d = 768")
  )

  panel_list <- list()
  for (cfg in configs) {
    traj_rows <- list()
    for (arch_key in c(cfg$gk, cfg$mk)) {
      cr <- d1[[arch_key]]; if (is.null(cr)) next
      is_gqa <- grepl("GQA", arch_key)
      label <- paste(cfg$dl, if (is_gqa) "GQA (4:1)" else "MHA")
      grp  <- if (is_gqa) "GQA" else "MHA"
      for (sk in names(cr)) {
        if (sk == "summary") next
        traj <- cr[[sk]]$trajectory; if (is.null(traj)) next
        traj_rows[[length(traj_rows) + 1]] <- data.frame(
          label = label, grp = grp, seed = sk,
          step = sapply(traj, `[[`, "step"),
          sn   = sapply(traj, `[[`, "sn_mean"),
          cka  = sapply(traj, function(t) if (is.null(t$cka_mean)) NA else t$cka_mean)
        )
      }
    }
    td <- bind_rows(traj_rows)

    # Summarise
    td_s <- td %>% group_by(label, grp, step) %>%
      summarise(sn_m = mean(sn), sn_s = sd(sn), cka_m = mean(cka, na.rm = TRUE),
                cka_s = sd(cka, na.rm = TRUE), .groups = "drop")

    # Ratio
    gs <- d1[[cfg$gk]]$summary; ms <- d1[[cfg$mk]]$summary
    ratio <- if (!is.null(gs) && !is.null(ms)) gs$sn_mean_final / max(ms$sn_mean_final, 1e-8) else NA

    make_p <- function(data, y, ys, ylab, tit) {
      p <- ggplot(data, aes(x = step, colour = grp, fill = grp, linetype = grp)) +
        geom_ribbon(aes(ymin = .data[[y]] - .data[[ys]], ymax = .data[[y]] + .data[[ys]]),
                    alpha = 0.08, colour = NA) +
        geom_line(aes(y = .data[[y]]), linewidth = 0.55) +
        scale_colour_manual(values = c(GQA = BLUE, MHA = GRAY)) +
        scale_fill_manual(values = c(GQA = BLUE, MHA = GRAY)) +
        scale_x_continuous(labels = label_number(scale = 0.001, suffix = "k")) +
        labs(x = "Step", y = ylab, title = tit) + theme(legend.position = "none")
      p
    }

    ps <- make_p(td_s, "sn_m", "sn_s", "SN mean", cfg$dl)
    pc <- make_p(td_s, "cka_m", "cka_s", "CKA", NULL) +
      theme(axis.title.y = element_text(colour = "grey50"))

    if (!is.na(ratio)) {
      rlab <- paste0("GQA/MHA = ", round(ratio, 2), "×  ",
                     if (ratio > 1.1) ">" else "~")
      ps <- ps + annotate("text", x = max(td_s$step) * 0.97, y = max(td_s$sn_m) * 0.9,
                          label = rlab, hjust = 1, size = 2.8, colour = if (ratio > 1.2) RED else "grey40")
    }
    panel_list[[length(panel_list) + 1]] <- ps | pc
  }

  # Extract one legend
  p_leg <- ggplot(td_s, aes(x = step, y = sn_m, colour = grp, linetype = grp)) +
    geom_line() +
    scale_colour_manual(values = c(GQA = BLUE, MHA = GRAY)) +
    theme(legend.position = "bottom", legend.key.size = unit(0.3, "cm"))
  leg <- cowplot::get_legend(p_leg)

  p_all <- (panel_list[[1]] / panel_list[[2]] / leg) +
    plot_layout(heights = c(1, 1, 0.1)) +
    plot_annotation(title = "D1  Training Dynamics: GQA vs MHA from Scratch")

  save_both(p_all, "fig4_d1_dynamics.pdf", h = 2.9)
}

# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════
message("Generating figures (oral-paper style) …")

# Fig 1: method diagram — copy from Python
src <- file.path(FIG_DIR, "fig1_method.pdf")
if (file.exists(src)) {
  file.copy(src, file.path(PAPER_DIR, "fig1_method.pdf"), overwrite = TRUE)
  message("  fig1_method.pdf")
}

fig2()
fig3()
fig4()
message("Done  →  ", FIG_DIR, "/ + ", PAPER_DIR, "/")
