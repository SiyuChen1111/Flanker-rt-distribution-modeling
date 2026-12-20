#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(tidyr)
  library(patchwork)
  library(scales)
  library(papaja)
})

args <- commandArgs(trailingOnly = FALSE)
file_arg <- sub("^--file=", "", args[grepl("^--file=", args)])
script_path <- if (length(file_arg)) normalizePath(file_arg) else normalizePath("code/scripts/make_wr2_best_model_nature_figures.R")
root <- normalizePath(file.path(dirname(script_path), "../.."))
result_dir <- file.path(root, "artifacts/results/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000/wr2_evidence_gate_and_execution_validation")
metric_dir <- file.path(result_dir, "metrics")
out_dir <- file.path(result_dir, "figures_nature_r")
source_dir <- file.path(out_dir, "source_data")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(source_dir, recursive = TRUE, showWarnings = FALSE)

trial <- read.csv(file.path(metric_dir, "execution_trial_level_best.csv"), stringsAsFactors = FALSE)
gap <- read.csv(file.path(metric_dir, "evidence_gap_over_time.csv"), stringsAsFactors = FALSE)
rank <- read.csv(file.path(metric_dir, "gate_all_candidates.csv"), stringsAsFactors = FALSE)
mapping <- read.csv(file.path(result_dir, "../fitting/representative_trial_level_predictions.csv"), stringsAsFactors = FALSE)
stopifnot(nrow(trial) > 0, nrow(gap) > 0, nrow(rank) > 0)

trial$analysis_group <- factor(trial$analysis_group, levels = c("young_20_29", "older_80_89"), labels = c("Young", "Older"))
trial$congruency <- factor(trial$congruency, levels = c("congruent", "incongruent"), labels = c("Congruent", "Incongruent"))
trial$human_correct <- as.logical(trial$human_correct)
trial$model_correct <- as.logical(trial$model_correct)

human <- trial %>% filter(seed_index == 0) %>%
  transmute(trial_id, Age = analysis_group, Condition = congruency, RT = true_rt, Correct = human_correct, Source = "Human")
model <- trial %>%
  transmute(trial_id, seed_index, Age = analysis_group, Condition = congruency, RT = model_rt, Correct = model_correct, Source = "Model")

human_subject <- mapping %>%
  transmute(subject_id = as.character(user_id),
            Age = factor(analysis_group, levels = c("young_20_29", "older_80_89"), labels = c("Young", "Older")),
            Condition = factor(ifelse(as.character(congruency) %in% c("0", "congruent"), "Congruent", "Incongruent"), levels = c("Congruent", "Incongruent")),
            RT = true_rt, Correct = as.logical(human_correct))

trial_subject_candidates <- mapping %>%
  transmute(trial_id = row_index,
            analysis_group = ifelse(analysis_group == "young_20_29", "Young", "Older"),
            subject_id = as.character(user_id), map_rt = true_rt, map_correct = as.logical(human_correct)) %>% distinct()
trial_identity <- trial %>% filter(seed_index == 0) %>% mutate(identity_row = row_number()) %>%
  select(identity_row, trial_id, analysis_group, true_rt, human_correct) %>%
  left_join(trial_subject_candidates, by = c("trial_id", "analysis_group"), relationship = "many-to-many") %>%
  mutate(rt_difference = abs(true_rt - map_rt), correct_mismatch = human_correct != map_correct)
trial_identity <- bind_rows(lapply(split(trial_identity, trial_identity$identity_row), function(z) {
  score <- ifelse(is.na(z$subject_id), Inf, ifelse(is.na(z$correct_mismatch) | z$correct_mismatch, 1e6, 0) + z$rt_difference)
  z[which.min(score), , drop = FALSE]
}))
stopifnot(nrow(trial_identity) == sum(trial$seed_index == 0), !any(is.na(trial_identity$subject_id)),
          !any(trial_identity$correct_mismatch), max(trial_identity$rt_difference) < 1e-5)
trial_subject_map <- trial_identity %>% group_by(analysis_group) %>% mutate(group_row = row_number()) %>% ungroup() %>% select(analysis_group, group_row, subject_id)
model_subject <- trial %>% group_by(seed_index, analysis_group) %>% mutate(group_row = row_number()) %>% ungroup() %>%
  left_join(trial_subject_map, by = c("analysis_group", "group_row"), relationship = "many-to-one") %>%
  transmute(subject_id, seed_index,
            Age = factor(as.character(analysis_group), levels = c("Young", "Older")),
            Condition = factor(as.character(congruency), levels = c("Congruent", "Incongruent")),
            RT = model_rt, Correct = model_correct)
stopifnot(!any(is.na(model_subject$subject_id)))

p_star <- function(p) {
  ifelse(is.na(p), "ns", ifelse(p < .001, "***", ifelse(p < .01, "**", ifelse(p < .05, "*", "ns"))))
}

exact_group_permutation_p <- function(values, groups) {
  older_n <- sum(groups == "Older")
  observed <- abs(mean(values[groups == "Older"]) - mean(values[groups == "Young"]))
  assignments <- combn(seq_along(values), older_n)
  permuted <- apply(assignments, 2, function(ix) abs(mean(values[ix]) - mean(values[-ix])))
  (sum(permuted >= observed - 1e-12) + 1) / (length(permuted) + 1)
}

exact_paired_permutation_p <- function(error, correct) {
  delta <- error - correct
  observed <- abs(mean(delta))
  signs <- expand.grid(rep(list(c(-1, 1)), length(delta)))
  permuted <- abs(as.matrix(signs) %*% delta / length(delta))
  (sum(permuted >= observed - 1e-12) + 1) / (length(permuted) + 1)
}

subject_summary <- function(df) {
  df %>% group_by(Age, Condition) %>%
    summarise(estimate = mean(value), lower = mean(value) - qt(.975, n()-1) * sd(value)/sqrt(n()),
              upper = mean(value) + qt(.975, n()-1) * sd(value)/sqrt(n()), .groups = "drop")
}

age_tests <- function(df, value_col, source_label, panel_label) {
  bind_rows(lapply(levels(df$Condition), function(cond) {
    z <- df[df$Condition == cond, ]
    test <- t.test(z[[value_col]][z$Age == "Young"], z[[value_col]][z$Age == "Older"], paired = FALSE)
    p_value <- if (source_label == "Human") exact_group_permutation_p(z[[value_col]], z$Age) else test$p.value
    data.frame(panel = panel_label, Source = source_label, Condition = cond,
               comparison = "Young vs Older", test = ifelse(source_label == "Human", "exact permutation test", "Welch two-sample t-test"),
               statistic = unname(test$statistic), df = unname(test$parameter), p_raw = p_value)
  })) %>% mutate(p_holm = p.adjust(p_raw, method = "holm"), stars = p_star(p_holm), apa_p = vapply(p_holm, function(x) as.character(papaja::apa_p(x)), character(1)))
}

paired_outcome_tests <- function(df, id_col, source_label) {
  wide <- df %>% select(all_of(id_col), Age, Outcome, value) %>% pivot_wider(names_from = Outcome, values_from = value)
  bind_rows(lapply(levels(wide$Age), function(age) {
    z <- wide[wide$Age == age & complete.cases(wide[, c("Error", "Correct")]), ]
    test <- t.test(z$Error, z$Correct, paired = TRUE)
    p_value <- if (source_label == "Human") exact_paired_permutation_p(z$Error, z$Correct) else test$p.value
    data.frame(panel = "d", Source = source_label, Age = age,
               comparison = "Error vs Correct", test = ifelse(source_label == "Human", "exact paired permutation test", "paired t-test"),
               statistic = unname(test$statistic), df = unname(test$parameter), p_raw = p_value)
  })) %>% mutate(p_holm = p.adjust(p_raw, method = "holm"), stars = p_star(p_holm), apa_p = vapply(p_holm, function(x) as.character(papaja::apa_p(x)), character(1)))
}

pal_age <- c(Young = "#3C6FA8", Older = "#D88C62")
pal_outcome <- c(Error = "#D77B73", Correct = "#66A98B")
pal_condition <- c(Congruent = "#3C6FA8", Incongruent = "#D88C62")

theme_nature <- function(base_size = 7.2) {
  theme_classic(base_size = base_size, base_family = "sans") +
    theme(
      axis.line = element_line(linewidth = 0.35, colour = "black"),
      axis.ticks = element_line(linewidth = 0.35, colour = "black"),
      axis.title = element_text(size = base_size),
      axis.text = element_text(size = base_size - 0.4, colour = "black"),
      legend.title = element_blank(),
      legend.text = element_text(size = base_size - 0.7),
      legend.key.width = unit(10, "pt"),
      strip.background = element_blank(),
      strip.text = element_text(size = base_size, face = "bold"),
      plot.title = element_text(size = base_size + 0.5, face = "bold", hjust = 0),
      plot.tag = element_text(size = 9, face = "bold"),
      panel.spacing = unit(5, "pt"),
      plot.margin = margin(4, 5, 4, 5)
    )
}

save_pub <- function(plot, stem, width_mm = 183, height_mm = 145, dpi = 600) {
  w <- width_mm / 25.4
  h <- height_mm / 25.4
  svglite::svglite(paste0(stem, ".svg"), width = w, height = h, system_fonts = list(sans = "Arial"))
  print(plot); dev.off()
  grDevices::pdf(paste0(stem, ".pdf"), width = w, height = h, family = "Helvetica", useDingbats = FALSE)
  print(plot); dev.off()
  ragg::agg_tiff(paste0(stem, ".tiff"), width = width_mm, height = height_mm, units = "mm", res = dpi, compression = "lzw")
  print(plot); dev.off()
  ragg::agg_png(paste0(stem, ".png"), width = width_mm, height = height_mm, units = "mm", res = 300)
  print(plot); dev.off()
}

bootstrap_summary <- function(df, value_fun, B = 400, seed = 20260711) {
  set.seed(seed)
  groups <- split(df, interaction(df$Age, df$Condition, drop = TRUE))
  bind_rows(lapply(groups, function(g) {
    vals <- replicate(B, value_fun(g[sample.int(nrow(g), nrow(g), replace = TRUE), ]))
    data.frame(Age = g$Age[1], Condition = g$Condition[1], estimate = value_fun(g),
               lower = unname(quantile(vals, .025, na.rm = TRUE)), upper = unname(quantile(vals, .975, na.rm = TRUE)))
  }))
}

accuracy_fun <- function(x) mean(x$Correct) * 100
acc_h <- bootstrap_summary(human, accuracy_fun)
acc_m_seed <- model %>% group_by(seed_index, Age, Condition) %>% summarise(value = mean(Correct) * 100, .groups = "drop")
acc_h_subject <- human_subject %>% group_by(subject_id, Age, Condition) %>% summarise(value = mean(Correct) * 100, .groups = "drop")
acc_m <- acc_m_seed %>% group_by(Age, Condition) %>% summarise(estimate = mean(value), lower = quantile(value, .025), upper = quantile(value, .975), .groups = "drop")
acc_plot <- bind_rows(subject_summary(acc_h_subject) %>% mutate(Source = "Human"), acc_m %>% mutate(Source = "Model"))
write.csv(acc_plot, file.path(source_dir, "panel_a_accuracy_summary.csv"), row.names = FALSE)
write.csv(acc_m_seed, file.path(source_dir, "panel_a_model_seed_accuracy.csv"), row.names = FALSE)
acc_tests <- bind_rows(age_tests(acc_h_subject, "value", "Human", "a"), age_tests(acc_m_seed, "value", "Model", "a"))
write.csv(acc_h_subject, file.path(source_dir, "panel_a_human_subject_accuracy.csv"), row.names = FALSE)
write.csv(acc_tests, file.path(source_dir, "panel_a_accuracy_tests.csv"), row.names = FALSE)
acc_ann <- acc_tests %>% mutate(x = ifelse(Condition == "Congruent", 1, 2), y = ifelse(Source == "Human", 101.0, 101.0))

p_acc <- ggplot(acc_plot, aes(Condition, estimate, fill = Age)) +
  geom_col(position = position_dodge(.72), width = .62, alpha = .48, colour = NA) +
  geom_errorbar(aes(ymin = lower, ymax = upper), position = position_dodge(.72), width = .12, linewidth = .35) +
  geom_point(data = acc_h_subject %>% mutate(Source = "Human"), aes(y = value, colour = Age),
             position = position_jitterdodge(jitter.width = .10, dodge.width = .72), size = .70, alpha = .55, inherit.aes = TRUE) +
  geom_point(data = acc_m_seed %>% mutate(Source = "Model"), aes(y = value, colour = Age),
             position = position_jitterdodge(jitter.width = .10, dodge.width = .72), size = .85, alpha = .70, inherit.aes = TRUE) +
  geom_segment(data = acc_ann, aes(x = x-.18, xend = x+.18, y = y, yend = y), inherit.aes = FALSE, linewidth = .35) +
  geom_segment(data = acc_ann, aes(x = x-.18, xend = x-.18, y = y-.8, yend = y), inherit.aes = FALSE, linewidth = .35) +
  geom_segment(data = acc_ann, aes(x = x+.18, xend = x+.18, y = y-.8, yend = y), inherit.aes = FALSE, linewidth = .35) +
  geom_text(data = acc_ann, aes(x = x, y = y+.5, label = stars), inherit.aes = FALSE, size = 2.5) +
  facet_wrap(~Source, nrow = 1) +
  scale_fill_manual(values = pal_age) + scale_colour_manual(values = pal_age) +
  scale_y_continuous("Correct responses (%)", limits = c(0, 104), breaks = c(0, 25, 50, 75, 100), expand = expansion(mult = c(0, .02))) +
  labs(x = NULL, title = "Accuracy") + theme_nature() +
  theme(legend.position = "top", axis.text.x = element_text(size = 5.8))

skew_stat <- function(x) {
  x <- x[is.finite(x)]
  if (length(x) < 3 || sd(x) == 0) return(NA_real_)
  mean((x - mean(x))^3) / sd(x)^3
}
skew_fun <- function(x) skew_stat(x$RT)
skew_h <- bootstrap_summary(human, skew_fun)
skew_m_seed <- model %>% group_by(seed_index, Age, Condition) %>% summarise(value = skew_stat(RT), .groups = "drop")
skew_h_subject <- human_subject %>% group_by(subject_id, Age, Condition) %>% summarise(value = skew_stat(RT), .groups = "drop")
skew_m <- skew_m_seed %>% group_by(Age, Condition) %>% summarise(estimate = mean(value), lower = quantile(value, .025), upper = quantile(value, .975), .groups = "drop")
skew_plot <- bind_rows(subject_summary(skew_h_subject) %>% mutate(Source = "Human"), skew_m %>% mutate(Source = "Model"))
write.csv(skew_plot, file.path(source_dir, "panel_b_skewness_summary.csv"), row.names = FALSE)
write.csv(skew_m_seed, file.path(source_dir, "panel_b_model_seed_skewness.csv"), row.names = FALSE)
skew_tests <- bind_rows(age_tests(skew_h_subject, "value", "Human", "b"), age_tests(skew_m_seed, "value", "Model", "b"))
write.csv(skew_h_subject, file.path(source_dir, "panel_b_human_subject_skewness.csv"), row.names = FALSE)
write.csv(skew_tests, file.path(source_dir, "panel_b_skewness_tests.csv"), row.names = FALSE)
skew_ann <- skew_tests %>% left_join(skew_plot %>% group_by(Source, Condition) %>% summarise(y = max(upper, na.rm=TRUE)*1.08, .groups="drop"), by=c("Source","Condition")) %>% mutate(x=ifelse(Condition=="Congruent",1,2))

p_skew <- ggplot(skew_plot, aes(Condition, estimate, fill = Age)) +
  geom_col(position = position_dodge(.72), width = .62, alpha = .48) +
  geom_errorbar(aes(ymin = lower, ymax = upper), position = position_dodge(.72), width = .12, linewidth = .35) +
  geom_point(data = skew_h_subject %>% mutate(Source = "Human"), aes(y = value, colour = Age),
             position = position_jitterdodge(jitter.width = .10, dodge.width = .72), size = .70, alpha = .55) +
  geom_point(data = skew_m_seed %>% mutate(Source = "Model"), aes(y = value, colour = Age),
             position = position_jitterdodge(jitter.width = .10, dodge.width = .72), size = .85, alpha = .70) +
  geom_segment(data=skew_ann,aes(x=x-.18,xend=x+.18,y=y,yend=y),inherit.aes=FALSE,linewidth=.35) +
  geom_segment(data=skew_ann,aes(x=x-.18,xend=x-.18,y=y*.98,yend=y),inherit.aes=FALSE,linewidth=.35) +
  geom_segment(data=skew_ann,aes(x=x+.18,xend=x+.18,y=y*.98,yend=y),inherit.aes=FALSE,linewidth=.35) +
  geom_text(data=skew_ann,aes(x=x,y=y*1.035,label=stars),inherit.aes=FALSE,size=2.5) +
  facet_wrap(~Source, nrow = 1, scales = "free_y") +
  scale_fill_manual(values = pal_age) + scale_colour_manual(values = pal_age) +
  labs(x = NULL, y = "RT skewness", title = "Skew of RT distributions") + theme_nature() +
  theme(legend.position = "none", axis.text.x = element_text(size = 5.8))

density_data <- bind_rows(human, model %>% filter(seed_index == 0))
write.csv(density_data, file.path(source_dir, "panel_c_rt_density_trial_data.csv"), row.names = FALSE)
p_density <- ggplot(density_data, aes(RT, colour = Condition, linetype = Age)) +
  geom_density(linewidth = .72, adjust = 1.05, na.rm = TRUE) +
  facet_wrap(~Source, nrow = 1, scales = "free_y") +
  scale_colour_manual(values = pal_condition) +
  scale_linetype_manual(values = c(Young = "solid", Older = "22")) +
  coord_cartesian(xlim = c(.25, 1.85)) +
  labs(x = "RT (s)", y = "Density", title = "RT distributions") +
  theme_nature() + theme(legend.position = "top", legend.box = "vertical")

outcome_h <- human %>% mutate(Outcome = factor(ifelse(Correct, "Correct", "Error"), levels = c("Error", "Correct"))) %>% group_by(Age, Outcome) %>% summarise(value = mean(RT), .groups = "drop")
outcome_m_seed <- model %>% mutate(Outcome = factor(ifelse(Correct, "Correct", "Error"), levels = c("Error", "Correct"))) %>% group_by(seed_index, Age, Outcome) %>% summarise(value = mean(RT), .groups = "drop")
outcome_h_subject <- human_subject %>% mutate(Outcome=factor(ifelse(Correct,"Correct","Error"),levels=c("Error","Correct"))) %>% group_by(subject_id,Age,Outcome) %>% summarise(value=mean(RT),.groups="drop")
outcome_m <- outcome_m_seed %>% group_by(Age, Outcome) %>% summarise(estimate = mean(value), lower = quantile(value, .025), upper = quantile(value, .975), .groups = "drop")
set.seed(20260712)
outcome_h_boot <- bind_rows(lapply(split(human %>% mutate(Outcome = factor(ifelse(Correct, "Correct", "Error"), levels = c("Error", "Correct"))), interaction(human$Age, human$Correct)), function(g) {
  vals <- replicate(400, mean(sample(g$RT, length(g$RT), replace = TRUE)))
  data.frame(Age = g$Age[1], Outcome = g$Outcome[1], estimate = mean(g$RT), lower = quantile(vals,.025), upper=quantile(vals,.975))
}))
outcome_h_summary <- outcome_h_subject %>% group_by(Age, Outcome) %>%
  summarise(estimate=mean(value),lower=mean(value)-qt(.975,n()-1)*sd(value)/sqrt(n()),upper=mean(value)+qt(.975,n()-1)*sd(value)/sqrt(n()),.groups="drop")
outcome_plot <- bind_rows(outcome_h_summary %>% mutate(Source="Human"), outcome_m %>% mutate(Source="Model"))
write.csv(outcome_plot, file.path(source_dir, "panel_d_error_correct_rt_summary.csv"), row.names = FALSE)
write.csv(outcome_m_seed, file.path(source_dir, "panel_d_model_seed_error_correct_rt.csv"), row.names = FALSE)
outcome_tests <- bind_rows(paired_outcome_tests(outcome_h_subject, "subject_id", "Human"), paired_outcome_tests(outcome_m_seed, "seed_index", "Model"))
write.csv(outcome_h_subject,file.path(source_dir,"panel_d_human_subject_error_correct_rt.csv"),row.names=FALSE)
write.csv(outcome_tests,file.path(source_dir,"panel_d_error_correct_rt_tests.csv"),row.names=FALSE)
outcome_ann <- outcome_tests %>% left_join(outcome_plot %>% group_by(Source,Age) %>% summarise(y=max(upper,na.rm=TRUE)*1.08,.groups="drop"),by=c("Source","Age"))

p_outcome <- ggplot(outcome_plot, aes(Outcome, estimate, fill = Outcome)) +
  geom_col(width = .62, alpha = .52) +
  geom_errorbar(aes(ymin=lower,ymax=upper), width=.12, linewidth=.35) +
  geom_point(data = outcome_h_subject %>% mutate(Source="Human"), aes(y=value), position=position_jitter(width=.08), size=.70, alpha=.55) +
  geom_point(data = outcome_m_seed %>% mutate(Source="Model"), aes(y=value), position=position_jitter(width=.08), size=.8, alpha=.65) +
  geom_segment(data=outcome_ann,aes(x=1,xend=2,y=y,yend=y),inherit.aes=FALSE,linewidth=.35) +
  geom_segment(data=outcome_ann,aes(x=1,xend=1,y=y*.98,yend=y),inherit.aes=FALSE,linewidth=.35) +
  geom_segment(data=outcome_ann,aes(x=2,xend=2,y=y*.98,yend=y),inherit.aes=FALSE,linewidth=.35) +
  geom_text(data=outcome_ann,aes(x=1.5,y=y*1.035,label=stars),inherit.aes=FALSE,size=2.5) +
  facet_grid(Age~Source, scales="free_y") +
  scale_fill_manual(values=pal_outcome) +
  labs(x=NULL,y="Mean RT (s)",title="RT for error and correct trials") + theme_nature() + theme(legend.position="none")

# Mean RT congruency effect --------------------------------------------------
meanrt_h_subject <- human_subject %>% group_by(subject_id, Age, Condition) %>% summarise(value=mean(RT),.groups="drop")
meanrt_m_seed <- model %>% group_by(seed_index, Age, Condition) %>% summarise(value=mean(RT),.groups="drop")
meanrt_h_summary <- subject_summary(meanrt_h_subject)
meanrt_m_summary <- meanrt_m_seed %>% group_by(Age,Condition) %>% summarise(estimate=mean(value),lower=quantile(value,.025),upper=quantile(value,.975),.groups="drop")
meanrt_plot <- bind_rows(meanrt_h_summary %>% mutate(Source="Human"),meanrt_m_summary %>% mutate(Source="Model"))

paired_condition_tests <- function(df,id_col,source_label) {
  wide <- df %>% select(all_of(id_col),Age,Condition,value) %>% pivot_wider(names_from=Condition,values_from=value)
  bind_rows(lapply(levels(wide$Age),function(age){
    z<-wide[wide$Age==age & complete.cases(wide[,c("Congruent","Incongruent")]),]
    test<-t.test(z$Incongruent,z$Congruent,paired=TRUE)
    p_value<-if(source_label=="Human") exact_paired_permutation_p(z$Incongruent,z$Congruent) else test$p.value
    data.frame(panel="e",Source=source_label,Age=age,comparison="Incongruent vs Congruent",
               test=ifelse(source_label=="Human","exact paired permutation test","paired t-test"),statistic=unname(test$statistic),df=unname(test$parameter),p_raw=p_value)
  })) %>% mutate(p_holm=p.adjust(p_raw,method="holm"),stars=p_star(p_holm),apa_p=vapply(p_holm,function(x)as.character(papaja::apa_p(x)),character(1)))
}
meanrt_tests <- bind_rows(paired_condition_tests(meanrt_h_subject,"subject_id","Human"),paired_condition_tests(meanrt_m_seed,"seed_index","Model"))
meanrt_ann <- meanrt_tests %>% left_join(meanrt_plot %>% group_by(Source,Age) %>% summarise(y=max(upper,na.rm=TRUE)*1.06,.groups="drop"),by=c("Source","Age"))
write.csv(meanrt_h_subject,file.path(source_dir,"panel_e_human_subject_mean_rt.csv"),row.names=FALSE)
write.csv(meanrt_m_seed,file.path(source_dir,"panel_e_model_seed_mean_rt.csv"),row.names=FALSE)
write.csv(meanrt_tests,file.path(source_dir,"panel_e_mean_rt_congruency_tests.csv"),row.names=FALSE)

p_meanrt <- ggplot(meanrt_plot,aes(Condition,estimate,fill=Condition))+
  geom_col(width=.62,alpha=.52)+geom_errorbar(aes(ymin=lower,ymax=upper),width=.12,linewidth=.35)+
  geom_point(data=meanrt_h_subject %>% mutate(Source="Human"),aes(y=value),position=position_jitter(width=.07),size=.70,alpha=.55)+
  geom_point(data=meanrt_m_seed %>% mutate(Source="Model"),aes(y=value),position=position_jitter(width=.07),size=.75,alpha=.65)+
  geom_segment(data=meanrt_ann,aes(x=1,xend=2,y=y,yend=y),inherit.aes=FALSE,linewidth=.35)+
  geom_segment(data=meanrt_ann,aes(x=1,xend=1,y=y*.99,yend=y),inherit.aes=FALSE,linewidth=.35)+
  geom_segment(data=meanrt_ann,aes(x=2,xend=2,y=y*.99,yend=y),inherit.aes=FALSE,linewidth=.35)+
  geom_text(data=meanrt_ann,aes(x=1.5,y=y*1.02,label=stars),inherit.aes=FALSE,size=2.5)+
  facet_grid(Age~Source,scales="free_y")+scale_fill_manual(values=pal_condition)+
  scale_x_discrete(labels=c(Congruent="Cong.",Incongruent="Incong."))+
  labs(x=NULL,y="Mean RT (s)",title="Mean RT congruency effect")+theme_nature()+theme(legend.position="none",axis.text.x=element_text(size=5.4))

behavior_fig <- ((p_acc | p_skew) / (p_density | p_outcome | p_meanrt)) +
  plot_layout(heights = c(1, 1.05),widths=c(1,1,1)) +
  plot_annotation(tag_levels = "a") & theme(plot.tag = element_text(size=9, face="bold"))
save_pub(behavior_fig, file.path(out_dir, "best_model_behavioral_signatures"), 183, 150)

# Participant-level fit figure ---------------------------------------------
human_by_subject <- human_subject %>% group_by(subject_id,Age) %>% summarise(mean_rt=mean(RT),accuracy=mean(Correct),.groups="drop")
model_by_subject_seed <- model_subject %>% group_by(subject_id,seed_index,Age) %>% summarise(mean_rt=mean(RT),accuracy=mean(Correct),.groups="drop")
model_by_subject <- model_by_subject_seed %>% group_by(subject_id,Age) %>% summarise(mean_rt=mean(mean_rt),accuracy=mean(accuracy),.groups="drop")

human_effects <- human_subject %>% group_by(subject_id,Age,Condition) %>% summarise(mean_rt=mean(RT),accuracy=mean(Correct),.groups="drop") %>%
  pivot_wider(names_from=Condition,values_from=c(mean_rt,accuracy)) %>%
  mutate(rt_effect=mean_rt_Incongruent-mean_rt_Congruent,accuracy_effect=accuracy_Congruent-accuracy_Incongruent)
model_effects <- model_subject %>% group_by(subject_id,seed_index,Age,Condition) %>% summarise(mean_rt=mean(RT),accuracy=mean(Correct),.groups="drop") %>%
  pivot_wider(names_from=Condition,values_from=c(mean_rt,accuracy)) %>%
  mutate(rt_effect=mean_rt_Incongruent-mean_rt_Congruent,accuracy_effect=accuracy_Congruent-accuracy_Incongruent) %>%
  group_by(subject_id,Age) %>% summarise(rt_effect=mean(rt_effect),accuracy_effect=mean(accuracy_effect),.groups="drop")

fit_df <- human_by_subject %>% left_join(model_by_subject,by=c("subject_id","Age"),suffix=c("_human","_model")) %>%
  left_join(human_effects %>% select(subject_id,rt_effect_human=rt_effect,accuracy_effect_human=accuracy_effect),by="subject_id") %>%
  left_join(model_effects %>% select(subject_id,rt_effect_model=rt_effect,accuracy_effect_model=accuracy_effect),by="subject_id")
fit_df <- fit_df %>% mutate(fit_distance=abs(scale(mean_rt_human)[,1]-scale(mean_rt_model)[,1])+abs(scale(accuracy_human)[,1]-scale(accuracy_model)[,1]))
representative_id <- fit_df$subject_id[which.min(abs(fit_df$fit_distance-median(fit_df$fit_distance)))]
write.csv(fit_df,file.path(source_dir,"participant_level_fit_source_data.csv"),row.names=FALSE)
writeLines(c(paste0("Representative participant: ",representative_id),"Selection rule: participant whose standardized RT+accuracy fit distance is closest to the sample median."),file.path(source_dir,"representative_participant_selection.txt"))

example_density <- bind_rows(
  human_subject %>% filter(subject_id==representative_id) %>% transmute(RT,Source="Participant"),
  model_subject %>% filter(subject_id==representative_id,seed_index==0) %>% transmute(RT,Source="Model")
)
p_ex <- ggplot(example_density,aes(RT,colour=Source))+geom_density(linewidth=.7,adjust=1.05)+
  scale_colour_manual(values=c(Participant="#3C6FA8",Model="#D88C62"))+labs(x="RT (s)",y="Density",title="Representative participant")+
  theme_nature()+theme(legend.position="top")

scatter_panel <- function(df,x,y,xlab,ylab,title){
  lim<-range(c(df[[x]],df[[y]]),finite=TRUE);pad<-diff(lim)*.06;lim<-lim+c(-pad,pad)
  ggplot(df,aes(x=.data[[x]],y=.data[[y]],colour=Age))+geom_abline(slope=1,intercept=0,colour="#555555",linewidth=.4)+
    geom_smooth(method="lm",se=FALSE,colour="#D24B40",linetype="22",linewidth=.5)+geom_point(size=1.35,alpha=.82)+
    coord_cartesian(xlim=lim,ylim=lim)+scale_colour_manual(values=pal_age)+labs(x=xlab,y=ylab,title=title)+theme_nature(6.7)+theme(legend.position="none",plot.title=element_text(size=7))
}
p_mrt<-scatter_panel(fit_df,"mean_rt_human","mean_rt_model","Human mean RT (s)","Model mean RT (s)","Mean RT")
p_ac<-scatter_panel(fit_df,"accuracy_human","accuracy_model","Human accuracy","Model accuracy","Accuracy")
p_rte<-scatter_panel(fit_df,"rt_effect_human","rt_effect_model","Human RT effect (s)","Model RT effect (s)","RT congruency effect")
p_ace<-scatter_panel(fit_df,"accuracy_effect_human","accuracy_effect_model","Human effect","Model effect","Accuracy congruency effect") +
  scale_x_continuous(breaks=c(0,.05,.10,.15),labels=c("0",".05",".10",".15")) +
  scale_y_continuous(breaks=c(0,.05,.10,.15),labels=c("0",".05",".10",".15")) +
  theme(axis.title=element_text(size=5.8),axis.text=element_text(size=5.4))
participant_fig <- (p_ex | p_mrt | p_ac | p_rte | p_ace) +
  plot_layout(widths=c(1.05,1,1,1,1)) + plot_annotation(tag_levels="a") &
  theme(plot.tag=element_text(size=9,face="bold"))
save_pub(participant_fig,file.path(out_dir,"best_model_participant_level_fit"),260,72)

# Schematic-led model figure -------------------------------------------------
box_df <- data.frame(
  xmin=c(.3,2.1,4.05,6.2,8.35,10.45), xmax=c(1.55,3.45,5.55,7.7,9.8,11.9), ymin=rep(1.25,6), ymax=rep(2.55,6),
  stage=c("Flanker task\nimage", "VGG-16\nlayer-wise\nfeatures", "Target / flanker\nevidence\nschedule", "Wong-Wang\nrecurrent\ncompetition", "Gap-dependent\nreadout gate", "Choice + RT\nexecution time"),
  family=c("stimulus","vision","evidence","dynamics","readout","behavior")
)
arrow_df <- data.frame(x=c(1.55,3.45,5.55,7.7,9.8), xend=c(2.1,4.05,6.2,8.35,10.45), y=1.9, yend=1.9)
family_cols <- c(stimulus="#DCEEF2",vision="#D9E4F2",evidence="#E8D9C5",dynamics="#DED7EC",readout="#D5E9DF",behavior="#F1D9D7")

p_flow <- ggplot() +
  geom_rect(data=box_df,aes(xmin=xmin,xmax=xmax,ymin=ymin,ymax=ymax,fill=family),colour="#484848",linewidth=.38) +
  geom_segment(data=arrow_df,aes(x=x,y=y,xend=xend,yend=yend),arrow=arrow(length=unit(2.2,"mm"),type="closed"),linewidth=.45,colour="#484848") +
  geom_text(data=box_df,aes(x=(xmin+xmax)/2,y=(ymin+ymax)/2,label=stage),size=2.12,lineheight=.90) +
  annotate("text",x=.93,y=2.83,label="visual input",size=2.2,fontface="bold") +
  annotate("text",x=2.78,y=.98,label="early layers: flanker influence\nlate layers: target information",size=2.05,lineheight=.92) +
  annotate("text",x=4.8,y=2.84,label="WR2 timing",size=2.2,fontface="bold") +
  annotate("text",x=6.95,y=.96,label="intrinsic noise\nyoung 0.003 | older 0.006",size=2.05,lineheight=.92) +
  annotate("text",x=9.08,y=2.84,label="wait while winner gap < 0.020\n(maximum 160 ms)",size=2.05,lineheight=.92) +
  annotate("text",x=11.18,y=.96,label="age-dependent lognormal\nexecution variability",size=2.05,lineheight=.92) +
  scale_fill_manual(values=family_cols) + coord_cartesian(xlim=c(0,12.15),ylim=c(.55,3.18),clip="off") +
  theme_void(base_family="sans") + theme(legend.position="none",plot.margin=margin(7,7,5,7))

gap_avg <- gap %>% mutate(Age=factor(recode(analysis_group,young_20_29="Young",older_80_89="Older"),levels=c("Young","Older")),Condition=recode(congruency,congruent="Congruent",incongruent="Incongruent")) %>%
  group_by(Age,Condition,time) %>% summarise(winner_gap=mean(winner_runnerup_gap_mean),target_flanker=mean(target_minus_flanker_mean),.groups="drop") %>%
  pivot_longer(c(winner_gap,target_flanker),names_to="Signal",values_to="Evidence") %>% mutate(Signal=recode(Signal,winner_gap="Winner-runner-up gap",target_flanker="Target-flanker evidence"))
write.csv(gap_avg,file.path(source_dir,"model_flow_evidence_trajectories.csv"),row.names=FALSE)
p_gap <- ggplot(gap_avg,aes(time,Evidence,colour=Signal,linetype=Condition)) + geom_hline(yintercept=0,linewidth=.3,colour="#999999") + geom_line(linewidth=.58) + facet_wrap(~Age,nrow=1) +
  scale_colour_manual(values=c("Winner-runner-up gap"="#3C6FA8","Target-flanker evidence"="#D88C62")) + scale_linetype_manual(values=c(Congruent="solid",Incongruent="22")) +
  labs(x="Time (s)",y="WW evidence difference",title="Internal evidence dynamics") + theme_nature() + theme(legend.position="top")

best_rank <- rank[1,]
metric_df <- data.frame(
  Metric=c("Young\ncongruent error","Young\nincongruent error","Older\ncongruent error","Older\nincongruent error"),
  Rate=100*c(best_rank$young_congruent_error_mean,best_rank$young_incongruent_error_mean,best_rank$older_congruent_error_mean,best_rank$older_incongruent_error_mean),
  Age=rep(c("Young","Older"),each=2)
)
metric_df$Metric <- factor(metric_df$Metric, levels = metric_df$Metric)
write.csv(metric_df,file.path(source_dir,"model_flow_behavior_summary.csv"),row.names=FALSE)
p_metric <- ggplot(metric_df,aes(Metric,Rate,fill=Age)) + geom_col(width=.65,alpha=.62) + scale_fill_manual(values=pal_age) +
  labs(x=NULL,y="Model error rate (%)",title="Selected candidate behavior") + theme_nature() + theme(legend.position="none",axis.text.x=element_text(size=5.8))

flow_fig <- p_flow / (p_gap | p_metric) + plot_layout(heights=c(1.35,1),widths=c(1.65,1)) + plot_annotation(tag_levels="a") & theme(plot.tag=element_text(size=9,face="bold"))
save_pub(flow_fig,file.path(out_dir,"best_model_task_and_architecture"),183,120)

contract <- c(
  "# Figure contract and QA notes", "",
  "- Core conclusion: The WR2/HVENet extension improves conflict errors through a gap-dependent readout and improves older-adult RT tails through age-dependent execution variability, but it does not pass all model constraints.",
  "- Archetypes: quantitative grid; schematic-led composite.",
  "- Backend: R only (ggplot2 + patchwork; R graphics devices for export).",
  "- Human quantitative panels: participant means with 95% t intervals (12 young, 4 older); density curves remain trial-level descriptions.",
  "- Model uncertainty: ten independent Wong-Wang noise seeds.",
  "- Human stars use exact permutation tests; model stars use tests across ten independent seeds. All p values are Holm-adjusted within panel: * p < .05, ** p < .01, *** p < .001; ns indicates non-significance.",
  "- Density curves use one representative model seed; aggregate panels use all ten seeds.",
  "- Vector outputs: SVG and PDF. Raster outputs: 600-dpi TIFF and 300-dpi PNG preview.",
  "- Model status: best constrained extension, not a strict survivor or replacement for the Word-version main model.", ""
)
writeLines(contract,file.path(out_dir,"figure_contract_and_qa_notes.md"))

message("Figures written to: ", out_dir)
