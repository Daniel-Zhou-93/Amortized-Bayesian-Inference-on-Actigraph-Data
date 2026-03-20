library(ggplot2)
library(latex2exp)

# box plot both samples.
t <- 0

TOP_DIR <- ".."
ffbs_samples <- read.csv(file.path(TOP_DIR, "output", "output_Xnorm_ep0", "post_samples.csv"))
#bf_samples <- read.csv("../../output/bf2_steplearn_92PID_online_steplearn_wXt_sum1024_256_e20i1000b256_T1/t0/post_samples_y.csv")
#bf_samples <- read.csv("../../output/bf2_steplearn_indep_92PID_online_sum64d48d32d_e20i1000b256/t0/post_samples_y.csv")
bf_samples <- read.csv(file.path(TOP_DIR, "output", "bf2_NG_T0_REF/post_samples_y.csv"))
#bf_samples <- read.csv("../../output/bf2_steplearn_92PID_online_sum64d32d_e20i1000b256/t0/post_samples_y.csv")

#ffbs_samples <- read.csv("../../../../projects/DLM_Test/test/test_1step0/output_Xnorm_ep0/post_samples.csv")
#bf_samples <- read.csv("../../output/bf2_steplearn_92PID_online_sum32d16d_e5i1000b512_Xallst/t0/post_samples_y.csv")

data_summary_all = NULL

OUT_DIR <- file.path(TOP_DIR, "output")

#subdir <- file.path("qq_check", "prelim_scaling_box")
subdir <- file.path(OUT_DIR, "2_interval_plots")
if (!dir.exists(subdir)) {
    dir.create(subdir)
}

plot_subdir <- file.path(TOP_DIR, "plots")
if (!dir.exists(plot_subdir)) {
    dir.create(plot_subdir)
}

for (bn in colnames(ffbs_samples)) {
    if (bn == "sigma2") {
        bf_samples$sigma2 <- exp(bf_samples$logsigma2)
    }

#    pl <- ggplot(data=data.frame(algorithm=c(rep("FFBS", each=nrow(ffbs_samples)),
#					    rep("ABI", each=nrow(bf_samples))), 
#				value=c(ffbs_samples[[bn]], bf_samples[[bn]])),
#		aes(x=algorithm, y = value)) +
#         geom_boxplot() + theme_bw() + ggtitle(bn)
#    ggsave(plot=pl, filename=file.path(subdir, sprintf("%s_box.png", bn)))

    # the 95% CI plots:
    data_summary = data.frame(algorithm=c("FFBS", "ABI"),
                              mean=c(mean(ffbs_samples[[bn]]), mean(bf_samples[[bn]])),
                              q2_5=c(quantile(ffbs_samples[[bn]], probs=0.025), 
				     quantile(bf_samples[[bn]], probs=0.025)),
                              q97_5=c(quantile(ffbs_samples[[bn]], probs=0.975),
				      quantile(bf_samples[[bn]], probs=0.975)))

    if (is.null(data_summary_all)) {
	data_summary$variable <- bn
        data_summary_all <- data_summary
    } else {
	data_summary$variable <- bn
        data_summary_all <- rbind(data_summary_all, data_summary)
    }
}

write.csv(data_summary_all, file=file.path(subdir, "data_summary.csv"),
	  row.names=FALSE)

x_names_pre_st = c("Age", "Altitude_km", "Slope", "kDTP", "NDVI", "BMI", "DistFromHome_km", "frac_day_0")
x_names_keep = c("Sex")
x_names = c("Intercept", paste0(x_names_pre_st, "st_t"), x_names_keep, "sigma2")
x_names_display = c("Intercept", x_names_pre_st, x_names_keep)#, expression(sigma^2))
variable_order = expand.grid(c("FFBS", "ABI"), x_names)
variable_order_display = paste0(variable_order$Var1, ".", variable_order$Var2)
variable_labels = expand.grid(c("FFBS", "ABI"), x_names_display)
variable_labels = sprintf("%s (%s)", variable_labels$Var2, variable_labels$Var1)
variable_labels = c(variable_labels, TeX("$\\sigma^{2}$ (FFBS)"), TeX("$\\sigma^{2}$ (ABI)"))

pl <- ggplot(data=data_summary_all, aes(x=interaction(algorithm, variable), y=mean)) +
         geom_errorbar(aes(ymin = q2_5, ymax=q97_5, color=algorithm), width=0) +
	 geom_point() + theme_bw() + 
	 theme(axis.text.x = element_text(angle=90, size=12), legend.position="none",
	       axis.title.x = element_text(size=14, margin = unit(c(4, 0, 0, 0), "mm"))) +
	 xlab("Parameter Estimates per Algorithm") +
	 scale_x_discrete(limits=variable_order_display,
	 		  labels=variable_labels)

ggsave(plot=pl, filename=file.path(plot_subdir, "2_betat_CI.png"))



