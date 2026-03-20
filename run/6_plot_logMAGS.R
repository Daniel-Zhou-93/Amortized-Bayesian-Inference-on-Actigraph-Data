library(ggplot2)
library(dplyr)

TOP_DIR <- file.path("..")

ep_t <- 5
batch_size<- 32#64
T <- 60

T_UB = T
sum_code <- "nosum" 

y_name <- "logMAG"
RESULT_DIR <- file.path(TOP_DIR, "output", "3_ribbons_and_vals")
PLOT_DIR <- file.path(TOP_DIR, "plots")
	#sprintf("bf2_actigraph_indep_sum%s_CF9LpTdiv2d_e%di1000b%d_jump%d_T%d",
#		   sum_code, ep_t, batch_size, T_JUMP, T)

y_ABI <- read.csv(file.path(RESULT_DIR, sprintf("%s_quantiles_95.csv", y_name)))
colnames(y_ABI)[colnames(y_ABI) == paste0(y_name, "_med")] <- paste0(y_name, "_medABI")
colnames(y_ABI)[colnames(y_ABI) == paste0(y_name, "_lo")] <- paste0(y_name, "_loABI")
colnames(y_ABI)[colnames(y_ABI) == paste0(y_name, "_hi")] <- paste0(y_name, "_hiABI")

data_FFBS <- read.csv(file.path(TOP_DIR, "output", "output_Xnorm_T60",
				 sprintf("test_Xnorm_%s_maxep60_CI95_data.csv", y_name)))

# NOTE: We need to produce intervals with just the FF
betas_FF <- read.csv(file.path(TOP_DIR, "output", "output_Xnorm_T60",
				 sprintf("test_Xnorm_1step0_%s_eplen20_maxep60_Tmax60_CI95_FF.csv", y_name))) 

#TODO: Update with most recent code and display.

lo_name_FFBS <- paste0(y_name, "_lo")
hi_name_FFBS <- paste0(y_name, "_hi")
lo_name_ABI <- paste0(y_name, "_loABI")
hi_name_ABI <- paste0(y_name, "_hiABI")

# Note that data_FFBS contains the true logMAG as well.
y_true_FFBS <- data_FFBS[,c("PID_date_ep0", "epoch", y_name, paste0(y_name,"_hat"), lo_name_FFBS, hi_name_FFBS)]

# Generate the y vs y-hat plot with y = y-hat as the line
y_all <- cbind(y_true_FFBS, y_ABI[, setdiff(colnames(y_ABI), "epoch")])

# NOTE: Only relevant as the latter part of the compute hasn't been computed yet.
y_all <- y_all %>% filter(epoch <= T_UB)

# compute FFBS and ABI coverage rates
y_all$coverstrue_FFBS <- (y_all[[y_name]] > y_all[[lo_name_FFBS]]) & (y_all[[y_name]] < y_all[[hi_name_FFBS]])
y_all$coverstrue_ABI <- (y_all[[y_name]] > y_all[[lo_name_ABI]]) & (y_all[[y_name]] < y_all[[hi_name_ABI]])

FFBS_coverrate <- sum(y_all$coverstrue_FFBS)/nrow(y_all)
ABI_coverrate <- sum(y_all$coverstrue_ABI)/nrow(y_all)

##### Plots below.
pl <- ggplot(data=y_all, aes_string(x=y_name)) + geom_abline(intercept=0, slope=1, color="black") +
	geom_errorbar(aes_string(ymin=paste0(y_name, "_loABI"),
				 ymax=paste0(y_name, "_hiABI")), color="red", width=0.01, alpha=0.3) +
	geom_errorbar(aes_string(ymin=paste0(y_name, "_lo"),
				 ymax=paste0(y_name, "_hi")), color="cyan", width=0.01, alpha=0.3) +
        theme(panel.background = element_rect(fill='darkgray'),
	      panel.grid.major = element_line(color='grey'))
#	theme_bw()

out_file_name = file.path(PLOT_DIR, sprintf("6_%s_vals_FFBS_ABI.png", y_name))
ggsave(plot=pl, filename=out_file_name)

# plot the ABI and FFBS separately, along with their coverage rates.
pl <- ggplot(data=y_all, aes_string(x=y_name)) + 
	geom_errorbar(aes_string(ymin=paste0(y_name, "_loABI"),
				 ymax=paste0(y_name, "_hiABI")), color="red", width=0.01, alpha=1.0) +
        geom_abline(intercept=0, slope=1, color="black") +
        theme(panel.background = element_rect(fill='darkgray'),
	      panel.grid.major = element_line(color='grey')) +
#	theme_bw() +
	#geom_label(x=0.2, y=200, label=sprintf("%.3f", ABI_coverrate), size=8)
	geom_label(x=0, y=-5, label=sprintf("%.3f", ABI_coverrate), color = "red", fill="pink1", size=8) +
	ylim(-6, 3)

out_file_name = file.path(PLOT_DIR, sprintf("6_%s_vals_ABI.png", y_name))
ggsave(plot=pl, filename=out_file_name)

pl <- ggplot(data=y_all, aes_string(x=y_name)) + 
	geom_errorbar(aes_string(ymin=paste0(y_name, "_lo"),
				 ymax=paste0(y_name, "_hi")), color="cyan", width=0.01, alpha=1.0) +
        geom_abline(intercept=0, slope=1, color="black") +
        theme(panel.background = element_rect(fill='darkgray'),
	      panel.grid.major = element_line(color='grey')) +
#	theme_bw() +
	#geom_label(x=2.0, y=0, label=sprintf("%.3f", FFBS_coverrate), size=8)
	geom_label(x=-0, y=-5, label=sprintf("%.3f", FFBS_coverrate), color = "cyan", fill="blue4", size=8) +
	ylim(-6, 3)

out_file_name = file.path(PLOT_DIR, sprintf("6_%s_vals_FFBS.png", y_name))
ggsave(plot=pl, filename=out_file_name)

