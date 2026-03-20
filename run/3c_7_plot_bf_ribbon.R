library(dplyr)
library(tidyr)
library(rlang)
library(ggplot2)

# Generate smoothed trajectories and plot them
TOP_DIR = ".."
source(file.path(TOP_DIR, "src", "DLM", "plotting.R"))

N_PID = 92
t_EPOCH_LEN <- 20
EPOCH_UB <- 60
T <- EPOCH_UB

ep_t <- 5
batch_size <- 32#64#32

T_UB <- EPOCH_UB
# Read the quantiles from BayesFlow, FFBS, and the ground truth and then plot as below.

#dir.create(suffix, showWarnings=FALSE)

OUT_DIR = file.path(TOP_DIR, "output", "3_ribbons_and_vals")
PLOT_DIR = file.path(TOP_DIR, "plots")

x_names <- c("Intercept", "Agest_t", "Altitude_kmst_t", "Slopest_t", "kDTPst_t",
	     "NDVIst_t", "BMIst_t", "DistFromHome_kmst_t", "frac_day_0st_t", "Sex")#, "sigma2")

# generate the smoothed parameter, plot the smoothed parameter, and output it.
plot_smoothed_params_FFBS <- function(data, param, out_file_name, paramtrue=NULL) {
    pp <- ggplot(data = data, aes(x=t)) + 
	    geom_smooth(aes_string(y=paste0(param, "FFBS")), se=FALSE, method="loess", color="green") +
	    geom_ribbon(aes_string(ymin=paste0(param, "FFBSloesslo"), ymax=paste0(param, "FFBSloesshi")), fill = "green", alpha=0.1) +
	    theme_bw() #+ ylim(-15, 20)

    if (!is.null(paramtrue)) {
        pp <- pp + geom_smooth(aes_string(y=paramtrue), se=FALSE, method="loess", color="blue")
    }

    ggsave(plot=pp, filename=out_file_name)
}

# generate the smoothed parameter, plot the smoothed parameter, and output it.
plot_smoothed_params <- function(data, param, out_file_name, paramtrue=NULL) {
    pp <- ggplot(data = data, aes(x=t)) + 
	    geom_smooth(aes_string(y=param), se=FALSE, method="loess", color="red") +
	    geom_ribbon(aes_string(ymin=paste0(param, "loesslo"), ymax=paste0(param, "loesshi")), fill = "red", alpha=0.3) +
	    geom_smooth(aes_string(y=paste0(param, "FFBS")), se=FALSE, method="loess", color="green") +
	    geom_ribbon(aes_string(ymin=paste0(param, "FFBSloesslo"), ymax=paste0(param, "FFBSloesshi")), fill = "green", alpha=0.1) +
	    theme_bw() #+ ylim(-15, 20)

    if (!is.null(paramtrue)) {
        pp <- pp + geom_smooth(aes_string(y=paramtrue), se=FALSE, method="loess", color="blue")
    }

    ggsave(plot=pp, filename=out_file_name)
}

loess_smooth <-function(data, param) {
    colnames(data)[colnames(data) == param] <- "param"
    tempgam <- loess(param ~ t, data=data)
    data[[paste0(param, "loess")]] <- predict(tempgam, data)
    colnames(data)[colnames(data) == "param"] <- param
    return(data)
}

a0 = 3
b0 = 1
    
CI_level <- 0.95

y_name_list <- c("y", "logMAG")
for (y_name in y_name_list) {
    # For outputs.
    fig_num <- 3
    if (y_name == "logMAG") fig_num <- 7

    bf_summary <- read.csv(file.path(TOP_DIR, "output", "3_ribbons_and_vals", #suffix,
				     sprintf("bf_quantiles_%s_%d.csv", y_name, int(100 * CI_level))))
    
    # Read in FF and FFBS output
    FF_output <- read.csv(file.path(TOP_DIR, "output", sprintf("output_Xnorm_T%d/test_Xnorm_1step0_%s_eplen%d_maxep%d_Tmax%d_CI%d_FF.csv",
				  EPOCH_UB, y_name, t_EPOCH_LEN, EPOCH_UB, T, int(100 * CI_level))))
    colnames(FF_output)[colnames(FF_output) == "t"] <- "epoch"
    
    FFBS_output <- read.csv(file.path(TOP_DIR, "output", sprintf("output_Xnorm_T%d/test_Xnorm_1step0_%s_eplen%d_maxep%d_Tmax%d_CI%d_smooth.csv",
				    EPOCH_UB, y_name, t_EPOCH_LEN, EPOCH_UB, T, int(100 * CI_level))))
    colnames(FFBS_output)[colnames(FFBS_output) == "t"] <- "epoch"
    
    FFBS_aTbT <- read.csv(file.path(TOP_DIR, "output", sprintf("output_Xnorm_T%d/OE_Xallst_1step0_%s_eplen%d_maxep%d_ab.csv",
				  EPOCH_UB, y_name, t_EPOCH_LEN, EPOCH_UB)))
    #FFBS_w_betatrue <- read.csv(sprintf("../../../../projects/DLM_Test/test/test_1step0/output_Xnorm_T%d/test_Xnorm_1step0_y_eplen%d_maxep%d_smooth_betatrue.csv", EPOCH_UB, t_EPOCH_LEN, EPOCH_UB))
    
    #TODO: for parameters with "loesslo", "loesshi", and the original name, append "_FFBS"
    for (xn in x_names) {
        colnames(FFBS_output)[colnames(FFBS_output) == paste0(xn, "lo")] <- paste0(xn, "FFBSlo")
        colnames(FFBS_output)[colnames(FFBS_output) == paste0(xn, "hi")] <- paste0(xn, "FFBShi")
    #    colnames(FFBS_output)[colnames(FFBS_output) == paste0(xn, "loesslo")] <- paste0(xn, "loessloFFBS")
    #    colnames(FFBS_output)[colnames(FFBS_output) == paste0(xn, "loesshi")] <- paste0(xn, "loesshiFFBS")
        colnames(FFBS_output)[colnames(FFBS_output) == xn] <- paste0(xn, "FFBS")
        colnames(FFBS_output)[colnames(FFBS_output) == paste0("var", xn)] <- paste0("var", xn, "FFBS")
    
        colnames(FF_output)[colnames(FF_output) == paste0(xn, "lo")] <- paste0(xn, "FFlo")
        colnames(FF_output)[colnames(FF_output) == paste0(xn, "hi")] <- paste0(xn, "FFhi")
        colnames(FF_output)[colnames(FF_output) == xn] <- paste0(xn, "FF")
        colnames(FF_output)[colnames(FF_output) == paste0("var", xn)] <- paste0("var", xn, "FF")
    
        colnames(bf_summary)[colnames(bf_summary) == paste0(xn, "_med")] <- xn
    }
    
    # Explicitly generate epoch parameter
    #betatrue$t <- seq(-1, nrow(betatrue) - 2)
    
    if (y_name == "y") {
        # Read in the ground-truth betas:
        betatrue <- read.csv(file.path(TOP_DIR, "data", #"data/dt_eplen20_maxep60_1step0_Xallst_frompy_betatrue.csv"))
    sprintf("dt_epoch_Xnorm_allparams_eplen%d_MAGge0_05_maxep%d_modact_1step0_PID_betatrue.csv", t_EPOCH_LEN, EPOCH_UB)))
        for (xn in x_names) colnames(betatrue)[colnames(betatrue) == xn] <- paste0(xn, "_true")
        betatrue$epoch <- seq(-1, nrow(betatrue) - 2)
        
        # full merge
        beta_all <- merge(merge(merge(FFBS_output, bf_summary, on="epoch"),
        			betatrue, on ="epoch"), FF_output, on="epoch")

    } else {
        beta_all <- merge(merge(FFBS_output, bf_summary, on="epoch"), 
			  FF_output, on="epoch")
    }

    colnames(beta_all)[colnames(beta_all) == "epoch"] <- "t" # For the sake of plotting.
    
    #TODO: This is only until we get the results from the latter half of the DLM fit.
    beta_all <- beta_all %>% filter(t <= T_UB)

    # Rescale the time steps to start at 1 to line up with paper presentation.
    beta_all$t <- beta_all$t + 1
    
    for (xn in x_names) {
        # Check which variable is being regressed.
        print(xn)
    
        # Generate smoothed values
        if (y_name == "y") beta_all <- loess_smooth(beta_all, paste0(xn, "_true"))
    
        # Do a simple loess smoothing for the endpoints of the BayesFlow output.
        beta_all <- loess_smooth(beta_all, xn)
        beta_all <- loess_smooth(beta_all, paste0(xn, "_lo"))
        beta_all <- loess_smooth(beta_all, paste0(xn, "_hi"))
    
        #TODO: smoothed values are based on multivariate t. Can we base it off of quantiles instead?
        # gen smoothed values for beta_all
    #    beta_all <- gen_smooth_intervals(beta_all, xn, paste0("var", xn), Inf)
    
        beta_all <- loess_smooth(beta_all, paste0(xn, "FFlo"))
        beta_all <- loess_smooth(beta_all, paste0(xn, "FFhi"))
        beta_all <- loess_smooth(beta_all, paste0(xn, "FFBSlo"))
        beta_all <- loess_smooth(beta_all, paste0(xn, "FFBShi"))
    
    #    beta_all <- gen_smooth_intervals(beta_all, paste0(xn, "FFBS"), paste0("var", xn, "FFBS"), Inf)
    
        #TODO: Plot both FF and FFBS here. Switch green to FF and turquoise to FFBS?
        pp <- ggplot(data = beta_all, aes(x=t)) + 
    	    geom_smooth(aes_string(y=xn), se=FALSE, method="loess", color="red") +
    	    geom_ribbon(aes_string(ymin=paste0(xn, "_loloess"), ymax=paste0(xn, "_hiloess")), fill = "red", alpha=0.3) +
        	    geom_smooth(aes_string(y=paste0(xn, "FF")), se=FALSE, method="loess", color="green") +
        	    geom_ribbon(aes_string(ymin=paste0(xn, "FFloloess"), ymax=paste0(xn, "FFhiloess")), fill = "green", alpha=0.2) +
    	    geom_smooth(aes_string(y=paste0(xn, "FFBS")), se=FALSE, method="loess", color="cyan") +
    	    geom_ribbon(aes_string(ymin=paste0(xn, "FFBSloloess"), ymax=paste0(xn, "FFBShiloess")), fill = "cyan", alpha=0.2) +
	    theme_bw() 

	if (y_name == "y") pp <- pp + geom_smooth(aes_string(y=paste0(xn, "_true")), se=FALSE, method="loess", color="blue")
        if (xn != "Intercept") pp <- pp + geom_hline(yintercept=0, color="black")
        pp <- pp + xlim(1,T+1)

        out_file_name <- file.path(PLOT_DIR, sprintf("%d_bf_vs_%s_%s_andFFBS.png", fig_num, y_name, xn))
        ggsave(plot=pp, filename=out_file_name)
   
        # NOTE: Set to true to plot the unsmoothed plots here	
        if (FALSE) {
            # plot the raw
            pp <- ggplot(data = beta_all, aes(x=t)) + 
        	    geom_line(aes_string(y=xn), se=FALSE, method="loess", color="red") +
        	    geom_ribbon(aes_string(ymin=paste0(xn, "_lo"), ymax=paste0(xn, "_hi")), fill = "red", alpha=0.3) +
        	    geom_line(aes_string(y=paste0(xn, "FFBS")), se=FALSE, method="loess", color="green") +
        	    geom_ribbon(aes_string(ymin=paste0(xn, "FFBSlo"), ymax=paste0(xn, "FFBShi")), fill = "green", alpha=0.2) +
        	    theme_bw() #+ #ylim(-15, 20) +
        
	    if (y_name == "y") pp <- pp + geom_line(aes_string(y=paste0(xn, "_true")), se=FALSE, method="loess", color="blue")

            out_file_name <- file.path(PLOT_DIR, sprintf("%d_bf_vs_%s_%s_andFFBS_raw.png", fig_num, y_name, xn))
            ggsave(plot=pp, filename=out_file_name)
        }
    
        # Plotting FF only to check
        if (FALSE) {
            pp <- ggplot(data = beta_all, aes(x=t)) + 
        	    geom_smooth(aes_string(y=xn), se=FALSE, method="loess", color="red") +
        	    geom_ribbon(aes_string(ymin=paste0(xn, "_loloess"), ymax=paste0(xn, "_hiloess")), fill = "red", alpha=0.3) +
        	    geom_smooth(aes_string(y=paste0(xn, "FF")), se=FALSE, method="loess", color="green") +
        	    geom_ribbon(aes_string(ymin=paste0(xn, "FFloloess"), ymax=paste0(xn, "FFhiloess")), fill = "green", alpha=0.2) +
        	    theme_bw() + #ylim(-15, 20) +
	    
	    if (y_name == "y") pp <- pp + geom_smooth(aes_string(y=paste0(xn, "_true")), se=FALSE, method="loess", color="blue")
        
            out_file_name <- file.path(PLOT_DIR, sprintf("%d_bf_vs_%s_%s_andFF.png", fig_num, y_name, xn))
            ggsave(plot=pp, filename=out_file_name)
        }
    
    #    # smooth the trajectories along time
    #    plot_smoothed_params(beta_all, xn, out_file_name, paramtrue=paste0(xn, "_trueloess"))
    #
    #    out_file_name <- sprintf("%s/bf_vs_synth_%s_FFBSonly.png", suffix, xn)
    #    plot_smoothed_params_FFBS(beta_all, xn, out_file_name, paramtrue=paste0(xn, "_trueloess"))
    }
    
    write.csv(beta_all, file.path(OUT_DIR, sprintf("all_beta_measures_%s.csv", y_name)), row.names=FALSE)
}


