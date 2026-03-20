set.seed(34567)

library(dplyr)
library(mvtnorm)
library(ggplot2)

TOP_DIR <- ".."
THIS.DIR <- getwd()

source(file.path(TOP_DIR, "src", "DLM", "predict_y.R"))

t_EPOCH_LEN <- 20 # length in seconds of each epoch
n_EPOCH_MIN <- 60/t_EPOCH_LEN # number of epochs per minute.
EPOCH_UB <- 20 * n_EPOCH_MIN

# NOTE: Choosing parameters that line up with those chosen for ABI.
xnames <- c("Age", "Altitude_km", "Slope", "kDTP", "NDVI", "BMI", "DistFromHome_km", "frac_day_0", "Sex")
#xnames <- c("Age", "Altitude_km", "Slope", "NDVI", "BMI", "frac_day_0", "Sex")
#xnames <- c("Altitude_km", "Slope", "kDTP", "NDVI", "BMI", "DistFromHome_km", "Age", "frac_day_0", "Sex")
xnames_to_scale <- setdiff(xnames, c("Sex"))
xnames_st <- paste0(xnames_to_scale, "st_t")
xnames <- c(xnames_st, "Sex")

# Read in the data.
#my_data <- read.csv(file.path(TOP_DIR, "data", "allparam_subsets",
#		    sprintf("dt_epoch_Xyimpute_Xnorm_allparams_eplen%d_maxep%d_modact_1step0_PID.csv",
my_data <- read.csv(file.path(TOP_DIR, "data",
		    sprintf("dt_epoch_Xyimpute_Xnorm_allparams_eplen%d_maxep%d_modact_1step0_PID.csv",
					t_EPOCH_LEN, EPOCH_UB)))

OUT_DIR <- file.path(TOP_DIR, "output", sprintf("5_Xyimpute_T%d", EPOCH_UB))
PLOT_DIR <- file.path(TOP_DIR, "plots")

# Check if output directory exists.
dir.create(OUT_DIR, showWarnings=FALSE)
#my_data <- read.csv(file.path(TOP_DIR, sprintf("data/dt_epoch_%deplen_MAGge0_05_test_maxep%d.csv", t_EPOCH_LEN, EPOCH_UB)))

#my_data <- read.csv(file.path(TOP_DIR, sprintf("data/allparam_subsets/dt_epoch_allparams_eplen%d_MAGge0_05_maxep%d_modact_1step0_PID.csv", t_EPOCH_LEN, EPOCH_UB)))
#my_data <- read.csv(file.path(TOP_DIR, sprintf("data/allparam_subsets/dt_eplen%d_maxep%d_1step0_Xallst_frompy.csv", t_EPOCH_LEN, EPOCH_UB)))
#my_data <- read.csv(file.path(TOP_DIR, sprintf("data/dt_maxep%d_test.csv", EPOCH_UB)))

yname <- "y"

CI_level <- 0.95

Tmax <- EPOCH_UB #TODO: 32 Tmax is a temporary measure until the second segment is trained.
my_data <- my_data %>% filter(epoch <= Tmax)

#TODO: Write a function to compute the number of interpolated times within each original trajectory.
n_interp_otraj <- function(data) {
    #TODO: 
    return(0)
}


# Limit data to maximal non-interpolated time for each ID.
# ep_extend: number of epochs to extend past epoch_max. Default 0.
limit_2_otraj <- function(data, ep_extend = 0) {
    # Get the maximal non-interpolated time step "epoch" for each ID
    max_ts_nointerp <- data %>% filter(!Interpolated) %>%
	                       group_by(PID_date_ep0) %>%
	                       summarize(epoch_max_otraj = max(epoch)) %>%
		               ungroup()

    data <- merge(data, max_ts_nointerp)

    # Filter accordingly. 
    data <- data %>% filter(epoch <= epoch_max_otraj + ep_extend)

    return(data)
}

print(sprintf("Proportion interpolated total: %.3f",
	      sum(my_data$Interpolated)/nrow(my_data)))
print(sprintf("Number of rows of data prior to filtration to original trajectories: %d", nrow(my_data)))
print(sprintf("Number of rows of original data prior to filtration to original trajectories: %d", sum(!my_data$Interpolated)))

FILTER_2_OTRAJ =TRUE

if (FILTER_2_OTRAJ) {
    ep_extend = 0
    my_data <- limit_2_otraj(my_data, ep_extend = ep_extend)
    print(sprintf("Proportion interpolated up to original trajectory + %.2f mins: %.3f", 
    	      ep_extend/n_EPOCH_MIN, sum(my_data$Interpolated)/nrow(my_data)))
    print(sprintf("Number of rows of data after filtration to original trajectories: %d", nrow(my_data)))
    print(sprintf("Number of rows of original data after filtration to original trajectories: %d", sum(!my_data$Interpolated)))
    
    print("Epochs to impute after filtration to original trajectories:")
    print(unique(sort(my_data[my_data$Interpolated,"epoch"])))

}

# sort data by epoch, then PID_date_ep0
my_data <- my_data %>% arrange(epoch, PID_date_ep0)

#TODO: CHECK
print(head(my_data))


# Preprocessing
#TODO: If involving Ethnicity, EducAttainment, Sex, etc., transform them into factor variables
#my_data$Sex <- factor(my_data$Sex)

### subset

#xnames <- c("Age", "Speed.km.hr", "Altitude.m", "Slope", "kDTP", "NDVI")

# try for epoch in segment, or relative epoch.
#my_data <- dt_epoch %>% select(c("PID_date_ep0", "PID", "date", "logMAG", "epoch_in_seg", "Latitude", "Longitude", xnames)) %>% 
#	group_by(PID_date_ep0, PID, date, epoch_in_seg) %>%
#	summarize(across(all_of(c("logMAG", "Latitude", "Longitude", xnames)), mean)) %>%
#	arrange(epoch_in_seg, PID_date_ep0) %>%
#	ungroup() %>%
#	rename(epoch=epoch_in_seg)

cat("No. subj-date-ep0:", length(unique(my_data$PID_date_ep0)),"\n")
# reverse the epoch order, since people tend to be more tired later in their walks or runs.
#my_data$epoch <- max(my_data$epoch) - my_data$epoch

#my_data$loglogMAG <- log(my_data$logMAG)

#TODO: Can we select the factor variables rather than put their lengths into p manually (i.e. `is.factor(xnames)`)`???
#xnames <- c("Altitude_km", "Slope", "kDTP", "NDVI", "BMI", "DistFromHome_km", "Age", "frac_day_0",
#	    "Sex")
#xnames <- setdiff(colnames(my_data), c("PID_date_ep0", "epoch", "y", "Latitude", "Longitude", "X"))

#NOTE: we're adding 1 for the intercept term
#NOTE: We subtract 2 to avoid double-counting: each factor variable contributes (num_classes(param) - 1) additional parameters,
##	but the parameter name is already accounted for.
p <- length(xnames) + 1 + ifelse("Ethnicity" %in% xnames, (length(unique(my_data$Ethnicity)) - 2), 0) + 
	ifelse("EducAttainment" %in% xnames, (length(unique(my_data$EducAttainment)) - 2), 0) +
	ifelse("Sex" %in% xnames, (length(unique(my_data$Sex)) - 2), 0)

#NOTE: Avoiding term intersection by using N instead of T, which appears to be a function. Term intersection whether the object is treated as a numeric value vs a function should not be problematic, however.
T <- length(unique(my_data$epoch))

m0 <- rep(0, p)
M0 <- diag(p)

Gt <- diag(p)
Wt <- diag(p)

#Ft_list = gen.epoch.list(data=my_data, xnames = xnames)

#TODO: how to give the DLM the option to extract data via the dataset (or database?) field 
# instead of manually splitting via F_list?

#dlm.mod <- dlm(m0 = m0, C0 = M0, Gt = Gt, Wt = Wt, F_list = Ft_list, xnames = xnames)
#save(dlm.mod, file="../test/test_output/dlm_mod_AT_nolog.Rdata")

#yt <- my_data$logMAG
#yt <- my_data$logMAG

a0 <- 3#1e-3 #3
b0 <- 1#1e-3 #1e5

#####
##### FFBS here
#####
# pass the object through FFBS.
setwd(file.path(TOP_DIR, "src", "DLM"))
source("FF.R")
source("BS.R")
setwd(THIS.DIR)

#ff.out <- FF(yt, dlm.mod, a0, b0)
#TODO: this is where labeling the headers for ff.out comes into play,
#	as well as smooth.out, a'la data.frame().
t0 <- Sys.time()

regformula <- as.formula(paste(yname, paste(xnames, collapse=" + "), sep="~"))

# run FFBS on noninterpolated only.
ff.out <- FF(regformula, my_data[!my_data$Interpolated,], a0, b0)

#TODO: save FF output somewhere. We will also want to compare our neural network to this guy as well.
xnames_plus <- c("Intercept", xnames)
epoch_list <- sort(unique(my_data$epoch))
ff.df <- as.data.frame(ff.out$m)
colnames(ff.df) <- xnames_plus
ff.df$t <- c(-1, epoch_list)

## generate variance columns
gen_variances.FF <- function(data, param_list, M.t, a.t, b.t) {
    p <- length(param_list)

    xix <- 1
    for (param in param_list) {
        var_param_name <- paste0("var", param)
        data[[var_param_name]] <- b.t/a.t * M.t[,(xix - 1) * p + xix]
#        data$varparam <- b.T/a.T * S[,(xix - 1) * p + xix]
#        colnames(data)[colnames(data) == "varparam"] <- paste("var", param, sep="")
        xix <- xix + 1
    }

    return(data)
}

ff.df <- gen_variances.FF(ff.df, xnames_plus, ff.out$C, ff.out$a, ff.out$b)

ff.df[["a_t"]] <- ff.out$a
ff.df[["b_t"]] <- ff.out$b

for (xname in xnames_plus) {
    var_xname <- paste0("var", xname)
    ff.df[[paste0(xname, "lo")]] <- ff.df[[xname]] - qt((1 + CI_level)/2, df = 2 * ff.df$a) * sqrt(ff.df[[var_xname]])
    ff.df[[paste0(xname, "hi")]] <- ff.df[[xname]] + qt((1 + CI_level)/2, df = 2 * ff.df$a) * sqrt(ff.df[[var_xname]])
}

write.csv(ff.df, file.path(OUT_DIR, sprintf("test_Xyimpute_1step0_%s_eplen%d_maxep%d_Tmax%d_CI%d_FF.csv",
    					       yname, t_EPOCH_LEN, EPOCH_UB, Tmax, int(100*CI_level))), 
	  row.names=FALSE)

a.T <- ff.out$a[T+1]
b.T <- ff.out$b[T+1]

# use dlm.mod only to put in the supplementary variable Gt. Hence time.vars.
time.vars = list(Gt = Gt, Wt = Wt)

#smooth.out <- smooth(dlm.mod, ff.out$m, ff.out$C, ff.out$lRt)
smooth.out <- smooth(time.vars, ff.out$m, ff.out$C, ff.out$lRt)
cat("Time elapsed for FFBS run:", Sys.time() - t0, "\n")

save(ff.out, file=sprintf(file.path(OUT_DIR,
				    "AT_Xyimpute_1step0_FF_%s_eplen%d_maxep%d.Rdata"), 
			  	    yname, t_EPOCH_LEN, EPOCH_UB))

write.csv(data.frame(a_T = c(a.T), b_T = c(b.T)), 
	  sprintf(file.path(OUT_DIR,
			    "AT_Xyimpute_1step0_%s_eplen%d_maxep%d_ab.csv"), 
			    yname, t_EPOCH_LEN, EPOCH_UB), row.names=FALSE)


smooth.df <- as.data.frame(smooth.out$s)
colnames(smooth.df) <- xnames_plus

# Plot y for Interpolated vs prediction from FFBS.
st_mat <- smooth.out$s[2:nrow(smooth.out$s),]
St_mat <- smooth.out$S[2:nrow(smooth.out$S),]

# NOTE: my_data[my_data$Interpolated,] is sorted by epoch, then PID_date_ep0.
ypred <- predict_y(st_mat, St_mat, a.T, b.T, my_data[my_data$Interpolated,], xnames,
		   tvar="epoch", N_SAMPLE = 10000)

# Read in BayesFlow samples
bf2_DRAW_DIR <- OUT_DIR
bf_betas <- read.csv(file.path(bf2_DRAW_DIR, "beta_draws_y_10k.csv"))
bf_logsigma2s <- read.csv(file.path(bf2_DRAW_DIR, "logsigma2_draws_y_10k.csv"))

#NOTE: We need the posteriors from the precise y's used for the imputation to ensure the BayesFlow sample works properly.
#print(dim(bf_betas))
T_up = c(seq(0,40), seq(45, 60, 5))
ypred_bf <- predict_y_from_bf(bf_betas, bf_logsigma2s,
			      my_data[my_data$Interpolated,], xnames,
			      tvar="epoch", T_up = T_up)

# ggplot y vs yhat with intervals.

data_assess <- cbind(ypred[,c("ypred_med", "ypred_lo", "ypred_hi")], 
		     ypred_bf[,c("ypred_bf_med", "ypred_bf_lo", "ypred_bf_hi")], 
		     my_data %>% filter(Interpolated))

data_assess$coverstrue_ffbs <- (data_assess$ypred_lo < data_assess$y) & (data_assess$ypred_hi > data_assess$y)
data_assess$coverstrue_bf <- (data_assess$ypred_bf_lo < data_assess$y) & (data_assess$ypred_bf_hi > data_assess$y)

data_assess$crosscover <- !((data_assess$ypred_hi < data_assess$ypred_bf_lo) | 
			    (data_assess$ypred_bf_hi < data_assess$ypred_lo))

#TODO: debug
print(head(data_assess))

# print the coverage rates for each.
FFBS_coverrate <- sum(data_assess$coverstrue_ffbs)/nrow(data_assess)
ABI_coverrate <- sum(data_assess$coverstrue_bf)/nrow(data_assess)

print(sprintf("FFBS coverage: %.3f", FFBS_coverrate))
print(sprintf("BayesFlow coverage: %.3f", ABI_coverrate))
print(sprintf("CI intersection: %.3f", sum(data_assess$crosscover)/nrow(data_assess)))

# Plot BayesFlow samples here as well.
yvy <- ggplot(data=data_assess, aes_string(x=yname)) +
        geom_abline(intercept=0, slope=1, color="black") +	
	geom_errorbar(aes(y=ypred_bf_med, ymin=ypred_bf_lo, ymax=ypred_bf_hi), color="red") +
	geom_errorbar(aes(y=ypred_med, ymin=ypred_lo, ymax=ypred_hi), color="cyan") +
	theme(panel.background = element_rect(fill='darkgray'),
                 panel.grid.major = element_line(color='grey')) +
        geom_label(x=0, y=-15, label=sprintf("%.3f", FFBS_coverrate), color = "cyan", fill="blue4", size=8) +
        geom_label(x=0, y=-20, label=sprintf("%.3f", ABI_coverrate), color = "red", fill="pink1", size=8) +
	labs(x="true synthetic outcome", y="model fit outcome")
#	theme_bw()

ggsave(file.path(PLOT_DIR, "5_AT_yvy.png"), plot=yvy)

if (FALSE) {
    yvy_err <- ggplot(data=data_assess, aes_string(x=yname, y=0)) +
    	   geom_abline(intercept=0, slope=0, color="black") +
    	   geom_errorbar(aes(ymin=ypred_bf_lo - y, ymax=ypred_bf_hi - y), color="red") +
    	   geom_errorbar(aes(ymin=ypred_lo - y, ymax=ypred_hi - y), color="cyan") +
    	   theme(panel.background = element_rect(fill='darkgray'),
                     panel.grid.major = element_line(color='grey')) +
    	   labs(x="true synthetic outcome", y="difference from true synthetic outcome")
    
    ggsave(file.path(PLOT_DIR, "5_AT_yvy_err.png"), plot=yvy_err)
    
    yvy_err <- ggplot(data=data_assess, aes_string(x=yname, y=0)) +
    	   geom_abline(intercept=0, slope=0, color="black") +
    	   geom_errorbar(aes(ymin=ypred_lo - y, ymax=ypred_hi - y), color="cyan") +
    	   theme(panel.background = element_rect(fill='darkgray'),
                     panel.grid.major = element_line(color='grey')) +
    	   labs(x="true synthetic outcome", y="difference from true synthetic outcome")
    
    ggsave(file.path(PLOT_DIR, "5_AT_yvy_FFBS_err.png"), plot=yvy_err)
}


