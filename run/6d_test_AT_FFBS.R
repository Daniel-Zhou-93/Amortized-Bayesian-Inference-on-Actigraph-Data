library(dplyr)
library(mvtnorm)
library(ggplot2)

TOP_DIR <- ".."
THIS_DIR <- getwd()

t_EPOCH_LEN <- 20 # length in seconds of each epoch
n_epoch_min <- 60/t_EPOCH_LEN # number of epochs per minute.
EPOCH_UB <- 20 * n_epoch_min

xnames <- c("Altitude_km", "Slope", "kDTP", "NDVI", "BMI", "DistFromHome_km", "Age", "frac_day_0", "Sex")
xnames_to_scale <- setdiff(xnames, c("Sex"))
xnames_st <- paste0(xnames_to_scale, "st_t")
xnames <- c(xnames_st, "Sex")

my_data <- read.csv(file.path(TOP_DIR, "data",
		    sprintf("dt_epoch_Xyimpute_Xnorm_allparams_eplen%d_maxep%d_modact_1step0_PID.csv",
					t_EPOCH_LEN, EPOCH_UB)))

# Check if output directory exists.
if (!dir.exists(file.path(TOP_DIR, "output"))) dir.create(file.path(TOP_DIR, "output"))

RESULT_DIR <- file.path(TOP_DIR, "output", sprintf("6_output_Xyimpute_T%d", EPOCH_UB))
if (!dir.exists(RESULT_DIR)) dir.create(RESULT_DIR)

PLOT_DIR <- file.path(TOP_DIR, "plots")

#my_data <- read.csv(file.path(TOP_DIR, sprintf("data/dt_epoch_%deplen_MAGge0_05_test_maxep%d.csv", t_EPOCH_LEN, EPOCH_UB)))

#my_data <- read.csv(file.path(TOP_DIR, sprintf("data/allparam_subsets/dt_epoch_allparams_eplen%d_MAGge0_05_maxep%d_modact_1step0_PID.csv", t_EPOCH_LEN, EPOCH_UB)))
#my_data <- read.csv(file.path(TOP_DIR, sprintf("data/allparam_subsets/dt_eplen%d_maxep%d_1step0_Xallst_frompy.csv", t_EPOCH_LEN, EPOCH_UB)))
#my_data <- read.csv(file.path(TOP_DIR, sprintf("data/dt_maxep%d_test.csv", EPOCH_UB)))

yname <- "y"
#yname <- "expinvsigMAG"

CI_level <- 0.95

Tmax <- EPOCH_UB
my_data <- my_data %>% filter(epoch <= Tmax)

### subset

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

# NOTE: Choosing parameters that line up with those chosen for ABI.
a0 <- 3#1e-3 #3
b0 <- 1#1e-3 #1e5

#####
##### FFBS here
#####
# pass the object through FFBS.
setwd(file.path(TOP_DIR, "src", "DLM"))
source("FF.R")
source("BS.R")
setwd(THIS_DIR)
#source(file.path(TOP_DIR, "src/FF.R"))

#TODO: Generate the parameter output.

#ff.out <- FF(yt, dlm.mod, a0, b0)
#TODO: this is where labeling the headers for ff.out comes into play,
#	as well as smooth.out, a'la data.frame().
t0 <- Sys.time()

#TODO: Send the data.matrix(my_data) directly into the FFBS instead?
regformula <- as.formula(paste(yname, paste(xnames, collapse=" + "), sep="~"))

ff.out <- FF(regformula, my_data, a0, b0)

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

write.csv(ff.df, file.path(RESULT_DIR, sprintf("test_Xyimpute_1step0_%s_eplen%d_maxep%d_Tmax%d_CI%d_FF.csv",
    					       yname, t_EPOCH_LEN, EPOCH_UB, Tmax, int(100*CI_level))), 
	  row.names=FALSE)

a.T <- ff.out$a[T+1]
b.T <- ff.out$b[T+1]

# use dlm.mod only to put in the supplementary variable Gt. Hence time.vars.
time.vars = list(Gt = Gt, Wt = Wt)

#smooth.out <- smooth(dlm.mod, ff.out$m, ff.out$C, ff.out$lRt)
smooth.out <- smooth(time.vars, ff.out$m, ff.out$C, ff.out$lRt)
cat("Time elapsed for FFBS run:", Sys.time() - t0, "\n")

save(ff.out, file=sprintf(file.path(RESULT_DIR,
				    "AT_Xyimpute_1step0_FF_%s_eplen%d_maxep%d.Rdata"), 
			  	    yname, t_EPOCH_LEN, EPOCH_UB))

write.csv(data.frame(a_T = c(a.T), b_T = c(b.T)), 
	  sprintf(file.path(RESULT_DIR,
			    "AT_Xyimpute_1step0_%s_eplen%d_maxep%d_ab.csv"), 
			    yname, t_EPOCH_LEN, EPOCH_UB), row.names=FALSE)


smooth.df <- as.data.frame(smooth.out$s)
colnames(smooth.df) <- xnames_plus

# TODO: Get BS (smoothed) means and acquire credible intervals. (y_lo, y_hi).


# NOTE: st_mat and St_mat should contain beta_1 to beta_T, not beta_0
predict_y <- function(st_mat, St_mat, aT, bT, data, tvar="t", xnames = xnames,
		      N_SAMPLE = 1000) {
    ypred <- data.frame(t=data[[tvar]], ypred_med=-1,
			ypred_lo = -1, ypred_hi = -1)

    tmin = min(data[[tvar]])
    tmax = max(data[[tvar]])

    # compute ypred
    ypred <- NULL
    for (t in seq(tmin, tmax)) {
        Xt = as.matrix(data[data[[tvar]] == t, xnames], ncol=p-1)
        # sample new betas for t given smoothed parameters and b_T, and a_T.
        s_t = st_mat[t + 1,] #NOTE: Nobody is missing anything at epoch 0
	S_t = matrix(St_mat[t + 1,], nrow=p, ncol=p)
       
        beta_t_sample <- s_t + t(rmvt(N_SAMPLE, bT/aT * S_t, df=2*aT))
     
	y_t_sample <- t(Xt %*% beta_t_sample[2:p,]) + beta_t_sample[1,]
	ypred_t = data.frame(t=t,
			     ypred_med = apply(y_t_sample, 2, median),
			     ypred_lo = apply(y_t_sample, 2, function(y) quantile(y, probs=c((1 - CI_level)/2))),
			     ypred_hi = apply(y_t_sample, 2, function(y) quantile(y, probs=c((1 + CI_level)/2))))


	if (is.null(ypred)) {
		ypred <- ypred_t
	} else {
		ypred <- rbind(ypred, ypred_t)
	}
    }

    # output ypred
    return(ypred)
}

predict_y_from_bf <- function(betas, data, tvar="t", xnames=xnames,
                              N_SAMPLE = 1000) {
    ypred <- data.frame(t=data[[tvar]], ypred_bf_med=-1,
			ypred_bf_lo = -1, ypred_bf_hi = -1)

    tmin = min(data[[tvar]])
    tmax = max(data[[tvar]])

    p = length(xnames) + 1
    # compute ypred
    ypred <- NULL
    for (t in seq(tmin, tmax)) {
        Xt = as.matrix(data[data[[tvar]] == t, xnames], ncol=p-1)
        # sample new betas for t given smoothed parameters and b_T, and a_T.
      
        beta_t_sample = t(betas[,(t*p+1):((t+1)*p)])

	y_t_sample <- t(Xt %*% beta_t_sample[2:p,]) + beta_t_sample[1,]
	ypred_t = data.frame(t=t,
			     ypred_bf_med = apply(y_t_sample, 2, median),
			     ypred_bf_lo = apply(y_t_sample, 2, function(y) quantile(y, probs=c((1 - CI_level)/2))),
			     ypred_bf_hi = apply(y_t_sample, 2, function(y) quantile(y, probs=c((1 + CI_level)/2))))


	if (is.null(ypred)) {
		ypred <- ypred_t
	} else {
		ypred <- rbind(ypred, ypred_t)
	}
    }

    # output ypred
    return(ypred)
}


# Plot y for Interpolated vs prediction from FFBS.
st_mat <- smooth.out$s[2:nrow(smooth.out$s),]
St_mat <- smooth.out$S[2:nrow(smooth.out$S),]

ypred <- predict_y(st_mat, St_mat, a.T, b.T, my_data[my_data$Interpolated,],
		   tvar="epoch", xnames = xnames,
		   N_SAMPLE = 1000)

bf_betas <- read.csv(file.path(TOP_DIR, "output", "7_ribbons_and_vals",
			       "beta_draws_y_10k.csv"))
ypred_bf <- predict_y_from_bf(bf_betas, my_data[my_data$Interpolated,], tvar="epoch",
			      xnames=xnames, N_SAMPLE=1000)

# ggplot y vs yhat with intervals.

data_assess <- cbind(ypred[,c("ypred_med", "ypred_lo", "ypred_hi")], 
		     ypred_bf[,c("ypred_bf_med", "ypred_bf_lo", "ypred_bf_hi")], 
		     my_data %>% filter(Interpolated))

# Read in the BayesFlow samples and plot here as well.
yvy <- ggplot(data=data_assess, aes_string(x=yname)) +
        geom_abline(intercept=0, slope=1, color="black") +	
	geom_errorbar(aes(y=ypred_bf_med, ymin=ypred_bf_lo, ymax=ypred_bf_hi), color="red") +
	geom_errorbar(aes(y=ypred_med, ymin=ypred_lo, ymax=ypred_hi), color="cyan") +
	labs(x="true synthetic outcome", y="model fit outcome")
#	theme_bw()

ggsave(file.path(PLOT_DIR, "6_AT_yvy.png"), plot=yvy)

yvy_err <- ggplot(data=data_assess, aes_string(x=yname, y=0)) +
	   geom_abline(intercept=0, slope=0, color="black") +
	   geom_errorbar(aes(ymin=ypred_bf_lo - y, ymax=ypred_bf_hi - y), color="red") +
	   geom_errorbar(aes(ymin=ypred_lo - y, ymax=ypred_hi - y), color="cyan") +
	   labs(x="true synthetic outcome", y="difference from true synthetic outcome")

ggsave(file.path(PLOT_DIR, "6_AT_yvy_err.png"), plot=yvy_err)

yvy_err <- ggplot(data=data_assess, aes_string(x=yname, y=0)) +
	   geom_abline(intercept=0, slope=0, color="black") +
	   geom_errorbar(aes(ymin=ypred_lo - y, ymax=ypred_hi - y), color="cyan") +
	   labs(x="true synthetic outcome", y="difference from true synthetic outcome")

ggsave(file.path(PLOT_DIR, "6_AT_yvy_FFBS_err.png"), plot=yvy_err)


