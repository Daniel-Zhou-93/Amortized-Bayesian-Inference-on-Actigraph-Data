# read in full data
library("dplyr")

TOP_DIR <- ".."
THIS.DIR <- getwd()

t_EPOCH_LEN <- 20 # length in seconds of each epoch
n_epoch_min <- 60/t_EPOCH_LEN # number of epochs per minute.
EPOCH_UB <- 20 * n_epoch_min

#OUT_DIR <- file.path(THIS.DIR, sprintf("output_Xnorm_T%d", EPOCH_UB))
OUT_DIR <- file.path(TOP_DIR, "output", sprintf("output_Xnorm_T%d", EPOCH_UB))
if (!dir.exists(file.path(TOP_DIR, "output"))) {
    dir.create(file.path(TOP_DIR, "output"))
}
if (!dir.exists(OUT_DIR)) {
    dir.create(OUT_DIR)
}

# Check if output directory exists.
dir.create(OUT_DIR, showWarnings=FALSE)
#my_data <- read.csv(file.path(TOP_DIR, sprintf("data/dt_epoch_%deplen_MAGge0_05_test_maxep%d.csv", t_EPOCH_LEN, EPOCH_UB)))

#my_data <- read.csv(file.path(TOP_DIR, sprintf("data/allparam_subsets/dt_epoch_allparams_eplen%d_MAGge0_05_maxep%d_modact_1step0_PID.csv", t_EPOCH_LEN, EPOCH_UB)))
my_data <- read.csv(file.path(TOP_DIR, sprintf("data/dt_eplen%d_maxep%d_1step0_Xallst_frompy.csv", t_EPOCH_LEN, EPOCH_UB)))
#my_data <- read.csv(file.path(TOP_DIR, sprintf("data/dt_maxep%d_test.csv", EPOCH_UB)))

yname <- "y"
#yname <- "expinvsigMAG"

CI_level <- 0.95

Tmax <- EPOCH_UB
my_data <- my_data %>% filter(epoch <= Tmax)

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
xnames <- c("Altitude_km", "Slope", "kDTP", "NDVI", "BMI", "DistFromHome_km", "Age", "frac_day_0", "Sex")
xnames_to_scale <- setdiff(xnames, c("Sex"))
xnames_st <- paste0(xnames_to_scale, "st_t")
xnames <- c(xnames_st, "Sex")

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
setwd(THIS.DIR)
#source(file.path(TOP_DIR, "src/FF.R"))

#TODO: Generate the parameter output.

#ff.out <- FF(yt, dlm.mod, a0, b0)
#TODO: this is where labeling the headers for ff.out comes into play,
#	as well as smooth.out, a'la data.frame().
t0 <- Sys.time()

#TODO: Send the data.matrix(my_data) into the FFBS instead?
regformula <- as.formula(paste(yname, paste(xnames, collapse=" + "), sep="~"))
#	logMAG ~ Altitude_km + Slope + kDTP + NDVI + BMI + DistFromHome_km + Age + frac_day_0 +
#		  Ethnicity + EducAttainment + Sex

ff.out <- FF(regformula,#logMAG ~ Altitude_km + Slope + kDTP + NDVI + BMI + DistFromHome_km + Age + frac_day_0 +
		  #Ethnicity + EducAttainment + Sex, 
		  my_data, a0, b0)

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

write.csv(ff.df, file.path(OUT_DIR, sprintf("test_Xnorm_1step0_%s_eplen%d_maxep%d_Tmax%d_CI%d_FF.csv",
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
				    "OE_Xallst_1step0_FF_%s_eplen%d_maxep%d.Rdata"), 
			  	    yname, t_EPOCH_LEN, EPOCH_UB))

write.csv(data.frame(a_T = c(a.T), b_T = c(b.T)), 
	  sprintf(file.path(OUT_DIR,
			    "OE_Xallst_1step0_%s_eplen%d_maxep%d_ab.csv"), 
			    yname, t_EPOCH_LEN, EPOCH_UB), row.names=FALSE)

smooth.df <- as.data.frame(smooth.out$s)
colnames(smooth.df) <- xnames_plus
#smooth.df$t <- seq(0,N)
smooth.df$t <- c(-1, epoch_list)

## generate variance columns
gen_variances <- function(data, param_list, S, a.T, b.T) {
    p <- length(param_list)

    xix <- 1
    for (param in param_list) {
        var_param_name <- paste0("var", param)
        data[[var_param_name]] <- b.T/a.T * S[,(xix - 1) * p + xix]
#        data$varparam <- b.T/a.T * S[,(xix - 1) * p + xix]
#        colnames(data)[colnames(data) == "varparam"] <- paste("var", param, sep="")
        xix <- xix + 1
    }

    return(data)
}

smooth.df <- gen_variances(smooth.df, xnames_plus, smooth.out$S, a.T, b.T)

#smooth.df$varIntercept <- b.T/a.T * smooth.out$S[,1]
#smooth.df$varAge <- b.T/a.T * smooth.out$S[,p+2]
#smooth.df$varAltitude_km <- b.T/a.T * smooth.out$S[,2*p + 3]
#smooth.df$varSlope <- b.T/a.T * smooth.out$S[,3*p + 4]
#smooth.df$varkDTP <- b.T/a.T * smooth.out$S[,4*p + 5]
#smooth.df$varNDVI <- b.T/a.T * smooth.out$S[,5*p + 6]

smooth.cov <- as.data.frame(smooth.out$S)
#smooth.cov$t <- seq(0,N)
smooth.cov$t <- c(-1,sort(unique(my_data$epoch))) 

df = 2 * a.T

# use smooth.df to compute the means for each s and store it in my_data
my_data[[paste0(yname,"_hat")]] <- -1
my_data[[paste0(yname, "_lo")]] <- -1
my_data[[paste0(yname, "_hi")]] <- -1

E_sigma2 <- b.T/(a.T - 1)

xnames_plus <- c("Intercept", xnames)

#TODO: you want this wrapped in a predict() function
ix_t <- 1
for (t in epoch_list) {
    # record y_lo and y_hi at each epoch and assign to my_data
    #TODO: check
    nt <- sum(my_data$epoch == t)

    #TODO: debug. Error here. Everything got turned into a string???
    mf_t <- stats::model.frame(regformula, my_data[my_data$epoch == t,])
    mt_t <- attr(x = mf_t, which = "terms")

    X_t <- model.matrix(object = mt_t, data = mf_t)

    #TODO: debug
#    print(dim(X_t_noicp))
#    print(typeof(X_t_noicp))
#    stop(0)

    # Extra column of ones.
#    X_t <- cbind(rep(1, nt), X_t_noicp)
    if (t == -1) {
        print(dim(X_t))
        print(dim(as.matrix(smooth.df[smooth.df$t == t, xnames_plus])))
    }
    
    # this gives us X
    #X <- as.data.frame(model.matrix(object = mt, data = mf))
    # we want x with the epoch for processing
#    X_aug <- as.data.frame(model.matrix(object = mt_t, data = mf_t))
    #TODO: Copy ends here.

    my_data[my_data$epoch == t, paste0(yname, "_hat")] <- as.matrix(my_data[my_data$epoch == t, xnames]) %*%
        						    t(as.matrix(smooth.df[smooth.df$t == t, xnames])) +
							    smooth.df[smooth.df$t == t,"Intercept"]

    #cbind X_t to acquire variance, add I, and multiply everything by E_sigma2

    V_t_big <- X_t %*% matrix(smooth.out$S[ix_t,], p, p) %*% t(X_t)
    for (ni in seq(1, nt)) V_t_big[ni, ni] <- V_t_big[ni, ni] + 1
    V_t_big <- V_t_big * E_sigma2

    my_data[my_data$epoch == t, paste0(yname, "_lo")] <- my_data[my_data$epoch == t, paste0(yname, "_hat")] -
	    					qt((1 + CI_level)/2, df) * sqrt(diag(V_t_big))
    
    my_data[my_data$epoch == t, paste0(yname, "_hi")] <- my_data[my_data$epoch == t, paste0(yname, "_hat")] +
	    					qt((1 + CI_level)/2, df) * sqrt(diag(V_t_big))

    ix_t <- ix_t + 1
}

#include true coverage 
my_data$coverstrue <- (my_data[[paste0(yname, "_lo")]] < my_data[[yname]]) & 
		      (my_data[[paste0(yname, "_hi")]] > my_data[[yname]])
cat("Confidence interval coverage rate:", sum(my_data$coverstrue)/nrow(my_data), "\n")

write.csv(my_data, sprintf(file.path(OUT_DIR,
				     "test_Xnorm_%s_maxep%d_CI%d_data.csv"),
			   yname, EPOCH_UB, int(100*CI_level)), row.names=FALSE)



library("ggplot2")

## color the checking plots blue and red according to reference vs estimate.
## include a validation plot. Plot imputed VO2 or log(VO2) against actual log(VO2). Augment original dataset my_data with this. (Don't forget the intercept term!)
#ycheck <- ggplot(my_data, aes_string(x=yname)) + geom_histogram() +
#	  theme_bw()
#ggsave(plot = ycheck, filename=sprintf(file.path(OUT_DIR,
#						 "%s_histogram_maxep%d.png"), 
#				       yname, EPOCH_UB))

# Turn the below into functions and call them on the arguments.
plot_param <- function(out_df, param_name, out_file_name) {
    var_param_name <- paste0("var", param_name)
    ylo_name <- paste0(param_name, "lo")
    yhi_name <- paste0(param_name, "hi")

#    ylo <- min(out_df[[param_name]] - qt((1+CI_level)/2, df = df) * sqrt(out_df[[var_param_name]])) - 0.01
#    yhi <- max(out_df[[param_name]] + qt((1+CI_level)/2, df = df) * sqrt(out_df[[var_param_name]])) + 0.01

    pp <- ggplot(data = out_df, aes(x=t)) + geom_line(aes_string(y=param_name), color="green") + #ylim(ylo, yhi) +
	geom_ribbon(aes_string(ymin = ylo_name, ymax = yhi_name), fill = "green", alpha=0.3) +
	geom_line(aes_string(y=paste0(param_name, "_true")), color="blue")
#	geom_ribbon(aes_string(ymin = param_name - qt((1+CI_level)/2, df = df) * sqrt(var_param_name),
#		 	       ymax = param_name + qt((1+CI_level)/2, df = df) * sqrt(var_param_name)),
#			       fill = "grey70", alpha=0.7) +
	theme_bw() +
	theme(legend.position="none")

    ggsave(plot = pp, filename=out_file_name)

}

for (xname in xnames_plus) {
    var_xname <- paste0("var", xname)
    smooth.df[[paste0(xname, "lo")]] <- smooth.df[[xname]] - qt((1+CI_level)/2, df = df) * sqrt(smooth.df[[var_xname]])
    smooth.df[[paste0(xname, "hi")]] <- smooth.df[[xname]] + qt((1+CI_level)/2, df = df) * sqrt(smooth.df[[var_xname]])
    
}

write.csv(smooth.df, file.path(OUT_DIR, sprintf("test_Xnorm_1step0_%s_eplen%d_maxep%d_Tmax%d_CI%d_smooth.csv",
					       yname, t_EPOCH_LEN, EPOCH_UB, Tmax, int(100*CI_level))), row.names=FALSE)
write.csv(smooth.cov, file.path(OUT_DIR, sprintf("test_Xnorm_1step0_%s_eplen%d_maxep%d_Tmax%d_CI%d_smooth_cov.csv", 
						 yname, t_EPOCH_LEN, EPOCH_UB, Tmax, int(100*CI_level))), row.names=FALSE)

# Just for plotting
betatrue <- read.csv(file.path(TOP_DIR, sprintf("data/dt_eplen%d_maxep%d_1step0_Xallst_frompy_betatrue.csv", t_EPOCH_LEN, EPOCH_UB)))
colnames(betatrue) <- paste0(colnames(betatrue), "_true")
colnames(betatrue)[colnames(betatrue) == "epoch"] <- "t"
betatrue$t <- seq(-1, nrow(betatrue) - 2)

smooth.df.toplot <- merge(smooth.df, betatrue, on="t")

for (xname in xnames_plus) {
    plot_param(smooth.df.toplot, xname, file.path(OUT_DIR, sprintf("smooth_means_AT_%s_eplen%d_maxep%d_%s_raw.png", 
					yname, t_EPOCH_LEN, EPOCH_UB, xname)))
}

#TODO: Group this in with the plots
# encapsulate the interval generation into a function
gen_smooth_intervals <- function(data, param, varparam, df) {
    #data[[paste0(param, "lo")]] <- data[[param]] - qt((1+CI_level)/2, df = df) * sqrt(data[[varparam]])
    #data[[paste0(param, "hi")]] <- data[[param]] + qt((1+CI_level)/2, df = df) * sqrt(data[[varparam]])
    data$paramlo <- data[[param]] - qt((1+CI_level)/2, df = df) * sqrt(data[[varparam]])
    data$paramhi <- data[[param]] + qt((1+CI_level)/2, df = df) * sqrt(data[[varparam]])

    tempgam_lo <- loess(paramlo ~ t, data = data)
    tempgam_hi <- loess(paramhi ~ t, data = data)

    data[[paste0(param, "loesslo")]] <- predict(tempgam_lo, data)
    data[[paste0(param, "loesshi")]] <- predict(tempgam_hi, data)

    # rename column names to their proper names
    colnames(data)[colnames(data) == "paramlo"] <- paste0(param, "lo")
    colnames(data)[colnames(data) == "paramhi"] <- paste0(param, "hi")

    return(data)
}

