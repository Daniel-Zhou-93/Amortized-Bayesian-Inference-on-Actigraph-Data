# read in full data
library("dplyr")

set.seed(12345)

TOP_DIR <- ".."
THIS_DIR <- getwd()

t_EPOCH_LEN <- 20 # length in seconds of each epoch
N_EPOCH_MIN <- 60/t_EPOCH_LEN # number of epochs per minute.
EPOCH_UB <- 20 * N_EPOCH_MIN
#my_data <- read.csv(file.path(TOP_DIR, sprintf("data/dt_epoch_%deplen_MAGge0_05_test_maxep%d.csv", t_EPOCH_LEN, EPOCH_UB)))

#my_data <- read.csv(file.path(TOP_DIR, sprintf("data/allparam_subsets/dt_epoch_allparams_eplen%d_MAGge0_05_maxep%d_modact_1step0_PID.csv", t_EPOCH_LEN, EPOCH_UB)))
#y_gt = my_data[my_data$epoch == 0,]$y
new_synth_y <- FALSE
#TODO: Read the Xnorm data and isolate it to epoch == 0.
#my_data <- read.csv("X_t_norm.csv")
my_data <- read.csv(file.path(TOP_DIR, "data", 
			     sprintf("dt_epoch_Xnorm_allparams_eplen%d_MAGge0_05_maxep%d_modact_1step0_PID.csv", 
#			      sprintf("data/dt_eplen%d_maxep%d_1step0_Xallst_frompy.csv",
				      t_EPOCH_LEN, EPOCH_UB)))

Tmax <- 0#EPOCH_UB
my_data <- my_data %>% filter(epoch <= Tmax)

#my_data <- my_data[my_data$epoch == 0,]
#my_data$y <- y_gt
#my_data$epoch <- 0

yname <- "y"

# Set output directory

OUT_DIR <- file.path(TOP_DIR, "output", sprintf("output_Xnorm_ep%d", Tmax))
if (!dir.exists(file.path(TOP_DIR, "output"))) {
    dir.create(file.path(TOP_DIR, "output"))
}
if (!dir.exists(OUT_DIR)) {
    dir.create(OUT_DIR)
}

xnames <- c("Altitude_km", "Slope", "kDTP", "NDVI", "BMI", "DistFromHome_km", "Age", "frac_day_0", "Sex")
xnames_to_scale <- setdiff(xnames, c("Sex"))
xnames_st <- paste0(xnames_to_scale, "st_t")
xnames <- c(xnames_st, "Sex")
#xnames <- setdiff(colnames(my_data), c("epoch", "y"))

#NOTE: we're adding 1 for the intercept term
#NOTE: We subtract 2 to avoid double-counting: each factor variable contributes (num_classes(param) - 1) additional parameters,
##	but the parameter name is already accounted for.
p <- length(xnames) + 1 + ifelse("Ethnicity" %in% xnames, (length(unique(my_data$Ethnicity)) - 2), 0) + 
	ifelse("EducAttainment" %in% xnames, (length(unique(my_data$EducAttainment)) - 2), 0) +
	ifelse("Sex" %in% xnames, (length(unique(my_data$Sex)) - 2), 0)

#NOTE: Avoiding term intersection by using N instead of T, which appears to be a function. Term intersection whether the object is treated as a numeric value vs a function should not be problematic, however.
N <- length(unique(my_data$epoch))

m0 <- rep(0, p)
C0 <- diag(p)
#C0[1,1] <- 100 # Match conditions.

Gt <- diag(p)
Wt <- diag(p)

#Ft_list = gen.epoch.list(data=my_data, xnames = xnames)

#TODO: how to give the DLM the option to extract data via the dataset (or database?) field 
# instead of manually splitting via F_list?

#dlm.mod <- dlm(m0 = m0, C0 = C0, Gt = Gt, Wt = Wt, F_list = Ft_list, xnames = xnames)
#save(dlm.mod, file="../test/test_output/dlm_mod_AT_nolog.Rdata")

a0 <- 3#1e-3 
b0 <- 1#e-3 #1e5

#TODO: Send the data.matrix(my_data) into the FFBS instead?
regformula <- as.formula(paste(yname, paste(xnames, collapse=" + "), sep="~"))
#	logMAG ~ Altitude_km + Slope + kDTP + NDVI + BMI + DistFromHome_km + Age + frac_day_0 +
#		  Ethnicity + EducAttainment + Sex

#####
##### Regenerate y here
#####
DLM_DIR = file.path(TOP_DIR, "src", "DLM")
if ((yname == "y") & new_synth_y) {
    source(file.path(DLM_DIR, "gen_dlm_data.R"))
    # Generate a new y based on these same priors.
    my_data$y <- gen_dlm_data(regformula, my_data, a0, b0, discount.factor=NULL,
			 y.name = "y", 
			 tvar = "epoch", m0 = m0, C0 = C0,
                         Gt = "I_p", Wt = "I_p", Vt_type = "I_nt")$y

    write.csv(my_data, file=file.path(OUT_DIR, "Xnorm_synthy.csv"), row.names=FALSE)
}


#####
##### FFBS here
#####
# pass the object through FFBS.
setwd(DLM_DIR)
source("FF.R")
source("BS.R")
setwd(THIS_DIR)
#source(file.path(TOP_DIR, "src/FF.R"))

#TODO: Generate the parameter output.

#ff.out <- FF(yt, dlm.mod, a0, b0)
#TODO: this is where labeling the headers for ff.out comes into play,
#	as well as smooth.out, a'la data.frame().
t0 <- Sys.time()

ff.out <- FF(regformula,#logMAG ~ Altitude_km + Slope + kDTP + NDVI + BMI + DistFromHome_km + Age + frac_day_0 +
		  #Ethnicity + EducAttainment + Sex, 
		  my_data, a0, b0)

a.T <- ff.out$a[N+1]
b.T <- ff.out$b[N+1]

# use dlm.mod only to put in the supplementary variable Gt. Hence time.vars.
time.vars = list(Gt = Gt, Wt = Wt)

#smooth.out <- smooth(dlm.mod, ff.out$m, ff.out$C, ff.out$lRt)
smooth.out <- smooth(time.vars, ff.out$m, ff.out$C, ff.out$lRt)
cat("Time elapsed for FFBS run:", Sys.time() - t0, "\n")

out_name <- sprintf("test_ep%d", Tmax)

save(ff.out, file=sprintf(file.path(OUT_DIR,
				    "%s.Rdata"), 
			  	    out_name))

write.csv(data.frame(a_T = c(a.T), b_T = c(b.T)), 
	  sprintf(file.path(OUT_DIR,
			    "%s_ab.csv"), 
			    out_name), row.names=FALSE)


smooth.df <- as.data.frame(smooth.out$s)
xnames_plus <- c("Intercept", xnames)
colnames(smooth.df) <- xnames_plus
#smooth.df$t <- seq(0,N)
epoch_list <- sort(unique(my_data$epoch))
smooth.df$t <- c(-1, epoch_list)

#TODO: check
print(p)
print(dim(smooth.out$s))
print(dim(smooth.out$S))
print(sprintf("(a_T, b_T): %.3f, %.3f", a.T, b.T))
cat("Expected sigma2: ", b.T/(a.T-1),"\n")

# generate posterior samples
library(mvtnorm)
N_SAMP = 10000
sigma2_out <- 1/rgamma(N_SAMP, a.T, rate=b.T)
beta_out <- matrix(1, nrow = N_SAMP, ncol = p)

M = matrix(ff.out$C[2,], nrow=p, ncol=p)
S = matrix(smooth.out$S[2,], nrow=p, ncol=p)
L_S <- chol(S)
for (i in seq(1, N_SAMP)) {
    beta_out[i,] <- t(rmvnorm(1, smooth.out$s[2,], sigma2_out[i] * S))
#    beta_out[i,] <- t(rmvnorm(1, ff.out$m[2,], sigma2_out[i] * M))
    # to line up with Bayesflow, output the multivariate t instead:
#    beta_out[i,] <- smooth.out$s[,2] + t(rmvt(1, sigma=b.T/a.T * S, df = 2 * a.T))
}

# append
all_out <- cbind(beta_out, sigma2_out)
colnames(all_out) <- c(xnames_plus, "sigma2")
all_out <- as.data.frame(all_out, stringsAsFactors=FALSE)

write.csv(all_out, file.path(OUT_DIR, "post_samples.csv"), row.names=FALSE)

