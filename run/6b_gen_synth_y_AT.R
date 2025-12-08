set.seed(12345)

library(dplyr)
library(mvtnorm)
library(rlang)

#NOTE: This method can be used to generate a synthetic y for raw data or actigraph timesheet-imputed data.

TOP_DIR <- ".."

t_epoch_len <- 20
epoch_ub <- 20 * 60 / t_epoch_len #30 * 60 / t_epoch_len

#TODO: apply the below to the imputed X_t. Generate y_AT as the synthetic data from the completed timesheet.

#TODO: save the timesheet and the subset of the timesheet that wasn't imputed, but with the original y_AT.


# read in the dataset
data_name <- file.path(TOP_DIR, sprintf("data/dt_epoch_Ximpute_allparams_eplen%d_MAGge0_05_maxep%d_modact_1step0_PID.csv",
					t_epoch_len, epoch_ub))
#data_name <- file.path(TOP_DIR, sprintf("data/my_data_allparams_eplen%d_MAGge0_05_maxep%d.csv", t_epoch_len, epoch_ub))
#data_name <- file.path(TOP_DIR, sprintf("data/my_data_allparams_eplen%d_MAGge0_05_maxep%d.csv", t_epoch_len, epoch_ub))
my_data <- read.csv(data_name)
my_data <- my_data[order(my_data$epoch, my_data$PID_date_ep0),] # sort by epoch and PID_date_ep0

my_data$Sex <- factor(my_data$Sex)

# Get all fields.
xnames <- c("Altitude_km", "Slope", "kDTP", "NDVI", "BMI", "DistFromHome_km", "Age", "frac_day_0", "Sex")

yname = "y"
xnames_lookup = c("Age", "Ethnicity", "EducAttainment", "Sex", "BMI")

# placeholder for additional imputations???
my_data[[yname]] <- -1

# the formula to be regressed. Note that y does not have to exist. (TODO: Check this with data_to_Xt)
#regformula <- y ~ Altitude_km + Slope + kDTP + NDVI + BMI + DistFromHome_km + Age + frac_day_0 +
#		  Ethnicity + EducAttainment + Sex

regformula <- as.formula(paste(yname, paste(xnames, collapse=" + "), sep="~"))

# Placeholder value in case the matrix translation requires it.
#my_data$y <- -1

p <- 1 + length(xnames) 

# The function to turn the data frame into X_t.
data_to_Xt <- function(data, formula) {
    mf_t <- stats::model.frame(formula, data)
    mt_t <- attr(x = mf_t, which = "terms")

    X_t_noicp <- model.matrix(object = mt_t, data = mf_t)
    
    return(cbind(rep(1, nrow(X_t_noicp)), X_t_noicp))
}

# Get other relevant quantities
T <- max(my_data$epoch)

# set priors
a0 <- 3
b0 <- 1
Gt <- diag(p)
Wt <- diag(p)
m0 <- rep(0, p)
M0 <- diag(p)

# Setting prior for betat
sigma2 <- 1/rgamma(1, a0, scale=b0)

betatmat <- matrix(-1, nrow=T+2, ncol=p)
betatmat[1,] <- rmvnorm(1, M0 %*% m0, sigma2 * M0)

mean_std_df <- read.csv(file.path(TOP_DIR, "data", sprintf("dt_eplen%d_maxep%d_1step0_Xallst_frompy_mean_std.csv", 
					  t_epoch_len, epoch_ub)))

# scale down X_scaledown by mean_std_df per epoch.
xnames_to_scale <- setdiff(xnames, c("Sex"))
xnames_st <- paste0(xnames_to_scale, "st_t")
X_scaledown <- my_data[,c("epoch", "PID_date_ep0", "Interpolated", xnames_to_scale)]

for (xn in xnames_to_scale) {
    for (t in seq(0, T)) {
        mean_t <- mean_std_df[mean_std_df$epoch == t, paste0(xn, "_mean")]
        sd_t <- mean_std_df[mean_std_df$epoch == t, paste0(xn, "_std")]
        X_scaledown[X_scaledown$epoch == t, xn] <- (X_scaledown[X_scaledown$epoch == t, xn] - mean_t) / sd_t
    }
}

X_scaledown <- cbind(X_scaledown, my_data$Sex)
colnames(X_scaledown) <- c("epoch", "PID_date_ep0", "Interpolated", xnames_st, "Sex")

#TODO: Check that the standardized subset, sorted by epoch and then PID_date_ep0, is numerically equivalent or indistinguishable from the existing standardized dataset from python. Take their differences and sum the square difference:
Xst_ref <- read.csv(file.path(TOP_DIR, "data",
			      sprintf("dt_eplen%d_maxep%d_1step0_Xallst_frompy.csv", t_epoch_len, epoch_ub)))

#print(head(X_scaledown[!X_scaledown$Interpolated, c(xnames_st, "Sex")]))
#print(head(Xst_ref[, c(xnames_st, "Sex")]))

#dXst <- as.numeric(X_scaledown[!X_scaledown$Interpolated, c(xnames_st, "Sex")]) - as.numeric(Xst_ref[,c(xnames_st, "Sex")])
#print("Checking standardization differences: ")
#print(sum(dXst^2))

# Generate synthetic y via DLM.
X_scaledown$y <- -1

for (t in seq(0, T)) {
    betatmat[t+2,] <- Gt %*% betatmat[t+1,] + rnorm(p, 0, sqrt(sigma2)) #rmvnorm(1, , sigma2 * Wt)
    #Xt <- my_data %>% filter(epoch == t) %>% select(all_of(xnames))
    Xt <- X_scaledown %>% filter(epoch == t) %>% select(all_of(c(xnames_st, "Sex")))

    Nt <- nrow(Xt)
    Xt <- as.numeric(as.matrix(Xt, nrow=Nt, ncol=p-1))
    dim(Xt) <- c(Nt, p-1)

    my_data[my_data$epoch == t,"y"] <- Xt %*% betatmat[t+2,(2:p)] + 
	    betatmat[t+2,1] + rnorm(Nt, 0, sqrt(sigma2)) #t(rmvnorm(1, , sigma2 * diag(Nt)))
}


# Finally output to the same file name.
betatmat <- as.data.frame(betatmat)
colnames(betatmat) <- c("Intercept", xnames)
betatmat$sigma2 <- sigma2
write.csv(betatmat, sub(".csv", "_betatrue.csv", data_name), row.names = FALSE)

write.csv(my_data, 
          file.path(TOP_DIR, "data",
		    sprintf("dt_epoch_Xyimpute_allparams_eplen%d_maxep%d_modact_1step0_PID.csv",
					t_epoch_len, epoch_ub)),
	  row.names= FALSE)

# write the Xnormed version as well.
X_scaledown <- X_scaledown[order(X_scaledown$epoch, X_scaledown$PID_date_ep0),] # sort by epoch and PID_date_ep0
X_scaledown$y <- my_data$y

write.csv(X_scaledown,
          file.path(TOP_DIR, "data",
		    sprintf("dt_epoch_Xyimpute_Xnorm_allparams_eplen%d_maxep%d_modact_1step0_PID.csv",
					t_epoch_len, epoch_ub)),
	  row.names= FALSE)

