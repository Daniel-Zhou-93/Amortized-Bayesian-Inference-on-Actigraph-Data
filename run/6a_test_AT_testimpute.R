TOP_DIR <- ".."

library("dplyr")

source(file.path(TOP_DIR, "src", "DLM", "pds.R"))
source(file.path(TOP_DIR, "src", "DLM", "dlm_support.R"))

# do overexpression here.
xnames <- c("Altitude_km", "Slope", "kDTP", "NDVI", "BMI", "DistFromHome_km", "Age", "frac_day_0",
	    "Sex")
yname = "logMAG"

# Does frac_day_0 belong in this list? If PID_date_ep0, then yes. Otherwise, no. It definitely cannot be imputed.
xnames_lookup = c("Age", "BMI", "Sex", "frac_day_0")

#xnames_lin_df = c("Speed.km.hr")
#xnames_spint_df = c("Altitude.m", "Slope", "kDTP", "NDVI")

# X names to linearly interpolate. NOTE: We are no longer using Speed_km_hr. It is an unrealistic measure.
xnames_lin = c() #c("Speed_km_hr") 

# X names to spatially interpolate.
xnames_spint = c("Altitude_km", "Slope", "kDTP", "NDVI", "DistFromHome_km")

xnames_all = c(xnames_lookup, xnames_lin, xnames_spint)

# Read in the 1-trajectory subset instead for simpler imputation.
# Load the data from file. Do it here
t_EPOCH_LEN <- 20 # length in seconds of each epoch
N_EPOCH_MIN <- 60/t_EPOCH_LEN # number of epochs per minute.
EPOCH_UB <- 20 * N_EPOCH_MIN
my_data <- read.csv(file.path(TOP_DIR, sprintf("data/dt_epoch_allparams_eplen%d_MAGge0_05_maxep%d_modact_1step0_PID.csv", t_EPOCH_LEN, EPOCH_UB)))
#NOTE: Due to the different ways the parameters are scaled per epoch, imputation should only be done with the original dataset, or a dataset whose scalings are divided by a constant factor throughout.
#my_data <- read.csv(file.path(TOP_DIR, "data/allparam_subsets", sprintf("dt_eplen%d_maxep%d_1step0_Xallst_frompy.csv", t_EPOCH_LEN, EPOCH_UB)))

xnames_all <- setdiff(colnames(my_data), c("PID_date_ep0", "epoch", "Latitude", "Longitude", "y"))
#xnames_lookup = c("Agest_t", "BMIst_t", "Sex", "frac_day_0st_t")

names(my_data)[names(my_data) == "Speed.km.hr"] <- "Speed_km_hr"
names(my_data)[names(my_data) == "Altitude.km"] <- "Altitude_km"

my_data_lookup <- my_data %>% select(c("PID_date_ep0", xnames_lookup)) %>% unique()

N_UNIQUE <- length(unique(my_data$PID_date_ep0))

# check that the lookup really is unique
stopifnot(nrow(my_data_lookup) == N_UNIQUE)

pid_date_ep0_list <- sort(unique(my_data$PID_date_ep0))
	#c("572_2018-04-13_0")

source(file.path(TOP_DIR, "src", "DLM", "interpolate.R"))

id_set <- c("5_2018-02-05_1055", "139_2018-02-22_2317")
data_subset <- my_data %>% filter(PID_date_ep0 %in% id_set)

# TODO: We need a dictionary for each PID_date_ep0 that records the number of epochs.
print("Epochs in data subset:")
print(sort(data_subset$epoch))
print("Epochs to impute for each PID_date_ep0:")
print(setdiff(seq(min(data_subset$epoch), max(data_subset$epoch)), data_subset$epoch))
print("Epoch min and max:")
print(c(min(data_subset$epoch), max(data_subset$epoch)))


#TODO: Restructure this later in the style of testthat for porting to a full R package form.

# Test the detector to see if it finds the exact missing epochs of our subset.
if (!(check.impute.size(data_subset, id.name = "PID_date_ep0", t.name = "epoch",
			  allow.db = FALSE, N_LIMIT = 10000000))) print("No need to use a database file to impute.")

missing_epochs <- check.impute.perID(data_subset, id.name = "PID_date_ep0", t.name = "epoch")
print(missing_epochs)

full_set <- seq(min(data_subset$epoch), max(data_subset$epoch))

data_subset$Interpolated <- FALSE
# Assert that for each of the PID_date_ep0, the intersection is empty and the union is the full set
for (id in id_set) {
    stopifnot(intersect(missing_epochs[[id]],
			    data_subset[data_subset$PID_date_ep0 == id,"epoch"]) == c())
    stopifnot(sort(union(missing_epochs[[id]],
			    data_subset[data_subset$PID_date_ep0 == id,"epoch"])) == full_set)
    #TODO: Append empty imputed epoch

}

print("Missing epoch identification test passed. Proceeding to X-imputation.")


# Test the imputer to see if it imputes the X-values for all the relevant epochs. 
print(sprintf("Number of rows in data subset: %d", nrow(data_subset)))
data_subset_impute <- NULL
for (id in id_set) { #TODO: This particular functionality should go directly into the lin.interpolate function. i.e. loop over all id's in the function itself.
    # Just append to new dataframes.
    data_subset_impute_id <- lin.interpolate(data_subset, id, c(xnames_lin, c("Latitude", "Longitude")),
					  c(min(data_subset$epoch), max(data_subset$epoch)),
					  id_name = "PID_date_ep0", gen.interpolate.id = TRUE)

    data_subset_impute <- rbind(data_subset_impute, data_subset_impute_id)

}

nrow_lin_interp <- nrow(data_subset_impute)

print(sprintf("Number of rows in data subset after linearly interpolating variables %s: %d",
		  paste(c(xnames_lin, c("Latitude", "Longitude")) , collapse=", "),
		  nrow_lin_interp))

data_subset_impute[,setdiff(colnames(data_subset), colnames(data_subset_impute))] <- NA

data_subset_impute <- rbind(data_subset, data_subset_impute[data_subset_impute$Interpolated,])

stopifnot(nrow_lin_interp == nrow(data_subset_impute))

# gauss.2D.intepolate the below after linear interpolation is done.
data_subset_impute <- gauss.2D.interpolate(data_subset_impute, id_name = "PID_date_ep0",
                                 vars = xnames_spint,
                                 spatial.radius = 200)

nrow_sp_interp <- nrow(data_subset_impute)

print(sprintf("Number of rows in data subset after spatially interpolating variables %s: %d",
		  paste(xnames_spint, collapse=", "),
		  nrow_sp_interp))

stopifnot(nrow_lin_interp == nrow_sp_interp)

# Re-merge the imputed datasets with the rest of the covariates, i.e. PID_date_ep0, epoch, and identifying covariates.
data_subset_impute <- left_join(data_subset_impute, my_data_lookup, by="PID_date_ep0")


# impute the whole X_t

print("Beginning imputation of the whole X_{1:T}. Generating X_{1:T}^*. This will take a while...")
t0 <- Sys.time()

my_data_impute <- NULL
N_PID <- length(unique(my_data$PID_date_ep0))
print(sprintf("Number of total unique PID_date_ep0: %d", N_PID))
print(sprintf("Epoch span: [%d, %d]", min(my_data$epoch), max(my_data$epoch)))
print(sprintf("Total expected final rows: %d", (EPOCH_UB + 1) * N_PID))
for (id in unique(my_data$PID_date_ep0)) { #TODO: This particular functionality should go directly into the lin.interpolate function. i.e. loop over all id's in the function itself.
    # Just append to new dataframes.
    my_data_impute_id <- lin.interpolate(my_data, id, c(xnames_lin, c("Latitude", "Longitude")),
					  c(min(my_data$epoch), max(my_data$epoch)),
					  id_name = "PID_date_ep0", gen.interpolate.id = TRUE)

    my_data_impute <- rbind(my_data_impute, my_data_impute_id)

}

nrow_lin_interp <- nrow(my_data_impute)

print(sprintf("Number of rows in data subset after linearly interpolating variables %s: %d",
		  paste(c(xnames_lin, c("Latitude", "Longitude")) , collapse=", "),
		  nrow_lin_interp))

my_data_impute[,setdiff(colnames(my_data), colnames(my_data_impute))] <- NA

my_data$Interpolated <- FALSE
my_data_impute <- rbind(my_data, my_data_impute[my_data_impute$Interpolated,])

# gauss.2D.intepolate the below after linear interpolation is done.
my_data_impute <- gauss.2D.interpolate(my_data_impute, id_name = "PID_date_ep0",
                                 vars = xnames_spint,
                                 spatial.radius = 200)

nrow_sp_interp <- nrow(my_data_impute)

print(sprintf("Number of rows in data subset after spatially interpolating variables %s: %d",
		  paste(xnames_spint, collapse=", "),
		  nrow_sp_interp))

my_data_impute <- left_join(my_data_impute, my_data_lookup, by="PID_date_ep0")
my_data_impute <- my_data_impute %>% arrange(PID_date_ep0, epoch)

write.csv(my_data_impute, file.path(TOP_DIR, sprintf("data/dt_epoch_Ximpute_allparams_eplen%d_MAGge0_05_maxep%d_modact_1step0_PID.csv", t_EPOCH_LEN, EPOCH_UB)), row.names=FALSE)

print("Full imputation complete. Total runtime:")
print(Sys.time() - t0)

