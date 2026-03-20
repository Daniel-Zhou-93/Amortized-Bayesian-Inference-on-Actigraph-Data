#NOTE: The extract.ys and extract.Fs functions involve interpolation.
#      Since they see significant use in test scripts not to mention
#      the actigraph data's script, it makes sense to include them here.

#source("extract_data.R")

#TODO: relocate append_df() to a utils.R file.
# Appends successive dataframes with a conditional rbind
append_df <- function(df0, dft) {
    if (is.null(df0)) {
        return(dft)
    }
    # Default populate missing columns in dft with NA.
    dft[,setdiff(colnames(df0), colnames(dft))] <- NA
    return(rbind(df0, dft))
}

# convert latitude and longitude difference to m.
library("geosphere")
lat.long.2.dist <- function(lat1, long1, lat2, long2) {
	return(distm(c(long1, lat1), c(long2, lat2), fun = distHaversine))
}

# Checks interpolation feasibility. Outputs TRUE if database imputation usage is required; otherwise FALSE.
check.impute.size <- function(df, id.name = "PID_date_ep0", t.name = "epoch",
			      allow.db = FALSE, N_LIMIT = 1000000) {
    all_pid <- sort(unique(df[[id.name]]))
    min_time <- min(df[[t.name]])
    max_time <- max(df[[t.name]])

    n <- length(all_pid)
    proj.size <- n * (max_time - min_time + 1)
    
    # Check how many time steps need to be imputed for the dataframe df.
    print(sprintf("Number of rows of input dataset: %d", nrow(df)))
    print(sprintf("Projected number of rows of fully imputed dataset: %d", proj.size))

    # Check anticipated size.
    use.db <- FALSE
    if (proj.size > N_LIMIT) {
        if (!(allow.db)) {
            stop(sprintf("Anticipated total number of rows %d is greater than designated limit %d. Please adjust either the data frame to impute less time steps or adjust N_LIMIT to accommodate more rows", 
			proj.size, N_LIMIT))
	} else {
            use.db <- TRUE
	}
    } 
    
    return(use.db)
}


# check number of epochs to be imputed per ID.
check.impute.perID <- function(df, id.name = "PID_date_ep0", t.name = "epoch") {
    id_epoch_to_impute <- list()
    id_list <- unique(df[[id.name]])

    all_epochs <- seq(min(df[[t.name]]), max(df[[t.name]]))

    for (id in id_list) {
        # Get unique list of epochs to impute for each.
        id_epoch_to_impute[[id]] <- setdiff(all_epochs, df[df[[id.name]] == id, t.name])
    }

    return(id_epoch_to_impute)
}


# Generate the missingness matrix that denotes which (PID, epoch) pairs exists.

df.2.missing.mat <- function(df) {
	#NOTE: df needs the variables PID and epoch.
	all_pid <- sort(unique(df$PID))
	min_epoch <- min(df$epoch)
	max_epoch <- max(df$epoch)

	n <- length(all_pid)
	N.true <- max_epoch - min_epoch + 1

	missing.mat <- matrix(rep(0, n * N.true), nrow = n, ncol = N.true)

	for (i in seq(1,n)) {
		for (t in seq(min_epoch,max_epoch)) {
			# if (pid, t) pair is not present in df
			#     	mark missing.mat[pid, t] <- 1
			if (nrow(df[(df$PID == all_pid[i]) & (df$epoch == t),]) == 0) {
				missing.mat[i,(t - min_epoch + 1)] <- 1
			}

		}
	}
	return(missing.mat)
}


# Imputes missing data via linear interpolation for one variable and one epoch.
#
#	- epoch: the time index with the relevant value to interpolate.
#	- prev.epoch, next.epoch: the epochs immediately before and after the epoch in question
#	- prev.vals, next.vals: the values associated with prev.epoch and next.epoch respectively.

lin.interpolate.computeone <- function(epoch, prev.epoch, next.epoch, prev.vals, next.vals) {
    # Interpolate one set of values
	val.list <- NULL
	if (is.null(prev.epoch)) {
		val.list <- next.vals
	}
	if (is.null(next.epoch)) {
		val.list <- prev.vals
	}
	if (!is.null(prev.epoch) & !(is.null(next.epoch))) {
		# get the Lat and Long coordinates of existing epoch immediately before and after
		# if coordinates before and after, average the coordinates based on location.
		scale.factor <- (t - prev.epoch)/(next.epoch - prev.epoch)
		val.list <- prev.vals + (next.vals - prev.vals) * scale.factor  
	}
	return(val.list)
}


# Imputes missing data via linear interpolation.
#
# - df:	  The full dataframe to interpolate, but only for a specified subject (pid).
# - pid:  The person ID (i.e. subject ID) to interpolate. Each trajectory is subject-dependent.
# - vars: The list of variables to linearly interpolate.
# - epoch_span: The full span of epochs to interpolate. Requires only the min and max epochs
#		but the full set of epochs can be utilized. Defaults to the tuple of only the
#		minimum and maximum epoch values in df.
# - gen.interpolate.id: If an "Interpolate" column is needed, it will generate one.
#			Otherwise it will assume it exists and use it for interpolation.


#TODO: Add option for abstract t.name for all functions below.

#TODO: rename to lin.interpolate.1pid()? Since we're generating a linearly interpolated subset.

#TODO: how to generalize to abstract variable? (TODO: What did I mean by this comment years ago???)
lin.interpolate <- function(df, pid, vars,
			    epoch_span = c(min(df$epoch), max(df$epoch)),
			    id_name = "PID", gen.interpolate.id = FALSE) {
	# given a PID, we want to get the approximate
	#   Lat and Long coordinates by averaging the coordinates immediately
	#   before and after.
	df.pid <- df[df[[id_name]] == pid,c(id_name, "epoch", vars)] 
	if (gen.interpolate.id) df.pid$Interpolated <- FALSE

	epoch_list <- df.pid %>% select(epoch) %>% unique()
	epoch_list <- sort(epoch_list$epoch)
	min_epoch <- min(epoch_span)
	max_epoch <- max(epoch_span)

	# Note: the same expression holds whether gen.interpolate.id is true or not.
	df.pid.out <- df.pid %>% filter(Interpolated == FALSE)
	df.pid.out <- df.pid.out[,c(id_name, "epoch", "Interpolated", vars)]

	missing.epochs <- setdiff(seq(min_epoch, max_epoch), epoch_list)

	for (t in missing.epochs) {
		# linearly interpolate the geographic coordinates.
		# construct row and linearly interpolate latitude and longitude coordinates.
		if (gen.interpolate.id) {
			df.pid.t <- data.frame(my_pid = pid, epoch = t,
						Interpolated = TRUE)
			names(df.pid.t)[names(df.pid.t) == "my_pid"] <- id_name
		} else {
			df.pid.t <- df.pid %>% filter(epoch == t)
			df.pid.t$Interpolated <- TRUE
		}

		prev.epoch <- NULL
		next.epoch <- NULL
		if (length(epoch_list[epoch_list < t]) > 0) prev.epoch <- max(epoch_list[epoch_list < t])
		if (length(epoch_list[epoch_list > t]) > 0) next.epoch <- min(epoch_list[epoch_list > t])

		# if not, then set coordinates to previous or next.
		if (is.null(prev.epoch)) {
			df.pid.t[,vars] <- df.pid[df.pid$epoch == next.epoch,vars]
		}
		if (is.null(next.epoch)) {
			df.pid.t[vars] <- df.pid[df.pid$epoch == prev.epoch,vars]
		}
		if (!is.null(prev.epoch) & !(is.null(next.epoch))) {
			# get the Lat and Long coordinates of existing epoch immediately before and after
			# if coordinates before and after, average the coordinates based on location.
			scale.factor <- (t - prev.epoch)/(next.epoch - prev.epoch)
			df.pid.t[,vars] <- df.pid[df.pid$epoch == prev.epoch,vars] +
						(df.pid[df.pid$epoch == next.epoch,vars] - 
						 df.pid[df.pid$epoch == prev.epoch,vars]) * scale.factor  

		}

		# rbind the data to df.pid
		df.pid.out <- rbind(df.pid.out, df.pid.t)
	}
	return(df.pid.out[order(df.pid.out[,id_name]),])
}

# Interpolate the Latitude and Longitude coordinates in a dataframe linearly.
#
# - df:	  The full dataframe to interpolate, but only for a specified subject (pid).
# - pid:  The person ID (i.e. subject ID) to interpolate. Each trajectory is subject-dependent.

interpolate.lat.long <- function(df, PID) {
	return(lin.interpolate(df, PID, c("Latitude", "Longitude"),
			       gen.interpolate.id = TRUE))
}



# generate geographical cross-table of latitude-longitude pairs and their respective distances.
#	This will assume the Interpolated flag is generated and that Latitude and Longitude have been interpolated.

#NOTE: Do NOT make a database version of the same thing. Too many records. Unproductive.
#		Just compute naively on the spot, every time.
#TODO: How to handle cases where different people have the same location at some point in time?
#	Pick one.
gen.distance.crosstable <- function(df) {
	df.interpolated <- df %>% filter(Interpolated == TRUE) %>% 
		select(PID, epoch, Latitude, Longitude) %>% unique()
	df.uninterpolated <- df %>% filter(Interpolated == FALSE) %>%
		select(PID, epoch, Latitude, Longitude) %>% unique()

	distances.df <- NULL
	for (itp.rn in rownames(df.interpolated)) {
		itp.row <- df.interpolated[itp.rn,]

		#TODO: use one of R's apply functions to do this more elegantly.
		for (unitp.rn in rownames(df.uninterpolated)) {
			unitp.row <- df.uninterpolated[unitp.rn,]

			# compute distances between the two rows and store in distances.df
			# Note: (PID1, epoch1) come from the Interpolated data.
			#	(PID2, epoch2) come from the Uninterpolted data.
			distances.row <- data.frame(PID1 = itp.row$PID,
						    epoch1 = itp.row$epoch,
						    Latitude1 = itp.row$Latitude,
						    Longitude1 = itp.row$Longitude,
						    PID2 = unitp.row$PID,
						    epoch2 = unitp.row$epoch,
						    Latitude2 = unitp.row$Latitude,
						    Longitude2 = unitp.row$Longitude,
						    distance = lat.long.2.dist(itp.row$Latitude,
						    				itp.row$Longitude,
						    				unitp.row$Latitude,
						    				unitp.row$Longitude))
			distances.df <- append_df(distances.df, distances.row)
		}
	}
	return(distances.df)
}

# Get all locations and their ID's and epochs from the dataframe in a set radius around 
#	Latitude and Longitude. It is assumed that the rows in df have unique Latitude and Longitude
#	values.
get.locations.in.radius <- function(Latitude, Longitude, df, id_name, spatial.radius) {
        locations <- t(apply(df[,c("Latitude", "Longitude")], 1,
			   function(row) {
				row[["distance"]] = lat.long.2.dist(row[["Latitude"]], row[["Longitude"]],
									Latitude, Longitude);
			   return(row)}
			))
	locations <- as.data.frame(locations)

#	for (rn in rownames(df)) {
#		# compute distance from Latitude, Longitude
#		# if distance is less than spatial.radius, append to dataframe
#		#TODO: with PID, epoch, Latitude, Longitude, and distance
#		distance <- sqrt((df[rn, 'Latitude'] - Latitude)^2 + (df[rn, 'Longitude'] - Longitude)^2)
#		if (distance < spatial.radius) {
#			locations <- rbind(locations, 
#							data.frame(PID_date = df[rn, 'PID_date'],
#										epoch = df[rn, 'epoch'],
#										Latitude = df[rn, 'Latitude'],
#										Longitude = df[rn, 'Longitude'],
#										distance = distance))
#		}
#	}

	return(locations[locations$distance < spatial.radius,])
}


#TODO: Can I write gauss.2D.interpolate.computeone()? May not be a good idea, considering function calls can take time.


# interpolate geospatial-relevant variables.
#	This function assumes that the Lat and Long vars exist for all time points in-between;
#		the values which did not originally exist here are assumed to have been interpolated
#		by interpolate.lat.long. 
#	The Interpolated column must have been generated from interpolate.lat.long.
#  Inputs:
#	- df: The dataframe to interpolate. Contains an id_name column, the "epoch" column
#		denoting the time step, "Latitude" and "Longitude" to denote the geocoordinates,
#		"Interpolated" to determine whether the column has been interpolated,
#		and a list of variables	to interpolate with the Gaussian kernel.
#		Note from this description that df would already have been interpolated by lin.interpolate()
#		for each ID, in order to generate the imputed (Latitude, Longitude) coordinates.
#	- id_name: The name of the ID to use for interpolation. Defaults to "PID_date_ep0".
#	- vars: The names of the variables to interpolate geospatially. Defaults to c("Slope", "kDTP", "NDVI").
#	- spatial.radius: the radius to use Gaussian interpolation to account for data in m.

gauss.2D.interpolate <- function(df, id_name = "PID_date_ep0",
				 vars = c("Slope", "kDTP", "NDVI"),
				 spatial.radius = 200) {
	# get distinct set of points:
	df.geo <- df %>% select(all_of(c(id_name, "epoch", vars, "Latitude", "Longitude", "Interpolated"))) %>% 
			unique()
	df.geo.uninterpolated <- df.geo %>% filter(Interpolated == FALSE)
	df.geo.interpolated <- df.geo %>% filter(Interpolated == TRUE)

	# deep copy for final release
	df.geo.final <- data.frame(df.geo.uninterpolated)

	for (itp.rn in rownames(df.geo.interpolated)) {
		# TODO: Expand this to gauss.2D.interpolate.one()?
		itp.row <- df.geo.interpolated[itp.rn,]
		# get set of uninterpolated geo-coordinates of spatial.radius meters from this distance

		distances <- get.locations.in.radius(itp.row$Latitude, itp.row$Longitude, 
						     df, id_name, spatial.radius)

		df.local <- df.geo.uninterpolated %>% merge(distances)

		# skip if there is nothing to interpolate within this radius.
		if (nrow(df.local) == 0) next

		# Use Gaussian kernel to interpolate. Compute gaussian weight with the distance
		#  and compute the weighted average.
		sum.weighted.vars <- 0
		sum.weights <- 0

		df.local$weight <- exp(-df.local$distance^2/(2*spatial.radius^2))#/(sqrt(2*pi)*spatial.radius)
		sum.weighted.vars <- apply(sweep(df.local[,vars], 1, df.local$weight, `*`), 2, sum)
		sum.weights <- sum(df.local$weight)

#		for (i.lr in rownames(df.local)) {
#			local.row <- df.local[i.lr,]
#			# make the difference over one standard deviation instead of two? 
#			weight <- exp(-local.row["distance"]^2/(2 * spatial.radius))/(2*pi*spatial.radius) 
#			sum.weighted.var <- sum.weighted.var + weight * local.row[vars]
#			sum.weights <- sum.weights + weight
#		}
		itp.row[vars] <- sum.weighted.vars/sum.weights

		df.geo.final <- append_df(df.geo.final, itp.row)
		
	}
	return(df.geo.final)
}


# The original spatial interpolation with a Gaussian kernel (prior to developmental focus being concentrated on database implementations). 

gauss.2D.interpolate.v0 <- function(df, id_name = "PID_date_ep0",
				 vars = c("Slope", "kDTP", "NDVI"),
				 spatial.radius = 200, distances.table = NULL) {
	# get distinct set of points:
	df.geo <- df %>% select(all_of(c(id_name, "epoch", vars, "Latitude", "Longitude", "Interpolated"))) %>% 
			unique()
	df.geo.uninterpolated <- df.geo %>% filter(Interpolated == FALSE)
	df.geo.interpolated <- df.geo %>% filter(Interpolated == TRUE)

	# deep copy for final release
	df.geo.final <- data.frame(df.geo.uninterpolated)

	for (itp.rn in rownames(df.geo.interpolated)) {
		itp.row <- df.geo.interpolated[itp.rn,]
		# get set of uninterpolated geo-coordinates of spatial.radius meters from this distance

		#TODO: Forego the distances.table altogether and just compute the distances naively.
		#TODO: union on PID and epoch instead.
		distances <- distances.table %>% filter(PID1 == itp.row$PID,
							epoch1 == itp.row$epoch,
							distance <= spatial.radius) %>%
						select(PID2, epoch2, distance) %>%
						rename(PID = PID2, epoch = epoch2)
						       #Latitude = Latitude2, Longitude = Longitude2)

		df.local <- df.geo.uninterpolated %>% merge(distances)

		# skip if there is nothing to interpolate within this radius.
		if (nrow(df.local) == 0) next

		# Use Gaussian kernel to interpolate. Compute gaussian weight with the distance
		#  and compute the weighted average.
		sum.weighted.var <- 0
		sum.weights <- 0
		for (i.lr in rownames(df.local)) {
			local.row <- df.local[i.lr,]
			# make the difference over one standard deviation instead of two? 
			weight <- exp(-local.row["distance"]^2/(2 * spatial.radius^2))/(sqrt(2*pi)*spatial.radius) 
			sum.weighted.var <- sum.weighted.var + weight * local.row[vars]
			sum.weights <- sum.weights + weight
		}
		itp.row[vars] <- sum.weighted.var/sum.weights
		df.geo.final <- append_df(df.geo.final, itp.row)
		
	}
	return(df.geo.final)
}

#TODO: Full back-to-back imputation. Releases the imputed dataset as a full end product.
full.imputation <- function(df, lin_vars = c("Latitude", "Longitude"), sp_vars = c(),
			    lookup_vars = c("Age", "Sex"),
			    epoch_span = c(min(df$epoch), max(df$epoch)),
			    spatial.radius = 200,
			    id_name = "PID_date_ep0", gen.interpolate.id = FALSE) {

	# For each distinct id_name, run lin.interpolate().
	id_list <- unique(df[[id_name]])
	data_impute <- NULL
	for (id in id_list) {
		data_impute_id <- lin.interpolate(df, id, lin_vars,
                                          c(min(df$epoch), max(df$epoch)),
                                          id_name = id_name, gen.interpolate.id = gen.interpolate.id)

		data_impute <- rbind(data_impute, data_impute_id)
	}

	#TODO: Does the linear interpolation also extend to other variables? (In practice, we are unconcerned with anything other than Latitude and Longitude.)

	data_subset_impute[,setdiff(colnames(data_subset), colnames(data_subset_impute))] <- NA
	data_subset_impute <- rbind(data_subset, data_subset_impute[data_subset_impute$Interpolated,])

	# gauss.2D.intepolate the below after linear interpolation is done.
	if (length(sp_vars) > 0) {
		data_subset_impute <- gauss.2D.interpolate(data_subset_impute, id_name = id_name,
                	                 vars = sp_vars,
                        	         spatial.radius = spatial.radius)
	}

	# Check that the data_subset_impute has all the necessary columns. i.e. join up with the personal columns.
	data_lookup <- df[,c(id_name, lookup_vars)] %>% unique()
	stopifnot(nrow(data_lookup) == length(unique(df[[id_name]])))

	data_subset_impute <- left_join(data_subset_impute, data_lookup, by=id_name)

	return(data_subset_impute)
}


#TODO: Do in RStudio instead for testing purposes.
#	Test if the DTP is distance from the point of interest.
#	Check if DTP is continuous for each PID before we interpolate.



