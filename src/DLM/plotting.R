library("ggplot2")
library("dplyr")
library("RColorBrewer")
#library("plot3D")

tmp <- getOption("ggplot2.continuous.color")
options(ggplot2.continuous.color = scale_color_distiller)

# encapsulate the smoothed interval generation into a function.
# Args:
#	- data: The dataframe of parameter estimates, with epochs as "t".
#	- param: The name of the parameter estimate to generate the smoothed intervals for.
#	- varparam: The variance of the parameter estimate.
#	- df: Degrees of freedom of the t-distribution. Should also have been calculated from the DLM. 

gen_smooth_intervals <- function(data, param, varparam, df) {
    #data[[paste0(param, "lo")]] <- data[[param]] - qt(0.975, df = df) * sqrt(data[[varparam]])
    #data[[paste0(param, "hi")]] <- data[[param]] + qt(0.975, df = df) * sqrt(data[[varparam]])
    data$paramlo <- data[[param]] - qt(0.975, df = df) * sqrt(data[[varparam]])
    data$paramhi <- data[[param]] + qt(0.975, df = df) * sqrt(data[[varparam]])

    # Generate smoothed values
    tempgam_lo <- loess(paramlo ~ t, data = data)
    tempgam_hi <- loess(paramhi ~ t, data = data)

    data[[paste0(param, "loesslo")]] <- predict(tempgam_lo, data)
    data[[paste0(param, "loesshi")]] <- predict(tempgam_hi, data)

    # rename column names to their proper names
    colnames(data)[colnames(data) == "paramlo"] <- paste(param, "lo", sep="")
    colnames(data)[colnames(data) == "paramhi"] <- paste(param, "hi", sep="")

    return(data)
}

# generate the smoothed parameter, plot the smoothed parameter, and output it.
plot_smoothed_params <- function(data, param, out_file_name, paramtrue=NULL) {
    pp <- ggplot(data = data, aes(x=t)) + geom_smooth(aes_string(y=param), se=FALSE, method="loess", color="red") +
	    geom_ribbon(aes_string(ymin=paste0(param, "loesslo"), ymax=paste0(param, "loesshi")), fill = "grey70", alpha=0.7) +
	    theme_bw()

    if (!is.null(paramtrue)) {
        pp <- pp + geom_smooth(aes_string(y=paramtrue), se=FALSE, method="loess", color="blue")
    }

    ggsave(plot=pp, filename=out_file_name)
}

# generates a data frame of each subject ID over all epochs that illustrates
#	which subject ID has a value at a select epoch. 'PID_date' is selected
#	as the default ID.
# Naturally, it is assumed that the data has said subject ID as a column.
#
# WARNING: that since the 'missingness' inherent in the Actigraph Dataset is
#	large that the output of exist.df can be at least an order of magnitude
#	larger when it is output.

gen.exist.df <- function(data, y.name, subj.id.name = "PID_date") {
	data$data_exists <- 1
	exist_df <- dt_epoch %>% select(all_of(c(subj.id.name, "epoch", "data_exists"))) %>%
			unique()

	min_epoch <- min(data$epoch)
	max_epoch <- max(data$epoch)
	
	all_subj <- sort(unique(exist_df[,subj.id.name]))
	all_epoch <- seq(min_epoch, max_epoch)
	
	all_subj_epoch <- data.frame(substitute_name = rep(all_subj, length(all_epoch)),
					epoch = rep(all_epoch, each=length(all_subj)))
	names(all_subj_epoch)[names(all_subj_epoch) == 'substitute_name'] <- subj.id.name

	exist_df <- left_join(all_subj_epoch,
				exist_df[,c(subj.id.name, "epoch", "data_exists")],
				by = c(subj.id.name, "epoch"))

	exist_df[is.na(exist_df$data_exists), "data_exists"] <- 0
	return(exist_df)
}

# It is assumed that exist_df_y has the subject ID and "epoch", and "data_exists"
#	as column names. It is recommended that exist_df_y be first generated
#	from gen.exist.df() and then joined with the data via subject ID and epoch
#	to acquire the y-value.
#	y.name is the y-variable that fuels the color. subj.id.name_display is the string that
#	gets printed to the y-axis.
#	Note that min_y and max_y are inputs to this function because a number much lower than min_y
#	is assumed to be used as a substitute variable for epochs and subject ID's
#	where no measured value exists.

plot.y.grid <- function(exist_df_y, subj.id.name, y.name, subj.id.name_display,
		       	min_y, max_y, palette="Oranges") {
	range_y <- max_y - min_y
	min_epoch <- min(exist_df_y$epoch)
	max_epoch <- max(exist_df_y$epoch)
	n.digits <- floor(log(max_epoch, base=10))
	x.break <- 10^n.digits
	x.max <- ceiling(max_epoch/x.break) * x.break

	y.plot <- ggplot(data = exist_df_y, aes(x = epoch, y = .data[[subj.id.name]])) +
		geom_tile(aes(color=.data[[y.name]])) +
		labs(x="epoch", y= y_name_display) +
		theme(axis.title.y= element_text(margin = margin(l=200)),
			axis.text.y = element_blank(),
			axis.ticks.y = element_blank(),
			legend.position="bottom") +
		scale_color_distiller(direction=1, palette = palette, limits=c(min_y, max_y)) +
		scale_x_continuous(limits = c(min_epoch, max_epoch), breaks = round(c(0, x.break, x.max),1))
	return(y.plot)
}


# refactors the results of smoothing or backwards sampling
#	to a pivot table so that the values of the beta_t
#	can be plotted using plot.betas.grid()
#	and plot.betas.sig.grid().
# The 'epoch' column must exist in the data frame beta_df. In addition, for the lower
#	and upper confidence intervals, the same column names in coefficients and
#	the lower and upper intervals suffixed with 'lo' and 'hi' respectively must
#	be present in beta_df.
#	For example, if 'Age' is one of the coefficients to be plotted, then
#	'Agelo' and 'Agehi' must be present as additional columns of beta_df.

gen.sig.table <- function(beta_df, coefficients) {
	coef_lo = paste(coefficients, 'lo', sep="")
	coef_hi = paste(coefficients, 'hi', sep="")
	#select_(.dots = c('epoch', coefficients)) %>%
	beta_pivot <- beta_df %>% select(all_of(c('epoch', coefficients)))
		pivot_longer(!epoch, names_to = 'coefficient', values_to = 'value')
	beta_pivot_L <- beta_df %>% select(all_of(c('epoch', coef_lo)))
		pivot_longer(!epoch, names_to = 'coef_lo', values_to = 'ci_lo')
	beta_pivot_R <- beta_df %>% select(all_of(c('epoch', coef_hi)))
		pivot_longer(!epoch, names_to = 'coef_hi', values_to = 'ci_hi')

	beta_pivot$coefficient <- factor(beta_pivot$coefficient, levels = coefficients)
	coef_names_df <- data.frame(coefficient = coefficients,
				    coef_lo = coef_lo,
				    coef_hi = coef_hi)

	beta_pivot_ci <- left_join(left_join(
				left_join(beta_pivot, coef_names_df, by = c("coefficient")),
					beta_pivot_L, by = c("epoch","coef_lo")),
					beta_pivot_R, by = c("epoch","coef_hi"))

	beta_pivot_ci$significant <- !((beta_pivot_ci$ci_lo < 0) & (beta_pivot_ci$ci_hi > 0))

	return(beta_pivot_ci)
}


# plots a colored grid of the values of beta_t vs epochs.
# coefficients are the list of coefficients in beta_t.
#	It is recommended they be provided in the order that you
#	want them in the plot.
# The function takes the pivot table generated by gen.sig.table as input and
#	outputs a binary plot explaining significance, but a simpler pivot table
#	with only the 'coefficient' and value column may be used instead.

plot.betas.grid <- function(beta_pivot_ci, coefficents, palette="Oranges") {
	out.plot <- ggplot(data = beta_pivot_ci, aes(x=epoch, y=coefficient)) +
		geom_tile(aes(color=value)) +
		labs(x = "epoch", y = "Coefficient") +
		theme(axis.title.y = element_text(margin=margin(l=200)),
		      axis.ticks.y = element_blank(),
		      legend.position="bottom") +
		scale_color_distiller(direction=1, palette=palette) +
		theme_classic()
	return(out.plot)
}

# plot a colored grid of the values of whether or not the estimates of beta_t are 
#	statistically significant. It is suggested that the same color scheme be
#	used for this binary map as in plot.betas.grid.
# The function takes the pivot table generated by gen.sig.table as input and
#	outputs a binary plot explaining significance.

plot.betas.sig.grid <- function(beta_pivot_ci, coefficients, palette="Oranges") {

	sig.plot <- ggplot(data = beta_pivot_ci, aes(x=epoch, y=coefficient)) +
		geom_tile(aes(color=as.numeric(significant))) +
		labs(x="epoch", y="Coefficient") +
		theme(axis.title.y = element_text(margin = margin(l=200)),
			axis.ticks.y = element_blank()) +
		scale_color_distiller(direction=1, palette=palette, guide="none") +
		theme_classic()
	return(sig.plot)
}

