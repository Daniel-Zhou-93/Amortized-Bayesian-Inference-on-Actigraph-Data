# plot the missingness with regards to subject and date-epoch
library("ggplot2")
library("dplyr")

tmp <- getOption("ggplot2.continuous.color")
options(ggplot2.continuous.color = scale_color_distiller)

library("RColorBrewer")

TOP_DIR <- ".."
OUT_DIR <- file.path(TOP_DIR, "plots")#, "1_actigraph_existence")
if (!dir.exists(OUT_DIR)) {
    dir.create(OUT_DIR)
}

subj.id.name <- "PID_date"

#y.name <- "logMAG"
y.name <- "MAG"

# existence data frame to plot
gen_exist_plot <- function(exist_df, subj.id.name, y.name, xmin, xmax, y.title, spacing=60) {
    order.magnitude <- floor(log10(xmax))
    breaks = round(seq(0,xmax, spacing),1)

    scale_lim0 <- 0
    scale_lim1 <- 3
    if (y.name == "logMAG") {
	scale_lim0 <- -5
    	scale_lim1 <- 1.5
    }

    exist.plot <- ggplot(data = exist_df, aes(x = epoch, y = .data[[subj.id.name]])) +
        geom_tile(aes(fill=.data[[y.name]])) +
    #  scale_color_gradient(low = "white", high = "black", name = "Epoch Data Existence") +
        #scale_fill_gradient(high = "red", low = "white", name = "Epoch Data Existence") +
        labs(#title = "The existence of data for each subject, date, and epoch",
             x = "t",
             y = y.title) +
        theme(axis.title.y = element_text(margin = margin(l=200)),
              axis.text.y = element_blank(),
              axis.ticks.y = element_blank(),
	      panel.grid.major = element_blank(),
	      panel.grid.minor = element_blank(),
	      plot.background = element_blank(),
              legend.position="bottom") +
        scale_fill_distiller(direction=1, palette="Oranges", limits=c(scale_lim0, scale_lim1)) +
        scale_x_continuous(limits = c(xmin - 1.0, xmax + 1.0), breaks = breaks)
    return(exist.plot)
}


# plot the missingness with respect to absolute epoch
produce.all.times <- TRUE
if (produce.all.times) {
    load(file.path(TOP_DIR, "data/dt_epoch.Rdata"))
    dt_epoch$logMAG <- log(dt_epoch$MAG)
    dt_epoch <- dt_epoch %>% select(c("PID", "date", "epoch", y.name)) %>%
    	                 group_by(PID, date, epoch) %>%
    			 summarize(across(all_of(c(y.name)), mean)) %>%
    			 ungroup()
    
    #library("lubridate")
    dt_epoch$PID_date <- paste(dt_epoch$PID, dt_epoch$date, sep="_")
    dt_epoch$data_exists <- 1
    exist_df <- dt_epoch %>% select(c("PID", "date", "epoch", y.name, "data_exists")) %>% 
        unique()
    
    ## epoch_df is used for the purposes of printing out recording by date, but it hasn't come to fruition, unfortunately.
    #epoch_df <- dt_epoch %>% select(epoch, hms) %>%
    #    group_by(epoch) %>%
    #    summarize(hms = mean(hms)) %>%
    #    ungroup()
    #
    #epoch_df$hms <- seconds_to_period(epoch_df$hms)
    
    #dt_epoch_uniques <- dt_epoch %>% select(PID, date, epoch) %>% unique()
    exist_df$PID_date <- paste(exist_df$PID, exist_df$date, sep="_")
    
    min_epoch <- min(dt_epoch$epoch)
    max_epoch <- max(dt_epoch$epoch)
    all_epoch <- seq(min_epoch, max_epoch)
    
#    all_PID <- sort(unique(exist_df$PID))
#    all_date <- sort(unique(exist_df$date))
    all_PID_date <- sort(unique(exist_df$PID_date))
    
    #all_PID_date_epoch <- expand.grid(all_PID, all_date, all_epoch)
    all_PID_date_epoch <- expand.grid(all_PID_date, all_epoch)
    #colnames(all_PID_date_epoch) <- c("PID", "date", "epoch")
    colnames(all_PID_date_epoch) <- c("PID_date", "epoch")
    
    #cat("nrow before:", nrow(all_PID_date_epoch), "\n")
    
    exist_df <- left_join(all_PID_date_epoch,
                            exist_df)#,
                            #by = c("PID", "date", "epoch"))
    
    exist_df[is.na(exist_df$data_exists),"data_exists"] <- 0

    # placeholder value for coloring purposes
    exist_df[is.na(exist_df$data_exists),y.name] <- -20
    #exist_df$data_exists <- factor(exist_df$data_exists, levels = c(0, 1))

    print(sprintf("Proportion of epochs where data exists: %.3f", sum(exist_df$data_exists)/nrow(exist_df)))
    
    # set to zero what doesn't exist
    # plotting begins here
    y.title <- "Subject-date"
    exist.plot <- gen_exist_plot(exist_df, subj.id.name, y.name, min_epoch, max_epoch, y.title, 1000)
    ggsave(plot=exist.plot, filename=file.path(OUT_DIR, "1a_data_exists_alltime.png"))
}

#TODO: Now do the same for relative epoch
#TODO: read in the dataset with the relative epoch
#dt_epoch <- read.csv(file.path(TOP_DIR, "data/allparam_subsets/dt_epoch_allparams_eplen20_MAGge0_05_maxep60_modact_1step0_PID.csv"))
dt_epoch <- read.csv(file.path(TOP_DIR, "data/dt_epoch_allparams_eplen20_gap9_MAGge0_05_maxep60.csv"))
	#read.csv(file.path(TOP_DIR, "data/dt_maxep90_test.csv"))
	#read.csv("../../data/dt_epoch_test_maxep180.csv")

#dt_epoch$PID_date <- paste(dt_epoch$PID, dt_epoch$date, sep="_")
#dt_epoch$PID_date_ep0 <- paste(dt_epoch$PID, dt_epoch$date, dt_epoch$epoch_0, sep="_")
dt_epoch$data_exists <- 1

min_epoch <- min(dt_epoch$epoch)
max_epoch <- max(dt_epoch$epoch)
all_epoch <- seq(min_epoch, max_epoch)

dt_epoch$logMAG <- log(dt_epoch$MAG)

exist_df <- dt_epoch %>% select(c("PID_date_ep0", "PID", "date", "epoch_0", "epoch", y.name, "data_exists")) %>% 
    unique()

if (FALSE) {
    # get all subjects and the dates they exercised
    all_PID_date_ep0 <- sort(unique(dt_epoch$PID_date_ep0))
    
    all_PID_date_ep0_epoch <- expand.grid(all_PID_date_ep0, all_epoch)
    colnames(all_PID_date_ep0_epoch) <- c("PID_date_ep0", "epoch")
    
    dt_epoch$logMAG <- log(dt_epoch$MAG)
    
    subj.id.name <- "PID_date_ep0"
    y.title <- "Subject-date-starting epoch"
    
    #TODO: debug print check. I don't trust the join.
    cat("nrow before:", nrow(all_PID_date_ep0_epoch), "\n")
    
    exist_df <- left_join(all_PID_date_ep0_epoch,
                            exist_df[,c("PID_date_ep0", "PID", "date", "epoch", y.name, "data_exists")],
                            by = c("PID_date_ep0", "epoch"))
    
    cat("nrow after:", nrow(exist_df), "\n")
    
    # set to zero what doesn't exist
    exist_df[is.na(exist_df$data_exists),"data_exists"] <- 0
    exist_df[exist_df$data_exists == 0, y.name] <- -10
    # placeholder value for coloring purposes
    #exist_df$data_exists <- factor(exist_df$data_exists, levels = c(0, 1))
    
#    exist.plot <- gen_exist_plot(exist_df, subj.id.name, y.name, min_epoch, max_epoch, y.title)
#    ggsave(plot=exist.plot, filename=file.path(TOP_DIR, sprintf("plots/1b_data_exists_relep%d_PID_date_ep0.png", 60)))
    # change this proportion evaluation to only over PID_date's where the data_exists, i.e. summarize(data_exists = max(data_exists)).
    
    print(sprintf("Proportion of epochs where data exists: %.3f", sum(exist_df$data_exists)/nrow(exist_df)))
}

#exist_df$data_exists <- as.numeric(exist_df$data_exists) - 1
#exist_df[exist_df$data_exists == 0, "MAG"] <- NA

# we need to get all PID_date and epochs and get the average MAG. Do-over in this case

subj.id.name <- "PID_date"

dt_epoch$PID_date <- paste(dt_epoch$PID, dt_epoch$date, sep="_")
exist_df <- dt_epoch %>% select(c("PID", "date", "epoch", y.name, "data_exists")) %>% 
        unique()
    
#dt_epoch_uniques <- dt_epoch %>% select(PID, date, epoch) %>% unique()
exist_df$PID_date <- paste(exist_df$PID, exist_df$date, sep="_")

all_PID_date <- sort(unique(exist_df$PID_date))

all_PID_date_epoch <- expand.grid(all_PID_date, all_epoch)
colnames(all_PID_date_epoch) <- c("PID_date", "epoch")

#cat("nrow before:", nrow(all_PID_date_epoch), "\n")

exist_df <- left_join(all_PID_date_epoch,
                        exist_df)#,
                        #by = c("PID", "date", "epoch"))

exist_df[is.na(exist_df$data_exists),"data_exists"] <- 0

# placeholder value for coloring purposes
exist_df[exist_df$data_exists == 0, y.name] <- -20

#TODO: 

#exist_df <- exist_df %>% group_by(PID, date, epoch) %>%
#	                 summarize(MAG = max(MAG, na.rm=TRUE),
#			           data_exists = max(data_exists)) %>%
#                         ungroup()

#exist_df$PID_date <- paste(exist_df$PID, exist_df$date, sep="_")
subj.id.name <- "PID_date"
y.title <- "Subject-date"
exist.plot <- gen_exist_plot(exist_df, subj.id.name, y.name, min_epoch, max_epoch, y.title)
ggsave(plot=exist.plot, filename=file.path(OUT_DIR, "1b_data_exists_relep.png"))
print(sprintf("Proportion of epochs where data exists for each (subject, date) pair: %.3f", sum(exist_df$data_exists)/nrow(exist_df)))

# plot proportion of data existing over epoch as a lineplot? Never mind. Done as a barplot.

