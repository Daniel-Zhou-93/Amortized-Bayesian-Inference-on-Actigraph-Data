library(mvtnorm)
library(rlang)
library(collections)

# Generate synthetic data according to the DLM form.

gen_dlm_data <- function(formula, data, a0, b0, discount.factor=NULL,
			 y.name = "y", 
			 tvar = "epoch", m0 = NULL, C0 = "I_p",
                         Gt = "I_p", Wt = "I_p", Vt_type = "I_nt") {
    # translate the formula and data into X_t matrices.
    x.names <- deparse(unlist(f_rhs(formula)))

    form_t <- update(formula, paste("~. +",tvar))
    mf_t <- stats::model.frame(form_t, data)
    mt_t <- attr(x = mf_t, which = "terms")
    
    # this gives us X
    #X <- as.data.frame(model.matrix(object = mt, data = mf))
    # we want x with the epoch for processing
    X_aug <- as.data.frame(model.matrix(object = mt_t, data = mf_t))
    
    #TODO: add support for random effects. We can group them into Vt

    p <- ncol(X_aug) - 1
  
    # sort out the DLM-specific parameters
    # G_t and W_t here. If unspecified default to I(p)
    if (identical(Gt, "I_p")) Gt <- diag(p)
    if (identical(Wt, "I_p")) Wt <- diag(p)
    if (is.null(m0)) m0 <- rep(0,p)
    if (identical(C0, "I_p")) C0 <- diag(p)

    ep_min <- min(data[[tvar]])
    ep_max <- max(data[[tvar]])
    T = ep_max - ep_min + 1

    # initialize output
    #TODO: Rewrite x.names in a more elegant way.
    x.names <- trimws(unlist(strsplit(trimws(x.names), "\\+")))
    data.out <- data[,c(x.names, tvar)]
    data.out[[y.name]] <- -1

    sigma2 <- 1/rgamma(1, a0, scale=b0)

    beta_t <- matrix(rep(0, (T + 1) * p), nrow = T+1, ncol=p)
    beta_t[1,] <- rmvnorm(1, m0, sigma2 * C0)

    # Generate y_t according to the formula.
    for (t in seq(1, T)) {
        ep_t <- ep_min + t - 1

        # Evolve beta_t
        beta_t[t+1,] <- rmvnorm(1, Gt %*% beta_t[t,], sigma2 * Wt)

        # Filter X_t from X_aug.
        Xt <- as.matrix(X_aug[data.out[[tvar]] == ep_t, 1:p])

	# Evolve y_t.
	nt <- nrow(Xt)
	Vt <- diag(nt)

        data.out[data.out[[tvar]] == ep_t, y.name] <- Xt %*% beta_t[t+1,] + rnorm(nt, 0, sqrt(sigma2)) #t(rmvnorm(1, Xt %*% beta_t[t+1,], Vt))
    }


    # Return a list with the data frame [y_1:T, X_1:T, 1:T] and the data frame beta_0:T.
    return(list(y = data.out[[y.name]], X = data.out[,x.names], beta_t = beta_t))
}
