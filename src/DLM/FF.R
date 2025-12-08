#TODO: debug. Find what's on the sys.frame
#this.dir <- dirname(sys.frame(1)$ofile)
#source(file.path(".","random.R"))
source(file.path(".","pds.R"))
#source(file.path(".","dlm_support.R"))
#TODO: fix this path issue to retrieve this path relative to this file's location

library("rlang")
# one time step for the forward filter. Get the forward filter parameters
#   gibbs.df determines whether to use the Gibbs sampler implementation for the time-varying
#     discount factor for the variance. If not, the variance will be assumed to be the same
#     scale variance across all time.
# returns: the results of one filtering step

FF.params.1step <- function(y, FF, GG, m, C, W, V, a, b, n){#, scale.random=TRUE) {
    R <- GG %*% C %*% t(GG) + W

    mstar <- GG %*% m
    Q <- FF %*% R %*% t(FF) + V
    rownames(Q) <- NULL
    colnames(Q) <- NULL
    f <- FF %*% mstar

    lQt <- chol(Q)
    lQinv_e <- backsolve(lQt, y - f, transpose=TRUE)
    anew <- a + n/2
    bnew <- b + 1/2 * norm(lQinv_e, "2")^2

    lQinvFFR <- backsolve(lQt, FF %*% R, transpose = TRUE)

    mnew <- mstar + t(lQinvFFR) %*% lQinv_e
    #	  R %*% t(FF) %*% Qinv_e
    Cnew <- R - crossprod(lQinvFFR)
    Cnew <- check.pds(Cnew)

    return(list(mstar = mstar, lRt = chol(R), lQt = lQt, f = f, a = anew, b = bnew,
    	    m = mnew, C = Cnew))
}

library("collections")

#TODO: add parameter to specify the outcome-identifying variables (what should I call this?) This will pre-sort the incoming data by that parameter or parameters, so that the data behaves nicely however it is permuted
#  FF that takes in a formula and a dataset and outputs a list with the
#	formula, dataset, and estimated coefficients
FF <- function(formula, data, a0, b0, tvar = "epoch", m0 = NULL, C0 = "I_p",
    	    Gt = "I_p", Wt = "I_p", Vt_type = "I_nt") {

    #TODO: do internal sorting here if the data indexer column is specified,
    #	otherwise do nothing.

    y.name <- f_lhs(formula)
    x.names <- f_rhs(formula)

    form_t <- update(formula, paste("~. +",tvar))
    mf_t <- stats::model.frame(form_t, data)
    mt_t <- attr(x = mf_t, which = "terms")
    
    # this gives us X
    #X <- as.data.frame(model.matrix(object = mt, data = mf))
    # we want x with the epoch for processing
    X_aug <- as.data.frame(model.matrix(object = mt_t, data = mf_t))
    
    # get y
    y <- model.response(mf_t, "numeric")
    
    #TODO: also want y's name here, but not strictly necessary for this case
    y_aug <- data.frame(y = model.response(mf_t, "numeric"),
                        epoch = X_aug[[tvar]])

    #TODO: add support for random effects. We can group them into Vt

    p <- ncol(X_aug) - 1
  
    # sort out the DLM-specific parameters
    # G_t and W_t here. If unspecified default to I(p)
    if (Gt == "I_p") Gt <- diag(p)
    if (Wt == "I_p") Wt <- diag(p)
    if (is.null(m0)) m0 <- rep(0,p)
    if (C0 == "I_p") C0 <- diag(p)
    
    # get all t's.
    t_list <- data %>% select(all_of(tvar)) %>% 
	               unique() %>%
		       arrange(get(tvar)) %>%
		       pull(get(tvar))

    # set an unambiguous prior t
    N <- length(t_list)
    n_t.list <- rep(0, N)
    
    m_list <- matrix(rep(0, (N+1) * p), nrow = N+1, ncol = p)
    C_list <- matrix(rep(0, (N+1) * p * p), nrow = N+1, ncol = p*p)
    a_list <- rep(0, N+1)
    b_list <- rep(0, N+1)
    a_list[1] <- a0
    b_list[1] <- b0
    
    lRt_list <- matrix(rep(0, N * p * p), nrow = N, ncol = p*p)
    lQt_list <- dict()
    
    m_list[1,] <- m0
    C_list[1,] <- c(C0)
    
    Vt <- NULL
    #y.ix.0 <- 0
    for (i in 1:N) {
        t <- t_list[i]
        
        #TODO: substitute "epoch" for tvar
        Xt <- as.matrix(X_aug %>% filter(epoch == t) %>% select(-all_of(tvar)))
        nt <- nrow(Xt)

        yt <- y_aug %>% filter(epoch == t) %>% select(-all_of(tvar))
        
        # select Vt here. If Vt is null, diagonal by default
        #TODO: Write another function to select a default Vt, e.g. Vt, but with some negative correlation between consecutive days of exercise, based on the string or object input. Use the autocorrelation function for such interfaces. We may need a separate list object to pass in the autocorrelation parameter.
        if (Vt_type == "I_nt") Vt <- diag(nt)
        
        Ct <- matrix(C_list[i,], p, p)

        FF.param.list <- FF.params.1step(yt, Xt,
                                         Gt, m_list[i,], Ct,
                                         Wt, Vt,
                                         a_list[i], b_list[i], nt)

        #TODO: m_list should have a data frame with the names of Xt as the heads for maximal clarity	
        m_list[i+1,] <- FF.param.list$m
        C_list[i+1,] <- c(FF.param.list$C)
        a_list[i+1] <- FF.param.list$a
        b_list[i+1] <- FF.param.list$b
        
        lRt_list[i,] <- c(FF.param.list$lRt)
        lQt_list$set(i, FF.param.list$lQt)
        
        #y.ix.0 <- y.ix.0 + nt
    }
    
    #TODO: return the function's call the same way lm() does.
    return(list(formula = formula,
		m = m_list, C = C_list, a = a_list, b = b_list,
                lRt = lRt_list, lQt = lQt_list, nt.list = n_t.list))

}


