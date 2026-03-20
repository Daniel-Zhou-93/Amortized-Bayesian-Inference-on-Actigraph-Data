# NOTE: st_mat and St_mat should contain beta_1 to beta_T, not beta_0
predict_y <- function(st_mat, St_mat, aT, bT, data, xnames, tvar="t",
		      N_SAMPLE = 1000) {

    ypred <- data.frame(t=data[[tvar]], ypred_med=-1,
			ypred_lo = -1, ypred_hi = -1)

    tmin = min(data[[tvar]])
    tmax = max(data[[tvar]])

    # compute ypred
    ypred <- NULL
    for (t in seq(tmin, tmax)) {
	# If no data needs to be interpolated at this time point, continue.
        if (sum(data[[tvar]] == t) == 0) next

        Xt = as.matrix(data[data[[tvar]] == t, xnames], ncol=p-1)
	nt = nrow(Xt)
        # sample new betas for t given smoothed parameters and b_T, and a_T.
        s_t = st_mat[t + 1,] 
	S_t = matrix(St_mat[t + 1,], nrow=p, ncol=p)
       
	U_S_t = chol(S_t)
        sigma2_sample <- 1/rgamma(N_SAMPLE, aT, rate=bT)

        beta_t_sample <- s_t + t(sqrt(sigma2_sample) * matrix(rnorm(p*N_SAMPLE), nrow=N_SAMPLE, ncol=p) %*% U_S_t)
   
	y_t_sample <- t(Xt %*% beta_t_sample[2:p,]) + beta_t_sample[1,] + 
		      sqrt(sigma2_sample) * matrix(rnorm(nt*N_SAMPLE), nrow=N_SAMPLE, ncol=nt) #rt(nrow(Xt), df=2*aT)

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


# NOTE: predict_y_from_bf() does not take in N_SAMPLE, because the number of samples of betas are already predetermined.
predict_y_from_bf <- function(betas, logsigmas, data, xnames, tvar="t",
			      jump = 32, T_up = c()) {
#                              N_SAMPLE = 1000) {
    ypred <- data.frame(t=data[[tvar]], ypred_bf_med=-1,
			ypred_bf_lo = -1, ypred_bf_hi = -1)

    N_SAMPLE = nrow(betas)
    USE_T_up = length(T_up) > 0

    tmin = min(data[[tvar]])
    tmax = max(data[[tvar]])

    p = length(xnames) + 1
    # compute ypred
    ypred <- NULL
    for (t in seq(tmin, tmax)) {
	# If no data needs to be interpolated at this time point, continue.
        if (sum(data[[tvar]] == t) == 0) next

        Xt = as.matrix(data[data[[tvar]] == t, xnames], ncol=p-1)
	nt = nrow(Xt)
        # sample new betas for t given smoothed parameters and b_T, and a_T.

        # The below is now robust to T_up.
	if (USE_T_up) {
	    # getting index in T_up that is the least greater than or equal to t
            strata = min(seq(1, length(T_up))[T_up >= t])
	} else {
            strata = (t+1) %/% jump
	}

	# switch to the next batch of logsigmas once t clears the jump
	logsigma2_sample = logsigmas[((strata - 1)*N_SAMPLE + 1):((strata)*N_SAMPLE),]
      
        beta_t_sample = t(betas[,(t*p+1):((t+1)*p)])

	# Add noise here. It is directly relevant to the credible interval creation.
	y_t_sample <- t(Xt %*% beta_t_sample[2:p,]) + beta_t_sample[1,] + 
		      exp(logsigma2_sample/2) * matrix(rnorm(nt*N_SAMPLE), nrow=N_SAMPLE, ncol=nt)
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

