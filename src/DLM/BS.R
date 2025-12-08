#source("./random.R")
source(file.path(".","pds.R"))
source(file.path(".", "dlm_support.R"))

# a single step of the backwarde. This computes beta_t | beta_{t+1}, D_T.
#   from the forward filter case
BS.params.1step <- function(beta, m, G, C, lRt){
	hnew <- beta - G %*% m
	hnew <- backsolve(lRt, hnew, transpose = TRUE)
	hnew <- backsolve(lRt, hnew)
	hnew <- t(G) %*% hnew
	hnew <- C %*% hnew
	hnew <- m + hnew

	Hnew <- G %*% C
	Hnew <- backsolve(lRt, Hnew, transpose = TRUE)
	Hnew <- crossprod(Hnew)
	Hnew <- C - Hnew
	Hnew <- check.pds(Hnew)
	return(list(beta = beta, h = hnew, H = Hnew))
}

# TODO: add functions to compute BS variance etc. separate from other considerations?


# a single step of the backwards smoothing algorithm. The parameters are taken
#   from the forward filter case. This computes beta_t | D_T and its parameters.
#   beta_{t+1} | D_T is assumed to be normal with mean s and covariance matrix S.
smooth.1step <- function(s, S, m, G, C, lRt){
	snew <- s - G %*% m
	snew <- backsolve(lRt, snew, transpose = TRUE)
	snew <- backsolve(lRt, snew)
	snew <- t(G) %*% snew
	snew <- C %*% snew
	snew <- m + snew

	Snew <- t(lRt) %*% lRt
	Snew <- Snew - S
#	RinvGC <- chol2inv(lRt) %*% G %*% C
	RinvGC <- G %*% C
	RinvGC <- backsolve(lRt, RinvGC, transpose=TRUE)
	RinvGC <- backsolve(lRt, RinvGC)

	Snew <- Snew %*% RinvGC
	Snew <- t(RinvGC) %*% Snew
	Snew<- C - Snew

	Snew <- check.pds(Snew)
	return(list(s = snew, S = Snew))
}

# the full backwards sampling algorithm for smoothing the parameters beta.
#   To get the nonrandom constant variance case,set sigma2.T = 1, or
#   alternatively, set scale.random = FALSE.
# returns: the full list of backwards-sampled beta

BS <- function(dlm.mod, m_list, C_list, lRt_list, sigma2.T, scale.random = TRUE){
	N <- nrow(m_list) - 1
	p <- ncol(m_list)

	if (!scale.random) {
		sigma2.T = 1
	}

	beta_bs_list <- matrix(rep(0, (N + 1) * p), nrow = N+1, ncol = p)
	C.T <- matrix(C_list[N+1,], p, p)
	if (scale.random) {
		beta_bs_list[N+1,] <- rmvnorm(1, m_list[N+1,], sigma2.T * C.T)
	} else {
		beta_bs_list[N+1,] <- rmvnorm(1, m_list[N+1,], C.T)
	}
	h_list <- matrix(rep(0, (N+1) * p), nrow = N+1, ncol = p)
	H_list <- matrix(rep(0, (N+1) * p * p), nrow = N+1, ncol = p * p)
	h_list[N+1,] <- m_list[N+1,]
	H_list[N+1,] <- C_list[N+1,]

	for (i in N:1){
		m <- m_list[i,]  #NOTE: m and C go from 0 to N.
		C <- matrix(C_list[i,],p,p) 
		lRt <- matrix(lRt_list[i,],p,p) # R and G go from 1 to N.
			
		time.param.list <- get.time.varying.params(dlm.mod, i)
#		mstar <- time.param.list$GG %*% m_list[i,] 
#		H <- matrix(H_list[i+1,],p,p)
#	       	bs.results.1step <- BS.1step(h_list[i+1,], S, m_list[i,], time.param.list$GG,
#					     C, lRt, sigma2.T)
		bs.results.1step <- BS.params.1step(beta_bs_list[i+1,], m, time.param.list$GG, C, lRt)
		beta_bs_list[i,] <- rmvnorm(1, bs.results.1step$h, sigma2.T * bs.results.1step$H)
		h_list[i,] <- bs.results.1step$h
		H_list[i,] <- bs.results.1step$H
	}

	return(list(beta = beta_bs_list, h = h_list, H = H_list))
}

# get the smoothing coefficients s_t and S_t.

smooth <- function(dlm.mod, m_list, C_list, lRt_list){
	N <- nrow(m_list) - 1
	p <- ncol(m_list)

	beta_s_list <- matrix(rep(0, (N + 1) * p), nrow = N+1, ncol = p)
	C.T <- matrix(C_list[N+1,], p, p)
	s_list <- matrix(rep(0, (N+1) * p), nrow = N+1, ncol = p)
	S_list <- matrix(rep(0, (N+1) * p * p), nrow = N+1, ncol = p * p)
	s_list[N+1,] <- m_list[N+1,]
	S_list[N+1,] <- C_list[N+1,]

	for (i in N:1){
		m <- m_list[i,]  #NOTE: m and C go from 0 to N.
		C <- matrix(C_list[i,],p,p) 
		lRt <- matrix(lRt_list[i,],p,p) # R and G go from 1 to N.
			
		time.param.list <- get.time.varying.params(dlm.mod, i)
#		mstar <- time.param.list$GG %*% m_list[i,] 
#		H <- matrix(S_list[i+1,],p,p)
#	       	bs.results.1step <- BS.1step(s_list[i+1,], S, m_list[i,], time.param.list$GG,
#					     C, lRt, sigma2.T)
		sS.t <- smooth.1step(s_list[i+1,], matrix(S_list[i+1,],nrow=p,ncol=p), m, time.param.list$GG, C, lRt)
		s_list[i,] <- sS.t$s
		S_list[i,] <- sS.t$S
	}

	return(list(s = s_list, S = S_list))
}


