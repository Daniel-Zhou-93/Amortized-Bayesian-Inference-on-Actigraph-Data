source("FF.R")
source("BS.R")

FFBS <- function(formula, data, a0, b0, discount.factor=NULL, tvar = "epoch", m0 = NULL, C0 = "I_p",
    	    Gt = "I_p", Wt = "I_p", Vt_type = "I_nt") {
    # Run FF and BS back-to-back.
    ff.out <- FF(formula, data, a0, b0, discount.factor=discount.factor, 
		      tvar = tvar, m0 = m0, C0 = C0,
    	              Gt = Gt, Wt = Wt, Vt_type = Vt_type)

    # Intermediate translation. (TODO: A hack. Get rid of this.)
    p <- ncol(ff.out$m)
    if (Gt == "I_p") Gt <- diag(p)
    if (Wt == "I_p") Wt <- diag(p)

    # NOTE: Smoothing just to get the coefficients.
    smooth.out <- smooth(list(Gt = Gt, Wt = Wt), ff.out$m, ff.out$C, ff.out$lRt,
			   discount.factor=discount.factor)

    return(smooth.out)
}
