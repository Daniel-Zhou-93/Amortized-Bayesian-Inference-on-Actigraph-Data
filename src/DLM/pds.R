library("matrixcalc")

check.pds <- function(C, tol = 10^-7) {
    if (norm(C - t(C), type="F") < tol) {
        C <- (C + t(C))/2
        if (!is.positive.definite(C)) {
            cat("Warning: Matrix is not positive definite. Listing eigenvalues:", eigen(C)$values, "\n")
        }
        return(C)
    } else {
        stop("Matrix symmetry is outside of tolerance: ",tol)
    }
}

