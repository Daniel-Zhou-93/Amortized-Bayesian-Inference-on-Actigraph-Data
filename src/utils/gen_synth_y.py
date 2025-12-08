import numpy as np, pandas as pd

RNG = np.random.default_rng(123)

# Also include the new synth y.
def gen_synth_y(data, x_names, t_var = "epoch", 
                m0 = None, M0 = None,
                a0 = 3, b0 = 1,
                Gt = None, Wt = None,
                RNG = RNG):

    p = len(x_names) + 1

    if not (m0 is None):
        m0 = np.zeros(p)
    if not (M0 is None):
        M0 = np.diag(np.ones(p))
    if not (Gt is None):
        Gt = np.diag(np.ones(p))
    if not (Wt is None):
        Wt = np.diag(np.ones(p))

    t_min = min(data[t_var])
    t_max = max(data[t_var])

    # Generate beta_0 and beta_1:
    sigma2 = 1/RNG.gamma(a0, 1/b0)#1/b0)
    y_t = np.ones((data.shape[0],))
    beta_df = pd.DataFrame(np.ones((t_max - t_min + 2, p)))
    beta_df.loc[0,:] = RNG.multivariate_normal(m0, sigma2 * M0)

    N_0 = 0
    for t in range(t_min, t_max + 1):
        t_ix = t - t_min 

        X_t = data[data[t_var] == t][x_names].to_numpy()
        N_t = X_t.shape[0]

        # Generate beta_t.
        # NOTE: Optimized for W_t = I_p.
        beta_df.iloc[t_ix+1] = Gt @ beta_df.iloc[t_ix] + RNG.normal(0, np.sqrt(sigma2), size=p)

        # Generate y_t.
        # NOTE: Optimized for V_t = I_{N_t}.
        beta_t = beta_df.iloc[t_ix+1]
        y_t[N_0:(N_0+N_t)] = (X_t @ beta_t[1:p] + beta_t[0] + 
                             RNG.normal(0, np.sqrt(sigma2), size=N_t))

        N_0 = N_0 + N_t

    beta_df[t_var] = np.append(-1, np.arange(t_min, t_max + 1))

    return dict(y_t = y_t, beta_df = beta_df, sigma2 = sigma2)
