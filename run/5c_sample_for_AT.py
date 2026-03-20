import os
os.environ["KERAS_BACKEND"] = "torch"
import numpy as np
import pandas as pd
import keras
import bayesflow as bf
from bayesflow import ContinuousApproximator
from bayesflow.networks import CouplingFlow

TOP_DIR = ".."

RNG = np.random.default_rng(2025)

# NOTE: It is necessary to load the component networks in order to load the trained network.
#exec(open(os.path.join(TOP_DIR, 'src', 'multidense.py')).read())
exec(open(os.path.join(TOP_DIR, 'src', 'id_net.py')).read())

t_EPOCH_LEN = 20
EPOCH_UB = 60

N_PID = 92

ep_t = 5
it_ep = 1000
batch_size = 32

y_name_list = ["y"]

#TODO: Do sampling for only the non-Interpolated Actigraph Timesheet stuff.
# Load normalized data with its own synthetic y.
data = pd.read_csv(os.path.join(TOP_DIR, "data", 
		    "dt_epoch_Xyimpute_Xnorm_allparams_eplen%d_maxep%d_modact_1step0_PID.csv" % (t_EPOCH_LEN, EPOCH_UB)))
data = data[~(data["Interpolated"])]
data.sort_values(["epoch", "PID_date_ep0"], inplace=True)

x_names_pre_st = ["Age", "Altitude_km", "Slope", "kDTP", "NDVI", "BMI", "DistFromHome_km", "frac_day_0"]
x_names_keep = ["Sex"]
x_names = ["".join([xn, "st_t"]) for xn in x_names_pre_st] + x_names_keep
x_names_0 = x_names[:]
x_names.insert(0, "Intercept")

p = len(x_names)

t = 0
T = EPOCH_UB
#T_jump = 32
T_jump_2 = 5
#n_jump = int(np.ceil(T/T_jump))

#T_up = [min(T_jump * j, T) for j in range(1, n_jump + 1)]
T_up = [j for j in range(0, 40)] + [min(40 + T_jump_2 * j, T) for j in range(0, 5)]
print(T_up) #TODO: debug

CI_level = 0.95
N_POST_SAMPLES = 10000

simname = "bf2_actigraph_T60_REF"
out_dir_top = os.path.join(TOP_DIR, "output", "5_Xyimpute_T%d" % T)
if not os.path.isdir(out_dir_top):
    os.mkdir(out_dir_top)

# NOTE: X_t = None is just a placeholder to make it a named argument.
def predict_yt_seq(beta_logsigma2_t, X_t = None):
    beta_t = beta_logsigma2_t[0:p]
    logsigma2 = beta_logsigma2_t[p]
    yt = X_t @ beta_t[1:p] + beta_t[0] + RNG.normal(0, np.exp(logsigma2/2)) #+ RNG.normal(0, np.exp(logsigma2/2), size=Nt) #RNG.multivariate_normal(X_t @ beta_t[1:p] + beta_t[0], sigma2 * Vt)
    return yt


for y_name in y_name_list:
#    suffix = "%dPID_indep_online_sum%s_adapt_e%di%db%d_Xallst_%s" % (N_PID, sum_code, ep_t, it_ep, batch_size, y_name)
#    out_dir_top = suffix
#    if not os.path.isdir(out_dir_top):
#        os.mkdir(out_dir_top)

    # load the parameter samples at each time. Generate the median and credible intervals for each and store them in a data.frame().
    bf_quantiles = pd.DataFrame({"epoch": np.arange(0, T+1),
                                  "sigma2_med": 1.0*np.ones((T+1,)),
                                  "sigma2_lo": 1.0*np.ones((T+1,)),
                                  "sigma2_hi": 1.0*np.ones((T+1,))})
    
    y_quantiles = pd.DataFrame({"epoch": np.ones((data.shape[0],)),
                                "_".join([y_name, "med"]): -1.0,
                                "_".join([y_name, "lo"]): -1.0,
                                "_".join([y_name, "hi"]): -1.0})
    
    # Need beta_t for each x_name
    for xn in x_names:
        bf_quantiles["_".join([xn, "med"])] = np.ones((T+1,))
        bf_quantiles["_".join([xn, "lo"])] = np.ones((T+1,))
        bf_quantiles["_".join([xn, "hi"])] = np.ones((T+1,))
    
    beta_med_names = ["_".join([xn, "med"]) for xn in x_names]
    beta_lo_names = ["_".join([xn, "lo"]) for xn in x_names]
    beta_hi_names = ["_".join([xn, "hi"]) for xn in x_names]
  
    beta_draws_all = None
    logsigma2_draws_all = None

    # Read from each subsection and then acquire.
    Nt_agg = 0
    T0 = 0
    for T_J in T_up:
        if T0 == T_J:
            simdir = os.path.join(TOP_DIR, "output", simname, "%d" % T0)
        else:
            simdir = os.path.join(TOP_DIR, "output", simname, "%d_%d" % (T0, T_J))
        # Get y_t:
        y_t = data[(data["epoch"] >= T0) & (data["epoch"] <= T_J)][y_name].to_numpy()
        approximator = keras.saving.load_model(os.path.join(simdir, "model.keras"))
        approximator.load_weights(filepath=os.path.join(simdir, "bf.weights.h5"))

        # sample
        post_draws = approximator.sample(conditions={"y": np.expand_dims(y_t, axis=0)},
                                         num_samples=N_POST_SAMPLES)
        beta_draws = np.squeeze(post_draws["beta_t"])
        logsigma2_draws = np.squeeze(post_draws["logsigma2"])

        if (beta_draws_all is None):
            beta_draws_all = beta_draws
            logsigma2_draws_all = logsigma2_draws
        else:
            beta_draws_all = np.append(beta_draws_all, beta_draws, axis=1)
            logsigma2_draws_all = np.append(logsigma2_draws_all, logsigma2_draws)

        for t in range(T0, T_J+1):
        
            # load a trained bf model and feed in the synthetic y
            # If the model exists in the output directory, load it.
#            simdir = os.path.join(TOP_DIR, "output",
#                                       f"bf2_steplearn_indep_{N_PID}PID_online_sum{sum_code}_adapt_e{ep_t}i{it_ep}b{batch_size}", f"t{t}")
        #            f"bf2_steplearn_synthy2_{N_PID}PID_online_sum{sum_code}_adapt_e{ep_t}i{it_ep}b{batch_size}_Xallst", 
        
        #    # check the weights to see the extent that vanishing gradient has on this model.
        #    print(f"Weights at t = {t}:")
        #    print(approximator.get_weights())
            beta_draws_t = beta_draws[:,((t - T0)*p):((t - T0 + 1)*p)]

            bf_quantiles.loc[t, beta_med_names] = np.median(beta_draws_t, axis=0)
            bf_quantiles.loc[t, beta_lo_names] = np.quantile(beta_draws_t, (1 - CI_level)/2, axis=0)
            bf_quantiles.loc[t, beta_hi_names] = np.quantile(beta_draws_t, (1 + CI_level)/2, axis=0)
            bf_quantiles.loc[t, "sigma2_med"] = np.exp(np.median(logsigma2_draws))
            bf_quantiles.loc[t, "sigma2_lo"] = np.exp(np.quantile(logsigma2_draws, (1 - CI_level)/2))
            bf_quantiles.loc[t, "sigma2_hi"] = np.exp(np.quantile(logsigma2_draws, (1 + CI_level)/2))
        
            #TODO: Don't copy/paste the model code. Stash the DLM code somewhere else (other than utils?) and load it here instead.
            # Take the sampled beta_t and logsigma2 and throw them into the likelihood to generate a set of synthetic logMAGs. Then set quantiles for those as well.
            X_t = data[data["epoch"] == t][x_names_0].to_numpy()
            y_draws = np.squeeze(np.apply_along_axis(predict_yt_seq, 1,
                np.concatenate([beta_draws, np.expand_dims(logsigma2_draws, axis=1)], axis=1),
                                          X_t = X_t))
        
            y_quantiles.iloc[Nt_agg:(Nt_agg + X_t.shape[0]), 1] = np.median(y_draws, axis=0)
            y_quantiles.iloc[Nt_agg:(Nt_agg + X_t.shape[0]), 2] = np.quantile(y_draws, (1 - CI_level)/2, axis=0)
            y_quantiles.iloc[Nt_agg:(Nt_agg + X_t.shape[0]), 3] = np.quantile(y_draws, (1 + CI_level)/2, axis=0)
            y_quantiles.iloc[Nt_agg:(Nt_agg + X_t.shape[0]), 0] = t
            
            Nt_agg = Nt_agg + X_t.shape[0]
        
            print(f"Acquired quantiles at t = {t}.")
   
        T0 = T_J + 1

        beta_draws_df = pd.DataFrame(beta_draws_all)
        beta_draws_df.to_csv(os.path.join(out_dir_top, "beta_draws_%s_%dk.csv" % (y_name, int(N_POST_SAMPLES/1000))), index=False)
        logsigma2_draws_df = pd.DataFrame(logsigma2_draws_all)
        logsigma2_draws_df.to_csv(os.path.join(out_dir_top, "logsigma2_draws_%s_%dk.csv" % (y_name, int(N_POST_SAMPLES/1000))), index=False)
#        y_draws_df = pd.DataFrame(y_draws_all)
#        y_draws_df.to_csv(os.path.join(out_dir_top, "y_draws_%s_%dk.csv" % (y_name, int(N_POST_SAMPLES/1000))))
    
    # NOTE: This is only partially done until I get all of them in.
    y_quantiles.to_csv(os.path.join(out_dir_top, "%s_quantiles_%d.csv" % (y_name, int(CI_level * 100))), index=False)
    bf_quantiles.to_csv(os.path.join(out_dir_top, "bf_quantiles_%s_%d.csv" % (y_name, int(CI_level * 100))), index=False)
        
