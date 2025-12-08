import os
os.environ["KERAS_BACKEND"] = "torch"
#os.environ["KERAS_BACKEND"] = "tensorflow"
# bayesflow breaks if you don't import numpy.typing.
import numpy.typing

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import json

import keras
import bayesflow as bf
#from bayesflow.utils.serialization import serializable

TOP_DIR = ".."

#from .src import ContinuousApproximatorDFZ
exec(open(os.path.join(TOP_DIR, "src", "compound_net.py")).read())
exec(open(os.path.join(TOP_DIR, "src", "multidense.py")).read())
exec(open(os.path.join(TOP_DIR, "src", "utils", "sample_approximator.py")).read())
exec(open(os.path.join(TOP_DIR, "src", "utils", "standardize.py")).read())
exec(open(os.path.join(TOP_DIR, "src", "utils", "adapt_layers.py")).read())

# Set other initial parameters
i_names = ["epoch", "PID_date_ep0", "PID"]
y_name_list = ["y"]#, "logMAG", "logVO2"]#["logVO2"]
x_names_pre_st = ["Age", "Altitude_km", "Slope", "kDTP", "NDVI", "BMI", "DistFromHome_km", "frac_day_0"]
x_names_keep = ["Sex"]
x_names = ["".join([xn, "st_t"]) for xn in x_names_pre_st] + x_names_keep

## x_names where the range is so small as to be bad. Generate new columns that multiply these guys by 0
#x_bad = ["Altitude_km", "NDVI", "frac_day_0"]
## x_good is just x_names w/o x_bad
#x_good = ["Slope", "kDTP", "BMI", "Sex", "DistFromHome_km"]

p = len(x_names) + 1

# NOTE: WARNING: as with running most machine learning models, especially generative models such as this one, it requires a long time to run. This script is not as bad, and should take around 20 minutes assuming you are running nothing else.
# Set training parameters
ep_t = 5#20 # Slightly longer to see if we learn sigma properly within a few epochs as we did for the sequential.
it_ep = 1000#128
batch_size = 32#128#512#256 #1024

#NOTE: Derive all randomizers from RNG for reproducibility.
RNG = np.random.default_rng(2025)
#NOTE: Setting a seed unfortunately does nothing to reproduce samples for the trained model.
#np.random.seed(3025)

# avoid scientific notation for outputs
np.set_printoptions(suppress=True)

# Intro regression case

# Read in the data
t_EPOCH_LEN = 20
EPOCH_UB = int(20 * 60 / t_EPOCH_LEN)

# read in data/dt_maxep180.csv as a data frame
#data = pd.read_csv("data/dt_maxep180.csv")
#data = pd.read_csv(os.path.join(TOP_DIR, "data/dt_maxep%d_wsynthy.csv") % EPOCH_UB)
#data = pd.read_csv(os.path.join(TOP_DIR, "data/dt_epoch_allparams_eplen%d_MAGge0_05_maxep%d.csv" % (t_EPOCH_LEN, EPOCH_UB)))
# NOTE: We need allparam_subsets_PS here because PowerShell doesn't read Linux symbolic links
data = pd.read_csv(os.path.join(TOP_DIR, 
    "data", "dt_eplen%d_maxep%d_1step0_Xallst_frompy.csv" % (t_EPOCH_LEN, EPOCH_UB)))

#PID_subset = data["PID"].unique()
N_PID = 92#len(PID_subset)

#for xb in x_bad:
#    data["".join([xb, "x10"])] = data[xb] * 10
#NOTE: Regrettably, dividing all the good x's by 10 (and Age by another 10) did not help matters.
#for xg in x_good:
#    data["".join([xg, "d10"])] = data[xg] / 10
#data["Aged100"] = data["Age"] / 100

#x_good_sc = ["%sd10" % xg for xg in x_good if (xg != "Age")]
#x_good_sc.append("Aged100")

# Custom divide Age by 10 to get it in roughly the same scale as the others.
#data["Aged10"] = data["Age"] / 10

#x_fix = ["%sx10" % xb for xb in x_bad] + ["Aged10"]
#x_names = x_good + x_fix
#x_names = x_good_sc + x_bad

m0 = np.zeros((p,))
M0_diag = np.ones((p,))
M0 = np.diag(M0_diag)
Gt = np.diag(np.ones(p,))
Wt = np.diag(np.ones(p,))
a0 = 3
b0 = 1

N_POST_SAMPLES = 10000

# Segment the time points to run this.
T_max = 0#EPOCH_UB
data = data[data["epoch"] <= T_max]
jumpT = 32
n_jump = int(np.ceil(T_max/jumpT))
# NOTE: Tseg denotes temporal upper limits
Tseg = [0]

hidden_dim = 64
# NOTE: A placeholder to run the thing. Update with a more suitable name later.
summary_dim = 32
sumnet_code = "%dd%dd" % (hidden_dim, summary_dim)
simname = "bf2_NG_T0_REF"
#simname = f"bf2_actigraph_indep_sum{sumnet_code}_CF4L128d_e{ep_t}i{it_ep}b{batch_size}_T{T_max}"
#simname = f"bf2_actigraph_sum{sumnet_code}_e{ep_t}i{it_ep}b{batch_size}_jump{jumpT}_T{T_max}"

# Output directory management
if not os.path.isdir(os.path.join(TOP_DIR, "output")):
    os.mkdir(os.path.join(TOP_DIR, "output"))
if not os.path.isdir(os.path.join(TOP_DIR, "output", simname)):
    os.mkdir(os.path.join(TOP_DIR, "output", simname))
#if not os.path.isdir(os.path.join(TOP_DIR, "plots")):
#    os.mkdir(os.path.join(TOP_DIR, "plots"))
#if not os.path.isdir(os.path.join(TOP_DIR, "plots", simname)):
#    os.mkdir(os.path.join(TOP_DIR, "plots", simname))
   
# This adapter is an object built from scratch, but other default adapters exist in Bayesflow 2.0.
adapter = (
    bf.Adapter()
    .concatenate(["beta_t", "logsigma2"], into="inference_variables") #TODO: May have to extend an additional dimension. See Adapter functions and classes for the best way to do this.
    .rename("y", "summary_variables")
)

# Do the below in segments of T. i.e. minT, maxT.
T0 = 0
for T in Tseg:
    ix_sam = 0
    #T_max = 32#EPOCH_UB
    #T = min(max(data["epoch"]), T_max)

    # generate priors for bayesflow
    # NOTE: t ranges from 0 to max(epoch).
    data_seg = data[(data["epoch"] >= T0) & (data["epoch"] <= T)][x_names + ["epoch"] + y_name_list]
    
    def likelihood(beta_t, logsigma2):
    #    y = RNG.multivariate_normal(beta[0] + X @ beta[1:p], sigma * sigma * np.identity(X.shape[0]))
        #NOTE: Multiplying intercept by 10 stabilizes and eases learning rates for intercept as well.
    #    y = beta[0] + X @ beta[1:p] + RNG.normal(0, np.exp(logsigma2/2), size=X.shape[0]) # Faster generation?
        y = np.ones((data_seg.shape[0]))
    
        N_0 = 0
        for t in range(T0, T+1):
            X_t = data_seg[data_seg["epoch"] == t][x_names]
            N_t = X_t.shape[0]
            y[N_0:(N_0 + N_t)] = X_t @ beta_t[((t-T0)*p+1):((t-T0+1)*p)] + beta_t[(t-T0)*p] + RNG.normal(0, np.exp(logsigma2/2), size=N_t)
            N_0 = N_0 + N_t
        
    #    y = np.random.normal(beta[0] + beta[1] * x, sigma, size=N)
        return dict(y=y)#, x=x)
    
#    data_draws = likelihood(beta_t = np.arange((T+1)*p), logsigma2=0)#sigma = 1)#, N = N)
#    #print(data_draws["yX"].shape)
#    #print(data_draws["x"].shape)
#    print(data_draws["y"].shape)
#    print(data_draws["y"])
   
    def prior():
        # Update the logsigma2 parameters with synthetic y updates. The simulation relies explicitly on the FF to facilitate good prior for numerical stability.
        sumN_t = np.sum(data["epoch"] < T0)
        a_T0 = a0 + sumN_t/2
        b_T0 = b0 + sumN_t # Adding the expected value of the T - T0 + 1 chi-square variates from the quadratic form of b_t.

        logsigma2 = -np.log(RNG.gamma(a_T0, scale=1.0/b_T0))
        #beta_tm1 = RNG.multivariate_normal(m0, np.exp(logsigma2) * M0)
        beta_tm1 = m0 + RNG.normal(0, np.exp(logsigma2/2) * np.sqrt(M0_diag + T0), size=p)
        # beta: regression coefficients (intercept, slope)
    #    beta = np.random.normal([2, 0], [3, 1])
        # sigma: resiual standard deviation
    #    sigma2 = 1/RNG.gamma(a0, 1/b0)
#        logsigma2 = -np.log(RNG.gamma(a0, 1/b0))
        beta_t = np.zeros(((T - T0 + 1)*p,))
        beta_t[0:p] = Gt @ beta_tm1 + RNG.normal(0, np.exp(logsigma2/2), size=p)
        for t in range(1,T-T0+1):
            beta_t[(t*p):((t+1)*p)] = (Gt @ beta_t[((t-1)*p):(t*p)] + 
                                       RNG.normal(0, np.exp(logsigma2/2), size=p))
    
    #    beta = RNG.normal(0, np.exp(logsigma2/2), size=p)
        # a fix for learnability without messing with the intercept model term?
    
        return dict(beta_t=beta_t, logsigma2=logsigma2)#sigma=sigma)


    prior_draws = prior()
#    print(prior_draws["beta_t"].shape)
#    print(prior_draws["beta_t"])
    
    # Build wrapper function.
    simulator = bf.simulators.make_simulator([prior, likelihood])#, meta_fn=meta)
    
    par_keys = ["beta_t", "logsigma2"]
    
    #param_names = ["Intercept"] + x_names + [r"$\log\sigma^2$"] + [r"$\delta$"]
    param_names_preformat = ["Intercept_%d"] + [ "_".join([vn, "%d"]) for vn in x_names]
    param_names = ([n % i for i in range(T0,T+1) for n in param_names_preformat] + 
                  [r"\log(\sigma^2)"])
    
    #print(param_names)
    summary_network = MultiDense(layer_dims = [hidden_dim, summary_dim])
    
    #inference_network = bf.networks.CouplingFlow()
    #NOTE: Maybe preset depth to min(int(log(data.shape[0])/log(2)), 10)
    cf_depth = 4
    cf_width = (128,)
    print("CouplingFlow depth %d, width %d." % (cf_depth, cf_width[0]))
    inference_network = bf.networks.CouplingFlow(depth=cf_depth, permutation="orthogonal",
                                                 subnet_kwargs = {"activation": "elu", 
                                                                  "widths": cf_width, # one layer for simplicity
                                                                  "dropout": 0.05}) # Apparently this suffices for multiple time points as well
    
    ml_filename = os.path.join(TOP_DIR, "output", simname, "model.keras")

    FORCE_RERUN = False
    if (not os.path.exists(ml_filename)) | FORCE_RERUN:
        
        # The wrapper class for learning.
        approximator = bf.ContinuousApproximator(
            inference_network=inference_network,
            summary_network=summary_network,
            adapter=adapter,
        )
        
        ## Set training parameters.
        learning_rate = keras.optimizers.schedules.CosineDecay(5e-4, decay_steps=ep_t*it_ep, alpha=1e-6)
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0)
        approximator.compile(optimizer=optimizer)
        
        # Why is the loss nan here? It has never happened like this on stable legacy code.
        # Training starts here.
        history = approximator.fit(
            epochs=ep_t,
            num_batches=it_ep,
            batch_size=batch_size,
            simulator=simulator,
        )
    
        # Save the trained networks
        ## Recommended - full serialization
        approximator.save(filepath=os.path.join(TOP_DIR, "output", simname,
                                                "model.keras"))
        # save the weights separately just in case.
        approximator.save_weights(filepath=os.path.join(TOP_DIR, "output",
                                                        simname, "bf.weights.h5"))
    
        ## Get diagnostics.
        pl = bf.diagnostics.plots.loss(history)
        pl.savefig(os.path.join(TOP_DIR, "output", simname, 
                               "loss_history.png"))
    
        # Save the history via JSON in output
        history_dict = history.history
    
        json.dump(history_dict, open(os.path.join(TOP_DIR, "output", simname, 
                                                  "loss_history.json"), "w"))
    
    else:
        ## Overwrite approximator object with loaded object.
        #NOTE: Without load_weights(), it isn't loading the required stuff. Output (which was good before), gets loaded into nan.
        # Adding load_weights() enabled saving.
        approximator = keras.saving.load_model(os.path.join(TOP_DIR, "output",
                                                            simname, "model.keras"))
        approximator.load_weights(filepath=os.path.join(TOP_DIR, "output",
                                                        simname, "bf.weights.h5"))

        #TODO: Read the history???
    
    
    num_samples = 1000
    
    # TODO: How do these val_sims work?
    # Simulate validation data for posterior read.
    val_sims = simulator.sample(500)
    
    #TODO: check
    print(approximator)
    
    #post_draws = approximator.sample(conditions=val_sims, num_samples=num_samples)
    post_draws = approximator.sample(conditions={"y": val_sims["y"]}, num_samples=num_samples)
    
    print(post_draws.keys())
    
    #TODO: 
    print("Posterior draws dimensions:")
    print(post_draws["beta_t"].shape)
    print(post_draws["logsigma2"].shape)
    
    # 
    print("sigma summary:")
#    print(np.exp(post_draws["logsigma2"].min()))
    print([np.exp(np.quantile(post_draws["logsigma2"], 0.025)/2),
           np.exp(np.quantile(post_draws["logsigma2"], 0.975)/2)])
    print("log(sigma2) summary:")
    print([np.quantile(post_draws["logsigma2"], 0.025),
           np.quantile(post_draws["logsigma2"], 0.975)])
    

    #TODO: debug
#    print(post_draws["logsigma2"])
    print(min(post_draws["logsigma2"].flatten()))
    print(max(post_draws["logsigma2"].flatten()))
#    print("Exiting early to debug.")
#    exit(0)
    #TODO: save posterior draws in the output directory as pandas dataframes.
    
    pl = bf.diagnostics.plots.recovery(
        estimates=post_draws,
        targets=val_sims,
        variable_names=param_names 
    )
    
    pl.savefig(os.path.join(TOP_DIR, "output", simname, "param_recovery.png"))
   
    #TODO: do post sampling with y here
    # for all y's, output posterior samples.
    yn = "y"
    #post_draws = approximator.sample(conditions=val_sims, num_samples=num_samples)
    post_draws = approximator.sample(conditions={"y": np.expand_dims(data_seg[yn].to_numpy(), axis=0)},
                                     num_samples=N_POST_SAMPLES)
    
    print("sigma2 summary at time 0:")
    print(np.exp(post_draws["logsigma2"].min()))
    print(np.exp([np.quantile(post_draws["logsigma2"], 0.025),
                  np.quantile(post_draws["logsigma2"], 0.975)]))

    #TODO: debug
    print(post_draws["beta_t"])
    print(post_draws["logsigma2"])

    # Save the posterior draws in the output.
    post_draws_df = pd.DataFrame(np.append(np.squeeze(post_draws["beta_t"]), 
                                           np.expand_dims(np.squeeze(post_draws["logsigma2"]), axis=1), axis=1))
    post_draws_df = post_draws_df.set_axis(["Intercept"] + x_names + ["logsigma2"], axis=1)
    post_draws_df.to_csv(os.path.join(TOP_DIR, "output", simname, "post_samples_%s.csv" % yn), index=False)

    # Ignore the extra plots for now.
    if False:
        f = bf.diagnostics.plots.pairs_posterior(
            estimates=post_draws,
            targets=val_sims,
            dataset_id=0,
            variable_names=param_names,
        )
        
        f.savefig(os.path.join(TOP_DIR, "output", simname, "joint_post_dist.png"))
        
        f = bf.diagnostics.plots.calibration_histogram(
            estimates=post_draws,
            targets=val_sims,
            variable_names=param_names
        )
        
        f.savefig(os.path.join(TOP_DIR, "output", simname, "calibhists.png"))
        
        f = bf.diagnostics.plots.calibration_ecdf(
            estimates=post_draws,
            targets=val_sims,
            variable_names=param_names,
            difference=True,
            rank_type="distance"
        )
        
        f.savefig(os.path.join(TOP_DIR, "output", simname, "Ecdf_diffs.png"))
        
        f = bf.diagnostics.plots.z_score_contraction(
            estimates=post_draws,
            targets=val_sims,
            variable_keys=["beta_t"],
            variable_names=param_names[0:2]
        )
        
        f.savefig(os.path.join(TOP_DIR, "output", simname, "z_contraction.png"))

