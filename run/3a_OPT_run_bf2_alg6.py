import os
os.environ["KERAS_BACKEND"] = "torch"
# bayesflow breaks if you don't import numpy.typing.
import numpy.typing

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import json
import time

import keras
import bayesflow as bf
#from bayesflow.utils.serialization import serializable

TOP_DIR = ".."

#from .src import ContinuousApproximatorDFZ
#exec(open(os.path.join(TOP_DIR, "src", "compound_net.py")).read())
exec(open(os.path.join(TOP_DIR, "src", "id_net.py")).read())
exec(open(os.path.join(TOP_DIR, "src", "multidense.py")).read())
#exec(open(os.path.join(TOP_DIR, "src", "utils", "sample_approximator.py")).read())
#exec(open(os.path.join(TOP_DIR, "src", "utils", "adapt_layers.py")).read())

# Set other initial parameter names
i_names = ["epoch", "PID_date_ep0", "PID"]
y_name_list = ["y"]#, "logMAG", "logVO2"]#["logVO2"]
x_names_pre_st = ["Age", "Altitude_km", "Slope", "kDTP", "NDVI", "BMI", "DistFromHome_km", "frac_day_0"]
x_names_keep = ["Sex"]
x_names = ["".join([xn, "st_t"]) for xn in x_names_pre_st] + x_names_keep

p = len(x_names) + 1

# TODO: Setting low to test why the loss is infinity.
# Set training parameters
ep_t = 5#20 # Slightly longer to see if we learn sigma properly within a few epochs as we did for the sequential.
it_ep = 1000#128
batch_size = 32#128#512#256 

#NOTE: Derive all randomizers from RNG for reproducibility.
RNG = np.random.default_rng(2025)
#NOTE: Setting a seed unfortunately does nothing for sampling from the trained model.
#np.random.seed(3025)

# avoid scientific notation for outputs
np.set_printoptions(suppress=True)

# Intro regression case

# Read in the data
t_EPOCH_LEN = 20
EPOCH_UB = int(20 * 60 / t_EPOCH_LEN)

# Read in data
data = pd.read_csv(os.path.join(TOP_DIR, 
    "data", "dt_epoch_Xnorm_allparams_eplen%d_MAGge0_05_maxep%d_modact_1step0_PID.csv" % (t_EPOCH_LEN, EPOCH_UB)))
# Pre-sort.
data.sort_values(["epoch", "PID_date_ep0"], inplace=True)

#PID_subset = data["PID"].unique()
N_PID = 92#len(PID_subset)

m0 = np.zeros((p,))
M0_diag = np.ones((p,))
M0 = np.diag(M0_diag)
Gt = np.diag(np.ones(p,))
Wt = np.diag(np.ones(p,))
a0 = 3
b0 = 1

# Segment the time points to run this.
T_max = EPOCH_UB
jumpT_2 = 5
# Do single time jumps up to t = 40, then jump by 5 until the end. 
# NOTE: Tseg denotes temporal upper limits
Tseg0 = [j for j in range(0, 40)]
Tseg = Tseg0 + [int(min(j * jumpT_2, T_max)) for j in range(8, 13)]

# NOTE: A placeholder to run the thing. Update with a more suitable name later.
#simname = f"bf2_actigraph_indep_nosum_CF9LpTdiv2d_e{ep_t}i{it_ep}b{batch_size}_jump5end_T{T_max}"
# NOTE: A more compact arrangement than previous.
#simname = f"bf2_actigraph_indep_nosum_CF4LpTd_e{ep_t}i{it_ep}b{batch_size}_jump5end_T{T_max}"
simname = "bf2_actigraph_T60" #f"bf2_actigraph_sum{sumnet_code}_e{ep_t}i{it_ep}b{batch_size}_jump{jumpT}_T{T_max}"

if not os.path.isdir(os.path.join(TOP_DIR, "output")):
    os.mkdir(os.path.join(TOP_DIR, "output"))
if not os.path.isdir(os.path.join(TOP_DIR, "output", simname)):
    os.mkdir(os.path.join(TOP_DIR, "output", simname))
if not os.path.isdir(os.path.join(TOP_DIR, "plots")):
    os.mkdir(os.path.join(TOP_DIR, "plots"))
if not os.path.isdir(os.path.join(TOP_DIR, "plots", simname)):
    os.mkdir(os.path.join(TOP_DIR, "plots", simname))
   
# Do the below in segments of T. i.e. minT, maxT.
start_time = time.time()
T0 = 0
for T in Tseg:
    ix_sam = 0
    #T_max = 32#EPOCH_UB
    #T = min(max(data["epoch"]), T_max)

    if T == T0:
        subdir = f"{T0}"
    else:
        subdir = f"{T0}_{T}"
    if not os.path.isdir(os.path.join(TOP_DIR, "output", simname, subdir)):
        os.mkdir(os.path.join(TOP_DIR, "output", simname, subdir))
    if not os.path.isdir(os.path.join(TOP_DIR, "plots", simname, subdir)):
        os.mkdir(os.path.join(TOP_DIR, "plots", simname, subdir))

    # generate priors for bayesflow
    # NOTE: t ranges from 0 to max(epoch).
    data_seg = data[(data["epoch"] >= T0) & (data["epoch"] <= T)][x_names + ["epoch"]]
    
    def likelihood(beta_t, logsigma2):
    #    y = RNG.multivariate_normal(beta[0] + X @ beta[1:p], sigma * sigma * np.identity(X.shape[0]))
        #NOTE: Multiplying intercept by 10 stabilizes and eases learning rates for intercept as well.
    #    y = beta[0] + X @ beta[1:p] + RNG.normal(0, np.exp(logsigma2/2), size=X.shape[0]) # Faster generation?
        y = np.ones((data_seg.shape[0]))
    
        N_0 = 0
        for t in range(T0, T+1):
            X_t = data[data["epoch"] == t][x_names]
            N_t = X_t.shape[0]
            y[N_0:(N_0 + N_t)] = X_t @ beta_t[((t-T0)*p+1):((t-T0+1)*p)] + beta_t[(t-T0)*p] + RNG.normal(0, np.exp(logsigma2/2), size=N_t)
            N_0 = N_0 + N_t
        
    #    y = np.random.normal(beta[0] + beta[1] * x, sigma, size=N)
        return dict(y=y)#, x=x)
    
    def prior_0():
        # Update the logsigma2 parameters with synthetic y updates. The simulation relies explicitly on the FF to facilitate good prior for numerical stability.
#        sumN_t = np.sum(data["epoch"] < T0)
#        a_T0 = a0 + sumN_t/2
#        b_T0 = b0 + sumN_t * b0/(2 * (a0 - 1)) # Adding the expected value of the T - T0 + 1 chi-square variates from the quadratic form of b_t.

#        logsigma2 = -np.log(RNG.gamma(a_T0, scale=1.0/b_T0))
        logsigma2 = -np.log(RNG.gamma(a0, scale=1.0/b0))
        #beta_tm1 = RNG.multivariate_normal(m0, np.exp(logsigma2) * M0)

        #TODO: Update M0_diag + T0 to be the FF parameters instead.
        beta_tm1 = m0 + RNG.normal(0, np.exp(logsigma2/2) * np.sqrt(M0_diag + T0), size=p)
        # beta: regression coefficients (intercept, slope)
        # sigma: resiual standard deviation
#        logsigma2 = -np.log(RNG.gamma(a0, 1/b0))
        beta_t = np.zeros(((T - T0 + 1)*p,))
        beta_t[0:p] = Gt @ beta_tm1 + RNG.normal(0, np.exp(logsigma2/2), size=p)
        for t in range(1,T-T0+1):
            beta_t[(t*p):((t+1)*p)] = (Gt @ beta_t[((t-1)*p):(t*p)] + 
                                       RNG.normal(0, np.exp(logsigma2/2), size=p))
    
    #    beta = RNG.normal(0, np.exp(logsigma2/2), size=p)
        # a fix for learnability without messing with the intercept model term?
    
        return dict(beta_t=beta_t, logsigma2=logsigma2)#sigma=sigma)

    #NOTE: we can't make use of N > 1 unless we include the summary network. Or a summary function.
    #meta_draws = meta()
    #print(meta_draws["N"])
    
    # Build wrapper function.
    simulator = bf.simulators.make_simulator([prior_0, likelihood])#, meta_fn=meta)
    
    par_keys = ["beta_t", "logsigma2"]
    
    #param_names = ["Intercept"] + x_names + [r"$\log\sigma^2$"] + [r"$\delta$"]
    param_names_preformat = ["Intercept_%d"] + [ "_".join([vn, "%d"]) for vn in x_names]
    param_names = ([n % i for i in range(T0,T+1) for n in param_names_preformat] + 
                  [r"\log(\sigma^2)"])
    
    # This adapter is an object built from scratch, but other default adapters exist in Bayesflow 2.0.
    adapter = (
        bf.Adapter()
        .concatenate(["beta_t", "logsigma2"], into="inference_variables") #TODO: May have to extend an additional dimension. See Adapter functions and classes for the best way to do this.
        .rename("y", "summary_variables")
    )
    
    summary_network = IDNet()
    
    #inference_network = bf.networks.CouplingFlow()
    # Alter the activation function to ReLU for numeric stability?
    #NOTE: Maybe preset depth to min(int(log(data.shape[0])/log(2)), 10)
    cf_depth = min(10, int(np.ceil(np.log(p * (T - T0 + 1) + 1)/np.log(2))))
#    cf_width = (max(128, 2**int(np.ceil(np.log(p * (T - T0 + 1) + 1)/np.log(2)) - 1)),)
    cf_width = (max(128, int(np.ceil(p * (T - T0 + 1)/2))),)
#    cf_width = (int(np.ceil(p * (T - T0 + 1) + 2)),) # Should be at least the number of parameters per layer.
    print("CouplingFlow depth %d, width %d." % (cf_depth, cf_width[0]))
    inference_network = bf.networks.CouplingFlow(depth=cf_depth, permutation="orthogonal",
                                                 subnet_kwargs = {"activation": "elu", 
                                                                  "widths": cf_width, # one layer for simplicity
                                                                  "dropout": 0.05}) # Apparently this suffices for multiple time points as well
    
    ml_filename = os.path.join(TOP_DIR, "output", simname, subdir, "model.keras")

    FORCE_RERUN = False
    if (not os.path.exists(ml_filename)) | FORCE_RERUN:
        print("Training model for time segment [%d, %d]..." % (T0, T))

        start_run_time = time.time()

        # The wrapper class for learning.
        approximator = bf.ContinuousApproximator(
            inference_network=inference_network,
            summary_network=summary_network,
            adapter=adapter,
        )
        
        ## Set training parameters.
        learning_rate = keras.optimizers.schedules.CosineDecay(5e-4, decay_steps=ep_t*it_ep, alpha=1e-6)
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate, global_clipnorm=10.0)#clipnorm=1.0)
        approximator.compile(optimizer=optimizer)
        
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
                                                subdir, "model.keras"))
        # save the weights separately just in case.
        approximator.save_weights(filepath=os.path.join(TOP_DIR, "output",
                                                        simname, subdir, "bf.weights.h5"))
    
        ## Get diagnostics.
        pl = bf.diagnostics.plots.loss(history)
        pl.savefig(os.path.join(TOP_DIR, "plots", simname, subdir, 
                               "loss_history.png"))
    
        # Save the history via JSON in output
        history_dict = history.history
    
        json.dump(history_dict, open(os.path.join(TOP_DIR, "output", simname, 
                                                  subdir, "loss_history.json"), "w"))
        
        print("Training complete for time segment [%d, %d]. Time elapsed: %s s." % 
              (T0, T, time.time() - start_run_time))
    else:
        ## Overwrite approximator object with loaded object.
        #NOTE: Without load_weights(), it isn't loading the required stuff. Output (which was good before), gets loaded into nan.
        # Adding load_weights() enabled saving.
        approximator = keras.saving.load_model(os.path.join(TOP_DIR, "output",
                                                            simname, subdir, "model.keras"))
        approximator.load_weights(filepath=os.path.join(TOP_DIR, "output",
                                                        simname, subdir, "bf.weights.h5"))

        print("Loaded pretrained model for time segment [%d, %d]." % (T0, T))
    
    
    num_samples = 1000
    
    # TODO: How do these val_sims work?
    # Simulate validation data for posterior read.
    val_sims = simulator.sample(500)
    
    # check
    print(approximator.summary())
    
    #post_draws = approximator.sample(conditions=val_sims, num_samples=num_samples)
    post_draws = approximator.sample(conditions={"y": val_sims["y"]}, num_samples=num_samples)
    
    print(post_draws.keys())
    
    print("Posterior draws dimensions:")
    print(post_draws["beta_t"].shape)
    print(post_draws["logsigma2"].shape)
    
    print("sigma 95\% CI:")
#    print(np.exp(post_draws["logsigma2"].min()))
    print([np.exp(np.quantile(post_draws["logsigma2"], 0.025)/2),
           np.exp(np.quantile(post_draws["logsigma2"], 0.975)/2)])
    print("log(sigma2) 95\% CI:")
    print([np.quantile(post_draws["logsigma2"], 0.025),
           np.quantile(post_draws["logsigma2"], 0.975)])
    

#    print(post_draws["logsigma2"])
    print("log(sigma2) sample min and max:")
    print(min(post_draws["logsigma2"].flatten()))
    print(max(post_draws["logsigma2"].flatten()))
    
    f = bf.diagnostics.plots.recovery(
        estimates=post_draws,
        targets=val_sims,
        variable_names=param_names 
    )
    
    f.savefig(os.path.join(TOP_DIR, "plots", simname, subdir, "param_recovery.png"))
    
    # Ignore the extra plots for now.
    if False:
        f = bf.diagnostics.plots.pairs_posterior(
            estimates=post_draws,
            targets=val_sims,
            dataset_id=0,
            variable_names=param_names,
        )
        
        f.savefig(os.path.join(TOP_DIR, "plots", simname, subdir, f"{simname}_joint_post_dist.png"))
        
        f = bf.diagnostics.plots.calibration_histogram(
            estimates=post_draws,
            targets=val_sims,
            variable_names=param_names
        )
        
        f.savefig(os.path.join(TOP_DIR, "plots", simname, subdir, f"{simname}_calibhists.png"))
        
        f = bf.diagnostics.plots.calibration_ecdf(
            estimates=post_draws,
            targets=val_sims,
            variable_names=param_names,
            difference=True,
            rank_type="distance"
        )
        
        f.savefig(os.path.join(TOP_DIR, "plots", simname, subdir, f"{simname}_Ecdf_diffs.png"))
        
        f = bf.diagnostics.plots.z_score_contraction(
            estimates=post_draws,
            targets=val_sims,
            variable_keys=["beta_t"],
            variable_names=param_names[0:2]
        )
        
        f.savefig(os.path.join(TOP_DIR, "plots", simname, subdir, f"{simname}_z_contraction.png"))

    ## Not recommended due to adapter mismatches - weights only.
    #approximator.save_weights(filepath=os.path.join(TOP_DIR, "output/demo1.h5"))
    T0 = T + 1

print("Total runtime: ")
print(time.time() - start_time)
