import os
os.environ["KERAS_BACKEND"] = "torch"

import keras
import bayesflow as bf

# implement resampling for a trained approximator.
def batch_sample_approximator(simulator, approximator, N_SAMPLE, p):
    sim_draws = simulator.sample(N_SAMPLE)
    # Acquire one sample per y draw.
    approximator_sample = approximator.sample(conditions={"y": sim_draws["y"]}, #np.expand_dims(data_t[y_name].to_numpy(), axis=0)},
                                             num_samples=1)

    N_COL_BETA_T = approximator_sample["beta_t"].shape[-1]
    beta_t_sample = np.squeeze(approximator_sample["beta_t"])[:,(N_COL_BETA_T - p):N_COL_BETA_T] #((T - T0)*p):((T - T0 + 1)*p)]
    logsigma2_sample = np.squeeze(approximator_sample["logsigma2"])

    return {"beta_t_sample": beta_t_sample, "logsigma2_sample": logsigma2_sample}


def sample_approximator(ix_sam, beta_t_sample, logsigma2_sample,
                simulator = None, approximator = None, N_SAMPLE_OUT = 10000, p = None):
    N_SAMPLE = len(logsigma2_sample)

    if p is None:
        p = beta_sample.shape[1] # To check for shape.

    resampled = False
    if ix_sam >= N_SAMPLE:
        # Resample here when earlier samples run out.
        new_sample = batch_sample_approximator(simulator, approximator, N_SAMPLE_OUT, p)
        beta_t_sample = new_sample["beta_t_sample"]
        logsigma2_sample = new_sample["logsigma2_sample"]

        ix_sam = 0
        resampled = True

    # sample approximator here
    beta_t = beta_t_sample[ix_sam,:]
    logsigma2 = logsigma2_sample[ix_sam]
    ix_sam = ix_sam + 1

    # NOTE: Returns the next ix_sam.
    return {"ix_sam": ix_sam, "resampled": resampled,
            "beta_t": beta_t, "logsigma2": logsigma2,
            "beta_t_sample": beta_t_sample, "logsigma2_sample": logsigma2_sample}

