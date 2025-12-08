import numpy as np
import pandas as pd
# TODO: We may want to get acclimated to using sklearn's standardization functions so we're not reinventing the wheel.

# NOTE: that we may need a divide-by-zero warning if x_i is constant.
def standardize(x_i):
    return (x_i - np.mean(x_i))/np.std(x_i, ddof=1)

# write another function to standardize separately across time points.
def standardize_t(data, x_names):
    for xn in x_names:
        data["".join([xn, "st_t"])] = -1.0 # placeholder value

    t_range = range(min(data["epoch"]), max(data["epoch"]) + 1)
    for t in t_range:
        data_t = data[data["epoch"] == t]
        for xn in x_names:
            data.loc[data["epoch"] == t, "".join([xn, "st_t"])] = standardize(data_t[xn])

    return data
