import numpy as np

# Adapt layers based on the number of dimensions.
def adapt_layers(N_t, default = [64, 32], p = 10):
    layer_dims_new = default
    if N_t < layer_dims[0]:
        if N_t < p:
            layer_dims_new[0] = int(2**np.ceil(np.log(N_t)/np.log(2)))
        else:
            # We don't want this guy to be less than p if N_t >= p. Maybe somewhere in between is fine.
            layer_dims_new[0] = int(max(p, 2**np.floor(np.log(N_t)/np.log(2))))

    if layer_dims_new[0] <= layer_dims_new[-1]:
        if layer_dims_new[0]/2 <= p:
            layer_dims_new[1] = p
        else:
            layer_dims_new[1] = int(layer_dims_new[0]/2)

    return layer_dims_new
