import os
os.environ["KERAS_BACKEND"] = "torch"

from typing import List

import keras
import bayesflow as bf

@keras.saving.register_keras_serializable()
class MultiDense(bf.networks.SummaryNetwork):
    def __init__(self,
                 layer_dims: List[int] = [64, 16],
                 activation: str = "relu",
                 dropout: float = 0,
                 seed: int = 123,
                 **kwargs):
        super().__init__(**kwargs)
        self.layer_dims = layer_dims
        self.summary_network = keras.Sequential()

        layer_dims_nolast = layer_dims[0:(len(layer_dims) - 1)]
        for ld in layer_dims_nolast:
            self.summary_network.add(keras.layers.Dense(ld, activation=activation))

        if dropout > 0:
            self.summary_network.add(keras.layers.Dropout(dropout, seed=seed))

        ld_last = layer_dims[-1]
        self.summary_network.add(keras.layers.Dense(ld_last, activation="linear"))


    def call(self, x: bf.types.Tensor, training: bool = False, **kwargs) -> bf.types.Tensor:
        return self.summary_network(x)

    def get_config(self):
        config = super().get_config()
        config.update({
                "layer_dims": self.layer_dims
            })
        return config
