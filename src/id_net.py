import os
os.environ["KERAS_BACKEND"] = "torch"

from typing import List

import keras
import bayesflow as bf

# A wrapper for the keras Identity layer. Does nothing and eliminates the need for a summary network.
@keras.saving.register_keras_serializable()
class IDNet(bf.networks.SummaryNetwork):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.summary_network = keras.layers.Identity

    def call(self, x: bf.types.Tensor, training: bool = False, **kwargs) -> bf.types.Tensor:
        return x #self.summary_network(x)

