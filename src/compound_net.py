import os
os.environ["KERAS_BACKEND"] = "torch"

import keras
import bayesflow as bf

# NOTE: A variant of NG_Custom. Half linear retention, half a different network.
# TODO: Is this already implemented by BayesFlow's FusionNet()?
@keras.saving.register_keras_serializable()
class CompoundNet(bf.networks.SummaryNetwork):
    def __init__(self,
                 summary_dim: int = 16,
                 other_net: keras.Model = None,
                 **kwargs):
        super().__init__(**kwargs)
        self.summary_dim = summary_dim
        self.lin_net = keras.layers.Dense(summary_dim, activation="linear", name="lin_net")
        self.other_net = other_net

    def call(self, x: bf.types.Tensor, training: bool = False, **kwargs) -> bf.types.Tensor:
        xl = self.lin_net(x, training=training)
        if self.other_net is not None:
            x = self.other_net(x, training=training)

        return keras.layers.concatenate([xl, x])

    # TODO: Required for serialization.
    def get_config(self):
        config = super.get_config()
        config_dict = {"lin_dim": lin_dim} | other_net.get_config()
        #TODO: update config_dict with config variables of other_net appended with _other? Will this work?
        return config

