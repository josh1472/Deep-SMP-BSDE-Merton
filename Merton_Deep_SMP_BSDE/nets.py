"""Neural network modules for the Deep SMP-BSDE solver."""

import tensorflow as tf

class P0Net(tf.keras.Model):
    """Small MLP to parameterise the initial adjoint value P(0) as a function of the state."""
    def __init__(self, widths=(64, 64), dtype=tf.float64, bias_init=0.0):
        super().__init__()
        self.net = tf.keras.Sequential([
            tf.keras.layers.Dense(widths[0], activation='relu', dtype=dtype),
            tf.keras.layers.Dense(widths[1], activation='relu', dtype=dtype),
            tf.keras.layers.Dense(
                1, activation=None, dtype=dtype,
                kernel_initializer=tf.keras.initializers.RandomNormal(stddev=1e-3),
                bias_initializer=tf.keras.initializers.Constant(float(bias_init)),
            )
        ])
        
    def call(self, x):
        return self.net(x)
    