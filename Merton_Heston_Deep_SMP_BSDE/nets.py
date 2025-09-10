"""Neural networks for Merton-Heston Deep SMP BSDE solver."""

import numpy as np
import tensorflow as tf

class P0Net(tf.keras.Model):
    """Small MLP to parameterise the initial adjoint value P(0) as a function of the state."""
    def __init__(self, widths=(64, 64), out_dim=2, dtype=tf.float64, bias_init=None):
        super().__init__(dtype=dtype)
        if bias_init is None:
            bias_init = np.zeros(out_dim, dtype=np.float64)
        self._dtype = dtype
        self.trunk = tf.keras.Sequential([
            tf.keras.layers.Dense(widths[0], activation='relu', dtype=dtype),
            tf.keras.layers.Dense(widths[1], activation='relu', dtype=dtype),
            tf.keras.layers.Dense(
                out_dim, activation=None, dtype=dtype,
                kernel_initializer=tf.keras.initializers.RandomNormal(stddev=1e-3, seed=1),
                bias_initializer=tf.keras.initializers.Constant(np.asarray(bias_init, dtype=np.float64))
            ),
        ])
        self._eps = tf.constant(1e-8, dtype)

    def call(self, z0):  # [X0, v0]
        """Forward pass: input (x0,v0), return (px0, pv0) where
        P(0) = [Px0, Pv0]"""
        z0 = tf.cast(z0, self._dtype)
        if z0.shape.rank == 1:
            z0 = tf.expand_dims(z0, 0)
        raw = self.trunk(z0)                            # (B,2) : [Px, Pv]
        px  = tf.nn.softplus(raw[:, :1]) + self._eps    # ensures positivity Px > 0
        pv  = raw[:, 1:2]                               # Pv unrestricted
        return tf.concat([px, pv], axis=1)


class QNet(tf.keras.Model):
    """Small MLP to parameterise the adjoint diffusion value Q(t) as a function of the state and time."""
    def __init__(self, widths=(64,64), total_time=1.0, dtype=tf.float64, l2=1e-6):
        super().__init__(dtype=dtype)
        self.total_time = float(total_time)
        self._dtype = dtype
        layers = []
        for w in widths:
            layers.append(tf.keras.layers.Dense(
                w, activation='tanh', dtype=dtype,
                kernel_regularizer=tf.keras.regularizers.l2(l2)))
        layers.append(tf.keras.layers.Dense(
            3, activation=None, dtype=dtype,
            kernel_initializer=tf.keras.initializers.RandomNormal(stddev=1e-3, seed=1),
            bias_initializer=tf.keras.initializers.Zeros(),
            kernel_regularizer=tf.keras.regularizers.l2(l2)))
        self.net = tf.keras.Sequential(layers)

    def call(self, x, v, t):
        """Forward pass: input (x,v,t), return (qx2, qv1, qv2) where
        Q = [[Q^{X1} (from FOC), qx2],
             [qv1,                qv2]]"""
        x = tf.cast(x, self._dtype); v = tf.cast(v, self._dtype); t = tf.cast(t, self._dtype)
        if x.shape.rank == 1: x = x[:,None]
        if v.shape.rank == 1: v = v[:,None]
        if t.shape.rank == 0: t = t[None,None]
        if t.shape.rank == 1: t = t[:,None]
        t_norm = t / self.total_time
        feat = tf.concat([x, v, t_norm], axis=1)
        raw = self.net(feat)                 # (B,3)
        # Return in the order expected by the solver
        # qx2 (X-diffusion wrt W2), qv1 (v-diffusion wrt W1), qv2 (v-diffusion wrt W2)
        qx2, qv1, qv2 = tf.unstack(raw, axis=1)
        return tf.stack([qx2, qv1, qv2], axis=1)

