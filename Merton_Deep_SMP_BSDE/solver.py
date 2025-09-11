"""Deep SMP-BSDE solver for the Merton CRRA problem.

This implementation learns only the initial adjoint P(0) via P0Net.
Given the analytical SMP structure for Merton, the allocation control along the path is of closed-form:
    Q_t = - P_t (mu - r) / sigma
    pi_t = (mu - r) / (gamma * sigma^2)

We roll out (X_t, P_t) with Euler-Maruyama and minimise E[(P_T - g_x(X_T))^2].
From this we obtain the consumption rate per unit wealth
    kappa_t = (exp(-rho * t) / (P_t * X_t^gamma))^(1/gamma)
"""

import logging
import time
import numpy as np
import tensorflow as tf
from nets import P0Net
from equation import p0_star_from_merton

class SMPBSDESolver(tf.keras.Model):
    """Deep SMP-BSDE solver for training, simulation and diagnostics."""
    def __init__(self, eqn_config, net_config, bsde):
        super().__init__()
        self.eqn_config = eqn_config
        self.net_config = net_config
        self.bsde = bsde

        # Time grid
        self.T = float(eqn_config.total_time)
        self.N = int(eqn_config.num_time_interval)
        self.dt = self.T / self.N

        # Initial state parameters
        self.X0 = float(eqn_config.X0)
        self.dtype_ = tf.as_dtype(net_config.dtype)

        # Constants
        self._mu = tf.constant(float(bsde.mu), dtype=self.dtype_)
        self._r = tf.constant(float(bsde.r), dtype=self.dtype_)
        self._sigma = tf.constant(float(bsde.sigma), dtype=self.dtype_)
        self._gamma = tf.constant(float(bsde.gamma), dtype=self.dtype_)
        self._rho = tf.constant(float(bsde.rho), dtype=self.dtype_)
        self._mu_m_r = tf.constant(float(bsde.mu - bsde.r), dtype=self.dtype_)

        # P(0) network initialised 10% from the analytical solution for stability
        p0_star = p0_star_from_merton(bsde.mu, bsde.r, bsde.sigma, bsde.rho, bsde.gamma,self.T, bsde.epsilon, self.X0)
        self.P0_net = P0Net(widths=tuple(net_config.num_hiddens),dtype=self.dtype_, bias_init = 1.1 * p0_star)

        # Optimizer with exponential learning rate decay
        total_iters = int(self.net_config.num_iterations)  
        decay_base = (self.net_config.end_lr / self.net_config.initial_lr) ** (1.0 / total_iters)
        lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
            initial_learning_rate=self.net_config.initial_lr,   
            decay_steps=1,                                     
            decay_rate=decay_base,
            staircase=False
        )
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule)

    # ---------------------------------------------------------------------
    # Forward–backward simulation
    # ---------------------------------------------------------------------
    @tf.function
    def simulate(self, batch_size):
        """Roll out (X_t, P_t) with Euler-Maruyama for a batch of paths and return terminal values."""
        dt = tf.cast(self.dt, self.dtype_)
        sdt = tf.sqrt(dt)

        # Initial state and adjoints
        X = tf.ones((batch_size, 1), dtype=self.dtype_) * tf.cast(self.X0, self.dtype_)
        P = self.P0_net(X) 
        
        for k in tf.range(self.N, dtype=tf.int32):
            t_scalar = tf.cast(k, self.dtype_) * dt         
            t = tf.fill(tf.shape(X), t_scalar) 
            
            # SMP-implied Q, pi, kappa
            Qk = - P * (self._mu_m_r / self._sigma)
            pi_k = - Qk / (self._gamma * self._sigma * P)
            pi_k = tf.clip_by_value(pi_k, tf.cast(-5.0, self.dtype_), tf.cast(5.0, self.dtype_))    # Clipping for stability to prevent gradient explosions

            eps = tf.cast(1e-12, self.dtype_)
            kappa_k = tf.pow(tf.exp(-self._rho * t) /(tf.maximum(P, eps) * tf.pow(tf.maximum(X, eps), self._gamma)), 1.0 / self._gamma)
            kappa_k = tf.clip_by_value(kappa_k, tf.cast(1e-12, self.dtype_), tf.cast(5.0 - 1e-12, self.dtype_))     # Clipping for stability to prevent gradient explosions

            dW = tf.random.normal(tf.shape(X), dtype=self.dtype_) * sdt     # Brownian motion

            drift = self._r + pi_k * self._mu_m_r - kappa_k
            X_next = X + X * drift * dt + X * (pi_k * self._sigma) * dW     # Forward SDE for X
            Hx = self.bsde.hx_tf(t, X, (pi_k, kappa_k), P, Qk)
            P_next = P - Hx * dt + Qk * dW     # Backward adjoint P
            X, P = X_next, P_next
        return X, P

    # ---------------------------------------------------------------------
    # Diagnostics rollout (deterministic dW for plotting)
    # ---------------------------------------------------------------------
    def run_trajectory(self, inputs=None, return_quantiles=True, q_low=1, q_high=99):
        """Deterministic rollout capturing paths for plotting."""
        dt = tf.cast(self.dt, self.dtype_)
        # Noise
        if inputs is not None:
            dW_np, _ = inputs
            dW = tf.convert_to_tensor(dW_np, dtype=self.dtype_)
            B = tf.shape(dW)[0]
        else:
            B = tf.constant(self.net_config.valid_size, dtype=tf.int32)
            dt = tf.cast(self.dt, self.dtype_)
            dW = tf.random.normal((B, 1, self.N), dtype=self.dtype_) * tf.sqrt(dt)

        # Initial states and adjoints
        X = tf.ones((B, 1), dtype=self.dtype_) * tf.cast(self.X0, self.dtype_)
        P = self.P0_net(X)

        # Kappa statistics for means/quantiles
        kappa_mean = np.zeros(self.N, dtype=float)
        kappa_paths = [] if return_quantiles else None
        
        for k in range(self.N):
            t    = tf.ones_like(X) * tf.cast(k * self.dt, self.dtype_)
            dW_t = dW[:, :, k]
            
            # Constant by FOC
            Qk   = - P * (self._mu_m_r / self._sigma)
            pi_k = - Qk / (self._gamma * self._sigma * tf.maximum(P, tf.cast(1e-12, self.dtype_)))
            pi_k = tf.clip_by_value(pi_k, tf.cast(-5.0, self.dtype_), tf.cast(5.0, self.dtype_))

            # Feedback control
            eps = tf.cast(1e-12, self.dtype_)
            kappa_k = tf.pow(tf.exp(-self._rho * t) / (tf.maximum(P, eps) * tf.pow(tf.maximum(X, eps), self._gamma)),1.0 / self._gamma)
            kappa_k = tf.clip_by_value(kappa_k, tf.cast(1e-12, self.dtype_), tf.cast(1.0 - 1e-12, self.dtype_))


            drift  = self._r + pi_k * self._mu_m_r - kappa_k
            # Forward state
            X_next = X + X * drift * dt + X * (pi_k * self._sigma) * dW_t
            Hx     = self.bsde.hx_tf(t, X, (pi_k, kappa_k), P, Qk)
            # Backward adjoint
            P_next = P - Hx * dt + Qk * dW_t

            # Means for plots
            kappa_mean[k] = float(tf.reduce_mean(kappa_k).numpy())
            if return_quantiles:
                kappa_paths.append(kappa_k.numpy().reshape(-1))
                
            X, P = X_next, P_next
            
        dbg = {"t": list(range(self.N)), "kappa_mean": kappa_mean}
        if return_quantiles:
            K = np.stack(kappa_paths, axis=0)  
            dbg["kappa_p01"] = np.percentile(K, q_low, axis=1)
            dbg["kappa_p99"] = np.percentile(K, q_high, axis=1)
        return dbg

    # ---------------------------------------------------------------------
    # Loss function
    # ---------------------------------------------------------------------
    def compute_loss(self, X_T, P_T):
        g_x = self.bsde.grad_g_tf(X_T)
        return tf.reduce_mean(tf.square(P_T + g_x))

    # ---------------------------------------------------------------------
    # Single training step
    # ---------------------------------------------------------------------
    @tf.function
    def train_step(self, batch_size):
        with tf.GradientTape() as tape:
            X_T, P_T = self.simulate(batch_size)
            loss = self.compute_loss(X_T, P_T)
        grads = tape.gradient(loss, self.trainable_variables)
        # Clip gradients for stability
        grads = [tf.clip_by_norm(g, tf.cast(3.0, self.dtype_)) if g is not None else None for g in grads]
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        return loss

    # ---------------------------------------------------------------------
    # Training loop
    # ---------------------------------------------------------------------
    def train(self):
        """Train P0_net; returns a history array [it, loss, Y0, P0, elapsed]."""
        hist = []
        _ = self.train_step(self.net_config.batch_size)  
        t0 = time.time()

        for it in range(self.net_config.num_iterations + 1):
            loss = self.train_step(self.net_config.batch_size)
            loss_val = float(loss.numpy())

            P0_now = float(self.P0_net(tf.constant([[self.X0]], dtype=self.dtype_)).numpy())
            gamma  = float(self.bsde.gamma)
            Y0_now = float(self.X0 * P0_now / (1.0 - gamma)) if abs(gamma - 1.0) > 1e-9 else float('nan')
            elapsed = int(time.time() - t0)

            if it % int(self.net_config.logging_frequency) == 0:
                logging.info(
                    f"Step {it:4d} | Loss {loss_val:.8e} "
                    f"| P0={P0_now:.6f} | Y0={Y0_now:.6f} | Time={elapsed}s"
                )

            hist.append([it, loss_val, Y0_now, P0_now, elapsed])
        return np.array(hist, dtype=object)

