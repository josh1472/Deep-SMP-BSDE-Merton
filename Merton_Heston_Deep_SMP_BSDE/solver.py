"""
Deep SMP-BSDE solver for the Merton-Heston CRRA consumption-investment problem.

Overview
--------
We learn the initial adjoints (P_x(0), P_v(0)) via P0_net and a time-dependent Q_net.
Alongside simulating the state dynamics, we optimize the control policies using the learned adjoints.
We enforce the SMP first-order condition for the x-direction diffusion:
q^{x1}_t = - (mu - r) P_x(t) / sqrt(v_t),
while Q_net predicts the remaining three components, clipped by a cap proportional to 1/sqrt(dt) for stability.

We use Euler-Maruyama discretisation for simulating the state dynamics.
Adjoint dynamics are derived from the SMP first-order conditions.

Loss is computed as the mean squared error between the predicted and true adjoints.

Note
-----
- We initialise P0_net's bias near the constant-volatility Merton benchmark using p0_star_from_merton() to improve optimisation stability.
"""

import logging
import time
import numpy as np
import tensorflow as tf
from nets import P0Net, QNet
import os
from equation import p0_star_from_merton


class SMPBSDESolver(tf.keras.Model):
    def __init__(self, eqn_config, net_config, bsde):
        super().__init__()
        self.eqn_config = eqn_config
        self.net_config = net_config
        self.bsde = bsde

        # ---- Time grid ----
        self.T   = float(eqn_config.total_time)
        self.N   = int(eqn_config.num_time_interval)
        self.dt  = self.T / self.N

        # ---- Initial state and dtype ----
        self.X0  = float(eqn_config.X0)
        self.dtype_ = tf.as_dtype(net_config.dtype)

        # ---- State dynamics ----
        self._mu   = tf.constant(float(bsde.mu), dtype=self.dtype_)
        self._r    = tf.constant(float(bsde.r), dtype=self.dtype_)
        self._gamma = tf.constant(float(bsde.gamma), dtype=self.dtype_)
        self._rho  = tf.constant(float(bsde.rho), dtype=self.dtype_)
        self._mu_m_r = tf.constant(float(bsde.mu - bsde.r), dtype=self.dtype_)

        # ---- Heston parameters ----
        self._v0      = tf.constant(float(bsde.v0), dtype=self.dtype_)
        self._kappa_v = tf.constant(float(bsde.kappa_v), dtype=self.dtype_)
        self._theta_v = tf.constant(float(bsde.theta_v), dtype=self.dtype_)
        self._xi      = tf.constant(float(bsde.xi), dtype=self.dtype_)
        self._rho_sv  = tf.constant(float(bsde.rho_sv), dtype=self.dtype_)

        # ---- P0 and Q networks ----
        # Bias P0_x near 10% from Merton benchmark for smoother starts
        p0_star = p0_star_from_merton(bsde.mu, bsde.r, bsde.v0, bsde.theta_v, bsde.rho, bsde.gamma, self.T, bsde.epsilon, self.X0)
        Px0_bias = 1.1 * p0_star
        Pv0_bias = 0.0

        self.P0_net = P0Net(widths=tuple(net_config.num_hiddens), out_dim=2,
                            dtype=self.dtype_, bias_init=np.array([Px0_bias, Pv0_bias]))
        self.Q_net  = QNet(widths=tuple(net_config.num_hiddens), total_time=self.T, dtype=self.dtype_, l2=1e-6)

        # ---- Q network clipping for stability ----
        self._q_clip_c = float(getattr(net_config, "q_clip_c", 3.0))
        self._q_cap = tf.constant(self._q_clip_c / np.sqrt(self.dt), dtype=self.dtype_)
       
        # ---- Optimiser with exponential decay schedule ----
        total_iters = int(self.net_config.num_iterations)
        decay_base = (self.net_config.end_lr / self.net_config.initial_lr) ** (1.0 / total_iters)
        lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
            initial_learning_rate=self.net_config.initial_lr,  
            decay_steps=1, 
            decay_rate=decay_base, 
            staircase=False
        )
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule)
        self._grad_clip_norm = tf.constant(float(getattr(self.net_config, "grad_clip_norm", 10.0)), dtype=self.dtype_)
        self._zero_nan_grads = bool(getattr(self.net_config, "zero_nan_grads", True))
        self.v_clip_floor = tf.constant(float(getattr(self.net_config, "v_clip_floor", 0.0)), dtype=self.dtype_)


    # ---------------------------------------------------------------------
    # Forward–backward simulation (batched)
    # ---------------------------------------------------------------------
    @tf.function
    def simulate(self, batch_size):
        """Roll out (X_t, v_t, P_t) with Euler-Maruyama for a batch of paths and return terminal values and stats."""
        dt  = tf.cast(self.dt, self.dtype_)
        sdt = tf.sqrt(dt)
        eps = tf.cast(1e-6, self.dtype_)
        one = tf.cast(1.0, self.dtype_)
        sqrt1mrho2 = tf.sqrt(tf.maximum(one - (self._rho_sv) ** 2, tf.cast(0.0, self.dtype_)))

        # Initial states and adjoints
        x = tf.ones((batch_size, 1), dtype=self.dtype_) * tf.cast(self.X0, self.dtype_)
        v = tf.ones((batch_size, 1), dtype=self.dtype_) * self._v0
        B0 = tf.shape(x)[0]
        P0 = self.P0_net(tf.concat([x, v], axis=1))
        Px = P0[:, :1]
        Pv = P0[:, 1:2]

        # Optional metrics for analysis
        sum_pi = tf.zeros((), dtype=self.dtype_)
        q_norm_sum = tf.zeros((), dtype=self.dtype_)
        near_q_clip_sum = tf.zeros((), dtype=self.dtype_)
        v_min_overall = tf.fill((), tf.cast(1e12, self.dtype_))
        pi_clip_frac_sum = tf.zeros((), self.dtype_)
        px_small_frac_sum = tf.zeros((), self.dtype_)
        v_floor_all = tf.maximum(self.v_clip_floor, tf.cast(1e-6, self.dtype_))

        for k in tf.range(self.N, dtype=tf.int32):
            # Time step
            t_scalar = tf.cast(k, self.dtype_) * dt
            t = tf.fill(tf.shape(x), t_scalar)

            # Compute optimal controls
            pi_k, kappa_k = self.bsde.optimal_control(x, v, Px, Pv, t)
            pi_k    = tf.reshape(pi_k,    (B0, 1))
            kappa_k = tf.reshape(kappa_k, (B0, 1))
            sum_pi += tf.reduce_sum(tf.stop_gradient(pi_k))
            
            # Variance floor
            vpos = tf.maximum(v, v_floor_all)

            # Q components
            Qraw = self.Q_net(x, v, t)
            q_cap = self._q_cap
            Qcap = q_cap * tf.tanh(Qraw / tf.maximum(q_cap, tf.cast(1e-6, self.dtype_)))
            qx2, qv1, qv2 = tf.unstack(Qcap, axis=1)
            qx2 = qx2[:, None]; qv1 = qv1[:, None]; qv2 = qv2[:, None]
            qx1 = - self._mu_m_r * Px / tf.sqrt(vpos)
            
            # Optional diagnostics on Q and clipping
            q_fro = tf.sqrt(qx1*qx1 + qx2*qx2 + qv1*qv1 + qv2*qv2)
            q_norm_sum += tf.reduce_mean(q_fro)
            near_q = tf.cast(
                (tf.abs(qx1) >= 0.99*q_cap) |
                (tf.abs(qx2) >= 0.99*q_cap) |
                (tf.abs(qv1) >= 0.99*q_cap) |
                (tf.abs(qv2) >= 0.99*q_cap),
                self.dtype_,
            )
            near_q_clip_sum += tf.reduce_mean(near_q)

            # Adjoint drifts
            Fx = self.bsde.hx_tf(t, x, vpos, (pi_k, kappa_k), Px, qx1)
            Fv = self.bsde.hv_tf(t, x, vpos, (pi_k, kappa_k), Pv, qx1, qv1, qv2)

            # Diagnostics on variance and clipping
            v_min_overall = tf.minimum(v_min_overall, tf.reduce_min(v))
            pi_clipped = tf.cast(tf.logical_or(pi_k <= -5.0 + 1e-12, pi_k >= 5.0 - 1e-12), self.dtype_)
            pi_clip_frac_sum += tf.reduce_mean(pi_clipped)
            px_small = tf.cast(tf.abs(Px) < tf.cast(1e-3, self.dtype_), self.dtype_)
            px_small_frac_sum += tf.reduce_mean(px_small)

            # Brownian increments
            dB = tf.random.normal((batch_size, 2), dtype=self.dtype_) * sdt
            dB1, dB2 = dB[:, :1], dB[:, 1:2]

            # Backward adjoints
            Px = Px - Fx * dt + qx1 * dB1 + qx2 * dB2
            Pv = Pv - Fv * dt + qv1 * dB1 + qv2 * dB2

            # Forward states
            x_next = x + x * (self._r + pi_k * self._mu_m_r - kappa_k) * dt + x * (pi_k * tf.sqrt(vpos)) * dB1
            v_next = v + self._kappa_v * (self._theta_v - v) * dt + self._xi * tf.sqrt(vpos) * (self._rho_sv * dB1 + sqrt1mrho2 * dB2)

            # Apply floors after updates for stability
            x = tf.reshape(tf.maximum(x_next, eps), (B0, 1))
            v = tf.reshape(tf.maximum(v_next, v_floor_all), (B0, 1))  

        Bf = tf.cast(tf.shape(x)[0], self.dtype_)
        steps = tf.cast(self.N, self.dtype_)
        total = tf.maximum(Bf * steps, tf.cast(1.0, self.dtype_))
        pi_bar = sum_pi / total
        stats = {
            "pi_bar":       pi_bar,
            "q_norm_mean":  q_norm_sum / steps,
            "near_q_clip":  near_q_clip_sum / steps,
            "v_min":        v_min_overall,    
            "pi_clip_frac": pi_clip_frac_sum / steps,
            "px_small_frac": px_small_frac_sum / steps,
        }
        return (x, v), (Px, Pv), stats


    # ---------------------------------------------------------------------
    # Deterministic diagnostics rollout (optionally with provided dB)
    # ---------------------------------------------------------------------
    def run_trajectory(self, inputs=None, num_paths=None, compute_quantiles=True, q_low=5, q_high=95, decompose_pi=True, keep_paths=0):
        """Run a trajectory for the given parameters and return diagnostics and optional quantiles for kappa(t)"""
        dt  = tf.cast(self.dt, self.dtype_)
        sdt = tf.sqrt(dt)
        eps = tf.cast(1e-4, self.dtype_)
        one = tf.cast(1.0, self.dtype_)
        sqrt1mrho2 = tf.sqrt(tf.maximum(one - (self._rho_sv**2), tf.cast(0.0, self.dtype_)))

        # Noise
        if inputs is not None:
            dB_np, _ = inputs
            dB = tf.convert_to_tensor(dB_np, dtype=self.dtype_)
            B  = tf.shape(dB)[0]
        else:
            B = tf.constant(num_paths or self.net_config.valid_size, dtype=tf.int32)
            dB = tf.random.normal((B, 2, self.N), dtype=self.dtype_) * sdt

        # Initial states and adjoints
        x  = tf.ones((B, 1), dtype=self.dtype_) * tf.cast(self.X0, self.dtype_)
        v  = tf.ones((B, 1), dtype=self.dtype_) * self._v0
        P0 = self.P0_net(tf.concat([x, v], axis=1))
        Px = P0[:, :1]
        Pv = P0[:, 1:2]

        # Time-series accumulators for means/quantiles
        pi_mean_ta    = tf.TensorArray(self.dtype_, size=self.N, element_shape=())
        kap_mean_ta   = tf.TensorArray(self.dtype_, size=self.N, element_shape=())
        v_mean_ta     = tf.TensorArray(self.dtype_, size=self.N, element_shape=())
        vol_mean_ta   = tf.TensorArray(self.dtype_, size=self.N, element_shape=())
        if decompose_pi:
            pi_my_mean_ta    = tf.TensorArray(self.dtype_, size=self.N, element_shape=())
            pi_hedge_mean_ta = tf.TensorArray(self.dtype_, size=self.N, element_shape=())
        kappa_list = [] if compute_quantiles else None

        if keep_paths > 0:
            x_paths_ta = tf.TensorArray(self.dtype_, size=self.N, element_shape=(None,))
            keep_paths = tf.minimum(tf.cast(keep_paths, tf.int32), B)

        v_floor_all = tf.maximum(self.v_clip_floor, tf.cast(1e-6, self.dtype_))
        record_v = False  
        if record_v:
            v_raw_ta  = tf.TensorArray(self.dtype_, size=self.N, element_shape=(None,1))
            v_clip_ta = tf.TensorArray(self.dtype_, size=self.N, element_shape=(None,1))

        for k in tf.range(self.N, dtype=tf.int32):
            t_scalar = tf.cast(k, self.dtype_) * dt
            t = tf.fill(tf.shape(x), t_scalar)
            dB1 = dB[:, :1, k]
            dB2 = dB[:, 1:2, k]

            # Feedback controls
            pi_k, kappa_k = self.bsde.optimal_control(x, v, Px, Pv, t)
            Bcur = tf.shape(x)[0]
            pi_k    = tf.reshape(pi_k,    (Bcur, 1))
            kappa_k = tf.reshape(kappa_k, (Bcur, 1))
            vpos = tf.maximum(v, v_floor_all)

            # Means over batch for plots
            pi_mean_ta  = pi_mean_ta.write(k, tf.reduce_mean(pi_k))
            kap_mean_ta = kap_mean_ta.write(k, tf.reduce_mean(kappa_k))
            v_mean_ta   = v_mean_ta.write(k, tf.reduce_mean(v))                  
            vol_mean_ta = vol_mean_ta.write(k, tf.reduce_mean(tf.sqrt(vpos)))    

            # Optional decomposition of pi = myopic + hedge
            if decompose_pi:
                xpos    = tf.maximum(x, eps)
                px_safe = tf.where(tf.abs(Px) < eps, tf.sign(Px) * eps, Px)
                pi_my = (self._mu - self._r) / (self._gamma * vpos)
                pi_hd = ((one - self._gamma) * self._xi * self._rho_sv / self._gamma) * (Pv / (xpos * px_safe))
                pi_my_mean_ta    = pi_my_mean_ta.write(k, tf.reduce_mean(pi_my))
                pi_hedge_mean_ta = pi_hedge_mean_ta.write(k, tf.reduce_mean(pi_hd))

            if compute_quantiles:
                kappa_list.append(kappa_k)

            # Q and drifts
            Qraw = self.Q_net(x, v, t)
            q_cap = self._q_cap
            Qcap = q_cap * tf.tanh(Qraw / tf.maximum(q_cap, tf.cast(1e-6, self.dtype_)))
            qx2, qv1, qv2 = tf.unstack(Qcap, axis=1)
            qx2 = qx2[:, None]; qv1 = qv1[:, None]; qv2 = qv2[:, None]
            qx1 = - tf.cast(self.bsde.mu - self.bsde.r, self.dtype_) * Px / tf.sqrt(vpos)

            # Adjoint drifts
            Fx = self.bsde.hx_tf(t, x, vpos, (pi_k, kappa_k), Px, qx1)
            Fv = self.bsde.hv_tf(t, x, vpos, (pi_k, kappa_k), Pv, qx1, qv1, qv2)

            # Backward adjoints
            Px = Px - Fx * dt + qx1 * dB1 + qx2 * dB2
            Pv = Pv - Fv * dt + qv1 * dB1 + qv2 * dB2
            Px = tf.maximum(Px, eps)        # avoid sign flips

            # Forward states
            x_next = x + x * (self._r + pi_k * (self._mu - self._r) - kappa_k) * dt \
                    + x * (pi_k * tf.sqrt(vpos)) * dB1
            v_next = v + self._kappa_v * (self._theta_v - v) * dt \
                    + self._xi * tf.sqrt(vpos) * (self._rho_sv * dB1 + sqrt1mrho2 * dB2)

            if record_v:
                v_raw_ta  = v_raw_ta.write(k, v_next)

            x = tf.maximum(x_next, eps)
            v = tf.maximum(v_next, v_floor_all) 

            if record_v:
                v_clip_ta = v_clip_ta.write(k, v)
                
            if keep_paths > 0:
                x_paths_ta = x_paths_ta.write(k, tf.reshape(x[:keep_paths, :], (-1,)))

        # Outputs for plotting
        pi_mean    = pi_mean_ta.stack().numpy()
        kappa_mean = kap_mean_ta.stack().numpy()
        v_mean     = v_mean_ta.stack().numpy()
        vol_mean   = vol_mean_ta.stack().numpy()

        dbg = {
            "t": np.arange(self.N, dtype=int),
            "pi_mean":    np.squeeze(pi_mean),
            "kappa_mean": np.squeeze(kappa_mean),
            "v_mean":     np.squeeze(v_mean),
            "vol_mean":   np.squeeze(vol_mean),
        }

        if decompose_pi:
            dbg["pi_my_mean"]    = np.squeeze(pi_my_mean_ta.stack().numpy())
            dbg["pi_hedge_mean"] = np.squeeze(pi_hedge_mean_ta.stack().numpy())

        if compute_quantiles:
            K = tf.squeeze(tf.stack(kappa_list, axis=0), axis=-1).numpy()
            dbg["kappa_p05"] = np.percentile(K, q_low,  axis=1)
            dbg["kappa_p95"] = np.percentile(K, q_high, axis=1)

        if keep_paths > 0:
            Xpaths = x_paths_ta.stack().numpy()
            dbg["x_over_time"] = [Xpaths[:, i] for i in range(Xpaths.shape[1])]

        if record_v:
            dbg["v_raw_over_time"]  = np.squeeze(v_raw_ta.stack().numpy(),  axis=2)  
            dbg["v_clip_over_time"] = np.squeeze(v_clip_ta.stack().numpy(), axis=2) 

        return dB, (x, v), (Px, Pv), dbg


    # ---------------------------------------------------------------------
    # Loss
    # ---------------------------------------------------------------------
    def compute_loss(self, terminal_states, terminal_adjoints):
        """MSE between terminal adjoints and terminal gradients of g."""
        (x_T, v_T) = terminal_states
        (Px_T, Pv_T) = terminal_adjoints
        g_x = self.bsde.grad_gx_tf(x_T)
        g_v = self.bsde.grad_gv_tf(v_T)
        loss_x = tf.reduce_mean(tf.square(Px_T - g_x))
        loss_v = tf.reduce_mean(tf.square(Pv_T - g_v))
        return loss_x + loss_v, loss_x, loss_v


    # ---------------------------------------------------------------------
    # Single training step
    # ---------------------------------------------------------------------
    @tf.function
    def train_step(self, batch_size):
        """One optimisation step on a batch of simulated paths."""
        with tf.GradientTape() as tape:
            terminal_states, terminal_adjoints, stats = self.simulate(batch_size)
            loss, loss_x, loss_v = self.compute_loss(terminal_states, terminal_adjoints)

        grads = tape.gradient(loss, self.trainable_variables)
        grads_list = [g for g in grads if g is not None]
        gn = tf.linalg.global_norm(grads_list)

        # Zero out NaN/inf gradients if requested
        if self._zero_nan_grads:
            grads_list = [tf.where(tf.math.is_finite(g), g, tf.zeros_like(g)) for g in grads_list]

        # Global-norm clip
        clipped_list, _ = tf.clip_by_global_norm(grads_list, self._grad_clip_norm)
        it = iter(clipped_list)
        clipped = [next(it) if g is not None else None for g in grads]

        # Apply update (skip only if grad norm is not finite)
        skip = tf.logical_not(tf.math.is_finite(gn))
        if not skip:
            self.optimizer.apply_gradients(zip(clipped, self.trainable_variables))

        # Add diagnostics for optional logging
        stats["grad_norm"] = gn
        stats["skipped_update"] = tf.cast(skip, self.dtype_)
        return loss, loss_x, loss_v, stats


    # ---------------------------------------------------------------------
    # Training loop
    # ---------------------------------------------------------------------
    def train(self, save_debug_dir=None):
        """
        Train the model. Returns history as an array with rows:
            [iteration, total_loss, x_loss, v_loss, Y0, Px0, Pv0, elapsed_time]
        """
        hist = []
        _ = self.train_step(self.net_config.batch_size)     # Warm-up
        t0 = time.time()

        for it in range(self.net_config.num_iterations + 1):
            loss, loss_x, loss_v, stats = self.train_step(self.net_config.batch_size)
            loss_val   = float(loss.numpy())     
            loss_x_val = float(loss_x.numpy())
            loss_v_val = float(loss_v.numpy())

            P0_now = self.P0_net(tf.constant([[self.X0, float(self.bsde.v0)]], dtype=self.dtype_)).numpy()[0]
            Px0_now = float(P0_now[0]); Pv0_now = float(P0_now[1])

            gamma   = float(self.bsde.gamma)
            Y0_now  = float(self.X0 * Px0_now / (1.0 - gamma)) if abs(gamma - 1.0) > 1e-8 else float('nan')
            elapsed = int(time.time() - t0)

            if it % int(self.net_config.logging_frequency) == 0:
                logging.info(f"Step {it:4d} | Total Loss={loss_val:.8e} (x={loss_x_val:.3e}, v={loss_v_val:.3e}) | "f"Px0={Px0_now:.8e} | Pv0={Pv0_now:.8e} | Y0={Y0_now:.8e} | "f"Time={elapsed}s")

            hist.append([it, loss_val, loss_x_val, loss_v_val, Y0_now, float(Px0_now), float(Pv0_now), elapsed])

        return np.array(hist, dtype=object)

