"""Equation definitions for the Merton-Heston CRRA consumption-investment problem used by the Deep SMP-BSDE solver.

This module provides:
    - is_merton_reduction: quick check for the constant-volatility benchmark (xi=0,v0=theta_v, rho_sv=0).
    - analytic_kappa_mh: analytic kappa function for the constant-volatility Merton case, exposed for plotting overlays.
    - p0_star_from_merton: compute the optimal value function at time 0 for the Merton case.
    - Equation: base class for all equations.
    - MertonHestonCRRA: subclass implementing the Merton-Heston CRRA model: adjoint drifts, terminal gradients and feedback control.

We work with CRRA utility and exponential discounting over a finite horizon for state Z_t = (X_t, v_t), where X_t is the wealth process and v_t is the volatility process.
"""

import numpy as np
import tensorflow as tf


# ---------------------------------------------------------------------
# Helpers and Merton benchmark formulas
# ---------------------------------------------------------------------
def is_merton_reduction(cfg):
    return (abs(float(cfg.xi)) < 1e-12
            and abs(float(cfg.rho_sv)) < 1e-12
            and abs(float(cfg.v0 - cfg.theta_v)) < 1e-12)


def analytic_kappa_mh(t, cfg):
    """Analytical kappa*(t) for the constant-volatility Merton benchmark."""
    t = np.asarray(t, dtype=float)
    sigma = np.sqrt(float(cfg.theta_v)) 
    gamma = float(cfg.gamma)
    if abs(gamma - 1.0) < 1e-12:
        return 1.0 / (cfg.epsilon + (cfg.total_time - t))
    lam = (cfg.mu - cfg.r) / sigma
    nu = (cfg.rho - (1 - gamma) * (cfg.r + 0.5 * (lam**2) / gamma)) / gamma
    if abs(nu) < 1e-12:
        return 1.0 / (cfg.epsilon + (cfg.total_time - t))
    exp_term = np.exp(-nu * (cfg.total_time - t))
    return nu / (1.0 + (nu * cfg.epsilon - 1.0) * exp_term)


def p0_star_from_merton(mu, r, v0, theta_v, rho, gamma, T, epsilon, X0):
    """Analytical initial value of the state variable for the constant-volatility Merton problem."""
    if v0 == theta_v:
        lam = (mu - r) / np.sqrt(theta_v)       
    else:
        lam = (mu - r) / np.sqrt(v0)
    nu = (rho - (1.0 - gamma) * (r + 0.5 * lam * lam / gamma)) / gamma
    if abs(nu) < 1e-12:
        kappa0 = 1.0 / (T + epsilon)
    else:
        kappa0 = nu / (1.0 + (nu * epsilon - 1.0) * np.exp(-nu * T))
    return (kappa0 ** - gamma) * (X0 ** - gamma)


def _p_safe(p, eps):
    """Clamp absolute values of p to be at least eps."""
    return tf.where(tf.abs(p) < eps, tf.sign(p) * eps, p)



class Equation(object):
    def __init__(self, eqn_config):
        self.dim = eqn_config.dim
        self.total_time = eqn_config.total_time
        self.num_time_interval = eqn_config.num_time_interval
        self.delta_t = self.total_time / self.num_time_interval
        self.sqrt_delta_t = np.sqrt(self.delta_t)
        self.y_init = None

    def sample(self, num_sample):
        raise NotImplementedError


# ---------------------------------------------------------------------
# Merton–Heston CRRA problem definition
# ---------------------------------------------------------------------
class MertonHestonCRRA(Equation):
    """Single-asset Merton–Heston CRRA problem with exponential discounting."""
    def __init__(self, eqn_config):
        super(MertonHestonCRRA, self).__init__(eqn_config)
        self.X0        = eqn_config.X0          # initial state (wealth) at time 0
        self.mu        = eqn_config.mu          # asset expected return (drift)
        self.r         = eqn_config.r           # risk-free interest rate
        self.gamma     = eqn_config.gamma       # CRRA risk-aversion parameter
        self.rho       = eqn_config.rho         # exponential discount rate
        self.epsilon   = eqn_config.epsilon     # bequest (terminal utility) scale

        self.v0        = eqn_config.v0          # initial volatility at time 0
        self.kappa_v   = eqn_config.kappa_v     # volatility risk premium
        self.theta_v   = eqn_config.theta_v     # long-term volatility mean
        self.xi        = eqn_config.xi          # volatility of volatility
        self.rho_sv    = eqn_config.rho_sv      # correlation between asset and volatility


    # ---------------------------------------------------------------------
    # Sampling Brownian motion and simulating state paths
    # ---------------------------------------------------------------------
    def sample(self, num_sample):
        dB = np.random.normal(size=[num_sample, 2, self.num_time_interval]) * self.sqrt_delta_t
        X  = np.ones([num_sample, 1, self.num_time_interval + 1], dtype=np.float64)
        v  = np.ones([num_sample, 1, self.num_time_interval + 1], dtype=np.float64)
        X[:, :, 0] = self.X0
        v[:, :, 0] = self.v0
        return dB, (X, v)


    # ---------------------------------------------------------------------
    # Hamiltonian gradient in x
    # ---------------------------------------------------------------------
    def hx_tf(self, t, x, v, u, p_x, q_x1):
        # FOCs, hx = r * Px
        return tf.cast(self.r, x.dtype) * p_x


    # ---------------------------------------------------------------------
    # Hamiltonian gradient in v
    # ---------------------------------------------------------------------
    def hv_tf(self, t, x, v, u, p_v, q_x1, q_v1, q_v2):
        if self.xi == 0.0 and self.kappa_v == 0.0 and self.rho_sv == 0.0:
            return tf.zeros_like(p_v)  
        else:
            pi, _kappa = u
            dtype = x.dtype
            p_v_safe = _p_safe(p_v, tf.cast(1e-6, dtype))
            vpos = tf.maximum(v, tf.cast(1e-12, dtype))

            kappa_v = tf.cast(self.kappa_v, dtype)
            xi      = tf.cast(self.xi, dtype)
            rho_sv  = tf.cast(self.rho_sv, dtype)
            one     = tf.cast(1.0, dtype)
            sqrt1mrho2 = tf.sqrt(tf.maximum(one - rho_sv * rho_sv, tf.cast(0.0, dtype)))

            term_p   = p_v_safe * (-kappa_v)
            term_qx  = q_x1 * (pi * x) / (2.0 * tf.sqrt(vpos))
            term_qv1 = q_v1 * (xi * rho_sv) / (2.0 * tf.sqrt(vpos))
            term_qv2 = q_v2 * (xi * sqrt1mrho2) / (2.0 * tf.sqrt(vpos))
            return term_p + term_qx + term_qv1 + term_qv2


    # ---------------------------------------------------------------------
    # Terminal gradient in x
    # ---------------------------------------------------------------------
    def grad_gx_tf(self, x):
        dtype = x.dtype
        rho_T = tf.constant(self.rho * self.total_time, dtype=dtype)
        return - self.epsilon ** self.gamma * tf.pow(tf.maximum(x, tf.cast(1e-3, dtype)), tf.cast(-self.gamma, dtype)) * tf.exp(rho_T * tf.cast(-1.0, dtype))


    # ---------------------------------------------------------------------
    # Terminal gradient in v
    # ---------------------------------------------------------------------
    def grad_gv_tf(self, v):
        return tf.zeros_like(v)


    # ---------------------------------------------------------------------
    # Optimal control
    # ---------------------------------------------------------------------
    def optimal_control(self, x, v, p_x, p_v, t):
        dtype = x.dtype
        eps = tf.constant(1e-12, dtype=dtype)

        p_safe = tf.where(tf.abs(p_x) < eps, tf.where(p_x >= 0, eps, -eps), p_x)
        x_safe = tf.maximum(x, eps)
        vpos = tf.maximum(v, eps)

        if not isinstance(t, tf.Tensor):
            t_tensor = tf.convert_to_tensor(t, dtype=dtype)
        else:
            t_tensor = tf.cast(t, dtype)
            
        base = tf.exp(-self.rho * t_tensor) / (p_safe * tf.pow(x_safe, self.gamma))
        kappa_star = tf.pow(tf.maximum(base, eps), 1.0 / self.gamma)

        myopic = (self.mu - self.r) / (self.gamma * vpos)
        hedge  = ((1.0 - self.gamma) * self.xi * self.rho_sv / self.gamma) * (p_v / (x_safe * p_safe))
        pi_star = myopic + hedge

        pi_star    = tf.clip_by_value(pi_star, tf.cast(-5.0, dtype), tf.cast(5.0, dtype))
        kappa_star = tf.clip_by_value(kappa_star, tf.cast(1e-8, dtype), tf.cast(5.0- 1e-8, dtype))
        return pi_star, kappa_star
    
    