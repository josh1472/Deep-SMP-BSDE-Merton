"""
Equation definitions for the Merton CRRA consumption-investment problem used by the Deep SMP-BSDE solver.

This module provides:
    - p0_star_from_merton: Computes the optimal initial value of the state variable for the Merton problem.
    - Equation: base class with sampling methods.
    - MertonCRRA: subclass implementing the Hamiltonian gradient term (hx_tf) and the terminal gradient (grad_g_tf).

We work with CRRA utility and exponential discounting over a finite horizon.
"""

import numpy as np
import tensorflow as tf


def p0_star_from_merton(mu, r, sigma, rho, gamma, T, epsilon, X0):
    """Analytical initial value of the state variable for the Merton problem."""
    lam = (mu - r) / sigma      
    nu = (rho - (1.0 - gamma) * (r + 0.5 * lam * lam / gamma)) / gamma
    if abs(nu) < 1e-12:
        kappa0 = 1.0 / (T + epsilon)
    else:
        kappa0 = nu / (1.0 + (nu * epsilon - 1.0) * np.exp(-nu * T))
    return (kappa0 ** -gamma) * (X0 ** -gamma)



class Equation(object):
    """Base class for equations used by the solver."""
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
# Merton CRRA problem definition
# ---------------------------------------------------------------------
class MertonCRRA(Equation):
    """Single-asset Merton CRRA problem with exponential discounting."""
    def __init__(self, eqn_config):
        super(MertonCRRA, self).__init__(eqn_config)
        self.X0 = eqn_config.X0             # initial state (wealth) at time 0
        self.mu = eqn_config.mu             # asset expected return (drift)
        self.r = eqn_config.r               # risk-free interest rate
        self.sigma = eqn_config.sigma       # asset volatility
        self.gamma = eqn_config.gamma       # CRRA risk-aversion parameter
        self.rho = eqn_config.rho           # exponential discount rate
        self.epsilon = eqn_config.epsilon   # bequest (terminal utility) scale
      
      
    # ---------------------------------------------------------------------
    # Sampling Brownian motion and simulating asset paths
    # ---------------------------------------------------------------------
    def sample(self, num_sample):
        dW = np.random.normal(size=[num_sample, 1, self.num_time_interval]) * self.sqrt_delta_t
        X = np.ones([num_sample, 1, self.num_time_interval + 1], dtype=np.float64)
        X[:, :, 0] = self.X0
        return dW, X
    
    
    # ---------------------------------------------------------------------
    # Hamiltonian gradient
    # ---------------------------------------------------------------------
    def hx_tf(self, t, x, u, p, q):
        pi, kappa = u       # unpack control variables
        dtype = x.dtype
        t_tensor = tf.convert_to_tensor(t, dtype=dtype)
        term_Lx = tf.exp(-self.rho * t_tensor) * tf.pow(kappa, 1.0 - self.gamma) * tf.pow(tf.maximum(x, 1e-12), -self.gamma)
        b_x = self.r + pi * (self.mu - self.r) - kappa
        sigma_x = self.sigma * pi
        return term_Lx + p * b_x + q * sigma_x


    # ---------------------------------------------------------------------
    # Terminal gradient
    # ---------------------------------------------------------------------
    def grad_g_tf(self, x):
        dtype = x.dtype
        rho_T = tf.constant(self.rho * self.total_time, dtype=dtype)
        epsilon = tf.constant(self.epsilon, dtype=dtype)
        return - epsilon ** self.gamma * tf.pow(tf.maximum(x, tf.cast(1e-12, dtype)), -self.gamma) * tf.exp(-rho_T)
