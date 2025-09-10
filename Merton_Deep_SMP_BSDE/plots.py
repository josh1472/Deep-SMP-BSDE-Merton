import matplotlib.pyplot as plt
import numpy as np
import os
from equation import p0_star_from_merton


def _time_grid(config, n):
    dt = config.total_time / config.num_time_interval
    return np.arange(n, dtype=float) * dt


def plot_pi_over_time(dbg, config, save_dir=None):
    pi_mean = dbg['pi_mean']
    t = _time_grid(config, len(pi_mean))  
    
    # Analytical pi_star (Merton)
    lambda_m = (config.mu - config.r) / config.sigma
    pi_star = lambda_m / (config.gamma * config.sigma)
    
    plt.figure()
    plt.plot(t, pi_mean, label=r'Learned $\pi^*$', linewidth=2)
    plt.plot(t, np.full_like(t, pi_star), '--', label=r'Analytical $\pi^*$', linewidth=2)
    plt.xlabel(r"$t$")
    plt.ylabel(r"Optimal risky allocation $\pi^*$")
    plt.legend(); plt.grid(True)
    
    if save_dir: 
        plt.savefig(os.path.join(save_dir, 'pi_over_time.png'))
        plt.close()
    else: plt.show()


def plot_kappa_over_time(dbg, config, save_dir=None):
    kappa_mean = np.asarray(dbg['kappa_mean'])
    t = _time_grid(config, len(kappa_mean))
    
    # Analytical kappa_star (Merton)
    lambda_m = (config.mu - config.r) / config.sigma
    nu = (config.rho - (1 - config.gamma) * (config.r + 0.5 * lambda_m ** 2 / config.gamma)) / config.gamma
    exp_term = np.exp(-nu * (config.total_time - t))
    kappa_star = nu / (1 + (nu * config.epsilon - 1) * exp_term)
    
    plt.figure()
    if 'kappa_p01' in dbg and 'kappa_p99' in dbg:
        k01 = np.asarray(dbg['kappa_p01'])
        k99 = np.asarray(dbg['kappa_p99'])
        plt.fill_between(t, k01, k99, alpha=0.20, label=r'$1\%-99\%$ quantiles')
    plt.plot(t, kappa_mean, label=r'$E[\kappa^*(t)]$', linewidth=1.0, color='blue')
    plt.plot(t, kappa_star, '--', label=r'Analytical $\kappa^*(t)$', linewidth=1.0, color='red')
    plt.xlabel(r"$t$")
    plt.ylabel(r"Optimal consumption rate per unit wealth, $\kappa^*(t)$")
    plt.legend()
    plt.grid(True)
    
    if save_dir:
        plt.savefig(os.path.join(save_dir, 'kappa_over_time.png'), dpi=200)
        plt.close()
    else: 
        plt.show()


def plot_training_metrics(training_history, config, save_dir=None):
    H = np.array(training_history, dtype=object)
    steps = H[:, 0].astype(int)
    loss  = H[:, 1].astype(float)
    Y0 = None
    Px0 = None
    if H.shape[1] >= 4:
        Y0  = H[:, 2].astype(float)
        Px0 = H[:, 3].astype(float)
    elif H.shape[1] == 3:
        Y0 = H[:, 2].astype(float)
    if Y0 is None and Px0 is not None:
        gamma, X0 = float(config.gamma), float(config.X0)
        if abs(gamma - 1.0) > 1e-8:
            Y0 = (X0 * Px0) / (1.0 - gamma)
    Px0_star = None
    Y0_star  = None
    try:
        sigma = float(config.sigma)
        Px0_star = p0_star_from_merton(float(config.mu), float(config.r), sigma,
                                       float(config.rho), float(config.gamma),
                                       float(config.total_time), float(config.epsilon),
                                       float(config.X0))
    except Exception:
        Px0_star = None
        Y0_star = None
        
    if Px0_star is not None and np.isfinite(Px0_star):
        gamma = float(config.gamma)
        if abs(gamma - 1.0) > 1e-8:
            Y0_star = float(config.X0) * Px0_star / (1.0 - gamma)

    # --- Loss plot ---
    plt.figure()
    plt.plot(steps, loss, linewidth=1.0, color='blue')
    plt.yscale('log')
    plt.xlabel("Step")
    plt.ylabel("Loss (log scale)")
    plt.grid(True)
    
    if save_dir:
        plt.savefig(os.path.join(save_dir, 'loss_over_steps.png'), dpi=200)
        plt.close()
    else:
        plt.show()

    # --- Value function plot ---
    plt.figure()
    plt.plot(steps, Y0, linewidth=1.0, color='blue', label=r'$V(0,1)$')     # Plot V(0,1), T=1
    if Y0_star is not None and np.isfinite(Y0_star):
        plt.axhline(Y0_star, linestyle='--', linewidth=1.0, color='red', label=r'$V^*(0,1)$')
    plt.xlabel("Step")
    plt.ylabel(r"$V(0,1)$")
    plt.grid(True)
    plt.legend(loc = "lower right")
    if save_dir:
        plt.savefig(os.path.join(save_dir, 'value_function_over_steps.png'), dpi=200)
        plt.close()
    else:
        plt.show()

    # --- Px0 plot ---
    plt.figure()
    plt.plot(steps, Px0, linewidth=1.0, color='blue', label=r'$P_x(0)$')
    if Px0_star is not None and np.isfinite(Px0_star):
        plt.axhline(Px0_star, linestyle='--', linewidth=1.0, color='red', label=r'$P_x^\star(0)$')
    plt.xlabel("Step")
    plt.ylabel(r"$P_x(0)$")
    plt.grid(True)
    plt.legend()
    if save_dir:
        plt.savefig(os.path.join(save_dir, 'Px0_over_steps.png'), dpi=200)
        plt.close()
    else:
        plt.show()
