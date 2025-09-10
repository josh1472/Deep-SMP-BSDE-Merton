import matplotlib.pyplot as plt
import numpy as np
import os
import warnings
from equation import is_merton_reduction, analytic_kappa_mh, p0_star_from_merton


def _time_grid(config):
    dt = config.total_time / config.num_time_interval
    return np.arange(config.num_time_interval, dtype=float) * dt


def compute_pi_components(dbg, config, prefer_residual=True):
    mu, r, gamma = float(config.mu), float(config.r), float(config.gamma)

    def arr(name):
        a = np.asarray(dbg[name])
        return np.squeeze(a).astype(float) 
    
    if "pi_my_mean" in dbg:
        pi_my = arr("pi_my_mean")
    elif "inv_v_mean" in dbg: 
        pi_my = (mu - r) / gamma * arr("inv_v_mean")
    elif "v_mean" in dbg: 
        warnings.warn(r"Using $(\mu-r)/(\gamma E[v])$ – this underestimates $E[(\mu-r)/(\gamma v)].$"); pi_my = (mu - r) / (gamma * arr("v_mean"))
    else: 
        raise KeyError("dbg needs 'pi_my_mean' or 'inv_v_mean' or 'v_mean'.")
    pi_tot = arr("pi_mean")  
    if (not prefer_residual) and ("pi_hedge_mean" in dbg):
        pi_hd = arr("pi_hedge_mean")
    else: 
        pi_hd = pi_tot - pi_my

    L = min(len(pi_my), len(pi_hd), len(pi_tot))
    return pi_my[:L], pi_hd[:L], pi_tot[:L]



# ---------------------------------------------------------------------
# Single-run plots
# ---------------------------------------------------------------------

def plot_pi_over_time(dbg, config, save_dir=None):
    t = np.linspace(0.0, float(config.total_time), num=len(dbg['pi_mean']), endpoint=False)
    
    plt.figure()
    plt.plot(t, np.asarray(dbg['pi_mean']), linewidth=1, color='blue', label=r'$E[\pi^*(t)]$')
    plt.xlabel(r"$t$")
    plt.ylabel(r"Optimal risky allocation, $\pi^*(t)$")
    plt.grid(True)
    plt.legend()
    if save_dir:
        plt.savefig(os.path.join(save_dir, 'pi_over_time.png'), dpi=200)
        plt.close()
    else: 
        plt.show()


def plot_kappa_over_time(dbg, cfg, save_dir=None):
    t = np.linspace(0.0, float(cfg.total_time), num=len(dbg['kappa_mean']), endpoint=False)
    
    plt.figure()
    if 'kappa_p05' in dbg and 'kappa_p95' in dbg: 
        plt.fill_between(t, np.asarray(dbg['kappa_p05']), np.asarray(dbg['kappa_p95']), alpha=0.20, label=r'$5\%–95\%$ quantiles')
    plt.plot(t, np.asarray(dbg['kappa_mean']), linewidth=1.0, color='blue', label=r'$E[\kappa^*(t)]$')
    if is_merton_reduction(cfg): 
        kappa_star = analytic_kappa_mh(t, cfg);plt.plot(t, kappa_star, '--', linewidth=1.0, color='red', label=r'Analytical $\kappa^*(t)$')
    plt.xlabel(r'$t$')
    plt.ylabel(r"Optimal consumption rate per unit wealth, $\kappa^*(t)$")
    plt.grid(True)
    plt.legend()
    if save_dir: 
        plt.savefig(os.path.join(save_dir, 'kappa_over_time.png'), dpi=200)
        plt.close()
    else: 
        plt.show()


def plot_training_curves(history_csv_path, eqn_config=None, save_dir=None):
    data = np.genfromtxt(history_csv_path, delimiter=',', names=True, dtype=None, encoding='utf-8')
    names = set(data.dtype.names or ())

    def col(*candidates, required=True, default=None):
        for c in candidates:
            if c in names:
                return data[c]
        if required:
            raise ValueError(f"Missing columns {candidates}. CSV has: {sorted(names)}")
        return default

    step = col('step','iter','iteration','it')
    loss = col('loss_function','loss')
    Y0   = col('Y0_now','Y0')
    P0   = col('Px0_now','Px0','P0_now','P0')  

    show_ref = False
    Y0_star = None
    P0_star = None
    if eqn_config is not None:
        xi      = float(getattr(eqn_config, 'xi', 0.0))
        rho_sv  = float(getattr(eqn_config, 'rho_sv', 0.0))
        v0      = float(getattr(eqn_config, 'v0', np.nan))
        theta_v = float(getattr(eqn_config, 'theta_v', np.nan))

        if (abs(xi) < 1e-12) and (abs(rho_sv) < 1e-12) and np.isfinite(v0) and np.isfinite(theta_v) and np.isclose(v0, theta_v, rtol=1e-12, atol=0.0):
            P0_star = p0_star_from_merton(
                eqn_config.mu, eqn_config.r,
                v0, theta_v,
                eqn_config.rho, eqn_config.gamma,
                eqn_config.total_time, eqn_config.epsilon, eqn_config.X0
            )
            if P0_star is not None:
                show_ref = True
                if abs(eqn_config.gamma - 1.0) > 1e-12:
                    Y0_star = eqn_config.X0 * P0_star / (1.0 - eqn_config.gamma)
                else:
                    Y0_star = np.nan  
    
    # --- Loss plot ---               
    plt.figure()
    plt.plot(step, loss, linewidth=1, color='blue')
    plt.xlabel("Step")
    plt.ylabel("Loss (log scale)")
    plt.yscale('log')
    plt.grid(True)
    if save_dir:
        plt.savefig(os.path.join(save_dir,'train_loss.png'), dpi=200)
        plt.close()
    else:
        plt.show()

    # --- Value function plot ---
    plt.figure()
    plt.plot(step, Y0, linewidth=1, color='blue', label=r"$V(0,1)$") # T=1
    if show_ref and np.isfinite(Y0_star):
        plt.axhline(Y0_star, linestyle='--', linewidth=1, color='red', label=r"$V^{*}(0,1)$")
        plt.legend(loc = "lower right")
    plt.xlabel("Step")
    plt.ylabel(r"$V(0,1)$")
    plt.grid(True)
    if save_dir:
        plt.savefig(os.path.join(save_dir,'value_function_over_steps.png'), dpi=200)
        plt.close()
    else:
        plt.show()

    # --- Px0 or P0 plot ---
    plt.figure()
    plt.plot(step, P0, linewidth=1, color='blue', label=r"$P_0$" if 'P0' in names or 'P0_now' in names else r"$P_x(0)$")
    if show_ref and P0_star is not None:
        plt.axhline(P0_star, linestyle='--', linewidth=1, color='red', label=r"$P_0^{*}$")
        plt.legend()
    plt.xlabel("Step")
    plt.ylabel(r"$P_0$" if 'P0' in names or 'P0_now' in names else r"$P_x(0)$")
    plt.grid(True)
    if save_dir:
        plt.savefig(os.path.join(save_dir,'train_P0.png'), dpi=200)
        plt.close()
    else:
        plt.show()


def plot_pi_components_over_time(dbg, config, save_dir=None, show_raw_hedge=True):
    pi_my, pi_hd_resid, pi_tot = compute_pi_components(dbg, config, prefer_residual=True)
    t = np.linspace(0.0, float(config.total_time), len(pi_tot))
    
    plt.figure()
    plt.plot(t, pi_my, linewidth=1, color='blue', label=r"Myopic  $E[(\mu−r)/(\gamma v)]$")              
    plt.plot(t, pi_tot, linewidth=1, color='green', label=r"Total $\pi^*$ (mean)")                    

    if show_raw_hedge and ("pi_hedge_mean" in dbg):
        pi_hd_raw = np.squeeze(np.asarray(dbg["pi_hedge_mean"], dtype=float))
        plt.plot(t[:len(pi_hd_raw)], pi_hd_raw, "--", color='red', label=r"Hedge $E[⋯]$")
    plt.xlabel("Time")
    plt.ylabel(r"$\pi$")
    plt.grid(True)
    plt.legend()
    if save_dir: 
        os.makedirs(save_dir, exist_ok=True)
        plt.savefig(os.path.join(save_dir, "pi_components.png"))
        plt.close()
    else: 
        plt.show()



# ---------------------------------------------------------------------
# Multi-run overlay plots
# ---------------------------------------------------------------------

def plot_value_over_steps_multi(csv_paths, labels=None, save_path=None, show_grid=True):
    def load_cols(csv):
        data = np.genfromtxt(csv, delimiter=',', names=True, dtype=None, encoding='utf-8')
        names = set(data.dtype.names or ())
        step = data['iter'] if 'iter' in names else (
               data['step'] if 'step' in names else (
               data['iteration'] if 'iteration' in names else data[list(names)[0]]))
        Y0   = data['Y0'] if 'Y0' in names else (
               data['Y0_now'] if 'Y0_now' in names else None)
        if Y0 is None:
            raise ValueError(f"CSV {csv} missing Y0 or Y0_now; has {sorted(names)}")
        return np.asarray(step), np.asarray(Y0, dtype=float)

    if labels is None: labels = [f"run {i+1}" for i in range(len(csv_paths))]
    assert len(labels) == len(csv_paths)

    plt.figure()
    for lbl, p in zip(labels, csv_paths):
        step, Y0 = load_cols(p)
        plt.plot(step, Y0, linewidth=1, label=lbl)
        
    plt.xlabel("Step")
    plt.ylabel(r"$V(0,1)$")
    if show_grid: 
        plt.grid(True)
    plt.legend()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=200)
        plt.close()
    else:
        plt.show()
        
        
def plot_pi_over_time_multi(dbg_list, config, labels=None, save_path=None):
    t = _time_grid(config)
    if labels is None: labels = [f"run {i+1}" for i in range(len(dbg_list))]
    
    plt.figure()
    for dbg, lbl in zip(dbg_list, labels):
        pi_mean = np.asarray(dbg["pi_mean"], dtype=float).squeeze()
        L = min(len(t), len(pi_mean))
        plt.plot(t[:L], pi_mean[:L], linewidth=1, label=lbl)
    plt.xlabel(r"$t$")
    plt.ylabel(r"Optimal risky allocation, $\pi^*(t)$")
    plt.grid(True)
    plt.legend()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=200)
        plt.close()
    else:
        plt.show()


def plot_kappa_over_time_multi(dbg_list, config, labels=None, save_path=None):
    t = _time_grid(config)
    if labels is None: labels = [f"run {i+1}" for i in range(len(dbg_list))]
    
    plt.figure()
    for dbg, lbl in zip(dbg_list, labels):
        kappa_mean = np.asarray(dbg["kappa_mean"], dtype=float).squeeze()
        L = min(len(t), len(kappa_mean))
        plt.plot(t[:L], kappa_mean[:L], linewidth=1, label=lbl)
    plt.xlabel(r"$t$")
    plt.ylabel(r"Optimal consumption rate per unit wealth, $\kappa^*(t)$")
    plt.grid(True)
    plt.legend()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=200)
        plt.close()
    else:
        plt.show()
