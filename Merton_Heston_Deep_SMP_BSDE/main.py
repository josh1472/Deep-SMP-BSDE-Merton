"""Main file for training and evaluating the Merton-Heston CRRA Deep SMP-BSDE solver.
"""

import os
os.environ["PYTHONHASHSEED"] = "1"
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"       # 0=all, 1=INFO off, 2=+WARNING off, 3=+ERROR off
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"      # hide the oneDNN custom-ops notice
os.environ.setdefault("TF_ENABLE_ONEDNN_GRAPH", "0")

import json
import math
import logging
from pathlib import Path

from absl import app, flags
from absl import logging as absl_logging
absl_logging.set_verbosity(absl_logging.ERROR)   

import numpy as np
import tensorflow as tf
import random

import equation as eqn
from solver import SMPBSDESolver
from plots import (plot_pi_over_time,
                   plot_kappa_over_time,
                   plot_training_curves,
                   plot_pi_components_over_time,
                   plot_value_over_steps_multi,
                   plot_pi_over_time_multi,
                   plot_kappa_over_time_multi)

tf.get_logger().setLevel(logging.ERROR)        # silence python-level TF logs
tf.autograph.set_verbosity(0)


# ---------------------------------------------------------------------
# Flags
# ---------------------------------------------------------------------
flags.DEFINE_string('config_path', 'configs/MertonHestonCRRA.json',
                    'Path to the configuration JSON file.')
flags.DEFINE_string('exp_name', 'merton_heston_crra', 'Experiment name.')
flags.DEFINE_string('output_dir', 'results/Merton_Heston/logs',
                    'Directory for outputs (avoid absl --log_dir clash).')

# Exactly one of the following grids should be provided for parameter sweeps in runner.py or none for single-value runs
flags.DEFINE_string('xi_grid', None,
    'Comma-separated xi values to sweep (e.g. "0.0,0.1,0.2,0.3"). If None, use config xi.')
flags.DEFINE_string('v0_grid', None,
    'Comma-separated v0 values to sweep (e.g. "0.02,0.04,0.08,0.16"). If None, do not sweep v0.')
flags.DEFINE_string('theta_grid', None,
    'Comma-separated theta values to sweep (e.g. "0.02,0.04,0.08,0.16").')
flags.DEFINE_string('kappa_v_grid', None,
    'Comma-separated kappa_v values to sweep (e.g. "0.5,1.0,2.0,4.0").')
flags.DEFINE_string('rho_sv_grid', None,
    'Comma-separated rho_sv values to sweep (e.g. "-0.7,-0.3,0.0,0.3,0.7").')

# Fixed parameters when sweeping others (fallback to config if None)
flags.DEFINE_float('xi_fixed', None, 'Optional fixed xi when sweeping other parameters (defaults to config).')
flags.DEFINE_float('v0_fixed', None, 'Optional fixed v0 when sweeping other parameters (defaults to config).')
flags.DEFINE_float('theta_fixed', None, 'Optional fixed theta when sweeping other parameters (defaults to config).')
flags.DEFINE_float('kappa_v_fixed', None, 'Optional fixed kappa_v when sweeping other parameters (defaults to config).')
flags.DEFINE_float('rho_sv_fixed', None, 'Optional fixed rho_sv when sweeping other parameters (defaults to config).')

flags.DEFINE_boolean('v0_follow_theta', False,
    'If True and sweeping theta, set v0 = theta for each run (stationary start).')

FLAGS = flags.FLAGS


# ---------------------------------------------------------------------
# Small helpers to treat dicts as objects (for configs)
# ---------------------------------------------------------------------
class DictToObject:
    """Convert a dictionary to a class so that its keys can be accessed as attributes."""
    def __init__(self, dictionary):
        self._dict = dictionary
        for k, v in dictionary.items():
            setattr(self, k, v)

    def to_dict(self):
        return self._dict

class Config:
    """Configuration class to hold equation and network configurations."""
    def __init__(self, config_dict):
        self.eqn_config = DictToObject(config_dict['eqn_config'])
        self.net_config = DictToObject(config_dict['net_config'])
        self._original = config_dict

    def to_dict(self):
        return self._original
    

# ---------------------------------------------------------------------
# Main 
# ---------------------------------------------------------------------
def main(argv):
    """Main function to train the SMP-BSDE solver, sweep a single parameter (or run a single value) 
    and save history/config and produce diagnostic plots."""
    del argv
    
    if FLAGS.config_path is None:
        raise ValueError("Please provide --config_path to a JSON file.")

    with open(FLAGS.config_path, 'r') as f:
        config_dict = json.load(f)
    config = Config(config_dict)
    tf.keras.backend.set_floatx(config.net_config.dtype)
    
    # Seed for reproducibility
    random.seed(1)
    np.random.seed(1)
    tf.random.set_seed(1)

    sweep_flags = [FLAGS.xi_grid, FLAGS.v0_grid, FLAGS.theta_grid, FLAGS.kappa_v_grid, FLAGS.rho_sv_grid]
    if sum(f is not None for f in sweep_flags) > 1:
        raise ValueError("Provide only one of --xi_grid, --v0_grid, --theta_grid, --kappa_v_grid, --rho_sv_grid.")

    if FLAGS.xi_grid:
        sweep_name = 'xi'
        sweep_vals = [float(s) for s in FLAGS.xi_grid.split(',')]
    elif FLAGS.v0_grid:
        sweep_name = 'v0'
        sweep_vals = [float(s) for s in FLAGS.v0_grid.split(',')]
    elif FLAGS.theta_grid:
        sweep_name = 'theta_v'
        sweep_vals = [float(s) for s in FLAGS.theta_grid.split(',')]
    elif FLAGS.kappa_v_grid:
        sweep_name = 'kappa_v'
        sweep_vals = [float(s) for s in FLAGS.kappa_v_grid.split(',')]
    elif FLAGS.rho_sv_grid:
        sweep_name = 'rho_sv'
        sweep_vals = [float(s) for s in FLAGS.rho_sv_grid.split(',')]
    else:
        sweep_name = 'xi'
        sweep_vals = [float(config.eqn_config.xi)]


    base_exp_dir = os.path.join(FLAGS.output_dir, FLAGS.exp_name)
    base_plots_dir = os.path.join(base_exp_dir, 'plots')
    os.makedirs(base_plots_dir, exist_ok=True)

    absl_logging.get_absl_handler().setFormatter(logging.Formatter('%(levelname)-6s %(message)s'))
    absl_logging.set_verbosity('info')

    # Accumulate results for sweep overlays
    history_csvs, labels, dbg_list = [], [], []

    for val in sweep_vals:
        # Set swept parameter and fixed parameters
        if sweep_name == 'xi':
            config.eqn_config.xi = val
            tag = f"xi={val:g}"
            label = rf"$\xi={val:g}$"
        elif sweep_name == 'v0':
            config.eqn_config.v0 = val
            config.eqn_config.xi      = float(FLAGS.xi_fixed)
            if FLAGS.theta_fixed is not None:   config.eqn_config.theta_v  = float(FLAGS.theta_fixed)
            if FLAGS.kappa_v_fixed is not None: config.eqn_config.kappa_v  = float(FLAGS.kappa_v_fixed)
            tag = f"v0={val:g}"
            label = rf"$v0={val:g}$"
        elif sweep_name == 'theta_v':
            config.eqn_config.theta_v = val
            config.eqn_config.xi      = float(FLAGS.xi_fixed)
            if FLAGS.kappa_v_fixed is not None: config.eqn_config.kappa_v = float(FLAGS.kappa_v_fixed)
            if FLAGS.v0_follow_theta:
                config.eqn_config.v0 = val
            elif FLAGS.v0_fixed is not None:
                config.eqn_config.v0 = float(FLAGS.v0_fixed)
            tag = f"theta={val:g}"
            label = rf"$\theta={val:g}$"
        elif sweep_name == 'rho_sv':
            config.eqn_config.rho_sv = val
            config.eqn_config.xi      = float(FLAGS.xi_fixed)
            if FLAGS.theta_fixed is not None: config.eqn_config.theta_v = float(FLAGS.theta_fixed)
            if FLAGS.v0_fixed is not None:   config.eqn_config.v0      = float(FLAGS.v0_fixed)
            tag = f"rho_sv={val:g}"
            label = rf"$\varrho={val:g}$"
        else:  # 'kappa_v'
            config.eqn_config.kappa_v = val
            config.eqn_config.xi      = float(FLAGS.xi_fixed)
            if FLAGS.theta_fixed is not None: config.eqn_config.theta_v = float(FLAGS.theta_fixed)
            if FLAGS.v0_fixed is not None:   config.eqn_config.v0      = float(FLAGS.v0_fixed)
            tag = f"kappa_v={val:g}"
            label = rf"$\kappa_v={val:g}$"

        # Create directories for this run
        exp_dir = os.path.join(base_exp_dir, tag)
        config_dir  = os.path.join(exp_dir, 'config')
        history_dir = os.path.join(exp_dir, 'history')
        plots_dir   = os.path.join(exp_dir, 'plots')
        os.makedirs(config_dir, exist_ok=True)
        os.makedirs(history_dir, exist_ok=True)
        os.makedirs(plots_dir, exist_ok=True)

        # Save config for this run
        run_cfg = json.loads(json.dumps(config.to_dict()))
        if sweep_name in ('xi','v0','theta_v','kappa_v','rho_sv'):
            run_cfg['eqn_config'][sweep_name] = float(val)
            
        # Set other fixed parameters if provided
        for k, flg in [('xi','xi_fixed'), ('v0','v0_fixed'), ('theta_v','theta_fixed'), ('kappa_v','kappa_v_fixed'), ('rho_sv','rho_sv_fixed')]:
            fv = getattr(FLAGS, flg)
            if fv is not None:
                run_cfg['eqn_config'][k] = float(fv) if k != 'theta_v' else float(run_cfg['eqn_config'].get('theta_v', fv))
        if sweep_name == 'theta_v' and FLAGS.v0_follow_theta:
            run_cfg['eqn_config']['v0'] = float(val)

        with open(os.path.join(config_dir, f'{FLAGS.exp_name}_config.json'), 'w') as fout:
            json.dump(run_cfg, fout, indent=2)

        # Build the BSDE and the solver
        logging.info(f"Begin to solve {config.eqn_config.eqn_name} with {tag}")
        bsde   = getattr(eqn, config.eqn_config.eqn_name)(config.eqn_config)
        solver = SMPBSDESolver(config.eqn_config, config.net_config, bsde)

        # Train the solver
        history = solver.train()                    

        # Save training history
        ncols = history.shape[1]
        headers = ['iter','loss','loss_x','loss_v','Y0','Px0','Pv0','elapsed'] \
                    if ncols == 8 else [f'c{i}' for i in range(ncols)]
        csv_path = os.path.join(history_dir, f'{FLAGS.exp_name}_training_history.csv')
        np.savetxt(csv_path, history, delimiter=',',
                   header=','.join(headers), comments='', fmt='%s')

        # Training plots
        plot_training_curves(csv_path, eqn_config=config.eqn_config, save_dir=plots_dir)

        history_csvs.append(csv_path)
        labels.append(label)
        sdt = math.sqrt(float(config.eqn_config.total_time) / int(config.eqn_config.num_time_interval))
        rng = np.random.default_rng(1)
        dB  = rng.normal(size=(config.net_config.valid_size, 2, int(config.eqn_config.num_time_interval))) * sdt
        inputs = (dB, None)
        _, _, _, dbg = solver.run_trajectory(inputs, compute_quantiles=True, decompose_pi=True, keep_paths=0)
        plot_kappa_over_time(dbg, config.eqn_config, save_dir=plots_dir)
        plot_pi_components_over_time(dbg, config.eqn_config, save_dir=plots_dir)
        plot_pi_over_time(dbg,    config.eqn_config, save_dir=plots_dir)

        dbg_list.append(dbg)

    suffix = {
        'xi': 'xi_sweep',
        'v0': 'v0_sweep',
        'theta_v': 'theta_sweep',
        'kappa_v': 'kappa_v_sweep',
        'rho_sv': 'rho_sv_sweep'
    }[sweep_name]

    overlay_path = os.path.join(base_plots_dir, f'Y0_vs_steps_{suffix}.png')
    plot_value_over_steps_multi(history_csvs, labels=labels, save_path=overlay_path)

    pi_overlay  = os.path.join(base_plots_dir, f'pi_over_time_{suffix}.png')
    kap_overlay = os.path.join(base_plots_dir, f'kappa_over_time_{suffix}.png')
    plot_pi_over_time_multi(dbg_list,  config.eqn_config, labels=labels, save_path=pi_overlay)
    plot_kappa_over_time_multi(dbg_list, config.eqn_config, labels=labels, save_path=kap_overlay)

    logging.info(f"Saved overlays: {pi_overlay} and {kap_overlay}")
    
    
    
    
# For running singular cases only through main instead of sweeping through runner.py
"""   
if __name__ == "__main__":
    app.run(main)
"""