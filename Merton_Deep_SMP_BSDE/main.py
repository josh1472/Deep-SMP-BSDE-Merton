"""Main file for training and evaluating the Merton CRRA Deep SMP-BSDE solver.
"""

import os
os.environ["PYTHONHASHSEED"] = "1"
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3" 
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import json
import logging

from absl import app, flags
from absl import logging as absl_logging

import numpy as np
import tensorflow as tf
import random

import equation as eqn
from solver import SMPBSDESolver
from plots import (plot_kappa_over_time, plot_training_metrics)

logging.getLogger("tensorflow").setLevel(logging.ERROR) # silence TF warnings

# ---------------------------------------------------------------------
# Flags
# ---------------------------------------------------------------------
flags.DEFINE_string('config_path', 'configs/MertonCRRA.json', 
                    'Path to the configuration JSON file.')
flags.DEFINE_string('exp_name', 'merton_crra', 
                    'Experiment name (used as the run folder name).')
flags.DEFINE_string('output_dir', 'results/Merton/logs', 
                    'Directory for outputs.')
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
    """Main function to train the SMP-BSDE solver, save history/config and produce diagnostic plots."""
    del argv
    
    config = Config(json.load(open(FLAGS.config_path, 'r')))
    
    # Build the BSDE and the solver
    bsde = getattr(eqn, config.eqn_config.eqn_name)(config.eqn_config)
    solver = SMPBSDESolver(config.eqn_config, config.net_config, bsde)
    
    os.makedirs(FLAGS.output_dir, exist_ok=True)
    path_prefix = os.path.join(FLAGS.output_dir, FLAGS.exp_name)
    with open(f'{path_prefix}_config.json', 'w') as fout:
        json.dump(config.to_dict(), fout, indent=2)
        
    random.seed(1)
    np.random.seed(1)
    tf.random.set_seed(1)      # set seed for reproducibility
    
    absl_logging.get_absl_handler().setFormatter(
        logging.Formatter('%(levelname)-6s %(message)s')
    )
    absl_logging.set_verbosity('info')

    logging.info(f'Begin to solve {config.eqn_config.eqn_name}')
    
    history = solver.train()    # Train the solver
    
    np.savetxt(f'{path_prefix}_training_history.csv',
               history,
               fmt=['%d', '%.8e', '%.8e', '%.8e', '%d'],
               delimiter=',',
               header='step,loss_function,Y0_now,P0_now,elapsed_time',
               comments='')

    # Diagnostics and plots
    dW_inputs = bsde.sample(config.net_config.valid_size)
    dbg = solver.run_trajectory(dW_inputs, return_quantiles=True)

    save_dir = os.path.join(FLAGS.output_dir, FLAGS.exp_name, 'plots')
    os.makedirs(save_dir, exist_ok=True)

    plot_training_metrics(history, config.eqn_config, save_dir=save_dir)  
    plot_kappa_over_time(dbg, config.eqn_config, save_dir=save_dir)      

if __name__ == "__main__":
    app.run(main)

