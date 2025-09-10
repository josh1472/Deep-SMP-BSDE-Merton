"""Runner for Merton–Heston Deep SMP-BSDE sweeps.

This is a reproducible wrapper around `main.py`:

- Resolves repository-relative paths to the JSON config and output root.
- Builds a deterministic list of absl flags (argv) for a *single* sweep.
- Parses flags (once) and invokes `main(argv)`.

How to use:
    1) Pick exactly one parameter to sweep with a `--*_grid` flag:
           --xi_grid, --v0_grid, --theta_grid, --kappa_v_grid, or --rho_sv_grid
    2) Pin all other model parameters with the corresponding `--*_fixed` flags.
    3) Update `--exp_name` to describe the sweep (this becomes the sweep folder name).
    4) Run:
           python Merton_Heston_Deep_SMP_BSDE/runner.py

Example output layout for this file (xi sweep):
    results/Merton_Heston/xi_sweep/
        xi=0.0/
        xi=0.1/
        xi=0.2/
        xi=0.3/
        plots/                # sweep-level overlays (auto-generated)
"""

from pathlib import Path
from absl import flags
from main import main


# Paths
THIS_DIR  = Path(__file__).resolve().parent                # .../Deep_SMP_BSDE/Merton_Heston_Deep_SMP_BSDE
REPO_ROOT = THIS_DIR.parent                                # .../Deep_SMP_BSDE

# Config and output paths
CONFIG = (REPO_ROOT / "configs" / "MertonHestonCRRA.json").resolve()
OUTPUT = (REPO_ROOT / "results" / "Merton_Heston").resolve()   # saves here

if not CONFIG.exists():
    raise FileNotFoundError(f"Config not found at: {CONFIG}")
OUTPUT.mkdir(parents=True, exist_ok=True)


# Choose sweep parameters here:
# Note: Heston parameters must satisfy the Feller condition: 2*kappa_v*theta > xi^2, v0 > 0
argv = [
    "runner",
    f"--config_path={str(CONFIG)}",
    "--exp_name=xi_sweep",              # will create results/Merton_Heston/xi_sweep/...
    f"--output_dir={str(OUTPUT)}",
    "--theta_fixed=0.04",
    "--xi_grid=0.0,0.1,0.2,0.3",
    "--v0_fixed=0.04",
    "--kappa_v_fixed=2.0",
    "--rho_sv_fixed=-0.7",  
]

if not flags.FLAGS.is_parsed():
    flags.FLAGS(argv)
main(argv)
