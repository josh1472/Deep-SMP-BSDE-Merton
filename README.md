# Deep SMP-BSDE Merton & Merton–Heston Solver in TensorFlow

This solver contributes partly for my dissertation towards the completion of my MSc in Financial Mathematics with Data Science at the University of Bath.  

The `Merton_Heston_Deep_SMP_BSDE` package approximates numerical solutions to the Merton consumption-investment problem with Heston stochastic volatility under CRRA utility and exponential discounting. It solves a non-linear HJB equation, that cannot be solved analytically, by learning adjoints \((P,Q)\) through neural networks. 

The `Merton_Deep_SMP_BSDE` package is the benchmark solver used to compare the constant-volatility case against the Merton-Heston solver when \(\xi=0\).

The results folder contains training logs in a .csv file and plots for both the Merton and Merton-Heston solvers using similar sets of parameters. 

The code uses DeepBSDE (TensorFlow, by Han et al.) - https://github.com/frankhan91/DeepBSDE as a baseline, extending the framework to deep SMP-BSDE and the Merton/Merton-Heston problems. 


## Training

Recommended runner:

```bash
python Merton_Heston_Deep_SMP_BSDE/runner.py
```

Or call the driver directly:

```bash
python Merton_Heston_Deep_SMP_BSDE/main.py \
  --config_path=configs/MertonHestonCRRA.json \
  --output_dir=results/merton_heston \
  --exp_name=mh_crra_xi_sweep \
  --xi_grid=0.0,0.1,0.2,0.3 \
  --theta_fixed=0.04 --v0_fixed=0.04 --kappa_v_fixed=2.0 --rho_sv_fixed=-0.7
```


## Merton benchmark (`MertonCRRA`) - simple benchmark 

The Merton module is the lightweight benchmark: constant volatility, closed-form risky allocation and the solver learns only the initial adjoint \(P(0)\).

**Run it once without sweeping:**
```bash
python Merton_Deep_SMP_BSDE/main.py \
  --config_path=configs/MertonCRRA.json \
  --output_dir=results/merton \
  --exp_name=merton_crra
```


## 'Merton_Heston_Deep_SMP_BSDE/runner.py' 

A thin wrapper around `main.py` that assembles the flags for the config path, sweep values, fixed parameters and then calls `main(argv)`. Use it for reproducible, single-command runs.

Runs a single sweep of Heston parameters using the repo-level config and saves under `results/Merton_Heston/`.

To change the sweep, set exactly one parameter to a grid (e.g. `--xi_grid=...`) and pin the others with `--*_fixed`. Update `--exp_name` to reflect the new sweep.

**Run:**
```bash
python Merton_Heston_Deep_SMP_BSDE/runner.py
```


## Command-Line Flags

- **Core**
  - `--config_path` : Path to JSON config (equation + networks).  
    Example: `configs/MertonHestonCRRA.json`
  - `--output_dir`  : Output root for runs.  
    Example: `results/merton_heston/`
  - `--exp_name`    : Overall folder name under `--output_dir`.  
    Example: `xi_sweep`

- **Sweeps** (choose **exactly one**)
  - `--xi_grid`, `--v0_grid`, `--theta_grid`, `--kappa_v_grid`, `--rho_sv_grid`  
    (comma-separated values: e.g. `--xi_grid=0.0,0.1,0.2,0.3`)

- **Pin the rest**
  - `--xi_fixed`, `--v0_fixed`, `--theta_fixed`, `--kappa_v_fixed`, `--rho_sv_fixed`

- **Optional**
  - `--v0_follow_theta` : if `True` and sweeping `theta`, set `v0 = theta` (for stationary starts)


## Outputs & Plots

Each run folder (e.g., `xi=0.1/`) contains:

- `config/` — frozen config used by the run
- `history/` — CSV training history
- `plots/` — per-run figures:
  - `train_loss.png`
  - `value_function_over_steps.png`
  - `train_P0.png`
  - `pi_over_time.png`
  - `pi_components.png`
  - `kappa_over_time.png` 

The sweep folder `<output_dir>/<exp_name>/plots/` contains overlays:

- `Y0_vs_steps_xi_sweep.png`
- `pi_over_time_xi_sweep.png`
- `kappa_over_time_xi_sweep.png`


## Dependencies

- TensorFlow (tf.keras) > 2.12  
- NumPy  
- Matplotlib  
- absl-py


## Related Implementations

- **DeepBSDE (TensorFlow, by Han et al.)** — https://github.com/frankhan91/DeepBSDE  


## References

[1] Han, J., Jentzen, A., and E, W. Overcoming the curse of dimensionality: Solving high-dimensional partial differential equations using deep learning,  
*Proceedings of the National Academy of Sciences*, 115(34), 8505–8510 (2018). [[journal]](https://doi.org/10.1073/pnas.1718942115) [[arXiv]](https://arxiv.org/abs/1707.02568) <br />

[2] E, W., Han, J., and Jentzen, A. Deep learning-based numerical methods for high-dimensional parabolic partial differential equations and backward stochastic differential equations,  
*Communications in Mathematics and Statistics*, 5, 349–380 (2017). [[journal]](https://doi.org/10.1007/s40304-017-0117-6) [[arXiv]](https://arxiv.org/abs/1706.04702) <br />

[3] Ji, S., Peng, S., Peng, Y., and Zhang, X. Solving Stochastic Optimal Control Problem via Stochastic Maximum Principle with Deep Learning Method,  
*Journal of Scientific Computing*, 93:30 (2022). [[journal]](https://doi.org/10.1007/s10915-022-01979-5) [[arXiv]](https://arxiv.org/abs/2106.04731) <br />

[4] Huang, Z., Négyesi, B., and Oosterlee, C. W. Convergence of the deep BSDE method for stochastic control problems formulated through the stochastic maximum principle,  
*Mathematics and Computers in Simulation* (2024). [[journal]](https://doi.org/10.1016/j.matcom.2024.08.002) [[arXiv]](https://arxiv.org/abs/2401.17472)

## Citation

```bibtex
@article{HanJentzenE2018PNAS,
  title={Solving high-dimensional partial differential equations using deep learning},
  author={Han, Jiequn and Jentzen, Arnulf and E, Weinan},
  journal={Proceedings of the National Academy of Sciences},
  volume={115},
  number={34},
  pages={8505--8510},
  year={2018},
  doi={10.1073/pnas.1718942115}
}

@article{EHanJentzen2017CMS,
  author={E, Weinan and Han, Jiequn and Jentzen, Arnulf},
  title={Deep learning-based numerical methods for high-dimensional parabolic partial differential equations and backward stochastic differential equations},
  journal={Communications in Mathematics and Statistics},
  volume={5},
  number={4},
  pages={349--380},
  year={2017},
  doi={10.1007/s40304-017-0117-6}
}

@article{JiPengPengZhang2022JSC,
  author={Ji, Shaolin and Peng, Shige and Peng, Ying and Zhang, Xichuan},
  title={Solving Stochastic Optimal Control Problem via Stochastic Maximum Principle with Deep Learning Method},
  journal={Journal of Scientific Computing},
  volume={93},
  number={30},
  year={2022},
  doi={10.1007/s10915-022-01979-5}
}

@article{HuangNegyesiOosterlee2024MCS,
  author={Huang, Zhipeng and N{\'e}gyesi, B{\'a}lint and Oosterlee, Cornelis W.},
  title={Convergence of the deep BSDE method for stochastic control problems formulated through the stochastic maximum principle},
  journal={Mathematics and Computers in Simulation},
  year={2024},
  doi={10.1016/j.matcom.2024.08.002},
  note={Preprint: arXiv:2401.17472}
}

@misc{HanDeepBSDEGitHub,
  author={Han, Jiequn},
  title={DeepBSDE: Deep BSDE solver in TensorFlow},
  howpublished={GitHub repository},
  year={2018--},
  url={https://github.com/frankhan91/DeepBSDE}
}
```
