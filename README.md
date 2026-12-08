# optimal-clifford-synthesis: Python routines for low-depth synthesis of Clifford circuits

optimal-clifford-synthesis implements the synthesis algorithms of the paper [arXiv:2609.20708](https://arxiv.org/abs/2609.20708) in Python. The algorithms synthesize Clifford operators into circuits of low two-qubit depth on all-to-all connected qubits without auxiliary qubits. The repository contains:

- the heuristic synthesis;
- the guaranteed construction;
- an implementation of the construction of Maslov and Zindorf, used as the baseline;
- the inputs and depths of the numerical experiments.

## Installation

The code needs Python 3.10 or later. You can install it with pip:

```sh
pip install git+https://github.com/stamiya01/optimal_clifford_synthesis.git@main
```

or by cloning the repository and installing the folder:

```sh
git clone https://github.com/stamiya01/optimal_clifford_synthesis.git
pip install ./optimal_clifford_synthesis
```

## Running the synthesis algorithms

After installation, the script of the folder `examples` synthesizes a random Clifford operator with the three methods. In a clone of the repository, the scripts of the folder `scripts` regenerate the results of the numerical experiments:

- `benchmark.py` synthesizes the stored inputs again (n ≤ 256 by default, `--max-n 4096` for all inputs), writes the depths to `data/depths_rerun.csv`, and compares them with `data/depths.csv`;
- `table_depths.py` prints the average depths, their ratios to n/log2 n, and the comparison with the baseline;
- `figure_numerics.py` writes the plots of the average depths to `figures/` (needs matplotlib);
- `figure_overview.py` writes the drawings of the two register-addition circuits to `figures/` as TikZ, and as PDF if pdflatex is installed;
- `guaranteed_parameters.py` prints the parameters of the guaranteed construction and the block widths of the heuristic.

The stored depths were obtained with Python 3.13, NumPy 2.5.3, and SciPy 1.18.1. Other versions can select other maximum matchings, which can change the depths of the heuristic.

## References and how to cite

If you use this code, please cite the paper:

```bibtex
@misc{tamiya2026worstcase,
  title         = {The worst-case depth of {Clifford} circuits is asymptotically $4n/\log_2 n$},
  author        = {Tamiya, Shiro},
  year          = {2026},
  eprint        = {2609.20708},
  archivePrefix = {arXiv},
}
```
