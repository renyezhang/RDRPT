# Policy Transfer under Covariate Shift via Representation Learning

Official implementation of **Representation-based Doubly Robust Policy Transfer (RDRPT)** for the AAAI 2027 paper *Policy Transfer under Covariate Shift via Representation Learning*.

RDRPT learns a shared representation, outcome models, and a propensity model from labeled source data and target covariates. It then learns a policy with a doubly robust objective.

## Installation

From the repository root, create a virtual environment with Python 3.12. The dependencies were tested with Python 3.12.14.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Reproduce the RDRPT results

We evaluated RDRPT on three datasets. Run the corresponding command below to reproduce each experiment. Each command uses 100 seeds and a batch size of 256.

**TWINS**

```bash
python main.py --dataset twins --n_runs 100 --batch_size 256
```

**JOBS**

```bash
python main.py --dataset jobs --n_runs 100 --batch_size 256
```

**Synthetic**

```bash
python main.py --dataset synthetic --n_runs 100 --batch_size 256 --n_source 10000 --n_target 10000
```

The [TWINS](dataset/Twins) and [JOBS](dataset/JOBS) input files are included. The [Synthetic data generator](dataset/generate_data.py) runs on demand.

Each invocation prints target-test Reward and Regret and saves the per-seed metrics, summary statistics, and run configuration to a timestamped `.xlsx` file in the current directory.

## Citation

```bibtex
@inproceedings{zhang2027policytransfer,
  title     = {Policy Transfer under Covariate Shift via Representation Learning},
  author    = {Zhang, Renye and He, Huimei and Hou, Chen and Chen, Feng
               and Gao, Yijie and Ye, Guo and Huang, Yiyan},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
