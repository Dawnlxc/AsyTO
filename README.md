# *AsyTO*: Asymmetric Temporal Operator for Parameter-Efficient Multivariate Time Series Forecasting

<p align="left">
  <img src="https://img.shields.io/badge/AAAI%202027-Paper-0A7BBB.svg" alt="AAAI 2027">
  <a href="#license"><img src="https://img.shields.io/badge/License-Apache%202.0-lightgrey.svg" alt="Apache 2.0 License"></a>
</p>

Official PyTorch implementation of the AAAI 2027 paper *AsyTO: Asymmetric Temporal Operator for Parameter-Efficient Multivariate Time Series Forecasting*.

## Introduction

Multivariate time-series forecasting faces a structural dilemma: sharing one temporal predictor across variables is parameter-efficient but forces heterogeneous variables through an identical history-to-future map, whereas learning an independent dense linear map for each variable restores flexibility at a cost that grows with the product of variable count, context length, and horizon.

AsyTO, an *Asymmetric Temporal Operator*, uses a low-rank factorization to map each variable's historical residuals to its future residuals. A low-rank periodic prototype captures the recurring component of each series, and the operator forecasts the residual. AsyTO learns two sets of temporal factors, one to extract patterns from historical residuals and the other to generate future residual trajectories. Both sets are shared across variables. Each variable learns how strongly to respond to each pair of shared temporal factors. This gives each variable its own forecasting map.

<p align="center">
  <img src="figures/overview.png" alt="Overview of AsyTO" width="100%">
</p>

- **Low-rank periodic prototype.** A low-rank prototype estimates the periodic component at the observed and forecast phases.
- **Asymmetric temporal operator.** A low-rank residual operator maps historical residuals to future residuals with separate history and future factors shared across variables. Each variable's coordinates in the periodic prototype determine how it combines the factor pairs.
- **Cycle-separable temporal factorization (CeST).** For long windows, each temporal mode is factorized by cycle and within-cycle position. Sharing within-cycle patterns reduces the parameter count while allowing their amplitudes to vary across cycles.

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

The experiments used Python 3.11, PyTorch 2.4.1 with CUDA 12.1, and one NVIDIA H100 GPU per run.

### Data

Download the preprocessed datasets linked in the [iTransformer](https://github.com/thuml/iTransformer) repository and place these files under `./dataset/`:

<div align="center">

| File                            | Variables | Time steps | Period |
| ------------------------------- | --------- | ---------- | ------ |
| `ETT-small/ETTh1.csv`         | 7         | 17,420     | 24     |
| `ETT-small/ETTh2.csv`         | 7         | 17,420     | 24     |
| `ETT-small/ETTm1.csv`         | 7         | 69,680     | 96     |
| `ETT-small/ETTm2.csv`         | 7         | 69,680     | 96     |
| `weather/weather.csv`         | 21        | 52,696     | 144    |
| `electricity/electricity.csv` | 321       | 26,304     | 168    |
| `traffic/traffic.csv`         | 862       | 17,544     | 168    |
| `PEMS/PEMS03.npz`             | 358       | 26,208     | 288    |
| `PEMS/PEMS04.npz`             | 307       | 16,992     | 288    |
| `PEMS/PEMS07.npz`             | 883       | 28,224     | 288    |
| `PEMS/PEMS08.npz`             | 170       | 17,856     | 288    |

</div>

### Train and Evaluate

```bash
bash scripts/AsyTO/ETTh1.sh
```

There is one script per dataset in `scripts/AsyTO/`. Each script runs four horizons with seeds 2024, 2025 and 2026. A run keeps the checkpoint with the lowest validation error, evaluates it on the test split, and writes MSE, MAE and the parameter count to

```
results/<model_id>_<dataset>_sl<L>_pl<H>_seed<seed>/metrics_summary.csv
```

Options added after the script name override its settings. Use a new `--model_id` to keep earlier results:

```bash
bash scripts/AsyTO/ETTh1.sh --model_id rank4 --cycle_rank 4
```

### Key Arguments

<div align="center">

| Option                        | Meaning                                                                                     |
| ----------------------------- | ------------------------------------------------------------------------------------------- |
| `--seq_len`, `--pred_len` | look-back length $L$ and horizon $H$                                                    |
| `--cycle`                   | period $P$                                                                                |
| `--cycle_rank`              | prototype rank $R_p$, at most $\min(P, C)$                                              |
| `--mode_rank`               | number of residual modes $R_m$                                                            |
| `--cest_rank`               | CeST rank $R_k$                                                                           |
| `--history_basis`           | form of $\Psi$: `cest`, `cosine` for look-backs shorter than one period, or `dense` |
| `--dct_dim`                 | number of cosine basis functions $J$                                                      |
| `--recent_len`              | length $M$ of the recent-window correction                                                |
| `--use_revin`               | normalize each input window and restore its scale after forecasting                         |

</div>

Run `python run.py --help` for the full list.

### Baselines

The 12 baselines of the main results are included and run in the same pipeline as AsyTO, with the same data splits and validation-based checkpoint selection:

```bash
bash scripts/baselines/CycleNet/ETTh1.sh
```

There is one script per baseline and dataset in `scripts/baselines/<model>/`, with the settings used for the reported results. Available models are CycleNet, TQNet, SparseTSF, MixLinear, PhaseFormer, FITS, DLinear, FreqCycle, FilterNet, PatchTST, iTransformer and FreTS. Results are written to `results/<model>_<dataset>_sl<L>_pl<H>_seed<seed>/metrics_summary.csv`.

## Repository Structure

```
AsyTO/
├── run.py                     entry point and command-line options
├── exp/
│   └── exp_main.py            training, validation-based checkpoint selection and testing
├── models/
│   ├── AsyTO.py               periodic prototype, asymmetric temporal operator and CeST
│   ├── Ablation.py            shared and per-variable prototypes, per-variable dense operator
│   ├── OperatorControl.py     asymmetric, symmetric and shift-invariant residual operators
│   └── baselines/             baseline models
├── data_provider/
│   ├── data_factory.py        data loaders for each split
│   └── data_loader.py         ETT, custom CSV and PEMS datasets with cycle indices
├── utils/
│   └── tools.py               learning-rate schedule and early stopping
├── scripts/
│   ├── AsyTO/<dataset>.sh     AsyTO on one dataset, four horizons and three seeds
│   ├── ablation.sh            component ablations
│   ├── operator_control.sh    operator controls
│   ├── OperatorControl/<dataset>.sh
│   └── baselines/<model>/<dataset>.sh
├── figures/
└── dataset/                   downloaded data, not included
```

## Results

Across 11 datasets, AsyTO achieves the lowest MSE among lightweight models in 27 of 44 dataset-horizon settings. AsyTO also lies on the Pareto frontier when comparing forecast error and computational cost. The figure below shows test MSE versus multiply-accumulate operations (MACs) per forecast at $L=720$ and $H=96$. Bubble area indicates parameter count, and dashed lines mark the Pareto frontier.

<p align="center">
  <img src="figures/efficiency.png" alt="Forecast error versus computational cost" width="100%">
</p>

## Citation

```bibtex
@inproceedings{lin2027asyto,
  title     = {AsyTO: Asymmetric Temporal Operator for Parameter-Efficient Multivariate Time Series Forecasting},
  author    = {Lin, Xiachong and Yin, Du and Xue, Hao and Hu, Wen and Razzak, Imran and Prabowo, Arian and Amos, Matthew and Salim, Flora D.},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgement

This research is funded by the NSW Government through CSIRO’s NSW Digital Infrastructure Energy Flexibility (DIEF) project as part of the Net Zero Plan Stage 1: 2020-2030, and by the Reliable Affordable Clean Energy for 2030 (RACE for 2030) Cooperative Research Centre.

We extend our appreciation to [CycleNet](https://github.com/ACAT-SCUT/CycleNet), [TQNet](https://github.com/ACAT-SCUT/TQNet), [Time-Series-Library](https://github.com/thuml/Time-Series-Library) and the official repositories of the baselines, [SparseTSF](https://github.com/lss-1138/SparseTSF), [MixLinear](https://github.com/aitianma/MixLinear), [PhaseFormer](https://github.com/neumyor/PhaseFormer_TSL), [FITS](https://github.com/VEWOXIC/FITS), [DLinear](https://github.com/cure-lab/LTSF-Linear), [FreqCycle](https://github.com/boya-zhang-ai/FreqCycle), [FilterNet](https://github.com/aikunyi/FilterNet), [PatchTST](https://github.com/yuqinie98/PatchTST), [iTransformer](https://github.com/thuml/iTransformer) and [FreTS](https://github.com/aikunyi/FreTS), for providing valuable code bases and datasets. The baseline implementations in `models/baselines/` are adapted from these repositories and remain under their original licenses.

## License

This project is released under the [Apache License 2.0](LICENSE). The baseline implementations in `models/baselines/` keep the licenses of their source repositories, linked in the [Acknowledgement](#acknowledgement).
