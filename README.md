# *AsyTO*: Asymmetric Temporal Operator for Parameter-Efficient Multivariate Time Series Forecasting

Official PyTorch implementation of the AAAI 2027 paper *AsyTO: Asymmetric Temporal Operator for Parameter-Efficient Multivariate Time Series Forecasting*.

Xiachong Lin, Du Yin, Hao Xue, Wen Hu, Imran Razzak, Arian Prabowo, Matthew Amos, Flora D. Salim

![Overview of AsyTO](figures/overview.png)

AsyTO splits each series into a periodic part and a residual, and forecasts them separately.

- **Low-rank periodic prototype.** $\mathcal{Q} = \mathbf{U}\mathbf{V}^\top$ stores one cycle per variable as a combination of shared patterns. It is subtracted from the history and added back to the forecast.
- **Asymmetric temporal operator.** $\mathcal{W}_c = \Phi \mathrm{diag}(G_c) \Psi^\top$ maps the past residual of variable $c$ to its future residual. $\Psi$ reads the history and $\Phi$ generates the forecast. They are learned separately and shared across variables, and $G_c$ gives each variable its own map.
- **Cycle-separable temporal factorization (CeST).** $\Psi$ and $\Phi$ are factorized into across-cycle and within-cycle patterns, so long windows need few parameters.

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

The experiments used Python 3.11, PyTorch 2.4.1 with CUDA 12.1, and one NVIDIA H100 GPU per run.

### Data

Download the preprocessed datasets linked in the [iTransformer](https://github.com/thuml/iTransformer) repository and place these files under `./dataset/`:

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

## Repository Structure

```
AsyTO/
├── run.py                     entry point and command-line options
├── exp/
│   └── exp_main.py            training, validation-based checkpoint selection and testing
├── models/
│   ├── AsyTO.py               periodic prototype, asymmetric temporal operator and CeST
│   ├── Ablation.py            shared and per-variable prototypes, per-variable dense operator
│   └── OperatorControl.py     asymmetric, symmetric and shift-invariant residual operators
├── data_provider/
│   ├── data_factory.py        data loaders for each split
│   └── data_loader.py         ETT, custom CSV and PEMS datasets with cycle indices
├── utils/
│   └── tools.py               learning-rate schedule and early stopping
├── scripts/
│   ├── AsyTO/<dataset>.sh     AsyTO on one dataset, four horizons and three seeds
│   ├── ablation.sh            component ablations
│   ├── operator_control.sh    operator controls
│   └── OperatorControl/<dataset>.sh
├── figures/
└── dataset/                   downloaded data, not included
```

## Results

Test MSE / MAE of AsyTO, averaged over three seeds. The look-back length is 720 for the first table and 96 for PEMS.

| Dataset     | H = 96        | H = 192       | H = 336       | H = 720       |
| ----------- | ------------- | ------------- | ------------- | ------------- |
| ETTh1       | 0.358 / 0.396 | 0.394 / 0.417 | 0.424 / 0.434 | 0.453 / 0.467 |
| ETTh2       | 0.275 / 0.337 | 0.338 / 0.378 | 0.369 / 0.407 | 0.408 / 0.445 |
| ETTm1       | 0.288 / 0.342 | 0.323 / 0.364 | 0.353 / 0.383 | 0.405 / 0.412 |
| ETTm2       | 0.160 / 0.251 | 0.214 / 0.289 | 0.268 / 0.327 | 0.354 / 0.384 |
| Weather     | 0.143 / 0.195 | 0.187 / 0.238 | 0.238 / 0.279 | 0.315 / 0.334 |
| Electricity | 0.127 / 0.223 | 0.143 / 0.238 | 0.159 / 0.255 | 0.196 / 0.287 |
| Traffic     | 0.373 / 0.266 | 0.390 / 0.274 | 0.405 / 0.281 | 0.439 / 0.300 |

| Dataset | H = 12        | H = 24        | H = 48        | H = 96        |
| ------- | ------------- | ------------- | ------------- | ------------- |
| PEMS03  | 0.061 / 0.164 | 0.077 / 0.183 | 0.108 / 0.212 | 0.147 / 0.240 |
| PEMS04  | 0.068 / 0.169 | 0.080 / 0.184 | 0.099 / 0.205 | 0.123 / 0.227 |
| PEMS07  | 0.056 / 0.149 | 0.075 / 0.169 | 0.124 / 0.196 | 0.169 / 0.223 |
| PEMS08  | 0.074 / 0.172 | 0.095 / 0.193 | 0.129 / 0.219 | 0.171 / 0.249 |

## Key Arguments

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

Run `python run.py --help` for the full list.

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

We extend our appreciation to [CycleNet](https://github.com/ACAT-SCUT/CycleNet), [TQNet](https://github.com/ACAT-SCUT/TQNet), [Time-Series-Library](https://github.com/thuml/Time-Series-Library) and the official repositories of the baselines, [SparseTSF](https://github.com/lss-1138/SparseTSF), [MixLinear](https://github.com/aitianma/MixLinear), [PhaseFormer](https://github.com/neumyor/PhaseFormer_TSL), [FITS](https://github.com/VEWOXIC/FITS), [DLinear](https://github.com/cure-lab/LTSF-Linear), [FreqCycle](https://github.com/boya-zhang-ai/FreqCycle), [FilterNet](https://github.com/aikunyi/FilterNet), [PatchTST](https://github.com/yuqinie98/PatchTST), [iTransformer](https://github.com/thuml/iTransformer) and [FreTS](https://github.com/aikunyi/FreTS), for providing valuable code bases and datasets.

## License

This project is released under the [Apache License 2.0](LICENSE).
