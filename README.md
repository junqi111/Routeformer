<div align="center">

# Routeformer: Transformer Utilizing Routing Mechanism for Traffic Flow Forecasting

[![Journal](https://img.shields.io/badge/Neurocomputing-2025%20(Vol.%20633)-005696.svg)](https://doi.org/10.1016/j.neucom.2025.129753)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.neucom.2025.129753-blue.svg)](https://doi.org/10.1016/j.neucom.2025.129753)
[![Framework](https://img.shields.io/badge/Built%20on-BasicTS-orange.svg)](https://github.com/GestaltCogTeam/BasicTS)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.13.1+-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Official PyTorch implementation of *"Routeformer: Transformer utilizing routing mechanism for traffic flow forecasting"* (*Neurocomputing*, 2025).**

[Paper (ScienceDirect)](https://doi.org/10.1016/j.neucom.2025.129753) • [Architecture](#-model-architecture) • [Main Results](#-main-results) • [Quick Start](#-quick-start) • [Citation](#-citation)

</div>

---

## 📌 News
- **[2025.02]** 🎉 **Routeformer** has been accepted and published online in ***Neurocomputing*** (Vol. 633, Article 129753)!
- **[2025.02]** Official training/evaluation code (built upon [BasicTS](https://github.com/GestaltCogTeam/BasicTS)) and dataset configurations for all **7 benchmarks** (including **TrafficSH**) are released.

---

## ✨ Highlights

Capturing cross-dimensional spatiotemporal dependencies across hundreds of road sensors often suffers from either static graph priors (GCN/DTW) or severe noise and quadratic overhead in all-to-all cross-variable Transformers. **Routeformer** resolves this by modeling **inter-series dependencies** implicitly via lightweight learnable routers:

- **🚫 Graph-Free & Pretraining-Free SOTA:** Outperforms **17 competitive baselines** (spanning GCNs, RNNs, MLPs, and Transformers) across **7 real-world traffic benchmarks** *without* relying on predefined road-network adjacency matrices or extra long-history pretraining.
- **🧭 Two-Stage Adaptive Routing Attention:** Introduces compact learnable **Temporal Routers** ($T_r=3$) and **Spatial Routers** ($N_s=3$) as global intermediaries. Temporal Routers extract sequence-identity tokens along the temporal axis to capture inter-series dependencies implicitly—even between physically distant roads with similar functional patterns.
- **🔍 Multi-Scale Context-Aware Transformer:** Integrates multi-scale 1D temporal convolutions ($1\times 2, 1\times 4, 1\times 6$) into Key-Value representations while preserving high-resolution original queries to capture local intra-series fluctuations.
- **⚡ Lightweight & Efficient:** Requires only **0.62M parameters** (vs. **11.48M** for Crossformer), achieving **2.1× faster training** and reducing PEMS08 MAE from `14.79` to **`12.98`** on a single RTX 3090 GPU.

<p align="center">
  <img src="assets/motivation.png" alt="Inter-Series Dependencies Motivation (Fig. 1)" width="58%"/>
</p>
<p align="center">
  <em>Fig. 1: Instead of noisy point-to-point cross-dimension matching, Routeformer characterizes cross-dimensional spatiotemporal correlations by capturing dynamic <b>inter-series dependencies</b> across sensor temporal patterns.</em>
</p>

---

## 🏗️ Model Architecture

Routeformer adopts a streamlined **encoder-only** pipeline comprising five sequential components:
1. **Data Embedding Layer:** Projects raw series into $D=64$ hidden space fused with daily ($T_d = 288$) and weekly ($T_w = 7$) periodic cycle embeddings.
2. **Temporal Routing Transformer ($L_1$ layers):** Aggregates global sequence-identity tokens via $G_t = \text{Attn}(R_t, Z, Z)$, prepends them as $G'_t = [G_t \Vert Z]$, and updates representations via $X_t = \text{Attn}(Z, G'_t, G'_t)$ to model inter-series dependencies implicitly.
3. **Context-Aware Transformer ($L_2$ layers):** Extracts multi-scale features using parallel `1×2`, `1×4`, and `1×6` 1D convolution kernels concatenated with $X_t$ as Key-Value pairs: $X_c = \text{Attn}(X_t, X'_t, X'_t)$.
4. **Spatial Routing Transformer ($L_3$ layers):** Uses Spatial Routers $R_s$ to bridge global and local spatial dependencies across all $N$ sensors at each timestamp.
5. **Output Layer:** Directly projects multi-step predictions ($T'=12$) trained end-to-end with MAE loss.

<p align="center">
  <img src="assets/framework.png" alt="Overall Framework of Routeformer (Fig. 2 & Fig. 3)" width="90%"/>
</p>

---

## 📊 Main Results

All experiments follow the standardized **BasicTS** evaluation protocol (`7:1:2` train/val/test split, Z-score normalization, predicting the next **12 steps** from the past **12 steps**). Best results are highlighted in **bold**, and second-best among representative baselines are <u>underlined</u>. *(See Tables 3, 4, and 5 in our paper for the full 18-model comparison and Friedman/Nemenyi significance tests with $p = 2.04 \times 10^{-38}$.)*

### 1. Multi-Step Forecasting on PEMS03, PEMS04, PEMS07, and PEMS08 (12-Step Average)

| Method | Venue / Type | PEMS03 (N=358) | PEMS04 (N=307) | PEMS07 (N=883) | PEMS08 (N=170) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Metrics* | *MAE / RMSE / MAPE(%)* | *MAE / RMSE / MAPE* | *MAE / RMSE / MAPE* | *MAE / RMSE / MAPE* | *MAE / RMSE / MAPE* |
| **GWNET** | IJCAI'19 (GCN) | <u>14.30</u> / **24.64** / 14.42 | 18.53 / <u>29.54</u> / 12.95 | 20.09 / 32.90 / 8.73 | 14.34 / 23.14 / 9.30 |
| **MTGNN** | KDD'20 (GCN) | 14.63 / <u>24.96</u> / 14.20 | 18.88 / 30.69 / 13.21 | 20.85 / 33.71 / 8.98 | 14.70 / 23.60 / 9.47 |
| **STID** | CIKM'22 (MLP) | 15.05 / 27.44 / 16.09 | <u>18.25</u> / 29.71 / 12.53 | <u>19.40</u> / <u>32.41</u> / <u>8.19</u> | <u>13.91</u> / <u>22.93</u> / 9.34 |
| **Bi-STAT** | TNNLS'22 (Trans.) | 15.14 / 26.64 / 15.80 | 18.98 / 30.57 / 12.91 | 20.91 / 34.03 / 8.72 | 14.37 / 23.49 / <u>9.21</u> |
| **Crossformer** | ICLR'23 (Trans.) | 14.83 / 26.59 / 14.11 | 18.70 / 30.04 / 12.72 | 20.23 / 33.05 / 8.98 | 14.79 / 23.58 / 10.23 |
| **DSTCGCN** | arXiv'23 (GCN) | 14.73 / 25.72 / **13.93** | 18.78 / 31.65 / <u>12.23</u> | 21.64 / 34.36 / 9.04 | 14.76 / 24.16 / 9.50 |
| **DSTET** | Appl. Intell.'23 (Trans.) | 15.54 / 27.86 / 16.44 | 18.42 / 29.97 / 13.42 | 23.87 / 36.87 / 11.26 | 14.01 / 23.18 / 9.28 |
| **Routeformer (Ours)** | **Neurocomputing'25** | **14.19** / 25.03 / <u>13.99</u> | **17.85** / **29.52** / **12.15** | **18.76** / **32.30** / **7.84** | **12.98** / **22.91** / **8.51** |

### 2. Horizon-Specific Forecasting on PEMS-BAY, METR-LA, and TrafficSH

| Dataset | Method | Horizon 3 (MAE / RMSE / MAPE%) | Horizon 6 (MAE / RMSE / MAPE%) | Horizon 12 (MAE / RMSE / MAPE%) |
| :---: | :--- | :---: | :---: | :---: |
| **PEMS-BAY**<br>*(N=325, 5-min)* | GWNET | **1.30** / **2.75** / **2.69** | 1.66 / 3.79 / 3.68 | 1.99 / 4.63 / 4.62 |
| | STID | 1.31 / 2.78 / 2.76 | <u>1.63</u> / 3.70 / 3.70 | <u>1.90</u> / <u>4.38</u> / <u>4.49</u> |
| | Crossformer | 1.36 / 2.85 / 2.83 | 1.69 / 3.79 / 3.80 | 2.01 / 4.57 / 4.76 |
| | DSTET | 1.31 / <u>2.76</u> / 2.72 | <u>1.63</u> / <u>3.69</u> / <u>3.64</u> | 1.93 / 4.44 / 4.51 |
| | **Routeformer (Ours)** | **1.30** / 2.77 / <u>2.71</u> | **1.60** / **3.67** / **3.59** | **1.86** / **4.33** / **4.40** |
| **METR-LA**<br>*(N=207, 5-min)* | DCRNN | <u>2.67</u> / 5.17 / <u>6.86</u> | 3.07 / 6.28 / 8.41 | 3.56 / 7.51 / 10.35 |
| | MTGNN | 2.69 / <u>5.16</u> / 6.88 | <u>3.06</u> / <u>6.17</u> / <u>8.22</u> | 3.51 / <u>7.21</u> / <u>9.86</u> |
| | STID | 2.81 / 5.54 / 7.80 | 3.19 / 6.62 / 9.40 | 3.55 / 7.55 / 10.92 |
| | DSTET | 2.72 / 5.22 / 7.09 | 3.09 / 6.19 / 8.70 | <u>3.50</u> / 7.24 / 10.46 |
| | **Routeformer (Ours)** | **2.64** / **5.09** / **6.83** | **2.94** / **5.96** / **8.07** | **3.32** / **7.00** / **9.62** |
| **TrafficSH**<br>*(N=896, 30-min)* | AGCRN | <u>0.48</u> / <u>0.74</u> / <u>6.88</u> | <u>0.49</u> / <u>0.75</u> / <u>7.07</u> | <u>0.52</u> / <u>0.79</u> / <u>7.30</u> |
| | STID | 0.50 / 0.78 / 7.38 | 0.52 / 0.80 / 7.56 | 0.53 / <u>0.79</u> / 7.53 |
| | Crossformer | 0.60 / 0.90 / 8.81 | 0.63 / 0.96 / 9.00 | 0.74 / 1.08 / 10.93 |
| | DSTET | 0.54 / 0.82 / 7.91 | 0.61 / 0.91 / 8.38 | 0.61 / 0.91 / 8.53 |
| | **Routeformer (Ours)** | **0.44** / **0.69** / **6.42** | **0.45** / **0.70** / **6.56** | **0.46** / **0.70** / **6.51** |

### 3. Efficiency vs. Accuracy on PEMS08 (Single NVIDIA RTX 3090, Batch Size = 16)

| Model | Parameters | GPU Memory (GB) | Training (s/epoch) | Inference (s) | PEMS08 MAE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Crossformer | 11.48 M | 1.72 | 138.15 | 5.62 | 14.79 |
| PatchTST | 0.40 M | 0.52 | 18.50 | 1.39 | 22.56 |
| Bi-STAT | 0.10 M | 6.72 | 147.16 | 9.90 | 14.37 |
| DSTET | 0.72 M | 1.20 | 47.75 | 4.91 | 14.01 |
| **Routeformer (Ours)** | **0.62 M** | **2.99** | **65.47** | **5.56** | **12.98** |

---

## 🚀 Quick Start

### 1. Environment Setup
All experiments were verified with **Python 3.9+** and **PyTorch 1.13.1** on an NVIDIA GeForce RTX 3090 (24 GB).

```bash
git clone [https://github.com/junqi111/Routeformer.git](https://github.com/junqi111/Routeformer.git)
cd Routeformer
pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 --extra-index-url [https://download.pytorch.org/whl/cu117](https://download.pytorch.org/whl/cu117)
pip install -r requirements.txt
```

### 2. Dataset Preparation
We evaluate on **7 real-world traffic datasets**:
- **Standard BasicTS Datasets** (`PEMS03`, `PEMS04`, `PEMS07`, `PEMS08`, `PEMS-BAY`, `METR-LA`): Download raw data from [BasicTS Dataset Zoo](https://github.com/GestaltCogTeam/BasicTS) and place them under `datasets/raw_data/<DATASET_NAME>/`.
- **TrafficSH Dataset** (Shanghai urban road network, 896 sensors, 30-min interval, 03/2022–04/2022): Sourced from [OpenCity](https://arxiv.org/abs/2408.10269) and included/linked under `datasets/`.

Run preprocessing to generate `7:1:2` splits:
```bash
python scripts/data_preparation/PEMS08/generate_training_data.py
# Repeat for PEMS03, PEMS04, PEMS07, PEMS-BAY, METR-LA, and TrafficSH
```

### 3. Training & Evaluation
Train **Routeformer** on any benchmark with its default optimal configuration:

```bash
# Train on PEMS08 (70 epochs, single GPU)
python experiments/train.py -c baselines/Routeformer/PEMS08.py --gpus '0'

# Train on PEMS04 / PEMS07 / PEMS03 / TrafficSH (70 epochs)
python experiments/train.py -c baselines/Routeformer/PEMS04.py --gpus '0'

# Train on METR-LA / PEMS-BAY (30 epochs)
python experiments/train.py -c baselines/Routeformer/METR-LA.py --gpus '0'
```

Evaluate a saved checkpoint on the test split:
```bash
python experiments/evaluate.py -c baselines/Routeformer/PEMS08.py --ckpt checkpoints/Routeformer_PEMS08_best.pt --gpus '0'
```

> 💡 **Plug-and-Play into Your Existing BasicTS Workspace:**
> If you already maintain a local [BasicTS](https://github.com/GestaltCogTeam/BasicTS) benchmark repository, simply copy the Routeformer model directory (`basicts/archs/arch_zoo/routeformer_arch/` or `baselines/Routeformer/`) into your BasicTS project to run head-to-head comparisons under your unified pipeline.

---

## ⚙️ Hyperparameter Configurations

Across all datasets, we fix hidden dimension $D = 64$, Temporal Routers $T_r = 3$, Spatial Routers $N_s = 3$, multi-scale convolution kernels `((1,2), (1,4), (1,6))`, batch size `16`, and AdamW optimizer (`lr = 1e-3`). Dataset-specific transformer depths and attention heads (Table 2) are summarized below:

| Hyperparameter | PEMS-BAY | METR-LA | TrafficSH | PEMS03 | PEMS04 | PEMS07 | PEMS08 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Temporal Routing Layers ($L_1$) | 2 | 3 | 1 | 1 | 2 | 2 | 2 |
| Context-Aware Layers ($L_2$) | 3 | 1 | 1 | 2 | 4 | 3 | 3 |
| Spatial Routing Layers ($L_3$) | 1 | 2 | 1 | 1 | 1 | 1 | 1 |
| Routing Attention Heads | 8 | 8 | 8 | 8 | 8 | 4 | 8 |
| Context-Aware Attention Heads | 4 | 4 | 8 | 4 | 4 | 4 | 4 |
| Training Epochs | 30 | 30 | 70 | 70 | 70 | 70 | 70 |

---

## 📖 Citation

If you find **Routeformer** useful in your research or benchmark comparisons, please consider starring ⭐ this repository and citing our paper:

```bibtex
@article{qi2025routeformer,
  title={Routeformer: Transformer utilizing routing mechanism for traffic flow forecasting},
  author={Qi, Jun and Fan, Hong},
  journal={Neurocomputing},
  volume={633},
  pages={129753},
  year={2025},
  publisher={Elsevier},
  doi={10.1016/j.neucom.2025.129753}
}
```

## 🙏 Acknowledgements

Our implementation is built upon the open-source [BasicTS](https://github.com/GestaltCogTeam/BasicTS) benchmark framework, and the `TrafficSH` dataset is sourced from [OpenCity](https://github.com/HKUDS/OpenCity). We sincerely thank the authors for their contributions to the spatiotemporal forecasting community.

## 📬 Contact

For questions regarding the paper or code reproduction, please open a GitHub Issue or contact **Jun Qi** (`2023286190126@whu.edu.cn`) and **Prof. Hong Fan** (`hfan3@whu.edu.cn`).
