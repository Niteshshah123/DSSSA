# DS-SSA: Dynamic Sparse Spiking Self-Attention

Official code, trained checkpoints, verified experimental results, and final manuscript for the IEEE Access resubmission:

> **Dynamic Sparse Spiking Self-Attention: An Architectural Framework for Event-Based Vision Transformers**  
> Nitesh Kumar Sah, Aniket Kumar Singh, and Krishnakumar Subramaniam (`#Access-2026-49989`)

> **Note:** Earlier prototype scripts (`m1`–`m10`, Gradio demos, and obsolete checkpoints) were removed in this cleanup to keep only the exact code, models, and results used in the latest paper. All legacy files remain accessible in the repository's git history prior to this commit.

---

## Quick Clarification: SpikFormer vs. Standard ViT

| Benchmark | Architecture Actually Used | Params | Checkpoint |
| :--- | :--- | :---: | :--- |
| **CIFAR-10** (Tables 6–9, 11) | **Compact SpikFormer / DS-SSA** (`decay_input=False`, LIF `tau_m=2.0`, `T=4`, ATan surrogate) | `341,322` | `models/cifar10_snn/dsssa_341k_s42.pt` |
| **CIFAR-10 Large** (Table 12) | **Scaled SpikFormer / DS-SSA** (`D=256, L=3, H=8`, `T=4`) | `1,880,714` | *(reproducible via `close_r35_r36_gaps.py`)* |
| **CIFAR-10 Pruning Baselines** (Table 12) | Conventional FP **ViT-Dense / EViT / ToMe / DynamicViT** *(external comparison only)* | `281K–290K` | *(reproducible via `close_r35_r36_gaps.py`)* |
| **NMNIST** (Table 10) | **Compact SpikFormer / DS-SSA** (`in_ch=2`, `T=4`, `tau=0.05`) | `340,746` | *(reproducible via `train_cifar10_and_event.py`)* |
| **Prophesee Gen1** (Tables 4–5) | **Conventional ViT Encoder** (`nn.TransformerEncoder`) + **EDPS** *(not SpikFormer yet — target for future upgrade!)* | `1,742,441` | `models/gen1_edps_vit/gen1_*.pt` |

**To upgrade Gen1 from ViT to SpikFormer:** replace `nn.TransformerEncoder` in `code/core/gen1_fast_pipeline.py` (`FastEDPSDetector`) with the `SpikingBlock` / `GenuineSparseDSSSA` modules from `code/core/models_snn.py`.

---

## Repository Structure

```text
DSSSA/
├── code/
│   ├── core/
│   │   ├── config.py                     # Central hyperparameters & auto-detected paths (Colab/Kaggle/Local)
│   │   ├── event_parser.py               # Prophesee Gen1 .dat & .npy event parser
│   │   ├── models_snn.py                 # Dense SpikFormer & Genuine Sparse DS-SSA (exact 341,322 params, O(A^2) gather, A=0 safe)
│   │   └── gen1_fast_pipeline.py         # Fast fp16-cached Gen1 EDPS ViT detector
│   ├── training/
│   │   ├── train_cifar10_and_event.py    # NMNIST spiking DS-SSA (Table 10) + modular CIFAR-10 pipeline
│   │   ├── train_gen1_edps.py            # Prophesee Gen1 23-rec EDPS training, mAP, recall & 4-window sweep (Tables 4–5)
│   │   ├── kaggle_cifar_remaining.py     # Zero-upload CIFAR-10 3-seed, 60-ep, CNN baselines, latency/power & 45 nm energy (Tables 6–9)
│   │   ├── close_r35_r36_gaps.py         # Validation-only tau sweep + per-tau gather latency, 1.88M SNN & ViT pruning baselines (Tables 11–12)
│   │   └── run_all_final.py              # Orchestrator for modular pipeline
│   └── utils/
│       ├── verify_dataset_and_gpu.py     # Pre-flight GPU, Gen1, A=0 decay, gather equivalence & FLOP audit
│       └── generate_paper_report.py      # Result summary generator
├── models/
│   ├── cifar10_snn/
│   │   └── dsssa_341k_s42.pt             # Retrained 341,322-param DS-SSA checkpoint (Table 11)
│   └── gen1_edps_vit/
│       ├── gen1_dense_best.pt            # Gen1 Dense ViT detector (1,742,441 params, Table 4)
│       └── gen1_edps_best.pt             # Gen1 EDPS ViT detector (1,742,441 params, Tables 4–5)
├── results/
│   ├── cifar10/
│   │   ├── cifar10_results.json          # Tables 6, 7, 8, 9
│   │   ├── cifar10_multiseed_summary.csv
│   │   ├── ablation_results.json         # Test-set & 10-ep trained rule ablations (Section V-D)
│   │   ├── cifar10_ablation_summary.csv
│   │   ├── r35_r36_master.json           # Tables 11 & 12
│   │   ├── r35_tau_val_and_latency.csv
│   │   └── r36_scaling_and_pruning_baselines.csv
│   ├── nmnist/
│   │   └── event_snn_results.json        # Table 10
│   └── gen1/
│       ├── gen1_results.json             # Table 4
│       └── gen1_window_sweep.csv         # Table 5
├── paper/
│   └── manuscript.pdf                    # Final 17-page IEEE Access submission PDF
├── requirements.txt
└── README.md
```

---

## Script-to-Paper Table Map

| Paper Table(s) | Generator Script | Saved Result File(s) |
| :--- | :--- | :--- |
| **Tables 4 & 5** (Gen1 23-rec mAP, object recall, 4-window sweep) | `code/training/train_gen1_edps.py` | `results/gen1/gen1_results.json`, `gen1_window_sweep.csv` |
| **Tables 6, 7, 8, 9** (CIFAR-10 3-seed, 60-ep, CNNs, latency/power, 45 nm energy, exact `E[A^2]/N^2`) | `code/training/kaggle_cifar_remaining.py` | `results/cifar10/cifar10_results.json`, `cifar10_multiseed_summary.csv` |
| **Table 10** (Real event-camera NMNIST, 3 seeds) | `code/training/train_cifar10_and_event.py` | `results/nmnist/event_snn_results.json` |
| **Table 11** (Val-only `tau` sweep + per-`tau` `O(A^2)` gather latency) | `code/training/close_r35_r36_gaps.py` | `results/cifar10/r35_r36_master.json`, `r35_tau_val_and_latency.csv` |
| **Table 12** (1.88M SNN pair + ViT-Dense/EViT/ToMe/DynamicViT) | `code/training/close_r35_r36_gaps.py` | `results/cifar10/r35_r36_master.json`, `r36_scaling_and_pruning_baselines.csv` |

---

## Quick Start (Colab / Kaggle T4 GPU)

```bash
pip install -r requirements.txt

# 1. Zero-upload CIFAR-10 / R3-5 / R3-6 suite (auto-downloads CIFAR-10)
python -u code/training/kaggle_cifar_remaining.py
python -u code/training/close_r35_r36_gaps.py --quick   # 2-min sanity test
python -u code/training/close_r35_r36_gaps.py           # full run

# 2. Modular pipeline (add code/core to PYTHONPATH)
export PYTHONPATH="$(pwd)/code/core:$PYTHONPATH"
python -u code/utils/verify_dataset_and_gpu.py
python -u code/training/train_gen1_edps.py --mode full
python -u code/training/train_cifar10_and_event.py --mode full
```

> **Datasets:** CIFAR-10 and NMNIST download automatically (`torchvision` / `tonic`). Prophesee Gen1 Automotive Detection recordings (`.dat` + `_bbox.npy`) must be obtained from Prophesee and placed under the path configured in `code/core/config.py`.
